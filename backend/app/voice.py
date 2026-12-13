"""Netra's streaming conversation: one Pipecat pipeline per phone, over one WebSocket (/ws/voice).

The phone streams its microphone (PCM16, 16 kHz); the Mac runs voice detection (Silero), turn-taking (smart-turn v3),
Deepgram streaming speech-to-text, Netra's own `respond()` (commands, the vision model, actions) and Sarvam's voice (or the Mac's),
and streams the answer back as audio (PCM16, 24 kHz) plus JSON messages. Walk mode's models (camera, detector, depth) keep
running on the phone untouched; the HTTP /api/ask path stays as the fallback.

Deepgram listening with the Sarvam or the Mac `say` voice (mac_voice.py) runs here: other voices (ElevenLabs,
browser) stay on the HTTP path.

Wire protocol (shared with frontend/voice.js):
  phone -> server   binary: PCM16LE mono 16000 Hz
                    text (JSON, all with "type"): snap | ask | tap | stop | state
  server -> phone   binary: PCM16LE mono 24000 Hz
                    text: snap | turn | interim | progress | answer | interrupt | error
                    (progress {text, language}: a short line said while the answer is still being found; its audio
                    comes before the answer's, so the phone must not cut it when the answer message arrives)
"""

import asyncio
import hmac
import io
import importlib.util
import json
import logging
import time
import wave
from collections import deque
from collections.abc import Awaitable, Callable

from fastapi import WebSocket
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.services.settings import TTSSettings
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.turns.user_turn_processor import UserTurnProcessor

from . import assistant, speech
from .mac_voice import MacSayTTSService
from .voice_fallback import Listening, LineWatch, StandbySarvamSTT, VoiceFailover, WatchedDeepgramSTT, mac_voice_ready
from .config import settings
from .speech import SpeechError
from .vision import VisionError

log = logging.getLogger("netra.voice")

IN_RATE = 16000       # what the phone sends
OUT_RATE = 24000      # what Sarvam bulbul:v3 produces
SNAP_WAIT_S = 1.5     # how long an answer waits for the phone's picture
SETTLE_S = 0.4        # after the turn ends, wait this long after the last transcript piece before answering...
SETTLE_MAX_S = 1.2    # ...but never longer than this: Deepgram's final transcript can trail smart-turn's decision
# Nothing said this long after they stopped talking: a short filler ("One moment.") so they know they were heard. Only for
# a slow answer (a busy or cold model): on the phone, ordinary answers took 3.6-4.8 s from the end of speech
# (19 answers, 2026-12-13), and at 2.5 s every one of them got a filler first. Lookups say the model's own line instead.
FILLER_AFTER_S = 5.5
# The languages Netra is for. Deepgram's "multi" is biased to English and Hindi with language hints (DEEPGRAM_LANGUAGE_HINTS:
# alone, the single word "data" came back as Malay), but it can still hear them as Telugu, Indonesian, … (written in that
# script): such a turn keeps their last real language and the model is told to trust the recording instead (the backstop).
SPOKEN_LANGS = ("en", "hi", "kn")
# Kannada left out for now (the user, 2026-12-13). Deepgram applies hints only with nova-3 + "multi" (deepgram-sdk >= 7.15).
DEEPGRAM_LANGUAGE_HINTS = ["en", "hi"]
# A voice failure re-says the lines not yet finished, if they were asked for this recently (older ones are stale).
SAY_AGAIN_WITHIN_S = 20.0
TURN_AUDIO_PREROLL_S = 0.5   # the turn's audio for the model starts this long before speech was noticed
TURN_AUDIO_MAX_S = 30.0
VAD_STOP_S = 0.2   # pipecat's recommended value with smart-turn, which decides the end of the turn itself (its p99 latencies assume 0.2)
# Commands that change the phone's mode ("trip_yes": the phone starts the route in walk mode). Not "guide_on": the
# phone resumes its own last mode, which its next state message reports.
MODE_AFTER_COMMAND = {"mode_walk": "walk", "mode_guide": "guide", "trip_yes": "walk", "guide_off": "paused"}
CONTEXT_KEYS = ("mode", "activity", "camera_facing", "route_offered", "navigating", "lat", "lon", "location_denied")

# What the phone must send with a websocket code failure / why the pipeline is off.
CLOSE_WRONG_CODE = 4401
CLOSE_UNAVAILABLE = 4404
PRIVATE_MESSAGE = "This Netra server is private. Enter the access code to use it."

Respond = Callable[..., Awaitable[dict]]
DecodeImage = Callable[[str, str], str | None]


def why_unavailable() -> str:
    """Empty when the streaming voice pipeline can run; otherwise a readable reason for the health check and the log."""
    if importlib.util.find_spec("pipecat") is None:
        return "pipecat isn't installed in backend/.venv (run `uv sync`)"
    if speech.stt_provider() != "deepgram":
        return f"streaming needs Deepgram listening; the server hears with {speech.stt_provider()!r}"
    if speech.tts_provider() not in ("sarvam", "mac"):
        return (f"streaming needs the Sarvam or the Mac voice; the server speaks with {speech.tts_provider()!r} "
                "(set NETRA_TTS_PROVIDER=sarvam with SARVAM_API_KEY, or NETRA_TTS_PROVIDER=mac)")
    return ""


def available() -> bool:
    return why_unavailable() == ""


def code_ok(sent: str) -> bool:
    """The access code check for websockets (the HTTP middleware doesn't see them)."""
    if not settings.netra_access_code:
        return True
    return hmac.compare_digest(sent.encode(), settings.netra_access_code.encode())


def is_spoken(body: dict) -> bool:
    """Whether the reply gets audio on the socket: a real answer, not a phone-side command or an ignored utterance."""
    return bool(body.get("reply")) and not body.get("command") and not body.get("ignored")


def needs_wake(mode: str, tapped: bool) -> bool:
    """Guidance paused: only "Netra, …" (or a tap) is for us."""
    return mode == "paused" and not tapped


def parse_message(data: str) -> dict | None:
    """A phone JSON message, or None (with a warning) when it isn't one."""
    try:
        msg = json.loads(data)
    except ValueError as e:
        log.warning("voice: the phone sent text that isn't JSON (%s): %r", e, data[:80])
        return None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        log.warning("voice: the phone sent a JSON message without a \"type\": %r", data[:80])
        return None
    return msg


class PhoneSerializer(FrameSerializer):
    """Raw PCM both ways, JSON for everything else: nothing for the phone to decode but Int16 samples."""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return bytes(frame.audio)
        if isinstance(frame, InterruptionFrame):
            return json.dumps({"type": "interrupt"})
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, (bytes, bytearray)):
            return InputAudioRawFrame(audio=bytes(data), num_channels=1, sample_rate=IN_RATE)
        msg = parse_message(data)
        return None if msg is None else InputTransportMessageFrame(message=msg)


class Brain(FrameProcessor):
    """Between speech-to-text and the voice: turns a finished utterance into Netra's answer with `respond()`.

    Sits in the pipeline after the user-turn processor: it sees the turn start/stop and the transcripts, asks the phone
    for a picture when the user starts talking, and sends the answer (JSON) and the reply (to TTS) when the turn ends.
    """

    def __init__(self, session_id: str, respond: Respond, decode_image: DecodeImage, listening: Listening | None = None,
                 **kwargs):
        super().__init__(name="netra-brain", **kwargs)
        self.session_id = session_id
        self.listening = listening   # its backup listener rescues a turn Deepgram lost (None: no backup)
        self.respond = respond
        self.decode_image = decode_image
        # Until the phone's first "state" message. "guide" is the safe guess: a scene question then goes to the model with the
        # picture, which works in any mode, instead of to the walk-mode detector the phone might not be running.
        self.ctx: dict = {"mode": "guide", "activity": "walk", "camera_facing": "environment", "route_offered": False,
                          "navigating": False, "lat": None, "lon": None, "location_denied": False}
        self.tapped = False
        self.words: list[str] = []
        self.lang = ""
        self.snap: asyncio.Future | None = None
        self.turn_ended_at = 0.0
        self.last_transcript_at = 0.0
        self.turn_no = 0          # counts their questions (turns)...
        self.said_in_turn = -1    # ...and the last one something was already said for (a filler or a progress line)
        self.settle: asyncio.Task | None = None
        self.good_lang = "en-IN"        # the last turn heard in one of SPOKEN_LANGS
        self.recent_audio = bytearray()  # the last TURN_AUDIO_PREROLL_S, always
        self.turn_audio: bytearray | None = None   # this turn's audio, from its start until it is answered
        self.unfinished: deque[tuple[str, str, float]] = deque()   # lines sent to the voice and not yet fully made

    # ---- frames
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self._keep_audio(frame.audio)
        elif isinstance(frame, UserStartedSpeakingFrame):
            await self._turn_started()
        elif isinstance(frame, InterimTranscriptionFrame):
            if frame.text.strip():
                await self.send({"type": "interim", "text": frame.text})
        elif isinstance(frame, TranscriptionFrame):
            self._heard(frame)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._turn_stopped()
        elif isinstance(frame, InputTransportMessageFrame):
            await self.on_message(frame.message)
        elif isinstance(frame, InterruptionFrame):
            self.unfinished.clear()   # they cut it off: those lines are not to be said again
        await self.push_frame(frame, direction)

    async def _turn_started(self):
        # Still waiting for Deepgram's last piece: they carried on talking, so it's one question (keep the words). An answer
        # already being worked on is never cancelled here: Deepgram's late final piece can start a "turn" with no new
        # speech, and cancelling then lost a route "yes" on the phone (2026-12-13 14:08).
        carried_on = bool(self.settle and not self.settle.done())
        if carried_on:
            await self.cancel_task(self.settle)
        self.settle = None
        if not carried_on:
            self.words = []
            self.turn_audio = bytearray(self.recent_audio)
        self.turn_no += 1
        self.snap = asyncio.get_running_loop().create_future()
        await self.send({"type": "snap"}, urgent=True)
        await self.send({"type": "turn", "state": "started"})

    def _keep_audio(self, pcm: bytes):
        """The model listens to the turn too (misheard words, a "yes" in the wrong script): keep it, with a little before."""
        preroll = int(TURN_AUDIO_PREROLL_S * IN_RATE) * 2
        self.recent_audio.extend(pcm)
        del self.recent_audio[:-preroll]
        if self.turn_audio is not None and len(self.turn_audio) < int(TURN_AUDIO_MAX_S * IN_RATE) * 2:
            self.turn_audio.extend(pcm)

    def _turn_wav(self) -> bytes | None:
        """This turn's audio as a 16 kHz mono WAV (None when there's under 0.3 s of it), and stop keeping it."""
        pcm, self.turn_audio = self.turn_audio, None
        if not pcm or len(pcm) < int(0.3 * IN_RATE) * 2:
            return None
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(IN_RATE)
            w.writeframes(bytes(pcm))
        return out.getvalue()

    def _heard(self, frame: TranscriptionFrame):
        if frame.text.strip():
            self.words.append(frame.text.strip())
            self.last_transcript_at = time.perf_counter()
        if frame.language is not None:
            self.lang = speech.to_bcp47(str(getattr(frame.language, "value", frame.language)))

    async def _turn_stopped(self):
        self.turn_ended_at = time.perf_counter()
        await self.send({"type": "turn", "state": "stopped"})
        if self.settle and not self.settle.done():
            await self.cancel_task(self.settle)
        self.settle = self.create_task(self._settle_then_answer(), name="settle")

    async def _settle_then_answer(self):
        """Deepgram's final piece can arrive after smart-turn ends the turn: give it a moment, but not long."""
        deadline = self.turn_ended_at + SETTLE_MAX_S
        while True:
            since = time.perf_counter() - max(self.last_transcript_at, self.turn_ended_at)
            if since >= SETTLE_S or time.perf_counter() >= deadline:
                break
            await asyncio.sleep(min(SETTLE_S - since, deadline - time.perf_counter(), 0.1))
        question, self.words = " ".join(self.words), []
        wav = self._turn_wav()
        if not question and wav and self.listening is not None and (why := self.listening.trouble()):
            question, self.lang = await self.listening.rescue(wav, why)
        if not question:
            log.info("voice session=%s: the turn ended with no words heard", self.session_id[:8])
            return
        lang, heard_as = self.lang, ""
        if (lang or "en").split("-")[0].lower() not in SPOKEN_LANGS:
            heard_as, lang = lang, self.good_lang   # Telugu / Indonesian / …: misheard; keep their language
        elif lang:
            self.good_lang = lang
        log.info("voice session=%s heard %r (%s, mode %s, route offered %s)", self.session_id[:8], question[:120],
                 f"{heard_as} -> {lang}" if heard_as else lang, self.ctx.get("mode"), bool(self.ctx.get("route_offered")))
        # Its own task: this settle task can be cancelled by a new turn, the answer from here on must not be.
        self.create_task(self.answer(question, lang, self.snap, {"turn": True, "wav": wav, "heard_as": heard_as}),
                         name="answer")

    # ---- messages from the phone
    async def on_message(self, msg: dict):
        kind = msg.get("type")
        if kind == "snap":
            self._update_context(msg)
            if self.snap is not None and not self.snap.done():
                self.snap.set_result((msg.get("image") or "", msg.get("thumb") or ""))
        elif kind == "ask":
            self._update_context(msg)
            text = str(msg.get("text") or "").strip()
            if not text:
                await self.send({"type": "error", "message": "Netra got an empty typed question. Type something to ask."})
                return
            snap: asyncio.Future = asyncio.get_running_loop().create_future()
            snap.set_result((msg.get("image") or "", msg.get("thumb") or ""))
            self.create_task(self.answer(text, str(msg.get("language") or ""), snap,
                                         {"skip_commands": bool(msg.get("skip_commands"))}), name="ask")
        elif kind == "tap":
            self.tapped = True
        elif kind == "stop":
            self.unfinished.clear()
            await self.broadcast_interruption()
        elif kind == "state":
            self._update_context(msg)
        else:
            log.warning("voice session=%s: unknown message type %r from the phone; ignored", self.session_id[:8], kind)

    def _update_context(self, msg: dict):
        for k in CONTEXT_KEYS:
            if k in msg:
                self.ctx[k] = msg[k]
        if "tapped" in msg:
            self.tapped = bool(msg["tapped"]) or self.tapped

    # ---- the answer
    async def answer(self, question: str, lang: str, snap: asyncio.Future | None, extra: dict):
        t_start = time.perf_counter()
        image = thumb = ""
        # "nearest pharmacy" is a map search: the picture is never used, so don't wait up to SNAP_WAIT_S for it
        if snap is not None and not assistant.quick_trip(question, lang):
            try:
                image, thumb = await asyncio.wait_for(asyncio.shield(snap), SNAP_WAIT_S)
            except asyncio.TimeoutError:
                log.warning("voice session=%s: the phone sent no picture within %.1f s; answering %r without one",
                            self.session_id[:8], SNAP_WAIT_S, question[:60])
        ctx = dict(self.ctx)
        tapped, self.tapped = self.tapped, False
        lat, lon = ctx.get("lat"), ctx.get("lon")
        t_respond = time.perf_counter()
        # a spoken question: count from when they stopped talking; a typed one or the re-ask with the location: from now
        since_turn = time.perf_counter() - self.turn_ended_at if extra.get("turn") and self.turn_ended_at else 0.0
        filler = asyncio.create_task(self._filler_later(max(0.0, FILLER_AFTER_S - since_turn), lang))
        try:
            frame = self.decode_image(image, "camera picture")
            thumb_b64 = self.decode_image(thumb, "thumbnail")
            body = await self.respond(
                self.session_id, question, lang, frame=frame, thumb_b64=thumb_b64,
                camera_facing=ctx.get("camera_facing") or "environment", mode=ctx.get("mode") or "guide",
                lat=None if lat is None else float(lat), lon=None if lon is None else float(lon),
                location_denied=bool(ctx.get("location_denied")), route_offered=bool(ctx.get("route_offered")),
                navigating=bool(ctx.get("navigating")), activity=ctx.get("activity") or "walk",
                skip_commands=bool(extra.get("skip_commands")), require_wake=needs_wake(ctx.get("mode") or "guide", tapped),
                wav=extra.get("wav"), heard_as=extra.get("heard_as") or "",
                want_audio=False, progress=self.progress)
        except (VisionError, SpeechError) as e:
            log.warning("voice session=%s: answering %r failed: %s", self.session_id[:8], question[:80], e.message)
            await self.send({"type": "error", "message": e.message})
            return
        except (TypeError, ValueError) as e:
            log.exception("voice session=%s: bad context from the phone for %r (%s)", self.session_id[:8], question[:80], ctx)
            await self.send({"type": "error", "message": "Netra's server couldn't read what the phone sent with that question. Reload the page and ask again."})
            return
        finally:
            filler.cancel()
            await asyncio.gather(filler, return_exceptions=True)
        respond_ms = int((time.perf_counter() - t_respond) * 1000)
        spoken = is_spoken(body)
        reply, reply_lang = body.get("reply") or "", body.get("reply_language") or "en-IN"
        if (body.get("action") or {}).get("type") == "route_offer":
            # The phone tells us this too, but only with its next picture, which can come late: "yes" must still start it.
            self.ctx["route_offered"] = True
        # The phone switches too, but its state message can come after the next question: keep the mode in step now.
        if new_mode := body.get("switch_mode") or MODE_AFTER_COMMAND.get(body.get("command")):
            self.ctx["mode"] = new_mode
        # Not spoken (need_location, a command): skip the queue behind any filler still being voiced, or the phone would
        # start its GPS only after "Okay, let me look this up for you." was fully made (2.4 s, measured 2026-12-13).
        await self.send({"type": "answer", **body, "spoken": spoken}, urgent=not spoken)
        if spoken:
            await self.say(reply, reply_lang)
        since_turn = int((time.perf_counter() - self.turn_ended_at) * 1000) if self.turn_ended_at else None
        log.info("voice session=%s question=%r reply=%r command=%s spoken=%s turn_end_to_reply_ms=%s respond_ms=%d wait_ms=%d",
                 self.session_id[:8], question[:120], reply[:160], body.get("command"), spoken, since_turn, respond_ms,
                 int((t_respond - t_start) * 1000))

    async def progress(self, text: str, lang: str, optional: bool = False):
        """Say a short line now, while the answer is still being found (respond() and plan_trip() call this).
        optional: skip it if something was already said for this question."""
        if optional and self.said_in_turn == self.turn_no:
            return
        self.said_in_turn = self.turn_no
        await self.send({"type": "progress", "text": text, "language": lang})
        await self.say(text, lang)

    async def _filler_later(self, delay: float, lang: str):
        await asyncio.sleep(delay)
        short = (lang or "en").split("-")[0]
        short = short if short in assistant.LANGS else "en"
        await self.progress(assistant.filler("wait", short), f"{short}-IN", optional=True)

    async def say(self, text: str, lang: str):
        try:
            language = Language(lang)
        except ValueError:
            log.warning("voice session=%s: unknown reply language %r; speaking it as en-IN", self.session_id[:8], lang)
            language = Language.EN_IN
        self.unfinished.append((text, lang, time.perf_counter()))
        await self.push_frame(TTSUpdateSettingsFrame(delta=TTSSettings(language=language)))   # Sarvam's or the Mac's voice
        await self.push_frame(TTSSpeakFrame(text))

    def line_done(self):
        """The voice finished a line (LineWatch): lines are made in the order they were sent."""
        if self.unfinished:
            self.unfinished.popleft()

    async def say_again(self, why: str):
        """The voice failed over (VoiceFailover): the new one says the lines the old one hadn't finished."""
        now = time.perf_counter()
        lines = [(text, lang) for text, lang, at in self.unfinished if now - at <= SAY_AGAIN_WITHIN_S]
        self.unfinished.clear()
        log.warning("voice session=%s: %s; saying %d unfinished line(s) again: %s", self.session_id[:8], why, len(lines),
                    [text[:60] for text, _ in lines])
        for text, lang in lines:
            await self.say(text, lang)

    async def send(self, message: dict, urgent: bool = False):
        frame = OutputTransportMessageUrgentFrame(message=message) if urgent else OutputTransportMessageFrame(message=message)
        await self.push_frame(frame)


def make_tts() -> tuple[MacSayTTSService | SarvamTTSService, str]:
    """The pipeline's voice, and its name for the log: the Mac's own voices (free; while Sarvam is out of credit) or Sarvam."""
    if speech.tts_provider() == "mac":
        return MacSayTTSService(language=Language.EN_IN), "the Mac's voices"
    # Sarvam over its websocket: audio arrives in chunks as it is made (REST waited ~1 s for the whole clip, measured 2026-12-13).
    return SarvamTTSService(api_key=settings.sarvam_api_key, settings=SarvamTTSService.Settings(
        model=settings.sarvam_tts_model, voice=settings.sarvam_tts_speaker, language=Language.EN_IN,
        pace=settings.sarvam_tts_pace)), f"sarvam {settings.sarvam_tts_model}/{settings.sarvam_tts_speaker}"


def make_listening(session_id: str, names: list[str]) -> Listening:
    """Deepgram (biased to English and Hindi, with the local names), and Sarvam's streaming listener as its backup when
    there is a Sarvam key."""
    stt_settings = WatchedDeepgramSTT.Settings(model="nova-3", language="multi", smart_format=True, interim_results=True,
                                               language_hint=DEEPGRAM_LANGUAGE_HINTS, **({"keyterm": names} if names else {}))
    deepgram = WatchedDeepgramSTT(api_key=settings.deepgram_api_key, settings=stt_settings)
    sarvam = None
    if settings.sarvam_api_key:
        # saaras:v4 takes at most 50 key terms of 64 characters each
        sarvam = StandbySarvamSTT(api_key=settings.sarvam_api_key, keyterms=[n[:64] for n in names[:50]] or None,
                                  settings=StandbySarvamSTT.Settings(model=settings.sarvam_stt_model))
    return Listening(session_id, deepgram, sarvam)


async def run(websocket: WebSocket, session_id: str, respond: Respond, decode_image: DecodeImage, keyterms: list[str]) -> None:
    """Run the pipeline for one accepted websocket until the phone goes away."""
    t0 = time.perf_counter()
    transport = FastAPIWebsocketTransport(websocket, FastAPIWebsocketParams(
        audio_in_enabled=True, audio_out_enabled=True, serializer=PhoneSerializer(), session_timeout=None))
    names = speech.fit_names(keyterms)
    listening = make_listening(session_id, names)
    brain = Brain(session_id, respond, decode_image, listening=listening)
    tts, voice_name = make_tts()
    voice = tts
    if isinstance(tts, SarvamTTSService) and mac_voice_ready():
        voice = ServiceSwitcher(services=[tts, MacSayTTSService(language=Language.EN_IN)], strategy_type=VoiceFailover)

        @voice.strategy.event_handler("on_service_switched")
        async def on_voice_switched(_strategy, _service):
            await brain.say_again("Sarvam's voice failed; the Mac's voice takes over for the rest of this session")

        voice_name += ", the Mac's voices as backup"
    pipeline = Pipeline([
        transport.input(),
        VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=VAD_STOP_S))),
        listening.processor,
        UserTurnProcessor(),
        brain,
        voice,
        LineWatch(brain.line_done),
        transport.output(),
    ])
    task = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=OUT_RATE),
                          idle_timeout_secs=None, enable_rtvi=False)   # no RTVI chatter on the phone's socket

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        log.info("voice session=%s: the phone disconnected after %.0f s", session_id[:8], time.perf_counter() - t0)
        await task.cancel(reason="the phone disconnected")

    log.info("voice session=%s: pipeline started (deepgram nova-3 multi %s, %d keyterms%s; %s)", session_id[:8],
             "+".join(DEEPGRAM_LANGUAGE_HINTS), len(names),
             ", Sarvam listening as backup" if listening.sarvam is not None else ", no backup listener", voice_name)
    try:
        await PipelineRunner(handle_sigint=False).run(task)
    finally:
        log.info("voice session=%s: pipeline ended after %.0f s", session_id[:8], time.perf_counter() - t0)

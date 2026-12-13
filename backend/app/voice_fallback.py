"""Backups for the streaming voice pipeline (voice.py): when Deepgram stops listening or Sarvam stops speaking in the
middle of a session, that session moves to a second service and carries on (the user's rule, 2026-12-13: every part,
listening, voice, model, has at least one fallback).

- Listening: Deepgram -> Sarvam's streaming listener (saaras:v4), through pipecat's ServiceSwitcher. Deepgram gives up
  by itself on a rejected key (4xx) or a connection that keeps dropping; a connection that just goes quiet is caught by
  the Brain: a turn with speech, no words, and nothing from Deepgram for DEEPGRAM_QUIET_S. That turn's recording is then
  transcribed by Sarvam's REST listener, so the question isn't lost either.
- Voice: Sarvam -> the Mac's own `say` voices, on Sarvam's first error (no credit, a 5xx, a socket that won't stay up):
  the lines it hadn't finished are said again by the Mac (voice.Brain.say_again).

Neither switches back within the session; a new session (reloading the page) starts on the first service again.
"""

import logging
import shutil
import time

from pipecat.frames.frames import ErrorFrame, Frame, ManuallySwitchServiceFrame, TTSStoppedFrame
from pipecat.pipeline.service_switcher import ServiceSwitcher, ServiceSwitcherStrategyFailover
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.utils.errors import ErrorCategory

from . import speech
from .config import settings
from .speech import SpeechError

log = logging.getLogger("netra.voice")

# Deepgram answers every second or so while audio streams in (interim results, empty ones for noise): a turn with speech
# and nothing from it for this long means the connection has silently died.
DEEPGRAM_QUIET_S = 4.0
# Listening errors worth leaving Deepgram for at once; anything else (one dropped connection) it reconnects from by itself
# and is left only once it gives up (is_usable False).
LISTENING_LEAVE_ON = frozenset({ErrorCategory.QUOTA, ErrorCategory.AUTHENTICATION, ErrorCategory.AUTHORIZATION})


class FirstServiceFailover(ServiceSwitcherStrategyFailover):
    """Leaves the first (preferred) service for the next usable one when `should_leave` says so; never goes back."""

    def should_leave(self, error: ErrorFrame) -> bool:
        return not (error.processor or self._active_service).is_usable

    async def handle_error(self, error: ErrorFrame) -> FrameProcessor | None:
        failed = error.processor or self._active_service
        if failed is not self._services[0] or self._active_service is not self._services[0]:
            return None
        if not self.should_leave(error):
            return None
        for candidate in self._services[1:]:
            if candidate.is_usable:
                return await self._set_active_if_available(candidate)
        log.error("%s failed (%s) and no backup can take over; the session carries on without it", failed.name, error.error)
        return None


class ListeningFailover(FirstServiceFailover):
    def should_leave(self, error: ErrorFrame) -> bool:
        return super().should_leave(error) or error.category in LISTENING_LEAVE_ON


class VoiceFailover(FirstServiceFailover):
    def should_leave(self, error: ErrorFrame) -> bool:
        return True   # any voice error: the line it was making is lost, and the Mac's voice is always there


class WatchedDeepgramSTT(DeepgramSTTService):
    """Deepgram that notes when it last sent anything, so a dead connection can be told from a quiet room."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_reply_at = time.perf_counter()

    async def _on_message(self, message):
        self.last_reply_at = time.perf_counter()
        await super()._on_message(message)


class StandbySarvamSTT(SarvamSTTService):
    """Sarvam's streaming listener, connected only once it takes over (a standby socket left idle would be closed, and
    this service doesn't reconnect by itself)."""

    async def setup(self, setup: FrameProcessorSetup):
        await super(SarvamSTTService, self).setup(setup)   # SarvamSTTService.setup would connect now

    @property
    def connected(self) -> bool:
        return self._socket_client is not None

    async def take_over(self):
        if not self.connected:
            await self._connect()


class LineWatch(FrameProcessor):
    """After the voice: tells the Brain each time a line has been fully made, so a voice failure re-says only the rest."""

    def __init__(self, on_line_done, **kwargs):
        super().__init__(name="netra-line-watch", **kwargs)
        self.on_line_done = on_line_done

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSStoppedFrame) and direction == FrameDirection.DOWNSTREAM:
            self.on_line_done()
        await self.push_frame(frame, direction)


def mac_voice_ready() -> bool:
    return shutil.which("say") is not None


class Listening:
    """The session's listeners: Deepgram first, Sarvam's streaming listener as its backup (when SARVAM_API_KEY is set)."""

    def __init__(self, session_id: str, deepgram: WatchedDeepgramSTT, sarvam: StandbySarvamSTT | None):
        self.session_id = session_id
        self.deepgram = deepgram
        self.sarvam = sarvam
        self.switcher: ServiceSwitcher | None = None
        if sarvam is not None:
            self.switcher = ServiceSwitcher(services=[deepgram, sarvam], strategy_type=ListeningFailover)
            self.switcher.strategy.add_event_handler("on_service_switched", self._switched)

    @property
    def processor(self) -> FrameProcessor:
        return self.switcher or self.deepgram

    @property
    def on_backup(self) -> bool:
        return self.switcher is not None and self.switcher.strategy.active_service is self.sarvam

    async def _switched(self, _strategy, service):
        log.warning("voice session=%s: Deepgram stopped listening; Sarvam's listener (%s) takes over for the rest of "
                    "this session", self.session_id[:8], settings.sarvam_stt_model)
        t = time.perf_counter()
        await service.take_over()
        if service.connected:
            log.info("voice session=%s: Sarvam's listener connected in %d ms", self.session_id[:8],
                     int((time.perf_counter() - t) * 1000))
        else:
            log.error("voice session=%s: Sarvam's listener couldn't connect either; each question will be transcribed "
                      "from its recording instead (slower). Check SARVAM_API_KEY and the network.", self.session_id[:8])

    def trouble(self) -> str:
        """Why the live listener can't be trusted for the turn that just ended with no words ("" = it's fine: the room
        was just noisy)."""
        if self.sarvam is None:
            return ""
        if self.on_backup:
            return "" if self.sarvam.connected else "Sarvam's streaming listener isn't connected"
        if not self.deepgram.is_usable:
            return "Deepgram gave up"
        quiet = time.perf_counter() - self.deepgram.last_reply_at
        return f"Deepgram has sent nothing for {quiet:.0f} s" if quiet > DEEPGRAM_QUIET_S else ""

    async def rescue(self, wav: bytes, why: str) -> tuple[str, str]:
        """Transcribe a turn the live listener lost (Sarvam REST), and move the session off the broken listener."""
        t = time.perf_counter()
        try:
            text, lang = await speech.transcribe_sarvam(wav)
        except SpeechError as e:
            log.warning("voice session=%s: %s, and Sarvam couldn't transcribe the turn's recording either: %s",
                        self.session_id[:8], why, e.message)
            text, lang = "", ""
        else:
            log.warning("voice session=%s: %s; Sarvam transcribed the turn's recording in %d ms: %r", self.session_id[:8],
                        why, int((time.perf_counter() - t) * 1000), text[:120])
        if self.switcher is not None and not self.on_backup:
            await self.switcher.queue_frame(ManuallySwitchServiceFrame(service=self.sarvam))
        elif self.on_backup:
            await self.sarvam.take_over()   # its socket dropped: try once more for the next turn
        return text, lang

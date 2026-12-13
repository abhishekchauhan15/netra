"""The voice pipeline's backups (voice_fallback.py): Deepgram -> Sarvam listening, Sarvam -> the Mac's voice."""

import asyncio
import time

import pytest
from pipecat.frames.frames import ErrorFrame, InterruptionFrame, ManuallySwitchServiceFrame, TTSSpeakFrame
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.errors import ErrorCategory

from app import speech, voice, voice_fallback
from app.config import settings
from app.speech import SpeechError
from app.voice_fallback import Listening, ListeningFailover, VoiceFailover


class FakeService(FrameProcessor):
    """A stand-in service: no pipeline, so frames queued to it are just kept."""

    def __init__(self, name):
        super().__init__(name=name)
        self.queued = []
        self.connected = False
        self.last_reply_at = time.perf_counter()

    async def queue_frame(self, frame, direction=FrameDirection.DOWNSTREAM, callback=None):
        self.queued.append(frame)

    async def take_over(self):
        self.connected = True


def error(service, category=ErrorCategory.UNKNOWN, msg="TTS Error: Credits exhausted."):
    return ErrorFrame(error=msg, processor=service, category=category)


# ---------------------------------------------------------------- the voice: Sarvam -> the Mac
def test_any_sarvam_voice_error_moves_the_session_to_the_mac_voice_for_good():
    async def run():
        sarvam, mac = FakeService("sarvam"), FakeService("mac")
        switcher = ServiceSwitcher(services=[sarvam, mac], strategy_type=VoiceFailover)
        switched = []
        switcher.strategy.add_event_handler("on_service_switched", lambda _s, svc: switched.append(svc.name))
        # a credit error Sarvam itself would carry on through (it is still "usable"): the line is lost, so leave at once
        assert sarvam.is_usable
        assert await switcher.strategy.handle_error(error(sarvam)) is mac
        await asyncio.sleep(0)   # the event handler runs as a task
        assert switcher.strategy.active_service is mac and switched == ["mac"]
        # the Mac failing too never sends it back to a dead Sarvam, and late errors from Sarvam change nothing
        assert await switcher.strategy.handle_error(error(mac, msg="say failed")) is None
        assert await switcher.strategy.handle_error(error(sarvam)) is None
        assert switcher.strategy.active_service is mac
    asyncio.run(run())


def collecting_brain():
    brain = voice.Brain("sess-1234", None, lambda b64, what: None)
    frames = []

    async def push(frame, direction=None):
        frames.append(frame)
    brain.push_frame = push
    return brain, frames


def spoken(frames):
    return [f.text for f in frames if isinstance(f, TTSSpeakFrame)]


def test_a_voice_failure_says_again_only_the_lines_not_yet_finished():
    async def run():
        brain, frames = collecting_brain()
        await brain.say("Okay, let me look.", "en-IN")
        await brain.say("A table is ahead of you.", "en-IN")
        brain.line_done()   # the first line was fully made before the voice failed
        frames.clear()
        await brain.say_again("Sarvam's voice failed")
        assert spoken(frames) == ["A table is ahead of you."]
        # said again on the new voice, so it is waiting to be finished there too
        assert [t for t, _, _ in brain.unfinished] == ["A table is ahead of you."]
    asyncio.run(run())


def test_lines_they_cut_off_or_that_are_stale_are_not_said_again(monkeypatch):
    async def base_process_frame(self, frame, direction):   # pipecat's own interruption handling needs a running pipeline
        return None
    monkeypatch.setattr(FrameProcessor, "process_frame", base_process_frame)

    async def run():
        brain, frames = collecting_brain()
        await brain.say("A long answer.", "en-IN")
        await brain.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await brain.say("Old line.", "hi-IN")
        brain.unfinished[0] = ("Old line.", "hi-IN", time.perf_counter() - voice.SAY_AGAIN_WITHIN_S - 1)
        frames.clear()
        await brain.say_again("Sarvam's voice failed")
        assert spoken(frames) == []
    asyncio.run(run())


# ---------------------------------------------------------------- listening: Deepgram -> Sarvam
def test_deepgram_is_left_on_a_rejected_key_or_no_credit_but_not_on_one_dropped_connection():
    async def run():
        for category, leaves in [(ErrorCategory.CONNECTIVITY, False), (ErrorCategory.SERVER, False),
                                 (ErrorCategory.QUOTA, True), (ErrorCategory.AUTHENTICATION, True)]:
            deepgram, sarvam = FakeService("deepgram"), FakeService("sarvam")
            switcher = ServiceSwitcher(services=[deepgram, sarvam], strategy_type=ListeningFailover)
            got = await switcher.strategy.handle_error(error(deepgram, category, "connection error"))
            assert (got is sarvam) == leaves, category
        # Deepgram giving up by itself (it marks itself unusable after repeated drops) is always left
        deepgram, sarvam = FakeService("deepgram"), FakeService("sarvam")
        switcher = ServiceSwitcher(services=[deepgram, sarvam], strategy_type=ListeningFailover)
        await deepgram.set_usable(False)
        assert await switcher.strategy.handle_error(error(deepgram, msg="failed to stay up")) is sarvam
    asyncio.run(run())


def test_the_backup_listener_connects_when_it_takes_over():
    async def run():
        deepgram, sarvam = FakeService("deepgram"), FakeService("sarvam")
        listening = Listening("sess-1234", deepgram, sarvam)
        assert listening.processor is listening.switcher and not listening.on_backup
        await listening.switcher.strategy.handle_error(error(deepgram, ErrorCategory.AUTHENTICATION))
        await asyncio.sleep(0.01)
        assert listening.on_backup and sarvam.connected
    asyncio.run(run())


def test_listening_trouble_tells_a_dead_deepgram_from_a_noisy_room():
    deepgram, sarvam = FakeService("deepgram"), FakeService("sarvam")
    listening = Listening("sess-1234", deepgram, sarvam)
    assert listening.trouble() == ""   # Deepgram answered just now: no words means just noise
    deepgram.last_reply_at -= voice_fallback.DEEPGRAM_QUIET_S + 5
    assert "Deepgram has sent nothing" in listening.trouble()
    assert Listening("sess-1234", FakeService("deepgram"), None).trouble() == ""   # no backup: nothing to do


def turn_with_no_words(brain):
    brain.create_task = lambda coro, name=None: asyncio.get_running_loop().create_task(coro)   # no pipecat runner here
    brain.turn_audio = bytearray(b"\x01\x00" * 16000)   # one second of speech
    brain.words, brain.lang = [], ""
    brain.turn_ended_at = brain.last_transcript_at = 0.0


def test_a_turn_deepgram_lost_is_transcribed_by_sarvam_answered_and_listening_moves(monkeypatch):
    got = {}

    async def respond(session_id, question, language, **kw):
        got.update(question=question, language=language)
        return {"reply": "ok", "reply_language": language}

    async def sarvam_stt(wav):
        assert wav[:4] == b"RIFF"
        return "what is in front of me", "hi-IN"
    monkeypatch.setattr(speech, "transcribe_sarvam", sarvam_stt)

    async def run():
        deepgram, sarvam = FakeService("deepgram"), FakeService("sarvam")
        deepgram.last_reply_at -= 60   # silently dead
        listening = Listening("sess-1234", deepgram, sarvam)
        queued = []

        async def queue(frame, direction=FrameDirection.DOWNSTREAM, callback=None):
            queued.append(frame)
        listening.switcher.queue_frame = queue
        brain, _ = collecting_brain()
        brain.respond, brain.listening = respond, listening

        async def no_speech(*a, **kw):
            return None
        brain.say = no_speech
        turn_with_no_words(brain)
        await brain._settle_then_answer()
        await asyncio.sleep(0.05)
        assert got == {"question": "what is in front of me", "language": "hi-IN"}
        assert isinstance(queued[0], ManuallySwitchServiceFrame) and queued[0].service is sarvam
    asyncio.run(run())


def test_a_noisy_turn_with_healthy_deepgram_is_not_sent_to_sarvam(monkeypatch):
    async def sarvam_stt(wav):
        raise AssertionError("a noisy turn must not cost a Sarvam call")
    monkeypatch.setattr(speech, "transcribe_sarvam", sarvam_stt)

    async def run():
        brain, _ = collecting_brain()
        brain.listening = Listening("sess-1234", FakeService("deepgram"), FakeService("sarvam"))
        turn_with_no_words(brain)
        await brain._settle_then_answer()   # "the turn ended with no words heard", nothing else
    asyncio.run(run())


def test_sarvam_failing_to_transcribe_too_is_logged_and_the_turn_dropped(monkeypatch, caplog):
    async def sarvam_stt(wav):
        raise SpeechError("Netra couldn't hear you: the speech service is unreachable. Try again.", 503)
    monkeypatch.setattr(speech, "transcribe_sarvam", sarvam_stt)

    async def run():
        deepgram = FakeService("deepgram")
        await deepgram.set_usable(False)
        listening = Listening("sess-1234", deepgram, FakeService("sarvam"))

        async def queue(frame, direction=FrameDirection.DOWNSTREAM, callback=None):
            pass
        listening.switcher.queue_frame = queue
        return await listening.rescue(b"RIFF....", "Deepgram gave up")
    assert asyncio.run(run()) == ("", "")
    assert "Sarvam couldn't transcribe the turn's recording either" in caplog.text


# ---------------------------------------------------------------- what the session is built with
@pytest.mark.parametrize("sarvam_key,backup", [("k", True), ("", False)])
def test_deepgram_is_hinted_english_and_hindi_and_sarvam_backs_it_up_when_there_is_a_key(monkeypatch, sarvam_key, backup):
    monkeypatch.setattr(settings, "sarvam_api_key", sarvam_key)
    listening = voice.make_listening("sess-1234", ["MG Road"])
    kwargs = listening.deepgram._build_connect_kwargs()
    assert kwargs["language_hint"] == ["en", "hi"] and kwargs["language"] == "multi" and kwargs["model"] == "nova-3"
    assert kwargs["keyterm"] == ["MG Road"]
    assert (listening.sarvam is not None) == backup and (listening.switcher is not None) == backup
    if backup:
        assert not listening.sarvam.connected   # the standby connects only when it takes over

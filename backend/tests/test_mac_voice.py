"""The Mac `say` voice in the streaming pipeline (app/mac_voice.py)."""

import asyncio
import logging
import wave
from pathlib import Path

import pytest
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.transcriptions.language import Language

from app import mac_voice, speech, voice
from app.config import settings


class FakeSay:
    """Stands in for asyncio.create_subprocess_exec("say", ...): writes a WAV of `seconds` silence to the -o path."""

    def __init__(self, seconds=0.5, returncode=0, stderr=b"", hang=False):
        self.seconds, self.returncode, self.stderr, self.hang, self.calls = seconds, returncode, stderr, hang, []

    async def __call__(self, *args, **kw):
        self.calls.append(args)
        out = Path(args[args.index("-o") + 1])
        rate = int(next(a for a in args if a.startswith("--data-format=")).split("@")[1])
        fake = self

        class Proc:
            returncode = fake.returncode

            async def communicate(self, data):
                fake.text = data.decode()
                if fake.hang:
                    await asyncio.sleep(3600)
                if fake.returncode == 0:
                    with wave.open(str(out), "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(rate)
                        w.writeframes(b"\x00\x00" * int(rate * fake.seconds))
                return b"", fake.stderr

            def kill(self):
                pass

            async def wait(self):
                return -9
        return Proc()


def _run(service, text):
    async def collect():
        return [f async for f in service.run_tts(text, "ctx-1")]
    return asyncio.run(collect())


@pytest.mark.parametrize("language,voice_name", [(Language.EN_IN, "Rishi"), (Language.HI_IN, "Lekha"), (Language.KN_IN, "Soumya")])
def test_says_each_language_in_its_voice_as_24_khz_pcm(monkeypatch, language, voice_name):
    say = FakeSay(seconds=0.5)
    monkeypatch.setattr(mac_voice.asyncio, "create_subprocess_exec", say)
    service = mac_voice.MacSayTTSService()
    asyncio.run(service._update_settings(TTSSettings(language=language)))   # what Brain.say sends before each line
    frames = _run(service, "Guide mode. [[rate 500]] Ask me anything.")
    audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert say.calls[0][:3] == ("say", "-v", voice_name) and "--data-format=LEI16@24000" in say.calls[0]
    assert "[[" not in say.text   # no `say` commands from the text
    assert audio and all(f.sample_rate == 24000 and f.num_channels == 1 for f in audio)
    assert sum(len(f.audio) for f in audio) == 24000 * 2 // 2   # 0.5 s of 16-bit samples, nothing lost in chunking


def test_a_language_without_a_mac_voice_is_read_in_english(monkeypatch):
    say = FakeSay()
    monkeypatch.setattr(mac_voice.asyncio, "create_subprocess_exec", say)
    service = mac_voice.MacSayTTSService()
    asyncio.run(service._update_settings(TTSSettings(language=Language.FR_FR)))
    _run(service, "Bonjour")
    assert say.calls[0][2] == "Rishi"


def test_a_say_failure_is_readable_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(mac_voice.asyncio, "create_subprocess_exec", FakeSay(returncode=1, stderr=b"Voice `Soumya' not found."))
    service = mac_voice.MacSayTTSService(language=Language.KN_IN)
    with caplog.at_level(logging.ERROR, logger="netra.voice"):
        frames = _run(service, "ನಮಸ್ಕಾರ")
    errors = [f for f in frames if isinstance(f, ErrorFrame)]
    assert len(errors) == 1 and "Soumya voice failed" in errors[0].error and "Manage voices" in errors[0].error
    assert not [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert "Mac voice Soumya (kn) couldn't say" in caplog.text


def test_a_stuck_say_times_out_readably(monkeypatch):
    monkeypatch.setattr(mac_voice, "SAY_TIMEOUT_S", 0.05)
    monkeypatch.setattr(mac_voice.asyncio, "create_subprocess_exec", FakeSay(hang=True))
    frames = _run(mac_voice.MacSayTTSService(), "Hello")
    assert "took over 0.05 s" in [f for f in frames if isinstance(f, ErrorFrame)][0].error


def test_streaming_runs_with_the_mac_voice(monkeypatch):
    monkeypatch.setattr(settings, "deepgram_api_key", "k")
    monkeypatch.setattr(settings, "netra_speech_provider", "deepgram_elevenlabs")
    monkeypatch.setattr(settings, "netra_tts_provider", "mac")
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/say")
    assert voice.why_unavailable() == "" and voice.available()
    tts, name = voice.make_tts()
    assert isinstance(tts, mac_voice.MacSayTTSService) and name == "the Mac's voices"


def test_sarvam_is_still_used_when_it_is_the_voice(monkeypatch):
    monkeypatch.setattr(settings, "netra_tts_provider", "sarvam")
    monkeypatch.setattr(settings, "sarvam_api_key", "k")
    tts, name = voice.make_tts()
    assert type(tts).__name__ == "SarvamTTSService" and name.startswith("sarvam ")


@pytest.mark.skipif(not speech.shutil.which("say"), reason="needs macOS `say`")
def test_the_real_say_makes_24_khz_audio():
    pcm, rate = asyncio.run(mac_voice.say_pcm("Walk mode.", "Rishi", 24000))
    assert rate == 24000 and len(pcm) > 24000   # more than half a second of 16-bit audio

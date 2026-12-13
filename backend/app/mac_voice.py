"""The Mac's own voices (`say`) as a Pipecat TTS service, so the streaming voice pipeline runs without a paid voice.

Free and offline: Rishi (English), Lekha (Hindi), Soumya (Kannada), ... (speech.MAC_VOICES); a line takes ~0.5-1 s to
make on this Mac (measured 2026-12-13), then it is sent as 24 kHz PCM16 chunks like Sarvam's. Used when the server's
voice is "mac" (NETRA_TTS_PROVIDER=mac, e.g. while Sarvam is out of credit)."""

import asyncio
import logging
import tempfile
import wave
from collections.abc import AsyncGenerator
from pathlib import Path

from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from .speech import MAC_VOICES, MAC_WORDS_PER_MINUTE

log = logging.getLogger("netra.voice")

SAY_TIMEOUT_S = 15
FALLBACK = "en"   # a language with no Mac voice is read by the English one


class MacSayError(Exception):
    """`say` couldn't make the audio; the message says what failed and what to do."""


async def say_pcm(text: str, voice: str, rate: int) -> tuple[bytes, int]:
    """PCM16 mono audio of text in this Mac voice, and its sample rate."""
    with tempfile.TemporaryDirectory(prefix="netra-say-") as tmp:
        out = Path(tmp) / "speech.wav"
        # Text goes through stdin, so nothing in it can be read as a command-line option. "[[" starts a `say` command.
        proc = await asyncio.create_subprocess_exec(
            "say", "-v", voice, "-r", MAC_WORDS_PER_MINUTE, "-o", str(out), f"--data-format=LEI16@{rate}", "-f", "-",
            stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(text[:2500].replace("[[", " ").encode()), SAY_TIMEOUT_S)
        except TimeoutError as e:
            proc.kill()
            await proc.wait()
            raise MacSayError(f"The Mac's {voice} voice took over {SAY_TIMEOUT_S} s on {len(text)} characters. "
                              "Try again; if it keeps happening, restart the Mac's speech service (killall speechsynthesisd).") from e
        if proc.returncode != 0 or not out.exists():
            raise MacSayError(f"The Mac's {voice} voice failed (exit {proc.returncode}: "
                              f"{stderr.decode(errors='replace').strip()[:200]}). Check it's installed in System Settings > "
                              "Accessibility > Spoken Content > System voice > Manage voices.")
        try:
            with wave.open(str(out), "rb") as w:
                if w.getsampwidth() != 2 or w.getnchannels() != 1:
                    raise MacSayError(f"The Mac's {voice} voice made {w.getnchannels()}-channel, "
                                      f"{8 * w.getsampwidth()}-bit audio instead of mono 16-bit.")
                return w.readframes(w.getnframes()), w.getframerate()
        except (wave.Error, EOFError) as e:
            raise MacSayError(f"The Mac's {voice} voice wrote audio that couldn't be read ({e}). Try again.") from e


class MacSayTTSService(TTSService):
    """Speaks each sentence with `say`, in the voice for the current language (set by a TTSUpdateSettingsFrame)."""

    Settings = TTSSettings
    _settings: Settings

    def __init__(self, *, language: Language = Language.EN_IN, **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True,
                         settings=TTSSettings(model=None, voice=None, language=self.language_to_service_language(language)),
                         **kwargs)

    def can_generate_metrics(self) -> bool:
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        short = str(getattr(language, "value", language)).split("-")[0].lower()
        return short if short in MAC_VOICES else FALLBACK

    def voice(self) -> str:
        return MAC_VOICES.get(str(self._settings.language or FALLBACK), MAC_VOICES[FALLBACK])

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        voice = self.voice()
        try:
            pcm, rate = await say_pcm(text, voice, self.sample_rate or 24000)
        except MacSayError as e:
            log.error("Mac voice %s (%s) couldn't say %d characters: %s", voice, self._settings.language, len(text), e,
                      exc_info=e)
            yield ErrorFrame(error=str(e))
            return
        finally:
            await self.stop_ttfb_metrics()
        await self.start_tts_usage_metrics(text)
        step = max(2, int(rate * 0.04) * 2)   # 40 ms chunks, whole samples
        for i in range(0, len(pcm), step):
            yield TTSAudioRawFrame(pcm[i:i + step], rate, 1, context_id=context_id)

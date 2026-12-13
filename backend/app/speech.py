"""Speech-to-text and text-to-speech for Indian languages (Kannada, Hindi, English and more).

NETRA_SPEECH_PROVIDER picks the pair:
- "sarvam": Sarvam saaras STT + bulbul TTS (best Kannada/Hindi quality, auto language detection).
- "deepgram_elevenlabs": Deepgram nova-3 multilingual STT + ElevenLabs TTS.
- "browser": the page does both with the browser's own speech.
STT and TTS are enabled separately: a missing TTS key/voice only means the browser voice reads the answer.
NETRA_TTS_PROVIDER overrides the voice alone (sarvam / elevenlabs / mac / browser), e.g. Deepgram STT + Sarvam TTS.
"""

import asyncio
import base64
import json
import logging
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import httpx

from .config import settings

log = logging.getLogger("netra.speech")
SARVAM = "https://api.sarvam.ai"
DEEPGRAM = "https://api.deepgram.com/v1/listen"
ELEVENLABS = "https://api.elevenlabs.io/v1/text-to-speech"
SARVAM_TTS_LANGS = {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}
# ElevenLabs v3/v4 models list these Indian languages (ISO 639-1).
ELEVENLABS_LANGS = {"kn", "hi", "en", "ta", "te", "ml", "mr", "bn", "gu", "pa"}
# macOS `say` voices (see `say -v '?'`)
MAC_VOICES = {"en": "Rishi", "hi": "Lekha", "kn": "Soumya", "ta": "Vani", "te": "Geeta"}
MAC_WORDS_PER_MINUTE = "190"

# Bias STT towards words Ravi actually says to Netra.
KEYTERMS = ["Netra", "ನೇತ್ರ", "नेत्रा", "rupayi", "ರೂಪಾಯಿ", "रुपये", "expiry", "BP", "bus stand", "bill"]
# Deepgram: Latin script only. Measured 2026-11-30 on nova-3 multi: Devanagari/Kannada keyterms made it write
# "नेत्रा" inside English speech and tag the English sentence as Hindi; Latin-only keeps en/hi/kn tags correct.
DEEPGRAM_KEYTERMS = ["Netra", "rupayi", "expiry", "BP", "bus stand", "bill"]


# Deepgram refuses the whole recording when the keyterms pass 500 tokens (measured 2026-12-11 with Hubballi's area names:
# 606 characters were accepted, 771 refused). Stay well under, and see the retry in _deepgram_stt.
MAX_NAME_CHARS = 450


def fit_names(names: list[str]) -> list[str]:
    """As many names as fit, in order. Latin script only, see DEEPGRAM_KEYTERMS."""
    out, used = [], 0
    for n in dict.fromkeys(n for n in names if n.isascii()):
        used += len(n)
        if used > MAX_NAME_CHARS:
            break
        out.append(n)
    return out


class SpeechError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.message = message
        self.status = status


def stt_provider() -> str:
    p = settings.netra_speech_provider
    if p == "sarvam" and settings.sarvam_api_key:
        return "sarvam"
    if p == "deepgram_elevenlabs" and settings.deepgram_api_key:
        return "deepgram"
    return "browser"


def tts_provider() -> str:
    override = settings.netra_tts_provider
    if override:
        return _tts_override(override)
    p = settings.netra_speech_provider
    if p == "sarvam" and settings.sarvam_api_key:
        return "sarvam"
    if p == "deepgram_elevenlabs" and settings.elevenlabs_api_key and settings.elevenlabs_voice_id:
        return "elevenlabs"
    if settings.netra_mac_voice and shutil.which("say"):
        return "mac"
    return "browser"


def _tts_override(p: str) -> str:
    """NETRA_TTS_PROVIDER, when its key is set. A missing key falls to the Mac voice or the browser, and says so in the log."""
    ready = {
        "sarvam": bool(settings.sarvam_api_key),
        "elevenlabs": bool(settings.elevenlabs_api_key and settings.elevenlabs_voice_id),
        "mac": bool(shutil.which("say")),
        "browser": True,
    }
    if ready[p]:
        return p
    fallback = "mac" if settings.netra_mac_voice and ready["mac"] else "browser"
    log.warning("NETRA_TTS_PROVIDER=%s but its key/voice isn't set in backend/.env; speaking with the %s voice instead.",
                p, fallback)
    return fallback


def stt_enabled() -> bool:
    return stt_provider() != "browser"


def tts_enabled() -> bool:
    return tts_provider() != "browser"


def enabled() -> bool:  # kept for callers that mean "server STT"
    return stt_enabled()


def to_bcp47(code: str) -> str:
    """'kn' / 'kn-IN' / 'hi-Latn' -> 'kn-IN' style codes the rest of Netra uses."""
    if not code:
        return ""
    base = code.split("-")[0].lower()
    return f"{base}-IN"


# ---------------------------------------------------------------- STT
async def transcribe(wav: bytes, names: list[str] | None = None) -> tuple[str, str]:
    """Return (transcript, language_code like 'kn-IN'). names: people and places they are likely to say."""
    if stt_provider() == "deepgram":
        return await _deepgram_stt(wav, names or [])
    return await _sarvam_stt(wav)


async def transcribe_sarvam(wav: bytes) -> tuple[str, str]:
    """Sarvam's listener whatever the STT provider is: the voice pipeline's backup when Deepgram stops (voice_fallback.py)."""
    return await _sarvam_stt(wav)


async def _sarvam_stt(wav: bytes) -> tuple[str, str]:
    files = {"file": ("speech.wav", wav, "audio/wav")}
    data = {"model": settings.sarvam_stt_model, "language_code": "unknown", "keyterms": json.dumps(KEYTERMS)}
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(f"{SARVAM}/speech-to-text", headers={"api-subscription-key": settings.sarvam_api_key}, files=files, data=data)
    except httpx.HTTPError as e:
        log.warning("Sarvam STT unreachable", exc_info=e)
        raise SpeechError("Netra couldn't hear you: the speech service is unreachable. Try again.", 503) from e
    if r.status_code != 200:
        log.error("Sarvam STT HTTP %s: %s", r.status_code, r.text[:500])
        if r.status_code in (401, 403):
            raise SpeechError("The speech key was rejected. Check SARVAM_API_KEY in backend/.env.", 503)
        raise SpeechError("Netra couldn't understand the recording. Please say it again.", 502)
    body = r.json()
    return body.get("transcript", "").strip(), body.get("language_code") or ""


def parse_deepgram(body: dict) -> tuple[str, str]:
    """Transcript + dominant language from a nova-3 language=multi response."""
    try:
        alt = body["results"]["channels"][0]["alternatives"][0]
    except (KeyError, IndexError, TypeError):
        log.error("Unexpected Deepgram response shape: %s", json.dumps(body)[:500])
        raise SpeechError("Netra couldn't understand the recording. Please say it again.", 502)
    transcript = (alt.get("transcript") or "").strip()
    # With language=multi each word carries its language; the most common one is what Ravi spoke.
    counts = Counter(w.get("language") for w in alt.get("words") or [] if w.get("language"))
    lang = counts.most_common(1)[0][0] if counts else (alt.get("languages") or [""])[0]
    if not lang:
        lang = body["results"]["channels"][0].get("detected_language") or ""
    return transcript, to_bcp47(lang)


async def _deepgram_stt(wav: bytes, names: list[str]) -> tuple[str, str]:
    params = [("model", settings.deepgram_model), ("language", "multi"), ("smart_format", "true"),
              ("punctuate", "true")] + [("keyterm", k) for k in DEEPGRAM_KEYTERMS + fit_names(names)]
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(
                DEEPGRAM, params=params, content=wav,
                headers={"Authorization": f"Token {settings.deepgram_api_key}", "Content-Type": "audio/wav"},
            )
    except httpx.HTTPError as e:
        log.warning("Deepgram unreachable", exc_info=e)
        raise SpeechError("Netra couldn't hear you: the speech service is unreachable. Try again.", 503) from e
    if r.status_code == 400 and names and "eyterm" in r.text:
        log.error("Deepgram refused %d names, retrying without them: %s", len(names), r.text[:200])
        return await _deepgram_stt(wav, [])   # hearing without the names beats not hearing at all
    if r.status_code != 200:
        log.error("Deepgram HTTP %s: %s", r.status_code, r.text[:500])
        if r.status_code in (401, 403):
            raise SpeechError("The speech key was rejected. Check DEEPGRAM_API_KEY in backend/.env.", 503)
        if r.status_code == 402:
            raise SpeechError("The Deepgram account is out of credit. Top it up or switch speech provider.", 503)
        raise SpeechError("Netra couldn't understand the recording. Please say it again.", 502)
    return parse_deepgram(r.json())


# ---------------------------------------------------------------- TTS
async def synthesize(text: str, language: str) -> str | None:
    """Return base64 audio (mp3, or m4a from the Mac voice), or None when there is no server voice for this language (the browser speaks it)."""
    p = tts_provider()
    if p == "elevenlabs":
        return await _elevenlabs_tts(text, language)
    if p == "sarvam":
        try:
            return await _sarvam_tts(text, language)
        except SpeechError as e:
            # Out of credit, down or slow: the Mac's own voice is better than the phone's, which on an iPhone mutes the
            # camera (seen 2026-12-13 when Sarvam ran out of credit). Without the Mac voice the phone's voice reads it.
            if not (settings.netra_mac_voice and shutil.which("say")):
                raise
            log.warning("Sarvam voice failed for %s (%s); speaking with the Mac voice instead.", language, e.message)
            return await _mac_tts(text, language)
    if p == "mac":
        return await _mac_tts(text, language)
    return None


async def _mac_tts(text: str, language: str) -> str | None:
    voice = MAC_VOICES.get((language or "").split("-")[0].lower())
    if not voice:
        return None
    with tempfile.TemporaryDirectory(prefix="netra-say-") as tmp:
        out = Path(tmp) / "speech.m4a"
        # Text goes through stdin, so nothing in it can be read as a command-line option. "[[" starts a `say` command.
        proc = await asyncio.create_subprocess_exec(
            "say", "-v", voice, "-r", MAC_WORDS_PER_MINUTE, "-o", str(out), "--data-format=aac", "-f", "-",
            stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(text[:2500].replace("[[", " ").encode()), timeout=15)
        except TimeoutError as e:
            proc.kill()
            await proc.wait()
            log.error("Mac voice %s timed out on %d characters", voice, len(text))
            raise SpeechError("The Mac's voice took too long; the browser voice will read it.", 504) from e
        if proc.returncode != 0 or not out.exists():
            log.error("Mac voice %s failed (exit %s): %s", voice, proc.returncode, stderr.decode(errors="replace")[:500])
            raise SpeechError(f"The Mac's {voice} voice failed; the browser voice will read it. "
                              "Check it's installed in System Settings > Accessibility > Spoken Content.", 502)
        return base64.b64encode(out.read_bytes()).decode()


async def _sarvam_tts(text: str, language: str) -> str | None:
    if language not in SARVAM_TTS_LANGS:
        return None
    payload = {
        "text": text[:2500], "language_code": language, "model": settings.sarvam_tts_model,
        "speaker": settings.sarvam_tts_speaker, "pace": settings.sarvam_tts_pace, "output_audio_codec": "mp3",
    }
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(f"{SARVAM}/text-to-speech", headers={"api-subscription-key": settings.sarvam_api_key}, json=payload)
    except httpx.HTTPError as e:
        log.warning("Sarvam TTS unreachable for %s", language, exc_info=e)
        raise SpeechError("Netra's voice service is unreachable; the browser voice will read it.", 503) from e
    if r.status_code != 200:
        log.error("Sarvam TTS HTTP %s for %s: %s", r.status_code, language, r.text[:500])
        if r.status_code in (401, 403):
            raise SpeechError("The speech key was rejected (check SARVAM_API_KEY); the browser voice will read it.", 503)
        if r.status_code == 402:
            raise SpeechError("The Sarvam voice account is out of credit: top it up, or set NETRA_TTS_PROVIDER=mac in "
                              "backend/.env. The browser voice will read it.", 503)
        raise SpeechError("Netra's voice service failed; the browser voice will read it.", 502)
    audios = r.json().get("audios") or []
    return "".join(audios) if len(audios) == 1 else (audios[0] if audios else None)


async def _elevenlabs_tts(text: str, language: str) -> str | None:
    lang = (language or "").split("-")[0].lower()
    if lang not in ELEVENLABS_LANGS:
        return None
    payload = {"text": text[:2500], "model_id": settings.elevenlabs_tts_model, "language_code": lang}
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(
                f"{ELEVENLABS}/{settings.elevenlabs_voice_id}", params={"output_format": "mp3_44100_64"},
                headers={"xi-api-key": settings.elevenlabs_api_key}, json=payload,
            )
    except httpx.HTTPError as e:
        log.warning("ElevenLabs unreachable for %s", language, exc_info=e)
        raise SpeechError("Netra's voice service is unreachable; the browser voice will read it.", 503) from e
    if r.status_code != 200:
        log.error("ElevenLabs HTTP %s for %s: %s", r.status_code, language, r.text[:500])
        if r.status_code == 401:
            raise SpeechError("The ElevenLabs key was rejected (check ELEVENLABS_API_KEY); the browser voice will read it.", 503)
        raise SpeechError("Netra's voice service failed; the browser voice will read it.", 502)
    return base64.b64encode(r.content).decode()

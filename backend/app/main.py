"""Netra API. One round trip per question: speech -> transcript -> Claude (with the frame) -> voice."""

import base64
import binascii
import logging
import array
import math
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import speech, vision
from .config import settings
from .memory import MemoryStore
from .speech import SpeechError
from .vision import Turn, VisionError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("netra")

FRONTEND = Path(__file__).resolve().parent.parent.parent / "frontend"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 10 * 1024 * 1024

# "Netra" as STT writes it in Latin, Devanagari and Kannada script, plus common mishearings.
WAKE = re.compile(r"(net+h?ra+|neth?ra|nethra|natra|nitra|नेत्रा?|नेतरा|ನೇತ್ರಾ?|ನೆತ್ರ)", re.IGNORECASE)

app = FastAPI(title="Netra")
memory = MemoryStore(settings.data_dir / "memory.json")
sessions: dict[str, deque[Turn]] = defaultdict(lambda: deque(maxlen=settings.history_turns))
# Guide-mode instructions get their own short history, so walking ticks don't push the user's questions out.
guide_sessions: dict[str, deque[Turn]] = defaultdict(lambda: deque(maxlen=3))

# Voice commands that switch modes, answered instantly without calling the vision model.
GUIDE_ON = re.compile(
    r"(guide mode|guiding mode|start guid|guide me|navigation mode|walking mode|navigate me|"
    r"रास्ता बता|रास्ता दिखा|गाइड मोड|गाइड कर|ದಾರಿ ತೋರಿಸ|ಗೈಡ್ ಮೋಡ್|ಗೈಡ್ ಮಾಡ)", re.IGNORECASE)
GUIDE_OFF = re.compile(
    r"(\bstop\b|\bend guid|exit guide|guide off|बंद कर|बंद हो|रुक जा|गाइड बंद|ನಿಲ್ಲಿಸ|ಸಾಕು|ಗೈಡ್ ಬಂದ್)", re.IGNORECASE)


def detect_command(text: str, mode: str) -> str | None:
    """'guide_on' / 'guide_off' / None. "Stop" only counts while guiding, so it can't end an ordinary question."""
    if mode == "guide" and GUIDE_OFF.search(text):
        return "guide_off"
    if mode != "guide" and GUIDE_ON.search(text):
        return "guide_on"
    return None


def err(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=status)


def decode_image(b64: str, what: str) -> str | None:
    """Validate a base64 JPEG from the browser; return the clean base64 string (no data: prefix)."""
    if not b64:
        return None
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[-1]
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise VisionError(f"The {what} sent by the browser wasn't a valid picture. Reload the page and try again.", 400) from e
    if len(raw) > MAX_IMAGE_BYTES:
        raise VisionError(f"The {what} is too large ({len(raw) // 1024} KB, max 5 MB).", 413)
    if not raw.startswith(b"\xff\xd8"):
        raise VisionError(f"The {what} must be a JPEG.", 415)
    return b64


def wav_stats(wav: bytes) -> dict:
    """Length and loudness of a 16-bit mono WAV from the browser, to tell "silent mic" from "too short"."""
    if len(wav) < 44 or wav[:4] != b"RIFF":
        return {"format": "not a WAV", "bytes": len(wav)}
    rate = int.from_bytes(wav[24:28], "little")
    samples = array.array("h", wav[44 : 44 + (len(wav) - 44) // 2 * 2])
    if not samples:
        return {"seconds": 0.0, "rate": rate}
    peak = max(abs(x) for x in samples) / 32768
    rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768
    return {"seconds": round(len(samples) / rate, 2), "rate": rate, "peak": round(peak, 3), "rms": round(rms, 4)}


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "vision": vision.provider_ready(),
        "vision_provider": settings.netra_vision_provider,
        "model": vision.provider_label(),
        "stt": speech.stt_provider(),
        "tts": speech.tts_provider(),
        # kept for older clients: "browser" means the page must do speech-to-text itself
        "speech": speech.stt_provider(),
    }


@app.post("/api/ask")
async def ask(
    session_id: str = Form(...),
    audio: UploadFile | None = File(None),
    text: str = Form(""),
    language: str = Form(""),
    image: str = Form(""),
    thumb: str = Form(""),
    require_wake: bool = Form(False),
    want_audio: bool = Form(True),
    # which way the camera faces: "environment" (default, the wearable / phone back camera), "user"
    # (laptop webcam, mirrored for left/right) or "photo" (uploaded picture)
    camera_facing: str = Form("environment"),
    # the page's current mode ("tap" / "hands" / "guide"), for mode-switching voice commands
    mode: str = Form("tap"),
):
    t0 = time.perf_counter()
    timings: dict[str, int] = {}
    try:
        frame = decode_image(image, "camera picture")
        thumb_b64 = decode_image(thumb, "thumbnail")

        question, lang = text.strip(), language
        if audio is not None:
            if not speech.stt_enabled():
                return err("Server speech-to-text is off (no speech key in backend/.env); the browser should send text.", 400)
            wav = await audio.read()
            if len(wav) > MAX_AUDIO_BYTES:
                return err("That recording is too long. Ask in one short sentence.", 413)
            question, lang = await speech.transcribe(wav)
            timings["stt_ms"] = int((time.perf_counter() - t0) * 1000)
            audio_stats = wav_stats(wav)
            log.info("heard session=%s %s transcript=%r lang=%s", session_id[:8], audio_stats, question[:80], lang)
            if not question:
                # Keep the last unheard recording so it can be listened to and re-sent while debugging.
                (settings.data_dir / "last_unheard.wav").write_bytes(wav)

        if not question:
            return {"ignored": True, "reason": "no_speech", "transcript": "", "audio": audio_stats if audio is not None else None}
        command = detect_command(question, mode)
        if command:
            log.info("command session=%s %s transcript=%r", session_id[:8], command, question[:80])
            return {"command": command, "transcript": question, "heard_language": lang, "timings": timings}
        if require_wake and not WAKE.search(question):
            # Hands-free mode: shop chatter without "Netra" in it isn't for us.
            return {"ignored": True, "reason": "no_wake_word", "transcript": question, "heard_language": lang}

        t1 = time.perf_counter()
        history = list(sessions[session_id])
        camera = camera_facing if camera_facing in ("environment", "user", "photo") else "environment"
        ans = await vision.answer(question, lang, frame, history, memory.list(), camera)
        timings["vision_ms"] = int((time.perf_counter() - t1) * 1000)

        remembered = forgotten = None
        if ans.intent == "remember" and ans.remember_label:
            remembered = memory.add(ans.remember_label, ans.remember_description, thumb_b64)
            remembered = {k: v for k, v in remembered.items() if k != "thumb"}
        elif ans.intent == "forget" and ans.memory_match:
            if memory.delete(ans.memory_match):
                forgotten = ans.memory_match
            else:
                log.warning("Model asked to forget unknown memory id %s", ans.memory_match)

        sessions[session_id].append(Turn(user=question, reply=ans.reply, scene=ans.scene))

        audio_b64, tts_error = None, None
        if want_audio and speech.tts_enabled():
            t2 = time.perf_counter()
            try:
                audio_b64 = await speech.synthesize(ans.reply, ans.reply_language)
            except SpeechError as e:
                # The answer itself is fine; the browser voice reads it. Tell the client why.
                tts_error = e.message
            timings["tts_ms"] = int((time.perf_counter() - t2) * 1000)
        timings["total_ms"] = int((time.perf_counter() - t0) * 1000)
        log.info("ask session=%s intent=%s status=%s %s", session_id[:8], ans.intent, ans.status, timings)

        return {
            "transcript": question,
            "heard_language": lang,
            "reply": ans.reply,
            "reply_language": ans.reply_language,
            "status": ans.status,
            "intent": ans.intent,
            "details": ans.details,
            "memory_match": ans.memory_match or None,
            "remembered": remembered,
            "forgotten": forgotten,
            "audio_mp3_b64": audio_b64,
            "tts_error": tts_error,
            "model": ans.model,
            "timings": timings,
        }
    except (VisionError, SpeechError) as e:
        log.warning("ask failed for session %s: %s", session_id[:8], e.message)
        return err(e.message, e.status)


@app.post("/api/guide")
async def guide(
    session_id: str = Form(...),
    image: str = Form(...),
    language: str = Form("en-IN"),
    camera_facing: str = Form("environment"),
    # what the on-device detector sees right now, e.g. "car right approaching; person ahead close"
    objects: str = Form(""),
):
    """One walking instruction from the current frame (Guide mode calls this every few seconds)."""
    t0 = time.perf_counter()
    try:
        frame = decode_image(image, "camera picture")
        if frame is None:
            return err("Guide mode needs the live camera picture. Allow camera access and try again.", 400)
        camera = camera_facing if camera_facing in ("environment", "user") else "environment"
        lang_name = {"kn-IN": "Kannada", "hi-IN": "Hindi"}.get(language, "English")
        question = (
            f"[GUIDE] They are walking. Reply in {lang_name}. On-device detector sees: {objects or 'nothing'}. "
            "Give the next walking instruction."
        )
        history = list(guide_sessions[session_id])
        ans = await vision.answer(question, language, frame, history, [], camera)
        guide_sessions[session_id].append(Turn(user="[GUIDE]", reply=ans.reply, scene=ans.scene))
        ms = int((time.perf_counter() - t0) * 1000)
        log.info("guide session=%s objects=%r reply=%r %d ms", session_id[:8], objects[:80], ans.reply[:80], ms)
        return {"reply": ans.reply, "reply_language": ans.reply_language, "status": ans.status, "scene": ans.scene, "ms": ms}
    except VisionError as e:
        log.warning("guide failed for session %s: %s", session_id[:8], e.message)
        return err(e.message, e.status)


@app.post("/api/tts")
async def tts(text: str = Form(...), language: str = Form("en-IN")):
    """Speak a client-side message (welcome, errors) in Netra's voice."""
    if not speech.tts_enabled():
        return err("Server voice is off (no TTS key/voice in backend/.env).", 400)
    try:
        return {"audio_mp3_b64": await speech.synthesize(text, language)}
    except SpeechError as e:
        return err(e.message, e.status)


@app.get("/api/memory")
async def list_memory():
    return {"items": memory.list(include_thumbs=True)}


@app.delete("/api/memory/{item_id}")
async def delete_memory(item_id: str):
    if not memory.delete(item_id):
        return err(f"No saved item with id {item_id}; it may already be deleted.", 404)
    return {"deleted": item_id}


@app.post("/api/session/{session_id}/reset")
async def reset_session(session_id: str):
    sessions.pop(session_id, None)
    return {"reset": True}


@app.middleware("http")
async def revalidate_frontend(request, call_next):
    """Pages, CSS and JS change often during the hackathon: make browsers re-check them on every load
    (cheap 304 when unchanged) instead of silently showing an old cached design."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
async def landing():
    return FileResponse(FRONTEND / "landing.html")


@app.get("/app")
async def app_page():
    return FileResponse(FRONTEND / "index.html")


app.mount("/", StaticFiles(directory=FRONTEND), name="static")

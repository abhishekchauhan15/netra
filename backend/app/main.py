"""Netra API. One round trip per question: speech -> transcript -> Claude (with the frame) -> voice."""

import base64
import binascii
import hmac
import logging
import array
import asyncio
import math
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import assistant, guardrails, modes, ocr, places, reading, speech, vision, voice
from .detector import DetectorError, detector, warm_up
from .config import settings
from .memory import MemoryStore
from .speech import SpeechError
from .vision import Answer, Turn, VisionError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("netra")

FRONTEND = Path(__file__).resolve().parent.parent.parent / "frontend"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 10 * 1024 * 1024

# "Netra" as STT writes it in Latin, Devanagari and Kannada script, plus common mishearings.
WAKE = re.compile(r"(net+h?ra+|neth?ra|nethra|natra|nitra|नेत्रा?|नेतरा|ನೇತ್ರಾ?|ನೆತ್ರ)", re.IGNORECASE)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # The detector loads in the background (the first start downloads it); guide mode works without it meanwhile.
    loading = asyncio.create_task(asyncio.to_thread(warm_up)) if settings.netra_server_detector else None
    yield
    if loading and not loading.done():
        loading.cancel()


app = FastAPI(title="Netra", lifespan=lifespan)
memory = MemoryStore(settings.data_dir / "memory.json")
sessions: dict[str, deque[Turn]] = defaultdict(lambda: deque(maxlen=settings.history_turns))
# Walk mode's regular instructions (the [GUIDE] look ahead) get their own short history, so walking ticks don't push the
# user's questions out.
guide_sessions: dict[str, deque[Turn]] = defaultdict(lambda: deque(maxlen=3))
# session -> (question, answer, recording) while the phone looks up where it is
waiting_for_location: dict[str, tuple] = {}
# session -> which area (about 10 km) they're in, for hearing local place names right
area_of: dict[str, str] = {}
background: set[asyncio.Task] = set()     # keeps running tasks from being garbage-collected


def note_area(session_id: str, lat: float, lon: float) -> None:
    area_of[session_id] = places.area_key(lat, lon)
    task = asyncio.create_task(places.learn_area(lat, lon))
    background.add(task)
    task.add_done_callback(background.discard)

MAX_CLIENT_LOG_BYTES = 4096

# Voice commands that switch modes, answered instantly without calling the vision model. Walk mode / guide mode phrases
# are in modes.py; pausing and resuming are here.
# Short ways to resume. Only counted as the whole sentence, so chatter containing "start" doesn't resume it.
GUIDE_RESUME = re.compile(
    r"\W*(?:(?:netra|नेत्रा|नेत्र|ನೇತ್ರ)\W+)?(?:start|start again|resume|continue|शुरू करो|शुरू कीजिए|शुरू कर|चालू करो|ಶುರು ಮಾಡು|ಮುಂದುವರಿಸು)\W*", re.IGNORECASE)
# "bus stop" / "stop sign" are things on the road, not a command.
GUIDE_OFF = re.compile(
    r"((?<!bus )(?<!bus-)\bstop\b(?! sign)|\bend guid|exit guide|guide off|बंद कर|बंद हो|रुक जा|गाइड बंद|ನಿಲ್ಲಿಸ|ಸಾಕು|ಗೈಡ್ ಬಂದ್)", re.IGNORECASE)


# "Remind me to stop at the bank" or "what did I note about the front door?" is for the assistant, not a walking command.
ASSISTANT_TALK = re.compile(
    r"\b(remind\w*|remember|notes?|noted|meetings?|appointment|schedule|call|contacts?|number|saved?|yaad|likh|take me|directions?|route|near me|nearest|whatsapp|message|where am i)\b|"
    r"याद|नोट|लिख|मीटिंग|कॉल|फ़ोन|फोन|नंबर|ನೆನಪ|ನೋಟ್|ಬರೆದ|ಮೀಟಿಂಗ್|ಕಾಲ್|ಫೋನ್|ನಂಬರ್", re.IGNORECASE)

# "What's on my left?" / "aage kya hai?" / "is the path clear?" — answered on the phone from the live detector,
# so they only count in guide mode (where that picture exists). Checked in order: clear, left, right, ahead.
SCENE_QUESTION = re.compile(r"\b(what|what's|whats|anything|is there|who|kya|kaun|kuch)\b|क्या|कौन|कुछ|ಏನ|ಯಾರ", re.IGNORECASE)
SCENE_DIRECTIONS = [
    ("clear", re.compile(r"(path|road|way|footpath)\W+(is\W+)?(clear|free|safe)|clear\W+(path|road|way)|can i (walk|go)|"
                         r"रास्ता साफ|ರಸ್ತೆ ಖಾಲಿ|ದಾರಿ ಖಾಲಿ|ದಾರಿ ಸರಿ", re.IGNORECASE)),
    ("left", re.compile(r"\bleft\b|बाएँ|बायें|बाएं|बाईं|बाँए|\bbaa?ye?n?\b|ಎಡ", re.IGNORECASE)),
    ("right", re.compile(r"\bright\b|दाएँ|दायें|दाएं|दाईं|\bdaa?ye?n?\b|ಬಲ", re.IGNORECASE)),
    ("ahead", re.compile(r"\b(front|ahead|in front)\b|सामने|आगे|\b(aage|samne|saamne)\b|ಮುಂದೆ", re.IGNORECASE)),
]


def detect_scene_question(text: str, mode: str) -> str | None:
    """'clear' / 'left' / 'right' / 'ahead' when the user asks about their surroundings in walk mode (the only mode
    where the phone's live detector picture exists; in guide mode the model looks at the picture instead)."""
    if mode != "walk" or ASSISTANT_TALK.search(text):
        return None
    for direction, rx in SCENE_DIRECTIONS:
        if rx.search(text) and (direction == "clear" or SCENE_QUESTION.search(text)):
            return direction
    return None


def mode_after(ans: Answer, kind: str | None, mode: str) -> str | None:
    """"walk" / "guide" when this answer should move the phone to that mode, else None (only while walking or guiding).
    A place or route question always ends in guide mode: the offer waits there for a yes, and the yes (the phone's
    startTrip) goes back to walk mode. Otherwise the model decides (switch_mode), e.g. "read this" while walking."""
    if mode not in ("walk", "guide"):
        return None
    want = "guide" if kind in assistant.TRIPS else ans.switch_mode
    return want if want in ("walk", "guide") and want != mode else None


def detect_command(text: str, mode: str) -> str | None:
    """A command, or None. mode: the phone's mode: "walk", "guide", "paused", or "tap" (one question, nothing running).
    A mode switch in any mode (while paused it resumes in that mode); "guide_off" (pause) only while walking or guiding,
    so "stop" can't end an ordinary question; "guide_on" (resume the last mode) only while paused."""
    if ASSISTANT_TALK.search(text):
        return None
    if switch := modes.detect(text):   # before "stop": "stop walking" means guide mode, not a pause
        return switch
    if mode in ("walk", "guide") and GUIDE_OFF.search(text):
        return "guide_off"
    if mode == "paused" and GUIDE_RESUME.fullmatch(text):
        return "guide_on"
    return None


# A whole sentence, so "help me read this" stays a question. Nothing is dialled without a tap, so a false alarm is cheap.
EMERGENCY = re.compile(
    r"\W*(?:(?:netra|नेत्रा|नेत्र|ನೇತ್ರ)\W+)?(?:(?:it'?s an )?emergency|help|help help|help me|call for help|i need help|bachao|"
    r"बचाओ|मदद|मदद करो|मदद चाहिए|इमरजेंसी|ಸಹಾಯ|ಸಹಾಯ ಮಾಡಿ|ಕಾಪಾಡಿ|ಎಮರ್ಜೆನ್ಸಿ)\W*", re.IGNORECASE)
_YES_WORDS = (r"(?:yes|yeah|yep|yes please|please|ok|okay|sure|go ahead|proceed|let'?s go|start|chalo|haan|haan ji|ha|haa|ha ji|"
              r"take me|guide me|lead me|lead the way|show me the way|start walking|start navigation|go|let'?s do it|"
              r"there|now|ji|"
              r"हाँ|हां|हाँ जी|हां जी|जी|जी हाँ|ठीक है|चलो|चलिए|ले चलो|ले चलिए|रास्ता बताओ|वहाँ|"
              r"ಹೌದು|ಸರಿ|ಹೂಂ|ಆಯ್ತು|ತೋರಿಸು|ಹೋಗೋಣ|ಕರೆದುಕೊಂಡು ಹೋಗು|ದಾರಿ ತೋರಿಸು|ಅಲ್ಲಿಗೆ)")
# One or more of them: "yes", "yes, let's go", "okay chalo", "ಹೌದು ಹೋಗೋಣ".
YES = re.compile(rf"\W*(?:(?:netra|नेत्रा|नेत्र|ನೇತ್ರ)\W+)?{_YES_WORDS}(?:\W+{_YES_WORDS})*\W*", re.IGNORECASE)
NO = re.compile(
    r"\W*(?:(?:netra|नेत्रा|नेत्र|ನೇತ್ರ)\W+)?(?:no|nope|no thanks|cancel|not now|nahi|नहीं|नही|रहने दो|ಬೇಡ|ಇಲ್ಲ)\W*", re.IGNORECASE)
TRIP_STOP = re.compile(
    r"\b(stop|end|cancel|exit)\b.{0,12}\b(navigat\w*|directions?|route|trip)\b|(रास्ता|नेविगेशन|डायरेक्शन).{0,8}(बंद|रोक)|"
    r"(ದಾರಿ|ನ್ಯಾವಿಗೇಷನ್).{0,12}(ನಿಲ್ಲಿಸ|ಬೇಡ)", re.IGNORECASE)


TRIP_STATUS = re.compile(
    r"\bhow (far|much (farther|further|longer|more))\b|\bnext turn\b|\bkitn[ai] (door|dur)\b|कितनी दूर|कितना दूर|ಎಷ್ಟು ದೂರ", re.IGNORECASE)


def detect_emergency(text: str) -> str | None:
    return "emergency" if EMERGENCY.fullmatch(text) else None


def detect_trip_command(text: str, offered: bool, navigating: bool) -> str | None:
    """Yes / no to an offered route; "stop navigation" or "how far is it?" during one."""
    if offered and YES.fullmatch(text):
        return "trip_yes"
    if offered and NO.fullmatch(text):
        return "trip_no"
    if navigating and TRIP_STOP.search(text):
        return "trip_stop"
    return "trip_status" if navigating and TRIP_STATUS.search(text) else None


# The phone reaches this server through a Cloudflare tunnel, which swaps the body of a 502 or 504 for its own HTML error
# page (checked 2026-12-12), so the phone couldn't read our message and said "server had a problem" instead of "Netra took
# too long to look". 503 passes through untouched, and still means "a service behind Netra failed, try again".
TUNNEL_REPLACED = {502, 504}


def err(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=503 if status in TUNNEL_REPLACED else status)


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
    if not samples or not rate:   # rate 0: a WAV with extra header blocks, which the speech service can still read
        return {"seconds": 0.0, "rate": rate, "bytes": len(wav)}
    peak = max(abs(x) for x in samples) / 32768
    rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768
    return {"seconds": round(len(samples) / rate, 2), "rate": rate, "peak": round(peak, 3), "rms": round(rms, 4)}


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "vision": vision.provider_ready(),
        "vision_provider": settings.netra_vision_provider,
        "vision_fallbacks": vision.fallback_labels(),   # asked in this order when the main model fails
        "model": vision.provider_label(),
        "stt": speech.stt_provider(),
        "tts": speech.tts_provider(),
        # kept for older clients: "browser" means the page must do speech-to-text itself
        "speech": speech.stt_provider(),
        # true = this server needs the access code (X-Netra-Code) for every other /api/ call
        "locked": bool(settings.netra_access_code),
        "detector": detector.ready if settings.netra_server_detector else "off",
        # true = the phone can stream its microphone to /ws/voice (Deepgram + Sarvam through Pipecat); false = HTTP /api/ask only
        "voice": voice.available(),
    }


@app.websocket("/ws/voice")
async def voice_socket(websocket: WebSocket, session: str = "", code: str = ""):
    """The streaming conversation (see voice.py). The HTTP middleware doesn't see websockets, so the code is checked here."""
    await websocket.accept()
    if not voice.code_ok(code):
        log.warning("blocked /ws/voice for session %s: %s access code", session[:8], "wrong" if code else "missing")
        await websocket.close(code=voice.CLOSE_WRONG_CODE, reason=voice.PRIVATE_MESSAGE)
        return
    why = voice.why_unavailable()
    if why:
        log.warning("refused /ws/voice for session %s: %s", session[:8], why)
        await websocket.close(code=voice.CLOSE_UNAVAILABLE, reason=f"Netra's streaming voice is off: {why}. The page uses the normal path.")
        return
    if not session:
        await websocket.close(code=1008, reason="The voice socket needs ?session=<id>. Reload the page.")
        return
    here = places.area(area_of.get(session))
    keyterms = [i["label"] for i in memory.list() if i.get("kind") in ("contact", "place")] + here["names"]
    await voice.run(websocket, session, respond, decode_image, keyterms)


MAX_DETECT_BYTES = 1024 * 1024   # the phone sends ~30-60 KB pictures


@app.post("/api/detect")
async def detect(image: UploadFile = File(...)):
    """Guide mode: what's in this camera picture, by the bigger detector on this Mac. Many calls a second: logged by the phone."""
    if not settings.netra_server_detector:
        return err("The server's object detector is off (NETRA_SERVER_DETECTOR=false); the phone's own detector is used.", 404)
    data = await image.read()
    if len(data) > MAX_DETECT_BYTES:
        return err("The picture sent for detection is too big; the phone should send a small one.", 413)
    t0 = time.perf_counter()
    try:
        found = await asyncio.to_thread(detector.detect, data)
    except DetectorError as e:
        if e.status >= 500:
            log.warning("detect unavailable: %s", e.message)
        return err(e.message, e.status)
    return {"objects": found, "ms": int((time.perf_counter() - t0) * 1000)}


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
    # the page's current mode ("walk" / "guide" / "paused"), for the mode commands and scene questions
    mode: str = Form("tap"),
    # where the phone is, sent only for questions that need it (weather, directions, saving a place)
    lat: float | None = Form(None, ge=-90, le=90),
    lon: float | None = Form(None, ge=-180, le=180),
    location_denied: bool = Form(False),
    # Netra just asked "shall I guide you there?" / is giving directions now
    route_offered: bool = Form(False),
    navigating: bool = Form(False),
    # what they're doing: "walk" or "shop" (see modes.py)
    activity: str = Form("walk"),
    # the page already answered a scene question itself and now wants the vision model's detail
    skip_commands: bool = Form(False),
):
    t0 = time.perf_counter()
    timings: dict[str, int] = {}
    try:
        frame = decode_image(image, "camera picture")
        thumb_b64 = decode_image(thumb, "thumbnail")

        question, lang, wav = text.strip(), language, None
        if lat is not None and lon is not None:
            note_area(session_id, lat, lon)
        here = places.area(area_of.get(session_id))
        if audio is not None:
            if not speech.stt_enabled():
                return err("Server speech-to-text is off (no speech key in backend/.env); the browser should send text.", 400)
            wav = await audio.read()
            if len(wav) > MAX_AUDIO_BYTES:
                return err("That recording is too long. Ask in one short sentence.", 413)
            question, lang = await speech.transcribe(wav, [i["label"] for i in memory.list() if i.get("kind") in ("contact", "place")] + here["names"])
            timings["stt_ms"] = int((time.perf_counter() - t0) * 1000)
            audio_stats = wav_stats(wav)
            log.info("heard session=%s %s transcript=%r lang=%s", session_id[:8], audio_stats, question[:80], lang)
            if not question:
                # Keep the last unheard recording so it can be listened to and re-sent while debugging.
                (settings.data_dir / "last_unheard.wav").write_bytes(wav)

        if not question:
            return {"ignored": True, "reason": "no_speech", "transcript": "", "audio": audio_stats if audio is not None else None}
        body = await respond(session_id, question, lang, wav=wav, frame=frame, thumb_b64=thumb_b64, camera_facing=camera_facing,
                             mode=mode, lat=lat, lon=lon, location_denied=location_denied, route_offered=route_offered,
                             navigating=navigating, activity=activity, skip_commands=skip_commands, require_wake=require_wake,
                             want_audio=want_audio, timings=timings, t0=t0)
        return body
    except (VisionError, SpeechError) as e:
        log.warning("ask failed for session %s: %s", session_id[:8], e.message)
        return err(e.message, e.status)


async def respond(session_id: str, question: str, lang: str, *, wav: bytes | None = None, frame: str | None = None,
                  thumb_b64: str | None = None, camera_facing: str = "environment", mode: str = "tap", lat: float | None = None,
                  lon: float | None = None, location_denied: bool = False, route_offered: bool = False, navigating: bool = False,
                  activity: str = "walk", skip_commands: bool = False, require_wake: bool = False, want_audio: bool = True,
                  timings: dict[str, int] | None = None, t0: float | None = None,
                  progress: assistant.Progress | None = None, heard_as: str = "") -> dict | JSONResponse:
    """Everything after the transcript: commands answered on the phone, the vision model, actions, the voice.
    Shared by /api/ask (one request per question) and the voice pipeline (/ws/voice, streaming). Raises VisionError / SpeechError.
    progress (voice only): says short lines ("Okay, let me look this up for you.") while a search runs.
    heard_as (voice only): the language Deepgram claimed when it isn't one they speak ("te-IN"): the words are suspect."""
    timings = {} if timings is None else timings
    t0 = time.perf_counter() if t0 is None else t0
    here = places.area(area_of.get(session_id))   # local place names, for the model and the map search
    urgent = None if skip_commands else detect_emergency(question)
    if urgent:
        log.info("emergency session=%s", session_id[:8])
        return {"command": urgent, "transcript": question, "heard_language": lang, "timings": timings}
    direction = None if skip_commands else detect_scene_question(question, mode)
    if direction:
        log.info("scene question session=%s %s transcript=%r", session_id[:8], direction, question[:80])
        return {"command": "scene_query", "direction": direction, "transcript": question,
                "heard_language": lang, "timings": timings}
    more = None if skip_commands else reading.next_part(session_id, question)   # "continue" while a page is being read
    command = None if skip_commands or more else (detect_trip_command(question, route_offered, navigating)
                                                   or detect_command(question, mode))
    if command:
        log.info("command session=%s %s transcript=%r", session_id[:8], command, question[:80])
        return {"command": command, "transcript": question, "heard_language": lang, "timings": timings}
    if require_wake and not more and not WAKE.search(question):
        # Guidance is paused: chatter without "Netra" in it isn't for us.
        return {"ignored": True, "reason": "no_wake_word", "transcript": question, "heard_language": lang}

    t1 = time.perf_counter()
    history = list(sessions[session_id])
    camera = camera_facing if camera_facing in ("environment", "user", "photo") else "environment"
    known = await assistant.relevant(question, memory)
    # Asked again with the location: use the answer from a moment ago instead of paying for (and waiting on) another.
    asked, ans, earlier_wav = waiting_for_location.pop(session_id, ("", None, None))
    fresh = False   # a new answer for this question, not the one kept while the phone found its location
    if more:
        ans = more
        if not reading.reading(session_id):
            reading.ended(session_id, ans)
    elif ans is None or asked != question or not (location_denied or lat is not None):
        reading.forget(session_id)   # a new question: "continue" no longer means the old page
        fresh = True
        # "nearest pharmacy" needs no model: straight to the map (saves 2-5 s). "Read this": Firecrawl's OCR, then the model
        # on its text; None when that isn't a reading request or failed (logged), and the model reads the picture itself.
        note = (modes.MODES[modes.name(activity)]["note"] + (f" [Netra is in {mode} mode.]" if mode in ("walk", "guide") else "")
                + (" [A walking route was just offered.]" if route_offered else "")
                + (f" [These words were heard as {heard_as}, a language they don't speak, so they are probably wrong: "
                   "go by the recording. Reply in English, Hindi or Kannada.]" if heard_as else ""))
        ans = (assistant.quick_trip(question, lang)
               or await ocr.read_aloud(session_id, question, note, lang, frame, history, known, camera, wav, here, timings)
               or await vision.answer(reading.mark(question) + note, lang, frame, history, known, camera, wav, here))
        guardrails.check_answer(ans, question)   # before anything is saved, called, deleted or switched
        if (ans.action or {}).get("type") == "start_route":
            # The model heard a yes the rules missed ("Ha, jangan takut…" was a Hindi "haan" Deepgram took for Indonesian,
            # 2026-12-13): the same command as a plain "yes". Without an offer there is nothing to start.
            if route_offered:
                log.info("command session=%s trip_yes (the model heard a yes) transcript=%r", session_id[:8], question[:80])
                return {"command": "trip_yes", "transcript": question, "heard_language": lang, "timings": timings}
            log.warning("session=%s: the model asked to start a route but none was offered; ignored", session_id[:8])
            ans.action = {"type": "none", "title": "", "text": "", "phone": "", "starts_at": ""}
        if ans.intent == "read":
            reading.start(session_id, ans)
    else:
        wav = earlier_wav
    timings["vision_ms"] = int((time.perf_counter() - t1) * 1000)
    kind = (ans.action or {}).get("type")
    if progress and fresh and (kind in assistant.TRIPS or kind in assistant.LOOKUPS):
        # Before the phone looks for its location (seconds) and the map or the web is searched, so they know it's coming.
        # The model words it for the situation, or leaves it out; "nearest pharmacy" skipped the model: a stock line.
        line = ans.filler.strip() if ans.model != "rules" else assistant.filler("looking", assistant._lang(ans))
        if line:
            await progress(line, ans.reply_language, optional=True)

    if assistant.needs_location(ans, lat, lon):
        if not location_denied:
            # The phone asks for its location once, only now that it's needed, and sends the question again.
            waiting_for_location[session_id] = (question, ans, wav)
            # A weather question only needs the rough area; a route needs the exact spot.
            return {"command": "need_location", "precise": ans.action["type"] != "weather", "transcript": question,
                    "heard_language": lang, "timings": timings}
        assistant.without_location(ans)
    trip = None
    if (ans.action or {}).get("type") in assistant.TRIPS:
        t3 = time.perf_counter()
        trip = await assistant.plan_trip(ans, memory, lat, lon, question, wav, progress)
        timings["map_ms"] = int((time.perf_counter() - t3) * 1000)
    elif (ans.action or {}).get("type") in assistant.LOOKUPS:
        t3 = time.perf_counter()
        await assistant.look_up(ans, question, lang, history, lat, lon)
        timings["lookup_ms"] = int((time.perf_counter() - t3) * 1000)

    remembered = forgotten = None
    action = trip or assistant.apply_action(ans, memory, position=None if lat is None or lon is None else (lat, lon))
    if ans.intent == "remember" and ans.remember_label:
        remembered = memory.add(ans.remember_label, ans.remember_description, thumb_b64)
        remembered = {k: v for k, v in remembered.items() if k != "thumb"}
    elif ans.intent == "forget" and ans.memory_match:
        if memory.delete(ans.memory_match):
            forgotten = ans.memory_match
        else:
            log.warning("Model asked to forget unknown memory id %s", ans.memory_match)

    guardrails.clean_reply(ans)   # what is spoken: no "safe to cross", no links, not too long
    sessions[session_id].append(Turn(user=question, reply=ans.reply, scene=ans.scene))
    switch_mode = mode_after(ans, kind, mode)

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
    log.info("ask session=%s mode=%s intent=%s status=%s question=%r reply=%r %s", session_id[:8], mode, ans.intent, ans.status,
             question[:120], ans.reply[:240], timings)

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
        "action": action,
        "switch_mode": switch_mode,
        "audio_mp3_b64": audio_b64,
        "tts_error": tts_error,
        "model": ans.model,
        "timings": timings,
    }


@app.post("/api/near")
async def near(session_id: str = Form(...), lat: float = Form(..., ge=-90, le=90), lon: float = Form(..., ge=-180, le=180)):
    """Roughly where they are (about 1 km), sent when the app starts so local place names are known before the first question."""
    note_area(session_id, lat, lon)
    return {"noted": True}


@app.post("/api/route")
async def reroute(lat: float = Form(..., ge=-90, le=90), lon: float = Form(..., ge=-180, le=180),
                  to_lat: float = Form(..., ge=-90, le=90), to_lon: float = Form(..., ge=-180, le=180)):
    """A fresh walking route from where they are now (they left the old one)."""
    try:
        return await places.route(lat, lon, to_lat, to_lon)
    except VisionError as e:
        return err(e.message, e.status)


@app.post("/api/guide")
async def guide(
    session_id: str = Form(...),
    image: str = Form(...),
    language: str = Form("en-IN"),
    camera_facing: str = Form("environment"),
    # what the on-device detector sees right now, e.g. "car right approaching; person ahead close"
    objects: str = Form(""),
    # the next map direction while a route is being followed, e.g. "turn left in about 40 metres"
    route: str = Form("", max_length=200),
    activity: str = Form("walk"),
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
            modes.MODES[modes.name(activity)]["tick"].format(lang=lang_name, objects=objects or "nothing")
            + (f" They are also following map directions, which are spoken separately (next: {route}). Don't tell them to go "
               "straight or to turn at a junction: say only how to keep clear of what is in view, or \"\"." if route else "")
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
    t0 = time.perf_counter()
    try:
        audio = await speech.synthesize(text, language)
    except SpeechError as e:
        log.warning("tts failed provider=%s lang=%s chars=%d %d ms: %s", speech.tts_provider(), language, len(text),
                    (time.perf_counter() - t0) * 1000, e.message)
        return err(e.message, e.status)
    ms = int((time.perf_counter() - t0) * 1000)
    log.info("tts provider=%s lang=%s chars=%d %d ms text=%r", speech.tts_provider(), language, len(text), ms, text[:60])
    return {"audio_mp3_b64": audio, "ms": ms}


@app.get("/api/memory")
async def list_memory():
    return {"items": memory.list(include_thumbs=True)}


@app.delete("/api/memory/{item_id}")
async def delete_memory(item_id: str):
    if not memory.delete(item_id):
        return err(f"No saved item with id {item_id}; it may already be deleted.", 404)
    return {"deleted": item_id}


@app.post("/api/client-log")
async def client_log(request: Request):
    """Camera/mic state from the phone, written to the server log (an iPhone's own console can't be read)."""
    if int(request.headers.get("content-length") or MAX_CLIENT_LOG_BYTES + 1) > MAX_CLIENT_LOG_BYTES:
        return err("That log entry is too large (max 4 KB).", 413)
    log.info("client %r ua=%r", (await request.body()).decode("utf-8", "replace"), request.headers.get("user-agent", "")[:200])
    return {"logged": True}


@app.post("/api/session/{session_id}/reset")
async def reset_session(session_id: str):
    sessions.pop(session_id, None)
    return {"reset": True}


@app.middleware("http")
async def require_access_code(request, call_next):
    """On a private hosted server, only people with the access code can make Netra answer (and spend its keys).
    Pages and /api/health stay open so the app can load and ask for the code."""
    path = request.url.path
    if settings.netra_access_code and path.startswith("/api/") and path != "/api/health":
        sent = request.headers.get("x-netra-code", "")
        if not hmac.compare_digest(sent.encode(), settings.netra_access_code.encode()):
            log.warning("blocked %s %s: %s access code", request.method, path, "wrong" if sent else "missing")
            return err("This Netra server is private. Enter the access code to use it.", 401)
    return await call_next(request)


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

"""Test-only: run the real Netra backend with a scripted Claude stand-in (no API key, no cost).

Usage (from backend/): uv run python ../e2e/fake_server.py <port> <data_dir>
"""

import json
import os
import re
import struct
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import uvicorn

from app import main, places, speech, vision
from app.config import Settings, settings
from app.memory import MemoryStore


def script(question: str) -> dict:
    q = question.lower()
    base = {"status": "answered", "details": [], "remember_label": "", "remember_description": "", "memory_match": "",
            "action": {"type": "none", "title": "", "text": "", "phone": "", "starts_at": ""}}
    if "remember" in q or "yaad" in q:
        return {**base, "reply": "ठीक है, याद रख लिया: सुबह की BP गोली।", "reply_language": "hi-IN", "intent": "remember",
                "scene": "Telma 40 strip", "remember_label": "subah ki BP goli",
                "remember_description": "Telma 40 tablet strip, green and white foil"}
    if "dawai" in q:
        items = main.memory.list()
        return {**base, "reply": "यह आपकी सुबह की BP गोली है, Telma 40, मार्च 2027 तक ठीक है।", "reply_language": "hi-IN",
                "intent": "medicine", "scene": "Telma 40 strip",
                "details": [{"label": "Medicine", "value": "Telma 40"}, {"label": "Expiry", "value": "03-2027"}],
                "memory_match": items[0]["id"] if items else ""}
    contacts = [i for i in main.memory.list() if i.get("kind") == "contact"]
    if "save amma" in q:
        return {**base, "reply": "ok", "reply_language": "en-IN", "intent": "assistant", "scene": "",
                "action": {**base["action"], "type": "contact", "title": "Amma", "phone": "98450 12345"}}
    if "call amma" in q:
        return {**base, "reply": "ok", "reply_language": "en-IN", "intent": "assistant", "scene": "",
                "memory_match": contacts[0]["id"], "action": {**base["action"], "type": "call"}}
    if "meeting" in q:
        soon = (datetime.now(timezone(timedelta(hours=5, minutes=30))) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M")
        return {**base, "reply": "Saved.", "reply_language": "en-IN", "intent": "assistant", "scene": "",
                "action": {**base["action"], "type": "event", "title": "Meeting with Suresh", "starts_at": soon}}
    if "apollo" in q:   # the user's walk -> guide -> walk scenario (smoke test); a route offer moves the phone to guide
        return {**base, "reply": "", "reply_language": "en-IN", "intent": "assistant", "scene": "",
                "action": {**base["action"], "type": "navigate", "title": "Apollo Pharmacy"}}
    if "read this letter" in q:   # the model moving them to guide mode itself (switch_mode)
        return {**base, "reply": "It's a letter from the bank about your account.", "reply_language": "en-IN",
                "intent": "read", "scene": "a bank letter", "switch_mode": "guide"}
    if "leela" in q:
        return {**base, "reply": "", "reply_language": "en-IN", "intent": "assistant", "scene": "",
                "action": {**base["action"], "type": "navigate", "title": "Leela Palace"}}
    if "whatsapp" in q:
        return {**base, "reply": "ok", "reply_language": "en-IN", "intent": "assistant", "scene": "",
                "memory_match": contacts[0]["id"], "action": {**base["action"], "type": "whatsapp", "text": "I'll be late"}}
    if "far" in q:
        return {**base, "status": "needs_reframe", "reply": "Bring it a little closer.", "reply_language": "en-IN",
                "intent": "document", "scene": "a bill, too far"}
    return {**base, "reply": "ಐನೂರು ರೂಪಾಯಿ ನೋಟು.", "reply_language": "kn-IN", "intent": "money",
            "scene": "500 note", "details": [{"label": "Total", "value": "₹500"}]}


# What the server adds to each question for the model ("… [Netra is in walk mode.]")
MODE_NOTE = re.compile(r"\s*\[Netra is in [^\]]*\]$")


class ScriptedClaude:
    calls: list[dict] = []

    def __init__(self):
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))
        self.messages = self.beta.messages

    async def create(self, **kw):
        last = kw["messages"][-1]["content"]
        has_image = last[0]["type"] == "image"
        text = last[-1]["text"]
        question = text.split('User said: "', 1)[1].rsplit('"', 1)[0]
        question = MODE_NOTE.sub("", question)   # the tests check the user's own words
        ScriptedClaude.calls.append({"question": question, "has_image": has_image})
        if "too slow" in question.lower():   # the model timing out, as Gemini did on 2026-12-12
            raise vision.VisionError("Netra took too long to look. Please ask again.", 504)
        return SimpleNamespace(stop_reason="end_turn", model="scripted-claude", _request_id="e2e",
                               content=[SimpleNamespace(type="text", text=json.dumps(script(question)))])


async def fake_transcribe(wav: bytes, names=None) -> tuple[str, str]:
    """Check the browser really sent a 16 kHz mono 16-bit WAV, then pretend we heard Kannada."""
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE", "not a WAV"
    channels, rate = struct.unpack("<HI", wav[22:28])
    bits = struct.unpack("<H", wav[34:36])[0]
    seconds = (len(wav) - 44) / (rate * 2)
    ScriptedClaude.calls.append({"wav": {"channels": channels, "rate": rate, "bits": bits, "seconds": round(seconds, 2)}})
    return "Netra idu eshtu rupayi", "kn-IN"


# 300 m north, then left (west) for 100 m
async def fake_find(query, lat, lon):
    if "apollo" in query.lower():   # 200 m from where the directions test ends (the phone may reuse that fix)
        return {"name": "Apollo Pharmacy", "area": "", "lat": 12.0045, "lon": 77.0}
    return {"name": "Leela Palace", "area": "", "lat": 12.0027, "lon": 76.99908}


async def fake_route(lat, lon, to_lat, to_lon):
    ScriptedClaude.calls.append({"route_from": [lat, lon]})
    return {"distance_m": 400, "minutes": 5, "line": [[12.0, 77.0], [12.0027, 77.0], [12.0027, 76.99908]],
            "steps": [{"type": "depart", "modifier": "", "name": "", "distance": 300},
                      {"type": "turn", "modifier": "left", "name": "Palace Road", "distance": 100},
                      {"type": "arrive", "modifier": "right", "name": "", "distance": 0}]}


async def no_voice(text: str, language: str):
    return None  # browser voice reads it


async def calls():
    return ScriptedClaude.calls


# Register ahead of the static "/" mount, which would otherwise swallow the path.
main.app.add_api_route("/api/_test/calls", calls, methods=["GET"])
main.app.router.routes.insert(0, main.app.router.routes.pop())


if __name__ == "__main__":
    port, data_dir = int(sys.argv[1]), Path(sys.argv[2])
    # Never touch real providers from tests, whatever backend/.env says: start from the code's defaults (no keys,
    # no access code, no voice override), then set what the tests need.
    defaults = Settings(_env_file=None)
    for name in Settings.model_fields:
        setattr(settings, name, getattr(defaults, name))
    settings.netra_vision_provider = "claude"
    settings.netra_server_detector = False   # no 103 MB model download in tests; the phone uses its own detector
    settings.netra_speech_provider = "sarvam"
    settings.openai_api_key = settings.deepgram_api_key = settings.elevenlabs_api_key = ""
    settings.anthropic_api_key = "scripted"
    settings.sarvam_api_key = "fake" if os.environ.get("FAKE_STT") else ""
    places.find, places.route = fake_find, fake_route
    speech.transcribe, speech.synthesize = fake_transcribe, no_voice
    main.memory = MemoryStore(data_dir / "memory.json")
    fake = ScriptedClaude()
    vision.get_client = lambda: fake
    uvicorn.run(main.app, host="127.0.0.1", port=port, log_level="warning")

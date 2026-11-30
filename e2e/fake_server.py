"""Test-only: run the real Netra backend with a scripted Claude stand-in (no API key, no cost).

Usage (from backend/): uv run python ../e2e/fake_server.py <port> <data_dir>
"""

import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import uvicorn

from app import main, speech, vision
from app.config import settings
from app.memory import MemoryStore


def script(question: str) -> dict:
    q = question.lower()
    base = {"status": "answered", "details": [], "remember_label": "", "remember_description": "", "memory_match": ""}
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
    if "far" in q:
        return {**base, "status": "needs_reframe", "reply": "Bring it a little closer.", "reply_language": "en-IN",
                "intent": "document", "scene": "a bill, too far"}
    return {**base, "reply": "ಐನೂರು ರೂಪಾಯಿ ನೋಟು.", "reply_language": "kn-IN", "intent": "money",
            "scene": "500 note", "details": [{"label": "Total", "value": "₹500"}]}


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
        ScriptedClaude.calls.append({"question": question, "has_image": has_image})
        return SimpleNamespace(stop_reason="end_turn", model="scripted-claude", _request_id="e2e",
                               content=[SimpleNamespace(type="text", text=json.dumps(script(question)))])


async def fake_transcribe(wav: bytes) -> tuple[str, str]:
    """Check the browser really sent a 16 kHz mono 16-bit WAV, then pretend we heard Kannada."""
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE", "not a WAV"
    channels, rate = struct.unpack("<HI", wav[22:28])
    bits = struct.unpack("<H", wav[34:36])[0]
    seconds = (len(wav) - 44) / (rate * 2)
    ScriptedClaude.calls.append({"wav": {"channels": channels, "rate": rate, "bits": bits, "seconds": round(seconds, 2)}})
    return "Netra idu eshtu rupayi", "kn-IN"


async def no_voice(text: str, language: str):
    return None  # browser voice reads it


async def calls():
    return ScriptedClaude.calls


# Register ahead of the static "/" mount, which would otherwise swallow the path.
main.app.add_api_route("/api/_test/calls", calls, methods=["GET"])
main.app.router.routes.insert(0, main.app.router.routes.pop())


if __name__ == "__main__":
    port, data_dir = int(sys.argv[1]), Path(sys.argv[2])
    # Never touch real providers from tests, whatever backend/.env says.
    settings.netra_vision_provider = "claude"
    settings.netra_speech_provider = "sarvam"
    settings.openai_api_key = settings.deepgram_api_key = settings.elevenlabs_api_key = ""
    settings.anthropic_api_key = "scripted"
    settings.sarvam_api_key = "fake" if os.environ.get("FAKE_STT") else ""
    speech.transcribe, speech.synthesize = fake_transcribe, no_voice
    main.memory = MemoryStore(data_dir / "memory.json")
    fake = ScriptedClaude()
    vision.get_client = lambda: fake
    uvicorn.run(main.app, host="127.0.0.1", port=port, log_level="warning")

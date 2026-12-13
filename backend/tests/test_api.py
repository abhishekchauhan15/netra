import base64
import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

from app import main, speech, vision
from app.config import settings
from app.memory import MemoryStore

JPEG = base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 100).decode()


def claude_reply(**over):
    data = {
        "reply": "ಐನೂರು ರೂಪಾಯಿ ನೋಟು.",
        "reply_language": "kn-IN",
        "status": "answered",
        "intent": "money",
        "scene": "one 500 rupee note held in hand",
        "details": [{"label": "Total", "value": "₹500"}],
        "remember_label": "",
        "remember_description": "",
        "memory_match": "",
        "action": {"type": "none", "title": "", "text": "", "phone": "", "starts_at": ""},
    }
    data.update(over)
    return data


class FakeClaude:
    """Stands in for AsyncAnthropic; records each request."""

    def __init__(self, data=None, exc=None, stop_reason="end_turn"):
        self.data, self.exc, self.stop_reason, self.calls = data, exc, stop_reason, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=json.dumps(self.data))],
            model=kw["model"],
            _request_id="req_test",
        )


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "memory", MemoryStore(tmp_path / "memory.json"))
    main.sessions.clear()
    # Tests never use real providers, whatever backend/.env says.
    monkeypatch.setattr(settings, "netra_vision_provider", "claude")
    monkeypatch.setattr(settings, "netra_speech_provider", "sarvam")
    for k in ("openai_api_key", "deepgram_api_key", "elevenlabs_api_key", "sarvam_api_key"):
        monkeypatch.setattr(settings, k, "")
    monkeypatch.setattr(settings, "anthropic_api_key", "test-key")
    return TestClient(main.app)


def use_claude(monkeypatch, fake):
    monkeypatch.setattr(vision, "get_client", lambda: fake)
    return fake


def test_money_question_with_frame(client, monkeypatch):
    fake = use_claude(monkeypatch, FakeClaude(claude_reply()))
    r = client.post("/api/ask", data={"session_id": "s1", "text": "idu eshtu rupayi?", "image": JPEG})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["reply"] == "ಐನೂರು ರೂಪಾಯಿ ನೋಟು." and b["intent"] == "money" and b["audio_mp3_b64"] is None
    req = fake.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["output_config"]["format"]["type"] == "json_schema"
    content = req["messages"][-1]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["data"] == JPEG
    assert "idu eshtu rupayi?" in content[1]["text"] and "IST" in content[1]["text"]


def test_follow_up_carries_history(client, monkeypatch):
    fake = use_claude(monkeypatch, FakeClaude(claude_reply()))
    client.post("/api/ask", data={"session_id": "s2", "text": "what is this bill?", "image": JPEG})
    client.post("/api/ask", data={"session_id": "s2", "text": "just read the amount due"})
    msgs = fake.calls[1]["messages"]
    assert msgs[0] == {"role": "user", "content": "what is this bill?"}
    assert json.loads(msgs[1]["content"])["scene"] == "one 500 rupee note held in hand"
    assert "No camera frame" in msgs[-1]["content"][0]["text"]


def test_remember_then_match_then_forget(client, monkeypatch):
    use_claude(monkeypatch, FakeClaude(claude_reply(
        intent="remember", remember_label="subah ki BP goli", remember_description="Telma 40 strip, green foil",
        reply="ठीक है, याद रखा।", reply_language="hi-IN")))
    b = client.post("/api/ask", data={"session_id": "s3", "text": "yaad rakho ye meri subah ki BP goli hai",
                                      "image": JPEG, "thumb": JPEG}).json()
    item_id = b["remembered"]["id"]
    items = client.get("/api/memory").json()["items"]
    assert items[0]["label"] == "subah ki BP goli" and items[0]["thumb"] == JPEG

    fake = use_claude(monkeypatch, FakeClaude(claude_reply(intent="medicine", memory_match=item_id)))
    b = client.post("/api/ask", data={"session_id": "s3", "text": "yeh kaunsi dawai hai", "image": JPEG}).json()
    assert b["memory_match"] == item_id
    assert "Telma 40 strip" in fake.calls[0]["system"][1]["text"]

    use_claude(monkeypatch, FakeClaude(claude_reply(intent="forget", memory_match=item_id)))
    b = client.post("/api/ask", data={"session_id": "s3", "text": "forget my BP tablet"}).json()
    assert b["forgotten"] == item_id and client.get("/api/memory").json()["items"] == []


def test_hands_free_ignores_chatter_without_wake_word(client, monkeypatch):
    fake = use_claude(monkeypatch, FakeClaude(claude_reply()))
    b = client.post("/api/ask", data={"session_id": "s4", "text": "bhaiya do sau ka recharge", "require_wake": "true"}).json()
    assert b == {"ignored": True, "reason": "no_wake_word", "transcript": "bhaiya do sau ka recharge", "heard_language": ""}
    assert fake.calls == []
    for said in ["Netra, idu eshtu rupayi?", "नेत्रा यह कौन सी दवाई है", "ನೇತ್ರ ಈ ಬಸ್ ಎಲ್ಲಿಗೆ", "nethra read this"]:
        b = client.post("/api/ask", data={"session_id": "s4", "text": said, "require_wake": "true"}).json()
        assert "reply" in b, said


def test_no_key_gives_actionable_503(client, monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    monkeypatch.setattr(vision, "_claude", None)
    r = client.post("/api/ask", data={"session_id": "s5", "text": "hello"})
    assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["error"]["message"]


@pytest.mark.parametrize("exc,status,needle", [
    (anthropic.RateLimitError("rl", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None), 429, "too many"),
    (anthropic.APIConnectionError(request=httpx.Request("POST", "http://x")), 503, "internet"),
    # 504 and 502 go out as 503: the Cloudflare tunnel replaces a 502/504 body with its own page, hiding the message
    (anthropic.APITimeoutError(request=httpx.Request("POST", "http://x")), 503, "took too long to look"),
    (anthropic.InternalServerError("boom", response=httpx.Response(500, request=httpx.Request("POST", "http://x")), body=None), 503, "had a problem"),
])
def test_claude_errors_are_readable(client, monkeypatch, exc, status, needle):
    use_claude(monkeypatch, FakeClaude(exc=exc))
    r = client.post("/api/ask", data={"session_id": "s6", "text": "hello"})
    assert r.status_code == status and needle in r.json()["error"]["message"]


def test_refusal_is_reported(client, monkeypatch):
    use_claude(monkeypatch, FakeClaude(claude_reply(), stop_reason="refusal"))
    r = client.post("/api/ask", data={"session_id": "s7", "text": "hello"})
    assert r.status_code == 422


def test_bad_image_rejected(client, monkeypatch):
    use_claude(monkeypatch, FakeClaude(claude_reply()))
    r = client.post("/api/ask", data={"session_id": "s8", "text": "hi", "image": base64.b64encode(b"PNG...").decode()})
    assert r.status_code == 415 and "JPEG" in r.json()["error"]["message"]
    r = client.post("/api/ask", data={"session_id": "s8", "text": "hi", "image": "not base64!!"})
    assert r.status_code == 400


def test_audio_goes_through_stt_and_tts(client, monkeypatch):
    monkeypatch.setattr(settings, "sarvam_api_key", "sk")
    use_claude(monkeypatch, FakeClaude(claude_reply()))

    async def fake_stt(wav, names=None):
        assert wav == b"RIFFfake"
        return "idu eshtu rupayi", "kn-IN"

    spoken = {}

    async def fake_tts(text, lang):
        spoken.update(text=text, lang=lang)
        return "bXAz"

    monkeypatch.setattr(speech, "transcribe", fake_stt)
    monkeypatch.setattr(speech, "synthesize", fake_tts)
    r = client.post("/api/ask", data={"session_id": "s9"}, files={"audio": ("a.wav", b"RIFFfake", "audio/wav")})
    b = r.json()
    assert b["transcript"] == "idu eshtu rupayi" and b["heard_language"] == "kn-IN"
    assert b["audio_mp3_b64"] == "bXAz" and spoken == {"text": "ಐನೂರು ರೂಪಾಯಿ ನೋಟು.", "lang": "kn-IN"}
    assert {"stt_ms", "vision_ms", "tts_ms", "total_ms"} <= b["timings"].keys()


def test_tts_failure_still_returns_answer(client, monkeypatch):
    monkeypatch.setattr(settings, "sarvam_api_key", "sk")
    use_claude(monkeypatch, FakeClaude(claude_reply()))

    async def broken_tts(text, lang):
        raise speech.SpeechError("Netra's voice service failed; the browser voice will read it.")

    monkeypatch.setattr(speech, "synthesize", broken_tts)
    b = client.post("/api/ask", data={"session_id": "s10", "text": "hi"}).json()
    assert b["reply"] and b["audio_mp3_b64"] is None and "browser voice" in b["tts_error"]


def test_corrupt_memory_file_is_kept_aside(tmp_path):
    p = tmp_path / "memory.json"
    p.write_text("{not json")
    store = MemoryStore(p)
    assert store.list() == []
    assert (tmp_path / "memory.corrupt.json").read_text() == "{not json"


def test_landing_then_app(client):
    landing = client.get("/").text
    assert "Go to app" in landing and 'href="/app"' in landing
    app_page = client.get("/app").text
    assert 'id="stage"' in app_page and "/app.js" in app_page
    assert client.get("/app.js").status_code == 200 and client.get("/styles.css").status_code == 200


@pytest.mark.parametrize("said,mode,expected", [
    # guide mode (the assistant): in any mode; "guide me" / "tell me something" only as the whole sentence
    ("Netra, guide me", "tap", "mode_guide"),
    ("Netra guide mode", "hands", "mode_guide"),
    ("guide me", "guide", "mode_guide"),          # already guiding: the phone says so, still no model call
    ("Start guiding.", "paused", "mode_guide"),
    ("Can you tell me something?", "walk", "mode_guide"),
    ("stop walking", "walk", "mode_guide"),       # beats "stop" (pause): leaving walk mode means guide mode
    ("I'm done walking", "walk", "mode_guide"),
    ("exit walking mode", "walk", "mode_guide"),
    ("गाइड मोड", "walk", "mode_guide"),
    ("मुझे कुछ बताओ", "walk", "mode_guide"),
    ("चलना बंद करो", "walk", "mode_guide"),
    ("ಗೈಡ್ ಮಾಡು", "walk", "mode_guide"),
    ("ನೇತ್ರ, ಏನಾದರೂ ಹೇಳು", "walk", "mode_guide"),
    ("ಗೈಡ್ ಮೋಡ್", "paused", "mode_guide"),
    # walk mode (the walking models)
    ("Can you walk me through the road?", "guide", "mode_walk"),
    ("Walk me through", "guide", "mode_walk"),
    ("walk with me", "paused", "mode_walk"),
    ("walking mode", "guide", "mode_walk"),
    ("Netra, navigation mode", "guide", "mode_walk"),
    ("navigate me through the road", "guide", "mode_walk"),
    ("help me cross the road", "guide", "mode_walk"),
    ("guide me through the traffic", "guide", "mode_walk"),
    ("I'm going for a walk", "guide", "mode_walk"),   # the activity: back from shopping to walking
    ("नेत्रा, रास्ता बताओ", "tap", "mode_walk"),
    ("वॉक मोड", "guide", "mode_walk"),
    ("सड़क पार कराओ", "guide", "mode_walk"),
    ("चलने में मदद करो", "guide", "mode_walk"),
    ("ನೇತ್ರ, ದಾರಿ ತೋರಿಸು", "tap", "mode_walk"),
    ("ರಸ್ತೆ ದಾಟಿಸು", "guide", "mode_walk"),
    ("ನಡೆಯೋಕೆ ಸಹಾಯ ಮಾಡು", "guide", "mode_walk"),
    # pause, in walk or guide mode
    ("stop", "walk", "guide_off"),
    ("stop", "guide", "guide_off"),
    ("नेत्रा बंद करो", "walk", "guide_off"),
    ("ನಿಲ್ಲಿಸು", "guide", "guide_off"),
    ("stop", "paused", None),
    ("stop", "tap", None),                        # "stop" only means something while walking or guiding
    # resume what was running: only while paused, and only as the whole sentence
    ("Netra, start", "paused", "guide_on"),
    ("resume", "paused", "guide_on"),
    ("शुरू करो", "paused", "guide_on"),
    ("ಶುರು ಮಾಡು", "paused", "guide_on"),
    ("start", "guide", None),
    ("When does the film start?", "paused", None),  # chatter must not resume
    # not commands
    ("Where is the bus stop?", "walk", None),     # a place on the road, not "stop"
    ("What does the stop sign say?", "guide", None),
    ("navigate to the pharmacy", "guide", None),  # directions: the model / quick_trip
    ("navigate me to the pharmacy", "guide", None),
    ("walk me to the bus stop", "guide", None),
    ("Can you guide me to the bus stop?", "walk", None),
    ("take me to the nearest pharmacy", "guide", None),
    ("tell me something about this temple", "walk", None),
    ("फार्मेसी का रास्ता बताओ", "guide", None),    # the way TO somewhere: directions
    ("ಫಾರ್ಮಸಿಗೆ ದಾರಿ ತೋರಿಸು", "guide", None),
    ("कुछ बताओ इस मंदिर के बारे में", "walk", None),
    ("Netra, what is this?", "tap", None),
    ("is this bus going to the old bus stand", "walk", None),
])
def test_mode_commands(said, mode, expected):
    assert main.detect_command(said, mode) == expected


def test_guide_command_skips_vision_and_wake_word(client, monkeypatch):
    fake = use_claude(monkeypatch, FakeClaude(claude_reply()))
    b = client.post("/api/ask", data={"session_id": "c1", "text": "stop", "mode": "walk", "require_wake": "true"}).json()
    assert b["command"] == "guide_off" and fake.calls == []   # "stop" works without "Netra" while walking
    b = client.post("/api/ask", data={"session_id": "c1", "text": "Netra guide me", "mode": "paused", "require_wake": "true"}).json()
    assert b["command"] == "mode_guide" and fake.calls == []   # paused: "guide me" resumes in guide mode, no model call
    b = client.post("/api/ask", data={"session_id": "c1", "text": "walk me through the road", "mode": "guide"}).json()
    assert b["command"] == "mode_walk" and fake.calls == []


def test_guide_endpoint(client, monkeypatch):
    fake = use_claude(monkeypatch, FakeClaude(claude_reply(reply="Go straight, footpath bends left.", intent="surroundings")))
    data = {"session_id": "gd", "image": JPEG, "language": "hi-IN", "camera_facing": "environment", "objects": "car right approaching"}
    b = client.post("/api/guide", data=data).json()
    assert b["reply"] == "Go straight, footpath bends left."
    text = fake.calls[0]["messages"][-1]["content"][-1]["text"]
    assert "[GUIDE]" in text and "Hindi" in text and "car right approaching" in text
    client.post("/api/guide", data=data)
    assert len(main.guide_sessions["gd"]) == 2 and len(main.sessions["gd"]) == 0   # own history
    r = client.post("/api/guide", data={**data, "image": ""})
    assert r.status_code == 422 or r.status_code == 400


def test_access_code_guards_api_but_not_pages(client, monkeypatch):
    monkeypatch.setattr(settings, "netra_access_code", "4711")
    use_claude(monkeypatch, FakeClaude(claude_reply()))
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["locked"] is True       # health stays open so the app can load
    assert client.get("/").status_code == 200 and client.get("/app").status_code == 200
    r = client.post("/api/ask", data={"session_id": "lk", "text": "hi"})
    assert r.status_code == 401 and "access code" in r.json()["error"]["message"]
    r = client.post("/api/ask", data={"session_id": "lk", "text": "hi"}, headers={"X-Netra-Code": "wrong"})
    assert r.status_code == 401
    assert client.get("/api/memory").status_code == 401
    r = client.post("/api/ask", data={"session_id": "lk", "text": "hi"}, headers={"X-Netra-Code": "4711"})
    assert r.status_code == 200 and r.json()["reply"]


def test_no_access_code_means_open(client):
    assert client.get("/api/health").json()["locked"] is False
    assert client.get("/api/memory").status_code == 200


@pytest.mark.parametrize("said,mode,expected", [
    ("Netra, what's on my left?", "walk", "left"),
    ("what is on my right side", "walk", "right"),
    ("anything in front of me?", "walk", "ahead"),
    ("aage kya hai?", "walk", "ahead"),
    ("मेरे बाएँ क्या है?", "walk", "left"),
    ("ನನ್ನ ಬಲಕ್ಕೆ ಏನಿದೆ?", "walk", "right"),
    ("is the path clear?", "walk", "clear"),
    ("can I walk?", "walk", "clear"),
    ("रास्ता साफ है?", "walk", "clear"),
    ("what's on my left?", "tap", None),        # no live picture outside walk mode -> normal question
    ("what's on my left?", "guide", None),      # guide mode: the model looks at the picture instead
    ("turn left at the shop", "walk", None),  # no question word -> not a scene question
    ("stop", "walk", None),
])
def test_scene_questions(said, mode, expected):
    assert main.detect_scene_question(said, mode) == expected


def test_scene_question_returns_command_and_skip_flag_asks_vision(client, monkeypatch):
    fake = use_claude(monkeypatch, FakeClaude(claude_reply(reply="A medical shop.", intent="surroundings")))
    b = client.post("/api/ask", data={"session_id": "sq", "text": "what's on my left?", "mode": "walk"}).json()
    assert b == {**b, "command": "scene_query", "direction": "left"} and fake.calls == []
    b = client.post("/api/ask", data={"session_id": "sq", "text": "what's on my left?", "mode": "walk", "skip_commands": "true"}).json()
    assert b["reply"] == "A medical shop." and len(fake.calls) == 1


def test_client_log_accepts_small_entries_and_refuses_large_ones(client, caplog):
    caplog.set_level("INFO")
    assert client.post("/api/client-log", json={"event": "camera mute"}).json() == {"logged": True}
    assert "camera mute" in caplog.text
    r = client.post("/api/client-log", content="x" * 5000)
    assert r.status_code == 413 and "too large" in r.json()["error"]["message"]

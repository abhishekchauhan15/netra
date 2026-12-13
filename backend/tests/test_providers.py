"""OpenAI vision + Deepgram/ElevenLabs speech, with fake HTTP (no real calls)."""

import asyncio
import base64
import json
import shutil
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app import main, speech, vision
from app.config import Settings, settings
from app.memory import MemoryStore

REAL_ASYNC_CLIENT = httpx.AsyncClient
JPEG = base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 100).decode()
ANSWER = {
    "reply": "ये Telma 40 है, मार्च 2027 तक ठीक है।", "reply_language": "hi-IN", "status": "answered",
    "intent": "medicine", "scene": "Telma 40 strip", "details": [{"label": "Expiry", "value": "03-2027"}],
    "remember_label": "", "remember_description": "", "memory_match": "",
        "action": {"type": "none", "title": "", "text": "", "phone": "", "starts_at": ""},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "memory", MemoryStore(tmp_path / "memory.json"))
    main.sessions.clear()
    monkeypatch.setattr(settings, "netra_vision_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(settings, "openai_model", "gpt-4o")
    monkeypatch.setattr(settings, "netra_speech_provider", "browser")
    return TestClient(main.app)


class FakeOpenAI:
    def __init__(self, content=None, refusal=None, finish="stop", exc=None):
        self.calls = []
        self._content, self._refusal, self._finish, self._exc = content, refusal, finish, exc
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        msg = SimpleNamespace(content=self._content, refusal=self._refusal)
        return SimpleNamespace(id="chatcmpl-test", model=kw["model"], choices=[SimpleNamespace(message=msg, finish_reason=self._finish)])


def test_openai_request_shape_and_answer(client, monkeypatch):
    fake = FakeOpenAI(content=json.dumps(ANSWER))
    monkeypatch.setattr(vision, "get_openai", lambda: fake)
    r = client.post("/api/ask", data={"session_id": "o1", "text": "yeh kaunsi dawai hai?", "image": JPEG})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["reply"].startswith("ये Telma 40") and b["model"] == "gpt-4o"
    req = fake.calls[0]
    assert req["model"] == "gpt-4o"
    fmt = req["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    msgs = req["messages"]
    assert msgs[0]["role"] == "system" and "Their saved things" in msgs[0]["content"]
    img, txt = msgs[-1]["content"]
    assert img["image_url"]["url"] == "data:image/jpeg;base64," + JPEG and img["image_url"]["detail"] == "high"
    assert "yeh kaunsi dawai hai?" in txt["text"]


def test_openai_follow_up_has_history(client, monkeypatch):
    fake = FakeOpenAI(content=json.dumps(ANSWER))
    monkeypatch.setattr(vision, "get_openai", lambda: fake)
    client.post("/api/ask", data={"session_id": "o2", "text": "what is this?", "image": JPEG})
    client.post("/api/ask", data={"session_id": "o2", "text": "expiry kab hai?"})
    msgs = fake.calls[1]["messages"]
    assert msgs[1] == {"role": "user", "content": "what is this?"}
    assert json.loads(msgs[2]["content"])["scene"] == "Telma 40 strip"


def test_openai_refusal_and_bad_key(client, monkeypatch):
    monkeypatch.setattr(vision, "get_openai", lambda: FakeOpenAI(refusal="I can't help with that."))
    assert client.post("/api/ask", data={"session_id": "o3", "text": "hi"}).status_code == 422
    resp = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    exc = openai.AuthenticationError("bad key", response=resp, body=None)
    monkeypatch.setattr(vision, "get_openai", lambda: FakeOpenAI(exc=exc))
    r = client.post("/api/ask", data={"session_id": "o3", "text": "hi"})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["error"]["message"]


def test_openai_missing_key_is_actionable(client, monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(vision, "_openai", None)
    r = client.post("/api/ask", data={"session_id": "o4", "text": "hi"})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["error"]["message"]


def test_health_reports_providers(client, monkeypatch):
    monkeypatch.setattr(settings, "netra_speech_provider", "deepgram_elevenlabs")
    monkeypatch.setattr(settings, "deepgram_api_key", "dg")
    monkeypatch.setattr(settings, "elevenlabs_api_key", "el")
    monkeypatch.setattr(settings, "elevenlabs_voice_id", "")
    h = client.get("/api/health").json()
    # no voice id yet -> STT on the server, voice in the browser
    assert h == {**h, "vision": True, "vision_provider": "openai", "model": "gpt-4o", "stt": "deepgram", "tts": "browser"}


# ---------------------------------------------------------------- Deepgram + ElevenLabs over fake HTTP
def mock_http(monkeypatch, handler):
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(speech.httpx, "AsyncClient", lambda **kw: REAL_ASYNC_CLIENT(transport=httpx.MockTransport(wrapped), **kw))
    return seen


def deepgram_body(words):
    return {"results": {"channels": [{"alternatives": [{
        "transcript": " ".join(w for w, _ in words),
        "words": [{"word": w, "language": lang} for w, lang in words]}]}]}}


def test_deepgram_kannada_dominant_language(monkeypatch):
    monkeypatch.setattr(settings, "netra_speech_provider", "deepgram_elevenlabs")
    monkeypatch.setattr(settings, "deepgram_api_key", "dg-key")
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, json=deepgram_body(
        [("Netra", "en"), ("ಇದು", "kn"), ("ಎಷ್ಟು", "kn"), ("ರೂಪಾಯಿ", "kn")])))
    import asyncio
    text, lang = asyncio.run(speech.transcribe(b"RIFFwav"))
    assert text == "Netra ಇದು ಎಷ್ಟು ರೂಪಾಯಿ" and lang == "kn-IN"
    req = seen[0]
    assert req.headers["Authorization"] == "Token dg-key" and req.headers["Content-Type"] == "audio/wav"
    assert req.url.params["model"] == "nova-3" and req.url.params["language"] == "multi"
    terms = req.url.params.get_list("keyterm")
    assert "Netra" in terms and all(t.isascii() for t in terms) and req.content == b"RIFFwav"


def test_deepgram_errors_are_readable(monkeypatch):
    monkeypatch.setattr(settings, "netra_speech_provider", "deepgram_elevenlabs")
    monkeypatch.setattr(settings, "deepgram_api_key", "dg-key")
    import asyncio
    for code, needle in [(401, "DEEPGRAM_API_KEY"), (402, "out of credit"), (500, "say it again")]:
        mock_http(monkeypatch, lambda r, c=code: httpx.Response(c, json={"err_msg": "x"}))
        with pytest.raises(speech.SpeechError) as e:
            asyncio.run(speech.transcribe(b"RIFF"))
        assert needle in e.value.message


def test_elevenlabs_tts_request(monkeypatch):
    monkeypatch.setattr(settings, "netra_speech_provider", "deepgram_elevenlabs")
    monkeypatch.setattr(settings, "elevenlabs_api_key", "el-key")
    monkeypatch.setattr(settings, "elevenlabs_voice_id", "voice123")
    seen = mock_http(monkeypatch, lambda r: httpx.Response(200, content=b"ID3mp3"))
    import asyncio
    b64 = asyncio.run(speech.synthesize("ಐನೂರು ರೂಪಾಯಿ", "kn-IN"))
    assert base64.b64decode(b64) == b"ID3mp3"
    req = seen[0]
    assert req.url.path == "/v1/text-to-speech/voice123" and req.headers["xi-api-key"] == "el-key"
    assert json.loads(req.content) == {"text": "ಐನೂರು ರೂಪಾಯಿ", "model_id": "eleven_v4_turbo", "language_code": "kn"}
    # A language ElevenLabs has no voice for -> browser speaks it, no request made
    assert asyncio.run(speech.synthesize("hola", "es-IN")) is None and len(seen) == 1


# ---------------------------------------------------------------- Gemini (fake client, no network)
from google.genai import errors as genai_errors


class FakeGemini:
    def __init__(self, text=None, finish="STOP", block=None, exc=None):
        self.calls = []
        self._text, self._finish, self._block, self._exc = text, finish, block, exc
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._gen))

    async def _gen(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return SimpleNamespace(
            text=self._text, response_id="gem-1", model_version=kw["model"],
            prompt_feedback=SimpleNamespace(block_reason=self._block) if self._block else None,
            candidates=[SimpleNamespace(finish_reason=f"FinishReason.{self._finish}")],
        )


@pytest.fixture
def gclient(client, monkeypatch):
    monkeypatch.setattr(settings, "netra_vision_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "g-test")
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.5-flash-lite")
    return client


def test_gemini_request_shape_and_answer(gclient, monkeypatch):
    fake = FakeGemini(text=json.dumps(ANSWER))
    monkeypatch.setattr(vision, "get_gemini", lambda: fake)
    r = gclient.post("/api/ask", data={"session_id": "g1", "text": "yeh kaunsi dawai hai?", "image": JPEG})
    assert r.status_code == 200, r.text
    assert r.json()["reply"].startswith("ये Telma 40") and r.json()["model"] == "gemini-3.5-flash-lite"
    kw = fake.calls[0]
    cfg = kw["config"]
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema["required"]
    assert "Their saved things" in cfg.system_instruction
    assert str(cfg.thinking_config.thinking_level).endswith("MINIMAL")
    last = kw["contents"][-1]
    assert last.role == "user"
    assert last.parts[0].inline_data.mime_type == "image/jpeg" and last.parts[0].inline_data.data == base64.b64decode(JPEG)
    assert "yeh kaunsi dawai hai?" in last.parts[1].text
    assert gclient.get("/api/health").json()["model"] == "gemini-3.5-flash-lite"


def test_gemini_history_roles(gclient, monkeypatch):
    fake = FakeGemini(text=json.dumps(ANSWER))
    monkeypatch.setattr(vision, "get_gemini", lambda: fake)
    gclient.post("/api/ask", data={"session_id": "g2", "text": "what is this?", "image": JPEG})
    gclient.post("/api/ask", data={"session_id": "g2", "text": "expiry kab hai?"})
    c = fake.calls[1]["contents"]
    assert [x.role for x in c] == ["user", "model", "user"]
    assert json.loads(c[1].parts[0].text)["scene"] == "Telma 40 strip"


@pytest.mark.parametrize("fake,status", [
    (FakeGemini(text=None, block="SAFETY"), 422),
    (FakeGemini(text="{}", finish="SAFETY"), 422),
    (FakeGemini(text='{"reply": "cut', finish="MAX_TOKENS"), 503),   # 502 inside, sent as 503 so the tunnel keeps the message
    (FakeGemini(text="not json"), 503),
])
def test_gemini_bad_answers_are_readable(gclient, monkeypatch, fake, status):
    monkeypatch.setattr(vision, "get_gemini", lambda: fake)
    r = gclient.post("/api/ask", data={"session_id": "g3", "text": "hi"})
    assert r.status_code == status and r.json()["error"]["message"]


def test_gemini_bad_key_and_missing_key(gclient, monkeypatch):
    exc = genai_errors.ClientError(401, {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "API key not valid"}})
    monkeypatch.setattr(vision, "get_gemini", lambda: FakeGemini(exc=exc))
    r = gclient.post("/api/ask", data={"session_id": "g4", "text": "hi"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["error"]["message"]


def test_gemini_missing_key_is_actionable(gclient, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "gemini_vertex_project", "")
    monkeypatch.setattr(vision, "_gemini", None)
    r = gclient.post("/api/ask", data={"session_id": "g5", "text": "hi"})
    assert r.status_code == 503 and "aistudio.google.com" in r.json()["error"]["message"]


def test_gemini_busy_retries_then_falls_back(gclient, monkeypatch):
    class Busy(FakeGemini):
        async def _gen(self, **kw):
            if len(self.calls) < 2:
                self.calls.append(kw)
                raise genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
            return await super()._gen(**kw)   # records the call itself
    fake = Busy(text=json.dumps(ANSWER))
    monkeypatch.setattr(vision, "get_gemini", lambda: fake)
    monkeypatch.setattr(vision.asyncio, "sleep", lambda s: asyncio_noop())
    r = gclient.post("/api/ask", data={"session_id": "busy", "text": "hi"})
    assert r.status_code == 200, r.text
    assert [c["model"] for c in fake.calls] == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", settings.gemini_fallback_model]


async def asyncio_noop():
    return None


# ---------------------------------------------------------------- fallback providers (NETRA_VISION_FALLBACKS)
BUSY = genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
DEAD_KEY = genai_errors.ClientError(401, {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "service account disabled"}})


@pytest.fixture
def fallback(gclient, monkeypatch):
    """Gemini first, OpenAI next; returns (set Gemini's fake, the OpenAI fake)."""
    monkeypatch.setattr(settings, "netra_vision_fallbacks", "openai")
    gpt = FakeOpenAI(content=json.dumps({**ANSWER, "reply": "From the fallback."}))
    monkeypatch.setattr(vision, "get_openai", lambda: gpt)
    monkeypatch.setattr(vision.asyncio, "sleep", lambda s: asyncio_noop())

    def gemini(fake):
        monkeypatch.setattr(vision, "get_gemini", lambda: fake)
        return fake
    return gemini, gpt


@pytest.mark.parametrize("exc", [BUSY, httpx.ReadTimeout("slow"), DEAD_KEY], ids=["busy-503", "timeout", "dead-key-401"])
def test_a_failing_gemini_falls_back_to_openai_at_once(gclient, fallback, exc, caplog):
    gemini, gpt = fallback
    caplog.set_level("INFO", logger="netra.vision")
    g = gemini(FakeGemini(exc=exc))
    r = gclient.post("/api/ask", data={"session_id": "fb1", "text": "what is this?", "image": JPEG})
    assert r.status_code == 200, r.text
    assert r.json()["reply"] == "From the fallback." and r.json()["model"] == "gpt-4o"
    assert len(g.calls) == 1   # no Gemini retry when another provider is next: that's seconds of silence
    assert len(gpt.calls) == 1 and gpt.calls[0]["messages"][-1]["content"][0]["type"] == "image_url"   # the picture goes too
    assert "asking gpt-4o instead" in caplog.text and "answered by the fallback gpt-4o" in caplog.text


def test_a_refusal_is_not_asked_again_elsewhere(gclient, fallback):
    gemini, gpt = fallback
    gemini(FakeGemini(text=None, block="SAFETY"))
    r = gclient.post("/api/ask", data={"session_id": "fb2", "text": "hi"})
    assert r.status_code == 422 and gpt.calls == []


def test_gemini_out_of_quota_still_tries_its_other_model_first(gclient, fallback):
    gemini, gpt = fallback

    class Quota(FakeGemini):
        async def _gen(self, **kw):
            if not self.calls:
                self.calls.append(kw)
                raise genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}})
            return await super()._gen(**kw)
    g = gemini(Quota(text=json.dumps(ANSWER)))
    r = gclient.post("/api/ask", data={"session_id": "fb3", "text": "hi"})
    assert r.status_code == 200 and [c["model"] for c in g.calls] == ["gemini-3.5-flash-lite", settings.gemini_fallback_model]
    assert gpt.calls == []


def test_a_fallback_without_a_key_is_skipped_and_gemini_retries_as_before(gclient, fallback, monkeypatch):
    gemini, gpt = fallback
    monkeypatch.setattr(settings, "openai_api_key", "")
    assert vision.chain() == ["gemini"] and vision.fallback_labels() == []
    g = gemini(FakeGemini(exc=BUSY))
    r = gclient.post("/api/ask", data={"session_id": "fb4", "text": "hi"})
    assert r.status_code == 503 and "vision service had a problem" in r.json()["error"]["message"]
    assert len(g.calls) == 3 and gpt.calls == []   # same model twice, then Gemini's own fallback model


def test_when_every_provider_fails_the_main_ones_error_is_said(gclient, fallback, monkeypatch, caplog):
    gemini, _ = fallback
    gemini(FakeGemini(exc=DEAD_KEY))
    resp = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    monkeypatch.setattr(vision, "get_openai", lambda: FakeOpenAI(exc=openai.AuthenticationError("bad key", response=resp, body=None)))
    r = gclient.post("/api/ask", data={"session_id": "fb5", "text": "hi"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["error"]["message"]
    assert "Every vision provider failed" in caplog.text and "OPENAI_API_KEY" in caplog.text


def test_fallback_order_and_names_are_checked(monkeypatch):
    monkeypatch.setattr(settings, "netra_vision_provider", "gemini")
    monkeypatch.setattr(settings, "netra_vision_fallbacks", "claude,openai,gemini")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert vision.chain() == ["gemini", "openai"]
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant")
    assert vision.chain() == ["gemini", "claude", "openai"]
    assert Settings(_env_file=None, netra_vision_fallbacks=" OpenAI , claude").netra_vision_fallbacks == "openai,claude"
    with pytest.raises(ValueError, match="NETRA_VISION_FALLBACKS has gpt5: use claude, openai or gemini"):
        Settings(_env_file=None, netra_vision_fallbacks="openai,gpt5")


@pytest.mark.skipif(not shutil.which("say"), reason="needs macOS")
@pytest.mark.parametrize("lang,text", [("en-IN", "-v Stop. Person ahead, 1 metre."), ("hi-IN", "रुकिए।"), ("kn-IN", "ನಿಲ್ಲಿ.")])
def test_mac_voice_returns_m4a(monkeypatch, lang, text):
    monkeypatch.setattr(settings, "netra_speech_provider", "browser")
    monkeypatch.setattr(settings, "netra_mac_voice", True)
    assert speech.tts_provider() == "mac"
    audio = base64.b64decode(asyncio.run(speech.synthesize(text, lang)))
    assert audio[4:8] == b"ftyp" and len(audio) > 2000
    assert asyncio.run(speech.synthesize("x", "mr-IN")) is None   # no Marathi voice: the browser reads it


def test_gemini_out_of_quota_goes_straight_to_the_fallback(client, monkeypatch):
    monkeypatch.setattr(settings, "netra_vision_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "k")
    used = []

    async def generate(model, **kw):
        used.append(model)
        if model == settings.gemini_model:
            raise genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}})
        return SimpleNamespace(text=json.dumps(ANSWER), prompt_feedback=None, model_version=model, response_id="r",
                               candidates=[SimpleNamespace(finish_reason="STOP")])
    fake = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(vision, "get_gemini", lambda: fake)
    assert client.post("/api/ask", data={"session_id": "q", "text": "what is this?"}).status_code == 200
    assert used == [settings.gemini_model, settings.gemini_fallback_model]
    monkeypatch.setattr(settings, "gemini_fallback_model", settings.gemini_model)   # no second model to try
    assert client.post("/api/ask", data={"session_id": "q", "text": "what is this?"}).status_code == 429


def test_too_many_names_never_stop_it_from_hearing(monkeypatch):
    asked, real = [], httpx.AsyncClient
    heard = {"results": {"channels": [{"alternatives": [{"transcript": "take me home", "words": [{"language": "en"}]}]}]}}

    def deepgram(req):
        asked.append(req.url.params.get_list("keyterm"))
        return httpx.Response(400, json={"err_msg": "Bad Request: Keyterm limit exceeded."}) if len(asked) == 1 else httpx.Response(200, json=heard)
    monkeypatch.setattr(speech.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(deepgram)))
    assert asyncio.run(speech._deepgram_stt(b"RIFF", ["Vidyanagar", "ವಿದ್ಯಾನಗರ"] + [f"Very Long Area Name {i}" for i in range(99)])) == ("take me home", "en-IN")
    assert "Vidyanagar" in asked[0] and "ವಿದ್ಯಾನಗರ" not in asked[0] and sum(map(len, asked[0])) < 550
    assert asked[1] == speech.DEEPGRAM_KEYTERMS


def test_a_slow_gemini_tries_the_other_model_then_says_so_instead_of_crashing(monkeypatch):
    """2026-12-12: the SDK's httpx2.ReadTimeout went uncaught and the question ended in a 500."""
    import httpx2
    tried = []

    async def slow(model, contents, config):
        tried.append(model)
        raise httpx2.ReadTimeout("timed out")
    fake = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=slow)))
    monkeypatch.setattr(vision, "get_gemini", lambda: fake)
    monkeypatch.setattr(settings, "netra_vision_provider", "gemini")
    with pytest.raises(vision.VisionError, match="took too long") as e:
        asyncio.run(vision.answer("hi", "en-IN", None, [], []))
    assert e.value.status == 504 and tried == [settings.gemini_model, settings.gemini_fallback_model]


def test_tts_override_speaks_with_sarvam_while_deepgram_listens(monkeypatch):
    monkeypatch.setattr(settings, "netra_speech_provider", "deepgram_elevenlabs")
    monkeypatch.setattr(settings, "deepgram_api_key", "dg")
    monkeypatch.setattr(settings, "elevenlabs_voice_id", "")
    monkeypatch.setattr(settings, "netra_tts_provider", "sarvam")
    monkeypatch.setattr(settings, "sarvam_api_key", "sk")
    assert (speech.stt_provider(), speech.tts_provider()) == ("deepgram", "sarvam")


def test_tts_override_without_its_key_falls_back_and_logs(monkeypatch, caplog):
    monkeypatch.setattr(settings, "netra_tts_provider", "sarvam")
    monkeypatch.setattr(settings, "sarvam_api_key", "")
    monkeypatch.setattr(settings, "netra_mac_voice", False)
    assert speech.tts_provider() == "browser"
    assert "NETRA_TTS_PROVIDER=sarvam" in caplog.text


# ---------------------------------------------------------------- Sarvam out of credit: the Mac voice, not the phone's
def _sarvam_402(monkeypatch):
    real = httpx.AsyncClient
    out_of_credit = httpx.Response(402, json={"error": {"message": "No credits available.", "code": "insufficient_quota_error"}})
    monkeypatch.setattr(speech.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(lambda r: out_of_credit)))
    monkeypatch.setattr(speech.settings, "netra_tts_provider", "sarvam")
    monkeypatch.setattr(speech.settings, "sarvam_api_key", "test-key")


def test_sarvam_out_of_credit_speaks_with_the_mac_voice(monkeypatch, caplog):
    _sarvam_402(monkeypatch)
    monkeypatch.setattr(speech.settings, "netra_mac_voice", True)
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/say")
    said = []

    async def mac(text, language):
        said.append((text, language))
        return "bWFj"
    monkeypatch.setattr(speech, "_mac_tts", mac)
    assert asyncio.run(speech.synthesize("Guide mode.", "en-IN")) == "bWFj"
    assert said == [("Guide mode.", "en-IN")]
    assert "out of credit" in caplog.text and "Mac voice instead" in caplog.text


def test_sarvam_out_of_credit_without_a_mac_voice_says_what_to_do(monkeypatch):
    _sarvam_402(monkeypatch)
    monkeypatch.setattr(speech.settings, "netra_mac_voice", False)
    with pytest.raises(speech.SpeechError, match="out of credit: top it up, or set NETRA_TTS_PROVIDER=mac"):
        asyncio.run(speech.synthesize("Guide mode.", "en-IN"))

"""The streaming voice pipeline (voice.py, /ws/voice): the wire protocol and the decisions around respond().
Deepgram, Sarvam and the pipeline itself aren't run here (no keys, no network): those parts are checked on the Mac."""

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    OutputAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.transcriptions.language import Language
from starlette.websockets import WebSocketDisconnect

from app import assistant, main, places, voice
from app.config import settings
from app.memory import MemoryStore
from app.vision import VisionError

client = TestClient(main.app)


# ---------------------------------------------------------------- serializer
async def _round_trip(data):
    s = voice.PhoneSerializer()
    return await s.deserialize(data)


def test_phone_audio_becomes_16k_input_audio():
    frame = asyncio.run(_round_trip(b"\x00\x01" * 320))
    assert isinstance(frame, InputAudioRawFrame)
    assert frame.sample_rate == 16000 and frame.num_channels == 1 and len(frame.audio) == 640


def test_phone_json_becomes_a_message_frame():
    frame = asyncio.run(_round_trip(json.dumps({"type": "tap"})))
    assert isinstance(frame, InputTransportMessageFrame) and frame.message == {"type": "tap"}


@pytest.mark.parametrize("bad", ["not json", json.dumps([1, 2]), json.dumps({"no": "type"}), json.dumps({"type": 3})])
def test_bad_phone_text_is_dropped_not_crashed(bad):
    assert asyncio.run(_round_trip(bad)) is None


def test_server_frames_serialize_for_the_phone():
    s = voice.PhoneSerializer()

    async def go():
        audio = await s.serialize(OutputAudioRawFrame(audio=b"\x01\x02" * 10, sample_rate=24000, num_channels=1))
        msg = await s.serialize(OutputTransportMessageFrame(message={"type": "answer", "reply": "hi"}))
        urgent = await s.serialize(OutputTransportMessageUrgentFrame(message={"type": "snap"}))
        cut = await s.serialize(InterruptionFrame())
        other = await s.serialize(TTSSpeakFrame("x"))
        return audio, msg, urgent, cut, other

    audio, msg, urgent, cut, other = asyncio.run(go())
    assert audio == b"\x01\x02" * 10
    assert json.loads(msg) == {"type": "answer", "reply": "hi"}
    assert json.loads(urgent) == {"type": "snap"}
    assert json.loads(cut) == {"type": "interrupt"}
    assert other is None


# ---------------------------------------------------------------- small decisions
def test_spoken_only_for_real_replies():
    assert voice.is_spoken({"reply": "It's a 500 rupee note."})
    assert not voice.is_spoken({"reply": "", "command": "guide_off", "transcript": "stop"})
    assert not voice.is_spoken({"command": "need_location", "reply": "x"})
    assert not voice.is_spoken({"ignored": True, "reason": "no_wake_word", "reply": "x"})


def test_wake_word_needed_only_when_paused_and_not_tapped():
    assert voice.needs_wake("paused", False)
    assert not voice.needs_wake("paused", True)
    assert not voice.needs_wake("guide", False)
    assert not voice.needs_wake("walk", False)


def test_code_check(monkeypatch):
    assert voice.code_ok("")   # no code configured: open
    monkeypatch.setattr(settings, "netra_access_code", "1234")
    assert voice.code_ok("1234") and not voice.code_ok("") and not voice.code_ok("4321")


def test_unavailable_reasons_are_readable(monkeypatch):
    assert "Deepgram" in voice.why_unavailable()          # defaults: no keys at all
    monkeypatch.setattr(settings, "deepgram_api_key", "k")
    assert "Sarvam" in voice.why_unavailable()
    monkeypatch.setattr(settings, "netra_tts_provider", "sarvam")
    monkeypatch.setattr(settings, "sarvam_api_key", "k")
    assert voice.why_unavailable() == "" and voice.available()


# ---------------------------------------------------------------- the brain
class Recorder:
    """A Brain whose outgoing frames are collected instead of pushed down a pipeline."""

    def __init__(self, respond, decode_image=lambda b64, what: b64 or None):
        self.brain = voice.Brain("sess-1234", respond, decode_image)
        self.frames = []

        async def push(frame, direction=None):
            self.frames.append(frame)

        self.brain.push_frame = push

    def messages(self):
        return [f.message for f in self.frames if isinstance(f, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame))]


def test_answer_sends_the_body_then_speaks_in_the_reply_language():
    calls = []

    async def respond(session_id, question, lang, **kw):
        calls.append((session_id, question, lang, kw))
        return {"transcript": question, "reply": "यह पाँच सौ का नोट है।", "reply_language": "hi-IN", "status": "answered", "intent": "money"}

    rec = Recorder(respond)

    async def go():
        snap = asyncio.get_running_loop().create_future()
        snap.set_result(("/9j/AAA", "/9j/BBB"))
        rec.brain.ctx.update({"mode": "guide", "lat": "12.9", "lon": "77.6"})
        await rec.brain.answer("yeh kitne ka note hai", "hi-IN", snap, {})

    asyncio.run(go())
    sid, q, lang, kw = calls[0]
    assert (sid, q, lang) == ("sess-1234", "yeh kitne ka note hai", "hi-IN")
    assert kw["frame"] == "/9j/AAA" and kw["thumb_b64"] == "/9j/BBB" and kw["want_audio"] is False
    assert kw["lat"] == 12.9 and kw["lon"] == 77.6 and kw["require_wake"] is False
    answer = rec.messages()[0]
    assert answer["type"] == "answer" and answer["spoken"] is True and answer["reply"] == "यह पाँच सौ का नोट है।"
    settings_frame, speak = [f for f in rec.frames if isinstance(f, (TTSUpdateSettingsFrame, TTSSpeakFrame))]
    assert settings_frame.delta.language == Language.HI_IN
    assert speak.text == "यह पाँच सौ का नोट है।"


def test_commands_are_sent_but_not_spoken():
    async def respond(*a, **kw):
        return {"command": "guide_off", "transcript": "stop", "heard_language": "en-IN"}

    rec = Recorder(respond)
    asyncio.run(rec.brain.answer("stop", "en-IN", None, {}))
    assert rec.messages() == [{"type": "answer", "command": "guide_off", "transcript": "stop", "heard_language": "en-IN", "spoken": False}]
    assert not any(isinstance(f, TTSSpeakFrame) for f in rec.frames)


def test_paused_without_tap_needs_the_wake_word_and_a_tap_is_used_once():
    seen = []

    async def respond(*a, **kw):
        seen.append(kw["require_wake"])
        return {"ignored": True, "reason": "no_wake_word", "transcript": "hello"}

    rec = Recorder(respond)
    rec.brain.ctx["mode"] = "paused"
    asyncio.run(rec.brain.on_message({"type": "tap"}))
    asyncio.run(rec.brain.answer("hello", "en-IN", None, {}))
    asyncio.run(rec.brain.answer("hello", "en-IN", None, {}))
    assert seen == [False, True]


def test_missing_picture_is_waited_for_briefly_then_answered_without(monkeypatch):
    monkeypatch.setattr(voice, "SNAP_WAIT_S", 0.05)
    got = []

    async def respond(*a, **kw):
        got.append(kw["frame"])
        return {"reply": "ok", "reply_language": "en-IN"}

    rec = Recorder(respond)

    async def go():
        await rec.brain.answer("what is this", "en-IN", asyncio.get_running_loop().create_future(), {})

    asyncio.run(go())
    assert got == [None]
    assert rec.messages()[0]["spoken"] is True


def test_errors_reach_the_phone_as_readable_messages():
    async def respond(*a, **kw):
        raise VisionError("The vision model took too long to look. Ask again.", 504)

    rec = Recorder(respond)
    asyncio.run(rec.brain.answer("what is this", "en-IN", None, {}))
    assert rec.messages() == [{"type": "error", "message": "The vision model took too long to look. Ask again."}]


def test_snap_message_fills_the_picture_and_context():
    async def respond(*a, **kw):
        return {"reply": "ok", "reply_language": "en-IN"}

    rec = Recorder(respond)

    async def go():
        rec.brain.snap = asyncio.get_running_loop().create_future()
        await rec.brain.on_message({"type": "snap", "image": "/9j/img", "thumb": "", "mode": "paused", "activity": "shop",
                                    "navigating": True, "tapped": True})
        return rec.brain.snap.result()

    assert asyncio.run(go()) == ("/9j/img", "")
    assert rec.brain.ctx["mode"] == "paused" and rec.brain.ctx["activity"] == "shop" and rec.brain.ctx["navigating"] is True
    assert rec.brain.tapped is True


def test_typed_ask_without_text_is_refused_readably():
    async def respond(*a, **kw):
        raise AssertionError("must not be called")

    rec = Recorder(respond)
    asyncio.run(rec.brain.on_message({"type": "ask", "text": "  "}))
    assert rec.messages()[0]["type"] == "error" and "empty" in rec.messages()[0]["message"]


# ---------------------------------------------------------------- the endpoint
def test_health_reports_the_voice_pipeline():
    body = client.get("/api/health").json()
    assert body["voice"] is False   # default settings: no Deepgram or Sarvam keys


def test_ws_with_wrong_code_is_closed_4401(monkeypatch):
    monkeypatch.setattr(settings, "netra_access_code", "1234")
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws/voice?session=abc&code=0000") as ws:
            ws.receive_text()
    assert e.value.code == voice.CLOSE_WRONG_CODE
    assert "access code" in (e.value.reason or "")


def test_ws_when_unavailable_is_closed_4404_with_the_reason():
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws/voice?session=abc") as ws:
            ws.receive_text()
    assert e.value.code == voice.CLOSE_UNAVAILABLE
    assert "Deepgram" in (e.value.reason or "")


# ---------------------------------------------------------------- saying what's happening while the answer is found
def _said(rec):
    return [f.text for f in rec.frames if isinstance(f, TTSSpeakFrame)]


def test_a_progress_line_is_sent_then_spoken():
    rec = Recorder(None)
    asyncio.run(rec.brain.progress("Okay, let me look this up for you.", "en-IN"))
    assert rec.messages() == [{"type": "progress", "text": "Okay, let me look this up for you.", "language": "en-IN"}]
    assert [type(f) for f in rec.frames] == [OutputTransportMessageFrame, TTSUpdateSettingsFrame, TTSSpeakFrame]


def test_an_optional_line_is_skipped_once_something_was_said_for_this_question():
    rec = Recorder(None)

    async def go():
        await rec.brain.progress("You're at 60 Feet Road.", "en-IN")
        await rec.brain.progress("One moment.", "en-IN", optional=True)    # already talking about this question
        await rec.brain._turn_started()                                    # a new question
        await rec.brain.progress("One moment.", "en-IN", optional=True)
    asyncio.run(go())
    assert _said(rec) == ["You're at 60 Feet Road.", "One moment."]


@pytest.mark.parametrize("lang,short", [("en-IN", "en"), ("hi-IN", "hi"), ("kn-IN", "kn"), ("te", "en")])
def test_a_slow_answer_gets_a_filler_first(monkeypatch, lang, short):
    monkeypatch.setattr(voice, "FILLER_AFTER_S", 0.05)

    async def respond(*a, **kw):
        await asyncio.sleep(0.3)
        return {"reply": "A chair, one step ahead.", "reply_language": "en-IN"}

    rec = Recorder(respond)
    asyncio.run(rec.brain.answer("what is in front", lang, None, {}))
    assert [m["type"] for m in rec.messages()] == ["progress", "answer"]
    first, answer = _said(rec)
    assert first in assistant.FILLERS["wait"][short] and answer == "A chair, one step ahead."


def test_a_quick_answer_gets_no_filler(monkeypatch):
    monkeypatch.setattr(voice, "FILLER_AFTER_S", 0.2)

    async def respond(*a, **kw):
        return {"reply": "ok", "reply_language": "en-IN"}

    rec = Recorder(respond)

    async def go():
        await rec.brain.answer("hi", "en-IN", None, {})
        await asyncio.sleep(0.3)   # the timer would have fired by now if it hadn't been stopped
    asyncio.run(go())
    assert [m["type"] for m in rec.messages()] == ["answer"] and _said(rec) == ["ok"]


def test_the_filler_counts_from_when_a_spoken_question_ended_but_not_for_a_typed_one():
    async def respond(*a, **kw):
        await asyncio.sleep(0.15)
        return {"reply": "ok", "reply_language": "en-IN"}

    spoken = Recorder(respond)
    spoken.brain.turn_ended_at = time.perf_counter() - voice.FILLER_AFTER_S   # they stopped talking long enough ago
    asyncio.run(spoken.brain.answer("what is this", "en-IN", None, {"turn": True}))
    assert _said(spoken)[0] in assistant.FILLERS["wait"]["en"] and _said(spoken)[1:] == ["ok"]

    typed = Recorder(respond)
    typed.brain.turn_ended_at = time.perf_counter() - 60                      # an old turn: not this question's
    asyncio.run(typed.brain.answer("what is this", "en-IN", None, {}))
    assert _said(typed) == ["ok"]


def test_no_filler_after_a_progress_line_and_the_offer_is_remembered(monkeypatch):
    monkeypatch.setattr(voice, "FILLER_AFTER_S", 0.05)
    seen = []

    async def respond(*a, progress, **kw):
        seen.append(kw["route_offered"])
        await progress("Okay, let me look this up for you.", "en-IN", optional=True)
        await asyncio.sleep(0.2)
        return {"reply": "The nearest pharmacy is Apollo Pharmacy.", "reply_language": "en-IN",
                "action": {"type": "route_offer", "to": [12.887, 77.648]}}

    rec = Recorder(respond)
    assert rec.brain.ctx["route_offered"] is False
    asyncio.run(rec.brain.answer("nearest pharmacy", "en-IN", None, {}))
    assert _said(rec) == ["Okay, let me look this up for you.", "The nearest pharmacy is Apollo Pharmacy."]   # no "One moment."
    # The phone's own note that a route is on offer comes with its next picture, maybe late: "yes" must still start it.
    assert rec.brain.ctx["route_offered"] is True
    asyncio.run(rec.brain.answer("yes", "en-IN", None, {}))
    assert seen == [False, True]


def test_a_place_question_does_not_wait_for_the_picture(monkeypatch):
    monkeypatch.setattr(voice, "SNAP_WAIT_S", 5)
    got = []

    async def respond(*a, **kw):
        got.append(kw["frame"])
        return {"command": "need_location", "transcript": "What is the nearest pharmacy?", "heard_language": "en-IN"}

    rec = Recorder(respond)

    async def go():
        t = time.perf_counter()
        await rec.brain.answer("What is the nearest pharmacy?", "en-IN", asyncio.get_running_loop().create_future(), {})
        return time.perf_counter() - t
    assert asyncio.run(go()) < 1 and got == [None]


def test_nearest_pharmacy_through_the_real_respond(tmp_path, monkeypatch):
    """Brain + main.respond, the map faked: what the phone receives and hears, in order."""
    monkeypatch.setattr(main, "memory", MemoryStore(tmp_path / "memory.json"))
    monkeypatch.setattr(main, "waiting_for_location", {})
    main.sessions.clear()

    async def no_model(*a, **kw):
        raise AssertionError("the model must not be asked for the nearest pharmacy")

    async def nearby(kind, lat, lon):
        return {"name": "Apollo Pharmacy", "area": "60 Feet Road", "lat": 12.8870, "lon": 77.6480}

    async def route(*a):
        return {"distance_m": 420, "minutes": 6, "line": [], "steps": []}

    async def address(lat, lon):
        return {"name": "", "road": "60 Feet Road", "area": "Singasandra", "city": "Bengaluru"}
    monkeypatch.setattr(main.vision, "answer", no_model)
    monkeypatch.setattr(places, "nearby", nearby)
    monkeypatch.setattr(places, "route", route)
    monkeypatch.setattr(places, "address", address)

    rec = Recorder(main.respond)
    rec.brain.ctx.update({"lat": 12.88558, "lon": 77.64733})
    asyncio.run(rec.brain.answer("What is the nearest pharmacy?", "en-IN", None, {}))
    assert [m["type"] for m in rec.messages()] == ["progress", "progress", "answer"]
    assert _said(rec)[0] in assistant.FILLERS["looking"]["en"]
    assert _said(rec)[1:] == [
        "You're at 60 Feet Road, Singasandra. Let me find the nearest pharmacy.",
        "The nearest pharmacy is Apollo Pharmacy, 60 Feet Road. It's 420 metres away, about 6 minutes on foot. Do you want to go there?",
    ]
    assert rec.messages()[-1]["action"]["type"] == "route_offer" and rec.brain.ctx["route_offered"] is True



@pytest.mark.parametrize("body,mode", [
    ({"reply": "The nearest pharmacy is Apollo. Do you want to go there?", "switch_mode": "guide"}, "guide"),
    ({"command": "trip_yes"}, "walk"),
    ({"command": "mode_guide"}, "guide"),
    ({"command": "guide_off"}, "paused"),
    ({"reply": "A chair.", "switch_mode": None}, "walk"),      # no switch: stays
])
def test_the_server_keeps_the_mode_in_step_with_what_it_told_the_phone(monkeypatch, body, mode):
    async def respond(*a, **kw):
        return {"reply_language": "en-IN", **body}
    rec = Recorder(respond)
    rec.brain.ctx["mode"] = "walk"

    async def no_speech(*a, **kw):
        return None
    monkeypatch.setattr(rec.brain, "say", no_speech)
    asyncio.run(rec.brain.answer("a question", "en-IN", None, {}))
    assert rec.brain.ctx["mode"] == mode


# ---------------------------------------------------------------- a language nobody here speaks, and the turn's audio
@pytest.mark.parametrize("heard,lang,heard_as", [("te-IN", "hi-IN", "te-IN"), ("id-IN", "hi-IN", "id-IN"), ("kn-IN", "kn-IN", "")])
def test_a_language_they_dont_speak_keeps_their_last_one_and_the_model_gets_the_audio(heard, lang, heard_as):
    got = {}

    async def respond(session_id, question, language, **kw):
        got.update(question=question, language=language, **kw)
        return {"reply": "ok", "reply_language": language}
    rec = Recorder(respond)
    rec.brain.good_lang = "hi-IN"   # their last real language

    async def no_speech(*a, **kw):
        return None
    rec.brain.say = no_speech

    async def run():
        rec.brain.create_task = lambda coro, name=None: asyncio.get_running_loop().create_task(coro)   # no pipecat runner here
        rec.brain.turn_audio = bytearray(b"\x01\x00" * 16000)   # one second of their turn
        rec.brain.words, rec.brain.lang = ["బ్రిల్ యువర్ ఎన్ గైటెడ్ మోడ్"], heard
        rec.brain.turn_ended_at = rec.brain.last_transcript_at = 0.0
        await rec.brain._settle_then_answer()
        await asyncio.sleep(0.05)   # the answer runs as its own task
    asyncio.run(run())
    assert got["language"] == lang and got["heard_as"] == heard_as
    assert got["wav"][:4] == b"RIFF" and len(got["wav"]) > 32000
    assert rec.brain.turn_audio is None   # not kept after the turn

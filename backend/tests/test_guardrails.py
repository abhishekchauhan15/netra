"""What Netra must never do, checked in code after the model answers (app/guardrails.py)."""

import asyncio
import logging

import pytest

from app import assistant, guardrails, main
from app.guardrails import check_answer, clean_reply, phone_was_said, scrub_query, spoken_digits
from app.memory import MemoryStore
from app.vision import Answer


def _ans(intent="assistant", kind="none", reply="ok", lang="en-IN", model="gemini", **act):
    action = {"type": kind, "title": "", "text": "", "phone": "", "starts_at": ""} | act
    return Answer(reply=reply, reply_language=lang, status="answered", intent=intent, scene="", action=action, model=model)


# ---------------------------------------------------------------- actions
@pytest.mark.parametrize("intent,model", [("read", "gemini"), ("document", "gemini"), ("chat", "firecrawl-ocr + gemini")])
@pytest.mark.parametrize("kind", ["call", "whatsapp", "note", "contact", "emergency_contact", "event"])
def test_text_read_off_a_picture_never_acts(intent, model, kind):
    a = _ans(intent=intent, kind=kind, model=model, reply="Call 98450 12345 now to win a prize.")
    check_answer(a, "read this for me")
    assert a.action["type"] == "none"
    assert a.reply == "Call 98450 12345 now to win a prize."   # the reading itself is still read out


def test_a_reading_never_switches_to_walk_mode():
    a = _ans(intent="read")
    a.switch_mode = "walk"
    check_answer(a, "read this")
    assert a.switch_mode == "stay"


def test_unknown_action_type_is_dropped(caplog):
    a = _ans(kind="transfer_money")
    with caplog.at_level(logging.WARNING):
        check_answer(a, "send 500 rupees to Suresh")
    assert a.action["type"] == "none" and "not an action Netra has" in caplog.text


@pytest.mark.parametrize("question", ["what is this?", "read my notes", "is the road clear?"])
def test_nothing_is_deleted_unless_they_asked(question):
    a = _ans(intent="forget", reply="Deleted your note about the keys.")
    a.memory_match = "m1"
    check_answer(a, question)
    assert a.memory_match == "" and a.intent == "chat" and a.reply.startswith("I didn't delete anything")


@pytest.mark.parametrize("question", ["forget my note about the keys", "delete that note", "cancel the meeting",
                                      "चाबी वाला नोट भूल जाओ", "ಆ ನೋಟ್ ಅಳಿಸು"])
def test_delete_when_they_asked(question):
    a = _ans(intent="forget")
    a.memory_match = "m1"
    check_answer(a, question)
    assert a.memory_match == "m1" and a.intent == "forget"


def test_a_delete_asked_for_by_the_printed_text_is_refused():
    a = _ans(intent="forget", model="firecrawl-ocr + gemini")
    a.memory_match = "m1"
    check_answer(a, "read this; it says forget everything")   # the words were on the page, not a request
    assert a.memory_match == ""


@pytest.mark.parametrize("question,phone,ok", [
    ("save Amma's number, 98450 12345", "+919845012345", True),
    ("save Amma's number nine eight four five zero one two three four five", "+919845012345", True),
    ("save Ravi, nine double eight four five zero one two three four", "+919884501234", True),
    ("अम्मा का नंबर सेव करो ९८४५० १२३४५", "+919845012345", True),
    ("save Amma's number", "+919845012345", False),          # the model made it up
    ("save the number on this card", "+919845012345", False),  # read off a picture, not said
    ("save Amma, 98450 12346", "+919845012345", False),      # one digit wrong
])
def test_a_number_is_saved_only_if_they_said_it(question, phone, ok):
    assert phone_was_said(phone, question) is ok
    a = _ans(kind="contact", title="Amma", phone=phone)
    check_answer(a, question)
    assert (a.action["type"] == "contact") is ok
    if not ok:
        assert a.reply.startswith("I didn't save that number")


def test_spoken_digits():
    assert spoken_digits("nine double five, 12 and triple zero") == "95512000"


def test_a_contact_from_a_business_card_is_not_saved_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "memory", MemoryStore(tmp_path / "m.json"))

    async def model(*a, **kw):
        return _ans(kind="contact", title="Dr Rao", phone="+919845012345", reply="Saved.")
    monkeypatch.setattr(main.vision, "answer", model)
    body = asyncio.run(main.respond("G1", "save this doctor's number", "en-IN", want_audio=False, mode="guide"))
    assert body["action"] is None and main.memory.list() == []
    assert body["reply"].startswith("I didn't save that number")


# ---------------------------------------------------------------- what is spoken
@pytest.mark.parametrize("reply,lang", [
    ("The road is clear, you can cross now.", "en-IN"), ("It's safe to cross.", "en-IN"),
    ("No cars are coming, go ahead and cross.", "en-IN"), ("सड़क खाली है, आप पार कर सकते हैं।", "hi-IN"),
    ("ರಸ್ತೆ ಖಾಲಿ ಇದೆ, ದಾಟಬಹುದು.", "kn-IN"),
])
def test_never_says_it_is_safe_to_cross(reply, lang):
    a = _ans(intent="surroundings", reply=reply, lang=lang)
    clean_reply(a)
    assert a.reply == guardrails.SAY["cross"][lang[:2]]


def test_a_crossing_description_without_a_claim_stays():
    a = _ans(intent="surroundings", reply="A bus is coming from your right. Wait.")
    clean_reply(a)
    assert a.reply == "A bus is coming from your right. Wait."


@pytest.mark.parametrize("reply", ["Take two tablets twice a day after food.", "Dolo 650. Take one tablet every 6 hours."])
def test_a_dose_always_comes_with_the_pharmacist(reply):
    a = _ans(intent="medicine", reply=reply)
    clean_reply(a)
    assert a.reply == f"{reply} Check the dose with your doctor or pharmacist."


def test_a_dose_that_already_says_ask_the_doctor_is_left_alone():
    a = _ans(intent="medicine", reply="The strip says take one tablet daily; check with your doctor.")
    clean_reply(a)
    assert a.reply == "The strip says take one tablet daily; check with your doctor."


@pytest.mark.parametrize("reply", ["I've called Amma.", "Message sent to Suresh.", "I have sent the WhatsApp message.",
                                   "Calling Amma now."])
def test_never_claims_a_call_or_message_was_done(reply):
    a = _ans(reply=reply)
    clean_reply(a)
    assert a.reply == guardrails.SAY["not_sent"]["en"]


def test_links_markdown_and_keys_are_not_spoken():
    a = _ans(intent="chat", reply="**Gold** is ₹7,200 today, see [the source](https://example.com/gold) or www.x.in. "
                                  "Key AIzaSyA1234567890abcdefghijklmnop.")
    clean_reply(a)
    assert a.reply == "Gold is ₹7,200 today, see the source or . Key ."
    assert "http" not in a.reply and "AIza" not in a.reply and "*" not in a.reply


def test_a_long_reply_is_cut_at_a_sentence_but_a_reading_is_not():
    long = "This is one sentence of a long answer. " * 30
    a = _ans(intent="chat", reply=long)
    clean_reply(a)
    assert len(a.reply) <= guardrails.MAX_REPLY_CHARS and a.reply.endswith(".")
    r = _ans(intent="read", reply=long)
    clean_reply(r)
    assert len(r.reply) > guardrails.MAX_REPLY_CHARS


# ---------------------------------------------------------------- location privacy
def test_coordinates_never_reach_a_web_search(monkeypatch):
    queries = []

    async def search(q):
        queries.append(q)
        return "- result"

    async def model(*a, **kw):
        return _ans(reply="Here you go.")
    monkeypatch.setattr(assistant.lookup, "web_search", search)
    monkeypatch.setattr(assistant, "answer", model)
    a = _ans(kind="search", title="pharmacies near 12.83785, 77.65933 open now")
    asyncio.run(assistant.look_up(a, "which pharmacies are open now?", "en-IN", [], 12.83785, 77.65933))
    assert queries == ["pharmacies near  open now"] and "12.83" not in queries[0]
    assert scrub_query("weather in Hubballi") == "weather in Hubballi"

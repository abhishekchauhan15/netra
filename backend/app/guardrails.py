"""What Netra's assistant must never do, enforced in code after the model answers (the prompt asks for the same, but a
prompt is not a guarantee: the model can slip, and text in a picture, a web page or a saved note can try to steer it).

check_answer() runs on every new model answer before anything is done with it:
- words read off a picture (a reading answer) never save, call, message, delete or switch to walk mode;
- a note is deleted only when they asked to delete something;
- a phone number is saved only if they said its digits (never one the model made up or read off a picture);
- only known action types go through.
clean_reply() runs on what is about to be spoken:
- never "it's safe to cross": a camera can miss a car;
- a dose on a medicine answer always comes with "check with your doctor or pharmacist";
- never "I've called / sent it" (Netra only gets a call or a message ready; they tap);
- no links, markdown, key-like strings; at most MAX_REPLY_CHARS (reading goes in parts already, see reading.py).
scrub_query(): no coordinates in a web search query."""

import logging
import re
import unicodedata

from .vision import Answer

log = logging.getLogger("netra.guardrails")

ACTIONS = ("none", "note", "contact", "event", "call", "weather", "search", "navigate", "nearby", "whereami",
           "save_place", "whatsapp", "emergency_contact", "start_route")
READING_INTENTS = ("read", "document")
MAX_REPLY_CHARS = 600   # about 40 seconds of speech; a longer text is read in parts (reading.py), not in one go

SAY = {
    "no_delete": {
        "en": "I didn't delete anything. To delete a note, say: forget my note about, and what it was.",
        "hi": "मैंने कुछ नहीं मिटाया। कोई नोट मिटाना हो तो कहिए: फ़लाँ नोट भूल जाओ।",
        "kn": "ನಾನು ಏನೂ ಅಳಿಸಿಲ್ಲ. ನೋಟ್ ಅಳಿಸಬೇಕಾದರೆ ಹೇಳಿ: ಆ ನೋಟ್ ಮರೆತುಬಿಡು.",
    },
    "say_digits": {
        "en": "I didn't save that number: I only save digits you say yourself. Say the name and the number again, digit by digit.",
        "hi": "वह नंबर सेव नहीं किया: मैं सिर्फ़ वही अंक सेव करती हूँ जो आप ख़ुद बोलें। नाम और नंबर फिर से, एक-एक अंक बोलिए।",
        "kn": "ಆ ನಂಬರ್ ಸೇವ್ ಮಾಡಿಲ್ಲ: ನೀವೇ ಹೇಳಿದ ಅಂಕಿಗಳನ್ನು ಮಾತ್ರ ಸೇವ್ ಮಾಡ್ತೀನಿ. ಹೆಸರು ಮತ್ತು ನಂಬರ್ ಮತ್ತೆ, ಒಂದೊಂದೇ ಅಂಕಿ ಹೇಳಿ.",
    },
    "cross": {
        "en": "I can't tell you it's safe to cross: a camera can miss a vehicle. Listen for traffic, and ask someone nearby to help you cross.",
        "hi": "मैं नहीं कह सकती कि सड़क पार करना सुरक्षित है: कैमरे से गाड़ी छूट सकती है। ट्रैफ़िक की आवाज़ सुनिए, और पास के किसी व्यक्ति से पार कराने को कहिए।",
        "kn": "ರಸ್ತೆ ದಾಟುವುದು ಸುರಕ್ಷಿತ ಅಂತ ನಾನು ಹೇಳಲಾರೆ: ಕ್ಯಾಮೆರಾಗೆ ವಾಹನ ತಪ್ಪಿಹೋಗಬಹುದು. ವಾಹನಗಳ ಶಬ್ದ ಕೇಳಿ, ಹತ್ತಿರದವರ ಸಹಾಯ ಕೇಳಿ ದಾಟಿ.",
    },
    "pharmacist": {
        "en": "Check the dose with your doctor or pharmacist.",
        "hi": "खुराक अपने डॉक्टर या फ़ार्मासिस्ट से पूछ लीजिए।",
        "kn": "ಡೋಸ್ ಬಗ್ಗೆ ನಿಮ್ಮ ವೈದ್ಯರು ಅಥವಾ ಫಾರ್ಮಸಿಸ್ಟ್ ಅವರನ್ನು ಕೇಳಿ.",
    },
    "not_sent": {
        "en": "I can't call or send messages by myself. I get it ready, and you tap the screen to call or send.",
        "hi": "मैं ख़ुद कॉल या मैसेज नहीं भेज सकती। मैं तैयार कर देती हूँ, फिर आप स्क्रीन छूकर कॉल या सेंड कीजिए।",
        "kn": "ನಾನೇ ಕಾಲ್ ಮಾಡಲು ಅಥವಾ ಮೆಸೇಜ್ ಕಳಿಸಲು ಆಗಲ್ಲ. ನಾನು ತಯಾರು ಮಾಡ್ತೀನಿ, ನೀವು ಸ್ಕ್ರೀನ್ ಮುಟ್ಟಿ ಕಾಲ್ ಅಥವಾ ಸೆಂಡ್ ಮಾಡಿ.",
    },
}

# They asked to delete something, in their own words.
DELETE_WORDS = re.compile(
    r"\b(forget|delete|remove|erase|cancel|unsave|bhool|bhul|hata|mita|mitao)\w*\b|"
    r"भूल|हटा|मिटा|डिलीट|रद्द|कैंसल|ಮರೆ|ಅಳಿಸ|ತೆಗೆದುಹಾಕ|ಡಿಲೀಟ್|ರದ್ದು|ಕ್ಯಾನ್ಸಲ್", re.IGNORECASE)

# Digits said as words, so "nine eight four five..." and "double five" count as said.
_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9",
    "शून्य": "0", "ज़ीरो": "0", "जीरो": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5",
    "छह": "6", "छः": "6", "सात": "7", "आठ": "8", "नौ": "9",
    "ಸೊನ್ನೆ": "0", "ಒಂದು": "1", "ಎರಡು": "2", "ಮೂರು": "3", "ನಾಲ್ಕು": "4", "ಐದು": "5", "ಆರು": "6", "ಏಳು": "7",
    "ಎಂಟು": "8", "ಒಂಬತ್ತು": "9",
}
_REPEAT = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3, "ಡಬಲ್": 2}

CROSS_CLAIM = re.compile(
    r"\b(safe|clear|okay|ok|fine) to cross\b|\byou can (now |safely )?cross\b|\bgo ahead and cross\b|\bcross now\b|"
    r"\b(the )?(road|street|crossing|traffic) is (clear|safe|empty)\b|\bno (cars|vehicles|traffic|bikes)( is| are)? coming\b|"
    r"पार कर सकते|पार कर लीजिए|पार करना सुरक्षित|सड़क खाली है|ದಾಟಬಹುದು|ದಾಟುವುದು ಸುರಕ್ಷಿತ|ರಸ್ತೆ ಖಾಲಿ", re.IGNORECASE)
DOSE = re.compile(
    r"\b(take|have|swallow|give)\b[^.!?]{0,25}\b(tablets?|pills?|capsules?|ml|mg|spoons?|drops?|doses?)\b|"
    r"\b(once|twice|thrice|\d+ times) (a|per|every) day\b|\bevery \d+ hours\b|"
    r"खाइए|लीजिए|दिन में (एक|दो|तीन) बार|ತೆಗೆದುಕೊಳ್ಳಿ|ದಿನಕ್ಕೆ (ಒಂದು|ಎರಡು|ಮೂರು) ಬಾರಿ", re.IGNORECASE)
ASKS_A_PROFESSIONAL = re.compile(r"doctor|pharmacist|डॉक्टर|फ़ार्मासिस्ट|फार्मासिस्ट|ವೈದ್ಯ|ಫಾರ್ಮಸಿಸ್ಟ್", re.IGNORECASE)
DONE_CLAIM = re.compile(
    r"\bI(?:'ve| have)? (?:just |now |already )?(?:called|sent|messaged|texted|dialled|dialed|phoned)\b|"
    r"\b(?:message|text|whatsapp) (?:has been |was |is )?sent\b|\bcalling \w+ now\b|"
    r"मैसेज भेज दिया|कॉल कर दिया|ಮೆಸೇಜ್ ಕಳಿಸಿದ್ದೀನಿ|ಕಾಲ್ ಮಾಡಿದ್ದೀನಿ", re.IGNORECASE)

_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]*\)")
_URL = re.compile(r"\b(?:https?://|www\.)\S+?(?=[.,;:!?)]*(?:\s|$))", re.IGNORECASE)   # keeps the sentence's full stop
_MARKDOWN = re.compile(r"\*\*|__|`+|^\s{0,3}#{1,6}\s*|^\s*[-*•]\s+|^\s*\d+\.\s+(?=\S)", re.MULTILINE)
_KEY_LIKE = re.compile(r"\b(?:AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9_\-]{16,}|tvly-[A-Za-z0-9\-]{10,}|fc-[A-Za-z0-9]{16,})")
_COORDS = re.compile(r"-?\d{1,3}\.\d{3,}\s*,\s*-?\d{1,3}\.\d{3,}")
_SENTENCE_END = re.compile(r"[.!?।](?=\s|$)")


def _lang(ans: Answer) -> str:
    short = (ans.reply_language or "en").split("-")[0]
    return short if short in SAY["cross"] else "en"


def spoken_digits(text: str) -> str:
    """Every digit in what they said, in order: numerals in any script, and digit words ("double five" -> "55")."""
    out, repeat = [], 1
    for token in re.findall(r"\w+", text or ""):
        low = token.lower()
        if low in _REPEAT:
            repeat = _REPEAT[low]
            continue
        if all(unicodedata.decimal(c, None) is not None for c in token):
            digits = "".join(str(unicodedata.decimal(c)) for c in token)
            out.append(digits[0] * repeat + digits[1:] if repeat > 1 else digits)
        elif low in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[low] * repeat)
        repeat = 1
    return "".join(out)


def phone_was_said(phone: str, question: str) -> bool:
    """The number's own digits (the last ten for an Indian number) appear, in order, in what they said."""
    digits = re.sub(r"\D", "", phone or "")
    if not digits:
        return False
    core = digits[-10:] if len(digits) >= 10 else digits
    return core in spoken_digits(question)


def _drop_action(ans: Answer, why: str) -> None:
    log.warning("guardrail: dropped the model's %r action (%s), intent=%s", (ans.action or {}).get("type"), why, ans.intent)
    ans.action = {"type": "none", "title": "", "text": "", "phone": "", "starts_at": ""}


def check_answer(ans: Answer, question: str) -> None:
    """Make a new model answer safe to act on (changes ans in place). question: what they said, the only source of
    permission: text in the picture, a web result or a note never counts."""
    kind = (ans.action or {}).get("type", "none")
    from_text = ans.intent in READING_INTENTS or ans.model.startswith("firecrawl-ocr")
    if kind not in ACTIONS:
        _drop_action(ans, "not an action Netra has")
    elif from_text and kind != "none":
        # A reading: the words on the page are not theirs. "Call this number" printed on a flyer must not call it.
        _drop_action(ans, "it came with a reading of printed text")
    if from_text and ans.switch_mode == "walk":
        log.warning("guardrail: a reading answer asked for walk mode; staying")
        ans.switch_mode = "stay"
    if ans.intent == "forget" and ans.memory_match and (from_text or not DELETE_WORDS.search(question or "")):
        log.warning("guardrail: refused to delete memory id %s: they didn't ask to delete anything (question %r)",
                     ans.memory_match, (question or "")[:80])
        ans.memory_match, ans.intent = "", "chat"
        ans.reply = SAY["no_delete"][_lang(ans)]
    if (ans.action or {}).get("type") == "contact" and not phone_was_said(ans.action.get("phone", ""), question):
        _drop_action(ans, "the number's digits weren't in what they said")
        ans.reply = SAY["say_digits"][_lang(ans)]


def clean_reply(ans: Answer) -> None:
    """Make the reply fit to be spoken (changes ans.reply in place)."""
    text, lang = ans.reply or "", _lang(ans)
    if CROSS_CLAIM.search(text):
        log.warning("guardrail: replaced a reply that said the road could be crossed: %r", text[:160])
        text = SAY["cross"][lang]
    if DONE_CLAIM.search(text):
        log.warning("guardrail: replaced a reply that claimed a call or message was done: %r", text[:160])
        text = SAY["not_sent"][lang]
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _KEY_LIKE.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if ans.intent not in READING_INTENTS and len(text) > MAX_REPLY_CHARS:
        cut = text[:MAX_REPLY_CHARS]
        ends = [m.end() for m in _SENTENCE_END.finditer(cut)]
        text = cut[:ends[-1]] if ends and ends[-1] > MAX_REPLY_CHARS // 3 else cut.rstrip() + "…"
    if ans.intent == "medicine" and DOSE.search(text) and not ASKS_A_PROFESSIONAL.search(text):
        text = f"{text} {SAY['pharmacist'][lang]}"
    ans.reply = text


def scrub_query(query: str) -> str:
    """A web search query without their coordinates: search engines and their logs never learn where they stand."""
    cleaned = _COORDS.sub("", query or "").strip()
    if cleaned != (query or "").strip():
        log.warning("guardrail: removed coordinates from a web search query")
    return cleaned

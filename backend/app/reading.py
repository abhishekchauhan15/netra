"""Reading text aloud: the model reads all of it once; Netra speaks it in parts, and "continue" gives the next part at once,
without asking the model again (no waiting, no repeat cost, and the same words as the first time)."""

import re
import time

from .vision import Answer

PART_WORDS = 60          # about 25 seconds of speech: long enough to be useful, short enough to stop and ask about it
KEEP_S = 600             # a page left unread for 10 minutes is forgotten
MORE = {"en": " Say continue for more.", "hi": " और सुनने के लिए कहिए, आगे।", "kn": " ಇನ್ನಷ್ಟು ಕೇಳಲು ಮುಂದೆ ಅನ್ನಿ."}
END = {"en": "That's the end of the text.", "hi": "बस इतना ही लिखा है।", "kn": "ಅಷ್ಟೇ ಬರೆದಿರೋದು."}
# The whole sentence, so "continue to the station" is not taken for it.
CONTINUE = re.compile(
    r"\W*(?:(?:netra|नेत्रा|नेत्र|ನೇತ್ರ)\W+)?(?:continue|continue reading|go on|more|read more|keep reading|next|next part|aage|aage padho|"
    r"aur padho|आगे|आगे पढ़ो|आगे पढ़िए|और पढ़ो|और|ಮುಂದೆ|ಮುಂದುವರಿಸು|ಮುಂದೆ ಓದು|ಇನ್ನೂ ಓದು)\W*", re.IGNORECASE)

# "Read this" / "ye padho" / "ಓದು" / "what's written here?": they want the words. The model sometimes summarised a bill
# anyway (tested 2026-12-12: "ye bill padho" gave only the amount), so the request is marked in code before it's asked.
WANTS_WORDS = re.compile(
    r"\bread\b|\bwhat(?:'s| is| does)? (?:it |this )?(?:written|say)|\bpadh|\bpadho\b|पढ़|पढ|क्या लिखा|ಓದು|ಓದಿ|ಏನು ಬರೆದ|ಏನ್ ಬರೆದ", re.IGNORECASE)
READ_NOTE = (" [They asked to hear the words: intent \"read\". Give every word written on it, in order, not a summary. "
             "If part of it runs off the picture, say which side at the end.]")
# "Read my notes", "read me the news", "read Amma's WhatsApp message": saved or web text, not what the camera sees.
NOT_THE_PICTURE = re.compile(
    r"\b(?:notes?|reminders?|meetings?|events?|contacts?|messages?|whatsapp|news|weather|e-?mails?)\b|"
    r"नोट|मैसेज|संदेश|ख़बर|खबर|समाचार|मौसम|ನೋಟ್|ಮೆಸೇಜ್|ಸಂದೇಶ|ಸುದ್ದಿ|ಹವಾಮಾನ", re.IGNORECASE)


def mark(question: str) -> str:
    """The question as the model gets it: with the reading instruction added when they asked to read."""
    return question + READ_NOTE if WANTS_WORDS.search(question) else question


def asks_to_read(question: str) -> bool:
    """They want the words printed on what the camera sees (ocr.py reads those with Firecrawl before asking the model)."""
    return bool(WANTS_WORDS.search(question)) and not NOT_THE_PICTURE.search(question)


_pages: dict[str, dict] = {}   # session -> {"parts": [...], "lang": "en-IN", "at": time}


def split(text: str, words: int = PART_WORDS) -> list[str]:
    """Parts of about `words` words, cut at the end of a sentence or line where possible."""
    pieces = [p.strip() for p in re.split(r"(?<=[.!?।])\s+|\n+", text) if p.strip()]
    parts, cur = [], []
    for p in pieces:
        while len(p.split()) > words:   # one very long sentence (a list without full stops): cut it by words
            head, p = " ".join(p.split()[:words]), " ".join(p.split()[words:])
            if cur:
                parts.append(" ".join(cur))
                cur = []
            parts.append(head)
        if cur and len(" ".join(cur + [p]).split()) > words:
            parts.append(" ".join(cur))
            cur = []
        cur.append(p)
    if cur:
        parts.append(" ".join(cur))
    return parts


def _lang(ans: Answer) -> str:
    l = (ans.reply_language or "en").split("-")[0]
    return l if l in MORE else "en"


def start(session_id: str, ans: Answer) -> None:
    """The model read a whole page into ans.reply: keep it, and leave only the first part in the reply."""
    _pages.pop(session_id, None)
    ans.reply = re.sub(r"([.!?।]),", r"\1", ans.reply)   # lines joined with commas: "repair work.," reads badly
    parts = split(ans.reply)
    if len(parts) <= 1:
        return
    _pages[session_id] = {"parts": parts[1:], "lang": ans.reply_language, "more": MORE[_lang(ans)], "at": time.monotonic()}
    ans.reply = parts[0] + MORE[_lang(ans)]


def reading(session_id: str) -> bool:
    """More of the page is waiting."""
    return session_id in _pages


def forget(session_id: str) -> None:
    _pages.pop(session_id, None)


def next_part(session_id: str, question: str) -> Answer | None:
    """The next part when they say "continue" while a page is being read; None otherwise."""
    page = _pages.get(session_id)
    if not page or not CONTINUE.fullmatch(question):
        return None
    if time.monotonic() - page["at"] > KEEP_S:
        _pages.pop(session_id)
        return None
    part = page["parts"].pop(0)
    page["at"] = time.monotonic()
    if page["parts"]:
        part += page["more"]
    else:
        _pages.pop(session_id)
    return Answer(reply=part, reply_language=page["lang"], status="answered", intent="read", scene="continued reading the same text")


def ended(session_id: str, ans: Answer) -> None:
    """After the last part, say so: otherwise silence leaves them wondering whether more is coming."""
    lang = (ans.reply_language or "en").split("-")[0]
    ans.reply += " " + END.get(lang, END["en"])

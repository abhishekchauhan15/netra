"""Two things change by voice here.

The phone's MODE (what runs on it):
- walk: the walking models (detector, depth, obstacle warnings, the regular look ahead, route following).
  "Walk me through the road", "walking mode", "help me cross the road", "रास्ता बताओ", "ರಸ್ತೆ ದಾಟಿಸು".
- guide: Netra as an assistant (reading, memory, notes, lookups, directions on request), no walking models.
  "Guide me", "guide mode", "tell me something", "stop walking", "कुछ बताओ", "ಏನಾದರೂ ಹೇಳು".
(paused / resume are main.py's GUIDE_OFF / GUIDE_RESUME.)

The ACTIVITY while walking (what the regular look ahead talks about): walk or shop. Each has its own instruction for that
look ahead, and a note added to their questions. A new activity = one entry in MODES plus its spoken phrases in the app.
"""

import re

MODES = {
    "walk": {
        "tick": "[GUIDE] They are walking. Reply in {lang}. On-device detector sees: {objects}. Give the next walking instruction.",
        "note": "",
    },
    "shop": {
        "tick": "[SHOP] They are shopping in a store. Reply in {lang}. On-device detector sees: {objects}. Tell them what is here.",
        "note": " [They are shopping in a store: see the shopping rules.]",
    },
}

SHOP = re.compile(
    r"\bshopping\b|\bshop mode\b|\blet'?s (go )?shop\b|\bi'?m (in|at|inside) (a|the) (store|shop|mall|supermarket|market)\b|\bgrocery\b|"
    r"खरीदारी|ख़रीदारी|शॉपिंग|सामान (लेना|खरीदना)|ಶಾಪಿಂಗ್|ಖರೀದಿ|ಸಾಮಾನು ತಗೊಳ್ಳ", re.IGNORECASE)

_ROAD = r"(?:the |this |a )?(?:road|street|traffic|footpath|path|crossing)"
# Walk mode. Not "walk me to the pharmacy" / "navigate me to X": those are directions (a trip), for the model.
WALK = re.compile(
    rf"\bwalk (?:me|with me)\b(?!\s+(?:to|till|until|home)\b)|\bwalk(?:ing)? mode\b|\bnavigation mode\b|\broad mode\b|"
    rf"\bnavigate me\b(?!\s+to\b)|\bnavigate (?:me )?(?:through|across|along|on|down) {_ROAD}\b|"
    rf"\bhelp me (?:walk|cross)\b|\bguide me (?:through|across|along|on|down) {_ROAD}\b|\bguide me through\b|"
    r"\b(?:going|go) (?:for a|out for a) walk\b|\bi'?m (?:going )?(?:out|outside)\b|\bdone (?:with )?shopping\b|"
    r"वॉक मोड|चलने में मदद|सड़क पार करा|रास्ते पर ले चल|(?<!का )(?<!की )(?<!के )रास्ता बता|(?<!का )(?<!की )(?<!के )रास्ता दिखा|"
    r"टहलने|घूमने जा|बाहर जा रहा|बाहर जा रही|"
    r"ವಾಕ್ ಮೋಡ್|ನಡೆಯೋಕೆ ಸಹಾಯ|ನಡೆಯಲು ಸಹಾಯ|ರಸ್ತೆ ದಾಟಿಸು|(?<!ಗೆ )ದಾರಿ ತೋರಿಸ|ವಾಕ್|ಹೊರಗೆ ಹೋಗ|ಶಾಪಿಂಗ್ ಮುಗಿ", re.IGNORECASE)
# Leaving walk mode: checked before WALK, so "stop walking" / "exit walking mode" / "ವಾಕ್ ಸಾಕು" aren't read as walking.
LEAVE_WALK = re.compile(
    r"\bstop walking\b|\b(?:i'?m |i am )?done (?:with )?walking\b|\b(?:end|exit|leave|stop|turn off|close) (?:the )?walk(?:ing)? mode\b|"
    r"चलना बंद|वॉक मोड बंद|ನಡೆಯೋದು ಸಾಕು|ವಾಕ್ ಸಾಕು|ವಾಕ್ ಮೋಡ್ ಬಂದ್", re.IGNORECASE)
# Guide mode, anywhere in the sentence.
GUIDE = re.compile(r"\bguid(?:e|ing) mode\b|\bstart guiding\b|गाइड मोड|ಗೈಡ್ ಮೋಡ್", re.IGNORECASE)
# Guide mode only as (nearly) the whole sentence: "guide me to the bus stop" is directions and "tell me something about
# this temple" is a question.
_NETRA = r"(?:(?:hey|ok|okay)\W+)?(?:netra|नेत्रा|नेत्र|ನೇತ್ರ)"
_POLITE = r"(?:please|can you|could you|will you|would you|now|okay|ok)"
GUIDE_WHOLE = re.compile(
    rf"\W*(?:{_NETRA}\W+)?(?:{_POLITE}\W+)*"
    r"(?:guide me|tell me something|(?:मुझे\s+)?गाइड (?:करो|कीजिए|करिए)|(?:मुझे\s+)?कुछ (?:बताओ|बताइए)|"
    r"(?:ನನಗೆ\s+|ನನ್ನನ್ನು\s+)?ಗೈಡ್ ಮಾಡಿ?|(?:ನನಗೆ\s+)?ಏನಾದ(?:ರೂ|್ರೂ) ಹೇಳಿ?)"
    rf"(?:\W+(?:please|now|{_NETRA}))*\W*", re.IGNORECASE)


# Back from shopping to walking (the activity; Netra itself stays on): the phrases from before the walk / guide split.
# Checked before SHOP, so "done shopping" means walking.
BACK_TO_WALKING = re.compile(
    r"\b(?:going|go) (?:for a|out for a) walk\b|\bi'?m (?:going )?(?:out|outside)\b|\bdone (?:with )?shopping\b|"
    r"टहलने|घूमने जा|बाहर जा रहा|बाहर जा रही|ಹೊರಗೆ ಹೋಗ|ಶಾಪಿಂಗ್ ಮುಗಿ", re.IGNORECASE)


def detect(text: str) -> str | None:
    """"mode_walk" / "mode_guide" / "mode_shop" when they say which mode they want (instant, no model call), else None.
    Walk mode steers them; guide mode (detection still on) helps with everything else. The model can also switch, with
    its answer's switch_mode, when they turn to something else ("take me to the nearest Apollo pharmacy" -> guide)."""
    if LEAVE_WALK.search(text):   # first: "stop walking" / "ವಾಕ್ ಸಾಕು" mention walking but mean guide mode
        return "mode_guide"
    if WALK.search(text) or BACK_TO_WALKING.search(text):
        return "mode_walk"
    if GUIDE.search(text) or GUIDE_WHOLE.fullmatch(text):
        return "mode_guide"
    return "mode_shop" if SHOP.search(text) else None


def name(mode: str) -> str:
    """The activity's entry in MODES ("walk" for anything unknown)."""
    return mode if mode in MODES else "walk"

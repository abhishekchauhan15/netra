"""What they're doing right now changes what Netra looks for. Switched by voice ("let's do some shopping", "I'm going for a
walk"), or by starting directions. Each mode has its own instruction for the regular look ahead, and a note added to
their questions. A new mode = one entry here plus its spoken phrases in the app."""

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
WALK = re.compile(
    r"\b(going|go) (for a|out for a) walk\b|\bwalking mode\b|\broad mode\b|\bi'?m (going )?(out|outside)\b|\bdone (with )?shopping\b|"
    r"\bguide me through\b|टहलने|घूमने जा|बाहर जा रहा|बाहर जा रही|ವಾಕ್|ಹೊರಗೆ ಹೋಗ|ಶಾಪಿಂಗ್ ಮುಗಿ", re.IGNORECASE)


def detect(text: str) -> str | None:
    """"mode_shop" / "mode_walk" when they say what they're about to do; WALK first, so "done shopping" means walking."""
    if WALK.search(text):
        return "mode_walk"
    return "mode_shop" if SHOP.search(text) else None


def name(mode: str) -> str:
    return mode if mode in MODES else "walk"

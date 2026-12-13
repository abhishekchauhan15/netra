"""Turn Netra's server log (stdin) into something readable. Used by logs.command."""
import ast
import json
import re
import sys

LINE = re.compile(r"^\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d),\d+ (\w+) netra[\w.]*: (.*)")
DIM, BOLD, CYAN, GREEN, YELLOW, RED, END = "\033[2m", "\033[1m", "\033[36m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"


def field(name: str, text: str) -> str:
    """The value of name='…' in a log line."""
    m = re.search(name + r"=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", text)
    return ast.literal_eval(m.group(1)) if m else ""


# Phone reports that are only numbers, and voices made ahead of time (said later, or never): not the conversation.
QUIET_EVENTS = {"voice answer timing", "server detect stats", "guide side"}
HEARD = re.compile(r"voice session=\S+ heard ('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\") \(([^,]*), mode (\w+), route offered (\w+)\)")


def tag(mode: str, activity: str = "") -> str:
    """[walk] / [guide] / [paused] / [shopping], or "" when the line doesn't say."""
    if not mode:
        return ""
    return f"{DIM}  [{'shopping' if activity == 'shop' and mode == 'walk' else mode}]{END}"


def show(time: str, level: str, msg: str) -> str | None:
    """One readable line, or None to leave it out. YOU / NETRA lines are whole sentences, never cut, with the mode."""
    if m := HEARD.match(msg):   # what the phone heard, as soon as the turn ends
        offered = " · route offered" if m.group(4) == "True" else ""
        return f"{CYAN}{BOLD}YOU    {END}{CYAN}{ast.literal_eval(m.group(1))}{END}{DIM}  [{m.group(2)} · {m.group(3)} mode{offered}]{END}"
    if msg.startswith("heard session"):   # the older HTTP path
        return f"{CYAN}{BOLD}YOU    {END}{CYAN}{field('transcript', msg) or '(nothing understood)'}{END}"
    if msg.startswith("ask session"):
        total = re.search(r"'total_ms': (\d+)", msg)
        took = f"{DIM}  {int(total.group(1)) / 1000:.1f}s{END}" if total else ""
        mode = re.search(r" mode=(\w+)", msg)
        return f"{GREEN}{BOLD}NETRA  {END}{GREEN}{field('reply', msg)}{END}{took}{tag(mode.group(1) if mode else '')}"
    if msg.startswith("voice session") and " question=" in msg:   # the answer is shown by its "ask" line; commands are not
        command = re.search(r"command=(\w+)", msg)
        return f"{DIM}       (command: {command.group(1)}){END}" if command and command.group(1) != "None" else None
    if msg.startswith("voice session") and "no words heard" in msg:
        return f"{DIM}       (heard nothing){END}"
    if msg.startswith("command session"):
        return f"{DIM}       (command: {msg.split()[2]}){END}"
    if msg.startswith("tts provider"):
        return None   # voices made ahead of time; what is really said comes from the phone ("said")
    if msg.startswith("client "):
        m = re.match(r"client ('.*'|\".*\") ua=", msg)
        info = json.loads(ast.literal_eval(m.group(1))) if m else {}
        event = info.get("event", "")
        where = tag(info.get("mode", ""), info.get("activity", ""))
        if event == "said":
            return f"{GREEN}{BOLD}NETRA  {END}{info.get('text', '')}{DIM}  (said){END}{where}"
        if event == "not said":
            return f"{DIM}       (cut off, not heard: {info.get('text', '')}){END}{where}"
        if event in QUIET_EVENTS:
            return None
        return f"{YELLOW}phone  {event or msg[:80]}{END}{where}"
    if msg.startswith("guide session"):
        tip = field("reply", msg)
        return f"{DIM}tip    {tip or '(nothing to add)'}   [sees: {field('objects', msg) or 'nothing'}]{END}"
    if level in ("WARNING", "ERROR"):
        return f"{RED if level == 'ERROR' else YELLOW}{level.lower():8}{msg[:200]}{END}"
    return f"{DIM}       {msg[:200]}{END}"


print(f"{BOLD}Netra live log{END}{DIM} (times are IST). Waiting for the phone…{END}\n")
for raw in sys.stdin:
    m = LINE.match(raw)
    if not m:
        continue   # web-server lines and tracebacks: they stay in backend/data/netra.log
    try:
        text = show(*m.groups())
    except (ValueError, SyntaxError):
        text = m.group(3)[:200]   # a line in a shape this script doesn't know: show it as it is
    if text:
        print(f"{DIM}{m.group(1)}{END}  {text}")

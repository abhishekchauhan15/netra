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


def show(time: str, level: str, msg: str) -> str | None:
    if msg.startswith("heard session"):
        return f"{CYAN}{BOLD}YOU    {END}{CYAN}{field('transcript', msg) or '(nothing understood)'}{END}"
    if msg.startswith("ask session"):
        total = re.search(r"'total_ms': (\d+)", msg)
        return f"{GREEN}{BOLD}ANSWER {END}{GREEN}{field('reply', msg)}{END}{DIM}  {int(total.group(1)) / 1000:.1f}s{END}" if total else None
    if msg.startswith("command session"):
        return f"{DIM}       (command: {msg.split()[2]}){END}"
    if msg.startswith("client "):
        m = re.match(r"client ('.*'|\".*\") ua=", msg)
        info = json.loads(ast.literal_eval(m.group(1))) if m else {}
        if info.get("event") == "said":
            return f"{GREEN}{BOLD}NETRA  {END}{info.get('text', '')}"
        return f"{YELLOW}phone  {info.get('event', msg[:80])}{END}"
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

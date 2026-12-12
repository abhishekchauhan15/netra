#!/bin/zsh
# Double-click to watch Netra live: what you said, what Netra said, and problems. Close the window to stop watching.
cd "${0:A:h}" || exit 1
LOG=backend/data/netra.log
[ -f "$LOG" ] || { echo "No log yet. Start the Netra server first (it writes $LOG)."; exit 1; }
exec tail -n 400 -F "$LOG" | python3 -u tools/pretty_logs.py

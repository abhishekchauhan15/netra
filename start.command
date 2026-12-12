#!/bin/zsh
# Double-click to run Netra for the phone: the server on this Mac plus a temporary https link. Keep this window open;
# close it (or press Ctrl-C) to stop both. Live log: double-click logs.command.
cd "${0:A:h}/backend" || exit 1
grep -q '^NETRA_ACCESS_CODE=.' .env 2>/dev/null || { echo "Set NETRA_ACCESS_CODE in backend/.env first: without it anyone with the link could use your API keys."; exit 1; }
if lsof -nP -iTCP:8040 -sTCP:LISTEN >/dev/null; then echo "Something is already running on port 8040 (an older Netra?). Close it first."; exit 1; fi
mkdir -p data
caffeinate -i uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8040 >> data/netra.log 2>&1 &
SERVER=$!
trap 'kill $SERVER $TUNNEL 2>/dev/null; exit' INT TERM EXIT
for i in {1..40}; do curl -sf 127.0.0.1:8040/api/health | grep -q '"locked":true' && break; sleep 0.5; done
curl -sf 127.0.0.1:8040/api/health | grep -q '"locked":true' || { echo "The server didn't start locked. See backend/data/netra.log"; exit 1; }
echo "Netra server is running. Opening the phone link…"
cloudflared --config /dev/null tunnel --url http://127.0.0.1:8040 > data/tunnel.log 2>&1 &
TUNNEL=$!
for i in {1..60}; do URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' data/tunnel.log | head -1); [ -n "$URL" ] && break; sleep 1; done
[ -n "$URL" ] || { echo "The phone link didn't open. See backend/data/tunnel.log"; exit 1; }
echo "\nOpen this on the iPhone (it may take half a minute to work):\n\n   $URL/app\n\nKeep this window open. Close it to stop Netra."
wait $SERVER

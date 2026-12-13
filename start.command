#!/bin/zsh
# Double-click to run Netra for the phone: the server on this Mac plus an https link through ngrok. Keep this window open;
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
# ngrok, not a Cloudflare quick tunnel: those links died within minutes (2026-12-13). With your free static domain from
# dashboard.ngrok.com/domains in backend/.env as NETRA_NGROK_DOMAIN=name.ngrok-free.app the link stays the same for good;
# without it the link changes every start.
command -v ngrok >/dev/null || { echo "ngrok isn't installed. Run: brew install ngrok, then: ngrok config add-authtoken <token from dashboard.ngrok.com>"; exit 1; }
DOMAIN=$(grep '^NETRA_NGROK_DOMAIN=' .env | cut -d= -f2- | tr -d '"')
: > data/ngrok.log
ngrok http 8040 ${DOMAIN:+--url=https://$DOMAIN} --log data/ngrok.log --log-format logfmt > /dev/null 2>&1 &
TUNNEL=$!
for i in {1..30}; do URL=$(grep -o 'url=https://[^ ]*' data/ngrok.log | head -1 | cut -d= -f2); [ -n "$URL" ] && break; kill -0 $TUNNEL 2>/dev/null || break; sleep 1; done
[ -n "$URL" ] || { echo "The phone link didn't open: $(grep 'lvl=crit' data/ngrok.log | tail -1 | sed 's/.*err=//')\nIf ngrok says the agent is too old: brew upgrade --cask ngrok. Full log: backend/data/ngrok.log"; exit 1; }
echo "\nOpen this on the iPhone:\n\n   $URL/app\n\nThe first time, ngrok shows a warning page: tap Visit Site.\nKeep this window open. Close it to stop Netra."
wait $SERVER

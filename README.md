# Netra · ನೇತ್ರ · नेत्रा

A voice companion that sees for blind users and answers in their own language, in one short sentence.

Ravi is blind and runs a recharge shop in Hubballi. He asks Netra what he'd ask a friend standing next to him:
*"Netra, idu eshtu rupayi?"*, *"Yeh kaunsi dawai hai, expiry kab hai?"*, *"Is this bus going to the old bus stand?"*.
Netra looks through the camera and answers in the language he spoke. If it can't see well, it tells him how to
move the object (*"thoda left, thoda paas"*) and looks again on its own.

Today this is a web app; the phone stands in for the wearable (camera at chest height, earphones in).
**Screen off** turns the phone into a black, screenless device: tap anywhere to talk, long-press to show the screen.

Team **The Orchestrators**: Abhishek Singh Chauhan, Muskan.

| | |
|---|---|
| **Live demo** | https://netra-livid.vercel.app (public demo build: the AI models aren't connected there, it shows the demo video) |
| **Demo video** | https://netra-livid.vercel.app/netra-demo.mp4 (2 min) |

## Quick start (Docker, no keys needed)

```bash
docker compose up --build
# open http://localhost:8040   (landing page)  ·  http://localhost:8040/app  (the app)
```

It starts without any `.env` or API keys: the app opens and says **"API keys not set"**, with the demo video.
To make it answer, copy `backend/.env.example` to `backend/.env`, set `GEMINI_API_KEY` (free at
aistudio.google.com) and, for server speech, `DEEPGRAM_API_KEY`, then `docker compose up --build` again.

## What it does

| Moment | Example | What Netra does |
|---|---|---|
| Money | "idu eshtu rupayi?" | Names each note and the total. Never says a note is genuine or fake. |
| Medicines | "yeh kaunsi dawai hai, expiry kab hai?" | Brand, strength and expiry against today's date; warns if expired or expiring within 30 days. Never gives a dose. |
| Bills and documents | "just read the amount due" | Amount due and due date first; more on request. Never reads full account or Aadhaar numbers (last four only). |
| Buses and signs | "ee bus elli hogutte?" | Route number, then destination; reads Kannada boards. |
| Surroundings | "aage kya hai?", "can I walk?" | Action first ("Walk straight…", "Stop…"), nearest hazards with clock direction and steps. Never says a road is safe to cross. |
| My things | "remember this is my morning BP tablet" | Saves it with a thumbnail, recognises it later ("this is your morning BP tablet"); "forget my…" removes it. |

**Safety**: when a wrong answer would cost money or health, Netra says what it's unsure of instead of guessing
(`status: answered | needs_reframe | not_visible | uncertain`). It never completes text that is cut off or blurred
(medicine names, strengths, expiry dates, amounts).

## Modes

- **Tap**: tap the screen (or Space) and ask. Voice-activity detection ends the recording.
- **Hands-free "Netra…"**: always listening, answers only when it hears "Netra" (Latin, Devanagari or Kannada spelling).
- **Guide me**: for walking. An on-device MediaPipe object detector (EfficientDet-Lite0, ~8 fps, in the browser)
  gives instant warnings about people, vehicles, animals and obstacles; every few seconds the frame plus the
  detector's list goes to `/api/guide` for a short walking instruction. Say "guide me" to start, "stop" to end.

Every state has its own earcon and vibration. Follow-ups ("aur kitna?") use the last few turns of the session.

## How it works

```
 Browser (phone)                                Netra backend (FastAPI)
 ───────────────                                ───────────────────────
 tap / hands-free "Netra…"
 VAD ─► 16 kHz WAV ──────────┐
 camera frame (JPEG) ────────┼─► POST /api/ask ─► STT  (Deepgram nova-3, language=multi | Sarvam saaras)
                             │                 ─► vision (Gemini 3.5 Flash-Lite | OpenAI | Claude), JSON answer
                             │                       + last turns + "my things"
                             │                 ─► TTS  (ElevenLabs | Sarvam bulbul), same language
 earcons + voice ◄── mp3 + reply ◄─┘
 guide mode: MediaPipe detector (on device) + POST /api/guide every few seconds
```

Providers are switched in `backend/.env`:

| Setting | Values | Notes |
|---|---|---|
| `NETRA_VISION_PROVIDER` | `gemini` \| `openai` \| `claude` | `.env.example` uses `gemini` (`gemini-3.5-flash-lite`, minimal thinking). The code default is `claude`. |
| `NETRA_SPEECH_PROVIDER` | `deepgram_elevenlabs` \| `sarvam` \| `browser` | Deepgram nova-3 multilingual STT + ElevenLabs TTS (needs `ELEVENLABS_VOICE_ID`), or Sarvam for both. Without keys the browser does speech itself. |

If the server voice fails, the browser voice reads the answer. Every failure is spoken in plain words.

## Run it

```bash
cp backend/.env.example backend/.env    # fill in the keys for the providers you picked
make install
cd backend && uv run uvicorn app.main:app --host 127.0.0.1 --port 8040
```

Open http://localhost:8040 in Chrome (the landing page; the app is at `/app`). On a laptop, `localhost` is enough
for camera and mic. **On a phone the page must be HTTPS**, e.g. `cloudflared tunnel --url http://localhost:8040`.

## Tests

```bash
make test   # backend: API, history, memory, wake word, mode commands, provider wiring, error messages
make e2e    # real Chrome with a fake camera + mic and a scripted vision stand-in (no key, no cost):
            # landing, boot, money, remember -> recognise -> forget, reframe auto-retry,
            # tap -> VAD -> 16 kHz WAV -> STT -> answer, guide mode, zero console errors
```

## Layout

```
backend/app/main.py     API: /api/ask, /api/guide, /api/tts, /api/memory, /api/health; serves the frontend
backend/app/vision.py   vision providers (Claude, OpenAI, Gemini): same prompt, structured JSON answer
backend/app/prompts.py  Netra's behaviour: languages, the daily moments, safety, guide mode, memory
backend/app/speech.py   STT/TTS: Deepgram, ElevenLabs, Sarvam
backend/app/memory.py   "my things" (JSON file in backend/data/, git-ignored)
frontend/               no-build HTML/CSS/JS: landing, VAD, WAV encoding, camera, earcons, guide mode
e2e/                    puppeteer-core browser tests
```

## Next: the wearable

The backend doesn't care what the client is. A pocket device (ESP32-S3 camera + I2S mic + bone-conduction
earpiece, or a Raspberry Pi Zero 2 W) posts the same WAV + JPEG to `/api/ask` and plays the mp3 back.

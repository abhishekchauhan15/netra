# Netra · ನೇತ್ರ · नेत्रा

A voice companion that sees for blind users and answers in their own language, in one short sentence.

Ravi is blind and runs a recharge shop in Hubballi. He asks Netra what he'd ask a friend standing next to him:
*"Netra, idu eshtu rupayi?"*, *"Yeh kaunsi dawai hai, expiry kab hai?"*, *"Is this bus going to the old bus stand?"*.
Netra looks through the camera and answers in the language he spoke. If it can't see well, it tells him how to
move the object (*"thoda left, thoda paas"*) and looks again on its own.

Today this is a web app; the phone stands in for the wearable (camera at chest height, earphones in).
**Screen off** turns the phone into a black, screenless device: tap anywhere to ask, long-press to show the screen.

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

## Guide mode

Guide is the only mode. The first tap (browsers need one for camera, microphone and sound) starts it.

- An on-device MediaPipe object detector (EfficientDet-Lite0, ~8 fps, in the browser) warns about people, vehicles,
  animals and some obstacles. Every 10 seconds or so the frame plus the detector's list goes to `/api/guide` for a
  short walking instruction.
- A depth model (Depth Anything V2 Small, in the browser) warns about anything in the way, named or not: poles, walls,
  barriers. "Stop. Obstacle ahead, 1 metre. Move left." If the phone is too slow for it, Netra says it's off.
- Netra listens all the time: just ask, no wake word. A tap also works, and cuts off whatever it's saying.
- "Stop" pauses guidance. While paused, "start guiding" resumes it, and questions need "Netra" first (or a tap).
- If the camera stops, Netra says it can't see and pauses.

**Limits**: it doesn't detect kerbs, small steps or potholes, can't name auto-rickshaws, and its distances are estimates that
haven't been checked against measured ones. It is a prototype, not a replacement for a cane or a guide.

## Modes

Netra switches what it watches for when you say what you're doing. Obstacle and people warnings stay on in every mode.

| Say | Mode | What it talks about by itself |
|---|---|---|
| "I'm going for a walk" / "ವಾಕ್ ಹೋಗ್ತೀನಿ" (default; also when directions start) | Walking | Which way to go around things |
| "Let's do some shopping" / "शॉपिंग करनी है" / "ಶಾಪಿಂಗ್ ಮಾಡೋಣ" | Shopping | The section and the brands on the shelves, when they change |

In shopping mode ask "where is the Parle-G?", "how much is the Daawat rice?", "which is cheapest?". **Shelf prices are
the weak spot**: in tests on real store photos it read most tags right, but it sometimes added a pack size it couldn't
read. Hold the item up to the camera, or check with the staff, before paying. A new mode is one entry in
`backend/app/modes.py` plus its spoken phrases in `frontend/app.js`.

## Reading aloud

"Read this" / "ye padho" / "ಇದನ್ನು ಓದು" reads every word of a paper, label, sign or screen (word-for-word, not a
summary), in parts of about 25 seconds: say "continue" ("aage", "ಮುಂದೆ") for the next part, which comes at once. If
the page runs off the picture it says which side is cut off. Account and Aadhaar numbers are read as the last four
digits only. Tested on camera-like photos: English 100%, Kannada 99%, a medicine strip 96%; once a "4 pm" was read
as "2 pm" on a cut-off page, so ask again for numbers that matter.

## Personal assistant

Works inside Guide mode, by voice, in English, Hindi or Kannada.

| Say | What happens |
|---|---|
| "Note that Suresh owes me 500 rupees" | Saves a note. Ask later: "who owes me money?" |
| "Save Amma's number, 98450 12345" | Saves the contact and reads the digits back. Incomplete numbers are refused. |
| "Meeting with Suresh tomorrow at 5" | Saves it, and reminds you 10 minutes before and at the time, while the page is open. |
| "Call Amma" | Tap the screen to open the phone app with the number. The phone asks once more before dialling. |
| "What's the temperature?" / "will it rain tomorrow in Mysuru?" | Open-Meteo weather, for the place named or the phone's location. |
| "Who is the chief minister?" / "when is India's next match?" | Searches the web (Tavily if `TAVILY_API_KEY` is set, else Brave and Bing through `ddgs`, no key) and answers from the results. The newest score or price can be wrong. |
| "Take me to the Leela Palace" / "nearest medical shop?" | Says the distance and walking time, and asks. "Yes" starts spoken turns; "how far?" and "stop navigation" work on the way. |
| "Where am I?" / "this is my shop" | Street and area / saves the spot, so "take me to my shop" works later. |
| "WhatsApp Sudhir that I'm late" | Tap to open WhatsApp with the message typed in. You press send. |
| "Make Amma my emergency contact", then "Help!" | One tap calls them (112 if none is set). Back from the call, one more tap opens WhatsApp with your location. |
| "Cancel the meeting" / "forget that note" | Deletes it. |

Notes live in `backend/data/memory.json`. Past 30 notes, a local vector database (LanceDB, `backend/data/notes.lancedb`)
picks the 12 that match the question by meaning, across languages. Contacts' phone numbers aren't included in the saved
list sent to the vision model, but what you say out loud goes to the speech and vision providers.

**Directions** use free OpenStreetMap services: Nominatim and Photon (places), routing.openstreetmap.de (walking routes).
They receive your exact position and the place you asked for, only when you ask for a place, a route or "where am I".
A phone's location is often 5-15 m off, and the map doesn't know about broken footpaths or whether a road is safe to
cross, so Netra never tells you to cross. Places further than 12 km are refused. These are shared public servers with
fair-use limits: fine for a prototype, not for many users.

Every state has its own earcon and vibration. Follow-ups ("aur kitna?") use the last few turns of the session.

## How it works

```
 Browser (phone)                                Netra backend (FastAPI)
 ───────────────                                ───────────────────────
 always listening (or tap)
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
backend/app/assistant.py notes, contacts, meetings, calls, WhatsApp, directions: what Netra does, checked in code
backend/app/places.py   place search and walking routes (OpenStreetMap)
backend/app/lookup.py   weather and web search
backend/app/memory.py   "my things" (JSON file in backend/data/, git-ignored)
frontend/               no-build HTML/CSS/JS: landing, VAD, WAV encoding, camera, earcons, guide mode
frontend/nav.js         follows a walking route from GPS fixes; frontend/obstacles.js finds obstacles in a depth map
e2e/                    puppeteer-core browser tests
```

## Next: the wearable

The backend doesn't care what the client is. A pocket device (ESP32-S3 camera + I2S mic + bone-conduction
earpiece, or a Raspberry Pi Zero 2 W) posts the same WAV + JPEG to `/api/ask` and plays the mp3 back.

# Netra features

Netra is a voice companion for blind users in India. It runs as a web app on a phone worn at chest height, looks
through the camera, and answers out loud in the language the person spoke: **English, Hindi or Kannada**.

## Talking to Netra

- **Always listening, no wake word.** Just ask. A tap also starts a question and cuts off whatever Netra is saying.
- **Answers in your language**, in one short sentence, with more on request. Follow-ups ("aur kitna?") use the last
  few turns.
- **Natural Indian voice** (Sarvam Bulbul, "Amit") in all three languages. If the server voice fails, the phone's own
  voice reads the answer.
- **Local names understood.** Nearby area names help speech recognition; when a place name is unclear Netra asks
  "Did you mean …?".
- **Sounds and vibration** for every state (listening, thinking, warning), so you always know what Netra is doing.
- **Screen off**: the phone becomes a black, screenless device. Tap anywhere to ask, long-press to show the screen.
- **Plain-language errors**: every failure is spoken ("Netra took too long to look. Please ask again.").

## Walking guide

Guide is the main mode, started with the first tap. A short welcome plays in full before any warnings begin.

- **People, vehicles and animals**: an on-phone object detector warns about them as they come close.
- **Anything in the way**: an on-phone depth model warns about poles, walls and barriers, even ones it can't name:
  "Stop. Obstacle ahead, 1 metre. Move left."
- **Walking instructions**: every few seconds the view is described as an action first ("Walk straight…",
  "Stop…"), with clock directions and steps.
- **No repeated chatter**: the same warning is said at most twice.
- **"Stop"** pauses guidance and **"start guiding"** resumes it. If the camera stops, Netra says it can't see and
  pauses.

## Activities (switched by voice)

| Say | Netra talks about |
|---|---|
| "I'm going for a walk" / "ವಾಕ್ ಹೋಗ್ತೀನಿ" | Which way to go around things |
| "Let's do some shopping" / "शॉपिंग करनी है" | The shelf section and the brands, when they change. Ask "where is the Parle-G?", "which is cheapest?" |

Obstacle and people warnings stay on in both.

## Looking at things

| Ask | What Netra does |
|---|---|
| "idu eshtu rupayi?" | Names each note and the total. Never says whether a note is genuine. |
| "yeh kaunsi dawai hai, expiry kab hai?" | Brand, strength and expiry, and warns if it's expired or expires within 30 days. Never gives a dose. |
| "just read the amount due" | Amount due and due date first. Account and Aadhaar numbers are read as the last four digits only. |
| "ee bus elli hogutte?" | Route number, then destination. Reads Kannada boards. |
| "aage kya hai?" / "can I walk?" | Nearest hazards and what to do. Never says a road is safe to cross. |
| "remember this is my morning BP tablet" | Saves it with a picture and recognises it later. "Forget my…" removes it. |

If it can't see well, Netra says how to move the object ("thoda left, thoda paas") and looks again by itself.

## Reading aloud

"Read this" / "ye padho" / "ಇದನ್ನು ಓದು" reads every word of a paper, label, sign or screen, in parts of about 25
seconds. Say "continue" ("aage", "ಮುಂದೆ") for the next part. If the page runs off the picture, Netra says which side
is cut off.

## Personal assistant

| Say | What happens |
|---|---|
| "Note that Suresh owes me 500 rupees" | Saves a note. Later: "who owes me money?" Notes are searched by meaning, across languages. |
| "Save Amma's number, 98450 12345" | Saves the contact and reads the digits back. Incomplete numbers are refused. |
| "Meeting with Suresh tomorrow at 5" | Saves it and reminds you 10 minutes before and at the time, while the app is open. |
| "Call Amma" | One tap opens the phone dialler with the number. |
| "WhatsApp Sudhir that I'm late" | One tap opens WhatsApp with the message typed in. You press send. |
| "Make Amma my emergency contact", then "Help!" | One tap calls them (112 if none is set), then one more tap sends your location on WhatsApp. |
| "Cancel the meeting" / "forget that note" | Deletes it. |
| "Will it rain tomorrow in Mysuru?" | Weather for the place you name or where you are. |
| "Who is the chief minister?" | Searches the web and answers from the results. |

## Directions

- **"Take me to the Leela Palace" / "nearest medical shop?"**: Netra gives the distance and walking time, then asks.
  "Yes" starts spoken turn-by-turn directions. "How far?" and "stop navigation" work on the way.
- **"Where am I?"**: the street and area.
- **"This is my shop"**: saves the spot, so "take me to my shop" works later.
- Uses free OpenStreetMap services. Places further than 12 km are refused.

## Privacy and safety

- When a wrong answer could cost money or health, Netra says what it's unsure of instead of guessing. It never fills
  in text that is cut off or blurred.
- Account and Aadhaar numbers are never read in full.
- The server is private: an access code is needed to use it.
- Netra never tells you it is safe to cross a road.

## Known limits

Netra is a prototype, not a replacement for a cane or a guide.

- It doesn't detect kerbs, small steps or potholes, and can't name auto-rickshaws.
- Distances are estimates and haven't been checked against measurements.
- Indoors, the object detector sometimes guesses wrong (for example "bed" or "toilet" for other things).
- Shelf prices and pack sizes are sometimes wrong, so check before paying.
- Reading is very accurate on test photos (English 100%, Kannada 99%), but ask again for numbers that matter.
- The free AI services it uses can be slow at busy times.

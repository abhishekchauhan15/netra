// Netra web client. Built for a blind user first: the whole screen is one button, every state has a
// sound and a vibration, and nothing needs sight. The side panel is for sighted helpers and demos.
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  start: $("start"), app: $("app"), stage: $("stage"), video: $("video"), uploaded: $("uploaded"),
  noCamera: $("noCamera"), ring: $("ring"), stateLabel: $("stateLabel"), caption: $("caption"),
  modeTap: $("modeTap"), modeHands: $("modeHands"), modeGuide: $("modeGuide"), boxes: $("boxes"),
  guideBadge: $("guideBadge"), guideInfo: $("guideInfo"), curtain: $("curtain"), curtainOverlay: $("curtainOverlay"),
  pillVision: $("pillVision"), pillSpeech: $("pillSpeech"), pillTiming: $("pillTiming"),
  details: $("details"), log: $("log"), typeForm: $("typeForm"), typeText: $("typeText"),
  photo: $("photo"), clearPhoto: $("clearPhoto"), lang: $("lang"), memory: $("memory"),
  resetConvo: $("resetConvo"), canvas: $("canvas"),
};

const SESSION = (localStorage.netraSession ||= crypto.randomUUID());
const MAX_REFRAME_RETRIES = 2;

const state = {
  serverSpeech: false,     // Sarvam STT/TTS available on the server
  mode: "tap",             // "tap" | "hands"
  phase: "idle",           // idle | armed | listening | thinking | speaking | error
  stream: null, audioCtx: null, processor: null,
  uploadedImage: null,     // HTMLImageElement used instead of the live camera
  busy: false,
  currentAudio: null,
  cameraFacing: "environment", // set from the real camera in startCamera()
};

// ---------------------------------------------------------------- earcons + haptics
let earCtx;
// Netra's own sounds (beeps, voice) must never be recorded as the user's speech: while they play, plus a
// short tail for room echo, the mic input is ignored. Measured 2026-11-30: the "listening" beep alone was
// being sent to speech-to-text (a 1.8 s recording with no words), and hands-free heard Netra's own voice.
const selfSound = { talking: 0, quietUntil: 0 };
const ECHO_TAIL_MS = 350;
function selfQuietFor(ms) { selfSound.quietUntil = Math.max(selfSound.quietUntil, performance.now() + ms + ECHO_TAIL_MS); }
const selfIsLoud = () => selfSound.talking > 0 || performance.now() < selfSound.quietUntil;

function tone(freqs, dur = 0.09, gap = 0.02, vol = 0.18) {
  earCtx ||= new AudioContext();
  selfQuietFor(freqs.length * (dur + gap) * 1000);
  let t = earCtx.currentTime;
  for (const f of freqs) {
    const o = earCtx.createOscillator(), g = earCtx.createGain();
    o.frequency.value = f; o.type = "sine";
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(earCtx.destination); o.start(t); o.stop(t + dur + 0.02);
    t += dur + gap;
  }
}
const buzz = (p) => navigator.vibrate && navigator.vibrate(p);
const ear = {
  listen: () => { tone([660, 880]); buzz(40); },
  done: () => { tone([880, 660]); buzz([20, 40, 20]); },
  error: () => { tone([300, 220], 0.16); buzz([100, 60, 100]); },
  saved: () => { tone([660, 880, 1320], 0.07); buzz([30, 30, 30, 30, 60]); },
};
let thinkTimer = null;
function thinking(on) {
  clearInterval(thinkTimer);
  if (on) thinkTimer = setInterval(() => tone([520], 0.05, 0, 0.06), 750);
}

// ---------------------------------------------------------------- UI state
const LABELS = {
  idle: "Tap to talk", armed: "Listening for “Netra…”", listening: "Listening…",
  thinking: "Looking…", speaking: "Speaking · tap to stop", error: "Tap to try again",
};
function setPhase(p) {
  state.phase = p;
  els.ring.dataset.state = p;
  els.stateLabel.textContent = LABELS[p];
  thinking(p === "thinking");
}
function caption(text) { els.caption.textContent = text; }
function logLine(kind, text, meta = "") {
  const li = document.createElement("li");
  li.className = kind;
  li.textContent = text;
  if (meta) { const m = document.createElement("span"); m.className = "meta"; m.textContent = meta; li.append(m); }
  els.log.prepend(li);
  return li;
}

// ---------------------------------------------------------------- speaking
function speakBrowser(text, lang) {
  return new Promise((resolve) => {
    if (!("speechSynthesis" in window)) return resolve();
    speechSynthesis.cancel();
    selfSound.talking++;
    const done = resolve;
    let finished = false;
    resolve = () => { if (finished) return; finished = true; selfSound.talking = Math.max(0, selfSound.talking - 1); selfQuietFor(0); done(); };
    const u = new SpeechSynthesisUtterance(text);
    u.lang = lang || els.lang.value;
    const voice = speechSynthesis.getVoices().find((v) => v.lang.replace("_", "-") === u.lang);
    if (voice) u.voice = voice;
    u.rate = 1.05;
    // Chrome sometimes never fires onend (long text, missing voice): don't let Netra get stuck "speaking".
    const guard = setTimeout(resolve, 2500 + text.length * 90);
    u.onend = u.onerror = () => { clearTimeout(guard); resolve(); };
    speechSynthesis.speak(u);
  });
}
function playMp3(b64) {
  return new Promise((resolve) => {
    const a = new Audio("data:audio/mpeg;base64," + b64);
    state.currentAudio = a;
    selfSound.talking++;
    const done = resolve;
    let finished = false;
    resolve = () => { if (finished) return; finished = true; selfSound.talking = Math.max(0, selfSound.talking - 1); selfQuietFor(0); done(); };
    a.onended = a.onerror = () => { state.currentAudio = null; resolve(); };
    a.play().catch((e) => { console.error("Netra audio playback failed", e); resolve(); });
  });
}
async function say(text, lang, mp3) {
  setPhase("speaking");
  caption(text);
  if (mp3) await playMp3(mp3);
  else await speakBrowser(text, lang);
  if (state.phase === "speaking") setPhase(listensAlways() ? "armed" : "idle");
}
function stopSpeaking() {
  if (state.currentAudio) { state.currentAudio.pause(); state.currentAudio = null; }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  setPhase(state.mode === "hands" ? "armed" : "idle");
}

// ---------------------------------------------------------------- camera
async function startCamera() {
  try {
    const s = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
    });
    els.video.srcObject = s;
    els.noCamera.hidden = true;
    // Laptops only have a webcam facing the user (facingMode is "user" or not reported). Mirror its preview
    // like a selfie camera, and tell the server so left/right directions get swapped. The photo itself is
    // sent unmirrored, so printed text (medicine names, bills) stays readable.
    const facing = s.getVideoTracks()[0]?.getSettings().facingMode;
    state.cameraFacing = facing === "environment" ? "environment" : "user";
    els.video.classList.toggle("mirror", state.cameraFacing === "user");
  } catch (e) {
    console.error("Netra camera unavailable", e);
    els.noCamera.hidden = false;
    els.noCamera.textContent = "Camera unavailable (" + e.name + "). Allow camera access, or use a photo from the panel.";
  }
}
/** JPEG of what Netra sees right now: the uploaded photo if any, else the live camera frame. */
function grabFrame(maxSide) {
  const src = state.uploadedImage || els.video;
  const w = src.naturalWidth || src.videoWidth, h = src.naturalHeight || src.videoHeight;
  if (!w || !h) return "";
  const scale = Math.min(1, maxSide / Math.max(w, h));
  const c = els.canvas;
  c.width = Math.round(w * scale); c.height = Math.round(h * scale);
  c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", maxSide > 400 ? 0.85 : 0.7).split(",")[1];
}

// ---------------------------------------------------------------- mic + voice activity detection
// We record raw PCM (not MediaRecorder) so we can (1) detect speech/silence ourselves and (2) send a
// 16 kHz WAV that every STT accepts.
const vad = {
  floor: 0.01, speaking: false, chunks: [], preroll: [], silentMs: 0, speechMs: 0, startedAt: 0,
  active: false,      // true while we're capturing an utterance
  waitingMs: 0,
};
const VAD = { SILENCE_END_MS: 1000, MIN_SPEECH_MS: 350, MAX_MS: 12000, NO_SPEECH_GIVEUP_MS: 7000, PREROLL_FRAMES: 4 };

async function startMic() {
  state.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  state.audioCtx = new AudioContext();
  const src = state.audioCtx.createMediaStreamSource(state.stream);
  const proc = state.audioCtx.createScriptProcessor(2048, 1, 1);
  proc.onaudioprocess = (ev) => onAudio(ev.inputBuffer.getChannelData(0));
  src.connect(proc);
  proc.connect(state.audioCtx.destination); // required for onaudioprocess to fire; output is silent
  state.processor = proc;
}

function onAudio(input) {
  const frame = new Float32Array(input);
  let sum = 0;
  for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
  const rms = Math.sqrt(sum / frame.length);
  const ms = (frame.length / state.audioCtx.sampleRate) * 1000;
  const listeningForWake = listensAlways() && state.phase === "armed" && state.serverSpeech;

  if (selfIsLoud()) {
    // Netra is beeping or talking: don't record it, don't treat it as background noise, don't start on it.
    if (vad.active) vad.startedAt = Math.max(vad.startedAt, performance.now()); // the wait for speech starts after
    vad.preroll = [];
    return;
  }

  if (!vad.active) {
    vad.preroll.push(frame);
    if (vad.preroll.length > VAD.PREROLL_FRAMES) vad.preroll.shift();
    if (!vad.speaking) vad.floor = vad.floor * 0.95 + rms * 0.05; // track background noise
    if (listeningForWake && rms > threshold()) beginUtterance(false);
    return;
  }
  vad.chunks.push(frame);
  els.ring.style.setProperty("--lvl", String(1 + Math.min(rms * 12, 0.8)));
  const elapsed = performance.now() - vad.startedAt;
  if (rms > threshold()) { vad.speechMs += ms; vad.silentMs = 0; if (vad.speechMs > 300 && !vad.speechAt) vad.speechAt = performance.now(); }
  else vad.silentMs += ms;

  if (vad.speechMs > VAD.MIN_SPEECH_MS && vad.silentMs > VAD.SILENCE_END_MS) endUtterance();
  else if (elapsed > VAD.MAX_MS) endUtterance();
  else if (vad.speechMs < 150 && elapsed > VAD.NO_SPEECH_GIVEUP_MS) cancelUtterance("I didn't hear anything. Tap and speak again.");
}
const threshold = () => Math.max(0.018, vad.floor * 3);

function beginUtterance(withEarcon = true) {
  vad.active = true; vad.chunks = [...vad.preroll]; vad.silentMs = 0; vad.speechMs = 0; vad.speechAt = 0;
  vad.startedAt = performance.now();
  setPhase("listening");
  if (withEarcon) ear.listen();
}
function cancelUtterance(msg) {
  vad.active = false; vad.chunks = [];
  if (listensAlways()) { setPhase("armed"); return; } // silent in hands-free / guide: no nagging
  setPhase("idle"); ear.error(); speakBrowser(msg, "en-IN");
}
function endUtterance() {
  vad.active = false;
  const wav = encodeWav(vad.chunks, state.audioCtx.sampleRate, 16000);
  vad.chunks = [];
  if (state.mode === "tap") ear.done();
  ask({ audio: wav, requireWake: state.mode === "hands" });
}

function encodeWav(chunks, inRate, outRate) {
  const len = chunks.reduce((n, c) => n + c.length, 0);
  const pcm = new Float32Array(len);
  let off = 0; for (const c of chunks) { pcm.set(c, off); off += c.length; }
  const ratio = inRate / outRate, outLen = Math.floor(len / ratio);
  const buf = new ArrayBuffer(44 + outLen * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + outLen * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, outRate, true); v.setUint32(28, outRate * 2, true); v.setUint16(32, 2, true);
  v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, outLen * 2, true);
  for (let i = 0; i < outLen; i++) {
    // average the samples that fall into this output slot (cheap low-pass before decimation)
    const a = Math.floor(i * ratio), b = Math.min(len, Math.floor((i + 1) * ratio));
    let s = 0; for (let j = a; j < b; j++) s += pcm[j];
    s = Math.max(-1, Math.min(1, s / Math.max(1, b - a)));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

// ---------------------------------------------------------------- browser speech recognition fallback
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let recog = null;
function browserListen() {
  if (!SR) {
    sayError("This browser can't recognise speech and the server speech key isn't set. Use Chrome, or type your question.");
    return;
  }
  recog = new SR();
  recog.lang = els.lang.value;
  recog.interimResults = true;
  recog.continuous = state.mode === "hands";
  let finalText = "";
  recog.onresult = (e) => {
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) {
        finalText = r[0].transcript;
        if (state.mode === "hands") ask({ text: finalText, language: recog.lang, requireWake: true });
      } else interim += r[0].transcript;
    }
    if (interim) caption("… " + interim);
  };
  recog.onerror = (e) => {
    if (e.error === "no-speech" || e.error === "aborted") return;
    console.error("Browser speech recognition error", e.error);
    if (e.error === "network") {
      sayError("Chrome's own speech recognition couldn't reach Google's servers. Reload this page with Command Shift R so Netra uses its server speech, or type your question in the panel.");
    } else if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      sayError("Netra can't use the microphone. Allow microphone access for this site and reload.");
    } else {
      sayError("Speech recognition stopped (" + e.error + "). Tap to try again.");
    }
  };
  recog.onend = () => {
    if (state.mode === "tap" && finalText) ask({ text: finalText, language: recog.lang });
    else if (state.mode === "tap" && state.phase === "listening") setPhase("idle");
    else if (state.mode === "hands" && state.phase !== "idle") setTimeout(() => recog && recog.start(), 300);
  };
  recog.start();
  if (state.mode === "tap") { setPhase("listening"); ear.listen(); } else setPhase("armed");
}

// ---------------------------------------------------------------- the question round trip
// Two cases: a static public demo with no backend at all, or a real server started without API keys
// (e.g. `docker compose up` with no .env). Both show the demo video; the wording says which it is.
function showDemo(speak) {
  const card = document.getElementById("demoCard");
  if (state.demoReason === "no_keys") {
    document.getElementById("demoTitle").textContent = "API keys not set";
    document.getElementById("demoText").textContent =
      "Netra's server is running, but no vision key is set, so it can't answer yet. Add GEMINI_API_KEY (and DEEPGRAM_API_KEY for voice) to backend/.env and restart. Meanwhile, watch the demo to see it answer for real.";
  }
  card.hidden = false;
  caption("");
  if (speak) speakBrowser(state.demoReason === "no_keys"
    ? "Netra is running, but its API keys are not set. Watch the demo video on screen to see it answer."
    : "This is a demo of Netra. Its speech and vision models aren't connected on this link. Watch the demo video on screen to see it answer.", "en-IN");
}

async function ask({ audio = null, text = "", language = "", requireWake = false, retry = 0 }) {
  if (state.demo) return showDemo(false);
  if (state.busy) return;
  state.busy = true;
  if (!requireWake) setPhase("thinking");
  const form = new FormData();
  form.append("session_id", SESSION);
  if (audio) form.append("audio", audio, "speech.wav");
  form.append("text", text);
  form.append("language", language);
  form.append("image", grabFrame(1568));
  form.append("thumb", grabFrame(200));
  form.append("camera_facing", state.uploadedImage ? "photo" : state.cameraFacing);
  form.append("mode", state.mode);
  form.append("require_wake", String(requireWake));
  form.append("want_audio", "true");

  let res, body;
  try {
    res = await fetch("/api/ask", { method: "POST", body: form });
    body = await res.json();
  } catch (e) {
    console.error("Netra /api/ask failed", e);
    state.busy = false;
    return sayError("Netra can't reach its server. Check the connection and try again.");
  }
  state.busy = false;
  if (!res.ok) return sayError(body?.error?.message || `Netra's server failed (HTTP ${res.status}). Try again.`);

  if (body.heard_language) state.lastLang = body.heard_language;
  if (body.command) {
    logLine("u", body.transcript, body.heard_language || "");
    if (body.command === "guide_on") setMode("guide");
    else if (body.command === "guide_off") setMode("tap", { announce: true });
    return;
  }
  if (body.ignored) {
    if (body.reason === "no_wake_word") caption("(not for Netra) " + body.transcript);
    setPhase(listensAlways() ? "armed" : "idle");
    if (body.reason === "no_speech" && state.mode === "tap") { ear.error(); speakBrowser("I didn't catch that. Please say it again.", "en-IN"); }
    return;
  }
  if (requireWake) setPhase("thinking");

  if (!retry) logLine("u", body.transcript, body.heard_language || "");
  const meta = [body.status, body.intent, body.timings?.total_ms ? body.timings.total_ms + " ms" : ""].filter(Boolean).join(" · ");
  logLine("a" + (body.status === "answered" ? "" : " warn"), body.reply, meta);
  renderDetails(body);
  showTimings(body.timings);
  if (body.remembered || body.forgotten) { ear.saved(); loadMemory(); }
  else if (body.memory_match) highlightMemory(body.memory_match);
  if (body.tts_error) console.warn("Server voice failed, using browser voice:", body.tts_error);

  await say(body.reply, body.reply_language, body.audio_mp3_b64);

  // "thoda left, thoda paas": after guiding, look again by itself so Ravi doesn't have to re-ask.
  if (body.status === "needs_reframe" && retry < MAX_REFRAME_RETRIES && state.phase !== "listening") {
    await new Promise((r) => setTimeout(r, 1600));
    if (state.phase === "idle" || state.phase === "armed") {
      return ask({ text: body.transcript, language: body.heard_language, retry: retry + 1 });
    }
  }
}

function sayError(msg) {
  setPhase("error");
  ear.error();
  logLine("e", msg);
  caption(msg);
  speakBrowser(msg, "en-IN").then(() => { if (state.phase === "error") setPhase(state.mode === "hands" ? "armed" : "idle"); });
}

function renderDetails(b) {
  const d = els.details;
  d.replaceChildren();
  const rows = b.details || [];
  if (!rows.length && !b.remembered) { d.hidden = true; return; }
  for (const { label, value } of rows) {
    const k = document.createElement("div"); k.className = "k"; k.textContent = label;
    const v = document.createElement("div"); v.className = "v"; v.textContent = value;
    d.append(k, v);
  }
  if (b.remembered) {
    const s = document.createElement("div"); s.className = "badge";
    s.textContent = "Saved to My things: " + b.remembered.label; d.append(s);
  }
  d.hidden = false;
}
function showTimings(t) {
  if (!t) return;
  els.pillTiming.textContent = Object.entries(t).map(([k, v]) => `${k.replace("_ms", "")} ${v}`).join(" · ") + " ms";
}

// ---------------------------------------------------------------- memory panel
async function loadMemory() {
  let items = [];
  try {
    const r = await fetch("/api/memory");
    if (!r.ok) throw new Error("HTTP " + r.status);
    items = (await r.json()).items;
  } catch (e) {
    console.error("Couldn't load saved things", e);
    els.memory.innerHTML = "<li>Couldn't load your saved things. Reload the page.</li>";
    return;
  }
  els.memory.replaceChildren(...(items.length ? items.map(memoryRow) : [emptyMemory()]));
}
function emptyMemory() {
  const li = document.createElement("li");
  li.className = "dim small";
  li.textContent = "Nothing saved yet. Hold a medicine and say “Netra, remember this is my morning BP tablet”.";
  return li;
}
function memoryRow(i) {
  const li = document.createElement("li"); li.dataset.id = i.id;
  const img = document.createElement("img"); img.alt = "";
  if (i.thumb) img.src = "data:image/jpeg;base64," + i.thumb;
  const t = document.createElement("div"); t.className = "t";
  const b = document.createElement("b"); b.textContent = i.label;
  const s = document.createElement("span"); s.textContent = i.description;
  t.append(b, s);
  const del = document.createElement("button"); del.textContent = "×"; del.title = "Forget"; del.setAttribute("aria-label", "Forget " + i.label);
  del.onclick = async () => {
    const r = await fetch("/api/memory/" + i.id, { method: "DELETE" });
    if (!r.ok) { const body = await r.json().catch(() => ({})); return sayError(body?.error?.message || "Couldn't delete that item."); }
    loadMemory();
  };
  li.append(img, t, del);
  return li;
}
function highlightMemory(id) {
  els.memory.querySelectorAll("li").forEach((li) => li.classList.toggle("hit", li.dataset.id === id));
}

// ---------------------------------------------------------------- input wiring
function onTalkPress() {
  if (state.demo) return showDemo(false);
  if (state.phase === "speaking") { stopSpeaking(); return; } // barge-in
  if (state.busy || state.phase === "thinking") return;
  if (!state.serverSpeech) {
    if (state.mode === "tap") browserListen();
    return;
  }
  if (vad.active) { endUtterance(); return; } // second tap = "I'm done"
  beginUtterance(true);
}

// ---------------------------------------------------------------- modes
// tap: tap to ask · hands: always listening for "Netra…" · guide: always listening + live walking guidance
const listensAlways = () => state.mode === "hands" || state.mode === "guide";
const langKey = () => {
  const l = (state.lastLang || els.lang.value || "en-IN").slice(0, 2);
  return l === "kn" || l === "hi" ? l : "en";
};
const LOCAL = { kn: "kn-IN", hi: "hi-IN", en: "en-IN" };
const PHRASE = {
  handsOn: { en: "Hands-free on. Say Netra, then your question.", hi: "हैंड्स-फ़्री चालू। पहले नेत्रा कहिए, फिर सवाल।", kn: "ಹ್ಯಾಂಡ್ಸ್-ಫ್ರೀ ಆನ್. ಮೊದಲು ನೇತ್ರ ಅನ್ನಿ, ನಂತರ ಪ್ರಶ್ನೆ ಕೇಳಿ." },
  guideOn: { en: "Guide mode on. I'll tell you what's ahead. Say stop to end.", hi: "गाइड मोड चालू। मैं आगे का रास्ता बताती रहूँगी। बंद करने के लिए कहिए, बंद करो।", kn: "ಗೈಡ್ ಮೋಡ್ ಆನ್. ಮುಂದೆ ಏನಿದೆ ಅಂತ ಹೇಳ್ತಾ ಇರ್ತೀನಿ. ನಿಲ್ಲಿಸಲು ನಿಲ್ಲಿಸು ಅನ್ನಿ." },
  guideOff: { en: "Guide mode off.", hi: "गाइड मोड बंद।", kn: "ಗೈಡ್ ಮೋಡ್ ಆಫ್." },
  webcam: { en: "This camera faces you, so I can only see what's behind you. For walking, use the phone's back camera.", hi: "यह कैमरा आपकी तरफ़ है, इसलिए मुझे सिर्फ़ आपके पीछे का दिखता है। चलने के लिए फ़ोन का पीछे वाला कैमरा इस्तेमाल कीजिए।", kn: "ಈ ಕ್ಯಾಮೆರಾ ನಿಮ್ಮ ಕಡೆ ಇದೆ, ಹಾಗಾಗಿ ನಿಮ್ಮ ಹಿಂದೆ ಇರುವುದು ಮಾತ್ರ ಕಾಣುತ್ತೆ. ನಡೆಯಲು ಫೋನಿನ ಹಿಂದಿನ ಕ್ಯಾಮೆರಾ ಬಳಸಿ." },
  loading: { en: "Starting the guide, one moment.", hi: "गाइड शुरू हो रहा है, एक पल।", kn: "ಗೈಡ್ ಶುರುವಾಗ್ತಿದೆ, ಒಂದು ಕ್ಷಣ." },
};
const phrase = (k) => PHRASE[k][langKey()];

function setMode(mode, { announce = false } = {}) {
  const wasGuide = state.mode === "guide";
  state.mode = mode;
  for (const [el, m] of [[els.modeTap, "tap"], [els.modeHands, "hands"], [els.modeGuide, "guide"]]) {
    el.classList.toggle("on", mode === m);
    el.setAttribute("aria-checked", String(mode === m));
  }
  if (recog) { const r = recog; recog = null; r.onend = null; r.abort(); }
  vad.active = false;
  if (wasGuide && mode !== "guide") stopGuide(announce);
  if (mode === "hands") {
    setPhase("armed");
    if (!state.serverSpeech) browserListen();
    speakBrowser(phrase("handsOn"), LOCAL[langKey()]);
  } else if (mode === "guide") {
    setPhase("armed");
    if (!state.serverSpeech) browserListen();
    startGuide();
  } else {
    setPhase("idle");
  }
}

// ---------------------------------------------------------------- guide mode
// The user is really talking to Netra: real speech has started, and it hasn't run on for so long that it must be
// street noise (a question is a few seconds; a recording that keeps "speaking" past 6 s is traffic or chatter).
const userSpeaking = () => vad.active && vad.speechAt > 0 && performance.now() - vad.speechAt < 6000;
async function startGuide() {
  if (state.uploadedImage) {
    setMode("tap");
    return sayError("Guide mode needs the live camera. Choose Back to live camera first.");
  }
  if (!window.NetraGuide) {
    setMode("tap");
    return sayError("The guide couldn't load: the object detector library didn't download. Check the internet and reload.");
  }
  els.guideBadge.hidden = false;
  els.guideInfo.textContent = "loading detector…";
  els.boxes.classList.toggle("mirror", state.cameraFacing === "user");
  // A laptop webcam faces the user: it sees them and the room behind them, not the way ahead.
  speakBrowser(phrase(state.cameraFacing === "user" ? "webcam" : "loading"), LOCAL[langKey()]);
  try {
    await window.NetraGuide.start({
      video: els.video,
      canvas: els.boxes,
      mirrored: state.cameraFacing === "user",
      lang: langKey,
      isSpeaking: () => selfSound.talking > 0,
      // the user is talking to Netra or waiting for its answer: hold everything except danger warnings
      // Only real speech (or a pending answer) holds guidance back: street noise alone keeps the recorder
      // "active" (measured 2026-11-30: it starved every walking instruction for a whole 35 s walk).
      userBusy: () => userSpeaking() || state.busy || state.phase === "thinking",
      speak: guideSpeak,
      buzz,
      sceneTick: guideScene,
    });
  } catch (e) {
    console.error("Netra guide failed to start", e);
    setMode("tap");
    return sayError("The guide couldn't start the object detector. Check the internet and try again.");
  }
  if (state.mode !== "guide") return; // switched away while loading
  logLine("a", phrase("guideOn"), "guide mode");
  guideSpeak(phrase("guideOn"), true);
  state.guideStatusTimer = setInterval(() => {
    const st = window.NetraGuide.status();
    els.guideInfo.textContent = st.running ? `${st.fps} fps · ${st.summary || "path clear"}` : "stopped";
  }, 500);
}

function stopGuide(announce) {
  window.NetraGuide?.stop();
  clearInterval(state.guideStatusTimer);
  els.guideBadge.hidden = true;
  if (announce) { logLine("a", phrase("guideOff"), "guide mode"); speakBrowser(phrase("guideOff"), LOCAL[langKey()]); }
}

function guideSpeak(text, urgent) {
  if (state.mode !== "guide") return;
  if (!urgent && (userSpeaking() || state.busy)) return; // don't talk over the user's question
  if (urgent && selfSound.talking > 0 && "speechSynthesis" in window) speechSynthesis.cancel();
  else if (selfSound.talking > 0) return; // never talk over a sentence that's still playing
  caption(text);
  speakBrowser(text, LOCAL[langKey()]);
}

async function guideScene(objects) {
  const frame = grabFrame(1024);
  if (!frame) return "";
  const form = new FormData();
  form.append("session_id", SESSION);
  form.append("image", frame);
  form.append("language", LOCAL[langKey()]);
  form.append("camera_facing", state.cameraFacing);
  form.append("objects", objects);
  const res = await fetch("/api/guide", { method: "POST", body: form });
  const body = await res.json();
  if (!res.ok) throw new Error(body?.error?.message || "walking instruction failed (HTTP " + res.status + ")");
  return body.reply || "";
}

async function boot() {
  els.start.hidden = true;
  els.app.hidden = false;
  earCtx = new AudioContext(); // unlock audio inside the gesture
  speechSynthesis?.getVoices();

  const health = await fetch("/api/health").then((r) => (r.ok ? r.json() : null)).catch((e) => {
    console.warn("Netra health check failed", e); return null;
  });
  // No AI backend on this link (public demo build, or a server without keys): show the demo video instead.
  if (!health || !health.vision) {
    state.demo = true;
    state.demoReason = health ? "no_keys" : "no_backend";
    els.pillVision.textContent = health ? "vision: key not set" : "vision: demo (not connected)";
    els.pillVision.className = "pill bad";
    els.pillSpeech.textContent = health ? "hear: " + health.stt : "hear: demo (not connected)";
    await startCamera();
    setPhase("idle");
    showDemo(true);
    return;
  }
  state.serverSpeech = health.stt !== "browser"; // server does speech-to-text (Sarvam or Deepgram)
  els.pillVision.textContent = health.vision ? "vision: " + health.model : "vision: NO KEY";
  els.pillVision.className = "pill " + (health.vision ? "ok" : "bad");
  els.pillSpeech.textContent = "hear: " + (state.serverSpeech ? health.stt : "browser (" + els.lang.value + ")") +
    " · voice: " + (health.tts === "browser" ? "browser" : health.tts);
  els.pillSpeech.className = "pill " + (state.serverSpeech ? "ok" : "");

  await startCamera();
  if (state.serverSpeech) {
    try { await startMic(); }
    catch (e) {
      console.error("Microphone unavailable", e);
      sayError("Netra can't use the microphone (" + e.name + "). Allow microphone access and reload.");
      return;
    }
  }
  loadMemory();
  setPhase("idle");
  ear.saved();
  say("Netra is ready. Tap anywhere and ask.", "en-IN");
}

els.start.addEventListener("click", boot, { once: true });
els.start.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") els.start.click(); });
els.stage.addEventListener("click", onTalkPress);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !els.app.hidden && document.activeElement?.tagName !== "INPUT") { e.preventDefault(); onTalkPress(); }
});
els.modeTap.onclick = () => setMode("tap");
els.modeHands.onclick = () => setMode("hands");
els.modeGuide.onclick = () => setMode(state.mode === "guide" ? "tap" : "guide", { announce: true });

// "Screen off": a black curtain like the wearable has no screen. Tap = talk, long-press = show again.
let pressTimer;
els.curtain.onclick = () => { els.curtainOverlay.hidden = false; };
els.curtainOverlay.addEventListener("pointerdown", () => {
  pressTimer = setTimeout(() => { pressTimer = null; els.curtainOverlay.hidden = true; buzz(80); }, 800);
});
els.curtainOverlay.addEventListener("pointerup", () => { if (pressTimer) { clearTimeout(pressTimer); onTalkPress(); } });

els.typeForm.onsubmit = (e) => {
  e.preventDefault();
  const q = els.typeText.value.trim();
  if (!q) return;
  els.typeText.value = "";
  ask({ text: q, language: "" });
};
els.photo.onchange = () => {
  const f = els.photo.files[0];
  if (!f) return;
  const img = new Image();
  img.onload = () => {
    state.uploadedImage = img;
    els.uploaded.src = img.src; els.uploaded.hidden = false; els.video.hidden = true;
    els.clearPhoto.hidden = false; els.noCamera.hidden = true;
    caption("Using your photo. Ask about it.");
  };
  img.onerror = () => sayError("That file couldn't be opened as a picture. Try a JPEG or PNG.");
  img.src = URL.createObjectURL(f);
};
els.clearPhoto.onclick = () => {
  state.uploadedImage = null; els.uploaded.hidden = true; els.video.hidden = false; els.clearPhoto.hidden = true;
  els.photo.value = "";
  caption("Back to the live camera.");
};
els.resetConvo.onclick = async () => {
  await fetch(`/api/session/${SESSION}/reset`, { method: "POST" });
  els.log.replaceChildren(); els.details.hidden = true; caption("New conversation.");
};
els.lang.onchange = () => { if (!state.serverSpeech) els.pillSpeech.textContent = "speech: browser (" + els.lang.value + ")"; };

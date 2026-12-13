// Netra web client. Built for a blind user first: the whole screen is one button, every state has a
// sound and a vibration, and nothing needs sight. The side panel is for sighted helpers and demos.
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  start: $("start"), app: $("app"), stage: $("stage"), video: $("video"), uploaded: $("uploaded"),
  noCamera: $("noCamera"), ring: $("ring"), stateLabel: $("stateLabel"), caption: $("caption"),
  modeGuide: $("modeGuide"), modeWalkBtn: $("modeWalkBtn"), modeGuideBtn: $("modeGuideBtn"), boxes: $("boxes"), guideBadgeName: $("guideBadgeName"),
  guideBadge: $("guideBadge"), guideInfo: $("guideInfo"), curtain: $("curtain"), curtainOverlay: $("curtainOverlay"),
  pillVision: $("pillVision"), pillSpeech: $("pillSpeech"), pillTiming: $("pillTiming"),
  details: $("details"), log: $("log"), typeForm: $("typeForm"), typeText: $("typeText"),
  photo: $("photo"), clearPhoto: $("clearPhoto"), lang: $("lang"), memory: $("memory"),
  resetConvo: $("resetConvo"), canvas: $("canvas"),
};

const SESSION = (localStorage.netraSession ||= crypto.randomUUID());

// Private hosted servers need an access code (sent as X-Netra-Code on every /api/ call except health).
// It is asked once per device and remembered; a wrong code is forgotten and asked again.
const realFetch = window.fetch.bind(window);
const askForCode = () => {
  const c = (window.prompt("This Netra server is private. Enter the access code:") || "").trim();
  if (c) localStorage.netraCode = c;
  return c;
};
window.fetch = async (url, opts = {}) => {
  const isApi = typeof url === "string" && url.startsWith("/api/") && url !== "/api/health";
  if (!isApi) return realFetch(url, opts);
  const withCode = () => {
    const headers = new Headers(opts.headers || {});
    if (localStorage.netraCode) headers.set("X-Netra-Code", localStorage.netraCode);
    return realFetch(url, { ...opts, headers });
  };
  let res = await withCode();
  if (res.status === 401 && state.locked) {
    delete localStorage.netraCode;
    if (askForCode()) res = await withCode();
  }
  return res;
};
const MAX_REFRAME_RETRIES = 2;

const state = {
  serverSpeech: false,     // Sarvam STT/TTS available on the server
  mode: "off",             // off (before the first tap, or demo) | walk | guide | paused (see setMode)
  lastActive: "walk",      // walk or guide: what "start" (guide_on), Resume and a camera that came back return to
  tapped: false,           // the user tapped to talk, so this question needs no "Netra" even while paused
  micError: "",            // why the microphone can't be used ("" = it works)
  serverVoice: false,      // the server makes the speech (needed on iPhone, see speak())
  browserVoice: false,     // speechSynthesis is talking right now
  pendingTap: null,        // { label, url, until, keep }: the next tap opens this (a call, WhatsApp)
  offer: null,             // { name, to, route, until }: a route waiting for a yes
  trip: null,              // { name, to, nav, watch }: the route being followed
  activity: localStorage.netraActivity === "shop" ? "shop" : "walk",   // what they are doing: walk | shop (backend/app/modes.py)
  pitch: 0, heading: null, // from the tilt sensor and compass, see startTiltSensor()
  depthSaid: "",           // last obstacle-warning status told to the user
  items: [],               // saved things, notes, contacts and events
  intro: false,            // the guide's welcome is playing: detection stays quiet until it ends
  guideRun: 0,             // newest startGuide() call; older ones still loading give up
  phase: "idle",           // idle | armed | listening | thinking | speaking | error
  stream: null, audioCtx: null, processor: null, micSource: null,
  uploadedImage: null,     // HTMLImageElement used instead of the live camera
  busy: false,
  cameraFacing: "environment", // set from the real camera in showCamera()
  voice: false,            // the server streams the conversation over /ws/voice (voice.js)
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
/** Short beep heard from the object's side (-1 = left ear … +1 = right ear); urgent = sharper double beep. */
function ping(pan, urgent) {
  earCtx ||= new AudioContext();
  const freqs = urgent ? [1320, 1320] : [990];
  const dur = urgent ? 0.07 : 0.06;
  selfQuietFor(freqs.length * (dur + 0.04) * 1000);
  const panner = earCtx.createStereoPanner ? earCtx.createStereoPanner() : null;
  if (panner) { panner.pan.value = Math.max(-1, Math.min(1, pan)); panner.connect(earCtx.destination); }
  let t = earCtx.currentTime;
  for (const f of freqs) {
    const o = earCtx.createOscillator(), g = earCtx.createGain();
    o.frequency.value = f; o.type = "triangle";
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(urgent ? 0.28 : 0.16, t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(panner || earCtx.destination); o.start(t); o.stop(t + dur + 0.02);
    t += dur + 0.04;
  }
}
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
  idle: "Starting…", armed: "Walk mode · just ask, or tap", listening: "Listening…",
  thinking: "Looking…", speaking: "Speaking · tap to stop", error: "Tap to try again",
};
function setPhase(p) {
  state.phase = p;
  els.ring.dataset.state = p;
  els.stateLabel.textContent = p !== "armed" ? LABELS[p] : state.mode === "paused" ? "Paused · say “start”"
    : state.mode === "guide" ? "Guide mode · just ask, or tap"
    : state.mode === "walk" && state.activity === "shop" ? "Shopping · just ask, or tap" : LABELS[p];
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
// iPhone cuts off the camera and mic (tracks muted, audio "interrupted") about 1.4 s after the page starts talking with
// speechSynthesis (seen in an iPhone 16 log, 2026-12-11; cause inferred from the timing). So when the server has a voice,
// speech is fetched as a clip and played through the same AudioContext as the mic. speechSynthesis is only the fallback.
const clips = new Map();          // "lang|text" -> AudioBuffer, so repeated warnings play without waiting for the network
const MAX_CLIPS = 150;
const CLIP_TIMEOUT_MS = 4000;     // older than this, a walking instruction is out of date
let stopTalking = null;           // ends whatever is being said, or is still being fetched

async function decodeClip(b64) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  return earCtx.decodeAudioData(bytes.buffer);
}
async function fetchClip(text, lang) {
  const key = lang + "|" + text;
  if (clips.has(key)) return clips.get(key);
  const form = new FormData();
  form.append("text", text); form.append("language", lang);
  const res = await fetch("/api/tts", { method: "POST", body: form, signal: AbortSignal.timeout(CLIP_TIMEOUT_MS) });
  const body = await res.json();
  if (!res.ok) throw new Error(body?.error?.message || "voice failed (HTTP " + res.status + ")");
  if (!body.audio_mp3_b64) throw new Error("the server has no voice for " + lang);
  const clip = await decodeClip(body.audio_mp3_b64);
  if (clips.size >= MAX_CLIPS) clips.delete(clips.keys().next().value);
  clips.set(key, clip);
  return clip;
}
/** Say `text`; `b64` is a ready-made clip if the server already sent one. Resolves true when it ends, false if it was cut off. */
// timing: for answers, { spokeEndAt, sentAt, repliedAt, server } from ask(); logged with the moment the audio starts.
function speak(text, lang = els.lang.value, b64 = null, timing = null) {
  silence();
  const askedAt = performance.now(), cached = !b64 && clips.has(lang + "|" + text);
  let started = false;
  // Time-sensitive: how long from "say this" (or from the end of their question) until they hear it.
  const startedNow = (voice) => {
    started = true;
    const now = performance.now(), ms = (t) => (t ? Math.round(now - t) : undefined);
    if (timing) {
      reportMedia("answer timing", { voice, spoke_end_to_audio_ms: ms(timing.spokeEndAt), send_to_audio_ms: ms(timing.sentAt),
        reply_to_audio_ms: ms(timing.repliedAt), round_trip_ms: Math.round(timing.repliedAt - timing.sentAt),
        server_ms: timing.server?.total_ms, network_ms: timing.server?.total_ms != null ? Math.round(timing.repliedAt - timing.sentAt - timing.server.total_ms) : undefined,
        server: timing.server });
    } else reportMedia("said", { text: text.slice(0, 200), voice, wait_ms: ms(askedAt), cached });
  };
  return new Promise((resolve) => {
    let ended = false, source = null, guard = 0;
    selfSound.talking++;
    const end = (whole) => {
      if (ended) return;
      ended = true;
      clearTimeout(guard);
      if (stopTalking === cut) stopTalking = null;
      if (source) { source.onended = null; source.stop(); }
      if (state.browserVoice) { state.browserVoice = false; speechSynthesis.cancel(); }
      selfSound.talking = Math.max(0, selfSound.talking - 1);
      selfQuietFor(0);
      if (!started && !timing) reportMedia("not said", { text: text.slice(0, 200), wait_ms: Math.round(performance.now() - askedAt), cached });
      resolve(!!whole);
    };
    const cut = () => end(false), done = () => end(true);
    stopTalking = cut;
    const withBrowser = () => {
      if (!("speechSynthesis" in window)) return done();
      state.browserVoice = true;
      const u = new SpeechSynthesisUtterance(text);
      u.lang = lang;
      const voice = speechSynthesis.getVoices().find((v) => v.lang.replace("_", "-") === u.lang);
      if (voice) u.voice = voice;
      u.rate = 1.05;
      // Chrome sometimes never fires onend (long text, missing voice): don't let Netra get stuck "speaking".
      guard = setTimeout(done, 2500 + text.length * 90);
      u.onend = u.onerror = done;
      speechSynthesis.speak(u);
      startedNow("browser");
    };
    if (!b64 && !state.serverVoice) return withBrowser();
    (b64 ? decodeClip(b64) : fetchClip(text, lang)).then((clip) => {
      if (ended) return;
      wakeAudio();
      source = earCtx.createBufferSource();
      source.buffer = clip;
      source.connect(earCtx.destination);
      source.onended = done;
      guard = setTimeout(done, clip.duration * 1000 + 1500); // an interrupted iPhone never fires onended
      source.start();
      startedNow(cached ? "server (preloaded)" : "server");
    }).catch((e) => {
      console.warn("Netra's server voice failed, using the browser voice", e);
      reportMedia("server voice failed", { why: String(e).slice(0, 200) });
      if (!ended) withBrowser();
    });
  });
}
/** Fetch the urgent warnings ahead of time, one by one, so a "Stop" never waits for the network. */
async function preloadWarnings(lang) {
  if (!state.serverVoice) return;
  try { for (const text of [PHRASE.offline[lang], ...window.NetraGuide.urgentPhrases(lang), PHRASE.noCamera[lang]]) await fetchClip(text, LOCAL[lang]); }
  catch (e) { console.warn("Netra couldn't preload the warnings; they'll be fetched when needed", e); }
}
/** iPhone leaves audio "interrupted" after a call or another app; bring it back. Never waits: resume() can hang there. */
function wakeAudio() {
  if (earCtx && earCtx.state !== "running") earCtx.resume().catch((e) => console.warn("Netra couldn't resume audio", e));
}
async function say(text, lang, mp3, timing = null) {
  setPhase("speaking");
  caption(text);
  await speak(text, lang, mp3, timing);
  if (state.phase === "speaking") setPhase(restPhase());
}
/** Cut off whatever Netra is saying, in either voice. */
function silence() { stopTalking?.(); }
function stopSpeaking() {
  silence();
  setPhase(restPhase());
}

// ---------------------------------------------------------------- camera
const CAMERA = { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } };
const MIC = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
/**
 * Open the camera and the microphone in ONE request. On iPhone a second getUserMedia call can silence the track an
 * earlier call returned (WebKit bug 179363): opening the mic after the camera gave a black picture on an iPhone 16.
 */
async function startMedia() {
  const wantMic = state.serverSpeech;
  state.stream?.getTracks().forEach((t) => t.stop());
  let stream = null, camError = null, micError = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: CAMERA, ...(wantMic && { audio: MIC }) });
  } catch (e) {
    console.warn("Netra couldn't open camera and microphone together, trying one at a time", e);
    camError = e;
    if (wantMic) {
      try { stream = await navigator.mediaDevices.getUserMedia({ video: CAMERA }); camError = null; micError = e; }
      catch (e2) {
        camError = e2;
        try { stream = await navigator.mediaDevices.getUserMedia({ audio: MIC }); }
        catch (e3) { micError = e3; }
      }
    }
  }
  state.stream = stream;
  state.micError = micError
    ? "Netra can't hear you: the microphone is blocked (" + micError.name + "). Allow microphone access and reload." : "";
  const cam = stream?.getVideoTracks()[0];
  els.noCamera.hidden = !!cam;
  if (cam) await showCamera(cam);
  else {
    console.error("Netra camera unavailable", camError);
    els.video.srcObject = null;
    els.noCamera.textContent = "Camera unavailable (" + camError.name + "). Allow camera access, or use a photo from the panel.";
  }
  if (stream?.getAudioTracks().length) await connectMic(stream);
  reportMedia("started", { camError: camError?.name, micError: micError?.name });
}
async function showCamera(cam) {
  els.video.srcObject = new MediaStream([cam]);
  // Laptops only have a webcam facing the user (facingMode is "user" or not reported). Mirror its preview
  // like a selfie camera, and tell the server so left/right directions get swapped. The photo itself is
  // sent unmirrored, so printed text (medicine names, bills) stays readable.
  state.cameraFacing = cam.getSettings().facingMode === "environment" ? "environment" : "user";
  els.video.classList.toggle("mirror", state.cameraFacing === "user");
  for (const ev of ["mute", "unmute", "ended"]) cam.addEventListener(ev, () => { reportMedia("camera " + ev); if (ev === "unmute") cameraBack(); });
  // iPhone doesn't always autoplay a new stream. Don't wait forever: the guide notices by itself if no frames come.
  const played = els.video.play().then(() => "", (e) => e.name);
  const problem = await Promise.race([played, new Promise((r) => setTimeout(() => r("timeout"), 4000))]);
  if (problem) { console.warn("Netra camera preview didn't start playing: " + problem); reportMedia("preview " + problem); }
}
/** The picture came back by itself (end of a phone call, another app closed): carry on guiding. */
function cameraBack() {
  wakeAudio();
  els.video.play().catch((e) => console.warn("Netra camera preview didn't resume", e));
  // Not with the browser voice: on iPhone that voice may be what cut the camera, so this would loop.
  if (state.cameraLost && state.mode === "paused" && state.serverVoice) { state.cameraLost = false; setMode(state.lastActive, { hello: "walkAgain" }); }
}
/** Send camera/mic state and what Netra said by itself (no pictures or sound) to the server log: a phone's own console can't be read. */
function reportMedia(event, extra = {}) {
  const cam = els.video.srcObject?.getVideoTracks()[0], mic = state.stream?.getAudioTracks()[0];
  const brief = (t) => t && { state: t.readyState, muted: t.muted };
  const v = els.video;
  const info = { event, ...extra, cam: brief(cam), mic: brief(mic), facing: state.cameraFacing,
    video: { w: v.videoWidth, h: v.videoHeight, ready: v.readyState, paused: v.paused }, audio: earCtx?.state, talking: selfSound.talking, browserVoice: state.browserVoice };
  fetch("/api/client-log", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(info) })
    .then((r) => { if (!r.ok) console.warn("Netra couldn't log camera state: HTTP " + r.status); },
          (e) => console.warn("Netra couldn't log camera state", e));
}
const cameraLive = () => els.video.srcObject?.getVideoTracks()[0]?.readyState === "live";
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

async function connectMic(stream) {
  state.audioCtx = earCtx; // one context for mic, beeps and voice: iPhone handles a single audio session best
  wakeAudio();
  state.micSource?.disconnect();
  state.micSource = state.audioCtx.createMediaStreamSource(stream);
  if (!state.processor) {
    state.processor = state.audioCtx.createScriptProcessor(2048, 1, 1);
    state.processor.onaudioprocess = (ev) => onAudio(ev.inputBuffer.getChannelData(0));
    state.processor.connect(state.audioCtx.destination); // required for onaudioprocess to fire; output is silent
  }
  state.micSource.connect(state.processor);
}

function onAudio(input) {
  const frame = new Float32Array(input);
  if (window.NetraVoice?.connected()) { window.NetraVoice.feed(frame, state.audioCtx.sampleRate, selfIsLoud()); return; } // the server hears live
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
    if (listeningForWake && rms > threshold()) beginUtterance();
    return;
  }
  vad.chunks.push(frame);
  els.ring.style.setProperty("--lvl", String(1 + Math.min(rms * 12, 0.8)));
  const elapsed = performance.now() - vad.startedAt;
  if (rms > threshold()) { vad.speechMs += ms; vad.silentMs = 0; if (vad.speechMs > 300 && !vad.speechAt) vad.speechAt = performance.now(); }
  else vad.silentMs += ms;

  if (vad.speechMs > VAD.MIN_SPEECH_MS && vad.silentMs > VAD.SILENCE_END_MS) endUtterance();
  else if (elapsed > VAD.MAX_MS) endUtterance();
  else if (vad.speechMs < 150 && elapsed > VAD.NO_SPEECH_GIVEUP_MS) cancelUtterance();
}
const threshold = () => Math.max(0.018, vad.floor * 3);

function beginUtterance(tapped = false) {
  state.tapped = tapped;
  vad.active = true; vad.chunks = [...vad.preroll]; vad.silentMs = 0; vad.speechMs = 0; vad.speechAt = 0;
  vad.startedAt = performance.now();
  setPhase("listening");
  if (tapped) ear.listen();
}
function cancelUtterance() {
  vad.active = false; vad.chunks = [];
  setPhase(restPhase()); // no spoken nagging: it would talk over the walking guidance
  if (state.tapped) ear.error();
}
function endUtterance() {
  vad.active = false;
  const wav = encodeWav(vad.chunks, state.audioCtx.sampleRate, 16000);
  vad.chunks = [];
  if (state.tapped) ear.done();
  ask({ audio: wav, requireWake: needsWake(), tapped: state.tapped, spokeEndAt: performance.now() - vad.silentMs });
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
const FATAL_SPEECH_ERRORS = new Set(["network", "not-allowed", "service-not-allowed", "audio-capture"]);
/** Keep listening until a fatal error; a tap starts it again after one. */
function browserListen() {
  if (recog) return;
  if (!SR) {
    sayError("This browser can't recognise speech and the server speech key isn't set. Use Chrome, or type your question.");
    return;
  }
  const r = recog = new SR();
  r.lang = els.lang.value;
  r.interimResults = true;
  r.continuous = true;
  r.onresult = (e) => {
    if (selfIsLoud()) return; // that's Netra's own voice
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const res = e.results[i];
      if (res.isFinal) {
        ask({ text: res[0].transcript, language: r.lang, requireWake: needsWake() });
        state.tapped = false;
      } else interim += res[0].transcript;
    }
    if (interim) caption("… " + interim);
  };
  r.onerror = (e) => {
    if (e.error === "no-speech" || e.error === "aborted") return;
    console.error("Browser speech recognition error", e.error);
    if (FATAL_SPEECH_ERRORS.has(e.error)) recog = null; // restarting would only fail again, in a loop
    if (e.error === "network") {
      sayError("Chrome's own speech recognition couldn't reach Google's servers. Reload this page with Command Shift R so Netra uses its server speech, or type your question in the panel.");
    } else if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      sayError("Netra can't use the microphone. Allow microphone access for this site and reload.");
    } else {
      sayError("Speech recognition stopped (" + e.error + "). Tap to try again.");
    }
  };
  r.onend = () => {
    if (state.phase === "listening") setPhase(restPhase());
    setTimeout(() => { if (recog === r) r.start(); }, 300);
  };
  r.start();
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
  if (speak) speak(state.demoReason === "no_keys"
    ? "Netra is running, but its API keys are not set. Watch the demo video on screen to see it answer."
    : "This is a demo of Netra. Its speech and vision models aren't connected on this link. Watch the demo video on screen to see it answer.", "en-IN");
}

async function ask({ audio = null, text = "", language = "", requireWake = false, tapped = false, retry = 0, skipCommands = false, place = null, spokeEndAt = 0 }) {
  if (state.demo) return showDemo(false);
  if (state.busy) return;
  state.busy = true;
  // They said something else: a later tap must not dial. In an emergency only "no" or time does that, not street chatter.
  if (!state.pendingTap?.keep) state.pendingTap = null;
  if (!requireWake) setPhase("thinking");
  const form = new FormData();
  form.append("session_id", SESSION);
  if (audio) form.append("audio", audio, "speech.wav");
  form.append("text", text);
  form.append("language", language);
  form.append("image", grabFrame(1568));   // 1920 made Gemini slow enough to time out (2026-12-12); 1568 still reads print
  form.append("thumb", grabFrame(200));
  form.append("camera_facing", state.uploadedImage ? "photo" : state.cameraFacing);
  form.append("mode", state.mode);
  form.append("activity", state.activity);
  if (isLive(state.offer) || isLive(state.pendingTap)) form.append("route_offered", "true");
  if (state.trip) form.append("navigating", "true");
  if (skipCommands) form.append("skip_commands", "true");
  if (place?.denied) form.append("location_denied", "true");
  else if (place) { form.append("lat", place.lat); form.append("lon", place.lon); }
  form.append("require_wake", String(requireWake));
  form.append("want_audio", "true");

  let res, body;
  const sentAt = performance.now();
  try {
    res = await fetch("/api/ask", { method: "POST", body: form });
  } catch (e) {
    console.error("Netra /api/ask failed", e);
    state.busy = false;
    return sayError("Netra can't reach its server. Check the connection and try again.");
  }
  try { body = await res.json(); }
  catch (e) {
    // The server answered, but not with an answer (it crashed): don't blame the user's internet.
    // 504 / 524: the Cloudflare tunnel gave up waiting and sent its own HTML page instead of Netra's message.
    console.error("Netra's server sent no answer (HTTP " + res.status + ")", e);
    state.busy = false;
    return sayError(res.status === 504 || res.status === 524 ? "Netra took too long to answer. Please ask again."
      : "Netra's server had a problem with that question. Please ask again.");
  }
  const repliedAt = performance.now();
  state.busy = false;
  if (!res.ok) return sayError(body?.error?.message || `Netra's server failed (HTTP ${res.status}). Try again.`);
  return handleAnswer(body, { timing: { spokeEndAt, sentAt, repliedAt, server: body.timings }, retry, tapped, requireWake });
}

/**
 * Act on an answer from the server, whichever way it came: the /api/ask reply, or an "answer" message on the voice
 * socket (voice.js). `spoken`: the server is already playing the reply's voice over the socket, so don't fetch it here.
 */
async function handleAnswer(body, { timing = null, spoken = false, retry = 0, tapped = false, requireWake = false } = {}) {
  const viaVoice = timing === null;
  if (body.heard_language) state.lastLang = body.heard_language;
  if (body.command) {
    logLine("u", body.transcript, body.heard_language || "");
    // Answered on the phone (no vision call): go back to listening, or the mic stays parked on "thinking".
    setPhase(restPhase());
    if (body.command === "need_location") {
      setPhase("thinking");
      const place = await whereAmI(body.precise);
      if (viaVoice && window.NetraVoice?.connected()) {
        // Same question again, now with the location, through the socket it came from.
        window.NetraVoice.send({ type: "ask", text: body.transcript, language: body.heard_language, skip_commands: true,
          image: grabFrame(1568), thumb: grabFrame(200), ...(place.denied ? { location_denied: true } : { lat: place.lat, lon: place.lon }) });
        return;
      }
      return ask({ text: body.transcript, language: body.heard_language, skipCommands: true, retry: 1, place });
    }
    if (body.command === "emergency") return emergency();
    if (body.command.startsWith("trip_")) return tripCommand(body.command);
    // "guide me" -> guide mode; "walk me through the road", "done shopping" -> walk mode (and the walking activity);
    // "let's do some shopping" -> walk mode, shelves. Paused: they turn Netra back on in that mode. Always a short line,
    // even when nothing changed, so speaking never gets silence back.
    if (body.command === "mode_guide") return setMode("guide", { announce: true, hello: resumeHello() });
    if (body.command === "mode_walk" || body.command === "mode_shop") return setActivity(body.command.slice(5), { announce: true, enterWalk: true });
    if (body.command === "scene_query") return answerSceneQuestion(body);
    if (body.command === "guide_on") setMode(state.lastActive, { announce: true, hello: resumeHello() });   // "start" while paused
    else if (body.command === "guide_off") setMode("paused", { announce: true });
    return;
  }
  if (body.ignored) {
    if (body.reason === "no_wake_word") caption("(not for Netra) " + body.transcript);
    setPhase(restPhase());
    if (body.reason === "no_speech" && tapped) { ear.error(); speak("I didn't catch that. Please say it again.", "en-IN"); }
    return;
  }
  if (requireWake) setPhase("thinking");

  if (!retry) logLine("u", body.transcript, body.heard_language || "");
  const meta = [body.status, body.intent, body.timings?.total_ms ? body.timings.total_ms + " ms" : ""].filter(Boolean).join(" · ");
  logLine("a" + (body.status === "answered" ? "" : " warn"), body.reply, meta);
  renderDetails(body);
  showTimings(body.timings);
  const act = body.action;
  if (act?.type === "call") waitForTap("Calling " + act.name, "tel:" + act.phone);
  if (act?.type === "whatsapp") waitForTap("WhatsApp to " + act.name, whatsappUrl(act.phone, act.text));
  if (act?.type === "route_offer") state.offer = { ...act, until: performance.now() + OFFER_MS };
  if (body.switch_mode) switchModeQuietly(body.switch_mode);
  if (body.remembered || body.forgotten || ["note", "contact", "event", "save_place", "emergency_contact"].includes(act?.type)) { ear.saved(); loadMemory(); }
  else if (body.memory_match) highlightMemory(body.memory_match);
  if (body.tts_error) console.warn("Server voice failed, using browser voice:", body.tts_error);

  if (spoken) caption(body.reply);   // voice.js plays the audio and manages the phase
  else await say(body.reply, body.reply_language, body.audio_mp3_b64, timing);

  // "thoda left, thoda paas": after guiding, look again by itself so Ravi doesn't have to re-ask.
  if (body.status === "needs_reframe" && retry < MAX_REFRAME_RETRIES && state.phase !== "listening") {
    await new Promise((r) => setTimeout(r, 1600));
    if (state.phase === "idle" || state.phase === "armed") {
      return ask({ text: body.transcript, language: body.heard_language, retry: retry + 1 });
    }
  }
}

/** The phone's position, or { denied }. Rounded to about 1 km unless `precise` (directions need the exact spot). */
function whereAmI(precise = false) {
  return new Promise((resolve) => {
    if (!navigator.geolocation) return resolve({ denied: true });
    navigator.geolocation.getCurrentPosition(
      ({ coords: c }) => {
        if (precise && c.accuracy > VAGUE_M) { console.warn("Netra's location is too vague: " + c.accuracy + " m"); return resolve({ denied: true }); }
        const digits = precise ? 6 : 2;
        resolve({ lat: c.latitude.toFixed(digits), lon: c.longitude.toFixed(digits) });
      },
      (e) => { console.warn("Netra couldn't get the location: " + e.message); resolve({ denied: true }); },
      precise ? { enableHighAccuracy: true, timeout: 12000, maximumAge: 10000 } : { timeout: 8000, maximumAge: 600000 });
  });
}
function sayError(msg, lang = "en-IN") {
  setPhase("error");
  ear.error();
  logLine("e", msg);
  caption(msg);
  return speak(msg, lang).then(() => { if (state.phase === "error") setPhase(restPhase()); });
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
  state.items = items;
  els.memory.replaceChildren(...(items.length ? items.map(memoryRow) : [emptyMemory()]));
}
function emptyMemory() {
  const li = document.createElement("li");
  li.className = "dim small";
  li.textContent = "Nothing saved yet. Try “note that the shop rent is due on the 5th”, “save Amma’s number”, or “remind me at 5 to call the bank”.";
  return li;
}
const eventTime = (i) => new Date(i.starts_at).toLocaleString("en-IN", { weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit", timeZone: "Asia/Kolkata" });
function itemDetail(i) {
  if (i.kind === "contact") return i.phone + (i.emergency ? " · emergency contact" : "");
  if (i.kind === "event") return eventTime(i) + (i.description ? " · " + i.description : "");
  return i.description;
}
function memoryRow(i) {
  const li = document.createElement("li"); li.dataset.id = i.id;
  const img = document.createElement("img"); img.alt = "";
  if (i.thumb) img.src = "data:image/jpeg;base64," + i.thumb;
  const t = document.createElement("div"); t.className = "t";
  const b = document.createElement("b"); b.textContent = i.label;
  const s = document.createElement("span"); s.textContent = itemDetail(i);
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
const CALL_TAP_MS = 20000, OFFER_MS = 60000, VAGUE_M = 200;
const isLive = (x) => !!x && performance.now() < x.until;
function waitForTap(label, url, extra = {}) { state.pendingTap = { label, url, until: performance.now() + CALL_TAP_MS, ...extra }; }
/** The app's own link, not https://wa.me: without WhatsApp installed that would replace this page and end the guidance. */
const whatsappUrl = (phone, text) => `whatsapp://send?phone=${phone.replace(/\D/g, "")}&text=${encodeURIComponent(text)}`;
function onTalkPress() {
  if (state.demo) return showDemo(false);
  keepAwake();   // iPhone refuses it outside a tap (seen 2026-12-12): every tap tries again until it holds
  if (state.pendingTap) {
    const tap = state.pendingTap;
    state.pendingTap = null;
    if (isLive(tap)) {
      silence();
      logLine("a", tap.label, "opening the app");
      tap.then?.();
      location.href = tap.url; // the phone asks once more before it dials; WhatsApp waits for them to press send
      return;
    }
  }
  if (state.cameraLost && state.mode === "paused") { silence(); setMode(state.lastActive, { hello: "walkAgain" }); return; } // "tap to try again"
  if (state.phase === "speaking") { stopSpeaking(); return; } // barge-in
  if (state.mode === "off" || state.busy || state.phase === "thinking") return;
  if (state.micError) { sayError(state.micError); return; }
  if (selfSound.talking > 0) silence(); // a tap during guidance means "listen to me"
  if (!state.serverSpeech) {
    state.tapped = true;
    setPhase("listening"); ear.listen();
    browserListen();
    return;
  }
  if (window.NetraVoice?.connected()) { state.tapped = true; ear.listen(); window.NetraVoice.tap(); return; } // the server's VAD ends the turn
  if (vad.active) { state.tapped = true; endUtterance(); return; } // second tap = "I'm done"
  beginUtterance(true);
}

// ---------------------------------------------------------------- modes
// (Tap-to-talk and hands-free were removed on 2026-12-11; they're in git at 12d6d26.) Listening is always on, in every mode:
// Two modes since 2026-12-13 afternoon (the user's design). The detector and the obstacle depth run in both:
// walk:   where it starts after the tap. Walking help: warnings with steering ("Chair ahead, 2 metres. Move a bit
//         right."), the regular look ahead, route directions. Questions are answered too.
// guide:  recognising things and the assistant (reading, remembering, finding places, lookups). No steering, look ahead
//         or directions; only the safety "Stop" for something about to hit them (GUIDE_SAYS_STOP).
// paused: after "stop" or the Pause button. Quiet, but still listening: "start" or Resume brings back the last mode;
//         "guide me" / "walk me through the road" resume in that mode; "Netra, …" or a tap asks.
// Switching: the Walk / Guide buttons, voice commands (mode_walk / mode_guide), or the server's model moving them along
// with an answer (switch_mode: "take me to the nearest Apollo pharmacy" -> guide); a route "yes" -> walk.
const GUIDE_SAYS_STOP = false;  // the user, 2026-12-13: guide mode says nothing about obstacles ("Stop, table ahead"),
                                // only answers what they ask or show; detection and boxes still run. true: the danger "Stop".
const running = (m = state.mode) => m === "walk" || m === "guide";   // the detector and depth run
const restPhase = () => (state.mode === "off" ? "idle" : "armed");
const listensAlways = () => state.mode !== "off";
const needsWake = () => state.mode === "paused" && !state.tapped;
const langKey = () => {
  const l = (state.lastLang || els.lang.value || "en-IN").slice(0, 2);
  return l === "kn" || l === "hi" ? l : "en";
};
const LOCAL = { kn: "kn-IN", hi: "hi-IN", en: "en-IN" };
const PHRASE = {
  guideMode: { en: "Guide mode. Ask me anything.", hi: "गाइड मोड। कुछ भी पूछिए।", kn: "ಗೈಡ್ ಮೋಡ್. ಏನು ಬೇಕಾದರೂ ಕೇಳಿ." },
  stillStop: { en: "I'll still say stop if something is in your way.", hi: "रास्ते में कुछ आया तो रुकने को ज़रूर कहूँगी।", kn: "ದಾರಿಯಲ್ಲಿ ಏನಾದರೂ ಅಡ್ಡ ಬಂದರೆ ನಿಲ್ಲಿ ಅಂತ ಹೇಳ್ತೀನಿ." },
  guideAgain: { en: "Back on. Guide mode.", hi: "फिर से चालू। गाइड मोड।", kn: "ಮತ್ತೆ ಆನ್. ಗೈಡ್ ಮೋಡ್." },
  shopOn: { en: "Shopping mode. I'll tell you what's on the shelves around you. Ask me to find something, or to read a label or a price.", hi: "शॉपिंग मोड। आसपास की शेल्फ़ पर क्या है, बताती रहूँगी। कुछ ढूँढने या लेबल और दाम पढ़ने के लिए कहिए।", kn: "ಶಾಪಿಂಗ್ ಮೋಡ್. ಸುತ್ತಲಿನ ಶೆಲ್ಫ್‌ಗಳಲ್ಲಿ ಏನಿದೆ ಅಂತ ಹೇಳ್ತೀನಿ. ಏನಾದರೂ ಹುಡುಕಲು, ಲೇಬಲ್ ಅಥವಾ ಬೆಲೆ ಓದಲು ಹೇಳಿ." },
  walkOn: { en: "Walk mode. I'll tell you which way to go.", hi: "वॉक मोड। बताती रहूँगी किस तरफ़ चलना है।", kn: "ವಾಕ್ ಮೋಡ್. ಯಾವ ಕಡೆ ಹೋಗಬೇಕು ಅಂತ ಹೇಳ್ತೀನಿ." },
  walkAgain: { en: "Back on. I'm watching the path.", hi: "फिर से चालू। रास्ते पर नज़र रख रही हूँ।", kn: "ಮತ್ತೆ ಆನ್. ದಾರಿ ಮೇಲೆ ಗಮನ ಇಟ್ಟಿದ್ದೀನಿ." },
  walkBack: { en: "Okay, I'm watching the path.", hi: "ठीक है, रास्ते पर नज़र रख रही हूँ।", kn: "ಸರಿ, ದಾರಿ ಮೇಲೆ ಗಮನ ಇಟ್ಟಿದ್ದೀನಿ." },
  guideOff: { en: "Paused. Say start to continue.", hi: "रुकी हूँ। फिर शुरू करने के लिए कहिए, शुरू करो।", kn: "ನಿಲ್ಲಿಸಿದ್ದೀನಿ. ಮತ್ತೆ ಶುರು ಮಾಡಲು ಶುರು ಮಾಡು ಅನ್ನಿ." },
  noCamera: { en: "Stop walking. I can't see, the camera isn't working. Tap the screen to try again.", hi: "रुकिए। मुझे कुछ नहीं दिख रहा, कैमरा काम नहीं कर रहा। फिर कोशिश करने के लिए स्क्रीन छूइए।", kn: "ನಿಲ್ಲಿ. ನನಗೆ ಏನೂ ಕಾಣುತ್ತಿಲ್ಲ, ಕ್ಯಾಮೆರಾ ಕೆಲಸ ಮಾಡ್ತಿಲ್ಲ. ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಲು ಸ್ಕ್ರೀನ್ ಮುಟ್ಟಿ." },
  webcam: { en: "This camera faces you, so I can only see what's behind you. For walking, use the phone's back camera.", hi: "यह कैमरा आपकी तरफ़ है, इसलिए मुझे सिर्फ़ आपके पीछे का दिखता है। चलने के लिए फ़ोन का पीछे वाला कैमरा इस्तेमाल कीजिए।", kn: "ಈ ಕ್ಯಾಮೆರಾ ನಿಮ್ಮ ಕಡೆ ಇದೆ, ಹಾಗಾಗಿ ನಿಮ್ಮ ಹಿಂದೆ ಇರುವುದು ಮಾತ್ರ ಕಾಣುತ್ತೆ. ನಡೆಯಲು ಫೋನಿನ ಹಿಂದಿನ ಕ್ಯಾಮೆರಾ ಬಳಸಿ." },
  depthOn: { en: "Obstacle warning is on.", hi: "रुकावट की चेतावनी चालू है।", kn: "ಅಡ್ಡಿ ಎಚ್ಚರಿಕೆ ಆನ್ ಆಗಿದೆ." },
  depthOff: { en: "Obstacle warning doesn't work on this phone. I can't warn you about poles or walls. Use your cane.", hi: "इस फ़ोन पर रुकावट की चेतावनी काम नहीं कर रही। खंभे या दीवार के बारे में मैं नहीं बता पाऊँगी। छड़ी इस्तेमाल कीजिए।", kn: "ಈ ಫೋನ್‌ನಲ್ಲಿ ಅಡ್ಡಿ ಎಚ್ಚರಿಕೆ ಕೆಲಸ ಮಾಡ್ತಿಲ್ಲ. ಕಂಬ ಅಥವಾ ಗೋಡೆ ಬಗ್ಗೆ ಹೇಳೋಕೆ ಆಗಲ್ಲ. ಕೋಲು ಬಳಸಿ." },
  tripGo: { en: "Okay. Finding where you are. Directions can be ten metres off, so trust your cane.", hi: "ठीक है। देख रही हूँ आप कहाँ हैं। रास्ता दस मीटर इधर-उधर हो सकता है, छड़ी पर भरोसा रखिए।", kn: "ಸರಿ. ನೀವು ಎಲ್ಲಿದ್ದೀರಿ ನೋಡ್ತಿದ್ದೀನಿ. ದಾರಿ ಹತ್ತು ಮೀಟರ್ ಆಚೀಚೆ ಇರಬಹುದು, ಕೋಲನ್ನು ನಂಬಿ." },
  tripAgain: { en: "Okay. Say the name again, slowly, with the area or a landmark.", hi: "ठीक है। नाम फिर से धीरे से कहिए, इलाके या पास की जगह के साथ।", kn: "ಸರಿ. ಹೆಸರು ನಿಧಾನವಾಗಿ ಮತ್ತೆ ಹೇಳಿ, ಏರಿಯಾ ಅಥವಾ ಹತ್ತಿರದ ಜಾಗದ ಜೊತೆ." },
  tripNo: { en: "Okay, cancelled.", hi: "ठीक है, रद्द किया।", kn: "ಸರಿ, ರದ್ದು ಮಾಡಿದೆ." },
  tripStop: { en: "Directions stopped. I'm still watching the path.", hi: "रास्ता बताना बंद किया। रास्ते पर नज़र अब भी है।", kn: "ದಾರಿ ಹೇಳೋದು ನಿಲ್ಲಿಸಿದೆ. ದಾರಿ ಮೇಲೆ ಗಮನ ಇನ್ನೂ ಇದೆ." },
  tripLate: { en: "That offer has ended. Tell me again where you want to go.", hi: "फिर से बताइए, कहाँ जाना है।", kn: "ಎಲ್ಲಿಗೆ ಹೋಗಬೇಕು ಅಂತ ಮತ್ತೆ ಹೇಳಿ." },
  reroute: { en: "You're off the route. Finding a new one.", hi: "आप रास्ते से हट गए हैं। नया रास्ता देख रही हूँ।", kn: "ನೀವು ದಾರಿಯಿಂದ ಬೇರೆ ಕಡೆ ಇದ್ದೀರಿ. ಹೊಸ ದಾರಿ ಹುಡುಕ್ತಿದ್ದೀನಿ." },
  rerouteFail: { en: "I couldn't get a new route. I'll try again in half a minute.", hi: "नया रास्ता नहीं मिला। आधे मिनट में फिर कोशिश करूँगी।", kn: "ಹೊಸ ದಾರಿ ಸಿಗಲಿಲ್ಲ. ಅರ್ಧ ನಿಮಿಷದಲ್ಲಿ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸ್ತೀನಿ." },
  noGps: { en: "I lost your location, so I can't give directions. Allow location for this page.", hi: "आपकी लोकेशन नहीं मिल रही, इसलिए रास्ता नहीं बता सकती। इस पेज को लोकेशन की अनुमति दीजिए।", kn: "ನಿಮ್ಮ ಲೊಕೇಶನ್ ಸಿಗ್ತಿಲ್ಲ, ಹಾಗಾಗಿ ದಾರಿ ಹೇಳೋಕೆ ಆಗಲ್ಲ. ಈ ಪುಟಕ್ಕೆ ಲೊಕೇಶನ್ ಅನುಮತಿ ಕೊಡಿ." },
  offline: { en: "No internet. I can still warn you about things ahead, but I can't answer questions.", hi: "इंटरनेट नहीं है। सामने की चीज़ों के बारे में बताती रहूँगी, पर सवालों के जवाब नहीं दे पाऊँगी।", kn: "ಇಂಟರ್ನೆಟ್ ಇಲ್ಲ. ಮುಂದೆ ಇರೋದರ ಬಗ್ಗೆ ಹೇಳ್ತೀನಿ, ಆದರೆ ಪ್ರಶ್ನೆಗೆ ಉತ್ತರ ಕೊಡೋಕೆ ಆಗಲ್ಲ." },
  online: { en: "The internet is back.", hi: "इंटरनेट वापस आ गया।", kn: "ಇಂಟರ್ನೆಟ್ ವಾಪಸ್ ಬಂತು." },
  loading: { en: "Starting, one moment.", hi: "शुरू कर रही हूँ, एक पल।", kn: "ಶುರು ಮಾಡ್ತಿದ್ದೀನಿ, ಒಂದು ಕ್ಷಣ." },
};
const phrase = (k) => (k === "guideMode" && GUIDE_SAYS_STOP ? PHRASE.guideMode[langKey()] + " " + PHRASE.stillStop[langKey()] : PHRASE[k][langKey()]);
// Turning back on after a pause: the short "Back on." once the full welcome has been said.
const resumeHello = () => (state.welcomed ? "walkAgain" : "walkOn");
/** What it says once the models run: the mode's welcome, or only "Back on." when it comes back after a pause. */
const helloLine = (key) => state.mode === "guide" ? phrase(key === "walkAgain" ? "guideAgain" : "guideMode")
  : phrase(key === "walkAgain" ? "walkAgain" : state.activity === "shop" ? "shopOn" : "walkOn");

/** Switch modes (see the top of this section). announce: say the new mode, or that it already is (a voice command or
 * a button). hello: what it says once its models start from paused ("walkOn", or "walkAgain" when it only comes back). */
function setMode(mode, { announce = false, hello = "walkOn" } = {}) {
  const was = state.mode;
  if (mode === was) {
    if (announce) sayMode(mode === "guide" ? "guideMode" : mode === "walk" ? "walkBack" : "guideOff");   // never silence
    return;
  }
  state.mode = mode;
  if (running(mode)) state.lastActive = mode;
  showMode();
  if (running(was) && running(mode)) {
    // Walk <-> guide: the detector and depth keep running; only what is said changes. No phase reset: an answer that
    // moved them here (switch_mode) may be playing right now.
    if (mode === "walk") window.NetraGuide?.lookSoon();   // the next walking tip soon, not in 15 seconds
    else soon.splice(0).forEach((item) => { if (!item.trip) soon.push(item); });   // no directions in guide mode
    if (announce) { state.welcomed = true; sayMode(mode === "walk" ? "walkOn" : "guideMode"); }
    voiceState();
    return;
  }
  vad.active = false;
  setPhase("armed");
  if (running(was)) stopGuide();
  if (!state.serverSpeech) browserListen();
  if (running(mode)) startGuide(hello);
  else if (mode === "paused" && announce) sayMode("guideOff");
  voiceState();
}
/** The server's model moved them along with an answer ("take me to the nearest Apollo pharmacy" -> guide, ...): no
 * extra line, the answer itself is said. A paused Netra stays paused. */
function switchModeQuietly(mode) {
  if (!running(mode) || !running() || mode === state.mode) return;
  logLine("a", mode === "walk" ? "Walk mode" : "Guide mode", "mode (from the answer)");
  setMode(mode);
}
function sayMode(key) {
  const text = phrase(key);
  logLine("a", text, "mode");
  caption(text);
  return speak(text, LOCAL[langKey()]);
}
/** The Walk / Guide buttons light up the current mode; Pause / Resume and the badge say whether Netra is on. */
function showMode() {
  const m = state.mode, on = running(m);
  els.modeGuide.textContent = on ? "Pause" : m === "paused" ? "Resume" : "Starting…";
  els.modeGuide.setAttribute("aria-label", on ? "Pause Netra: stop warnings and talking until you resume"
    : m === "paused" ? `Resume Netra in ${state.lastActive} mode` : "Netra is starting");
  els.modeGuide.dataset.mode = m;
  for (const [btn, which] of [[els.modeWalkBtn, "walk"], [els.modeGuideBtn, "guide"]]) {
    btn.classList.toggle("on", m === which);
    btn.setAttribute("aria-pressed", String(m === which));
    btn.disabled = m === "off";
  }
  els.guideBadge.hidden = !on;
  els.guideBadge.dataset.mode = m;
  els.guideBadgeName.textContent = m === "guide" ? "Guide mode" : state.activity === "shop" ? "Shopping" : "Walk mode";
}
/** Keep the voice socket (voice.js) in step with the mode: open while Netra listens, closed when off. */
function voiceState() {
  if (!window.NetraVoice) return;
  if (!state.voice || !state.serverSpeech || state.mode === "off") return window.NetraVoice.disconnect();
  window.NetraVoice.connect();
  window.NetraVoice.send({ type: "state", mode: state.mode, activity: state.activity, camera_facing: state.uploadedImage ? "photo" : state.cameraFacing,
    route_offered: isLive(state.offer) || isLive(state.pendingTap), navigating: !!state.trip });
}

// ---------------------------------------------------------------- walk mode (NetraGuide: guide.js runs the walking models)
// The user is really talking to Netra: real speech has started, and it hasn't run on for so long that it must be
// street noise (a question is a few seconds; a recording that keeps "speaking" past 6 s is traffic or chatter).
const userSpeaking = () => vad.active && vad.speechAt > 0 && performance.now() - vad.speechAt < 6000;
async function startGuide(helloKey = "walkOn") {
  const run = ++state.guideRun;
  const current = () => running() && state.guideRun === run;
  const fail = (msg, lang) => { setMode("paused"); return sayError(msg, lang); };
  // A photo instead of the camera: the walking models can't use it. Paused, a tap or "Netra, …" still asks about the photo.
  if (state.uploadedImage) return fail("Warnings need the live camera, so Netra is paused. Choose Back to live camera, then Resume.");
  if (!window.NetraGuide) return fail("The guide couldn't load: the object detector didn't download. Check the internet and reload.");
  if (!cameraLive() || state.cameraLost) {
    await startMedia();
    if (!current()) return;
    state.cameraLost = !cameraLive();
    if (state.cameraLost) return fail(phrase("noCamera"), LOCAL[langKey()]);
  }
  els.guideInfo.textContent = "loading detector…";
  els.boxes.classList.toggle("mirror", state.cameraFacing === "user");
  // A laptop webcam faces the user: it sees them and the room behind them, not the way ahead.
  const loadingSaid = state.walkLoaded ? null : speak(phrase(state.cameraFacing === "user" ? "webcam" : "loading"), LOCAL[langKey()]);
  state.walkLoaded = true;   // the first start downloads the models: say so once
  state.intro = true;   // no warnings or tips until the welcome has been said in full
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
      ping,
      pitch: () => state.pitch,
      shopping: () => state.activity === "shop",
      // guide mode: no steering, look ahead or "the way is clear"; only the danger "Stop" if GUIDE_SAYS_STOP
      walking: () => state.mode === "walk",
      dangerOnly: () => state.mode === "guide" && GUIDE_SAYS_STOP,
      holding: () => state.intro,
      serverDetector: () => state.serverDetector,   // send pictures to the Mac's bigger detector
      report: reportMedia,   // to the server log: why a side was chosen, why the ground wasn't found
      onDepth: (what, info) => {
        reportMedia("obstacle warning " + what, { info: String(info).slice(0, 200) });
        if (what === state.depthSaid) return;   // say it once, not after every pause
        if (what === "ready" && state.mode === "guide" && !GUIDE_SAYS_STOP) return;   // guide mode: no obstacle talk
        state.depthSaid = what;
        const text = phrase(what === "ready" ? "depthOn" : "depthOff");
        logLine(what === "ready" ? "a" : "e", text, "guide");
        saySoon(text);
      },
      cameraExcused: () => state.browserVoice, // that voice can blank the camera on iPhone while it talks
      onLost: (why) => { state.cameraLost = true; reportMedia("guide lost the picture", why); silence(); fail(phrase("noCamera"), LOCAL[langKey()]); },
    });
  } catch (e) {
    console.error("Netra guide failed to start", e);
    state.intro = false;
    if (current()) fail("Netra couldn't start the object detector, so it's paused. Check the internet, then say start.");
    return;
  }
  if (!current()) { state.intro = false; return; } // paused, or restarted, while loading
  // the mode's welcome (what they're doing in walk mode), or only "Back on." when it came back after a pause
  const hello = helloLine(helloKey);
  state.welcomed = true;
  logLine("a", hello, "mode");
  preloadWarnings(langKey());
  await loadingSaid;   // "Starting the guide" ends first instead of being cut off
  if (current()) { caption(hello); await speak(hello, LOCAL[langKey()]); }
  if (state.guideRun === run) state.intro = false;   // detection may speak now
  clearInterval(state.guideStatusTimer);
  state.guideStatusTimer = setInterval(() => {
    const st = window.NetraGuide.status();
    els.guideInfo.textContent = st.running ? `${st.fps} fps · ${st.tracks ? st.tracks + " in view" : "nothing detected"}${st.obstacle ? ` · obstacle ${st.obstacle.toFixed(1)}m` : ""}${state.trip ? " · " + state.trip.nav.brief() : ""}` : "stopped";
  }, 500);
}

/** Netra pauses: the walking models stop (setMode says the new mode). */
function stopGuide() {
  state.intro = false;
  window.NetraGuide?.stop();
  clearInterval(state.guideStatusTimer);
  caption(""); // don't leave an old walking instruction on screen
}

// Messages that can wait for a gap but shouldn't be lost (directions, "obstacle warning is on"). Old ones are dropped.
const SOON_MS = 8000;
const soon = [];
function saySoon(text, keepMs = SOON_MS, trip = false) { soon.push({ text, trip, until: performance.now() + keepMs }); flushSoon(); }
function flushSoon() {
  while (soon.length && performance.now() > soon[0].until) soon.shift();
  // guide mode: no directions (they wait, and are dropped when old), but "obstacle warning is on" is still said
  if (!soon.length || !(state.mode === "walk" || (state.mode === "guide" && !soon[0].trip)) || selfSound.talking > 0 || state.busy || userSpeaking()) return;
  const item = soon.shift();
  caption(item.text);
  // Cut off by a danger warning: "turn left" still matters after "Stop. Car ahead".
  speak(item.text, LOCAL[langKey()]).then((whole) => { if (!whole && performance.now() < item.until) soon.unshift(item); });
}
setInterval(flushSoon, 400);

function guideSpeak(text, urgent) {
  if (!running()) return;   // guide mode only gets the danger "Stop" from guide.js (see dangerOnly)
  if (!urgent && (userSpeaking() || state.busy)) return; // don't talk over the user's question
  if (urgent && selfSound.talking > 0) silence();
  else if (selfSound.talking > 0) return; // never talk over a sentence that's still playing
  caption(text);
  speak(text, LOCAL[langKey()]);
}

// "What's on my left?" in walk mode: answer at once from the live detector; if it sees nothing there, say so
// and let the vision model look at the picture (shops, walls, signs the detector doesn't know).
async function answerSceneQuestion(body) {
  const lang = langKey();
  const { text, found } = window.NetraGuide?.describe(body.direction, lang) || { text: "", found: false };
  if (text) {
    logLine("a", text, "from the live detector · " + body.direction);
    guideSpeak(text, true);
  }
  if (!found || body.direction === "clear") {
    const detail = { left: "Describe briefly what is on my left side.", right: "Describe briefly what is on my right side.",
                     ahead: "Describe briefly what is in front of me.", clear: "Is the path ahead clear for walking?" }[body.direction];
    await ask({ text: body.transcript + " (" + detail + ")", language: body.heard_language || LOCAL[lang], skipCommands: true });
  }
}

// ---------------------------------------------------------------- reminders
// Spoken 10 minutes before an event and when it starts. Only while this page is open: a web page can't wake a phone.
const REMIND_EARLY_MS = 10 * 60000, REMIND_LATE_MS = 5 * 60000;
const REMIND = {
  soon: { en: (t, m) => `Reminder: ${t}, in ${m} minute${m === 1 ? "" : "s"}.`, hi: (t, m) => `याद दिला रही हूँ: ${t}, ${m} मिनट में।`, kn: (t, m) => `ನೆನಪಿಸ್ತಿದ್ದೀನಿ: ${t}, ಇನ್ನು ${m} ನಿಮಿಷದಲ್ಲಿ.` },
  now: { en: (t) => `Reminder: ${t}, now.`, hi: (t) => `याद दिला रही हूँ: ${t}, अभी।`, kn: (t) => `ನೆನಪಿಸ್ತಿದ್ದೀನಿ: ${t}, ಈಗ.` },
};
const reminded = new Set(JSON.parse(localStorage.netraReminded || "[]"));
function checkReminders() {
  // wait for a gap: never talk over the user, an answer or a walking warning (it tries again 5 s later)
  if (state.mode === "off" || selfSound.talking > 0 || state.busy || userSpeaking()) return;
  for (const i of state.items) {
    if (i.kind !== "event") continue;
    const left = Date.parse(i.starts_at) - Date.now();
    const stage = left > 0 && left <= REMIND_EARLY_MS ? "soon" : left <= 0 && left > -REMIND_LATE_MS ? "now" : "";
    const key = `${i.id}:${i.starts_at}:${stage}`;
    if (!stage || reminded.has(key)) continue;
    reminded.add(key);
    localStorage.netraReminded = JSON.stringify([...reminded].slice(-200));
    const text = REMIND[stage][langKey()](i.label, Math.max(1, Math.round(left / 60000)));
    logLine("a", text, "reminder");
    caption(text); buzz([80, 60, 80]);
    speak(text, LOCAL[langKey()]);
    return;
  }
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
  form.append("activity", state.activity);
  if (state.trip) form.append("route", state.trip.nav.brief());
  const res = await fetch("/api/guide", { method: "POST", body: form });
  const body = await res.json();
  if (!res.ok) throw new Error(body?.error?.message || "walking instruction failed (HTTP " + res.status + ")");
  return body.reply || "";
}

// ---------------------------------------------------------------- modes (what they're doing)
/** "walk" or "shop": what the regular look ahead talks about (obstacle and people warnings stay on in both).
 * enterWalk: "let's do some shopping" / "done shopping" while paused also turns Netra on, whose welcome then says which
 * one it is. announce while on: "Shopping mode. …" or "Okay, I'm watching the path.", even if nothing changed. */
function setActivity(activity, { announce = false, enterWalk = false } = {}) {
  const changed = state.activity !== activity;
  const fromGuide = enterWalk && state.mode === "guide";
  state.activity = localStorage.netraActivity = activity;
  if (enterWalk && !running()) return setMode("walk", { hello: activity === "walk" ? resumeHello() : "walkOn" });
  if (fromGuide) setMode("walk");   // shopping, or walking again, happens in walk mode: its line follows below
  showMode();
  voiceState();
  window.NetraGuide?.lookSoon();   // describe the new place now, not in 15 seconds
  if (!announce) return;
  const text = phrase(activity === "shop" ? "shopOn" : fromGuide ? "walkOn" : "walkBack");
  logLine("a", text, changed || fromGuide ? "mode" : "mode (already on)");
  return say(text, LOCAL[langKey()]);
}

// ---------------------------------------------------------------- directions
function tripCommand(command) {
  const lang = LOCAL[langKey()];
  if (command === "trip_status") { const text = state.trip.nav.left(langKey()); logLine("a", text, "directions"); return say(text, lang); }
  if (command === "trip_stop") { endTrip(); logLine("a", phrase("tripStop"), "directions"); return say(phrase("tripStop"), lang); }
  if (command === "trip_no") { const again = state.offer?.guess; state.offer = state.pendingTap = null; return say(phrase(again ? "tripAgain" : "tripNo"), lang); }
  if (isLive(state.offer)) return startTrip();
  if (isLive(state.pendingTap)) return say(state.pendingTap.ask || phrase("tripLate"), lang);
  return say(phrase("tripLate"), lang);
}
function startTrip() {
  const { name, to, route } = state.offer;
  state.offer = null;
  endTrip();
  if (!window.NetraNav) return sayError("The directions part of Netra didn't load. Check the internet and reload the page.");
  const trip = state.trip = { name, to, nav: new window.NetraNav.Trip(route, name), watch: 0, retryAt: 0 };
  trip.watch = navigator.geolocation.watchPosition((p) => onFix(trip, p), (e) => {
    console.warn("Netra lost the location: " + e.message);
    if (state.trip !== trip || e.code !== e.PERMISSION_DENIED) return;   // a timeout or a tunnel: keep waiting
    endTrip();
    sayError(phrase("noGps"), LOCAL[langKey()]);
  }, { enableHighAccuracy: true, maximumAge: 1000 });
  logLine("a", "Directions to " + name, "started");
  setActivity("walk");
  setMode("walk");   // walking by map without obstacle warnings would be worse than no map
  saySoon(phrase("tripGo"), 15000);
}
function endTrip() {
  if (!state.trip) return;
  navigator.geolocation.clearWatch(state.trip.watch);
  state.trip = null;
  for (let i = soon.length - 1; i >= 0; i--) if (soon[i].trip) soon.splice(i, 1);
}
async function onFix(trip, { coords: c }) {
  if (state.trip !== trip || trip.rerouting || state.mode !== "walk") return;   // paused: no directions either
  const { say: text, event } = trip.nav.update({ lat: c.latitude, lon: c.longitude, acc: c.accuracy, heading: state.heading, t: performance.now() }, langKey());
  if (text) {
    // Only the newest direction counts; an older one still waiting is out of date.
    for (let i = soon.length - 1; i >= 0; i--) if (soon[i].trip) soon.splice(i, 1);
    logLine("a", text, "directions");
  }
  if (event === "arrived") { endTrip(); buzz([80, 60, 80, 60, 200]); saySoon(text, 20000); return; }
  if (text) saySoon(text, 10000, true);
  if (event !== "reroute" || performance.now() < trip.retryAt) return;
  trip.rerouting = true;
  saySoon(phrase("reroute"), 8000, true);
  try {
    const form = new FormData();
    for (const [k, v] of Object.entries({ lat: c.latitude, lon: c.longitude, to_lat: trip.to[0], to_lon: trip.to[1] })) form.append(k, v);
    const res = await fetch("/api/route", { method: "POST", body: form, signal: AbortSignal.timeout(15000) });
    const body = await res.json();
    if (!res.ok) throw new Error(body?.error?.message || "HTTP " + res.status);
    trip.nav = new window.NetraNav.Trip(body, trip.name);
  } catch (e) {
    console.warn("Netra couldn't get a new route", e);
    trip.retryAt = performance.now() + 30000;
    if (state.trip === trip) saySoon(phrase("rerouteFail"), 8000, true);
  } finally { trip.rerouting = false; }
}

// ---------------------------------------------------------------- emergency
// "Help" / "emergency": one tap calls their emergency contact (112 if they haven't chosen one), and when they come back
// from the call, one more tap opens a WhatsApp message with their location. Nothing is ever dialled without a tap.
const EMERGENCY_TAP_MS = 60000;
const EMERGENCY = {
  call: { en: (n) => `Emergency. Tap the screen to call ${n}.`, hi: (n) => `इमरजेंसी। ${n} को कॉल करने के लिए स्क्रीन छूइए।`, kn: (n) => `ತುರ್ತು. ${n} ಗೆ ಕಾಲ್ ಮಾಡಲು ಸ್ಕ್ರೀನ್ ಮುಟ್ಟಿ.` },
  share: { en: (n) => `Tap the screen to send ${n} your location on WhatsApp.`, hi: (n) => `${n} को व्हाट्सऐप पर अपनी लोकेशन भेजने के लिए स्क्रीन छूइए।`, kn: (n) => `${n} ಗೆ ವಾಟ್ಸಾಪ್‌ನಲ್ಲಿ ನಿಮ್ಮ ಲೊಕೇಶನ್ ಕಳಿಸಲು ಸ್ಕ್ರೀನ್ ಮುಟ್ಟಿ.` },
};
function emergency() {
  const who = state.items.find((i) => i.kind === "contact" && i.emergency);
  const where = who && whereAmI(true);   // start now, so the location is ready after the call
  const text = EMERGENCY.call[langKey()](who ? who.label : "112");
  waitForTap("Emergency call to " + (who ? who.label : "112"), "tel:" + (who ? who.phone : "112"), {
    until: performance.now() + EMERGENCY_TAP_MS, keep: true, ask: text,
    then: who && (() => document.addEventListener("visibilitychange", function back() {
      if (document.hidden) return;
      document.removeEventListener("visibilitychange", back);
      shareLocation(who, where);
    })),
  });
  buzz([200, 80, 200]);
  logLine("e", text, "emergency");
  return say(text, LOCAL[langKey()]);
}
async function shareLocation(who, where) {
  const spot = await where;
  const message = "I need help." + (spot.denied ? " I couldn't get my location, please call me." : ` I am here: https://maps.google.com/?q=${spot.lat},${spot.lon}`);
  const text = EMERGENCY.share[langKey()](who.label);
  waitForTap("WhatsApp to " + who.label, whatsappUrl(who.phone, message), { until: performance.now() + EMERGENCY_TAP_MS, keep: true, ask: text });
  logLine("e", text, "emergency");
  say(text, LOCAL[langKey()]);
}

// ---------------------------------------------------------------- keeping the phone awake, internet alerts
/** Without this the iPhone locks itself after a while, and a locked phone has no camera and no guidance. */
let wakeLock = null;
async function keepAwake() {
  if (wakeLock && !wakeLock.released) return;
  if (!navigator.wakeLock) { reportMedia("no wake lock on this browser"); return; }
  try { wakeLock = await navigator.wakeLock.request("screen"); }
  catch (e) { console.warn("Netra couldn't keep the screen on yet; the next tap tries again", e); reportMedia("wake lock refused", { why: e.name }); }
}
/** Tell the server roughly where we are, so it knows the local place names before they're asked for. */
async function tellArea() {
  const spot = await whereAmI();
  if (spot.denied) return;   // directions will ask again, and say what's missing
  const form = new FormData();
  form.append("session_id", SESSION); form.append("lat", spot.lat); form.append("lon", spot.lon);
  try { const r = await fetch("/api/near", { method: "POST", body: form }); if (!r.ok) throw new Error("HTTP " + r.status); }
  catch (e) { console.warn("Netra couldn't load the local place names; names may be misheard", e); }
}
function watchConnection() {
  document.addEventListener("visibilitychange", () => { if (!document.hidden) keepAwake(); });   // the lock ends when the page is hidden
  for (const ev of ["offline", "online"]) addEventListener(ev, () => {
    logLine(ev === "offline" ? "e" : "a", phrase(ev), "connection");
    saySoon(phrase(ev), 15000);
  });
}

// ---------------------------------------------------------------- tilt and compass
/** state.pitch = degrees the back camera points down (portrait); state.heading = compass direction it faces, or null. */
function startTiltSensor() {
  const listen = () => addEventListener("deviceorientation", (e) => {
    const portrait = innerHeight >= innerWidth;
    state.pitch = portrait && e.beta != null ? 90 - e.beta : 0;
    // iPhone's compass is for the top edge of the phone; held upright, that is also where the camera faces.
    state.heading = typeof e.webkitCompassHeading === "number" && e.webkitCompassAccuracy >= 0 ? e.webkitCompassHeading : null;
  });
  if (typeof DeviceOrientationEvent === "undefined") return;
  if (!DeviceOrientationEvent.requestPermission) return listen();
  DeviceOrientationEvent.requestPermission().then((ok) => { if (ok === "granted") listen(); else console.warn("Netra has no tilt sensor access: " + ok); })
    .catch((e) => console.warn("Netra couldn't ask for the tilt sensor", e));
}

async function boot() {
  els.start.hidden = true;
  els.app.hidden = false;
  startTiltSensor(); // iPhone only allows asking for it inside the tap
  if (navigator.audioSession) navigator.audioSession.type = "play-and-record"; // Safari: we listen and talk together
  earCtx = new AudioContext(); // unlock audio inside the gesture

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
    await startMedia();
    setPhase("idle");
    showDemo(true);
    return;
  }
  state.locked = !!health.locked;
  if (state.locked && !localStorage.netraCode) askForCode();
  state.serverSpeech = health.stt !== "browser"; // server does speech-to-text (Sarvam or Deepgram)
  state.serverVoice = health.tts !== "browser";
  state.serverDetector = health.detector !== undefined && health.detector !== "off";   // the Mac's detector (guide mode)
  state.voice = !!health.voice;   // the streaming conversation (/ws/voice, see voice.js); otherwise one request per question
  els.pillVision.textContent = health.vision ? "vision: " + health.model : "vision: NO KEY";
  els.pillVision.className = "pill " + (health.vision ? "ok" : "bad");
  els.pillSpeech.textContent = "hear: " + (state.serverSpeech ? health.stt : "browser (" + els.lang.value + ")") +
    " · voice: " + (health.tts === "browser" ? "browser" : health.tts);
  els.pillSpeech.className = "pill " + (state.serverSpeech ? "ok" : "");

  await startMedia();
  if (state.micError) await sayError(state.micError); // guidance still works without a microphone, so carry on
  setActivity(state.activity);   // remembered from last time; only walk mode uses it
  loadMemory();
  setInterval(checkReminders, 5000);
  keepAwake();
  watchConnection();
  tellArea();
  ear.saved();
  setMode("walk"); // the one required tap is done: walk mode (warnings with steering, look ahead, questions)
}

els.start.addEventListener("click", boot, { once: true });
els.start.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") els.start.click(); });
els.stage.addEventListener("click", onTalkPress);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !els.app.hidden && document.activeElement?.tagName !== "INPUT") { e.preventDefault(); onTalkPress(); }
});
els.modeGuide.onclick = () => {   // Pause / Resume (the last mode)
  if (state.demo) return showDemo(false);
  if (state.mode === "off") return;
  setMode(state.mode === "paused" ? state.lastActive : "paused", { announce: true, hello: resumeHello() });
};
for (const [btn, which] of [[els.modeWalkBtn, "walk"], [els.modeGuideBtn, "guide"]]) {
  btn.onclick = () => {   // Walk / Guide: switch to it, or resume in it when paused
    if (state.demo) return showDemo(false);
    if (state.mode === "off") return;
    setMode(which, { announce: true, hello: resumeHello() });
  };
}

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
    if (running()) setMode("paused"); // the detector and warnings need the live camera, in walk and guide mode
    caption("Paused. Using your photo: ask about it.");
  };
  img.onerror = () => sayError("That file couldn't be opened as a picture. Try a JPEG or PNG.");
  img.src = URL.createObjectURL(f);
};
els.clearPhoto.onclick = () => {
  state.uploadedImage = null; els.uploaded.hidden = true; els.video.hidden = false; els.clearPhoto.hidden = true;
  els.photo.value = "";
  caption("Back to the live camera.");   // the mode stays as it is
};
els.resetConvo.onclick = async () => {
  await fetch(`/api/session/${SESSION}/reset`, { method: "POST" });
  els.log.replaceChildren(); els.details.hidden = true; caption("New conversation.");
};
els.lang.onchange = () => { if (!state.serverSpeech) els.pillSpeech.textContent = "speech: browser (" + els.lang.value + ")"; };

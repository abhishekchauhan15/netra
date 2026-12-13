// The streaming conversation: the phone's mic goes to the server's Pipecat pipeline over one WebSocket (/ws/voice), and
// the answer's voice comes back the same way as raw PCM, so nothing waits for a whole recording or a whole MP3.
// Walk mode (detector, obstacle warnings) is untouched; this only replaces the record-WAV-then-POST path of app.js
// when the server reports voice: true. Uses app.js globals (state, els, setPhase, handleAnswer, ...), like guide.js does.
import { Batcher, CLOSE_UNAVAILABLE, CLOSE_WRONG_CODE, IN_RATE, OUT_RATE, backoffMs, downsampleToInt16, int16ToFloat32, spokenByServer } from "./voice-util.js";

let ws = null, wanted = false, attempt = 0, retryTimer = null, unavailable = false;
const batch = new Batcher(IN_RATE, 100);
// playback of the server's voice. progress: a filler line ("Okay, let me look this up for you.") of this question is
// playing or queued, so its answer must queue behind it instead of cutting it. first: what the first sound was.
const play = { sources: new Set(), nextTime: 0, accepting: false, talking: false, endTimer: 0, firstAt: 0, turnStoppedAt: 0, answeredAt: 0, body: null,
  progress: false, first: "" };

const connected = () => !!ws && ws.readyState === WebSocket.OPEN;
const context = () => ({
  mode: state.mode, activity: state.activity, camera_facing: state.uploadedImage ? "photo" : state.cameraFacing,
  route_offered: isLive(state.offer) || isLive(state.pendingTap), navigating: !!state.trip, tapped: state.tapped,
});
function send(msg) {
  if (!connected()) { console.warn("Netra voice: not connected, dropped a " + msg.type + " message"); return false; }
  ws.send(JSON.stringify(msg));
  return true;
}

function connect() {
  wanted = true;
  if (unavailable || connected() || (ws && ws.readyState === WebSocket.CONNECTING)) return;
  clearTimeout(retryTimer);
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws/voice?session=${encodeURIComponent(SESSION)}&code=${encodeURIComponent(localStorage.netraCode || "")}`;
  const sock = new WebSocket(url);
  sock.binaryType = "arraybuffer";
  ws = sock;
  sock.onopen = () => {
    attempt = 0;
    reportMedia("voice ws open");
    send({ type: "state", ...context() });
    showPill();
  };
  sock.onmessage = (ev) => {
    try { onMessage(ev.data); }
    catch (e) { console.error("Netra voice: couldn't handle a message from the server", e); reportMedia("voice ws bad message", { why: String(e).slice(0, 200) }); }
  };
  sock.onerror = () => reportMedia("voice ws error");
  sock.onclose = (ev) => {
    if (ws === sock) ws = null;
    cut();
    reportMedia("voice ws closed", { code: ev.code, reason: ev.reason.slice(0, 120) });
    showPill();
    if (ev.code === CLOSE_UNAVAILABLE) { unavailable = true; console.warn("Netra voice: " + ev.reason + " Using the request-per-question path."); return; }
    if (ev.code === CLOSE_WRONG_CODE) { delete localStorage.netraCode; if (!askForCode()) { wanted = false; sayError(ev.reason || "This Netra server is private. Enter the access code to use it."); return; } }
    if (!wanted || state.mode === "off") return;
    retryTimer = setTimeout(connect, backoffMs(attempt++));
  };
}
function disconnect() {
  wanted = false;
  clearTimeout(retryTimer);
  cut();
  if (ws) { ws.close(1000, "done"); ws = null; }
  showPill();
}
function showPill() {
  const t = els.pillSpeech.textContent.replace(" · voice: pipecat", "");
  els.pillSpeech.textContent = connected() ? t + " · voice: pipecat" : t;
}

// ---------------------------------------------------------------- mic -> server
/** A mic frame (Float32 at the AudioContext's rate). `muted`: Netra itself is talking, send silence so the stream keeps flowing. */
function feed(frame, inRate, muted) {
  const pcm = downsampleToInt16(frame, inRate, IN_RATE);
  if (muted) pcm.fill(0);
  const chunk = batch.push(pcm);
  if (chunk && connected()) ws.send(chunk.buffer);
}
function tap() { send({ type: "tap" }); }
function stop() { cut(); send({ type: "stop" }); }

// ---------------------------------------------------------------- server -> phone
function onMessage(data) {
  if (data instanceof ArrayBuffer) return onAudio(data);
  const msg = JSON.parse(data);
  if (!msg || typeof msg.type !== "string") throw new Error("message without a type: " + String(data).slice(0, 80));
  switch (msg.type) {
    case "snap":
      send({ type: "snap", image: grabFrame(1568), thumb: grabFrame(200), ...context() });
      return;
    case "turn":
      if (msg.state === "started") { play.progress = false; if (state.phase !== "speaking") setPhase("listening"); if (state.tapped) ear.listen(); }
      else if (msg.state === "stopped") { play.turnStoppedAt = performance.now(); if (state.phase === "listening") setPhase("thinking"); }
      return;
    case "interim":
      if (msg.text) caption("… " + msg.text);
      return;
    case "interrupt":
      cut();
      return;
    case "error":
      sayError(msg.message || "Netra's voice pipeline had a problem. Please ask again.");
      return;
    case "progress":
      return onProgress(msg);
    case "answer":
      return onAnswer(msg);
    default:
      console.warn("Netra voice: unknown message type " + msg.type);
  }
}
/** A filler line said while the server works; its audio follows, and the answer's audio queues behind it. */
function onProgress(msg) {
  if (msg.text) caption(msg.text);
  play.progress = true;
  if (!play.talking) { play.accepting = true; play.body = msg; play.answeredAt = performance.now(); play.firstAt = 0; play.first = "progress"; }
  if (state.phase !== "speaking") setPhase("speaking");
}
function onAnswer(body) {
  const wasTapped = state.tapped;
  state.tapped = false;
  const spoken = spokenByServer(body);
  if (play.progress && play.talking) {
    // The filler is still playing: the first sound came before this answer, so log when the answer itself arrived.
    reportMedia("voice answer timing", { first: "progress", answer_while_talking: true, intent: body.intent, server: body.timings,
      spoke_end_to_answer_ms: play.turnStoppedAt ? Math.round(performance.now() - play.turnStoppedAt) : undefined });
  }
  if (!play.progress) cut();   // anything still playing belongs to the last turn; a filler of this question plays on
  if (spoken) {
    if (!play.talking) { play.body = body; play.answeredAt = performance.now(); play.firstAt = 0; play.first = "answer"; }
    play.accepting = true;
    setPhase("speaking");
  }
  handleAnswer(body, { spoken, tapped: wasTapped });
}
function onAudio(buf) {
  if (!play.accepting) return;   // audio of an answer that was cut off
  const ctx = earCtx;
  if (!ctx) return;
  wakeAudio();
  const samples = int16ToFloat32(buf);
  if (!samples.length) return;
  const clip = ctx.createBuffer(1, samples.length, OUT_RATE);
  clip.copyToChannel(samples, 0);
  const src = ctx.createBufferSource();
  src.buffer = clip;
  src.connect(ctx.destination);
  const at = Math.max(ctx.currentTime, play.nextTime);
  src.start(at);
  play.nextTime = at + clip.duration;
  play.sources.add(src);
  src.onended = () => { play.sources.delete(src); };
  if (!play.talking) {
    play.talking = true;
    selfSound.talking++;
    stopTalking = cut;
    play.firstAt = performance.now();
    const b = play.body || {};
    reportMedia("voice answer timing", {
      first: play.first || "answer",
      spoke_end_to_audio_ms: play.turnStoppedAt ? Math.round(play.firstAt - play.turnStoppedAt) : undefined,
      answer_to_audio_ms: play.answeredAt ? Math.round(play.firstAt - play.answeredAt) : undefined,
      server: b.timings, intent: b.intent,
    });
  }
  // the end: when the last scheduled clip has played, plus a little for the output latency
  clearTimeout(play.endTimer);
  play.endTimer = setTimeout(ended, (play.nextTime - ctx.currentTime) * 1000 + 250);
}
function ended() {
  if (!play.talking) return;
  play.talking = false;
  play.accepting = false;
  selfSound.talking = Math.max(0, selfSound.talking - 1);
  selfQuietFor(0);
  if (stopTalking === cut) stopTalking = null;
  if (state.phase === "speaking") setPhase(restPhase());
}
/** Stop playing the server's voice now and drop what hasn't arrived yet. */
function cut() {
  clearTimeout(play.endTimer);
  for (const s of play.sources) { s.onended = null; s.stop(); }   // only unended sources are in the set
  play.sources.clear();
  play.nextTime = 0;
  play.accepting = false;
  play.progress = false;
  if (play.talking) ended();
}

window.NetraVoice = { connect, disconnect, connected, feed, tap, stop, send, talking: () => play.talking };

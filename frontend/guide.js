// Netra Guide mode: on-device object detection (MediaPipe, ~8 fps) for instant warnings, plus a walking
// instruction from the vision model every few seconds. Loaded as an ES module; app.js drives it through
// window.NetraGuide = { start, stop, status }.
import { FilesetResolver, ObjectDetector } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/vision_bundle.mjs";
import { chooseSide, findObstacles } from "./obstacles.js";
import { News, Tips, believable } from "./news.js";
import { reconcile } from "./reconcile.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm";
// EfficientDet-Lite2 (~34 COCO AP; Lite0 ~26), the user's choice 2026-12-13. In Chrome on an M3 Pro: p50 75 ms / p90 88 ms
// a frame (Lite0: 47 / 56), 12 MB. Not yet measured on the iPhone; if the warnings lag there, go back to efficientdet_lite0.
const MODEL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite";
const DETECT_EVERY_MS = 125;      // ~8 fps
const SCENE_EVERY_MS = 20000;     // vision-model walking instruction (only when WALK_SCENE_CALLS is on)
// Off since 2026-12-12: in that day's 18 calls Gemini took ~3 s (too late to warn), said nothing 8 times and mostly
// repeated the on-phone warnings, while sharing the free quota (15/min) with the user's questions. Shopping keeps its look.
const WALK_SCENE_CALLS = false;
const SHOP_EVERY_MS = 15000;      // shopping: what is on the shelves (said only when it changed)
// Minimum quiet between non-urgent messages. Netra's mic is muted while it talks, so this gap is the user's
// chance to speak (measured 2026-11-30: with ~2 s gaps a spoken question never got through).
const GLOBAL_GAP_MS = 5000;
// After a "Stop" or "move left", say once that the way is open again. Not more often than this.
const OPEN_AFTER_MS = 2000, OPEN_GAP_MS = 10000;   // "now go straight" soon after the sidestep, and again for the next one
// No new camera frame was checked for this long: guidance is blind and must say so.
const LOST_MS = 3000;

// COCO classes worth telling a walking person about -> spoken kind
const WATCH = {
  person: "person", bicycle: "bike", motorcycle: "bike", car: "car", bus: "bus", truck: "truck",
  dog: "dog", cow: "cow", horse: "horse", sheep: "sheep", cat: "cat",
  chair: "chair", bench: "bench", couch: "sofa", bed: "bed", "dining table": "table", "potted plant": "plant",
  refrigerator: "fridge", toilet: "toilet", suitcase: "suitcase", "fire hydrant": "hydrant", "parking meter": "meter",
  "stop sign": "sign",
};
const VEHICLES = new Set(["car", "bike", "bus", "truck"]);
// Things that never move: the user walks towards them, so they are "ahead", never "coming".
const STILL = new Set(["chair", "bench", "sofa", "bed", "table", "plant", "fridge", "toilet", "suitcase", "hydrant", "meter", "sign", "obstacle"]);

// Obstacle warning: a depth model in a worker finds anything standing in the walking lane, named or not (obstacles.js).
// The Mac's bigger detector (backend/app/detector.py) names what the phone's small one sees: one picture at a time.
const SERVER_EVERY_MS = 250, SERVER_SIZE = 384, SERVER_TIMEOUT_MS = 3000, SERVER_RETRY_MS = 5000, SERVER_STATS_MS = 30000;
const DEPTH_EVERY_MS = 250;       // at most 4 times a second; slower phones just go at their own pace
const DEPTH_TOO_SLOW_MS = 1500;   // at walking speed that's 2 m travelled before the warning: useless, so switch it off
const OBSTACLE_FRESH_MS = 1500;
const OBSTACLE_MAX_M = 3;         // only act on near ones: further away the distance is too rough
const TILT_LIMIT_DEG = 32;        // past this the camera sees mostly floor or sky

// Distance without LiDAR: the phone is worn at chest height looking straight ahead, so (a) the lower an object's
// base sits in the picture, the closer it is (ground-plane geometry), and (b) a thing of known real height that
// looks big is close. Both are combined and smoothed. Approximate (±30%), good enough to decide "stop" vs "fine".
const CAMERA_HEIGHT_M = 1.3;
const VFOV_DEG = { portrait: 62, landscape: 40 };   // iPhone main camera, 1x, in video mode
const REAL_HEIGHT_M = { person: 1.65, bike: 1.5, car: 1.5, bus: 3.0, truck: 3.0, dog: 0.6, cow: 1.4, horse: 1.6, sheep: 0.8, cat: 0.3,
  chair: 0.9, bench: 0.85, sofa: 0.85, bed: 0.6, table: 0.75, plant: 0.8, fridge: 1.6, toilet: 0.75, suitcase: 0.65, hydrant: 0.75, meter: 1.3, sign: 2.2 };
// Urgency (see decide()): danger interrupts everything; warning/steer and info wait their turn.
const DANGER_M = 1.5, DANGER_TTC_S = 3.0, STEER_M = 4.5, INFO_M = 6;

const T = {
  label: {
    person: { en: "Person", hi: "कोई व्यक्ति", kn: "ಒಬ್ಬರು" },
    bike: { en: "Bike", hi: "बाइक", kn: "ಬೈಕ್" },
    car: { en: "Car", hi: "गाड़ी", kn: "ಕಾರು" },
    bus: { en: "Bus", hi: "बस", kn: "ಬಸ್" },
    truck: { en: "Truck", hi: "ट्रक", kn: "ಲಾರಿ" },
    dog: { en: "Dog", hi: "कुत्ता", kn: "ನಾಯಿ" },
    cow: { en: "Cow", hi: "गाय", kn: "ಹಸು" },
    horse: { en: "Horse", hi: "घोड़ा", kn: "ಕುದುರೆ" },
    sheep: { en: "Sheep", hi: "भेड़", kn: "ಕುರಿ" },
    cat: { en: "Cat", hi: "बिल्ली", kn: "ಬೆಕ್ಕು" },
    chair: { en: "Chair", hi: "कुर्सी", kn: "ಕುರ್ಚಿ" },
    bench: { en: "Bench", hi: "बेंच", kn: "ಬೆಂಚು" },
    sofa: { en: "Sofa", hi: "सोफ़ा", kn: "ಸೋಫಾ" },
    bed: { en: "Bed", hi: "पलंग", kn: "ಮಂಚ" },
    table: { en: "Table", hi: "मेज़", kn: "ಮೇಜು" },
    plant: { en: "Plant pot", hi: "गमला", kn: "ಹೂಕುಂಡ" },
    fridge: { en: "Fridge", hi: "फ्रिज", kn: "ಫ್ರಿಡ್ಜ್" },
    toilet: { en: "Toilet", hi: "टॉयलेट", kn: "ಟಾಯ್ಲೆಟ್" },
    suitcase: { en: "Suitcase", hi: "सूटकेस", kn: "ಸೂಟ್‌ಕೇಸ್" },
    hydrant: { en: "Fire hydrant", hi: "पानी का हाइड्रेंट", kn: "ನೀರಿನ ಹೈಡ್ರಂಟ್" },
    meter: { en: "Parking meter", hi: "पार्किंग मीटर", kn: "ಪಾರ್ಕಿಂಗ್ ಮೀಟರ್" },
    sign: { en: "Sign post", hi: "साइन का खंभा", kn: "ಸೈನ್ ಕಂಬ" },
    obstacle: { en: "Obstacle", hi: "रुकावट", kn: "ಅಡ್ಡಿ" },   // depth sees it, but the detector has no name for it
  },
  zone: {
    ahead: { en: "ahead", hi: "सामने", kn: "ಮುಂದೆ" },
    left: { en: "on your left", hi: "आपके बाएँ", kn: "ನಿಮ್ಮ ಎಡಕ್ಕೆ" },
    right: { en: "on your right", hi: "आपके दाएँ", kn: "ನಿಮ್ಮ ಬಲಕ್ಕೆ" },
  },
  dir: { left: { en: "left", hi: "बाएँ", kn: "ಎಡಕ್ಕೆ" }, right: { en: "right", hi: "दाएँ", kn: "ಬಲಕ್ಕೆ" } },
  coming: { en: "Careful, {L} coming {Z}, {M}.", hi: "ध्यान दें, {Z} {L} आ रहा है, {M}।", kn: "ಗಮನಿಸಿ, {Z} {L} ಬರುತ್ತಿದೆ, {M}." },
  careful: { en: "Careful, {L} {Z}, {M}.", hi: "ध्यान दें, {Z} {L}, {M}।", kn: "ಗಮನಿಸಿ, {Z} {L}, {M}." },
  close: { en: "Stop. {L} {Z}, {M}.", hi: "रुकिए, {Z} {L}, {M}।", kn: "ನಿಲ್ಲಿ, {Z} {L}, {M}." },
  // Each sidestep says what comes after it (the user, 2026-12-13: "move a bit left, then straight").
  steer: { en: "{L} ahead, {M}. Move a bit {D}, then go straight.", hi: "सामने {L}, {M}। थोड़ा {D} हटिए, फिर सीधे चलिए।",
           kn: "ಮುಂದೆ {L}, {M}. ಸ್ವಲ್ಪ {D} ಸರಿಯಿರಿ, ನಂತರ ನೇರವಾಗಿ ನಡೆಯಿರಿ." },
  step: { left: { en: "Move left, then go straight.", hi: "बाएँ हटिए, फिर सीधे चलिए।", kn: "ಎಡಕ್ಕೆ ಸರಿಯಿರಿ, ನಂತರ ನೇರವಾಗಿ ನಡೆಯಿರಿ." },
          right: { en: "Move right, then go straight.", hi: "दाएँ हटिए, फिर सीधे चलिए।", kn: "ಬಲಕ್ಕೆ ಸರಿಯಿರಿ, ನಂತರ ನೇರವಾಗಿ ನಡೆಯಿರಿ." } },
  stillAhead: { en: "Still blocked ahead.", hi: "आगे अब भी रास्ता बंद है।", kn: "ಮುಂದೆ ಇನ್ನೂ ದಾರಿ ಮುಚ್ಚಿದೆ." },
  noGround: { en: "I can't see the ground ahead. Slow down.", hi: "आगे ज़मीन नहीं दिख रही। धीरे चलिए।", kn: "ಮುಂದೆ ನೆಲ ಕಾಣುತ್ತಿಲ್ಲ. ನಿಧಾನವಾಗಿ ನಡೆಯಿರಿ." },
  tilt: { down: { en: "Your phone is tilted down. Please straighten it.", hi: "फ़ोन नीचे की तरफ़ झुका है। सीधा कीजिए।", kn: "ಫೋನ್ ಕೆಳಗೆ ಬಾಗಿದೆ. ನೇರ ಮಾಡಿ." },
          up: { en: "Your phone is tilted up. Please straighten it.", hi: "फ़ोन ऊपर की तरफ़ झुका है। सीधा कीजिए।", kn: "ಫೋನ್ ಮೇಲೆ ಬಾಗಿದೆ. ನೇರ ಮಾಡಿ." } },
  info: { en: "{L} {Z}, {M}.", hi: "{Z} {L}, {M}।", kn: "{Z} {L}, {M}." },
  metres: { en: (n) => (n === 1 ? "1 metre" : `${n} metres`), hi: (n) => `${n} मीटर`, kn: (n) => `${n} ಮೀಟರ್` },
  // answers to "what's on my left / right / ahead?" and "is the path clear?"
  side: { left: { en: "On your left", hi: "आपके बाएँ", kn: "ನಿಮ್ಮ ಎಡಕ್ಕೆ" }, right: { en: "On your right", hi: "आपके दाएँ", kn: "ನಿಮ್ಮ ಬಲಕ್ಕೆ" },
          ahead: { en: "Ahead of you", hi: "आपके सामने", kn: "ನಿಮ್ಮ ಮುಂದೆ" } },
  nothing: { en: "Nothing close {Z} right now.", hi: "अभी {Z} पास में कुछ नहीं है।", kn: "ಈಗ {Z} ಹತ್ತಿರ ಏನೂ ಇಲ್ಲ." },
  clearYes: { en: "I see no people or vehicles ahead for about {M}.", hi: "आगे लगभग {M} तक कोई व्यक्ति या गाड़ी नहीं दिख रही।", kn: "ಮುಂದೆ ಸುಮಾರು {M} ಜನ ಅಥವಾ ವಾಹನ ಕಾಣುತ್ತಿಲ್ಲ." },
  clearNo: { en: "Not fully: {L} ahead, {M}.", hi: "पूरा साफ़ नहीं: सामने {L}, {M}।", kn: "ಪೂರ್ತಿ ಖಾಲಿ ಇಲ್ಲ: ಮುಂದೆ {L}, {M}." },
  a: { en: "a ", hi: "", kn: "" },
  // Only about things standing in the way: kerbs, small steps and potholes are not detected.
  clear: { en: "Now go straight. Nothing close ahead.", hi: "अब सीधे चलिए, सामने पास में कुछ नहीं है।", kn: "ಈಗ ನೇರವಾಗಿ ನಡೆಯಿರಿ, ಮುಂದೆ ಹತ್ತಿರ ಏನೂ ಇಲ್ಲ." },
};
const fill = (tpl, lang, v) => {
  // English labels are lowercase inside a sentence ("Careful, car coming") and capitalised at its start.
  const L = lang === "en" ? (v.L ?? "").toLowerCase() : v.L ?? "";
  const out = tpl[lang].replace("{L}", L).replace("{Z}", v.Z ?? "").replace("{D}", v.D ?? "").replace("{M}", v.M ?? "");
  return out.charAt(0).toUpperCase() + out.slice(1);
};

let detector = null;
let loading = null;
let run = null; // the active session, null when stopped
// What was already said outlives a pause: after a camera hiccup the same chair must not be announced all over again.
const news = new News(), tips = new Tips();

async function loadDetector() {
  if (detector) return detector;
  loading ||= (async () => {
    const fileset = await FilesetResolver.forVisionTasks(WASM);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL, delegate },
      runningMode: "VIDEO", scoreThreshold: 0.45, maxResults: 12,
    });
    try {
      detector = await ObjectDetector.createFromOptions(fileset, opts("GPU"));
    } catch (e) {
      console.warn("Netra guide: GPU detector failed, using CPU", e);
      detector = await ObjectDetector.createFromOptions(fileset, opts("CPU"));
    }
    return detector;
  })();
  try {
    return await loading;
  } catch (e) {
    loading = null; // allow a retry next time
    throw e;
  }
}

/**
 * start({ video, canvas, mirrored, lang, speak(text, urgent), buzz(pattern), sceneTick(objectsSummary), walking(), dangerOnly() })
 * sceneTick returns a Promise of a spoken instruction ("" = nothing new) or throws with a readable message.
 * walking() false (app.js guide mode): detection, depth and the boxes go on, but no steering, look ahead, tilt or
 * "the way is clear"; dangerOnly() true then still says the danger "Stop" (without "move left / right").
 */
// ---------------------------------------------------------------- obstacle warning
let depthWorker = null, depthState = "off", depthDevice = "";   // off | loading | ready | failed
/** Load the depth model once, in the background: guidance already works without it. */
function startDepth(s) {
  if (s.mirrored || depthState === "failed") return;   // a webcam facing the user can't see the way ahead
  if (!depthWorker) {
    depthState = "loading";
    depthWorker = new Worker("/depth-worker.js?v=1", { type: "module" });
    depthWorker.onmessage = ({ data }) => onDepth(data);
    depthWorker.onerror = (e) => depthFailed("worker: " + e.message);
    depthWorker.postMessage({ type: "load" });
  } else if (depthState === "ready") s.onDepth?.("ready", depthDevice);
}
function depthFailed(why) {
  depthState = "failed";
  depthWorker?.terminate(); depthWorker = null;
  run?.onDepth?.("failed", why);
}
function onDepth(msg) {
  if (msg.type === "error") return depthFailed(msg.where + ": " + msg.message);
  if (msg.type === "ready") { depthState = "ready"; depthDevice = msg.device; run?.onDepth?.("ready", msg.device); return; }
  const s = run;
  if (!s) return;
  s.depthBusy = false;
  s.depthMs = msg.ms;
  s.depthTimes.push(msg.ms);
  if (s.depthTimes.length === 5 && [...s.depthTimes].sort((a, b) => a - b)[2] > DEPTH_TOO_SLOW_MS) return depthFailed(`too slow: ${s.depthTimes} ms`);
  const found = findObstacles(msg.data, msg.w, msg.h, {
    vfovDeg: msg.h >= msg.w ? VFOV_DEG.portrait : VFOV_DEG.landscape, pitchDeg: s.depthPitch, heightM: CAMERA_HEIGHT_M });
  const now = performance.now();
  s.noGroundSince = found.ok ? 0 : s.noGroundSince || now;
  if (!found.ok) s.noGroundWhy = found.why + (Number.isFinite(found.r2) ? ` (fit ${found.r2.toFixed(2)})` : "");
  if (!found.ok) s.groundSince = 0; else if (now - (s.groundSince ||= now) > 10000) s.noGroundTold = 0;
  const near = found.ok && found.ahead && found.ahead.d < OBSTACLE_MAX_M ? found : null;
  // Two pictures in a row must agree before anything is said: one odd frame is not an obstacle.
  if (near && s.depthPrev && Math.abs(near.ahead.d - s.depthPrev.ahead.d) < 1) {
    s.obstacle ||= { id: s.nextId++, kind: "obstacle", name: "obstacle", zone: "ahead", cx: 0.5, area: 0, ttc: Infinity, approaching: false, stable: true };
    Object.assign(s.obstacle, { d: near.ahead.d, close: near.ahead.d < DANGER_M, at: now, left: near.left, right: near.right, offset: near.ahead.offset });
  }
  s.depthPrev = near;
}
const freshServerStats = (now) => ({ since: now, sent: 0, ok: 0, failed: 0, rtt: [], serverMs: [], renamed: {}, vetoed: 0, lastError: "" });
let serverShot = null;   // reused canvas for the small picture sent to the Mac
/** Send a small picture to the Mac's detector, one at a time; its answer renames the phone's detections (reconcile.js). */
async function maybeServerDetect(s, now) {
  if (!s.serverDetector?.() || s.serverOff || s.serverBusy || now - s.serverLast < SERVER_EVERY_MS || now < s.serverPauseUntil) return;
  s.serverBusy = true; s.serverLast = now;
  const st = s.serverStats;
  try {
    serverShot ||= document.createElement("canvas");
    serverShot.width = serverShot.height = SERVER_SIZE;   // the model squashes every picture to 384x384 anyway
    serverShot.getContext("2d").drawImage(s.video, 0, 0, SERVER_SIZE, SERVER_SIZE);
    const blob = await new Promise((resolve) => serverShot.toBlob(resolve, "image/jpeg", 0.75));
    if (!blob) throw new Error("couldn't make the picture");
    const form = new FormData();
    form.append("image", blob, "frame.jpg");
    st.sent++;
    const res = await fetch("/api/detect", { method: "POST", body: form, signal: AbortSignal.timeout(SERVER_TIMEOUT_MS) });
    const body = await res.json().catch(() => null);
    if (res.status === 404) {   // switched off on the server: phone-only for this session
      s.serverOff = true;
      s.report?.("server detector off", { why: body?.error?.message || "HTTP 404" });
      return;
    }
    if (!res.ok || !body?.objects) {
      st.failed++; st.lastError = body?.error?.message || "HTTP " + res.status;
      s.serverPauseUntil = performance.now() + SERVER_RETRY_MS;   // still loading, or broken: the phone's detector carries on
      return;
    }
    if (run !== s) return;
    s.server = { capturedAt: now, objects: body.objects };
    st.ok++; st.rtt.push(performance.now() - now); st.serverMs.push(body.ms);
  } catch (e) {
    st.failed++; st.lastError = String(e).slice(0, 160);
    s.serverPauseUntil = performance.now() + 2000;
    console.warn("Netra guide: the Mac's detector didn't answer; using the phone's own", e);
  } finally {
    s.serverBusy = false;
    reportServerStats(s);
  }
}
/** Every 30 s: how fast and how useful the Mac's detector was (time-sensitive: a slow answer can't fix names in time). */
function reportServerStats(s) {
  const st = s.serverStats, now = performance.now();
  if (now - st.since < SERVER_STATS_MS || !st.sent) return;
  const pick = (a, q) => (a.length ? Math.round([...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * q))]) : null);
  s.report?.("server detect stats", { seconds: Math.round((now - st.since) / 1000), sent: st.sent, ok: st.ok, failed: st.failed,
    round_trip_median_ms: pick(st.rtt, 0.5), round_trip_p90_ms: pick(st.rtt, 0.9), mac_median_ms: pick(st.serverMs, 0.5),
    renamed_frames: st.renamed, vetoed_frames: st.vetoed, last_error: st.lastError || undefined, beeps: s.beeps || 0 });
  s.beeps = 0;
  s.serverStats = freshServerStats(now);
}
async function maybeDepth(s, now) {
  if (depthState !== "ready" || s.depthBusy || now - s.lastDepth < DEPTH_EVERY_MS || s.mirrored) return;
  s.depthBusy = true; s.lastDepth = now; s.depthPitch = pitchOf(s);
  try {
    const bitmap = await createImageBitmap(s.video);
    depthWorker?.postMessage({ type: "frame", bitmap }, [bitmap]);
  } catch (e) {
    s.depthBusy = false;
    console.warn("Netra guide: couldn't copy a frame for the obstacle check", e);
  }
}
const pitchOf = (s) => s.pitch?.() ?? 0;   // degrees the camera points down; 0 when the phone has no tilt sensor
/** Everything in view, with the unnamed obstacle added, or used to correct the distance of the named thing it is. */
function inView(s, now) {
  const o = s.obstacle;
  if (!o || now - o.at > OBSTACLE_FRESH_MS) { s.obstacle = null; return s.tracks; }
  const named = s.tracks.filter((t) => t.stable && t.zone === "ahead" && (t.d < o.d + 1.5 || t.h > 0.5)).sort((a, b) => a.d - b.d)[0];
  if (!named) return [...s.tracks, o];
  named.d = Math.min(named.d, o.d);
  named.close ||= named.d < DANGER_M;
  return s.tracks;
}
/** Which way to step around `thing`, or "" when that isn't known (see chooseSide). Logged, so a wrong side can be traced. */
function freeSide(s, tracks, thing) {
  const { side, why } = chooseSide(s.obstacle, tracks, thing);
  const m = (v) => (Number.isFinite(v) ? Math.round(v * 10) / 10 : null);
  s.report?.("guide side", { side, why, thing: thing.name, sure: m(thing.sure), cx: m(thing.cx), left: m(s.obstacle?.left), right: m(s.obstacle?.right) });
  return side;
}
const blockedAhead = (s) => !!s.obstacle || s.tracks.some((t) => t.stable && t.zone === "ahead" && t.d < STEER_M);
/** A wall or something huge right in front hides the ground: distances can't be measured, but silence would be wrong. */
function maybeNoGround(s, now) {
  if (!s.noGroundSince || now - s.noGroundSince < 2000 || Math.abs(pitchOf(s)) >= TILT_LIMIT_DEG) return;
  if ((s.noGroundTold ?? 0) >= 2 || now - (s.noGroundSaid ?? -1e9) < 15000 || s.isSpeaking() || s.userBusy()) return;
  s.noGroundSaid = now; s.lastAlertAt = now; s.noGroundTold = (s.noGroundTold ?? 0) + 1;
  s.report?.("guide no ground", { why: s.noGroundWhy, pitch: Math.round(pitchOf(s)) });
  s.ping?.(0, true);
  s.buzz([200, 80, 200]);
  s.speak(T.noGround[s.lang()], true);
}
function maybeTilt(s, now) {
  const p = pitchOf(s);
  if (Math.abs(p) < TILT_LIMIT_DEG) { s.tiltSince = 0; if (now - (s.straightSince ||= now) > 10000) s.tiltTold = 0; return; }
  s.straightSince = 0;
  s.tiltSince ||= now;
  if (now - s.tiltSince < 4000 || (s.tiltTold ?? 0) >= 2 || now - (s.tiltSaid ?? -1e9) < 30000 || s.isSpeaking() || s.userBusy()) return;
  s.tiltSaid = now; s.lastAlertAt = now; s.tiltTold = (s.tiltTold ?? 0) + 1;
  s.speak(T.tilt[p > 0 ? "down" : "up"][s.lang()], false);
}

async function start(opts) {
  stop();
  const session = { ...opts, tracks: [], nextId: 1, lastAlertAt: 0, lastScene: 0, sceneBusy: false, lastTick: 0, lastGood: 0, lastFrame: -1, framesSeen: 0, depthBusy: false, depthPrev: null, noGroundSince: 0, depthPitch: 0, depthTimes: [], depthMs: 0, lastDepth: 0, obstacle: null, timer: null, fps: 0, frames: 0, t0: performance.now(), lastSummary: "", server: null, serverBusy: false, serverOff: false, serverLast: 0, serverPauseUntil: 0, serverStats: freshServerStats(performance.now()) };
  run = session;
  await loadDetector();
  if (run !== session) return; // stopped while loading
  countFrames(session);
  startDepth(session);
  session.timer = setInterval(() => tick(session), DETECT_EVERY_MS);
}

function stop() {
  if (!run) return;
  clearInterval(run.timer);
  const ctx = run.canvas?.getContext("2d");
  ctx?.clearRect(0, 0, run.canvas.width, run.canvas.height);
  run = null;
}

function status() {
  return run ? { running: true, fps: run.fps, tracks: run.tracks.length, summary: run.lastSummary, loaded: !!detector,
                 depth: depthState, depthMs: run.depthMs, obstacle: run.obstacle ? run.obstacle.d : null }
             : { running: false, loaded: !!detector };
}

// video.currentTime keeps running after the camera dies (measured in Chrome 2026-12-11), so count the frames that
// really arrive, and check the camera track itself. Phones mute the track when a call or another app takes it.
const cameraOn = (v) => { const t = v.srcObject?.getVideoTracks()[0]; return !!t && t.readyState === "live" && !t.muted; };
const frameId = (s) => (s.video.requestVideoFrameCallback ? s.framesSeen : s.video.currentTime);
function countFrames(s) {
  s.video.requestVideoFrameCallback?.(() => { if (run === s) { s.framesSeen++; countFrames(s); } });
}

function tick(s) {
  const v = s.video;
  const now = performance.now();
  if (now - s.lastTick > 2000) s.lastGood = now; // first tick, or the page was asleep: start counting afresh
  if (s.cameraExcused?.()) s.lastGood = now;
  s.lastTick = now;
  if (now - s.lastGood > LOST_MS) { stop(); s.onLost?.({ framesSeen: s.framesSeen, detectError: s.detectError }); return; }
  if (!v.videoWidth || v.readyState < 2 || !cameraOn(v) || frameId(s) === s.lastFrame) return;
  let result;
  try {
    result = detector.detectForVideo(v, now);
  } catch (e) {
    console.error("Netra guide: detection failed", e);
    s.detectError = String(e).slice(0, 200);
    return;
  }
  s.lastGood = performance.now(); s.lastFrame = frameId(s);
  s.frames++;
  if (now - s.t0 > 2000) { s.fps = Math.round((s.frames * 1000) / (now - s.t0)); s.frames = 0; s.t0 = now; }

  const W = v.videoWidth, H = v.videoHeight;
  const seen = [];
  for (const d of result.detections || []) {
    const cat = d.categories?.[0];
    if (!cat || !d.boundingBox) continue;
    const b = d.boundingBox;
    const named = reconcile({ name: cat.categoryName, box: [b.originX / W, b.originY / H, b.width / W, b.height / H] }, s.server, now);
    if (named.verdict === "vetoed") { s.serverStats.vetoed++; continue; }
    if (named.verdict === "renamed") { const k = named.from + "→" + named.name; s.serverStats.renamed[k] = (s.serverStats.renamed[k] || 0) + 1; }
    const kind = WATCH[named.name];
    if (!kind) continue;
    let cx = (b.originX + b.width / 2) / W;
    if (s.mirrored) cx = 1 - cx; // webcam faces the user: image left is their right
    const h = b.height / H;
    // A webcam facing the user always sees the user: a big person in the middle of the frame is them.
    if (s.mirrored && kind === "person" && h > 0.4 && Math.abs(cx - 0.5) < 0.3) continue;
    seen.push({ kind, name: named.name, score: cat.score, box: b, cx, h, area: (b.width * b.height) / (W * H), d: distanceOf(kind, b, W, H, pitchOf(s)) });
  }
  updateTracks(s, seen, now);
  draw(s, W, H);
  maybeDepth(s, now);
  maybeServerDetect(s, now);
  // The welcome is still playing: let it finish before any warning or tip (the user asked for this, 2026-12-12).
  if (s.holding?.()) { s.lastAlertAt = now; return; }
  const walking = s.walking?.() ?? true;
  if (walking) { maybeTilt(s, now); maybeNoGround(s, now); }
  if (walking || s.dangerOnly?.()) decide(s, now, walking);
  if (!walking) { s.pendingScene = null; return; }   // guide mode: no walking tips
  // The vision model's tip comes last and never over something in the way: it once said "go straight" at a barrier.
  // In a shop it describes shelves, not the way to go, and aisles always look "blocked": keep it there.
  if (s.pendingScene && blockedAhead(s) && !s.shopping?.()) s.pendingScene = null;
  if (s.pendingScene && !s.isSpeaking() && !s.userBusy()) {
    const { text, until } = s.pendingScene;
    s.pendingScene = null;
    if (now < until && tips.isNews(text, now)) { tips.told(text, now); s.lastAlertAt = now; s.speak(text, false); }
  }
  maybeScene(s, now);
}

function zoneOf(cx) { return cx < 0.35 ? "left" : cx > 0.65 ? "right" : "ahead"; }

/** Approximate distance in metres to a detected object (see CAMERA_HEIGHT_M). Exported for tests. */
function distanceOf(kind, b, W, H, pitchDeg = 0) {
  const vfov = (H >= W ? VFOV_DEG.portrait : VFOV_DEG.landscape) * Math.PI / 180;
  const fy = (H / 2) / Math.tan(vfov / 2);                    // focal length in pixels
  const ests = [];
  const bottom = b.originY + b.height;
  const tilt = (pitchDeg * Math.PI) / 180;
  const below = (bottom - H / 2) * Math.cos(tilt) + fy * Math.sin(tilt);   // pixels below the horizon
  if (bottom < H - 2 && below > 4) ests.push((CAMERA_HEIGHT_M * fy) / below);   // base visible and on the ground
  const cut = b.originY <= 2 || bottom >= H - 2;               // cut off by the frame edge: size says nothing
  if (!cut && REAL_HEIGHT_M[kind]) ests.push((REAL_HEIGHT_M[kind] * fy) / Math.max(b.height, 1));
  if (!ests.length) return b.height > H * 0.6 ? 0.8 : 15;     // fills the view = right in front; else "far"
  const d = ests.reduce((a, x) => a + x, 0) / ests.length;
  return Math.min(30, Math.max(0.5, d));
}
const roundM = (d) => Math.max(1, Math.round(d));

function updateTracks(s, seen, now) {
  const free = new Set(s.tracks.map((t) => t.id));
  for (const o of seen) {
    let best = null, bestD = 0.22;
    for (const t of s.tracks) {
      if (!free.has(t.id) || t.kind !== o.kind) continue;
      const dd = Math.abs(t.cx - o.cx);
      if (dd < bestD) { best = t; bestD = dd; }
    }
    if (best) {
      free.delete(best.id);
      const dSmooth = best.d ? best.d * 0.6 + o.d * 0.4 : o.d;   // smooth jittery boxes
      Object.assign(best, o, { lastSeen: now, d: dSmooth, hits: best.hits + 1, sure: best.sure * 0.7 + o.score * 0.3 });
      best.hist.push({ t: now, area: o.area, d: dSmooth });
      while (best.hist.length && now - best.hist[0].t > 2000) best.hist.shift();
    } else {
      s.tracks.push({ ...o, id: s.nextId++, firstSeen: now, lastSeen: now, hits: 1, sure: o.score, hist: [{ t: now, area: o.area, d: o.d }], });
    }
  }
  s.tracks = s.tracks.filter((t) => now - t.lastSeen < 800);
  for (const t of s.tracks) {
    const old = t.hist[0];
    t.zone = zoneOf(t.cx);
    const dt = (now - old.t) / 1000;
    t.speed = dt > 1.0 ? (old.d - t.d) / dt : 0;                // m/s towards the user (+ = coming closer), ≥1 s window
    t.ttc = t.speed > 0.3 ? t.d / t.speed : Infinity;           // seconds until it reaches the user
    t.close = t.d < DANGER_M || t.h > 0.6;
    // coming closer: distance shrinking, or the box clearly growing over ~1 s
    t.approaching = (dt > 0.6 && t.speed > 0.5) || (dt > 0.6 && t.area > 0.015 && t.area / Math.max(old.area, 1e-4) > 1.3);
    t.stable = now - t.firstSeen > 300 && believable(t.kind, t.sure, t.hits); // ignore flickers and unsure vehicles
  }
  s.lastSummary = s.tracks.filter((t) => t.stable).map((t) =>
    `${t.kind} ${t.zone} ~${roundM(t.d)}m${t.approaching ? " approaching" : ""}`).join("; ");
}

function decide(s, now, walking = true) {
  const lang = s.lang();
  const tracks = inView(s, now);
  const ready = tracks.filter((t) => t.stable);
  const L = (t) => T.label[t.kind][lang], Z = (t) => T.zone[t.zone][lang], M = (t) => T.metres[lang](roundM(t.d));
  const pan = (t) => Math.max(-1, Math.min(1, t.cx * 2 - 1));   // -1 = left ear, +1 = right ear
  news.see(ready, now);

  // 1. DANGER (interrupts anything): very close in the path, or a vehicle reaching them within ~3 s
  // Walking towards a crowd makes everyone "approach" (measured: "person coming, 13 metres" every few seconds),
  // so non-vehicles only count as danger when genuinely near.
  const dangers = ready.filter((t) =>
      (t.zone === "ahead" && t.d < DANGER_M) ||
      (VEHICLES.has(t.kind) && t.d < 10 && (t.ttc < DANGER_TTC_S || t.close)) ||
      (t.zone === "ahead" && t.d < 5 && t.ttc < 2))
    .sort((a, b) => a.d - b.d);
  for (const danger of dangers) {
    const what = news.judge(danger, "stop", now);
    if (!what) continue;
    s.ping?.(pan(danger), true);
    s.buzz([200, 80, 200]);
    if (what === "beep") { s.beeps = (s.beeps || 0) + 1; return; }   // told already: a beep says "still there, and closer"
    if (what === "remind") {   // still in the way a few seconds after the "Stop": just the way round, or that it's still there
      s.lastAlertAt = now;
      const side = walking && danger.zone === "ahead" ? freeSide(s, tracks, danger) : "";
      s.speak(side ? T.step[side][lang] : T.stillAhead[lang], true);
      return;
    }
    s.lastAlertAt = now;
    if (danger.zone === "ahead") s.wasBlocked = true;
    const tpl = danger.d < DANGER_M || danger.close ? T.close : STILL.has(danger.kind) ? T.careful : T.coming;
    const side = walking && danger.zone === "ahead" && tpl !== T.coming ? freeSide(s, tracks, danger) : "";   // guide mode: no "move left"
    s.speak(fill(tpl, lang, { L: L(danger), Z: Z(danger), M: M(danger) }) + (side ? " " + T.step[side][lang] : ""), true);
    return;
  }

  const pathBusy = tracks.some((t) => t.stable && t.zone === "ahead" && t.d < STEER_M) || !!s.noGroundSince;
  if (pathBusy) s.openSince = 0; else s.openSince ||= now;
  if (!walking) return;   // guide mode: only the danger above; no steering, no "the way is clear"
  if (now - s.lastAlertAt < GLOBAL_GAP_MS || s.userBusy() || s.isSpeaking()) return;

  // 2. something in the walking path, or a vehicle coming from the side
  const blocker = ready.filter((t) => (t.zone === "ahead" && t.d < STEER_M) || (VEHICLES.has(t.kind) && t.approaching && t.d < INFO_M))
    .sort((a, b) => a.d - b.d).find((t) => news.judge(t, "steer", now) === "say");
  if (blocker) {
    const ahead = blocker.zone === "ahead", side = ahead ? freeSide(s, tracks, blocker) : "";
    if (ahead) s.wasBlocked = true;
    s.lastAlertAt = now;
    s.ping?.(pan(blocker), false);
    s.buzz([60]);
    s.speak(side ? fill(T.steer, lang, { L: L(blocker), D: T.dir[side][lang], M: M(blocker) })
                 : fill(T.careful, lang, { L: L(blocker), Z: Z(blocker), M: M(blocker) }), false);
    return;
  }

  // 3. the way is open again after something was in it. Only then: nobody wants to hear "nothing ahead" all day.
  if (s.wasBlocked && s.openSince && now - s.openSince > OPEN_AFTER_MS) {
    s.wasBlocked = false;
    if (now - (s.lastClearAt ?? -1e9) < OPEN_GAP_MS) return;
    s.lastClearAt = s.lastAlertAt = now;
    s.speak(T.clear[lang], false);
  }
}

async function maybeScene(s, now) {
  if (!WALK_SCENE_CALLS && !s.shopping?.()) return;
  if (s.sceneBusy || now - s.lastScene < (s.shopping?.() ? SHOP_EVERY_MS : SCENE_EVERY_MS) || now - s.lastAlertAt < GLOBAL_GAP_MS || s.isSpeaking() || s.userBusy()) return;
  s.sceneBusy = true; s.lastScene = now;
  try {
    const blocked = s.obstacle ? `OBSTACLE in the walking lane ~${s.obstacle.d.toFixed(1)}m; ` : "";
    const text = (await s.sceneTick(blocked + s.lastSummary)).trim();
    if (run === s && tips.isNews(text, performance.now())) {
      // If Netra is mid-sentence, keep it for a few seconds and say it as soon as there's a gap.
      s.pendingScene = { text, until: performance.now() + 5000 };
    }
  } catch (e) {
    console.warn("Netra guide: walking instruction failed", e);
  } finally {
    s.sceneBusy = false;
  }
}

function draw(s, W, H) {
  const c = s.canvas;
  if (!c) return;
  const r = c.getBoundingClientRect();
  if (c.width !== Math.round(r.width) || c.height !== Math.round(r.height)) { c.width = Math.round(r.width); c.height = Math.round(r.height); }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  // the video uses object-fit: cover, so map video pixels the same way
  const k = Math.max(c.width / W, c.height / H), ox = (c.width - W * k) / 2, oy = (c.height - H * k) / 2;
  ctx.lineWidth = 3;
  ctx.font = "600 14px 'IBM Plex Mono', monospace";
  for (const t of s.tracks) {
    if (!t.stable) continue;
    const hot = t.d < DANGER_M || (VEHICLES.has(t.kind) && (t.approaching || t.close));
    ctx.strokeStyle = hot ? "#ff3d2e" : t.close ? "#e9a28a" : "#e6e5e0";
    const x = ox + t.box.originX * k, y = oy + t.box.originY * k, w = t.box.width * k, h = t.box.height * k;
    ctx.strokeRect(x, y, w, h);
    const label = `${t.name} ${t.d < 10 ? t.d.toFixed(1) : roundM(t.d)}m${t.approaching ? " ↗" : ""}`;
    ctx.fillStyle = ctx.strokeStyle;
    const tw = ctx.measureText(label).width + 10;
    ctx.fillRect(x, Math.max(0, y - 20), tw, 20);
    ctx.fillStyle = "#0b0b0b";
    // the canvas is mirrored with the video for webcams; un-mirror the text so it stays readable
    if (s.mirrored) { ctx.save(); ctx.scale(-1, 1); ctx.fillText(label, -(x + tw) + 5, Math.max(14, y - 5)); ctx.restore(); }
    else ctx.fillText(label, x + 5, Math.max(14, y - 5));
  }
}

/**
 * Answer "what's on my left / right / ahead?" or "is the path clear?" from what the detector sees right now.
 * Returns { text, found } — found=false lets the caller ask the vision model for more detail.
 */
function describe(direction, lang) {
  if (!run) return { text: "", found: false };
  const seen = inView(run, performance.now()).filter((t) => t.stable).sort((a, b) => a.d - b.d);
  const M = (t) => T.metres[lang](roundM(t.d));
  const name = (t) => (lang === "en" ? (t.kind === "obstacle" ? "an " : T.a.en) + T.label[t.kind].en.toLowerCase() : T.label[t.kind][lang]);
  if (direction === "clear") {
    const inPath = seen.filter((t) => t.zone === "ahead" && t.d < 12);
    if (!inPath.length) return { text: fill(T.clearYes, lang, { M: T.metres[lang](10) }), found: true };
    const t = inPath[0];
    return { text: fill(T.clearNo, lang, { L: T.label[t.kind][lang], M: M(t) }), found: true };
  }
  const zone = direction === "left" || direction === "right" ? direction : "ahead";
  const here = seen.filter((t) => t.zone === zone && t.d < 15).slice(0, 3);
  if (!here.length) return { text: fill(T.nothing, lang, { Z: T.zone[zone][lang] }), found: false };
  const list = here.map((t) => `${name(t)}, ${M(t)}`).join(lang === "en" ? "; " : "; ");
  return { text: `${T.side[zone][lang]}: ${list}.`, found: true };
}

/** The "Stop. … ahead, 1 metre." warnings, so app.js can fetch their sound in advance. */
const urgentPhrases = (lang) => [T.step.left[lang], T.step.right[lang], T.stillAhead[lang],   // the short reminders
  ...["obstacle", "person", "bike", "car", "chair", "dog"].flatMap((k) => {
    const stop = fill(T.close, lang, { L: T.label[k][lang], Z: T.zone.ahead[lang], M: T.metres[lang](1) });
    return [`${stop} ${T.step.left[lang]}`, `${stop} ${T.step.right[lang]}`, stop];
  })];

/** Everything Netra can name aloud. Exported for tests. */
const spokenKinds = () => [...new Set(Object.values(WATCH))].map((kind) => ({ kind, label: T.label[kind], height: REAL_HEIGHT_M[kind] }));

/** Look again soon (after a change of mode), instead of waiting for the next regular look. */
function lookSoon() { if (run) run.lastScene = performance.now() - (run.shopping?.() ? SHOP_EVERY_MS : SCENE_EVERY_MS) + 2000; }

// decide: for the browser tests, which feed it made-up sightings (guide mode must not steer)
window.NetraGuide = { start, stop, status, lookSoon, loadDetector, describe, distanceOf, urgentPhrases, spokenKinds, decide };
window.dispatchEvent(new Event("netra-guide-ready"));

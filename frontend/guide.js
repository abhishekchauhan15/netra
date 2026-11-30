// Netra Guide mode: on-device object detection (MediaPipe, ~8 fps) for instant warnings, plus a walking
// instruction from the vision model every few seconds. Loaded as an ES module; app.js drives it through
// window.NetraGuide = { start, stop, status }.
import { FilesetResolver, ObjectDetector } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";
const DETECT_EVERY_MS = 125;      // ~8 fps
const SCENE_EVERY_MS = 8000;      // vision-model walking instruction
const TRACK_COOLDOWN_MS = 6000;   // don't repeat the same object
// Minimum quiet between non-urgent messages. Netra's mic is muted while it talks, so this gap is the user's
// chance to speak (measured 2026-11-30: with ~2 s gaps a spoken question never got through).
const GLOBAL_GAP_MS = 3500;
// Trackers re-number objects when the view changes (measured: "person ahead" repeated every 2 s), so also
// remember WHAT was said WHERE and stay quiet about that combination for a while.
const SAME_NEWS_MS = { danger: 5000, steer: 7000, info: 9000 };
// After this long with nothing near the walking path, say so: silence alone doesn't tell a blind walker it's clear.
const ALL_CLEAR_MS = 12000;

// COCO classes worth telling a walking person about -> spoken kind
const WATCH = {
  person: "person", bicycle: "bike", motorcycle: "bike", car: "car", bus: "bus", truck: "truck",
  dog: "dog", cow: "cow", horse: "animal", sheep: "animal", cat: "animal",
  chair: "obstacle", bench: "obstacle", "potted plant": "obstacle", "fire hydrant": "obstacle",
  "dining table": "obstacle", suitcase: "obstacle", motorbike: "bike",
};
const VEHICLES = new Set(["car", "bike", "bus", "truck"]);

const T = {
  label: {
    person: { en: "Person", hi: "कोई व्यक्ति", kn: "ಒಬ್ಬರು" },
    bike: { en: "Bike", hi: "बाइक", kn: "ಬೈಕ್" },
    car: { en: "Car", hi: "गाड़ी", kn: "ಕಾರು" },
    bus: { en: "Bus", hi: "बस", kn: "ಬಸ್" },
    truck: { en: "Truck", hi: "ट्रक", kn: "ಲಾರಿ" },
    dog: { en: "Dog", hi: "कुत्ता", kn: "ನಾಯಿ" },
    cow: { en: "Cow", hi: "गाय", kn: "ಹಸು" },
    animal: { en: "Animal", hi: "जानवर", kn: "ಪ್ರಾಣಿ" },
    obstacle: { en: "Something", hi: "कुछ रखा है", kn: "ಏನೋ ಇದೆ" },
  },
  zone: {
    ahead: { en: "ahead", hi: "सामने", kn: "ಮುಂದೆ" },
    left: { en: "on your left", hi: "आपके बाएँ", kn: "ನಿಮ್ಮ ಎಡಕ್ಕೆ" },
    right: { en: "on your right", hi: "आपके दाएँ", kn: "ನಿಮ್ಮ ಬಲಕ್ಕೆ" },
  },
  dir: { left: { en: "left", hi: "बाएँ", kn: "ಎಡಕ್ಕೆ" }, right: { en: "right", hi: "दाएँ", kn: "ಬಲಕ್ಕೆ" } },
  coming: { en: "Careful, {L} coming {Z}.", hi: "ध्यान दें, {Z} {L}, आ रहा है।", kn: "ಗಮನಿಸಿ, {Z} {L} ಬರುತ್ತಿದೆ." },
  close: { en: "Stop. {L} very close {Z}.", hi: "रुकिए, {Z} {L} बहुत पास है।", kn: "ನಿಲ್ಲಿ, {Z} {L} ತುಂಬಾ ಹತ್ತಿರ ಇದೆ." },
  steer: { en: "{L} ahead, move a bit {D}.", hi: "सामने {L}, थोड़ा {D} चलिए।", kn: "ಮುಂದೆ {L}, ಸ್ವಲ್ಪ {D} ಸರಿಯಿರಿ." },
  info: { en: "{L} {Z}.", hi: "{Z} {L}।", kn: "{Z} {L}." },
  clear: { en: "Path ahead is clear, keep walking.", hi: "आगे रास्ता साफ़ है, चलते रहिए।", kn: "ಮುಂದೆ ದಾರಿ ಖಾಲಿ ಇದೆ, ನಡೆಯುತ್ತಾ ಇರಿ." },
};
const fill = (tpl, lang, v) => {
  // English labels are lowercase inside a sentence ("Careful, car coming") and capitalised at its start.
  const L = lang === "en" ? (v.L ?? "").toLowerCase() : v.L ?? "";
  const out = tpl[lang].replace("{L}", L).replace("{Z}", v.Z ?? "").replace("{D}", v.D ?? "");
  return out.charAt(0).toUpperCase() + out.slice(1);
};

let detector = null;
let loading = null;
let run = null; // the active session, null when stopped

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
 * start({ video, canvas, mirrored, lang, speak(text, urgent), buzz(pattern), sceneTick(objectsSummary) })
 * sceneTick returns a Promise of a spoken instruction ("" = nothing new) or throws with a readable message.
 */
async function start(opts) {
  stop();
  const session = { ...opts, saidAt: new Map(), tracks: [], nextId: 1, lastAlertAt: 0, lastScene: 0, sceneBusy: false, lastSceneText: "", timer: null, fps: 0, frames: 0, t0: performance.now(), lastSummary: "" };
  run = session;
  await loadDetector();
  if (run !== session) return; // stopped while loading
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
  return run ? { running: true, fps: run.fps, tracks: run.tracks.length, summary: run.lastSummary, loaded: !!detector }
             : { running: false, loaded: !!detector };
}

function tick(s) {
  const v = s.video;
  if (!v.videoWidth || v.readyState < 2) return;
  const now = performance.now();
  let result;
  try {
    result = detector.detectForVideo(v, now);
  } catch (e) {
    console.error("Netra guide: detection failed", e);
    return;
  }
  s.frames++;
  if (now - s.t0 > 2000) { s.fps = Math.round((s.frames * 1000) / (now - s.t0)); s.frames = 0; s.t0 = now; }

  const W = v.videoWidth, H = v.videoHeight;
  const seen = [];
  for (const d of result.detections || []) {
    const cat = d.categories?.[0];
    const kind = cat && WATCH[cat.categoryName];
    if (!kind || !d.boundingBox) continue;
    const b = d.boundingBox;
    let cx = (b.originX + b.width / 2) / W;
    if (s.mirrored) cx = 1 - cx; // webcam faces the user: image left is their right
    const h = b.height / H;
    // A webcam facing the user always sees the user: a big person in the middle of the frame is them.
    if (s.mirrored && kind === "person" && h > 0.4 && Math.abs(cx - 0.5) < 0.3) continue;
    seen.push({ kind, name: cat.categoryName, score: cat.score, box: b, cx, h, area: (b.width * b.height) / (W * H) });
  }
  updateTracks(s, seen, now);
  draw(s, W, H);
  if (s.pendingScene && !s.isSpeaking() && !s.userBusy()) {
    const { text, until } = s.pendingScene;
    s.pendingScene = null;
    if (now < until) { s.lastSceneText = text; s.lastAlertAt = now; s.speak(text, false); }
  }
  decide(s, now);
  maybeScene(s, now);
}

function zoneOf(cx) { return cx < 0.35 ? "left" : cx > 0.65 ? "right" : "ahead"; }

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
      Object.assign(best, o, { lastSeen: now });
      best.hist.push({ t: now, area: o.area });
      while (best.hist.length && now - best.hist[0].t > 1500) best.hist.shift();
    } else {
      s.tracks.push({ ...o, id: s.nextId++, firstSeen: now, lastSeen: now, hist: [{ t: now, area: o.area }], toldAt: 0 });
    }
  }
  s.tracks = s.tracks.filter((t) => now - t.lastSeen < 800);
  for (const t of s.tracks) {
    const old = t.hist[0];
    t.zone = zoneOf(t.cx);
    t.close = t.h > 0.5 || t.area > 0.2;
    // getting clearly bigger over ~1 s = coming towards the camera
    t.approaching = now - old.t > 600 && t.area > 0.015 && t.area / Math.max(old.area, 1e-4) > 1.3;
    t.stable = now - t.firstSeen > 300; // ignore one-frame flickers
  }
  s.lastSummary = s.tracks.filter((t) => t.stable).map((t) =>
    `${t.kind} ${t.zone}${t.close ? " close" : ""}${t.approaching ? " approaching" : ""}`).join("; ");
}

function fresh(s, now, kind, t) {
  const key = `${kind}:${t.kind}:${t.zone}`;
  return now - (s.saidAt.get(key) ?? -1e9) > SAME_NEWS_MS[kind];
}
function told(s, now, kind, t) {
  t.toldAt = now; s.lastAlertAt = now;
  s.saidAt.set(`${kind}:${t.kind}:${t.zone}`, now);
}

function decide(s, now) {
  const lang = s.lang();
  const ready = s.tracks.filter((t) => t.stable && now - t.toldAt > TRACK_COOLDOWN_MS);
  const L = (t) => T.label[t.kind][lang], Z = (t) => T.zone[t.zone][lang];

  // 1. vehicles coming or very close: urgent, interrupts anything else
  const danger = ready.filter((t) => VEHICLES.has(t.kind) && (t.approaching || t.close) && fresh(s, now, "danger", t))
    .sort((a, b) => b.area - a.area)[0];
  if (danger) {
    told(s, now, "danger", danger);
    s.buzz([200, 80, 200]);
    s.speak(fill(danger.close ? T.close : T.coming, lang, { L: L(danger), Z: Z(danger) }), true);
    return;
  }
  if (now - s.lastAlertAt < GLOBAL_GAP_MS || s.userBusy()) return;

  // 2. something close in the walking path: tell them which way to step (towards the emptier side)
  const blocker = ready.filter((t) => t.zone === "ahead" && (t.close || t.h > 0.35) && fresh(s, now, "steer", t)).sort((a, b) => b.area - a.area)[0];
  if (blocker) {
    const busy = (side) => s.tracks.filter((t) => t.zone === side).reduce((n, t) => n + t.area, 0);
    const side = busy("left") <= busy("right") ? "left" : "right";
    told(s, now, "steer", blocker);
    s.buzz([60]);
    s.speak(fill(T.steer, lang, { L: L(blocker), D: T.dir[side][lang] }), false);
    return;
  }

  // 4 (checked last). Nothing close in the path for a while: reassure them it's clear.
  const pathBusy = s.tracks.some((t) => t.stable && t.zone === "ahead" && (t.close || t.approaching || t.h > 0.3));
  if (!pathBusy && now - s.lastAlertAt > ALL_CLEAR_MS && now - (s.lastClearAt ?? 0) > ALL_CLEAR_MS && !s.isSpeaking()) {
    s.lastClearAt = now;
    s.lastAlertAt = now;
    s.speak(T.clear[lang], false);
    return;
  }

  // 3. something new ahead or approaching from a side: one short heads-up
  // People at the sides are normal on a footpath (measured: "person on your right" every few seconds was noise):
  // mention people only in the walking path; vehicles from any side when they come closer.
  const info = ready.filter((t) => (t.zone === "ahead" || (t.approaching && VEHICLES.has(t.kind))) && fresh(s, now, "info", t))
    .sort((a, b) => b.area - a.area)[0];
  // only things near enough to matter (or coming closer); far-away people and cars are just noise
  if (info && (info.approaching || info.h > 0.25) && (VEHICLES.has(info.kind) || info.kind === "person" || info.h > 0.3)) {
    told(s, now, "info", info);
    s.speak(fill(T.info, lang, { L: L(info), Z: Z(info) }), false);
  }
}

async function maybeScene(s, now) {
  if (s.sceneBusy || now - s.lastScene < SCENE_EVERY_MS || now - s.lastAlertAt < GLOBAL_GAP_MS || s.isSpeaking() || s.userBusy()) return;
  s.sceneBusy = true; s.lastScene = now;
  try {
    const text = (await s.sceneTick(s.lastSummary)).trim();
    if (run === s && text && text !== s.lastSceneText) {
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
    const hot = VEHICLES.has(t.kind) && (t.approaching || t.close);
    ctx.strokeStyle = hot ? "#ff3d2e" : t.close ? "#e9a28a" : "#e6e5e0";
    const x = ox + t.box.originX * k, y = oy + t.box.originY * k, w = t.box.width * k, h = t.box.height * k;
    ctx.strokeRect(x, y, w, h);
    const label = `${t.name}${t.approaching ? " ↗" : ""}`;
    ctx.fillStyle = ctx.strokeStyle;
    const tw = ctx.measureText(label).width + 10;
    ctx.fillRect(x, Math.max(0, y - 20), tw, 20);
    ctx.fillStyle = "#0b0b0b";
    // the canvas is mirrored with the video for webcams; un-mirror the text so it stays readable
    if (s.mirrored) { ctx.save(); ctx.scale(-1, 1); ctx.fillText(label, -(x + tw) + 5, Math.max(14, y - 5)); ctx.restore(); }
    else ctx.fillText(label, x + 5, Math.max(14, y - 5));
  }
}

window.NetraGuide = { start, stop, status, loadDetector };
window.dispatchEvent(new Event("netra-guide-ready"));

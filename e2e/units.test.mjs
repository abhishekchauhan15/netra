// Pure logic, no browser: obstacle finding from a synthetic depth picture.
import { test } from "node:test";
import assert from "node:assert/strict";
import { chooseSide, findObstacles } from "../frontend/obstacles.js";
import { Trip } from "../frontend/nav.js";
import { News, Tips, believable } from "../frontend/news.js";
import { iou, reconcile, SERVER_FRESH_MS } from "../frontend/reconcile.js";

const W = 252, H = 448, VFOV = 62, CAM = 1.3;
/** Flat ground seen from chest height, plus upright boxes {x0,x1 (m, sideways), d, top, bottom (m above ground)}. */
function scene(boxes = [], pitch = 0, s = 7, t = 0.4) {
  const f = H / 2 / Math.tan((VFOV * Math.PI) / 360), c = Math.cos((pitch * Math.PI) / 180), n = Math.sin((pitch * Math.PI) / 180);
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const g = ((y - H / 2) / f) * c + n;
    let inv = Math.max(g / CAM, 0.02);
    for (const b of boxes) {
      const side = (b.d * (x - W / 2)) / f, up = CAM - b.d * g;
      if (side >= b.x0 && side <= b.x1 && up >= b.bottom && up <= b.top) inv = Math.max(inv, 1 / b.d);
    }
    out[y * W + x] = s * inv + t;
  }
  return out;
}
const find = (boxes, pitch = 0, told = pitch) => findObstacles(scene(boxes, pitch), W, H, { vfovDeg: VFOV, pitchDeg: told, heightM: CAM });
const near = (a, b, tol = 0.25) => assert.ok(Math.abs(a - b) < tol, `${a} should be about ${b}`);

test("open ground is clear", () => assert.equal(find([]).ahead, null));
test("a pole in the lane is found at its distance, and the empty side is open", () => {
  const r = find([{ x0: -0.1, x1: 0.1, d: 2, bottom: 0, top: 3 }, { x0: 0.5, x1: 1.4, d: 3, bottom: 0, top: 2 }]);
  near(r.ahead.d, 2); assert.equal(r.left, Infinity); near(r.right, 3);
});
test("a pole beside the lane is not an obstacle", () => assert.equal(find([{ x0: 0.7, x1: 0.9, d: 2, bottom: 0, top: 3 }]).ahead, null));
test("a branch at head height is found; a sign well above the head is not", () => {
  near(find([{ x0: -0.5, x1: 0.5, d: 1.5, bottom: 1.5, top: 1.9 }]).ahead.d, 1.5);
  assert.equal(find([{ x0: -0.5, x1: 0.5, d: 2.5, bottom: 2.3, top: 3 }]).ahead, null);
});
test("a tilted phone still measures right when the tilt is known", () => {
  assert.equal(find([], 20).ahead, null);
  near(find([{ x0: -0.1, x1: 0.1, d: 2, bottom: 0, top: 3 }], 20).ahead.d, 2);
});
test("a flat wall filling the view gives 'no ground', never 'clear'", () => {
  const r = findObstacles(new Float32Array(W * H).fill(5), W, H, { vfovDeg: VFOV, heightM: CAM });
  assert.equal(r.ok, false);
});

// ---------------------------------------------------------------- directions: a made-up street grid, in metres
const at = (x, y) => [12 + y / 111194.93, 77 + x / (111194.93 * Math.cos((12 * Math.PI) / 180))];
const step = (type, modifier, name, distance) => ({ type, modifier, name, distance });
// north 200, right (east) 10, left (north) 150, left (west) 100
const grid = {
  line: [at(0, 0), at(0, 200), at(10, 200), at(10, 350), at(-90, 350)],
  steps: [step("depart", "", "", 200), step("turn", "right", "", 10), step("turn", "left", "MG Road", 150), step("end of road", "left", "ಕನ್ನಡ ರಸ್ತೆ", 100), step("arrive", "left", "", 0)],
};
/** Walk through the points at 1.2 m/s, one GPS fix a second, off by up to `noise` metres. */
function walk(trip, points, { noise = 0, heading = null, acc = 8, lang = "en", t0 = 1000 } = {}) {
  const said = []; let t = t0, seed = 1;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 2 * noise;
  for (let i = 1; i < points.length; i++) {
    const [a, b] = [points[i - 1], points[i]], n = Math.max(1, Math.round(Math.hypot(b[0] - a[0], b[1] - a[1]) / 1.2));
    for (let k = 0; k < n; k++, t += 1000) {
      const [lat, lon] = at(a[0] + ((b[0] - a[0]) * k) / n + rnd(), a[1] + ((b[1] - a[1]) * k) / n + rnd());
      const r = trip.update({ lat, lon, acc, heading, t }, lang);
      if (r.say) said.push(r.say);
      if (r.event) { said.push("<" + r.event + ">"); return said; }
    }
  }
  return said;
}
const path = [[0, 0], [0, 200], [10, 200], [10, 350], [-90, 350]];
test("a whole walk: each turn is announced early, then at the spot, once", () => {
  assert.deepEqual(walk(new Trip(grid, "the shop"), path, { heading: 90 }), [
    "To start, turn to your left. Go straight for about 200 metres.",
    "In about 40 metres, turn right, then turn left.",
    "About here, turn right, then turn left.",
    "About here, turn left onto MG Road.",
    "Go straight for about 140 metres.",
    "In about 40 metres, turn left.",
    "About here, turn left.",
    "Go straight for about 90 metres.",
    "You're close to the shop. It should be on your left. Ask me what's around you.", "<arrived>",
  ]);
});
test("GPS that jumps 10 m doesn't repeat, reroute or send them back", () => {
  const said = walk(new Trip(grid, "the shop"), path, { noise: 10, acc: 12 });
  assert.equal(said.at(-1), "<arrived>");
  assert.ok(said.length <= 11 && !said.some((s) => /away from it/.test(s)), said.join(" | "));
  assert.equal(said.filter((s) => s.startsWith("About here")).length, 3, said.join(" | "));
});
test("leaving the route asks for a new one; walking back along it is noticed", () => {
  assert.equal(walk(new Trip(grid, "x"), [[0, 0], [0, 100], [120, 100]]).at(-1), "<reroute>");
  assert.ok(walk(new Trip(grid, "x"), [[0, 0], [0, 100], [0, 40]]).includes("You're going away from it. Turn around."));
});
test("a weak signal is said once and gives no turns", () =>
  assert.deepEqual(walk(new Trip(grid, "x"), path, { acc: 80 }), ["The location signal is weak here, so directions may be late."]));
test("Hindi and Kannada directions have no English left in them", () => {
  for (const lang of ["hi", "kn"]) for (const s of walk(new Trip(grid, "क"), path, { lang, heading: 180 })) assert.ok(s.startsWith("<") || !/[a-z]/i.test(s), s);
});

// ---------------------------------------------------------------- not repeating
/** Play (seconds, distance or null) at 8 looks a second; returns ["12s say stop 1.4", …] */
function hear(dist, seconds, { kind = () => "obstacle", news = new News(), from = 0 } = {}) {
  const out = [];
  for (let i = 0; i < seconds * 8; i++) {
    const sec = from + i / 8, now = sec * 1000, d = dist(sec);
    if (d == null) { news.see([], now); continue; }
    const t = { kind: kind(sec), zone: "ahead", d };
    news.see([t], now);
    const what = news.judge(t, d < 1.5 ? "stop" : "steer", now);
    if (what) out.push(`${what} ${d < 1.5 ? "stop" : "steer"}`);
  }
  return out;
}
test("the iPhone walk: standing near one thing at a jumpy 0.8-1.8 m for 5 minutes is two messages, not fifty", () => {
  const said = hear((s) => 1.3 + 0.5 * Math.sin(s * 1.7), 300, { kind: (s) => (Math.floor(s) % 3 ? "obstacle" : "chair") });
  assert.ok(said.filter((x) => x.startsWith("say")).length <= 2, said.join(", "));
  assert.ok(said.filter((x) => x.startsWith("beep")).length <= 1, said.join(", "));
});
test("walking up to something: steer, stop, beeps while getting closer, then two reminders while still blocked", () =>
  assert.deepEqual(hear((s) => Math.max(0.5, 4 - s), 30), ["say steer", "say stop", "beep stop", "beep stop", "remind stop", "remind stop"]));
test("the next obstacle after passing one is announced; so is the same one after it was gone", () => {
  const heard = hear((s) => (s < 12 ? 1.2 : 4 - (s - 12) * 0.1), 20);
  assert.equal(heard[0], "say stop");
  assert.ok(heard.indexOf("say steer") > 0, heard.join(", "));      // the next one is still announced after the reminders
  // in the way 5 s (Stop + a reminder), gone 15 s, back 10 s (Stop again + its two reminders)
  assert.deepEqual(hear((s) => (s > 5 && s < 20 ? null : 1.2), 30), ["say stop", "remind stop", "say stop", "remind stop", "remind stop"]);
});
test("a second obstacle right behind the first still gets at least a beep", () =>
  assert.deepEqual(hear((s) => (s < 3 ? 1.2 : s < 6 ? 3.5 : 1.2), 8), ["say stop", "beep stop"]));
test("walking tips: no 'go straight', no 'path is clear', no same thing in other words", () => {
  const tips = new Tips();
  for (const t of ["Go straight.", "Go straight, the path is clear.", "सीधे चलिए।", "ನೇರವಾಗಿ ಹೋಗಿ.", ""]) assert.equal(tips.isNews(t, 0), false, t);
  assert.ok(tips.isNews("Screen stand ahead, move slightly right.", 0)); tips.told("Screen stand ahead, move slightly right.", 0);
  assert.equal(tips.isNews("Wall ahead, move slightly right.", 14000), false);
  assert.ok(tips.isNews("Steps down, slow down.", 14000));
  assert.ok(tips.isNews("Screen stand ahead, move slightly right.", 70000));
});

test("side: a thing left of centre is passed on its right (walk log 2026-12-12: chair, told 'move left')", () => {
  const chair = { name: "chair", cx: 0.4, zone: "ahead", area: 0.05 };
  assert.deepEqual(chooseSide(null, [chair], chair), { side: "right", why: "away from it" });
  const table = { name: "table", cx: 0.62, zone: "ahead", area: 0.1 };
  assert.equal(chooseSide(null, [table], table).side, "left");
});

test("side: no evidence gives no side instead of always 'left'", () => {
  const person = { name: "person", cx: 0.5, zone: "ahead", area: 0.1 };
  assert.deepEqual(chooseSide(null, [person], person), { side: "", why: "no side known" });
});

test("side: the depth check's room on each side wins, and both blocked gives no side", () => {
  const wall = { name: "obstacle", cx: 0.5 };
  assert.equal(chooseSide({ left: 0.8, right: Infinity }, [], wall).side, "right");
  assert.equal(chooseSide({ left: 3, right: 1 }, [], wall).side, "left");
  assert.equal(chooseSide({ left: 1, right: 1.1 }, [], wall).side, "");
  // depth beats the thing's position: a chair left of centre with a wall just to its right still goes left
  assert.equal(chooseSide({ left: 2.5, right: 0.9 }, [], { cx: 0.4 }).side, "left");
});

test("side: with nothing else to go on, the side with fewer named things", () => {
  const box = { name: "box", cx: 0.5, zone: "ahead", area: 0.05 };
  const tracks = [box, { zone: "left", area: 0.2 }];
  assert.equal(chooseSide(null, tracks, box).side, "right");
});

test("a vehicle needs a sure, repeated sighting; a chair doesn't (plastic-covered chair called 'motorcycle', 2026-12-12)", () => {
  assert.equal(believable("bike", 0.5, 10), false);   // seen often but unsure
  assert.equal(believable("bike", 0.8, 2), false);    // sure but only a flicker
  assert.equal(believable("bike", 0.65, 3), true);
  assert.equal(believable("car", 0.59, 20), false);
  assert.equal(believable("chair", 0.46, 1), true);   // non-vehicles keep the detector's own 0.45 bar
  assert.equal(believable("obstacle", undefined, undefined), true);   // the depth check's unnamed obstacle
});

test("the Mac renames what the phone misnamed (plastic-covered chair called 'motorcycle', 2026-12-12)", () => {
  const server = { capturedAt: 1000, objects: [{ label: "chair", score: 0.8, box: [0.1, 0.4, 0.5, 0.5] }] };
  const bike = { name: "motorcycle", box: [0.12, 0.38, 0.5, 0.55] };
  assert.deepEqual(reconcile(bike, server, 1200), { name: "chair", verdict: "renamed", from: "motorcycle" });
  // not sure enough to rename: kept, and counted as the same thing
  const unsure = { capturedAt: 1000, objects: [{ label: "chair", score: 0.4, box: [0.1, 0.4, 0.5, 0.5] }] };
  assert.deepEqual(reconcile(bike, unsure, 1200), { name: "motorcycle", verdict: "confirmed" });
});

test("a vehicle the Mac doesn't see on a recent picture is dropped; other things and old answers are kept", () => {
  const server = { capturedAt: 1000, objects: [{ label: "person", score: 0.9, box: [0.7, 0.1, 0.1, 0.3] }] };
  const car = { name: "car", box: [0.1, 0.4, 0.3, 0.3] }, chair = { name: "chair", box: [0.1, 0.4, 0.3, 0.3] };
  assert.equal(reconcile(car, server, 1500).verdict, "vetoed");
  assert.equal(reconcile(car, server, 2000).verdict, "");          // the Mac's picture is too old to dismiss a car
  assert.equal(reconcile(chair, server, 1500).verdict, "");        // the Mac may just miss a chair
  assert.equal(reconcile(car, server, 1000 + SERVER_FRESH_MS + 1).verdict, "");
  assert.equal(reconcile(car, null, 1500).verdict, "");            // no Mac answer: the phone works alone
});

test("box overlap", () => {
  assert.equal(iou([0, 0, 1, 1], [0, 0, 1, 1]), 1);
  assert.equal(iou([0, 0, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]), 0);
  assert.ok(Math.abs(iou([0, 0, 0.5, 1], [0.25, 0, 0.5, 1]) - 1 / 3) < 1e-9);
});

test("an unnamed obstacle off the lane's middle is passed on its far side (walk log 2026-12-12: 'no side known')", () => {
  const r = find([{ x0: -0.4, x1: 0.05, d: 1.5, bottom: 0, top: 1 }]);   // sticks into the lane from the left
  assert.ok(r.ahead && r.ahead.offset < -0.1, `offset ${r.ahead?.offset}`);
  const o = { kind: "obstacle", cx: 0.5 };
  assert.deepEqual(chooseSide({ left: 2.3, right: 2.3, offset: r.ahead.offset }, [], o), { side: "right", why: "away from it" });
  assert.equal(chooseSide({ left: 1.8, right: 2.3, offset: 0 }, [], o).side, "right");                  // 0.5 m more room
  assert.deepEqual(chooseSide({ left: 2.3, right: 2.2, offset: 0 }, [], o), { side: "left", why: "room both sides" });
  assert.equal(chooseSide({ left: 1.4, right: 1.3, offset: 0 }, [], o).side, "");                       // tight both sides
});

test("still blocked after the 'Stop': two short reminders 4 s apart, then beeps", () => {
  const news = new News(), chair = { kind: "chair", zone: "ahead", d: 1.2 };
  news.see([chair], 0);
  assert.equal(news.judge(chair, "stop", 0), "say");
  assert.equal(news.judge(chair, "stop", 2000), "");          // too soon
  news.see([chair], 4000); assert.equal(news.judge(chair, "stop", 4000), "remind");
  news.see([chair], 8000); assert.equal(news.judge(chair, "stop", 8000), "remind");
  news.see([chair], 12000); assert.notEqual(news.judge(chair, "stop", 12000), "remind");
  const closer = { ...chair, d: 0.5 };
  news.see([closer], 12500); assert.equal(news.judge(closer, "stop", 12500), "beep");
});

test("renaming into a household fixture needs 0.75 (the covered chair was a 'sink'/'toilet' at 0.51-0.66)", () => {
  const at = (label, score) => ({ capturedAt: 0, objects: [{ label, score, box: [0.1, 0.4, 0.5, 0.5] }] });
  const thing = { name: "motorcycle", box: [0.1, 0.4, 0.5, 0.5] };
  assert.equal(reconcile(thing, at("toilet", 0.66), 100).verdict, "confirmed");   // not sure enough: kept as one thing
  assert.equal(reconcile(thing, at("toilet", 0.8), 100).name, "toilet");
  assert.equal(reconcile(thing, at("chair", 0.55), 100).name, "chair");
});

// ---------------------------------------------------------------- voice socket (voice-util.js)
import { Batcher, backoffMs, downsampleToInt16, int16ToFloat32, spokenByServer } from "../frontend/voice-util.js";

test("mic frames are downsampled to 16 kHz Int16 with the right length and level", () => {
  const sine = Float32Array.from({ length: 4800 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48000));
  const pcm = downsampleToInt16(sine, 48000, 16000);
  assert.equal(pcm.length, 1600);   // 100 ms
  const peak = Math.max(...pcm.map(Math.abs));
  assert.ok(peak > 0.45 * 0x7fff && peak <= 0.5 * 0x7fff + 1, `peak ${peak}`);
  assert.throws(() => downsampleToInt16(sine, 0, 16000), /bad sample rates/);
});
test("clipping input stays within Int16", () => {
  const loud = new Float32Array(480).fill(3);
  assert.equal(Math.max(...downsampleToInt16(loud, 48000)), 0x7fff);
  assert.equal(Math.min(...downsampleToInt16(loud.map((x) => -x), 48000)), -0x8000);
});
test("server PCM16 becomes floats in -1..1, odd trailing byte ignored", () => {
  const bytes = new Int16Array([0, 0x7fff, -0x8000, 16384]);
  const f = int16ToFloat32(bytes.buffer);
  assert.deepEqual([...f].map((x) => +x.toFixed(3)), [0, 1, -1, 0.5]);
  assert.equal(int16ToFloat32(new Uint8Array(5).buffer).length, 2);
});
test("the batcher hands out about 100 ms chunks and keeps the remainder", () => {
  const b = new Batcher(16000, 100);
  assert.equal(b.push(new Int16Array(1000)), null);
  const chunk = b.push(new Int16Array(700).fill(7));
  assert.equal(chunk.length, 1700);
  assert.equal(chunk[1000], 7);
  assert.equal(b.take(), null);
});
test("the server speaks an answer only when it says so and there's a reply", () => {
  assert.equal(spokenByServer({ spoken: true, reply: "Five hundred rupees." }), true);
  assert.equal(spokenByServer({ spoken: true, reply: "", command: "guide_off" }), false);
  assert.equal(spokenByServer({ spoken: false, reply: "hi" }), false);
  assert.equal(spokenByServer({ spoken: true, reply: "x", ignored: true }), false);
});
test("reconnect waits double up to 10 s", () => assert.deepEqual([0, 1, 2, 3, 4, 9].map(backoffMs), [1000, 2000, 4000, 8000, 10000, 10000]));

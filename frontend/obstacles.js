// Turns a depth picture into "is anything in my way?", without knowing what the thing is (poles, walls, branches…).
//
// The model gives closeness with an unknown scale: value = s / metres + t. The ground fixes both: the phone is worn at a
// known height, so how far away each piece of ground should be is known from its row in the picture. Fit s and t on the
// ground, and every other pixel gets a distance and a height above the ground. Pure functions, no browser needed.
export const LANE_HALF_M = 0.4;      // a person plus a little: wider makes everyone who walks past an "obstacle"
const SIDE_M = 1.5;                  // how far out to look when choosing which side to step to
const MIN_HEIGHT_M = 0.25, MAX_HEIGHT_M = 1.95;   // above kerb-sized noise, up to just over head height
const MAX_RANGE_M = 4;               // beyond this the estimate is too rough to act on
const MIN_AREA = 0.004;              // share of the picture an obstacle must cover
const MIN_R2 = 0.9;                  // how straight the ground has to look before distances are trusted

const quantile = (a, q) => a.sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * q))];

/**
 * depth: Float32Array w*h, bigger = closer. opts: { vfovDeg, pitchDeg (camera tilted down = +), heightM }
 * Returns { ok: false, why } when the ground can't be found, else
 * { ok: true, r2, ahead: { d, area, offset } | null, left: m, right: m }  (left/right = nearest thing to each side, or Infinity;
 *   offset = where the nearest part of the obstacle sits across the walking lane, metres, - = left)
 */
export function findObstacles(depth, w, h, { vfovDeg, pitchDeg = 0, heightM }) {
  const f = h / 2 / Math.tan((vfovDeg * Math.PI) / 360);
  const cos = Math.cos((pitchDeg * Math.PI) / 180), sin = Math.sin((pitchDeg * Math.PI) / 180);
  const drop = (y) => ((y - h / 2) / f) * cos + sin;      // metres down per metre forward, for the ray through row y

  // 1. Ground: per row, a low value across the middle (things standing on the ground are closer, so higher).
  const rows = [];
  for (let y = Math.floor(h * 0.5); y < h; y += 2) {
    const g = drop(y);
    if (g < 0.1) continue;                                // ground further than ~13 m says little
    const line = [];
    for (let x = Math.floor(w * 0.15); x < w * 0.85; x += 3) line.push(depth[y * w + x]);
    rows.push({ inv: g / heightM, v: quantile(line, 0.3) });
  }
  if (rows.length < 12) return { ok: false, why: "ground not in view" };
  let use = rows, fit = null;
  for (let i = 0; i < 4; i++) {
    fit = line(use);
    const keep = use.filter((r) => r.v - (fit.s * r.inv + fit.t) < 1.5 * fit.sd);   // drop rows an object covers
    if (keep.length < rows.length * 0.4 || keep.length === use.length) break;
    use = keep;
  }
  if (!(fit.s > 0) || fit.r2 < MIN_R2) return { ok: false, why: "no clear ground", r2: fit.r2 };

  // 2. Everything standing on it, inside the walking lane.
  const lane = [], laneOut = [], side = { left: [], right: [] };
  let counted = 0;
  for (let y = 0; y < h; y += 2) {
    const g = drop(y);
    for (let x = 0; x < w; x += 2) {
      counted++;
      const inv = (depth[y * w + x] - fit.t) / fit.s;
      if (inv < 1 / MAX_RANGE_M) continue;
      const d = 1 / inv, up = heightM - d * g, out = (d * (x - w / 2)) / f;
      if (up < MIN_HEIGHT_M || up > MAX_HEIGHT_M) continue;
      if (Math.abs(out) <= LANE_HALF_M) { lane.push(d); laneOut.push([d, out]); }
      else if (Math.abs(out) <= SIDE_M) side[out < 0 ? "left" : "right"].push(d);
    }
  }
  const nearest = (list) => (list.length / counted < MIN_AREA ? Infinity : quantile(list, 0.2));
  const d = nearest(lane);
  // Where the nearest part of it sits across the lane (metres, - = left): step away from that side.
  const front = laneOut.filter(([pd]) => pd <= d + 0.5).map(([, o]) => o);
  const offset = front.length ? quantile(front, 0.5) : 0;
  return { ok: true, r2: fit.r2, ahead: d === Infinity ? null : { d, area: lane.length / counted, offset },
           left: nearest(side.left), right: nearest(side.right) };
}

function line(rows) {
  const n = rows.length, mx = rows.reduce((a, r) => a + r.inv, 0) / n, my = rows.reduce((a, r) => a + r.v, 0) / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (const r of rows) { sxx += (r.inv - mx) ** 2; sxy += (r.inv - mx) * (r.v - my); syy += (r.v - my) ** 2; }
  const s = sxy / sxx, t = my - s * mx;
  const sse = rows.reduce((a, r) => a + (r.v - s * r.inv - t) ** 2, 0);
  return { s, t, r2: syy ? 1 - sse / syy : 0, sd: Math.sqrt(sse / n) || 1e-6 };
}

const BOTH_BLOCKED_M = 1.2;          // something this close on both sides: no side to step to
const ROOM_DIFF_M = 0.3;             // the depth check must see this much more room on one side to pick it
const BOTH_CLEAR_M = 1.5;            // this much room on both sides: either way is safe, take the roomier one
const OFFSET_M = 0.1;                // an obstacle this far off the lane's middle is passed on its far side
const OFF_CENTRE = 0.05;             // share of the picture width the thing's centre must be off the middle

/**
 * Which way to step around `thing` (a track: { cx: 0..1 across the picture }).
 * obstacle: the depth check's { left, right, offset } (metres to the nearest thing each side; offset = where the
 *   obstacle sits across the lane, - = left), or null when it has no answer.
 * tracks: named things in view ({ zone: "left" | "ahead" | "right", area }).
 * Returns { side: "left" | "right" | "", why }. "" means it isn't known: no guess, a wrong side walks them into it.
 */
export function chooseSide(obstacle, tracks, thing) {
  const o = obstacle;
  if (o && o.left < BOTH_BLOCKED_M && o.right < BOTH_BLOCKED_M) return { side: "", why: "both sides blocked" };
  if (o && Math.abs(Math.min(o.left, 4) - Math.min(o.right, 4)) > ROOM_DIFF_M) {
    return { side: o.left > o.right ? "left" : "right", why: "more room on that side" };
  }
  // Go round the far side of the thing itself: a chair left of centre is passed on its right.
  const off = (thing?.cx ?? 0.5) - 0.5;
  if (thing?.kind !== "obstacle" && Math.abs(off) > OFF_CENTRE) return { side: off < 0 ? "right" : "left", why: "away from it" };
  // An unnamed obstacle: the depth check knows where it sits in the lane (2026-12-12: "no side known" for every one).
  if (o && Number.isFinite(o.offset) && Math.abs(o.offset) > OFFSET_M) return { side: o.offset < 0 ? "right" : "left", why: "away from it" };
  const busy = (side) => tracks.filter((t) => t.zone === side).reduce((n, t) => n + t.area, 0);
  const l = busy("left"), r = busy("right");
  if (l !== r) return { side: l < r ? "left" : "right", why: "fewer things that side" };
  if (o && Math.min(o.left, o.right) >= BOTH_CLEAR_M) return { side: o.left >= o.right ? "left" : "right", why: "room both sides" };
  return { side: "", why: "no side known" };
}

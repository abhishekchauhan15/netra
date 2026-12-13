// Matches the phone's own detections with the Mac's bigger detector (D-FINE small by default, backend/app/detector.py).
// The phone's small model is fast but misnames things (a plastic-covered office chair as "motorcycle", 2026-12-12);
// the Mac's answer comes a few hundred milliseconds later and fixes the names. Pure functions, no browser needed.

export const SERVER_FRESH_MS = 1500;   // older than this, the Mac's picture no longer shows what the phone sees
export const VETO_FRESH_MS = 800;      // a vehicle is only dismissed on a recent picture: a fast one may just have arrived
export const MATCH_IOU = 0.3;          // boxes overlapping this much are the same thing
export const RENAME_SCORE = 0.5;       // the Mac must be this sure to rename (its scores are sigmoid, not inflated)
// Indoors the Mac's models took a plastic-covered office chair for a "sink" or "toilet" at 0.51-0.66 (2026-12-12):
// renaming something into a household fixture needs more certainty.
export const FIXTURE_SCORE = 0.75;
const FIXTURES = new Set(["toilet", "sink", "bed", "refrigerator", "oven", "microwave", "tv"]);
const VEHICLE_NAMES = new Set(["bicycle", "motorcycle", "car", "bus", "truck"]);

/** Overlap of two boxes [x, y, w, h] (shares of the picture), 0..1. */
export function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * What to call one phone detection, given the Mac's latest answer.
 * det: { name (COCO name, e.g. "motorcycle"), box: [x, y, w, h] shares }
 * server: { capturedAt (ms, when the picture was taken), objects: [{ label, score, box }] } or null
 * Returns { name, verdict }: verdict "renamed" | "confirmed" | "vetoed" (drop it) | "" (no recent answer: unchanged).
 */
export function reconcile(det, server, now) {
  if (!server || now - server.capturedAt > SERVER_FRESH_MS) return { name: det.name, verdict: "" };
  let best = null, bestIou = MATCH_IOU;
  for (const o of server.objects) {
    const v = iou(det.box, o.box);
    if (v >= bestIou) { best = o; bestIou = v; }
  }
  if (best) {
    const needed = FIXTURES.has(best.label) ? FIXTURE_SCORE : RENAME_SCORE;
    if (best.label !== det.name && best.score >= needed) return { name: best.label, verdict: "renamed", from: det.name };
    return { name: det.name, verdict: "confirmed" };
  }
  // A "vehicle" the Mac doesn't see on a recent picture is a misreading; anything else stays (the Mac may just miss it).
  if (VEHICLE_NAMES.has(det.name) && now - server.capturedAt <= VETO_FRESH_MS) return { name: det.name, verdict: "vetoed" };
  return { name: det.name, verdict: "" };
}

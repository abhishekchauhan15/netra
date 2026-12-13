// Decides whether something is still news. Feedback from the first iPhone walk (2026-12-11): the same obstacle was announced
// every 5-7 s. Now each thing in the way is said at most twice (once to steer around it, once at "Stop"). After that there is
// only a short beep, and only if they get clearly closer to it. It counts as new again when it has gone, or another one
// turns up further on.

const GONE_MS = { vehicle: 4000, other: 10000 };    // not seen for this long = it has gone
const GAP_MS = { vehicle: 4000, other: 10000 };     // a new one of the same sort, this soon after the last words: beep only
const CLOSER = 0.65;                                // "clearly closer" = 35% nearer than when it was last announced
// Still blocked after the "Stop": a short reminder ("Move right.") this often, this many times, then beeps only.
// (2026-12-12: indoors one "Stop" was followed by beeps nobody noticed while chairs stayed in the way.)
const REMIND_MS = 4000, REMINDS = 2;
const PASSED_M = 1.5, PASSED_MS = 2000;             // the nearest one is suddenly this much further: the last was passed

const VEHICLES = new Set(["car", "bike", "bus", "truck"]), ANIMALS = new Set(["dog", "cow", "horse", "sheep", "cat"]);
/** A chair the detector sees only now and then is the same "obstacle" the depth model sees: they share one story. */
// A vehicle sets off "Stop" and "coming" warnings, so it needs more proof than a chair: a plastic-covered office chair
// was called "motorcycle" for a moment indoors (2026-12-12; on a still photo of it the model's best guess was 27%).
export const VEHICLE_MIN_SCORE = 0.6, VEHICLE_MIN_HITS = 3;
/** Whether a tracked `kind` is sure enough to act on: score = its smoothed confidence 0..1, hits = frames it was seen in. */
export const believable = (kind, score, hits) => !VEHICLES.has(kind) || (score >= VEHICLE_MIN_SCORE && hits >= VEHICLE_MIN_HITS);
export const groupOf = (kind) => (VEHICLES.has(kind) ? "vehicle" : ANIMALS.has(kind) ? "animal" : kind === "person" ? "person" : "still");

export class News {
  constructor() { this.stories = new Map(); }

  /** Call for every look with everything in view: [{ kind, zone, d }]. */
  see(things, now) {
    const nearest = new Map();
    for (const t of things) {
      const key = groupOf(t.kind) + ":" + t.zone;
      if (!nearest.has(key) || t.d < nearest.get(key)) nearest.set(key, t.d);
    }
    for (const [key, d] of nearest) {
      const gone = GONE_MS[key.startsWith("vehicle") ? "vehicle" : "other"];
      let st = this.stories.get(key);
      if (!st || now - st.seen > gone) this.stories.set(key, (st = this.fresh(st, now)));
      st.seen = now;
      if (st.told && d > st.d + PASSED_M) {
        st.furtherSince ||= now;
        if (now - st.furtherSince > PASSED_MS) this.stories.set(key, this.fresh(st, now));
      } else st.furtherSince = 0;
    }
  }
  fresh(old, now) { return { seen: now, told: 0, reminded: 0, stopped: false, d: Infinity, beepD: Infinity, at: old?.at ?? -Infinity, furtherSince: 0 }; }

  /** level: "stop" (danger) or "steer". Returns "say", "remind" (short cue: still in the way), "beep" or "" and remembers it. */
  judge(t, level, now) {
    const key = groupOf(t.kind) + ":" + t.zone, vehicle = key.startsWith("vehicle");
    const st = this.stories.get(key);
    if (!st) return "";
    const soon = now - st.at < GAP_MS[vehicle ? "vehicle" : "other"];
    const first = !st.told && !soon;
    const worse = st.told > 0 && level === "stop" && !st.stopped;   // "chair ahead, 3 metres" was said; now it's "Stop"
    if (first || worse) {
      st.told++; st.stopped ||= level === "stop"; st.d = st.beepD = t.d; st.at = now;
      return "say";
    }
    if (level === "stop" && st.told && st.reminded < REMINDS && now - st.at >= REMIND_MS && t.d <= st.d + 0.5) {
      st.reminded++; st.at = now; st.beepD = Math.min(st.beepD, t.d);
      return "remind";
    }
    if (level === "stop" && t.d < st.beepD * CLOSER) { st.beepD = t.d; return "beep"; }
    return "";
  }
}

/** A walking tip that adds nothing ("Go straight."), claims too much ("the path is clear"), or was said lately in other words. */
const EMPTY_TIP = /^\W*((please )?(keep|continue|go|walk|head|move)( going| walking| moving)? (straight|forward|ahead)( ahead| on)?|keep going|continue)\W*$|path is clear|way is clear|^\W*(सीधे|सीधा) (चलिए|चलते रहिए|जाइए|चलें|जाएँ)\W*$|रास्ता साफ|^\W*(ನೇರವಾಗಿ|ನೇರ) (ಹೋಗಿ|ನಡೆಯಿರಿ)\W*$|ದಾರಿ ಸ್ಪಷ್ಟ/iu;
const SAME_TIP_MS = 60000;
const words = (s) => new Set(s.toLowerCase().match(/[\p{L}\p{M}\p{N}]{3,}/gu) || []);
export class Tips {
  constructor() { this.said = []; }
  isNews(text, now) {
    if (!text || EMPTY_TIP.test(text)) return false;
    this.said = this.said.filter((x) => now - x.at < SAME_TIP_MS);
    const w = words(text);
    return !this.said.some((x) => { const v = words(x.text); let n = 0; for (const a of w) if (v.has(a)) n++; return n >= Math.min(w.size, v.size) * 0.5; });
  }
  told(text, now) { this.said.push({ text, at: now }); }
}

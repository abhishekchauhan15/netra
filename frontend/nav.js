// Route following, no browser needed: feed it GPS fixes, it returns what to say. app.js owns the GPS, the voice and the
// network. GPS on a street is often 5-15 m off, so it says "about here", and never says when to cross a road.

const R = 6371000, RAD = Math.PI / 180;
const SOON_M = 40, NOW_M = 12, MERGE_M = 25, ARRIVE_M = 15;
const WEAK_ACC_M = 50, WEAK_MS = 15000, OFF_M = 30, OFF_MS = 8000, BACK_M = 30, REASSURE_MS = 150000;

export function metres(m, lang) {
  if (m >= 950) return { en: "{} kilometres", hi: "{} किलोमीटर", kn: "{} ಕಿಲೋಮೀಟರ್" }[lang].replace("{}", +(m / 1000).toFixed(1));
  return { en: "{} metres", hi: "{} मीटर", kn: "{} ಮೀಟರ್" }[lang].replace("{}", Math.max(10, Math.round(m / 10) * 10));
}
const SAY = {
  left: { en: "turn left", hi: "बाएँ मुड़िए", kn: "ಎಡಕ್ಕೆ ತಿರುಗಿ" },
  right: { en: "turn right", hi: "दाएँ मुड़िए", kn: "ಬಲಕ್ಕೆ ತಿರುಗಿ" },
  "slight left": { en: "keep to the left", hi: "थोड़ा बाएँ चलिए", kn: "ಸ್ವಲ್ಪ ಎಡಕ್ಕೆ ಹೋಗಿ" },
  "slight right": { en: "keep to the right", hi: "थोड़ा दाएँ चलिए", kn: "ಸ್ವಲ್ಪ ಬಲಕ್ಕೆ ಹೋಗಿ" },
  uturn: { en: "turn around", hi: "पीछे मुड़िए", kn: "ಹಿಂದಕ್ಕೆ ತಿರುಗಿ" },
};
const T = {
  soon: { en: (d, t) => `In about ${d}, ${t}.`, hi: (d, t) => `लगभग ${d} में ${t}।`, kn: (d, t) => `ಸುಮಾರು ${d} ನಂತರ ${t}.` },
  now: { en: (t) => `About here, ${t}.`, hi: (t) => `यहीं आसपास ${t}।`, kn: (t) => `ಇಲ್ಲೇ ಹತ್ತಿರ ${t}.` },
  then: { en: ", then ", hi: ", फिर ", kn: ", ನಂತರ " },
  onto: { en: (n) => ` onto ${n}`, hi: () => "", kn: () => "" },   // map names are mostly in English
  straight: { en: (d) => `Go straight for about ${d}.`, hi: (d) => `लगभग ${d} सीधे चलिए।`, kn: (d) => `ಸುಮಾರು ${d} ನೇರ ಹೋಗಿ.` },
  face: {
    left: { en: "To start, turn to your left.", hi: "शुरू करने के लिए अपनी बाईं तरफ़ मुड़िए।", kn: "ಶುರು ಮಾಡಲು ನಿಮ್ಮ ಎಡಕ್ಕೆ ತಿರುಗಿ." },
    right: { en: "To start, turn to your right.", hi: "शुरू करने के लिए अपनी दाईं तरफ़ मुड़िए।", kn: "ಶುರು ಮಾಡಲು ನಿಮ್ಮ ಬಲಕ್ಕೆ ತಿರುಗಿ." },
    back: { en: "To start, turn around.", hi: "शुरू करने के लिए पीछे मुड़िए।", kn: "ಶುರು ಮಾಡಲು ಹಿಂದಕ್ಕೆ ತಿರುಗಿ." },
  },
  wrongWay: { en: "You're going away from it. Turn around.", hi: "आप उल्टी दिशा में जा रहे हैं। पीछे मुड़िए।", kn: "ನೀವು ವಿರುದ್ಧ ದಿಕ್ಕಿನಲ್ಲಿ ಹೋಗ್ತಿದ್ದೀರಿ. ಹಿಂದಕ್ಕೆ ತಿರುಗಿ." },
  weak: { en: "The location signal is weak here, so directions may be late.", hi: "यहाँ लोकेशन सिग्नल कमज़ोर है, रास्ता बताने में देर हो सकती है।", kn: "ಇಲ್ಲಿ ಲೊಕೇಶನ್ ಸಿಗ್ನಲ್ ಕಡಿಮೆ ಇದೆ, ದಾರಿ ಹೇಳೋದು ತಡವಾಗಬಹುದು." },
  left_: { en: (d) => `Keep going, ${d} left.`, hi: (d) => `चलते रहिए, ${d} बाकी है।`, kn: (d) => `ಹೋಗ್ತಾ ಇರಿ, ಇನ್ನು ${d} ಇದೆ.` },
  arrived: {
    en: (n, s) => `You're close to ${n}.${s && ` It should be on your ${s}.`} Ask me what's around you.`,
    hi: (n, s) => `आप ${n} के पास पहुँच गए।${s && ` वह आपकी ${s === "left" ? "बाईं" : "दाईं"} तरफ़ होना चाहिए।`} पूछिए, आसपास क्या है।`,
    kn: (n, s) => `${n} ಹತ್ತಿರ ಬಂದಿದ್ದೀರಿ.${s && ` ಅದು ನಿಮ್ಮ ${s === "left" ? "ಎಡಕ್ಕೆ" : "ಬಲಕ್ಕೆ"} ಇರಬೇಕು.`} ಸುತ್ತ ಏನಿದೆ ಅಂತ ಕೇಳಿ.`,
  },
};
const sideOf = (m) => (/uturn/.test(m) ? "uturn" : SAY[m] ? m : /left/.test(m) ? "left" : /right/.test(m) ? "right" : "");

export class Trip {
  /** route = { line: [[lat, lon]…], steps: [{type, modifier, name, distance}], distance_m } from /api/route */
  constructor(route, name) {
    this.name = name;
    const [lat0, lon0] = route.line[0];
    this.toXY = (lat, lon) => [(lon - lon0) * RAD * R * Math.cos(lat0 * RAD), (lat - lat0) * RAD * R];
    this.pts = route.line.map((p) => this.toXY(...p));
    this.cum = [0];
    for (let i = 1; i < this.pts.length; i++) this.cum.push(this.cum[i - 1] + Math.hypot(this.pts[i][0] - this.pts[i - 1][0], this.pts[i][1] - this.pts[i - 1][1]));
    this.total = this.cum.at(-1);
    const told = route.steps.reduce((n, s) => n + s.distance, 0), scale = told ? this.total / told : 1;
    let at = 0;
    this.turns = [];
    for (const s of route.steps) {
      const side = sideOf(s.modifier);
      if (side && s.type !== "depart" && s.type !== "arrive") this.turns.push({ at: at * scale, side, name: /^[\x20-\x7e]+$/.test(s.name) ? s.name : "" });
      at += s.distance;
    }
    const end = sideOf(route.steps.at(-1)?.modifier || "");
    this.endSide = /left|right/.test(end) ? end.split(" ").at(-1) : "";
    Object.assign(this, { along: 0, best: 0, next: 0, soonFor: -1, nowFor: -1, started: false, offSince: 0, weakSince: 0, weakSaid: false, lastSaid: 0, backSaid: -Infinity });
  }

  /** Nearest point of the route; looks around the last position first, so a route passing twice doesn't jump ahead. */
  locate(x, y) {
    const search = (from, to) => {
      let hit = { off: Infinity, along: 0 };
      for (let i = 1; i < this.pts.length; i++) {
        if (this.cum[i] < from || this.cum[i - 1] > to) continue;
        const [ax, ay] = this.pts[i - 1], dx = this.pts[i][0] - ax, dy = this.pts[i][1] - ay, len2 = dx * dx + dy * dy;
        const f = len2 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / len2)) : 0;
        const off = Math.hypot(x - ax - f * dx, y - ay - f * dy);
        if (off < hit.off - 0.01) hit = { off, along: this.cum[i - 1] + f * Math.sqrt(len2) };
      }
      return hit;
    };
    const near = search(this.along - 60, this.along + 120);
    return near.off <= OFF_M ? near : search(0, Infinity);
  }
  /** Compass direction of the route from `along`, in degrees. */
  bearing(along) {
    const at = (d) => {
      let i = 1;
      while (i < this.cum.length - 1 && this.cum[i] < d) i++;
      const f = Math.min(1, Math.max(0, (d - this.cum[i - 1]) / (this.cum[i] - this.cum[i - 1] || 1)));
      return [0, 1].map((k) => this.pts[i - 1][k] + f * (this.pts[i][k] - this.pts[i - 1][k]));
    };
    const [a, b] = [at(along), at(along + 15)];
    return (Math.atan2(b[0] - a[0], b[1] - a[1]) / RAD + 360) % 360;
  }
  words(i, lang) {
    const t = this.turns[i], after = this.turns[i + 1];
    const merge = after && after.at - t.at < MERGE_M;
    return SAY[t.side][lang] + (t.name && !merge ? T.onto[lang](t.name) : "") + (merge ? T.then[lang] + SAY[after.side][lang] : "");
  }
  straight(lang) { return T.straight[lang](metres((this.turns[this.next]?.at ?? this.total) - this.along, lang)); }
  left(lang) { return T.left_[lang](metres(this.total - this.along, lang)); }
  /** Short English note for the walking-tip model, so its tips don't contradict the route. */
  brief() {
    const t = this.turns[this.next];
    return t ? `${SAY[t.side].en} in about ${metres(Math.max(0, t.at - this.along), "en")}` : `straight on, ${metres(this.total - this.along, "en")} left`;
  }

  /** fix = { lat, lon, acc (m), heading (compass, or null), t (ms) } -> { say, event: "" | "reroute" | "arrived" } */
  update({ lat, lon, acc, heading = null, t }, lang) {
    const out = (say = "", event = "") => { if (say) this.lastSaid = t; return { say, event }; };
    if (acc > WEAK_ACC_M) {
      this.weakSince ||= t;
      if (this.weakSaid || t - this.weakSince < WEAK_MS) return out();
      this.weakSaid = true;
      return out(T.weak[lang]);
    }
    this.weakSince = 0; this.weakSaid = false;

    const { off, along } = this.locate(...this.toXY(lat, lon));
    if (off > Math.max(OFF_M, acc * 1.5)) {
      this.offSince ||= t;
      return t - this.offSince >= OFF_MS ? out("", "reroute") : out();
    }
    this.offSince = 0;
    this.along = along;
    if (this.total - along <= ARRIVE_M) return out(T.arrived[lang](this.name, this.endSide), "arrived");

    if (!this.started) {
      this.started = true;
      this.best = along;
      while (this.turns[this.next] && this.turns[this.next].at < along - 5) this.next++;
      const turn = heading == null ? 0 : ((this.bearing(along) - heading + 540) % 360) - 180;
      const face = Math.abs(turn) <= 35 ? "" : Math.abs(turn) >= 135 ? "back" : turn < 0 ? "left" : "right";
      return out([face && T.face[face][lang], this.straight(lang)].filter(Boolean).join(" "));
    }
    if (along < this.best - BACK_M) {
      if (t - this.backSaid < 20000) return out();
      this.backSaid = t;
      this.best = along + BACK_M / 2;   // say it again only if they keep going back
      return out(T.wrongWay[lang]);
    }
    this.best = Math.max(this.best, along);

    let passed = false;
    while (this.turns[this.next] && along > this.turns[this.next].at + 5) { this.next++; passed = true; }
    const turn = this.turns[this.next], d = turn ? turn.at - along : Infinity;
    if (d <= NOW_M && this.nowFor !== this.next) {
      this.nowFor = this.soonFor = this.next;
      const say = T.now[lang](this.words(this.next, lang));
      const after = this.turns[this.next + 1];
      if (after && after.at - turn.at < MERGE_M) this.soonFor = this.next + 1;   // already said with "then"
      return out(say);
    }
    if (d <= SOON_M && this.soonFor < this.next) { this.soonFor = this.next; return out(T.soon[lang](metres(d, lang), this.words(this.next, lang))); }
    if (passed && Math.min(d, this.total - along) > SOON_M) return out(this.straight(lang));
    if (t - this.lastSaid > REASSURE_MS) return out(this.left(lang));
    return out();
  }
}

if (typeof window !== "undefined") window.NetraNav = { Trip, metres };

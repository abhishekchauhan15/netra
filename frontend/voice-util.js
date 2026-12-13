// Pure pieces of the voice socket (no browser APIs), so they can be unit-tested in Node.
"use strict";

export const IN_RATE = 16000;    // what the phone sends: PCM16 mono
export const OUT_RATE = 24000;   // what the server sends back (Sarvam's rate)

/** Float32 samples at `inRate` -> Int16Array at `outRate`, averaging the samples that fall in each slot (cheap low-pass). */
export function downsampleToInt16(samples, inRate, outRate = IN_RATE) {
  if (!(inRate > 0) || !(outRate > 0)) throw new Error(`voice: bad sample rates ${inRate} -> ${outRate}`);
  const ratio = inRate / outRate, outLen = Math.floor(samples.length / ratio);
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const a = Math.floor(i * ratio), b = Math.min(samples.length, Math.max(a + 1, Math.floor((i + 1) * ratio)));
    let s = 0; for (let j = a; j < b; j++) s += samples[j];
    s = Math.max(-1, Math.min(1, s / (b - a)));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

/** PCM16LE bytes from the server -> Float32 samples in -1..1. */
export function int16ToFloat32(buffer) {
  const n = Math.floor(buffer.byteLength / 2);
  const view = new Int16Array(buffer, 0, n), out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = view[i] / (view[i] < 0 ? 0x8000 : 0x7fff);
  return out;
}

/** Collects Int16 chunks until about `chunkMs` of audio is ready, then hands out one buffer. */
export class Batcher {
  constructor(rate = IN_RATE, chunkMs = 100) { this.rate = rate; this.want = Math.round((rate * chunkMs) / 1000); this.parts = []; this.n = 0; }
  push(int16) { this.parts.push(int16); this.n += int16.length; return this.n >= this.want ? this.take() : null; }
  take() {
    if (!this.n) return null;
    const out = new Int16Array(this.n); let off = 0;
    for (const p of this.parts) { out.set(p, off); off += p.length; }
    this.parts = []; this.n = 0;
    return out;
  }
}

/** Does the server speak this answer itself (audio follows on the socket)? Commands and ignored chatter have no audio. */
export const spokenByServer = (body) => !!body.spoken && !!body.reply && !body.command && !body.ignored;

/** Next reconnect wait: 1 s, 2 s, 4 s ... capped at 10 s. */
export const backoffMs = (attempt) => Math.min(10000, 1000 * 2 ** Math.max(0, attempt));

export const CLOSE_WRONG_CODE = 4401;   // the server's close codes (see backend/app/voice.py)
export const CLOSE_UNAVAILABLE = 4404;

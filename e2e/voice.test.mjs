// Server-speech mode: tap -> our VAD -> 16 kHz WAV -> (fake) STT -> Claude. Chrome's fake mic beeps, which
// is enough "speech" for the VAD. Run: npm test
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";

const PORT = 8766, BASE = `http://127.0.0.1:${PORT}`;
const backend = path.resolve(import.meta.dirname, "../backend");
let server, browser, page;

before(async () => {
  server = spawn("uv", ["run", "--no-sync", "python", "../e2e/fake_server.py", String(PORT), mkdtempSync(path.join(tmpdir(), "netra-v-"))], {
    cwd: backend, env: { ...process.env, PYTHONPATH: backend, FAKE_STT: "1" }, stdio: ["ignore", "ignore", "inherit"], detached: true,
  });
  for (let i = 0; i < 160; i++) {
    if (server.exitCode !== null) throw new Error("test server exited " + server.exitCode);
    try { if ((await fetch(BASE + "/api/health")).ok) break; } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: true,
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required", "--mute-audio"],
  });
  page = await browser.newPage();
  // Silence: speechSynthesis uses the Mac's system voice even in headless Chrome, so the tests stub it.
  await page.evaluateOnNewDocument(() => {
    const fake = { speak(u) { setTimeout(() => u.onend && u.onend(), 50); }, cancel() {}, getVoices: () => [] };
    Object.defineProperty(window, "speechSynthesis", { value: fake, configurable: true });
  });
  await page.goto(BASE + "/app");
  await page.click("#start");
  await page.waitForFunction(() => document.querySelector("#pillSpeech").textContent.includes("hear: sarvam"));
});
after(async () => { await browser?.close(); if (server) process.kill(-server.pid, "SIGTERM"); });

test("tap to talk records a 16 kHz WAV, transcribes, and answers", async () => {
  await page.waitForFunction(() => ["idle", "speaking"].includes(document.querySelector("#ring").dataset.state));
  await page.evaluate(() => { speechSynthesis.cancel(); });
  await page.click("#stage");
  await page.waitForFunction(() => document.querySelector("#ring").dataset.state === "listening");
  await new Promise((r) => setTimeout(r, 2500)); // fake mic beeps = "speech"
  await page.click("#stage"); // second tap = "I'm done"
  await page.waitForFunction(() => document.querySelector("#log .u")?.textContent.includes("idu eshtu rupayi"), { timeout: 20000 });
  const calls = await (await fetch(BASE + "/api/_test/calls")).json();
  const wav = calls.find((c) => c.wav).wav;
  assert.deepEqual({ channels: wav.channels, rate: wav.rate, bits: wav.bits }, { channels: 1, rate: 16000, bits: 16 });
  assert.ok(wav.seconds > 0.3 && wav.seconds <= 12.5, "utterance length " + wav.seconds + "s");
  const ask = calls.find((c) => c.question);
  assert.equal(ask.question, "Netra idu eshtu rupayi");
  assert.equal(ask.has_image, true);
});

// A page whose voice socket is played by the test: window.__ws.onmessage(...) is "the server says", .sent is what the
// phone sent. The page's /api/client-log posts are collected into `logs`.
async function socketPage(logs = []) {
  const health = await (await fetch(BASE + "/api/health")).json();
  const p = await browser.newPage();
  await browser.defaultBrowserContext().overridePermissions(BASE, ["geolocation", "camera", "microphone"]);
  await p.setGeolocation({ latitude: 12.88558, longitude: 77.64733, accuracy: 8 });
  await p.evaluateOnNewDocument(() => {
    const fake = { speak(u) { setTimeout(() => u.onend && u.onend(), 50); }, cancel() {}, getVoices: () => [] };
    Object.defineProperty(window, "speechSynthesis", { value: fake, configurable: true });
    // The server's socket, played by the test: window.__ws.onmessage(...) is "the server says", .sent is what the phone sent.
    class FakeSocket {
      constructor(url) { this.url = url; this.readyState = 0; this.sent = []; window.__ws = this; setTimeout(() => { this.readyState = 1; this.onopen?.(); }, 0); }
      send(d) { if (typeof d === "string") this.sent.push(JSON.parse(d)); }
      close() { this.readyState = 3; }
    }
    Object.assign(FakeSocket, { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 });
    window.WebSocket = FakeSocket;
  });
  await p.setRequestInterception(true);
  p.on("request", (req) => {
    if (req.url() === BASE + "/api/health") return req.respond({ status: 200, contentType: "application/json", body: JSON.stringify({ ...health, voice: true }) });
    if (req.url() === BASE + "/api/client-log") logs.push(JSON.parse(req.postData() || "{}"));
    req.continue();
  });
  await p.goto(BASE + "/app");
  await p.click("#start");
  await p.waitForFunction(() => window.__ws?.readyState === 1 && window.NetraVoice.connected());
  return p;
}

// The streaming path (voice.js) against a stand-in socket: a filler line ("Okay, let me look this up for you.") must keep
// playing when its question's need_location answer arrives, and a new turn must end that, so stale audio can be cut.
test("a filler line plays on through its own question's answers; a new turn lets the next answer cut it", async () => {
  const logs = [];
  const p = await socketPage(logs);
  try {
    const server = (msg) => p.evaluate((m) => window.__ws.onmessage({ data: JSON.stringify(m) }), msg);
    const voiceFor = (seconds) => p.evaluate((s) => window.__ws.onmessage({ data: new Int16Array(Math.round(24000 * s)).fill(600).buffer }), seconds);
    const talking = () => p.evaluate(() => window.NetraVoice.talking());

    await server({ type: "turn", state: "started" });
    await server({ type: "turn", state: "stopped" });
    await server({ type: "progress", text: "Okay, let me look this up for you.", language: "en-IN" });
    await voiceFor(6);
    assert.equal(await talking(), true);
    assert.equal(await p.$eval("#caption", (e) => e.textContent), "Okay, let me look this up for you.");

    // Not spoken, and it isn't a new question: the filler goes on while the phone finds its location and asks again.
    await server({ type: "answer", command: "need_location", precise: true, transcript: "where is the nearest pharmacy", heard_language: "en-IN" });
    assert.equal(await talking(), true, "the need_location answer cut the filler");
    await p.waitForFunction(() => window.__ws.sent.some((m) => m.type === "ask" && m.lat), { timeout: 10000 });
    const ask = await p.evaluate(() => window.__ws.sent.find((m) => m.type === "ask" && m.lat));
    assert.equal(ask.text, "where is the nearest pharmacy");
    assert.ok(Math.abs(Number(ask.lat) - 12.88558) < 1e-4 && ask.skip_commands === true);

    await server({ type: "progress", text: "You're at 60 Feet Road, Singasandra. Let me find the nearest pharmacy.", language: "en-IN" });
    await server({ type: "answer", transcript: "where is the nearest pharmacy", reply: "The nearest pharmacy is Apollo Pharmacy. Do you want to go there?",
      reply_language: "en-IN", status: "answered", intent: "assistant", spoken: true });
    assert.equal(await talking(), true, "the spoken answer cut the filler instead of queueing behind it");
    assert.equal(await p.$eval("#caption", (e) => e.textContent), "The nearest pharmacy is Apollo Pharmacy. Do you want to go there?");

    // A new question: whatever is still playing belongs to the old one, so the next answer cuts it.
    await server({ type: "turn", state: "started" });
    await server({ type: "answer", ignored: true, reason: "no_wake_word", transcript: "street chatter" });
    assert.equal(await talking(), false, "after a new turn the old filler should have been cut");

    await new Promise((r) => setTimeout(r, 300));   // let the client-log posts go out
    const timing = logs.find((l) => l.event === "voice answer timing" && !l.answer_while_talking);
    assert.equal(timing?.first, "progress", "first sound should be logged as the filler: " + JSON.stringify(logs.map((l) => l.event)));
    assert.ok(logs.some((l) => l.event === "voice answer timing" && l.answer_while_talking && l.spoke_end_to_answer_ms >= 0));
  } finally {
    await p.close();
  }
});

// The server reads the phone's mode from the socket's "state" messages. One mode since 2026-12-13: "walk" (on: the walking
// models and the assistant together) from boot; mode_guide / mode_walk keep it on, guide_off pauses, guide_on resumes.
test("the voice socket is told the mode: walk at boot, guide after mode_guide, walk again after an answer's switch_mode, paused after guide_off", async () => {
  const p = await socketPage();
  try {
    const server = (msg) => p.evaluate((m) => window.__ws.onmessage({ data: JSON.stringify(m) }), msg);
    const lastState = (key, want) => p.waitForFunction((k, w) => window.__ws.sent.filter((x) => x.type === "state").at(-1)?.[k] === w, { timeout: 20000 }, key, want);
    const running = () => p.waitForFunction(() => window.NetraGuide.status().running && window.NetraGuide.status().fps > 0, { timeout: 90000 });
    const badge = () => p.$eval("#guideBadgeName", (e) => e.textContent);
    const lit = () => p.evaluate(() => ["modeWalkBtn", "modeGuideBtn"].filter((id) => document.getElementById(id).getAttribute("aria-pressed") === "true"));
    await lastState("mode", "walk");
    await running();

    await server({ type: "answer", command: "mode_guide", transcript: "guide me", heard_language: "en-IN" });
    await lastState("mode", "guide");
    assert.deepEqual(await lit(), ["modeGuideBtn"]);
    assert.equal(await badge(), "Guide mode");
    assert.equal(await p.evaluate(() => window.NetraGuide.status().running), true, "guide mode keeps the detector running");
    await p.waitForFunction(() => [...document.querySelectorAll("#log li")].some((e) => e.textContent.includes("Guide mode. Ask me anything.")));

    // an answer that moves them back (the server's model, or the route "yes"): no extra line, the reply is said
    const modeLines = await p.$$eval("#log li", (els) => els.filter((e) => e.textContent.includes("Walk mode. I'll tell you")).length);
    await server({ type: "answer", reply: "Okay.", reply_language: "en-IN", status: "answered", intent: "chat", spoken: false,
                   switch_mode: "walk", transcript: "help me cross", heard_language: "en-IN" });
    await lastState("mode", "walk");
    assert.deepEqual(await lit(), ["modeWalkBtn"]);
    assert.equal(await p.$$eval("#log li", (els) => els.filter((e) => e.textContent.includes("Walk mode. I'll tell you")).length), modeLines,
      "switch_mode must not say the mode's welcome");

    await server({ type: "answer", command: "mode_shop", transcript: "let's do some shopping", heard_language: "en-IN" });
    await lastState("activity", "shop");
    assert.equal(await badge(), "Shopping");
    await server({ type: "answer", command: "mode_walk", transcript: "I'm going for a walk", heard_language: "en-IN" });
    await lastState("activity", "walk");
    assert.equal(await badge(), "Walk mode");
    const saidBack = () => p.$$eval("#log li", (els) => els.filter((e) => e.textContent.includes("Okay, I'm watching the path.")).length);
    await p.waitForFunction(() => [...document.querySelectorAll("#log li")].some((e) => e.textContent.includes("Okay, I'm watching the path.")));
    const n = await saidBack();
    await server({ type: "answer", command: "mode_walk", transcript: "done shopping", heard_language: "en-IN" });   // already walking
    await p.waitForFunction((k) => [...document.querySelectorAll("#log li")].filter((e) => e.textContent.includes("Okay, I'm watching the path.")).length > k, {}, n);

    await server({ type: "answer", command: "guide_off", transcript: "stop", heard_language: "en-IN" });
    await lastState("mode", "paused");
    await p.waitForFunction(() => !window.NetraGuide.status().running, { timeout: 15000 });
    assert.equal(await p.evaluate(() => document.querySelector("#video").srcObject?.getVideoTracks()[0]?.readyState), "live",
      "pausing must keep the camera on");
    assert.equal(await p.evaluate(() => window.NetraVoice.connected()), true, "pausing must keep the voice socket");

    assert.deepEqual(await lit(), [], "nothing is lit while paused");

    await server({ type: "answer", command: "guide_on", transcript: "start", heard_language: "en-IN" });
    await lastState("mode", "walk");   // the last mode
    await running();
    await server({ type: "answer", command: "guide_off", transcript: "stop", heard_language: "en-IN" });
    await lastState("mode", "paused");
    await server({ type: "answer", command: "mode_guide", transcript: "guide me", heard_language: "en-IN" });   // resumes in guide
    await lastState("mode", "guide");
    await running();
  } finally {
    await p.close();
  }
});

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

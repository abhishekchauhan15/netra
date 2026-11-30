// Real Chrome with a fake camera + mic, real Netra backend, scripted Claude. Run: npm test
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import puppeteer from "puppeteer-core";

const PORT = 8765;
const BASE = `http://127.0.0.1:${PORT}`;
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const backend = path.resolve(import.meta.dirname, "../backend");
let server, browser, page;
const consoleErrors = [];

async function waitForServer() {
  for (let i = 0; i < 160; i++) {
    if (server.exitCode !== null) throw new Error("Netra test server exited with code " + server.exitCode);
    try { if ((await fetch(BASE + "/api/health")).ok) return; } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error("Netra test server didn't start on " + BASE);
}
const calls = async () => (await fetch(BASE + "/api/_test/calls")).json();
async function typeAsk(q) {
  await page.$eval("#typeText", (el, v) => { el.value = v; }, q);
  await page.click("#typeForm button");
}

before(async () => {
  const dataDir = mkdtempSync(path.join(tmpdir(), "netra-e2e-"));
  server = spawn("uv", ["run", "--no-sync", "python", "../e2e/fake_server.py", String(PORT), dataDir], {
    cwd: backend, env: { ...process.env, PYTHONPATH: backend }, stdio: ["ignore", "ignore", "inherit"], detached: true,
  });
  await waitForServer();
  browser = await puppeteer.launch({
    executablePath: CHROME, headless: true,
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required", "--mute-audio"],
  });
  page = await browser.newPage();
  // Silence: speechSynthesis uses the Mac's system voice even in headless Chrome, so the tests stub it.
  await page.evaluateOnNewDocument(() => {
    const fake = { speak(u) { setTimeout(() => u.onend && u.onend(), 50); }, cancel() {}, getVoices: () => [] };
    Object.defineProperty(window, "speechSynthesis", { value: fake, configurable: true });
  });
  page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text()); });
  page.on("pageerror", (e) => consoleErrors.push(String(e)));
  await page.goto(BASE);
});
after(async () => { await browser?.close(); if (server) process.kill(-server.pid, "SIGTERM"); });

test("landing page leads to the app", async () => {
  assert.match(await page.title(), /Netra/);
  await Promise.all([page.waitForNavigation(), page.click("header .cta")]);
  assert.equal(new URL(page.url()).pathname, "/app");
  await page.waitForSelector("#start");
});

test("start screen boots camera and reports backend status", async () => {
  await page.click("#start");
  await page.waitForFunction(() => document.querySelector("#pillVision").textContent.includes("scripted") ||
    document.querySelector("#pillVision").textContent.includes("claude"));
  await page.waitForFunction(() => document.querySelector("#video").videoWidth > 0, { timeout: 5000 });
  assert.match(await page.$eval("#pillSpeech", (e) => e.textContent), /browser/);
});

test("money question sends the camera frame and shows the answer", async () => {
  await typeAsk("idu eshtu rupayi?");
  await page.waitForFunction(() => document.querySelector("#log .a")?.textContent.includes("ಐನೂರು"));
  assert.equal(await page.$eval("#details .v", (e) => e.textContent), "₹500");
  const c = await calls();
  assert.equal(c.at(-1).question, "idu eshtu rupayi?");
  assert.equal(c.at(-1).has_image, true, "the fake camera frame must reach Claude");
});

test("remember a medicine, then recognise it", async () => {
  await typeAsk("yaad rakho ye meri subah ki BP goli hai");
  await page.waitForFunction(() => document.querySelector("#memory li b")?.textContent === "subah ki BP goli");
  assert.ok(await page.$eval("#memory img", (i) => i.src.startsWith("data:image/jpeg")), "thumbnail saved");
  await typeAsk("yeh kaunsi dawai hai?");
  await page.waitForFunction(() => document.querySelector("#memory li.hit"));
  assert.match(await page.$eval("#details", (e) => e.textContent), /Telma 40/);
});

test("needs_reframe guides, then looks again by itself (2 retries)", async () => {
  const n = (await calls()).length;
  await typeAsk("too far bill");
  await page.waitForFunction(async (url, n) => (await (await fetch(url)).json()).length >= n + 3,
    { timeout: 30000, polling: 500 }, BASE + "/api/_test/calls", n);
  await new Promise((r) => setTimeout(r, 6000));
  assert.equal((await calls()).length, n + 3, "exactly one ask + two automatic re-looks");
});

test("forget via the panel removes the item", async () => {
  await page.click("#memory button");
  await page.waitForFunction(() => !document.querySelector("#memory li b"));
});

test("guide mode loads the on-device detector, runs, and switches off", async () => {
  await page.click("#modeGuide");
  await page.waitForFunction(() => window.NetraGuide?.status().running, { timeout: 90000 });
  await page.waitForFunction(() => window.NetraGuide.status().fps > 0, { timeout: 20000 });
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), false);
  await page.click("#modeGuide");
  await page.waitForFunction(() => !window.NetraGuide.status().running);
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), true);
});

test("no console errors", () => {
  assert.deepEqual(consoleErrors, []);
});

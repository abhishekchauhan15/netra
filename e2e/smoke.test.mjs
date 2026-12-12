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
// Questions only: guide mode also sends its own "[GUIDE] …" request every few seconds.
const calls = async () => (await (await fetch(BASE + "/api/_test/calls")).json()).filter((c) => !c.question?.includes("[GUIDE]") && !c.question?.includes("[SHOP]"));
const mode = () => page.$eval("#modeGuide", (e) => e.textContent);
const guiding = () => page.waitForFunction(() => window.NetraGuide?.status().running && window.NetraGuide.status().fps > 0, { timeout: 90000 });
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

test("guide mode starts by itself and is the only mode", async () => {
  await guiding();
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), false);
  assert.equal(await mode(), "Pause guide");
  assert.equal(await page.$("#modeTap"), null);
  assert.equal(await page.$("#modeHands"), null);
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
  for (let i = 0; i < 60 && (await calls()).length < n + 3; i++) await new Promise((r) => setTimeout(r, 500));
  await new Promise((r) => setTimeout(r, 6000));
  assert.equal((await calls()).length, n + 3, "exactly one ask + two automatic re-looks");
});

test("forget via the panel removes the item", async () => {
  await page.click("#memory button");
  await page.waitForFunction(() => !document.querySelector("#memory li b"));
});

test("save a contact, then a tap dials it once; asking something else cancels the call", async () => {
  await typeAsk("save Amma's number 98450 12345");
  await page.waitForFunction(() => document.querySelector("#memory li span")?.textContent === "+919845012345");
  await page.evaluate(() => { window.dialled = []; navigation.addEventListener("navigate", (e) => { window.dialled.push(e.destination.url); e.preventDefault(); }); });
  const idle = () => page.waitForFunction(() => document.querySelector("#ring").dataset.state === "armed");
  const callAmma = async () => {
    await typeAsk("call amma");
    await page.waitForFunction(() => document.querySelector("#caption").textContent === "Tap the screen to call Amma.");
    await idle();
  };
  await callAmma();
  await typeAsk("idu eshtu rupayi?");
  await page.waitForFunction(() => document.querySelector("#log .a").textContent.includes("ಐನೂರು"));
  assert.equal(await page.evaluate(() => state.pendingTap), null);
  await idle();
  await callAmma();
  await page.click("#stage");
  assert.deepEqual(await page.evaluate(() => [window.dialled, state.pendingTap]), [["tel:+919845012345"], null]);
});

const said = (text) => page.waitForFunction((t) => [...document.querySelectorAll("#log li")].some((e) => e.textContent.includes(t)), { timeout: 20000 }, text);

test("a WhatsApp message opens the app on a tap, with the text filled in", async () => {
  await page.evaluate(() => { window.dialled = []; });
  await typeAsk("whatsapp amma");
  await said("Tap the screen to open WhatsApp");
  await page.waitForFunction(() => document.querySelector("#ring").dataset.state === "armed");
  await page.click("#stage");
  assert.deepEqual(await page.evaluate(() => window.dialled), ["whatsapp://send?phone=919845012345&text=I%27ll%20be%20late"]);
});

test("'help' gets a call ready, street chatter doesn't cancel it, 'no' does", async () => {
  await page.evaluate(() => { window.dialled = []; });
  await typeAsk("Help!");
  await said("Emergency. Tap the screen to call 112.");   // Amma isn't marked as the emergency contact
  await typeAsk("idu eshtu rupayi?");
  await page.waitForFunction(() => document.querySelector("#log .a").textContent.includes("ಐನೂರು"));
  assert.equal(await page.evaluate(() => state.pendingTap.url), "tel:112");
  await page.waitForFunction(() => !state.busy);
  await typeAsk("no");
  await page.waitForFunction(() => state.pendingTap === null);
  assert.deepEqual(await page.evaluate(() => window.dialled), []);
});

test("directions: offered with distance, started by 'yes', turn, reroute, arrive", async () => {
  await browser.defaultBrowserContext().overridePermissions(BASE, ["geolocation", "camera", "microphone"]);
  const stand = (latitude, longitude) => page.setGeolocation({ latitude, longitude, accuracy: 8 });
  await stand(12.0, 77.0);
  const before = (await calls()).filter((c) => c.question).length;
  await typeAsk("take me to the Leela Palace");
  await said("Leela Palace is 400 metres away, about 5 minutes on foot. Shall I guide you there?");
  assert.equal((await calls()).filter((c) => c.question).length, before + 1, "asking for the location must not cost a second model call");
  assert.equal(await page.evaluate(() => state.trip), null, "nothing starts before they say yes");
  await page.waitForFunction(() => !state.busy);
  await typeAsk("yes");
  await said("Go straight for about 300 metres.");
  await stand(12.0024, 77.0);
  await said("In about 30 metres, turn left onto Palace Road.");
  await stand(12.00265, 77.0);
  await said("About here, turn left onto Palace Road.");
  await typeAsk("how far is it?");
  await said("Keep going, 110 metres left.");
  // 110 m off to the east for 10 s: a new route is asked for from there
  for (let i = 0; i < 11; i++) { await stand(12.0027, 77.001 + i * 1e-6); await new Promise((r) => setTimeout(r, 1000)); }
  assert.ok((await calls()).some((c) => c.route_from && c.route_from[1] > 77.0009), "no reroute");
  await stand(12.0027, 76.9992);
  await said("You're close to Leela Palace. It should be on your right.");
  assert.equal(await page.evaluate(() => state.trip), null);
});

test("'let's do some shopping' switches the regular look to shelves, and 'going for a walk' back", async () => {
  await typeAsk("let's do some shopping");
  await said("Shopping mode.");
  assert.equal(await page.$eval("#guideBadgeName", (e) => e.textContent), "Shopping");
  const shelf = () => fetch(BASE + "/api/_test/calls").then((r) => r.json()).then((c) => c.some((x) => x.question?.includes("[SHOP]")));
  for (let i = 0; i < 40 && !(await shelf()); i++) await new Promise((r) => setTimeout(r, 500));
  assert.ok(await shelf(), "no shelf description was asked for");
  await typeAsk("I'm going for a walk");
  await said("Walking mode.");
  assert.equal(await page.evaluate(() => state.activity), "walk");
});

test("a meeting is saved and the reminder is spoken once", async () => {
  await typeAsk("meeting with Suresh in five minutes");
  await page.waitForFunction(() => [...document.querySelectorAll("#log .a")].some((e) => /^Reminder: Meeting with Suresh, in \d minutes\./.test(e.textContent)), { timeout: 30000 });
  await new Promise((r) => setTimeout(r, 7000));
  assert.equal(await page.$$eval("#log .a", (els) => els.filter((e) => e.textContent.startsWith("Reminder:")).length), 1);
});

test("every detected thing is named in all three languages, never 'something'", async () => {
  const kinds = await page.evaluate(() => NetraGuide.spokenKinds());
  for (const name of ["chair", "plant", "table", "dog"]) assert.ok(kinds.some((k) => k.kind === name), name);
  for (const { kind, label, height } of kinds) assert.ok(label?.en && label.hi && label.kn && height, kind + " has no spoken name or height");
  const said = await page.evaluate(() => NetraGuide.urgentPhrases("en"));
  assert.ok(said.includes("Stop. chair ahead, 1 metre.") && !said.some((t) => /something/i.test(t)), said.join(" | "));
});

test("'stop' pauses, 'start guiding' resumes, and the button does both", async () => {
  await typeAsk("stop");
  await page.waitForFunction(() => !window.NetraGuide.status().running);
  assert.equal(await mode(), "Start guiding");
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), true);
  await page.waitForFunction(() => document.querySelector("#stateLabel").textContent.startsWith("Paused"));
  await typeAsk("start guiding");
  await guiding();
  await page.click("#modeGuide");
  await page.waitForFunction(() => !window.NetraGuide.status().running);
  await page.click("#modeGuide");
  await guiding();
});

test("a dead camera pauses guidance and says so", async () => {
  await page.evaluate(() => document.querySelector("#video").srcObject.getVideoTracks()[0].stop());
  await page.waitForFunction(() => !window.NetraGuide.status().running, { timeout: 15000 });
  assert.match(await page.$eval("#log .e", (e) => e.textContent), /can't see/);
  await page.click("#stage"); // "Tap the screen to try again" reopens the camera
  await guiding();
});

test("no console errors", () => {
  assert.deepEqual(consoleErrors, []);
});

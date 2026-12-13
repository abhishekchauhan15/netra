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
// Questions only: walk mode also sends its own "[GUIDE] …" / "[SHOP] …" look-ahead request every few seconds.
const calls = async () => (await (await fetch(BASE + "/api/_test/calls")).json()).filter((c) => !c.question?.includes("[GUIDE]") && !c.question?.includes("[SHOP]"));
const mode = () => page.$eval("#modeGuide", (e) => e.textContent);
const appMode = () => page.evaluate(() => [state.mode, state.lastActive]);
// on: the walking models (detector, depth, warnings) are running and seeing frames
const guiding = () => page.waitForFunction(() => window.NetraGuide?.status().running && window.NetraGuide.status().fps > 0, { timeout: 90000 });
const notGuiding = () => page.waitForFunction(() => !window.NetraGuide.status().running, { timeout: 15000 });
const cameraOn = () => page.evaluate(() => { const t = document.querySelector("#video").srcObject?.getVideoTracks()[0]; return t?.readyState === "live" && document.querySelector("#video").videoWidth > 0; });
const said = (text) => page.waitForFunction((t) => [...document.querySelectorAll("#log li")].some((e) => e.textContent.includes(t)), { timeout: 20000 }, text);
// for a phrase that was already said once: wait until it is said again
const timesSaid = (text) => page.$$eval("#log li", (els, t) => els.filter((e) => e.textContent.includes(t)).length, text);
const saidAgain = async (text, before) => page.waitForFunction((t, n) => [...document.querySelectorAll("#log li")].filter((e) => e.textContent.includes(t)).length > n, { timeout: 20000 }, text, before);
const idle = () => page.waitForFunction(() => !state.busy);
// Walk and guide mode (2026-12-13 afternoon): the detector runs in both; only walk mode steers.
const WALK_HELLO = "Walk mode. I'll tell you which way to go.";
const GUIDE_HELLO = "Guide mode. Ask me anything.";   // no "I'll still say stop": guide mode says nothing about obstacles
const BACK_ON = "Back on. I'm watching the path.";
const WALK_BACK = "Okay, I'm watching the path.";
// which of the Walk / Guide buttons is lit: ["walk"], ["guide"], or [] (paused)
const lit = () => page.evaluate(() => [["modeWalkBtn", "walk"], ["modeGuideBtn", "guide"]]
  .filter(([id]) => document.getElementById(id).getAttribute("aria-pressed") === "true" && document.getElementById(id).classList.contains("on")).map(([, m]) => m));
const badge = () => page.$eval("#guideBadgeName", (e) => e.textContent);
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

test("boot lands in walk mode: the detector runs, the camera is on, Walk is lit", async () => {
  await said(WALK_HELLO);
  await guiding();
  assert.deepEqual(await appMode(), ["walk", "walk"]);
  assert.equal(await cameraOn(), true);
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), false);
  assert.equal(await badge(), "Walk mode");
  assert.deepEqual(await lit(), ["walk"]);
  assert.equal(await mode(), "Pause");
  assert.match(await page.$eval("#modeGuide", (e) => e.getAttribute("aria-label")), /^Pause Netra/);
  assert.equal(await page.$("#modeTap"), null);
  assert.equal(await page.$("#modeHands"), null);
});

test("the Walk and Guide buttons switch modes and light the current one; the detector keeps running in guide", async () => {
  await page.click("#modeGuideBtn");
  await said(GUIDE_HELLO);
  assert.deepEqual(await appMode(), ["guide", "guide"]);
  assert.deepEqual(await lit(), ["guide"]);
  assert.equal(await badge(), "Guide mode");
  await guiding();   // the detector and depth still run: boxes, "Stop", answers about what's in view
  assert.equal(await mode(), "Pause");
  const walks = await timesSaid(WALK_HELLO);
  await page.click("#modeWalkBtn");
  await saidAgain(WALK_HELLO, walks);
  assert.deepEqual(await appMode(), ["walk", "walk"]);
  assert.deepEqual(await lit(), ["walk"]);
  assert.equal(await badge(), "Walk mode");
  await guiding();
});

// Guide mode doesn't call decide() at all now (GUIDE_SAYS_STOP false in app.js, the user's call 2026-12-13): this checks
// the danger-only path it would use if that is switched back on, and that walk mode steers.
test("the danger-only path never steers (guide mode uses it only if GUIDE_SAYS_STOP); walk mode steers", async () => {
  const heard = await page.evaluate(() => {
    const out = [];
    const sighting = (id, kind, d) => ({ id, kind, name: kind, zone: "ahead", d, cx: 0.3, h: 0.3, area: 0.05, ttc: Infinity,
                                         approaching: false, close: false, stable: true });
    const look = (walking, thing, now) => {
      const s = { tracks: [thing], obstacle: null, lastAlertAt: -1e9, noGroundSince: 0, lang: () => "en", buzz() {}, ping() {},
                  userBusy: () => false, isSpeaking: () => false, speak: (text) => out.push((walking ? "walk: " : "guide: ") + text) };
      window.NetraGuide.decide(s, now, walking);
    };
    const t0 = performance.now() + 1e6;   // far from the live camera's own looks, each a minute apart: always news
    look(false, sighting(9001, "chair", 3), t0);            // in the way, 3 m: walk mode would steer
    look(false, sighting(9002, "chair", 1), t0 + 60000);    // about to hit it
    look(true, sighting(9003, "chair", 3), t0 + 120000);
    look(true, sighting(9004, "chair", 1), t0 + 180000);
    return out;
  });
  const guide = heard.filter((h) => h.startsWith("guide: ")), walk = heard.filter((h) => h.startsWith("walk: "));
  assert.equal(guide.length, 1, heard.join(" | "));
  assert.match(guide[0], /^guide: Stop\./);
  assert.doesNotMatch(guide[0], /move|left|right/i, "guide mode must not steer");
  assert.ok(walk.some((h) => /Move a bit (left|right)/.test(h)), "walk mode steers: " + heard.join(" | "));
  assert.ok(walk.some((h) => /^walk: Stop\..*Move (left|right)/.test(h)), "walk mode's Stop says the way round: " + heard.join(" | "));
});

test("by voice: 'guide me' and 'stop walking' -> guide, 'walk me through the road' -> walk, without asking the model", async () => {
  const n = (await calls()).length;
  for (const [q, want, line] of [["guide me", "guide", GUIDE_HELLO], ["walk me through the road", "walk", WALK_HELLO],
                                 ["stop walking", "guide", GUIDE_HELLO]]) {
    await idle();
    const before = await timesSaid(line);
    await typeAsk(q);
    await page.waitForFunction((m) => state.mode === m, { timeout: 20000 }, want);
    await saidAgain(line, before);
    assert.deepEqual(await lit(), [want], q);
    assert.equal(await page.evaluate(() => window.NetraGuide.status().running), true, q + " stopped the detector");
  }
  assert.equal((await calls()).length, n, "a mode switch must not cost a model call");
  await idle();
  await page.click("#modeWalkBtn");
  await page.waitForFunction(() => state.mode === "walk");
});

test("an answer can move them to guide mode by itself, without an extra spoken line", async () => {
  await idle();
  const guideLines = await timesSaid(GUIDE_HELLO);
  await typeAsk("read this letter");
  await said("It's a letter from the bank about your account.");
  await page.waitForFunction(() => state.mode === "guide");
  assert.deepEqual(await lit(), ["guide"]);
  assert.equal(await badge(), "Guide mode");
  assert.equal(await timesSaid(GUIDE_HELLO), guideLines, "switch_mode must be silent: the answer is what's said");
  await guiding();
  // straight from an answer too (the voice socket's path): paused ignores it, the same mode ignores it
  await page.evaluate(() => switchModeQuietly("guide"));
  assert.deepEqual(await appMode(), ["guide", "guide"]);
  await idle();
  await page.click("#modeWalkBtn");
  await page.waitForFunction(() => state.mode === "walk");
});

test("the Pause button pauses and resumes the last mode; nothing is lit while paused", async () => {
  await idle();
  await page.click("#modeGuide");
  await notGuiding();
  assert.deepEqual(await appMode(), ["paused", "walk"]);
  assert.equal(await mode(), "Resume");
  assert.deepEqual(await lit(), []);
  assert.match(await page.$eval("#modeGuide", (e) => e.getAttribute("aria-label")), /^Resume Netra in walk mode/);
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), true);
  assert.equal(await cameraOn(), true, "pausing must not stop the camera");
  await said("Paused. Say start to continue.");
  const backs = await timesSaid(BACK_ON);
  await page.click("#modeGuide");
  await guiding();
  await saidAgain(BACK_ON, backs);
  assert.deepEqual(await appMode(), ["walk", "walk"]);
  assert.deepEqual(await lit(), ["walk"]);
  assert.equal(await mode(), "Pause");
});

test("while paused, 'guide me' resumes in guide mode and 'walk me through the road' in walk mode", async () => {
  for (const [q, want] of [["guide me", "guide"], ["walk me through the road", "walk"]]) {
    await idle();
    await typeAsk("stop");
    await page.waitForFunction(() => state.mode === "paused");
    await notGuiding();
    await idle();
    await typeAsk(q);
    await page.waitForFunction((m) => state.mode === m, {}, want);
    await guiding();
    assert.deepEqual(await lit(), [want]);
    assert.equal(await mode(), "Pause");
  }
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
  // Count only this question: the always-on mic can send the fake microphone's sound as a question meanwhile.
  const bills = async () => (await calls()).filter((c) => c.question === "too far bill").length;
  const n = await bills();
  await typeAsk("too far bill");
  for (let i = 0; i < 60 && (await bills()) < n + 3; i++) await new Promise((r) => setTimeout(r, 500));
  await new Promise((r) => setTimeout(r, 6000));
  assert.equal(await bills(), n + 3, "exactly one ask + two automatic re-looks");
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
  assert.equal(await page.evaluate(() => state.mode), "guide", "a route offer waits for its yes in guide mode");
  await typeAsk("yes");
  await said("Go straight for about 300 metres.");
  assert.deepEqual(await appMode(), ["walk", "walk"], "the yes goes back to walk mode");
  await guiding();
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

test("the user's scenario: walk -> 'take me to the nearest Apollo pharmacy' -> guide with the offer -> 'yes' -> walk with the route", async () => {
  await page.setGeolocation({ latitude: 12.0, longitude: 77.0, accuracy: 8 });
  await idle();
  if ((await appMode())[0] !== "walk") { await page.click("#modeWalkBtn"); await page.waitForFunction(() => state.mode === "walk"); }
  await guiding();
  const guideLines = await timesSaid(GUIDE_HELLO);
  const routes = (await calls()).filter((c) => c.route_from).length;
  await typeAsk("take me to the nearest Apollo pharmacy");
  await said("Apollo Pharmacy is 400 metres away, about 5 minutes on foot. Shall I guide you there?");
  await page.waitForFunction(() => state.mode === "guide");
  assert.deepEqual(await lit(), ["guide"]);
  assert.equal(await badge(), "Guide mode");
  assert.equal(await timesSaid(GUIDE_HELLO), guideLines, "the offer is what's said, not 'Guide mode'");
  assert.equal(await page.evaluate(() => state.trip), null, "nothing starts before they say yes");
  await idle();
  await typeAsk("yes");
  // the route starts in walk mode (the fake route ends where the phone's last fix is, so it may arrive at once: the
  // directions test above walks a whole route)
  await page.waitForFunction(() => state.mode === "walk");
  assert.deepEqual(await lit(), ["walk"]);
  assert.equal(await badge(), "Walk mode");
  assert.ok((await calls()).filter((c) => c.route_from).length > routes, "no route was fetched for the offer");
  await guiding();
  await page.evaluate(() => endTrip());
});

test("'let's do some shopping' switches the regular look to shelves, and 'I'm going for a walk' back", async () => {
  await typeAsk("let's do some shopping");
  await said("Shopping mode.");
  assert.equal(await page.$eval("#guideBadgeName", (e) => e.textContent), "Shopping");
  const shelf = () => fetch(BASE + "/api/_test/calls").then((r) => r.json()).then((c) => c.some((x) => x.question?.includes("[SHOP]")));
  for (let i = 0; i < 40 && !(await shelf()); i++) await new Promise((r) => setTimeout(r, 500));
  assert.ok(await shelf(), "no shelf description was asked for");
  await idle();
  await typeAsk("I'm going for a walk");
  await said(WALK_BACK);
  assert.deepEqual(await appMode(), ["walk", "walk"]);
  assert.equal(await page.evaluate(() => state.activity), "walk");
  assert.equal(await badge(), "Walk mode");
  // said again while already walking: still a short answer, never silence
  const backs = await timesSaid(WALK_BACK);
  await idle();
  await typeAsk("I'm going for a walk");
  await saidAgain(WALK_BACK, backs);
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

test("'stop' pauses, 'start' turns Netra back on, and the button resumes too", async () => {
  assert.equal(await page.evaluate(() => state.mode), "walk");
  await idle();
  await typeAsk("stop");
  await notGuiding();
  assert.deepEqual(await appMode(), ["paused", "walk"]);
  assert.equal(await mode(), "Resume");
  assert.equal(await page.$eval("#guideBadge", (e) => e.hidden), true);
  await page.waitForFunction(() => document.querySelector("#stateLabel").textContent.startsWith("Paused"));
  await idle();
  await typeAsk("start");
  await guiding();
  assert.deepEqual(await appMode(), ["walk", "walk"]);
  await idle();
  await typeAsk("stop");
  await notGuiding();
  await page.click("#modeGuide");   // paused: the button resumes
  await guiding();
  assert.deepEqual(await appMode(), ["walk", "walk"]);
});

test("a dead camera pauses guidance and says so", async () => {
  await page.evaluate(() => document.querySelector("#video").srcObject.getVideoTracks()[0].stop());
  await page.waitForFunction(() => !window.NetraGuide.status().running, { timeout: 15000 });
  assert.match(await page.$eval("#log .e", (e) => e.textContent), /can't see/);
  await page.click("#stage"); // "Tap the screen to try again" reopens the camera
  await guiding();
});

test("a slow model: the phone says the server's own message, not 'server had a problem'", async () => {
  await page.waitForFunction(() => !state.busy);
  await typeAsk("this is too slow");
  await said("Netra took too long to look. Please ask again.");
});

test("the tunnel's own HTML timeout page is said as 'took too long'", async () => {
  await page.waitForFunction(() => !state.busy);
  const page504 = (req) => req.isInterceptResolutionHandled() ? undefined : req.url().endsWith("/api/ask")
    ? req.respond({ status: 504, contentType: "text/html", body: "<!DOCTYPE html><title>Gateway time-out</title>" }) : req.continue();
  await page.setRequestInterception(true);
  page.on("request", page504);
  try {
    await typeAsk("what is in front of me?");
    await said("Netra took too long to answer. Please ask again.");
  } finally {
    page.off("request", page504);
    await page.setRequestInterception(false);
  }
});

test("no console errors", () => {
  // The two tests above fail on purpose: Chrome logs the 503/504 responses, and the page logs the unreadable one.
  for (let i = consoleErrors.length - 1; i >= 0; i--) if (/status of 50[34]|sent no answer \(HTTP 504\)/.test(consoleErrors[i])) consoleErrors.splice(i, 1);
  assert.deepEqual(consoleErrors, []);
});

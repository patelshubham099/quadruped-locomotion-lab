// Headless-Chrome smoke test for the dashboard.
// Usage: node smoke.mjs <url> [--all]   (CHROME_PATH overrides the browser binary)
// Fails if: a page error is thrown, a same-origin asset fails to load, playback time does not
// advance, Play/Pause does not pause/resume, the MP4 cannot be decoded, or the phone layout
// scrolls sideways.
import puppeteer from "puppeteer-core";
import fs from "node:fs";

const url = process.argv[2] || "http://localhost:8000/";
const allScenarios = process.argv.includes("--all");
const chrome = process.env.CHROME_PATH || ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser"].find((p) => fs.existsSync(p));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const failures = [];
const fail = (msg) => { console.error("FAIL:", msg); failures.push(msg); };

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--autoplay-policy=no-user-gesture-required"],
});

async function openPage(viewport, label) {
  const page = await browser.newPage();
  await page.emulate(viewport);
  const origin = new URL(url).origin;
  page.on("pageerror", (e) => fail(`[${label}] page error: ${e.message}`));
  page.on("console", (m) => { if (m.type() === "error" && /frame error/.test(m.text())) fail(`[${label}] ${m.text()}`); });
  page.on("response", (r) => { if (r.status() >= 400 && r.url().startsWith(origin) && !r.url().endsWith("favicon.ico")) fail(`[${label}] HTTP ${r.status()} ${r.url()}`); });
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForFunction(() => document.getElementById("loading")?.style.display === "none", { timeout: 60000 });
  return page;
}

const clock = (page) => page.$eval("#clock", (e) => parseFloat(e.textContent));
async function advances(page, ms = 3000) {
  const a = await clock(page);
  await sleep(ms);
  const b = await clock(page);
  return { a, b, moved: b !== a };
}

// ---------------------------------------------------------------- desktop
const desktop = { viewport: { width: 1366, height: 900 }, userAgent: "" };
const page = await openPage(desktop, "desktop");
let r = await advances(page);
console.log(`autoplay: ${r.a} -> ${r.b} s`);
if (!r.moved) fail(`time does not advance on load (${r.a} -> ${r.b})`);

await page.click("#play"); // pause
await sleep(400);
if ((await page.$eval("#play", (e) => e.textContent)) !== "Play") fail("button did not switch to Play after pausing");
r = await advances(page, 1500);
console.log(`paused: ${r.a} -> ${r.b} s`);
if (r.moved) fail("time still advances while paused");

await page.click("#play"); // play
r = await advances(page);
console.log(`after Play click: ${r.a} -> ${r.b} s`);
if (!r.moved) fail(`time does not advance after clicking Play (${r.a} -> ${r.b})`);

// playback must survive the whole clip (the original bug froze it at the first lift-off)
const frame0 = await page.$eval("#timeline", (e) => Number(e.value));
await page.$eval("#timeline", (e) => { e.value = 900; e.dispatchEvent(new Event("input")); });
r = await advances(page);
console.log(`after seek to 90%: ${r.a} -> ${r.b} s (timeline was ${frame0})`);
if (!r.moved) fail("time does not advance after seeking near the end");

if (allScenarios) {
  const names = await page.$$eval("#scenario option", (o) => o.map((x) => x.value));
  for (const name of names) {
    await page.select("#scenario", name);
    await page.waitForFunction(() => document.getElementById("loading").style.display === "none", { timeout: 60000 });
    await page.$eval("#timeline", (e) => { e.value = 150; e.dispatchEvent(new Event("input")); });
    r = await advances(page, 2000);
    console.log(`scenario ${name}: ${r.a} -> ${r.b} s`);
    if (!r.moved) fail(`scenario ${name}: playback stalled`);
  }
}

// Hardware section: key numbers, tables and all four diagrams render
await page.waitForFunction(() => document.querySelectorAll("#hw-key .metric").length >= 6, { timeout: 15000 }).catch(() => {});
const hwInfo = await page.evaluate(async () => {
  const imgs = [...document.querySelectorAll("#hardware .hw-diagrams img")];
  await Promise.all(imgs.map((i) => (i.complete ? null : new Promise((res) => { i.onload = i.onerror = res; }))));
  return { cards: document.querySelectorAll("#hw-key .metric").length, tables: document.querySelectorAll("#hw-tables table").length,
           imgs: imgs.map((i) => ({ src: i.getAttribute("src"), w: i.naturalWidth })) };
});
console.log("hardware:", JSON.stringify(hwInfo));
if (hwInfo.cards < 6) fail(`hardware key numbers missing (${hwInfo.cards} cards)`);
if (hwInfo.tables < 5) fail(`hardware tables missing (${hwInfo.tables})`);
for (const im of hwInfo.imgs) if (!(im.w > 0)) fail(`hardware diagram did not load: ${im.src}`);
if (hwInfo.imgs.length !== 4) fail(`expected 4 hardware diagrams, found ${hwInfo.imgs.length}`);

const video = await page.evaluate(async () => {
  const v = document.getElementById("video");
  if (!v || !v.src) return { skipped: true };
  v.muted = true;
  try { await v.play(); } catch (e) { return { error: String(e) }; }
  await new Promise((res) => setTimeout(res, 1500));
  return { t: v.currentTime, w: v.videoWidth, err: v.error && v.error.code };
});
console.log("video:", JSON.stringify(video));
if (!video.skipped && (video.error || video.err || !(video.t > 0) || !(video.w > 0))) fail(`MP4 did not play: ${JSON.stringify(video)}`);
await page.close();

// ---------------------------------------------------------------- Android phone
const phone = {
  viewport: { width: 412, height: 915, deviceScaleFactor: 2.6, isMobile: true, hasTouch: true },
  userAgent: "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
};
const mob = await openPage(phone, "phone");
await mob.tap("#play");
await sleep(300);
await mob.tap("#play");
r = await advances(mob);
console.log(`phone after tap Play: ${r.a} -> ${r.b} s`);
if (!r.moved) fail("phone: time does not advance after tapping Play");
const widths = await mob.evaluate(() => [document.documentElement.clientWidth, document.documentElement.scrollWidth]);
console.log(`phone layout width ${widths[0]} / scroll ${widths[1]}`);
if (widths[1] > widths[0] + 1) fail(`phone layout scrolls sideways (${widths[1]} > ${widths[0]})`);
if (process.env.SMOKE_SCREENSHOT) await mob.screenshot({ path: process.env.SMOKE_SCREENSHOT });
await mob.close();

await browser.close();
if (failures.length) { console.error(`${failures.length} failure(s)`); process.exit(1); }
console.log("dashboard smoke test passed");

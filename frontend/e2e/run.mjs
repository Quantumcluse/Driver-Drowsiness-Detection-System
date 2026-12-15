/**
 * Browser test of the built application against the real API and artifacts.
 *
 *   drowsiness serve            (in another terminal, after `npm run build`)
 *   npm run e2e                 check every page and interaction
 *   npm run e2e -- --capture    also write ../screenshots
 *
 * Uses the installed Chrome or Edge; set BROWSER=msedge to choose Edge.
 */
import assert from "node:assert/strict";
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const BASE = process.env.BASE_URL ?? "http://127.0.0.1:8000";
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const SHOTS = resolve(ROOT, "screenshots");
const capture = process.argv.includes("--capture");
const PAGES = ["overview", "signals", "laboratory", "explain", "predict", "experiments"];
const result = (protocol, model) =>
  JSON.parse(readFileSync(resolve(ROOT, `artifacts/results/${protocol}/${model}/result.json`), "utf8"));
const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;

const browser = await chromium.launch({ channel: process.env.BROWSER ?? "chrome" });
let failures = 0;
async function test(name, body, options = {}) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...options });
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  try {
    await body(page);
    if (!options.expectErrors) assert.deepEqual(problems, [], "console errors");
    console.log(`ok    ${name}`);
  } catch (e) {
    failures++;
    console.log(`FAIL  ${name}\n      ${e.message}`);
  }
  await context.close();
}
async function open(page, route) {
  await page.goto(`${BASE}/#/${route}`);
  await page.waitForLoadState("networkidle");
  await page.evaluate(() => document.fonts.ready);
}
const panel = (page, title) =>
  page.locator("section.panel").filter({ has: page.getByRole("heading", { name: title }) });

await test("navigation reaches every page", async (page) => {
  await open(page, "overview");
  const labels = ["Signal explorer", "Model laboratory", "Explainability", "Prediction", "Experiments"];
  for (const label of labels) {
    await page.getByRole("navigation").getByRole("link", { name: label }).click();
    await page.getByRole("heading", { level: 1, name: label }).waitFor();
  }
  await page.goBack();
  await page.getByRole("heading", { level: 1, name: "Prediction" }).waitFor();
});

await test("overview shows the best saved LOSO result", async (page) => {
  await open(page, "overview");
  const models = await (await page.request.get(`${BASE}/api/models`)).json();
  const best = Math.max(...models.map((m) => result("loso", m.id).subject_accuracy.mean));
  await panel(page, "Best verified result").getByText(pct(best), { exact: true }).waitFor();
  const marks = page.locator("svg[aria-label^='Accuracy by evaluation'] .mark");
  assert.equal(await marks.count(), models.length);
});

await test("laboratory table matches the saved files for every protocol", async (page) => {
  await open(page, "laboratory");
  const protocols = { LOSO: "loso", "Group 5-fold": "group_kfold", "LOSO + calibration": "loso_subject_norm", "Random windows": "window_kfold" };
  const models = await (await page.request.get(`${BASE}/api/models`)).json();
  for (const [label, protocol] of Object.entries(protocols)) {
    await page.getByRole("radio", { name: label, exact: true }).check();
    for (const m of models) {
      const row = page.locator("table.data tbody tr").filter({ hasText: m.name });
      if (!existsSync(resolve(ROOT, `artifacts/results/${protocol}/${m.id}/result.json`))) {
        assert.equal(await row.count(), 0, `${protocol}/${m.id} was not run but is shown`);
        continue;
      }
      const { metrics } = result(protocol, m.id);
      const cells = await row.locator("td").allTextContents();
      assert.deepEqual(
        cells.slice(0, 5),
        [pct(metrics.accuracy), pct(metrics.precision), pct(metrics.recall), metrics.macro_f1.toFixed(3), metrics.roc_auc.toFixed(3)],
        `${protocol}/${m.id}`,
      );
    }
  }
});

await test("laboratory sorting, selection and curves", async (page) => {
  await open(page, "laboratory");
  await page.getByRole("button", { name: "ECE" }).click();
  const ece = (await page.locator("table.data tbody tr td:nth-child(8)").allTextContents()).map(Number);
  assert.deepEqual(ece, [...ece].sort((a, b) => a - b));
  const before = await page.locator(".confusions figure").count();
  await page.getByRole("checkbox", { name: "Random forest" }).check();
  await page.waitForFunction((n) => document.querySelectorAll(".confusions figure").length === n, before + 1);
  for (const c of ["PR", "Calibration", "ROC"]) await page.getByRole("radio", { name: c, exact: true }).check();
  await page.locator("svg[aria-label='ROC curves'] rect").last().hover();
  assert.match(await page.locator(".tooltip").innerText(), /False alarm rate/);
});

await test("signal explorer shows recorded samples and responds to controls", async (page) => {
  await open(page, "signals");
  const note = () => panel(page, /^Subject/).locator(".note").first().innerText();
  const first = await note();
  await page.getByRole("button", { name: "Next window" }).click();
  await page.waitForFunction((t) => !document.querySelector(".signals .note").innerText.startsWith(t), first.slice(0, 18));
  await page.getByLabel("Subject").selectOption({ label: "S9" });
  await page.getByRole("radio", { name: "Alert" }).check();
  await panel(page, "Subject 9, alert").waitFor();
  await page.getByRole("radio", { name: "Alpha" }).check();
  await page.getByRole("radio", { name: "Average" }).check();
  await panel(page, "Alpha share of power").waitFor();
  await page.waitForLoadState("networkidle");
  await page.getByRole("button", { name: "Zoom to 1 s" }).click();
  await page.getByRole("button", { name: "Later" }).click();
  assert.match(await note(), /0\.50–1\.50 s/);
  await page.getByRole("button", { name: "Show all 3 s" }).click();
  const traces = () => page.locator(".waveform svg path").count();
  const n = await traces();
  await page.getByRole("checkbox", { name: "Show original" }).uncheck();
  assert.equal(await traces(), n / 2);
  await page.getByRole("checkbox", { name: /^T3/ }).click();
  assert.equal(await traces(), n / 2 + 1);
  await page.getByRole("button", { name: "All 30" }).click();
  assert.equal(await traces(), 30);
  const wave = await page.locator(".waveform svg").boundingBox();
  await page.mouse.move(wave.x + 200, wave.y + 80);
  await page.mouse.down();
  await page.mouse.move(wave.x + 420, wave.y + 80, { steps: 5 });
  await page.mouse.up();
  assert.doesNotMatch(await note(), /0\.00–3\.00 s/, "dragging zooms");
});

await test("explainability works for every model", async (page) => {
  await open(page, "explain");
  const models = await (await page.request.get(`${BASE}/api/models`)).json();
  for (const m of models) {
    await page.getByRole("radio", { name: m.name }).check();
    await page.waitForLoadState("networkidle");
    const saved = JSON.parse(readFileSync(resolve(ROOT, `artifacts/explanations/${m.id}.json`), "utf8"));
    const mean = saved.swap.bands[0].mean;
    const shown = `${mean < 0 ? "−" : "+"}${Math.abs(mean).toFixed(3)}`;
    await page.locator("svg[aria-label='Importance by frequency band']").getByText(shown).first().waitFor();
  }
  assert.equal(await page.locator(".maps figure").count(), 5);
});

await test("prediction from the dataset equals the saved held-out value", async (page) => {
  await open(page, "predict");
  await page.getByRole("button", { name: "Classify this recording" }).click();
  await page.locator(".probability").first().waitFor({ timeout: 60_000 });
  const href = await page.getByRole("link", { name: "Download this window" }).getAttribute("href");
  const index = href.match(/\d+/)[0];
  const csv = readFileSync(resolve(ROOT, "artifacts/results/loso/xgboost/predictions.csv"), "utf8");
  const line = csv.split(/\r?\n/).find((l) => l.startsWith("0,") && l.split(",")[2] === index);
  const shown = await page.locator(".probability").filter({ hasText: "XGBoost" }).locator(".prob").innerText();
  assert.equal(shown, pct(Number(line.split(",")[5]), 0));
  await panel(page, "Why XGBoost decided this").locator(".mark").first().waitFor();
  await page.locator(".probability").filter({ hasText: "EEGNet" }).click();
  await page.getByText("no exact breakdown").waitFor();
  await page.getByRole("button", { name: "Random", exact: true }).click();
  await page.getByText("Choose a recording, then classify it.").waitFor();
});

await test("CSV upload works and bad files are explained", async (page) => {
  await open(page, "predict");
  await page.getByRole("radio", { name: "Upload a CSV" }).check();
  const button = page.getByRole("button", { name: "Classify this recording" });
  assert.ok(await button.isDisabled());
  const csv = await (await page.request.get(`${BASE}/api/windows/1600/csv`)).body();
  const choose = (name, buffer) =>
    page.locator("input[type=file]").setInputFiles({ name, mimeType: "text/csv", buffer });
  await choose("window.csv", csv);
  await button.click();
  await page.getByText(/dataset window 1600/).waitFor({ timeout: 60_000 });
  await choose("bad.csv", Buffer.from("1,2,3\n4,5,6\n"));
  await button.click();
  await page.getByText(/Expected 384 rows/).waitFor();
}, { expectErrors: true });

await test("experiments: every view, record details and copy", async (page) => {
  await open(page, "experiments");
  await page.getByRole("button", { name: "XGBoost, Random window 5-fold" }).click();
  await panel(page, "XGBoost, Random windows").waitFor();
  await page.getByText("Full configuration").click();
  await page.locator("pre").waitFor();
  await page.getByRole("button", { name: "Copy" }).click();
  assert.equal(
    await page.evaluate(() => navigator.clipboard.readText()),
    "drowsiness run --protocol window_kfold --models xgboost",
  );
  for (const v of ["Ablation", "Significance", "V1 reproduction"]) {
    await page.getByRole("radio", { name: v }).check();
    await page.locator("table.data tbody tr").first().waitFor();
  }
}, { permissions: ["clipboard-read", "clipboard-write"] });

await test("API failure shows an error, and retry recovers", async (page) => {
  let down = true;
  await page.route("**/api/**", (route) => (down ? route.abort() : route.continue()));
  await page.goto(`${BASE}/#/laboratory`);
  await page.getByRole("alert").getByText("The API is not responding").first().waitFor();
  down = false;
  await page.getByRole("button", { name: "Try again" }).first().click();
  await page.locator(".protocol").waitFor();
}, { expectErrors: true });

await test("missing raw data is explained", async (page) => {
  await page.route("**/api/windows**", (route) =>
    route.fulfill({ status: 503, json: { detail: "The raw EEG dataset is not installed. Run `drowsiness download`, then retry." } }),
  );
  await page.goto(`${BASE}/#/signals`);
  await page.getByText("The raw EEG dataset is not installed").first().waitFor();
}, { expectErrors: true });

await test("slow responses show a loading state", async (page) => {
  await page.route("**/api/models", async (route) => {
    await new Promise((r) => setTimeout(r, 800));
    await route.continue();
  });
  await page.goto(`${BASE}/#/experiments`);
  await page.locator("[aria-busy=true]").getByText("Loading").first().waitFor();
  await page.locator("table.matrix").waitFor();
});

for (const width of [390, 768, 1120, 1440, 1920]) {
  await test(`no horizontal overflow at ${width}px`, async (page) => {
    for (const route of PAGES) {
      await open(page, route);
      const extra = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(extra <= 0, `${route} overflows by ${extra}px`);
    }
  }, { viewport: { width, height: 900 } });
}

if (capture) {
  mkdirSync(SHOTS, { recursive: true });
  const names = { overview: "01-overview", signals: "02-signal-explorer", laboratory: "03-model-laboratory", explain: "04-explainability", predict: "05-prediction", experiments: "06-experiments" };
  const shoot = async (page, route, file, fullPage) => {
    await open(page, route);
    if (route === "predict") {
      await page.getByRole("button", { name: "Classify this recording" }).click();
      await page.locator(".probability").first().waitFor({ timeout: 60_000 });
    }
    await page.mouse.move(0, 0);
    await page.waitForTimeout(300);
    await page.screenshot({ path: resolve(SHOTS, file), fullPage });
  };
  await test("capture desktop screenshots", async (page) => {
    for (const [route, name] of Object.entries(names)) {
      await shoot(page, route, `${name}.png`, false);
      await shoot(page, route, `${name}-full.png`, true);
    }
  }, { viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 2 });
  await test("capture mobile screenshots", async (page) => {
    for (const route of ["overview", "predict"]) await shoot(page, route, `mobile-${route}.png`, false);
  }, { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3 });
}

await browser.close();
console.log(failures ? `\n${failures} failed` : "\nAll passed");
process.exit(failures ? 1 : 0);

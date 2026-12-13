// Lighthouse desktop audits: /login and authenticated Monitor on preview (:4173).
// Prereqs: backend :8000 (for Monitor API), `npm run build && npm run preview`.
// CHROME_PATH defaults to Playwright Chromium under PLAYWRIGHT_BROWSERS_PATH.
import { chromium } from "@playwright/test";
import puppeteer from "puppeteer-core";
import { mkdirSync, writeFileSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";

const base = process.env.LH_BASE_URL ?? "http://localhost:4173";
const user = process.env.E2E_USER ?? "admin";
const password = process.env.E2E_PASSWORD ?? "admin-password-123";
const chromePath = process.env.CHROME_PATH ?? chromium.executablePath();
const outDir = join(process.cwd(), "lighthouse-reports");
mkdirSync(outDir, { recursive: true });

const desktopConfig = {
  extends: "lighthouse:default",
  settings: { formFactor: "desktop", screenEmulation: { disabled: true } },
};

const scores = [];

async function writeLhr(label, lhr) {
  const { generateReport } = await import("lighthouse");
  const jsonPath = join(outDir, `${label}.report.json`);
  const htmlPath = join(outDir, `${label}.report.html`);
  writeFileSync(jsonPath, JSON.stringify(lhr, null, 2));
  writeFileSync(htmlPath, generateReport(lhr, "html"));
}

function record(lhr, label) {
  const pick = (id) => Math.round((lhr.categories[id]?.score ?? 0) * 100);
  const row = {
    label,
    performance: pick("performance"),
    accessibility: pick("accessibility"),
    "best-practices": pick("best-practices"),
    seo: pick("seo"),
  };
  scores.push(row);
  console.log(`${label}:`, row);
}

async function withChrome(audit) {
  const { launch } = await import("chrome-launcher");
  const chrome = await launch({
    chromePath,
    chromeFlags: ["--headless=new", "--disable-gpu", "--no-sandbox"],
  });
  try {
    return await audit(chrome.port);
  } finally {
    await chrome.kill();
  }
}

async function runUrl(url, label, before) {
  const lhr = await withChrome(async (port) => {
    if (before) {
      const browser = await puppeteer.connect({ browserURL: `http://127.0.0.1:${port}` });
      const page = await browser.newPage();
      await before(page);
      await browser.disconnect();
    }
    const { default: lighthouse } = await import("lighthouse");
    const result = await lighthouse(url, { port, output: "json", logLevel: "error" }, desktopConfig);
    return result.lhr;
  });
  await writeLhr(label, lhr);
  record(lhr, label);
}

// Replace a field's value: the public demo build pre-fills the sign-in form, and typing into it
// would append to the demo credentials.
async function fill(page, selector, value) {
  await page.locator(selector).fill(value);
}

async function loginMonitor(page) {
  await page.goto(`${base}/login`, { waitUntil: "networkidle0" });
  await page.waitForSelector("#username");
  await fill(page, "#username", user);
  await fill(page, "#password", password);
  await page.click('button[type="submit"]');
  await page.waitForFunction(() => document.body.innerText.includes("Live Monitoring"), { timeout: 60_000 });
  await page.goto(`${base}/`, { waitUntil: "networkidle0" });
}

async function main() {
  await runUrl(`${base}/login`, "login");

  await runUrl(`${base}/`, "monitor", async (page) => {
    await loginMonitor(page);
  });

  const summaryPath = join(outDir, "scores.json");
  await writeFile(summaryPath, JSON.stringify(scores, null, 2));
  console.log(`Reports in ${outDir}`);

  const a11yMin = Math.min(...scores.map((s) => s.accessibility));
  const bpMin = Math.min(...scores.map((s) => s["best-practices"]));
  if (a11yMin < 95 || bpMin < 90) {
    process.exitCode = 1;
    console.error(`Below bar: accessibility ${a11yMin} (need ≥95), best-practices ${bpMin} (need ≥90)`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
// Captures real-backend screenshots for the C2 report.
// Prereqs: backend on :8000, Vite dev server on :5173, E2E_USER/E2E_PASSWORD set
// (defaults to the dev admin). Writes docs/plan/reports/img/c2-*.png.
import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const base = process.env.E2E_BASE_URL ?? "http://localhost:5173";
const user = process.env.E2E_USER ?? "admin";
const password = process.env.E2E_PASSWORD ?? "admin-password-123";
const outDir = join(process.cwd(), "..", "docs", "plan", "reports", "img");
mkdirSync(outDir, { recursive: true });
const shot = (page, name) => page.screenshot({ path: join(outDir, name), fullPage: true });

const browser = await chromium.launch({
  args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

await page.goto(`${base}/login`);
await shot(page, "c2-login.png");
await page.getByLabel("Username").fill(user);
await page.getByLabel("Password").fill(password);
await page.getByRole("button", { name: "Sign in" }).click();
await page.getByRole("heading", { name: "Live Monitoring" }).waitFor();

// Start a browser-camera session so the Monitor shows the live overlay + alerts.
await page.getByRole("button", { name: "New session" }).click();
await page.getByLabel(/I confirm consent/).check();
await page.getByRole("button", { name: "Start session" }).click();
const tile = page.locator("article").first();
await tile.waitFor();
await page.waitForTimeout(20_000); // let status/activity/overlay stream in
await shot(page, "c2-monitor.png");
const detailHref = await tile.getByRole("link", { name: "Details" }).getAttribute("href");
await tile.getByRole("button", { name: "Stop" }).click();
await page.getByText("Session stopped").waitFor();

await page.goto(`${base}${detailHref}`);
await page.getByText("Activity timeline").waitFor();
await shot(page, "c2-session-detail.png");

await page.goto(`${base}/sessions`);
await page.getByRole("heading", { name: "Session History" }).waitFor();
await shot(page, "c2-sessions.png");

await page.goto(`${base}/analytics`);
await page.getByText("Distraction heatmap (hour × weekday)").waitFor();
await shot(page, "c2-analytics.png");

await page.goto(`${base}/settings`);
await page.getByLabel("Profile").waitFor();
await shot(page, "c2-settings.png");

await browser.close();
console.log(`screenshots written to ${outDir}`);

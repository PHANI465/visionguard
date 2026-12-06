import AxeBuilder from "@axe-core/playwright";
import { expect, type APIRequestContext, type Locator, type Page } from "@playwright/test";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

export const E2E_USER = process.env.E2E_USER ?? "admin";
export const E2E_PASSWORD = process.env.E2E_PASSWORD ?? "admin-password-123";

export async function login(page: Page, username = E2E_USER, password = E2E_PASSWORD): Promise<void> {
  await page.goto("/login");
  await page.getByLabel("Username").fill(username);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Live Monitoring" })).toBeVisible();
}

export async function logout(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Log out" }).click();
  await expect(page.getByRole("heading", { name: "VisionGuard" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
}

/** Fail on serious/critical axe violations (brief C2 deliverable 6). */
export function sampleVideo(name: string): string {
  return join(process.cwd(), "..", "data", "sample_videos", name);
}

export const reportImgDir = join(process.cwd(), "..", "docs", "plan", "reports", "img");

export async function c3Screenshot(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: join(reportImgDir, name), fullPage: true });
}

export async function apiToken(request: APIRequestContext): Promise<string> {
  const tokenRes = await request.post("/api/v1/auth/login", {
    data: { username: E2E_USER, password: E2E_PASSWORD },
  });
  expect(tokenRes.ok()).toBeTruthy();
  const { access_token: accessToken } = (await tokenRes.json()) as { access_token: string };
  return accessToken;
}

export async function startFileSession(
  page: Page,
  opts: { file: string; examName: string; studentId?: string },
): Promise<void> {
  await page.getByRole("button", { name: "New session" }).click();
  await page.getByLabel("Source type").selectOption("file");
  await page.getByLabel("Video file").setInputFiles(opts.file);
  await page.getByLabel("Metadata (one key=value per line)").fill(
    `exam_name=${opts.examName}\nstudent_id=${opts.studentId ?? `stu_${opts.examName.replace(/\s+/g, "_")}`}`,
  );
  await page.getByLabel(/I confirm consent/).check();
  await page.getByLabel("Rules profile").selectOption("exam_strict");
  await page.getByRole("button", { name: "Start session" }).click();
  await expect(page.getByText("Session started")).toBeVisible();
}

export async function startBrowserSession(page: Page, examName: string): Promise<void> {
  await page.getByRole("button", { name: "New session" }).click();
  await page.getByLabel("Source type").selectOption("browser");
  await page.getByLabel("Metadata (one key=value per line)").fill(`exam_name=${examName}\nstudent_id=stu_cam`);
  await page.getByLabel(/I confirm consent/).check();
  await page.getByLabel("Rules profile").selectOption("exam_strict");
  await page.getByRole("button", { name: "Start session" }).click();
  await expect(page.getByText("Session started")).toBeVisible();
}

export function tileForExam(page: Page, examName: string): Locator {
  return page.locator("article").filter({ has: page.getByRole("heading", { name: examName, level: 3 }) });
}

export async function framesProcessed(tile: Locator): Promise<number> {
  const text = (await tile.textContent()) ?? "";
  const match = text.match(/frames\s+(\d+)/i);
  return match ? Number(match[1]) : 0;
}

export async function waitForPeopleCount(
  request: APIRequestContext,
  sessionId: string,
  token: string,
  count: number,
  timeoutMs = 360_000,
): Promise<void> {
  await expect
    .poll(
      async () => {
        const res = await request.get(`/api/v1/sessions/${sessionId}/people`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (!res.ok()) return 0;
        const data = (await res.json()) as { people: unknown[] };
        return data.people.length;
      },
      { timeout: timeoutMs, intervals: [3_000] },
    )
    .toBe(count);
}

export async function waitForPhoneEpisodes(
  request: APIRequestContext,
  sessionId: string,
  token: string,
  min = 1,
  timeoutMs = 360_000,
): Promise<void> {
  await expect
    .poll(
      async () => {
        const res = await request.get(`/api/v1/sessions/${sessionId}/phone-episodes`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (!res.ok()) return 0;
        const data = (await res.json()) as { items: unknown[] };
        return data.items.length;
      },
      { timeout: timeoutMs, intervals: [3_000] },
    )
    .toBeGreaterThanOrEqual(min);
}

export async function sessionIdFromTile(tile: Locator): Promise<string> {
  const label = await tile.getAttribute("aria-label");
  const match = label?.match(/Live session (.+)/);
  expect(match?.[1]).toBeTruthy();
  return match![1]!;
}

export async function importRulesRoundTrip(page: Page, newProfileName: string): Promise<void> {
  await page.getByRole("link", { name: "Settings" }).click();
  await page.getByLabel("Profile").selectOption("exam_strict");
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON" }).click();
  const download = await downloadPromise;
  const tmpPath = join(process.cwd(), "test-results", `rules-${Date.now()}.json`);
  await download.saveAs(tmpPath);
  const raw = JSON.parse(await readFile(tmpPath, "utf8")) as { name: string };
  raw.name = newProfileName;
  await writeFile(tmpPath, JSON.stringify(raw, null, 2));
  await page.getByRole("radio", { name: "New profile (POST)" }).check();
  await page.locator("#rules-import-file").setInputFiles(tmpPath);
  await expect(page.getByText(`Imported profile ${newProfileName}`)).toBeVisible();
  await expect(page.locator("#rule-profile option", { hasText: newProfileName })).toHaveCount(1);
}

export async function expectNoSeriousA11y(page: Page, pageName: string): Promise<void> {
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(
    bad.map((v) => `${v.id}: ${v.help} @ ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`),
    `serious/critical axe violations on ${pageName}`,
  ).toEqual([]);
}

import { expect, test } from "@playwright/test";
import { join } from "node:path";
import { expectNoSeriousA11y, login } from "./helpers";

const clip = join(process.cwd(), "..", "data", "sample_videos", "phone.mp4");

test.describe("file session on the real pipeline", () => {
  test("upload phone.mp4 -> exam_strict session -> HIGH alert -> detail timeline/report", async ({ page }) => {
    await login(page);
    await page.getByRole("button", { name: "New session" }).click();
    await page.getByLabel("Source type").selectOption("file");
    await page.getByLabel("Video file").setInputFiles(clip);
    await expect(page.getByText(/Consent notice/)).toBeVisible();
    await page.getByLabel(/I confirm consent/).check();
    await page.getByLabel("Rules profile").selectOption("exam_strict");
    await page.getByRole("button", { name: "Start session" }).click();

    const tile = page.locator("article").first();
    await expect(tile).toBeVisible();
    const detailHref = await tile.getByRole("link", { name: "Details" }).getAttribute("href");
    expect(detailHref).toContain("/sessions/");
    // Live activity from the real pipeline (not the placeholder).
    await expect(tile.getByText(/focused work|phone use|reading/i).first()).toBeVisible({ timeout: 180_000 });
    // HIGH alert (phone_detected / phone_in_hand under exam_strict).
    await expect(tile.getByRole("button", { name: /high/i }).first()).toBeVisible({ timeout: 240_000 });
    await expectNoSeriousA11y(page, "monitor live tile");

    await tile.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Session stopped")).toBeVisible();
    // The tile leaves the active grid on stop; go straight to its detail page.
    await page.goto(detailHref!);
    await expect(page.getByRole("heading", { name: "Session Detail" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Activity timeline" })).toBeVisible();
    // Timeline has a phone_use segment and the report/events render with data.
    await expect(page.locator("title", { hasText: "Phone use" }).first()).toBeAttached({ timeout: 120_000 });
    await expect(page.getByRole("heading", { name: "Events" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Print report" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Export events CSV" })).toBeEnabled();
    await expectNoSeriousA11y(page, "session detail");
  });
});

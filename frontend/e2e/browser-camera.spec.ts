import { expect, test } from "@playwright/test";
import { expectNoSeriousA11y, login } from "./helpers";

test.describe("browser-camera session (Chromium fake camera)", () => {
  test("frames are processed by the real pipeline, then stop", async ({ page }) => {
    await login(page);
    await page.getByRole("button", { name: "New session" }).click();
    await page.getByLabel("Source type").selectOption("browser");
    await page.getByLabel(/I confirm consent/).check();
    await page.getByLabel("Rules profile").selectOption("exam_strict");
    await page.getByRole("button", { name: "Start session" }).click();

    const tile = page.locator("article").first();
    await expect(tile).toBeVisible();
    // Status messages report frames_processed; it must move off zero.
    await expect
      .poll(
        async () => {
          const text = (await tile.textContent()) ?? "";
          const match = text.match(/frames\s+(\d+)/i);
          return match ? Number(match[1]) : 0;
        },
        { timeout: 180_000, intervals: [2_000] },
      )
      .toBeGreaterThan(0);
    await expectNoSeriousA11y(page, "monitor browser camera");

    await tile.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Session stopped")).toBeVisible();
  });
});

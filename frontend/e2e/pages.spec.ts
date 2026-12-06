import { expect, test } from "@playwright/test";
import { expectNoSeriousA11y, login } from "./helpers";

test.describe("history, analytics, settings", () => {
  test("history filters + search render rows", async ({ page }) => {
    await login(page);
    await page.getByRole("link", { name: "Sessions" }).click();
    await expect(page.getByRole("heading", { name: "Session History" })).toBeVisible();
    await page.getByLabel("Status").selectOption("completed");
    await expect(page.getByRole("table")).toBeVisible();
    await expect(page.getByText(/Page 1 of/)).toBeVisible();
    await page.getByLabel("Search metadata").fill("CS301");
    await expect
      .poll(async () => page.getByRole("table").locator("tbody tr").count(), { timeout: 30_000 })
      .toBeGreaterThan(0);
    await expectNoSeriousA11y(page, "session history");
  });

  test("analytics pages render with data", async ({ page }) => {
    await login(page);
    await page.getByRole("link", { name: "Analytics" }).click();
    await expect(page.getByRole("heading", { name: "Analytics" })).toBeVisible();
    await expect(page.getByText("Distraction heatmap (hour × weekday)")).toBeVisible();
    await expect(page.getByText("Distraction heatmap data (accessible table)")).toBeVisible();
    await expect(page.getByText("Anomaly frequency by severity")).toBeVisible();
    await expectNoSeriousA11y(page, "analytics");
  });

  test("rules editor saves and resets exam_strict; webhook secret shown once", async ({ page }) => {
    await login(page);
    await page.getByRole("link", { name: "Settings" }).click();
    await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
    await page.locator("#rule-profile").selectOption("exam_strict");
    await expect(page.getByText("phone_detected")).toBeVisible();
    await page.getByRole("button", { name: "Save rules" }).click();
    await expect(page.getByText("Rules saved")).toBeVisible();
    await page.getByRole("button", { name: "Reset built-in" }).click();
    await expect(page.getByText("Profile reset to built-in defaults")).toBeVisible();

    await page.getByRole("tab", { name: "Webhooks" }).click();
    // example.com resolves publicly; hooks.example.com does not, and the
    // backend's SSRF guard rejects unresolvable targets with 422 unsafe_target.
    const hookUrl = `https://example.com/e2e-${Date.now()}`;
    await page.getByLabel("Webhook URL").fill(hookUrl);
    await page.getByRole("button", { name: "Add webhook" }).click();
    await expect(page.getByText("Secret (shown once)")).toBeVisible();
    await expectNoSeriousA11y(page, "settings");

    // Clean up the webhook we just created.
    const row = page.locator("li", { hasText: hookUrl });
    await row.getByRole("button", { name: "Delete" }).click();
    await expect(page.getByText("Webhook deleted")).toBeVisible();
  });
});

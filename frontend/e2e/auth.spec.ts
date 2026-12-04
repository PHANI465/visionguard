import { expect, test } from "@playwright/test";
import { E2E_PASSWORD, E2E_USER, expectNoSeriousA11y, login, logout } from "./helpers";

test.describe("auth", () => {
  test("wrong password shows the error", async ({ page }) => {
    await page.goto("/login");
    await expectNoSeriousA11y(page, "login");
    await page.getByLabel("Username").fill(E2E_USER);
    await page.getByLabel("Password").fill("wrong-password-999");
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page.getByRole("alert")).toContainText(/invalid|credential/i);
  });

  test("login then logout", async ({ page }) => {
    await login(page);
    await expectNoSeriousA11y(page, "monitor after login");
    await logout(page);
    // Protected routes bounce back to login.
    await page.goto("/sessions");
    await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
    expect(E2E_USER.length).toBeGreaterThan(0);
    expect(E2E_PASSWORD.length).toBeGreaterThan(0);
  });
});

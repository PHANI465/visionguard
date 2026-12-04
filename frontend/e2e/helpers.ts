import AxeBuilder from "@axe-core/playwright";
import { expect, type Page } from "@playwright/test";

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
export async function expectNoSeriousA11y(page: Page, pageName: string): Promise<void> {
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(
    bad.map((v) => `${v.id}: ${v.help} @ ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`),
    `serious/critical axe violations on ${pageName}`,
  ).toEqual([]);
}

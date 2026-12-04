import { expect, test } from "@playwright/test";
import { E2E_PASSWORD, E2E_USER, expectNoSeriousA11y, login, logout } from "./helpers";

const VIEWER = `e2e_viewer_${Date.now()}`;
const VIEWER_PASSWORD = "viewer-password-123";

test.describe("role matrix", () => {
  test("a viewer cannot start sessions or see admin settings", async ({ page, request }) => {
    // Create the viewer through the real API as the admin.
    const tokenRes = await request.post("/api/v1/auth/login", {
      data: { username: E2E_USER, password: E2E_PASSWORD },
    });
    expect(tokenRes.ok()).toBeTruthy();
    const { access_token: adminToken } = (await tokenRes.json()) as { access_token: string };
    const created = await request.post("/api/v1/users", {
      headers: { Authorization: `Bearer ${adminToken}` },
      data: { username: VIEWER, email: `${VIEWER}@visionguard.local`, password: VIEWER_PASSWORD, role: "viewer" },
    });
    expect(created.status()).toBe(201);
    const viewer = (await created.json()) as { id: string };

    try {
      await login(page, VIEWER, VIEWER_PASSWORD);
      // Monitor: no session creation for viewers.
      await expect(page.getByRole("heading", { name: "Live Monitoring" })).toBeVisible();
      await expect(page.getByRole("button", { name: "New session" })).toHaveCount(0);
      // Settings: admin-only sections hidden.
      await page.getByRole("link", { name: "Settings" }).click();
      await expect(page.getByText(/Admin-only sections/)).toBeVisible();
      await expect(page.getByRole("tab", { name: "Users" })).toHaveCount(0);
      await expect(page.getByRole("tab", { name: "Webhooks" })).toHaveCount(0);
      await expect(page.getByLabel("Default target FPS")).toBeVisible();
      await expectNoSeriousA11y(page, "settings as viewer");
      // History stays readable for viewers.
      await page.getByRole("link", { name: "Sessions" }).click();
      await expect(page.getByRole("heading", { name: "Session History" })).toBeVisible();
      await logout(page);
    } finally {
      await request.delete(`/api/v1/users/${viewer.id}`, {
        headers: { Authorization: `Bearer ${adminToken}` },
      });
    }
  });
});

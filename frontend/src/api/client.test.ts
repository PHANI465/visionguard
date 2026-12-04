import { describe, expect, it } from "vitest";
import { useAuthStore } from "../store/auth";
import { errorMessage, refreshAccessToken } from "./client";
import { authApi } from "./endpoints";

describe("auth API + refresh", () => {
  it("logs in the mock admin and fetches /auth/me", async () => {
    const tokens = await authApi.login("admin", "admin-password-123");
    useAuthStore.getState().setTokens(tokens.access_token, tokens.refresh_token);
    const me = await authApi.me();
    expect(me.username).toBe("admin");
    expect(me.role).toBe("admin");
  });
  it("rejects bad credentials with a readable message", async () => {
    await expect(authApi.login("admin", "wrong-password")).rejects.toBeTruthy();
    try {
      await authApi.login("admin", "wrong-password");
    } catch (e) {
      expect(errorMessage(e)).toContain("Invalid credentials");
    }
    expect(errorMessage(new Error("boom"))).toBe("boom");
    expect(errorMessage(42, "fallback")).toBe("fallback");
  });
  it("single-flight: concurrent refreshes resolve to the same rotated token", async () => {
    useAuthStore.setState({ accessToken: "expired", refreshToken: "refresh-admin-token", user: null });
    const [a, b, c] = await Promise.all([refreshAccessToken(), refreshAccessToken(), refreshAccessToken()]);
    expect(a).toBe(b);
    expect(b).toBe(c);
    expect(useAuthStore.getState().accessToken).toBe(a);
    // The axios client retries a 401 once with the refreshed token.
    const me = await authApi.me();
    expect(me.username).toBe("admin");
  });
  it("refresh fails cleanly without a refresh token", async () => {
    useAuthStore.setState({ accessToken: null, refreshToken: null, user: null });
    await expect(refreshAccessToken()).rejects.toThrow("No refresh token");
  });
});

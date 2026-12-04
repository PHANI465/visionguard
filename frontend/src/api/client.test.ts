import { AxiosError } from "axios";
import { describe, expect, it } from "vitest";
import { useAuthStore } from "../store/auth";
import { errorCode, errorMessage, refreshAccessToken, validationMessages } from "./client";

function envelope(status: number, detail: string, code: string, headers: Record<string, string> = {}) {
  const err = new AxiosError("request failed");
  err.response = { status, data: { detail, code }, headers, statusText: "", config: {} as never };
  return err;
}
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
  it("formats FastAPI validation detail arrays", () => {
    const err = new AxiosError("bad");
    err.response = {
      status: 422,
      data: {
        detail: [
          { loc: ["body", "name"], msg: "Profile name already exists", type: "value_error" },
          { loc: ["body", "rules", 0, "severity"], msg: "out of range", type: "value_error" },
        ],
      },
      headers: {},
      statusText: "",
      config: {} as never,
    };
    expect(validationMessages(err)).toEqual([
      "name: Profile name already exists",
      "rules.0.severity: out of range",
    ]);
    expect(errorMessage(err)).toContain("Profile name already exists");
  });
  it("branches on the error envelope code", () => {
    expect(errorCode(envelope(409, "Maximum number of concurrent sessions reached", "capacity"))).toBe("capacity");
    expect(errorMessage(envelope(409, "Maximum number of concurrent sessions reached", "capacity"))).toContain("Wait for another session");
    expect(errorMessage(envelope(422, "Profile 'x' does not exist", "unknown_profile"))).toContain("Pick a different rules profile");
    expect(errorMessage(envelope(422, "Camera busy", "source_error"))).toBe("Camera busy");
    expect(errorMessage(envelope(429, "Too many requests", "rate_limited", { "retry-after": "7" }))).toContain("retry after 7 seconds");
    expect(errorMessage(envelope(413, "Too large", "payload_too_large"))).toContain("File is too large");
  });
  it("refresh fails cleanly without a refresh token", async () => {
    useAuthStore.setState({ accessToken: null, refreshToken: null, user: null });
    await expect(refreshAccessToken()).rejects.toThrow("No refresh token");
  });
});

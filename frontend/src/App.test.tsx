import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi, beforeEach } from "vitest";
import App from "./App";
import { useAuthStore } from "./store/auth";
import { FakeWebSocket, renderApp, setTestUser } from "./test/render";

beforeEach(() => {
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: () => Promise.reject(new DOMException("denied", "NotAllowedError")) },
  });
});

describe("App shell", () => {
  it("redirects unauthenticated users to login", async () => {
    useAuthStore.setState({ accessToken: null, refreshToken: null, user: null });
    renderApp(<App />, "/monitor");
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeInTheDocument();
  });
  it("renders nav, theme toggle and logout for signed-in users", async () => {
    setTestUser("monitor");
    const user = userEvent.setup();
    renderApp(<App />, "/monitor");
    expect(await screen.findByText("Live Monitoring")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Sessions" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Switch to .* theme/ }));
    await user.click(screen.getByRole("button", { name: "Log out" }));
    expect(useAuthStore.getState().accessToken).toBeNull();
  });
});

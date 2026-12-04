import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { setTestUser, FakeWebSocket } from "../test/render";
import { useLiveSession } from "../hooks/useLiveSession";

describe("LiveTile WebSocket gating", () => {
  beforeEach(() => {
    setTestUser("admin");
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
  });

  it("does not connect when ws is disabled", () => {
    renderHook(() => useLiveSession("hidden-session", false));
    expect(FakeWebSocket.instances).toHaveLength(0);
  });

  it("connects when ws is enabled", () => {
    renderHook(() => useLiveSession("visible-session", true));
    expect(FakeWebSocket.instances).toHaveLength(1);
  });
});
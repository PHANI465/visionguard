import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { liveStoreFor } from "../store/live";
import { FakeWebSocket } from "../test/render";
import { scaledSize, useBrowserCamera } from "./useBrowserCamera";
import { backoffDelay, dispatchRaw, useLiveSession, wsUrlFor } from "./useLiveSession";

describe("useLiveSession helpers", () => {
  it("backoff grows exponentially with jitter and caps at 10s", () => {
    expect(backoffDelay(0, () => 0)).toBe(500);
    expect(backoffDelay(1, () => 0)).toBe(1000);
    expect(backoffDelay(10, () => 0)).toBe(10_000);
    expect(backoffDelay(0, () => 1)).toBe(750);
  });
  it("dispatchRaw validates with zod and updates the store", () => {
    const store = liveStoreFor("hook-test");
    store.getState().reset();
    expect(dispatchRaw(store, "not json")).toBe(false);
    expect(dispatchRaw(store, JSON.stringify({ type: "bogus" }))).toBe(false);
    expect(
      dispatchRaw(store, JSON.stringify({
        type: "activity", session_id: "hook-test", timestamp: new Date().toISOString(),
        label: "phone_use", confidence: 0.9, changed: true, probabilities: {}, model: "m", frame_number: 3,
      })),
    ).toBe(true);
    expect(store.getState().activity?.label).toBe("phone_use");
    expect(
      dispatchRaw(store, JSON.stringify({
        type: "anomaly", session_id: "hook-test", timestamp: new Date().toISOString(), event_id: "e1",
        severity: 0.9, level: "high", flags: ["phone_detected"], new_flags: [], rule_score: 0.8,
        deviation_score: 0.1, activity_label: "phone_use", frame_number: 4, snapshot_url: null,
      })),
    ).toBe(true);
    expect(store.getState().anomalies).toHaveLength(1);
  });
});

describe("wsUrlFor", () => {
  it("prefers the API-returned websocket_url and appends the token", () => {
    expect(wsUrlFor("s1", "tok en", "ws://backend:8000/ws/session/s1")).toBe(
      "ws://backend:8000/ws/session/s1?token=tok%20en",
    );
  });
  it("derives from window.location when the API gave no URL", () => {
    expect(wsUrlFor("s1", "t")).toContain("/ws/session/s1?token=t");
    expect(wsUrlFor("s1", "t")).not.toContain("VITE");
  });
});

describe("useLiveSession socket lifecycle", () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("connects, pings on an interval, and maps close codes", () => {
    vi.useFakeTimers();
    const { result, unmount } = renderHook(() => useLiveSession("sess-1"));
    const ws = FakeWebSocket.instances[0]!;
    expect(ws.url).toContain("/ws/session/sess-1?token=");
    act(() => ws.open());
    expect(result.current.connection).toBe("open");
    act(() => vi.advanceTimersByTime(20_000));
    expect(ws.sent).toContain(JSON.stringify({ type: "ping" }));
    act(() => ws.emit({ type: "pong", session_id: "sess-1", timestamp: new Date().toISOString() }));
    act(() => ws.closeWith(4401));
    expect(result.current.connection).toBe("unauthorized");
    unmount();
    vi.useRealTimers();
  });
  it("reconnects with backoff after an abnormal close and maps 4404", () => {
    vi.useFakeTimers();
    const { result, unmount } = renderHook(() => useLiveSession("sess-2"));
    const ws = FakeWebSocket.instances[0]!;
    act(() => ws.open());
    act(() => ws.closeWith(1006));
    expect(result.current.connection).toBe("closed");
    act(() => vi.advanceTimersByTime(800));
    expect(FakeWebSocket.instances.length).toBeGreaterThan(1);
    const ws2 = FakeWebSocket.instances[FakeWebSocket.instances.length - 1]!;
    act(() => ws2.closeWith(4404));
    expect(result.current.connection).toBe("not-found");
    unmount();
    vi.useRealTimers();
  });
  it("does nothing without a session id", () => {
    const { result } = renderHook(() => useLiveSession(null));
    expect(result.current.connection).toBe("closed");
    expect(FakeWebSocket.instances).toHaveLength(0);
  });
});

describe("useBrowserCamera", () => {
  it("scales frames to a 960px longest side", () => {
    expect(scaledSize(1920, 1080)).toEqual({ width: 960, height: 540 });
    expect(scaledSize(640, 480)).toEqual({ width: 640, height: 480 });
    expect(scaledSize(0, 0)).toEqual({ width: 0, height: 0 });
  });
  it("reports permission-denied", async () => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: () => Promise.reject(new DOMException("denied", "NotAllowedError")) },
    });
    const { result } = renderHook(() => useBrowserCamera({}));
    await act(async () => { await result.current.start(); });
    expect(result.current.state).toBe("denied");
    expect(result.current.error).toContain("permission denied");
  });
  it("streams with a fake track and stops tracks", async () => {
    const stopTrack = vi.fn();
    const stream = {
      getTracks: () => [{ stop: stopTrack }],
      getVideoTracks: () => [{ getSettings: () => ({ width: 1280, height: 720 }), stop: stopTrack }],
      getAudioTracks: () => [],
    };
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: () => Promise.resolve(stream) },
    });
    const { result, unmount } = renderHook(() => useBrowserCamera({ targetFps: 5 }));
    await act(async () => { await result.current.start(); });
    expect(result.current.state).toBe("streaming");
    expect(result.current.micState).toBe("off");
    act(() => result.current.stop());
    expect(stopTrack).toHaveBeenCalled();
    expect(result.current.state).toBe("stopped");
    unmount();
  });

  it("asks for the raw microphone and keeps the camera when the microphone is blocked", async () => {
    const stream = {
      getTracks: () => [],
      getVideoTracks: () => [{ getSettings: () => ({ width: 640, height: 480 }), stop: vi.fn() }],
      getAudioTracks: () => [],
    };
    const getUserMedia = vi.fn((constraints: MediaStreamConstraints) =>
      constraints.audio ? Promise.reject(new DOMException("blocked", "NotAllowedError")) : Promise.resolve(stream),
    );
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
    const { result, unmount } = renderHook(() => useBrowserCamera({ targetFps: 5, audio: true }));
    await act(async () => { await result.current.start(); });
    expect(getUserMedia).toHaveBeenNthCalledWith(1, {
      video: true,
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    expect(getUserMedia).toHaveBeenNthCalledWith(2, { video: true, audio: false });
    expect(result.current.state).toBe("streaming");
    expect(result.current.micState).toBe("blocked");
    unmount();
  });
});

import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { setTestUser, FakeWebSocket } from "../test/render";
import { useLiveSession } from "../hooks/useLiveSession";
import { cameraEnabledFor, gridTiles } from "./Monitor";
import type { SessionListItem } from "../types/api";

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

const mini = (id: string): SessionListItem =>
  ({
    id,
    user_id: "u",
    source_type: "browser",
    source_id: "browser",
    rules_profile: "exam_strict",
    target_fps: 5,
    status: "active",
    started_at: "2026-12-01T10:00:00Z",
    ended_at: null,
    total_frames: 0,
    notes: null,
    error_message: null,
    metadata: {},
    websocket_url: "ws://x",
    ingest_url: "ws://x",
    summary: null,
    duration_s: 0,
    focus_score: null,
    anomaly_count: 0,
    max_severity: 0,
    live: null,
  }) as SessionListItem;

describe("camera ownership", () => {
  it("enables the camera only on the owned session id after reorder", () => {
    const owned = "cam-session";
    const file = "file-session";
    expect(cameraEnabledFor(owned, owned)).toBe(true);
    expect(cameraEnabledFor(file, owned)).toBe(false);
    const ranked = [mini(file), mini(owned)];
    const tiles = gridTiles(ranked, { page: 0, grid: 2, focusedId: null, ownedId: owned });
    expect(tiles.map((s) => s.id)).toEqual([file, owned]);
    expect(tiles.every((t) => cameraEnabledFor(t.id, owned) === (t.id === owned))).toBe(true);
  });
});
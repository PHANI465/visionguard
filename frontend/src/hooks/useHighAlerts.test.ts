import { renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { SessionListItem } from "../types/api";
import { newHighSessions, useHighAlerts } from "./useHighAlerts";

function s(id: string, level: SessionListItem["live"] extends infer L ? L : never): SessionListItem {
  return {
    id,
    user_id: "u",
    source_type: "file",
    source_id: "1",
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
    ingest_url: null,
    summary: null,
    duration_s: 0,
    focus_score: null,
    anomaly_count: 0,
    max_severity: 0,
    live: level,
    record: false,
    audio: false,
  };
}

describe("newHighSessions", () => {
  it("fires when live level becomes high", () => {
    const liveLow = { state: "running" as const, level: "low" as const, severity: 0.1, activity: null, people: 1, fps: 5 };
    const liveHigh = { ...liveLow, level: "high" as const, severity: 0.9 };
    expect(newHighSessions({ a: "low" }, [s("a", liveHigh)])).toEqual(["a"]);
    expect(newHighSessions({ a: "high" }, [s("a", liveHigh)])).toEqual([]);
  });
});

describe("useHighAlerts", () => {
  it("updates document title with unacknowledged count", () => {
    const low = { state: "running" as const, level: "low" as const, severity: 0.1, activity: null, people: 1, fps: 5 };
    const { result, rerender } = renderHook(
      ({ list }) => useHighAlerts(list, false),
      { initialProps: { list: [s("a", low)] } },
    );
    expect(document.title).toBe("VisionGuard");
    rerender({ list: [s("a", { ...low, level: "high", severity: 0.95 })] });
    expect(result.current.count).toBe(1);
    expect(document.title).toBe("(1) VisionGuard");
    result.current.acknowledge("a");
    rerender({ list: [s("a", { ...low, level: "high", severity: 0.95 })] });
    expect(result.current.count).toBe(0);
  });
});
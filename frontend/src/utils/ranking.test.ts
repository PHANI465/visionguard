import { describe, expect, it } from "vitest";
import type { SessionListItem } from "../types/api";
import { advanceOrder, compareSessions, emptyOrderState, rankedSessions } from "./ranking";

function session(partial: Partial<SessionListItem> & Pick<SessionListItem, "id">): SessionListItem {
  return {
    user_id: "u1",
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
    websocket_url: "ws://test/ws",
    ingest_url: null,
    summary: null,
    duration_s: 0,
    focus_score: null,
    anomaly_count: 0,
    max_severity: 0,
    live: null,
    record: false,
    audio: false,
    ...partial,
  };
}

describe("ranking", () => {
  it("ranks by live level then severity then anomaly stats", () => {
    const low = session({
      id: "a",
      live: { state: "running", level: "low", severity: 0.9, activity: null, people: 1, fps: 5 },
      anomaly_count: 99,
    });
    const high = session({
      id: "b",
      live: { state: "running", level: "high", severity: 0.1, activity: null, people: 1, fps: 5 },
      anomaly_count: 0,
    });
    expect(rankedSessions([low, high]).map((s) => s.id)).toEqual(["b", "a"]);
  });

  it("holds order for 5s then moves when rank changes", () => {
    const live = { state: "running" as const, level: "low" as const, severity: 0.2, activity: null, people: 1, fps: 5 };
    const a = session({ id: "a", live });
    const b = session({ id: "b", live: { ...live, severity: 0.8 } });
    const t0 = 1_000_000;
    let state = emptyOrderState();
    let r = advanceOrder(state, [a, b], { now: t0 });
    state = r.state;
    expect(r.order).toEqual(["b", "a"]);

    const bWeaker = session({ id: "b", live: { ...live, severity: 0.1 } });
    r = advanceOrder(state, [a, bWeaker], { now: t0 + 1_000 });
    state = r.state;
    expect(r.order).toEqual(["b", "a"]);
    r = advanceOrder(state, [a, bWeaker], { now: t0 + 6_001 });
    expect(r.order[0]).toBe("a");
  });

  it("jumps HIGH to top immediately", () => {
    const low = { state: "running" as const, level: "low" as const, severity: 0.1, activity: null, people: 1, fps: 5 };
    const a = session({ id: "a", live: low });
    const b = session({ id: "b", live: low });
    const t0 = 5_000;
    let state = emptyOrderState();
    let r = advanceOrder(state, [a, b], { now: t0 });
    state = r.state;
    const bHigh = session({ id: "b", live: { ...low, level: "high", severity: 0.95 } });
    r = advanceOrder(state, [a, bHigh], { now: t0 + 500 });
    expect(r.order[0]).toBe("b");
    expect(r.promoted).toContain("b");
  });

  it("uses anomaly_count when live level and severity tie", () => {
    const live = { state: "running" as const, level: "medium" as const, severity: 0.5, activity: null, people: 1, fps: 5 };
    const a = session({ id: "a", live, anomaly_count: 1, max_severity: 0.2 });
    const b = session({ id: "b", live, anomaly_count: 5, max_severity: 0.1 });
    expect(compareSessions(a, b)).toBeGreaterThan(0);
  });
});
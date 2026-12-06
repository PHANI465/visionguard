import { describe, expect, it } from "vitest";
import type { PhoneEpisode, Timeline } from "../types/api";
import { itemAt, reviewFeed } from "./reviewFeed";

const start = "2026-12-06T10:00:00.000Z";
const t0 = Date.parse(start);
const iso = (s: number) => new Date(t0 + s * 1000).toISOString();

const timeline: Timeline = {
  session_id: "s1",
  started_at: start,
  ended_at: iso(60),
  segments: [
    { start: 0, end: 20, label: "focused_work", confidence: 0.9, startAt: iso(0), endAt: iso(20), frame: 0 },
    { start: 20, end: 60, label: "phone_use", confidence: 0.7, startAt: iso(20), endAt: iso(60), frame: 100 },
  ],
  anomalies: [
    { id: "e1", timestamp: 25, severity: 0.9, level: "high", flags: ["phone_in_hand", "phone_call"], at: iso(25), frame: 125 },
  ],
};
const episode = {
  id: "p1", session_id: "s1", person_id: 1, started_at: iso(21), ended_at: iso(40), duration_s: 19,
  interaction: "calling", interaction_seconds: {},
} as PhoneEpisode;

describe("reviewFeed", () => {
  it("rebuilds the live feed's lines and keys from stored rows, in time order", () => {
    const items = reviewFeed(timeline, [episode]);
    expect(items.map((i) => i.key)).toEqual(["activity:0", "activity:100", "phone:p1", "anomaly:e1"]);
    expect(items[1]).toMatchObject({ kind: "activity", predicted: "phone_use", start: iso(20), end: iso(60), frame: 100 });
    expect(items[3]).toMatchObject({ predicted: "phone_call,phone_in_hand", text: "High alert: Phone Call, Phone In Hand" });
    expect(items[2]).toMatchObject({ text: "P1 phone calling", end: iso(40), frame: null });
  });

  it("falls back to a time key when a segment has no frame number", () => {
    const old = { ...timeline, segments: [{ start: 0, end: 5, label: "idle" as const, confidence: 0.5 }], anomalies: [] };
    expect(reviewFeed(old)[0]!.key).toBe(`activity:at:${iso(0)}`);
  });
});

describe("itemAt", () => {
  it("returns the last line that has started", () => {
    const items = reviewFeed(timeline, [episode]);
    expect(itemAt(items, t0 - 1)).toBeNull();
    expect(itemAt(items, t0 + 22_000)?.key).toBe("phone:p1");
    expect(itemAt(items, t0 + 59_000)?.key).toBe("anomaly:e1");
  });
});

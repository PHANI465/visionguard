import { describe, expect, it } from "vitest";
import { playable, videoTime, wallTimeMs } from "./recording";

const start = "2026-12-06T10:00:00Z";
const t0 = Date.parse(start);

describe("videoTime", () => {
  it("maps wall time to video time and clamps before the start", () => {
    const rec = { started_at: start, gaps: [] };
    expect(videoTime(rec, t0 + 1500)).toBeCloseTo(1.5);
    expect(videoTime(rec, t0 - 3000)).toBe(0);
  });

  it("removes cut gaps and pins times inside a gap to the cut", () => {
    const rec = { started_at: start, gaps: [{ at_s: 1.2, skipped_s: 59.8 }] };
    expect(videoTime(rec, t0 + 1000)).toBeCloseTo(1.0);
    expect(videoTime(rec, t0 + 30_000)).toBeCloseTo(1.2);
    expect(videoTime(rec, t0 + 62_000)).toBeCloseTo(2.2);
  });
});

describe("playable", () => {
  it("accepts H.264 only", () => {
    expect(playable({ codec: "avc1" })).toBe(true);
    expect(playable({ codec: "mp4v" })).toBe(false);
  });
});

describe("wallTimeMs", () => {
  it("inverts videoTime, adding the cut gaps", () => {
    const rec = { started_at: start, gaps: [{ at_s: 1.2, skipped_s: 59.8 }] };
    expect(wallTimeMs(rec, 1)).toBe(t0 + 1000);
    expect(wallTimeMs(rec, 2.2)).toBeCloseTo(t0 + 62_000);
    expect(videoTime(rec, wallTimeMs(rec, 3))).toBeCloseTo(3);
  });
});

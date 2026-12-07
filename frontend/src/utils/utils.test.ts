import { describe, expect, it } from "vitest";
import { DEFAULT_LAYERS, drawOverlay, drawPhoneIcon } from "../components/OverlayCanvas";
import { liveMessage } from "../mocks/live";
import { wsMessageSchema, loginSchema, registerSchema } from "../types/api";
import { csvEscape, fmtDuration, labelText, levelFromSeverity, toCsv } from "./format";
import { gazeArrow, gestureLabel, HAND_CONNECTIONS, letterbox, POSE_CONNECTIONS, toCanvas } from "./pose";
import { clampBrush, layoutSegments, segmentAt } from "./timeline";

describe("pose utils", () => {
  it("mirrors the backend skeleton (23 connections, 33 landmarks referenced)", () => {
    expect(POSE_CONNECTIONS).toHaveLength(23);
    expect(Math.max(...POSE_CONNECTIONS.flat())).toBeLessThan(33);
  });
  it("letterboxes a 16:9 source into a square container", () => {
    const box = letterbox(200, 200, 960, 540);
    expect(box.drawnW).toBe(200);
    expect(box.drawnH).toBeCloseTo(112.5);
    expect(box.offsetY).toBeCloseTo(43.75);
    expect(toCanvas(0.5, 0.5, box, 960, 540)).toEqual({ x: 100, y: 100 });
  });
  it("handles degenerate sizes and gaze arrows", () => {
    expect(letterbox(0, 10, 960, 540).scale).toBe(0);
    expect(gazeArrow(0, 0)).toEqual({ dx: 0, dy: -0 });
    expect(gazeArrow(90, 0).dx).toBeGreaterThan(0.1);
  });
});

describe("format utils", () => {
  it("formats durations, labels, levels and CSV", () => {
    expect(fmtDuration(45)).toBe("45s");
    expect(fmtDuration(125)).toBe("2m 5s");
    expect(fmtDuration(3725)).toBe("1h 2m");
    expect(labelText("focused_work")).toBe("Focused Work");
    expect(levelFromSeverity(0.9)).toBe("high");
    expect(levelFromSeverity(0.65)).toBe("medium");
    expect(levelFromSeverity(0.4)).toBe("low");
    expect(levelFromSeverity(0.1)).toBe("none");
    expect(csvEscape('a,"b"')).toBe('"a,""b"""');
    expect(toCsv([{ a: 1, b: "x" }])).toBe("a,b\n1,x");
    expect(toCsv([])).toBe("");
  });
});

describe("timeline layout", () => {
  const segments = [
    { start: 0, end: 100, label: "focused_work" as const, confidence: 0.9 },
    { start: 100, end: 300, label: "idle" as const, confidence: 0.8 },
  ];
  it("lays out, clamps and finds segments", () => {
    const laid = layoutSegments(segments, 50, 250);
    expect(laid).toHaveLength(2);
    expect(laid[0]!.xPct).toBe(0);
    expect(laid[0]!.wPct).toBe(25);
    expect(segmentAt(segments, 150)?.label).toBe("idle");
    expect(segmentAt(segments, 999)).toBeNull();
    expect(layoutSegments(segments, 10, 10)).toEqual([]);
    expect(clampBrush(500, -10, 0, 300)).toEqual({ start: 0, end: 300 });
  });
});

describe("zod schemas", () => {
  it("validates login/register and WS messages", () => {
    expect(loginSchema.safeParse({ username: "a", password: "b" }).success).toBe(true);
    expect(registerSchema.safeParse({ username: "ab", email: "no", password: "short" }).success).toBe(false);
    const msg = liveMessage("s1", 5).find((m) => m.type === "overlay")!;
    expect(wsMessageSchema.safeParse(msg).success).toBe(true);
    expect(wsMessageSchema.safeParse({ type: "nope" }).success).toBe(false);
    expect(wsMessageSchema.safeParse({ type: "activity", label: "bad" }).success).toBe(false);
  });
  it("mock skeleton moves over time and emits periodic anomalies", () => {
    const a = liveMessage("s1", 0).find((m) => m.type === "overlay")!;
    const b = liveMessage("s1", 30).find((m) => m.type === "overlay")!;
    if (a.type !== "overlay" || b.type !== "overlay") throw new Error("overlay expected");
    expect(a.persons[0]!.keypoints).toHaveLength(33);
    expect(a.persons[0]!.keypoints[0]).not.toEqual(b.persons[0]!.keypoints[0]);
    expect(liveMessage("s1", 45).some((m) => m.type === "anomaly")).toBe(true);
  });
});

describe("overlay drawing", () => {
  it("draws skeleton, face, gaze and objects without throwing", () => {
    const calls: string[] = [];
    const ctx = {
      clearRect: () => calls.push("clear"),
      save: () => undefined, restore: () => undefined, scale: () => undefined,
      beginPath: () => calls.push("path"), moveTo: () => undefined, lineTo: () => undefined,
      stroke: () => calls.push("stroke"), arc: () => undefined, fill: () => calls.push("fill"),
      strokeRect: () => calls.push("rect"), fillText: () => calls.push("text"),
      setLineDash: () => undefined, roundRect: () => undefined,
      measureText: () => ({ width: 20 }),
      strokeStyle: "", fillStyle: "", lineWidth: 1, font: "", globalAlpha: 1,
    } as unknown as CanvasRenderingContext2D;
    const overlay = liveMessage("s1", 130).find((m) => m.type === "overlay")!;
    if (overlay.type !== "overlay") throw new Error("overlay expected");
    drawOverlay(ctx, overlay, 640, 360, { skeleton: true, face: true, objects: true, labels: true });
    drawOverlay(ctx, overlay, 640, 360, { skeleton: false, face: false, objects: false, labels: false });
    expect(calls).toContain("stroke");
    expect(calls).toContain("rect");
  });

  it("draws multi-person colours, away dashes, box-only, phone icon and labels", () => {
    const dashes: number[][] = [];
    const ctx = {
      clearRect: () => undefined,
      save: () => undefined,
      restore: () => undefined,
      scale: () => undefined,
      beginPath: () => undefined,
      moveTo: () => undefined,
      lineTo: () => undefined,
      stroke: () => undefined,
      arc: () => undefined,
      fill: () => undefined,
      strokeRect: () => undefined,
      fillText: () => undefined,
      roundRect: () => undefined,
      measureText: () => ({ width: 40 }),
      setLineDash: (d: number[]) => { dashes.push(d); },
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
      font: "",
      globalAlpha: 1,
    } as unknown as CanvasRenderingContext2D;
    drawOverlay(
      ctx,
      {
        type: "overlay",
        session_id: "s",
        timestamp: new Date().toISOString(),
        sequence: 1,
        width: 960,
        height: 540,
        persons: [
          {
            person_id: 1,
            seat: 1,
            state: "present",
            phone: "texting",
            track_id: 1,
            keypoints: [[0.5, 0.5, 0.9]],
            bbox: [0.3, 0.1, 0.5, 0.9],
          },
          {
            person_id: 2,
            seat: 2,
            state: "away",
            phone: "none",
            track_id: 2,
            keypoints: [],
            bbox: [0.55, 0.1, 0.75, 0.9],
          },
        ],
        face: null,
        objects: [],
        severity: 0.2,
        level: "low",
      },
      640,
      360,
      { skeleton: true, face: false, objects: false, labels: true },
    );
    expect(dashes.some((d) => d.length > 0)).toBe(true);
    drawPhoneIcon(ctx, 10, 10);
  });
});

describe("hands", () => {
  it("names the telling gestures and skips the rest", () => {
    expect(gestureLabel("middle_finger")).toBe("rude gesture");
    expect(gestureLabel("pinch")).toBe("pinch / pen grip");
    expect(gestureLabel("other")).toBeNull();
    expect(HAND_CONNECTIONS.every(([a, b]) => a < 21 && b < 21)).toBe(true);
  });

  it("draws hands on the skeleton layer with a gesture chip", () => {
    const texts: string[] = [];
    const colors: string[] = [];
    const ctx = {
      clearRect: () => undefined, save: () => undefined, restore: () => undefined, scale: () => undefined,
      beginPath: () => undefined, moveTo: () => undefined, lineTo: () => undefined,
      stroke: () => { colors.push(String(ctx.strokeStyle)); }, arc: () => undefined, fill: () => undefined,
      strokeRect: () => undefined, fillText: (t: string) => { texts.push(t); },
      setLineDash: () => undefined, roundRect: () => undefined, measureText: () => ({ width: 20 }),
      strokeStyle: "", fillStyle: "", lineWidth: 1, font: "", globalAlpha: 1,
    } as unknown as CanvasRenderingContext2D;
    const landmarks = Array.from({ length: 21 }, (_, i): [number, number] => [0.5 + i * 0.001, 0.5]);
    const overlay = {
      type: "overlay" as const, session_id: "s", timestamp: new Date().toISOString(), sequence: 1,
      width: 960, height: 540, persons: [], face: null, objects: [], severity: 0, level: "none" as const,
      hands: [
        { landmarks, side: "right", gesture: "middle_finger", primary: true },
        { landmarks, side: "left", gesture: "other", primary: false },
      ],
    };
    drawOverlay(ctx, overlay, 640, 360, DEFAULT_LAYERS);
    expect(texts).toEqual(["rude gesture"]);
    expect(colors).toContain("#dc2626");
    expect(colors).toContain("#94a3b8");
    texts.length = 0;
    colors.length = 0;
    drawOverlay(ctx, overlay, 640, 360, { ...DEFAULT_LAYERS, skeleton: false });
    expect(texts).toEqual([]);
    expect(colors).toEqual([]);
    expect(wsMessageSchema.safeParse(overlay).success).toBe(true);
  });
});

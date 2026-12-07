import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { afterEach, describe, expect, it, vi } from "vitest";
import webModel from "../../public/models/hand_gestures.web.json";
import { GestureModel, type WebGestureModel } from "./gesture";
import { summarize } from "./summary";
import { analyzeFrame, createAnalyzer, DEMO_LIMITS, GESTURE_WEIGHTS_URL, HAND_MODEL_URL, POSE_MODEL_URL } from "./vision";

const mp = vi.hoisted(() => ({
  forVisionTasks: vi.fn(),
  poseCreate: vi.fn(),
  handCreate: vi.fn(),
}));

vi.mock("@mediapipe/tasks-vision", () => ({
  FilesetResolver: { forVisionTasks: mp.forVisionTasks },
  PoseLandmarker: { createFromOptions: mp.poseCreate },
  HandLandmarker: { createFromOptions: mp.handCreate },
}));

const gestures = new GestureModel(webModel as WebGestureModel);

function lm(x: number, y: number, visibility = 1): NormalizedLandmark {
  return { x, y, z: 0, visibility };
}

/** A frontal, upright person centred at `cx` with shoulders `half` either side. */
function person(cx: number, half: number): NormalizedLandmark[] {
  const points = Array.from({ length: 33 }, () => lm(cx, 0.5, 0));
  points[0] = lm(cx, 0.3); // nose
  points[11] = lm(cx + half, 0.5); // left shoulder (image right)
  points[12] = lm(cx - half, 0.5);
  points[23] = lm(cx + half * 0.8, 0.9);
  points[24] = lm(cx - half * 0.8, 0.9);
  return points;
}

/** An open hand: wrist below, five straight fingers fanned upward. */
function openHand(): NormalizedLandmark[] {
  const wrist = lm(0.5, 0.8);
  const fingers = [-0.12, -0.05, 0, 0.05, 0.1].flatMap((dx, f) =>
    [1, 2, 3, 4].map((k) => lm(0.5 + dx * k * 0.5 - (f === 0 ? 0.05 * k : 0), 0.8 - 0.06 * k * (f === 0 ? 0.6 : 1))),
  );
  return [wrist, ...fingers];
}

afterEach(() => {
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe("analyzeFrame", () => {
  it("puts the most central, largest person first and clips points into the frame", () => {
    const small = person(0.15, 0.05);
    const big = person(0.5, 0.15);
    big[0] = { ...lm(0.5, -0.2), visibility: undefined as unknown as number };
    const frame = analyzeFrame([small, big], [], 16 / 9, gestures);
    expect(frame.people).toHaveLength(2);
    expect(frame.people[0]?.keypoints[11]?.[0]).toBeCloseTo(0.65);
    expect(frame.people[0]?.keypoints[0]).toEqual([0.5, 0, 0, 0]);
    expect(frame.primary?.posture).toBe("upright");
    expect(summarize(frame).cues.find((c) => c.label === "More than one person")?.active).toBe(true);
  });

  it("classifies each hand and reports nobody when no pose is found", () => {
    const frame = analyzeFrame([], [openHand()], 4 / 3, gestures);
    expect(frame.primary).toBeNull();
    expect(frame.hands).toHaveLength(1);
    expect(frame.hands[0]?.prediction.confidence).toBeGreaterThan(0);
    const summary = summarize(frame);
    expect(summary.posture).toBe("No one in view");
    expect(summary.people).toBe(0);
    expect(summary.hands[0]?.trainingClass).not.toContain("_");
  });
});

describe("summarize", () => {
  it("labels gestures and flags the rude one", () => {
    const summary = summarize({
      people: [],
      primary: null,
      hands: [
        { landmarks: [], prediction: { name: "middle_finger", confidence: 0.93, gesture: "middle_finger" } },
        { landmarks: [], prediction: { name: "two_up", confidence: 0.8, gesture: "peace" } },
        { landmarks: [], prediction: { name: "call", confidence: 0.7, gesture: "other" } },
      ],
    });
    expect(summary.hands.map((h) => [h.label, h.trainingClass, h.rude])).toEqual([
      ["rude gesture", "middle finger", true],
      ["two fingers", "two up", false],
      ["relaxed / other", "call", false],
    ]);
  });
});

describe("createAnalyzer", () => {
  function task() {
    return { detectForVideo: vi.fn(() => ({ landmarks: [] })), close: vi.fn() };
  }

  it("loads the models, falls back to the CPU when the GPU fails, and closes both tasks", async () => {
    const pose = task();
    const hand = task();
    mp.forVisionTasks.mockResolvedValue({});
    mp.poseCreate.mockRejectedValueOnce(new Error("no WebGL2")).mockResolvedValueOnce(pose);
    mp.handCreate.mockResolvedValue(hand);
    const fetchJson = vi.fn().mockResolvedValue(webModel);

    const analyzer = await createAnalyzer(fetchJson);

    expect(fetchJson).toHaveBeenCalledWith(GESTURE_WEIGHTS_URL);
    expect(mp.forVisionTasks.mock.calls[0]?.[0]).toMatch(/tasks-vision@[\d.]+\/wasm$/);
    const delegates = mp.poseCreate.mock.calls.map((c) => (c[1] as { baseOptions: { delegate: string } }).baseOptions.delegate);
    expect(delegates).toEqual(["GPU", "CPU"]);
    expect(mp.poseCreate.mock.calls[0]?.[1]).toMatchObject({
      baseOptions: { modelAssetPath: POSE_MODEL_URL },
      runningMode: "VIDEO",
      numPoses: DEMO_LIMITS.maxPeople,
    });
    expect(mp.handCreate.mock.calls[0]?.[1]).toMatchObject({ baseOptions: { modelAssetPath: HAND_MODEL_URL } });

    // One warm-up frame each while the page still shows "Loading the models".
    expect(pose.detectForVideo).toHaveBeenCalledWith(expect.any(HTMLCanvasElement), 0);
    expect(hand.detectForVideo).toHaveBeenCalledWith(expect.any(HTMLCanvasElement), 0);

    const video = { videoWidth: 960, videoHeight: 540 } as HTMLVideoElement;
    const frame = analyzer.analyze(video, 1234);
    expect(pose.detectForVideo).toHaveBeenCalledWith(video, 1234);
    expect(hand.detectForVideo).toHaveBeenCalledWith(video, 1234);
    expect(frame).toEqual({ people: [], primary: null, hands: [] });

    analyzer.close();
    expect(pose.close).toHaveBeenCalled();
    expect(hand.close).toHaveBeenCalled();
  });

  it("fetches the gesture weights and reports a failed download", async () => {
    mp.forVisionTasks.mockResolvedValue({});
    mp.poseCreate.mockResolvedValue(task());
    mp.handCreate.mockResolvedValue(task());
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce({ ok: true, json: () => Promise.resolve(webModel) }));
    await expect(createAnalyzer()).resolves.toHaveProperty("analyze");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce({ ok: false, status: 404 }));
    await expect(createAnalyzer()).rejects.toThrow(/Could not load \/models\/hand_gestures\.web\.json \(404\)/);
  });
});

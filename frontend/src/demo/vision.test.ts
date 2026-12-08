import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { afterEach, describe, expect, it, vi } from "vitest";
import webModel from "../../public/models/hand_gestures.web.json";
import { GestureModel, type WebGestureModel } from "./gesture";
import { summarize } from "./summary";
import {
  analyzeFrame,
  BLOCKING_PHONE_INTERVAL_MS,
  createAnalyzer,
  DEMO_LIMITS,
  distinctPeople,
  GESTURE_WEIGHTS_URL,
  HAND_MODEL_URL,
  detectionBoxes,
  PHONE_HOLD_MS,
  PHONE_INTERVAL_MS,
  POSE_MODEL_URL,
} from "./vision";
import type { Detections } from "./detector";
import { poseBox } from "./poseFeatures";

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

  it("drops a duplicate skeleton of the same person and keeps a second real one", () => {
    const main = person(0.5, 0.15);
    const ghost = person(0.51, 0.14); // same head, a few pixels off
    const neighbour = person(0.85, 0.08);
    const frame = analyzeFrame([main, ghost, neighbour], [], 1, gestures);
    expect(frame.people).toHaveLength(2);
  });

  it("drops a partial skeleton lying inside the main one", () => {
    const toView = (landmarks: NormalizedLandmark[]) => {
      const keypoints = landmarks.map((p) => [p.x, p.y, p.z, p.visibility ?? 0] as const);
      return { keypoints, box: poseBox(keypoints) };
    };
    const main = toView(person(0.5, 0.2));
    const inner = person(0.5, 0.05);
    inner[0] = lm(0.5, 0.3, 0); // head not seen, so only the box rule applies
    const ghost = toView(inner);
    expect(distinctPeople([main, ghost], 1)).toEqual([main]);
  });

  it("keeps only confident phones and classifies their use", () => {
    const frame = analyzeFrame([person(0.5, 0.15)], [], 1, gestures, [
      { x1: 0.93, y1: 0.85, x2: 0.99, y2: 0.95, score: 0.9 },
      { x1: 0.1, y1: 0.1, x2: 0.2, y2: 0.2, score: 0.1 },
    ]);
    expect(frame.phones).toHaveLength(1);
    expect(frame.phone.use).toBe("in_view");
    expect(summarize(frame).phone.label).toBe("Phone in view");
  });
});

function detection(categoryName: string, score: number, originX: number, originY: number, width: number, height: number) {
  return {
    categories: [{ score, index: 0, categoryName, displayName: "" }],
    keypoints: [],
    boundingBox: { originX, originY, width, height, angle: 0 },
  };
}

describe("detectionBoxes", () => {
  it("normalizes one class's pixel boxes, clips them and skips the rest", () => {
    const detections = [
      detection("cell phone", 0.7, 480, 270, 96, 540),
      detection("person", 0.9, 0, 0, 960, 540),
      { categories: [], keypoints: [] },
    ];
    expect(detectionBoxes(detections, "cell phone", 960, 540)).toEqual([{ x1: 0.5, y1: 0.5, x2: 0.6, y2: 1, score: 0.7 }]);
    expect(detectionBoxes(detections, "person", 960, 540)).toEqual([{ x1: 0, y1: 0, x2: 1, y2: 1, score: 0.9 }]);
    expect(detectionBoxes(detections, "person", 0, 0)).toEqual([]);
  });
});

describe("people the pose model misses", () => {
  // The second-person sample: the subject in the middle, a second person's head in the right corner.
  const subject = { x1: 0.25, y1: 0.25, x2: 0.65, y2: 1, score: 0.82 };
  const corner = { x1: 0.64, y1: 0.01, x2: 1, y2: 0.99, score: 0.9 };

  it("boxes a detected person with no skeleton and counts them", () => {
    const frame = analyzeFrame([person(0.45, 0.12)], [], 16 / 9, gestures, [], [subject, corner]);
    expect(frame.people).toHaveLength(1);
    expect(frame.others).toEqual([corner]);
    expect(frame.peopleCount).toBe(2);
    expect(summarize(frame).cues.find((c) => c.label === "More than one person")?.active).toBe(true);
  });

  it("ignores weak person boxes and matches a skeleton by its box when the nose is hidden", () => {
    const body = person(0.45, 0.12);
    body[0] = lm(0.45, 0.3, 0);
    const frame = analyzeFrame([body], [], 16 / 9, gestures, [], [subject, { ...corner, score: 0.3 }]);
    expect(frame.others).toEqual([]);
    expect(frame.peopleCount).toBe(1);
  });

  it("still counts two detected people when one skeleton sits inside both boxes", () => {
    const wide = { x1: 0, y1: 0, x2: 1, y2: 1, score: 0.8 };
    const frame = analyzeFrame([person(0.5, 0.15)], [], 1, gestures, [], [wide, { ...wide, score: 0.7 }]);
    expect(frame.others).toEqual([]);
    expect(frame.peopleCount).toBe(2);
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
      others: [],
      peopleCount: 0,
      phones: [],
      phone: { use: "none", phone: null },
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
  const FOUND: Detections = {
    phones: [{ x1: 0.1, y1: 0.1, x2: 0.2, y2: 0.3, score: 0.8 }],
    persons: [{ x1: 0.73, y1: 0, x2: 1, y2: 1, score: 0.9 }],
  };
  /** A detector whose answers the test releases by hand, like a worker replying later. */
  function laterDetector() {
    const replies: ((d: Detections) => void)[] = [];
    const detector = {
      detect: vi.fn(() => new Promise<Detections>((resolve) => replies.push(resolve))),
      close: vi.fn(),
      blocking: false,
    };
    const answer = async (d: Detections) => {
      replies.shift()?.(d);
      await Promise.resolve();
      await Promise.resolve();
    };
    return { detector, answer };
  }

  it("loads the models, falls back to the CPU when the GPU fails, and closes every task", async () => {
    const pose = task();
    const hand = task();
    mp.forVisionTasks.mockResolvedValue({});
    mp.poseCreate.mockRejectedValueOnce(new Error("no WebGL2")).mockResolvedValueOnce(pose);
    mp.handCreate.mockResolvedValue(hand);
    const { detector, answer } = laterDetector();
    const fetchJson = vi.fn().mockResolvedValue(webModel);

    const analyzer = await createAnalyzer(fetchJson, () => Promise.resolve(detector));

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
    const first = analyzer.analyze(video, 1000);
    expect(pose.detectForVideo).toHaveBeenCalledWith(video, 1000);
    expect(hand.detectForVideo).toHaveBeenCalledWith(video, 1000);
    expect(detector.detect).toHaveBeenCalledWith(video);
    // The detector answers later; the frame does not wait for it.
    expect(first).toMatchObject({ people: [], primary: null, hands: [], phones: [], peopleCount: 0 });

    // While a detection is running no second one is asked for, even past the interval.
    analyzer.analyze(video, 1000 + PHONE_INTERVAL_MS);
    expect(detector.detect).toHaveBeenCalledTimes(1);
    await answer(FOUND);
    const seen = analyzer.analyze(video, 1000 + PHONE_INTERVAL_MS + 10);
    expect(seen).toMatchObject({ phone: { use: "in_view" }, peopleCount: 1 });
    expect(seen.phones).toEqual(FOUND.phones);
    expect(seen.others).toEqual(FOUND.persons);
    expect(detector.detect).toHaveBeenCalledTimes(2);

    // A phone missed on later frames is held for PHONE_HOLD_MS after the frame it was seen in.
    await answer({ phones: [], persons: [] });
    expect(analyzer.analyze(video, 1000 + PHONE_HOLD_MS).phones).toHaveLength(1);
    const gone = analyzer.analyze(video, 1000 + PHONE_HOLD_MS + 1);
    expect(gone.phones).toEqual([]);
    expect(gone.peopleCount).toBe(0);

    analyzer.close();
    expect(pose.close).toHaveBeenCalled();
    expect(hand.close).toHaveBeenCalled();
    expect(detector.close).toHaveBeenCalled();
  });

  it("keeps the last boxes when a detection fails and asks again", async () => {
    mp.forVisionTasks.mockResolvedValue({});
    mp.poseCreate.mockResolvedValue(task());
    mp.handCreate.mockResolvedValue(task());
    const detector = {
      detect: vi.fn().mockResolvedValue({ phones: [], persons: [] }).mockResolvedValueOnce(FOUND).mockRejectedValueOnce(new Error("lost")),
      close: vi.fn(),
      blocking: false,
    };
    const analyzer = await createAnalyzer(() => Promise.resolve(webModel), () => Promise.resolve(detector));
    const video = { videoWidth: 960, videoHeight: 540 } as HTMLVideoElement;
    const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
    analyzer.analyze(video, 0);
    await settle();
    analyzer.analyze(video, PHONE_INTERVAL_MS);
    await settle();
    expect(analyzer.analyze(video, PHONE_INTERVAL_MS * 2).phones).toEqual(FOUND.phones);
    expect(detector.detect).toHaveBeenCalledTimes(3);
  });

  it("runs a detector that blocks the page once a second instead of four times", async () => {
    mp.forVisionTasks.mockResolvedValue({});
    mp.poseCreate.mockResolvedValue(task());
    mp.handCreate.mockResolvedValue(task());
    const detector = { detect: vi.fn().mockResolvedValue({ phones: [], persons: [] }), close: vi.fn(), blocking: true };
    const analyzer = await createAnalyzer(() => Promise.resolve(webModel), () => Promise.resolve(detector));
    const video = { videoWidth: 960, videoHeight: 540 } as HTMLVideoElement;
    const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
    analyzer.analyze(video, 0);
    await settle();
    analyzer.analyze(video, PHONE_INTERVAL_MS);
    await settle();
    expect(detector.detect).toHaveBeenCalledTimes(1);
    analyzer.analyze(video, BLOCKING_PHONE_INTERVAL_MS);
    expect(detector.detect).toHaveBeenCalledTimes(2);
  });

  it("fetches the gesture weights and reports a failed download", async () => {
    mp.forVisionTasks.mockResolvedValue({});
    mp.poseCreate.mockResolvedValue(task());
    mp.handCreate.mockResolvedValue(task());
    const detector = () => Promise.resolve({ detect: vi.fn(), close: vi.fn(), blocking: false });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce({ ok: true, json: () => Promise.resolve(webModel) }));
    await expect(createAnalyzer(undefined, detector)).resolves.toHaveProperty("analyze");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce({ ok: false, status: 404 }));
    await expect(createAnalyzer(undefined, detector)).rejects.toThrow(/Could not load \/models\/hand_gestures\.web\.json \(404\)/);
  });
});

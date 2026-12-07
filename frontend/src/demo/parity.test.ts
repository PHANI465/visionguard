import { describe, expect, it } from "vitest";
import pkg from "../../package.json";
import webModel from "../../public/models/hand_gestures.web.json";
import fixture from "./fixtures/parity.json";
import { decodeFloats, GestureModel, gestureFor, type WebGestureModel } from "./gesture";
import { computePoseFeatures, poseBox, primaryScore, type Keypoint } from "./poseFeatures";
import { MEDIAPIPE_VERSION } from "./vision";

// Both JSON files come from scripts/export_gesture_web.py, which runs the Python code.
const web = webModel as WebGestureModel;
const model = new GestureModel(web);

describe("gesture model port", () => {
  it("decodes little-endian float32", () => {
    expect(Array.from(decodeFloats("AACAPwAAAMA="))).toEqual([1, -2]);
  });

  it.each(fixture.hands.map((h, i) => [i, h] as const))("matches the Python probabilities (hand %i)", (_, hand) => {
    const landmarks = hand.landmarks as [number, number][];
    const points = landmarks.map(([x, y]) => [x * hand.aspect, y] as const);
    const probs = model.probabilities(points);
    expect(probs).toHaveLength(hand.probabilities.length);
    probs.forEach((p, i) => expect(p).toBeCloseTo(hand.probabilities[i] ?? Number.NaN, 4));
    const prediction = model.predict(landmarks.map(([x, y]) => ({ x, y })), hand.aspect);
    expect(prediction.name).toBe(hand.name);
    expect(prediction.gesture).toBe(hand.gesture);
  });

  it("maps training classes to overlay gestures", () => {
    expect(gestureFor("two_up")).toBe("peace");
    expect(gestureFor("call")).toBe("other");
  });

  it("rejects weights whose last layer does not match the classes", () => {
    expect(() => new GestureModel({ ...web, classes: ["only"] })).toThrow(/one output per class/);
  });
});

describe("pose feature port", () => {
  it.each(fixture.poses.map((p, i) => [i, p] as const))("matches compute_pose_features (pose %i)", (_, pose) => {
    const got = computePoseFeatures(pose.keypoints as unknown as Keypoint[]);
    const want = pose.features;
    const numbers = [
      [got.shoulderAngle, want.shoulder_angle],
      [got.lean, want.lean],
      [got.yaw, want.yaw],
      [got.leftHandFace, want.left_hand_face],
      [got.rightHandFace, want.right_hand_face],
      [got.leftExtension, want.left_extension],
      [got.rightExtension, want.right_extension],
    ] as const;
    for (const [value, expected] of numbers) {
      if (expected === null) expect(Number.isFinite(value)).toBe(false);
      else expect(value).toBeCloseTo(expected, 3);
    }
    expect(got.posture).toBe(want.posture);
    expect([got.nearFace, got.nearEar, got.reaching]).toEqual([want.near_face, want.near_ear, want.reaching]);
  });

  it("boxes visible landmarks and ranks central people first", () => {
    const hidden: Keypoint = [0, 0, 0, 0];
    expect(poseBox([hidden])).toBeNull();
    expect(primaryScore(null)).toBe(0);
    const box = poseBox([[0.4, 0.4, 0, 1], [0.6, 0.6, 0, 1], hidden]);
    expect(box?.x1).toBeCloseTo(0.38);
    expect(box?.y2).toBeCloseTo(0.62);
    const corner = poseBox([[0, 0, 0, 1], [0.24, 0.24, 0, 1]]);
    expect(primaryScore(box)).toBeGreaterThan(primaryScore(corner));
  });
});

describe("MediaPipe runtime", () => {
  it("loads the WASM files of the installed package version", () => {
    expect(pkg.dependencies["@mediapipe/tasks-vision"]).toBe(MEDIAPIPE_VERSION);
  });
});

// Browser port of backend/pose/features.py (compute_pose_features, primary_score) and the
// bounding box from backend/pose/backend.py. src/demo/parity.test.ts checks it against
// the Python results in fixtures/parity.json.
import { at } from "./at";

/** One MediaPipe pose landmark: x, y normalized 0..1, z relative depth, visibility 0..1. */
export type Keypoint = readonly [number, number, number, number];

export type Posture = "upright" | "slouching" | "turning" | "unknown";

export interface PoseFeatures {
  shoulderAngle: number;
  lean: number;
  yaw: number;
  leftHandFace: number; // Infinity when the wrist is not visible
  rightHandFace: number;
  leftExtension: number;
  rightExtension: number;
  posture: Posture;
  nearFace: boolean;
  nearEar: boolean;
  reaching: boolean;
}

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** Backend PoseThresholds (the subset these features use). */
export const POSE_THRESHOLDS = {
  visibility: 0.5,
  bboxPadding: 0.1,
  nearFace: 0.8,
  nearEar: 0.6,
  extended: 0.85,
  outsideSpan: 0.5,
  turning: 0.35,
  slouchAngle: 20,
  noseHeight: 0.35,
  minWidth: 1e-6,
} as const;

const L = {
  NOSE: 0,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_INDEX: 19,
  RIGHT_INDEX: 20,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
} as const;

const degrees = (radians: number) => (radians * 180) / Math.PI;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function computePoseFeatures(kp: readonly Keypoint[], t = POSE_THRESHOLDS): PoseFeatures {
  const x = (i: number) => at(kp, i)[0];
  const y = (i: number) => at(kp, i)[1];
  const visible = (i: number) => at(kp, i)[3] >= t.visibility;
  const distance = (a: number, b: number) =>
    visible(a) && visible(b) ? Math.hypot(x(a) - x(b), y(a) - y(b)) : Infinity;

  const left = L.LEFT_SHOULDER;
  const right = L.RIGHT_SHOULDER;
  const width = distance(left, right);
  if (!Number.isFinite(width) || width < t.minWidth) {
    return {
      shoulderAngle: 0, lean: 0, yaw: 0, leftHandFace: Infinity, rightHandFace: Infinity,
      leftExtension: 0, rightExtension: 0, posture: "unknown", nearFace: false, nearEar: false, reaching: false,
    };
  }

  let dx = x(right) - x(left);
  let dy = y(right) - y(left);
  // Order shoulder endpoints by image x so a level frontal subject reads zero.
  const shoulderAngle = degrees(Math.atan2(dx >= 0 ? dy : -dy, Math.abs(dx)));
  const midX = (x(left) + x(right)) / 2;
  const midY = (y(left) + y(right)) / 2;
  let lean = 0;
  if (visible(L.LEFT_HIP) && visible(L.RIGHT_HIP)) {
    dx = (x(L.LEFT_HIP) + x(L.RIGHT_HIP)) / 2 - midX;
    dy = (y(L.LEFT_HIP) + y(L.RIGHT_HIP)) / 2 - midY;
    lean = degrees(Math.atan2(Math.abs(dx), dy));
  } else if (visible(L.NOSE)) {
    dx = midX - x(L.NOSE);
    dy = midY - y(L.NOSE);
    lean = degrees(Math.atan2(Math.abs(dx), dy));
  }
  const yaw = clamp((at(kp, left)[2] - at(kp, right)[2]) / width, -1, 1);
  const lowNose = visible(L.NOSE) && (midY - y(L.NOSE)) / width < t.noseHeight;
  let posture: Posture = "upright";
  if (Math.abs(yaw) > t.turning) posture = "turning";
  else if (lean > t.slouchAngle || lowNose) posture = "slouching";

  const arm = (shoulder: number, elbow: number, wrist: number, index: number, ear: number) => {
    const handFace = distance(wrist, L.NOSE) / width;
    const length = distance(shoulder, elbow) + distance(elbow, wrist);
    const extension = Number.isFinite(length) && length > 0 ? distance(shoulder, wrist) / length : 0;
    const outside = Math.max(Math.min(x(left), x(right)) - x(wrist), x(wrist) - Math.max(x(left), x(right)));
    return {
      handFace,
      extension: Math.min(1, extension),
      nearFace: Math.min(handFace, distance(index, L.NOSE) / width) < t.nearFace,
      nearEar: distance(wrist, ear) / width < t.nearEar && y(wrist) < y(shoulder),
      reaching: extension > t.extended && outside / width > t.outsideSpan,
    };
  };
  const l = arm(left, L.LEFT_ELBOW, L.LEFT_WRIST, L.LEFT_INDEX, L.LEFT_EAR);
  const r = arm(right, L.RIGHT_ELBOW, L.RIGHT_WRIST, L.RIGHT_INDEX, L.RIGHT_EAR);
  return {
    shoulderAngle, lean, yaw,
    leftHandFace: l.handFace, rightHandFace: r.handFace,
    leftExtension: l.extension, rightExtension: r.extension,
    posture,
    nearFace: l.nearFace || r.nearFace,
    nearEar: l.nearEar || r.nearEar,
    reaching: l.reaching || r.reaching,
  };
}

/** Padded box around the visible landmarks, clipped to the frame; null when none is visible. */
export function poseBox(kp: readonly Keypoint[], t = POSE_THRESHOLDS): Box | null {
  const seen = kp.filter((p) => p[3] >= t.visibility);
  if (seen.length === 0) return null;
  const xs = seen.map((p) => p[0]);
  const ys = seen.map((p) => p[1]);
  const [lowX, highX, lowY, highY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const padX = (highX - lowX) * t.bboxPadding;
  const padY = (highY - lowY) * t.bboxPadding;
  return {
    x1: clamp(lowX - padX, 0, 1), y1: clamp(lowY - padY, 0, 1),
    x2: clamp(highX + padX, 0, 1), y2: clamp(highY + padY, 0, 1),
  };
}

/** Largest, most central person first (backend primary_score). */
export function primaryScore(box: Box | null): number {
  if (!box) return 0;
  const area = (box.x2 - box.x1) * (box.y2 - box.y1);
  const cx = (box.x1 + box.x2) / 2;
  const cy = (box.y1 + box.y2) / 2;
  return area * (1 - Math.hypot(cx - 0.5, cy - 0.5));
}

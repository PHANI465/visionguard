// Phone use for the browser demo: a subset of backend/tracking/phone.py `interaction`.
// The server also has a face box and head pose from the face landmarker; the browser page has
// pose landmarks only, so the face is estimated from the ears and nose, and texting/browsing
// (which need head pitch and yaw) are not told apart from holding.
import type { Box, Keypoint } from "./poseFeatures";
import { POSE_THRESHOLDS } from "./poseFeatures";

export type PhoneUse = "none" | "in_view" | "in_hand" | "shown" | "at_ear";

/** A detector box with its score, in normalized image coordinates. */
export interface ScoredBox extends Box {
  score: number;
}

export type PhoneBox = ScoredBox;

/** Backend PhoneThresholds (the subset used here) plus the browser detector's score floor. */
export const PHONE_THRESHOLDS = {
  // EfficientDet-Lite2 "cell phone" on data/sample_videos: a phone held flat in the hand scores
  // 0.3-0.65, one at the ear 0.54-0.75, and no frame without a phone scored above 0.25.
  minScore: 0.3,
  handDistance: 0.12, // x person height
  upperBodyFraction: 0.3,
  faceDistance: 0.55, // ear range, x face height
  callMaxFaceAreas: 0.8, // bigger than this many face areas: shown to the camera, not at the ear
  callSideOffset: 1 / 3, // a call sits at least this many face widths beside the face centre
  faceHeightPerEarSpan: 1.3, // no face box in the browser: face height estimated from the ears
  heldReach: 0.5, // hands out of view: a phone this many body widths either side of the body is held
} as const;

const NOSE = 0;
const EARS = [7, 8] as const;
const HAND_POINTS = [15, 16, 19, 20, 21, 22] as const; // wrists, index and thumb tips

type Point = readonly [number, number];

/** Distance from a point to a box (0 inside), in the same units as both. */
export function boxDistance([x, y]: Point, box: Box): number {
  return Math.hypot(Math.max(box.x1 - x, x - box.x2, 0), Math.max(box.y1 - y, y - box.y2, 0));
}

export interface PhoneResult {
  use: PhoneUse;
  phone: PhoneBox | null;
}

/**
 * Classify the primary person's phone use in one frame. Coordinates are normalized image
 * coordinates; x is scaled by `aspect` internally so distances are isotropic.
 */
export function phoneUse(
  person: { keypoints: readonly Keypoint[]; box: Box | null } | null,
  phones: readonly PhoneBox[],
  hands: readonly (readonly { x: number; y: number }[])[],
  aspect: number,
  t = PHONE_THRESHOLDS,
): PhoneResult {
  const scale = (b: PhoneBox | Box): Box => ({ x1: b.x1 * aspect, y1: b.y1, x2: b.x2 * aspect, y2: b.y2 });
  const usable = phones.filter((p) => p.score >= t.minScore);
  if (usable.length === 0) return { use: "none", phone: null };
  if (!person?.box) return { use: "in_view", phone: usable[0] ?? null };

  const body = scale(person.box);
  const centre: Point = [(body.x1 + body.x2) / 2, (body.y1 + body.y2) / 2];
  const ranked = [...usable].sort((a, b) => boxDistance(centre, scale(a)) - boxDistance(centre, scale(b)));
  const phone = ranked[0] ?? null;
  if (!phone) return { use: "none", phone: null };
  const box = scale(phone);

  const seen = (i: number): Point | null => {
    const p = person.keypoints[i];
    return p && p[3] >= POSE_THRESHOLDS.visibility ? [p[0] * aspect, p[1]] : null;
  };
  const ears = EARS.map(seen).filter((p): p is Point => p !== null);
  const handPoints: Point[] = [
    ...hands.flatMap((hand) => hand.map((p) => [p.x * aspect, p.y] as const)),
    ...HAND_POINTS.map(seen).filter((p): p is Point => p !== null),
  ];
  const personHeight = body.y2 - body.y1;

  const [earA, earB] = ears;
  const face =
    earA && earB
      ? (() => {
          const width = Math.hypot(earA[0] - earB[0], earA[1] - earB[1]);
          const nose = seen(NOSE);
          const cx = nose ? nose[0] : (earA[0] + earB[0]) / 2;
          const cy = nose ? nose[1] : (earA[1] + earB[1]) / 2;
          return { cx, cy, width, height: width * t.faceHeightPerEarSpan };
        })()
      : null;
  const earRange = (face ? face.height : personHeight * t.upperBodyFraction) * t.faceDistance;

  const nearHand = handPoints.some((p) => boxDistance(p, box) <= personHeight * t.handDistance);
  const atEar = ears.some((ear) => boxDistance(ear, box) <= earRange);
  const coversFace = face !== null && boxDistance([face.cx, face.cy], box) === 0;
  // The server's veto: in front of the face, or too big for a phone at head depth, is not a call.
  const notACall =
    face !== null &&
    (coversFace ||
      Math.abs((box.x1 + box.x2) / 2 - face.cx) < face.width * t.callSideOffset ||
      (box.x2 - box.x1) * (box.y2 - box.y1) > face.width * face.height * t.callMaxFaceAreas);
  // With the hands out of view, a phone in front of the body below the chin is still held.
  const chin = face ? face.cy + face.height / 2 : body.y1 + personHeight * t.upperBodyFraction;
  const [cx, cy] = [(box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2];
  const reach = (body.x2 - body.x1) * t.heldReach;
  const heldOutOfView = handPoints.length === 0 && cy > chin && cx >= body.x1 - reach && cx <= body.x2 + reach;

  if (atEar && !notACall) return { use: "at_ear", phone };
  if (coversFace) return { use: "shown", phone };
  if (nearHand || heldOutOfView) return { use: "in_hand", phone };
  return { use: "in_view", phone };
}

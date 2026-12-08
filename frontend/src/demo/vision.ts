// In-browser perception for the "Try it live" page: MediaPipe pose and hand landmarkers (the
// same models the server runs), a COCO phone detector, and the ported pose features, gesture
// MLP and phone-use rules. Frames stay in the browser; only the model files are downloaded.
import {
  FilesetResolver,
  HandLandmarker,
  ObjectDetector,
  PoseLandmarker,
  type Detection,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision";
import { GestureModel, type GesturePrediction, type WebGestureModel } from "./gesture";
import { PHONE_THRESHOLDS, phoneUse, type PhoneBox, type PhoneResult, type ScoredBox } from "./phone";
import { computePoseFeatures, POSE_THRESHOLDS, poseBox, primaryScore, type Box, type Keypoint, type PoseFeatures } from "./poseFeatures";

/** Must equal the @mediapipe/tasks-vision version in package.json (checked by a test). */
export const MEDIAPIPE_VERSION = "1.3.0";
const WASM_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const GOOGLE_MODELS = "https://storage.googleapis.com/mediapipe-models";
// The server uses the full pose model; the lite one keeps the demo smooth on laptops and phones.
export const POSE_MODEL_URL = `${GOOGLE_MODELS}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`;
export const HAND_MODEL_URL = `${GOOGLE_MODELS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`;
// The server finds phones with YOLOv8s + CLIP; in the browser EfficientDet-Lite2 (COCO) stands in.
// Lite0 scored a phone held to the camera at 0.25, Lite2 at 0.73.
export const PHONE_MODEL_URL = `${GOOGLE_MODELS}/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite`;
export const GESTURE_WEIGHTS_URL = "/models/hand_gestures.web.json";
export const DEMO_LIMITS = { maxPeople: 2, maxHands: 2, maxDetections: 6 } as const;
// The object detector is the slowest model, so it runs 4 times a second and its last boxes are
// reused in between (phones move slowly next to hands).
export const PHONE_INTERVAL_MS = 250;
// A phone in the hand is missed on some frames (fingers cover it), so a detected phone is kept
// for this long after it was last seen, like the server's dwell smoothing.
export const PHONE_HOLD_MS = 1000;
// The pose model misses people who are half out of frame (a head in a corner); the detector's
// "person" class finds them. At 0.5 its count matched data/sample_videos/people.csv on every
// sampled frame.
export const PERSON_MIN_SCORE = 0.5;
// The lite pose model sometimes returns a second, partial skeleton of the same person. A pose
// whose box lies this much inside a bigger one is treated as that duplicate.
const DUPLICATE_INSIDE = 0.8;
const DUPLICATE_HEAD_WIDTHS = 0.5; // backend PoseThresholds.duplicate_head_widths
const WARM_UP_SIZE = 64; // px; any size compiles the shaders

export interface PersonView {
  keypoints: Keypoint[];
  box: Box | null;
}

export interface HandView {
  landmarks: { x: number; y: number }[];
  prediction: GesturePrediction;
}

export interface FrameAnalysis {
  people: PersonView[]; // primary subject first
  others: ScoredBox[]; // people the detector found but the pose model did not
  peopleCount: number;
  primary: PoseFeatures | null;
  hands: HandView[];
  phones: PhoneBox[];
  phone: PhoneResult;
}

const clip01 = (v: number) => Math.min(1, Math.max(0, v));

function area(b: Box): number {
  return Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
}

function fractionInside(inner: Box, outer: Box): number {
  const overlap = area({
    x1: Math.max(inner.x1, outer.x1),
    y1: Math.max(inner.y1, outer.y1),
    x2: Math.min(inner.x2, outer.x2),
    y2: Math.min(inner.y2, outer.y2),
  });
  return overlap / Math.max(area(inner), 1e-9);
}

/**
 * Drop duplicate skeletons (backend distinct_poses: two noses within half a head width), plus
 * the lite model's partial ghosts: a smaller box lying mostly inside a kept one.
 */
export function distinctPeople(ranked: readonly PersonView[], aspect: number): PersonView[] {
  const kept: PersonView[] = [];
  const heads: { x: number; y: number; span: number }[] = [];
  for (const person of ranked) {
    const [nose, left, right] = [0, 7, 8].map((i) => person.keypoints[i]);
    const headSeen = [nose, left, right].every((p) => p !== undefined && p[3] >= POSE_THRESHOLDS.visibility);
    if (headSeen && nose && left && right) {
      const x = nose[0] * aspect;
      const y = nose[1];
      const span = Math.hypot((left[0] - right[0]) * aspect, left[1] - right[1]);
      if (heads.some((h) => Math.hypot(x - h.x, y - h.y) < DUPLICATE_HEAD_WIDTHS * Math.min(span, h.span))) continue;
      heads.push({ x, y, span });
    }
    const box = person.box;
    if (box && kept.some((k) => k.box && area(k.box) > area(box) && fractionInside(box, k.box) >= DUPLICATE_INSIDE)) continue;
    kept.push(person);
  }
  return kept;
}

/** MediaPipe pixel-space detections of one class -> normalized boxes. */
export function detectionBoxes(
  detections: readonly Detection[],
  category: string,
  width: number,
  height: number,
): ScoredBox[] {
  return detections.flatMap((d) => {
    const b = d.boundingBox;
    const top = d.categories[0];
    if (!b || !top || top.categoryName !== category || width <= 0 || height <= 0) return [];
    return [{
      x1: clip01(b.originX / width),
      y1: clip01(b.originY / height),
      x2: clip01((b.originX + b.width) / width),
      y2: clip01((b.originY + b.height) / height),
      score: top.score,
    }];
  });
}

/** Where a skeleton sits for matching it to a detector box: the nose, else its box centre. */
function anchor(person: PersonView): readonly [number, number] | null {
  const nose = person.keypoints[0];
  if (nose && nose[3] >= POSE_THRESHOLDS.visibility) return [nose[0], nose[1]];
  const b = person.box;
  return b ? [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2] : null;
}

/** Detector people with no skeleton inside their box. */
export function untrackedPeople(people: readonly PersonView[], persons: readonly ScoredBox[]): ScoredBox[] {
  const anchors = people.map(anchor).filter((a): a is readonly [number, number] => a !== null);
  return persons.filter(
    (box) =>
      box.score >= PERSON_MIN_SCORE &&
      !anchors.some(([x, y]) => x >= box.x1 && x <= box.x2 && y >= box.y1 && y <= box.y2),
  );
}

/** Raw landmarker output -> what the page shows, the way the server pipeline derives it. */
export function analyzeFrame(
  poses: readonly NormalizedLandmark[][],
  hands: readonly NormalizedLandmark[][],
  aspect: number,
  gestures: GestureModel,
  phones: readonly PhoneBox[] = [],
  persons: readonly ScoredBox[] = [],
): FrameAnalysis {
  const ranked = poses
    .map((landmarks) => {
      const keypoints = landmarks.map((p) => [clip01(p.x), clip01(p.y), p.z, p.visibility ?? 0] as const);
      return { keypoints, box: poseBox(keypoints) };
    })
    .sort((a, b) => primaryScore(b.box) - primaryScore(a.box));
  const people = distinctPeople(ranked, aspect);
  const handViews = hands.map((landmarks) => {
    const points = landmarks.map((p) => ({ x: clip01(p.x), y: clip01(p.y) }));
    return { landmarks: points, prediction: gestures.predict(points, aspect) };
  });
  const shownPhones = phones.filter((p) => p.score >= PHONE_THRESHOLDS.minScore);
  const others = untrackedPeople(people, persons);
  const detected = persons.filter((p) => p.score >= PERSON_MIN_SCORE).length;
  return {
    people,
    others,
    peopleCount: Math.max(people.length + others.length, detected),
    primary: people[0] ? computePoseFeatures(people[0].keypoints) : null,
    hands: handViews,
    phones: shownPhones,
    phone: phoneUse(people[0] ?? null, shownPhones, handViews.map((h) => h.landmarks), aspect),
  };
}

export interface Analyzer {
  analyze(video: HTMLVideoElement, timestampMs: number): FrameAnalysis;
  close(): void;
}

type Delegate = "GPU" | "CPU";

async function withFallback<T>(create: (delegate: Delegate) => Promise<T>): Promise<T> {
  try {
    return await create("GPU");
  } catch {
    // No WebGL2 (or a blocked GPU): the CPU path is slower but works everywhere.
    return create("CPU");
  }
}

export async function createAnalyzer(fetchJson: (url: string) => Promise<unknown> = defaultFetchJson): Promise<Analyzer> {
  const [fileset, weights] = await Promise.all([
    FilesetResolver.forVisionTasks(WASM_BASE),
    fetchJson(GESTURE_WEIGHTS_URL),
  ]);
  const gestures = new GestureModel(weights as WebGestureModel);
  const pose = await withFallback((delegate) =>
    PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate },
      runningMode: "VIDEO",
      numPoses: DEMO_LIMITS.maxPeople,
    }),
  );
  const hand = await withFallback((delegate) =>
    HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate },
      runningMode: "VIDEO",
      numHands: DEMO_LIMITS.maxHands,
    }),
  );
  const objects = await withFallback((delegate) =>
    ObjectDetector.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: PHONE_MODEL_URL, delegate },
      runningMode: "VIDEO",
      categoryAllowlist: ["cell phone", "person"],
      scoreThreshold: Math.min(PHONE_THRESHOLDS.minScore, PERSON_MIN_SCORE),
      maxResults: DEMO_LIMITS.maxDetections,
    }),
  );
  // The first frame compiles the GPU shaders (seconds on a cold cache); do it while the page
  // still says "Loading the models" rather than freezing the live view.
  const blank = document.createElement("canvas");
  blank.width = WARM_UP_SIZE;
  blank.height = WARM_UP_SIZE;
  pose.detectForVideo(blank, 0);
  hand.detectForVideo(blank, 0);
  objects.detectForVideo(blank, 0);
  let phones: PhoneBox[] = [];
  let persons: ScoredBox[] = [];
  let lastDetectMs = -Infinity;
  let phoneSeenMs = -Infinity;
  return {
    analyze(video, timestampMs) {
      const width = video.videoWidth;
      const height = video.videoHeight;
      const aspect = width / Math.max(1, height);
      const poses = pose.detectForVideo(video, timestampMs).landmarks;
      const hands = hand.detectForVideo(video, timestampMs).landmarks;
      if (timestampMs - lastDetectMs >= PHONE_INTERVAL_MS) {
        const { detections } = objects.detectForVideo(video, timestampMs);
        persons = detectionBoxes(detections, "person", width, height);
        const found = detectionBoxes(detections, "cell phone", width, height);
        if (found.length > 0) {
          phones = found;
          phoneSeenMs = timestampMs;
        } else if (timestampMs - phoneSeenMs > PHONE_HOLD_MS) {
          phones = [];
        }
        lastDetectMs = timestampMs;
      }
      return analyzeFrame(poses, hands, aspect, gestures, phones, persons);
    },
    close() {
      pose.close();
      hand.close();
      objects.close();
    },
  };
}

async function defaultFetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  return response.json();
}

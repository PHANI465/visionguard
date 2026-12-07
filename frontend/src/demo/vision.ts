// In-browser perception for the "Try it live" page: MediaPipe pose and hand landmarkers (the
// same models the server runs) plus the ported pose features and gesture MLP. Frames stay in
// the browser; only the model files are downloaded.
import { FilesetResolver, HandLandmarker, PoseLandmarker, type NormalizedLandmark } from "@mediapipe/tasks-vision";
import { GestureModel, type GesturePrediction, type WebGestureModel } from "./gesture";
import { computePoseFeatures, poseBox, primaryScore, type Box, type Keypoint, type PoseFeatures } from "./poseFeatures";

/** Must equal the @mediapipe/tasks-vision version in package.json (checked by a test). */
export const MEDIAPIPE_VERSION = "1.3.0";
const WASM_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const GOOGLE_MODELS = "https://storage.googleapis.com/mediapipe-models";
// The server uses the full pose model; the lite one keeps the demo smooth on laptops and phones.
export const POSE_MODEL_URL = `${GOOGLE_MODELS}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`;
export const HAND_MODEL_URL = `${GOOGLE_MODELS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`;
export const GESTURE_WEIGHTS_URL = "/models/hand_gestures.web.json";
export const DEMO_LIMITS = { maxPeople: 2, maxHands: 2 } as const;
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
  primary: PoseFeatures | null;
  hands: HandView[];
}

const clip01 = (v: number) => Math.min(1, Math.max(0, v));

/** Raw landmarker output -> what the page shows, the way the server pipeline derives it. */
export function analyzeFrame(
  poses: readonly NormalizedLandmark[][],
  hands: readonly NormalizedLandmark[][],
  aspect: number,
  gestures: GestureModel,
): FrameAnalysis {
  const people = poses
    .map((landmarks) => {
      const keypoints = landmarks.map((p) => [clip01(p.x), clip01(p.y), p.z, p.visibility ?? 0] as const);
      return { keypoints, box: poseBox(keypoints) };
    })
    .sort((a, b) => primaryScore(b.box) - primaryScore(a.box));
  const handViews = hands.map((landmarks) => {
    const points = landmarks.map((p) => ({ x: clip01(p.x), y: clip01(p.y) }));
    return { landmarks: points, prediction: gestures.predict(points, aspect) };
  });
  return { people, primary: people[0] ? computePoseFeatures(people[0].keypoints) : null, hands: handViews };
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
  // The first frame compiles the GPU shaders (seconds on a cold cache); do it while the page
  // still says "Loading the models" rather than freezing the live view.
  const blank = document.createElement("canvas");
  blank.width = WARM_UP_SIZE;
  blank.height = WARM_UP_SIZE;
  pose.detectForVideo(blank, 0);
  hand.detectForVideo(blank, 0);
  return {
    analyze(video, timestampMs) {
      const aspect = video.videoWidth / Math.max(1, video.videoHeight);
      const poses = pose.detectForVideo(video, timestampMs).landmarks;
      const hands = hand.detectForVideo(video, timestampMs).landmarks;
      return analyzeFrame(poses, hands, aspect, gestures);
    },
    close() {
      pose.close();
      hand.close();
    },
  };
}

async function defaultFetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  return response.json();
}

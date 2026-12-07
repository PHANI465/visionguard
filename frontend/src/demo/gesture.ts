// Browser port of backend/hands/learned.py: the HaGRIDv2-trained gesture MLP.
// The weights come from scripts/export_gesture_web.py; src/demo/parity.test.ts checks this port
// against probabilities computed by the Python code.
import { at } from "./at";

export interface WebLayer {
  inputs: number;
  outputs: number;
  w: string;
  b: string;
}

export interface WebGestureModel {
  licence: string;
  classes: string[];
  temperature: number;
  mean: string;
  std: string;
  layers: WebLayer[];
}

/** One landmark in pixel proportions: x already multiplied by the frame aspect. */
export type Point = readonly [number, number];

const WRIST = 0;
const MIDDLE_MCP = 9;
const THUMB_TIP = 4;
const CHAINS = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [0, 9, 10, 11, 12],
  [0, 13, 14, 15, 16],
  [0, 17, 18, 19, 20],
] as const;
const TIPS = [8, 12, 16, 20] as const;
const EPSILON = 1e-6;

// Training class -> the gesture the signals and overlay use (backend TO_GESTURE).
const TO_GESTURE: Record<string, string> = {
  palm: "open_palm",
  stop: "open_palm",
  four: "open_palm",
  fist: "fist",
  one: "point",
  point: "point",
  peace: "peace",
  two_up: "peace",
  like: "thumb",
  dislike: "thumb",
  middle_finger: "middle_finger",
  ok: "pinch",
};

/** Backend LearnedGestureThresholds. */
export const GESTURE_THRESHOLDS = {
  minConfidence: 0.6,
  // A rude gesture is reported, so it needs more certainty than the rest.
  middleFingerConfidence: 0.8,
} as const;

export interface GesturePrediction {
  name: string;
  confidence: number;
  gesture: string;
}

export function decodeFloats(base64: string): Float32Array {
  const binary = atob(base64);
  const view = new DataView(new ArrayBuffer(binary.length));
  for (let i = 0; i < binary.length; i += 1) view.setUint8(i, binary.charCodeAt(i));
  const out = new Float32Array(binary.length / 4);
  for (let i = 0; i < out.length; i += 1) out[i] = view.getFloat32(i * 4, true);
  return out;
}

function gap(p: readonly Point[], a: number, b: number): number {
  const [ax, ay] = at(p, a);
  const [bx, by] = at(p, b);
  return Math.hypot(ax - bx, ay - by);
}

/** Wrist at 0, wrist->middle knuckle along -y, palm length 1. */
export function rotateUpright(points: readonly Point[]): Point[] {
  const [wx, wy] = at(points, WRIST);
  const [mx, my] = at(points, MIDDLE_MCP);
  const size = Math.max(Math.hypot(mx - wx, my - wy), EPSILON);
  const c = -(my - wy) / size;
  const s = -(mx - wx) / size;
  return points.map(([x, y]) => {
    const px = x - wx;
    const py = y - wy;
    return [(c * px - s * py) / size, (s * px + c * py) / size] as const;
  });
}

function jointAngles(p: readonly Point[]): number[] {
  const out: number[] = [];
  for (const chain of CHAINS) {
    const bones = chain.slice(1).map((joint, i) => {
      const [x1, y1] = at(p, at(chain, i));
      const [x2, y2] = at(p, joint);
      const length = Math.max(Math.hypot(x2 - x1, y2 - y1), EPSILON);
      return [(x2 - x1) / length, (y2 - y1) / length] as const;
    });
    for (let i = 0; i < bones.length - 1; i += 1) {
      const [ax, ay] = at(bones, i);
      const [bx, by] = at(bones, i + 1);
      out.push(Math.acos(Math.min(1, Math.max(-1, ax * bx + ay * by))) / Math.PI);
    }
  }
  return out;
}

/** 21 landmarks in pixel proportions -> the 62 features the MLP was trained on. */
export function handFeatures(points: readonly Point[]): number[] {
  const p = rotateUpright(points);
  const coords = p.slice(1).flatMap(([x, y]) => [x, y]);
  const thumbGaps = TIPS.map((tip) => gap(p, THUMB_TIP, tip));
  const tipGaps = TIPS.slice(1).map((tip, i) => gap(p, at(TIPS, i), tip));
  return [...coords, ...jointAngles(p), ...thumbGaps, ...tipGaps];
}

export function mirror(points: readonly Point[]): Point[] {
  return points.map(([x, y]) => [-x, y] as const);
}

export function gestureFor(name: string): string {
  return TO_GESTURE[name] ?? "other";
}

interface Layer {
  inputs: number;
  outputs: number;
  w: Float32Array;
  b: Float32Array;
}

export class GestureModel {
  readonly classes: string[];
  private readonly layers: Layer[];
  private readonly mean: Float32Array;
  private readonly std: Float32Array;
  private readonly temperature: number;

  constructor(web: WebGestureModel) {
    this.classes = web.classes;
    this.temperature = web.temperature;
    this.mean = decodeFloats(web.mean);
    this.std = decodeFloats(web.std);
    this.layers = web.layers.map((l) => ({ inputs: l.inputs, outputs: l.outputs, w: decodeFloats(l.w), b: decodeFloats(l.b) }));
    const last = this.layers[this.layers.length - 1];
    if (!last || last.outputs !== this.classes.length) throw new Error("the last layer must have one output per class");
  }

  private softmax(features: readonly number[]): number[] {
    let h = features.map((v, i) => (v - at(this.mean, i)) / at(this.std, i));
    this.layers.forEach((layer, index) => {
      const next = Array.from(layer.b);
      for (let i = 0; i < layer.inputs; i += 1) {
        const x = at(h, i);
        if (x === 0) continue; // ReLU zeros contribute nothing
        const row = i * layer.outputs;
        for (let j = 0; j < layer.outputs; j += 1) next[j] = at(next, j) + x * at(layer.w, row + j);
      }
      h = index < this.layers.length - 1 ? next.map((v) => Math.max(v, 0)) : next;
    });
    const z = h.map((v) => v / this.temperature);
    const top = Math.max(...z);
    const e = z.map((v) => Math.exp(v - top));
    const total = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / total);
  }

  /** Class probabilities, averaged over the hand and its mirror image (left and right alike). */
  probabilities(points: readonly Point[]): number[] {
    const direct = this.softmax(handFeatures(points));
    const mirrored = this.softmax(handFeatures(mirror(points)));
    return direct.map((v, i) => (v + at(mirrored, i)) / 2);
  }

  /** `landmarks`: 21 normalized image points; `aspect`: frame width / height. */
  predict(landmarks: readonly { x: number; y: number }[], aspect: number): GesturePrediction {
    const probs = this.probabilities(landmarks.map((p) => [p.x * aspect, p.y] as const));
    let best = 0;
    probs.forEach((p, i) => {
      if (p > at(probs, best)) best = i;
    });
    const name = at(this.classes, best);
    const confidence = at(probs, best);
    const gesture = gestureFor(name);
    const needed = gesture === "middle_finger" ? GESTURE_THRESHOLDS.middleFingerConfidence : GESTURE_THRESHOLDS.minConfidence;
    return { name, confidence, gesture: confidence >= needed ? gesture : "other" };
  }
}

// The phone and person detector for the "Try it live" page. It runs on the CPU in a Web Worker:
// on the GPU delegate (tested on Intel Iris Xe) EfficientDet scored a phone held up to the camera
// at 0.16-0.26 against 0.50 on the CPU, for both the int8 and the float models, and a CPU run
// (200-400 ms) on the page's own thread holds up the live view for that long.
import { FilesetResolver, ObjectDetector, type Detection } from "@mediapipe/tasks-vision";
import { PHONE_THRESHOLDS, type ScoredBox } from "./phone";

/** Must equal the @mediapipe/tasks-vision version in package.json (checked by a test). */
export const MEDIAPIPE_VERSION = "1.3.0";
export const WASM_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
export const GOOGLE_MODELS = "https://storage.googleapis.com/mediapipe-models";
// The server finds phones with YOLOv8s + CLIP; in the browser EfficientDet-Lite2 (COCO) stands in.
// Lite0 scored a phone held to the camera at 0.25, Lite2 at 0.73.
export const PHONE_MODEL_URL = `${GOOGLE_MODELS}/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite`;
export const MAX_DETECTIONS = 6;
// The pose model misses people who are half out of frame (a head in a corner); the detector's
// "person" class finds them. At 0.5 its count matched data/sample_videos/people.csv on every
// sampled frame.
export const PERSON_MIN_SCORE = 0.5;

export interface Detections {
  phones: ScoredBox[];
  persons: ScoredBox[];
}

const clip01 = (v: number) => Math.min(1, Math.max(0, v));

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

export function splitDetections(detections: readonly Detection[], width: number, height: number): Detections {
  return {
    phones: detectionBoxes(detections, "cell phone", width, height),
    persons: detectionBoxes(detections, "person", width, height),
  };
}

export async function createObjectDetector(): Promise<ObjectDetector> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
  return ObjectDetector.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: PHONE_MODEL_URL, delegate: "CPU" },
    runningMode: "IMAGE",
    categoryAllowlist: ["cell phone", "person"],
    scoreThreshold: Math.min(PHONE_THRESHOLDS.minScore, PERSON_MIN_SCORE),
    maxResults: MAX_DETECTIONS,
  });
}

export type DetectorRequest = { type: "init" } | { type: "detect"; id: number; image: ImageBitmap | VideoFrame };
export type DetectorReply =
  | { type: "ready" }
  | ({ type: "result"; id: number } & Detections)
  | { type: "error"; id?: number; message: string };

/** The part of a dedicated worker's global scope the detector worker uses. */
export interface WorkerScope {
  postMessage(message: DetectorReply): void;
  onmessage: ((event: MessageEvent<DetectorRequest>) => void) | null;
}

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** The worker side: load the detector on "init", answer each "detect" with boxes. */
export function serveDetector(
  scope: WorkerScope,
  create: () => Promise<Pick<ObjectDetector, "detect">> = createObjectDetector,
): void {
  let detector: Pick<ObjectDetector, "detect"> | null = null;
  const handle = async (request: DetectorRequest) => {
    if (request.type === "init") {
      try {
        detector ??= await create();
        scope.postMessage({ type: "ready" });
      } catch (error) {
        scope.postMessage({ type: "error", message: messageOf(error) });
      }
      return;
    }
    const { id, image } = request;
    let bitmap: ImageBitmap | null = null;
    try {
      if (!detector) throw new Error("The detector was used before it loaded.");
      bitmap = "displayWidth" in image ? await createImageBitmap(image) : image;
      const { detections } = detector.detect(bitmap);
      scope.postMessage({ type: "result", id, ...splitDetections(detections, bitmap.width, bitmap.height) });
    } catch (error) {
      scope.postMessage({ type: "error", id, message: messageOf(error) });
    } finally {
      image.close();
      if (bitmap !== image) bitmap?.close();
    }
  };
  scope.onmessage = (event) => {
    void handle(event.data);
  };
}

/** What the analyzer asks for: boxes for the current video frame. */
export interface PhoneDetector {
  detect(video: HTMLVideoElement): Promise<Detections>;
  close(): void;
  /** True when detection runs on the page's own thread and stalls the live view while it runs. */
  blocking: boolean;
}

/**
 * The current video frame, ready to transfer. A VideoFrame references the decoded frame and the
 * worker converts it; ImageBitmap is the fallback for browsers without VideoFrame.
 */
export async function grabFrame(video: HTMLVideoElement): Promise<ImageBitmap | VideoFrame> {
  return typeof VideoFrame === "function" ? new VideoFrame(video) : createImageBitmap(video);
}

// A classic worker: MediaPipe loads its WASM glue with importScripts, and in a module worker its
// import() fallback leaves the glue's globals unset ("ModuleFactory not set"). Vite bundles it as
// an IIFE in the build; in `npm run dev` it cannot start and the page falls back to inPageDetector.
function spawnWorker(): Worker {
  return new Worker(new URL("./detector.worker.ts", import.meta.url));
}

/** The page side of the worker. Resolves once the model has loaded in the worker. */
export function workerDetector(makeWorker: () => Worker = spawnWorker): Promise<PhoneDetector> {
  const worker = makeWorker();
  const pending = new Map<number, { resolve: (d: Detections) => void; reject: (e: Error) => void }>();
  let nextId = 0;
  return new Promise((resolve, reject) => {
    const fail = (message: string) => {
      const error = new Error(message);
      reject(error);
      for (const waiter of pending.values()) waiter.reject(error);
      pending.clear();
    };
    worker.onerror = (event) => {
      event.preventDefault();
      worker.terminate();
      fail(event.message || "The detector worker failed to start.");
    };
    worker.onmessage = ({ data }: MessageEvent<DetectorReply>) => {
      if (data.type === "ready") {
        resolve({
          async detect(video) {
            const image = await grabFrame(video);
            const id = nextId++;
            return new Promise<Detections>((done, failed) => {
              pending.set(id, { resolve: done, reject: failed });
              worker.postMessage({ type: "detect", id, image } satisfies DetectorRequest, [image]);
            });
          },
          close() {
            worker.terminate();
            pending.clear();
          },
          blocking: false,
        });
        return;
      }
      if (data.id === undefined) {
        if (data.type === "error") fail(data.message);
        return;
      }
      const waiter = pending.get(data.id);
      pending.delete(data.id);
      if (data.type === "result") waiter?.resolve({ phones: data.phones, persons: data.persons });
      else waiter?.reject(new Error(data.message));
    };
    worker.postMessage({ type: "init" } satisfies DetectorRequest);
  });
}

/** Same detector on the page's own thread, for browsers that cannot start the worker. */
export async function inPageDetector(create = createObjectDetector): Promise<PhoneDetector> {
  const detector = await create();
  return {
    detect(video) {
      const { detections } = detector.detect(video);
      return Promise.resolve(splitDetections(detections, video.videoWidth, video.videoHeight));
    },
    close() {
      detector.close();
    },
    blocking: true,
  };
}

export async function createPhoneDetector(
  inWorker: () => Promise<PhoneDetector> = workerDetector,
  inPage: () => Promise<PhoneDetector> = inPageDetector,
): Promise<PhoneDetector> {
  try {
    return await inWorker();
  } catch (error) {
    // Still detects, but each run stalls the live view, so the analyzer runs it less often.
    console.warn(`Phone detector worker unavailable, detecting on the page: ${messageOf(error)}`);
    return inPage();
  }
}

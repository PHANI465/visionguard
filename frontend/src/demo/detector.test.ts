import type { Detection } from "@mediapipe/tasks-vision";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  createObjectDetector,
  createPhoneDetector,
  grabFrame,
  inPageDetector,
  PHONE_MODEL_URL,
  serveDetector,
  workerDetector,
  type DetectorReply,
  type DetectorRequest,
  type PhoneDetector,
  type WorkerScope,
} from "./detector";

const mp = vi.hoisted(() => ({ forVisionTasks: vi.fn(), objectCreate: vi.fn() }));
vi.mock("@mediapipe/tasks-vision", () => ({
  FilesetResolver: { forVisionTasks: mp.forVisionTasks },
  ObjectDetector: { createFromOptions: mp.objectCreate },
}));

function detection(categoryName: string, score: number, x: number, y: number, w: number, h: number): Detection {
  return {
    categories: [{ score, index: 0, categoryName, displayName: "" }],
    keypoints: [],
    boundingBox: { originX: x, originY: y, width: w, height: h, angle: 0 },
  };
}
const DETECTIONS = [detection("cell phone", 0.6, 100, 50, 100, 200), detection("person", 0.9, 0, 0, 1000, 500)];
const BOXES = {
  phones: [{ x1: 0.1, y1: 0.1, x2: 0.2, y2: 0.5, score: 0.6 }],
  persons: [{ x1: 0, y1: 0, x2: 1, y2: 1, score: 0.9 }],
};

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

afterEach(() => {
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe("detector worker side", () => {
  function scope() {
    const replies: DetectorReply[] = [];
    const s: WorkerScope = { postMessage: (m) => replies.push(m), onmessage: null };
    const send = async (data: DetectorRequest) => {
      s.onmessage?.({ data } as MessageEvent<DetectorRequest>);
      await settle();
    };
    return { s, replies, send };
  }
  const bitmap = () => ({ width: 1000, height: 500, close: vi.fn() }) as unknown as ImageBitmap;

  it("loads once, answers each frame with normalized boxes and frees the frame", async () => {
    const { s, replies, send } = scope();
    const create = vi.fn().mockResolvedValue({ detect: () => ({ detections: DETECTIONS }) });
    serveDetector(s, create);
    await send({ type: "init" });
    await send({ type: "init" });
    expect(create).toHaveBeenCalledTimes(1);
    const image = bitmap();
    await send({ type: "detect", id: 7, image });
    expect(replies).toEqual([{ type: "ready" }, { type: "ready" }, { type: "result", id: 7, ...BOXES }]);
    expect(image.close).toHaveBeenCalled();
  });

  it("converts a VideoFrame to a bitmap in the worker and frees both", async () => {
    const { s, replies, send } = scope();
    const converted = { width: 1000, height: 500, close: vi.fn() };
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue(converted));
    const detect = vi.fn(() => ({ detections: DETECTIONS }));
    serveDetector(s, () => Promise.resolve({ detect }));
    await send({ type: "init" });
    const frame = { displayWidth: 1000, close: vi.fn() } as unknown as VideoFrame;
    await send({ type: "detect", id: 3, image: frame });
    expect(detect).toHaveBeenCalledWith(converted);
    expect(replies.at(-1)).toEqual({ type: "result", id: 3, ...BOXES });
    expect(frame.close).toHaveBeenCalled();
    expect(converted.close).toHaveBeenCalled();
  });

  it("reports a model that fails to load and a frame sent too early", async () => {
    const { s, replies, send } = scope();
    serveDetector(s, () => Promise.reject(new Error("404")));
    const image = bitmap();
    await send({ type: "detect", id: 1, image });
    await send({ type: "init" });
    expect(replies).toEqual([
      { type: "error", id: 1, message: "The detector was used before it loaded." },
      { type: "error", message: "404" },
    ]);
    expect(image.close).toHaveBeenCalled();
  });

  it("creates a CPU detector for phones and people", async () => {
    mp.forVisionTasks.mockResolvedValue({});
    mp.objectCreate.mockResolvedValue({});
    await createObjectDetector();
    expect(mp.objectCreate.mock.calls[0]?.[1]).toMatchObject({
      baseOptions: { modelAssetPath: PHONE_MODEL_URL, delegate: "CPU" },
      categoryAllowlist: ["cell phone", "person"],
    });
  });
});

describe("detector page side", () => {
  class FakeWorker {
    onmessage: ((e: MessageEvent<DetectorReply>) => void) | null = null;
    onerror: ((e: ErrorEvent) => void) | null = null;
    sent: { message: DetectorRequest; transfer?: Transferable[] }[] = [];
    terminate = vi.fn();
    postMessage(message: DetectorRequest, transfer?: Transferable[]) {
      this.sent.push({ message, transfer });
    }
    reply(data: DetectorReply) {
      this.onmessage?.({ data } as MessageEvent<DetectorReply>);
    }
  }
  const video = { videoWidth: 1000, videoHeight: 500 } as HTMLVideoElement;

  it("grabs a VideoFrame where the browser has one, else an ImageBitmap", async () => {
    const bitmap = { close: vi.fn() };
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue(bitmap));
    vi.stubGlobal("VideoFrame", undefined);
    await expect(grabFrame(video)).resolves.toBe(bitmap);
    const made: unknown[] = [];
    vi.stubGlobal("VideoFrame", function (this: unknown, source: unknown) {
      made.push(source);
    });
    await grabFrame(video);
    expect(made).toEqual([video]);
  });

  it("waits for the model, sends frames as transferred bitmaps and matches replies by id", async () => {
    const image = { close: vi.fn() };
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue(image));
    const worker = new FakeWorker();
    const ready = workerDetector(() => worker as unknown as Worker);
    expect(worker.sent[0]?.message).toEqual({ type: "init" });
    worker.reply({ type: "ready" });
    const detector = await ready;
    expect(detector.blocking).toBe(false);

    const first = detector.detect(video);
    const second = detector.detect(video);
    await settle();
    expect(worker.sent[1]).toEqual({ message: { type: "detect", id: 0, image }, transfer: [image] });
    worker.reply({ type: "error", id: 1, message: "bad frame" });
    worker.reply({ type: "result", id: 0, ...BOXES });
    worker.reply({ type: "result", id: 99, phones: [], persons: [] }); // unknown id: ignored
    await expect(first).resolves.toEqual(BOXES);
    await expect(second).rejects.toThrow("bad frame");

    detector.close();
    expect(worker.terminate).toHaveBeenCalled();
  });

  it("rejects when the worker cannot start or the model cannot load", async () => {
    const broken = new FakeWorker();
    const starting = workerDetector(() => broken as unknown as Worker);
    const preventDefault = vi.fn();
    broken.onerror?.({ message: "", preventDefault } as unknown as ErrorEvent);
    await expect(starting).rejects.toThrow("failed to start");
    expect(preventDefault).toHaveBeenCalled();
    expect(broken.terminate).toHaveBeenCalled();

    const noModel = new FakeWorker();
    const loading = workerDetector(() => noModel as unknown as Worker);
    noModel.reply({ type: "error", message: "404" });
    await expect(loading).rejects.toThrow("404");
  });

  it("fails frames still waiting when the worker dies", async () => {
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue({}));
    const worker = new FakeWorker();
    const ready = workerDetector(() => worker as unknown as Worker);
    worker.reply({ type: "ready" });
    const waiting = (await ready).detect(video);
    await settle();
    worker.onerror?.({ message: "crashed", preventDefault: vi.fn() } as unknown as ErrorEvent);
    await expect(waiting).rejects.toThrow("crashed");
  });

  it("runs on the page when the worker is unavailable", async () => {
    const model = { detect: vi.fn(() => ({ detections: DETECTIONS })), close: vi.fn() };
    const inPage = () => inPageDetector(() => Promise.resolve(model as never));
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const detector: PhoneDetector = await createPhoneDetector(() => Promise.reject(new Error("no workers")), inPage);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("no workers"));
    expect(detector.blocking).toBe(true);
    await expect(detector.detect(video)).resolves.toEqual(BOXES);
    detector.close();
    expect(model.close).toHaveBeenCalled();

    const viaWorker = { detect: vi.fn(), close: vi.fn(), blocking: false };
    await expect(createPhoneDetector(() => Promise.resolve(viaWorker), inPage)).resolves.toBe(viaWorker);
  });
});

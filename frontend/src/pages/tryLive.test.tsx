import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type { Analyzer, FrameAnalysis } from "../demo/vision";
import { renderApp } from "../test/render";
import Login from "./Login";
import TryLive from "./TryLive";

const vision = vi.hoisted(() => ({ createAnalyzer: vi.fn() }));
vi.mock("../demo/vision", () => ({ createAnalyzer: vision.createAnalyzer }));

const keypoints = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 1] as const);
const FRAME: FrameAnalysis = {
  people: [{ keypoints, box: { x1: 0.3, y1: 0.2, x2: 0.7, y2: 0.9 } }],
  others: [{ x1: 0.75, y1: 0, x2: 1, y2: 0.8, score: 0.9 }],
  peopleCount: 2,
  primary: {
    shoulderAngle: 0, lean: 30, yaw: 0, leftHandFace: 2, rightHandFace: 0.5,
    leftExtension: 0.5, rightExtension: 0.4, posture: "slouching", nearFace: true, nearEar: false, reaching: false,
  },
  hands: [
    {
      landmarks: Array.from({ length: 21 }, (_, i) => ({ x: 0.4 + i * 0.01, y: 0.5 })),
      prediction: { name: "two_up", confidence: 0.91, gesture: "peace" },
    },
    {
      landmarks: Array.from({ length: 21 }, () => ({ x: 0.6, y: 0.5 })),
      prediction: { name: "middle_finger", confidence: 0.95, gesture: "middle_finger" },
    },
  ],
  phones: [{ x1: 0.62, y1: 0.2, x2: 0.7, y2: 0.35, score: 0.73 }],
  phone: { use: "at_ear", phone: { x1: 0.62, y1: 0.2, x2: 0.7, y2: 0.35, score: 0.73 } },
};

function fakeContext(): CanvasRenderingContext2D {
  const calls: Record<string, unknown> = { measureText: vi.fn((text: string) => ({ width: text.length * 7 })) };
  return new Proxy(calls, {
    get: (target, key: string) => (key in target ? target[key] : (target[key] = vi.fn())),
    set: (target, key: string, value) => {
      target[key] = value;
      return true;
    },
  }) as unknown as CanvasRenderingContext2D;
}

let clock = 0;
const track = { stop: vi.fn() };

beforeEach(() => {
  clock = 0;
  vi.spyOn(performance, "now").mockImplementation(() => (clock += 300));
  let frames = 0;
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
    frames += 1;
    if (frames <= 3) setTimeout(() => cb(clock), 0);
    return frames;
  });
  vi.stubGlobal("cancelAnimationFrame", vi.fn());
  let videoTime = 0;
  vi.spyOn(HTMLMediaElement.prototype, "readyState", "get").mockReturnValue(4);
  vi.spyOn(HTMLMediaElement.prototype, "currentTime", "get").mockImplementation(() => (videoTime += 0.033));
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
  vi.spyOn(HTMLVideoElement.prototype, "videoWidth", "get").mockReturnValue(960);
  vi.spyOn(HTMLVideoElement.prototype, "videoHeight", "get").mockReturnValue(540);
  HTMLCanvasElement.prototype.getContext = (() => fakeContext()) as never;
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [track] }) },
  });
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  HTMLCanvasElement.prototype.getContext = (() => null) as never;
});

describe("Try it live", () => {
  it("explains the privacy model before any camera starts", () => {
    renderApp(<TryLive />, "/try");
    expect(screen.getByRole("heading", { name: "See what VisionGuard sees." })).toBeInTheDocument();
    expect(screen.getByText(/never leaves this device/)).toBeInTheDocument();
    expect(screen.getByText("Camera off")).toBeInTheDocument();
    expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
    expect(screen.getByRole("link", { name: "Source" })).toHaveAttribute("href", "https://github.com/PHANI465/visionguard");
  });

  it("runs the analyzer on the camera, shows the signals, and releases the camera on stop", async () => {
    const analyzer: Analyzer = { analyze: vi.fn(() => FRAME), close: vi.fn() };
    vision.createAnalyzer.mockResolvedValue(analyzer);
    const user = userEvent.setup();
    renderApp(<TryLive />, "/try");

    await user.click(screen.getByRole("button", { name: /Start camera/ }));

    expect(await screen.findByText("Slouching or leaning")).toBeInTheDocument();
    expect(screen.getByText("Hand near face: yes")).toBeInTheDocument();
    expect(screen.getByText("Hand at the ear: no")).toBeInTheDocument();
    expect(screen.getByText("More than one person: yes")).toBeInTheDocument();
    expect(screen.getByText("Phone at the ear")).toBeInTheDocument();
    expect(screen.getByText(/flags this as a phone call \(high\)/)).toBeInTheDocument();
    expect(screen.getByText("Hand 1: two fingers")).toBeInTheDocument();
    expect(screen.getByText("(two up, 91%)")).toBeInTheDocument();
    expect(screen.getByText("Live, on this device")).toBeInTheDocument();
    expect(screen.getByText(/Rude gesture: a monitored session would raise an alert/)).toBeInTheDocument();
    expect(screen.getByText(/\d+ fps/)).toBeInTheDocument();
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledWith(expect.objectContaining({ audio: false }));

    await user.click(screen.getByRole("button", { name: /Stop camera/ }));
    expect(track.stop).toHaveBeenCalled();
    expect(analyzer.close).toHaveBeenCalled();
    expect(screen.getByText("Start the camera to see the signals.")).toBeInTheDocument();
    expect(screen.getByText("Camera off")).toBeInTheDocument();
  });

  it("explains a blocked camera and a missing camera API", async () => {
    const user = userEvent.setup();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: () => Promise.reject(new DOMException("denied", "NotAllowedError")) },
    });
    renderApp(<TryLive />, "/try");
    await user.click(screen.getByRole("button", { name: /Start camera/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Camera permission was blocked");

    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: undefined });
    await user.click(screen.getByRole("button", { name: /Start camera/ }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("cannot open a camera"));
  });

  it("shows a model download failure", async () => {
    vision.createAnalyzer.mockRejectedValue(new Error("Could not load /models/hand_gestures.web.json (404)"));
    const user = userEvent.setup();
    renderApp(<TryLive />, "/try");
    await user.click(screen.getByRole("button", { name: /Start camera/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("(404)");
    expect(track.stop).toHaveBeenCalled();
  });
});

describe("public demo build", () => {
  it("opens on the camera page and prefills the demo sign-in", async () => {
    vi.stubEnv("VITE_USE_MOCKS", "true");
    renderApp(<App />, "/");
    expect(await screen.findByRole("heading", { name: "See what VisionGuard sees." })).toBeInTheDocument();

    renderApp(<Login />, "/login");
    expect(screen.getByLabelText("Username")).toHaveValue("admin");
    expect(screen.getByLabelText("Password")).toHaveValue("admin-password-123");
    expect(screen.getByRole("link", { name: /try the AI on your own camera/i })).toHaveAttribute("href", "/try");
  });
});

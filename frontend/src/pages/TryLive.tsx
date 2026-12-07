import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Camera, CameraOff, Github } from "lucide-react";
import { POSE_THRESHOLDS } from "../demo/poseFeatures";
import { summarize, type FrameSummary } from "../demo/summary";
import { createAnalyzer, type Analyzer, type FrameAnalysis } from "../demo/vision";
import { HAND_CONNECTIONS, POSE_CONNECTIONS } from "../utils/pose";
import { REPO_URL } from "../demo/mode";

const SUMMARY_INTERVAL_MS = 250; // the panel updates 4 times a second; the overlay every frame
const PRIMARY = "#10b981";
const OTHER = "#f59e0b";
const HAND = "#38bdf8";
const RUDE = "#dc2626";

type Status = "idle" | "loading" | "running" | "error";

/** Draw the mirrored camera frame with skeletons and hand landmarks (selfie view). */
function drawFrame(canvas: HTMLCanvasElement, video: HTMLVideoElement, frame: FrameAnalysis) {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.setTransform(-1, 0, 0, 1, w, 0);
  ctx.drawImage(video, 0, 0, w, h);
  ctx.lineWidth = Math.max(2, w / 320);
  frame.people.forEach((person, index) => {
    ctx.strokeStyle = index === 0 ? PRIMARY : OTHER;
    ctx.fillStyle = ctx.strokeStyle;
    const kp = person.keypoints;
    for (const [a, b] of POSE_CONNECTIONS) {
      const pa = kp[a];
      const pb = kp[b];
      if (!pa || !pb || pa[3] < POSE_THRESHOLDS.visibility || pb[3] < POSE_THRESHOLDS.visibility) continue;
      ctx.beginPath();
      ctx.moveTo(pa[0] * w, pa[1] * h);
      ctx.lineTo(pb[0] * w, pb[1] * h);
      ctx.stroke();
    }
  });
  for (const hand of frame.hands) {
    ctx.strokeStyle = hand.prediction.gesture === "middle_finger" ? RUDE : HAND;
    ctx.fillStyle = ctx.strokeStyle;
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = hand.landmarks[a];
      const pb = hand.landmarks[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x * w, pa.y * h);
      ctx.lineTo(pb.x * w, pb.y * h);
      ctx.stroke();
    }
    for (const p of hand.landmarks) {
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, ctx.lineWidth * 1.2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}

export default function TryLive() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const analyzerRef = useRef<Analyzer | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const frameRef = useRef(0);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<FrameSummary | null>(null);
  const [fps, setFps] = useState(0);

  const stop = useCallback(() => {
    cancelAnimationFrame(frameRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    analyzerRef.current?.close();
    analyzerRef.current = null;
    setSummary(null);
    setFps(0);
  }, []);

  useEffect(() => stop, [stop]);

  const loop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const analyzer = analyzerRef.current;
    if (!video || !canvas || !analyzer) return;
    let lastVideoTime = -1;
    let lastSummary = performance.now();
    let frames = 0;
    const tick = () => {
      if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const now = performance.now();
        const frame = analyzer.analyze(video, now);
        drawFrame(canvas, video, frame);
        frames += 1;
        if (now - lastSummary >= SUMMARY_INTERVAL_MS) {
          setSummary(summarize(frame));
          setFps(Math.round((frames * 1000) / (now - lastSummary)));
          frames = 0;
          lastSummary = now;
        }
      }
      frameRef.current = requestAnimationFrame(tick);
    };
    frameRef.current = requestAnimationFrame(tick);
  }, []);

  const start = async () => {
    setError(null);
    setStatus("loading");
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot open a camera here.");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error("The video element is missing.");
      video.srcObject = stream;
      await video.play();
      analyzerRef.current = await createAnalyzer();
      setStatus("running");
      loop();
    } catch (err) {
      stop();
      setStatus("error");
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      setError(denied ? "Camera permission was blocked. Allow it in the address bar and try again." : err instanceof Error ? err.message : String(err));
    }
  };

  const onStop = () => {
    stop();
    setStatus("idle");
  };

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-3">
          <Link to="/try" className="text-lg font-bold">VisionGuard</Link>
          <nav aria-label="Demo" className="ml-auto flex flex-wrap gap-2">
            <Link to="/login" className="btn-secondary">Dashboard demo</Link>
            <a href={REPO_URL} className="btn-secondary" target="_blank" rel="noreferrer">
              <Github size={16} aria-hidden="true" /> Source
            </a>
          </nav>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-7xl space-y-6 px-4 py-6">
        <section>
          <h1 className="text-2xl font-bold">Try VisionGuard on your camera</h1>
          <p className="mt-2 max-w-3xl text-slate-700 dark:text-slate-300">
            This page runs part of the VisionGuard perception pipeline in your browser: MediaPipe pose and hand tracking,
            the posture and hand cues the server computes, and the gesture classifier trained for this project.
            Try sitting up straight, then slouching, raising a hand to your ear, or showing a peace sign or thumbs up.
          </p>
          <p className="mt-2 max-w-3xl text-sm text-slate-600 dark:text-slate-400">
            Your video never leaves this device: the camera frames are processed locally and nothing is uploaded or recorded.
            The model files download from Google&apos;s MediaPipe servers the first time you start.
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            {status === "running" ? (
              <button type="button" className="btn-danger" onClick={onStop}>
                <CameraOff size={16} aria-hidden="true" /> Stop camera
              </button>
            ) : (
              <button type="button" className="btn" onClick={() => void start()} disabled={status === "loading"}>
                <Camera size={16} aria-hidden="true" /> {status === "loading" ? "Loading the models…" : "Start camera"}
              </button>
            )}
          </div>
          {error && (
            <div role="alert" className="mt-4 rounded border border-red-300 bg-red-50 p-3 text-red-900 dark:bg-red-950 dark:text-red-100">
              {error}
            </div>
          )}
        </section>

        <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <div className="card overflow-hidden">
            <div className="relative aspect-video bg-slate-900">
              {/* Rendered but invisible: some browsers stop decoding a display:none video. */}
              <video ref={videoRef} className="pointer-events-none absolute h-px w-px opacity-0" playsInline muted />
              <canvas
                ref={canvasRef}
                className="h-full w-full object-contain"
                role="img"
                aria-label="Mirrored camera view with the tracked body and hand landmarks"
              />
              {status !== "running" && (
                <p className="absolute inset-0 flex items-center justify-center p-6 text-center text-slate-300">
                  {status === "loading" ? "Starting the camera and loading the models…" : "The camera is off."}
                </p>
              )}
            </div>
          </div>

          <aside className="card space-y-4 p-4" aria-label="Live signals">
            <div className="flex items-baseline justify-between">
              <h2 className="text-lg font-semibold">Live signals</h2>
              {status === "running" && <span className="tnum text-sm text-slate-600 dark:text-slate-400">{fps} fps</span>}
            </div>
            {summary ? (
              <>
                <dl className="grid grid-cols-2 gap-2 text-sm">
                  <dt className="text-slate-600 dark:text-slate-400">People in view</dt>
                  <dd className="tnum font-semibold">{summary.people}</dd>
                  <dt className="text-slate-600 dark:text-slate-400">Posture</dt>
                  <dd className="font-semibold">{summary.posture}</dd>
                </dl>
                <ul className="space-y-2 text-sm">
                  {summary.cues.map((cue) => (
                    <li key={cue.label} className="flex gap-2">
                      <span
                        aria-hidden="true"
                        className={`mt-1 h-2.5 w-2.5 shrink-0 rounded-full ${cue.active ? "bg-amber-500" : "bg-slate-300 dark:bg-slate-700"}`}
                      />
                      <span>
                        <span className="font-medium">{cue.label}: {cue.active ? "yes" : "no"}</span>
                        <span className="block text-slate-600 dark:text-slate-400">{cue.note}</span>
                      </span>
                    </li>
                  ))}
                </ul>
                <div>
                  <h3 className="font-semibold">Hands</h3>
                  {summary.hands.length === 0 ? (
                    <p className="text-sm text-slate-600 dark:text-slate-400">No hands in view.</p>
                  ) : (
                    <ul className="mt-1 space-y-1 text-sm">
                      {summary.hands.map((hand, i) => (
                        <li key={i} className={hand.rude ? "font-semibold text-red-700 dark:text-red-400" : undefined}>
                          Hand {i + 1}: {hand.label}{" "}
                          <span className="tnum text-slate-600 dark:text-slate-400">
                            ({hand.trainingClass}, {Math.round(hand.confidence * 100)}%)
                          </span>
                          {hand.rude && <span className="block">Rude gesture: a monitored session would raise an alert.</span>}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </>
            ) : (
              <p className="text-sm text-slate-600 dark:text-slate-400">Start the camera to see the signals.</p>
            )}
          </aside>
        </div>

        <section className="card space-y-2 p-4 text-sm text-slate-700 dark:text-slate-300">
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-50">What runs here, and what needs the server</h2>
          <p>
            In this page: pose landmarks (MediaPipe Pose lite), hand landmarks, the posture and hand cues ported from the Python
            pipeline, and the 31-class gesture classifier (94.4% accuracy on held-out HaGRIDv2 subjects). Automated tests
            check that the browser port gives the same numbers as the Python code.
          </p>
          <p>
            The full system adds object detection (phones, books, earbuds), face and gaze, activity recognition, sound
            monitoring, anomaly rules with alerts, recordings and the review dashboard. It runs as a Python service; see
            the <a className="underline" href={REPO_URL} target="_blank" rel="noreferrer">source and setup guide</a>, or open
            the <Link className="underline" to="/login">dashboard demo</Link> with sample data.
          </p>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Gesture model trained on HaGRIDv2 landmarks (CC BY-SA 4.0). Pose and hand models by Google MediaPipe (Apache 2.0).
          </p>
        </section>
      </main>
    </div>
  );
}

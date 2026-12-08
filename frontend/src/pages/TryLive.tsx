import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { Armchair, Camera, CameraOff, Ear, Github, Hand, ShieldCheck, Smartphone, Users } from "lucide-react";
import { FrameCorners, TrackedFigure, Wordmark } from "../components/Viewfinder";
import { REPO_URL } from "../demo/mode";
import { POSE_THRESHOLDS } from "../demo/poseFeatures";
import { summarize, SummarySmoother, type FrameSummary } from "../demo/summary";
import { createAnalyzer, type Analyzer, type FrameAnalysis } from "../demo/vision";
import { HAND_CONNECTIONS, POSE_CONNECTIONS } from "../utils/pose";

const SUMMARY_INTERVAL_MS = 250; // the panel updates 4 times a second; the overlay every frame
// Overlay colours on the dark camera frame (lighter than the page tokens so they read on video).
const BODY = "#3dd6d0";
const OTHER_PERSON = "#f2a541";
const HAND = "#a5b0ff";
const RUDE = "#ff4d6a";
const PHONE = "#f2a541";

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
  const line = Math.max(2, w / 320);
  ctx.lineWidth = line;
  ctx.lineCap = "round";
  frame.people.forEach((person, index) => {
    ctx.strokeStyle = index === 0 ? BODY : OTHER_PERSON;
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
    for (const [x, y, , visibility] of kp.slice(0, 25)) {
      if (visibility < POSE_THRESHOLDS.visibility) continue;
      ctx.beginPath();
      ctx.arc(x * w, y * h, line * 1.6, 0, 2 * Math.PI);
      ctx.fill();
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
      ctx.arc(p.x * w, p.y * h, line * 1.2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  const boxes = [
    ...frame.phones.map((box) => ({ box, name: "phone", colour: PHONE })),
    ...frame.others.map((box) => ({ box, name: "person", colour: OTHER_PERSON })),
  ];
  ctx.lineWidth = line * 1.5;
  for (const { box, colour } of boxes) {
    ctx.strokeStyle = colour;
    ctx.strokeRect(box.x1 * w, box.y1 * h, (box.x2 - box.x1) * w, (box.y2 - box.y1) * h);
  }
  ctx.restore();
  // Labels are drawn unmirrored, at the mirrored box corner.
  ctx.font = `600 ${Math.max(12, Math.round(w / 60))}px "Archivo Variable", sans-serif`;
  for (const { box, name, colour } of boxes) {
    const text = `${name} ${Math.round(box.score * 100)}%`;
    const x = (1 - box.x2) * w;
    const y = Math.max(0, box.y1 * h - line * 10);
    const pad = line * 2;
    const metrics = ctx.measureText(text);
    ctx.fillStyle = colour;
    ctx.fillRect(x, y, metrics.width + pad * 2, line * 10);
    ctx.fillStyle = "#0f1a2e";
    ctx.fillText(text, x + pad, y + line * 7.5);
  }
}

function Chip({ children, tone = "plain" }: { children: ReactNode; tone?: "plain" | "live" }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold backdrop-blur ${
        tone === "live" ? "bg-finder/80 text-track" : "bg-finder/70 text-slate-100"
      }`}
    >
      {tone === "live" && <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-track" />}
      {children}
    </span>
  );
}

const TRY_THESE = [
  { icon: Armchair, text: "Sit up straight, then slouch or turn away" },
  { icon: Smartphone, text: "Hold your phone up, then put it to your ear" },
  { icon: Ear, text: "Raise an empty hand to your ear" },
  { icon: Hand, text: "Show a peace sign, a thumbs up, a fist or an open palm" },
  { icon: Users, text: "Ask someone to step into view" },
] as const;

const RESULTS = [
  ["Activity accuracy", "90.6 %", "10 labels, leave-one-clip-out"],
  ["Latency per frame (p95)", "128 ms", "laptop CPU, no GPU"],
  ["Gesture accuracy", "99.0 %", "the 8 gestures in use, unseen people"],
  ["Training hands", "1.37 M", "HaGRIDv2 landmarks"],
  ["Automated tests", "595", "backend, frontend and end-to-end"],
] as const;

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
    const smoother = new SummarySmoother();
    const tick = () => {
      if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const now = performance.now();
        const frame = analyzer.analyze(video, now);
        drawFrame(canvas, video, frame);
        const smoothed = smoother.push(summarize(frame));
        frames += 1;
        if (now - lastSummary >= SUMMARY_INTERVAL_MS) {
          setSummary(smoothed);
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
      setError(
        denied
          ? "Camera permission was blocked. Allow the camera in your browser's address bar, then start again."
          : err instanceof Error
            ? err.message
            : String(err),
      );
    }
  };

  const onStop = () => {
    stop();
    setStatus("idle");
  };

  const running = status === "running";

  return (
    <div className="min-h-screen">
      <header className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-4 sm:px-6">
        <Link to="/try" aria-label="VisionGuard home">
          <Wordmark />
        </Link>
        <nav aria-label="Demo" className="ml-auto flex flex-wrap items-center gap-1 text-sm font-medium">
          <Link to="/login" className="rounded-md px-3 py-2 hover:bg-white dark:hover:bg-slate-900">
            Dashboard<span className="hidden sm:inline"> demo</span>
          </Link>
          <a href={REPO_URL} className="inline-flex items-center gap-1.5 rounded-md px-3 py-2 hover:bg-white dark:hover:bg-slate-900" target="_blank" rel="noreferrer">
            <Github size={16} aria-hidden="true" /> Source
          </a>
        </nav>
      </header>

      <main id="main" className="mx-auto max-w-7xl px-4 pb-16 sm:px-6">
        <section className="grid gap-6 pt-4 lg:grid-cols-[minmax(0,1fr)_20rem] lg:gap-8 lg:pt-8">
          <div className="max-w-3xl lg:col-span-2">
            <h1 className="display text-4xl sm:text-5xl lg:text-6xl">See what VisionGuard sees.</h1>
            <p className="mt-4 max-w-2xl text-lg text-slate-700 dark:text-slate-300">
              Turn on your camera and VisionGuard tracks your posture and hands, spots a phone, and reads your
              gestures. This page runs a lighter version of the models; the full system runs on a server.
            </p>
            <div className="mt-6 flex flex-wrap items-center gap-x-5 gap-y-3">
              {running ? (
                <button type="button" className="btn-danger px-5 py-3 text-base" onClick={onStop}>
                  <CameraOff size={18} aria-hidden="true" /> Stop camera
                </button>
              ) : (
                <button type="button" className="btn px-5 py-3 text-base" onClick={() => void start()} disabled={status === "loading"}>
                  <Camera size={18} aria-hidden="true" /> {status === "loading" ? "Loading the models…" : "Start camera"}
                </button>
              )}
              <p className="flex items-center gap-2 text-sm text-slate-600 dark:text-slate-400">
                <ShieldCheck size={18} aria-hidden="true" className="shrink-0 text-brand-600 dark:text-brand-300" />
                Your video never leaves this device: it is processed in this tab and nothing is uploaded or recorded.
              </p>
            </div>
            {error && (
              <div role="alert" className="mt-4 max-w-2xl rounded-md border border-alert/30 bg-alert/5 p-3 text-sm text-alert dark:text-red-300">
                {error}
              </div>
            )}
          </div>

          <div className="relative aspect-video overflow-hidden rounded-lg bg-finder shadow-[0_24px_60px_-30px_rgba(18,26,51,0.6)]">
            {/* Rendered but invisible: some browsers stop decoding a display:none video. */}
            <video ref={videoRef} className="pointer-events-none absolute h-px w-px opacity-0" playsInline muted />
            <canvas
              ref={canvasRef}
              className={`h-full w-full object-contain ${running ? "" : "invisible"}`}
              role="img"
              aria-label="Mirrored camera view with the tracked body and hand landmarks"
            />
            {!running && (
              <div className="absolute inset-0 flex items-center justify-center">
                <TrackedFigure className="h-full w-full" />
              </div>
            )}
            <FrameCorners />
            <div className="absolute left-5 top-5 flex gap-2 sm:left-8 sm:top-8">
              {running ? (
                <Chip tone="live">Live, on this device</Chip>
              ) : (
                <Chip>{status === "loading" ? "Starting the camera and loading the models…" : "Camera off"}</Chip>
              )}
            </div>
            {running && (
              <div className="absolute right-5 top-5 sm:right-8 sm:top-8">
                <Chip>
                  <span className="tnum">{fps} fps</span>
                </Chip>
              </div>
            )}
          </div>

          <aside aria-label="Live signals" className="flex flex-col rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="display text-xl">Live signals</h2>
            {summary ? (
              <div className="mt-4 flex flex-1 flex-col gap-5">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <p className="text-sm text-slate-600 dark:text-slate-400">People in view</p>
                    <p className="display tnum text-3xl">{summary.people}</p>
                  </div>
                  <div>
                    <p className="text-sm text-slate-600 dark:text-slate-400">Posture</p>
                    <p className="text-lg font-semibold leading-tight">{summary.posture}</p>
                  </div>
                </div>
                <div
                  className={`rounded-md border p-3 ${
                    summary.phone.level === "alert"
                      ? "border-alert/40 bg-alert/10"
                      : summary.phone.level === "cue"
                        ? "border-cue/50 bg-cue/10"
                        : "border-slate-200 dark:border-slate-700"
                  }`}
                >
                  <p className="text-sm text-slate-600 dark:text-slate-400">Phone</p>
                  <p className={`text-lg font-semibold leading-tight ${summary.phone.level === "alert" ? "text-alert dark:text-red-300" : ""}`}>
                    {summary.phone.label}
                  </p>
                  <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{summary.phone.note}</p>
                </div>
                <ul className="space-y-2.5 text-sm">
                  {summary.cues.map((cue) => (
                    <li key={cue.label} className="flex gap-2.5" title={cue.note}>
                      <span
                        aria-hidden="true"
                        className={`mt-1 h-3 w-3 shrink-0 rounded-sm ${cue.active ? "bg-cue" : "border border-slate-300 dark:border-slate-600"}`}
                      />
                      <span className={cue.active ? "font-semibold" : "text-slate-600 dark:text-slate-400"}>
                        {cue.label}: {cue.active ? "yes" : "no"}
                      </span>
                    </li>
                  ))}
                </ul>
                <div>
                  <h3 className="text-sm text-slate-600 dark:text-slate-400">Hands</h3>
                  {summary.hands.length === 0 ? (
                    <p className="mt-1 text-sm">No hands in view.</p>
                  ) : (
                    <ul className="mt-1.5 space-y-3">
                      {summary.hands.map((hand, i) => (
                        <li key={i} className={hand.rude ? "text-alert dark:text-red-300" : undefined}>
                          <p className="text-sm">
                            <span className="font-semibold">Hand {i + 1}: {hand.label}</span>{" "}
                            <span className="tnum text-slate-600 dark:text-slate-400">
                              ({hand.trainingClass}, {Math.round(hand.confidence * 100)}%)
                            </span>
                          </p>
                          <div aria-hidden="true" className="mt-1 h-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
                            <div
                              className={`h-full rounded-full ${hand.rude ? "bg-alert" : "bg-brand-500"}`}
                              style={{ width: `${Math.round(hand.confidence * 100)}%` }}
                            />
                          </div>
                          {hand.rude && <p className="mt-1 text-sm font-semibold">Rude gesture: a monitored session would raise an alert.</p>}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            ) : (
              <div className="mt-4 space-y-3 text-sm text-slate-700 dark:text-slate-300">
                <p className="text-slate-600 dark:text-slate-400">Start the camera to see the signals.</p>
                <p className="font-semibold text-ink dark:text-slate-50">Then try:</p>
                <ul className="space-y-2.5">
                  {TRY_THESE.map(({ icon: Icon, text }) => (
                    <li key={text} className="flex gap-2.5">
                      <Icon size={18} aria-hidden="true" className="mt-px shrink-0 text-brand-600 dark:text-brand-300" />
                      {text}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </aside>
        </section>

        <section aria-labelledby="results" className="mt-16 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:gap-12">
          <div>
            <h2 id="results" className="display text-2xl sm:text-3xl">Measured, not claimed</h2>
            <p className="mt-3 max-w-xl text-slate-700 dark:text-slate-300">
              The full system is a Python service that runs pose, face, hand and object models side by side on a laptop
              CPU, classifies what each person is doing every second, and explains every alert it raises.
            </p>
            <dl className="mt-6 divide-y divide-slate-200 border-y border-slate-200 dark:divide-slate-800 dark:border-slate-800">
              {RESULTS.map(([label, value, detail]) => (
                <div key={label} className="grid grid-cols-[7rem_minmax(0,1fr)] items-baseline gap-4 py-3 sm:grid-cols-[8.5rem_minmax(0,1fr)]">
                  <dt className="col-start-2 row-start-1 text-sm">
                    <span className="font-semibold">{label}</span>
                    <span className="block text-slate-600 dark:text-slate-400">{detail}</span>
                  </dt>
                  <dd className="display tnum col-start-1 row-start-1 text-2xl sm:text-3xl">{value}</dd>
                </div>
              ))}
            </dl>
          </div>
          <div className="grid content-start gap-6 sm:grid-cols-2 lg:pt-14">
            <div>
              <h3 className="text-lg font-semibold">In this tab</h3>
              <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">
                MediaPipe pose and hand tracking, a phone detector (EfficientDet-Lite2), the posture, hand and phone
                rules ported from the Python pipeline, and the 31-class gesture model trained for this project. Tests
                check the browser port gives the same numbers as the Python code.
              </p>
            </div>
            <div>
              <h3 className="text-lg font-semibold">On the server</h3>
              <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">
                A stronger phone detector (YOLOv8s with CLIP for half-hidden phones), books and earbuds, face, gaze and
                head pose, activity recognition, sound monitoring, rules with alerts, recordings and the review
                dashboard.
              </p>
            </div>
            <div className="flex flex-wrap gap-2 sm:col-span-2">
              <Link to="/login" className="btn">Open the dashboard demo</Link>
              <a href={REPO_URL} className="btn-secondary" target="_blank" rel="noreferrer">
                <Github size={16} aria-hidden="true" /> Read the source
              </a>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 dark:border-slate-800">
        <p className="mx-auto max-w-7xl px-4 py-6 text-xs text-slate-600 sm:px-6 dark:text-slate-400">
          Gesture model trained on HaGRIDv2 landmarks (CC BY-SA 4.0). Pose and hand models by Google MediaPipe (Apache 2.0).
          The dashboard demo uses sample data.
        </p>
      </footer>
    </div>
  );
}

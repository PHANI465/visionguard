import { Camera, CheckCircle2, Circle, XCircle } from "lucide-react";
import type { FramingInfo } from "../types/api";

/**
 * Camera framing from the session status (W4 framing gate).
 *
 * * checking: the camera setup step. Monitoring has not started; the checklist, the current
 *   instruction and the hold progress show until every required check holds.
 * * readjust: the subject left the framing range; monitoring continues.
 * * moved: the camera moved; monitoring is paused until it is back.
 * * ok: a message is a tip that does not block monitoring.
 */
export const CHECK_LABELS: Record<FramingInfo["checks"][number]["id"], string> = {
  face: "Face visible",
  position: "Face inside the box",
  distance: "Right distance from the camera",
  shoulders: "Both shoulders in view",
  hands: "Hands and desk in view (recommended)",
};

const ALERT =
  "rounded border border-amber-400 bg-amber-50 p-3 text-amber-950 dark:border-amber-600 dark:bg-amber-950 dark:text-amber-50";

export function CameraGuidance({
  state,
  message,
  framing,
}: {
  state: string | undefined;
  message: string | null;
  framing?: FramingInfo | null;
}) {
  if (state !== "framing" && state !== "running" && state !== "calibrating") return null;
  const phase = framing?.phase ?? (state === "framing" ? (message?.startsWith("The camera moved") ? "moved" : "checking") : "ok");

  if (phase === "checking") {
    const ready = framing ? framing.checks.every((c) => c.ok || !c.required) : false;
    const progress = Math.round((framing?.hold_progress ?? 0) * 100);
    return (
      <section aria-labelledby="camera-setup-title" className={ALERT}>
        <h4 id="camera-setup-title" className="flex items-center gap-2 font-semibold">
          <Camera aria-hidden className="h-4 w-4" /> Set up your camera
        </h4>
        <p className="text-sm">Monitoring starts once the picture is right. Keep the dot on your face inside the box.</p>
        {message && (
          <p role="alert" className="mt-2 font-medium">
            {message}
          </p>
        )}
        {framing && (
          <ul className="mt-2 space-y-1 text-sm" aria-label="Camera checks">
            {framing.checks.map((check) => (
              <li key={check.id} className="flex items-center gap-2">
                {check.ok ? (
                  <CheckCircle2 aria-hidden className="h-4 w-4 text-emerald-600" />
                ) : check.required ? (
                  <XCircle aria-hidden className="h-4 w-4 text-red-600" />
                ) : (
                  <Circle aria-hidden className="h-4 w-4 text-slate-500" />
                )}
                <span>{CHECK_LABELS[check.id]}</span>
                <span className="sr-only">{check.ok ? "done" : check.required ? "not yet" : "optional, not yet"}</span>
              </li>
            ))}
          </ul>
        )}
        {ready && (
          <div className="mt-2">
            <p className="text-sm">Hold still… starting monitoring</p>
            <div
              className="h-2 rounded bg-amber-200 dark:bg-amber-900"
              role="progressbar"
              aria-label="Camera setup hold"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progress}
            >
              <div className="h-full rounded bg-emerald-600" style={{ width: `${progress}%` }} />
            </div>
          </div>
        )}
      </section>
    );
  }

  if (phase === "readjust" || phase === "moved") {
    return (
      <div role="alert" className={`flex gap-2 ${ALERT}`}>
        <Camera aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <p className="font-medium">
            {phase === "moved" ? "Monitoring paused: the camera moved" : "Please readjust: you're out of the camera range"}
          </p>
          {message && <p>{message}</p>}
          {phase === "readjust" && <p className="text-sm">Monitoring continues. Move back inside the box.</p>}
        </div>
      </div>
    );
  }

  if (!message) return null;
  return (
    <div
      role="status"
      className="flex gap-2 rounded border border-slate-200 bg-slate-50 p-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
    >
      <Camera aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
      <p>{message}</p>
    </div>
  );
}

/** The current instruction over the video during setup, readjust or a camera move, where the
 * subject is looking. */
export function FramingBanner({ framing, message }: { framing: FramingInfo | null | undefined; message: string | null }) {
  if (!framing || framing.phase === "ok") return null;
  const text =
    framing.phase === "checking" && framing.checks.every((c) => c.ok || !c.required)
      ? "Hold still…"
      : (message ?? "Adjust the camera");
  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-2 flex justify-center px-2" aria-hidden>
      <p className="rounded bg-slate-900/80 px-3 py-1.5 text-center text-sm font-medium text-white">{text}</p>
    </div>
  );
}

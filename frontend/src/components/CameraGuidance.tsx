import { Camera } from "lucide-react";

/**
 * Camera framing guidance from the session status (W4 framing gate). While the state is
 * "framing" monitoring waits (start check) or is paused (the camera moved); the message says
 * how to fix the picture. A message while running is a tip that does not block monitoring.
 */
export function CameraGuidance({ state, message }: { state: string | undefined; message: string | null }) {
  if (!message || (state !== "framing" && state !== "running" && state !== "calibrating")) return null;
  const blocking = state === "framing";
  const paused = blocking && message.startsWith("The camera moved");
  return (
    <div
      role={blocking ? "alert" : "status"}
      className={
        blocking
          ? "flex gap-2 rounded border border-amber-400 bg-amber-50 p-3 text-amber-950 dark:border-amber-600 dark:bg-amber-950 dark:text-amber-50"
          : "flex gap-2 rounded border border-slate-200 bg-slate-50 p-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
      }
    >
      <Camera aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
      <div>
        {blocking && (
          <p className="font-medium">{paused ? "Monitoring paused" : "Camera check: monitoring starts when the picture is right"}</p>
        )}
        <p>{message}</p>
      </div>
    </div>
  );
}

import { useCallback, useEffect, useRef, useState } from "react";
import { useAuthStore } from "../store/auth";

export type CameraState = "idle" | "starting" | "streaming" | "denied" | "error" | "stopped";

export function scaledSize(width: number, height: number, maxSide = 960): { width: number; height: number } {
  const longest = Math.max(width, height);
  if (longest <= maxSide || longest === 0) return { width, height };
  const scale = maxSide / longest;
  return { width: Math.round(width * scale), height: Math.round(height * scale) };
}

interface Options {
  ingestUrl?: string;
  targetFps?: number;
  enabled?: boolean;
}

/**
 * getUserMedia → offscreen canvas → JPEG blobs over /ws/ingest/{id}.
 * Sends `hello` first, honours server `throttle`, stops tracks on unmount.
 */
export function useBrowserCamera({ ingestUrl, targetFps = 5, enabled = false }: Options) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | undefined>(undefined);
  const fpsRef = useRef(targetFps);
  const restartTimerRef = useRef<() => void>(() => undefined);
  const [state, setState] = useState<CameraState>("idle");
  const [error, setError] = useState<string | null>(null);

  const stop = useCallback(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = undefined;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    wsRef.current?.close();
    wsRef.current = null;
    setState((s) => (s === "denied" ? s : "stopped"));
  }, []);

  const start = useCallback(async () => {
    setState("starting");
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }
      const track = stream.getVideoTracks()[0];
      const settings = track?.getSettings() ?? {};
      const width = settings.width ?? 1280;
      const height = settings.height ?? 720;
      const size = scaledSize(width, height);

      if (ingestUrl) {
        const token = useAuthStore.getState().accessToken ?? "";
        const sep = ingestUrl.includes("?") ? "&" : "?";
        const ws = new WebSocket(`${ingestUrl}${sep}token=${encodeURIComponent(token)}`);
        wsRef.current = ws;
        ws.onopen = () => {
          ws.send(JSON.stringify({ type: "hello", width: size.width, height: size.height, fps: fpsRef.current }));
        };
        ws.onmessage = (ev) => {
          try {
            const msg = JSON.parse(String(ev.data)) as { type?: string; fps?: number };
            if (msg.type === "throttle" && msg.fps) {
              fpsRef.current = msg.fps;
              restartTimerRef.current();
            }
          } catch {
            // Non-JSON ingest frames are ignored by design.
          }
        };
      }

      const canvas = document.createElement("canvas");
      canvas.width = size.width;
      canvas.height = size.height;
      const ctx = canvas.getContext("2d");
      const capture = () => {
        const video = videoRef.current;
        const socket = wsRef.current;
        if (!video || !ctx || !socket || socket.readyState !== WebSocket.OPEN) return;
        ctx.drawImage(video, 0, 0, size.width, size.height);
        canvas.toBlob(
          (blob) => {
            if (blob && socket.readyState === WebSocket.OPEN) void blob.arrayBuffer().then((b) => socket.send(b));
          },
          "image/jpeg",
          0.7,
        );
      };
      const restartTimer = () => {
        if (timerRef.current) clearInterval(timerRef.current);
        timerRef.current = setInterval(capture, 1000 / Math.max(1, fpsRef.current));
      };
      restartTimerRef.current = restartTimer;
      restartTimer();
      setState("streaming");
    } catch (err) {
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      setState(denied ? "denied" : "error");
      setError(denied ? "Camera permission denied. Allow camera access and try again." : "Camera could not be started.");
    }
  }, [ingestUrl]);

  useEffect(() => {
    if (enabled) void start();
    return stop;
  }, [enabled, start, stop]);

  return { videoRef, state, error, start, stop, effectiveFps: fpsRef.current };
}

import { useCallback, useEffect, useRef, useState } from "react";
import { useAuthStore } from "../store/auth";
import { AUDIO_RATE, encodeAudioChunk, TAP_WORKLET } from "../utils/audio";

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
  /** Also stream the microphone (sessions with sound monitoring). */
  audio?: boolean;
}

// Raw sound: noise suppression and gain control would hide background noise and whispers.
const RAW_MIC: MediaTrackConstraints = { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 };

async function openMedia(audio: boolean): Promise<{ stream: MediaStream; micBlocked: boolean }> {
  if (!audio) return { stream: await navigator.mediaDevices.getUserMedia({ video: true, audio: false }), micBlocked: false };
  try {
    return { stream: await navigator.mediaDevices.getUserMedia({ video: true, audio: RAW_MIC }), micBlocked: false };
  } catch (err) {
    // A blocked microphone must not stop the camera: carry on without sound.
    if (!(err instanceof DOMException) || (err.name !== "NotAllowedError" && err.name !== "NotFoundError")) throw err;
    return { stream: await navigator.mediaDevices.getUserMedia({ video: true, audio: false }), micBlocked: true };
  }
}

/** Microphone → 16 kHz PCM chunks through an AudioWorklet; returns a cleanup function. */
async function streamMicrophone(stream: MediaStream, send: (chunk: ArrayBuffer) => void): Promise<() => void> {
  if (!stream.getAudioTracks().length || typeof AudioContext === "undefined") return () => undefined;
  const ctx = new AudioContext();
  const url = URL.createObjectURL(new Blob([TAP_WORKLET], { type: "text/javascript" }));
  try {
    await ctx.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  const source = ctx.createMediaStreamSource(stream);
  const tap = new AudioWorkletNode(ctx, "vg-tap");
  const mute = ctx.createGain();
  mute.gain.value = 0; // keep the graph pulled without playing the mic back
  tap.port.onmessage = (ev: MessageEvent<Float32Array>) => send(encodeAudioChunk(ev.data, ctx.sampleRate));
  source.connect(tap).connect(mute).connect(ctx.destination);
  await ctx.resume().catch(() => undefined);
  return () => {
    tap.port.onmessage = null;
    source.disconnect();
    void ctx.close().catch(() => undefined);
  };
}

/**
 * getUserMedia → offscreen canvas → JPEG blobs over /ws/ingest/{id}.
 * Sends `hello` first, honours server `throttle`, stops tracks on unmount.
 */
export function useBrowserCamera({ ingestUrl, targetFps = 5, enabled = false, audio = false }: Options) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | undefined>(undefined);
  const fpsRef = useRef(targetFps);
  const restartTimerRef = useRef<() => void>(() => undefined);
  const stopAudioRef = useRef<() => void>(() => undefined);
  const [state, setState] = useState<CameraState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [micState, setMicState] = useState<"off" | "on" | "blocked">("off");

  const stop = useCallback(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = undefined;
    stopAudioRef.current();
    stopAudioRef.current = () => undefined;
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
      const { stream, micBlocked } = await openMedia(audio);
      streamRef.current = stream;
      const withSound = stream.getAudioTracks().length > 0;
      setMicState(withSound ? "on" : micBlocked ? "blocked" : "off");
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
          ws.send(
            JSON.stringify({
              type: "hello",
              width: size.width,
              height: size.height,
              fps: fpsRef.current,
              ...(withSound ? { audio_sample_rate: AUDIO_RATE } : {}),
            }),
          );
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
      if (withSound) {
        stopAudioRef.current = await streamMicrophone(stream, (chunk) => {
          const socket = wsRef.current;
          if (socket && socket.readyState === WebSocket.OPEN) socket.send(chunk);
        }).catch(() => {
          setMicState("blocked");
          return () => undefined;
        });
      }
      setState("streaming");
    } catch (err) {
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      setState(denied ? "denied" : "error");
      setError(denied ? "Camera permission denied. Allow camera access and try again." : "Camera could not be started.");
    }
  }, [ingestUrl, audio]);

  useEffect(() => {
    if (enabled) void start();
    return stop;
  }, [enabled, start, stop]);

  return { videoRef, state, error, micState, start, stop, effectiveFps: fpsRef.current };
}

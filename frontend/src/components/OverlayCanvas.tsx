import { useEffect, useRef } from "react";
import type { OverlayMessage } from "../types/api";
import { gazeArrow, letterbox, POSE_CONNECTIONS, toCanvas } from "../utils/pose";

export interface OverlayLayers {
  skeleton: boolean;
  face: boolean;
  objects: boolean;
}
export const DEFAULT_LAYERS: OverlayLayers = { skeleton: true, face: true, objects: true };

/** Draw one overlay frame. Exported for unit tests (canvas ctx is injectable via drawTo). */
export function drawOverlay(
  ctx: CanvasRenderingContext2D,
  overlay: OverlayMessage,
  width: number,
  height: number,
  layers: OverlayLayers,
): void {
  ctx.clearRect(0, 0, width, height);
  const box = letterbox(width, height, overlay.width, overlay.height);
  const pt = (x: number, y: number) => toCanvas(x, y, box, overlay.width, overlay.height);
  for (const person of overlay.persons) {
    if (layers.skeleton) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2;
      for (const [a, b] of POSE_CONNECTIONS) {
        const ka = person.keypoints[a];
        const kb = person.keypoints[b];
        if (!ka || !kb || ka[2] < 0.3 || kb[2] < 0.3) continue;
        const pa = pt(ka[0], ka[1]);
        const pb = pt(kb[0], kb[1]);
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
      ctx.fillStyle = "#16a34a";
      for (const k of person.keypoints) {
        if (k[2] < 0.3) continue;
        const p = pt(k[0], k[1]);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    if (person.bbox) {
      ctx.strokeStyle = "#0ea5e9";
      ctx.lineWidth = 1.5;
      const [x1, y1, x2, y2] = person.bbox;
      const a = pt(x1, y1);
      const b = pt(x2, y2);
      ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
    }
  }
  if (layers.face && overlay.face?.bbox) {
    const [x1, y1, x2, y2] = overlay.face.bbox;
    const a = pt(x1, y1);
    const b = pt(x2, y2);
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = 2;
    ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
    if (overlay.face.yaw != null && overlay.face.pitch != null) {
      const cx = (a.x + b.x) / 2;
      const cy = (a.y + b.y) / 2;
      const arrow = gazeArrow(overlay.face.yaw, overlay.face.pitch);
      ctx.strokeStyle = "#f97316";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + arrow.dx * overlay.width * box.scale, cy + arrow.dy * overlay.height * box.scale);
      ctx.stroke();
    }
  }
  if (layers.objects) {
    ctx.font = "12px system-ui";
    for (const obj of overlay.objects) {
      const [x1, y1, x2, y2] = obj.bbox;
      const a = pt(x1, y1);
      const b = pt(x2, y2);
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2;
      ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
      ctx.fillStyle = "#dc2626";
      ctx.fillText(`${obj.label} ${Math.round(obj.confidence * 100)}%`, a.x, Math.max(12, a.y - 4));
    }
  }
}

export function OverlayCanvas({
  getOverlay,
  layers,
  label = "Pose and detection overlay",
}: {
  getOverlay: () => OverlayMessage | null;
  layers: OverlayLayers;
  label?: string;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const layersRef = useRef(layers);
  layersRef.current = layers;

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const canvas = ref.current;
      const overlay = getOverlay();
      if (canvas && overlay) {
        const parent = canvas.parentElement;
        const w = parent?.clientWidth ?? 640;
        const h = parent?.clientHeight ?? 360;
        const dpr = window.devicePixelRatio || 1;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
          canvas.style.width = `${w}px`;
          canvas.style.height = `${h}px`;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          drawOverlay(ctx, overlay, w, h, layersRef.current);
          ctx.restore();
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [getOverlay]);

  return <canvas ref={ref} aria-label={label} role="img" className="pointer-events-none absolute inset-0" />;
}

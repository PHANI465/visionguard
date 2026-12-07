import { useEffect, useRef } from "react";
import type { FramingInfo, OverlayMessage } from "../types/api";
import { hasPhoneInteraction, personChipLabel, personColor, postureNote } from "../utils/peopleVisual";
import { gazeArrow, gestureLabel, HAND_CONNECTIONS, letterbox, POSE_CONNECTIONS, toCanvas } from "../utils/pose";

export interface OverlayLayers {
  skeleton: boolean;
  face: boolean;
  objects: boolean;
  labels: boolean;
}
export const DEFAULT_LAYERS: OverlayLayers = { skeleton: true, face: true, objects: true, labels: true };

function personKey(person: OverlayMessage["persons"][number], index: number): number {
  return person.person_id ?? person.track_id ?? index + 1;
}

/** Small handset glyph at the bbox corner (unit-testable). */
export function drawPhoneIcon(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size = 14,
): void {
  const w = size * 0.55;
  const h = size;
  ctx.save();
  ctx.fillStyle = "#f8fafc";
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 2);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x + w / 2, y + h - 3, 1.2, 0, Math.PI * 2);
  ctx.fillStyle = "#0f172a";
  ctx.fill();
  ctx.restore();
}

function drawLabelChip(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string): void {
  ctx.save();
  ctx.font = "11px system-ui, sans-serif";
  const pad = 4;
  const w = ctx.measureText(text).width + pad * 2;
  const h = 16;
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.92;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 3);
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#fff";
  ctx.fillText(text, x + pad, y + h - 4);
  ctx.restore();
}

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

  overlay.persons.forEach((person, index) => {
    const pid = personKey(person, index);
    const color = personColor(pid);
    const away = person.state === "away";
    const boxOnly = person.keypoints.length === 0;

    if (layers.skeleton && !boxOnly) {
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2;
      if (away) ctx.setLineDash([6, 4]);
      else ctx.setLineDash([]);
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
      for (const k of person.keypoints) {
        if (k[2] < 0.3) continue;
        const p = pt(k[0], k[1]);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.setLineDash([]);
    }

    if (person.bbox) {
      const [x1, y1, x2, y2] = person.bbox;
      const a = pt(x1, y1);
      const b = pt(x2, y2);
      ctx.strokeStyle = color;
      ctx.lineWidth = boxOnly ? 2.5 : 1.5;
      if (away) ctx.setLineDash([6, 4]);
      else ctx.setLineDash([]);
      ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
      ctx.setLineDash([]);

      if (hasPhoneInteraction(person.phone)) {
        drawPhoneIcon(ctx, b.x - 16, a.y + 2);
      }
      if (layers.labels && person.person_id != null) {
        const chip = personChipLabel(person.person_id, person.seat);
        const note = postureNote(person.posture, person.state);
        const label = note ? `${chip} · ${note}` : chip;
        drawLabelChip(ctx, label, a.x, Math.max(0, a.y - 18), color);
      }
    }
  });

  if (layers.skeleton) {
    for (const hand of overlay.hands ?? []) {
      const rude = hand.gesture === "middle_finger";
      const color = rude ? "#dc2626" : hand.primary ? "#14b8a6" : "#94a3b8";
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([]);
      for (const [a, b] of HAND_CONNECTIONS) {
        const ka = hand.landmarks[a];
        const kb = hand.landmarks[b];
        if (!ka || !kb) continue;
        const pa = pt(ka[0], ka[1]);
        const pb = pt(kb[0], kb[1]);
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
      const wrist = hand.landmarks[0];
      const label = gestureLabel(hand.gesture);
      if (layers.labels && wrist && label) {
        const p = pt(wrist[0], wrist[1]);
        drawLabelChip(ctx, label, p.x, p.y + 4, color);
      }
    }
  }

  if (layers.face && overlay.face?.bbox) {
    const [x1, y1, x2, y2] = overlay.face.bbox;
    const a = pt(x1, y1);
    const b = pt(x2, y2);
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = 2;
    ctx.setLineDash([]);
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
    ctx.setLineDash([]);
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

/**
 * The framing range during camera setup, a readjust or a camera move: the box the face centre
 * must stay in, and a dot on the face centre (green inside, amber outside).
 */
export function drawFramingGuide(
  ctx: CanvasRenderingContext2D,
  overlay: OverlayMessage,
  framing: FramingInfo,
  width: number,
  height: number,
): void {
  if (framing.phase === "ok") return;
  const box = letterbox(width, height, overlay.width, overlay.height);
  const pt = (x: number, y: number) => toCanvas(x, y, box, overlay.width, overlay.height);
  const [x1, y1, x2, y2] = framing.zone;
  const a = pt(x1, y1);
  const b = pt(x2, y2);
  const face = overlay.face?.bbox;
  const cx = face ? (face[0] + face[2]) / 2 : null;
  const cy = face ? (face[1] + face[3]) / 2 : null;
  const inside = cx != null && cy != null && cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2;
  const color = inside ? "#10b981" : "#f59e0b";
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 6]);
  ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
  ctx.setLineDash([]);
  if (cx != null && cy != null) {
    const p = pt(cx, cy);
    ctx.fillStyle = color;
    ctx.strokeStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
  drawLabelChip(ctx, "Keep the dot inside this box", a.x + 4, a.y + 4, color);
}

export function OverlayCanvas({
  getOverlay,
  layers,
  getFraming,
  label = "Pose and detection overlay",
}: {
  getOverlay: () => OverlayMessage | null;
  layers: OverlayLayers;
  getFraming?: () => FramingInfo | null | undefined;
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
          const framing = getFraming?.();
          if (framing) drawFramingGuide(ctx, overlay, framing, w, h);
          ctx.restore();
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [getOverlay, getFraming]);

  return <canvas ref={ref} aria-label={label} role="img" className="pointer-events-none absolute inset-0" />;
}
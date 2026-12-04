// Mirrors POSE_CONNECTIONS in backend/core/types.py (33 MediaPipe landmarks).
export const POSE_CONNECTIONS: readonly (readonly [number, number])[] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [15, 17], [15, 19], [15, 21], [16, 18], [16, 20], [16, 22],
  [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28],
  [0, 2], [0, 5], [2, 7], [5, 8], [9, 10],
];

export interface Letterbox {
  scale: number;
  offsetX: number;
  offsetY: number;
  drawnW: number;
  drawnH: number;
}

/** object-fit: contain math — map a source frame into a container box. */
export function letterbox(containerW: number, containerH: number, sourceW: number, sourceH: number): Letterbox {
  if (containerW <= 0 || containerH <= 0 || sourceW <= 0 || sourceH <= 0) {
    return { scale: 0, offsetX: 0, offsetY: 0, drawnW: 0, drawnH: 0 };
  }
  const scale = Math.min(containerW / sourceW, containerH / sourceH);
  const drawnW = sourceW * scale;
  const drawnH = sourceH * scale;
  return { scale, offsetX: (containerW - drawnW) / 2, offsetY: (containerH - drawnH) / 2, drawnW, drawnH };
}

/** Normalized (0..1) point → canvas pixels through the letterbox. */
export function toCanvas(
  x: number,
  y: number,
  box: Letterbox,
  sourceW: number,
  sourceH: number,
): { x: number; y: number } {
  return { x: box.offsetX + x * sourceW * box.scale, y: box.offsetY + y * sourceH * box.scale };
}

/** Gaze arrow endpoint from yaw/pitch (degrees). Returns normalized offset. */
export function gazeArrow(yawDeg: number, pitchDeg: number, length = 0.12): { dx: number; dy: number } {
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;
  return { dx: Math.sin(yaw) * length, dy: -Math.sin(pitch) * length };
}

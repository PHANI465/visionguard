// Mirrors POSE_CONNECTIONS in backend/core/types.py (33 MediaPipe landmarks).
export const POSE_CONNECTIONS: readonly (readonly [number, number])[] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [15, 17], [15, 19], [15, 21], [16, 18], [16, 20], [16, 22],
  [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28],
  [0, 2], [0, 5], [2, 7], [5, 8], [9, 10],
];

// MediaPipe hand: 0 wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20.
export const HAND_CONNECTIONS: readonly (readonly [number, number])[] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const GESTURE_LABELS: Record<string, string> = {
  open_palm: "open hand",
  fist: "fist",
  point: "pointing",
  peace: "two fingers",
  thumb: "thumb",
  middle_finger: "rude gesture",
  pinch: "pinch / pen grip",
};

/** Readable gesture name for the overlay chip; null for shapes not worth a label. */
export function gestureLabel(gesture: string): string | null {
  return GESTURE_LABELS[gesture] ?? null;
}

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

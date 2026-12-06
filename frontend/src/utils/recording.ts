import type { components } from "../types/openapi";

export type Recording = components["schemas"]["RecordingOut"];

/**
 * Video seconds at which wall time `atMs` is shown. The recording is constant-rate from
 * `started_at`; gaps longer than the server's fill limit were cut and are listed in `gaps`.
 * Mirrors backend RecordingInfo.video_time.
 */
export function videoTime(recording: Pick<Recording, "started_at" | "gaps">, atMs: number): number {
  let t = (atMs - Date.parse(recording.started_at)) / 1000;
  for (const gap of recording.gaps) {
    if (t >= gap.at_s + gap.skipped_s) t -= gap.skipped_s;
    else if (t > gap.at_s) return gap.at_s;
  }
  return Math.max(t, 0);
}

/** Inverse of videoTime: the wall time (ms) shown at video second `t`. */
export function wallTimeMs(recording: Pick<Recording, "started_at" | "gaps">, t: number): number {
  let skipped = 0;
  for (const gap of recording.gaps) {
    if (t >= gap.at_s) skipped += gap.skipped_s;
  }
  return Date.parse(recording.started_at) + (t + skipped) * 1000;
}

/** Only H.264 plays in every browser; other codecs are offered as a download. */
export function playable(recording: Pick<Recording, "codec">): boolean {
  return recording.codec === "avc1";
}

import type { TimelineSegment } from "../types/api";

export interface LaidSegment extends TimelineSegment {
  xPct: number;
  wPct: number;
}

/** Lay segments out as % of [viewStart, viewEnd]; clamps and drops empty ones. */
export function layoutSegments(
  segments: TimelineSegment[],
  viewStart: number,
  viewEnd: number,
): LaidSegment[] {
  const span = viewEnd - viewStart;
  if (span <= 0) return [];
  const out: LaidSegment[] = [];
  for (const seg of segments) {
    const start = Math.max(seg.start, viewStart);
    const end = Math.min(seg.end, viewEnd);
    if (end <= start) continue;
    out.push({ ...seg, start, end, xPct: ((start - viewStart) / span) * 100, wPct: ((end - start) / span) * 100 });
  }
  return out;
}

export function segmentAt(segments: TimelineSegment[], t: number): TimelineSegment | null {
  return segments.find((s) => t >= s.start && t < s.end) ?? null;
}

/** Brush-zoom helper: clamp a selection to the domain and enforce a minimum span. */
export function clampBrush(
  a: number,
  b: number,
  domainStart: number,
  domainEnd: number,
  minSpan = 1,
): { start: number; end: number } {
  const start = Math.max(domainStart, Math.min(a, b));
  let end = Math.min(domainEnd, Math.max(a, b));
  if (end - start < minSpan) end = Math.min(domainEnd, start + minSpan);
  return { start, end };
}

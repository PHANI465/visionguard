import type { PhoneEpisode, Timeline } from "../types/api";
import { labelText } from "./format";
import { anomalyText, flagsPredicted, phoneText, type FeedItem } from "./liveFeed";

/**
 * The feedback lines for a finished session, rebuilt from what the API stored: activity segments,
 * anomalies and phone episodes. Keys match the live feed (`activity:<start frame>`,
 * `anomaly:<event id>`, `phone:<episode id>`), so a line marked live shows as marked here.
 */
export function reviewFeed(timeline: Timeline, phoneEpisodes: readonly PhoneEpisode[] = []): FeedItem[] {
  const t0 = Date.parse(timeline.started_at);
  const iso = (secs: number) => new Date(t0 + secs * 1000).toISOString();
  const items: FeedItem[] = [];
  for (const s of timeline.segments) {
    const start = s.startAt ?? iso(s.start);
    items.push({
      key: s.frame != null ? `activity:${s.frame}` : `activity:at:${start}`,
      kind: "activity",
      predicted: s.label,
      text: labelText(s.label),
      start,
      end: s.endAt ?? iso(s.end),
      frame: s.frame ?? null,
      confidence: s.confidence,
    });
  }
  for (const a of timeline.anomalies) {
    const predicted = flagsPredicted(a.flags);
    const at = a.at ?? iso(a.timestamp);
    items.push({
      key: `anomaly:${a.id}`,
      kind: "anomaly",
      predicted,
      text: anomalyText(a.level, predicted),
      start: at,
      end: at,
      frame: a.frame ?? null,
      level: a.level,
    });
  }
  for (const e of phoneEpisodes) {
    items.push({
      key: `phone:${e.id}`,
      kind: "phone_episode",
      predicted: e.interaction,
      text: phoneText(e.person_id, e.interaction),
      start: e.started_at,
      end: e.ended_at ?? null,
      frame: null,
    });
  }
  return items.sort((a, b) => Date.parse(a.start) - Date.parse(b.start) || a.key.localeCompare(b.key));
}

/** The line on screen at wall time `atMs`: the last one that has started. */
export function itemAt(items: readonly FeedItem[], atMs: number): FeedItem | null {
  let current: FeedItem | null = null;
  for (const item of items) {
    if (Date.parse(item.start) > atMs) break;
    current = item;
  }
  return current;
}

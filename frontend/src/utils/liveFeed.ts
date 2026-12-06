import type {
  ActivityLabel,
  ActivityMessage,
  AnomalyMessage,
  PersonMessage,
  PhoneEpisodeMessage,
} from "../types/api";
import { labelText } from "./format";

/**
 * One line in the Monitor feedback panel: a prediction a human can mark right or wrong.
 * `key` is stable per prediction and is the `item_key` sent to PUT /sessions/{id}/feedback.
 */
export type FeedKind = "activity" | "anomaly" | "person" | "phone_episode";
export interface FeedItem {
  key: string;
  kind: FeedKind;
  /** Machine value stored as `predicted` (activity label, anomaly flags, ...). */
  predicted: string;
  /** Human text shown in the panel. */
  text: string;
  start: string;
  /** null while an activity segment or phone episode is still open. */
  end: string | null;
  /** null for review items whose source row has no frame number. */
  frame: number | null;
  confidence?: number;
  level?: AnomalyMessage["level"];
}

/** Keeps the panel bounded on long sessions; older lines are already in the DB if marked. */
export const MAX_FEED_ITEMS = 300;

type FeedMessage = ActivityMessage | AnomalyMessage | PersonMessage | PhoneEpisodeMessage;

/** Stored `predicted` for an anomaly: its flags, sorted (shared with the review feed). */
export function flagsPredicted(flags: readonly string[]): string {
  return flags.length > 0 ? [...flags].sort().join(",") : "unusual_behaviour";
}

export function anomalyText(level: string, predicted: string): string {
  return `${labelText(level)} alert: ${predicted.split(",").map(labelText).join(", ")}`;
}

export function phoneText(personId: number, interaction: string): string {
  return `P${personId} phone ${labelText(interaction).toLowerCase()}`;
}

function anomalyPredicted(msg: AnomalyMessage): string {
  return flagsPredicted(msg.new_flags.length > 0 ? msg.new_flags : msg.flags);
}

const PERSON_TEXT: Record<PersonMessage["event"], string> = {
  appeared: "appeared",
  state_changed: "is now",
  left: "left",
  returned: "came back",
  seat_changed: "changed seat",
  subject_mismatch: "is not the expected person",
};

function lastOpenActivity(feed: readonly FeedItem[]): number {
  for (let i = feed.length - 1; i >= 0; i -= 1) {
    if (feed[i]!.kind === "activity") return feed[i]!.end === null ? i : -1;
  }
  return -1;
}

/**
 * Fold one WS message into the feed. Activity arrives ~1 Hz; a new line starts only when the
 * label changes, and the previous segment is closed at that instant. Returns the same array
 * when nothing changed so React selectors don't re-render.
 */
export function applyToFeed(feed: readonly FeedItem[], msg: FeedMessage): readonly FeedItem[] {
  let next: FeedItem[] | null = null;
  if (msg.type === "activity") {
    const open = lastOpenActivity(feed);
    if (open >= 0 && feed[open]!.predicted === msg.label) return feed;
    next = [...feed];
    if (open >= 0) next[open] = { ...next[open]!, end: msg.timestamp };
    next.push({
      key: `activity:${msg.frame_number}`,
      kind: "activity",
      predicted: msg.label,
      text: labelText(msg.label),
      start: msg.timestamp,
      end: null,
      frame: msg.frame_number,
      confidence: msg.confidence,
    });
  } else if (msg.type === "anomaly") {
    const predicted = anomalyPredicted(msg);
    next = [
      ...feed,
      {
        key: `anomaly:${msg.event_id}`,
        kind: "anomaly",
        predicted,
        text: anomalyText(msg.level, predicted),
        start: msg.timestamp,
        end: msg.timestamp,
        frame: msg.frame_number,
        level: msg.level,
      },
    ];
  } else if (msg.type === "person") {
    const predicted = `${msg.event}:${msg.state}`;
    const verb = PERSON_TEXT[msg.event];
    const tail = msg.event === "state_changed" ? ` ${msg.state}` : "";
    next = [
      ...feed,
      {
        key: `person:${msg.person_id}:${msg.frame_number}:${msg.event}`,
        kind: "person",
        predicted,
        text: `P${msg.person_id} ${verb}${tail}`,
        start: msg.timestamp,
        end: msg.timestamp,
        frame: msg.frame_number,
      },
    ];
  } else {
    const key = `phone:${msg.episode_id}`;
    const at = feed.findIndex((f) => f.key === key);
    const item: FeedItem = {
      key,
      kind: "phone_episode",
      predicted: msg.interaction,
      text: phoneText(msg.person_id, msg.interaction),
      start: msg.started_at,
      end: msg.ended_at,
      frame: at >= 0 ? feed[at]!.frame : msg.frame_number,
    };
    next = [...feed];
    if (at >= 0) next[at] = item;
    else next.push(item);
  }
  return next.length > MAX_FEED_ITEMS ? next.slice(next.length - MAX_FEED_ITEMS) : next;
}

/** Labels offered when an activity line is marked wrong, in keyboard order (1..9, 0). */
export function correctionChoices(predicted: string, all: readonly ActivityLabel[]): ActivityLabel[] {
  return all.filter((l) => l !== predicted);
}

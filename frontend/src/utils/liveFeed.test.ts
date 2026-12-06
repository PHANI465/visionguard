import { describe, expect, it } from "vitest";
import { ACTIVITY_LABELS, type ActivityMessage, type AnomalyMessage, type PersonMessage, type PhoneEpisodeMessage } from "../types/api";
import { applyToFeed, correctionChoices, MAX_FEED_ITEMS, type FeedItem } from "./liveFeed";

const at = (s: number) => new Date(Date.UTC(2026, 11, 6, 10, 0, s)).toISOString();

const activity = (label: ActivityMessage["label"], s: number, confidence = 0.8): ActivityMessage => ({
  type: "activity",
  session_id: "s",
  timestamp: at(s),
  label,
  confidence,
  changed: true,
  probabilities: {},
  model: "heuristic-v1",
  frame_number: s * 5,
});

const anomaly = (flags: string[], newFlags: string[], s: number): AnomalyMessage => ({
  type: "anomaly",
  session_id: "s",
  timestamp: at(s),
  event_id: `e${s}`,
  severity: 0.7,
  level: "medium",
  flags,
  new_flags: newFlags,
  rule_score: 0.7,
  deviation_score: 0.1,
  activity_label: null,
  frame_number: s * 5,
});

const phone = (event: "started" | "ended", s: number): PhoneEpisodeMessage => ({
  type: "phone_episode",
  session_id: "s",
  timestamp: at(s),
  episode_id: "ep1",
  person_id: 1,
  event,
  started_at: at(2),
  ended_at: event === "ended" ? at(s) : null,
  duration_s: s - 2,
  interaction: "texting",
  interaction_seconds: { texting: s - 2 },
  frame_number: s * 5,
});

function fold(msgs: Parameters<typeof applyToFeed>[1][]): readonly FeedItem[] {
  return msgs.reduce<readonly FeedItem[]>((feed, m) => applyToFeed(feed, m), []);
}

describe("applyToFeed", () => {
  it("starts a line only when the activity label changes and closes the previous segment then", () => {
    const feed = fold([activity("focused_work", 0), activity("focused_work", 1), activity("phone_use", 4, 0.9)]);
    expect(feed.map((f) => [f.key, f.predicted, f.start, f.end])).toEqual([
      ["activity:0", "focused_work", at(0), at(4)],
      ["activity:20", "phone_use", at(4), null],
    ]);
    expect(feed[1]).toMatchObject({ text: "Phone Use", confidence: 0.9, kind: "activity" });
  });

  it("returns the same array when nothing changed", () => {
    const feed = fold([activity("idle", 0)]);
    expect(applyToFeed(feed, activity("idle", 1))).toBe(feed);
  });

  it("keeps an activity segment open across interleaved alerts", () => {
    const feed = fold([activity("idle", 0), anomaly(["phone_visible"], ["phone_visible"], 1), activity("idle", 2)]);
    expect(feed).toHaveLength(2);
    expect(feed[0]!.end).toBeNull();
  });

  it("names alerts by their new flags, falling back to all flags, then to unusual behaviour", () => {
    const feed = fold([
      anomaly(["b_rule", "a_rule"], ["b_rule"], 1),
      anomaly(["b_rule", "a_rule"], [], 2),
      anomaly([], [], 3),
    ]);
    expect(feed.map((f) => f.predicted)).toEqual(["b_rule", "a_rule,b_rule", "unusual_behaviour"]);
    expect(feed[1]).toMatchObject({ key: "anomaly:e2", text: "Medium alert: A Rule, B Rule", level: "medium" });
  });

  it("describes person events", () => {
    const person = (event: PersonMessage["event"], state: PersonMessage["state"], s: number): PersonMessage => ({
      type: "person",
      session_id: "s",
      timestamp: at(s),
      person_id: 2,
      event,
      state,
      seat: 1,
      is_primary: false,
      frame_number: s,
    });
    const feed = fold([person("appeared", "present", 1), person("state_changed", "away", 2), person("subject_mismatch", "present", 3)]);
    expect(feed.map((f) => f.text)).toEqual(["P2 appeared", "P2 is now away", "P2 is not the expected person"]);
    expect(feed.map((f) => f.predicted)).toEqual(["appeared:present", "state_changed:away", "subject_mismatch:present"]);
    expect(new Set(feed.map((f) => f.key)).size).toBe(3);
  });

  it("updates a phone episode in place when it ends", () => {
    const feed = fold([phone("started", 2), activity("phone_use", 3), phone("ended", 9)]);
    expect(feed).toHaveLength(2);
    expect(feed[0]).toMatchObject({ key: "phone:ep1", text: "P1 phone texting", start: at(2), end: at(9), frame: 10 });
  });

  it("drops the oldest lines past the cap", () => {
    let feed: readonly FeedItem[] = [];
    for (let i = 0; i < MAX_FEED_ITEMS + 5; i += 1) feed = applyToFeed(feed, anomaly(["r"], ["r"], i));
    expect(feed).toHaveLength(MAX_FEED_ITEMS);
    expect(feed[0]!.key).toBe("anomaly:e5");
  });
});

describe("correctionChoices", () => {
  it("offers every other activity label in a stable order", () => {
    const choices = correctionChoices("idle", ACTIVITY_LABELS);
    expect(choices).toHaveLength(ACTIVITY_LABELS.length - 1);
    expect(choices).not.toContain("idle");
    expect(choices[0]).toBe("focused_work");
  });
});

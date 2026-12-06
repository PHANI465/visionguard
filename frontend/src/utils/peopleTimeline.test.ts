import { describe, expect, it } from "vitest";
import type { PeopleOut } from "../types/api";
import { departuresAndAwayRows, peopleIntervalsSeconds } from "./peopleTimeline";

const started = "2026-12-01T10:00:00Z";

describe("peopleTimeline", () => {
  it("converts intervals to seconds on the session axis", () => {
    const people: PeopleOut = {
      session_id: "s1",
      people: [{ person_id: 1, label: "P1", seat: 1, is_primary: true, first_seen: started, last_seen: started, present_s: 10, away_s: 0, absent_s: 0, departures: 0, phone_s: 0, phone_episodes: 0 }],
      intervals: [
        { person_id: 1, state: "present", start: started, end: "2026-12-01T10:00:30Z" },
      ],
    };
    const iv = peopleIntervalsSeconds(people, started);
    expect(iv[0]!.startS).toBe(0);
    expect(iv[0]!.endS).toBeCloseTo(30);
  });

  it("lists away and absent intervals for the departures table", () => {
    const people: PeopleOut = {
      session_id: "s1",
      people: [
        { person_id: 2, label: "P2", seat: 2, is_primary: false, first_seen: started, last_seen: started, present_s: 0, away_s: 10, absent_s: 20, departures: 1, phone_s: 0, phone_episodes: 0 },
      ],
      intervals: [
        { person_id: 2, state: "absent", start: started, end: "2026-12-01T10:00:20Z" },
        { person_id: 2, state: "away", start: "2026-12-01T10:00:20Z", end: "2026-12-01T10:00:30Z" },
      ],
    };
    const rows = departuresAndAwayRows(people, started);
    expect(rows).toHaveLength(2);
    expect(rows[0]!.state).toBe("absent");
    expect(rows[0]!.durationS).toBeCloseTo(20);
  });
});
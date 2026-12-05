import type { PeopleOut, PresenceInterval, PresenceState } from "../types/api";
import { fmtDuration } from "./format";

export interface IntervalSeconds extends PresenceInterval {
  startS: number;
  endS: number;
}

export function peopleIntervalsSeconds(people: PeopleOut, startedAt: string): IntervalSeconds[] {
  const t0 = Date.parse(startedAt);
  return people.intervals.map((iv) => ({
    ...iv,
    startS: Math.max(0, (Date.parse(iv.start) - t0) / 1000),
    endS: Math.max(0, (Date.parse(iv.end) - t0) / 1000),
  }));
}

export interface AwayOrDepartureRow {
  personId: number;
  label: string;
  state: Extract<PresenceState, "away" | "absent">;
  startS: number;
  endS: number;
  durationS: number;
}

export function departuresAndAwayRows(
  people: PeopleOut,
  startedAt: string,
): AwayOrDepartureRow[] {
  const labels = new Map(people.people.map((p) => [p.person_id, p.label]));
  return peopleIntervalsSeconds(people, startedAt)
    .filter((iv): iv is IntervalSeconds & { state: "away" | "absent" } => iv.state === "away" || iv.state === "absent")
    .map((iv) => ({
      personId: iv.person_id,
      label: labels.get(iv.person_id) ?? `P${iv.person_id}`,
      state: iv.state,
      startS: iv.startS,
      endS: iv.endS,
      durationS: Math.max(0, iv.endS - iv.startS),
    }));
}

export const PRESENCE_FILL: Record<PresenceState, string> = {
  present: "#16a34a",
  away: "#eab308",
  absent: "#64748b",
};

export function formatIntervalTime(seconds: number): string {
  return fmtDuration(seconds);
}
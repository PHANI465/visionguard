import { describe, expect, it } from "vitest";
import type { SessionListItem } from "../types/api";

function peopleCount(s: SessionListItem): number {
  return s.summary?.people_count ?? s.live?.people ?? 0;
}
function phoneSeconds(s: SessionListItem): number {
  return s.summary?.phone_seconds ?? 0;
}

function sortRows(items: SessionListItem[], key: "people" | "phone", dir: "asc" | "desc"): SessionListItem[] {
  const pick = key === "people" ? peopleCount : phoneSeconds;
  return [...items].sort((a, b) => (dir === "asc" ? pick(a) - pick(b) : pick(b) - pick(a)));
}

const base = (id: string, people: number, phone: number): SessionListItem =>
  ({
    id,
    summary: { people_count: people, phone_seconds: phone },
    live: null,
  }) as SessionListItem;

describe("sessions list client sort", () => {
  it("sorts the current page by people count then phone seconds", () => {
    const items = [base("a", 1, 10), base("b", 3, 5), base("c", 2, 40)];
    expect(sortRows(items, "people", "desc").map((s) => s.id)).toEqual(["b", "c", "a"]);
    expect(sortRows(items, "phone", "asc").map((s) => s.id)).toEqual(["b", "a", "c"]);
  });
});
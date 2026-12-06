import { describe, expect, it } from "vitest";
import { hasPhoneInteraction, personChipLabel, personColor, postureNote } from "./peopleVisual";

describe("peopleVisual", () => {
  it("assigns stable palette colours by person_id", () => {
    expect(personColor(1)).toBe("#0072B2");
    expect(personColor(2)).toBe("#E69F00");
    expect(personColor(1)).toBe(personColor(1));
  });

  it("formats label chips", () => {
    expect(personChipLabel(1, 1)).toBe("P1");
    expect(personChipLabel(2, 2)).toBe("P2 · seat 2");
  });

  it("labels standing and out-of-seat people", () => {
    expect(postureNote("standing", "away")).toBe("standing");
    expect(postureNote("upright", "away")).toBe("out of seat");
    expect(postureNote("slouching", "present")).toBeNull();
    expect(postureNote(undefined, undefined)).toBeNull();
  });

  it("detects active phone interaction", () => {
    expect(hasPhoneInteraction("texting")).toBe(true);
    expect(hasPhoneInteraction("none")).toBe(false);
    expect(hasPhoneInteraction(null)).toBe(false);
  });
});
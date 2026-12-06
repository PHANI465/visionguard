import type { PhoneInteraction } from "../types/api";

/** Colour-blind-safe palette (Tol bright), stable per session-scoped person_id. */
const PERSON_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#882255", "#332288"] as const;

export function personColor(personId: number): string {
  const idx = Math.max(0, personId - 1) % PERSON_COLORS.length;
  return PERSON_COLORS[idx]!;
}

export function personChipLabel(personId: number, seat: number | null | undefined): string {
  const base = `P${personId}`;
  if (seat != null && seat > 1) return `${base} · seat ${seat}`;
  return base;
}

export type OverlayPosture = "upright" | "slouching" | "turning" | "standing" | "unknown" | null | undefined;

/** Standing is labelled (never flagged); a seated person outside their seat reads "out of seat". */
export function postureNote(posture: OverlayPosture, state: string | null | undefined): string | null {
  if (posture === "standing") return "standing";
  if (state === "away") return "out of seat";
  return null;
}

export function phoneInteractionLabel(phone: PhoneInteraction | null | undefined): string | null {
  if (!phone) return null;
  return phone;
}

export type OverlayPhone = PhoneInteraction | "none" | null | undefined;

export function hasPhoneInteraction(phone: OverlayPhone): boolean {
  return Boolean(phone && phone !== "none");
}
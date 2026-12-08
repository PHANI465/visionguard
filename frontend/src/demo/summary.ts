import { gestureLabel } from "../utils/pose";
import type { PhoneUse } from "./phone";
import type { Posture } from "./poseFeatures";
import type { FrameAnalysis } from "./vision";

export interface Cue {
  label: string;
  active: boolean;
  note: string;
}

export interface HandSummary {
  label: string; // the overlay gesture, e.g. "two fingers"
  trainingClass: string; // the HaGRID class the MLP picked, e.g. "two up"
  confidence: number;
  rude: boolean;
}

export interface PhoneSummary {
  use: PhoneUse;
  label: string;
  note: string;
  level: "quiet" | "cue" | "alert";
}

export interface FrameSummary {
  people: number;
  posture: string;
  phone: PhoneSummary;
  cues: Cue[];
  hands: HandSummary[];
}

const POSTURE_TEXT: Record<Posture, string> = {
  upright: "Upright",
  slouching: "Slouching or leaning",
  turning: "Turned away",
  unknown: "Shoulders not in view",
};

// What the exam_strict profile (data/rules/exam_strict.json) does with each phone state.
const PHONE_TEXT: Record<PhoneUse, Omit<PhoneSummary, "use">> = {
  none: { label: "No phone", note: "Hold a phone up, in your hand or to your ear.", level: "quiet" },
  in_view: { label: "Phone in view", note: "An exam session flags a phone visible for 2 s (medium).", level: "cue" },
  in_hand: { label: "Phone in hand", note: "An exam session flags a phone in hand (medium).", level: "cue" },
  shown: {
    label: "Phone held up to the camera",
    note: "In front of the face, so not a call. An exam session flags it as a visible phone (medium).",
    level: "cue",
  },
  at_ear: { label: "Phone at the ear", note: "An exam session flags this as a phone call (high).", level: "alert" },
};

/** What the signals panel shows for one analysed frame. */
export function summarize(frame: FrameAnalysis): FrameSummary {
  const f = frame.primary;
  const cues: Cue[] = [
    { label: "Hand near face", active: Boolean(f?.nearFace), note: "A wrist or fingertip close to the nose." },
    {
      label: "Hand at the ear",
      active: Boolean(f?.nearEar),
      note: "A raised hand at the ear, the pose of a call even when the phone is hidden.",
    },
    { label: "Reaching out", active: Boolean(f?.reaching), note: "A straight arm held out past the shoulders." },
    {
      label: "More than one person",
      active: frame.people.length > 1,
      note: "In a monitored session this raises a multiple-people alert.",
    },
  ];
  const hands = frame.hands.map(({ prediction }) => ({
    label: prediction.gesture === "other" ? "relaxed / other" : (gestureLabel(prediction.gesture) ?? prediction.gesture),
    trainingClass: prediction.name.replace(/_/g, " "),
    confidence: prediction.confidence,
    rude: prediction.gesture === "middle_finger",
  }));
  return {
    people: frame.people.length,
    posture: f ? POSTURE_TEXT[f.posture] : "No one in view",
    phone: { use: frame.phone.use, ...PHONE_TEXT[frame.phone.use] },
    cues,
    hands,
  };
}

/** Frames the panel's posture and phone readings are voted over (about half a second). */
export const SMOOTHING_FRAMES = 8;

/**
 * Majority vote over the last few frames for the readings that flicker frame to frame
 * (the server smooths its labels the same way, with a dwell time).
 */
export class SummarySmoother {
  private readonly postures: string[] = [];
  private readonly phones: PhoneUse[] = [];

  constructor(private readonly frames = SMOOTHING_FRAMES) {}

  private static majority<T>(items: readonly T[], fallback: T): T {
    const counts = new Map<T, number>();
    for (const item of items) counts.set(item, (counts.get(item) ?? 0) + 1);
    let best = fallback;
    let bestCount = 0;
    for (const [item, count] of counts) {
      if (count > bestCount) {
        best = item;
        bestCount = count;
      }
    }
    return best;
  }

  push(summary: FrameSummary): FrameSummary {
    this.postures.push(summary.posture);
    this.phones.push(summary.phone.use);
    if (this.postures.length > this.frames) this.postures.shift();
    if (this.phones.length > this.frames) this.phones.shift();
    const use = SummarySmoother.majority(this.phones, summary.phone.use);
    return {
      ...summary,
      posture: SummarySmoother.majority(this.postures, summary.posture),
      phone: { use, ...PHONE_TEXT[use] },
    };
  }
}

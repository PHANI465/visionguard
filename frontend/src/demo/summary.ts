import { gestureLabel } from "../utils/pose";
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

export interface FrameSummary {
  people: number;
  posture: string;
  cues: Cue[];
  hands: HandSummary[];
}

const POSTURE_TEXT: Record<Posture, string> = {
  upright: "Upright",
  slouching: "Slouching or leaning",
  turning: "Turned away",
  unknown: "Shoulders not in view",
};

/** What the signals panel shows for one analysed frame. */
export function summarize(frame: FrameAnalysis): FrameSummary {
  const f = frame.primary;
  const cues: Cue[] = [
    { label: "Hand near face", active: Boolean(f?.nearFace), note: "A wrist or fingertip close to the nose." },
    {
      label: "Phone-to-ear pose",
      active: Boolean(f?.nearEar),
      note: "A raised hand at the ear. The server calls it a phone call only when it also sees a phone.",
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
  return { people: frame.people.length, posture: f ? POSTURE_TEXT[f.posture] : "No one in view", cues, hands };
}

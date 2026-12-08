import { describe, expect, it } from "vitest";
import { boxDistance, phoneUse, type PhoneBox } from "./phone";
import type { Keypoint } from "./poseFeatures";
import { poseBox } from "./poseFeatures";
import { SummarySmoother, summarize } from "./summary";
import type { FrameAnalysis } from "./vision";

const ASPECT = 1; // square frame keeps the arithmetic readable

/** A frontal person: nose (0.5, 0.3), ears 0.08 either side, shoulders at y 0.5, a wrist at `wrist`. */
function person(wrist: [number, number] = [0.4, 0.8]) {
  const kp: Keypoint[] = Array.from({ length: 33 }, () => [0.5, 0.6, 0, 0] as const);
  const set = (i: number, x: number, y: number) => (kp[i] = [x, y, 0, 1]);
  set(0, 0.5, 0.3); // nose
  set(7, 0.58, 0.3); // left ear (image right)
  set(8, 0.42, 0.3);
  set(11, 0.62, 0.5);
  set(12, 0.38, 0.5);
  set(23, 0.6, 0.9);
  set(24, 0.4, 0.9);
  set(16, wrist[0], wrist[1]); // right wrist
  return { keypoints: kp, box: poseBox(kp) };
}

const phone = (x1: number, y1: number, x2: number, y2: number, score = 0.8): PhoneBox => ({ x1, y1, x2, y2, score });

describe("phone use", () => {
  it("measures point-to-box distance as 0 inside", () => {
    expect(boxDistance([0.5, 0.5], { x1: 0.4, y1: 0.4, x2: 0.6, y2: 0.6 })).toBe(0);
    expect(boxDistance([0.7, 0.5], { x1: 0.4, y1: 0.4, x2: 0.6, y2: 0.6 })).toBeCloseTo(0.1);
  });

  it("reports nothing without a confident phone", () => {
    expect(phoneUse(person(), [], [], ASPECT).use).toBe("none");
    expect(phoneUse(person(), [phone(0.1, 0.1, 0.2, 0.2, 0.25)], [], ASPECT).use).toBe("none");
  });

  it("sees a phone with nobody in view", () => {
    expect(phoneUse(null, [phone(0.1, 0.1, 0.2, 0.2)], [], ASPECT).use).toBe("in_view");
  });

  it("tells a phone in hand from one lying away from the hands", () => {
    const desk = phone(0.75, 0.85, 0.85, 0.95);
    expect(phoneUse(person(), [desk], [], ASPECT).use).toBe("in_view");
    const held = phone(0.36, 0.7, 0.44, 0.78);
    expect(phoneUse(person([0.4, 0.8]), [held], [], ASPECT).use).toBe("in_hand");
    // Hand-tracker landmarks count as well as the pose wrists.
    expect(phoneUse(person([0.1, 0.1]), [held], [[{ x: 0.4, y: 0.75 }]], ASPECT)).toMatchObject({ use: "in_hand" });
  });

  it("calls a small phone beside the face at the ear", () => {
    const atEar = phone(0.6, 0.24, 0.66, 0.36);
    expect(phoneUse(person([0.62, 0.36]), [atEar], [], ASPECT).use).toBe("at_ear");
  });

  it("treats a phone covering the face as held up to the camera, not a call", () => {
    const shown = phone(0.4, 0.18, 0.62, 0.45);
    expect(phoneUse(person([0.55, 0.45]), [shown], [], ASPECT).use).toBe("shown");
  });

  it("counts a big phone in front of the body as held when the hands are out of view", () => {
    const p = person();
    p.keypoints[16] = [0.4, 0.8, 0, 0]; // wrist not seen
    const close = phone(0.5, 0.6, 0.8, 1.0); // below the chin, larger than the face, to one side
    expect(phoneUse(p, [close], [], ASPECT).use).toBe("in_hand");
    expect(phoneUse(p, [phone(0.9, 0.6, 1.0, 0.7)], [], ASPECT).use).toBe("in_view"); // far to the side
    // With a hand in view far from it, the same phone is only in view.
    expect(phoneUse(person([0.1, 0.5]), [close], [], ASPECT).use).toBe("in_view");
  });

  it("does not call a big phone beside the ear a call", () => {
    const big = phone(0.58, 0.1, 0.9, 0.5);
    expect(phoneUse(person([0.62, 0.36]), [big], [], ASPECT).use).toBe("in_hand");
  });

  it("picks the phone nearest the person and estimates ear range without both ears", () => {
    const p = person();
    p.keypoints[8] = [0.42, 0.3, 0, 0]; // one ear hidden: no face estimate
    const far = phone(0.0, 0.0, 0.05, 0.05);
    const near = phone(0.59, 0.27, 0.63, 0.33);
    expect(phoneUse(p, [far, near], [], ASPECT)).toEqual({ use: "at_ear", phone: near });
  });
});

describe("summary smoothing", () => {
  function frame(posture: "upright" | "turning", use: "none" | "shown"): FrameAnalysis {
    return {
      people: [],
      others: [],
      peopleCount: 1,
      primary: {
        shoulderAngle: 0, lean: 0, yaw: 0, leftHandFace: 1, rightHandFace: 1, leftExtension: 0, rightExtension: 0,
        posture, nearFace: false, nearEar: false, reaching: false,
      },
      hands: [],
      phones: [],
      phone: { use, phone: null },
    };
  }

  it("votes posture and phone over recent frames so one odd frame does not flip them", () => {
    const smoother = new SummarySmoother(5);
    for (let i = 0; i < 4; i += 1) smoother.push(summarize(frame("upright", "shown")));
    const blip = smoother.push(summarize(frame("turning", "none")));
    expect(blip.posture).toBe("Upright");
    expect(blip.phone.label).toBe("Phone held up to the camera");
    for (let i = 0; i < 4; i += 1) smoother.push(summarize(frame("turning", "none")));
    const settled = smoother.push(summarize(frame("turning", "none")));
    expect(settled.posture).toBe("Turned away");
    expect(settled.phone.use).toBe("none");
  });

  it("describes each phone state with what an exam session does", () => {
    const at = summarize({ ...frame("upright", "none"), phone: { use: "at_ear", phone: null } });
    expect(at.phone).toMatchObject({ label: "Phone at the ear", level: "alert" });
    expect(at.phone.note).toContain("phone call (high)");
  });
});

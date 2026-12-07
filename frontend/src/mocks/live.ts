import type { WsMessage } from "../types/api";

const LABELS = ["focused_work", "focused_work", "reading", "writing", "looking_away", "phone_use", "idle"] as const;

/** Synthetic moving skeleton + rotating activity, 1 tick = 200 ms (5 Hz). */
export function liveMessage(sessionId: string, tick: number): WsMessage[] {
  const t = new Date().toISOString();
  const sway = Math.sin(tick / 6) * 0.04;
  const reach = Math.max(0, Math.sin(tick / 23)) * 0.15;
  // Humanoid BlazePose layout (x, y); arms sway, left wrist reaches periodically.
  const base: [number, number][] = [
    [0.5, 0.16], [0.47, 0.14], [0.46, 0.15], [0.44, 0.15], [0.53, 0.14], [0.54, 0.15], [0.56, 0.15],
    [0.42, 0.16], [0.58, 0.16], [0.47, 0.2], [0.53, 0.2],
    [0.4, 0.3], [0.6, 0.3], [0.34, 0.43], [0.66, 0.43], [0.32, 0.56], [0.68, 0.56],
    [0.3, 0.6], [0.7, 0.6], [0.31, 0.58], [0.69, 0.58], [0.3, 0.54], [0.7, 0.54],
    [0.43, 0.55], [0.57, 0.55], [0.42, 0.73], [0.58, 0.73], [0.42, 0.9], [0.58, 0.9],
    [0.4, 0.92], [0.6, 0.92], [0.44, 0.94], [0.56, 0.94],
  ];
  const keypoints: [number, number, number][] = base.map(([x, y], i) => [
    Number((x + sway + (i === 15 ? reach : 0) + (i >= 23 ? Math.sin(tick / 10) * 0.005 : 0)).toFixed(3)),
    Number(y.toFixed(3)),
    0.99,
  ]);
  const label = LABELS[Math.floor(tick / 25) % LABELS.length]!;
  const anomalyTick = tick % 90 === 45;
  const severity = anomalyTick ? 0.85 : label === "phone_use" ? 0.65 : 0.12;
  const msgs: WsMessage[] = [
    {
      type: "overlay", session_id: sessionId, timestamp: t, sequence: tick, width: 960, height: 540,
      persons: [
        {
          track_id: 1,
          person_id: 1,
          seat: 1,
          state: "present",
          phone: label === "phone_use" ? "texting" : "none",
          keypoints,
          bbox: [0.3, 0.1, 0.7, 0.95],
        },
        ...(tick > 120
          ? [{
              track_id: 2,
              person_id: 2,
              seat: 2,
              state: "away" as const,
              phone: "none" as const,
              keypoints: [] as [number, number, number][],
              bbox: [0.72, 0.15, 0.92, 0.9] as [number, number, number, number],
            }]
          : []),
      ],
      face: { bbox: [0.44, 0.12, 0.56, 0.3], yaw: Math.sin(tick / 8) * 18, pitch: Math.cos(tick / 9) * 6, roll: 1, gaze_region: 4, off_screen: false, eyes_closed: false },
      objects: label === "phone_use" ? [{ label: "phone", confidence: 0.82, bbox: [0.6, 0.5, 0.7, 0.65], track_id: 3 }] : [],
      hands: [
        {
          // A loose open hand resting below the right shoulder, fingers fanned upward.
          landmarks: Array.from({ length: 21 }, (_, i): [number, number] => {
            const finger = i === 0 ? 0 : Math.ceil(i / 4);
            const joint = i === 0 ? 0 : ((i - 1) % 4) + 1;
            return [0.6 + (finger - 2.5) * 0.012, 0.8 - joint * 0.018 + Math.sin(tick / 6) * 0.004];
          }),
          side: "right",
          gesture: "open_palm",
          primary: true,
        },
      ],
      severity, level: severity >= 0.8 ? "high" : severity >= 0.6 ? "medium" : severity >= 0.3 ? "low" : "none",
    },
    {
      type: "status", session_id: sessionId, timestamp: t,
      state: tick < 15 ? "calibrating" : "running", fps: 4.9, latency_ms_p50: 61, latency_ms_p95: 118,
      baseline_progress: Math.min(1, tick / 15), frames_processed: tick * 5, frames_dropped: 0, message: null,
    },
  ];
  if (tick % 5 === 0) {
    msgs.push({
      type: "activity", session_id: sessionId, timestamp: t, label, confidence: 0.91, changed: tick % 25 === 0,
      probabilities: { [label]: 0.91 }, model: "heuristic-v1", frame_number: tick * 5,
    });
  }
  if (tick === 130) {
    msgs.push({
      type: "person",
      session_id: sessionId,
      timestamp: t,
      person_id: 2,
      event: "subject_mismatch",
      state: "present",
      seat: 1,
      is_primary: false,
      frame_number: tick * 5,
    });
  }
  if (anomalyTick) {
    msgs.push({
      type: "anomaly", session_id: sessionId, timestamp: t,
      event_id: `00000000-0000-4000-a000-${String(tick).padStart(12, "0")}`,
      severity: 0.85, level: "high", flags: ["phone_detected"], new_flags: ["phone_detected"],
      rule_score: 0.8, deviation_score: 0.2, activity_label: "phone_use", frame_number: tick * 5,
      snapshot_url: null,
    });
  }
  return msgs;
}

import { z } from "zod";
import type { components } from "./openapi";

export type Role = "admin" | "monitor" | "viewer";
export type SourceType = components["schemas"]["SourceType"];
export type SessionStatus = "active" | "completed" | "error";
export type SeverityLevel = "none" | "low" | "medium" | "high";

export const ACTIVITY_LABELS = [
  "focused_work",
  "reading",
  "writing",
  "talking",
  "phone_use",
  "looking_away",
  "reaching",
  "idle",
  "absent",
  "multiple_people",
] as const;
export type ActivityLabel = (typeof ACTIVITY_LABELS)[number];

export const SEVERITY_COLORS: Record<SeverityLevel, string> = {
  none: "#16a34a",
  low: "#eab308",
  medium: "#f97316",
  high: "#dc2626",
};

// ---- REST types: aliases to the generated OpenAPI schemas (02-CONTRACTS) ----
type Schemas = components["schemas"];
export type User = Schemas["UserOut"];
export type TokenResponse = Schemas["TokenOut"];
export type AuthConfig = Schemas["AuthConfigOut"];
export type UserDirectoryItem = Schemas["UserDirectoryItem"];
export type SessionSummary = Schemas["SessionSummaryOut"];
export type Session = Schemas["SessionOut"];
/** Session list items are the same Session shape (lead decision 2026-12-03). */
export type SessionListItem = Schemas["SessionOut"];
export type SessionLive = Schemas["SessionLive"];
export type UploadResult = Schemas["UploadOut"];
export type AnalyticsSummary = Schemas["AnalyticsSummaryOut"];
export type CompareItem = Schemas["CompareItem"];
export type Rule = Schemas["Rule"];
export type RuleProfile = Omit<Schemas["RuleProfile"], "thresholds"> & {
  thresholds: NonNullable<Schemas["RuleProfile"]["thresholds"]>;
};
export type ProfileInfo = Schemas["ProfileListItem"];
export type Retention = Schemas["RetentionConfig"];
/** The retention settings plus when the clean-up last ran. */
export type RetentionInfo = Schemas["RetentionOut"];
export type PurgeReport = Schemas["PurgeReport"];
export type Webhook = Schemas["WebhookOut"] & { secret?: string };
export type WebhookCreated = Schemas["WebhookCreatedOut"];
export type AnomalyEventOut = Omit<Schemas["AnomalyEventOut"], "level" | "activity_label"> & {
  level: Exclude<SeverityLevel, "none">;
  activity_label: ActivityLabel | null;
};
export type PeopleOut = Schemas["PeopleOut"];
export type PersonSummary = Schemas["PersonSummaryOut"];
export type PresenceInterval = Schemas["PresenceIntervalOut"];
export type PresenceState = Schemas["PresenceState"];
export type PhoneEpisode = Schemas["PhoneEpisodeOut"];
export type PhoneInteraction = Schemas["PhoneInteraction"];
export type FeedbackIn = Schemas["FeedbackIn"];
export type FeedbackOut = Schemas["FeedbackOut"];
export type FeedbackSummary = Schemas["FeedbackSummaryOut"];

export interface Paginated<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

/**
 * Timeline as the UI consumes it: the API sends ISO datetimes, the API layer
 * converts them to seconds since session start (see endpoints.timeline).
 */
export interface TimelineSegment {
  start: number;
  end: number;
  label: ActivityLabel;
  confidence: number;
  /** ISO times and start frame as the API sent them (review feedback keys, see utils/reviewFeed). */
  startAt?: string;
  endAt?: string;
  frame?: number | null;
}
export interface TimelineAnomaly {
  id: string;
  timestamp: number;
  severity: number;
  level: Exclude<SeverityLevel, "none">;
  flags: string[];
  at?: string;
  frame?: number | null;
}
export interface Timeline {
  session_id: string;
  started_at: string;
  ended_at: string | null;
  segments: TimelineSegment[];
  anomalies: TimelineAnomaly[];
}
export interface ApiErrorBody {
  detail: string | unknown;
  code?: string;
}

// ---- WebSocket messages (02-CONTRACTS, validated with zod) ----
const base = { session_id: z.string(), timestamp: z.string() };
export const wsMessageSchema = z.discriminatedUnion("type", [
  z.object({
    ...base,
    type: z.literal("activity"),
    label: z.enum(ACTIVITY_LABELS),
    confidence: z.number(),
    changed: z.boolean(),
    probabilities: z.record(z.string(), z.number()),
    model: z.string(),
    frame_number: z.number(),
  }),
  z.object({
    ...base,
    type: z.literal("anomaly"),
    event_id: z.string(),
    severity: z.number(),
    level: z.enum(["low", "medium", "high"]),
    flags: z.array(z.string()),
    new_flags: z.array(z.string()),
    rule_score: z.number(),
    deviation_score: z.number(),
    activity_label: z.enum(ACTIVITY_LABELS).nullable(),
    frame_number: z.number(),
    snapshot_url: z.string().nullable().optional(),
  }),
  z.object({
    ...base,
    type: z.literal("overlay"),
    sequence: z.number(),
    width: z.number(),
    height: z.number(),
    persons: z.array(
      z.object({
        track_id: z.number().nullable().optional(),
        person_id: z.number().optional(),
        seat: z.number().nullable().optional(),
        state: z.enum(["present", "away", "absent"]).optional(),
        phone: z
          .union([z.enum(["none", "calling", "texting", "browsing", "holding"]), z.null()])
          .optional(),
        posture: z.enum(["upright", "slouching", "turning", "standing", "unknown"]).nullable().optional(),
        keypoints: z.array(z.tuple([z.number(), z.number(), z.number()])),
        bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]).nullable().optional(),
      }),
    ),
    face: z
      .object({
        bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]).nullable().optional(),
        yaw: z.number().nullable().optional(),
        pitch: z.number().nullable().optional(),
        roll: z.number().nullable().optional(),
        gaze_region: z.number().nullable().optional(),
        off_screen: z.boolean().optional(),
        eyes_closed: z.boolean().optional(),
      })
      .nullable(),
    objects: z.array(
      z.object({
        label: z.string(),
        confidence: z.number(),
        bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]),
        track_id: z.number().nullable().optional(),
      }),
    ),
    // W4 P4: what the microphone hears (sessions with sound monitoring).
    audio: z
      .object({ level_db: z.number().nullable(), label: z.string(), speech: z.boolean() })
      .nullable()
      .optional(),
    // W4 P3: hand landmarks (21 × x, y). Optional: older servers do not send them.
    hands: z
      .array(
        z.object({
          landmarks: z.array(z.tuple([z.number(), z.number()])),
          side: z.string(),
          gesture: z.string(),
          primary: z.boolean().optional(),
        }),
      )
      .optional(),
    severity: z.number(),
    level: z.enum(["none", "low", "medium", "high"]),
  }),
  z.object({
    ...base,
    type: z.literal("status"),
    state: z.enum(["starting", "framing", "calibrating", "running", "reconnecting", "stopped", "error"]),
    fps: z.number(),
    latency_ms_p50: z.number(),
    latency_ms_p95: z.number(),
    baseline_progress: z.number(),
    frames_processed: z.number(),
    frames_dropped: z.number(),
    message: z.string().nullable(),
    framing: z
      .object({
        phase: z.enum(["checking", "ok", "readjust", "moved"]),
        checks: z.array(
          z.object({
            id: z.enum(["face", "position", "distance", "shoulders", "hands"]),
            ok: z.boolean(),
            required: z.boolean(),
          }),
        ),
        hold_progress: z.number(),
        zone: z.tuple([z.number(), z.number(), z.number(), z.number()]),
        face_height: z.tuple([z.number(), z.number()]),
      })
      .nullable()
      .optional(),
  }),
  z.object({
    ...base,
    type: z.literal("session"),
    event: z.enum(["started", "ended"]),
    status: z.enum(["active", "completed", "error"]),
    total_frames: z.number(),
    message: z.string().nullable(),
  }),
  z.object({
    ...base,
    type: z.literal("person"),
    person_id: z.number(),
    event: z.enum(["appeared", "state_changed", "left", "returned", "seat_changed", "subject_mismatch"]),
    state: z.enum(["present", "away", "absent"]),
    seat: z.number().nullable(),
    previous_seat: z.number().nullable().optional(),
    absent_s: z.number().nullable().optional(),
    is_primary: z.boolean(),
    frame_number: z.number(),
  }),
  z.object({
    ...base,
    type: z.literal("phone_episode"),
    episode_id: z.string(),
    person_id: z.number(),
    event: z.enum(["started", "ended"]),
    started_at: z.string(),
    ended_at: z.string().nullable(),
    duration_s: z.number(),
    interaction: z.enum(["calling", "texting", "browsing", "holding"]),
    interaction_seconds: z.record(z.string(), z.number()),
    frame_number: z.number(),
  }),
  z.object({ ...base, type: z.literal("pong") }),
]);
export type WsMessage = z.infer<typeof wsMessageSchema>;
export type ActivityMessage = Extract<WsMessage, { type: "activity" }>;
export type AnomalyMessage = Extract<WsMessage, { type: "anomaly" }>;
export type OverlayMessage = Extract<WsMessage, { type: "overlay" }>;
export type StatusMessage = Extract<WsMessage, { type: "status" }>;
export type FramingInfo = NonNullable<StatusMessage["framing"]>;
export type PersonMessage = Extract<WsMessage, { type: "person" }>;
export type PhoneEpisodeMessage = Extract<WsMessage, { type: "phone_episode" }>;

export const loginSchema = z.object({
  username: z.string().min(1, "Username is required"),
  password: z.string().min(1, "Password is required"),
});
export const registerSchema = z.object({
  username: z.string().min(3, "At least 3 characters"),
  email: z.string().email("Valid email required"),
  password: z.string().min(10, "Password must be at least 10 characters"),
});

const ruleOpSchema = z.enum(["==", "!=", ">", ">=", "<", "<="]);

/** Mirrors OpenAPI `Rule` / `RuleProfile` for import JSON validation (02-CONTRACTS). */
export const ruleSchema = z.object({
  id: z.string().min(1),
  description: z.string(),
  signal: z.string().min(1),
  op: ruleOpSchema,
  value: z.union([z.boolean(), z.number(), z.string()]),
  min_duration_s: z.number(),
  severity: z.number(),
  cooldown_s: z.number(),
  enabled: z.boolean(),
});

export const ruleProfileSchema = z.object({
  name: z.string().min(1, "Profile name is required"),
  description: z.string(),
  rules: z.array(ruleSchema).min(1, "At least one rule is required"),
  thresholds: z.object({
    low: z.number(),
    medium: z.number(),
    high: z.number(),
  }),
  baseline_enabled: z.boolean(),
  baseline_window_s: z.number(),
  ema_alpha: z.number(),
  alerts_enabled: z.boolean(),
  severity_enabled: z.boolean(),
  event_cooldown_s: z.number(),
});

export function zodFieldMessages(error: z.ZodError): string[] {
  return error.issues.map((issue) => {
    const path = issue.path.length ? issue.path.join(".") : "profile";
    return `${path}: ${issue.message}`;
  });
}

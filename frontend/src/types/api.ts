import { z } from "zod";

export type Role = "admin" | "monitor" | "viewer";
export type SourceType = "webcam" | "rtsp" | "file" | "browser";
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

export interface User {
  id: string;
  username: string;
  email: string;
  role: Role;
  is_active: boolean;
  created_at: string;
}
export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  expires_in: number;
}
export interface Paginated<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}
export interface SessionSummary {
  session_id: string;
  total_duration_s: number;
  activity_breakdown: Record<string, number>;
  activity_seconds: Record<string, number>;
  anomaly_count: number;
  anomaly_count_by_level: { low: number; medium: number; high: number };
  max_severity: number;
  avg_severity: number;
  focus_score: number;
  top_flags: { flag: string; count: number }[];
  generated_at: string;
}
export interface Session {
  id: string;
  user_id: string;
  source_type: SourceType;
  source_id: string;
  rules_profile: string;
  target_fps: number;
  status: SessionStatus;
  started_at: string;
  ended_at: string | null;
  total_frames: number;
  notes: string | null;
  error_message: string | null;
  metadata: Record<string, string>;
  websocket_url: string;
  ingest_url?: string;
  summary: SessionSummary | null;
}
export interface SessionListItem extends Session {
  duration_s: number;
  focus_score: number;
  anomaly_count: number;
  max_severity: number;
}
export interface TimelineSegment {
  start: number;
  end: number;
  label: ActivityLabel;
  confidence: number;
}
export interface TimelineAnomaly {
  id: string;
  timestamp: number;
  severity: number;
  level: Exclude<SeverityLevel, "none">;
  flags: string[];
}
export interface Timeline {
  session_id: string;
  started_at: string;
  ended_at: string | null;
  segments: TimelineSegment[];
  anomalies: TimelineAnomaly[];
}
export interface AnomalyEventOut {
  id: string;
  session_id: string;
  timestamp: string;
  severity: number;
  level: Exclude<SeverityLevel, "none">;
  flags: string[];
  rule_score: number;
  deviation_score: number;
  activity_label: ActivityLabel | null;
  frame_number: number;
  snapshot_url: string | null;
  metadata: Record<string, unknown>;
}
export interface UploadResult {
  upload_id: string;
  filename: string;
  size_bytes: number;
  duration_s: number;
  fps: number;
  width: number;
  height: number;
}
export interface AnalyticsSummary {
  sessions: number;
  total_duration_s: number;
  avg_focus_score: number;
  anomaly_count: number;
  high_severity_count: number;
  most_common_activity: string | null;
}
export interface CompareItem {
  id: string;
  name: string;
  focus_score: number;
  activity_breakdown: Record<string, number>;
  anomaly_count: number;
  max_severity: number;
  total_duration_s: number;
}
export interface Rule {
  id: string;
  description: string;
  signal: string;
  op: string;
  value: boolean | number | string;
  min_duration_s: number;
  severity: number;
  cooldown_s: number;
  enabled: boolean;
}
export interface RuleProfile {
  name: string;
  description: string;
  rules: Rule[];
  thresholds: { low: number; medium: number; high: number };
  baseline_enabled: boolean;
  baseline_window_s: number;
  ema_alpha: number;
  alerts_enabled: boolean;
  severity_enabled: boolean;
  event_cooldown_s: number;
}
export interface ProfileInfo {
  name: string;
  description: string;
  is_builtin: boolean;
  rule_count: number;
}
export interface Retention {
  retention_days: number;
  save_flagged_frames: boolean;
  blur_faces: boolean;
}
export interface Webhook {
  id: string;
  url: string;
  event_types: string[];
  min_level: Exclude<SeverityLevel, "none"> | null;
  is_active: boolean;
  created_at: string;
  secret?: string;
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
    probabilities: z.record(z.number()),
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
    severity: z.number(),
    level: z.enum(["none", "low", "medium", "high"]),
  }),
  z.object({
    ...base,
    type: z.literal("status"),
    state: z.enum(["starting", "calibrating", "running", "reconnecting", "stopped", "error"]),
    fps: z.number(),
    latency_ms_p50: z.number(),
    latency_ms_p95: z.number(),
    baseline_progress: z.number(),
    frames_processed: z.number(),
    frames_dropped: z.number(),
    message: z.string().nullable(),
  }),
  z.object({
    ...base,
    type: z.literal("session"),
    event: z.enum(["started", "ended"]),
    status: z.enum(["active", "completed", "error"]),
    total_frames: z.number(),
    message: z.string().nullable(),
  }),
  z.object({ ...base, type: z.literal("pong") }),
]);
export type WsMessage = z.infer<typeof wsMessageSchema>;
export type ActivityMessage = Extract<WsMessage, { type: "activity" }>;
export type AnomalyMessage = Extract<WsMessage, { type: "anomaly" }>;
export type OverlayMessage = Extract<WsMessage, { type: "overlay" }>;
export type StatusMessage = Extract<WsMessage, { type: "status" }>;

export const loginSchema = z.object({
  username: z.string().min(1, "Username is required"),
  password: z.string().min(1, "Password is required"),
});
export const registerSchema = z.object({
  username: z.string().min(3, "At least 3 characters"),
  email: z.string().email("Valid email required"),
  password: z.string().min(10, "Password must be at least 10 characters"),
});

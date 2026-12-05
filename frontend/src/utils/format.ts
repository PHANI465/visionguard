import { format } from "date-fns";
import type { ActivityLabel, SeverityLevel } from "../types/api";

export function fmtDuration(totalSeconds: number): string {
  const s = Math.max(0, Math.round(totalSeconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${sec}s` : `${sec}s`;
}
export function fmtDate(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "—" : format(d, "MMM d, yyyy HH:mm");
}
export function fmtTime(iso: string | number): string {
  const d = typeof iso === "number" ? new Date(iso * 1000) : new Date(iso);
  return Number.isNaN(d.getTime()) ? "—" : format(d, "HH:mm:ss");
}
export function labelText(label: string): string {
  return label.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}
export const LABEL_COLORS: Record<ActivityLabel, string> = {
  focused_work: "#16a34a",
  reading: "#22c55e",
  writing: "#4ade80",
  talking: "#eab308",
  phone_use: "#dc2626",
  looking_away: "#f97316",
  reaching: "#a855f7",
  idle: "#94a3b8",
  absent: "#64748b",
  multiple_people: "#0ea5e9",
};
export function activityTone(label: ActivityLabel | null): "good" | "warn" | "bad" | "neutral" {
  if (!label) return "neutral";
  if (label === "focused_work" || label === "reading" || label === "writing") return "good";
  if (label === "phone_use" || label === "multiple_people") return "bad";
  if (label === "idle" || label === "looking_away" || label === "absent") return "warn";
  return "neutral";
}
export function levelFromSeverity(severity: number): SeverityLevel {
  if (severity >= 0.8) return "high";
  if (severity >= 0.6) return "medium";
  if (severity >= 0.3) return "low";
  return "none";
}
export function csvEscape(value: unknown): string {
  const s = String(value ?? "");
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
export function toCsv(rows: Record<string, unknown>[]): string {
  if (rows.length === 0) return "";
  const headers = Object.keys(rows[0]!);
  return [headers.join(","), ...rows.map((r) => headers.map((h) => csvEscape(r[h])).join(","))].join("\n");
}
export function downloadText(filename: string, text: string, type = "text/csv"): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  if (import.meta.env.VITEST) {
    URL.revokeObjectURL(url);
    return;
  }
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

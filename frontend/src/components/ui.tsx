import type { ReactNode } from "react";
import { SEVERITY_COLORS, type SeverityLevel } from "../types/api";
import { labelText } from "../utils/format";

/**
 * Chart visuals duplicated by an adjacent data table. aria-hidden alone is
 * not enough (Recharts SVGs are focusable), so the wrapper is also made
 * inert — React 18 types lack `inert`, hence the ref.
 */
export function HiddenVisual({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={className}
      ref={(el) => {
        if (el) el.setAttribute("inert", "");
        else return;
      }}
    >
      {children}
    </div>
  );
}
export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div role="status" aria-label={label} className="space-y-3 p-4">
      <div className="skeleton h-6 w-1/3" />
      <div className="skeleton h-24 w-full" />
      <div className="skeleton h-24 w-full" />
    </div>
  );
}
export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed p-8 text-center" role="status">
      <p className="font-medium">{title}</p>
      {children}
    </div>
  );
}
export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="rounded-lg border border-red-300 bg-red-50 p-4 text-red-900 dark:bg-red-950 dark:text-red-100">
      <p>{message}</p>
      {onRetry && (
        <button type="button" className="btn mt-2" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}
export function Badge({ level, children }: { level: SeverityLevel; children: ReactNode }) {
  // Contract severity backgrounds: black text meets 4.5:1 on green/yellow/orange,
  // but on the high-severity red only white does (axe color-contrast, WCAG 2.2 AA).
  const textColor = level === "high" ? "#ffffff" : "#000000";
  return (
    <span
      className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold"
      style={{ backgroundColor: SEVERITY_COLORS[level], color: textColor }}
    >
      <span aria-hidden="true">●</span>
      {children}
    </span>
  );
}
export function ActivityBadge({ label }: { label: string | null }) {
  if (!label) return <Badge level="none">No activity</Badge>;
  const tone = label === "focused_work" || label === "reading" || label === "writing" ? "none" : label === "phone_use" ? "high" : "low";
  return <Badge level={tone}>{labelText(label)}</Badge>;
}
export function SeverityGauge({ value }: { value: number }) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100);
  const level: SeverityLevel = pct >= 80 ? "high" : pct >= 60 ? "medium" : pct >= 30 ? "low" : "none";
  return (
    <div>
      <div className="flex justify-between text-sm">
        <span>Severity</span>
        <span className="tnum font-semibold">{pct} / 100</span>
      </div>
      <div
        role="meter"
        aria-label="Anomaly severity"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        className="h-3 overflow-hidden rounded bg-slate-200 dark:bg-slate-700"
      >
        <div className="h-full transition-all" style={{ width: `${pct}%`, backgroundColor: SEVERITY_COLORS[level] }} />
      </div>
    </div>
  );
}
export function Stat({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="card p-4">
      <p className="text-sm text-slate-600 dark:text-slate-300">{label}</p>
      <p className="tnum text-2xl font-semibold">{value}</p>
    </div>
  );
}

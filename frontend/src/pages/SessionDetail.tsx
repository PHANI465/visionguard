import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useMemo, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { errorMessage } from "../api/client";
import { recordingUrl, sessionsApi, useEvents, usePeople, usePhoneEpisodes, useReport, useSession, useTimeline } from "../api/endpoints";
import { FeedbackPanel } from "../components/FeedbackPanel";
import { PeopleSection } from "../components/PeopleSection";
import { SnapshotImage } from "../components/SnapshotImage";
import { Badge, Empty, ErrorState, HiddenVisual, Loading, Stat } from "../components/ui";
import { useAuthStore } from "../store/auth";
import { useUiStore } from "../store/ui";
import type { TimelineSegment } from "../types/api";
import { downloadText, fmtDuration, fmtTime, LABEL_COLORS, labelText, toCsv } from "../utils/format";
import { playable, videoTime, wallTimeMs } from "../utils/recording";
import { itemAt, reviewFeed } from "../utils/reviewFeed";
import { clampBrush, layoutSegments } from "../utils/timeline";

export function ActivityTimeline({
  segments,
  anomalies,
  durationS,
  onPinClick,
  selectedTime,
}: {
  segments: TimelineSegment[];
  anomalies: { id: string; timestamp: number; level: string; severity: number }[];
  durationS: number;
  onPinClick?: (id: string, timestamp: number) => void;
  selectedTime?: number | null;
}) {
  const [view, setView] = useState<{ start: number; end: number } | null>(null);
  const [hover, setHover] = useState<TimelineSegment | null>(null);
  const [brush, setBrush] = useState<{ a: number; b: number } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const start = view?.start ?? 0;
  const end = view?.end ?? durationS;
  const laid = layoutSegments(segments, start, end);
  const timeAt = (clientX: number) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return start;
    return start + ((clientX - rect.left) / rect.width) * (end - start);
  };
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold">Activity timeline</h2>
        {view && (
          <button type="button" className="btn-secondary" onClick={() => setView(null)}>Reset zoom</button>
        )}
        <p className="text-sm text-slate-600 dark:text-slate-300">Drag on the bar to brush-zoom. Hover shows the activity.</p>
      </div>
      <svg
        ref={svgRef}
        viewBox="0 0 1000 64"
        className="mt-2 w-full cursor-crosshair rounded border"
        role="group"
        aria-label="Activity timeline. Use the events table below for an accessible list of anomalies."
        onMouseDown={(e) => setBrush({ a: timeAt(e.clientX), b: timeAt(e.clientX) })}
        onMouseMove={(e) => {
          const t = timeAt(e.clientX);
          setHover(segments.find((s) => t >= s.start && t < s.end) ?? null);
          if (brush) setBrush({ ...brush, b: t });
        }}
        onMouseUp={() => {
          if (brush && Math.abs(brush.b - brush.a) > 1) setView(clampBrush(brush.a, brush.b, 0, durationS));
          setBrush(null);
        }}
        onMouseLeave={() => { setHover(null); setBrush(null); }}
      >
        {laid.map((seg, i) => (
          <rect
            key={`${seg.start}-${i}`}
            x={(seg.xPct / 100) * 1000}
            y={8}
            width={Math.max(1, (seg.wPct / 100) * 1000)}
            height={36}
            fill={LABEL_COLORS[seg.label]}
          >
            <title>{`${labelText(seg.label)} at ${fmtTime(seg.start)}`}</title>
          </rect>
        ))}
        {anomalies.filter((a) => a.timestamp >= start && a.timestamp <= end).map((a) => {
          const x = ((a.timestamp - start) / Math.max(1, end - start)) * 1000;
          return (
            <g key={a.id} transform={`translate(${x},4)`}>
              <title>{`Anomaly ${a.level} at ${fmtTime(a.timestamp)}`}</title>
              <path d="M0,0 L5,10 L0,20 L-5,10 Z" fill="#dc2626" tabIndex={0} role="button" aria-label={`Select anomaly at ${fmtTime(a.timestamp)}`}
                onClick={() => onPinClick?.(a.id, a.timestamp)}
                onKeyDown={(e) => { if (e.key === "Enter") onPinClick?.(a.id, a.timestamp); }}
              />
            </g>
          );
        })}
        {selectedTime != null && selectedTime >= start && selectedTime <= end && (
          <line x1={((selectedTime - start) / Math.max(1, end - start)) * 1000} y1={0} x2={((selectedTime - start) / Math.max(1, end - start)) * 1000} y2={64} stroke="#111827" strokeWidth={2} />
        )}
      </svg>
      <p className="tnum mt-1 text-sm" aria-live="polite">
        {hover ? `${labelText(hover.label)} · ${fmtTime(hover.start)}–${fmtTime(hover.end)} · ${Math.round(hover.confidence * 100)}%` : "Hover the timeline for details"}
      </p>
      <ul className="mt-2 flex flex-wrap gap-3 text-sm" aria-label="Activity legend">
        {Object.entries(LABEL_COLORS).map(([label, color]) => (
          <li key={label} className="flex items-center gap-1">
            <span aria-hidden="true" className="inline-block h-3 w-3 rounded-sm" style={{ backgroundColor: color }} /> {labelText(label)}
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function SessionDetail() {
  const { id = "" } = useParams();
  const session = useSession(id);
  const isActive = session.data?.status === "active";
  const report = useReport(id, isActive);
  const timeline = useTimeline(id);
  const peopleQuery = usePeople(id);
  const phoneEpisodes = usePhoneEpisodes(id);
  const [level, setLevel] = useState("");
  const [sort, setSort] = useState("timestamp");
  const [selectedEvent, setSelectedEvent] = useState<string | null>(null);
  const [notes, setNotes] = useState<string | null>(null);
  const [playheadMs, setPlayheadMs] = useState<number | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canEdit = useAuthStore((s) => s.hasRole("monitor"));
  const canDelete = useAuthStore((s) => s.hasRole("admin"));
  const toast = useUiStore((s) => s.toast);
  const qc = useQueryClient();
  const eventsParams: Record<string, unknown> = { page: 1, page_size: 50, sort };
  if (level) eventsParams.level = level;
  const events = useEvents(id, eventsParams);

  const saveNotes = useMutation({
    mutationFn: () => sessionsApi.patch(id, { notes: notes ?? "" }),
    onSuccess: () => { toast("Notes saved"); void qc.invalidateQueries({ queryKey: ["session", id] }); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const remove = useMutation({
    mutationFn: () => sessionsApi.remove(id),
    onSuccess: () => toast("Session deleted"),
    onError: (e) => toast(errorMessage(e), "error"),
  });

  // Finished sessions are labelled at your own pace from what was stored (W4 P2b).
  const reviewItems = useMemo(
    () => (timeline.data && !isActive ? reviewFeed(timeline.data, phoneEpisodes.data?.items) : null),
    [timeline.data, phoneEpisodes.data, isActive],
  );

  const durationS = useMemo(() => {
    if (!session.data) return 0;
    const tl = timeline.data;
    if (tl?.segments.length) return tl.segments[tl.segments.length - 1]!.end;
    const end = session.data.ended_at ? new Date(session.data.ended_at).getTime() : Date.now();
    return Math.max(0, (end - new Date(session.data.started_at).getTime()) / 1000);
  }, [session.data, timeline.data]);

  if (session.isLoading) return <Loading label="Loading session" />;
  if (session.isError || !session.data) return <ErrorState message={errorMessage(session.error, "Session not found")} onRetry={() => void session.refetch()} />;
  const s = session.data;
  const summary = report.data;
  const donut = Object.entries(summary?.activity_breakdown ?? {}).map(([name, value]) => ({ name: labelText(name), value, key: name }));

  const recording = s.recording ?? null;
  const token = useAuthStore.getState().accessToken;
  const sessionStartMs = Date.parse(s.started_at);
  // A recording starts at its first frame and may have cuts; an uploaded file starts with the session.
  const seekToMs = (atMs: number) => {
    if (!videoRef.current) return;
    videoRef.current.currentTime = recording ? videoTime(recording, atMs) : Math.max(0, (atMs - sessionStartMs) / 1000);
  };
  const onVideoTime = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const t = e.currentTarget.currentTime;
    setPlayheadMs(recording ? wallTimeMs(recording, t) : sessionStartMs + t * 1000);
  };
  // t is seconds since the session started.
  const seekTo = (eventId: string, t: number) => {
    setSelectedEvent(eventId);
    seekToMs(sessionStartMs + t * 1000);
  };
  const hasVideo = (recording !== null && playable(recording)) || (!recording && s.source_type === "file");
  const currentKey = reviewItems && playheadMs !== null ? (itemAt(reviewItems, playheadMs)?.key ?? null) : null;
  const exportCsv = () => {
    const rows = (events.data?.items ?? []).map((e) => ({
      id: e.id, timestamp: e.timestamp, level: e.level, severity: e.severity,
      flags: e.flags.join(";"), activity: e.activity_label ?? "", frame: e.frame_number,
    }));
    downloadText(`session-${id}-events.csv`, toCsv(rows));
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-bold">Session Detail</h1>
        <span className="text-sm">{s.rules_profile} · {s.source_type} · {s.status}{isActive ? " · live updates via Monitor" : ""}</span>
        <div className="no-print ml-auto flex gap-2">
          <button type="button" className="btn-secondary" onClick={() => window.print()}>Print report</button>
          <button type="button" className="btn-secondary" onClick={exportCsv} disabled={!events.data?.items.length}>Export events CSV</button>
          {canDelete && <button type="button" className="btn-danger" onClick={() => remove.mutate()} disabled={remove.isPending}>Delete</button>}
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {/* Session carries these stats directly (lead decision 2026-12-03); the report is the fallback. */}
        <Stat label="Duration" value={fmtDuration(s.duration_s || (summary?.total_duration_s ?? durationS))} />
        <Stat label="Focus" value={s.focus_score === null && !summary ? "—" : `${Math.round(s.focus_score ?? summary?.focus_score ?? 0)}%`} />
        <Stat label="Anomalies" value={s.anomaly_count || (summary?.anomaly_count ?? events.data?.total ?? 0)} />
        <Stat label="Max severity" value={`${Math.round((s.max_severity || (summary?.max_severity ?? 0)) * 100)} / 100`} />
      </div>

      <div className={reviewItems ? "grid gap-4 lg:grid-cols-3" : ""}>
      <div className="lg:col-span-2 space-y-2">
      {recording && (
        <div>
          <h2 className="font-semibold">Recording</h2>
          {playable(recording) ? (
            <video ref={videoRef} controls preload="metadata" className="mt-2 w-full rounded border" src={recordingUrl(s.id, token)} onTimeUpdate={onVideoTime}>
              <track kind="captions" label="No captions available" />
            </video>
          ) : (
            <p className="mt-2 text-sm">
              This recording uses a codec browsers can't play.{" "}
              <a className="underline" href={recordingUrl(s.id, token)} download>Download the MP4</a>
            </p>
          )}
          <p className="tnum mt-1 text-sm text-slate-600 dark:text-slate-300">
            {fmtDuration(recording.duration_s)} at {recording.fps} fps · {recording.width}×{recording.height}
            {recording.gaps.length > 0 ? ` · ${recording.gaps.length} long pause${recording.gaps.length > 1 ? "s" : ""} cut` : ""}
            {" "}· event pins and snapshots seek the video
          </p>
        </div>
      )}
      {!recording && s.record && (
        <p className="text-sm" role="status">
          {isActive ? "Recording… the video is available when the session ends." : "Recording was requested, but no frames were saved."}
        </p>
      )}
      {!recording && s.source_type === "file" && (
        <div>
          <h2 className="font-semibold">Recording</h2>
          <video ref={videoRef} controls className="mt-2 w-full rounded border" src={`/api/v1/uploads/${s.source_id}/video?token=${encodeURIComponent(token ?? "")}`} onTimeUpdate={onVideoTime}>
            <track kind="captions" label="No captions available" />
          </video>
        </div>
      )}
      </div>
      {reviewItems && (
        <FeedbackPanel
          sessionId={s.id}
          canMark={canEdit}
          items={reviewItems}
          currentKey={currentKey}
          onSeek={hasVideo ? (item) => seekToMs(Date.parse(item.start)) : undefined}
        />
      )}
      </div>

      {timeline.isLoading && <Loading label="Loading timeline" />}
      {timeline.isError && <ErrorState message={errorMessage(timeline.error)} onRetry={() => void timeline.refetch()} />}
      <section className="card p-4" aria-label="People">
        <h2 className="font-semibold">People</h2>
        <PeopleSection
          people={peopleQuery.data}
          phoneEpisodes={phoneEpisodes.data?.items}
          startedAt={s.started_at}
          durationS={Math.max(1, durationS)}
          loading={peopleQuery.isLoading || phoneEpisodes.isLoading}
        />
      </section>

      {timeline.data && (
        <section className="card p-4">
          <ActivityTimeline
            segments={timeline.data.segments}
            anomalies={timeline.data.anomalies}
            durationS={Math.max(1, durationS)}
            onPinClick={seekTo}
            selectedTime={timeline.data.anomalies.find((a) => a.id === selectedEvent)?.timestamp ?? null}
          />
        </section>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="card p-4" aria-label="Activity breakdown">
          <h2 className="font-semibold">Activity breakdown</h2>
          {donut.length === 0 ? <Empty title="No activity data yet" /> : (
            <>
              <HiddenVisual>
                <ResponsiveContainer width="100%" height={260}>
                  <PieChart>
                    <Pie data={donut} dataKey="value" nameKey="name" outerRadius={90} label>
                      {donut.map((d) => <Cell key={d.key} fill={LABEL_COLORS[d.key as keyof typeof LABEL_COLORS] ?? "#64748b"} />)}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </HiddenVisual>
              <table className="w-full text-left text-sm">
                <caption className="sr-only">Activity breakdown as a table</caption>
                <thead><tr><th scope="col">Activity</th><th scope="col">Share</th></tr></thead>
                <tbody>
                  {donut.map((d) => <tr key={d.key}><td>{d.name}</td><td className="tnum">{Math.round(d.value * 100)}%</td></tr>)}
                </tbody>
              </table>
            </>
          )}
        </section>

        <section className="card p-4">
          <h2 className="font-semibold">Notes</h2>
          <label className="label mt-2" htmlFor="notes">Session notes</label>
          <textarea id="notes" className="input" rows={5} disabled={!canEdit}
            value={notes ?? s.notes ?? ""} onChange={(e) => setNotes(e.target.value)} />
          {canEdit && (
            <button type="button" className="btn mt-2" disabled={saveNotes.isPending} onClick={() => saveNotes.mutate()}>
              Save notes
            </button>
          )}
        </section>
      </div>

      <section aria-label="Events">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="text-lg font-semibold">Events</h2>
          <label className="text-sm" htmlFor="ev-level">Level</label>
          <select id="ev-level" className="input w-auto" value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="">All levels</option>
            <option value="low">Low</option>
            <option value="medium">Medium</option>
            <option value="high">High</option>
          </select>
          <label className="text-sm" htmlFor="ev-sort">Sort</label>
          <select id="ev-sort" className="input w-auto" value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="timestamp">Time</option>
            <option value="-severity">Severity</option>
          </select>
        </div>
        {events.isLoading && <Loading label="Loading events" />}
        {events.isError && <ErrorState message={errorMessage(events.error)} onRetry={() => void events.refetch()} />}
        {events.data?.items.length === 0 && <Empty title="No events for this session" />}
        {events.data && events.data.items.length > 0 && (
          <div className="mt-2 overflow-x-auto">
            <table className="w-full min-w-[720px] border-collapse text-left text-sm">
              <caption className="sr-only">Anomaly events for this session</caption>
              <thead>
                <tr className="border-b">
                  <th scope="col" className="p-2">Snapshot</th>
                  <th scope="col" className="p-2">Time</th>
                  <th scope="col" className="p-2">Level</th>
                  <th scope="col" className="p-2">Severity</th>
                  <th scope="col" className="p-2">Flags</th>
                  <th scope="col" className="p-2">Activity</th>
                </tr>
              </thead>
              <tbody>
                {events.data.items.map((e) => (
                  <tr key={e.id} className={`border-b ${selectedEvent === e.id ? "bg-amber-100 dark:bg-amber-900" : ""}`}>
                    <td className="p-2">
                      {e.snapshot_url ? (
                        <button type="button" onClick={() => seekTo(e.id, Math.max(0, (new Date(e.timestamp).getTime() - new Date(s.started_at).getTime()) / 1000))}>
                          <SnapshotImage url={e.snapshot_url} alt={`Snapshot for ${e.flags.join(", ")} event`} className="h-10 w-16 rounded border object-cover" />
                        </button>
                      ) : "—"}
                    </td>
                    <td className="tnum p-2">{fmtTime(e.timestamp)}</td>
                    <td className="p-2"><Badge level={e.level}>{e.level}</Badge></td>
                    <td className="tnum p-2">{Math.round(e.severity * 100)}</td>
                    <td className="p-2">{e.flags.join(", ")}</td>
                    <td className="p-2">{e.activity_label ? labelText(e.activity_label) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

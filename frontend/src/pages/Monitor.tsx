import * as Dialog from "@radix-ui/react-dialog";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Volume2, VolumeX } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { errorMessage } from "../api/client";
import { GRID_PREVIEW_FPS, previewUrl, sessionsApi, uploadsApi, useActiveSessions, useProfiles, useStopSession } from "../api/endpoints";
import { OverlayCanvas, type OverlayLayers, DEFAULT_LAYERS } from "../components/OverlayCanvas";
import { isDemoMode } from "../demo/mode";

const NO_LAYERS: OverlayLayers = { skeleton: false, face: false, objects: false, labels: false };
import { CameraGuidance, FramingBanner } from "../components/CameraGuidance";
import { SoundChip } from "../components/SoundChip";
import { SnapshotImage } from "../components/SnapshotImage";
import { ActivityBadge, Badge, Empty, ErrorState, Loading, SeverityGauge } from "../components/ui";
import { useBrowserCamera } from "../hooks/useBrowserCamera";
import { useHighAlerts } from "../hooks/useHighAlerts";
import { useLiveSession } from "../hooks/useLiveSession";
import { useAuthStore } from "../store/auth";
import { liveStoreFor, subjectMismatchActive } from "../store/live";
import { FeedbackPanel } from "../components/FeedbackPanel";
import { KeyboardHelp } from "../components/KeyboardHelp";
import { overlayPeople, PeopleStrip, SubjectMismatchBanner } from "../components/PeopleStrip";
import { Roster, sessionTitle } from "../components/Roster";
import { nextTileIndex } from "./monitorKeyboard";
import { advanceOrder, applyOrder, emptyOrderState, rankedSessions } from "../utils/ranking";
import { useCameraDefaults, useCameraOwner, useProctorPrefs, useUiStore } from "../store/ui";
import type { AnomalyMessage, SessionListItem } from "../types/api";
import { fmtTime, labelText, levelFromSeverity } from "../utils/format";

export function cameraEnabledFor(sessionId: string, ownedSessionId: string | null): boolean {
  return ownedSessionId !== null && sessionId === ownedSessionId;
}

export function gridTiles(
  sessions: readonly SessionListItem[],
  opts: { page: number; grid: number; focusedId: string | null; ownedId: string | null },
): SessionListItem[] {
  if (opts.focusedId) {
    const focus = sessions.find((s) => s.id === opts.focusedId);
    if (!focus) return [];
    const owned =
      opts.ownedId && opts.ownedId !== focus.id ? sessions.find((s) => s.id === opts.ownedId) : undefined;
    return owned ? [focus, owned] : [focus];
  }
  const slice = sessions.slice(opts.page * opts.grid, opts.page * opts.grid + opts.grid);
  const owned = opts.ownedId ? sessions.find((s) => s.id === opts.ownedId) : undefined;
  if (owned && !slice.some((s) => s.id === owned.id)) {
    return slice.length < opts.grid ? [...slice, owned] : [...slice.slice(0, opts.grid - 1), owned];
  }
  return slice;
}

function EventDrawer({ event, onClose }: { event: AnomalyMessage | null; onClose: () => void }) {
  return (
    <Dialog.Root open={Boolean(event)} onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/50" />
        <Dialog.Content className="card fixed right-0 top-0 h-full w-full max-w-md overflow-auto p-5" aria-describedby={undefined}>
          <Dialog.Title className="text-lg font-semibold">Event detail</Dialog.Title>
          {event && (
            <div className="mt-3 space-y-2 text-sm">
              <p><strong>Time:</strong> <span className="tnum">{fmtTime(event.timestamp)}</span></p>
              <p><strong>Level:</strong> {event.level}</p>
              <p><strong>Severity:</strong> <span className="tnum">{Math.round(event.severity * 100)} / 100</span></p>
              <p><strong>Flags:</strong> {event.flags.join(", ") || "—"}</p>
              <p><strong>Activity:</strong> {event.activity_label ? labelText(event.activity_label) : "—"}</p>
              <p><strong>Rule / deviation:</strong> <span className="tnum">{event.rule_score} / {event.deviation_score}</span></p>
              {event.snapshot_url && (
                <SnapshotImage url={event.snapshot_url} alt="Event snapshot" className="w-full rounded border" />
              )}
            </div>
          )}
          <Dialog.Close className="btn mt-4">Close</Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export function LiveTile({
  session,
  enableCamera,
  wsEnabled,
  previewFps,
  alerted,
  flashing,
  onSelect,
  onAcknowledge,
  tabIndex,
  tileRef,
}: {
  session: SessionListItem;
  enableCamera: boolean;
  wsEnabled: boolean;
  previewFps: number;
  alerted?: boolean;
  flashing?: boolean;
  onSelect?: () => void;
  onAcknowledge?: () => void;
  tabIndex?: number;
  tileRef?: (el: HTMLElement | null) => void;
}) {
  const { connection } = useLiveSession(session.id, wsEnabled, session.websocket_url);
  const [previewFailed, setPreviewFailed] = useState(false);
  const store = liveStoreFor(session.id);
  const activity = store((s) => s.activity);
  const overlay = store((s) => s.overlay);
  const mismatch = store((s) =>
    subjectMismatchActive(s) && s.subjectMismatchPersonId != null ? s.subjectMismatchPersonId : null,
  );
  const status = store((s) => s.status);
  const anomalies = store((s) => s.anomalies);
  const [layers, setLayers] = useState<OverlayLayers>(DEFAULT_LAYERS);
  const [selectedEvent, setSelectedEvent] = useState<AnomalyMessage | null>(null);
  const [announce, setAnnounce] = useState("");
  const stop = useStopSession();
  const toast = useUiStore((s) => s.toast);
  const isBrowser = session.source_type === "browser";
  const ingestFallback = `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws/ingest/${session.id}`;
  const camera = useBrowserCamera({
    ingestUrl: session.ingest_url ?? ingestFallback,
    targetFps: session.target_fps,
    enabled: enableCamera && isBrowser,
    audio: session.audio,
  });
  const getOverlay = useCallback(() => liveStoreFor(session.id).getState().overlay, [session.id]);
  const getFraming = useCallback(() => liveStoreFor(session.id).getState().status?.framing, [session.id]);
  const severity = overlay?.severity ?? (anomalies[0]?.severity ?? 0);
  const latestHigh = anomalies.find((a) => a.level === "high");
  const token = useAuthStore((s) => s.accessToken);

  useEffect(() => {
    if (latestHigh) setAnnounce(`High severity alert: ${latestHigh.flags.join(", ")} at ${fmtTime(latestHigh.timestamp)}`);
  }, [latestHigh]);

  const toggleLayer = (key: keyof OverlayLayers) => setLayers((l) => ({ ...l, [key]: !l[key] }));

  return (
    <article
      ref={tileRef}
      tabIndex={tabIndex}
      className={`card overflow-hidden ${flashing ? "vg-flash" : ""}`}
      aria-label={`Live session ${session.id}`}
    >
      <div className="sr-only" aria-live="assertive" aria-atomic="true">{announce}</div>
      <div className="relative aspect-video bg-slate-900">
        {isBrowser ? (
          <>
            {/* Local browser camera preview; overlay is drawn from WS overlay messages. */}
            <video ref={camera.videoRef} muted playsInline className="h-full w-full object-contain" aria-label="Browser camera preview" />
            <OverlayCanvas getOverlay={getOverlay} layers={layers} getFraming={getFraming} />
          </>
        ) : previewFailed ? (
          <>
            {/* MJPEG unavailable: canvas overlay from WS messages as fallback. */}
            <div className="flex h-full items-center justify-center text-sm text-slate-300">Preview unavailable — showing live overlay</div>
            <OverlayCanvas getOverlay={getOverlay} layers={layers} getFraming={getFraming} />
          </>
        ) : (
          <>
            <img
              src={previewUrl(session.id, token, previewFps)}
              alt="Server camera preview with overlay drawn by the server"
              className="h-full w-full object-contain"
              onError={() => setPreviewFailed(true)}
            />
            {/* The server draws the overlay; the canvas adds only the camera setup box. */}
            <OverlayCanvas getOverlay={getOverlay} layers={NO_LAYERS} getFraming={getFraming} label="Camera setup guide" />
          </>
        )}
        <FramingBanner framing={status?.framing} message={status?.message ?? null} />
        {isDemoMode() && (
          <p className="absolute bottom-2 left-2 rounded bg-finder/85 px-2 py-1 text-xs font-semibold text-slate-100">
            Simulated sample feed: no camera or server behind this demo
          </p>
        )}
        <div className="absolute left-2 top-2 flex gap-2">
          <ActivityBadge label={activity?.label ?? null} />
          {session.audio && <SoundChip audio={overlay?.audio ?? null} blocked={isBrowser && camera.micState === "blocked"} />}
          <Badge level={levelFromSeverity(severity)}>{levelFromSeverity(severity)}</Badge>
        </div>
      </div>
      <div className="space-y-3 p-4">
        {alerted && (
          <div role="alert" className="flex flex-wrap items-center gap-2 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-900 dark:border-red-800 dark:bg-red-950 dark:text-red-100">
            <strong>New high-severity alert.</strong>
            {onAcknowledge && <button type="button" className="btn-secondary" onClick={onAcknowledge}>Acknowledge</button>}
          </div>
        )}
        {mismatch != null && (
          <SubjectMismatchBanner
            personId={mismatch}
            onAcknowledge={() => store.getState().acknowledgeSubjectMismatch()}
          />
        )}
        <PeopleStrip persons={overlayPeople(overlay)} />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-semibold">{String(session.metadata.exam_name ?? "Live session")}</h3>
            <p className="text-sm text-slate-600 dark:text-slate-300">
              {session.source_type} · {session.rules_profile} · <span className="tnum">{session.target_fps} fps</span> · {connection}
            </p>
          </div>
          <div className="flex gap-2">
            {onSelect && <button type="button" className="btn-secondary" onClick={onSelect}>Focus</button>}
            <Link className="btn-secondary" to={`/sessions/${session.id}`}>Details</Link>
            <button
              type="button"
              className="btn-danger"
              disabled={stop.isPending}
              onClick={() => stop.mutate(session.id, { onSuccess: () => toast("Session stopped"), onError: (e) => toast(errorMessage(e), "error") })}
            >
              Stop
            </button>
          </div>
        </div>
        {camera.state === "denied" && (
          <div role="alert" className="rounded border border-amber-300 bg-amber-50 p-3 text-amber-900 dark:bg-amber-950 dark:text-amber-100">
            {camera.error} The live overlay still updates from the session stream.
          </div>
        )}
        <SeverityGauge value={severity} />
        <CameraGuidance state={status?.state} message={status?.message ?? null} framing={status?.framing} />
        {status?.state === "calibrating" && (
          <div>
            <p className="text-sm">Calibrating baseline… <span className="tnum">{Math.round((status.baseline_progress ?? 0) * 100)}%</span></p>
            <div className="h-2 rounded bg-slate-200 dark:bg-slate-700" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round((status.baseline_progress ?? 0) * 100)} aria-label="Baseline calibration progress">
              <div className="h-full rounded bg-brand-600" style={{ width: `${(status.baseline_progress ?? 0) * 100}%` }} />
            </div>
          </div>
        )}
        <p className="text-sm">
          <span className="tnum">{(status?.fps ?? session.target_fps).toFixed(1)} fps</span> · latency p50{" "}
          <span className="tnum">{Math.round(status?.latency_ms_p50 ?? 0)} ms</span> · frames{" "}
          <span className="tnum">{status?.frames_processed ?? session.total_frames}</span>
        </p>
        <fieldset className="flex flex-wrap gap-3 text-sm">
          <legend className="font-medium">Overlay layers</legend>
          {(Object.keys(layers) as (keyof OverlayLayers)[]).map((key) => (
            <label key={key} className="flex items-center gap-1">
              <input type="checkbox" checked={layers[key]} onChange={() => toggleLayer(key)} />
              {key === "labels" ? "person labels" : key}
            </label>
          ))}
        </fieldset>
        <div>
          <h4 className="font-medium">Alert ticker</h4>
          {anomalies.length === 0 ? (
            <p className="text-sm text-slate-600 dark:text-slate-300">No alerts yet.</p>
          ) : (
            <ul className="mt-1 max-h-40 space-y-1 overflow-auto">
              {anomalies.map((a) => (
                <li key={a.event_id}>
                  <button type="button" className="btn-secondary w-full justify-start" onClick={() => setSelectedEvent(a)}>
                    <Badge level={a.level}>{a.level}</Badge> <span className="tnum">{fmtTime(a.timestamp)}</span> {a.flags.join(", ")}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
      <EventDrawer event={selectedEvent} onClose={() => setSelectedEvent(null)} />
    </article>
  );
}

function parseMetadata(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const line of text.split("\n")) {
    const idx = line.indexOf("=");
    if (idx > 0) out[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
  }
  return out;
}

export function NewSessionDialog({ onCreated }: { onCreated: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const [sourceType, setSourceType] = useState("browser");
  const [sourceId, setSourceId] = useState("browser");
  const [profile, setProfile] = useState("exam_strict");
  const [fps, setFps] = useState(5);
  const [metadata, setMetadata] = useState("exam_name=CS301 Midterm\nstudent_id=stu_12345");
  const [consent, setConsent] = useState(false);
  const [record, setRecord] = useState(false);
  const [audio, setAudio] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const profiles = useProfiles();
  const toast = useUiStore((s) => s.toast);
  const defaults = useCameraDefaults();
  const claimCamera = useCameraOwner((s) => s.claim);
  const qc = useQueryClient();

  const create = useMutation({
    mutationFn: async () => {
      let sid = sourceId;
      if (sourceType === "file") {
        const input = document.getElementById("session-file") as HTMLInputElement | null;
        const file = input?.files?.[0];
        if (!file) throw new Error("Choose a video file to upload.");
        const uploaded = await uploadsApi.upload(file, setProgress);
        sid = uploaded.upload_id;
      }
      return sessionsApi.create({
        source_type: sourceType,
        source_id: sourceType === "browser" ? "browser" : sid,
        rules_profile: profile,
        target_fps: fps,
        metadata: parseMetadata(metadata),
        record,
        audio,
      });
    },
    onSuccess: (s) => {
      toast("Session started");
      setOpen(false);
      setProgress(null);
      if (s.source_type === "browser") claimCamera(s.id);
      void qc.invalidateQueries({ queryKey: ["sessions"] });
      onCreated(s.id);
    },
    onError: (e) => { setFileError(errorMessage(e, "Could not start session")); toast(errorMessage(e), "error"); },
  });

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Trigger asChild>
        <button type="button" className="btn">New session</button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/50" />
        <Dialog.Content className="card fixed left-1/2 top-1/2 max-h-[90vh] w-full max-w-lg -translate-x-1/2 -translate-y-1/2 overflow-auto p-5" aria-describedby="new-session-desc">
          <Dialog.Title className="text-lg font-semibold">New session</Dialog.Title>
          <Dialog.Description id="new-session-desc" className="text-sm text-slate-600 dark:text-slate-300">
            Choose a source and rules profile. A consent notice is shown before any camera starts.
          </Dialog.Description>
          <form
            className="mt-4 space-y-4"
            onSubmit={(e) => { e.preventDefault(); create.mutate(); }}
          >
            <div>
              <label className="label" htmlFor="source-type">Source type</label>
              <select id="source-type" className="input" value={sourceType} onChange={(e) => { setSourceType(e.target.value); defaults.set({ sourceType: e.target.value }); }}>
                <option value="browser">Browser camera</option>
                <option value="webcam">Server webcam</option>
                <option value="rtsp">RTSP stream</option>
                <option value="file">Video file upload</option>
              </select>
            </div>
            {sourceType === "webcam" && (
              <div>
                <label className="label" htmlFor="source-id">Webcam index</label>
                <input id="source-id" className="input" value={sourceId} onChange={(e) => setSourceId(e.target.value)} />
              </div>
            )}
            {sourceType === "rtsp" && (
              <div>
                <label className="label" htmlFor="source-id">RTSP URL</label>
                <input id="source-id" className="input" placeholder="rtsp://…" value={sourceId} onChange={(e) => setSourceId(e.target.value)} required />
              </div>
            )}
            {sourceType === "file" && (
              <div>
                <label className="label" htmlFor="session-file">Video file</label>
                <input id="session-file" type="file" accept="video/*" className="input" />
                {progress !== null && <p className="tnum text-sm" role="status">Uploading… {progress}%</p>}
              </div>
            )}
            <div>
              <label className="label" htmlFor="profile">Rules profile</label>
              <select id="profile" className="input" value={profile} onChange={(e) => { setProfile(e.target.value); defaults.set({ rulesProfile: e.target.value }); }}>
                {(profiles.data ?? []).map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
              </select>
            </div>
            <div>
              <label className="label" htmlFor="fps">Target FPS (1–30)</label>
              <input id="fps" type="number" min={1} max={30} className="input" value={fps} onChange={(e) => { setFps(Number(e.target.value)); defaults.set({ targetFps: Number(e.target.value) }); }} />
            </div>
            <div>
              <label className="label" htmlFor="metadata">Metadata (one key=value per line)</label>
              <textarea id="metadata" className="input" rows={3} value={metadata} onChange={(e) => setMetadata(e.target.value)} />
            </div>
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" checked={record} onChange={(e) => setRecord(e.target.checked)} />
              <span>
                Record this session for review and training. The video is saved without face blurring and
                deleted with the session (retention settings apply).
              </span>
            </label>
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" checked={audio} onChange={(e) => setAudio(e.target.checked)} />
              <span>
                Listen for sound: speech, a second voice, whispering, a phone ringing and background noise.
                Uses the microphone (or the video&apos;s own sound). Sound is analysed live and never stored.
              </span>
            </label>
            <div className="rounded border border-amber-300 bg-amber-50 p-3 text-amber-900 dark:bg-amber-950 dark:text-amber-100" role="note">
              <strong>Consent notice:</strong> this session captures video{audio ? " and listens to sound" : ""} for
              activity monitoring and anomaly detection. Snapshots of flagged events{record ? ", and a full video recording," : ""} may be stored
              according to the retention settings.
              Do not start a camera session without the subject's knowledge and consent.
            </div>
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} required />
              I confirm consent has been obtained and understand video{audio ? " and sound" : ""} will be monitored.
            </label>
            {fileError && <p role="alert" className="text-sm text-red-700">{fileError}</p>}
            <div className="flex gap-2">
              <button type="submit" className="btn" disabled={!consent || create.isPending}>
                {create.isPending ? "Starting…" : "Start session"}
              </button>
              <Dialog.Close className="btn-secondary">Cancel</Dialog.Close>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export default function Monitor() {
  const canCreate = useAuthStore((s) => s.hasRole("monitor"));
  const { data, isLoading, isError, error, refetch } = useActiveSessions();
  const [grid, setGrid] = useState<1 | 4 | 9>(4);
  const [proctor, setProctor] = useState(true);
  const [focused, setFocused] = useState<string | null>(null);
  const [page, setPage] = useState(0);
  const [announce, setAnnounce] = useState("");
  const [cursor, setCursor] = useState<string | null>(null);
  const tileRefs = useRef(new Map<string, HTMLElement>());
  const pinned = useProctorPrefs((s) => s.pinned);
  const togglePin = useProctorPrefs((s) => s.togglePin);
  const orderRef = useRef(emptyOrderState());
  const [order, setOrder] = useState<string[]>([]);

  const items = useMemo(() => data ?? [], [data]);
  const alertSound = useProctorPrefs((s) => s.alertSound);
  const setAlertSound = useProctorPrefs((s) => s.setAlertSound);
  const highAlerts = useHighAlerts(items, alertSound);
  const ownedCameraId = useCameraOwner((s) => s.sessionId);
  const releaseCamera = useCameraOwner((s) => s.release);

  useEffect(() => {
    if (ownedCameraId && items.length > 0 && !items.some((s) => s.id === ownedCameraId)) releaseCamera();
  }, [ownedCameraId, items, releaseCamera]);

  useEffect(() => {
    if (!proctor) {
      orderRef.current = emptyOrderState();
      setOrder([...items].sort((a, b) => b.started_at.localeCompare(a.started_at)).map((s) => s.id));
      return;
    }
    const result = advanceOrder(orderRef.current, items, { now: Date.now(), pinned });
    orderRef.current = result.state;
    setOrder(result.order);
    if (result.promoted.length > 0) {
      const names = result.promoted
        .map((id) => items.find((s) => s.id === id))
        .filter((s): s is SessionListItem => Boolean(s))
        .map(sessionTitle);
      setAnnounce(`High severity: ${names.join(", ")} moved to the top.`);
    } else if (result.changed) {
      setAnnounce("Session order updated.");
    }
  }, [items, proctor, pinned]);

  const sessions = useMemo(() => {
    if (!proctor) {
      return [...items].sort((a, b) => b.started_at.localeCompare(a.started_at));
    }
    return order.length ? applyOrder(items, order) : rankedSessions(items);
  }, [items, proctor, order]);

  const pages = Math.max(1, Math.ceil(sessions.length / grid));
  const currentPage = Math.min(page, pages - 1);
  const visible = gridTiles(sessions, { page: currentPage, grid, focusedId: focused, ownedId: ownedCameraId });
  const visibleIds = visible.map((s) => s.id);
  const cols = focused || grid === 1 ? "md:grid-cols-1" : grid === 4 ? "md:grid-cols-2" : "md:grid-cols-3";
  const colCount = focused || grid === 1 ? 1 : grid === 4 ? 2 : 3;

  useEffect(() => {
    if (cursor && visibleIds.includes(cursor)) return;
    setCursor(visibleIds[0] ?? null);
  }, [cursor, visibleIds]);

  const focusTile = useCallback((id: string) => {
    setCursor(id);
    tileRefs.current.get(id)?.focus();
  }, []);

  const onGridKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const tag = (event.target as HTMLElement).tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    const ids = visible.map((s) => s.id);
    if (ids.length === 0) return;
    const at = Math.max(0, ids.indexOf(cursor ?? ids[0]!));
    if (event.key === "Enter") {
      event.preventDefault();
      setFocused(ids[at]!);
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      setFocused(null);
      return;
    }
    if (event.key === "p" || event.key === "P") {
      event.preventDefault();
      togglePin(ids[at]!);
      return;
    }
    const next = nextTileIndex(event.key, at, ids.length, colCount);
    if (next === null || next === at) return;
    event.preventDefault();
    focusTile(ids[next]!);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-bold">Live Monitoring</h1>
        {highAlerts.count > 0 && (
          <p role="status" className="text-sm font-semibold text-red-700 dark:text-red-300">
            <span className="tnum">{highAlerts.count}</span> unacknowledged high alert{highAlerts.count === 1 ? "" : "s"}{" "}
            <button type="button" className="btn-secondary" onClick={highAlerts.acknowledgeAll}>Acknowledge all</button>
          </p>
        )}
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <label className="text-sm" htmlFor="grid-size">Grid</label>
          <select id="grid-size" className="input w-auto" value={grid} onChange={(e) => { setGrid(Number(e.target.value) as 1 | 4 | 9); setPage(0); setFocused(null); }}>
            <option value={1}>1×1</option>
            <option value={4}>2×2</option>
            <option value={9}>3×3</option>
          </select>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={proctor} onChange={(e) => setProctor(e.target.checked)} /> Proctor view (worst first)
          </label>
          <button type="button" className="btn-secondary" aria-pressed={alertSound} onClick={() => setAlertSound(!alertSound)}>
            {alertSound ? <Volume2 size={16} aria-hidden="true" /> : <VolumeX size={16} aria-hidden="true" />}
            Alert sound {alertSound ? "on" : "off"}
          </button>
          <KeyboardHelp />
          {focused && <button type="button" className="btn-secondary" onClick={() => setFocused(null)}>Show grid</button>}
          {canCreate && <NewSessionDialog onCreated={(id) => { setFocused(id); focusTile(id); }} />}
        </div>
      </div>
      <p aria-live="polite" className="sr-only">{announce}</p>
      {isLoading && <Loading label="Loading active sessions" />}
      {isError && <ErrorState message={errorMessage(error)} onRetry={() => void refetch()} />}
      {!isLoading && !isError && sessions.length === 0 && (
        <Empty title="No active sessions">
          <p className="mt-1 text-sm">Start a new session to see the live skeleton, activity and alerts here.</p>
        </Empty>
      )}
      {sessions.length > 0 && (
        <section className="card p-4" aria-label="Session roster">
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="text-lg font-semibold">Roster</h2>
            <p className="text-sm text-slate-600 dark:text-slate-300">
              <span className="tnum">{sessions.length}</span> active · grid page{" "}
              <span className="tnum">{currentPage + 1}</span> of <span className="tnum">{pages}</span>
            </p>
            <div className="ml-auto flex gap-2">
              <button
                type="button"
                className="btn-secondary"
                disabled={currentPage === 0 || Boolean(focused)}
                onClick={() => setPage(currentPage - 1)}
              >
                Previous page
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={currentPage >= pages - 1 || Boolean(focused)}
                onClick={() => setPage(currentPage + 1)}
              >
                Next page
              </button>
            </div>
          </div>
          <div className="mt-2">
            <Roster
              sessions={sessions}
              visibleIds={visibleIds}
              focusedId={focused}
              pinned={pinned}
              alerts={highAlerts.alerts}
              flashing={highAlerts.flashing}
              onFocus={setFocused}
              onTogglePin={togglePin}
              onAcknowledge={highAlerts.acknowledge}
            />
          </div>
        </section>
      )}
      <div className={focused ? "grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_26rem]" : undefined}>
        <div
          className={`grid gap-4 ${cols}`}
          role="toolbar"
          tabIndex={0}
          aria-label="Session grid keyboard shortcuts"
          onKeyDown={onGridKeyDown}
        >
          {visible.map((s) => (
            <LiveTile
              key={s.id}
              session={s}
              enableCamera={cameraEnabledFor(s.id, ownedCameraId)}
              wsEnabled
              previewFps={focused === s.id ? s.target_fps : Math.min(GRID_PREVIEW_FPS, s.target_fps)}
              alerted={s.id in highAlerts.alerts}
              flashing={highAlerts.flashing.has(s.id)}
              tabIndex={cursor === s.id ? 0 : -1}
              tileRef={(el) => {
                if (el) tileRefs.current.set(s.id, el);
                else tileRefs.current.delete(s.id);
              }}
              onSelect={() => setFocused(s.id)}
              onAcknowledge={() => highAlerts.acknowledge(s.id)}
            />
          ))}
        </div>
        {/* Feedback is for the one session being watched closely, so it shows only in focus. */}
        {focused && visible.some((s) => s.id === focused) && (
          <FeedbackPanel key={focused} sessionId={focused} canMark={canCreate} />
        )}
      </div>
    </div>
  );
}

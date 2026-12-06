import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { errorMessage } from "../api/client";
import { feedbackApi, keys, useFeedback } from "../api/endpoints";
import { liveStoreFor } from "../store/live";
import { useUiStore } from "../store/ui";
import { ACTIVITY_LABELS, type ActivityLabel, type FeedbackIn } from "../types/api";
import { fmtDuration, fmtTime, labelText } from "../utils/format";
import { correctionChoices, type FeedItem } from "../utils/liveFeed";

type Verdict = "correct" | "wrong";
interface Mark {
  verdict: Verdict;
  corrected: ActivityLabel | null;
}

/** Digit key for the n-th correction choice: 1..9, then 0. */
export function choiceKey(index: number): string {
  return index === 9 ? "0" : String(index + 1);
}

export function feedbackBody(item: FeedItem, mark: Mark): FeedbackIn {
  return {
    item_key: item.key,
    kind: item.kind,
    predicted: item.predicted,
    verdict: mark.verdict,
    corrected_label: mark.corrected,
    start_at: item.start,
    end_at: item.end,
    frame_number: item.frame,
  };
}

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable;
}

function itemDuration(item: FeedItem): string | null {
  if (item.kind === "anomaly" || item.kind === "person") return null;
  if (item.end === null) return "ongoing";
  return fmtDuration((Date.parse(item.end) - Date.parse(item.start)) / 1000);
}

/**
 * Chat-style feed of live predictions beside the focused tile. The person in front of the
 * camera marks each line right or wrong (Y / N, digits pick the real label, U undoes), and the
 * verdicts are stored per session so the live test grades itself.
 *
 * Review mode (W4 P2b): pass `items` (utils/reviewFeed) for a finished session. Y / N then mark
 * the line at the video playhead (`currentKey`), and a line's time seeks the video (`onSeek`).
 */
export function FeedbackPanel({
  sessionId,
  canMark,
  items,
  currentKey = null,
  onSeek,
}: {
  sessionId: string;
  canMark: boolean;
  items?: readonly FeedItem[];
  currentKey?: string | null;
  onSeek?: (item: FeedItem) => void;
}) {
  const liveFeed = liveStoreFor(sessionId)((s) => s.feed);
  const review = items !== undefined;
  const feed = items ?? liveFeed;
  const stored = useFeedback(sessionId);
  const qc = useQueryClient();
  const toast = useUiStore((s) => s.toast);
  const [local, setLocal] = useState<Record<string, Mark | null>>({});
  const [choosing, setChoosing] = useState<string | null>(null);
  const listRef = useRef<HTMLOListElement | null>(null);
  const stickToBottom = useRef(true);
  const synced = useRef(new Set<string>());

  const server = useMemo(() => {
    const out = new Map<string, { mark: Mark; endAt: string | null }>();
    for (const f of stored.data?.items ?? []) {
      out.set(f.item_key, {
        mark: { verdict: f.verdict, corrected: (f.corrected_label ?? null) as ActivityLabel | null },
        endAt: f.end_at ?? null,
      });
    }
    return out;
  }, [stored.data]);

  const markOf = useCallback(
    (key: string): Mark | null => (key in local ? local[key]! : (server.get(key)?.mark ?? null)),
    [local, server],
  );

  const refresh = useCallback(() => qc.invalidateQueries({ queryKey: keys.feedback(sessionId) }), [qc, sessionId]);

  // A failed write drops the optimistic mark, so the line shows what the server holds.
  const forget = useCallback((key: string) => {
    setLocal((l) => {
      const rest = { ...l };
      delete rest[key];
      return rest;
    });
  }, []);
  const { mutate: saveMark } = useMutation({
    mutationFn: ({ item, mark }: { item: FeedItem; mark: Mark }) => feedbackApi.put(sessionId, feedbackBody(item, mark)),
    onSuccess: () => void refresh(),
    onError: (e, { item }) => {
      forget(item.key);
      toast(errorMessage(e, "Could not save feedback"), "error");
    },
  });
  const { mutate: removeMark } = useMutation({
    mutationFn: (key: string) => feedbackApi.remove(sessionId, key),
    onSuccess: () => void refresh(),
    onError: (e, key) => {
      forget(key);
      toast(errorMessage(e, "Could not undo"), "error");
    },
  });

  const mark = useCallback(
    (item: FeedItem, verdict: Verdict, corrected: ActivityLabel | null = null) => {
      const m: Mark = { verdict, corrected };
      setLocal((l) => ({ ...l, [item.key]: m }));
      setChoosing(verdict === "wrong" && item.kind === "activity" && corrected === null ? item.key : null);
      saveMark({ item, mark: m });
    },
    [saveMark],
  );

  const clear = useCallback(
    (item: FeedItem) => {
      setLocal((l) => ({ ...l, [item.key]: null }));
      setChoosing(null);
      removeMark(item.key);
    },
    [removeMark],
  );

  // A segment marked while still open is re-sent once it closes, so the stored interval is complete.
  useEffect(() => {
    for (const item of feed) {
      if (item.end === null || synced.current.has(item.key)) continue;
      const s = server.get(item.key);
      const m = markOf(item.key);
      if (s && m && s.endAt === null) {
        synced.current.add(item.key);
        saveMark({ item, mark: m });
      }
    }
  }, [feed, server, markOf, saveMark]);

  // Chat behaviour: follow new lines unless the user scrolled up to review older ones.
  useEffect(() => {
    const el = listRef.current;
    if (!review && el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [feed.length, review]);

  // Review: keep the line at the playhead in view.
  useEffect(() => {
    if (!review || !currentKey) return;
    const row = listRef.current?.querySelector<HTMLElement>(`[data-key="${CSS.escape(currentKey)}"]`);
    row?.scrollIntoView?.({ block: "nearest" });
  }, [review, currentKey]);

  const latest = review
    ? (feed.find((f) => f.key === currentKey) ?? null)
    : feed.length > 0
      ? feed[feed.length - 1]!
      : null;
  const choosingItem = choosing ? feed.find((f) => f.key === choosing) ?? null : null;
  const choices = useMemo(
    () => (choosingItem ? correctionChoices(choosingItem.predicted, ACTIVITY_LABELS) : []),
    [choosingItem],
  );

  useEffect(() => {
    if (!canMark) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return;
      const key = e.key.toLowerCase();
      if (choosingItem && /^[0-9]$/.test(key)) {
        const idx = key === "0" ? 9 : Number(key) - 1;
        const label = choices[idx];
        if (label) {
          e.preventDefault();
          mark(choosingItem, "wrong", label);
        }
        return;
      }
      if (!latest) return;
      if (key === "y") {
        e.preventDefault();
        mark(latest, "correct");
      } else if (key === "n") {
        e.preventDefault();
        mark(latest, "wrong");
      } else if (key === "u") {
        const last = [...feed].reverse().find((f) => markOf(f.key) !== null);
        if (last) {
          e.preventDefault();
          clear(last);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [canMark, choosingItem, choices, latest, feed, mark, clear, markOf]);

  const summary = stored.data;
  return (
    <aside className="card flex max-h-[80vh] min-h-[24rem] flex-col" aria-label={review ? "Review labels" : "Live feedback"}>
      <div className="border-b p-4">
        <div className="flex items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold">{review ? "Review labels" : "Live feedback"}</h2>
          <p className="text-sm" role="status" aria-live="polite">
            {summary && summary.total > 0 ? (
              <>
                <span className="tnum">{summary.correct}</span> / <span className="tnum">{summary.total}</span> correct ·{" "}
                <span className="tnum">{Math.round((summary.accuracy ?? 0) * 100)}%</span>
              </>
            ) : (
              "Nothing marked yet"
            )}
          </p>
        </div>
        {canMark ? (
          <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
            Keys: <kbd>Y</kbd> {review ? "the line at the playhead" : "latest"} is right · <kbd>N</kbd> wrong ·{" "}
            <kbd>1</kbd>–<kbd>0</kbd> pick the real activity · <kbd>U</kbd> undo
            {review && onSeek ? " · click a time to jump the video there" : ""}
          </p>
        ) : (
          <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">Read only: marking needs the monitor role.</p>
        )}
      </div>
      <ol
        ref={listRef}
        className="flex-1 space-y-2 overflow-auto p-4"
        aria-label="Predictions, oldest first"
        onScroll={(e) => {
          const el = e.currentTarget;
          stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
        }}
      >
        {feed.length === 0 && (
          <li className="text-sm text-slate-600 dark:text-slate-300">
            {review ? "No predictions were stored for this session." : "Waiting for the first prediction…"}
          </li>
        )}
        {feed.map((item) => {
          const m = markOf(item.key);
          const duration = itemDuration(item);
          const isLatest = item === latest;
          return (
            <li
              key={item.key}
              data-key={item.key}
              aria-current={review && isLatest ? "true" : undefined}
              className={`rounded border p-2 text-sm ${isLatest ? "border-sky-500" : ""} ${
                m?.verdict === "correct"
                  ? "bg-emerald-50 dark:bg-emerald-950"
                  : m?.verdict === "wrong"
                    ? "bg-red-50 dark:bg-red-950"
                    : ""
              }`}
            >
              <div className="flex items-start gap-2">
                <div className="min-w-0 flex-1">
                  <p>
                    {onSeek ? (
                      <button
                        type="button"
                        className="tnum text-slate-600 underline-offset-2 hover:underline dark:text-slate-300"
                        aria-label={`Jump the video to ${fmtTime(item.start)}`}
                        onClick={() => onSeek(item)}
                      >
                        {fmtTime(item.start)}
                      </button>
                    ) : (
                      <span className="tnum text-slate-600 dark:text-slate-300">{fmtTime(item.start)}</span>
                    )}{" "}
                    <strong>{item.text}</strong>
                    {item.confidence != null && (
                      <span className="tnum text-slate-600 dark:text-slate-300"> · {Math.round(item.confidence * 100)}%</span>
                    )}
                    {duration && <span className="text-slate-600 dark:text-slate-300"> · {duration}</span>}
                  </p>
                  {m?.verdict === "wrong" && m.corrected && (
                    <p className="text-xs">Really: <strong>{labelText(m.corrected)}</strong></p>
                  )}
                </div>
                {canMark && (
                  <div className="flex shrink-0 gap-1">
                    <button
                      type="button"
                      className="btn-secondary px-2"
                      aria-pressed={m?.verdict === "correct"}
                      aria-label={`Mark "${item.text}" at ${fmtTime(item.start)} correct`}
                      onClick={() => (m?.verdict === "correct" ? clear(item) : mark(item, "correct"))}
                    >
                      <Check size={16} aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      className="btn-secondary px-2"
                      aria-pressed={m?.verdict === "wrong"}
                      aria-label={`Mark "${item.text}" at ${fmtTime(item.start)} wrong`}
                      onClick={() => (m?.verdict === "wrong" ? clear(item) : mark(item, "wrong"))}
                    >
                      <X size={16} aria-hidden="true" />
                    </button>
                  </div>
                )}
              </div>
              {choosing === item.key && (
                <fieldset className="mt-2">
                  <legend className="text-xs font-medium">What was it really?</legend>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {choices.map((label, i) => (
                      <button key={label} type="button" className="btn-secondary px-2 py-0.5 text-xs" onClick={() => mark(item, "wrong", label)}>
                        <kbd>{choiceKey(i)}</kbd> {labelText(label)}
                      </button>
                    ))}
                    <button type="button" className="btn-secondary px-2 py-0.5 text-xs" onClick={() => setChoosing(null)}>
                      Not sure
                    </button>
                  </div>
                </fieldset>
              )}
            </li>
          );
        })}
      </ol>
    </aside>
  );
}

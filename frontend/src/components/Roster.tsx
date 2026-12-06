import { Pin, PinOff } from "lucide-react";
import { Fragment } from "react";
import type { SessionListItem } from "../types/api";
import { liveStoreFor, subjectMismatchActive } from "../store/live";
import { labelText } from "../utils/format";
import { levelOf } from "../utils/ranking";
import { SubjectMismatchBanner } from "./PeopleStrip";
import { Badge } from "./ui";

function RosterMismatchRow({ sessionId }: { sessionId: string }) {
  const active = liveStoreFor(sessionId)((s) => subjectMismatchActive(s));
  const personId = liveStoreFor(sessionId)((s) => s.subjectMismatchPersonId);
  if (!active || personId == null) return null;
  return (
    <tr className="border-b bg-amber-50 dark:bg-amber-950/40">
      <td colSpan={7} className="p-2">
        <SubjectMismatchBanner
          personId={personId}
          onAcknowledge={() => liveStoreFor(sessionId).getState().acknowledgeSubjectMismatch()}
        />
      </td>
    </tr>
  );
}

export function sessionTitle(session: SessionListItem): string {
  const exam = session.metadata?.exam_name;
  const student = session.metadata?.student_id;
  if (exam && student) return `${exam} · ${student}`;
  return String(exam ?? student ?? `${session.source_type} session`);
}

function connectionText(session: SessionListItem): string {
  if (!session.live) return "No live link";
  return labelText(session.live.state);
}

export function Roster({
  sessions,
  visibleIds,
  focusedId,
  pinned,
  alerts,
  flashing,
  onFocus,
  onTogglePin,
  onAcknowledge,
}: {
  sessions: SessionListItem[];
  visibleIds: readonly string[];
  focusedId: string | null;
  pinned: readonly string[];
  alerts: Record<string, number>;
  flashing: ReadonlySet<string>;
  onFocus: (id: string) => void;
  onTogglePin: (id: string) => void;
  onAcknowledge: (id: string) => void;
}) {
  const visible = new Set(visibleIds);
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] border-collapse text-left text-sm">
        <caption className="sr-only">Active sessions ranked worst first</caption>
        <thead>
          <tr className="border-b">
            <th scope="col" className="p-2">Session</th>
            <th scope="col" className="p-2">Level</th>
            <th scope="col" className="p-2">Activity</th>
            <th scope="col" className="p-2">People</th>
            <th scope="col" className="p-2">Anomalies</th>
            <th scope="col" className="p-2">State</th>
            <th scope="col" className="p-2">Pin</th>
          </tr>
        </thead>
        <tbody>
          {sessions.map((session, i) => {
            const level = levelOf(session);
            const people = session.live?.people ?? session.summary?.people_count ?? 0;
            const isPinned = pinned.includes(session.id);
            return (
              <Fragment key={session.id}>
              <tr
                className={`border-b ${focusedId === session.id ? "bg-emerald-50 dark:bg-emerald-950" : ""} ${flashing.has(session.id) ? "vg-flash" : ""}`}
              >
                <td className="p-2">
                  <button type="button" className="text-left underline" onClick={() => onFocus(session.id)}>
                    <span className="tnum text-slate-600 dark:text-slate-300">{i + 1}.</span> {sessionTitle(session)}
                  </button>
                  <p className="text-xs text-slate-600 dark:text-slate-300">
                    {session.source_type} · {session.rules_profile}
                    {visible.has(session.id) ? " · on the grid" : ""}
                  </p>
                </td>
                <td className="p-2">
                  <Badge level={level}>{level}</Badge>
                  {session.id in alerts && <span className="ml-1 text-xs font-semibold text-red-700 dark:text-red-300">new</span>}
                </td>
                <td className="p-2">{session.live?.activity ? labelText(session.live.activity) : "—"}</td>
                <td className="tnum p-2">{people}</td>
                <td className="tnum p-2">{session.anomaly_count}</td>
                <td className="p-2">{connectionText(session)}</td>
                <td className="p-2">
                  <div className="flex gap-1">
                    <button
                      type="button"
                      className="btn-secondary"
                      aria-pressed={isPinned}
                      onClick={() => onTogglePin(session.id)}
                      aria-label={isPinned ? `Unpin ${sessionTitle(session)}` : `Pin ${sessionTitle(session)}`}
                    >
                      {isPinned ? <PinOff size={14} aria-hidden="true" /> : <Pin size={14} aria-hidden="true" />}
                    </button>
                    {session.id in alerts && (
                      <button type="button" className="btn-secondary" onClick={() => onAcknowledge(session.id)}>
                        Ack
                      </button>
                    )}
                  </div>
                </td>
              </tr>
              <RosterMismatchRow sessionId={session.id} />
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
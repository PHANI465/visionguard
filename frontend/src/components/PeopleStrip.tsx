import type { OverlayMessage } from "../types/api";
import { hasPhoneInteraction, personChipLabel, personColor } from "../utils/peopleVisual";

export function overlayPeople(overlay: OverlayMessage | null): OverlayMessage["persons"] {
  if (!overlay) return [];
  return overlay.persons.filter((p) => p.person_id != null);
}

export function PeopleStrip({ persons }: { persons: OverlayMessage["persons"] }) {
  if (!persons.length) return null;
  return (
    <ul className="flex flex-wrap gap-2" aria-label="People in view">
      {persons.map((person) => {
        const pid = person.person_id!;
        const state = person.state ?? "present";
        return (
          <li key={pid}>
            <span
              className="inline-flex items-center gap-1 rounded border px-2 py-0.5 text-xs font-medium"
              style={{ borderColor: personColor(pid), color: personColor(pid) }}
            >
              {personChipLabel(pid, person.seat)}
              <span className="text-slate-700 dark:text-slate-200">· {state}</span>
              {person.posture === "standing" && (
                <span className="text-slate-700 dark:text-slate-200">· standing</span>
              )}
              {hasPhoneInteraction(person.phone) && (
                <span className="tnum text-slate-700 dark:text-slate-200">· {person.phone}</span>
              )}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function SubjectMismatchBanner({
  personId,
  onAcknowledge,
}: {
  personId: number;
  onAcknowledge: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center gap-2 rounded border border-amber-500 bg-amber-50 p-3 text-sm text-amber-950 dark:bg-amber-950 dark:text-amber-100"
    >
      <strong>Subject mismatch.</strong>
      <span>
        Person P{personId} is in the primary seat but does not match the enrolled subject.
      </span>
      <button type="button" className="btn-secondary" onClick={onAcknowledge}>
        Acknowledge
      </button>
    </div>
  );
}
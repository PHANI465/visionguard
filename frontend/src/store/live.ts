import { create, type StoreApi, type UseBoundStore } from "zustand";
import type {
  ActivityMessage,
  AnomalyMessage,
  OverlayMessage,
  PersonMessage,
  PhoneEpisodeMessage,
  StatusMessage,
} from "../types/api";
import { applyToFeed, type FeedItem } from "../utils/liveFeed";

export interface LiveState {
  activity: ActivityMessage | null;
  overlay: OverlayMessage | null;
  status: StatusMessage | null;
  anomalies: AnomalyMessage[];
  history: { t: number; label: string; severity: number }[];
  /** Predictions for the feedback panel (activity segments, alerts, people, phone episodes). */
  feed: readonly FeedItem[];
  ended: boolean;
  subjectMismatchPersonId: number | null;
  subjectMismatchAcked: boolean;
  apply: (msg: LiveInbound) => void;
  acknowledgeSubjectMismatch: () => void;
  reset: () => void;
}

export type LiveInbound =
  | ActivityMessage
  | AnomalyMessage
  | OverlayMessage
  | StatusMessage
  | PersonMessage
  | PhoneEpisodeMessage
  | { type: "session"; status: string };

export const MAX_ANOMALIES = 200;

function makeLiveStore(): UseBoundStore<StoreApi<LiveState>> {
  return create<LiveState>()((set, get) => ({
    activity: null,
    overlay: null,
    status: null,
    anomalies: [],
    history: [],
    feed: [],
    ended: false,
    subjectMismatchPersonId: null,
    subjectMismatchAcked: false,
    acknowledgeSubjectMismatch: () => set({ subjectMismatchAcked: true }),
    reset: () =>
      set({
        activity: null,
        overlay: null,
        status: null,
        anomalies: [],
        history: [],
        feed: [],
        ended: false,
        subjectMismatchPersonId: null,
        subjectMismatchAcked: false,
      }),
    apply: (msg) => {
      if (msg.type === "activity") {
        const sev = get().overlay?.severity ?? 0;
        set({
          activity: msg,
          history: [...get().history.slice(-119), { t: msg.frame_number, label: msg.label, severity: sev }],
          feed: applyToFeed(get().feed, msg),
        });
      } else if (msg.type === "anomaly") {
        set({ anomalies: [msg, ...get().anomalies].slice(0, MAX_ANOMALIES), feed: applyToFeed(get().feed, msg) });
      } else if (msg.type === "overlay") {
        set({ overlay: msg });
      } else if (msg.type === "status") {
        set({ status: msg });
      } else if (msg.type === "person") {
        const feed = applyToFeed(get().feed, msg);
        if (msg.event === "subject_mismatch") {
          set({ subjectMismatchPersonId: msg.person_id, subjectMismatchAcked: false, feed });
        } else {
          set({ feed });
        }
      } else if (msg.type === "phone_episode") {
        set({ feed: applyToFeed(get().feed, msg) });
      } else if (msg.type === "session") {
        if (msg.status !== "active") set({ ended: true });
      }
    },
  }));
}

const stores = new Map<string, UseBoundStore<StoreApi<LiveState>>>();
/** One isolated live store per session (multi-camera grid tiles must not share state). */
export function liveStoreFor(sessionId: string): UseBoundStore<StoreApi<LiveState>> {
  let s = stores.get(sessionId);
  if (!s) {
    s = makeLiveStore();
    stores.set(sessionId, s);
  }
  return s;
}
export function dropLiveStore(sessionId: string): void {
  stores.delete(sessionId);
}

/** True when a subject_mismatch person event is active and not yet acknowledged. */
export function subjectMismatchActive(state: Pick<LiveState, "subjectMismatchPersonId" | "subjectMismatchAcked">): boolean {
  return state.subjectMismatchPersonId != null && !state.subjectMismatchAcked;
}
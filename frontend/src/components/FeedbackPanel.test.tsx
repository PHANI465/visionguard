import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { db, resetDb } from "../mocks/data";
import { dropLiveStore, liveStoreFor } from "../store/live";
import { renderApp, setTestUser } from "../test/render";
import type { ActivityMessage } from "../types/api";
import type { FeedItem } from "../utils/liveFeed";
import { choiceKey, FeedbackPanel } from "./FeedbackPanel";

const at = (s: number) => new Date(Date.UTC(2026, 11, 6, 10, 0, s)).toISOString();

function push(sessionId: string, label: ActivityMessage["label"], s: number) {
  act(() => {
    liveStoreFor(sessionId).getState().apply({
      type: "activity",
      session_id: sessionId,
      timestamp: at(s),
      label,
      confidence: 0.8,
      changed: true,
      probabilities: {},
      model: "heuristic-v1",
      frame_number: s * 5,
    });
  });
}

const rows = (sid: string) => db.feedbackBySession.get(sid) ?? [];

describe("FeedbackPanel", () => {
  let sid = "";
  beforeEach(() => {
    resetDb();
    sid = db.sessions[0]!.id;
    dropLiveStore(sid);
    setTestUser("monitor");
  });

  it("marks a line correct by click and shows the running score", async () => {
    renderApp(<FeedbackPanel sessionId={sid} canMark />);
    expect(screen.getByText("Waiting for the first prediction…")).toBeInTheDocument();
    push(sid, "focused_work", 0);
    await userEvent.click(screen.getByRole("button", { name: /Mark "Focused Work" .* correct/ }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("1 / 1 correct · 100%"));
    expect(rows(sid)[0]).toMatchObject({ item_key: "activity:0", verdict: "correct", end_at: null });
    expect(screen.getByRole("button", { name: /correct/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("uses N then a digit to record the real activity, and U to undo", async () => {
    renderApp(<FeedbackPanel sessionId={sid} canMark />);
    push(sid, "idle", 0);
    await userEvent.keyboard("n");
    const chooser = await screen.findByRole("group", { name: "What was it really?" });
    // "idle" is excluded, so the 3rd choice is "writing" (focused_work, reading, writing, ...).
    expect(within(chooser).getByRole("button", { name: `${choiceKey(2)} Writing` })).toBeInTheDocument();
    await userEvent.keyboard("3");
    await waitFor(() => expect(rows(sid)[0]).toMatchObject({ verdict: "wrong", corrected_label: "writing" }));
    expect(screen.getByText("Writing", { selector: "strong" })).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "What was it really?" })).not.toBeInTheDocument();

    await userEvent.keyboard("u");
    await waitFor(() => expect(rows(sid)).toHaveLength(0));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Nothing marked yet"));
  });

  it("Y marks the newest line, and an open segment is re-sent with its end when it closes", async () => {
    renderApp(<FeedbackPanel sessionId={sid} canMark />);
    push(sid, "focused_work", 0);
    await userEvent.keyboard("y");
    await waitFor(() => expect(rows(sid)).toHaveLength(1));
    push(sid, "phone_use", 6);
    await waitFor(() => expect(rows(sid).find((r) => r.item_key === "activity:0")?.end_at).toBe(at(6)));
    expect(rows(sid)).toHaveLength(1); // closing a segment doesn't mark the new one
  });

  it("ignores shortcuts while typing in a field", async () => {
    renderApp(
      <>
        <input aria-label="notes" />
        <FeedbackPanel sessionId={sid} canMark />
      </>,
    );
    push(sid, "idle", 0);
    await userEvent.type(screen.getByRole("textbox", { name: "notes" }), "yn");
    expect(rows(sid)).toHaveLength(0);
  });

  it("is read only without the monitor role", async () => {
    setTestUser("viewer");
    renderApp(<FeedbackPanel sessionId={sid} canMark={false} />);
    push(sid, "idle", 0);
    expect(screen.getByText(/Read only/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /correct/ })).not.toBeInTheDocument();
    await userEvent.keyboard("y");
    expect(rows(sid)).toHaveLength(0);
  });
});

describe("FeedbackPanel review mode", () => {
  let sid = "";
  beforeEach(() => {
    resetDb();
    sid = db.sessions[3]!.id;
    dropLiveStore(sid);
    setTestUser("monitor");
  });

  const items: FeedItem[] = [
    { key: "activity:0", kind: "activity", predicted: "focused_work", text: "Focused Work", start: at(0), end: at(20), frame: 0 },
    { key: "activity:100", kind: "activity", predicted: "phone_use", text: "Phone Use", start: at(20), end: at(40), frame: 100 },
  ];

  it("marks the line at the playhead with Y and seeks when a time is clicked", async () => {
    const onSeek = vi.fn();
    renderApp(<FeedbackPanel sessionId={sid} canMark items={items} currentKey="activity:0" onSeek={onSeek} />);
    expect(screen.getByRole("heading", { name: "Review labels" })).toBeInTheDocument();
    expect(screen.getByText("Focused Work").closest("li")).toHaveAttribute("aria-current", "true");
    await userEvent.keyboard("y");
    await waitFor(() => expect(rows(sid)[0]).toMatchObject({ item_key: "activity:0", verdict: "correct", end_at: at(20) }));
    await userEvent.click(screen.getAllByRole("button", { name: /Jump the video to/ })[1]!);
    expect(onSeek).toHaveBeenCalledWith(items[1]);
  });

  it("does nothing on Y when no line is at the playhead", async () => {
    renderApp(<FeedbackPanel sessionId={sid} canMark items={items} currentKey={null} />);
    await userEvent.keyboard("y");
    expect(rows(sid)).toEqual([]);
    expect(screen.queryByRole("button", { name: /Jump the video to/ })).not.toBeInTheDocument();
  });
});

import { describe, expect, it } from "vitest";
import { dispatchRaw } from "../hooks/useLiveSession";
import { liveStoreFor, subjectMismatchActive } from "./live";

describe("live store W3 person events", () => {
  it("sets subject mismatch until acknowledged", () => {
    const store = liveStoreFor("s-mismatch");
    store.getState().reset();
    const raw = JSON.stringify({
      type: "person",
      session_id: "s-mismatch",
      timestamp: new Date().toISOString(),
      person_id: 2,
      event: "subject_mismatch",
      state: "present",
      seat: 1,
      is_primary: false,
      frame_number: 10,
    });
    expect(dispatchRaw(store, raw)).toBe(true);
    expect(subjectMismatchActive(store.getState())).toBe(true);
    store.getState().acknowledgeSubjectMismatch();
    expect(subjectMismatchActive(store.getState())).toBe(false);
  });
});
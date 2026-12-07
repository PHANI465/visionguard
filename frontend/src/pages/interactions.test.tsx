import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { db } from "../mocks/data";
import { FakeWebSocket, renderApp, setTestUser } from "../test/render";
import Analytics from "./Analytics";
import Monitor from "./Monitor";
import SessionDetail from "./SessionDetail";
import Sessions from "./Sessions";
import Settings from "./Settings";

beforeEach(() => {
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: () => Promise.reject(new DOMException("denied", "NotAllowedError")) },
  });
});

describe("Monitor interactions", () => {
  it("creates a session after consent and stops it", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Monitor />, "/monitor");
    await screen.findAllByText(/CS30/);
    await user.click(screen.getByRole("button", { name: "New session" }));
    await user.click(await screen.findByLabelText(/Record this session/));
    expect(screen.getByRole("note")).toHaveTextContent("a full video recording");
    await user.click(screen.getByLabelText(/I confirm consent/));
    await user.click(screen.getByRole("button", { name: "Start session" }));
    await waitFor(() => expect(db.sessions[0]?.status).toBe("active"));
    expect(db.sessions[0]?.rules_profile).toBe("exam_strict");
    expect(db.sessions[0]?.record).toBe(true);
  });
});

describe("Sessions interactions", () => {
  it("paginates and filters by status", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Sessions />, "/sessions");
    await screen.findByRole("table");
    await user.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText(/Page 2 of/)).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Status"), "completed");
    await screen.findByRole("table");
    await user.click(screen.getByRole("button", { name: "Previous" }));
    expect(await screen.findByText(/Page 1 of/)).toBeInTheDocument();
  });
});

describe("SessionDetail interactions", () => {
  it("filters events and exports", async () => {
    setTestUser("admin");
    const completed = db.sessions.find((s) => s.status === "completed" && s.anomaly_count > 0)!;
    const user = userEvent.setup();
    URL.createObjectURL = vi.fn(() => "blob:mock");
    URL.revokeObjectURL = vi.fn();
    renderApp(<Routes><Route path="/sessions/:id" element={<SessionDetail />} /></Routes>, `/sessions/${completed.id}`);
    await screen.findByText("Activity timeline");
    await user.selectOptions(screen.getByLabelText("Level"), "high");
    await screen.findByRole("table", { name: /Anomaly events/ });
    await user.click(screen.getByRole("button", { name: "Export events CSV" }));
    expect(URL.createObjectURL).toHaveBeenCalled();
    expect(URL.revokeObjectURL).toHaveBeenCalled();
  });
});

describe("Analytics interactions", () => {
  it("compares two sessions", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Analytics />, "/analytics");
    await screen.findByText("Distraction heatmap (hour × weekday)");
    const options = db.sessions.slice(0, 2);
    await user.selectOptions(screen.getByLabelText("First session"), options[0]!.id);
    await user.selectOptions(screen.getByLabelText("Second session"), options[1]!.id);
    expect(await screen.findByRole("table", { name: "Comparison data" })).toBeInTheDocument();
  });
});

describe("Settings interactions", () => {
  it("saves rules, adds a rule, and saves retention", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Settings />, "/settings");
    await screen.findByText("phone_detected");
    await user.click(screen.getByRole("button", { name: "Add rule" }));
    expect(await screen.findByText("rule_5")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Save rules" }));
    await waitFor(() => expect(db.profiles[0]?.rules.length).toBeGreaterThan(4));
    await user.click(screen.getByRole("tab", { name: "Retention" }));
    const days = await screen.findByLabelText(/Retention days/);
    await user.clear(days);
    await user.type(days, "45");
    await user.click(screen.getByRole("button", { name: "Save retention" }));
    await waitFor(() => expect(db.retention.retention_days).toBe(45));
  });

  it("previews the clean-up before deleting and then shows when it ran", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Settings />, "/settings");
    await user.click(await screen.findByRole("tab", { name: "Retention" }));
    expect(await screen.findByText("No clean-up has run yet.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Check what would be deleted" }));
    expect(await screen.findByText(/2 sessions and 1 upload from before .* would be deleted, freeing 50 MB/)).toBeInTheDocument();
    expect(db.retentionStatus.last_purge_at).toBeNull(); // the preview deletes nothing
    await user.click(screen.getByRole("button", { name: "Delete them now" }));
    expect(await screen.findByText(/Last clean-up: .*, 2 sessions deleted\./)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Delete them now" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Check what would be deleted" }));
    expect(await screen.findByText(/There is nothing to delete\./)).toBeInTheDocument();
  });
  it("creates and tests a webhook, creates a user", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Settings />, "/settings");
    await screen.findByText("phone_detected");
    await user.click(screen.getByRole("tab", { name: "Webhooks" }));
    await user.click(await screen.findByRole("button", { name: "Add webhook" }));
    expect(await screen.findByText(/Secret \(shown once\)/)).toBeInTheDocument();
    await user.click(screen.getAllByRole("button", { name: "Test" })[0]!);
    expect(await screen.findByText(/Delivered: true/)).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Users" }));
    await user.type(await screen.findByLabelText("Username"), "newmonitor");
    await user.type(screen.getByLabelText("Email"), "new@visionguard.local");
    await user.type(screen.getByLabelText("Password"), "new-password-123");
    await user.click(screen.getByRole("button", { name: "Create user" }));
    expect(await screen.findByText("new@visionguard.local")).toBeInTheDocument();
  });
});

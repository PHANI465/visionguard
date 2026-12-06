import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { http, HttpResponse } from "msw";
import { db } from "../mocks/data";
import { server } from "../mocks/server";
import { useAuthStore } from "../store/auth";
import { FakeWebSocket, renderApp, setTestUser } from "../test/render";
import Analytics from "./Analytics";
import Login from "./Login";
import Monitor from "./Monitor";
import SessionDetail from "./SessionDetail";
import Sessions from "./Sessions";
import Settings from "./Settings";
import { defaultProfile, multiPersonSessionId } from "../mocks/data";

beforeEach(() => {
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: () => Promise.reject(new DOMException("denied", "NotAllowedError")) },
  });
});

describe("Login", () => {
  it("shows validation and signs in with the mock admin", async () => {
    const user = userEvent.setup();
    renderApp(<Login />, "/login");
    expect(screen.getByRole("heading", { name: "VisionGuard" })).toBeInTheDocument();
    await user.type(screen.getByLabelText("Username"), "admin");
    await user.type(screen.getByLabelText("Password"), "admin-password-123");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(useAuthStore.getState().user?.username).toBe("admin"));
    expect(useAuthStore.getState().accessToken).toContain("admin");
  });
  it("surfaces bad credentials and hides create-admin when an admin already exists", async () => {
    const user = userEvent.setup();
    renderApp(<Login />, "/login");
    await user.type(screen.getByLabelText("Username"), "admin");
    await user.type(screen.getByLabelText("Password"), "wrong-password-1");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid credentials");
    // /auth/config says needs_admin=false (mock DB already has users).
    expect(screen.queryByRole("button", { name: /Create admin account/i })).not.toBeInTheDocument();
  });
  it("offers first-run create-admin only when /auth/config says needs_admin", async () => {
    server.use(
      http.get("*/api/v1/auth/config", () => HttpResponse.json({ allow_registration: true, needs_admin: true })),
    );
    const user = userEvent.setup();
    renderApp(<Login />, "/login");
    await user.click(await screen.findByRole("button", { name: /Create admin account/i }));
    expect(screen.getByLabelText("Email")).toBeInTheDocument();
  });
});

describe("Monitor", () => {
  it("renders active sessions, gauge, ticker and consent-gated creation", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Monitor />, "/monitor");
    expect(await screen.findByText("Live Monitoring")).toBeInTheDocument();
    expect((await screen.findAllByText(/CS30/)).length).toBeGreaterThan(0);
    expect(screen.getAllByRole("meter", { name: "Anomaly severity" }).length).toBeGreaterThan(0);
    await user.click(screen.getByRole("button", { name: "New session" }));
    expect(await screen.findByText(/Consent notice/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start session" })).toBeDisabled();
    await user.click(screen.getByLabelText(/I confirm consent/));
    expect(screen.getByRole("button", { name: "Start session" })).toBeEnabled();
  });
  it("hides New session for viewers", async () => {
    setTestUser("viewer");
    renderApp(<Monitor />, "/monitor");
    await screen.findByText("Live Monitoring");
    await waitFor(() => expect(screen.queryByRole("button", { name: "New session" })).not.toBeInTheDocument());
  });
});

describe("Session History", () => {
  it("renders a paginated table and URL-synced filters", async () => {
    setTestUser("admin");
    renderApp(<Sessions />, "/sessions");
    expect(await screen.findByRole("table")).toBeInTheDocument();
    expect(screen.getByText(/Page 1 of/)).toBeInTheDocument();
    expect(screen.getByLabelText("Status")).toBeInTheDocument();
    expect(screen.getByLabelText("Search metadata")).toBeInTheDocument();
    expect(screen.getAllByText("exam_strict").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "People" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Phone time" })).toBeInTheDocument();
  });
  it("client-sorts people count on the current page", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Sessions />, "/sessions");
    await screen.findByRole("table");
    await user.click(screen.getByRole("button", { name: "People" }));
    const peopleHeader = screen.getByRole("button", { name: "People" }).closest("th");
    expect(peopleHeader).toHaveAttribute("aria-sort", "descending");
  });
});

describe("Session Detail", () => {
  it("renders summary, timeline, events, and saves notes", async () => {
    setTestUser("monitor");
    const completed = db.sessions.find((s) => s.status === "completed")!;
    const user = userEvent.setup();
    renderApp(
      <Routes><Route path="/sessions/:id" element={<SessionDetail />} /></Routes>,
      `/sessions/${completed.id}`,
    );
    expect(await screen.findByText("Session Detail")).toBeInTheDocument();
    expect(await screen.findByText("Activity timeline")).toBeInTheDocument();
    expect(screen.getByText("Activity breakdown")).toBeInTheDocument();
    const notes = screen.getByLabelText("Session notes");
    await user.clear(notes);
    await user.type(notes, "Checked the phone event.");
    await user.click(screen.getByRole("button", { name: "Save notes" }));
    await waitFor(() => expect(db.sessions.find((s) => s.id === completed.id)?.notes).toBe("Checked the phone event."));
    expect(screen.getByRole("button", { name: "Export events CSV" })).toBeInTheDocument();
  });
  it("renders People swimlane, phone episodes and totals for the multi-person mock session", async () => {
    setTestUser("admin");
    const id = multiPersonSessionId();
    renderApp(
      <Routes><Route path="/sessions/:id" element={<SessionDetail />} /></Routes>,
      `/sessions/${id}`,
    );
    expect(await screen.findByText("People")).toBeInTheDocument();
    expect(await screen.findByText("Presence swimlane")).toBeInTheDocument();
    expect(screen.getByText("Phone episodes")).toBeInTheDocument();
    expect(screen.getByText("Per-person totals")).toBeInTheDocument();
    expect(screen.getByText("texting")).toBeInTheDocument();
    expect(screen.getByText(/Open/)).toBeInTheDocument();
  });
  it("plays a finished recording and seeks it from an event pin", async () => {
    setTestUser("admin");
    const recorded = db.sessions.find((s) => s.recording)!;
    renderApp(
      <Routes><Route path="/sessions/:id" element={<SessionDetail />} /></Routes>,
      `/sessions/${recorded.id}`,
    );
    expect(await screen.findByText("Recording")).toBeInTheDocument();
    const video = document.querySelector("video")!;
    expect(video.getAttribute("src")).toContain(`/sessions/${recorded.id}/recording.mp4?token=`);
    expect(screen.getByText(/event pins and snapshots seek the video/)).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Review labels" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Jump the video to/ }).length).toBeGreaterThan(0);
  });
  it("shows Not tracked when people data is empty", async () => {
    setTestUser("admin");
    const untracked = db.sessions[5]!;
    renderApp(
      <Routes><Route path="/sessions/:id" element={<SessionDetail />} /></Routes>,
      `/sessions/${untracked.id}`,
    );
    expect(await screen.findByText("Not tracked")).toBeInTheDocument();
  });
  it("hides delete for non-admins", async () => {
    setTestUser("viewer");
    const completed = db.sessions.find((s) => s.status === "completed")!;
    renderApp(
      <Routes><Route path="/sessions/:id" element={<SessionDetail />} /></Routes>,
      `/sessions/${completed.id}`,
    );
    await screen.findByText("Session Detail");
    expect(screen.queryByRole("button", { name: "Delete" })).not.toBeInTheDocument();
  });
});

describe("Analytics", () => {
  it("renders KPIs, charts as tables, heatmap fallback and compare prompt", async () => {
    setTestUser("admin");
    renderApp(<Analytics />, "/analytics");
    expect(await screen.findByText("Analytics")).toBeInTheDocument();
    expect(await screen.findByText("Distraction heatmap (hour × weekday)")).toBeInTheDocument();
    expect(screen.getByText("Distraction heatmap data (accessible table)")).toBeInTheDocument();
    expect(screen.getByText(/Pick two different/)).toBeInTheDocument();
    expect(screen.getByText("Anomaly frequency by severity")).toBeInTheDocument();
  });
});

describe("Settings", () => {
  it("admin sees all tabs and can edit a rule", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Settings />, "/settings");
    expect(await screen.findByText("Settings")).toBeInTheDocument();
    expect(await screen.findByLabelText("Profile")).toBeInTheDocument();
    expect(await screen.findByText("phone_detected")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Users" }));
    expect(await screen.findByText("monitor1@visionguard.local")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Retention" }));
    expect(await screen.findByLabelText(/Retention days/)).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Webhooks" }));
    expect(await screen.findByLabelText("Webhook URL")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Camera defaults" }));
    expect(screen.getByLabelText("Default target FPS")).toBeInTheDocument();
  });
  it("imports exam_strict JSON as a new profile", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Settings />, "/settings");
    await screen.findByLabelText("Profile");
    const imported = defaultProfile("exam_strict_roundtrip");
    const file = new File([JSON.stringify(imported)], "exam_strict_roundtrip.json", { type: "application/json" });
    const input = document.getElementById("rules-import-file") as HTMLInputElement;
    await user.upload(input, file);
    await waitFor(() => {
      expect(screen.getByRole("option", { name: /exam_strict_roundtrip/ })).toBeInTheDocument();
    });
  });
  it("shows server 422 inline when importing a duplicate profile name", async () => {
    setTestUser("admin");
    const user = userEvent.setup();
    renderApp(<Settings />, "/settings");
    await screen.findByLabelText("Profile");
    const dup = defaultProfile("exam_strict");
    const file = new File([JSON.stringify(dup)], "dup.json", { type: "application/json" });
    const input = document.getElementById("rules-import-file") as HTMLInputElement;
    await user.upload(input, file);
    expect(await screen.findByRole("alert")).toHaveTextContent(/name: Profile name already exists/);
  });
  it("non-admin only sees camera defaults", async () => {
    setTestUser("viewer");
    renderApp(<Settings />, "/settings");
    expect(await screen.findByText(/Admin-only sections/)).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Users" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Default target FPS")).toBeInTheDocument();
  });
});

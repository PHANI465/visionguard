import { screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import App from "../App";
import { useAuthStore } from "../store/auth";
import { renderApp } from "../test/render";
import Release, { CASE_STUDY_URL } from "./Release";

afterEach(() => {
  useAuthStore.setState({ accessToken: null, refreshToken: null, user: null });
});

describe("Model releases page", () => {
  it("is public: the route renders without signing in", async () => {
    useAuthStore.setState({ accessToken: null, refreshToken: null, user: null });
    renderApp(<App />, "/release");
    expect(await screen.findByRole("heading", { level: 1, name: /Ship a model update/ })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /sign in/i })).not.toBeInTheDocument();
  });

  it("marks itself as the current page in the shared header", () => {
    renderApp(<Release />, "/release");
    const nav = screen.getByRole("navigation", { name: "Demo" });
    expect(within(nav).getByRole("link", { name: "Model releases" })).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "Try live" })).not.toHaveAttribute("aria-current");
  });

  it("walks through the release path in order and links the case study", () => {
    renderApp(<Release />, "/release");
    const path = screen.getByRole("heading", { name: "The path a release takes" }).parentElement as HTMLElement;
    const steps = within(path).getAllByRole("heading", { level: 3 }).map((h) => h.textContent);
    expect(steps).toEqual(["Compare", "Gate", "Activate", "Watch", "Roll back"]);
    expect(screen.getByRole("link", { name: "Read the case study" })).toHaveAttribute("href", CASE_STUDY_URL);
  });

  it("shows the drill as a timeline that ends in recovery", () => {
    renderApp(<Release />, "/release");
    const timeline = screen.getByRole("list", { name: "The rollback drill" });
    const items = within(timeline).getAllByRole("listitem");
    expect(items).toHaveLength(6);
    expect(items[0]).toHaveTextContent("0.0 s");
    expect(items[2]).toHaveTextContent("activated");
    expect(items[5]).toHaveTextContent("Recovered.");
  });

  it("labels every result with how it was measured and states the limits", () => {
    renderApp(<Release />, "/release");
    const results = screen.getByRole("heading", { name: "Measured, not claimed" }).nextElementSibling as HTMLElement;
    const rows = Array.from(results.children);
    expect(rows).toHaveLength(5);
    for (const row of rows) expect(row.textContent).toMatch(/fixture|measured|staging drill/);
    expect(within(results).getByText("62.3 s")).toBeInTheDocument();
    expect(screen.getByText(/never compared two trained models/)).toBeInTheDocument();
    expect(screen.getByText(/A session that is already running is not rescued/)).toBeInTheDocument();
  });
});

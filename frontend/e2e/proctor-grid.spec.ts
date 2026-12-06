import { expect, test } from "@playwright/test";
import {
  apiToken,
  c3Screenshot,
  expectNoSeriousA11y,
  importRulesRoundTrip,
  login,
  sampleVideo,
  sessionIdFromTile,
  framesProcessed,
  startBrowserSession,
  startFileSession,
  stopActiveSessions,
  tileForExam,
  waitForPeopleCount,
  waitForPhoneEpisodes,
} from "./helpers";

test.describe("proctor grid and C3 scenarios", () => {
  test.beforeEach(async ({ request }) => {
    await stopActiveSessions(request);
    await new Promise((r) => setTimeout(r, 2_000));
  });

  test("browser camera frames grow only on the owned session after reorder", async ({ page }) => {
    await login(page);
    await startBrowserSession(page, "E2E Webcam");
    const camTile = () => tileForExam(page, "E2E Webcam");
    await expect(camTile()).toBeVisible();
    await expect
      .poll(async () => framesProcessed(camTile()), { timeout: 180_000, intervals: [2_000] })
      .toBeGreaterThan(0);

    await startFileSession(page, { file: sampleVideo("phone.mp4"), examName: "E2E Phone Rank" });

    await expect
      .poll(async () => page.locator("article").first().getByRole("heading", { level: 3 }).textContent())
      .toBe("E2E Phone Rank", { timeout: 180_000 });

    const phoneTile = () => tileForExam(page, "E2E Phone Rank");
    const camFrames0 = await framesProcessed(camTile());
    const phoneFrames0 = await framesProcessed(phoneTile());

    await expect
      .poll(async () => framesProcessed(camTile()), { timeout: 120_000, intervals: [2_000] })
      .toBeGreaterThan(camFrames0);

    const camFrames1 = await framesProcessed(camTile());
    const phoneFrames1 = await framesProcessed(phoneTile());
    expect(camFrames1).toBeGreaterThan(camFrames0);
    expect(phoneFrames1).toBeGreaterThan(phoneFrames0);
  });

  test("ranks phone.mp4 first after HIGH, stable order, keyboard focus, axe", async ({ page }) => {
    await login(page);
    await expect(page.getByLabel("Proctor view (worst first)")).toBeChecked();
    await startFileSession(page, { file: sampleVideo("focused.mp4"), examName: "E2E Focused" });
    await startFileSession(page, { file: sampleVideo("phone.mp4"), examName: "E2E Phone" });

    const phoneTile = tileForExam(page, "E2E Phone");
    await expect(phoneTile).toBeVisible();
    await expect(phoneTile.getByRole("button", { name: /high/i }).first()).toBeVisible({ timeout: 300_000 });

    await expect
      .poll(async () => page.locator("article").first().getByRole("heading", { level: 3 }).textContent())
      .toBe("E2E Phone");

    const order1 = await page.locator("article h3").allTextContents();
    await page.waitForTimeout(5_500);
    const order2 = await page.locator("article h3").allTextContents();
    expect(order2).toEqual(order1);

    await c3Screenshot(page, "c3-grid-roster.png");
    await expectNoSeriousA11y(page, "proctor grid and roster");

    const grid = page.getByRole("toolbar", { name: "Session grid keyboard shortcuts" });
    await grid.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator("article")).toHaveCount(1);
    await c3Screenshot(page, "c3-focused-tile.png");
    await expectNoSeriousA11y(page, "focused tile");
    await page.keyboard.press("Escape");
    await expect(page.locator("article")).toHaveCount(2);
  });

  test("second_person.mp4 detail shows P1 and P2 with P2 near 24 s", async ({ page, request }) => {
    await login(page);
    await startFileSession(page, { file: sampleVideo("second_person.mp4"), examName: "E2E Second Person" });
    const tile = tileForExam(page, "E2E Second Person");
    await expect(tile).toBeVisible();
    const sessionId = await sessionIdFromTile(tile);
    const token = await apiToken(request);
    await waitForPeopleCount(request, sessionId, token, 2, 420_000);

    const peopleRes = await request.get(`/api/v1/sessions/${sessionId}/people`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    expect(peopleRes.ok()).toBeTruthy();
    const people = (await peopleRes.json()) as {
      people: { person_id: number; label: string }[];
      intervals: { person_id: number; state: string; start: string }[];
    };
    const sessionRes = await request.get(`/api/v1/sessions/${sessionId}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    const session = (await sessionRes.json()) as { started_at: string };
    const labels = people.people.map((p) => p.label).sort();
    expect(labels).toEqual(expect.arrayContaining(["P1", "P2"]));
    const p2 = people.people.find((p) => p.label === "P2") ?? people.people.find((p) => p.person_id === 2);
    expect(p2).toBeTruthy();
    const p2Start = people.intervals
      .filter((iv) => iv.person_id === p2!.person_id)
      .map((iv) => (Date.parse(iv.start) - Date.parse(session.started_at)) / 1000)
      .sort((a, b) => a - b)[0];
    expect(p2Start).toBeGreaterThanOrEqual(19);
    expect(p2Start).toBeLessThanOrEqual(29);

    const detailHref = await tile.getByRole("link", { name: "Details" }).getAttribute("href");
    await tile.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Session stopped")).toBeVisible();
    await page.goto(detailHref!);
    await expect(page.getByRole("heading", { name: "People" })).toBeVisible();
    const peopleSection = page.locator("section").filter({ has: page.getByRole("heading", { name: "People" }) });
    const totals = peopleSection.getByRole("table", { name: /Per-person presence/ });
    await expect(totals.locator("tbody tr")).toHaveCount(2);
    await expect(totals.locator("tbody")).toContainText("P1");
    await expect(totals.locator("tbody")).toContainText("P2");
    await c3Screenshot(page, "c3-people-section.png");
  });

  test("absent.mp4 shows one person, one departure, and a return", async ({ page, request }) => {
    await login(page);
    await startFileSession(page, { file: sampleVideo("absent.mp4"), examName: "E2E Absent" });
    const tile = tileForExam(page, "E2E Absent");
    const sessionId = await sessionIdFromTile(tile);
    const token = await apiToken(request);
    await waitForPeopleCount(request, sessionId, token, 1, 360_000);

    await expect
      .poll(
        async () => {
          const res = await request.get(`/api/v1/sessions/${sessionId}/people`, {
            headers: { Authorization: `Bearer ${token}` },
          });
          if (!res.ok()) return 0;
          const data = (await res.json()) as { people: { departures: number }[]; intervals: { state: string }[] };
          const departed = data.people[0]?.departures ?? 0;
          const hasReturn = data.intervals.some((iv) => iv.state === "present");
          return departed >= 1 && hasReturn ? 1 : 0;
        },
        { timeout: 360_000, intervals: [3_000] },
      )
      .toBe(1);

    const detailHref = await tile.getByRole("link", { name: "Details" }).getAttribute("href");
    await tile.getByRole("button", { name: "Stop" }).click();
    await page.goto(detailHref!);
    await expect(page.getByRole("heading", { name: "People" })).toBeVisible();
    const totalsRows = page
      .locator("section")
      .filter({ has: page.getByRole("heading", { name: "People" }) })
      .getByRole("table", { name: /Per-person presence/ })
      .locator("tbody tr");
    await expect(totalsRows).toHaveCount(1);
    await expect(totalsRows.first().locator("td").nth(4)).toHaveText("1");
    const depRows = page.getByRole("table", { name: /Departures returns/ }).locator("tbody tr");
    await expect(depRows).toHaveCount(1);
    await expect(depRows.first()).toContainText("Departure");
  });

  test("phone.mp4 has at least one phone episode with an interaction type", async ({ page, request }) => {
    await login(page);
    await startFileSession(page, { file: sampleVideo("phone.mp4"), examName: "E2E Phone People" });
    const tile = tileForExam(page, "E2E Phone People");
    const sessionId = await sessionIdFromTile(tile);
    const token = await apiToken(request);
    await waitForPhoneEpisodes(request, sessionId, token, 1, 420_000);

    const detailHref = await tile.getByRole("link", { name: "Details" }).getAttribute("href");
    await tile.getByRole("button", { name: "Stop" }).click();
    await page.goto(detailHref!);
    await expect(page.getByRole("heading", { name: "Phone episodes" })).toBeVisible();
    const row = page.getByRole("table", { name: /Phone use episodes/ }).locator("tbody tr").first();
    await expect(row).toBeVisible();
    const dominant = await row.locator("td").nth(4).textContent();
    expect(dominant?.trim().length).toBeGreaterThan(0);
    expect(dominant).not.toBe("—");
    await c3Screenshot(page, "c3-phone-episodes.png");
  });

  test("rules exam_strict download import round-trip creates a profile", async ({ page }) => {
    await login(page);
    const name = `e2e_strict_${Date.now()}`;
    await importRulesRoundTrip(page, name);
  });
});
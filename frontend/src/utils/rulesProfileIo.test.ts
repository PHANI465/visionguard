import { describe, expect, it, vi } from "vitest";
import { defaultProfile } from "../mocks/data";
import { ruleProfileSchema, zodFieldMessages } from "../types/api";
import { downloadProfileJson, readJsonFile } from "./rulesProfileIo";

describe("rulesProfileIo", () => {
  it("round-trips exam_strict through zod", () => {
    const profile = defaultProfile("exam_strict");
    const parsed = ruleProfileSchema.safeParse(profile);
    expect(parsed.success).toBe(true);
  });

  it("rejects invalid imports with field paths", () => {
    const bad = { ...defaultProfile("x"), rules: [] };
    const parsed = ruleProfileSchema.safeParse(bad);
    expect(parsed.success).toBe(false);
    if (!parsed.success) {
      expect(zodFieldMessages(parsed.error).some((m) => m.includes("rules"))).toBe(true);
    }
  });

  it("downloadProfileJson creates a named anchor click", () => {
    const click = vi.fn();
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const create = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock");
    const anchor = { click, href: "", download: "" } as unknown as HTMLAnchorElement;
    vi.spyOn(document, "createElement").mockReturnValue(anchor);
    vi.spyOn(document.body, "appendChild").mockImplementation((node) => node);
    vi.spyOn(document.body, "removeChild").mockImplementation((node) => node);

    downloadProfileJson(defaultProfile("exam_strict"));
    expect(click).toHaveBeenCalled();
    expect(anchor.download).toBe("exam_strict-rules.json");
    create.mockRestore();
    revoke.mockRestore();
  });

  it("readJsonFile parses uploaded JSON", async () => {
    const file = new File([JSON.stringify({ ok: 1 })], "rules.json", { type: "application/json" });
    await expect(readJsonFile(file)).resolves.toEqual({ ok: 1 });
  });
});
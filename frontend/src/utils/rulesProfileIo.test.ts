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

  it("downloadProfileJson creates a blob URL and triggers an anchor download", () => {
    const create = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock");
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const click = vi.fn();
    const anchor = { href: "", download: "", click } as unknown as HTMLAnchorElement;
    vi.spyOn(document, "createElement").mockReturnValue(anchor);
    downloadProfileJson(defaultProfile("exam_strict"));
    expect(create).toHaveBeenCalled();
    expect(anchor.href).toBe("blob:mock");
    expect(anchor.download).toBe("exam_strict-rules.json");
    expect(click).toHaveBeenCalled();
    expect(revoke).toHaveBeenCalledWith("blob:mock");
    create.mockRestore();
    revoke.mockRestore();
  });

  it("readJsonFile parses uploaded JSON", async () => {
    const file = new File([JSON.stringify({ ok: 1 })], "rules.json", { type: "application/json" });
    await expect(readJsonFile(file)).resolves.toEqual({ ok: 1 });
  });
});
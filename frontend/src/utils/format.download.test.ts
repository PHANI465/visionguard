import { describe, expect, it, vi } from "vitest";
import { downloadText } from "./format";

describe("downloadText", () => {
  it("creates a blob URL and triggers an anchor download", () => {
    const create = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:csv");
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const click = vi.fn();
    const anchor = { href: "", download: "", click } as unknown as HTMLAnchorElement;
    vi.spyOn(document, "createElement").mockReturnValue(anchor);
    downloadText("events.csv", "a,b\n1,2");
    expect(create).toHaveBeenCalled();
    expect(anchor.href).toBe("blob:csv");
    expect(anchor.download).toBe("events.csv");
    expect(click).toHaveBeenCalled();
    expect(revoke).toHaveBeenCalledWith("blob:csv");
    create.mockRestore();
    revoke.mockRestore();
  });
});
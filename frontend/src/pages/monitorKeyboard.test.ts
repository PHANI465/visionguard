import { describe, expect, it } from "vitest";
import { nextTileIndex } from "./monitorKeyboard";

describe("nextTileIndex", () => {
  it("moves within a 2-column grid", () => {
    expect(nextTileIndex("ArrowRight", 0, 4, 2)).toBe(1);
    expect(nextTileIndex("ArrowDown", 0, 4, 2)).toBe(2);
    expect(nextTileIndex("ArrowLeft", 1, 4, 2)).toBe(0);
  });
});
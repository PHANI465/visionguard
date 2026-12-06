import { describe, expect, it } from "vitest";
import { GRID_PREVIEW_FPS, previewUrl } from "./endpoints";

describe("previewUrl", () => {
  it("includes fps for grid tiles", () => {
    const url = previewUrl("sess-1", "tok", GRID_PREVIEW_FPS);
    expect(url).toContain("/sessions/sess-1/preview.mjpg");
    expect(url).toContain("fps=2");
    expect(url).toContain("token=tok");
  });

  it("omits fps when not set", () => {
    expect(previewUrl("s", "t")).not.toContain("fps=");
  });
});
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { FramingInfo, OverlayMessage } from "../types/api";
import { CameraGuidance, FramingBanner } from "./CameraGuidance";
import { drawFramingGuide } from "./OverlayCanvas";

function framing(phase: FramingInfo["phase"], failed: string[] = [], hold = 0): FramingInfo {
  const ids = ["face", "position", "distance", "shoulders", "hands"] as const;
  return {
    phase,
    checks: ids.map((id) => ({ id, ok: !failed.includes(id), required: id !== "hands" })),
    hold_progress: hold,
    zone: [0.25, 0.12, 0.75, 0.7],
    face_height: [0.12, 0.6],
  };
}

describe("CameraGuidance", () => {
  it("shows the camera setup step with the checklist before monitoring starts", () => {
    render(
      <CameraGuidance state="framing" message="Move closer to the camera." framing={framing("checking", ["distance", "hands"])} />,
    );
    expect(screen.getByRole("heading", { name: "Set up your camera" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Move closer to the camera.");
    const checks = screen.getByRole("list", { name: "Camera checks" });
    expect(checks).toHaveTextContent("Right distance from the camera");
    expect(checks).toHaveTextContent("optional, not yet");
    expect(screen.queryByRole("progressbar")).toBeNull(); // not ready yet
  });

  it("counts the hold up once every required check passes", () => {
    render(<CameraGuidance state="framing" message={null} framing={framing("checking", ["hands"], 0.6)} />);
    expect(screen.getByRole("progressbar", { name: "Camera setup hold" })).toHaveAttribute("aria-valuenow", "60");
  });

  it("asks for a readjust while monitoring continues", () => {
    render(
      <CameraGuidance
        state="running"
        message="You're out of the camera range: please readjust. Move back from the camera a little."
        framing={framing("readjust", ["distance"])}
      />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Please readjust");
    expect(screen.getByRole("alert")).toHaveTextContent("Monitoring continues");
  });

  it("says monitoring is paused when the camera moved", () => {
    render(
      <CameraGuidance
        state="framing"
        message="The camera moved, so monitoring is paused. Put it back where it was."
        framing={framing("moved")}
      />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Monitoring paused");
  });

  it("falls back to the message when the server sends no framing details", () => {
    render(<CameraGuidance state="framing" message="The camera moved, so monitoring is paused." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Monitoring paused");
  });

  it("shows advice while running as a quiet tip", () => {
    render(
      <CameraGuidance
        state="running"
        message="For the best results, tilt the camera down so your hands and desk show."
        framing={framing("ok", ["hands"])}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("hands and desk");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("renders nothing without a message or after the session ends", () => {
    const { container, rerender } = render(<CameraGuidance state="running" message={null} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<CameraGuidance state="stopped" message="Browser idle for more than 60 seconds" />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("FramingBanner", () => {
  it("puts the instruction over the video during setup and hides once monitoring", () => {
    const { container, rerender } = render(
      <FramingBanner framing={framing("checking", ["position"])} message="Turn the camera a little to your left." />,
    );
    expect(container).toHaveTextContent("Turn the camera a little to your left.");
    rerender(<FramingBanner framing={framing("checking", ["hands"], 0.5)} message={null} />);
    expect(container).toHaveTextContent("Hold still");
    rerender(<FramingBanner framing={framing("ok")} message={null} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("drawFramingGuide", () => {
  const overlay = {
    type: "overlay",
    width: 640,
    height: 360,
    persons: [],
    objects: [],
    face: { bbox: [0.05, 0.3, 0.15, 0.5] },
  } as unknown as OverlayMessage;

  function ctx() {
    const fills: string[] = [];
    const c = {
      fills,
      save: vi.fn(),
      restore: vi.fn(),
      setLineDash: vi.fn(),
      strokeRect: vi.fn(),
      beginPath: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(() => fills.push(String(c.fillStyle))),
      stroke: vi.fn(),
      roundRect: vi.fn(),
      fillText: vi.fn(),
      measureText: () => ({ width: 40 }),
      fillStyle: "",
    };
    return c as unknown as CanvasRenderingContext2D & { fills: string[] } & Record<string, ReturnType<typeof vi.fn>>;
  }

  it("draws the range box and an amber dot for a face outside it", () => {
    const c = ctx();
    drawFramingGuide(c, overlay, framing("checking", ["position"]), 640, 360);
    expect(c.strokeRect).toHaveBeenCalledWith(160, expect.closeTo(43.2, 1), 320, expect.closeTo(208.8, 1));
    expect(c.arc).toHaveBeenCalledWith(64, 144, 7, 0, Math.PI * 2);
    expect(c.fills[0]).toBe("#f59e0b"); // the dot
  });

  it("draws nothing once monitoring is ok", () => {
    const c = ctx();
    drawFramingGuide(c, overlay, framing("ok"), 640, 360);
    expect(c.strokeRect).not.toHaveBeenCalled();
  });
});

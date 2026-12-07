import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CameraGuidance } from "./CameraGuidance";

describe("CameraGuidance", () => {
  it("shows the start check as a blocking alert", () => {
    render(<CameraGuidance state="framing" message="Move closer to the camera." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Camera check");
    expect(screen.getByRole("alert")).toHaveTextContent("Move closer to the camera.");
  });

  it("says monitoring is paused when the camera moved", () => {
    render(<CameraGuidance state="framing" message="The camera moved, so monitoring is paused. Put it back where it was." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Monitoring paused");
  });

  it("shows advice while running as a quiet tip", () => {
    render(<CameraGuidance state="running" message="For the best results, tilt the camera down so your hands and desk show." />);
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

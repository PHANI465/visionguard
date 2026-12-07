import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SoundChip } from "./SoundChip";

describe("SoundChip", () => {
  it("shows what is heard and how loud", () => {
    render(<SoundChip audio={{ level_db: -31.6, label: "speech", speech: true }} />);
    expect(screen.getByLabelText("Sound: speech · -32 dB")).toHaveTextContent("speech");
  });

  it("calls silence quiet", () => {
    render(<SoundChip audio={{ level_db: -70, label: "quiet", speech: false }} />);
    expect(screen.getByText("Quiet")).toBeInTheDocument();
  });

  it("says when sound has not arrived or the microphone is blocked", () => {
    const { rerender } = render(<SoundChip audio={null} />);
    expect(screen.getByText(/Waiting for sound/)).toBeInTheDocument();
    rerender(<SoundChip audio={null} blocked />);
    expect(screen.getByText(/Microphone blocked/)).toBeInTheDocument();
  });
});

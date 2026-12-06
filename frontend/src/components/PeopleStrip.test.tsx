import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PeopleStrip, SubjectMismatchBanner } from "./PeopleStrip";

describe("PeopleStrip", () => {
  it("renders a chip per tracked person with state and phone", () => {
    render(
      <PeopleStrip
        persons={[
          {
            person_id: 1,
            seat: 1,
            state: "present",
            phone: "texting",
            keypoints: [],
            bbox: [0, 0, 1, 1],
          },
          {
            person_id: 2,
            seat: 2,
            state: "away",
            phone: "none",
            posture: "standing",
            keypoints: [],
            bbox: [0, 0, 1, 1],
          },
        ]}
      />,
    );
    expect(screen.getByText(/P1/)).toBeInTheDocument();
    expect(screen.getByText(/texting/)).toBeInTheDocument();
    expect(screen.getByText(/P2 · seat 2/)).toBeInTheDocument();
    expect(screen.getByText(/away/)).toBeInTheDocument();
    expect(screen.getByText(/standing/)).toBeInTheDocument();
  });

  it("subject mismatch banner calls acknowledge", async () => {
    const user = userEvent.setup();
    const ack = vi.fn();
    render(<SubjectMismatchBanner personId={2} onAcknowledge={ack} />);
    await user.click(screen.getByRole("button", { name: "Acknowledge" }));
    expect(ack).toHaveBeenCalled();
  });
});
import type { CSSProperties, ReactNode } from "react";

/** The logo: framing-guide corners around a tracked head point. */
export function BrandMark({ className = "h-7 w-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true" fill="none">
      <path d="M3 11V3h8M21 3h8v8M29 21v8h-8M11 29H3v-8" stroke="currentColor" strokeWidth="3" strokeLinecap="square" />
      <circle cx="16" cy="13" r="3.5" fill="var(--color-track)" />
      <path d="M9.5 24c1.6-3.6 4-5.2 6.5-5.2s4.9 1.6 6.5 5.2" stroke="var(--color-track)" strokeWidth="2.5" strokeLinecap="round" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <span className="flex items-center gap-2 text-ink dark:text-slate-50">
      <BrandMark />
      <span className="display text-lg">VisionGuard</span>
    </span>
  );
}

/** Corner marks like the camera-setup framing guide, laid over a frame. */
export function FrameCorners() {
  const corner = "absolute h-6 w-6 border-track/80 sm:h-9 sm:w-9";
  return (
    <div aria-hidden="true" className="pointer-events-none absolute inset-3 sm:inset-5">
      <span className={`${corner} left-0 top-0 border-l-2 border-t-2`} />
      <span className={`${corner} right-0 top-0 border-r-2 border-t-2`} />
      <span className={`${corner} bottom-0 left-0 border-b-2 border-l-2`} />
      <span className={`${corner} bottom-0 right-0 border-b-2 border-r-2`} />
    </div>
  );
}

// A seated person, one hand raised to the ear: what the tracker draws over a real frame.
const JOINTS: Record<string, readonly [number, number]> = {
  nose: [80, 28],
  leftEye: [77, 25.5],
  rightEye: [83, 25.5],
  leftShoulder: [68, 42],
  rightShoulder: [92, 42],
  leftElbow: [63, 56],
  rightElbow: [100, 51],
  leftWrist: [75, 64],
  rightWrist: [88.5, 29],
  leftHip: [72, 70],
  rightHip: [88, 70],
};
const BONES: readonly (readonly [string, string])[] = [
  ["leftShoulder", "rightShoulder"],
  ["leftShoulder", "leftElbow"],
  ["leftElbow", "leftWrist"],
  ["rightShoulder", "rightElbow"],
  ["rightElbow", "rightWrist"],
  ["leftShoulder", "leftHip"],
  ["rightShoulder", "rightHip"],
];

function Tag({ x, y, children, tone }: { x: number; y: number; children: ReactNode; tone: "track" | "cue" }) {
  const width = String(children).length * 1.78 + 5;
  return (
    <g className="vf-tag">
      <rect x={x} y={y} width={width} height="5.4" rx="1" fill={tone === "cue" ? "var(--color-cue)" : "var(--color-track)"} />
      <text x={x + 2.5} y={y + 3.8} fontSize="3" fontWeight="600" fill="var(--color-finder)">
        {children}
      </text>
    </g>
  );
}

/** The idle viewfinder: a drawn subject with landmarks and the labels VisionGuard would give it. */
export function TrackedFigure({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 160 90" className={className} role="img" aria-label="Illustration: a seated person tracked with body landmarks, labelled upright with a phone-to-ear pose">
      <circle cx="80" cy="27" r="8" fill="none" stroke="#2A3A58" strokeWidth="1" />
      <line x1="26" y1="70" x2="134" y2="70" stroke="#2A3A58" strokeWidth="1.2" />
      <g stroke="var(--color-track)" strokeWidth="0.9" strokeLinecap="round" className="vf-bones">
        {BONES.map(([a, b]) => {
          const [x1, y1] = JOINTS[a] ?? [0, 0];
          const [x2, y2] = JOINTS[b] ?? [0, 0];
          return <line key={`${a}-${b}`} x1={x1} y1={y1} x2={x2} y2={y2} />;
        })}
      </g>
      <g fill="var(--color-track)">
        {Object.entries(JOINTS).map(([name, [x, y]], i) => (
          <circle key={name} cx={x} cy={y} r="1.3" className="vf-dot" style={{ "--i": i } as CSSProperties} />
        ))}
      </g>
      <circle cx="88.5" cy="29" r="4.2" fill="none" stroke="var(--color-cue)" strokeWidth="0.7" className="vf-tag" />
      <Tag x={96} y={19} tone="cue">phone-to-ear pose</Tag>
      <Tag x={44} y={38} tone="track">upright</Tag>
    </svg>
  );
}

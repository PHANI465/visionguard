import { Mic, MicOff } from "lucide-react";
import type { OverlayMessage } from "../types/api";

type Audio = NonNullable<OverlayMessage["audio"]>;

/** What the microphone hears, over the live video (sessions with sound monitoring). */
export function SoundChip({ audio, blocked = false }: { audio: Audio | null; blocked?: boolean }) {
  if (blocked) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold bg-slate-800/80 text-white" title="Allow the microphone to monitor sound">
        <MicOff aria-hidden className="h-3 w-3" /> Microphone blocked
      </span>
    );
  }
  if (!audio) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold bg-slate-800/80 text-slate-200">
        <Mic aria-hidden className="h-3 w-3" /> Waiting for sound
      </span>
    );
  }
  const quiet = audio.label === "quiet" || audio.label === "none";
  const level = audio.level_db != null ? ` · ${Math.round(audio.level_db)} dB` : "";
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold text-white ${quiet ? "bg-slate-800/80" : "bg-amber-800"}`}
      aria-label={`Sound: ${audio.label}${level}`}
    >
      <Mic aria-hidden className="h-3 w-3" />
      <span>{quiet ? "Quiet" : audio.label}</span>
      <span className="tnum opacity-80">{level}</span>
    </span>
  );
}

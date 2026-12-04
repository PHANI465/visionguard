import * as Dialog from "@radix-ui/react-dialog";
import { Keyboard } from "lucide-react";

export const GRID_SHORTCUTS: readonly (readonly [string, string])[] = [
  ["Arrow keys", "Move between tiles"],
  ["Enter", "Focus the selected tile"],
  ["Esc", "Return to the grid from a focused tile"],
  ["p", "Pin or unpin the selected tile"],
];

export function KeyboardHelp() {
  return (
    <Dialog.Root>
      <Dialog.Trigger asChild>
        <button type="button" className="btn-secondary">
          <Keyboard size={16} aria-hidden="true" /> Keyboard help
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/50" />
        <Dialog.Content className="card fixed left-1/2 top-1/2 w-full max-w-md -translate-x-1/2 -translate-y-1/2 p-5">
          <Dialog.Title className="text-lg font-semibold">Grid keyboard shortcuts</Dialog.Title>
          <Dialog.Description className="text-sm text-slate-600 dark:text-slate-300">
            Click a tile so the grid has focus, then use these keys.
          </Dialog.Description>
          <dl className="mt-3 space-y-2 text-sm">
            {GRID_SHORTCUTS.map(([key, text]) => (
              <div key={key} className="flex gap-3">
                <dt className="w-28 shrink-0 font-semibold">
                  <kbd className="rounded border px-1">{key}</kbd>
                </dt>
                <dd>{text}</dd>
              </div>
            ))}
          </dl>
          <Dialog.Close className="btn mt-4">Close</Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
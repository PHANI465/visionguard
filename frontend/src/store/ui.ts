import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

export type Theme = "light" | "dark";
interface UiState {
  theme: Theme;
  toggleTheme: () => void;
  setTheme: (t: Theme) => void;
  toasts: { id: number; message: string; kind: "success" | "error" | "info" }[];
  toast: (message: string, kind?: "success" | "error" | "info") => void;
  dismissToast: (id: number) => void;
}
let nextId = 1;
export const useUiStore = create<UiState>()(
  persist(
    (set, get) => ({
      theme:
        typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light",
      toggleTheme: () => set({ theme: get().theme === "dark" ? "light" : "dark" }),
      setTheme: (theme) => set({ theme }),
      toasts: [],
      toast: (message, kind = "success") => {
        const id = nextId++;
        set({ toasts: [...get().toasts, { id, message, kind }] });
        setTimeout(() => get().dismissToast(id), 4500);
      },
      dismissToast: (id) => set({ toasts: get().toasts.filter((t) => t.id !== id) }),
    }),
    { name: "vg-ui", partialize: (s) => ({ theme: s.theme }) as UiState },
  ),
);

interface ProctorPrefs {
  pinned: string[];
  togglePin: (id: string) => void;
  alertSound: boolean;
  setAlertSound: (on: boolean) => void;
}
export const useProctorPrefs = create<ProctorPrefs>()(
  persist(
    (set, get) => ({
      pinned: [],
      togglePin: (id) =>
        set({ pinned: get().pinned.includes(id) ? get().pinned.filter((p) => p !== id) : [...get().pinned, id] }),
      alertSound: false,
      setAlertSound: (alertSound) => set({ alertSound }),
    }),
    { name: "vg-proctor" },
  ),
);

interface CameraOwner {
  sessionId: string | null;
  claim: (id: string) => void;
  release: () => void;
}
export const useCameraOwner = create<CameraOwner>()(
  persist(
    (set) => ({
      sessionId: null,
      claim: (sessionId) => set({ sessionId }),
      release: () => set({ sessionId: null }),
    }),
    { name: "vg-camera-owner", storage: createJSONStorage(() => sessionStorage) },
  ),
);

interface CameraDefaults {
  sourceType: string;
  targetFps: number;
  rulesProfile: string;
  set: (p: Partial<CameraDefaults>) => void;
}
export const useCameraDefaults = create<CameraDefaults>()(
  persist(
    (set, get) => ({
      sourceType: "browser",
      targetFps: 5,
      rulesProfile: "exam_strict",
      set: (p) => set({ ...get(), ...p }),
    }),
    { name: "vg-camera-defaults" },
  ),
);

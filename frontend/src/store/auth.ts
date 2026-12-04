import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { Role, User } from "../types/api";

interface AuthState {
  accessToken: string | null;
  refreshToken: string | null;
  user: User | null;
  setTokens: (access: string, refresh: string) => void;
  setUser: (user: User | null) => void;
  logout: () => void;
  hasRole: (min: Role) => boolean;
}
const rank: Record<Role, number> = { viewer: 0, monitor: 1, admin: 2 };
export const useAuthStore = create<AuthState>()(
  persist(
    (set, get) => ({
      accessToken: null,
      refreshToken: null,
      user: null,
      setTokens: (accessToken, refreshToken) => set({ accessToken, refreshToken }),
      setUser: (user) => set({ user }),
      logout: () => set({ accessToken: null, refreshToken: null, user: null }),
      hasRole: (min) => {
        const u = get().user;
        return u ? rank[u.role] >= rank[min] : false;
      },
    }),
    { name: "vg-auth" },
  ),
);
export function roleAtLeast(role: Role | undefined, min: Role): boolean {
  return role ? rank[role] >= rank[min] : false;
}

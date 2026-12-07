/** The public demo build (`npm run build:demo`): the MSW mock backend with sample data. */
export function isDemoMode(): boolean {
  return import.meta.env.VITE_USE_MOCKS === "true";
}

export const REPO_URL = "https://github.com/PHANI465/visionguard";

export const DEMO_CREDENTIALS = { username: "admin", password: "admin-password-123" } as const;

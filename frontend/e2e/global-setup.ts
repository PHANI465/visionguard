import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { E2E_PASSWORD, E2E_USER } from "./helpers";

const apiBase = process.env.E2E_API_URL ?? "http://127.0.0.1:8000";

async function ensureE2eAdmin(): Promise<void> {
  const config = (await fetch(`${apiBase}/api/v1/auth/config`).then((r) => r.json())) as {
    needs_admin?: boolean;
  };
  if (!config.needs_admin) return;
  const res = await fetch(`${apiBase}/api/v1/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      username: E2E_USER,
      email: `${E2E_USER}@visionguard.local`,
      password: E2E_PASSWORD,
    }),
  });
  if (!res.ok && res.status !== 409) {
    throw new Error(`E2E admin bootstrap failed (${res.status}): ${await res.text()}`);
  }
}

function ensureFakeCameraY4m(): void {
  const e2eDir = join(process.cwd(), "e2e");
  const out = join(e2eDir, ".tmp", "fake-camera.y4m");
  if (existsSync(out)) return;
  const repoRoot = join(process.cwd(), "..");
  const python =
    process.platform === "win32"
      ? join(repoRoot, ".venv", "Scripts", "python.exe")
      : join(repoRoot, ".venv", "bin", "python");
  const clip = join(repoRoot, "data", "sample_videos", "focused.mp4");
  execFileSync(python, [join(e2eDir, "make-y4m.py"), out, clip], { stdio: "inherit" });
}

export default async function globalSetup(): Promise<void> {
  await ensureE2eAdmin();
  ensureFakeCameraY4m();
}

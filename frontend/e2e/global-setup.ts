import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";

export default function globalSetup(): void {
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

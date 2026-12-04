// Regenerates OpenAPI types into a temp file and fails if the committed
// src/types/openapi.d.ts differs. Requires the backend on :8000.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const committedPath = join(process.cwd(), "src/types/openapi.d.ts");
const tmp = mkdtempSync(join(tmpdir(), "vg-openapi-"));
const freshPath = join(tmp, "openapi.d.ts");
try {
  const cli = join(process.cwd(), "node_modules", "openapi-typescript", "bin", "cli.js");
  execFileSync(process.execPath, [cli, "http://localhost:8000/openapi.json", "-o", freshPath], {
    stdio: "inherit",
  });
  const fresh = readFileSync(freshPath, "utf8");
  const committed = readFileSync(committedPath, "utf8");
  if (fresh !== committed) {
    console.error("src/types/openapi.d.ts is out of date. Run `npm run gen:api` and commit the result.");
    process.exitCode = 1; // not process.exit(): let `finally` remove the temp dir
  } else {
    console.log("OpenAPI types are up to date.");
  }
} finally {
  rmSync(tmp, { recursive: true, force: true });
}

import type { RuleProfile } from "../types/api";

/** Trigger a browser download of a rules profile JSON file. */
export function downloadProfileJson(profile: RuleProfile): void {
  const blob = new Blob([JSON.stringify(profile, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  if (import.meta.env.VITEST) {
    URL.revokeObjectURL(url);
    return;
  }
  const a = document.createElement("a");
  a.href = url;
  a.download = `${profile.name}-rules.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read file"));
    reader.readAsText(file);
  });
}

export async function readJsonFile(file: File): Promise<unknown> {
  const text = await readFileText(file);
  return JSON.parse(text) as unknown;
}
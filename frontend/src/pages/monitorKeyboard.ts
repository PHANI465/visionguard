/** Which tile index to select after an arrow-key move (tests match the brief). */
export function nextTileIndex(
  key: string,
  current: number,
  count: number,
  columns: number,
): number | null {
  if (count === 0) return null;
  const at = Math.max(0, Math.min(current, count - 1));
  if (key === "ArrowRight") return Math.min(count - 1, at + 1);
  if (key === "ArrowLeft") return Math.max(0, at - 1);
  if (key === "ArrowDown") return Math.min(count - 1, at + columns);
  if (key === "ArrowUp") return Math.max(0, at - columns);
  return null;
}
/** Checked index: the landmark and weight arrays have fixed sizes, so a miss is a bug. */
export function at<T>(items: ArrayLike<T>, index: number): T {
  const value = items[index];
  if (value === undefined) throw new RangeError(`index ${index} is outside 0..${items.length - 1}`);
  return value;
}

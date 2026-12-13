/** Smooth ACES-inspired warm filmic tone curve so bright metallic catchlights roll off naturally without clipping. */
export function filmic(x: number): number {
  const v = Math.max(0, x);
  return (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
}

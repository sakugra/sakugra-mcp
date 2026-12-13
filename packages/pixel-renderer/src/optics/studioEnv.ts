import { clamp01, type Vec3 } from '@sakugra/contracts';

/** Warm watchmaker studio environment dome reflection (warm softbox key, cool window card, mahogany bench horizon). */
export function sampleWatchStudioEnv(rx: number, ry: number, rz: number, flash: number): Vec3 {
  // Base warm espresso-velvet room gradient from bench (-y) to velvet ceiling (+y).
  const up01 = clamp01(ry * 0.5 + 0.5);
  let r = 0.08 + 0.10 * (1 - up01);
  let g = 0.065 + 0.075 * (1 - up01);
  let b = 0.055 + 0.055 * (1 - up01);

  // Primary warm overhead rectangular desk-lamp softbox (upper-left).
  const box1 = clamp01(1 - Math.abs(rx + 0.42) * 1.65) * clamp01(1 - Math.abs(ry - 0.52) * 1.85) * clamp01(rz * 0.7 + 0.65);
  const b1 = box1 * box1 * (1.85 + 0.55 * flash);
  r += b1 * 1.04;
  g += b1 * 0.91;
  b += b1 * 0.72;

  // Secondary soft daylight north-window strip (right side, cool silver-champagne).
  const box2 = clamp01(1 - Math.abs(rx - 0.64) * 2.1) * clamp01(1 - Math.abs(ry - 0.14) * 1.55);
  const b2 = box2 * box2 * 0.95;
  r += b2 * 0.80;
  g += b2 * 0.87;
  b += b2 * 0.98;

  // Crisp studio rim catchlight ring around glancing angles.
  const rimBand = clamp01(1 - Math.abs(ry + 0.34) * 3.4) * clamp01(1 - Math.abs(rx - 0.15) * 1.1);
  r += rimBand * 0.38;
  g += rimBand * 0.30;
  b += rimBand * 0.21;

  return [r, g, b];
}

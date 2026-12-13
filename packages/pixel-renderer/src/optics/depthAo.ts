import { clamp, clamp01 } from '@sakugra/contracts';

/** Scratch output of {@link sampleDepthAo}; reuse one instance across pixels. */
export interface DepthAoResult {
  ao: number;
  castShadow: number;
  bevelBoost: number;
  gradX: number;
  gradY: number;
  /** Multiplier for the anglage chamfer normal tilt: `nx += gradX * bevelScale`. */
  bevelScale: number;
}

export const newDepthAoResult = (): DepthAoResult => ({ ao: 1, castShadow: 1, bevelBoost: 0, gradX: 0, gradY: 0, bevelScale: 0 });

export interface DepthAoKernel {
  readonly aoR1: number;
  readonly aoR2: number;
  readonly shStepX: number;
  readonly shStepY: number;
  /** Eight tap offsets `[dx, dy]` flattened: four cardinal (ring 1) then four diagonal (ring 2). */
  readonly taps: Int32Array;
}

/** Pre-scaled 8-direction offsets for depth-buffer contact AO + anglage edge detection. */
export function depthAoKernel(width: number): DepthAoKernel {
  const pxScale = Math.max(0.25, width / 1080);
  const aoR1 = Math.max(1, Math.round(3 * pxScale));
  const aoR2 = Math.max(2, Math.round(8 * pxScale));
  const shStepX = -Math.max(1, Math.round(3.2 * pxScale));
  const shStepY = -Math.max(1, Math.round(3.2 * pxScale));
  const taps = Int32Array.of(aoR1, 0, -aoR1, 0, 0, aoR1, 0, -aoR1, aoR2, aoR2, -aoR2, aoR2, aoR2, -aoR2, -aoR2, -aoR2);
  return { aoR1, aoR2, shStepX, shStepY, taps };
}

/**
 * Depth-buffer screen-space contact AO, directional key-light cast shadow, and hand-beveled anglage edge detection.
 * Writes into `out`; allocation-free.
 */
export function sampleDepthAo(
  out: DepthAoResult, k: DepthAoKernel, depth: Float32Array, diffuseRgba: Uint8Array | Uint8ClampedArray,
  width: number, height: number, x: number, y: number,
): void {
  const i = y * width + x;
  const d0 = depth[i];
  const aoR1 = k.aoR1;
  const taps = k.taps;
  let occ = 0;
  let gradX = 0;
  let gradY = 0;
  let bevelBoost = 0;
  // 8-tap two-ring contact occlusion (parts closer to camera have smaller linear depth).
  for (let t = 0; t < 8; t++) {
    const tx = taps[t * 2];
    const ty = taps[t * 2 + 1];
    const sx = clamp(x + tx, 0, width - 1);
    const sy = clamp(y + ty, 0, height - 1);
    const si = sy * width + sx;
    if (!diffuseRgba[si * 4 + 3]) {
      if (t < 4) {
        gradX -= tx / aoR1;
        gradY += ty / aoR1;
        bevelBoost += 0.25;
      }
      continue;
    }
    const dd = d0 - depth[si]; // positive when neighbor sits IN FRONT of this pixel
    if (dd > 0.008 && dd < 0.72) occ += clamp01((dd - 0.008) / 0.24) * (t < 4 ? 0.22 : 0.13);
    if (t < 4 && Math.abs(dd) > 0.015) {
      const sgn = dd < 0 ? 1 : -0.3;
      gradX -= (tx / aoR1) * sgn;
      gradY += (ty / aoR1) * sgn;
      if (dd < -0.015) bevelBoost += 0.28;
    }
  }
  out.ao = clamp(1 - occ * 0.78, 0.34, 1);

  // Soft 5-step directional cast shadow along upper-left key light so balance wheel & cage shadow the gears.
  let shHit = 0;
  for (let step = 1; step <= 5; step++) {
    const sx = clamp(x + k.shStepX * step, 0, width - 1);
    const sy = clamp(y + k.shStepY * step, 0, height - 1);
    const si = sy * width + sx;
    if (!diffuseRgba[si * 4 + 3]) continue;
    const dd = d0 - depth[si];
    if (dd > 0.045 && dd < 0.85) {
      shHit = Math.max(shHit, clamp01((dd - 0.045) / 0.16) * (1 - step * 0.11));
    }
  }
  out.castShadow = 1 - shHit * 0.56;
  out.bevelBoost = bevelBoost;
  out.gradX = gradX;
  out.gradY = gradY;
  out.bevelScale = Math.min(0.42, bevelBoost * 0.22);
}

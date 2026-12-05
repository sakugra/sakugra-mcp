/**
 * Cell-level checks that mirror what the gates measure on a sheet, so a defect can be found
 * on one CellResult before anything is exported. They only read; nothing here changes a pixel.
 */
import { LIGHT_SWEEP } from '@sakugra/contracts';
import { KIND, TRANSPARENT } from './kinds.ts';
import type { CellResult } from './render.ts';

/**
 * Gate 7's light sweep on one cell: the number of (texel, angle) pairs where an interior texel
 * with at least 3 participating 8-neighbours is lit or shadowed alone. Opaque texels with the
 * neutral normal (128, 128, 255) and transparent texels do not take part.
 */
export function confettiIslands(c: CellResult): number {
  const W = c.w, H = c.h;
  const lit = new Int8Array(W * H);
  const norm = 1 / Math.sqrt(1 + LIGHT_SWEEP.light_z * LIGHT_SWEEP.light_z);
  let islands = 0;
  for (let ang = 0; ang < LIGHT_SWEEP.angles; ang++) {
    const lx = LIGHT_SWEEP.cos[ang] * norm, ly = LIGHT_SWEEP.cos[(ang + 12) % 16] * norm, lz = LIGHT_SWEEP.light_z * norm;
    for (let k = 0; k < W * H; k++) {
      const r = c.normal[k * 3], g = c.normal[k * 3 + 1], b = c.normal[k * 3 + 2];
      if (c.index[k] === TRANSPARENT || (r === 128 && g === 128 && b === 255)) lit[k] = -1;
      else lit[k] = (r / 127.5 - 1) * lx + (g / 127.5 - 1) * ly + (b / 127.5 - 1) * lz > LIGHT_SWEEP.lit_threshold ? 1 : 0;
    }
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const s = lit[y * W + x];
        if (s < 0) continue;
        let peers = 0, same = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const q = lit[(y + dy) * W + x + dx];
            if (q < 0) continue;
            peers++;
            if (q === s) same++;
          }
        }
        if (peers >= 3 && same === 0) islands++;
      }
    }
  }
  return islands;
}

/** Gate 7's per-texel normal rules on one cell: [not unit length (off by more than 0.03), facing away (B < 128)]. */
export function normalProblems(c: CellResult): [number, number] {
  let unit = 0, hemi = 0;
  for (let k = 0; k < c.w * c.h; k++) {
    if (c.index[k] === TRANSPARENT) continue;
    const x = c.normal[k * 3] / 127.5 - 1, y = c.normal[k * 3 + 1] / 127.5 - 1, z = c.normal[k * 3 + 2] / 127.5 - 1;
    if (Math.abs(Math.sqrt(x * x + y * y + z * z) - 1) > 0.03) unit++;
    if (c.normal[k * 3 + 2] < 128) hemi++;
  }
  return [unit, hemi];
}

/**
 * Gate 3's rules on one cell: [1-texel colour islands that are not stroke texels, opaque texels
 * (diffuse or emission) in the 1 px cell border].
 */
export function orphanTexels(c: CellResult): [number, number] {
  const W = c.w, H = c.h;
  let orphans = 0, border = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const k = y * W + x;
      const edge = x === 0 || y === 0 || x === W - 1 || y === H - 1;
      if (edge && c.emission[k] !== TRANSPARENT) border++;
      const i = c.index[k];
      if (i === TRANSPARENT) continue;
      if (edge) border++;
      if (c.kind[k] === KIND.stroke || c.kind[k] === KIND.glow_stroke) continue;
      let same = false;
      for (let dy = -1; dy <= 1 && !same; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if ((!dx && !dy) || x + dx < 0 || x + dx >= W || y + dy < 0 || y + dy >= H) continue;
          if (c.index[k + dy * W + dx] === i) {
            same = true;
            break;
          }
        }
      }
      if (!same) orphans++;
    }
  }
  return [orphans, border];
}

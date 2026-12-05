/**
 * Texel projection law (ARCHITECTURE.md 3.1). World: right-handed metres, +Y up, the
 * character faces +Z at rest, +X is the character's left. Texel space: origin top-left,
 * +x right, +y down, pixel centres at (px + 0.5, py + 0.5). The exact symmetry line is
 * X_0 = W / 2 and the continuous ground line is ground_y_px + 1.
 */
import { DEG2RAD, SQRT1_2, cos, sin, type Vec3 } from './detMath.ts';
import { DIRS_8, METRES_PER_TEXEL_96, type CameraSpec, type Dir } from './schemas.ts';

// Exact direction cosines for the 8 yaws (no trig evaluation, no drift between runtimes).
const DIR_COS = [1, SQRT1_2, 0, -SQRT1_2, -1, -SQRT1_2, 0, SQRT1_2];
const DIR_SIN = [0, SQRT1_2, 1, SQRT1_2, 0, -SQRT1_2, -1, -SQRT1_2];

export function dirIndex(d: Dir | number): number {
  if (typeof d === 'number') return d;
  const i = DIRS_8.indexOf(d);
  if (i < 0) throw new Error(`unknown direction ${d}`);
  return i;
}

/** Standard cell cameras. 96 and 160 are locked by the game; the smaller tiers keep the same pivot rule. */
const STANDARD: Record<string, { origin: [number, number]; ground: number }> = {
  '96x96': { origin: [48, 78], ground: 79 },
  '160x160': { origin: [80, 110], ground: 111 },
  '80x80': { origin: [40, 66], ground: 67 },
  '64x64': { origin: [32, 54], ground: 55 },
  '48x48': { origin: [24, 39], ground: 40 },
};

export function standardCamera(cell_w: number, cell_h: number = cell_w, metres_per_texel: number = METRES_PER_TEXEL_96): CameraSpec {
  const s = STANDARD[`${cell_w}x${cell_h}`];
  if (!s) throw new Error(`no standard camera for ${cell_w}x${cell_h}`);
  return { cell_w, cell_h, origin_px: [s.origin[0], s.origin[1]], ground_y_px: s.ground, metres_per_texel, phi_deg: 0 };
}

export interface CameraBasis {
  /** World-space unit vectors: screen right, screen up, and toward the viewer. */
  right: Vec3;
  up: Vec3;
  toward: Vec3;
}

export function cameraBasis(cam: CameraSpec, dir: Dir | number): CameraBasis {
  const i = dirIndex(dir);
  const c = DIR_COS[i];
  const s = DIR_SIN[i];
  const right: Vec3 = [c, 0, s];
  if (cam.phi_deg === 0) return { right, up: [0, 1, 0], toward: [-s, 0, c] };
  const cp = cos(cam.phi_deg * DEG2RAD);
  const sp = sin(cam.phi_deg * DEG2RAD);
  return { right, up: [s * sp, cp, -c * sp], toward: [-s * cp, sp, c * cp] };
}

/** Project a world point to continuous texel coordinates [x, y, depth]; depth is in texels, larger = nearer. */
export function projectPoint(cam: CameraSpec, basis: CameraBasis, p: ArrayLike<number>, out: number[] = [0, 0, 0]): number[] {
  const inv = 1 / cam.metres_per_texel;
  out[0] = cam.cell_w / 2 + (p[0] * basis.right[0] + p[1] * basis.right[1] + p[2] * basis.right[2]) * inv;
  out[1] = cam.ground_y_px + 1 - (p[0] * basis.up[0] + p[1] * basis.up[1] + p[2] * basis.up[2]) * inv;
  out[2] = (p[0] * basis.toward[0] + p[1] * basis.toward[1] + p[2] * basis.toward[2]) * inv;
  return out;
}

/** Rotate a world direction into camera space [right, up, toward]. */
export function toCameraDir(basis: CameraBasis, n: ArrayLike<number>): Vec3 {
  return [
    n[0] * basis.right[0] + n[1] * basis.right[1] + n[2] * basis.right[2],
    n[0] * basis.up[0] + n[1] * basis.up[1] + n[2] * basis.up[2],
    n[0] * basis.toward[0] + n[1] * basis.toward[1] + n[2] * basis.toward[2],
  ];
}

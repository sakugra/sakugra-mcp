/**
 * Review plates: rendered cells enlarged with nearest-neighbour texels over a Sakugra floor
 * tone, for a person to judge. Plain RGBA out; the caller encodes PNG.
 *
 *   renderPlate   two cells side by side, cropped tight to the figure, 12x to 14x, about 1.15 : 1
 *   plateSet      the same plate on each of the three floor tones
 *   contactSheet  any grid of cells at one scale (look boards, direction rings)
 *
 * The emission layer is drawn over the diffuse layer, as the game adds it.
 */
import { FLOOR_TONES, hexToRgb, paletteRgb, type PaletteSpec } from '@sakugra/contracts';
import { TRANSPARENT } from './kinds.ts';
import type { CellResult } from './render.ts';

export const PLATE_SCALE_MIN = 12;
export const PLATE_SCALE_MAX = 14;
/** Width : height of a 2-up plate. Each panel is half of it. */
export const PLATE_ASPECT = 1.15;

export interface PlateOptions {
  /** Integer enlargement, 12 to 14 (default 12). */
  scale?: number;
  /** Floor colour as rrggbb (default the middle Sakugra floor tone). */
  floor?: string;
  /** Texels of floor kept around the figure before the aspect is met (default 2). */
  pad?: number;
  /** Draw the emission layer over the diffuse layer (default true). */
  emission?: boolean;
}

export interface Plate {
  width: number;
  height: number;
  rgba: Uint8Array;
  scale: number;
  floor: string;
  /** Texel rectangle [x, y, w, h] shown in each panel; it may reach outside the cell. */
  crop: [number, number, number, number];
}

/** Opaque bounding box [x0, y0, x1, y1] of a cell's diffuse and emission layers, or null when empty. */
export function opaqueBox(c: CellResult, emission = true): [number, number, number, number] | null {
  let x0 = c.w, y0 = c.h, x1 = -1, y1 = -1;
  for (let y = 0; y < c.h; y++) {
    for (let x = 0; x < c.w; x++) {
      const k = y * c.w + x;
      if (c.index[k] === TRANSPARENT && !(emission && c.emission[k] !== TRANSPARENT)) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  return x1 < 0 ? null : [x0, y0, x1, y1];
}

/** Paint one cell's crop into `out` at (ox, oy), `scale` pixels per texel. Texels outside the cell stay floor. */
function blit(out: Uint8Array, outW: number, ox: number, oy: number, c: CellResult, rgb: Uint8Array, crop: readonly number[], scale: number, emission: boolean): void {
  const [cx, cy, cw, ch] = crop;
  for (let ty = 0; ty < ch; ty++) {
    const sy = cy + ty;
    if (sy < 0 || sy >= c.h) continue;
    for (let tx = 0; tx < cw; tx++) {
      const sx = cx + tx;
      if (sx < 0 || sx >= c.w) continue;
      const k = sy * c.w + sx;
      let i = c.index[k];
      if (emission && c.emission[k] !== TRANSPARENT) i = c.emission[k];
      if (i === TRANSPARENT) continue;
      const r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
      for (let py = 0; py < scale; py++) {
        let o = ((oy + ty * scale + py) * outW + ox + tx * scale) * 4;
        for (let px = 0; px < scale; px++, o += 4) {
          out[o] = r;
          out[o + 1] = g;
          out[o + 2] = b;
        }
      }
    }
  }
}

function floorFill(width: number, height: number, floor: string): Uint8Array {
  if (!/^[0-9a-f]{6}$/.test(floor)) throw new Error(`floor "${floor}" is not rrggbb`);
  const [r, g, b] = hexToRgb(floor);
  const out = new Uint8Array(width * height * 4);
  for (let o = 0; o < out.length; o += 4) {
    out[o] = r;
    out[o + 1] = g;
    out[o + 2] = b;
    out[o + 3] = 255;
  }
  return out;
}

/**
 * The crop both panels of a 2-up plate share: the union of the two figures plus `pad`, grown
 * (never shrunk) about its centre until one panel is PLATE_ASPECT / 2 wide for its height.
 */
export function plateCrop(left: CellResult, right: CellResult, pad = 2, emission = true): [number, number, number, number] {
  const a = opaqueBox(left, emission), b = opaqueBox(right, emission);
  const u = a && b ? [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])] : (a ?? b ?? [0, 0, left.w - 1, left.h - 1]);
  let x0 = u[0] - pad, y0 = u[1] - pad;
  let w = u[2] - u[0] + 1 + 2 * pad, h = u[3] - u[1] + 1 + 2 * pad;
  const panel = PLATE_ASPECT / 2;
  // smallest (w', h') >= (w, h) with w' / h' as close to `panel` as integers allow
  let h2 = Math.max(h, Math.ceil(w / panel));
  let w2 = Math.max(w, Math.floor(h2 * panel + 0.5));
  if (w2 / h2 > panel) h2 = Math.max(h2, Math.floor(w2 / panel + 0.5));
  x0 -= (w2 - w) >> 1;
  y0 -= (h2 - h) >> 1;
  w = w2;
  h = h2;
  return [x0, y0, w, h];
}

/** Two cells side by side over a floor tone, cropped tight, each texel `scale` pixels square. */
export function renderPlate(left: CellResult, right: CellResult, palette: PaletteSpec, opts: PlateOptions = {}): Plate {
  const scale = opts.scale ?? PLATE_SCALE_MIN;
  if (!Number.isInteger(scale) || scale < PLATE_SCALE_MIN || scale > PLATE_SCALE_MAX) throw new Error(`plate scale must be an integer ${PLATE_SCALE_MIN}..${PLATE_SCALE_MAX}, got ${scale}`);
  if (left.w !== right.w || left.h !== right.h) throw new Error('plate cells differ in size');
  const floor = opts.floor ?? FLOOR_TONES[1];
  const emission = opts.emission !== false;
  const crop = plateCrop(left, right, opts.pad ?? 2, emission);
  const width = 2 * crop[2] * scale;
  const height = crop[3] * scale;
  const rgba = floorFill(width, height, floor);
  const rgb = paletteRgb(palette);
  blit(rgba, width, 0, 0, left, rgb, crop, scale, emission);
  blit(rgba, width, crop[2] * scale, 0, right, rgb, crop, scale, emission);
  return { width, height, rgba, scale, floor, crop };
}

/** The plate on each of the three Sakugra floor tones, darkest first. */
export function plateSet(left: CellResult, right: CellResult, palette: PaletteSpec, opts: Omit<PlateOptions, 'floor'> = {}): Plate[] {
  return FLOOR_TONES.map((floor) => renderPlate(left, right, palette, { ...opts, floor }));
}

export interface SheetOptions {
  /** Integer enlargement (default 4). */
  scale?: number;
  floor?: string;
  /** Floor texels between cells (default 0). */
  gap?: number;
  emission?: boolean;
  /** Texel rectangle [x, y, w, h] of every cell to show (default the whole cell). */
  crop?: [number, number, number, number];
}

/** A grid of cells (rows of columns; null leaves a hole) at one scale over a floor tone. */
export function contactSheet(cells: (CellResult | null)[][], palette: PaletteSpec, opts: SheetOptions = {}): Plate {
  const first = cells.flat().find((c) => c !== null);
  if (!first) throw new Error('contact sheet has no cells');
  const scale = opts.scale ?? 4;
  if (!Number.isInteger(scale) || scale < 1) throw new Error(`contact sheet scale must be a positive integer, got ${scale}`);
  const gap = opts.gap ?? 0;
  const floor = opts.floor ?? FLOOR_TONES[1];
  const crop = opts.crop ?? [0, 0, first.w, first.h];
  const cols = Math.max(...cells.map((r) => r.length));
  const width = (cols * crop[2] + (cols + 1) * gap) * scale;
  const height = (cells.length * crop[3] + (cells.length + 1) * gap) * scale;
  const rgba = floorFill(width, height, floor);
  const rgb = paletteRgb(palette);
  cells.forEach((row, r) =>
    row.forEach((c, col) => {
      if (c) blit(rgba, width, (gap + col * (crop[2] + gap)) * scale, (gap + r * (crop[3] + gap)) * scale, c, rgb, crop, scale, opts.emission !== false);
    }),
  );
  return { width, height, rgba, scale, floor, crop: [crop[0], crop[1], crop[2], crop[3]] };
}

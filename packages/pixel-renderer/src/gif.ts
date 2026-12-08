/**
 * Review GIFs through the contracts encoder (deterministic bytes).
 *
 *   ringGif, layout 'ring'  the eight facings laid out as a compass (n on top, s at the bottom,
 *                           e on the right), all playing the clip's keys in step
 *   ringGif, layout 'turn'  one panel that turns through the eight facings on one key
 *
 * The colour table is the cast palette followed by one entry for the floor tone. The emission
 * layer is drawn over the diffuse layer. Frame delays come from the clip's base tick and
 * relative durations, rounded to GIF centiseconds.
 */
import { DIRS_8, FLOOR_TONES, encodeGif, hexToRgb, paletteRgb, type GifFrame, type PaletteSpec } from '@sakugra/contracts';
import { TRANSPARENT } from './kinds.ts';
import { opaqueBox } from './plate.ts';
import type { CellResult } from './render.ts';

export interface RingGifOptions {
  layout?: 'ring' | 'turn';
  /** Integer enlargement (default 2). */
  scale?: number;
  /** Floor colour as rrggbb (default the middle Sakugra floor tone). */
  floor?: string;
  /** Texels of floor around the figure (default 2). */
  pad?: number;
  emission?: boolean;
  /** layout 'turn': the key column shown (default 0) and the delay per facing in centiseconds (default 14). */
  key?: number;
  turn_delay_cs?: number;
}

export interface RingTiming {
  base_tick_ms: number;
  /** One per key column. */
  rel_durations: number[];
}

/** Where each DIRS_8 row sits in the 3x3 compass: [column, row]. The centre stays empty. */
export const RING_SLOTS: readonly [number, number][] = [[1, 2], [2, 2], [2, 1], [2, 0], [1, 0], [0, 0], [0, 1], [0, 2]];

/** GIF delay of each key in centiseconds: base tick x relative duration, rounded, at least 2. */
export function ringDelays(t: RingTiming): number[] {
  return t.rel_durations.map((r) => Math.max(2, Math.floor((t.base_tick_ms * r) / 10 + 0.5)));
}

/** The texel rectangle every panel shows: the union of all figures plus `pad`, clipped to the cell. */
export function ringCrop(cells: CellResult[][], pad = 2, emission = true): [number, number, number, number] {
  const first = cells[0][0];
  let x0 = first.w, y0 = first.h, x1 = -1, y1 = -1;
  for (const row of cells) {
    for (const c of row) {
      const b = opaqueBox(c, emission);
      if (!b) continue;
      if (b[0] < x0) x0 = b[0];
      if (b[1] < y0) y0 = b[1];
      if (b[2] > x1) x1 = b[2];
      if (b[3] > y1) y1 = b[3];
    }
  }
  if (x1 < 0) return [0, 0, first.w, first.h];
  x0 = Math.max(0, x0 - pad);
  y0 = Math.max(0, y0 - pad);
  x1 = Math.min(first.w - 1, x1 + pad);
  y1 = Math.min(first.h - 1, y1 + pad);
  return [x0, y0, x1 - x0 + 1, y1 - y0 + 1];
}

/**
 * Encode the 8-facing review GIF of a rendered sheet.
 * `cells` is `SheetResult.cells`: eight rows in DIRS_8 order, one column per key.
 */
export function ringGif(cells: CellResult[][], palette: PaletteSpec, timing: RingTiming, opts: RingGifOptions = {}): Uint8Array {
  if (cells.length !== DIRS_8.length) throw new Error(`ringGif needs ${DIRS_8.length} rows (DIRS_8), got ${cells.length}`);
  const keys = cells[0].length;
  if (keys === 0 || cells.some((r) => r.length !== keys)) throw new Error('ringGif: every row needs the same number of keys');
  if (timing.rel_durations.length !== keys) throw new Error(`ringGif: ${timing.rel_durations.length} durations for ${keys} keys`);
  const scale = opts.scale ?? 2;
  if (!Number.isInteger(scale) || scale < 1) throw new Error(`ringGif scale must be a positive integer, got ${scale}`);
  const floor = opts.floor ?? FLOOR_TONES[1];
  if (!/^[0-9a-f]{6}$/.test(floor)) throw new Error(`floor "${floor}" is not rrggbb`);
  const emission = opts.emission !== false;
  const layout = opts.layout ?? 'ring';
  const [cx, cy, cw, ch] = ringCrop(cells, opts.pad ?? 2, emission);

  // colour table: the palette, then the floor
  const rgb = paletteRgb(palette);
  const floorIndex = palette.colors.length;
  const table = new Uint8Array((floorIndex + 1) * 3);
  table.set(rgb);
  table.set(hexToRgb(floor), floorIndex * 3);

  const panelW = cw * scale, panelH = ch * scale;
  const width = layout === 'ring' ? panelW * 3 : panelW;
  const height = layout === 'ring' ? panelH * 3 : panelH;
  const paint = (out: Uint8Array, c: CellResult, ox: number, oy: number): void => {
    for (let ty = 0; ty < ch; ty++) {
      for (let tx = 0; tx < cw; tx++) {
        const k = (cy + ty) * c.w + cx + tx;
        let i = c.index[k];
        if (emission && c.emission[k] !== TRANSPARENT) i = c.emission[k];
        if (i === TRANSPARENT) continue;
        for (let py = 0; py < scale; py++) out.fill(i, (oy + ty * scale + py) * width + ox + tx * scale, (oy + ty * scale + py) * width + ox + tx * scale + scale);
      }
    }
  };
  const frames: GifFrame[] = [];
  if (layout === 'ring') {
    const delays = ringDelays(timing);
    for (let key = 0; key < keys; key++) {
      const indices = new Uint8Array(width * height).fill(floorIndex);
      for (let row = 0; row < 8; row++) paint(indices, cells[row][key], RING_SLOTS[row][0] * panelW, RING_SLOTS[row][1] * panelH);
      frames.push({ indices, delay_cs: delays[key] });
    }
  } else {
    const key = opts.key ?? 0;
    if (!Number.isInteger(key) || key < 0 || key >= keys) throw new Error(`ringGif: key ${key} is not one of the ${keys} keys`);
    for (let row = 0; row < 8; row++) {
      const indices = new Uint8Array(width * height).fill(floorIndex);
      paint(indices, cells[row][key], 0, 0);
      frames.push({ indices, delay_cs: opts.turn_delay_cs ?? 14 });
    }
  }
  return encodeGif(width, height, table, frames, { loop: 0 });
}

/**
 * B10 16-colour print palette: index `fiber * 6 + inkState` (fiber 0 = clean paper, 1 = 0.968 fiber shade) over the six
 * ink states 0 warm white #FAF6EE, 1 vermilion, 2 soy-blue #19335A, 3 plum overprint, 4 midnight ink-black #0D121E,
 * 5 coral halation; 12, 13, 15 black and 14 dark mat. Lives here (open core) so the lossless GIF path needs no Pro module.
 */
export const B10_PALETTE_16_RGB = new Uint8Array(16 * 3);
{
  const base = [[0xfa, 0xf6, 0xee], [0xf9, 0x48, 0x39], [0x19, 0x33, 0x5a], [0x23, 0x15, 0x2b], [0x0d, 0x12, 0x1e], [0xf7, 0x9b, 0x8b]];
  for (let k = 0; k < 12; k++) for (let c = 0; c < 3; c++) B10_PALETTE_16_RGB[k * 3 + c] = Math.round(base[k % 6][c] * (k < 6 ? 1 : 0.968));
  B10_PALETTE_16_RGB.set([0x12, 0x11, 0x10], 14 * 3);
}

/**
 * Lossless 16-colour B10 GIF. Each frame is either `width * height` palette indices (`0..15`, written verbatim) or
 * `width * height * 4` RGBA mapped to the exact (else nearest) palette entry with no dither; alpha < 128 prints as paper.
 */
export function encodeB10RisographGif(width: number, height: number, frames: readonly Uint8Array[], opts: { delay_cs?: number; loop?: number } = {}): Uint8Array {
  if (!(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0)) throw new Error(`encodeB10RisographGif: bad size ${width}x${height}`);
  const n = width * height;
  const cache = new Map<number, number>();
  const nearest = (r: number, g: number, b: number): number => {
    const key = (r << 16) | (g << 8) | b;
    let best = cache.get(key);
    if (best !== undefined) return best;
    let bestD = Infinity;
    for (let i = 0; i < 16; i++) {
      const dr = r - B10_PALETTE_16_RGB[i * 3], dg = g - B10_PALETTE_16_RGB[i * 3 + 1], db = b - B10_PALETTE_16_RGB[i * 3 + 2];
      const d = dr * dr + dg * dg + db * db;
      if (d < bestD) { bestD = d; best = i; }
    }
    cache.set(key, best!);
    return best!;
  };
  const gifFrames: GifFrame[] = frames.map((f, i) => {
    if (f.length === n) {
      for (let k = 0; k < n; k++) if (f[k] > 15) throw new Error(`encodeB10RisographGif: frame ${i} index ${f[k]} at ${k} is outside the 16-colour palette`);
      return { indices: f, delay_cs: opts.delay_cs ?? 2 };
    }
    if (f.length !== n * 4) throw new Error(`encodeB10RisographGif: frame ${i} has ${f.length} bytes, need ${n} indices or ${n * 4} RGBA`);
    const indices = new Uint8Array(n);
    for (let k = 0, o = 0; k < n; k++, o += 4) indices[k] = f[o + 3] < 128 ? 0 : nearest(f[o], f[o + 1], f[o + 2]);
    return { indices, delay_cs: opts.delay_cs ?? 2 };
  });
  return encodeGif(width, height, B10_PALETTE_16_RGB, gifFrames, { loop: opts.loop ?? 0 });
}

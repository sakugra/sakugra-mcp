/**
 * T4 Analytical SDF Poster Kit — shared core (`posterKit.ts`).
 *
 * Exact 2D SDF primitives (rect, rounded-rect ring, flat-capped stroke, triangle), 1px analytic
 * coverage and RGBA8 source-over compositing shared by:
 *  - `posterKitGrotesk.ts` — monumental display grotesk (0°/90° lockups, inline/cutout/spiked)
 *  - `posterKitHangul.ts`  — modular geometric Hangul jamo / syllable blocks + bead rings
 *  - `posterKitSurreal.ts` — constant-weight stroke combinator, iso bricks, Penrose, metaballs
 *
 * Math law: `+ - * /` and `Math.sqrt/abs/min/max/floor` only; transcendentals via `detMath`.
 */

export type PosterRgb = readonly [number, number, number];

export function clampUnit(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Axis-aligned box `[x0,x1]x[y0,y1]` exact SDF. */
export function sdRect(px: number, py: number, x0: number, y0: number, x1: number, y1: number): number {
  const dx = Math.max(x0 - px, px - x1);
  const dy = Math.max(y0 - py, py - y1);
  const ox = dx > 0 ? dx : 0;
  const oy = dy > 0 ? dy : 0;
  return Math.sqrt(ox * ox + oy * oy) + Math.min(Math.max(dx, dy), 0);
}

/** Rounded box `[x0,x1]x[y0,y1]` with corner radius `r` (clamped to the half extents). */
export function sdRoundRect(px: number, py: number, x0: number, y0: number, x1: number, y1: number, r: number): number {
  const hx = (x1 - x0) * 0.5;
  const hy = (y1 - y0) * 0.5;
  const rr = Math.max(0, Math.min(r, hx, hy));
  const qx = Math.abs(px - (x0 + hx)) - (hx - rr);
  const qy = Math.abs(py - (y0 + hy)) - (hy - rr);
  const ox = qx > 0 ? qx : 0;
  const oy = qy > 0 ? qy : 0;
  return Math.sqrt(ox * ox + oy * oy) + Math.min(Math.max(qx, qy), 0) - rr;
}

/** Rounded-rect ring of constant stroke `t` (outer edge on the box): geometric bowls & counters. */
export function sdRoundRectRing(px: number, py: number, x0: number, y0: number, x1: number, y1: number, r: number, t: number): number {
  const outer = sdRoundRect(px, py, x0, y0, x1, y1, r);
  const inner = sdRoundRect(px, py, x0 + t, y0 + t, x1 - t, y1 - t, Math.max(0.001, r - t));
  return Math.max(outer, -inner);
}

/** Flat-capped stroke of width `w` from `a` to `b` (oriented box). */
export function sdFlatStroke(px: number, py: number, ax: number, ay: number, bx: number, by: number, w: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.sqrt(dx * dx + dy * dy) || 1e-9;
  const ux = dx / len;
  const uy = dy / len;
  const qx = px - (ax + bx) * 0.5;
  const qy = py - (ay + by) * 0.5;
  const u = Math.abs(qx * ux + qy * uy) - len * 0.5;
  const v = Math.abs(-qx * uy + qy * ux) - w * 0.5;
  const ou = u > 0 ? u : 0;
  const ov = v > 0 ? v : 0;
  return Math.sqrt(ou * ou + ov * ov) + Math.min(Math.max(u, v), 0);
}

/** Exact SDF of a convex/concave polygon given as flat `[x0,y0,x1,y1,...]`. */
export function sdPolyFlat(px: number, py: number, v: readonly number[]): number {
  const n = v.length >> 1;
  let d = (px - v[0]) * (px - v[0]) + (py - v[1]) * (py - v[1]);
  let s = 1;
  for (let i = 0, j = n - 1; i < n; j = i, i++) {
    const ex = v[j * 2] - v[i * 2];
    const ey = v[j * 2 + 1] - v[i * 2 + 1];
    const wx = px - v[i * 2];
    const wy = py - v[i * 2 + 1];
    const t = clampUnit((wx * ex + wy * ey) / (ex * ex + ey * ey || 1e-12));
    const bx = wx - ex * t;
    const by = wy - ey * t;
    const dd = bx * bx + by * by;
    if (dd < d) d = dd;
    const c1 = py >= v[i * 2 + 1];
    const c2 = py < v[j * 2 + 1];
    const c3 = ex * wy > ey * wx;
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
  }
  return s * Math.sqrt(d);
}

/** 1px box-filter coverage of an SDF in pixels (`d <= -0.5` -> 1, `d >= 0.5` -> 0). */
export function sdfCoverage(dPx: number): number {
  return clampUnit(0.5 - dPx);
}

/** Source-over blend `rgb` at alpha `a` into an RGBA8 pixel (straight alpha). */
export function blendRgbaPixel(rgba: Uint8Array, off: number, rgb: PosterRgb, a: number): void {
  if (a <= 0) return;
  const al = a > 1 ? 1 : a;
  const dstA = rgba[off + 3] / 255;
  const outA = al + dstA * (1 - al);
  const k = dstA * (1 - al);
  rgba[off] = Math.round((rgb[0] * al + rgba[off] * k) / outA);
  rgba[off + 1] = Math.round((rgb[1] * al + rgba[off + 1] * k) / outA);
  rgba[off + 2] = Math.round((rgb[2] * al + rgba[off + 2] * k) / outA);
  rgba[off + 3] = Math.round(outA * 255);
}

/**
 * Rasterise an SDF (`px` units, `< 0` inside) into `rgba` over the clipped pixel box `[x0,x1)x[y0,y1)`
 * with 1px analytic coverage. Samples pixel centres. Returns the number of touched pixels.
 */
export function paintSdfRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  sdf: (x: number, y: number) => number,
  rgb: PosterRgb,
  opacity = 1,
): number {
  const ax = Math.max(0, Math.floor(x0));
  const ay = Math.max(0, Math.floor(y0));
  const bx = Math.min(canvasW, Math.ceil(x1));
  const by = Math.min(canvasH, Math.ceil(y1));
  let touched = 0;
  for (let y = ay; y < by; y++) {
    for (let x = ax; x < bx; x++) {
      const c = sdfCoverage(sdf(x + 0.5, y + 0.5)) * opacity;
      if (c <= 0) continue;
      blendRgbaPixel(rgba, (y * canvasW + x) * 4, rgb, c);
      touched++;
    }
  }
  return touched;
}

/** Text run orientation: `vertical_cw` reads top->bottom (tops face right), `vertical_ccw` bottom->top. */
export type PosterOrientation = 'horizontal' | 'vertical_ccw' | 'vertical_cw';

/**
 * Map a plate pixel into run-local coords `(u along reading direction, v down the cap)` in px for a
 * run whose rotated bounding box has its top-left at `(x0, y0)`; `runLen` = advance, `capPx` = height.
 */
export function posterRunLocal(
  px: number,
  py: number,
  x0: number,
  y0: number,
  runLen: number,
  capPx: number,
  orientation: PosterOrientation,
): [number, number] {
  if (orientation === 'vertical_cw') return [py - y0, x0 + capPx - px];
  if (orientation === 'vertical_ccw') return [y0 + runLen - py, px - x0];
  return [px - x0, py - y0];
}

/** Rotated run bounding box `[w, h]` in px. */
export function posterRunBox(runLen: number, capPx: number, orientation: PosterOrientation): [number, number] {
  return orientation === 'horizontal' ? [runLen, capPx] : [capPx, runLen];
}

export * from './posterKitGrotesk.ts';
export * from './posterKitHangul.ts';
export * from './posterKitSurreal.ts';

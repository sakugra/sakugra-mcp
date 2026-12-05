/**
 * Stroke handoff: the per-`(clip, dir)` decision between drawing a ribbon as a mesh and
 * drawing its centre-line stroke twin. An edge-on ribbon projects to less than 1.5 px; drawn
 * as a mesh it would break up into dashes, and deciding per frame would make it pop between
 * mesh and stroke inside a loop. So the decision is made once for the whole clip and
 * direction: the ribbon's mean projected width (projected mesh area / projected centre-line
 * length) is taken as its maximum over every key of the clip, and below `STROKE_SWITCH_PX` the
 * direction is a stroke direction for all keys.
 *
 * The measure uses the same geometry `appendClothPiece` emits and the same arithmetic as the
 * renderer's own decision (vertices snapped to 1/256 texel for the area, continuous
 * centre-line length), so the two agree by construction; the renderer test in this package
 * holds them to that.
 */
import { DIRS_8, STROKE_SWITCH_PX, cameraBasis, projectPoint, type CameraSpec } from '@sakugra/contracts';
import { clothRenderGrid, type ClothGeometryOptions } from './geometry.ts';
import type { ClothPieceResult } from './types.ts';

export type StrokeMode = 'mesh' | 'stroke';

export interface PieceHandoff {
  spec_id: string;
  switch_group: number;
  /** Decision per DIRS_8 row. */
  mode: StrokeMode[];
  /** This piece alone: max over the keys of its mean projected width (area / centre-line length), px. */
  width_px: number[];
  /** The number the decision is made on: the same measure over the whole switch group. Equal to width_px for a piece alone in its group. */
  group_width_px: number[];
  /** Smallest mean projected width over the keys, px (how thin the ribbon gets in that direction). */
  min_width_px: number[];
  /** Same maximum taken over every base tick instead of the keys (independent of the key pick). */
  dense_width_px: number[];
  /** group_width_px - threshold: negative = stroke. Small absolute values are the fragile directions. */
  margin_px: number[];
}

export interface StrokeHandoff {
  clip_id: string;
  threshold_px: number;
  dirs: readonly string[];
  pieces: PieceHandoff[];
  /** Renderer form: decision per switch group (as a string key), one entry per DIRS_8 row. */
  stroke_modes: Record<string, StrokeMode[]>;
}

const SNAP = 256;

/**
 * Projected mesh area (px^2) and centre-line length (px) of one particle state of a piece in
 * one direction: the two sums the renderer forms per switch group. A chain has no area.
 */
export function projectedAreaLength(piece: ClothPieceResult, particles: ArrayLike<number>, cam: CameraSpec, dir: number, geo: ClothGeometryOptions = {}): [number, number] {
  const g = clothRenderGrid(piece.spec, particles, geo);
  const basis = cameraBasis(cam, dir);
  const n = g.rows * g.cols;
  const sx = new Float64Array(n);
  const sy = new Float64Array(n);
  const tmp = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    projectPoint(cam, basis, g.pts.subarray(i * 3, i * 3 + 3), tmp);
    sx[i] = Math.floor(tmp[0] * SNAP + 0.5);
    sy[i] = Math.floor(tmp[1] * SNAP + 0.5);
  }
  const tri = (a: number, b: number, c: number): number => Math.abs((sx[b] - sx[a]) * (sy[c] - sy[a]) - (sy[b] - sy[a]) * (sx[c] - sx[a])) / (2 * SNAP * SNAP);
  let area = 0;
  for (let r = 0; g.cols > 1 && r + 1 < g.rows; r++) {
    for (let c = 0; c + 1 < g.cols; c++) {
      const i = r * g.cols + c;
      area += tri(i, i + 1, i + g.cols + 1) + tri(i, i + g.cols + 1, i + g.cols);
    }
  }
  let len = 0;
  const pa = [0, 0, 0];
  const pb = [0, 0, 0];
  const mid = (row: number): number[] => {
    const m = [0, 0, 0];
    for (let c = 0; c < g.cols; c++) for (let d = 0; d < 3; d++) m[d] += g.pts[(row * g.cols + c) * 3 + d] / g.cols;
    return m;
  };
  for (let r = 0; r + 1 < g.rows; r++) {
    projectPoint(cam, basis, mid(r), pa);
    projectPoint(cam, basis, mid(r + 1), pb);
    len += Math.sqrt((pb[0] - pa[0]) * (pb[0] - pa[0]) + (pb[1] - pa[1]) * (pb[1] - pa[1]));
  }
  return [area, len];
}

/** Mean projected width (px) of one particle state of a piece in one direction: area / length. */
export function projectedWidthPx(piece: ClothPieceResult, particles: ArrayLike<number>, cam: CameraSpec, dir: number, geo: ClothGeometryOptions = {}): number {
  if (piece.spec.cols < 2) return 0;
  const [area, len] = projectedAreaLength(piece, particles, cam, dir, geo);
  return len > 1e-9 ? area / len : Infinity;
}

/**
 * The handoff table for one simulated clip. Pieces that share a switch group are decided
 * together on the group's summed area over its summed centre-line length (a length-weighted
 * mean width), exactly as the renderer treats a group. `geometry` must be
 * what `appendClothPiece` is called with for each piece, so the measure sees the drawn shape.
 */
export function strokeHandoff(pieces: ClothPieceResult[], cam: CameraSpec, geometry: ClothGeometryOptions | ((spec_id: string) => ClothGeometryOptions) = {}): StrokeHandoff {
  if (pieces.length === 0) throw new Error('strokeHandoff: no pieces');
  const out: PieceHandoff[] = pieces.map((p) => {
    const geo = typeof geometry === 'function' ? geometry(p.spec.id) : geometry;
    const n = p.spec.rows * p.spec.cols * 3;
    const width: number[] = [];
    const min: number[] = [];
    const dense: number[] = [];
    for (let dir = 0; dir < 8; dir++) {
      let hi = 0;
      let lo = Infinity;
      for (let k = 0; k < p.bake.n_keys; k++) {
        const w = projectedWidthPx(p, p.bake.positions.subarray(k * n, (k + 1) * n), cam, dir, geo);
        if (w > hi) hi = w;
        if (w < lo) lo = w;
      }
      let dhi = 0;
      for (let t = 0; t < p.n_dense_ticks; t++) {
        const w = projectedWidthPx(p, p.dense.subarray(t * n, (t + 1) * n), cam, dir, geo);
        if (w > dhi) dhi = w;
      }
      width.push(hi);
      min.push(lo);
      dense.push(dhi);
    }
    return { spec_id: p.spec.id, switch_group: p.spec.render.switch_group, mode: [], width_px: width, min_width_px: min, dense_width_px: dense, group_width_px: [], margin_px: [] };
  });
  const groupWidth = new Map<number, number[]>();
  for (const p of pieces) if (!groupWidth.has(p.spec.render.switch_group)) groupWidth.set(p.spec.render.switch_group, new Array<number>(8).fill(0));
  const nKeys = pieces[0].bake.n_keys;
  for (const [group, widths] of groupWidth) {
    const members = pieces.filter((p) => p.spec.render.switch_group === group);
    for (let dir = 0; dir < 8; dir++) {
      for (let k = 0; k < nKeys; k++) {
        let area = 0;
        let len = 0;
        for (const p of members) {
          const n = p.spec.rows * p.spec.cols * 3;
          const al = projectedAreaLength(p, p.bake.positions.subarray(k * n, (k + 1) * n), cam, dir, typeof geometry === 'function' ? geometry(p.spec.id) : geometry);
          area += al[0];
          len += al[1];
        }
        const w = area > 0 ? (len > 1e-9 ? area / len : Infinity) : 0;
        if (w > widths[dir]) widths[dir] = w;
      }
    }
  }
  const stroke_modes: Record<string, StrokeMode[]> = {};
  for (const g of [...groupWidth.keys()].sort((a, b) => a - b)) stroke_modes[String(g)] = groupWidth.get(g)!.map((w) => (w < STROKE_SWITCH_PX ? 'stroke' : 'mesh'));
  for (const h of out) {
    h.mode = [...stroke_modes[String(h.switch_group)]];
    h.group_width_px = [...groupWidth.get(h.switch_group)!];
    h.margin_px = h.group_width_px.map((w) => w - STROKE_SWITCH_PX);
  }
  return { clip_id: pieces[0].bake.clip_id, threshold_px: STROKE_SWITCH_PX, dirs: DIRS_8, pieces: out, stroke_modes };
}

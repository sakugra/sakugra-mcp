/**
 * Cloth particles -> FrameScene geometry (Phase 1). A ribbon or cloak is emitted as a smooth
 * mesh with two readable faces (outer face `material_front`, inner face `material_back`) plus
 * its centre-line stroke twin in the same switch group; the renderer draws one of the two per
 * `(clip, dir)`. Chains are strokes only. Rows are subdivided with a Catmull-Rom curve through
 * the particles so a 5 to 7 rung ladder draws as one clean S or C curve, not as straight links.
 */
import { STROKE_FLAG, TRI_FLAG, type ClothSpec, type FrameSceneBuilder, type Vec3 } from '@sakugra/contracts';

export interface ClothGeometryOptions {
  /** Rendered rows per particle row segment (Catmull-Rom). Default: enough for <= 1.5 texels per row at 0.026 m per texel, at most 4. */
  subdivide?: number;
  /** Width of the last rendered row as a ratio of the particle width (a pointed tail end). Default 1. */
  tip_taper?: number;
}

const TINY = 1e-12;

function catmull(p0: number, p1: number, p2: number, p3: number, u: number): number {
  const u2 = u * u;
  const u3 = u2 * u;
  return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (3 * p1 - p0 - 3 * p2 + p3) * u3);
}

export function defaultSubdivide(spec: ClothSpec): number {
  const n = Math.ceil(spec.seg_len_m / (1.5 * 0.026));
  return n < 1 ? 1 : n > 4 ? 4 : n;
}

/**
 * Rendered vertex grid of one piece: `rows` x `cols` points (row-major, 3 numbers each),
 * rows subdivided `sub` times along the length. Shared by the mesh, the stroke twin and the
 * stroke-handoff measure so all three see the same shape.
 */
export function clothRenderGrid(spec: ClothSpec, particles: ArrayLike<number>, opts: ClothGeometryOptions = {}): { rows: number; cols: number; pts: Float64Array } {
  const sub = opts.subdivide ?? defaultSubdivide(spec);
  const R = spec.rows;
  const C = spec.cols;
  const rows = (R - 1) * sub + 1;
  const pts = new Float64Array(rows * C * 3);
  const at = (r: number, c: number, d: number): number => particles[((r < 0 ? 0 : r > R - 1 ? R - 1 : r) * C + c) * 3 + d];
  for (let c = 0; c < C; c++) {
    for (let r = 0; r < R; r++) {
      const last = r === R - 1;
      for (let k = 0; k < (last ? 1 : sub); k++) {
        const u = k / sub;
        const o = ((r * sub + k) * C + c) * 3;
        for (let d = 0; d < 3; d++) {
          // Ends use a mirrored phantom point, so the curve leaves the anchor and the tip straight.
          const pm = r > 0 ? at(r - 1, c, d) : 2 * at(0, c, d) - at(1, c, d);
          const pp = r + 2 < R ? at(r + 2, c, d) : last ? at(r, c, d) : 2 * at(r + 1, c, d) - at(r, c, d);
          pts[o + d] = k === 0 ? at(r, c, d) : catmull(pm, at(r, c, d), at(r + 1, c, d), pp, u);
        }
      }
    }
  }
  const taper = opts.tip_taper ?? 1;
  if (taper !== 1 && C > 1) {
    // Narrow the last particle segment toward the tip around the row centre.
    for (let k = 0; k <= sub; k++) {
      const row = rows - 1 - sub + k;
      const s = 1 + (taper - 1) * (k / sub);
      for (let d = 0; d < 3; d++) {
        let mid = 0;
        for (let c = 0; c < C; c++) mid += pts[(row * C + c) * 3 + d] / C;
        for (let c = 0; c < C; c++) pts[(row * C + c) * 3 + d] = mid + (pts[(row * C + c) * 3 + d] - mid) * s;
      }
    }
  }
  return { rows, cols: C, pts };
}

/**
 * Append one piece's particles (rows * cols * 3, as in ClothBake.positions for one key) to a
 * FrameScene. `partId` identifies the piece in the renderer's priority resolve.
 */
export function appendClothPiece(b: FrameSceneBuilder, spec: ClothSpec, particles: ArrayLike<number>, partId: number, opts: ClothGeometryOptions = {}): void {
  const g = clothRenderGrid(spec, particles, opts);
  const { rows, cols, pts } = g;
  const rd = spec.render;
  const base = { partId, occlusionGroup: rd.occlusion_group, layerPriority: rd.layer_priority, partClass: rd.part_class, switchGroup: rd.switch_group };
  const P = (r: number, c: number): Vec3 => [pts[(r * cols + c) * 3], pts[(r * cols + c) * 3 + 1], pts[(r * cols + c) * 3 + 2]];
  if (cols > 1) {
    // Smooth vertex normals: sum of the adjacent quad normals (diagonal cross products).
    const nrm = new Float64Array(rows * cols * 3);
    for (let r = 0; r + 1 < rows; r++) {
      for (let c = 0; c + 1 < cols; c++) {
        const a = (r * cols + c) * 3, bq = (r * cols + c + 1) * 3, cq = ((r + 1) * cols + c + 1) * 3, d = ((r + 1) * cols + c) * 3;
        const d1x = pts[cq] - pts[a], d1y = pts[cq + 1] - pts[a + 1], d1z = pts[cq + 2] - pts[a + 2];
        const d2x = pts[d] - pts[bq], d2y = pts[d + 1] - pts[bq + 1], d2z = pts[d + 2] - pts[bq + 2];
        // d1 x d2 = 2 (across x down): the same orientation the tracer ribbon uses
        const nx = d1y * d2z - d1z * d2y, ny = d1z * d2x - d1x * d2z, nz = d1x * d2y - d1y * d2x;
        for (const v of [a, bq, cq, d]) {
          nrm[v] += nx;
          nrm[v + 1] += ny;
          nrm[v + 2] += nz;
        }
      }
    }
    const unit = (v: number, sign: number): Vec3 => {
      const l = Math.sqrt(nrm[v] * nrm[v] + nrm[v + 1] * nrm[v + 1] + nrm[v + 2] * nrm[v + 2]);
      return l > TINY ? [(sign * nrm[v]) / l, (sign * nrm[v + 1]) / l, (sign * nrm[v + 2]) / l] : [0, 0, sign];
    };
    const twoMaterials = rd.material_back !== rd.material_front;
    const front = b.vertexCount;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) b.vertex(P(r, c), unit((r * cols + c) * 3, 1));
    for (let r = 0; r + 1 < rows; r++) {
      for (let c = 0; c + 1 < cols; c++) {
        const i = front + r * cols + c;
        b.quad(i, i + 1, i + cols + 1, i + cols, { ...base, materialId: rd.material_front, flags: twoMaterials ? 0 : TRI_FLAG.double_sided });
      }
    }
    if (twoMaterials) {
      // The inner face: same surface, opposite winding and normal, its own material.
      const back = b.vertexCount;
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) b.vertex(P(r, c), unit((r * cols + c) * 3, -1));
      for (let r = 0; r + 1 < rows; r++) {
        for (let c = 0; c + 1 < cols; c++) {
          const i = back + r * cols + c;
          b.quad(i, i + cols, i + cols + 1, i + 1, { ...base, materialId: rd.material_back, flags: 0 });
        }
      }
    }
  }
  // Centre-line stroke twin (the whole drawing for a chain).
  const mid = (row: number): Vec3 => {
    const m: Vec3 = [0, 0, 0];
    for (let c = 0; c < cols; c++) {
      m[0] += pts[(row * cols + c) * 3] / cols;
      m[1] += pts[(row * cols + c) * 3 + 1] / cols;
      m[2] += pts[(row * cols + c) * 3 + 2] / cols;
    }
    return m;
  };
  // The renderer decides mesh or stroke on (triangle area of the group) / (stroke length of the
  // group). A ribbon with a second, inner-face mesh has twice the triangle area, so its twin is
  // emitted twice as well (the second pass draws the same texels): the ratio stays the ribbon's
  // real projected width and the handoff happens at 1.5 px, not at 0.75 px.
  const passes = cols > 1 && rd.material_back !== rd.material_front ? 2 : 1;
  for (let pass = 0; pass < passes; pass++) {
    for (let r = 0; r + 1 < rows; r++) b.stroke(mid(r), mid(r + 1), { ...base, materialId: rd.material_front, widthPx: rd.stroke_width_px, flags: STROKE_FLAG.depth_test });
  }
}

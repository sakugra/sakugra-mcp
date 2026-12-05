/**
 * Pure-TS deterministic CPU kernel, part 1: orthographic projection snapped to 1/256
 * texel and an 8x8 sub-sample half-space rasterizer with the top-left fill rule.
 * Edge functions are exact integers held in doubles; nothing here touches a GPU.
 *
 * All working memory is pooled: one Scratch per cell size holds the sub-sample buffers and
 * every per-texel work array, and grows its per-vertex and per-triangle arrays on demand.
 * Nothing is allocated per sample, per triangle or per texel.
 */
import { cameraBasis, projectPoint, toCameraDir, TRI_FLAG, type CameraBasis, type CameraSpec, type FrameScene } from '@sakugra/contracts';

export const SUB = 8;
const SNAP = 256;
const STEP = SNAP / SUB; // 32 snapped units between sub-samples
const HALF = STEP / 2;
const INV_STEP = 1 / STEP;

export interface Projected {
  basis: CameraBasis;
  /** Snapped screen x, y in 1/256 texel (exact integers) and depth in texels, per vertex. */
  x: Float64Array;
  y: Float64Array;
  z: Float64Array;
  /** Camera-space unit normals per vertex (x right, y up, z toward the viewer). */
  n: Float64Array;
}

export function projectScene(scene: FrameScene, cam: CameraSpec, dir: number): Projected {
  const basis = cameraBasis(cam, dir);
  const nv = scene.positions.length / 3;
  const x = new Float64Array(nv);
  const y = new Float64Array(nv);
  const z = new Float64Array(nv);
  const n = new Float64Array(nv * 3);
  const tmp = [0, 0, 0];
  for (let i = 0; i < nv; i++) {
    projectPoint(cam, basis, scene.positions.subarray(i * 3, i * 3 + 3), tmp);
    x[i] = Math.floor(tmp[0] * SNAP + 0.5);
    y[i] = Math.floor(tmp[1] * SNAP + 0.5);
    z[i] = tmp[2];
    const c = toCameraDir(basis, scene.normals.subarray(i * 3, i * 3 + 3));
    n[i * 3] = c[0];
    n[i * 3 + 1] = c[1];
    n[i * 3 + 2] = c[2];
  }
  return { basis, x, y, z, n };
}

/**
 * Same numbers as projectScene, written into `into` when it is large enough (its arrays may
 * then be longer than the scene needs). The arithmetic is the contract's projectPoint and
 * toCameraDir, operation for operation, with no per-vertex allocation.
 */
export function projectSceneInto(scene: FrameScene, cam: CameraSpec, dir: number, into?: Projected): Projected {
  const basis = cameraBasis(cam, dir);
  const nv = scene.positions.length / 3;
  const out: Projected = into && into.x.length >= nv ? into : { basis, x: new Float64Array(nv), y: new Float64Array(nv), z: new Float64Array(nv), n: new Float64Array(nv * 3) };
  out.basis = basis;
  const { x, y, z, n } = out;
  const pos = scene.positions;
  const nrm = scene.normals;
  const inv = 1 / cam.metres_per_texel;
  const cx = cam.cell_w / 2;
  const gy = cam.ground_y_px + 1;
  const r0 = basis.right[0], r1 = basis.right[1], r2 = basis.right[2];
  const u0 = basis.up[0], u1 = basis.up[1], u2 = basis.up[2];
  const t0 = basis.toward[0], t1 = basis.toward[1], t2 = basis.toward[2];
  for (let i = 0, o = 0; i < nv; i++, o += 3) {
    const p0 = pos[o], p1 = pos[o + 1], p2 = pos[o + 2];
    x[i] = Math.floor((cx + (p0 * r0 + p1 * r1 + p2 * r2) * inv) * SNAP + 0.5);
    y[i] = Math.floor((gy - (p0 * u0 + p1 * u1 + p2 * u2) * inv) * SNAP + 0.5);
    z[i] = (p0 * t0 + p1 * t1 + p2 * t2) * inv;
    const n0 = nrm[o], n1 = nrm[o + 1], n2 = nrm[o + 2];
    n[o] = n0 * r0 + n1 * r1 + n2 * r2;
    n[o + 1] = n0 * u0 + n1 * u1 + n2 * u2;
    n[o + 2] = n0 * t0 + n1 * t1 + n2 * t2;
  }
  return out;
}

export interface SampleBuffers {
  w: number;
  h: number;
  /** Nearest triangle per sub-sample (-1 = empty) and its depth. */
  tri: Int32Array;
  depth: Float64Array;
  /** Per triangle: screen-clockwise vertex order, doubled area, and 1 when seen from behind. */
  order: Int32Array;
  area: Float64Array;
  back: Uint8Array;
}

/** Pooled working memory for one cell size. */
export interface Scratch {
  W: number;
  H: number;
  /** Sub-sample grid size (W * SUB, H * SUB). */
  sw: number;
  sh: number;
  tri: Int32Array;
  depth: Float64Array;
  /** Sub-sample box the last rasterization may have written: [i0, j0, i1, j1], empty when i0 > i1. */
  box: Int32Array;
  order: Int32Array;
  area: Float64Array;
  back: Uint8Array;
  /** 1 for every texel that holds at least one rasterized sub-sample (valid inside `box`). */
  touched: Uint8Array;
  /** Per-texel work arrays (W * H). */
  mark: Uint8Array;
  code: Uint16Array;
  lit: Int8Array;
  flag: Uint8Array;
  m16a: Uint16Array;
  m16b: Uint16Array;
  list: Int32Array;
  list2: Int32Array;
  f0: Float64Array;
  f1: Float64Array;
  f2: Float64Array;
  /** Spare per-texel byte and int planes for passes that need an undo log or a side layer. */
  u8: Uint8Array[];
  i32: Int32Array;
  /** Reusable projection for single-cell renders. */
  proj: Projected | undefined;
}

const scratchPool = new Map<number, Scratch>();

/** The pooled Scratch for a cell size, grown to hold `nt` triangles. */
export function acquireScratch(W: number, H: number, nt: number): Scratch {
  const key = W * 65536 + H;
  let s = scratchPool.get(key);
  if (!s) {
    const sw = W * SUB;
    const sh = H * SUB;
    const N = W * H;
    s = {
      W,
      H,
      sw,
      sh,
      tri: new Int32Array(sw * sh).fill(-1),
      depth: new Float64Array(sw * sh).fill(-Infinity),
      box: Int32Array.of(1, 1, 0, 0),
      order: new Int32Array(0),
      area: new Float64Array(0),
      back: new Uint8Array(0),
      touched: new Uint8Array(N),
      mark: new Uint8Array(N),
      code: new Uint16Array(N),
      lit: new Int8Array(N),
      flag: new Uint8Array(N),
      m16a: new Uint16Array(N),
      m16b: new Uint16Array(N),
      list: new Int32Array(N),
      list2: new Int32Array(N),
      f0: new Float64Array(N),
      f1: new Float64Array(N),
      f2: new Float64Array(N),
      u8: [new Uint8Array(N), new Uint8Array(N), new Uint8Array(N), new Uint8Array(N), new Uint8Array(N), new Uint8Array(N)],
      i32: new Int32Array(N),
      proj: undefined,
    };
    scratchPool.set(key, s);
  }
  if (s.area.length < nt) {
    const cap = Math.max(nt, s.area.length * 2, 1024);
    s.order = new Int32Array(cap * 3);
    s.area = new Float64Array(cap);
    s.back = new Uint8Array(cap);
  }
  return s;
}

/** Number of pooled scratch arenas (one per cell size ever rendered); for tests. */
export function scratchPoolSize(): number {
  return scratchPool.size;
}

/**
 * The rasterizer core. Clears only the box the previous pass dirtied, then fills the nearest
 * triangle per sub-sample. `skip`, when given, is 1 for every triangle to leave out.
 * Bounding box per triangle, edge functions stepped incrementally along each row (exact
 * integers), top-left rule by a -1 bias on the edges that do not own their boundary.
 */
function rasterCore(scene: FrameScene, p: Projected, w: number, h: number, accept: ((tri: number) => boolean) | null, skipGroup: Uint8Array | null, tri: Int32Array, depth: Float64Array, order: Int32Array, area: Float64Array, back: Uint8Array, box: Int32Array, touched: Uint8Array): void {
  const W = w / SUB;
  if (box[0] <= box[2]) {
    for (let j = box[1]; j <= box[3]; j++) {
      const o = j * w;
      tri.fill(-1, o + box[0], o + box[2] + 1);
      depth.fill(-Infinity, o + box[0], o + box[2] + 1);
    }
    for (let ty = box[1] >> 3; ty <= box[3] >> 3; ty++) touched.fill(0, ty * W + (box[0] >> 3), ty * W + (box[2] >> 3) + 1);
  }
  let bi0 = w, bj0 = h, bi1 = -1, bj1 = -1;
  const nt = scene.indices.length / 3;
  const indices = scene.indices;
  const flags = scene.triFlags;
  const sg = scene.triSwitchGroup;
  const px = p.x, py_ = p.y, pz = p.z;
  for (let t = 0; t < nt; t++) {
    if (accept !== null) {
      if (!accept(t)) continue;
    } else if (skipGroup !== null && skipGroup[sg[t]] === 1) continue;
    let i0 = indices[t * 3];
    let i1 = indices[t * 3 + 1];
    let i2 = indices[t * 3 + 2];
    let a2 = (px[i1] - px[i0]) * (py_[i2] - py_[i0]) - (py_[i1] - py_[i0]) * (px[i2] - px[i0]);
    if (a2 === 0) continue;
    let isBack = 0;
    if (a2 < 0) {
      // Front face (counter-clockwise in y-up view): reorder to screen-clockwise.
      const s = i1;
      i1 = i2;
      i2 = s;
      a2 = -a2;
    } else {
      if ((flags[t] & TRI_FLAG.double_sided) === 0) continue;
      isBack = 1;
    }
    back[t] = isBack;
    order[t * 3] = i0;
    order[t * 3 + 1] = i1;
    order[t * 3 + 2] = i2;
    area[t] = a2;
    const x0 = px[i0], y0 = py_[i0], x1 = px[i1], y1 = py_[i1], x2 = px[i2], y2 = py_[i2];
    const minX = x0 < x1 ? (x0 < x2 ? x0 : x2) : x1 < x2 ? x1 : x2;
    const maxX = x0 > x1 ? (x0 > x2 ? x0 : x2) : x1 > x2 ? x1 : x2;
    const minY = y0 < y1 ? (y0 < y2 ? y0 : y2) : y1 < y2 ? y1 : y2;
    const maxY = y0 > y1 ? (y0 > y2 ? y0 : y2) : y1 > y2 ? y1 : y2;
    // STEP is a power of two, so multiplying by its reciprocal is the same exact division
    let iMin = Math.ceil((minX - HALF) * INV_STEP);
    let iMax = Math.floor((maxX - HALF) * INV_STEP);
    let jMin = Math.ceil((minY - HALF) * INV_STEP);
    let jMax = Math.floor((maxY - HALF) * INV_STEP);
    if (iMin < 0) iMin = 0;
    if (iMax > w - 1) iMax = w - 1;
    if (jMin < 0) jMin = 0;
    if (jMax > h - 1) jMax = h - 1;
    if (iMin > iMax || jMin > jMax) continue;
    if (iMin < bi0) bi0 = iMin;
    if (iMax > bi1) bi1 = iMax;
    if (jMin < bj0) bj0 = jMin;
    if (jMax > bj1) bj1 = jMax;
    // E_ab(p) = (bx-ax)(py-ay) - (by-ay)(px-ax) >= 0 inside; top-left edges include E = 0.
    const dx01 = x1 - x0, dy01 = y1 - y0, dx12 = x2 - x1, dy12 = y2 - y1, dx20 = x0 - x2, dy20 = y0 - y2;
    const b01 = dy01 < 0 || (dy01 === 0 && dx01 > 0) ? 0 : -1;
    const b12 = dy12 < 0 || (dy12 === 0 && dx12 > 0) ? 0 : -1;
    const b20 = dy20 < 0 || (dy20 === 0 && dx20 > 0) ? 0 : -1;
    const s01 = dy01 * STEP, s12 = dy12 * STEP, s20 = dy20 * STEP;
    const z0 = pz[i0], z1 = pz[i1], z2 = pz[i2];
    const sx0 = iMin * STEP + HALF;
    const span = iMax - iMin;
    for (let j = jMin; j <= jMax; j++) {
      const sy = j * STEP + HALF;
      let e01 = dx01 * (sy - y0) - dy01 * (sx0 - x0);
      let e12 = dx12 * (sy - y1) - dy12 * (sx0 - x1);
      let e20 = dx20 * (sy - y2) - dy20 * (sx0 - x2);
      // Each edge function falls by its step per sample: e(n) = e - n * s. Solving e(n) + bias >= 0
      // for the three edges gives the row's run [lo, hi] directly. Everything is an exact integer
      // (|e| < 2^53), so floor and ceil of the quotient cannot land on the wrong side.
      let lo = 0;
      let hi = span;
      if (s01 > 0) {
        const q = Math.floor((e01 + b01) / s01);
        if (q < hi) hi = q;
      } else if (s01 < 0) {
        const q = Math.ceil((e01 + b01) / s01);
        if (q > lo) lo = q;
      } else if (e01 + b01 < 0) continue;
      if (s12 > 0) {
        const q = Math.floor((e12 + b12) / s12);
        if (q < hi) hi = q;
      } else if (s12 < 0) {
        const q = Math.ceil((e12 + b12) / s12);
        if (q > lo) lo = q;
      } else if (e12 + b12 < 0) continue;
      if (s20 > 0) {
        const q = Math.floor((e20 + b20) / s20);
        if (q < hi) hi = q;
      } else if (s20 < 0) {
        const q = Math.ceil((e20 + b20) / s20);
        if (q > lo) lo = q;
      } else if (e20 + b20 < 0) continue;
      if (lo > hi) continue;
      e01 -= lo * s01;
      e12 -= lo * s12;
      e20 -= lo * s20;
      let k = j * w + iMin + lo;
      for (let n = lo; n <= hi; n++, k++) {
        const d = (e12 * z0 + e20 * z1 + e01 * z2) / a2;
        if (d > depth[k]) {
          depth[k] = d;
          tri[k] = t;
        }
        e01 -= s01;
        e12 -= s12;
        e20 -= s20;
      }
      const tr = (j >> 3) * W;
      for (let tx = (iMin + lo) >> 3, txe = (iMin + hi) >> 3; tx <= txe; tx++) touched[tr + tx] = 1;
    }
  }
  box[0] = bi0;
  box[1] = bj0;
  box[2] = bi1;
  box[3] = bj1;
}

/** Rasterize every triangle the predicate accepts into the 8x8 sub-sample buffers. */
export function rasterize(scene: FrameScene, p: Projected, cam: CameraSpec, accept: (tri: number) => boolean): SampleBuffers {
  const nt = scene.indices.length / 3;
  const s = acquireScratch(cam.cell_w, cam.cell_h, 0);
  const order = new Int32Array(nt * 3);
  const area = new Float64Array(nt);
  const back = new Uint8Array(nt);
  rasterCore(scene, p, s.sw, s.sh, accept, null, s.tri, s.depth, order, area, back, s.box, s.touched);
  return { w: s.sw, h: s.sh, tri: s.tri, depth: s.depth, order, area, back };
}

/** Pooled rasterization: triangles whose switch group is flagged in `skipGroup` are left out. */
export function rasterizeInto(scene: FrameScene, p: Projected, s: Scratch, skipGroup: Uint8Array | null): void {
  rasterCore(scene, p, s.sw, s.sh, null, skipGroup, s.tri, s.depth, s.order, s.area, s.back, s.box, s.touched);
}

/** Barycentric weights of sub-sample (i, j) in triangle t, in the triangle's stored vertex order. */
export function baryAt(s: SampleBuffers, p: Projected, t: number, i: number, j: number, out: number[]): void {
  const i0 = s.order[t * 3], i1 = s.order[t * 3 + 1], i2 = s.order[t * 3 + 2];
  const px = i * STEP + HALF;
  const py = j * STEP + HALF;
  const e01 = (p.x[i1] - p.x[i0]) * (py - p.y[i0]) - (p.y[i1] - p.y[i0]) * (px - p.x[i0]);
  const e12 = (p.x[i2] - p.x[i1]) * (py - p.y[i1]) - (p.y[i2] - p.y[i1]) * (px - p.x[i1]);
  const e20 = (p.x[i0] - p.x[i2]) * (py - p.y[i2]) - (p.y[i0] - p.y[i2]) * (px - p.x[i2]);
  const a = s.area[t];
  out[0] = e12 / a;
  out[1] = e20 / a;
  out[2] = e01 / a;
}

/** Bresenham line between pixel cells; never produces an L-corner. Calls back with (x, y, t in 0..1). */
export function pixelCleanLine(x0: number, y0: number, x1: number, y1: number, visit: (x: number, y: number, t: number, step: number) => void): void {
  const dx = Math.abs(x1 - x0);
  const dy = Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1;
  const sy = y0 < y1 ? 1 : -1;
  const n = Math.max(dx, dy);
  let err = dx - dy;
  let x = x0;
  let y = y0;
  for (let step = 0; ; step++) {
    visit(x, y, n === 0 ? 0 : step / n, step);
    if (x === x1 && y === y1) break;
    const e2 = 2 * err;
    let moved = false;
    if (e2 > -dy) {
      err -= dy;
      x += sx;
      moved = true;
    }
    if (e2 < dx) {
      err += dx;
      y += sy;
      moved = true;
    }
    if (!moved) break;
  }
}

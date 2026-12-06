/**
 * T3: deterministic orthographic cast-shadow buffer (`shadowMask.ts`).
 *
 * Rasterises triangle meshes and analytic boxes / spheres / capped cylinders (De Chirico stairs, pool
 * ladder rungs, columns, arches) into a pooled `512^2` or `1024^2` Float32 light-space depth map fitted
 * to the occluders, then tests every screen texel's world position against it with a slope-scaled bias
 * (`baseBias + slopeBias * tanTheta`). Output: `0` = crisp cast umbra, `255` = sunlit.
 * Receivers come from `opts.worldPos`, `opts.depth` + the ortho camera, or by ray-casting the scene.
 * Pure TS, no Node imports; only exact IEEE ops (+ - * / sqrt).
 */

export type ShadowVec3 = readonly [number, number, number];

export interface ShadowMesh {
  /** Vertex xyz triples (world units). Without `indices` every 3 vertices form a triangle. */
  readonly positions?: ArrayLike<number>;
  readonly indices?: ArrayLike<number>;
  /** Flat triangle soup: 9 numbers (three xyz vertices) per triangle. */
  readonly triangles?: ArrayLike<number>;
}
/** Axis-aligned box (stair treads, plinths, wall slabs). */
export interface ShadowBox { readonly min: ShadowVec3; readonly max: ShadowVec3 }
export interface ShadowSphere { readonly center: ShadowVec3; readonly radius: number }
/** Capped cylinder from `a` to `b` (columns, ladder rungs, arch voussoirs). */
export interface ShadowCylinder { readonly a: ShadowVec3; readonly b: ShadowVec3; readonly radius: number }

export interface ShadowSceneInput extends ShadowMesh {
  readonly meshes?: readonly ShadowMesh[];
  readonly boxes?: readonly ShadowBox[];
  readonly spheres?: readonly ShadowSphere[];
  readonly cylinders?: readonly ShadowCylinder[];
}

export interface OrthoShadowCamera {
  /** Centre of the image plane (world). */
  readonly position: ShadowVec3;
  /** View direction (world); rays travel along it. */
  readonly forward: ShadowVec3;
  /** Screen-up hint (re-orthogonalised). */
  readonly up: ShadowVec3;
  /** World units spanned by the `w` screen texels. */
  readonly width: number;
  /** World units spanned by the `h` texels. Default `width * h / w` (square texels). */
  readonly height?: number;
  /** Ray-cast hits nearer than this are ignored. Default 0. */
  readonly near?: number;
  /** Depth / hits at or beyond this are background. Default Infinity. */
  readonly far?: number;
}

export interface ShadowMaskOptions {
  /** Receiver world positions (`w * h * 3`); a NaN component marks background (sunlit). */
  readonly worldPos?: Float32Array | Float64Array;
  /** Linear depth along `camera.forward` (`w * h`); non-finite or `>= far` is background. Used when `worldPos` is absent. */
  readonly depth?: Float32Array | Float64Array;
  /** Receiver world normals (`w * h * 3`) for the slope bias; estimated from the receivers otherwise. */
  readonly normals?: Float32Array | Float64Array;
  /** Light-space depth map resolution. Default 512. */
  readonly mapSize?: 512 | 1024;
  /** Constant bias in world units. Default half a map texel. */
  readonly baseBias?: number;
  /** World units of bias per unit `tanTheta` (receiver slope to the light). Default one map texel. */
  readonly slopeBias?: number;
  /** Clamp on `tanTheta`. Default 8. */
  readonly maxSlopeTan?: number;
  /** Write here (`w * h`) instead of allocating. */
  readonly out?: Uint8Array;
}

type V3 = [number, number, number];

const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function unit(a: ArrayLike<number>, what: string): V3 {
  const l = Math.sqrt(dot(a, a));
  if (!(l > 1e-12 && Number.isFinite(l))) throw new Error(`renderDirectionalShadowMask: ${what} must be a finite non-zero vector`);
  return [a[0] / l, a[1] / l, a[2] / l];
}

// ------------------------------------------------------------------ pooled depth maps

const pool = new Map<number, Float32Array>();
function depthMap(n: number): Float32Array {
  let m = pool.get(n);
  if (!m) {
    m = new Float32Array(n * n);
    pool.set(n, m);
  }
  return m;
}

// ------------------------------------------------------------------ scene gathering

function meshTriCount(m: ShadowMesh): number {
  if (m.triangles) {
    if (m.triangles.length % 9) throw new Error('renderDirectionalShadowMask: triangles length must be a multiple of 9');
    return m.triangles.length / 9;
  }
  if (!m.positions) return 0;
  if (m.positions.length % 3) throw new Error('renderDirectionalShadowMask: positions length must be a multiple of 3');
  const count = m.indices ? m.indices.length : m.positions.length / 3;
  if (count % 3) throw new Error('renderDirectionalShadowMask: index/vertex count must be a multiple of 3');
  return count / 3;
}

/** Flatten every mesh to a world-space triangle soup (9 doubles per triangle). */
function gatherTriangles(scene: ShadowSceneInput): Float64Array {
  const meshes: ShadowMesh[] = [scene, ...(scene.meshes ?? [])];
  let n = 0;
  for (const m of meshes) n += meshTriCount(m);
  const tris = new Float64Array(n * 9);
  let o = 0;
  for (const m of meshes) {
    if (m.triangles) {
      for (let i = 0; i < m.triangles.length; i++) tris[o++] = m.triangles[i];
    } else if (m.positions) {
      const p = m.positions;
      const nv = p.length / 3;
      const count = m.indices ? m.indices.length : nv;
      for (let i = 0; i < count; i++) {
        const vi = m.indices ? m.indices[i] : i;
        if (!(Number.isInteger(vi) && vi >= 0 && vi < nv)) throw new Error(`renderDirectionalShadowMask: index ${vi} out of range (${nv} vertices)`);
        tris[o++] = p[vi * 3];
        tris[o++] = p[vi * 3 + 1];
        tris[o++] = p[vi * 3 + 2];
      }
    }
  }
  return tris;
}

// ------------------------------------------------------------------ analytic ray intersections

/** Unit world normal of the last hit returned by a `hit*` function. */
const HN: V3 = [0, 0, 1];

function hitBox(b: ShadowBox, o: ArrayLike<number>, d: ArrayLike<number>, tmin: number): number {
  let t0 = -Infinity;
  let t1 = Infinity;
  let ain = 0, sin_ = 1, aout = 0, sout = 1;
  for (let a = 0; a < 3; a++) {
    const lo = b.min[a] < b.max[a] ? b.min[a] : b.max[a];
    const hi = b.min[a] < b.max[a] ? b.max[a] : b.min[a];
    if (d[a] > -1e-15 && d[a] < 1e-15) {
      if (o[a] < lo || o[a] > hi) return Infinity;
      continue;
    }
    const inv = 1 / d[a];
    let ta = (lo - o[a]) * inv;
    let tb = (hi - o[a]) * inv;
    if (ta > tb) {
      const s = ta;
      ta = tb;
      tb = s;
    }
    if (ta > t0) {
      t0 = ta;
      ain = a;
      sin_ = d[a] > 0 ? -1 : 1;
    }
    if (tb < t1) {
      t1 = tb;
      aout = a;
      sout = d[a] > 0 ? 1 : -1;
    }
  }
  if (t0 > t1) return Infinity;
  const t = t0 >= tmin ? t0 : t1 >= tmin ? t1 : Infinity;
  if (t === Infinity) return t;
  HN[0] = HN[1] = HN[2] = 0;
  if (t === t0) HN[ain] = sin_;
  else HN[aout] = sout;
  return t;
}

function hitSphere(s: ShadowSphere, o: ArrayLike<number>, d: ArrayLike<number>, tmin: number): number {
  const ox = o[0] - s.center[0], oy = o[1] - s.center[1], oz = o[2] - s.center[2];
  const b = ox * d[0] + oy * d[1] + oz * d[2];
  const disc = b * b - (ox * ox + oy * oy + oz * oz - s.radius * s.radius);
  if (disc < 0) return Infinity;
  const q = Math.sqrt(disc);
  let t = -b - q;
  if (t < tmin) t = -b + q;
  if (t < tmin) return Infinity;
  HN[0] = (ox + t * d[0]) / s.radius;
  HN[1] = (oy + t * d[1]) / s.radius;
  HN[2] = (oz + t * d[2]) / s.radius;
  return t;
}

function hitCylinder(c: ShadowCylinder, o: ArrayLike<number>, d: ArrayLike<number>, tmin: number): number {
  const ca: V3 = [c.b[0] - c.a[0], c.b[1] - c.a[1], c.b[2] - c.a[2]];
  const H = Math.sqrt(dot(ca, ca));
  if (!(H > 0)) return Infinity;
  const ax: V3 = [ca[0] / H, ca[1] / H, ca[2] / H];
  const oc: V3 = [o[0] - c.a[0], o[1] - c.a[1], o[2] - c.a[2]];
  const r2 = c.radius * c.radius;
  const card = dot(ax, d);
  const caoc = dot(ax, oc);
  let best = Infinity;
  let side = false;
  const A = 1 - card * card;
  if (A > 1e-12) {
    const B = dot(oc, d) - caoc * card;
    const C = dot(oc, oc) - caoc * caoc - r2;
    const disc = B * B - A * C;
    if (disc >= 0) {
      const q = Math.sqrt(disc);
      for (const t of [(-B - q) / A, (-B + q) / A]) {
        const y = caoc + t * card;
        if (t >= tmin && t < best && y >= 0 && y <= H) {
          best = t;
          side = true;
        }
      }
    }
  }
  let capY = 0;
  if (card > 1e-15 || card < -1e-15) {
    for (const yc of [0, H]) {
      const t = (yc - caoc) / card;
      if (!(t >= tmin && t < best)) continue;
      const px = oc[0] + t * d[0] - ax[0] * yc;
      const py = oc[1] + t * d[1] - ax[1] * yc;
      const pz = oc[2] + t * d[2] - ax[2] * yc;
      if (px * px + py * py + pz * pz <= r2) {
        best = t;
        side = false;
        capY = yc;
      }
    }
  }
  if (best === Infinity) return best;
  if (side) {
    const y = caoc + best * card;
    HN[0] = (oc[0] + best * d[0] - ax[0] * y) / c.radius;
    HN[1] = (oc[1] + best * d[1] - ax[1] * y) / c.radius;
    HN[2] = (oc[2] + best * d[2] - ax[2] * y) / c.radius;
  } else {
    const s = capY === 0 ? -1 : 1;
    HN[0] = ax[0] * s;
    HN[1] = ax[1] * s;
    HN[2] = ax[2] * s;
  }
  return best;
}

/** Moller-Trumbore against triangle `i` of the soup. */
function hitTri(tris: Float64Array, i: number, o: ArrayLike<number>, d: ArrayLike<number>, tmin: number): number {
  const j = i * 9;
  const e1x = tris[j + 3] - tris[j], e1y = tris[j + 4] - tris[j + 1], e1z = tris[j + 5] - tris[j + 2];
  const e2x = tris[j + 6] - tris[j], e2y = tris[j + 7] - tris[j + 1], e2z = tris[j + 8] - tris[j + 2];
  const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (det > -1e-15 && det < 1e-15) return Infinity;
  const inv = 1 / det;
  const sx = o[0] - tris[j], sy = o[1] - tris[j + 1], sz = o[2] - tris[j + 2];
  const u = (sx * px + sy * py + sz * pz) * inv;
  if (u < 0 || u > 1) return Infinity;
  const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
  const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
  if (v < 0 || u + v > 1) return Infinity;
  const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
  if (t < tmin) return Infinity;
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
  const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
  HN[0] = nx / nl;
  HN[1] = ny / nl;
  HN[2] = nz / nl;
  return t;
}

/** Nearest hit of the whole scene; leaves its normal in `nOut`. */
function castScene(scene: ShadowSceneInput, tris: Float64Array, o: ArrayLike<number>, d: ArrayLike<number>, tmin: number, nOut: V3): number {
  let best = Infinity;
  const keep = (t: number): void => {
    if (t < best) {
      best = t;
      nOut[0] = HN[0];
      nOut[1] = HN[1];
      nOut[2] = HN[2];
    }
  };
  for (let i = 0; i < tris.length / 9; i++) keep(hitTri(tris, i, o, d, tmin));
  for (const b of scene.boxes ?? []) keep(hitBox(b, o, d, tmin));
  for (const s of scene.spheres ?? []) keep(hitSphere(s, o, d, tmin));
  for (const c of scene.cylinders ?? []) keep(hitCylinder(c, o, d, tmin));
  return best;
}

// ------------------------------------------------------------------ entry point

/**
 * Orthographic directional-light cast-shadow mask for `w x h` screen texels.
 * `lightDir` points toward the light (world). Returns `w * h` bytes: `0` = umbra, `255` = sunlit.
 * Surfaces facing away from the light (known or estimated normal) are umbra too.
 */
export function renderDirectionalShadowMask(
  scene: ShadowSceneInput,
  lightDir: readonly [number, number, number],
  camera: OrthoShadowCamera,
  w: number,
  h: number,
  opts: ShadowMaskOptions = {},
): Uint8Array {
  if (!(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0)) throw new Error(`renderDirectionalShadowMask: bad size ${w}x${h}`);
  const n = w * h;
  const out = opts.out ?? new Uint8Array(n);
  if (out.length !== n) throw new Error(`renderDirectionalShadowMask: out has ${out.length} bytes, need ${n}`);
  if (opts.worldPos && opts.worldPos.length !== n * 3) throw new Error('renderDirectionalShadowMask: worldPos must be w*h*3');
  if (opts.depth && opts.depth.length !== n) throw new Error('renderDirectionalShadowMask: depth must be w*h');
  if (opts.normals && opts.normals.length !== n * 3) throw new Error('renderDirectionalShadowMask: normals must be w*h*3');
  const N = opts.mapSize ?? 512;
  if (N !== 512 && N !== 1024) throw new Error(`renderDirectionalShadowMask: mapSize must be 512 or 1024, got ${N}`);

  // Light basis: f = direction light travels, (u, v) span the map.
  const L = unit(lightDir, 'lightDir');
  const f: V3 = [-L[0], -L[1], -L[2]];
  const lu = unit(cross(f[1] < 0.99 && f[1] > -0.99 ? [0, 1, 0] : [1, 0, 0], f), 'light basis');
  const lv = cross(f, lu);

  // Camera basis.
  const cf = unit(camera.forward, 'camera.forward');
  const cr = unit(cross(cf, camera.up), 'camera.forward x camera.up');
  const cu = cross(cr, cf);
  const camW = camera.width;
  const camH = camera.height ?? (camW * h) / w;
  if (!(camW > 0 && camH > 0)) throw new Error('renderDirectionalShadowMask: camera width/height must be > 0');
  const far = camera.far ?? Infinity;
  const near = camera.near ?? 0;

  const tris = gatherTriangles(scene);
  const boxes = scene.boxes ?? [];
  const spheres = scene.spheres ?? [];
  const cyls = scene.cylinders ?? [];

  // Light-space bounds of every occluder.
  let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity, dMin = Infinity;
  const grow = (x: number, y: number, z: number, r: number): void => {
    const U = x * lu[0] + y * lu[1] + z * lu[2];
    const V = x * lv[0] + y * lv[1] + z * lv[2];
    const D = x * f[0] + y * f[1] + z * f[2];
    if (U - r < uMin) uMin = U - r;
    if (U + r > uMax) uMax = U + r;
    if (V - r < vMin) vMin = V - r;
    if (V + r > vMax) vMax = V + r;
    if (D - r < dMin) dMin = D - r;
  };
  for (let i = 0; i < tris.length; i += 3) grow(tris[i], tris[i + 1], tris[i + 2], 0);
  for (const b of boxes) for (let c = 0; c < 8; c++) grow(c & 1 ? b.max[0] : b.min[0], c & 2 ? b.max[1] : b.min[1], c & 4 ? b.max[2] : b.min[2], 0);
  for (const s of spheres) grow(s.center[0], s.center[1], s.center[2], s.radius);
  for (const c of cyls) {
    grow(c.a[0], c.a[1], c.a[2], c.radius);
    grow(c.b[0], c.b[1], c.b[2], c.radius);
  }
  const hasMap = uMin <= uMax && Number.isFinite(uMin + uMax + vMin + vMax + dMin);
  const span = Math.max(uMax - uMin, vMax - vMin);
  const texel = hasMap && span > 0 ? span / (N - 2) : 1;
  const u0 = uMin - texel;
  const v0 = vMin - texel;
  const D0 = dMin - texel;
  const map = depthMap(N);

  if (hasMap) {
    // Depths are stored relative to D0 so Float32 keeps precision far from the origin.
    map.fill(Infinity);
    const xs = [0, 0, 0], ys = [0, 0, 0], ds = [0, 0, 0];
    for (let t = 0; t < tris.length; t += 9) {
      for (let k = 0; k < 3; k++) {
        const x = tris[t + k * 3], y = tris[t + k * 3 + 1], z = tris[t + k * 3 + 2];
        xs[k] = (x * lu[0] + y * lu[1] + z * lu[2] - u0) / texel;
        ys[k] = (x * lv[0] + y * lv[1] + z * lv[2] - v0) / texel;
        ds[k] = x * f[0] + y * f[1] + z * f[2] - D0;
      }
      const area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0]);
      if (area > -1e-12 && area < 1e-12) continue; // edge-on to the light: casts no area
      const ix0 = Math.max(0, Math.floor(Math.min(xs[0], xs[1], xs[2]) - 0.5));
      const ix1 = Math.min(N - 1, Math.ceil(Math.max(xs[0], xs[1], xs[2]) - 0.5));
      const iy0 = Math.max(0, Math.floor(Math.min(ys[0], ys[1], ys[2]) - 0.5));
      const iy1 = Math.min(N - 1, Math.ceil(Math.max(ys[0], ys[1], ys[2]) - 0.5));
      for (let iy = iy0; iy <= iy1; iy++) {
        const py = iy + 0.5;
        for (let ix = ix0; ix <= ix1; ix++) {
          const px = ix + 0.5;
          const w0 = ((xs[1] - px) * (ys[2] - py) - (xs[2] - px) * (ys[1] - py)) / area;
          const w1 = ((xs[2] - px) * (ys[0] - py) - (xs[0] - px) * (ys[2] - py)) / area;
          const w2 = 1 - w0 - w1;
          if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
          const dd = w0 * ds[0] + w1 * ds[1] + w2 * ds[2];
          const m = iy * N + ix;
          if (dd < map[m]) map[m] = dd;
        }
      }
    }
    // Analytic primitives: one ray per map texel inside the primitive's light-space footprint.
    const o: V3 = [0, 0, 0];
    const rasterPrim = (cU: number[], cV: number[], hit: (o: V3) => number): void => {
      const ix0 = Math.max(0, Math.floor((Math.min(...cU) - u0) / texel));
      const ix1 = Math.min(N - 1, Math.floor((Math.max(...cU) - u0) / texel));
      const iy0 = Math.max(0, Math.floor((Math.min(...cV) - v0) / texel));
      const iy1 = Math.min(N - 1, Math.floor((Math.max(...cV) - v0) / texel));
      for (let iy = iy0; iy <= iy1; iy++) {
        const V = v0 + (iy + 0.5) * texel;
        for (let ix = ix0; ix <= ix1; ix++) {
          const U = u0 + (ix + 0.5) * texel;
          o[0] = lu[0] * U + lv[0] * V + f[0] * D0;
          o[1] = lu[1] * U + lv[1] * V + f[1] * D0;
          o[2] = lu[2] * U + lv[2] * V + f[2] * D0;
          const t = hit(o);
          const m = iy * N + ix;
          if (t < map[m]) map[m] = t;
        }
      }
    };
    const proj = (p: ShadowVec3, r: number, cU: number[], cV: number[]): void => {
      const U = dot(p, lu), V = dot(p, lv);
      cU.push(U - r, U + r);
      cV.push(V - r, V + r);
    };
    for (const b of boxes) {
      const cU: number[] = [], cV: number[] = [];
      for (let c = 0; c < 8; c++) proj([c & 1 ? b.max[0] : b.min[0], c & 2 ? b.max[1] : b.min[1], c & 4 ? b.max[2] : b.min[2]], 0, cU, cV);
      rasterPrim(cU, cV, (p) => hitBox(b, p, f, 0));
    }
    for (const s of spheres) {
      const cU: number[] = [], cV: number[] = [];
      proj(s.center, s.radius, cU, cV);
      rasterPrim(cU, cV, (p) => hitSphere(s, p, f, 0));
    }
    for (const c of cyls) {
      const cU: number[] = [], cV: number[] = [];
      proj(c.a, c.radius, cU, cV);
      proj(c.b, c.radius, cU, cV);
      rasterPrim(cU, cV, (p) => hitCylinder(c, p, f, 0));
    }
  }

  const baseBias = opts.baseBias ?? 0.5 * texel;
  const slopeBias = opts.slopeBias ?? texel;
  const maxTan = opts.maxSlopeTan ?? 8;
  const wp = opts.worldPos;
  const dep = opts.depth;
  const nrm = opts.normals;

  // Receiver positions (NaN = background) and normals (NaN = unknown).
  const P = new Float64Array(n * 3);
  const Nn = new Float64Array(n * 3).fill(NaN);
  const o: V3 = [0, 0, 0];
  const hn: V3 = [0, 0, 1];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      const sx = ((x + 0.5) / w - 0.5) * camW;
      const sy = (0.5 - (y + 0.5) / h) * camH;
      for (let c = 0; c < 3; c++) o[c] = camera.position[c] + cr[c] * sx + cu[c] * sy;
      let t = NaN;
      if (wp) {
        for (let c = 0; c < 3; c++) P[k * 3 + c] = wp[k * 3 + c];
        continue;
      } else if (dep) {
        const z = dep[k];
        t = Number.isFinite(z) && z < far ? z : NaN;
      } else {
        const hit = castScene(scene, tris, o, cf, near, hn);
        if (hit < far) {
          t = hit;
          const s = dot(hn, cf) > 0 ? -1 : 1; // face the camera
          for (let c = 0; c < 3; c++) Nn[k * 3 + c] = hn[c] * s;
        }
      }
      for (let c = 0; c < 3; c++) P[k * 3 + c] = o[c] + cf[c] * t;
    }
  }
  if (nrm) for (let i = 0; i < n * 3; i++) Nn[i] = nrm[i];
  else if (wp || dep) {
    // Finite-difference normals from neighbouring receivers, oriented toward the camera.
    const valid = (q: number): boolean => P[q * 3] === P[q * 3] && P[q * 3 + 1] === P[q * 3 + 1] && P[q * 3 + 2] === P[q * 3 + 2];
    const diff = (k: number, a: number, b: number, d: V3): boolean => {
      const ok = (q: number): boolean => q >= 0 && valid(q);
      let best = Infinity;
      for (const [p, q] of [[a, k], [k, b]]) {
        if (!ok(p) || !ok(q)) continue;
        const dx = P[q * 3] - P[p * 3], dy = P[q * 3 + 1] - P[p * 3 + 1], dz = P[q * 3 + 2] - P[p * 3 + 2];
        const l = dx * dx + dy * dy + dz * dz;
        if (l < best) {
          best = l;
          d[0] = dx;
          d[1] = dy;
          d[2] = dz;
        }
      }
      return best < Infinity;
    };
    const dx: V3 = [0, 0, 0], dy: V3 = [0, 0, 0];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const k = y * w + x;
        if (!valid(k)) continue;
        if (!diff(k, x > 0 ? k - 1 : -1, x + 1 < w ? k + 1 : -1, dx) || !diff(k, y > 0 ? k - w : -1, y + 1 < h ? k + w : -1, dy)) continue;
        const c = cross(dx, dy);
        const l = Math.sqrt(dot(c, c));
        if (!(l > 0)) continue;
        const s = dot(c, cf) > 0 ? -1 : 1;
        for (let a = 0; a < 3; a++) Nn[k * 3 + a] = (c[a] / l) * s;
      }
    }
  }

  for (let k = 0; k < n; k++) {
    const px = P[k * 3], py = P[k * 3 + 1], pz = P[k * 3 + 2];
    if (!(px === px && py === py && pz === pz)) {
      out[k] = 255;
      continue;
    }
    let tanT = 1;
    const nx = Nn[k * 3];
    if (nx === nx) {
      const cosT = nx * L[0] + Nn[k * 3 + 1] * L[1] + Nn[k * 3 + 2] * L[2];
      if (cosT <= 0) {
        out[k] = 0; // faces away from the light
        continue;
      }
      tanT = Math.sqrt(Math.max(0, 1 - cosT * cosT)) / cosT;
    }
    if (tanT > maxTan) tanT = maxTan;
    if (!hasMap) {
      out[k] = 255;
      continue;
    }
    const ix = Math.floor((px * lu[0] + py * lu[1] + pz * lu[2] - u0) / texel);
    const iy = Math.floor((px * lv[0] + py * lv[1] + pz * lv[2] - v0) / texel);
    if (ix < 0 || iy < 0 || ix >= N || iy >= N) {
      out[k] = 255;
      continue;
    }
    const D = px * f[0] + py * f[1] + pz * f[2] - D0;
    out[k] = map[iy * N + ix] < D - (baseBias + slopeBias * tanT) ? 0 : 255;
  }
  return out;
}

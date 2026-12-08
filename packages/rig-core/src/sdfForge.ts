/**
 * sdfForge — Clean-Room Declarative CSG/SDF Hard-Surface Prop & Set Builder.
 *
 * Evaluates a JSON op-tree onto a deterministic `48^3..96^3` `Float64Array` SDF grid
 * with zero per-voxel heap allocations, then extracts a closed, watertight 2-manifold
 * triangle mesh via QEF-regularized Crease-Aware Dual-Contouring / Surface-Nets
 * (`> 60 deg` hard-surface dihedral normals preserved without wax-melting).
 *
 * Includes:
 *   - Primitives: `rrect_prism`, `cylinder`, `capsule`, `lathe`, `tube_sweep`, `foliage_tuft`, `ortho_hull`
 *   - CSG & domain ops: `union`, `bevel_edges` (`smin`), `engrave` (`subtract`), `shell`, `mirror_x`, `array_radial`
 *   - Semantic Material Part IDs (`MAT_MATTE..MAT_FOLIAGE`)
 *   - Analytical projected 2D planar/box decals (`evalProjectedDecalAt`)
 *   - Named attachment sockets (`Head`, `RightHand`, `UpperChest`, `Ground`)
 *   - Zero-token-on-pass Craftsmanship Linter (`lintSdfPropMesh`) detecting
 *     `FLOATING_PART`, `SELF_INTERSECTION`, and `SILHOUETTE_COLLAPSE_8DIR`.
 */
import {
  DEG2RAD,
  DIR_YAW_DEG,
  FrameSceneBuilder,
  OCCLUSION_GROUP,
  PART_CLASS,
  PI,
  RAD2DEG,
  TAU,
  Xoshiro128,
  acos,
  atan2,
  clamp,
  clamp01,
  cos,
  mod,
  qConj,
  qFromAxisAngle,
  qMul,
  qNormalize,
  qRotate,
  sin,
  smin,
  smoothstep,
  splineVec,
  vAdd,
  vCross,
  vDot,
  vLen,
  vNormalize,
  vScale,
  vSub,
  type FrameScene,
  type Quat,
  type Vec3,
} from '@sakugra/contracts';

const IDENT_Q: Quat = [0, 0, 0, 1];

// ---------------------------------------------------------------------------
// Semantic Material Part IDs & Sockets
// ---------------------------------------------------------------------------

export const MAT_MATTE = 1 as const;
export const MAT_STONE = 2 as const;
export const MAT_GLASS = 3 as const;
export const MAT_ACCENT = 4 as const;
export const MAT_CHROME = 5 as const;
export const MAT_FOLIAGE = 6 as const;

export const SDF_MATERIAL_IDS = {
  MAT_MATTE,
  MAT_STONE,
  MAT_GLASS,
  MAT_ACCENT,
  MAT_CHROME,
  MAT_FOLIAGE,
} as const;

export type SdfMaterialId =
  | typeof MAT_MATTE
  | typeof MAT_STONE
  | typeof MAT_GLASS
  | typeof MAT_ACCENT
  | typeof MAT_CHROME
  | typeof MAT_FOLIAGE;

export const SDF_ATTACHMENT_SOCKETS = ['Head', 'RightHand', 'UpperChest', 'Ground'] as const;
export type SdfAttachmentSocketName = (typeof SDF_ATTACHMENT_SOCKETS)[number];

export interface SdfSocketSpec {
  pos: Vec3;
  rot?: Quat;
}

// ---------------------------------------------------------------------------
// Declarative JSON Op-Tree Schema
// ---------------------------------------------------------------------------

export interface SdfTransformProps {
  translate?: Vec3;
  /** Euler XYZ rotation in degrees (`Rx * Ry * Rz`). */
  rotateDeg?: Vec3;
  /** Uniform scale factor (`> 0`). */
  scale?: number;
  material?: SdfMaterialId;
}

export interface SdfRRectPrismNode extends SdfTransformProps {
  op: 'rrect_prism';
  /** Half-extents `[hx, hy, hz]` in metres (or omit if `size` full extents provided). */
  halfSize?: Vec3;
  /** Full extents `[wx, wy, wz]` in metres. */
  size?: Vec3;
  cornerRadius?: number;
}

export interface SdfCylinderNode extends SdfTransformProps {
  op: 'cylinder';
  radius: number;
  radiusTop?: number;
  height: number;
  /** Optional polygonal facet count (`>= 3`) for faceted hard-surface prisms/lanterns. */
  sides?: number;
}

export interface SdfCapsuleNode extends SdfTransformProps {
  op: 'capsule';
  a: Vec3;
  b: Vec3;
  radius: number;
  radiusB?: number;
}

export interface SdfLatheNode extends SdfTransformProps {
  op: 'lathe';
  /** 2D revolution profile points `[radius >= 0, y]` ordered from bottom to top. */
  profile: readonly [number, number][];
  /** Optional facet count (`>= 3`) turning smooth revolution into crisp faceted planes. */
  facets?: number;
}

export interface SdfTubeSweepNode extends SdfTransformProps {
  op: 'tube_sweep';
  path: readonly Vec3[];
  radius: number;
  radiusEnd?: number;
  smooth?: boolean;
  squareSection?: boolean;
}

export interface SdfFoliageTuftNode extends SdfTransformProps {
  op: 'foliage_tuft';
  radius: number;
  height?: number;
  lobes?: number;
  seed?: number;
}

export type OrthoViewAxis = 'x' | 'y' | 'z' | '-x' | '-y' | '-z';

export interface OrthoSilhouetteView {
  axis: OrthoViewAxis;
  width: number;
  height: number;
  /** Binary occupancy mask (`width * height`, row-major, `> 0` = inside silhouette). */
  mask: readonly number[] | Uint8Array;
  /** World/local 2D bounds `[uMin, vMin, uMax, vMax]` covered by the mask. */
  bounds: [number, number, number, number];
}

export interface SdfOrthoHullNode extends SdfTransformProps {
  op: 'ortho_hull';
  /** 2 to 6 orthographic silhouette views intersected via exact 2D signed EDT. */
  views: readonly OrthoSilhouetteView[];
  /** Optional hollow wall thickness (metres). */
  shellThickness?: number;
  /** Safety tag: throws if set to an organic face or acting character category. */
  subjectTag?: string;
}

export interface SdfUnionNode extends SdfTransformProps {
  op: 'union';
  children: readonly SdfNode[];
}

export interface SdfBevelEdgesNode extends SdfTransformProps {
  op: 'bevel_edges';
  radius: number;
  children: readonly SdfNode[];
}

export interface SdfEngraveNode extends SdfTransformProps {
  op: 'engrave';
  base: SdfNode;
  tool: SdfNode;
  bevelRadius?: number;
}

export interface SdfShellNode extends SdfTransformProps {
  op: 'shell';
  child: SdfNode;
  thickness: number;
  /** Optional Y height above which the shell opens cleanly (e.g. chalice / open brazier). */
  openAboveY?: number;
}

export interface SdfMirrorXNode extends SdfTransformProps {
  op: 'mirror_x';
  child: SdfNode;
  offset?: number;
}

export interface SdfArrayRadialNode extends SdfTransformProps {
  op: 'array_radial';
  count: number;
  child: SdfNode;
  radiusOffset?: number;
}

export type SdfNode =
  | SdfRRectPrismNode
  | SdfCylinderNode
  | SdfCapsuleNode
  | SdfLatheNode
  | SdfTubeSweepNode
  | SdfFoliageTuftNode
  | SdfOrthoHullNode
  | SdfUnionNode
  | SdfBevelEdgesNode
  | SdfEngraveNode
  | SdfShellNode
  | SdfMirrorXNode
  | SdfArrayRadialNode;

// ---------------------------------------------------------------------------
// Analytical Projected 2D Planar & Box Decals
// ---------------------------------------------------------------------------

export type DecalMotifKind = 'ring_seal' | 'diamond_crest' | 'cross_emblem' | 'stripe_band';

export interface SdfProjectedDecalSpec {
  id: string;
  mode: 'planar' | 'box';
  /** Center of the decal projection box in prop space. */
  origin: Vec3;
  /** Outward surface normal the planar decal faces (e.g. `[0, 0, 1]`). Ignored in `box` mode. */
  normal?: Vec3;
  /** Half-extents `[uHalf, vHalf, depthHalf]` of the decal volume (metres). */
  halfExtents: Vec3;
  motif: DecalMotifKind;
  materialId: SdfMaterialId;
  /** Stroke half-width in normalized UV `[-1, 1]` units (default `0.14`). */
  strokeWidthUv?: number;
  /** Minimum `dot(surfaceNormal, decalNormal)` for planar decals (default `0.35`). */
  minNormalDot?: number;
}

export interface DecalEvalResult {
  hit: boolean;
  decalId: string | null;
  materialId: SdfMaterialId | null;
  signedDistanceUv: number;
  coverage: number;
  uv: [number, number];
}

function evalDecalMotifSdf2D(motif: DecalMotifKind, u: number, v: number, strokeHalf: number): number {
  if (motif === 'ring_seal') {
    const r = Math.sqrt(u * u + v * v);
    const outerRing = Math.abs(r - 0.68) - strokeHalf;
    const innerDot = r - strokeHalf * 1.25;
    return Math.min(outerRing, innerDot);
  }
  if (motif === 'diamond_crest') {
    const manhattan = Math.abs(u) + Math.abs(v);
    return Math.abs(manhattan - 0.65) - strokeHalf;
  }
  if (motif === 'cross_emblem') {
    const barH = Math.max(Math.abs(u) - 0.72, Math.abs(v) - strokeHalf);
    const barV = Math.max(Math.abs(v) - 0.72, Math.abs(u) - strokeHalf);
    return Math.min(barH, barV);
  }
  // stripe_band
  return Math.abs(v) - strokeHalf * 1.5;
}

/**
 * Analytically evaluates a list of projected 2D planar or triplanar-box decals at
 * surface point `point` and outward unit normal `normal`.
 */
export function evalProjectedDecalAt(
  decals: readonly SdfProjectedDecalSpec[],
  point: Vec3,
  normal: Vec3,
): DecalEvalResult {
  for (let i = 0; i < decals.length; i++) {
    const d = decals[i];
    const relX = point[0] - d.origin[0];
    const relY = point[1] - d.origin[1];
    const relZ = point[2] - d.origin[2];
    const hx = Math.max(1e-6, d.halfExtents[0]);
    const hy = Math.max(1e-6, d.halfExtents[1]);
    const hz = Math.max(1e-6, d.halfExtents[2]);

    let u = 0;
    let v = 0;
    if (d.mode === 'planar') {
      const nDir = vNormalize(d.normal ?? [0, 0, 1], [0, 0, 1]);
      if (vDot(normal, nDir) < (d.minNormalDot ?? 0.35)) continue;
      const upRef: Vec3 = Math.abs(nDir[1]) < 0.92 ? [0, 1, 0] : [0, 0, 1];
      const uAxis = vNormalize(vCross(upRef, nDir), [1, 0, 0]);
      const vAxis = vNormalize(vCross(nDir, uAxis), [0, 1, 0]);
      const depth = relX * nDir[0] + relY * nDir[1] + relZ * nDir[2];
      if (Math.abs(depth) > hz) continue;
      u = (relX * uAxis[0] + relY * uAxis[1] + relZ * uAxis[2]) / hx;
      v = (relX * vAxis[0] + relY * vAxis[1] + relZ * vAxis[2]) / hy;
    } else {
      // Triplanar box decal: choose dominant surface normal axis.
      if (Math.abs(relX) > hx || Math.abs(relY) > hy || Math.abs(relZ) > hz) continue;
      const ax = Math.abs(normal[0]);
      const ay = Math.abs(normal[1]);
      const az = Math.abs(normal[2]);
      if (az >= ax && az >= ay) {
        u = relX / hx;
        v = relY / hy;
      } else if (ax >= ay) {
        u = relZ / hz;
        v = relY / hy;
      } else {
        u = relX / hx;
        v = relZ / hz;
      }
    }

    if (Math.abs(u) > 1 || Math.abs(v) > 1) continue;
    const strokeHalf = d.strokeWidthUv ?? 0.14;
    const sdf2d = evalDecalMotifSdf2D(d.motif, u, v, strokeHalf);
    if (sdf2d <= 0) {
      return {
        hit: true,
        decalId: d.id,
        materialId: d.materialId,
        signedDistanceUv: sdf2d,
        coverage: clamp01(1 - smoothstep(-strokeHalf, 0, sdf2d) * 0.25),
        uv: [u, v],
      };
    }
  }
  return {
    hit: false,
    decalId: null,
    materialId: null,
    signedDistanceUv: Infinity,
    coverage: 0,
    uv: [0, 0],
  };
}

// ---------------------------------------------------------------------------
// Exact 2D Separable Signed EDT for `ortho_hull` (Felzenszwalb-Huttenlocher)
// ---------------------------------------------------------------------------

function edt1D(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -1e20;
  z[1] = 1e20;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e20;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    d[q] = dx * dx + f[v[k]];
  }
}

function computeSignedEdt2D(
  mask: readonly number[] | Uint8Array,
  w: number,
  h: number,
  pixelSizeU: number,
  pixelSizeV: number,
): Float64Array {
  const INF = 1e12;
  const computeUnsigned = (insideTarget: boolean): Float64Array => {
    const grid = new Float64Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const isInside = mask[i] > 0;
      grid[i] = isInside === insideTarget ? 0 : INF;
    }
    const maxDim = Math.max(w, h);
    const f = new Float64Array(maxDim);
    const d = new Float64Array(maxDim);
    const v = new Int32Array(maxDim);
    const z = new Float64Array(maxDim + 1);

    // Columns
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) f[y] = grid[y * w + x];
      edt1D(f, h, d, v, z);
      for (let y = 0; y < h; y++) grid[y * w + x] = d[y] * (pixelSizeV * pixelSizeV);
    }
    // Rows (scale f into pixel^2 units of u before parabola envelope, then multiply back)
    const invU2 = 1 / (pixelSizeU * pixelSizeU);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) f[x] = grid[row + x] * invU2;
      edt1D(f, w, d, v, z);
      for (let x = 0; x < w; x++) grid[row + x] = Math.sqrt(d[x]) * pixelSizeU;
    }
    return grid;
  };

  const distToInside = computeUnsigned(true);
  const distToOutside = computeUnsigned(false);
  const signed = new Float64Array(w * h);
  const halfDiag = 0.5 * Math.sqrt(pixelSizeU * pixelSizeU + pixelSizeV * pixelSizeV);
  for (let i = 0; i < w * h; i++) {
    signed[i] = mask[i] > 0 ? -(distToOutside[i] - halfDiag) : distToInside[i] - halfDiag;
  }
  return signed;
}

// ---------------------------------------------------------------------------
// Zero-Allocation Compiled SDF Tree Evaluator
// ---------------------------------------------------------------------------

interface CompiledTransform {
  hasXf: boolean;
  tx: number;
  ty: number;
  tz: number;
  // Inverse rotation rows (r0..r8) so local = R^T * (p - t) / scale
  r00: number;
  r01: number;
  r02: number;
  r10: number;
  r11: number;
  r12: number;
  r20: number;
  r21: number;
  r22: number;
  scale: number;
  invScale: number;
}

function compileTransform(node: SdfTransformProps): CompiledTransform {
  const tx = node.translate ? node.translate[0] : 0;
  const ty = node.translate ? node.translate[1] : 0;
  const tz = node.translate ? node.translate[2] : 0;
  const scale = node.scale ?? 1;
  if (!(scale > 0)) throw new Error('compileSdfPropRecipe: node scale must be > 0');
  const invScale = 1 / scale;
  const hasRot =
    node.rotateDeg !== undefined &&
    (node.rotateDeg[0] !== 0 || node.rotateDeg[1] !== 0 || node.rotateDeg[2] !== 0);
  const hasXf = hasRot || tx !== 0 || ty !== 0 || tz !== 0 || scale !== 1;
  if (!hasRot) {
    return {
      hasXf,
      tx,
      ty,
      tz,
      r00: 1,
      r01: 0,
      r02: 0,
      r10: 0,
      r11: 1,
      r12: 0,
      r20: 0,
      r21: 0,
      r22: 1,
      scale,
      invScale,
    };
  }
  const rx = qFromAxisAngle([1, 0, 0], node.rotateDeg![0] * DEG2RAD);
  const ry = qFromAxisAngle([0, 1, 0], node.rotateDeg![1] * DEG2RAD);
  const rz = qFromAxisAngle([0, 0, 1], node.rotateDeg![2] * DEG2RAD);
  const qInv = qConj(qNormalize(qMul(qMul(rx, ry), rz)));
  const e0 = qRotate(qInv, [1, 0, 0]);
  const e1 = qRotate(qInv, [0, 1, 0]);
  const e2 = qRotate(qInv, [0, 0, 1]);
  // Columns of R^T are e0, e1, e2
  return {
    hasXf,
    tx,
    ty,
    tz,
    r00: e0[0],
    r01: e1[0],
    r02: e2[0],
    r10: e0[1],
    r11: e1[1],
    r12: e2[1],
    r20: e0[2],
    r21: e1[2],
    r22: e2[2],
    scale,
    invScale,
  };
}

interface EvalScratch {
  d: number;
  mat: SdfMaterialId;
}

type CompiledEvalFn = (x: number, y: number, z: number, out: EvalScratch) => void;

function buildPolygonNormals(sides: number): { nx: Float64Array; nz: Float64Array } {
  const nx = new Float64Array(sides);
  const nz = new Float64Array(sides);
  for (let k = 0; k < sides; k++) {
    const a = (TAU * k) / sides;
    nx[k] = cos(a);
    nz[k] = sin(a);
  }
  return { nx, nz };
}

function polygonalApothemCoord(x: number, z: number, nx: Float64Array, nz: Float64Array): number {
  let best = -Infinity;
  for (let k = 0; k < nx.length; k++) {
    const d = x * nx[k] + z * nz[k];
    if (d > best) best = d;
  }
  return best < 0 ? 0 : best;
}

/** Exact 2D signed distance to a closed polygon `(polyR[k], polyY[k])` (`k = 0..M-1`). */
function sdPolygon2D(px: number, py: number, polyR: Float64Array, polyY: Float64Array): number {
  const n = polyR.length;
  let dMin2 = Infinity;
  let s = 1;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ex = polyR[j] - polyR[i];
    const ey = polyY[j] - polyY[i];
    const wx = px - polyR[i];
    const wy = py - polyY[i];
    const ee = ex * ex + ey * ey;
    const t = ee > 1e-14 ? clamp01((wx * ex + wy * ey) / ee) : 0;
    const bx = wx - ex * t;
    const by = wy - ey * t;
    const d2 = bx * bx + by * by;
    if (d2 < dMin2) dMin2 = d2;

    const c1 = py >= polyY[i];
    const c2 = py < polyY[j];
    const c3 = ex * wy > ey * wx;
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
  }
  return s * Math.sqrt(dMin2);
}

const ORGANIC_GUARD_WORDS = ['portrait', 'face', 'head_sculpt', 'humanoid', 'actor', 'character', 'mocap'];

function compileNode(node: SdfNode, inheritedMat: SdfMaterialId): CompiledEvalFn {
  const xf = compileTransform(node);
  const mat = node.material ?? inheritedMat;

  let evalLocal: CompiledEvalFn;

  switch (node.op) {
    case 'rrect_prism': {
      const hs: Vec3 = node.halfSize
        ? [node.halfSize[0], node.halfSize[1], node.halfSize[2]]
        : node.size
          ? [node.size[0] * 0.5, node.size[1] * 0.5, node.size[2] * 0.5]
          : [0.2, 0.2, 0.2];
      const cr = clamp(node.cornerRadius ?? 0, 0, Math.min(hs[0], hs[1], hs[2]) * 0.95);
      const bx = hs[0] - cr;
      const by = hs[1] - cr;
      const bz = hs[2] - cr;
      evalLocal = (x, y, z, out) => {
        const qx = Math.abs(x) - bx;
        const qy = Math.abs(y) - by;
        const qz = Math.abs(z) - bz;
        const ox = qx > 0 ? qx : 0;
        const oy = qy > 0 ? qy : 0;
        const oz = qz > 0 ? qz : 0;
        const outside = Math.sqrt(ox * ox + oy * oy + oz * oz);
        const m = qx > qy ? (qx > qz ? qx : qz) : qy > qz ? qy : qz;
        const inside = m < 0 ? m : 0;
        out.d = outside + inside - cr;
        out.mat = mat;
      };
      break;
    }

    case 'cylinder': {
      const r0 = Math.max(1e-4, node.radius);
      const r1 = Math.max(1e-4, node.radiusTop ?? node.radius);
      const hh = Math.max(1e-4, node.height * 0.5);
      const sides = node.sides && node.sides >= 3 ? Math.floor(node.sides) : 0;
      const cosHalf = sides >= 3 ? cos(PI / sides) : 1;
      const polyN = sides >= 3 ? buildPolygonNormals(sides) : null;
      const inv2Hh = 1 / (2 * hh);
      evalLocal = (x, y, z, out) => {
        const uFrac = clamp01((y + hh) * inv2Hh);
        const rTarget = (r0 + (r1 - r0) * uFrac) * cosHalf;
        const rr = polyN ? polygonalApothemCoord(x, z, polyN.nx, polyN.nz) : Math.sqrt(x * x + z * z);
        const dr = rr - rTarget;
        const dy = Math.abs(y) - hh;
        const or = dr > 0 ? dr : 0;
        const oy = dy > 0 ? dy : 0;
        const inside = dr > dy ? (dr < 0 ? dr : 0) : dy < 0 ? dy : 0;
        out.d = (or > 0 && oy > 0 ? Math.sqrt(or * or + oy * oy) : or + oy) + inside;
        out.mat = mat;
      };
      break;
    }

    case 'capsule': {
      const ax = node.a[0], ay = node.a[1], az = node.a[2];
      const ex = node.b[0] - ax, ey = node.b[1] - ay, ez = node.b[2] - az;
      const ee = ex * ex + ey * ey + ez * ez;
      const rA = node.radius;
      const rB = node.radiusB ?? node.radius;
      evalLocal = (x, y, z, out) => {
        const t = ee > 1e-12 ? clamp01(((x - ax) * ex + (y - ay) * ey + (z - az) * ez) / ee) : 0;
        const dx = x - (ax + ex * t);
        const dy = y - (ay + ey * t);
        const dz = z - (az + ez * t);
        out.d = Math.sqrt(dx * dx + dy * dy + dz * dz) - (rA + (rB - rA) * t);
        out.mat = mat;
      };
      break;
    }

    case 'lathe': {
      if (node.profile.length < 2) throw new Error('compileSdfPropRecipe: lathe requires >= 2 profile points');
      const pts: [number, number][] = [];
      const first = node.profile[0];
      const last = node.profile[node.profile.length - 1];
      if (first[0] > 1e-6) pts.push([0, first[1]]);
      for (const p of node.profile) pts.push([Math.max(0, p[0]), p[1]]);
      if (last[0] > 1e-6) pts.push([0, last[1]]);
      const polyR = Float64Array.from(pts.map((p) => p[0]));
      const polyY = Float64Array.from(pts.map((p) => p[1]));
      let minPy = Infinity, maxPy = -Infinity, maxPr = 0;
      for (const p of pts) {
        if (p[1] < minPy) minPy = p[1];
        if (p[1] > maxPy) maxPy = p[1];
        if (p[0] > maxPr) maxPr = p[0];
      }
      const facets = node.facets && node.facets >= 3 ? Math.floor(node.facets) : 0;
      const invCos = facets >= 3 ? 1 / Math.max(0.2, cos(PI / facets)) : 1;
      const polyN = facets >= 3 ? buildPolygonNormals(facets) : null;
      evalLocal = (x, y, z, out) => {
        const oy = y < minPy ? minPy - y : y > maxPy ? y - maxPy : 0;
        if (oy > 0.06 && (Math.abs(x) > maxPr + 0.06 || Math.abs(z) > maxPr + 0.06 || oy > 0.08)) {
          const rApprox = Math.max(0, Math.max(Math.abs(x), Math.abs(z)) - maxPr);
          out.d = Math.sqrt(rApprox * rApprox + oy * oy);
          out.mat = mat;
          return;
        }
        const rCoord = polyN
          ? polygonalApothemCoord(x, z, polyN.nx, polyN.nz) * invCos
          : Math.sqrt(x * x + z * z);
        out.d = sdPolygon2D(rCoord, y, polyR, polyY);
        out.mat = mat;
      };
      break;
    }

    case 'tube_sweep': {
      if (node.path.length < 2) throw new Error('compileSdfPropRecipe: tube_sweep requires >= 2 path points');
      let pts: Vec3[];
      if (node.smooth !== false && node.path.length >= 3) {
        const subCount = (node.path.length - 1) * 6;
        const times = node.path.map((_, i) => i / (node.path.length - 1));
        pts = [];
        for (let k = 0; k <= subCount; k++) {
          const p = splineVec(times, node.path, false, 1, k / subCount);
          pts.push([p[0], p[1], p[2]]);
        }
      } else {
        pts = node.path.map((p) => [p[0], p[1], p[2]]);
      }
      const nSeg = pts.length - 1;
      const axArr = new Float64Array(nSeg);
      const ayArr = new Float64Array(nSeg);
      const azArr = new Float64Array(nSeg);
      const exArr = new Float64Array(nSeg);
      const eyArr = new Float64Array(nSeg);
      const ezArr = new Float64Array(nSeg);
      const eeArr = new Float64Array(nSeg);
      for (let i = 0; i < nSeg; i++) {
        axArr[i] = pts[i][0];
        ayArr[i] = pts[i][1];
        azArr[i] = pts[i][2];
        exArr[i] = pts[i + 1][0] - pts[i][0];
        eyArr[i] = pts[i + 1][1] - pts[i][1];
        ezArr[i] = pts[i + 1][2] - pts[i][2];
        eeArr[i] = exArr[i] * exArr[i] + eyArr[i] * eyArr[i] + ezArr[i] * ezArr[i];
      }
      const r0 = node.radius;
      const r1 = node.radiusEnd ?? node.radius;
      const rMax = Math.max(r0, r1);
      let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
      let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
      for (const p of pts) {
        if (p[0] - rMax < bMinX) bMinX = p[0] - rMax;
        if (p[1] - rMax < bMinY) bMinY = p[1] - rMax;
        if (p[2] - rMax < bMinZ) bMinZ = p[2] - rMax;
        if (p[0] + rMax > bMaxX) bMaxX = p[0] + rMax;
        if (p[1] + rMax > bMaxY) bMaxY = p[1] + rMax;
        if (p[2] + rMax > bMaxZ) bMaxZ = p[2] + rMax;
      }
      const sq = node.squareSection === true;
      evalLocal = (x, y, z, out) => {
        const ox = x < bMinX ? bMinX - x : x > bMaxX ? x - bMaxX : 0;
        const oy = y < bMinY ? bMinY - y : y > bMaxY ? y - bMaxY : 0;
        const oz = z < bMinZ ? bMinZ - z : z > bMaxZ ? z - bMaxZ : 0;
        const boxOut = ox + oy + oz;
        if (boxOut > 0.06) {
          out.d = Math.sqrt(ox * ox + oy * oy + oz * oz);
          out.mat = mat;
          return;
        }
        let best = Infinity;
        for (let i = 0; i < nSeg; i++) {
          const ee = eeArr[i];
          const t =
            ee > 1e-12
              ? clamp01(((x - axArr[i]) * exArr[i] + (y - ayArr[i]) * eyArr[i] + (z - azArr[i]) * ezArr[i]) / ee)
              : 0;
          const dx = Math.abs(x - (axArr[i] + exArr[i] * t));
          const dy = Math.abs(y - (ayArr[i] + eyArr[i] * t));
          const dz = Math.abs(z - (azArr[i] + ezArr[i] * t));
          const u = (i + t) / nSeg;
          const r = r0 + (r1 - r0) * u;
          const d = sq ? Math.max(dx, dy, dz) - r : Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
          if (d < best) best = d;
        }
        out.d = best;
        out.mat = mat;
      };
      break;
    }

    case 'foliage_tuft': {
      const tuftMat = node.material ?? MAT_FOLIAGE;
      const rad = Math.max(0.02, node.radius);
      const hgt = Math.max(0.02, node.height ?? rad * 1.15);
      const lobes = Math.max(3, Math.min(16, Math.floor(node.lobes ?? 5)));
      const rng = new Xoshiro128((node.seed ?? 0x7f011a9e) >>> 0);
      const lobeTipsX = new Float64Array(lobes);
      const lobeTipsY = new Float64Array(lobes);
      const lobeTipsZ = new Float64Array(lobes);
      const lobeRad = new Float64Array(lobes);
      for (let k = 0; k < lobes; k++) {
        const ang = k * 2.399963229728653 + rng.range(-0.15, 0.15);
        const spread = rad * (0.55 + 0.38 * ((k % 3) / 2));
        lobeTipsX[k] = cos(ang) * spread;
        lobeTipsY[k] = hgt * (0.55 + 0.4 * rng.nextFloat());
        lobeTipsZ[k] = sin(ang) * spread;
        lobeRad[k] = rad * 0.34;
      }
      const coreR = rad * 0.42;
      evalLocal = (x, y, z, out) => {
        let best = Math.sqrt(x * x + (y - coreR * 0.5) * (y - coreR * 0.5) + z * z) - coreR;
        for (let k = 0; k < lobes; k++) {
          const ex = lobeTipsX[k];
          const ey = lobeTipsY[k];
          const ez = lobeTipsZ[k];
          const ee = ex * ex + ey * ey + ez * ez;
          const t = ee > 1e-12 ? clamp01((x * ex + y * ey + z * ez) / ee) : 0;
          const dx = x - ex * t;
          const dy = y - ey * t;
          const dz = z - ez * t;
          const r = lobeRad[k] * (1.05 - 0.55 * t);
          const dl = Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
          best = smin(best, dl, rad * 0.16);
        }
        out.d = best;
        out.mat = tuftMat;
      };
      break;
    }

    case 'ortho_hull': {
      if (node.subjectTag) {
        const lower = node.subjectTag.toLowerCase();
        for (const w of ORGANIC_GUARD_WORDS) {
          if (lower.includes(w)) {
            throw new Error(
              `compileSdfPropRecipe: ortho_hull is strictly blocked on organic face/character subjectTag "${node.subjectTag}"`,
            );
          }
        }
      }
      if (node.views.length < 2 || node.views.length > 6) {
        throw new Error('compileSdfPropRecipe: ortho_hull requires 2..6 orthographic silhouette views');
      }
      const compiledViews = node.views.map((vw) => {
        const [uMin, vMin, uMax, vMax] = vw.bounds;
        const du = (uMax - uMin) / Math.max(1, vw.width);
        const dv = (vMax - vMin) / Math.max(1, vw.height);
        return {
          axis: vw.axis,
          w: vw.width,
          h: vw.height,
          uMin,
          vMin,
          uMax,
          vMax,
          invSpanU: (vw.width - 1) / Math.max(1e-6, uMax - uMin),
          invSpanV: (vw.height - 1) / Math.max(1e-6, vMax - vMin),
          edt: computeSignedEdt2D(vw.mask, vw.width, vw.height, du, dv),
        };
      });
      // Bounding box across all view bounds
      let minB = -0.5;
      let maxB = 0.5;
      for (const cv of compiledViews) {
        minB = Math.min(minB, cv.uMin, cv.vMin);
        maxB = Math.max(maxB, cv.uMax, cv.vMax);
      }
      const shellHalf = node.shellThickness && node.shellThickness > 0 ? node.shellThickness * 0.5 : 0;

      evalLocal = (x, y, z, out) => {
        let dHull = Math.max(Math.abs(x) - (maxB - minB), Math.abs(y) - (maxB - minB), Math.abs(z) - (maxB - minB));
        for (let i = 0; i < compiledViews.length; i++) {
          const cv = compiledViews[i];
          let u = 0;
          let v = 0;
          if (cv.axis === 'z' || cv.axis === '-z') {
            u = cv.axis === 'z' ? x : -x;
            v = y;
          } else if (cv.axis === 'x' || cv.axis === '-x') {
            u = cv.axis === 'x' ? z : -z;
            v = y;
          } else {
            u = x;
            v = cv.axis === 'y' ? z : -z;
          }
          const fx = clamp((u - cv.uMin) * cv.invSpanU, 0, cv.w - 1.000001);
          const fy = clamp((v - cv.vMin) * cv.invSpanV, 0, cv.h - 1.000001);
          const ix = Math.floor(fx);
          const iy = Math.floor(fy);
          const tx = fx - ix;
          const ty = fy - iy;
          const o00 = iy * cv.w + ix;
          const d00 = cv.edt[o00];
          const d10 = cv.edt[o00 + 1];
          const d01 = cv.edt[o00 + cv.w];
          const d11 = cv.edt[o00 + cv.w + 1];
          const dInterp =
            (d00 * (1 - tx) + d10 * tx) * (1 - ty) + (d01 * (1 - tx) + d11 * tx) * ty;
          const outsidePad =
            Math.max(0, cv.uMin - u, u - cv.uMax) + Math.max(0, cv.vMin - v, v - cv.vMax);
          const dv = dInterp + outsidePad;
          if (dv > dHull) dHull = dv;
        }
        out.d = shellHalf > 0 ? Math.abs(dHull) - shellHalf : dHull;
        out.mat = mat;
      };
      break;
    }

    case 'union': {
      if (node.children.length === 0) throw new Error('compileSdfPropRecipe: union requires >= 1 child');
      const kids = node.children.map((c) => compileNode(c, mat));
      const tmp: EvalScratch = { d: 0, mat };
      evalLocal = (x, y, z, out) => {
        kids[0](x, y, z, out);
        for (let i = 1; i < kids.length; i++) {
          kids[i](x, y, z, tmp);
          if (tmp.d < out.d) {
            out.d = tmp.d;
            out.mat = tmp.mat;
          }
        }
      };
      break;
    }

    case 'bevel_edges': {
      if (node.children.length === 0) throw new Error('compileSdfPropRecipe: bevel_edges requires >= 1 child');
      const k = Math.max(1e-5, node.radius);
      const kids = node.children.map((c) => compileNode(c, mat));
      const tmp: EvalScratch = { d: 0, mat };
      evalLocal = (x, y, z, out) => {
        kids[0](x, y, z, out);
        for (let i = 1; i < kids.length; i++) {
          kids[i](x, y, z, tmp);
          const pickMat = tmp.d < out.d ? tmp.mat : out.mat;
          out.d = smin(out.d, tmp.d, k);
          out.mat = pickMat;
        }
      };
      break;
    }

    case 'engrave': {
      const baseFn = compileNode(node.base, mat);
      const toolFn = compileNode(node.tool, node.material ?? MAT_ACCENT);
      const bev = node.bevelRadius ?? 0;
      const tmp: EvalScratch = { d: 0, mat };
      evalLocal = (x, y, z, out) => {
        baseFn(x, y, z, out);
        toolFn(x, y, z, tmp);
        const negTool = -tmp.d;
        const cutMat = negTool > out.d - Math.max(0.004, bev) ? tmp.mat : out.mat;
        out.d = bev > 1e-5 ? -smin(-out.d, tmp.d, bev) : Math.max(out.d, negTool);
        out.mat = cutMat;
      };
      break;
    }

    case 'shell': {
      const childFn = compileNode(node.child, mat);
      const halfT = Math.max(1e-4, node.thickness * 0.5);
      const openY = node.openAboveY;
      evalLocal = (x, y, z, out) => {
        childFn(x, y, z, out);
        let d = Math.abs(out.d) - halfT;
        if (openY !== undefined) {
          d = Math.max(d, y - openY);
        }
        out.d = d;
      };
      break;
    }

    case 'mirror_x': {
      const childFn = compileNode(node.child, mat);
      const off = node.offset ?? 0;
      evalLocal = (x, y, z, out) => {
        childFn(Math.abs(x) - off, y, z, out);
      };
      break;
    }

    case 'array_radial': {
      const count = Math.max(1, Math.floor(node.count));
      const childFn = compileNode(node.child, mat);
      const rOff = node.radiusOffset ?? 0;
      if (count === 4) {
        // Exact zero-trig 4-fold 90-degree rotational fold onto +X sector `x >= |z|`.
        evalLocal = (x, y, z, out) => {
          const ax = Math.abs(x);
          const az = Math.abs(z);
          let fx: number;
          let fz: number;
          if (ax >= az) {
            fx = ax;
            fz = x >= 0 ? z : -z;
          } else {
            fx = az;
            fz = z >= 0 ? -x : x;
          }
          childFn(fx - rOff, y, fz, out);
        };
      } else {
        const sector = TAU / count;
        const halfSec = sector * 0.5;
        evalLocal = (x, y, z, out) => {
          const r = Math.sqrt(x * x + z * z);
          if (r < 1e-12) {
            childFn(-rOff, y, 0, out);
            return;
          }
          const ang = mod(atan2(z, x) + halfSec, sector) - halfSec;
          childFn(r * cos(ang) - rOff, y, r * sin(ang), out);
        };
      }
      break;
    }
  }

  if (!xf.hasXf) return evalLocal;

  return (x, y, z, out) => {
    const dx = x - xf.tx;
    const dy = y - xf.ty;
    const dz = z - xf.tz;
    const lx = (xf.r00 * dx + xf.r01 * dy + xf.r02 * dz) * xf.invScale;
    const ly = (xf.r10 * dx + xf.r11 * dy + xf.r12 * dz) * xf.invScale;
    const lz = (xf.r20 * dx + xf.r21 * dy + xf.r22 * dz) * xf.invScale;
    evalLocal(lx, ly, lz, out);
    out.d *= xf.scale;
  };
}

// ---------------------------------------------------------------------------
// Crease-Aware QEF Dual-Contouring / Surface-Nets 2-Manifold Extractor
// ---------------------------------------------------------------------------

export interface SdfPropRecipe {
  id: string;
  /** Grid resolution per axis (`48..96`, default `52`). */
  resolution?: number | [number, number, number];
  /** Explicit world-space evaluation bounds `[minXYZ, maxXYZ]`. */
  bounds: [Vec3, Vec3];
  /** Dihedral crease threshold in degrees (`> 60 deg` preserved sharp without wax-melting, default `60`). */
  creaseAngleDeg?: number;
  root: SdfNode;
  decals?: readonly SdfProjectedDecalSpec[];
  sockets?: Partial<Record<SdfAttachmentSocketName, SdfSocketSpec>>;
}

export interface CompiledSdfPropMesh {
  readonly id: string;
  readonly gridDimensions: [number, number, number];
  readonly bounds: [Vec3, Vec3];
  readonly creaseAngleDeg: number;
  /** Watertight 2-manifold vertex positions (`vertexCount * 3`, QEF crease-snapped). */
  readonly positions: Float64Array;
  /** Smoothly weighted vertex normals on the welded 2-manifold (`vertexCount * 3`). */
  readonly normals: Float64Array;
  /** Watertight 2-manifold triangle indices (`triangleCount * 3`, CCW outward). */
  readonly indices: Uint32Array;
  /** Exact outward unit face normal per triangle (`triangleCount * 3`). */
  readonly faceNormals: Float64Array;
  /** Crease-split per-triangle-corner normals (`triangleCount * 9`, preserving `> 60 deg` sharp breaks). */
  readonly cornerNormals: Float64Array;
  /** Semantic material ID (`MAT_MATTE..MAT_FOLIAGE`) per triangle (`triangleCount`). */
  readonly triMaterialIds: Uint8Array;
  /** Count of interior edges whose dihedral angle exceeds `creaseAngleDeg` (`> 60 deg`). */
  readonly sharpCreaseEdgeCount: number;
  /** Maximum sharp dihedral angle (degrees) measured across adjacent faces. */
  readonly maxDihedralAngleDeg: number;
  readonly sockets: Readonly<Record<SdfAttachmentSocketName, { pos: Vec3; rot: Quat }>>;
  /** Evaluate the compiled SDF + material at any arbitrary 3D point. */
  sampleSdfAt(p: Vec3): { distance: number; materialId: SdfMaterialId };
  /** Emit a crease-split `FrameScene` packet transformed by an optional world socket pose. */
  toFrameScene(opts?: {
    socket?: SdfAttachmentSocketName;
    worldSocketPos?: Vec3;
    worldSocketRot?: Quat;
    frameIndex?: number;
    tMs?: number;
  }): FrameScene;
}

const EDGE_CORNERS: readonly [number, number, number, number, number, number, number, number][] = [
  [0, 0, 0, 1, 0, 0, 0, 1],
  [0, 1, 0, 1, 1, 0, 2, 3],
  [0, 0, 1, 1, 0, 1, 4, 5],
  [0, 1, 1, 1, 1, 1, 6, 7],
  [0, 0, 0, 0, 1, 0, 0, 2],
  [1, 0, 0, 1, 1, 0, 1, 3],
  [0, 0, 1, 0, 1, 1, 4, 6],
  [1, 0, 1, 1, 1, 1, 5, 7],
  [0, 0, 0, 0, 0, 1, 0, 4],
  [1, 0, 0, 1, 0, 1, 1, 5],
  [0, 1, 0, 0, 1, 1, 2, 6],
  [1, 1, 0, 1, 1, 1, 3, 7],
];

const CUBE_CORNER_NBRS: readonly (readonly number[])[] = [
  [1, 2, 4],
  [0, 3, 5],
  [0, 3, 6],
  [1, 2, 7],
  [0, 5, 6],
  [1, 4, 7],
  [2, 4, 7],
  [3, 5, 6],
];

/** Solve 3x3 symmetric positive-definite system `(A + reg * I) x = b` via Cramer's rule. */
function solve3x3Sps(
  a00: number,
  a01: number,
  a02: number,
  a11: number,
  a12: number,
  a22: number,
  b0: number,
  b1: number,
  b2: number,
  out: [number, number, number],
): boolean {
  const c00 = a11 * a22 - a12 * a12;
  const c01 = a02 * a12 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-12) return false;
  const invDet = 1 / det;
  const c11 = a00 * a22 - a02 * a02;
  const c12 = a01 * a02 - a00 * a12;
  const c22 = a00 * a11 - a01 * a01;
  out[0] = (c00 * b0 + c01 * b1 + c02 * b2) * invDet;
  out[1] = (c01 * b0 + c11 * b1 + c12 * b2) * invDet;
  out[2] = (c02 * b0 + c12 * b1 + c22 * b2) * invDet;
  return true;
}

/**
 * Compiles a declarative `SdfPropRecipe` on a `48^3..96^3` `Float64Array` SDF grid and
 * extracts a watertight 2-manifold triangle mesh preserving `> 60 deg` hard-surface creases.
 */
export function compileSdfPropRecipe(recipe: SdfPropRecipe): CompiledSdfPropMesh {
  const resSpec = recipe.resolution ?? 52;
  const clampRes = (n: number): number => Math.round(clamp(n, 48, 96));
  const nx = Array.isArray(resSpec) ? clampRes(resSpec[0]) : clampRes(resSpec);
  const ny = Array.isArray(resSpec) ? clampRes(resSpec[1]) : clampRes(resSpec);
  const nz = Array.isArray(resSpec) ? clampRes(resSpec[2]) : clampRes(resSpec);

  const creaseAngleDeg = recipe.creaseAngleDeg ?? 60;
  const creaseCos = cos(creaseAngleDeg * DEG2RAD);

  const bMin = recipe.bounds[0];
  const bMax = recipe.bounds[1];
  const dx = (bMax[0] - bMin[0]) / (nx - 1);
  const dy = (bMax[1] - bMin[1]) / (ny - 1);
  const dz = (bMax[2] - bMin[2]) / (nz - 1);
  if (!(dx > 0 && dy > 0 && dz > 0)) {
    throw new Error('compileSdfPropRecipe: bounds max must strictly exceed bounds min on all axes');
  }

  const evalRoot = compileNode(recipe.root, MAT_MATTE);
  const totalVoxels = nx * ny * nz;
  const sdfGrid = new Float64Array(totalVoxels);
  const matGrid = new Uint8Array(totalVoxels);
  const scratch: EvalScratch = { d: 0, mat: MAT_MATTE };
  const borderFloor = Math.min(dx, dy, dz) * 0.25;

  const strideY = nx;
  const strideZ = nx * ny;
  const computed = new Uint8Array(totalVoxels);
  const cellDiag = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const bandLimit = 1.45 * cellDiag;

  const evalVoxel = (ix: number, iy: number, iz: number): number => {
    const vo = iz * strideZ + iy * strideY + ix;
    if (computed[vo]) return sdfGrid[vo];
    computed[vo] = 1;
    evalRoot(bMin[0] + ix * dx, bMin[1] + iy * dy, bMin[2] + iz * dz, scratch);
    const onBorder = ix === 0 || ix === nx - 1 || iy === 0 || iy === ny - 1 || iz === 0 || iz === nz - 1;
    const d = onBorder && scratch.d < borderFloor ? borderFloor : scratch.d;
    sdfGrid[vo] = d;
    matGrid[vo] = scratch.mat;
    return d;
  };

  // Pass 1: Stride-2 coarse Lipschitz probe (~1/8th of grid points).
  for (let iz = 0; iz < nz; iz += 2) {
    for (let iy = 0; iy < ny; iy += 2) {
      for (let ix = 0; ix < nx; ix += 2) {
        evalVoxel(ix, iy, iz);
      }
      if ((nx - 1) % 2 !== 0) evalVoxel(nx - 1, iy, iz);
    }
    if ((ny - 1) % 2 !== 0) {
      for (let ix = 0; ix < nx; ix += 2) evalVoxel(ix, ny - 1, iz);
      if ((nx - 1) % 2 !== 0) evalVoxel(nx - 1, ny - 1, iz);
    }
  }
  if ((nz - 1) % 2 !== 0) {
    for (let iy = 0; iy < ny; iy += 2) {
      for (let ix = 0; ix < nx; ix += 2) evalVoxel(ix, iy, nz - 1);
      if ((nx - 1) % 2 !== 0) evalVoxel(nx - 1, iy, nz - 1);
    }
    if ((ny - 1) % 2 !== 0) {
      for (let ix = 0; ix < nx; ix += 2) evalVoxel(ix, ny - 1, nz - 1);
      if ((nx - 1) % 2 !== 0) evalVoxel(nx - 1, ny - 1, nz - 1);
    }
  }

  // Pass 2: Exact fine evaluation strictly inside active surface 2x2x2 blocks.
  for (let iz0 = 0; iz0 < nz - 1; iz0 += 2) {
    const iz1 = Math.min(nz - 1, iz0 + 2);
    for (let iy0 = 0; iy0 < ny - 1; iy0 += 2) {
      const iy1 = Math.min(ny - 1, iy0 + 2);
      for (let ix0 = 0; ix0 < nx - 1; ix0 += 2) {
        const ix1 = Math.min(nx - 1, ix0 + 2);
        const c000 = sdfGrid[iz0 * strideZ + iy0 * strideY + ix0];
        const c100 = sdfGrid[iz0 * strideZ + iy0 * strideY + ix1];
        const c010 = sdfGrid[iz0 * strideZ + iy1 * strideY + ix0];
        const c110 = sdfGrid[iz0 * strideZ + iy1 * strideY + ix1];
        const c001 = sdfGrid[iz1 * strideZ + iy0 * strideY + ix0];
        const c101 = sdfGrid[iz1 * strideZ + iy0 * strideY + ix1];
        const c011 = sdfGrid[iz1 * strideZ + iy1 * strideY + ix0];
        const c111 = sdfGrid[iz1 * strideZ + iy1 * strideY + ix1];

        const minC = Math.min(c000, c100, c010, c110, c001, c101, c011, c111);
        const maxC = Math.max(c000, c100, c010, c110, c001, c101, c011, c111);

        if (minC > bandLimit) {
          for (let kz = iz0; kz <= iz1; kz++) {
            for (let ky = iy0; ky <= iy1; ky++) {
              for (let kx = ix0; kx <= ix1; kx++) {
                const vo = kz * strideZ + ky * strideY + kx;
                if (!computed[vo]) {
                  sdfGrid[vo] = minC;
                  matGrid[vo] = MAT_MATTE;
                }
              }
            }
          }
          continue;
        }

        if (maxC < -bandLimit) {
          const fillMat = matGrid[iz0 * strideZ + iy0 * strideY + ix0];
          for (let kz = iz0; kz <= iz1; kz++) {
            for (let ky = iy0; ky <= iy1; ky++) {
              for (let kx = ix0; kx <= ix1; kx++) {
                const vo = kz * strideZ + ky * strideY + kx;
                if (!computed[vo]) {
                  const onBorder = kx === 0 || kx === nx - 1 || ky === 0 || ky === ny - 1 || kz === 0 || kz === nz - 1;
                  sdfGrid[vo] = onBorder ? borderFloor : maxC;
                  matGrid[vo] = fillMat;
                }
              }
            }
          }
          continue;
        }

        for (let kz = iz0; kz <= iz1; kz++) {
          for (let ky = iy0; ky <= iy1; ky++) {
            for (let kx = ix0; kx <= ix1; kx++) {
              evalVoxel(kx, ky, kz);
            }
          }
        }
      }
    }
  }

  const inv2Dx = 1 / (2 * dx);
  const inv2Dy = 1 / (2 * dy);
  const inv2Dz = 1 / (2 * dz);

  /** Lazy exact central-difference gradient at grid index `(ix, iy, iz)` (evaluates missing halo neighbours on demand). */
  const gridGradAt = (ix: number, iy: number, iz: number, outN: [number, number, number]): void => {
    const cx = ix < 1 ? 1 : ix > nx - 2 ? nx - 2 : ix;
    const cy = iy < 1 ? 1 : iy > ny - 2 ? ny - 2 : iy;
    const cz = iz < 1 ? 1 : iz > nz - 2 ? nz - 2 : iz;
    const gx = (evalVoxel(cx + 1, cy, cz) - evalVoxel(cx - 1, cy, cz)) * inv2Dx;
    const gy = (evalVoxel(cx, cy + 1, cz) - evalVoxel(cx, cy - 1, cz)) * inv2Dy;
    const gz = (evalVoxel(cx, cy, cz + 1) - evalVoxel(cx, cy, cz - 1)) * inv2Dz;
    const gl = Math.sqrt(gx * gx + gy * gy + gz * gz);
    if (gl > 1e-12) {
      outN[0] = gx / gl;
      outN[1] = gy / gl;
      outN[2] = gz / gl;
    } else {
      outN[0] = 0;
      outN[1] = 1;
      outN[2] = 0;
    }
  };

  // Manifold Dual-Contouring vertex placement: each connected `< 0` corner component on the
  // 12-edge cube graph receives its own QEF feature vertex so saddle/engraving edges never pinch.
  const cellCornerVert = new Int32Array(totalVoxels * 8).fill(-1);
  const vertMatList: number[] = [];
  const posList: number[] = [];

  const crossPtsX = new Float64Array(12);
  const crossPtsY = new Float64Array(12);
  const crossPtsZ = new Float64Array(12);
  const crossNx = new Float64Array(12);
  const crossNy = new Float64Array(12);
  const crossNz = new Float64Array(12);
  const gA: [number, number, number] = [0, 1, 0];
  const gB: [number, number, number] = [0, 1, 0];
  const qefDelta: [number, number, number] = [0, 0, 0];
  const compMasks = [0, 0, 0, 0];

  for (let iz = 0; iz < nz - 1; iz++) {
    for (let iy = 0; iy < ny - 1; iy++) {
      const baseRow = iz * strideZ + iy * strideY;
      for (let ix = 0; ix < nx - 1; ix++) {
        const cellIdx = baseRow + ix;
        let mask = 0;
        for (let c = 0; c < 8; c++) {
          const cx = ix + (c & 1);
          const cy = iy + ((c >> 1) & 1);
          const cz = iz + ((c >> 2) & 1);
          if (sdfGrid[cz * strideZ + cy * strideY + cx] < 0) {
            mask |= 1 << c;
          }
        }
        if (mask === 0 || mask === 255) continue;

        // Partition `mask` into edge-connected `< 0` corner components (1 component in >99.5% of cells).
        let nComps = 0;
        let rem = mask;
        while (rem !== 0) {
          const seedBit = rem & -rem;
          let comp = seedBit;
          let frontier = seedBit;
          while (frontier !== 0) {
            const bit = frontier & -frontier;
            frontier ^= bit;
            const cIdx = 31 - Math.clz32(bit);
            const nbrs = CUBE_CORNER_NBRS[cIdx];
            for (let ni = 0; ni < 3; ni++) {
              const nbBit = 1 << nbrs[ni];
              if ((rem & nbBit) !== 0 && (comp & nbBit) === 0) {
                comp |= nbBit;
                frontier |= nbBit;
              }
            }
          }
          compMasks[nComps++] = comp;
          rem &= ~comp;
        }

        for (let ci = 0; ci < nComps; ci++) {
          const cMask = compMasks[ci];
          let insideMat: SdfMaterialId = MAT_MATTE;
          let bestInsideD = Infinity;
          for (let c = 0; c < 8; c++) {
            if ((cMask & (1 << c)) === 0) continue;
            const vo = (iz + ((c >> 2) & 1)) * strideZ + (iy + ((c >> 1) & 1)) * strideY + (ix + (c & 1));
            const vd = sdfGrid[vo];
            if (vd < bestInsideD) {
              bestInsideD = vd;
              insideMat = matGrid[vo] as SdfMaterialId;
            }
          }

          let k = 0;
          let mx = 0;
          let my = 0;
          let mz = 0;
          for (let e = 0; e < 12; e++) {
            const ep = EDGE_CORNERS[e];
            const bitA = 1 << ep[6];
            const bitB = 1 << ep[7];
            const aInComp = (cMask & bitA) !== 0;
            const bInComp = (cMask & bitB) !== 0;
            if (aInComp === bInComp) continue;
            const ax = ix + ep[0], ay = iy + ep[1], az = iz + ep[2];
            const bx = ix + ep[3], by = iy + ep[4], bz = iz + ep[5];
            const va = sdfGrid[az * strideZ + ay * strideY + ax];
            const vb = sdfGrid[bz * strideZ + by * strideY + bx];
            if ((va < 0) === (vb < 0)) continue;

            const t = va / (va - vb);
            const px = bMin[0] + (ax + (bx - ax) * t) * dx;
            const py = bMin[1] + (ay + (by - ay) * t) * dy;
            const pz = bMin[2] + (az + (bz - az) * t) * dz;
            crossPtsX[k] = px;
            crossPtsY[k] = py;
            crossPtsZ[k] = pz;
            mx += px;
            my += py;
            mz += pz;

            gridGradAt(ax, ay, az, gA);
            gridGradAt(bx, by, bz, gB);
            const nxInterp = gA[0] + (gB[0] - gA[0]) * t;
            const nyInterp = gA[1] + (gB[1] - gA[1]) * t;
            const nzInterp = gA[2] + (gB[2] - gA[2]) * t;
            const nl = Math.sqrt(nxInterp * nxInterp + nyInterp * nyInterp + nzInterp * nzInterp);
            if (nl > 1e-12) {
              crossNx[k] = nxInterp / nl;
              crossNy[k] = nyInterp / nl;
              crossNz[k] = nzInterp / nl;
            } else {
              crossNx[k] = gA[0];
              crossNy[k] = gA[1];
              crossNz[k] = gA[2];
            }
            k++;
          }
          if (k === 0) continue;

          mx /= k;
          my /= k;
          mz /= k;

          let minDot = 1.0;
          for (let i = 0; i < k; i++) {
            for (let j = i + 1; j < k; j++) {
              const d = crossNx[i] * crossNx[j] + crossNy[i] * crossNy[j] + crossNz[i] * crossNz[j];
              if (d < minDot) minDot = d;
            }
          }

          let vx = mx;
          let vy = my;
          let vz = mz;

          if (minDot < creaseCos && nComps === 1) {
            const reg = 0.06;
            let a00 = reg, a01 = 0, a02 = 0, a11 = reg, a12 = 0, a22 = reg;
            let rhs0 = 0, rhs1 = 0, rhs2 = 0;
            for (let i = 0; i < k; i++) {
              const nxI = crossNx[i], nyI = crossNy[i], nzI = crossNz[i];
              const bi = nxI * (crossPtsX[i] - mx) + nyI * (crossPtsY[i] - my) + nzI * (crossPtsZ[i] - mz);
              a00 += nxI * nxI;
              a01 += nxI * nyI;
              a02 += nxI * nzI;
              a11 += nyI * nyI;
              a12 += nyI * nzI;
              a22 += nzI * nzI;
              rhs0 += nxI * bi;
              rhs1 += nyI * bi;
              rhs2 += nzI * bi;
            }
            if (solve3x3Sps(a00, a01, a02, a11, a12, a22, rhs0, rhs1, rhs2, qefDelta)) {
              const cellX0 = bMin[0] + (ix + 0.08) * dx;
              const cellX1 = bMin[0] + (ix + 0.92) * dx;
              const cellY0 = bMin[1] + (iy + 0.08) * dy;
              const cellY1 = bMin[1] + (iy + 0.92) * dy;
              const cellZ0 = bMin[2] + (iz + 0.08) * dz;
              const cellZ1 = bMin[2] + (iz + 0.92) * dz;
              vx = clamp(mx + qefDelta[0], cellX0, cellX1);
              vy = clamp(my + qefDelta[1], cellY0, cellY1);
              vz = clamp(mz + qefDelta[2], cellZ0, cellZ1);
            }
          }

          const vId = posList.length / 3;
          posList.push(vx, vy, vz);
          vertMatList.push(insideMat);
          for (let c = 0; c < 8; c++) {
            if ((cMask & (1 << c)) !== 0) {
              cellCornerVert[cellIdx * 8 + c] = vId;
            }
          }
        }
      }
    }
  }

  // Emit closed watertight 2-manifold quads across sign-changing interior grid edges.
  const triList: number[] = [];
  const triMats: number[] = [];

  const emitQuadVerts = (v0: number, v1: number, v2: number, v3: number, flip: boolean): void => {
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
    const mat = vertMatList[v0] || vertMatList[v1] || vertMatList[v2] || vertMatList[v3] || MAT_MATTE;

    const d02x = posList[v0 * 3] - posList[v2 * 3];
    const d02y = posList[v0 * 3 + 1] - posList[v2 * 3 + 1];
    const d02z = posList[v0 * 3 + 2] - posList[v2 * 3 + 2];
    const d13x = posList[v1 * 3] - posList[v3 * 3];
    const d13y = posList[v1 * 3 + 1] - posList[v3 * 3 + 1];
    const d13z = posList[v1 * 3 + 2] - posList[v3 * 3 + 2];
    const use02 = d02x * d02x + d02y * d02y + d02z * d02z <= d13x * d13x + d13y * d13y + d13z * d13z;

    if (use02) {
      if (flip) {
        triList.push(v0, v2, v1, v0, v3, v2);
      } else {
        triList.push(v0, v1, v2, v0, v2, v3);
      }
    } else if (flip) {
      triList.push(v1, v3, v2, v1, v0, v3);
    } else {
      triList.push(v1, v2, v3, v1, v3, v0);
    }
    triMats.push(mat, mat);
  };

  // X-aligned interior edges: A = (ix, iy, iz), B = (ix + 1, iy, iz)
  for (let iz = 1; iz < nz - 1; iz++) {
    for (let iy = 1; iy < ny - 1; iy++) {
      const oBase = iz * strideZ + iy * strideY;
      for (let ix = 0; ix < nx - 1; ix++) {
        const va = sdfGrid[oBase + ix];
        const vb = sdfGrid[oBase + ix + 1];
        if ((va < 0) === (vb < 0)) continue;
        const xBit = va < 0 ? 0 : 1;
        const c00 = (iz - 1) * strideZ + (iy - 1) * strideY + ix;
        const c10 = (iz - 1) * strideZ + iy * strideY + ix;
        const c11 = iz * strideZ + iy * strideY + ix;
        const c01 = iz * strideZ + (iy - 1) * strideY + ix;
        // Local corner bit = xBit | (yLocal << 1) | (zLocal << 2)
        emitQuadVerts(
          cellCornerVert[c00 * 8 + (xBit | 2 | 4)],
          cellCornerVert[c10 * 8 + (xBit | 0 | 4)],
          cellCornerVert[c11 * 8 + (xBit | 0 | 0)],
          cellCornerVert[c01 * 8 + (xBit | 2 | 0)],
          va >= 0,
        );
      }
    }
  }

  // Y-aligned interior edges: A = (ix, iy, iz), B = (ix, iy + 1, iz)
  for (let iz = 1; iz < nz - 1; iz++) {
    for (let iy = 0; iy < ny - 1; iy++) {
      const oBase = iz * strideZ + iy * strideY;
      for (let ix = 1; ix < nx - 1; ix++) {
        const va = sdfGrid[oBase + ix];
        const vb = sdfGrid[oBase + strideY + ix];
        if ((va < 0) === (vb < 0)) continue;
        const yBit = va < 0 ? 0 : 2;
        const c00 = (iz - 1) * strideZ + iy * strideY + (ix - 1);
        const c01 = iz * strideZ + iy * strideY + (ix - 1);
        const c11 = iz * strideZ + iy * strideY + ix;
        const c10 = (iz - 1) * strideZ + iy * strideY + ix;
        emitQuadVerts(
          cellCornerVert[c00 * 8 + (1 | yBit | 4)],
          cellCornerVert[c01 * 8 + (1 | yBit | 0)],
          cellCornerVert[c11 * 8 + (0 | yBit | 0)],
          cellCornerVert[c10 * 8 + (0 | yBit | 4)],
          va >= 0,
        );
      }
    }
  }

  // Z-aligned interior edges: A = (ix, iy, iz), B = (ix, iy, iz + 1)
  for (let iz = 0; iz < nz - 1; iz++) {
    for (let iy = 1; iy < ny - 1; iy++) {
      const oBase = iz * strideZ + iy * strideY;
      for (let ix = 1; ix < nx - 1; ix++) {
        const va = sdfGrid[oBase + ix];
        const vb = sdfGrid[oBase + strideZ + ix];
        if ((va < 0) === (vb < 0)) continue;
        const zBit = va < 0 ? 0 : 4;
        const c00 = iz * strideZ + (iy - 1) * strideY + (ix - 1);
        const c10 = iz * strideZ + (iy - 1) * strideY + ix;
        const c11 = iz * strideZ + iy * strideY + ix;
        const c01 = iz * strideZ + iy * strideY + (ix - 1);
        emitQuadVerts(
          cellCornerVert[c00 * 8 + (1 | 2 | zBit)],
          cellCornerVert[c10 * 8 + (0 | 2 | zBit)],
          cellCornerVert[c11 * 8 + (0 | 0 | zBit)],
          cellCornerVert[c01 * 8 + (1 | 0 | zBit)],
          va >= 0,
        );
      }
    }
  }

  const positions = Float64Array.from(posList);
  const indices = Uint32Array.from(triList);
  const triMaterialIds = Uint8Array.from(triMats);
  const nVerts = positions.length / 3;
  const nTris = indices.length / 3;

  // Compute exact outward triangle face normals, decal overrides, and smooth welded normals.
  const faceNormals = new Float64Array(nTris * 3);
  const normals = new Float64Array(nVerts * 3);
  const vertIncidentTris: number[][] = Array.from({ length: nVerts }, () => []);
  const decals = recipe.decals ?? [];

  for (let t = 0; t < nTris; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];
    vertIncidentTris[i0].push(t);
    vertIncidentTris[i1].push(t);
    vertIncidentTris[i2].push(t);

    const p0: Vec3 = [positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2]];
    const p1: Vec3 = [positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2]];
    const p2: Vec3 = [positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]];
    const fn = vNormalize(vCross(vSub(p1, p0), vSub(p2, p0)), [0, 1, 0]);
    faceNormals[t * 3] = fn[0];
    faceNormals[t * 3 + 1] = fn[1];
    faceNormals[t * 3 + 2] = fn[2];

    for (const vi of [i0, i1, i2]) {
      normals[vi * 3] += fn[0];
      normals[vi * 3 + 1] += fn[1];
      normals[vi * 3 + 2] += fn[2];
    }

    if (decals.length > 0) {
      const centroid: Vec3 = [
        (p0[0] + p1[0] + p2[0]) / 3,
        (p0[1] + p1[1] + p2[1]) / 3,
        (p0[2] + p1[2] + p2[2]) / 3,
      ];
      const hit = evalProjectedDecalAt(decals, centroid, fn);
      if (hit.hit && hit.materialId !== null) {
        triMaterialIds[t] = hit.materialId;
      }
    }
  }

  for (let v = 0; v < nVerts; v++) {
    const o = v * 3;
    const len = Math.sqrt(normals[o] * normals[o] + normals[o + 1] * normals[o + 1] + normals[o + 2] * normals[o + 2]);
    if (len > 1e-12) {
      normals[o] /= len;
      normals[o + 1] /= len;
      normals[o + 2] /= len;
    } else {
      normals[o + 1] = 1;
    }
  }

  // Crease-aware per-corner normals + dihedral edge telemetry (`> creaseAngleDeg` preserved razor-sharp!).
  const cornerNormals = new Float64Array(nTris * 9);
  for (let t = 0; t < nTris; t++) {
    const fnx = faceNormals[t * 3];
    const fny = faceNormals[t * 3 + 1];
    const fnz = faceNormals[t * 3 + 2];
    for (let c = 0; c < 3; c++) {
      const vi = indices[t * 3 + c];
      let sx = 0;
      let sy = 0;
      let sz = 0;
      const inc = vertIncidentTris[vi];
      for (let k = 0; k < inc.length; k++) {
        const ot = inc[k];
        const onx = faceNormals[ot * 3];
        const ony = faceNormals[ot * 3 + 1];
        const onz = faceNormals[ot * 3 + 2];
        // Average ONLY adjacent faces within the crease threshold; sharp `> 60 deg` creases never smear!
        if (fnx * onx + fny * ony + fnz * onz >= creaseCos) {
          sx += onx;
          sy += ony;
          sz += onz;
        }
      }
      const sl = Math.sqrt(sx * sx + sy * sy + sz * sz);
      const co = (t * 3 + c) * 3;
      if (sl > 1e-12) {
        cornerNormals[co] = sx / sl;
        cornerNormals[co + 1] = sy / sl;
        cornerNormals[co + 2] = sz / sl;
      } else {
        cornerNormals[co] = fnx;
        cornerNormals[co + 1] = fny;
        cornerNormals[co + 2] = fnz;
      }
    }
  }

  // Measure sharp dihedral edge count & max dihedral angle across directed half-edges.
  const halfEdgeTri = new Map<number, number>();
  let sharpCreaseEdgeCount = 0;
  let maxDihedralAngleDeg = 0;
  for (let t = 0; t < nTris; t++) {
    for (let c = 0; c < 3; c++) {
      const a = indices[t * 3 + c];
      const b = indices[t * 3 + ((c + 1) % 3)];
      const oppKey = b * nVerts + a;
      const oppTri = halfEdgeTri.get(oppKey);
      if (oppTri !== undefined) {
        const dot = clamp(
          faceNormals[t * 3] * faceNormals[oppTri * 3] +
            faceNormals[t * 3 + 1] * faceNormals[oppTri * 3 + 1] +
            faceNormals[t * 3 + 2] * faceNormals[oppTri * 3 + 2],
          -1,
          1,
        );
        const dihDeg = acos(dot) * RAD2DEG;
        if (dihDeg > maxDihedralAngleDeg) maxDihedralAngleDeg = dihDeg;
        if (dot < creaseCos) sharpCreaseEdgeCount++;
      } else {
        halfEdgeTri.set(a * nVerts + b, t);
      }
    }
  }

  // Resolve named attachment sockets (`Head`, `RightHand`, `UpperChest`, `Ground`).
  let minMeshY = bMax[1];
  let maxMeshY = bMin[1];
  for (let v = 0; v < nVerts; v++) {
    const py = positions[v * 3 + 1];
    if (py < minMeshY) minMeshY = py;
    if (py > maxMeshY) maxMeshY = py;
  }
  if (nVerts === 0) {
    minMeshY = 0;
    maxMeshY = 0;
  }
  const midY = 0.5 * (minMeshY + maxMeshY);
  const normSock = (spec: SdfSocketSpec | undefined, fallbackPos: Vec3): { pos: Vec3; rot: Quat } => ({
    pos: spec ? [...spec.pos] : fallbackPos,
    rot: spec?.rot ? qNormalize(spec.rot) : IDENT_Q,
  });

  const sockets: Record<SdfAttachmentSocketName, { pos: Vec3; rot: Quat }> = {
    Ground: normSock(recipe.sockets?.Ground, [0, minMeshY, 0]),
    RightHand: normSock(recipe.sockets?.RightHand, [0, maxMeshY, 0]),
    UpperChest: normSock(recipe.sockets?.UpperChest, [0, midY, 0]),
    Head: normSock(recipe.sockets?.Head, [0, minMeshY, 0]),
  };

  return {
    id: recipe.id,
    gridDimensions: [nx, ny, nz],
    bounds: [[...bMin], [...bMax]],
    creaseAngleDeg,
    positions,
    normals,
    indices,
    faceNormals,
    cornerNormals,
    triMaterialIds,
    sharpCreaseEdgeCount,
    maxDihedralAngleDeg,
    sockets,
    sampleSdfAt(p: Vec3): { distance: number; materialId: SdfMaterialId } {
      const s: EvalScratch = { d: 0, mat: MAT_MATTE };
      evalRoot(p[0], p[1], p[2], s);
      return { distance: s.d, materialId: s.mat };
    },
    toFrameScene(opts = {}): FrameScene {
      const sockName = opts.socket ?? 'Ground';
      const localSock = sockets[sockName];
      const worldPos = opts.worldSocketPos ?? [0, 0, 0];
      const worldRot = opts.worldSocketRot ? qNormalize(opts.worldSocketRot) : IDENT_Q;
      const relRot = qNormalize(qMul(worldRot, qConj(localSock.rot)));

      const b = new FrameSceneBuilder(opts.frameIndex ?? 0, opts.tMs ?? 0);
      for (let t = 0; t < nTris; t++) {
        const matId = triMaterialIds[t];
        const cornerIdx: [number, number, number] = [0, 0, 0];
        for (let c = 0; c < 3; c++) {
          const vi = indices[t * 3 + c];
          const lp: Vec3 = [
            positions[vi * 3] - localSock.pos[0],
            positions[vi * 3 + 1] - localSock.pos[1],
            positions[vi * 3 + 2] - localSock.pos[2],
          ];
          const co = (t * 3 + c) * 3;
          const cn: Vec3 = [cornerNormals[co], cornerNormals[co + 1], cornerNormals[co + 2]];
          const wp = vAdd(worldPos, qRotate(relRot, lp));
          const wn = qRotate(relRot, cn);
          cornerIdx[c] = b.vertex(wp, wn);
        }
        b.triangle(cornerIdx[0], cornerIdx[1], cornerIdx[2], {
          partId: 300 + matId,
          occlusionGroup: OCCLUSION_GROUP.attachment,
          materialId: matId - 1,
          layerPriority: 5,
          partClass: PART_CLASS.prop,
          flags: 0,
        });
      }
      return b.finish();
    },
  };
}

/**
 * Transforms a `CompiledSdfPropMesh`'s vertex positions and corner normals into world space
 * by aligning its named `socketName` (`Head | RightHand | UpperChest | Ground`) to `worldSocket`.
 */
export function attachSdfPropToSocket(
  mesh: CompiledSdfPropMesh,
  socketName: SdfAttachmentSocketName,
  worldSocket: { pos: Vec3; rot?: Quat },
): { positions: Float64Array; cornerNormals: Float64Array } {
  const localSock = mesh.sockets[socketName];
  const worldRot = worldSocket.rot ? qNormalize(worldSocket.rot) : IDENT_Q;
  const relRot = qNormalize(qMul(worldRot, qConj(localSock.rot)));

  const nVerts = mesh.positions.length / 3;
  const outPos = new Float64Array(nVerts * 3);
  for (let v = 0; v < nVerts; v++) {
    const o = v * 3;
    const rel: Vec3 = [
      mesh.positions[o] - localSock.pos[0],
      mesh.positions[o + 1] - localSock.pos[1],
      mesh.positions[o + 2] - localSock.pos[2],
    ];
    const wp = vAdd(worldSocket.pos, qRotate(relRot, rel));
    outPos[o] = wp[0];
    outPos[o + 1] = wp[1];
    outPos[o + 2] = wp[2];
  }

  const nCorners = mesh.cornerNormals.length / 3;
  const outCornerN = new Float64Array(nCorners * 3);
  for (let c = 0; c < nCorners; c++) {
    const o = c * 3;
    const wn = qRotate(relRot, [
      mesh.cornerNormals[o],
      mesh.cornerNormals[o + 1],
      mesh.cornerNormals[o + 2],
    ]);
    outCornerN[o] = wn[0];
    outCornerN[o + 1] = wn[1];
    outCornerN[o + 2] = wn[2];
  }
  return { positions: outPos, cornerNormals: outCornerN };
}

// ---------------------------------------------------------------------------
// Zero-Token-On-Pass Craftsmanship Linter (`lintSdfPropMesh`)
// ---------------------------------------------------------------------------

export type SdfCraftDefectCode =
  | 'FLOATING_PART'
  | 'SELF_INTERSECTION'
  | 'SILHOUETTE_COLLAPSE_8DIR';

export interface SdfCraftDefect {
  code: SdfCraftDefectCode;
  message: string;
  details: Record<string, number>;
}

export interface SdfCraftLintOptions {
  /** Minimum ratio `minArea8Dir / maxArea8Dir` before flagging `SILHOUETTE_COLLAPSE_8DIR` (default `0.18`). */
  minSilhouetteAreaRatio?: number;
  /** Minimum projected width/height ratio relative to max span across all 8 yaws (default `0.12`). */
  minSilhouetteSpanRatio?: number;
}

export interface SdfCraftLintReport {
  readonly ok: boolean;
  readonly isWatertight2Manifold: boolean;
  readonly openBoundaryEdges: number;
  readonly nonManifoldEdges: number;
  readonly componentCount: number;
  readonly selfIntersectingPairs: number;
  readonly silhouetteAreas8Dir: readonly number[];
  readonly issues: readonly SdfCraftDefect[];
  /** Zero-token-on-pass law: strictly `""` (0 characters / 0 tokens) whenever `ok === true`. */
  readonly diagnosticText: string;
  readonly tokenEstimate: number;
}

/** Exact Möller–Trumbore segment `[s0, s1]` vs interior of triangle `(t0, t1, t2)` intersection test. */
function segmentHitsTriangle(
  s0: Vec3,
  s1: Vec3,
  t0: Vec3,
  t1: Vec3,
  t2: Vec3,
): boolean {
  const dir: Vec3 = [s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]];
  const e1: Vec3 = [t1[0] - t0[0], t1[1] - t0[1], t1[2] - t0[2]];
  const e2: Vec3 = [t2[0] - t0[0], t2[1] - t0[1], t2[2] - t0[2]];
  const h = vCross(dir, e2);
  const a = vDot(e1, h);
  if (Math.abs(a) < 1e-10) return false;
  const f = 1 / a;
  const s: Vec3 = [s0[0] - t0[0], s0[1] - t0[1], s0[2] - t0[2]];
  const u = f * vDot(s, h);
  if (u <= 1e-5 || u >= 1 - 1e-5) return false;
  const q = vCross(s, e1);
  const v = f * vDot(dir, q);
  if (v <= 1e-5 || u + v >= 1 - 1e-5) return false;
  const t = f * vDot(e2, q);
  return t > 1e-5 && t < 1 - 1e-5;
}

function nonAdjacentTrianglesIntersect(
  a0: Vec3,
  a1: Vec3,
  a2: Vec3,
  b0: Vec3,
  b1: Vec3,
  b2: Vec3,
): boolean {
  return (
    segmentHitsTriangle(a0, a1, b0, b1, b2) ||
    segmentHitsTriangle(a1, a2, b0, b1, b2) ||
    segmentHitsTriangle(a2, a0, b0, b1, b2) ||
    segmentHitsTriangle(b0, b1, a0, a1, a2) ||
    segmentHitsTriangle(b1, b2, a0, a1, a2) ||
    segmentHitsTriangle(b2, b0, a0, a1, a2)
  );
}

/**
 * Zero-token-on-pass Craftsmanship Linter for compiled or imported SDF prop meshes.
 *
 * Audits:
 *   1. Watertight 2-manifold edge pairing & connected components (`FLOATING_PART`)
 *   2. Folded-over adjacent faces & spatial-hashed triangle-triangle crossings (`SELF_INTERSECTION`)
 *   3. 8-direction isometric silhouette occupancy & aspect ratio (`SILHOUETTE_COLLAPSE_8DIR`)
 */
export function lintSdfPropMesh(
  mesh: { positions: Float64Array; indices: Uint32Array },
  opts: SdfCraftLintOptions = {},
): SdfCraftLintReport {
  const minAreaRatio = opts.minSilhouetteAreaRatio ?? 0.18;
  const minSpanRatio = opts.minSilhouetteSpanRatio ?? 0.12;

  const { positions, indices } = mesh;
  const nVerts = positions.length / 3;
  const nTris = indices.length / 3;
  const issues: SdfCraftDefect[] = [];

  // Weld coincident vertices within 1e-6 m so topology checks work on both welded and split meshes.
  const weldMap = new Int32Array(nVerts);
  const coordBuckets = new Map<string, number>();
  let uniqueVertCount = 0;
  for (let v = 0; v < nVerts; v++) {
    const qx = Math.round(positions[v * 3] * 1e6);
    const qy = Math.round(positions[v * 3 + 1] * 1e6);
    const qz = Math.round(positions[v * 3 + 2] * 1e6);
    const key = `${qx},${qy},${qz}`;
    let wid = coordBuckets.get(key);
    if (wid === undefined) {
      wid = uniqueVertCount++;
      coordBuckets.set(key, wid);
    }
    weldMap[v] = wid;
  }

  // 1. Half-edge manifold audit + connected components (`FLOATING_PART`).
  const directedHalfEdges = new Map<string, number>();
  const undirectedCounts = new Map<string, number>();
  const vertAdj: number[][] = Array.from({ length: uniqueVertCount }, () => []);
  const activeVerts = new Uint8Array(uniqueVertCount);

  for (let t = 0; t < nTris; t++) {
    const w0 = weldMap[indices[t * 3]];
    const w1 = weldMap[indices[t * 3 + 1]];
    const w2 = weldMap[indices[t * 3 + 2]];
    activeVerts[w0] = 1;
    activeVerts[w1] = 1;
    activeVerts[w2] = 1;
    vertAdj[w0].push(w1, w2);
    vertAdj[w1].push(w0, w2);
    vertAdj[w2].push(w0, w1);

    const edges: [number, number][] = [
      [w0, w1],
      [w1, w2],
      [w2, w0],
    ];
    for (const [a, b] of edges) {
      const dirKey = `${a}>${b}`;
      directedHalfEdges.set(dirKey, (directedHalfEdges.get(dirKey) ?? 0) + 1);
      const uKey = a < b ? `${a}-${b}` : `${b}-${a}`;
      undirectedCounts.set(uKey, (undirectedCounts.get(uKey) ?? 0) + 1);
    }
  }

  let openBoundaryEdges = 0;
  let nonManifoldEdges = 0;
  for (const [uKey, count] of undirectedCounts.entries()) {
    if (count === 1) {
      openBoundaryEdges++;
    } else if (count !== 2) {
      nonManifoldEdges++;
    } else {
      const [sa, sb] = uKey.split('-');
      if ((directedHalfEdges.get(`${sa}>${sb}`) ?? 0) !== 1 || (directedHalfEdges.get(`${sb}>${sa}`) ?? 0) !== 1) {
        nonManifoldEdges++;
      }
    }
  }
  const isWatertight2Manifold = nTris > 0 && openBoundaryEdges === 0 && nonManifoldEdges === 0;

  // BFS connected components across welded vertices.
  const visited = new Uint8Array(uniqueVertCount);
  let componentCount = 0;
  const compSizes: number[] = [];
  const bfsQueue: number[] = [];
  for (let v = 0; v < uniqueVertCount; v++) {
    if (!activeVerts[v] || visited[v]) continue;
    componentCount++;
    visited[v] = 1;
    bfsQueue.length = 0;
    bfsQueue.push(v);
    let size = 0;
    while (bfsQueue.length > 0) {
      const cur = bfsQueue.pop()!;
      size++;
      for (const nb of vertAdj[cur]) {
        if (!visited[nb]) {
          visited[nb] = 1;
          bfsQueue.push(nb);
        }
      }
    }
    compSizes.push(size);
  }

  if (componentCount > 1) {
    compSizes.sort((a, b) => b - a);
    issues.push({
      code: 'FLOATING_PART',
      message: `Detected ${componentCount} disconnected mesh islands (secondary island has ${compSizes[1]} vertices); connect floating geometry via union/support struts.`,
      details: { componentCount, detachedVertices: compSizes[1] },
    });
  }

  // 2. Spatial-hashed exact triangle-triangle `SELF_INTERSECTION` check.
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < nVerts; v++) {
    const px = positions[v * 3];
    const py = positions[v * 3 + 1];
    const pz = positions[v * 3 + 2];
    if (px < minX) minX = px;
    if (py < minY) minY = py;
    if (pz < minZ) minZ = pz;
    if (px > maxX) maxX = px;
    if (py > maxY) maxY = py;
    if (pz > maxZ) maxZ = pz;
  }

  const triAabb = new Float64Array(nTris * 6);
  let meanTriSpan = 0;
  for (let t = 0; t < nTris; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    const x0 = Math.min(positions[i0], positions[i1], positions[i2]);
    const y0 = Math.min(positions[i0 + 1], positions[i1 + 1], positions[i2 + 1]);
    const z0 = Math.min(positions[i0 + 2], positions[i1 + 2], positions[i2 + 2]);
    const x1 = Math.max(positions[i0], positions[i1], positions[i2]);
    const y1 = Math.max(positions[i0 + 1], positions[i1 + 1], positions[i2 + 1]);
    const z1 = Math.max(positions[i0 + 2], positions[i1 + 2], positions[i2 + 2]);
    const o = t * 6;
    triAabb[o] = x0;
    triAabb[o + 1] = y0;
    triAabb[o + 2] = z0;
    triAabb[o + 3] = x1;
    triAabb[o + 4] = y1;
    triAabb[o + 5] = z1;
    meanTriSpan += (x1 - x0 + (y1 - y0) + (z1 - z0)) / 3;
  }
  const bucketSize = Math.max(1e-3, (meanTriSpan / Math.max(1, nTris)) * 2.2);
  const invBucket = 1 / bucketSize;
  const spatialBuckets = new Map<number, number[]>();

  for (let t = 0; t < nTris; t++) {
    const o = t * 6;
    const bx0 = Math.floor((triAabb[o] - minX) * invBucket);
    const by0 = Math.floor((triAabb[o + 1] - minY) * invBucket);
    const bz0 = Math.floor((triAabb[o + 2] - minZ) * invBucket);
    const bx1 = Math.floor((triAabb[o + 3] - minX) * invBucket);
    const by1 = Math.floor((triAabb[o + 4] - minY) * invBucket);
    const bz1 = Math.floor((triAabb[o + 5] - minZ) * invBucket);
    for (let bz = bz0; bz <= bz1; bz++) {
      for (let by = by0; by <= by1; by++) {
        for (let bx = bx0; bx <= bx1; bx++) {
          const hKey = ((bz & 1023) << 20) | ((by & 1023) << 10) | (bx & 1023);
          let arr = spatialBuckets.get(hKey);
          if (!arr) {
            arr = [];
            spatialBuckets.set(hKey, arr);
          }
          arr.push(t);
        }
      }
    }
  }

  let selfIntersectingPairs = 0;
  const testedPairs = new Set<number>();
  for (const bucket of spatialBuckets.values()) {
    const blen = bucket.length;
    for (let i = 0; i < blen && selfIntersectingPairs < 32; i++) {
      const ta = bucket[i];
      const aw0 = weldMap[indices[ta * 3]];
      const aw1 = weldMap[indices[ta * 3 + 1]];
      const aw2 = weldMap[indices[ta * 3 + 2]];
      const ao = ta * 6;

      for (let j = i + 1; j < blen && selfIntersectingPairs < 32; j++) {
        const tb = bucket[j];
        const lo = ta < tb ? ta : tb;
        const hi = ta < tb ? tb : ta;
        const pairKey = lo * nTris + hi;
        if (testedPairs.has(pairKey)) continue;

        const bo = tb * 6;
        if (
          triAabb[ao + 3] < triAabb[bo] ||
          triAabb[bo + 3] < triAabb[ao] ||
          triAabb[ao + 4] < triAabb[bo + 1] ||
          triAabb[bo + 4] < triAabb[ao + 1] ||
          triAabb[ao + 5] < triAabb[bo + 2] ||
          triAabb[bo + 5] < triAabb[ao + 2]
        ) {
          continue;
        }

        const bw0 = weldMap[indices[tb * 3]];
        const bw1 = weldMap[indices[tb * 3 + 1]];
        const bw2 = weldMap[indices[tb * 3 + 2]];
        // Skip triangles sharing at least 1 welded vertex.
        if (
          aw0 === bw0 || aw0 === bw1 || aw0 === bw2 ||
          aw1 === bw0 || aw1 === bw1 || aw1 === bw2 ||
          aw2 === bw0 || aw2 === bw1 || aw2 === bw2
        ) {
          continue;
        }
        testedPairs.add(pairKey);

        const ai0 = indices[ta * 3] * 3;
        const ai1 = indices[ta * 3 + 1] * 3;
        const ai2 = indices[ta * 3 + 2] * 3;
        const bi0 = indices[tb * 3] * 3;
        const bi1 = indices[tb * 3 + 1] * 3;
        const bi2 = indices[tb * 3 + 2] * 3;
        if (
          nonAdjacentTrianglesIntersect(
            [positions[ai0], positions[ai0 + 1], positions[ai0 + 2]],
            [positions[ai1], positions[ai1 + 1], positions[ai1 + 2]],
            [positions[ai2], positions[ai2 + 1], positions[ai2 + 2]],
            [positions[bi0], positions[bi0 + 1], positions[bi0 + 2]],
            [positions[bi1], positions[bi1 + 1], positions[bi1 + 2]],
            [positions[bi2], positions[bi2 + 1], positions[bi2 + 2]],
          )
        ) {
          selfIntersectingPairs++;
        }
      }
    }
  }

  if (selfIntersectingPairs > 0 || nonManifoldEdges > 0) {
    issues.push({
      code: 'SELF_INTERSECTION',
      message: `Detected ${selfIntersectingPairs} self-intersecting triangle pair(s) and ${nonManifoldEdges} non-manifold edge(s).`,
      details: { selfIntersectingPairs, nonManifoldEdges },
    });
  }

  // 3. 8-Direction isometric silhouette occupancy & span check (`SILHOUETTE_COLLAPSE_8DIR`).
  const GRID_PX = 48;
  const maxSpan3D = Math.max(1e-6, maxX - minX, maxY - minY, maxZ - minZ);
  const cx3 = 0.5 * (minX + maxX);
  const cy3 = 0.5 * (minY + maxY);
  const cz3 = 0.5 * (minZ + maxZ);
  const scalePx = (GRID_PX - 6) / maxSpan3D;

  const silhouetteAreas8Dir: number[] = [];
  let minSpanObserved = 1;
  let worstSpanYaw = 0;

  for (let d = 0; d < 8; d++) {
    const yaw = DIR_YAW_DEG[d] * DEG2RAD;
    const c = cos(yaw);
    const s = sin(yaw);
    const mask = new Uint8Array(GRID_PX * GRID_PX);
    let viewMinU = Infinity;
    let viewMaxU = -Infinity;
    let viewMinV = Infinity;
    let viewMaxV = -Infinity;

    for (let v = 0; v < nVerts; v++) {
      const rx = positions[v * 3] - cx3;
      const ry = positions[v * 3 + 1] - cy3;
      const rz = positions[v * 3 + 2] - cz3;
      const u = rx * c + rz * s;
      if (u < viewMinU) viewMinU = u;
      if (u > viewMaxU) viewMaxU = u;
      if (ry < viewMinV) viewMinV = ry;
      if (ry > viewMaxV) viewMaxV = ry;
    }

    const spanRatio = Math.min(viewMaxU - viewMinU, viewMaxV - viewMinV) / maxSpan3D;
    if (spanRatio < minSpanObserved) {
      minSpanObserved = spanRatio;
      worstSpanYaw = DIR_YAW_DEG[d];
    }

    for (let t = 0; t < nTris; t++) {
      const i0 = indices[t * 3] * 3;
      const i1 = indices[t * 3 + 1] * 3;
      const i2 = indices[t * 3 + 2] * 3;
      const x0 = GRID_PX * 0.5 + ((positions[i0] - cx3) * c + (positions[i0 + 2] - cz3) * s) * scalePx;
      const y0 = GRID_PX * 0.5 - (positions[i0 + 1] - cy3) * scalePx;
      const x1 = GRID_PX * 0.5 + ((positions[i1] - cx3) * c + (positions[i1 + 2] - cz3) * s) * scalePx;
      const y1 = GRID_PX * 0.5 - (positions[i1 + 1] - cy3) * scalePx;
      const x2 = GRID_PX * 0.5 + ((positions[i2] - cx3) * c + (positions[i2 + 2] - cz3) * s) * scalePx;
      const y2 = GRID_PX * 0.5 - (positions[i2 + 1] - cy3) * scalePx;

      const area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      if (Math.abs(area2) < 1e-6) continue;
      const invA = 1 / area2;
      const b0x = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
      const b1x = Math.min(GRID_PX - 1, Math.floor(Math.max(x0, x1, x2)));
      const b0y = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
      const b1y = Math.min(GRID_PX - 1, Math.floor(Math.max(y0, y1, y2)));
      for (let py = b0y; py <= b1y; py++) {
        const sy = py + 0.5;
        for (let px = b0x; px <= b1x; px++) {
          if (mask[py * GRID_PX + px]) continue;
          const sx = px + 0.5;
          const w0 = ((x2 - x1) * (sy - y1) - (y2 - y1) * (sx - x1)) * invA;
          const w1 = ((x0 - x2) * (sy - y2) - (y0 - y2) * (sx - x2)) * invA;
          const w2 = 1 - w0 - w1;
          if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
            mask[py * GRID_PX + px] = 1;
          }
        }
      }
    }

    let area = 0;
    for (let i = 0; i < mask.length; i++) area += mask[i];
    silhouetteAreas8Dir.push(area);
  }

  let minArea = Infinity;
  let maxArea = 0;
  for (const a of silhouetteAreas8Dir) {
    if (a < minArea) minArea = a;
    if (a > maxArea) maxArea = a;
  }
  const areaRatio = maxArea > 0 ? minArea / maxArea : 0;
  if (nTris === 0 || maxArea === 0 || areaRatio < minAreaRatio || minSpanObserved < minSpanRatio) {
    issues.push({
      code: 'SILHOUETTE_COLLAPSE_8DIR',
      message: `8-dir silhouette collapsed (min/max area ratio ${areaRatio.toFixed(3)}, worst span ratio ${minSpanObserved.toFixed(3)} at yaw ${worstSpanYaw} deg).`,
      details: {
        areaRatio,
        minSpanRatio: minSpanObserved,
        worstYawDeg: worstSpanYaw,
      },
    });
  }

  const ok = issues.length === 0;
  // Zero-token-on-pass: strictly empty string and 0 estimated tokens when clean!
  const diagnosticText = ok ? '' : issues.map((iss) => `[${iss.code}] ${iss.message}`).join('\n');
  const tokenEstimate = ok ? 0 : Math.ceil(diagnosticText.length / 4);

  return {
    ok,
    isWatertight2Manifold,
    openBoundaryEdges,
    nonManifoldEdges,
    componentCount,
    selfIntersectingPairs,
    silhouetteAreas8Dir,
    issues,
    diagnosticText,
    tokenEstimate,
  };
}

// ---------------------------------------------------------------------------
// Canonical Hard-Surface Prop Recipe Builders (Trademark-Clean Open Core)
// ---------------------------------------------------------------------------

/** Builds a clean-room Gothic Iron & Glass Lantern `SdfPropRecipe` with sharp `> 60 deg` cage ribs and sockets. */
export function buildGothicLanternRecipe(resolution = 48): SdfPropRecipe {
  return {
    id: 'gothic_iron_lantern',
    resolution,
    bounds: [
      [-0.28, -0.06, -0.28],
      [0.28, 0.56, 0.28],
    ],
    creaseAngleDeg: 60,
    root: {
      op: 'union',
      children: [
        // Sharp 90-deg stepped iron base plinth
        {
          op: 'rrect_prism',
          translate: [0, 0.04, 0],
          halfSize: [0.15, 0.035, 0.15],
          cornerRadius: 0,
          material: MAT_MATTE,
        },
        // Glowing faceted hexagonal glass core
        {
          op: 'cylinder',
          translate: [0, 0.22, 0],
          radius: 0.105,
          height: 0.29,
          sides: 6,
          material: MAT_GLASS,
        },
        // 4 radial hard-edge corner iron ribs
        {
          op: 'array_radial',
          count: 4,
          radiusOffset: 0.125,
          child: {
            op: 'rrect_prism',
            translate: [0, 0.22, 0],
            halfSize: [0.022, 0.16, 0.022],
            cornerRadius: 0,
            material: MAT_CHROME,
          },
        },
        // Faceted gothic pyramidal roof + spire finial via lathe
        {
          op: 'lathe',
          facets: 6,
          material: MAT_MATTE,
          profile: [
            [0.18, 0.36],
            [0.14, 0.41],
            [0.055, 0.46],
            [0.025, 0.50],
          ],
        },
        // Swept top suspension arch handle
        {
          op: 'tube_sweep',
          material: MAT_ACCENT,
          radius: 0.02,
          squareSection: true,
          path: [
            [-0.06, 0.46, 0],
            [0, 0.51, 0],
            [0.06, 0.46, 0],
          ],
        },
      ],
    },
    decals: [
      {
        id: 'front_ward_seal',
        mode: 'planar',
        origin: [0, 0.04, 0.15],
        normal: [0, 0, 1],
        halfExtents: [0.09, 0.03, 0.03],
        motif: 'ring_seal',
        materialId: MAT_ACCENT,
      },
    ],
    sockets: {
      Ground: { pos: [0, 0.005, 0], rot: IDENT_Q },
      RightHand: { pos: [0, 0.51, 0], rot: IDENT_Q },
    },
  };
}

/** Builds a clean-room Faceted Stone & Chrome Relic `SdfPropRecipe` with engraved runic channels and radial fins. */
export function buildFacetedRelicRecipe(resolution = 48): SdfPropRecipe {
  return {
    id: 'faceted_astrolabe_relic',
    resolution,
    bounds: [
      [-0.28, -0.06, -0.28],
      [0.28, 0.56, 0.28],
    ],
    creaseAngleDeg: 60,
    root: {
      op: 'union',
      children: [
        // Engraved octagonal monolith core
        {
          op: 'engrave',
          material: MAT_ACCENT,
          base: {
            op: 'cylinder',
            translate: [0, 0.25, 0],
            radius: 0.13,
            radiusTop: 0.085,
            height: 0.44,
            sides: 8,
            material: MAT_STONE,
          },
          tool: {
            op: 'rrect_prism',
            translate: [0, 0.26, 0.125],
            halfSize: [0.035, 0.11, 0.04],
            cornerRadius: 0,
            material: MAT_ACCENT,
          },
        },
        // Beveled pedestal collar
        {
          op: 'bevel_edges',
          radius: 0.02,
          children: [
            {
              op: 'rrect_prism',
              translate: [0, 0.04, 0],
              halfSize: [0.16, 0.035, 0.16],
              material: MAT_STONE,
            },
            {
              op: 'array_radial',
              count: 4,
              radiusOffset: 0.135,
              child: {
                op: 'rrect_prism',
                translate: [0, 0.10, 0],
                halfSize: [0.035, 0.065, 0.025],
                material: MAT_CHROME,
              },
            },
          ],
        },
      ],
    },
    decals: [
      {
        id: 'relic_crest',
        mode: 'box',
        origin: [0, 0.26, 0],
        halfExtents: [0.16, 0.12, 0.16],
        motif: 'diamond_crest',
        materialId: MAT_ACCENT,
      },
    ],
    sockets: {
      Ground: { pos: [0, 0.005, 0], rot: IDENT_Q },
      RightHand: { pos: [0, 0.18, 0], rot: IDENT_Q },
      UpperChest: { pos: [0, 0.25, -0.11], rot: IDENT_Q },
    },
  };
}

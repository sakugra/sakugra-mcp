/**
 * T4 Vector Surrealism + Liquid Chrome kit (`posterKitSurreal.ts`).
 *
 *  - Constant-weight (`2..3px`) anti-aliased SDF stroke / fill combinators (flat vector posters).
 *  - Isometric projection, iso brick boxes (mortar coursing) and Penrose impossible-triangle bars.
 *  - Polynomial smooth-min metaballs sphere-traced into a liquid-chrome plate with a mirror floor;
 *    every primary / reflection ray is culled by a screen AABB + bounding-sphere test first.
 *
 * Math law: `+ - * /` and `Math.sqrt/abs/min/max/floor/round` only; transcendentals via `detMath`.
 */
import { PI, atan2, exp, sin } from './detMath.ts';
import { blendRgbaPixel, clampUnit, sdPolyFlat, sdfCoverage, type PosterRgb } from './posterKit.ts';

export type PosterFill = PosterRgb | ((x: number, y: number) => PosterRgb);

export interface SdfPaintStyle {
  readonly fill?: PosterFill | null;
  readonly stroke?: PosterRgb | null;
  /** Constant stroke weight, clamped `2..3px` (default `2.5`). */
  readonly strokeWidthPx?: number;
  readonly opacity?: number;
}

function clampStroke(w: number | undefined): number {
  const v = w ?? 2.5;
  return v < 2 ? 2 : v > 3 ? 3 : v;
}

/** Coverage of a constant-weight stroke centred on the contour `d = 0` (1px analytic AA). */
export function strokeSdfLayer(dPx: number, strokeWidthPx = 2.5): number {
  return clampUnit(0.5 - (Math.abs(dPx) - clampStroke(strokeWidthPx) * 0.5));
}

/**
 * Painter's-algorithm vector layer: SDF fill (flat or 2x2-supersampled pattern) then a constant-weight
 * ink stroke on the contour, over the clipped box `[x0,x1)x[y0,y1)`. Returns touched pixel count.
 */
export function fillAndStrokeSdfRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  sdf: (x: number, y: number) => number,
  style: SdfPaintStyle,
): number {
  const sw = clampStroke(style.strokeWidthPx);
  const reach = sw * 0.5 + 1;
  const op = style.opacity ?? 1;
  const fill = style.fill ?? null;
  const stroke = style.stroke ?? null;
  const ax = Math.max(0, Math.floor(x0 - reach));
  const ay = Math.max(0, Math.floor(y0 - reach));
  const bx = Math.min(canvasW, Math.ceil(x1 + reach));
  const by = Math.min(canvasH, Math.ceil(y1 + reach));
  const acc: [number, number, number] = [0, 0, 0];
  let touched = 0;
  for (let y = ay; y < by; y++) {
    for (let x = ax; x < bx; x++) {
      const px = x + 0.5;
      const py = y + 0.5;
      const d = sdf(px, py);
      if (d > reach) continue;
      const off = (y * canvasW + x) * 4;
      let hit = false;
      if (fill && d < 0.5) {
        let c: PosterRgb;
        if (typeof fill === 'function') {
          acc[0] = acc[1] = acc[2] = 0;
          for (let s = 0; s < 4; s++) {
            const q = fill(px + (s & 1 ? 0.25 : -0.25), py + (s & 2 ? 0.25 : -0.25));
            acc[0] += q[0] * 0.25;
            acc[1] += q[1] * 0.25;
            acc[2] += q[2] * 0.25;
          }
          c = acc;
        } else c = fill;
        blendRgbaPixel(rgba, off, c, sdfCoverage(d) * op);
        hit = true;
      }
      if (stroke) {
        const a = strokeSdfLayer(d, sw) * op;
        if (a > 0) {
          blendRgbaPixel(rgba, off, stroke, a);
          hit = true;
        }
      }
      if (hit) touched++;
    }
  }
  return touched;
}

function flatBounds(v: readonly number[]): [number, number, number, number] {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let i = 0; i < v.length; i += 2) {
    x0 = Math.min(x0, v[i]);
    x1 = Math.max(x1, v[i]);
    y0 = Math.min(y0, v[i + 1]);
    y1 = Math.max(y1, v[i + 1]);
  }
  return [x0, y0, x1, y1];
}

/** Paint a flat polygon `[x0,y0,x1,y1,...]` with fill + constant-weight stroke. */
export function drawPolygonRgba(rgba: Uint8Array, canvasW: number, canvasH: number, poly: readonly number[], style: SdfPaintStyle): number {
  const [x0, y0, x1, y1] = flatBounds(poly);
  return fillAndStrokeSdfRgba(rgba, canvasW, canvasH, x0, y0, x1, y1, (x, y) => sdPolyFlat(x, y, poly), style);
}

// ------------------------------------------------------------------ Isometric bricks

/** 2:1 isometric projection (y down on the plate); `scale` = px per world unit for x, y and z. */
export function projectIsoPoint(x: number, y: number, z: number, cx: number, cy: number, scale: number): [number, number] {
  return [cx + (x - y) * scale, cy + (x + y) * scale * 0.5 - z * scale];
}

/** World box `[x, x+sx] x [y, y+sy] x [z, z+sz]` (z up). */
export interface IsoBrick {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly sx?: number;
  readonly sy?: number;
  readonly sz?: number;
}

export interface IsoBrickFaces {
  readonly top: readonly number[];
  readonly left: readonly number[];
  readonly right: readonly number[];
  /** Convex hexagonal silhouette. */
  readonly hull: readonly number[];
}

export function isoBrickFaces(b: IsoBrick, cx: number, cy: number, scale: number): IsoBrickFaces {
  const x1 = b.x + (b.sx ?? 1);
  const y1 = b.y + (b.sy ?? 1);
  const zb = b.z;
  const zt = b.z + (b.sz ?? 1);
  const p = (x: number, y: number, z: number): [number, number] => projectIsoPoint(x, y, z, cx, cy, scale);
  const f = (...pts: [number, number][]): number[] => pts.flat();
  return {
    top: f(p(b.x, b.y, zt), p(x1, b.y, zt), p(x1, y1, zt), p(b.x, y1, zt)),
    left: f(p(b.x, y1, zt), p(x1, y1, zt), p(x1, y1, zb), p(b.x, y1, zb)),
    right: f(p(x1, y1, zt), p(x1, b.y, zt), p(x1, b.y, zb), p(x1, y1, zb)),
    hull: f(p(b.x, b.y, zt), p(x1, b.y, zt), p(x1, b.y, zb), p(x1, y1, zb), p(b.x, y1, zb), p(b.x, y1, zt)),
  };
}

/** Exact SDF (px) of the iso brick's projected silhouette. */
export function evalIsoBrickSdf(px: number, py: number, brick: IsoBrick, cx: number, cy: number, scale: number): number {
  return sdPolyFlat(px, py, isoBrickFaces(brick, cx, cy, scale).hull);
}

export interface IsoBrickStyle {
  readonly top: PosterRgb;
  readonly left: PosterRgb;
  readonly right: PosterRgb;
  readonly ink?: PosterRgb | null;
  readonly strokeWidthPx?: number;
  /** Running-bond mortar on the two side faces (px sizes on the plate). */
  readonly mortar?: { readonly rgb: PosterRgb; readonly coursePx?: number; readonly brickPx?: number; readonly linePx?: number };
  readonly opacity?: number;
}

function bond(u: number, v: number, col: PosterRgb, m: NonNullable<IsoBrickStyle['mortar']>): PosterRgb {
  const course = m.coursePx ?? 14;
  const brick = m.brickPx ?? 26;
  const line = m.linePx ?? 1.7;
  const row = Math.floor(v / course);
  const mv = v - row * course;
  const uu = u + (row & 1 ? brick * 0.5 : 0);
  const mu = uu - Math.floor(uu / brick) * brick;
  return mv < line || mu < line ? m.rgb : col;
}

/** Draw the three visible faces (top, left `y = y+sy`, right `x = x+sx`) with ink strokes. */
export function drawIsoBrickRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  brick: IsoBrick,
  cx: number,
  cy: number,
  scale: number,
  style: IsoBrickStyle,
): number {
  const f = isoBrickFaces(brick, cx, cy, scale);
  const ink = style.ink === undefined ? ([8, 8, 13] as PosterRgb) : style.ink;
  const base = { stroke: ink, strokeWidthPx: style.strokeWidthPx, opacity: style.opacity };
  const m = style.mortar;
  const yF = brick.y + (brick.sy ?? 1);
  const xF = brick.x + (brick.sx ?? 1);
  // Inverse projection onto each side plane -> (along-face, height) in plate px for the bond pattern.
  const leftFill: PosterFill = m
    ? (X, Y) => {
        const wx = (X - cx) / scale + yF;
        return bond(wx * scale, cy + (wx + yF) * scale * 0.5 - Y, style.left, m);
      }
    : style.left;
  const rightFill: PosterFill = m
    ? (X, Y) => {
        const wy = xF - (X - cx) / scale;
        return bond(wy * scale, cy + (xF + wy) * scale * 0.5 - Y, style.right, m);
      }
    : style.right;
  return (
    drawPolygonRgba(rgba, canvasW, canvasH, f.left, { ...base, fill: leftFill }) +
    drawPolygonRgba(rgba, canvasW, canvasH, f.right, { ...base, fill: rightFill }) +
    drawPolygonRgba(rgba, canvasW, canvasH, f.top, { ...base, fill: style.top })
  );
}

// ------------------------------------------------------------------ Penrose triangle

const SQRT3_2 = Math.sqrt(3) * 0.5;
let penroseKey: readonly number[] = [];
let penrosePoly: number[] = [];

/**
 * Flat polygon (px) of Penrose bar `bar` (`0..2`): the outer face of one side folded into the inner
 * face of the next. The three bars tile the triangular annulus between the outer triangle (side
 * `sizePx`, apex up, centroid `(cx, cy)`) and an inner one inset by two bar rows.
 */
export function penroseBarPolygon(cx: number, cy: number, sizePx: number, bar: number, barWidthFrac = 0.18): number[] {
  const n = 2 / Math.min(0.28, Math.max(0.08, barWidthFrac));
  const unit = sizePx / n;
  const lat = [0, 0, 1, 0, 1, 1, n - 3, 1, n - 4, 2, 1, 2, 1, n - 2, 0, n - 1];
  const turns = ((Math.floor(bar) % 3) + 3) % 3;
  const out: number[] = [];
  for (let k = 0; k < lat.length; k += 2) {
    let i = lat[k];
    let j = lat[k + 1];
    for (let r = 0; r < turns; r++) {
      const ni = n - i - j;
      j = i;
      i = ni;
    }
    out.push(cx + (i + j * 0.5 - n * 0.5) * unit, cy - (j - n / 3) * SQRT3_2 * unit);
  }
  return out;
}

/** Exact SDF (px) of one Penrose bar (one-entry memo so per-pixel calls reuse the polygon). */
export function evalPenroseTriangleBarSdf(px: number, py: number, cx: number, cy: number, sizePx: number, bar: number, barWidthFrac = 0.18): number {
  const k = penroseKey;
  if (k[0] !== cx || k[1] !== cy || k[2] !== sizePx || k[3] !== bar || k[4] !== barWidthFrac) {
    penroseKey = [cx, cy, sizePx, bar, barWidthFrac];
    penrosePoly = penroseBarPolygon(cx, cy, sizePx, bar, barWidthFrac);
  }
  return sdPolyFlat(px, py, penrosePoly);
}

// ------------------------------------------------------------------ Metaballs + liquid chrome

/** Polynomial smooth minimum (blend radius `k`; deviates from `min` by at most `k / 4`). */
export function sminPoly(a: number, b: number, k: number): number {
  if (k <= 0) return a < b ? a : b;
  const h = clampUnit(0.5 + (0.5 * (b - a)) / k);
  return b + (a - b) * h - k * h * (1 - h);
}

/** `[smin, h]` where `h` in `[0..1]` is the material weight of `a` (for blending colours). */
export function sminPolyBlend(a: number, b: number, k: number): [number, number] {
  if (k <= 0) return a < b ? [a, 1] : [b, 0];
  const h = clampUnit(0.5 + (0.5 * (b - a)) / k);
  return [b + (a - b) * h - k * h * (1 - h), h];
}

export interface MetaBall {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly r: number;
}

export function evalMetaballClusterSdf(px: number, py: number, pz: number, balls: readonly MetaBall[], k: number): number {
  let d = 1e9;
  for (let i = 0; i < balls.length; i++) {
    const b = balls[i];
    const dx = px - b.x;
    const dy = py - b.y;
    const dz = pz - b.z;
    const db = Math.sqrt(dx * dx + dy * dy + dz * dz) - b.r;
    d = i === 0 ? db : sminPoly(d, db, k);
  }
  return d;
}

type V3 = readonly [number, number, number];

export interface LiquidChromeOptions {
  readonly balls: readonly MetaBall[];
  /** Smooth-union radius (default `0.35`). */
  readonly k?: number;
  /** Mirror floor plane height (default `-1.1`). */
  readonly floorY?: number;
  readonly eye?: V3;
  readonly target?: V3;
  /** Focal length in half-min-dimension units (default `2.4`). */
  readonly focal?: number;
  readonly skyTop?: PosterRgb;
  readonly horizon?: PosterRgb;
  readonly floor?: PosterRgb;
  readonly rimA?: PosterRgb;
  readonly rimB?: PosterRgb;
  /** Floor grid line colour (`null` = no grid). */
  readonly grid?: PosterRgb | null;
  readonly floorReflectivity?: number;
  readonly maxSteps?: number;
}

export interface LiquidChromeStats {
  /** Primary rays that passed the AABB + bounding-sphere cull and were sphere-traced. */
  readonly marchedRays: number;
  /** Floor reflection rays that were sphere-traced. */
  readonly reflectionRays: number;
  /** Pixels with any chrome coverage (direct or reflected). */
  readonly chromePixels: number;
}

/** Acid-chrome default cluster (unit-ish scale, floor at `-1.1`). */
export const LIQUID_CHROME_DEFAULT_BALLS: readonly MetaBall[] = [
  { x: 0, y: 0.05, z: 0, r: 0.62 },
  { x: -0.72, y: -0.42, z: 0.15, r: 0.38 },
  { x: 0.78, y: -0.5, z: -0.2, r: 0.34 },
  { x: 0.42, y: 0.66, z: 0.2, r: 0.3 },
  { x: -0.5, y: 0.6, z: -0.35, r: 0.26 },
  { x: 0.05, y: -0.82, z: 0.35, r: 0.24 },
];

function norm3(x: number, y: number, z: number): [number, number, number] {
  const l = Math.sqrt(x * x + y * y + z * z) || 1;
  return [x / l, y / l, z / l];
}

function sst(a: number, b: number, x: number): number {
  const t = clampUnit((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}

function unit(c: PosterRgb): [number, number, number] {
  return [c[0] / 255, c[1] / 255, c[2] / 255];
}

/**
 * Render a liquid-chrome metaball cluster over a mirror floor into the whole RGBA8 plate
 * (opaque). Primary rays outside the cluster's projected AABB, or missing its bounding sphere,
 * never march; floor reflection rays are culled the same way against the mirrored cluster.
 */
export function shadeLiquidChromeMetaballsRgba(rgba: Uint8Array, w: number, h: number, opts: LiquidChromeOptions): LiquidChromeStats {
  const balls = opts.balls;
  const k = opts.k ?? 0.35;
  const floorY = opts.floorY ?? -1.1;
  const eye = opts.eye ?? [0, 0.3, -5.2];
  const tgt = opts.target ?? [0, -0.15, 0];
  const maxSteps = opts.maxSteps ?? 64;
  const refl = opts.floorReflectivity ?? 0.62;
  const skyTop = unit(opts.skyTop ?? [8, 8, 14]);
  const horizon = unit(opts.horizon ?? [236, 240, 255]);
  const floorC = unit(opts.floor ?? [6, 6, 10]);
  const rimA = unit(opts.rimA ?? [212, 255, 0]);
  const rimB = unit(opts.rimB ?? [255, 30, 138]);
  const grid = opts.grid === undefined ? unit([255, 30, 138]) : opts.grid ? unit(opts.grid) : null;

  // Camera basis (y up).
  const [fx, fy, fz] = norm3(tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]);
  const [rx, ry, rz] = norm3(fz, 0, -fx);
  const ux = fy * rz - fz * ry;
  const uy = fz * rx - fx * rz;
  const uz = fx * ry - fy * rx;
  const fpx = (opts.focal ?? 2.4) * Math.min(w, h) * 0.5;
  const pix = 1 / fpx;

  // Bounding sphere: union hull grown by the smin bulge (`k / 4`).
  let bcx = 0;
  let bcy = 0;
  let bcz = 0;
  for (const b of balls) {
    bcx += b.x / balls.length;
    bcy += b.y / balls.length;
    bcz += b.z / balls.length;
  }
  let br = 0;
  for (const b of balls) {
    const dx = b.x - bcx;
    const dy = b.y - bcy;
    const dz = b.z - bcz;
    br = Math.max(br, Math.sqrt(dx * dx + dy * dy + dz * dz) + b.r);
  }
  br += Math.max(0, k) * 0.25 + 1e-3;
  const br2 = br * br;

  /** Conservative screen AABB `[x0, y0, x1, y1]` of a sphere (full plate if the eye is near it). */
  const aabb = (sx: number, sy: number, sz: number): [number, number, number, number] => {
    const qx = sx - eye[0];
    const qy = sy - eye[1];
    const qz = sz - eye[2];
    const cxc = qx * rx + qy * ry + qz * rz;
    const cyc = qx * ux + qy * uy + qz * uz;
    const czc = qx * fx + qy * fy + qz * fz;
    if (czc - br <= 1e-3) return [0, 0, w, h];
    const lo = (c: number): number => Math.min((c - br) / (czc - br), (c - br) / (czc + br));
    const hi = (c: number): number => Math.max((c + br) / (czc - br), (c + br) / (czc + br));
    return [w * 0.5 + lo(cxc) * fpx - 1, h * 0.5 - hi(cyc) * fpx - 1, w * 0.5 + hi(cxc) * fpx + 1, h * 0.5 - lo(cyc) * fpx + 1];
  };
  const boxA = aabb(bcx, bcy, bcz);
  const boxR = aabb(bcx, 2 * floorY - bcy, bcz);

  const sdf = (x: number, y: number, z: number): number => evalMetaballClusterSdf(x, y, z, balls, k);

  // Sphere-trace scratch: hit flag, closest approach and its ray parameter.
  let mHit = false;
  let mMin = 0;
  let mT = 0;
  /** Returns `false` (no march) when the ray misses the bounding sphere before `tCap`. */
  const march = (ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, tCap: number): boolean => {
    const qx = ox - bcx;
    const qy = oy - bcy;
    const qz = oz - bcz;
    const b = qx * dx + qy * dy + qz * dz;
    const disc = b * b - (qx * qx + qy * qy + qz * qz - br2);
    if (disc <= 0) return false;
    const sq = Math.sqrt(disc);
    let t = Math.max(0, -b - sq);
    const t1 = Math.min(-b + sq, tCap);
    if (t >= t1) return false;
    mHit = false;
    mMin = 1e9;
    mT = t;
    for (let i = 0; i < maxSteps && t < t1; i++) {
      const d = sdf(ox + dx * t, oy + dy * t, oz + dz * t);
      if (d < mMin) {
        mMin = d;
        mT = t;
      }
      if (d < 4e-4) {
        mHit = true;
        break;
      }
      t += d;
    }
    return true;
  };

  const E: [number, number, number] = [0, 0, 0];
  /** Studio environment seen in reflections: horizon glow, softbox strips, dark acid floor. */
  const env = (x: number, y: number, z: number): void => {
    if (y > 0) {
      const g = exp(-y * 6);
      const box = sst(0.34, 0.38, y) * (1 - sst(0.68, 0.72, y)) * sst(0.1, 0.16, sin(atan2(x, -z) * 3 + 0.5));
      for (let c = 0; c < 3; c++) E[c] = skyTop[c] + (horizon[c] * 1.1 - skyTop[c]) * g + 0.9 * box;
    } else {
      const ky = sst(0, 0.3, -y) * exp(y * 1.5);
      const chk = sin((x / -y) * 2.5) * sin((z / -y) * 2.5) > 0;
      for (let c = 0; c < 3; c++) E[c] = floorC[c] + ky * (chk ? rimA[c] * 0.55 : rimB[c] * 0.3);
    }
  };

  const S: [number, number, number] = [0, 0, 0];
  /** Chrome BRDF at `p` for incoming `d`: dispersive env reflection + Fresnel rim + razor spec. */
  const chrome = (px: number, py: number, pz: number, dx: number, dy: number, dz: number): void => {
    const e = 1.5e-3;
    const a = sdf(px + e, py - e, pz - e);
    const b = sdf(px - e, py - e, pz + e);
    const c = sdf(px - e, py + e, pz - e);
    const d = sdf(px + e, py + e, pz + e);
    const [nx, ny, nz] = norm3(a - b - c + d, -a - b + c + d, -a + b - c + d);
    const dn = dx * nx + dy * ny + dz * nz;
    const qx = dx - 2 * dn * nx;
    const qy = dy - 2 * dn * ny;
    const qz = dz - 2 * dn * nz;
    const f1 = 1 - clampUnit(-dn);
    const fr = f1 * f1 * f1;
    const dsp = 0.02 + 0.12 * fr;
    env(qx, qy + dsp, qz);
    S[0] = E[0];
    env(qx, qy, qz);
    S[1] = E[1];
    env(qx, qy - dsp, qz);
    S[2] = E[2];
    const ph = 0.5 + 0.5 * sin(5 * atan2(ny, nx) + nz * 4);
    let sp = Math.max(0, qx * -0.45 + qy * 0.75 + qz * -0.49);
    for (let i = 0; i < 7; i++) sp *= sp; // ^128
    for (let i = 0; i < 3; i++) S[i] += fr * (rimA[i] + (rimB[i] - rimA[i]) * ph) * 0.9 + 2.2 * sp;
  };

  const byte = (v: number): number => (v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255));
  const halfW = w * 0.5;
  const halfH = h * 0.5;
  const sky = (dy: number, out: number[]): void => {
    const g = 0.32 * exp(-Math.max(0, dy) * 9);
    for (let c = 0; c < 3; c++) out[c] = skyTop[c] + (horizon[c] - skyTop[c]) * g;
  };
  const col = [0, 0, 0];
  let marched = 0;
  let reflected = 0;
  let chromePx = 0;

  for (let y = 0; y < h; y++) {
    const sy = (halfH - y - 0.5) * pix;
    const inRowA = y + 1 > boxA[1] && y < boxA[3];
    const inRowR = y + 1 > boxR[1] && y < boxR[3];
    for (let x = 0; x < w; x++) {
      const sx = (x + 0.5 - halfW) * pix;
      const [dx, dy, dz] = norm3(rx * sx + ux * sy + fx, ry * sx + uy * sy + fy, rz * sx + uz * sy + fz);
      const tFloor = dy < -1e-6 && eye[1] > floorY ? (floorY - eye[1]) / dy : Infinity;
      let cov = 0;
      let isChrome = false;
      if (inRowA && x + 1 > boxA[0] && x < boxA[2] && march(eye[0], eye[1], eye[2], dx, dy, dz, tFloor)) {
        marched++;
        cov = mHit ? 1 : clampUnit(1 - mMin / (mT * pix));
        if (cov > 0) chrome(eye[0] + dx * mT, eye[1] + dy * mT, eye[2] + dz * mT, dx, dy, dz);
      }
      if (cov < 1) {
        if (tFloor < Infinity) {
          const fpX = eye[0] + dx * tFloor;
          const fpZ = eye[2] + dz * tFloor;
          const fog = 1 - exp(-tFloor * 0.06);
          const fp = tFloor * pix;
          let line = 0;
          if (grid) {
            const cell = 0.5;
            const gu = fpX / cell - Math.floor(fpX / cell);
            const gv = fpZ / cell - Math.floor(fpZ / cell);
            const lw = 0.012;
            const fu = fp + lw;
            const fv = fp / Math.max(0.05, -dy) + lw;
            const lu = clampUnit(1 - (Math.min(gu, 1 - gu) * cell) / fu) * (lw / fu);
            const lv = clampUnit(1 - (Math.min(gv, 1 - gv) * cell) / fv) * (lw / fv);
            line = Math.max(lu, lv) * 3;
          }
          // Contact occlusion under the cluster.
          let ao = 1;
          const hx = fpX - bcx;
          const hz = fpZ - bcz;
          if (hx * hx + hz * hz < (br + 0.6) * (br + 0.6)) ao = 0.3 + 0.7 * clampUnit(sdf(fpX, floorY, fpZ) / 0.6);
          for (let c = 0; c < 3; c++) col[c] = (floorC[c] + (grid ? grid[c] * line : 0)) * ao;
          // Mirror reflection of the cluster (reflected ray culled by the mirrored AABB + sphere).
          let rc = 0;
          if (inRowR && x + 1 > boxR[0] && x < boxR[2] && march(fpX, floorY, fpZ, dx, -dy, dz, Infinity)) {
            reflected++;
            rc = mHit ? 1 : clampUnit(1 - mMin / ((tFloor + mT) * pix));
            if (rc > 0) {
              const sv0 = S[0];
              const sv1 = S[1];
              const sv2 = S[2];
              chrome(fpX + dx * mT, floorY - dy * mT, fpZ + dz * mT, dx, -dy, dz);
              const kr = rc * refl * (0.55 + 0.45 * (1 - clampUnit(-dy * 4)));
              col[0] += (S[0] - col[0]) * kr;
              col[1] += (S[1] - col[1]) * kr;
              col[2] += (S[2] - col[2]) * kr;
              S[0] = sv0;
              S[1] = sv1;
              S[2] = sv2;
            }
          }
          if (rc <= 0) {
            env(dx, -dy, dz);
            for (let c = 0; c < 3; c++) col[c] += E[c] * 0.06;
          }
          const sk = horizon;
          for (let c = 0; c < 3; c++) col[c] += (sk[c] * 0.18 - col[c]) * fog;
          if (rc > 0) isChrome = true;
        } else sky(dy, col);
      }
      if (cov > 0) {
        isChrome = true;
        for (let c = 0; c < 3; c++) col[c] += (S[c] - col[c]) * cov;
      }
      if (isChrome) chromePx++;
      const o = (y * w + x) * 4;
      rgba[o] = byte(col[0]);
      rgba[o + 1] = byte(col[1]);
      rgba[o + 2] = byte(col[2]);
      rgba[o + 3] = 255;
    }
  }
  return { marchedRays: marched, reflectionRays: reflected, chromePixels: chromePx };
}

/** Plate-space unit used by poster layouts: `PI` re-exported angle helper for iso / Penrose rotations. */
export const SURREAL_ISO_ANGLE = PI / 6;

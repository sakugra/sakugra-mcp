/**
 * Pure scalar detMath optical and non-Euclidean folding primitives.
 *
 * Zero JS array allocations in hot loops, zero Math.hypot, zero Math trig.
 */
import { atan2, clamp01, cos, exp, sin, TAU } from '@sakugra/contracts';

export const DISPERSION_IOR_R = 1.48;
export const DISPERSION_IOR_G = 1.52;
export const DISPERSION_IOR_B = 1.57;

export interface RefractVecScratch {
  x: number;
  y: number;
  z: number;
  tir: boolean;
}

export interface ChromaticRefractScratch {
  rx: number;
  ry: number;
  rz: number;
  gx: number;
  gy: number;
  gz: number;
  bx: number;
  by: number;
  bz: number;
  tirCount: number;
}

export interface FoldVec3Scratch {
  x: number;
  y: number;
  z: number;
  scale: number;
}

export function createRefractScratch(): RefractVecScratch {
  return { x: 0, y: 0, z: 1, tir: false };
}

export function createChromaticRefractScratch(): ChromaticRefractScratch {
  return {
    rx: 0, ry: 0, rz: 1,
    gx: 0, gy: 0, gz: 1,
    bx: 0, by: 0, bz: 1,
    tirCount: 0,
  };
}

export function createFoldScratch(): FoldVec3Scratch {
  return { x: 0, y: 0, z: 0, scale: 1 };
}

/** Polynomial smooth-min for liquid mercury and organic SDF blending. */
export function sminPoly(a: number, b: number, k: number): number {
  if (k <= 0) return a < b ? a : b;
  const h = clamp01(0.5 + (0.5 * (b - a)) / k);
  return b + (a - b) * h - k * h * (1 - h);
}

/** Polynomial smooth-max for smooth bevelled boolean intersection/carving. */
export function smaxPoly(a: number, b: number, k: number): number {
  return -sminPoly(-a, -b, k);
}

/** Physically grounded Schlick Fresnel reflectance approximation. */
export function fresnelSchlick(cosTheta: number, f0: number): number {
  const om = 1 - clamp01(cosTheta);
  const om2 = om * om;
  return f0 + (1 - f0) * om2 * om2 * om;
}

/**
 * Zero-allocation scalar Snell refraction.
 * Expects normalized incident direction `(ix, iy, iz)` and outward surface normal `(nx, ny, nz)`.
 * Flips normal orientation automatically when ray exits from inside the medium (`dot(I, N) > 0`).
 * Returns `true` when transmitted, `false` on total internal reflection (writes reflection vector).
 */
export function refractScalar(
  ix: number,
  iy: number,
  iz: number,
  nx: number,
  ny: number,
  nz: number,
  eta: number,
  out: RefractVecScratch,
): boolean {
  let dotNI = ix * nx + iy * ny + iz * nz;
  let onx = nx;
  let ony = ny;
  let onz = nz;
  if (dotNI > 0) {
    onx = -nx;
    ony = -ny;
    onz = -nz;
    dotNI = -dotNI;
  }
  const cosI = -dotNI;
  const sin2T = eta * eta * (1 - cosI * cosI);
  if (sin2T >= 1) {
    out.x = ix - 2 * dotNI * onx;
    out.y = iy - 2 * dotNI * ony;
    out.z = iz - 2 * dotNI * onz;
    out.tir = true;
    return false;
  }
  const cosT = Math.sqrt(1 - sin2T);
  const k = eta * cosI - cosT;
  const tx = eta * ix + k * onx;
  const ty = eta * iy + k * ony;
  const tz = eta * iz + k * onz;
  const invLen = 1 / (Math.sqrt(tx * tx + ty * ty + tz * tz) || 1);
  out.x = tx * invLen;
  out.y = ty * invLen;
  out.z = tz * invLen;
  out.tir = false;
  return true;
}

/**
 * Zero-allocation 3-channel RGB chromatic Snell dispersion helper.
 * Uses canonical `iorR = 1.48`, `iorG = 1.52`, `iorB = 1.57` scaled around `1.52` by `dispersion`.
 */
export function evalChromaticDispersion(
  ix: number,
  iy: number,
  iz: number,
  nx: number,
  ny: number,
  nz: number,
  dispersion: number,
  exiting: boolean,
  scratch: RefractVecScratch,
  out: ChromaticRefractScratch,
): void {
  const disp = dispersion > 0 ? dispersion : 0;
  const iorR = DISPERSION_IOR_G + (DISPERSION_IOR_R - DISPERSION_IOR_G) * disp;
  const iorG = DISPERSION_IOR_G;
  const iorB = DISPERSION_IOR_G + (DISPERSION_IOR_B - DISPERSION_IOR_G) * disp;

  const etaR = exiting ? iorR : 1 / iorR;
  const etaG = exiting ? iorG : 1 / iorG;
  const etaB = exiting ? iorB : 1 / iorB;

  let tirCount = 0;
  if (!refractScalar(ix, iy, iz, nx, ny, nz, etaR, scratch)) tirCount += 1;
  out.rx = scratch.x;
  out.ry = scratch.y;
  out.rz = scratch.z;

  if (!refractScalar(ix, iy, iz, nx, ny, nz, etaG, scratch)) tirCount += 1;
  out.gx = scratch.x;
  out.gy = scratch.y;
  out.gz = scratch.z;

  if (!refractScalar(ix, iy, iz, nx, ny, nz, etaB, scratch)) tirCount += 1;
  out.bx = scratch.x;
  out.by = scratch.y;
  out.bz = scratch.z;

  out.tirCount = tirCount;
}

/** Beer-Lambert exponential volumetric absorption / transmission. */
export function beerLambertAtten(dist: number, sigma: number): number {
  if (dist <= 0 || sigma <= 0) return 1;
  return exp(-dist * sigma);
}

/** Narkowicz ACES filmic tone curve mapped into [0, 1]. */
export function acesFilmic(v: number): number {
  const x = v > 0 ? v : 0;
  return clamp01((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

/**
 * Kaleidoscopic polar angle mirror fold in the XZ plane across `sectors` wedges.
 * Writes folded `(x, z)` into `out.x` and `out.z`.
 */
export function foldPolarAngle(x: number, z: number, sectors: number, out: FoldVec3Scratch): void {
  const safeSectors = sectors > 1 ? sectors : 1;
  const seg = TAU / safeSectors;
  const halfSeg = seg * 0.5;
  const a = atan2(z, x);
  const wrapped = (((a + halfSeg) % seg) + seg) % seg - halfSeg;
  const folded = Math.abs(wrapped);
  const r = Math.sqrt(x * x + z * z);
  out.x = r * cos(folded);
  out.z = r * sin(folded);
}

/**
 * Hyperbolic / Mandelbox sphere inversion fold.
 * Updates `out.x, out.y, out.z` and scales `out.scale` by the inversion factor.
 */
export function foldSphereInversion(
  px: number,
  py: number,
  pz: number,
  minRadiusSq: number,
  fixedRadiusSq: number,
  out: FoldVec3Scratch,
): void {
  const r2 = px * px + py * py + pz * pz;
  let k = 1;
  if (r2 < minRadiusSq) {
    k = fixedRadiusSq / (minRadiusSq > 1e-12 ? minRadiusSq : 1e-12);
  } else if (r2 < fixedRadiusSq) {
    k = fixedRadiusSq / (r2 > 1e-12 ? r2 : 1e-12);
  }
  out.x = px * k;
  out.y = py * k;
  out.z = pz * k;
  out.scale *= k;
}

/** Scalar Mandelbox box fold clamping/reflecting across `[-limit, +limit]`. */
export function foldBoxScalar(v: number, limit: number): number {
  if (v > limit) return 2 * limit - v;
  if (v < -limit) return -2 * limit - v;
  return v;
}

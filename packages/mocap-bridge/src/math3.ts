/**
 * Small deterministic helpers shared by the mocap stages. Everything here is built on
 * `detMath` from contracts (no engine-defined `Math.sin` and friends).
 */
import { PI, acos, atan2, clamp, log, cos, qConj, qFromAxisAngle, qMul, qNormalize, qRotate, vCross, vDot, vLen, vNormalize, type Quat, type Vec3, type Xoshiro128 } from '@sakugra/contracts';

/** Unit quaternion of the rotation whose matrix columns are the orthonormal vectors x, y, z. */
export function quatFromBasis(x: Vec3, y: Vec3, z: Vec3): Quat {
  const m00 = x[0], m10 = x[1], m20 = x[2];
  const m01 = y[0], m11 = y[1], m21 = y[2];
  const m02 = z[0], m12 = z[1], m22 = z[2];
  const tr = m00 + m11 + m22;
  let q: Quat;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s];
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    q = [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    q = [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s];
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    q = [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
  }
  return qNormalize(q);
}

/** Unit component of `v` perpendicular to unit `n` (falls back when v is parallel to n). */
export function orthoTo(v: Vec3, n: Vec3, fallback: Vec3): Vec3 {
  const d = vDot(v, n);
  const p: Vec3 = [v[0] - n[0] * d, v[1] - n[1] * d, v[2] - n[2] * d];
  if (vLen(p) > 1e-9) return vNormalize(p);
  const e = vDot(fallback, n);
  const f: Vec3 = [fallback[0] - n[0] * e, fallback[1] - n[1] * e, fallback[2] - n[2] * e];
  if (vLen(f) > 1e-9) return vNormalize(f);
  const ax = Math.abs(n[0]), ay = Math.abs(n[1]), az = Math.abs(n[2]);
  return vNormalize(vCross(n, ax <= ay && ax <= az ? [1, 0, 0] : ay <= az ? [0, 1, 0] : [0, 0, 1]));
}

/**
 * The rotation R with R * aLocal = aWorld and R * bLocal = bWorld, for two orthonormal pairs
 * (the b vectors are re-orthogonalised against the a vectors, so `a` is the primary axis).
 */
export function frameRot(aLocal: Vec3, bLocal: Vec3, aWorld: Vec3, bWorld: Vec3): Quat {
  const al = vNormalize(aLocal);
  const bl = orthoTo(bLocal, al, [0, 0, 1]);
  const aw = vNormalize(aWorld);
  const bw = orthoTo(bWorld, aw, [0, 0, 1]);
  const lq = quatFromBasis(al, bl, vCross(al, bl));
  const wq = quatFromBasis(aw, bw, vCross(aw, bw));
  return qNormalize(qMul(wq, qConj(lq)));
}

export function rotAbout(axis: Vec3, angle: number, v: Vec3): Vec3 {
  return qRotate(qFromAxisAngle(axis, angle), v);
}

/** Angle in radians between two rotations (0..pi). */
export function qAngle(a: Quat, b: Quat): number {
  const d = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * acos(clamp(d, 0, 1));
}

/** Angle in radians between two directions (0..pi). */
export function vAngle(a: Vec3, b: Vec3): number {
  const c = vCross(a, b);
  return atan2(vLen(c), vDot(a, b));
}

export function smoothstep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

/** Linear-interpolated percentile (p in 0..1) of a list; NaN for an empty list. */
export function percentile(values: ArrayLike<number>, p: number): number {
  const v = Array.from(values).filter((x) => x === x).sort((a, b) => a - b);
  if (v.length === 0) return NaN;
  const f = clamp(p, 0, 1) * (v.length - 1);
  const i = Math.floor(f);
  const j = Math.min(v.length - 1, i + 1);
  return v[i] + (v[j] - v[i]) * (f - i);
}

export function median(values: ArrayLike<number>): number {
  return percentile(values, 0.5);
}

/** Standard normal sample (Box-Muller on the contracts PRNG, deterministic). */
export function gauss(rng: Xoshiro128): number {
  const u1 = 1 - rng.nextFloat();
  const u2 = rng.nextFloat();
  return Math.sqrt(-2 * log(u1)) * cos(2 * PI * u2);
}

/** Positive modulo for integer indices. */
export function imod(i: number, n: number): number {
  return ((i % n) + n) % n;
}

/** Euclidean length from exactly rounded operations only (`Math.hypot` is engine-defined). */
export function hyp(x: number, y: number, z = 0): number {
  return Math.sqrt(x * x + y * y + z * z);
}

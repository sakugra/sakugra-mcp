/**
 * detMath — bit-exact cross-platform math for Sakugra.
 *
 * Law: every function here is built only from IEEE-754 double `+ - * /`, `Math.sqrt`
 * (correctly rounded by the standard), exact integer helpers (`Math.floor`, `Math.abs`,
 * `Math.round`, `Math.trunc`, `Math.min`, `Math.max`) and bit access through `DataView`.
 * `Math.sin`, `Math.cos`, `Math.atan2`, `Math.exp`, `Math.log`, `Math.acos`, `Math.pow`,
 * `Math.hypot` are engine-defined and MUST NOT be used anywhere in the export pipeline.
 *
 * Kernels follow the classic fdlibm minimax polynomials (accuracy about 1 ulp on the
 * reduced range). Results are identical on every conforming JS engine because JS
 * never contracts `a*b+c` into an FMA.
 */

export type Vec3 = [number, number, number];
/** Unit quaternion `[x, y, z, w]`, Hamilton product, parent-relative. */
export type Quat = [number, number, number, number];

export const PI = 3.141592653589793;
export const TAU = 6.283185307179586;
export const HALF_PI = 1.5707963267948966;
export const SQRT2 = 1.4142135623730951;
export const SQRT1_2 = 0.7071067811865476;
export const DEG2RAD = 0.017453292519943295;
export const RAD2DEG = 57.29577951308232;

const PI_LO = 1.2246467991473532e-16;
const PIO2_1 = 1.5707963267341256; // first 33 bits of pi/2
const PIO2_1T = 6.077100506506192e-11; // pi/2 - PIO2_1
const INV_PIO2 = 0.6366197723675814;

const S1 = -1.66666666666666324348e-1;
const S2 = 8.33333333332248946124e-3;
const S3 = -1.98412698298579493134e-4;
const S4 = 2.75573137070700676789e-6;
const S5 = -2.50507602534068634195e-8;
const S6 = 1.58969099521155010221e-10;

const C1 = 4.16666666666666019037e-2;
const C2 = -1.38888888888741095749e-3;
const C3 = 2.48015872894767294178e-5;
const C4 = -2.75573143513906633035e-7;
const C5 = 2.08757232129817482790e-9;
const C6 = -1.13596475577881948265e-11;

function kSin(x: number): number {
  const z = x * x;
  const v = z * x;
  const r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
  return x + v * (S1 + z * r);
}

function kCos(x: number): number {
  const z = x * x;
  const r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
  return 1 - (0.5 * z - z * r);
}

/** Deterministic sine. Accurate to ~1 ulp for |x| < 1e6; still deterministic beyond. */
export function sin(x: number): number {
  if (x !== x || x === Infinity || x === -Infinity) return NaN;
  if (x > -0.7853981633974483 && x < 0.7853981633974483) return kSin(x);
  const n = Math.floor(x * INV_PIO2 + 0.5);
  const r = x - n * PIO2_1 - n * PIO2_1T;
  const q = ((n % 4) + 4) % 4;
  return q === 0 ? kSin(r) : q === 1 ? kCos(r) : q === 2 ? -kSin(r) : -kCos(r);
}

/** Deterministic cosine. */
export function cos(x: number): number {
  if (x !== x || x === Infinity || x === -Infinity) return NaN;
  if (x > -0.7853981633974483 && x < 0.7853981633974483) return kCos(x);
  const n = Math.floor(x * INV_PIO2 + 0.5);
  const r = x - n * PIO2_1 - n * PIO2_1T;
  const q = ((n % 4) + 4) % 4;
  return q === 0 ? kCos(r) : q === 1 ? -kSin(r) : q === 2 ? -kCos(r) : kSin(r);
}

export function tan(x: number): number {
  return sin(x) / cos(x);
}

const ATANHI = [4.63647609000806093515e-1, 7.85398163397448278999e-1, 9.82793723247329054082e-1, 1.570796326794896558];
const ATANLO = [2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17, 6.12323399573676603587e-17];
const AT = [
  3.33333333333329318027e-1, -1.99999999998764832476e-1, 1.42857142725034663711e-1, -1.11111104054623557880e-1,
  9.09088713343650656196e-2, -7.69187620504482999495e-2, 6.66107313738753120669e-2, -5.83357013379057348645e-2,
  4.97687799461593236017e-2, -3.65315727442169155270e-2, 1.62858201153657823623e-2,
];

/** Deterministic arctangent. */
export function atan(x: number): number {
  if (x !== x) return NaN;
  const neg = x < 0;
  let a = neg ? -x : x;
  let id: number;
  if (a < 0.4375) {
    id = -1;
  } else if (a < 1.1875) {
    if (a < 0.6875) {
      id = 0;
      a = (2 * a - 1) / (2 + a);
    } else {
      id = 1;
      a = (a - 1) / (a + 1);
    }
  } else if (a < 2.4375) {
    id = 2;
    a = (a - 1.5) / (1 + 1.5 * a);
  } else {
    id = 3;
    a = -1 / a;
  }
  const z = a * a;
  const w = z * z;
  const s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
  const s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
  if (id < 0) {
    const r0 = a - a * (s1 + s2);
    return neg ? -r0 : r0;
  }
  const r = ATANHI[id] - (a * (s1 + s2) - ATANLO[id] - a);
  return neg ? -r : r;
}

/** Deterministic two-argument arctangent, result in (-pi, pi]. */
export function atan2(y: number, x: number): number {
  if (x !== x || y !== y) return NaN;
  if (y === 0) return x >= 0 ? 0 : PI;
  if (x === 0) return y > 0 ? HALF_PI : -HALF_PI;
  if (x === Infinity) return y === Infinity ? 0.7853981633974483 : y === -Infinity ? -0.7853981633974483 : 0;
  if (x === -Infinity) return y === Infinity ? 2.356194490192345 : y === -Infinity ? -2.356194490192345 : y > 0 ? PI : -PI;
  const q = y / x;
  const a = atan(q < 0 ? -q : q);
  if (x > 0) return y > 0 ? a : -a;
  const r = PI - (a - PI_LO);
  return y > 0 ? r : -r;
}

/** Deterministic arccosine on [-1, 1] (inputs are clamped). */
export function acos(x: number): number {
  if (x !== x) return NaN;
  if (x >= 1) return 0;
  if (x <= -1) return PI;
  return 2 * atan2(Math.sqrt(1 - x), Math.sqrt(1 + x));
}

/** Deterministic arcsine on [-1, 1] (inputs are clamped). */
export function asin(x: number): number {
  if (x !== x) return NaN;
  if (x >= 1) return HALF_PI;
  if (x <= -1) return -HALF_PI;
  return atan2(x, Math.sqrt((1 - x) * (1 + x)));
}

// Exact powers of two, built by exact doubling/halving.
const POW2 = new Float64Array(2046); // index k + 1022 for k in [-1022, 1023]
{
  let p = 1;
  for (let k = 0; k <= 1023; k++) {
    POW2[k + 1022] = p;
    p *= 2;
  }
  p = 1;
  for (let k = 0; k >= -1022; k--) {
    POW2[k + 1022] = p;
    p *= 0.5;
  }
}

/** x * 2^k, exact when the result is a normal number. */
export function scalb(x: number, k: number): number {
  if (k > 1023) return x * POW2[1023 + 1022] * POW2[Math.min(k - 1023, 1023) + 1022];
  if (k < -1022) return x * POW2[0] * POW2[Math.max(k + 1022, -1022) + 1022];
  return x * POW2[k + 1022];
}

const LN2HI = 6.93147180369123816490e-1;
const LN2LO = 1.90821492927058770002e-10;
const INVLN2 = 1.44269504088896338700;
const P1 = 1.66666666666666019037e-1;
const P2 = -2.77777777770155933842e-3;
const P3 = 6.61375632143793436117e-5;
const P4 = -1.65339022054652515390e-6;
const P5 = 4.13813679705723846039e-8;

/** Deterministic natural exponential. */
export function exp(x: number): number {
  if (x !== x) return NaN;
  if (x > 709.782712893384) return Infinity;
  if (x < -745.1332191019411) return 0;
  const k = Math.floor(x * INVLN2 + 0.5);
  const hi = x - k * LN2HI;
  const lo = k * LN2LO;
  const r = hi - lo;
  const t = r * r;
  const c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
  const y = 1 - (lo - (r * c) / (2 - c) - hi);
  return k === 0 ? y : scalb(y, k);
}

const LG1 = 6.666666666666735130e-1;
const LG2 = 3.999999999940941908e-1;
const LG3 = 2.857142874366239149e-1;
const LG4 = 2.222219843214978396e-1;
const LG5 = 1.818357216161805012e-1;
const LG6 = 1.531383769920937332e-1;
const LG7 = 1.479819860511658591e-1;

const bits = new DataView(new ArrayBuffer(8));

/** Deterministic natural logarithm. */
export function log(x: number): number {
  if (x !== x || x < 0) return NaN;
  if (x === 0) return -Infinity;
  if (x === Infinity) return Infinity;
  let k = 0;
  if (x < 2.2250738585072014e-308) {
    x *= 18014398509481984; // 2^54
    k = -54;
  }
  bits.setFloat64(0, x);
  const hx = bits.getUint32(0);
  k += (hx >>> 20) - 1023;
  bits.setUint32(0, (hx & 0x000fffff) | 0x3ff00000);
  let m = bits.getFloat64(0);
  if (m > SQRT2) {
    m *= 0.5;
    k += 1;
  }
  const f = m - 1;
  const s = f / (2 + f);
  const z = s * s;
  const w = z * z;
  const t1 = w * (LG2 + w * (LG4 + w * LG6));
  const t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
  const R = t2 + t1;
  const hfsq = 0.5 * f * f;
  return k * LN2HI - (hfsq - (s * (hfsq + R) + k * LN2LO) - f);
}

/** Deterministic power for x >= 0. */
export function pow(x: number, y: number): number {
  if (y === 0) return 1;
  if (x === 0) return y > 0 ? 0 : Infinity;
  if (x < 0) return NaN;
  if (y === 1) return x;
  if (y === 2) return x * x;
  if (y === 0.5) return Math.sqrt(x);
  return exp(y * log(x));
}

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/**
 * Bidirectional GLSL-compliant Hermite smoothstep (`0` at `edge0` -> `1` at `edge1`).
 * Supports both ascending (`edge0 < edge1`) and descending (`edge0 > edge1`) thresholds
 * without silently returning `0`.
 */
export function smoothstep(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (span === 0) return x < edge0 ? 0 : 1;
  const denom = span > 0 ? Math.max(1e-12, span) : Math.min(-1e-12, span);
  const t = clamp01((x - edge0) / denom);
  return t * t * (3 - 2 * t);
}

/** Explicit monotonic falloff: `1` at `x <= inner`, smoothly decaying to `0` at `x >= outer` (`inner < outer`). */
export function smoothFalloff(inner: number, outer: number, x: number): number {
  if (outer <= inner) return x <= inner ? 1 : 0;
  const t = clamp01((x - inner) / Math.max(1e-12, outer - inner));
  return 1 - t * t * (3 - 2 * t);
}

/** Polynomial smooth-minimum (`smin`) with blend radius `k > 0`. */
export function smin(a: number, b: number, k: number): number {
  const kk = Math.max(1e-9, k);
  const h = clamp01(0.5 + (0.5 * (b - a)) / kk);
  return b * (1 - h) + a * h - kk * h * (1 - h);
}

/** Positive modulo: result in [0, m). */
export function mod(x: number, m: number): number {
  const r = x - Math.floor(x / m) * m;
  return r >= m ? r - m : r < 0 ? 0 : r;
}

/** Round half away from zero is avoided: this is floor(x + 0.5), the law used for texel snapping. */
export function roundHalfUp(x: number): number {
  return Math.floor(x + 0.5);
}

// ---------------------------------------------------------------- vectors

export function v3(x = 0, y = 0, z = 0): Vec3 {
  return [x, y, z];
}
export function vAdd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
export function vSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
export function vScale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
export function vAddScaled(a: Vec3, b: Vec3, s: number): Vec3 {
  return [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
}
export function vDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
export function vCross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
export function vLen(a: Vec3): number {
  return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}
export function vDist(a: Vec3, b: Vec3): number {
  return vLen(vSub(a, b));
}
export function vNormalize(a: Vec3, fallback: Vec3 = [0, 1, 0]): Vec3 {
  const l = vLen(a);
  if (l < 1e-300) return [fallback[0], fallback[1], fallback[2]];
  return [a[0] / l, a[1] / l, a[2] / l];
}
export function vLerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
/** Any unit vector perpendicular to unit `a`, chosen deterministically. */
export function vPerp(a: Vec3): Vec3 {
  const ax = Math.abs(a[0]);
  const ay = Math.abs(a[1]);
  const az = Math.abs(a[2]);
  const o: Vec3 = ax <= ay && ax <= az ? [1, 0, 0] : ay <= az ? [0, 1, 0] : [0, 0, 1];
  return vNormalize(vCross(a, o));
}

// ------------------------------------------------------------ quaternions

export function qIdentity(): Quat {
  return [0, 0, 0, 1];
}

/** Hamilton product a ⊗ b (apply b first, then a, when rotating vectors). */
export function qMul(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
export function qConj(q: Quat): Quat {
  return [-q[0], -q[1], -q[2], q[3]];
}
export function qNeg(q: Quat): Quat {
  return [-q[0], -q[1], -q[2], -q[3]];
}
export function qDot(a: Quat, b: Quat): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
export function qNormalize(q: Quat): Quat {
  const l = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (l < 1e-300) return [0, 0, 0, 1];
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}
/** Rotation of `angle` radians about unit `axis`. */
export function qFromAxisAngle(axis: Vec3, angle: number): Quat {
  const h = 0.5 * angle;
  const s = sin(h);
  return [axis[0] * s, axis[1] * s, axis[2] * s, cos(h)];
}
/** Rotate vector v by unit quaternion q. */
export function qRotate(q: Quat, v: Vec3): Vec3 {
  const x = q[0];
  const y = q[1];
  const z = q[2];
  const w = q[3];
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
/** Same rotation, sign chosen so that dot(q, ref) >= 0. */
export function qHemisphere(ref: Quat, q: Quat): Quat {
  return qDot(ref, q) < 0 ? qNeg(q) : [q[0], q[1], q[2], q[3]];
}
/** Enforce `dot(q_i, q_{i-1}) >= 0` along a sequence (returns a new array). */
export function qMakeContinuous(qs: Quat[]): Quat[] {
  const out: Quat[] = [];
  for (let i = 0; i < qs.length; i++) out.push(i === 0 ? [qs[0][0], qs[0][1], qs[0][2], qs[0][3]] : qHemisphere(out[i - 1], qs[i]));
  return out;
}
/** SO(3) log: rotation vector (axis * angle), angle in [0, pi]. */
export function qLog(q: Quat): Vec3 {
  let x = q[0];
  let y = q[1];
  let z = q[2];
  let w = q[3];
  if (w < 0) {
    x = -x;
    y = -y;
    z = -z;
    w = -w;
  }
  const s = Math.sqrt(x * x + y * y + z * z);
  if (s < 1e-12) return [2 * x, 2 * y, 2 * z];
  const k = (2 * atan2(s, w)) / s;
  return [x * k, y * k, z * k];
}
/** SO(3) exp: unit quaternion for rotation vector v. */
export function qExp(v: Vec3): Quat {
  const th = vLen(v);
  if (th < 1e-12) return qNormalize([0.5 * v[0], 0.5 * v[1], 0.5 * v[2], 1]);
  const s = sin(0.5 * th) / th;
  return [v[0] * s, v[1] * s, v[2] * s, cos(0.5 * th)];
}
export function qSlerp(a: Quat, b0: Quat, t: number): Quat {
  let d = qDot(a, b0);
  let b = b0;
  if (d < 0) {
    b = qNeg(b0);
    d = -d;
  }
  if (d > 0.9995) {
    return qNormalize([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t]);
  }
  const th = acos(d);
  const sn = Math.sqrt(1 - d * d);
  const wa = sin((1 - t) * th) / sn;
  const wb = sin(t * th) / sn;
  return [a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb, a[3] * wa + b[3] * wb];
}
/** Shortest-arc rotation taking unit `u` to unit `v`. */
export function qFromTo(u: Vec3, v: Vec3): Quat {
  const d = vDot(u, v);
  if (d < -0.999999999) {
    const p = vPerp(u);
    return [p[0], p[1], p[2], 0];
  }
  const c = vCross(u, v);
  return qNormalize([c[0], c[1], c[2], 1 + d]);
}
/** Euler angles in radians, applied as Ry(yaw) * Rx(pitch) * Rz(roll). */
export function qFromYawPitchRoll(yaw: number, pitch: number, roll: number): Quat {
  return qMul(qMul(qFromAxisAngle([0, 1, 0], yaw), qFromAxisAngle([1, 0, 0], pitch)), qFromAxisAngle([0, 0, 1], roll));
}

export interface SwingTwist {
  swing: Quat;
  twist: Quat;
  /** Signed twist angle about the axis, radians in (-pi, pi]. */
  twistAngle: number;
}

/** Decompose q = swing ⊗ twist, where twist rotates about unit `axis`. */
export function swingTwist(q: Quat, axis: Vec3): SwingTwist {
  const p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
  const n = Math.sqrt(p * p + q[3] * q[3]);
  if (n < 1e-12) {
    return { swing: [q[0], q[1], q[2], q[3]], twist: [0, 0, 0, 1], twistAngle: 0 };
  }
  let tw: Quat = [(axis[0] * p) / n, (axis[1] * p) / n, (axis[2] * p) / n, q[3] / n];
  if (tw[3] < 0) tw = qNeg(tw);
  const swing = qMul(q, qConj(tw));
  const proj = tw[0] * axis[0] + tw[1] * axis[1] + tw[2] * axis[2];
  return { swing, twist: tw, twistAngle: 2 * atan2(proj, tw[3]) };
}

/** Column-major 3x3 rotation matrix [xx,xy,xz, yx,yy,yz, zx,zy,zz] (basis vectors as columns). */
export function qToBasis(q: Quat): [Vec3, Vec3, Vec3] {
  return [qRotate(q, [1, 0, 0]), qRotate(q, [0, 1, 0]), qRotate(q, [0, 0, 1])];
}

// ---------------------------------------------------- cyclic C1 spline law

function hermite(p0: number, m0: number, p1: number, m1: number, h: number, u: number): number {
  const u2 = u * u;
  const u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * h * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * h * m1;
}

interface Seg {
  i0: number; // key index at segment start
  i1: number; // key index at segment end
  im: number; // key before i0 (-1 when open and none)
  ip: number; // key after i1 (-1 when open and none)
  h: number; // segment duration
  hm: number; // duration of previous segment
  hp: number; // duration of next segment
  u: number; // 0..1 inside the segment
}

function locate(times: ArrayLike<number>, periodic: boolean, period: number, t: number): Seg {
  const n = times.length;
  if (n === 0) throw new Error('spline: no keys');
  if (n === 1) return { i0: 0, i1: 0, im: 0, ip: 0, h: 1, hm: 1, hp: 1, u: 0 };
  if (periodic) {
    const t0 = times[0];
    const tw = t0 + mod(t - t0, period);
    let i = n - 1;
    for (let k = 0; k < n - 1; k++) {
      if (tw < times[k + 1]) {
        i = k;
        break;
      }
    }
    const next = (i + 1) % n;
    const prev = (i + n - 1) % n;
    const nn = (i + 2) % n;
    const dur = (a: number, b: number): number => (b > a ? times[b] - times[a] : times[b] + period - times[a]);
    const h = dur(i, next);
    return { i0: i, i1: next, im: prev, ip: nn, h, hm: n === 2 ? dur(next, i) : dur(prev, i), hp: n === 2 ? dur(next, i) : dur(next, nn), u: (tw - times[i]) / h };
  }
  if (t <= times[0]) return { i0: 0, i1: 1, im: -1, ip: n > 2 ? 2 : -1, h: times[1] - times[0], hm: 0, hp: n > 2 ? times[2] - times[1] : 0, u: 0 };
  if (t >= times[n - 1]) {
    const i = n - 2;
    return { i0: i, i1: n - 1, im: i > 0 ? i - 1 : -1, ip: -1, h: times[n - 1] - times[i], hm: i > 0 ? times[i] - times[i - 1] : 0, hp: 0, u: 1 };
  }
  let i = 0;
  while (i < n - 2 && t >= times[i + 1]) i++;
  return {
    i0: i,
    i1: i + 1,
    im: i > 0 ? i - 1 : -1,
    ip: i + 2 < n ? i + 2 : -1,
    h: times[i + 1] - times[i],
    hm: i > 0 ? times[i] - times[i - 1] : 0,
    hp: i + 2 < n ? times[i + 2] - times[i + 1] : 0,
    u: (t - times[i]) / (times[i + 1] - times[i]),
  };
}

/**
 * Shared Cyclic C1 Interpolation Law, vector part: Catmull-Rom (finite-difference
 * tangents, non-uniform key times) evaluated as a cubic Hermite per segment.
 * `periodic` wraps with `period`; otherwise the ends use one-sided tangents and clamp.
 * Key times must be strictly increasing and, when periodic, span less than `period`.
 */
export function splineVec(times: ArrayLike<number>, values: ArrayLike<ArrayLike<number>>, periodic: boolean, period: number, t: number): number[] {
  const s = locate(times, periodic, period, t);
  const dim = values[0].length;
  const out = new Array<number>(dim);
  if (times.length === 1) {
    for (let d = 0; d < dim; d++) out[d] = values[0][d];
    return out;
  }
  for (let d = 0; d < dim; d++) {
    const p0 = values[s.i0][d];
    const p1 = values[s.i1][d];
    const m0 = s.im < 0 ? (p1 - p0) / s.h : (p1 - values[s.im][d]) / (s.hm + s.h);
    const m1 = s.ip < 0 ? (p1 - p0) / s.h : (values[s.ip][d] - p0) / (s.h + s.hp);
    out[d] = hermite(p0, m0, p1, m1, s.h, s.u);
  }
  return out;
}

/** Inverse right Jacobian of SO(3) applied to w: v' such that body angular velocity J_r(v) v' = w. */
function jrInv(v: Vec3, w: Vec3): Vec3 {
  const th2 = vDot(v, v);
  let c: number;
  if (th2 < 1e-6) {
    c = 1 / 12 + th2 / 720;
  } else {
    const th = Math.sqrt(th2);
    c = 1 / th2 - (1 + cos(th)) / (2 * th * sin(th));
  }
  const vw = vCross(v, w);
  const vvw = vCross(v, vw);
  return [w[0] + 0.5 * vw[0] + c * vvw[0], w[1] + 0.5 * vw[1] + c * vvw[1], w[2] + 0.5 * vw[2] + c * vvw[2]];
}

/**
 * Shared Cyclic C1 Interpolation Law, rotation part: a cubic Hermite in the tangent
 * space at the segment's first key, `q(t) = q_i ⊗ exp(v(u))`, with knot body angular
 * velocities `w_i = (log(q_{i-1}^-1 q_i) + log(q_i^-1 q_{i+1})) / (h_{i-1} + h_i)` and
 * the end tangent mapped through the inverse right Jacobian so angular velocity is
 * exactly continuous at every key (true C1 on SO(3), including across the loop seam).
 */
export function splineRot(times: ArrayLike<number>, quats: ArrayLike<Quat>, periodic: boolean, period: number, t: number): Quat {
  if (times.length === 1) return [quats[0][0], quats[0][1], quats[0][2], quats[0][3]];
  const s = locate(times, periodic, period, t);
  const q0 = quats[s.i0];
  const q1 = quats[s.i1];
  const V = qLog(qMul(qConj(q0), q1));
  let w0: Vec3;
  let w1: Vec3;
  if (s.im < 0) {
    w0 = vScale(V, 1 / s.h);
  } else {
    const a = qLog(qMul(qConj(quats[s.im]), q0));
    w0 = vScale(vAdd(a, V), 1 / (s.hm + s.h));
  }
  if (s.ip < 0) {
    w1 = vScale(V, 1 / s.h);
  } else {
    const b = qLog(qMul(qConj(q1), quats[s.ip]));
    w1 = vScale(vAdd(V, b), 1 / (s.h + s.hp));
  }
  const m1 = jrInv(V, w1);
  const v: Vec3 = [
    hermite(0, w0[0], V[0], m1[0], s.h, s.u),
    hermite(0, w0[1], V[1], m1[1], s.h, s.u),
    hermite(0, w0[2], V[2], m1[2], s.h, s.u),
  ];
  return qNormalize(qMul(q0, qExp(v)));
}

/** Small deterministic helpers on top of contracts detMath (nothing here uses engine trig). */
import { DEG2RAD, qFromAxisAngle, qMul, qNormalize, vCross, vDot, vNormalize, vSub, type Quat, type Vec3 } from '@sakugra/contracts';

export const QI: Quat = [0, 0, 0, 1];
export const X_AXIS: Vec3 = [1, 0, 0];
export const Y_AXIS: Vec3 = [0, 1, 0];
export const Z_AXIS: Vec3 = [0, 0, 1];

export const rx = (deg: number): Quat => qFromAxisAngle(X_AXIS, deg * DEG2RAD);
export const ry = (deg: number): Quat => qFromAxisAngle(Y_AXIS, deg * DEG2RAD);
export const rz = (deg: number): Quat => qFromAxisAngle(Z_AXIS, deg * DEG2RAD);

/** Product of several rotations, left to right (the rightmost is applied first to a vector). */
export function qChain(...qs: Quat[]): Quat {
  let out: Quat = [0, 0, 0, 1];
  for (const q of qs) out = qMul(out, q);
  return qNormalize(out);
}

/** Unit quaternion for a right-handed orthonormal basis given as its three world-space axes. */
export function qFromBasis(x: Vec3, y: Vec3, z: Vec3): Quat {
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

/** Frame whose +Y is `y` and whose +Z is `zHint` made perpendicular to it (X = Y x Z). */
export function qAim(y: Vec3, zHint: Vec3): Quat {
  const yy = vNormalize(y);
  let z = vSub(zHint, [yy[0] * vDot(zHint, yy), yy[1] * vDot(zHint, yy), yy[2] * vDot(zHint, yy)]);
  if (vDot(z, z) < 1e-12) {
    // zHint is parallel to y: pick any stable perpendicular.
    const alt: Vec3 = Math.abs(yy[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    z = vCross(vCross(yy, alt), yy);
  }
  const zz = vNormalize(z);
  const xx = vCross(yy, zz);
  return qFromBasis(xx, yy, zz);
}

export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const smooth = (t: number): number => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));

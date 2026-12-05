/**
 * Analytical capsule collision that cannot tunnel.
 *
 * Everything here works in the capsule's own bone frame: the caller hands over the particle
 * position at the start of the substep expressed in the bone frame at the start (q0) and the
 * candidate position at the end expressed in the bone frame at the end (q1). In that frame the
 * capsule stands still, so a moving body part and a moving particle are the same problem: one
 * straight path q0 -> q1 against one fixed capsule, solved in closed form (two spheres and a
 * cylinder, each a quadratic). A particle that would end inside the capsule is put back on
 * its surface; a particle whose path crosses the capsule and comes out the far side (the
 * tunnel) is stopped at the entry point and allowed to slide along the surface from there.
 */

const TINY = 1e-12;
/** A start point this close under the surface still counts as outside (metres). */
export const SURFACE_EPS = 1e-9;

export const CONTACT_NONE = 0;
export const CONTACT_RADIAL = 1;
export const CONTACT_SWEPT = 2;

/** Parameter in [0, 1] of the point on segment a + s e closest to p. */
export function segmentParam(px: number, py: number, pz: number, ax: number, ay: number, az: number, ex: number, ey: number, ez: number): number {
  const e2 = ex * ex + ey * ey + ez * ez;
  if (e2 < TINY * TINY) return 0;
  const s = ((px - ax) * ex + (py - ay) * ey + (pz - az) * ez) / e2;
  return s < 0 ? 0 : s > 1 ? 1 : s;
}

/** Distance from p to the segment a + s e, s in [0, 1]. */
export function segmentDistance(px: number, py: number, pz: number, ax: number, ay: number, az: number, ex: number, ey: number, ez: number): number {
  const s = segmentParam(px, py, pz, ax, ay, az, ex, ey, ez);
  const dx = px - ax - ex * s, dy = py - ay - ey * s, dz = pz - az - ez * s;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** First root of |m + t d|^2 = R^2 with t <= 1, or -1. `m` is start minus sphere centre. */
function sphereEntry(mx: number, my: number, mz: number, dx: number, dy: number, dz: number, dd: number, R: number): number {
  const b = mx * dx + my * dy + mz * dz;
  const c = mx * mx + my * my + mz * mz - R * R;
  const disc = b * b - dd * c;
  if (disc < 0) return -1;
  const t = (-b - Math.sqrt(disc)) / dd;
  if (t > 1) return -1;
  if (t >= 0) return t;
  // Started on the surface within rounding and moving inward.
  return c <= 2 * R * SURFACE_EPS && b < 0 ? 0 : -1;
}

/**
 * Entry time in [0, 1] of the path q0 + t d into the capsule (segment a + s e, radius R), or
 * -1 when the path never enters. The capsule is the union of the cylinder side and the two
 * end spheres, so the entry time is the smallest of the three entry times.
 */
export function rayCapsuleEntry(q0x: number, q0y: number, q0z: number, dx: number, dy: number, dz: number, ax: number, ay: number, az: number, ex: number, ey: number, ez: number, R: number): number {
  const dd = dx * dx + dy * dy + dz * dz;
  if (dd < TINY * TINY) return -1;
  const mx = q0x - ax, my = q0y - ay, mz = q0z - az;
  let best = sphereEntry(mx, my, mz, dx, dy, dz, dd, R);
  const e2 = ex * ex + ey * ey + ez * ez;
  if (e2 < TINY * TINY) return best;
  const tb = sphereEntry(mx - ex, my - ey, mz - ez, dx, dy, dz, dd, R);
  if (tb >= 0 && (best < 0 || tb < best)) best = tb;
  const L = Math.sqrt(e2);
  const ux = ex / L, uy = ey / L, uz = ez / L;
  const me = mx * ux + my * uy + mz * uz;
  const de = dx * ux + dy * uy + dz * uz;
  const A = dd - de * de;
  if (A > TINY * dd) {
    const B = mx * dx + my * dy + mz * dz - me * de;
    const C = mx * mx + my * my + mz * mz - me * me - R * R;
    const disc = B * B - A * C;
    if (disc >= 0) {
      let t = (-B - Math.sqrt(disc)) / A;
      if (t < 0 && C <= 2 * R * SURFACE_EPS && B < 0) t = 0;
      if (t >= 0 && t <= 1) {
        const s = me + t * de;
        if (s >= 0 && s <= L && (best < 0 || t < best)) best = t;
      }
    }
  }
  return best;
}

/**
 * Resolve one particle against one capsule in the capsule frame. Writes the resolved point to
 * out[0..2] and the outward unit normal there to out[3..5]; returns CONTACT_NONE (out is not
 * written), CONTACT_RADIAL (ended inside on the entry side: pushed straight out) or
 * CONTACT_SWEPT (the path crossed the axis side or left through the far side: stopped at the
 * entry point and slid along the surface). With `ccd` false only the radial test runs, which
 * is the classical discrete push-out and tunnels when a step is longer than the capsule.
 *
 * `graze` is for a path that is not the particle's own motion but a clamp's correction (a
 * tether pull, a rung turned back): there a path that clips the capsule and ends outside it on
 * the side it entered is left alone. Only an end point on the far side counts as a crossing.
 * A particle resting on the surface would otherwise be snapped back onto it by every
 * correction that slides it a hair's breadth along the capsule.
 */
export function resolveCapsule(q0x: number, q0y: number, q0z: number, q1x: number, q1y: number, q1z: number, ax: number, ay: number, az: number, ex: number, ey: number, ez: number, R: number, ccd: boolean, out: Float64Array, graze = false): number {
  const s1 = segmentParam(q1x, q1y, q1z, ax, ay, az, ex, ey, ez);
  const c1x = ax + ex * s1, c1y = ay + ey * s1, c1z = az + ez * s1;
  const r1x = q1x - c1x, r1y = q1y - c1y, r1z = q1z - c1z;
  const d1 = Math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z);
  const s0 = segmentParam(q0x, q0y, q0z, ax, ay, az, ex, ey, ez);
  const r0x = q0x - ax - ex * s0, r0y = q0y - ay - ey * s0, r0z = q0z - az - ez * s0;
  const d0 = Math.sqrt(r0x * r0x + r0y * r0y + r0z * r0z);
  const outside0 = d0 >= R - SURFACE_EPS;
  const dx = q1x - q0x, dy = q1y - q0y, dz = q1z - q0z;

  let entry = -1;
  if (ccd && outside0) entry = rayCapsuleEntry(q0x, q0y, q0z, dx, dy, dz, ax, ay, az, ex, ey, ez, R);
  if (d1 >= R && (entry < 0 || entry >= 1)) return CONTACT_NONE;

  if (entry >= 0) {
    // Entry point and its normal.
    const qex = q0x + dx * entry, qey = q0y + dy * entry, qez = q0z + dz * entry;
    const se = segmentParam(qex, qey, qez, ax, ay, az, ex, ey, ez);
    let nex = qex - ax - ex * se, ney = qey - ay - ey * se, nez = qez - az - ez * se;
    const ne = Math.sqrt(nex * nex + ney * ney + nez * nez);
    if (ne > TINY) {
      nex /= ne;
      ney /= ne;
      nez /= ne;
      const entrySide = d1 > TINY && (nex * r1x + ney * r1y + nez * r1z) / d1 > 0.2;
      if (entrySide && d1 >= R && graze) return CONTACT_NONE;
      if (entrySide && d1 < R) {
        // Still on the entry side: the straight push-out keeps the tangential slide.
        out[0] = c1x + (r1x / d1) * R;
        out[1] = c1y + (r1y / d1) * R;
        out[2] = c1z + (r1z / d1) * R;
        out[3] = r1x / d1;
        out[4] = r1y / d1;
        out[5] = r1z / d1;
        return CONTACT_RADIAL;
      }
      // Tunnel attempt: stop at the entry point, keep the tangential part of what was left of
      // the step (capped at half a radius), and put the result back on the surface.
      const rem = 1 - entry;
      let tx = dx * rem, ty = dy * rem, tz = dz * rem;
      const tn = tx * nex + ty * ney + tz * nez;
      tx -= tn * nex;
      ty -= tn * ney;
      tz -= tn * nez;
      const tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
      const cap = 0.5 * R;
      if (tl > cap) {
        tx *= cap / tl;
        ty *= cap / tl;
        tz *= cap / tl;
      }
      const qsx = qex + tx, qsy = qey + ty, qsz = qez + tz;
      const ss = segmentParam(qsx, qsy, qsz, ax, ay, az, ex, ey, ez);
      const csx = ax + ex * ss, csy = ay + ey * ss, csz = az + ez * ss;
      const rsx = qsx - csx, rsy = qsy - csy, rsz = qsz - csz;
      const ds = Math.sqrt(rsx * rsx + rsy * rsy + rsz * rsz);
      if (ds > TINY) {
        out[0] = csx + (rsx / ds) * R;
        out[1] = csy + (rsy / ds) * R;
        out[2] = csz + (rsz / ds) * R;
        out[3] = rsx / ds;
        out[4] = rsy / ds;
        out[5] = rsz / ds;
      } else {
        out[0] = qex;
        out[1] = qey;
        out[2] = qez;
        out[3] = nex;
        out[4] = ney;
        out[5] = nez;
      }
      return CONTACT_SWEPT;
    }
  }
  if (d1 >= R) return CONTACT_NONE;

  // Discrete push-out: straight out from the axis. With no usable direction at the end point,
  // fall back to the start point's direction, then to a fixed perpendicular of the axis.
  let nx = r1x, ny = r1y, nz = r1z, nl = d1;
  if (nl <= TINY) {
    nx = r0x;
    ny = r0y;
    nz = r0z;
    nl = d0;
  }
  if (nl <= TINY) {
    const axx = ex < 0 ? -ex : ex, ayy = ey < 0 ? -ey : ey, azz = ez < 0 ? -ez : ez;
    // cross(e, least-aligned axis); for a degenerate capsule any fixed direction serves
    if (axx <= ayy && axx <= azz) {
      nx = 0;
      ny = ez;
      nz = -ey;
    } else if (ayy <= azz) {
      nx = -ez;
      ny = 0;
      nz = ex;
    } else {
      nx = ey;
      ny = -ex;
      nz = 0;
    }
    nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (nl <= TINY) {
      nx = 0;
      ny = 1;
      nz = 0;
      nl = 1;
    }
  }
  out[0] = c1x + (nx / nl) * R;
  out[1] = c1y + (ny / nl) * R;
  out[2] = c1z + (nz / nl) * R;
  out[3] = nx / nl;
  out[4] = ny / nl;
  out[5] = nz / nl;
  return CONTACT_RADIAL;
}

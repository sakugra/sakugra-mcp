/**
 * Limb description and the analytical 2-bone IK used by stages 4, 5 and 7.
 *
 * A limb is an upper bone, a lower bone and a hinge. Natural flexion is a positive rotation
 * about the hinge axis; in the rest stance elbows fold toward +Z (forward) and knees toward
 * -Z (back), which fixes the hinge axis for any rest orientation of the skeleton.
 *
 * Clamps (ARCHITECTURE Section 4, stage 5): the end effector never goes beyond `reach` (98%)
 * of the limb length and the hinge stays inside `hinge_deg` (5..150 degrees of flexion).
 */
import { DEG2RAD, acos, clamp, cos, qConj, qRotate, vCross, vLen, vNormalize, vSub, type Quat, type Vec3 } from '@sakugra/contracts';
import { frameRot, orthoTo, rotAbout } from './math3.ts';
import type { SkelInfo } from './skeleton.ts';

export interface Limb {
  id: 'arm_l' | 'arm_r' | 'leg_l' | 'leg_r';
  side: 'Left' | 'Right';
  kind: 'arm' | 'leg';
  /** Skeleton bone indices. `end` is the child of the lower bone (hand or foot) or -1. */
  upper: number;
  lower: number;
  end: number;
  l1: number;
  l2: number;
  /** Hinge axis in the upper and lower bone's local frames. */
  hingeUpper: Vec3;
  hingeLower: Vec3;
  /** Hinge axis in world space in the rest stance. */
  hingeRest: Vec3;
}

export interface IkLimits {
  /** Largest end-effector distance as a fraction of l1 + l2. */
  reach: number;
  /** Allowed flexion range in degrees. */
  hinge_deg: [number, number];
}

export const IK_LIMITS: IkLimits = { reach: 0.98, hinge_deg: [5, 150] };

/** Find the four limbs a skeleton has (a limb needs both its upper and lower bone). */
export function findLimbs(info: SkelInfo): Limb[] {
  const out: Limb[] = [];
  for (const side of ['Left', 'Right'] as const) {
    for (const kind of ['arm', 'leg'] as const) {
      const upper = info.index[`${side}Upper${kind === 'arm' ? 'Arm' : 'Leg'}`];
      const lower = info.index[`${side}Lower${kind === 'arm' ? 'Arm' : 'Leg'}`];
      if (upper === undefined || lower === undefined) continue;
      const end = info.index[`${side}${kind === 'arm' ? 'Hand' : 'Foot'}`] ?? -1;
      const dRest = qRotate(info.restWorldRot[upper], [0, 1, 0]);
      const bend: Vec3 = kind === 'arm' ? [0, 0, 1] : [0, 0, -1];
      let h = vCross(dRest, bend);
      if (vLen(h) < 1e-6) h = vCross(dRest, [0, kind === 'arm' ? -1 : 1, 0]);
      const hingeRest = vNormalize(h);
      out.push({
        id: `${kind}_${side === 'Left' ? 'l' : 'r'}` as Limb['id'],
        side,
        kind,
        upper,
        lower,
        end,
        l1: Math.max(1e-6, vLen(info.restPos[lower])),
        l2: Math.max(1e-6, end >= 0 ? vLen(info.restPos[end]) : info.length[lower]),
        hingeUpper: qRotate(qConj(info.restWorldRot[upper]), hingeRest),
        hingeLower: qRotate(qConj(info.restWorldRot[lower]), hingeRest),
        hingeRest,
      });
    }
  }
  return out;
}

/** End-effector distance for a flexion angle (radians). */
export function reachAtFlexion(l1: number, l2: number, flex: number): number {
  return Math.sqrt(Math.max(0, l1 * l1 + l2 * l2 + 2 * l1 * l2 * cos(flex)));
}

/** Allowed end-effector distance interval for a limb under the limits. */
export function reachInterval(l1: number, l2: number, lim: IkLimits): [number, number] {
  const hi = Math.min(lim.reach * (l1 + l2), reachAtFlexion(l1, l2, lim.hinge_deg[0] * DEG2RAD));
  const lo = Math.min(hi, reachAtFlexion(l1, l2, lim.hinge_deg[1] * DEG2RAD));
  return [lo, hi];
}

export interface IkResult {
  upper: Quat;
  lower: Quat;
  /** Where the end effector actually lands. */
  end: Vec3;
  /** Flexion angle, radians. */
  flex: number;
  /** True when the target had to be pulled inside the reach interval. */
  clamped: boolean;
  /** Hinge axis used, world space. */
  hinge: Vec3;
}

/**
 * Analytical 2-bone IK. `origin` is the upper joint, `target` the wanted end effector,
 * `hingePref` the wanted hinge axis (world); it is re-orthogonalised against the reach line.
 * Returns world rotations for the upper and lower bone.
 */
export function solveTwoBone(limb: Limb, origin: Vec3, target: Vec3, hingePref: Vec3, lim: IkLimits = IK_LIMITS): IkResult {
  const { l1, l2 } = limb;
  const to = vSub(target, origin);
  const dist = vLen(to);
  const [lo, hi] = reachInterval(l1, l2, lim);
  const d = clamp(dist, lo, hi);
  // A target on top of the joint has no direction: hang the limb along its hinge-normal default.
  const n: Vec3 = dist > 1e-9 ? [to[0] / dist, to[1] / dist, to[2] / dist] : orthoTo([0, -1, 0], vNormalize(hingePref), [0, 0, 1]);
  const h = orthoTo(hingePref, n, limb.hingeRest);
  const flex = acos(clamp((d * d - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1));
  const alpha = acos(clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1));
  const dU = rotAbout(h, -alpha, n);
  const dL = rotAbout(h, flex - alpha, n);
  const upper = frameRot([0, 1, 0], limb.hingeUpper, dU, h);
  const lower = frameRot([0, 1, 0], limb.hingeLower, dL, h);
  const end: Vec3 = [origin[0] + dU[0] * l1 + dL[0] * l2, origin[1] + dU[1] * l1 + dL[1] * l2, origin[2] + dU[2] * l1 + dL[2] * l2];
  return { upper, lower, end, flex, clamped: Math.abs(d - dist) > 1e-12, hinge: h };
}

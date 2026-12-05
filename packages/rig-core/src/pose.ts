/**
 * Pose authoring on a RigPreset: forward kinematics identical to `poseTrack`, analytic
 * two-bone IK for legs and arms, weapon aiming through the hand socket, clavicle elevation
 * coupling, and assembly of posed keys into a contract MotionClip.
 */
import {
  BASE_TICK_MS,
  DEG2RAD,
  MotionClip,
  RAD2DEG,
  acos,
  assertValid,
  clamp,
  qConj,
  qHemisphere,
  qMul,
  qRotate,
  sin,
  vAdd,
  vAddScaled,
  vCross,
  vDot,
  vLen,
  vNormalize,
  vScale,
  vSub,
  type Quat,
  type RigPreset,
  type Vec3,
} from '@sakugra/contracts';
import { rigIndex } from './deform.ts';
import { FOOT_PITCH_DEG } from './humanoid.ts';
import { QI, qAim, qFromBasis, rx, ry, rz } from './mathx.ts';

export type Side = 'Left' | 'Right';
export const SIDES: Side[] = ['Left', 'Right'];
const DOWN: Quat = [0, 0, 1, 0];

/** Clavicle elevation coupling: ratio of arm elevation above the threshold, capped so the shoulder rises 4..6 cm overhead. */
export const CLAVICLE = { ratio: 0.33, threshold_deg: 30, max_deg: 22 } as const;

export interface KeyFlags {
  contact_l: boolean;
  contact_r: boolean;
  hit: boolean;
  smear: boolean;
}

export interface PosedKey {
  root_texels: [number, number, number];
  local: Record<string, Quat>;
  flags: KeyFlags;
}

/** Result of the analytic two-bone solve. */
export interface TwoBone {
  upper: Quat;
  lower: Quat;
  mid: Vec3;
  end: Vec3;
  /** True when the target was beyond reach and was pulled in. */
  clamped: boolean;
}

/**
 * Analytic two-bone IK. The middle joint bends toward `pole`. `hinge` is +1 when the lower
 * bone folds by a negative local-X rotation (knees) and -1 when it folds by a positive one
 * (elbows); it only chooses the roll of the two frames so they match the rest convention.
 */
export function twoBoneIK(root: Vec3, target: Vec3, l1: number, l2: number, pole: Vec3, hinge: 1 | -1): TwoBone {
  let to = vSub(target, root);
  let d = vLen(to);
  const max = (l1 + l2) * 0.985;
  const min = Math.abs(l1 - l2) + 0.02 * (l1 + l2);
  let clamped = false;
  if (d < 1e-9) {
    to = [0, -1, 0];
    d = 1;
  }
  const dir = vScale(to, 1 / d);
  if (d > max) {
    d = max;
    clamped = true;
  } else if (d < min) {
    d = min;
    clamped = true;
  }
  let pp = vSub(pole, vScale(dir, vDot(pole, dir)));
  if (vDot(pp, pp) < 1e-10) pp = vSub([0, 0, 1], vScale(dir, dir[2]));
  if (vDot(pp, pp) < 1e-10) pp = vSub([0, 1, 0], vScale(dir, dir[1]));
  pp = vNormalize(pp);
  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1);
  const a = acos(cosA);
  const upperDir = vNormalize(vAdd(vScale(dir, cosA), vScale(pp, sin(a))));
  const mid = vAddScaled(root, upperDir, l1);
  const end = vAddScaled(root, dir, d);
  const lowerDir = vNormalize(vSub(end, mid));
  const x = vScale(vNormalize(vCross(dir, pp)), hinge);
  return { upper: qFromBasis(x, upperDir, vCross(x, upperDir)), lower: qFromBasis(x, lowerDir, vCross(x, lowerDir)), mid, end, clamped };
}

/** Mutable pose of one key on a preset: set rotations, read world transforms, solve IK. */
export class Poser {
  readonly preset: RigPreset;
  readonly local: Record<string, Quat> = {};
  /** Root offset from the rest stance, metres. */
  root: Vec3 = [0, 0, 0];
  private wPos: Vec3[] = [];
  private wRot: Quat[] = [];
  private dirty = true;

  constructor(preset: RigPreset, from?: { local: Record<string, Quat>; root: Vec3 }) {
    this.preset = preset;
    if (from) {
      for (const k of Object.keys(from.local)) this.local[k] = [...from.local[k]] as Quat;
      this.root = [from.root[0], from.root[1], from.root[2]];
    }
  }

  private idx(bone: string): number {
    const i = rigIndex(this.preset).byName.get(bone);
    if (i === undefined) throw new Error(`preset ${this.preset.id} has no bone ${bone}`);
    return i;
  }

  private solve(): void {
    if (!this.dirty) return;
    const ix = rigIndex(this.preset);
    const bones = this.preset.skeleton.bones;
    for (let b = 0; b < bones.length; b++) {
      const localRot = qMul(ix.restLocal[b], this.local[bones[b].name] ?? QI);
      if (ix.parent[b] < 0) {
        this.wPos[b] = [bones[b].rest_pos[0] + this.root[0], bones[b].rest_pos[1] + this.root[1], bones[b].rest_pos[2] + this.root[2]];
        this.wRot[b] = localRot;
      } else {
        const p = ix.parent[b];
        this.wPos[b] = vAdd(this.wPos[p], qRotate(this.wRot[p], bones[b].rest_pos as Vec3));
        this.wRot[b] = qMul(this.wRot[p], localRot);
      }
    }
    this.dirty = false;
  }

  /** Root offset in whole texels (the MotionClip root is quantized), then in metres for FK. */
  setRootTexels(t: [number, number, number]): this {
    const m = this.preset.metres_per_texel;
    this.root = [t[0] * m, t[1] * m, t[2] * m];
    this.dirty = true;
    return this;
  }

  rootTexels(): [number, number, number] {
    const m = this.preset.metres_per_texel;
    return [Math.floor(this.root[0] / m + 0.5), Math.floor(this.root[1] / m + 0.5), Math.floor(this.root[2] / m + 0.5)];
  }

  set(bone: string, q: Quat): this {
    this.idx(bone);
    this.local[bone] = q;
    this.dirty = true;
    return this;
  }

  get(bone: string): Quat {
    return this.local[bone] ?? QI;
  }

  wrot(bone: string): Quat {
    this.solve();
    return this.wRot[this.idx(bone)];
  }

  wpos(bone: string): Vec3 {
    this.solve();
    return this.wPos[this.idx(bone)];
  }

  /** World position of a bone-local point. */
  point(bone: string, local: ArrayLike<number>): Vec3 {
    return vAdd(this.wpos(bone), qRotate(this.wrot(bone), [local[0], local[1], local[2]]));
  }

  tail(bone: string): Vec3 {
    return this.point(bone, [0, this.preset.skeleton.bones[this.idx(bone)].length, 0]);
  }

  /** Give a bone a world orientation by solving its parent-relative pose rotation. */
  setWorldRot(bone: string, world: Quat): this {
    const ix = rigIndex(this.preset);
    const b = this.idx(bone);
    this.solve();
    const parentW = ix.parent[b] < 0 ? QI : this.wRot[ix.parent[b]];
    return this.set(bone, qMul(qConj(ix.restLocal[b]), qMul(qConj(parentW), world)));
  }

  private len(bone: string): number {
    return this.preset.skeleton.bones[this.idx(bone)].length;
  }

  /**
   * Plant a foot: two-bone IK from the hip to an ankle target (world metres), knee toward
   * `pole`. `pitch_deg` > 0 raises the heel (toes point down), `yaw_deg` > 0 turns the toes
   * toward +X. The toes stay flat on the ground while the heel is raised.
   */
  legIK(side: Side, ankle: Vec3, o: { pole?: Vec3; pitch_deg?: number; yaw_deg?: number; toes_flat?: boolean } = {}): TwoBone {
    const yaw = o.yaw_deg ?? 0;
    const pole = o.pole ?? qRotate(ry(yaw * 0.5), [side === 'Left' ? 0.06 : -0.06, 0, 1]);
    const r = twoBoneIK(this.wpos(`${side}UpperLeg`), ankle, this.len(`${side}UpperLeg`), this.len(`${side}LowerLeg`), pole, 1);
    this.setWorldRot(`${side}UpperLeg`, r.upper);
    this.setWorldRot(`${side}LowerLeg`, r.lower);
    const pitch = o.pitch_deg ?? 0;
    this.setWorldRot(`${side}Foot`, qMul(ry(yaw), qMul(DOWN, rx(FOOT_PITCH_DEG - pitch))));
    if (o.toes_flat ?? pitch > 0) this.setWorldRot(`${side}Toes`, qMul(ry(yaw), qMul(DOWN, rx(90))));
    else this.set(`${side}Toes`, QI);
    return r;
  }

  /** Reach a wrist target (world metres) with the elbow toward `pole` (default: back, down and out). */
  armIK(side: Side, wrist: Vec3, pole?: Vec3): TwoBone {
    const p = pole ?? [side === 'Left' ? 0.5 : -0.5, -0.6, -1];
    const r = twoBoneIK(this.wpos(`${side}UpperArm`), wrist, this.len(`${side}UpperArm`), this.len(`${side}LowerArm`), p, -1);
    this.setWorldRot(`${side}UpperArm`, r.upper);
    this.setWorldRot(`${side}LowerArm`, r.lower);
    return r;
  }

  /**
   * Turn the hand so a weapon in its socket points along `dir` (world) with the blade's flat
   * face normal toward `flat`. `socketRot` is the weapon socket rotation on the hand bone.
   */
  aimWeapon(side: Side, socketRot: Quat, dir: Vec3, flat: Vec3): this {
    return this.setWorldRot(`${side}Hand`, qMul(qAim(dir, flat), qConj(socketRot)));
  }

  /** Elevation of an upper arm against the trunk's downward axis, degrees (0 = hanging, 180 = straight up). */
  armElevationDeg(side: Side): number {
    const arm = qRotate(this.wrot(`${side}UpperArm`), [0, 1, 0]);
    const down = qRotate(this.wrot('UpperChest'), [0, -1, 0]);
    return acos(clamp(vDot(arm, down), -1, 1)) * RAD2DEG;
  }

  /**
   * Clavicle elevation coupling: the clavicle rises by CLAVICLE.ratio of the arm's elevation
   * above the threshold (capped), which lifts the shoulder joint 4..6 cm in an overhead coil.
   * The upper arm keeps its world orientation.
   */
  coupleClavicles(): this {
    for (const side of SIDES) {
      const armWorld = this.wrot(`${side}UpperArm`);
      // Elevation is measured with the clavicle at rest so the coupling does not feed itself.
      this.set(`${side}Shoulder`, QI);
      this.setWorldRot(`${side}UpperArm`, armWorld);
      const elev = this.armElevationDeg(side);
      const lift = clamp((elev - CLAVICLE.threshold_deg) * CLAVICLE.ratio, 0, CLAVICLE.max_deg);
      this.set(`${side}Shoulder`, rz(side === 'Left' ? lift : -lift));
      this.setWorldRot(`${side}UpperArm`, armWorld);
    }
    return this;
  }

  key(flags: Partial<KeyFlags> = {}): PosedKey {
    const local: Record<string, Quat> = {};
    for (const b of this.preset.skeleton.bones) if (b.parent !== null) local[b.name] = [...(this.local[b.name] ?? QI)] as Quat;
    return { root_texels: this.rootTexels(), local, flags: { contact_l: false, contact_r: false, hit: false, smear: false, ...flags } };
  }
}

/** Frame time for a nominal fps, snapped to the 5 ms base tick (8.5 fps -> 120 ms). */
export function frameMs(fps: number): number {
  return Math.max(BASE_TICK_MS, Math.floor(1000 / fps / BASE_TICK_MS + 0.5) * BASE_TICK_MS);
}

export interface ClipSpec {
  id: string;
  fps: number;
  periodic: boolean;
  cell: [number, number];
  nominal_velocity?: Vec3;
  view_bias?: number;
  spring?: { wn: number; zeta: number };
  /** Integer hold weights per key (default all 1). */
  rel_durations?: number[];
}

/** Assemble posed keys into a contract MotionClip (every non-root bone, hemisphere-continuous). */
export function assembleClip(preset: RigPreset, spec: ClipSpec, keys: PosedKey[]): MotionClip {
  const bones = preset.skeleton.bones.filter((b) => b.parent !== null).map((b) => b.name);
  const dt = frameMs(spec.fps);
  const rots: Quat[][] = keys.map((k) => bones.map((b) => k.local[b] ?? QI));
  for (let i = 1; i < keys.length; i++) for (let b = 0; b < bones.length; b++) rots[i][b] = qHemisphere(rots[i - 1][b], rots[i][b]);
  const clip: MotionClip = {
    id: spec.id,
    fps: spec.fps,
    base_tick_ms: BASE_TICK_MS,
    periodic: spec.periodic,
    period_ms: dt * keys.length,
    nominal_velocity: spec.nominal_velocity ?? [0, 0, 0],
    view_bias: spec.view_bias ?? 0,
    cell: [spec.cell[0], spec.cell[1]],
    bones,
    keys: keys.map((k, i) => ({ t_ms: i * dt, rel_duration: spec.rel_durations?.[i] ?? 1, root_texels: [k.root_texels[0], k.root_texels[1], k.root_texels[2]], rot: rots[i], flags: { ...k.flags } })),
    ...(spec.spring ? { spring: spec.spring } : {}),
  };
  assertValid(MotionClip, clip, `clip ${spec.id}`);
  return clip;
}

/** Load key `i` of a clip into a Poser (bones the clip does not drive stay at rest). */
export function poserFromKey(preset: RigPreset, clip: MotionClip, i: number): Poser {
  const p = new Poser(preset);
  const k = clip.keys[i];
  clip.bones.forEach((b, bi) => {
    if (rigIndex(preset).byName.has(b)) p.set(b, [...k.rot[bi]] as Quat);
  });
  p.setRootTexels([k.root_texels[0], k.root_texels[1], k.root_texels[2]]);
  return p;
}

/** Rewrite every key of a clip through `edit` (used by the clavicle coupling and the halo counter-lean). */
export function mapClipKeys(preset: RigPreset, clip: MotionClip, edit: (p: Poser, i: number) => void, id = clip.id): MotionClip {
  const keys: PosedKey[] = clip.keys.map((k, i) => {
    const p = poserFromKey(preset, clip, i);
    edit(p, i);
    return p.key(k.flags);
  });
  const out = assembleClip(preset, { id, fps: clip.fps, periodic: clip.periodic, cell: [clip.cell[0], clip.cell[1]], nominal_velocity: clip.nominal_velocity as Vec3, view_bias: clip.view_bias, spring: clip.spring, rel_durations: clip.keys.map((k) => k.rel_duration) }, keys);
  // Keep the source timing exactly (mocap clips need not be evenly spaced).
  out.period_ms = clip.period_ms;
  out.keys.forEach((k, i) => (k.t_ms = clip.keys[i].t_ms));
  assertValid(MotionClip, out, `clip ${id}`);
  return out;
}

/** Apply the clavicle elevation coupling to any clip on this preset (mocap clips included). */
export function withClavicleCoupling(preset: RigPreset, clip: MotionClip): MotionClip {
  return mapClipKeys(preset, clip, (p) => void p.coupleClavicles());
}

export { DEG2RAD };

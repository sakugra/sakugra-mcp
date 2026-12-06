/**
 * Pose authoring kit: thin helpers over `Poser` that every state author otherwise rewrites.
 * Distances are metres at adult scale against the standing body and are scaled by the preset's
 * leg length (`PoseDims.k`); the root moves in whole texels. All trigonometry is detMath.
 * `overridePoseChain` rewrites a chain of bones on an already posed track.
 */
import { DEG2RAD, cos, qConj, qMul, qRotate, sin, vAdd, type PosedRigTrack, type Quat, type RigPreset, type Vec3 } from '@sakugra/contracts';
import { rigIndex } from './deform.ts';
import { FOOT_PITCH_DEG } from './humanoid.ts';
import { qChain, rx, ry, rz } from './mathx.ts';
import { Poser, type Side } from './pose.ts';

export interface PoseDims {
  /** Size against the engine's adult base (leg length ratio). */
  k: number;
  mpt: number;
  hipX: number;
  ankleY: number;
  footLen: number;
  hipY: number;
}

export interface FootSpec {
  /** Ankle forward offset for a flat foot. */
  z: number;
  /** Extra stance width (outward). */
  x?: number;
  lift?: number;
  /** > 0 raises the heel about the ball of the foot. */
  pitch?: number;
  yaw?: number;
  pole?: Vec3;
  /** The foot is in the air: an out-of-reach target does not pull the pelvis down. */
  free?: boolean;
}

const sgn = (s: Side): number => (s === 'Left' ? 1 : -1);

/** Measure a preset's standing body (rest pose). */
export function poseDims(preset: RigPreset): PoseDims {
  const p = new Poser(preset);
  const len = (n: string): number => preset.skeleton.bones.find((b) => b.name === n)!.length;
  const ank = p.wpos('LeftFoot');
  return { k: (len('LeftUpperLeg') + len('LeftLowerLeg')) / 0.86, mpt: preset.metres_per_texel, hipX: ank[0], ankleY: ank[1], footLen: len('LeftFoot'), hipY: p.wpos('Hips')[1] };
}

/** Plant one foot by two-bone IK; false when the target was out of reach. */
function plantFoot(p: Poser, d: PoseDims, side: Side, f: FootSpec): boolean {
  const pitch = f.pitch ?? 0;
  let ankle: Vec3 = [sgn(side) * (d.hipX + (f.x ?? 0) * d.k) + p.root[0], d.ankleY + (f.lift ?? 0) * d.k, f.z * d.k + p.root[2]];
  if (pitch > 0) {
    const a0 = FOOT_PITCH_DEG * DEG2RAD;
    const a1 = (FOOT_PITCH_DEG - pitch) * DEG2RAD;
    ankle = [ankle[0], ankle[1] + d.footLen * (cos(a1) - cos(a0)), ankle[2] + d.footLen * (sin(a0) - sin(a1))];
  }
  return !p.legIK(side, ankle, { pitch_deg: pitch, yaw_deg: f.yaw ?? sgn(side) * 7, pole: f.pole }).clamped;
}

/** Put the pelvis at `y` texels (or lower, until both planted legs reach) and plant both feet. */
function stand(p: Poser, d: PoseDims, y: number, l: FootSpec, r: FootSpec, x = 0, z = 0): void {
  for (let yy = y; yy > y - 16; yy--) {
    p.setRootTexels([x, yy, z]);
    const a = plantFoot(p, d, 'Left', l);
    const b = plantFoot(p, d, 'Right', r);
    if ((a || l.free) && (b || r.free)) return;
  }
}

/** Spread pitch, yaw and roll (degrees) over Spine, Chest and UpperChest. */
function torso(p: Poser, pitch: number, yaw = 0, roll = 0): void {
  const q = qChain(ry(yaw / 3), rx(pitch / 3), rz(roll / 3));
  p.set('Spine', q).set('Chest', q).set('UpperChest', q);
}

/** Split pitch, yaw and roll (degrees) over Neck and Head. */
function head(p: Poser, pitch: number, yaw = 0, roll = 0): void {
  const q = qChain(ry(yaw * 0.5), rx(pitch * 0.5), rz(roll * 0.5));
  p.set('Neck', q).set('Head', q);
}

/** Forward-kinematic arm: swing forward (+) or back (-), abduct out, bend the elbow, optional twist and forearm pronation. */
function armFK(p: Poser, s: Side, swing: number, abduct: number, bend: number, twist = 0, pronate = 0): void {
  p.set(`${s}UpperArm`, qChain(rz(sgn(s) * abduct), rx(swing), ry(sgn(s) * twist)));
  p.set(`${s}LowerArm`, qChain(rx(bend), ry(pronate)));
  p.set(`${s}Hand`, rx(8));
}

/** The pose kit: `stand` and `plantFoot` (legs), `torso`, `head`, `armFK`, and `dims` to measure a preset for them. */
export const poseKit = { dims: poseDims, plantFoot, stand, torso, head, armFK };

/**
 * Override the local pose rotation of a chain of bones on a posed track for ticks
 * `from <= tick < to` (default: all). `chain` maps a bone name to its pose rotation (the same
 * quantity a clip key stores) or to a function of the tick. Bones below the chain follow their
 * parents; every other bone, and every tick outside the range, is copied unchanged. The input
 * track is not modified.
 */
export function overridePoseChain(preset: RigPreset, track: PosedRigTrack, chain: Record<string, Quat | ((tick: number) => Quat)>, from = 0, to = track.n_ticks): PosedRigTrack {
  const ix = rigIndex(preset);
  const bones = preset.skeleton.bones;
  const nb = bones.length;
  for (const name of Object.keys(chain)) if (!ix.byName.has(name) || track.bones[ix.byName.get(name)!] !== name) throw new Error(`overridePoseChain: unknown bone ${name}`);
  const pos = Float64Array.from(track.pos);
  const rot = Float64Array.from(track.rot);
  for (let t = Math.max(0, from); t < Math.min(to, track.n_ticks); t++) {
    const moved: boolean[] = [];
    for (let b = 0; b < nb; b++) {
      const q = (t * nb + b) * 4;
      const o = (t * nb + b) * 3;
      const own = chain[bones[b].name];
      const p = ix.parent[b];
      moved[b] = false;
      // Untouched bones whose parent did not move keep their exact input bytes.
      if (p < 0 || (!own && !moved[p])) continue;
      moved[b] = true;
      const pq = (t * nb + p) * 4;
      const po = (t * nb + p) * 3;
      const newParent: Quat = [rot[pq], rot[pq + 1], rot[pq + 2], rot[pq + 3]];
      let local: Quat;
      if (own) local = qMul(ix.restLocal[b], typeof own === 'function' ? own(t) : own);
      else {
        // Keep the bone's own local rotation: undo the old parent, apply the new one.
        const oldParent: Quat = [track.rot[pq], track.rot[pq + 1], track.rot[pq + 2], track.rot[pq + 3]];
        local = qMul(qConj(oldParent), [track.rot[q], track.rot[q + 1], track.rot[q + 2], track.rot[q + 3]]);
      }
      const wr = qMul(newParent, local);
      const wp = vAdd([pos[po], pos[po + 1], pos[po + 2]], qRotate(newParent, bones[b].rest_pos as Vec3));
      rot.set(wr, q);
      pos.set(wp, o);
    }
  }
  return { ...track, pos, rot };
}

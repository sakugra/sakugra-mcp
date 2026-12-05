/**
 * Procedural MotionClips for the 11 Sakugra gameplay states. Every clip is authored with
 * the Poser on the preset it will play on, so the same recipe fits a child and an adult:
 * distances are scaled by the preset's leg length, the root moves in whole texels, and the
 * feet are planted by IK on the ground under the bobbing pelvis.
 *
 * Locomotion is in place (the game moves the body). Frame times are snapped to the 5 ms
 * base tick while the manifest keeps the nominal fps.
 */
import { DEG2RAD, TAU, cos, sin, vNormalize, type MotionClip, type Quat, type RigPreset, type Vec3 } from '@sakugra/contracts';
import { FOOT_PITCH_DEG } from './humanoid.ts';
import { lerp, qChain, rx, ry, rz, smooth } from './mathx.ts';
import { Poser, assembleClip, frameMs, type KeyFlags, type PosedKey, type Side } from './pose.ts';
import { WEAPONS, withHaloCounterLean, type WeaponId } from './weapons.ts';

export const GAMEPLAY_STATES = ['prone_wake', 'idle_unarmed', 'hobble', 'crouch_idle', 'crouch_creep', 'walk_unarmed', 'sword_manifest', 'idle_armed', 'walk_armed', 'run_armed', 'crystal_slash'] as const;
export type GameplayState = (typeof GAMEPLAY_STATES)[number];

export interface StateSpec {
  columns: number;
  fps: number;
  loop: boolean;
  armed: boolean;
  /** Overhead and wide attacks bake on 160x160; everything else on the preset's own cell. */
  wide: boolean;
}

/** The Sakugra v2 state table (columns, fps, loop, armed), from the game's own manifest. */
export const STATE_SPECS: Record<GameplayState, StateSpec> = {
  prone_wake: { columns: 6, fps: 8.5, loop: false, armed: false, wide: false },
  idle_unarmed: { columns: 4, fps: 5.5, loop: true, armed: false, wide: false },
  hobble: { columns: 8, fps: 8.5, loop: true, armed: false, wide: false },
  crouch_idle: { columns: 4, fps: 5.0, loop: true, armed: false, wide: false },
  crouch_creep: { columns: 8, fps: 8.0, loop: true, armed: false, wide: false },
  walk_unarmed: { columns: 8, fps: 10.0, loop: true, armed: false, wide: false },
  sword_manifest: { columns: 8, fps: 9.5, loop: false, armed: true, wide: true },
  idle_armed: { columns: 4, fps: 6.0, loop: true, armed: true, wide: false },
  walk_armed: { columns: 8, fps: 10.5, loop: true, armed: true, wide: false },
  run_armed: { columns: 8, fps: 18.5, loop: true, armed: true, wide: false },
  crystal_slash: { columns: 8, fps: 22.0, loop: false, armed: true, wide: true },
};

/** Cell sizes a state may bake on. */
export const STANDARD_CELLS = [64, 80, 96, 128, 160] as const;

/** Texels a lying adult Capsule Man spans from fingertips to toes in `prone_wake` (92 of his 96). */
export const PRONE_SPAN_TEXELS = 92;

/**
 * Cell a state bakes on for a preset. The overhead states use 160x160. `prone_wake` lays the
 * body down, and a figure that stands inside a 64 or 80 cell is longer than that cell is wide,
 * so it takes the smallest standard cell that holds the lying body with 2 px to spare on each
 * side (never smaller than the preset's own cell).
 */
export function stateCell(preset: RigPreset, state: GameplayState): [number, number] {
  if (STATE_SPECS[state].wide) return [160, 160];
  if (state === 'prone_wake') {
    const need = Math.max(preset.cell[0], PRONE_SPAN_TEXELS * presetScale(preset) + 4);
    const c = STANDARD_CELLS.find((x) => x >= need) ?? 160;
    return [c, c];
  }
  return [preset.cell[0], preset.cell[1]];
}

export interface GameplayClipOptions {
  preset: RigPreset;
  /** Weapon carried in the armed states (default the Moon-Crystal Greatsword). Ignored by unarmed states. */
  weapon?: WeaponId;
  /** Size of the weapon against adult Capsule Man (default: the preset's own scale). */
  weaponScale?: number;
  /** Halo only: apply the damped conical torso counter-lean (default true). */
  counterLean?: boolean;
  /**
   * Javelin `crystal_slash` only: yaw of the thrust off straight ahead, degrees toward the
   * character's left, negative toward the right (default `JAVELIN_THRUST_YAW_DEG`). At 0 the shaft lies on the s/n camera
   * axis and the camera behind sees no light past the torso; the critique loop chose the default.
   */
  javelinThrustYawDeg?: number;
}

/** Thrust yaw the silhouette critique loop settled on (see test/critique.test.ts). */
export const JAVELIN_THRUST_YAW_DEG = -22.5;

// ------------------------------------------------------------------ rig measures

interface Dims {
  /** Size against adult Capsule Man (leg length ratio). */
  k: number;
  mpt: number;
  hipX: number;
  ankleY: number;
  footLen: number;
  hipY: number;
  shoulderY: number;
  shoulderX: number;
}

function dimsOf(preset: RigPreset): Dims {
  const p = new Poser(preset);
  const len = (n: string): number => preset.skeleton.bones.find((b) => b.name === n)!.length;
  const ank = p.wpos('LeftFoot');
  const sh = p.wpos('LeftUpperArm');
  return {
    k: (len('LeftUpperLeg') + len('LeftLowerLeg')) / 0.86,
    mpt: preset.metres_per_texel,
    hipX: ank[0],
    ankleY: ank[1],
    footLen: len('LeftFoot'),
    hipY: p.wpos('Hips')[1],
    shoulderY: sh[1],
    shoulderX: sh[0],
  };
}

const sgn = (s: Side): number => (s === 'Left' ? 1 : -1);

interface FootSpec {
  /** Ankle forward offset for a flat foot, metres at adult scale. */
  z: number;
  /** Extra stance width (outward), metres at adult scale. */
  x?: number;
  lift?: number;
  /** > 0 raises the heel about the ball of the foot; < 0 lifts the toes about the heel. */
  pitch?: number;
  yaw?: number;
  pole?: Vec3;
  /** The foot is in the air: an out-of-reach target does not pull the pelvis down. */
  free?: boolean;
}

function plantFoot(p: Poser, d: Dims, side: Side, f: FootSpec): boolean {
  const pitch = f.pitch ?? 0;
  let ankle: Vec3 = [sgn(side) * (d.hipX + (f.x ?? 0) * d.k) + p.root[0], d.ankleY + (f.lift ?? 0) * d.k, f.z * d.k + p.root[2]];
  if (pitch > 0) {
    const a0 = FOOT_PITCH_DEG * DEG2RAD;
    const a1 = (FOOT_PITCH_DEG - pitch) * DEG2RAD;
    ankle = [ankle[0], ankle[1] + d.footLen * (cos(a1) - cos(a0)), ankle[2] + d.footLen * (sin(a0) - sin(a1))];
  }
  const r = p.legIK(side, ankle, { pitch_deg: pitch, yaw_deg: f.yaw ?? sgn(side) * 7, pole: f.pole });
  return !r.clamped;
}

/** Put the pelvis at `y` texels (or lower, until both planted legs reach) and plant the feet. */
function stand(p: Poser, d: Dims, y: number, l: FootSpec, r: FootSpec, x = 0, z = 0): void {
  for (let yy = y; yy > y - 14; yy--) {
    p.setRootTexels([x, yy, z]);
    const a = plantFoot(p, d, 'Left', l);
    const b = plantFoot(p, d, 'Right', r);
    if ((a || l.free) && (b || r.free)) return;
  }
}

/** Texels for a drop given in metres at adult scale (at least one texel when non-zero). */
const tex = (d: Dims, m: number): number => (m === 0 ? 0 : Math.sign(m) * Math.max(1, Math.floor((Math.abs(m) * d.k) / d.mpt + 0.5)));

function torso(p: Poser, pitch: number, yaw = 0, roll = 0): void {
  const q = qChain(ry(yaw / 3), rx(pitch / 3), rz(roll / 3));
  p.set('Spine', q).set('Chest', q).set('UpperChest', q);
}

function head(p: Poser, pitch: number, yaw = 0, roll = 0): void {
  p.set('Neck', qChain(ry(yaw * 0.5), rx(pitch * 0.5), rz(roll * 0.5))).set('Head', qChain(ry(yaw * 0.5), rx(pitch * 0.5), rz(roll * 0.5)));
}

function armFK(p: Poser, s: Side, swing: number, abduct: number, bend: number, twist = 0, pronate = 0): void {
  p.set(`${s}UpperArm`, qChain(rz(sgn(s) * abduct), rx(swing), ry(sgn(s) * twist)));
  p.set(`${s}LowerArm`, qChain(rx(bend), ry(pronate)));
  p.set(`${s}Hand`, rx(8));
}

/** A point given in adult-scale metres against the standing body, following the root. */
const at = (p: Poser, d: Dims, v: Vec3): Vec3 => [v[0] * d.k + p.root[0], v[1] * d.k + p.root[1], v[2] * d.k + p.root[2]];

// ------------------------------------------------------------------ weapon carry

interface Grip {
  /** Right wrist, adult-scale metres. */
  wrist: Vec3;
  dir: Vec3;
  flat?: Vec3;
  /** Left hand: 'grip' joins the right hand on the hilt, a Grip holds the second blade, undefined leaves it free. */
  left?: 'grip' | { wrist: Vec3; dir: Vec3; flat?: Vec3 };
  pole?: Vec3;
}

function socketRot(preset: RigPreset, name: string): Quat {
  const s = preset.skeleton.sockets.find((x) => x.name === name);
  return (s ? [s.rot[0], s.rot[1], s.rot[2], s.rot[3]] : rx(90)) as Quat;
}

function hold(p: Poser, d: Dims, g: Grip): void {
  const dir = vNormalize(g.dir);
  const flat = g.flat ?? [1, 0, 0];
  p.armIK('Right', at(p, d, g.wrist), g.pole);
  p.aimWeapon('Right', socketRot(p.preset, 'CF_Weapon_R'), dir, flat);
  if (g.left === 'grip') {
    const hand = p.point('RightHand', [0, 0.05 * d.k, 0]);
    // The left fist closes on the pommel end of the grip, below the right hand.
    const w: Vec3 = [hand[0] - dir[0] * 0.17 * d.k, hand[1] - dir[1] * 0.17 * d.k, hand[2] - dir[2] * 0.17 * d.k];
    p.armIK('Left', w, [0.6, -0.7, -0.4]);
    p.aimWeapon('Left', socketRot(p.preset, 'CF_Weapon_L'), dir, flat);
  } else if (g.left) {
    p.armIK('Left', at(p, d, g.left.wrist));
    p.aimWeapon('Left', socketRot(p.preset, 'CF_Weapon_L'), vNormalize(g.left.dir), g.left.flat ?? [1, 0, 0]);
  }
}

const mirrorX = (v: Vec3): Vec3 => [-v[0], v[1], v[2]];

/** How each weapon is carried at rest: Story Bible v2 over-shoulder / shoulderblade rest for the greatsword, clear of the body in all 8 cameras. */
function carry(weapon: WeaponId, sway: number, bob: number): Grip | null {
  switch (weapon) {
    case 'moon_greatsword':
      // Shoulderblade Rest: right fist raised over the right clavicle/trap, blade slanting diagonally back across the shoulderblades.
      return {
        wrist: [-0.24, 1.48 + bob, 0.06 + sway],
        dir: [-0.08 - sway * 0.4, -0.75, -0.656],
        flat: [1, 0.12, 0.08],
        pole: [-0.9, -0.2, 0.4],
      };
    case 'war_javelin':
      // Shouldered: a long diagonal from behind the hip to ahead of the head, off every camera
      // axis, so no direction sees the shaft end-on.
      return { wrist: [-0.27, 0.98 + bob, -0.04 + sway], dir: [-0.25, 0.75, 0.6 + sway * 0.5], flat: [1, 0, 0] };
    case 'twin_blades': {
      // Asymmetric dual-wield fighting guard: Moon-Silver low/forward, Heaven-Gold higher/cant-offset so BOTH blades separate cleanly in side AND front views!
      const r: Grip = { wrist: [-0.30, 0.95 + bob, 0.16 + sway], dir: [-0.34, -0.46, 0.82], flat: [0.88, 0.32, 0.34] };
      return { ...r, left: { wrist: [0.30, 1.05 + bob, -0.03 - sway], dir: [0.36, -0.18, 0.91], flat: [-0.88, 0.32, 0.34] } };
    }
    case 'halo_ball_chain':
      return null;
  }
}

// ------------------------------------------------------------------ gaits

interface Gait {
  /** Half a step, metres at adult scale. */
  stride: number;
  lift: number;
  /** Fraction of the cycle a foot is planted. */
  stance: number;
  /** Pelvis drop below the standing height, metres at adult scale. */
  drop: number;
  /** Root bob per key, texels. */
  bob: number[];
  lean: number;
  hipYaw: number;
  hipRoll: number;
  spineYaw: number;
  armSwing: number;
  elbow: [number, number];
  width: number;
  /** Heel-off pitch at the end of stance. */
  push: number;
  headPitch: number;
}

interface FootState extends FootSpec {
  contact: boolean;
}

function gaitFoot(g: Gait, ph: number, scale = 1, lift = g.lift): FootState {
  const A = g.stride * scale;
  if (ph < g.stance) {
    const u = ph / g.stance;
    const pitch = u < 0.15 ? -12 * (1 - u / 0.15) : u > 0.7 ? (g.push * (u - 0.7)) / 0.3 : 0;
    return { z: A * (1 - 2 * u), x: g.width, pitch, contact: true };
  }
  const u = (ph - g.stance) / (1 - g.stance);
  return { z: -A * cos(Math.PI * u), x: g.width, lift: lift * sin(Math.PI * u), pitch: lerp(g.push + 5, -12, smooth(u)), free: true, contact: false };
}

interface GaitArms {
  /** Unarmed arm swing for a side (false = the hand is busy). */
  free: (s: Side) => boolean;
  after?: (p: Poser, k: number, c: number) => void;
}

function gaitKeys(preset: RigPreset, d: Dims, n: number, g: Gait, arms: GaitArms): PosedKey[] {
  const keys: PosedKey[] = [];
  for (let k = 0; k < n; k++) {
    const ph = k / n;
    const c = cos(TAU * ph);
    const s = sin(TAU * ph);
    const p = new Poser(preset);
    p.set('Hips', qChain(ry(-g.hipYaw * c), rz(g.hipRoll * s), rx(g.lean * 0.35)));
    torso(p, g.lean * 0.65, g.hipYaw * c + g.spineYaw * c, -g.hipRoll * s * 0.8);
    head(p, g.headPitch - g.lean * 0.8, -g.spineYaw * c * 0.8);
    const l = gaitFoot(g, ph);
    const r = gaitFoot(g, (ph + 0.5) % 1);
    stand(p, d, -tex(d, g.drop) + Math.floor(g.bob[k % g.bob.length] * d.k + 0.5), l, r);
    for (const side of ['Left', 'Right'] as Side[]) {
      if (!arms.free(side)) continue;
      const w = side === 'Left' ? -c : c;
      armFK(p, side, g.armSwing * w + g.lean * 0.3, 4, lerp(g.elbow[0], g.elbow[1], 0.5 + 0.5 * w), -10);
    }
    arms.after?.(p, k, c);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: l.contact, contact_r: r.contact }));
  }
  return keys;
}

const WALK: Gait = { stride: 0.3, lift: 0.11, stance: 0.56, drop: 0, bob: [-3, -3, -2, -1], lean: 4, hipYaw: 7, hipRoll: 3, spineYaw: 9, armSwing: 24, elbow: [12, 30], width: 0, push: 28, headPitch: 0 };
const RUN: Gait = { stride: 0.36, lift: 0.2, stance: 0.36, drop: 0.08, bob: [-1, -2, 0, 1], lean: 14, hipYaw: 10, hipRoll: 4, spineYaw: 14, armSwing: 42, elbow: [70, 95], width: -0.01, push: 40, headPitch: 2 };
const CREEP: Gait = { stride: 0.14, lift: 0.06, stance: 0.6, drop: 0.27, bob: [0, -1, 0, 1], lean: 30, hipYaw: 6, hipRoll: 2, spineYaw: 6, armSwing: 10, elbow: [70, 85], width: 0.03, push: 22, headPitch: 6 };

// ------------------------------------------------------------------ states

function idleKeys(preset: RigPreset, d: Dims, weapon: WeaponId | null): PosedKey[] {
  const keys: PosedKey[] = [];
  // Breathing: the pelvis sinks a texel on the exhale; the chest, shoulders and hands lead it by a key.
  const bob = [0, 0, -1, -1];
  const breath = [0, 1, 0.6, -0.4];
  for (let k = 0; k < 4; k++) {
    const p = new Poser(preset);
    const b = breath[k];
    p.set('Hips', rx(1));
    torso(p, -1.5 - 2.5 * b, weapon ? -6 : 0, 0);
    head(p, 2 + 1.5 * b, weapon ? 5 : 0);
    stand(p, d, -1 + bob[k], { z: weapon ? 0.06 : 0.02, x: 0.02, yaw: 12 }, { z: weapon ? -0.08 : -0.02, x: 0.02, yaw: -14 });
    armFK(p, 'Left', -4 - 3 * b, 3 + 3.5 * b, 14 + 5 * b, -8);
    armFK(p, 'Right', -2 + 3 * b, 3 + 3.5 * b, 12 + 5 * b, -8);
    const g = weapon ? carry(weapon, 0.012 * b, 0.02 * b) : null;
    if (g) hold(p, d, g);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: true, contact_r: true }));
  }
  return keys;
}

const HOBBLE: Gait = { stride: 0.13, lift: 0.07, stance: 0.66, drop: 0.05, bob: [0, -1, 0, 0, -1, -2, -1, 0], lean: 13, hipYaw: 4, hipRoll: 2, spineYaw: 3, armSwing: 8, elbow: [20, 30], width: 0.015, push: 18, headPitch: 9 };

function hobbleKeys(preset: RigPreset, d: Dims): PosedKey[] {
  // A limp on the right leg: the good left leg carries long stances, the right barely leaves
  // the ground and is hurried through its short stance while the left hand holds the ribs.
  const g = HOBBLE;
  const keys: PosedKey[] = [];
  for (let k = 0; k < 8; k++) {
    const ph = k / 8;
    const c = cos(TAU * ph);
    const s = sin(TAU * ph);
    const p = new Poser(preset);
    const l = gaitFoot(g, ph);
    const r = gaitFoot({ ...g, stance: 0.5, push: 8 }, (ph + 0.58) % 1, 0.6, 0.025);
    // The trunk tips over the bad leg while it bears weight.
    const sag = r.contact ? 5 : -2;
    p.set('Hips', qChain(ry(-g.hipYaw * c), rz(-sag * 0.5), rx(g.lean * 0.3)));
    torso(p, g.lean * 0.7, 6, -sag);
    head(p, g.headPitch, -4, sag * 0.5);
    stand(p, d, -tex(d, g.drop) + g.bob[k], l, { ...r, yaw: -16 });
    // Left hand pressed to the right ribs.
    p.armIK('Left', at(p, d, [-0.1, 1.13 + 0.01 * s, 0.17]), [0.9, -0.5, -0.2]);
    p.set('LeftHand', qChain(rx(20), rz(-25)));
    armFK(p, 'Right', -6 + 6 * c, 9, 24 + 5 * s, -6);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: l.contact, contact_r: r.contact }));
  }
  return keys;
}

function crouchIdleKeys(preset: RigPreset, d: Dims): PosedKey[] {
  const keys: PosedKey[] = [];
  const bob = [0, 0, -1, -1];
  const breath = [0, 1, 0.5, -0.5];
  for (let k = 0; k < 4; k++) {
    const p = new Poser(preset);
    const b = breath[k];
    p.set('Hips', rx(16));
    torso(p, 26 - 3 * b, -8, 0);
    head(p, -26 + 2 * b, 8);
    stand(p, d, -tex(d, 0.3) + bob[k], { z: 0.12, x: 0.04, yaw: 10 }, { z: -0.14, x: 0.04, pitch: 34, yaw: -18 });
    armFK(p, 'Left', 30 + 3 * b, 8 + 3 * b, 82 + 4 * b, -10);
    armFK(p, 'Right', 12 - 3 * b, 10 + 3 * b, 70 - 4 * b, -10);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: true, contact_r: true }));
  }
  return keys;
}

function proneWakeKeys(preset: RigPreset, d: Dims): PosedKey[] {
  const keys: PosedKey[] = [];
  const k = d.k;
  const hipDown = (h: number): number => -Math.floor((d.hipY - h * k) / d.mpt + 0.5);
  const back: Vec3 = [0, -1, 0.25];
  // 0: face down on the ground, arms folded by the shoulders.
  {
    const p = new Poser(preset);
    p.setRootTexels([0, hipDown(0.125), -2]);
    p.set('Hips', rx(88));
    torso(p, 2);
    head(p, -8, 55);
    for (const s of ['Left', 'Right'] as Side[]) {
      p.set(`${s}UpperLeg`, qChain(rz(sgn(s) * 5), rx(2)));
      p.set(`${s}LowerLeg`, rx(-4));
      p.set(`${s}Foot`, rx(-58));
      p.armIK(s, at(p, d, [sgn(s) * 0.27, 0.06 - p.root[1] / k, 0.5 - p.root[2] / k + 0.0]), [sgn(s) * 1, 0.3, -0.4]);
      p.set(`${s}Hand`, rx(-30));
    }
    keys.push(p.key({ contact_l: false, contact_r: false }));
  }
  // 1: the hands push, the chest and head come off the ground.
  {
    const p = new Poser(preset);
    p.setRootTexels([0, hipDown(0.14), -2]);
    p.set('Hips', rx(80));
    torso(p, -34);
    head(p, -30, 20);
    for (const s of ['Left', 'Right'] as Side[]) {
      p.set(`${s}UpperLeg`, qChain(rz(sgn(s) * 6), rx(-6)));
      p.set(`${s}LowerLeg`, rx(-6));
      p.set(`${s}Foot`, rx(-50));
      p.armIK(s, at(p, d, [sgn(s) * 0.24, 0.05 - p.root[1] / k, 0.52 - p.root[2] / k]), [sgn(s) * 1, 0.2, -0.6]);
      p.set(`${s}Hand`, rx(-60));
    }
    keys.push(p.key({ contact_l: false, contact_r: false }));
  }
  // 2: hands and knees.
  {
    const p = new Poser(preset);
    p.setRootTexels([0, hipDown(0.5), -5]);
    p.set('Hips', rx(70));
    torso(p, -8);
    head(p, -38, -10);
    for (const s of ['Left', 'Right'] as Side[]) {
      const hip = p.wpos(`${s}UpperLeg`);
      p.legIK(s, [hip[0] + sgn(s) * 0.02 * k, d.ankleY * 0.7, hip[2] - 0.5 * k], { pole: [0, -1, 0.5], pitch_deg: 150, toes_flat: false });
      p.armIK(s, at(p, d, [sgn(s) * 0.2, 0.05 - p.root[1] / k, 0.42 - p.root[2] / k + (s === 'Left' ? 0.04 : -0.02)]), [sgn(s) * 0.4, 0.2, -1]);
      p.set(`${s}Hand`, rx(-75));
    }
    keys.push(p.key({ contact_l: false, contact_r: false }));
  }
  // 3: one knee down, the left foot planted, a hand on the thigh.
  {
    const p = new Poser(preset);
    p.setRootTexels([0, hipDown(0.52), -2]);
    p.set('Hips', qChain(ry(-8), rx(22)));
    torso(p, 20, 6);
    head(p, -14, 0);
    const hipR = p.wpos('RightUpperLeg');
    plantFoot(p, d, 'Left', { z: 0.3, x: 0.03, yaw: 8 });
    p.legIK('Right', [hipR[0], d.ankleY * 0.7, hipR[2] - 0.46 * k], { pole: back, pitch_deg: 140, toes_flat: false });
    p.armIK('Left', vAddK(p.wpos('LeftLowerLeg'), [0.02, 0.07, 0.03], k), [1, -0.3, -0.5]);
    armFK(p, 'Right', 14, 10, 30, -8);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: true, contact_r: false }));
  }
  // 4: pushing up through a deep crouch.
  {
    const p = new Poser(preset);
    p.set('Hips', rx(24));
    torso(p, 30, 4);
    head(p, -18, 0);
    stand(p, d, -tex(d, 0.26), { z: 0.16, x: 0.03, yaw: 8 }, { z: -0.12, x: 0.03, pitch: 30, yaw: -14 });
    armFK(p, 'Left', 26, 8, 48, -8);
    armFK(p, 'Right', -8, 10, 36, -8);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: true, contact_r: true }));
  }
  // 5: on his feet, still bowed.
  {
    const p = new Poser(preset);
    p.set('Hips', rx(5));
    torso(p, 9, 0);
    head(p, 6, 0);
    stand(p, d, -2, { z: 0.05, x: 0.02, yaw: 10 }, { z: -0.05, x: 0.02, yaw: -12 });
    armFK(p, 'Left', 2, 5, 18, -8);
    armFK(p, 'Right', -3, 6, 16, -8);
    p.coupleClavicles();
    keys.push(p.key({ contact_l: true, contact_r: true }));
  }
  return keys;
}

function vAddK(a: Vec3, b: Vec3, k: number): Vec3 {
  return [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
}

/** Blade growth per key of the manifest clip: a spark in the fist grows into the whole weapon. */
export const MANIFEST_SCALE = [0.06, 0.18, 0.38, 0.62, 0.85, 1, 1, 1];

function manifestKeys(preset: RigPreset, d: Dims, weapon: WeaponId): PosedKey[] {
  const keys: PosedKey[] = [];
  const rest = carry(weapon, 0, 0);
  // The fist is already raised beside the head when the light appears: only above the shoulder
  // line, and off every camera axis, is the first spark visible from all 8 directions. The
  // light grows out of the fist, then the weapon settles into the carry.
  const wrists: Vec3[] = [
    [-0.16, 1.62, 0.38],
    [-0.2, 1.68, 0.36],
    [-0.24, 1.7, 0.33],
    [-0.27, 1.68, 0.28],
    [-0.29, 1.63, 0.23],
    [-0.28, 1.58, 0.2],
    [-0.27, 1.25, 0.2],
    rest ? rest.wrist : [-0.27, 1.02, 0.14],
  ];
  const up: Vec3 = weapon === 'war_javelin' ? [0, 1, 0.05] : [-0.1, 0.8, -0.59];
  const dirs: Vec3[] = [[0, 1, 0.1], [0, 1, 0.05], [-0.03, 1, -0.1], [-0.06, 0.92, -0.35], up, up, weapon === 'war_javelin' ? [0, 0.5, 0.86] : [-0.2, 0.1, 0.97], rest ? rest.dir : [0, -0.7, 0.7]];
  const lookUp = [2, -6, -14, -20, -22, -20, -8, 0];
  const bob = [0, 0, -1, -1, 0, 1, 0, -1];
  for (let k = 0; k < 8; k++) {
    const p = new Poser(preset);
    p.set('Hips', rx(-1));
    torso(p, -2 + lookUp[k] * 0.35, -10 - lookUp[k] * 0.3, 0);
    head(p, lookUp[k], 14);
    stand(p, d, -2 + bob[k], { z: 0.1, x: 0.04, yaw: 14 }, { z: -0.12, x: 0.05, yaw: -20 });
    armFK(p, 'Left', -10 + lookUp[k] * 0.4, 12 - lookUp[k] * 0.5, 22, -8);
    if (weapon === 'halo_ball_chain') {
      // The halo is called down with both hands raised.
      const w = wrists[k];
      p.armIK('Right', at(p, d, w));
      p.armIK('Left', at(p, d, [-w[0], w[1] - 0.06, w[2]]));
    } else {
      const g: Grip = { wrist: wrists[k], dir: dirs[k], flat: [1, 0.1, 0.2] };
      if (weapon === 'twin_blades') g.left = { wrist: [-wrists[k][0], wrists[k][1] - 0.04, wrists[k][2]], dir: mirrorX(dirs[k]), flat: [-1, 0.1, 0.2] };
      hold(p, d, g);
    }
    p.coupleClavicles();
    keys.push(p.key({ contact_l: true, contact_r: true }));
  }
  return keys;
}

interface SlashKey {
  wrist: Vec3;
  /** Blade angle in the slash plane, degrees from its up vector toward forward. */
  alpha: number;
  twist: number;
  fold: number;
  root: [number, number, number];
  smear?: boolean;
  hit?: boolean;
  two?: boolean;
}

function slashKeys(preset: RigPreset, d: Dims, weapon: WeaponId, thrustYawDeg: number): PosedKey[] {
  const keys: PosedKey[] = [];
  // A diagonal cut from high on the right to low on the left: the blade never stands
  // vertical, so its arc stays inside the 160 cell and reads from all 8 directions.
  const V = vNormalize([-0.5, 0.85, 0]);
  const F: Vec3 = [0, 0, 1];
  const N = vNormalize([0.85, 0.5, 0]);
  const rest = carry(weapon, 0, 0);
  const plan: SlashKey[] = [
    { wrist: [-0.2, 1.2, 0.25], alpha: 30, twist: -6, fold: 0, root: [0, -2, 0], two: true },
    { wrist: [-0.25, 1.5, 0.05], alpha: -25, twist: -18, fold: -6, root: [0, -1, -1], two: true },
    { wrist: [-0.28, 1.6, -0.08], alpha: -60, twist: -26, fold: -10, root: [0, -1, -1], two: true },
    { wrist: [-0.2, 1.55, 0.3], alpha: 35, twist: -4, fold: 6, root: [0, -2, 1], smear: true, two: true },
    { wrist: [-0.05, 1.2, 0.55], alpha: 100, twist: 16, fold: 22, root: [0, -4, 2], smear: true, hit: true, two: true },
    { wrist: [0.1, 0.95, 0.5], alpha: 140, twist: 24, fold: 28, root: [0, -5, 2], smear: true, two: true },
    { wrist: [0.0, 1.0, 0.42], alpha: 120, twist: 14, fold: 16, root: [0, -3, 1], two: true },
    { wrist: rest ? rest.wrist : [-0.25, 1.0, 0.12], alpha: 0, twist: -4, fold: 2, root: [0, -2, 0] },
  ];
  plan.forEach((s, k) => {
    const p = new Poser(preset);
    p.set('Hips', qChain(ry(s.twist * 0.35), rx(s.fold * 0.3)));
    torso(p, s.fold * 0.7, s.twist * 0.65, 0);
    head(p, -s.fold * 0.6, -s.twist * 0.6);
    stand(p, d, s.root[1], { z: 0.2, x: 0.04, yaw: 12 }, { z: -0.2, x: 0.05, pitch: s.fold > 10 ? 26 : 0, yaw: -22 }, s.root[0], s.root[2]);
    const a = s.alpha * DEG2RAD;
    const dir: Vec3 = k === plan.length - 1 && rest ? rest.dir : [V[0] * cos(a) + F[0] * sin(a), V[1] * cos(a) + F[1] * sin(a), V[2] * cos(a) + F[2] * sin(a)];
    if (weapon === 'halo_ball_chain') {
      // The halo is thrown with a two-handed cast along the same diagonal.
      p.armIK('Right', at(p, d, s.wrist));
      p.armIK('Left', at(p, d, [s.wrist[0] + 0.3, s.wrist[1] - 0.12, s.wrist[2]]));
    } else if (weapon === 'twin_blades') {
      hold(p, d, { wrist: s.wrist, dir, flat: N, left: { wrist: [-s.wrist[0] + 0.1, s.wrist[1] - 0.15, s.wrist[2] * 0.8 + 0.1], dir: [-dir[0], dir[1] * 0.6 - 0.3, Math.abs(dir[2]) * 0.6 + 0.5], flat: mirrorX(N) } });
    } else if (weapon === 'war_javelin') {
      // An overhand thrust along the cut instead of a swing: the shaft stays near level.
      const yaw = thrustYawDeg * DEG2RAD;
      const thrust: Vec3 = [sin(yaw), -0.12 + 0.2 * cos(a), cos(yaw)];
      hold(p, d, { wrist: [s.wrist[0], Math.min(s.wrist[1], 1.5), s.wrist[2] * 1.2 - 0.1], dir: k === plan.length - 1 && rest ? rest.dir : thrust, flat: [1, 0, 0] });
      armFK(p, 'Left', 50 - s.fold, 14, 30, -8);
    } else {
      hold(p, d, { wrist: s.wrist, dir, flat: N, left: s.two ? 'grip' : undefined });
      if (!s.two) armFK(p, 'Left', -4, 6, 16, -8);
    }
    p.coupleClavicles();
    const flags: Partial<KeyFlags> = { contact_l: true, contact_r: true, smear: !!s.smear, hit: !!s.hit };
    keys.push(p.key(flags));
  });
  return keys;
}

// ------------------------------------------------------------------ entry

const GAITS: Partial<Record<GameplayState, Gait>> = { hobble: HOBBLE, crouch_creep: CREEP, walk_unarmed: WALK, walk_armed: WALK, run_armed: RUN };

/**
 * The procedural clip of one gameplay state on a preset. Armed states pose the hands for
 * `opts.weapon`; the halo also gets its damped conical counter-lean with pelvis and foot-IK
 * compensation. Pair the clip with `clipWeaponScale` when baking the manifest state.
 */
export function gameplayClip(state: GameplayState, opts: GameplayClipOptions): MotionClip {
  const { preset } = opts;
  const spec = STATE_SPECS[state];
  const d = dimsOf(preset);
  const weapon: WeaponId | null = spec.armed ? (opts.weapon ?? 'moon_greatsword') : null;
  let keys: PosedKey[];
  switch (state) {
    case 'prone_wake':
      keys = proneWakeKeys(preset, d);
      break;
    case 'idle_unarmed':
    case 'idle_armed':
      keys = idleKeys(preset, d, weapon);
      break;
    case 'hobble':
      keys = hobbleKeys(preset, d);
      break;
    case 'crouch_idle':
      keys = crouchIdleKeys(preset, d);
      break;
    case 'crouch_creep':
      keys = gaitKeys(preset, d, 8, CREEP, { free: () => true });
      break;
    case 'walk_unarmed':
      keys = gaitKeys(preset, d, 8, WALK, { free: () => true });
      break;
    case 'walk_armed':
    case 'run_armed': {
      const g = state === 'run_armed' ? RUN : WALK;
      const two = weapon === 'twin_blades';
      const halo = weapon === 'halo_ball_chain';
      keys = gaitKeys(preset, d, 8, g, {
        free: (s) => halo || (s === 'Left' && !two),
        after: (p, _k, c) => {
          const grip = carry(weapon!, (state === 'run_armed' ? 0.05 : 0.03) * c, 0);
          if (grip) hold(p, d, grip);
        },
      });
      break;
    }
    case 'sword_manifest':
      keys = manifestKeys(preset, d, weapon!);
      break;
    case 'crystal_slash':
      keys = slashKeys(preset, d, weapon!, opts.javelinThrustYawDeg ?? JAVELIN_THRUST_YAW_DEG);
      break;
  }
  if (keys.length !== spec.columns) throw new Error(`${state}: built ${keys.length} keys, the state table says ${spec.columns}`);
  // The speed the in-place cycle stands for: a planted foot covers one full stride per stance phase.
  const gait = GAITS[state];
  const speed = gait ? (2 * gait.stride * d.k * 1000) / (gait.stance * frameMs(spec.fps) * spec.columns) : 0;
  let clip = assembleClip(preset, { id: state, fps: spec.fps, periodic: spec.loop, cell: stateCell(preset, state), nominal_velocity: [0, 0, speed] }, keys);
  if (weapon === 'halo_ball_chain' && opts.counterLean !== false) clip = withHaloCounterLean(preset, clip, WEAPONS.halo_ball_chain({ scale: opts.weaponScale ?? d.k })[0]);
  return clip;
}

/**
 * Orbit reach of the halo through `crystal_slash`: the chain is gathered in on the wind-up,
 * lashed out to its widest on the hit key and reeled back. Smear keys are 3, 4 and 5.
 */
export const HALO_LASH_REACH: readonly number[] = [1, 0.8, 0.7, 1.9, 2.6, 2.2, 1.5, 1.1];

/**
 * Per-key weapon scale for a state: the manifest grows every weapon from a spark, and the
 * halo's slash lashes its orbit out (reach above 1). Everything else is full size.
 */
export function clipWeaponScale(state: GameplayState, weapon?: WeaponId): number[] | undefined {
  if (state === 'sword_manifest') return [...MANIFEST_SCALE];
  if (state === 'crystal_slash' && weapon === 'halo_ball_chain') return [...HALO_LASH_REACH];
  return undefined;
}

/** Size of a preset against adult Capsule Man (leg length ratio); the default weapon scale. */
export function presetScale(preset: RigPreset): number {
  return dimsOf(preset).k;
}

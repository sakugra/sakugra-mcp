/**
 * The 24-pose torture suite for gate 4: every extreme the cast is expected to reach
 * (150-degree overhead greatsword and javelin coils, deep squats, crossed wrists, full
 * forearm pronation, spine twists) plus combinations. Each pose must keep every loft span
 * at or above 85% of its rest width.
 */
import type { MotionClip, Quat, RigPreset } from '@sakugra/contracts';
import { qChain, rx, ry, rz } from './mathx.ts';
import { Poser, assembleClip, type PosedKey, type Side } from './pose.ts';

const sgn = (s: Side): number => (s === 'Left' ? 1 : -1);
/** Shoulder: forward swing, abduction away from the body, twist about the upper arm. */
const arm = (p: Poser, s: Side, swing: number, abduct: number, twist = 0): Poser => p.set(`${s}UpperArm`, qChain(rz(sgn(s) * abduct), rx(swing), ry(twist)));
const elbow = (p: Poser, s: Side, bend: number, pronate = 0): Poser => p.set(`${s}LowerArm`, qChain(rx(bend), ry(pronate)));
const hip = (p: Poser, s: Side, swing: number, abduct = 0, twist = 0): Poser => p.set(`${s}UpperLeg`, qChain(rz(sgn(s) * abduct), rx(swing), ry(twist)));
const knee = (p: Poser, s: Side, bend: number): Poser => p.set(`${s}LowerLeg`, rx(-bend));
const spine = (p: Poser, q: Quat): Poser => p.set('Spine', q).set('Chest', q).set('UpperChest', q);
const both = (f: (s: Side) => void): void => {
  f('Left');
  f('Right');
};

export interface TorturePose {
  id: string;
  pose: (p: Poser) => void;
}

export const TORTURE_POSES: TorturePose[] = [
  { id: 'arms_overhead_170', pose: (p) => both((s) => arm(p, s, 170, 0)) },
  {
    id: 'deep_squat',
    pose: (p) => {
      p.set('Hips', rx(20));
      both((s) => {
        hip(p, s, 110, 12);
        knee(p, s, 140);
        p.set(`${s}Foot`, rx(25));
      });
    },
  },
  { id: 't_pose', pose: (p) => both((s) => arm(p, s, 0, 90)) },
  {
    id: 'lunge',
    pose: (p) => {
      hip(p, 'Left', 85);
      knee(p, 'Left', 95);
      hip(p, 'Right', -45);
      knee(p, 'Right', 20);
      p.set('RightFoot', rx(-40)).set('RightToes', rx(45));
    },
  },
  { id: 'arms_forward_90', pose: (p) => both((s) => arm(p, s, 90, 0)) },
  { id: 'high_kick_110', pose: (p) => void (hip(p, 'Right', 110), knee(p, 'Right', 10), p.set('RightFoot', rx(-35))) },
  { id: 'arms_back_60', pose: (p) => both((s) => arm(p, s, -60, 10)) },
  { id: 'kneel', pose: (p) => void (hip(p, 'Left', 90), knee(p, 'Left', 90), hip(p, 'Right', 0), knee(p, 'Right', 130), p.set('RightFoot', rx(-45))) },
  { id: 'elbows_150', pose: (p) => both((s) => elbow(p, s, 150)) },
  { id: 'side_split_70', pose: (p) => both((s) => hip(p, s, 0, 70, 20)) },
  { id: 'elbows_90_pronate_90', pose: (p) => both((s) => elbow(p, s, 90, 90)) },
  { id: 'spine_twist_60', pose: (p) => void (spine(p, ry(20)), p.set('Neck', ry(20))) },
  { id: 'elbows_45_supinate_90', pose: (p) => both((s) => elbow(p, s, 45, -90)) },
  { id: 'spine_fold_75', pose: (p) => spine(p, rx(25)) },
  {
    id: 'greatsword_coil_150',
    pose: (p) => {
      spine(p, qChain(ry(-12), rx(-6)));
      arm(p, 'Right', 150, 20, 40);
      elbow(p, 'Right', 110, 30);
      arm(p, 'Left', 140, -10, -30);
      elbow(p, 'Left', 100);
      p.set('RightHand', rx(-50)).set('LeftHand', rx(-40));
    },
  },
  { id: 'spine_arch_60', pose: (p) => spine(p, rx(-20)) },
  {
    id: 'javelin_coil',
    pose: (p) => {
      spine(p, qChain(ry(-15), rz(4)));
      arm(p, 'Right', -30, 110, -80);
      elbow(p, 'Right', 100, -60);
      arm(p, 'Left', 80, 20);
      elbow(p, 'Left', 20);
      p.set('RightHand', qChain(rx(30), rz(20)));
    },
  },
  { id: 'spine_side_60', pose: (p) => spine(p, rz(20)) },
  {
    id: 'crossed_wrists_x',
    pose: (p) => {
      both((s) => {
        arm(p, s, 55, -35, 30);
        elbow(p, s, 95, 60);
        p.set(`${s}Hand`, qChain(rx(-30), rz(sgn(s) * 25)));
      });
    },
  },
  { id: 'head_turn_85', pose: (p) => void p.set('Neck', ry(40)).set('Head', ry(45)) },
  { id: 'feet_pointed_toes_flexed', pose: (p) => both((s) => void p.set(`${s}Foot`, rx(-50)).set(`${s}Toes`, rx(50))) },
  { id: 'head_tilt_nod', pose: (p) => void p.set('Neck', qChain(rx(30), rz(15))).set('Head', qChain(rx(35), rz(-20), ry(-30))) },
  { id: 'feet_flexed_wrists_bent', pose: (p) => both((s) => void p.set(`${s}Foot`, rx(40)).set(`${s}Hand`, qChain(rx(80), ry(20)))) },
  {
    id: 'everything_at_once',
    pose: (p) => {
      p.set('Hips', qChain(ry(25), rx(15)));
      spine(p, qChain(ry(-18), rx(12), rz(8)));
      p.set('Neck', qChain(ry(30), rx(-15))).set('Head', qChain(ry(35), rz(12)));
      arm(p, 'Right', 160, 25, 80);
      elbow(p, 'Right', 140, 85);
      arm(p, 'Left', -50, 70, -85);
      elbow(p, 'Left', 120, -80);
      hip(p, 'Left', 100, 20, 30);
      knee(p, 'Left', 145);
      hip(p, 'Right', -40, 15, -30);
      knee(p, 'Right', 60);
      p.set('LeftFoot', rx(35)).set('RightFoot', rx(-45)).set('RightToes', rx(45)).set('LeftHand', rx(-70)).set('RightHand', qChain(rx(60), rz(-25)));
    },
  },
];

/** The torture poses as one non-looping clip (one key per pose), with the clavicle coupling applied. */
export function tortureClip(preset: RigPreset): MotionClip {
  const keys: PosedKey[] = TORTURE_POSES.map((t) => {
    const p = new Poser(preset);
    t.pose(p);
    p.coupleClavicles();
    return p.key({ contact_l: true, contact_r: true });
  });
  return assembleClip(preset, { id: 'torture', fps: 10, periodic: false, cell: [160, 160] }, keys);
}

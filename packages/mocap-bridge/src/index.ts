/**
 * mocap-bridge, Phase 0.5 scope: a synthetic dense walk track reduced to four cyclic keys
 * with exact T/2 gait symmetry, integer root texels and contact flags. The landmark
 * parsers, zero-phase filter, rig fit, SO(3) cartoon filter and DP key picker are Phase 1.
 */
import { BASE_TICK_MS, MotionClip, TAU, assertValid, cos, qFromAxisAngle, qMakeContinuous, qMul, sin, type Quat } from '@sakugra/contracts';

export interface DenseTrack {
  tick_ms: number;
  period_ms: number;
  /** Joint angle channels in radians, one sample per tick. */
  channels: Record<string, Float64Array>;
}

const CHANNELS = ['hip_l', 'hip_r', 'knee_l', 'knee_r', 'shoulder_l', 'shoulder_r', 'elbow_l', 'elbow_r', 'spine_twist', 'spine_lean', 'head_twist'] as const;

/** Synthetic dense walk: the stand-in for a filtered, rig-fitted capture. */
export function synthWalkDense(period_ms = 600): DenseTrack {
  const n = period_ms / BASE_TICK_MS;
  const ch: Record<string, Float64Array> = {};
  for (const c of CHANNELS) ch[c] = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const ph = (TAU * i) / n;
    const c = cos(ph);
    const s = sin(ph);
    ch.hip_l[i] = 0.5 * c;
    ch.hip_r[i] = -0.5 * c;
    ch.knee_l[i] = -(0.12 + 0.75 * Math.max(0, -s));
    ch.knee_r[i] = -(0.12 + 0.75 * Math.max(0, s));
    ch.shoulder_l[i] = -0.45 * c;
    ch.shoulder_r[i] = 0.3 * c - 0.25;
    ch.elbow_l[i] = 0.25 + 0.15 * Math.max(0, -c);
    ch.elbow_r[i] = 0.55;
    ch.spine_twist[i] = 0.16 * c;
    ch.spine_lean[i] = 0.06;
    ch.head_twist[i] = -0.1 * c;
  }
  return { tick_ms: BASE_TICK_MS, period_ms, channels: ch };
}

/** Uniform key picker with exact half-cycle symmetry (key k and key k + K/2 are T/2 apart). */
export function pickKeysUniform(dense: DenseTrack, keys: number): number[] {
  const n = dense.period_ms / dense.tick_ms;
  if (keys % 2 !== 0 || n % keys !== 0) throw new Error('pickKeysUniform: keys must be even and divide the tick count');
  return Array.from({ length: keys }, (_, k) => (k * n) / keys);
}

export interface ClipOptions {
  id: string;
  cell: [number, number];
  metres_per_texel: number;
  nominal_velocity: [number, number, number];
  leg: { upper: number; lower: number; hip_height: number };
}

export const WALK_BONES = ['Spine', 'Head', 'LeftUpperArm', 'LeftLowerArm', 'RightUpperArm', 'RightLowerArm', 'LeftUpperLeg', 'LeftLowerLeg', 'RightUpperLeg', 'RightLowerLeg'];

/** Turn picked dense samples into a MotionClip: quaternions, planted-foot root texels, contact flags. */
export function denseToClip(dense: DenseTrack, keyTicks: number[], o: ClipOptions): MotionClip {
  const X: [number, number, number] = [1, 0, 0];
  const Y: [number, number, number] = [0, 1, 0];
  const c = dense.channels;
  const rows = keyTicks.map((i): Quat[] => [
    qMul(qFromAxisAngle(Y, c.spine_twist[i]), qFromAxisAngle(X, c.spine_lean[i])),
    qFromAxisAngle(Y, c.head_twist[i]),
    qFromAxisAngle(X, c.shoulder_l[i]),
    qFromAxisAngle(X, c.elbow_l[i]),
    qFromAxisAngle(X, c.shoulder_r[i]),
    qFromAxisAngle(X, c.elbow_r[i]),
    qFromAxisAngle(X, c.hip_l[i]),
    qFromAxisAngle(X, c.knee_l[i]),
    qFromAxisAngle(X, c.hip_r[i]),
    qFromAxisAngle(X, c.knee_r[i]),
  ]);
  const perBone = WALK_BONES.map((_, b) => qMakeContinuous(rows.map((r) => r[b])));
  const footY = (hip: number, knee: number): number => o.leg.hip_height - o.leg.upper * cos(hip) - o.leg.lower * cos(hip + knee);
  const clip: MotionClip = {
    id: o.id,
    fps: 1000 / (dense.period_ms / keyTicks.length),
    base_tick_ms: dense.tick_ms,
    periodic: true,
    period_ms: dense.period_ms,
    nominal_velocity: o.nominal_velocity,
    view_bias: 0,
    cell: o.cell,
    bones: WALK_BONES,
    keys: keyTicks.map((i, k) => {
      const yl = footY(c.hip_l[i], c.knee_l[i]);
      const yr = footY(c.hip_r[i], c.knee_r[i]);
      const low = Math.min(yl, yr);
      return {
        t_ms: i * dense.tick_ms,
        rel_duration: 1,
        root_texels: [0, -Math.floor(low / o.metres_per_texel + 0.5), 0] as [number, number, number],
        rot: perBone.map((b) => b[k]),
        flags: { contact_l: yl - low < 0.02, contact_r: yr - low < 0.02, hit: false, smear: false },
      };
    }),
  };
  assertValid(MotionClip, clip, o.id);
  return clip;
}

// ------------------------------------------------------------------ Phase 1
// Everything above is the Phase 0.5 tracer path and keeps its exact behaviour.
export * from './math3.ts';
export * from './skeleton.ts';
export * from './landmarks.ts';
export * from './ik.ts';
export * from './synth.ts';
export * from './filter.ts';
export * from './solver.ts';
export * from './contacts.ts';
export * from './cartoon.ts';
export * from './keys.ts';
export * from './spring.ts';
export * from './timing.ts';
export * from './pipeline.ts';
export * from './parsers.ts';
export * from './vmc.ts';
export * from './benchmark.ts';
export * from './mediapipe.ts';
export * from './audioBreakcore.ts';
export * from './depthAtlas.ts';
export * from './humanoidRetarget.ts';
export * from './turntableBake.ts';

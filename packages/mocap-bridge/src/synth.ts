/**
 * Synthetic ground truth: a posed humanoid with known joint angles, projected to the
 * MediaPipe 33-landmark layout, with controllable noise.
 *
 * There is no recorded footage on the build machine, so this generator is the test bed for
 * the whole pipeline. It is deliberately independent of the solver: truth is a set of pose
 * rotations per bone, the landmarks are forward kinematics of those rotations through a
 * fixed landmark model, and the capture is a weak-perspective camera plus noise.
 */
import {
  DEG2RAD, PI, SQRT1_2, SkeletonSpec, TAU, Xoshiro128, assertValid, cameraBasis, cos, exp, mod, qConj, qFromAxisAngle, qFromTo, qMul, qRotate, sin, standardCamera, vAdd, vDot, vNormalize,
  type Quat, type Vec3,
} from '@sakugra/contracts';
import { findLimbs, solveTwoBone, type IkLimits, type Limb } from './ik.ts';
import { LANDMARKS_FORMAT, LANDMARKS_VERSION, LM, N_POSE, POSE_STRIDE, type LandmarkFrame, type LandmarkTrack } from './landmarks.ts';
import { gauss } from './math3.ts';
import { analyzeSkeleton, fk, poseFromWorld, type Posed, type SkelInfo } from './skeleton.ts';

const I: Quat = [0, 0, 0, 1];
const DOWN: Quat = [0, 0, 1, 0];
const X: Vec3 = [1, 0, 0];
const Y: Vec3 = [0, 1, 0];
const Z: Vec3 = [0, 0, 1];

/** Actor proportions (metres at scale 1): a 1.75 m adult. */
export const ACTOR = { hip: 0.93, upper_leg: 0.44, lower_leg: 0.42, ankle: 0.07, upper_arm: 0.28, lower_arm: 0.26, hip_half: 0.09 };

/**
 * The mocap actor: a full Godot SkeletonProfileHumanoid skeleton (23 bones) in an arms-down
 * rest stance. It stands in for the filmed person; the pipeline retargets it onto whatever
 * SkeletonSpec the rig uses.
 */
export function actorSkeleton(scale = 1): SkeletonSpec {
  const s = scale;
  const A = ACTOR;
  const footDirLocal = vNormalize([0, 0.05, 0.13]);
  const footLen = Math.sqrt(0.05 * 0.05 + 0.13 * 0.13) * s;
  const footRest = qFromTo(Y, footDirLocal);
  const footWorld = qMul(DOWN, footRest);
  const toesRest = qFromTo(Y, qRotate(qConj(footWorld), Z));
  const side = (name: 'Left' | 'Right', x: number): SkeletonSpec['bones'] => {
    const rz: Quat = [0, 0, -x * SQRT1_2, SQRT1_2];
    return [
      { name: `${name}Shoulder`, parent: 'UpperChest', rest_pos: [x * 0.02 * s, 0.11 * s, 0], rest_rot: rz, length: 0.15 * s },
      { name: `${name}UpperArm`, parent: `${name}Shoulder`, rest_pos: [0, 0.15 * s, 0], rest_rot: rz, length: A.upper_arm * s },
      { name: `${name}LowerArm`, parent: `${name}UpperArm`, rest_pos: [0, A.upper_arm * s, 0], rest_rot: I, length: A.lower_arm * s, limits: { swing_deg: 0, twist_deg: [-80, 80], hinge_deg: [5, 150] } },
      { name: `${name}Hand`, parent: `${name}LowerArm`, rest_pos: [0, A.lower_arm * s, 0], rest_rot: I, length: 0.09 * s },
      { name: `${name}UpperLeg`, parent: 'Hips', rest_pos: [x * A.hip_half * s, 0, 0], rest_rot: DOWN, length: A.upper_leg * s },
      { name: `${name}LowerLeg`, parent: `${name}UpperLeg`, rest_pos: [0, A.upper_leg * s, 0], rest_rot: I, length: A.lower_leg * s, limits: { swing_deg: 0, twist_deg: [-10, 10], hinge_deg: [5, 150] } },
      { name: `${name}Foot`, parent: `${name}LowerLeg`, rest_pos: [0, A.lower_leg * s, 0], rest_rot: footRest, length: footLen },
      { name: `${name}Toes`, parent: `${name}Foot`, rest_pos: [0, footLen, 0], rest_rot: toesRest, length: 0.06 * s },
    ];
  };
  const sk: SkeletonSpec = {
    id: 'mocap_actor',
    bones: [
      { name: 'Root', parent: null, rest_pos: [0, 0, 0], rest_rot: I, length: 0 },
      { name: 'Hips', parent: 'Root', rest_pos: [0, A.hip * s, 0], rest_rot: I, length: 0.1 * s },
      { name: 'Spine', parent: 'Hips', rest_pos: [0, 0.1 * s, 0], rest_rot: I, length: 0.12 * s },
      { name: 'Chest', parent: 'Spine', rest_pos: [0, 0.12 * s, 0], rest_rot: I, length: 0.14 * s },
      { name: 'UpperChest', parent: 'Chest', rest_pos: [0, 0.14 * s, 0], rest_rot: I, length: 0.14 * s },
      { name: 'Neck', parent: 'UpperChest', rest_pos: [0, 0.14 * s, 0], rest_rot: I, length: 0.09 * s },
      { name: 'Head', parent: 'Neck', rest_pos: [0, 0.09 * s, 0], rest_rot: I, length: 0.2 * s },
      ...side('Left', 1),
      ...side('Right', -1),
    ],
    sockets: [],
  };
  assertValid(SkeletonSpec, sk, 'mocap_actor');
  return sk;
}

/** Nose direction against the ear line in the neutral head, as the landmark model has it (radians, negative = nose below the ears). */
export const HEAD_FORWARD_PITCH = -0.09966865249116204; // atan2(-0.01, 0.10)

interface LandmarkSite {
  bone: number;
  local: Vec3;
}

/** Where each of the 33 pose landmarks sits on the actor (bone index + bone-local offset). */
export function landmarkModel(info: SkelInfo, scale = 1): LandmarkSite[] {
  const sites: LandmarkSite[] = new Array(N_POSE);
  const put = (lm: number, bone: string, off: Vec3): void => {
    const b = info.index[bone];
    sites[lm] = { bone: b, local: qRotate(qConj(info.restWorldRot[b]), [off[0] * scale, off[1] * scale, off[2] * scale]) };
  };
  put(LM.nose, 'Head', [0, 0.1, 0.1]);
  for (const [sd, x] of [['left', 1], ['right', -1]] as const) {
    const S = sd === 'left' ? 'Left' : 'Right';
    put(LM[`${sd}_eye_inner`], 'Head', [x * 0.015, 0.13, 0.085]);
    put(LM[`${sd}_eye`], 'Head', [x * 0.032, 0.13, 0.08]);
    put(LM[`${sd}_eye_outer`], 'Head', [x * 0.048, 0.128, 0.07]);
    put(LM[`${sd}_ear`], 'Head', [x * 0.075, 0.11, 0]);
    put(LM[`mouth_${sd}`], 'Head', [x * 0.025, 0.06, 0.085]);
    put(LM[`${sd}_shoulder`], `${S}UpperArm`, [0, 0, 0]);
    put(LM[`${sd}_elbow`], `${S}LowerArm`, [0, 0, 0]);
    put(LM[`${sd}_wrist`], `${S}Hand`, [0, 0, 0]);
    put(LM[`${sd}_pinky`], `${S}Hand`, [0, -0.075, -0.03]);
    put(LM[`${sd}_index`], `${S}Hand`, [0, -0.085, 0.025]);
    put(LM[`${sd}_thumb`], `${S}Hand`, [-x * 0.02, -0.04, 0.04]);
    put(LM[`${sd}_hip`], `${S}UpperLeg`, [0, 0, 0]);
    put(LM[`${sd}_knee`], `${S}LowerLeg`, [0, 0, 0]);
    put(LM[`${sd}_ankle`], `${S}Foot`, [0, 0, 0]);
    put(LM[`${sd}_heel`], `${S}Foot`, [0, -0.06, -0.05]);
    put(LM[`${sd}_foot_index`], `${S}Foot`, [0, -0.06, 0.18]);
  }
  return sites;
}

// ------------------------------------------------------------------ truth clips

export interface TruthSample {
  /** Parent-relative pose rotation per actor bone (skeleton order). */
  pose: Quat[];
  /** Root offset from the rest stance, metres (travel removed: the clip is in place). */
  root: Vec3;
  contact_l: boolean;
  contact_r: boolean;
}

export interface TruthClip {
  id: string;
  skeleton: SkeletonSpec;
  info: SkelInfo;
  scale: number;
  periodic: boolean;
  /** Loop period (periodic) or duration (one-shot), ms. */
  period_ms: number;
  /** Travel velocity the in-place clip stands for, m/s. */
  travel: Vec3;
  /** Known spring of the settle, when the clip has one. */
  spring?: { wn: number; zeta: number; from_ms: number };
  /** Events an ideal pipeline should recover, ms. */
  events: { strikes_l: number[]; strikes_r: number[]; anticipation_ms?: number; peak_speed_ms?: number };
  sample(t_ms: number): TruthSample;
}

const TRUTH_IK: IkLimits = { reach: 0.9995, hinge_deg: [0.5, 170] };

function limbOf(limbs: Limb[], id: Limb['id']): Limb {
  const l = limbs.find((x) => x.id === id);
  if (!l) throw new Error(`actor has no limb ${id}`);
  return l;
}

/** Poses both legs by IK onto ankle targets and fills the given pose table. */
function poseLegs(info: SkelInfo, limbs: Limb[], pose: Quat[], root: Vec3, targets: { l: Vec3; r: Vec3 }, footPitch: { l: number; r: number }): void {
  const base = fk(info, (b) => pose[b], root);
  const hips = info.index.Hips;
  for (const [id, key] of [['leg_l', 'l'], ['leg_r', 'r']] as const) {
    const limb = limbOf(limbs, id);
    const origin = base.pos[limb.upper];
    const hinge = qRotate(base.rot[hips], limb.hingeRest);
    const r = solveTwoBone(limb, origin, targets[key], hinge, TRUTH_IK);
    pose[limb.upper] = poseFromWorld(info, limb.upper, base.rot[info.parent[limb.upper]], r.upper);
    pose[limb.lower] = poseFromWorld(info, limb.lower, r.upper, r.lower);
    if (limb.end >= 0) {
      const want = qMul(qFromAxisAngle(X, footPitch[key]), info.restWorldRot[limb.end]);
      pose[limb.end] = poseFromWorld(info, limb.end, r.lower, want);
    }
  }
}

export interface WalkTruthOptions {
  period_ms?: number;
  /** Travel speed along +Z, m/s. */
  speed?: number;
  /** Stance share of the cycle (0.5..0.7). */
  duty?: number;
  /** Carry a weapon in the right hand (raised guard instead of a free swing). */
  armed?: boolean;
  scale?: number;
}

/** A walk cycle with exactly planted stance feet (in place: the planted foot moves at -speed). */
export function synthWalkTruth(o: WalkTruthOptions = {}): TruthClip {
  const T = o.period_ms ?? 600;
  const v = o.speed ?? 1.1;
  const beta = o.duty ?? 0.6;
  const scale = o.scale ?? 1;
  const skeleton = actorSkeleton(scale);
  const info = analyzeSkeleton(skeleton);
  const limbs = findLimbs(info);
  const S = (v * T) / 1000; // stride length, metres
  const half = (beta * S) / 2;
  const ankleY = ACTOR.ankle * scale;
  const footX = 0.07 * scale;
  const foot = (phase: number, x: number): { p: Vec3; pitch: number; contact: boolean } => {
    const ph = mod(phase, 1);
    if (ph < beta) return { p: [x, ankleY, half - S * ph], pitch: 0, contact: true };
    const u = (ph - beta) / (1 - beta);
    // Cubic Hermite from -half to +half whose end slopes equal the stance velocity (C1 foot path).
    const m = -(S * (1 - beta));
    const u2 = u * u, u3 = u2 * u;
    const z = (2 * u3 - 3 * u2 + 1) * -half + (u3 - 2 * u2 + u) * m + (-2 * u3 + 3 * u2) * half + (u3 - u2) * m;
    const sp = sin(PI * u);
    return { p: [x, ankleY + 0.1 * scale * sp * sp, z], pitch: 0.35 * sin(TAU * u) * sp, contact: false };
  };
  const sample = (t_ms: number): TruthSample => {
    const ph = mod(t_ms / T, 1);
    const c = cos(TAU * ph);
    const s = sin(TAU * (ph - 0.05));
    const pose: Quat[] = info.names.map(() => I);
    const set = (name: string, q: Quat): void => void (pose[info.index[name]] = q);
    const root: Vec3 = [0.015 * scale * s, (0.89 - 0.015 * cos(2 * TAU * ph) - ACTOR.hip) * scale, 0];
    set('Hips', qMul(qFromAxisAngle(Y, -0.1 * c), qFromAxisAngle(Z, 0.04 * s)));
    const seg = qMul(qMul(qFromAxisAngle(Y, 0.065 * c), qFromAxisAngle(Z, (-0.04 * s) / 3)), qFromAxisAngle(X, 0.02));
    set('Spine', seg);
    set('Chest', seg);
    set('UpperChest', seg);
    const neck = qMul(qFromAxisAngle(Y, -0.0475 * c), qFromAxisAngle(X, -0.03));
    set('Neck', neck);
    set('Head', neck);
    set('LeftUpperArm', qMul(qFromAxisAngle(Z, 0.1), qFromAxisAngle(X, -0.45 * c)));
    set('LeftLowerArm', qFromAxisAngle(X, 0.45 - 0.2 * c));
    if (o.armed) {
      set('RightUpperArm', qMul(qFromAxisAngle(Z, -0.12), qFromAxisAngle(X, 0.25 * c - 0.2)));
      set('RightLowerArm', qFromAxisAngle(X, 0.6));
    } else {
      set('RightUpperArm', qMul(qFromAxisAngle(Z, -0.1), qFromAxisAngle(X, 0.45 * c)));
      set('RightLowerArm', qFromAxisAngle(X, 0.45 + 0.2 * c));
    }
    const fl = foot(ph, footX);
    const fr = foot(ph + 0.5, -footX);
    poseLegs(info, limbs, pose, root, { l: fl.p, r: fr.p }, { l: fl.pitch, r: fr.pitch });
    return { pose, root, contact_l: fl.contact, contact_r: fr.contact };
  };
  return { id: 'synth_walk', skeleton, info, scale, periodic: true, period_ms: T, travel: [0, 0, v], events: { strikes_l: [0], strikes_r: [T / 2] }, sample };
}

export interface SlashTruthOptions {
  /** Anticipation length, ms. */
  windup_ms?: number;
  duration_ms?: number;
  wn?: number;
  zeta?: number;
  scale?: number;
}

/**
 * A one-shot overhead slash: wind-up to an extreme, then the arm is released as the step
 * response of an underdamped spring (known wn, zeta), so the swing, the overshoot and the
 * settle are one analytic curve. Both feet stay planted throughout.
 */
export function synthSlashTruth(o: SlashTruthOptions = {}): TruthClip {
  const t1 = o.windup_ms ?? 300;
  const dur = o.duration_ms ?? 900;
  const wn = o.wn ?? 18;
  const zeta = o.zeta ?? 0.35;
  const scale = o.scale ?? 1;
  const skeleton = actorSkeleton(scale);
  const info = analyzeSkeleton(skeleton);
  const limbs = findLimbs(info);
  const wd = wn * Math.sqrt(1 - zeta * zeta);
  /** 1 at the release, settling to 0 with overshoot. */
  const release = (tau_s: number): number => (tau_s <= 0 ? 1 : exp(-zeta * wn * tau_s) * (cos(wd * tau_s) + (zeta / Math.sqrt(1 - zeta * zeta)) * sin(wd * tau_s)));
  const ease = (u: number): number => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * u * (u * (6 * u - 15) + 10));
  const ankleY = ACTOR.ankle * scale;
  const sample = (t_ms: number): TruthSample => {
    const t = t_ms < 0 ? 0 : t_ms > dur ? dur : t_ms;
    const w = ease(t / t1); // wind-up progress
    const r = release((t - t1) / 1000); // 1 before and at the release
    const mix = (rest: number, top: number, end: number): number => (t <= t1 ? rest + (top - rest) * w : end + (top - end) * r);
    const pose: Quat[] = info.names.map(() => I);
    const set = (name: string, q: Quat): void => void (pose[info.index[name]] = q);
    const yaw = mix(0, -0.12, 0.09);
    const lean = mix(0.02, -0.02, 0.1);
    const seg = qMul(qFromAxisAngle(Y, yaw), qFromAxisAngle(X, lean));
    set('Spine', seg);
    set('Chest', seg);
    set('UpperChest', seg);
    const neck = qMul(qFromAxisAngle(Y, -1.5 * yaw), qFromAxisAngle(X, -1.2 * lean));
    set('Neck', neck);
    set('Head', neck);
    set('RightUpperArm', qMul(qFromAxisAngle(Z, -0.15), qFromAxisAngle(X, mix(0.4, 2.6, 0.5))));
    set('RightLowerArm', qFromAxisAngle(X, mix(0.6, 1.4, 0.5)));
    set('LeftUpperArm', qMul(qFromAxisAngle(Z, 0.2), qFromAxisAngle(X, mix(0.2, 0.5, -0.3))));
    set('LeftLowerArm', qFromAxisAngle(X, mix(0.7, 0.9, 0.5)));
    const root: Vec3 = [0, mix(-0.05, -0.03, -0.09) * scale, mix(0, -0.03, 0.05) * scale];
    poseLegs(info, limbs, pose, root, { l: [0.1 * scale, ankleY, 0.16 * scale], r: [-0.1 * scale, ankleY, -0.16 * scale] }, { l: 0, r: 0 });
    return { pose, root, contact_l: true, contact_r: true };
  };
  return { id: 'synth_slash', skeleton, info, scale, periodic: false, period_ms: dur, travel: [0, 0, 0], spring: { wn, zeta, from_ms: t1 }, events: { strikes_l: [], strikes_r: [], anticipation_ms: t1 }, sample };
}

/** World positions of the 33 landmarks and the posed joints at one instant. */
export function truthWorld(clip: TruthClip, t_ms: number, travel_m: Vec3 = [0, 0, 0]): { landmarks: Vec3[]; posed: Posed; sample: TruthSample } {
  const sample = clip.sample(t_ms);
  const posed = fk(clip.info, (b) => sample.pose[b], vAdd(sample.root, travel_m));
  const sites = landmarkModel(clip.info, clip.scale);
  return { landmarks: sites.map((s) => vAdd(posed.pos[s.bone], qRotate(posed.rot[s.bone], s.local))), posed, sample };
}

// ---------------------------------------------------------------------- capture

export interface NoiseSpec {
  seed: number;
  /** White image noise per axis, px. */
  white_px: number;
  /** Correlated (first-order autoregressive) image noise per axis, px, and its correlation time. */
  corr_px: number;
  corr_ms: number;
  /** Share of the correlated noise that a whole limb moves together (0..1). */
  limb_share: number;
  /** Depth noise against image-plane noise (MediaPipe's z is its noisiest axis). */
  z_factor: number;
  /** World-landmark noise per axis, metres. */
  world_m: number;
  /** Chance per landmark per frame that a dropout starts, and how many frames it lasts. */
  dropout_rate: number;
  dropout_frames: number;
  /** Chance per frame that a left/right swap of a limb pair starts, and how many frames it lasts. */
  swap_rate: number;
  swap_frames: number;
}

export const NO_NOISE: NoiseSpec = { seed: 1, white_px: 0, corr_px: 0, corr_ms: 200, limb_share: 0.5, z_factor: 3, world_m: 0, dropout_rate: 0, dropout_frames: 4, swap_rate: 0, swap_frames: 5 };

export interface CaptureOptions {
  fps?: number;
  /** Capture window, ms. Periodic clips repeat for as long as asked. */
  start_ms?: number;
  duration_ms?: number;
  image?: { width: number; height: number };
  /** Camera yaw around the subject (contracts `cameraBasis` yaw: 0 = front view). */
  view_yaw_deg?: number;
  px_per_metre?: number;
  /** 'in_place' keeps the subject centred; 'overground' lets it travel through the frame. */
  travel?: 'in_place' | 'overground';
  with_world?: boolean;
  noise?: Partial<NoiseSpec>;
}

/** Landmark groups that share correlated noise and that a swap exchanges. */
export const LIMB_GROUPS: Record<'arm_l' | 'arm_r' | 'leg_l' | 'leg_r', number[]> = {
  arm_l: [LM.left_elbow, LM.left_wrist, LM.left_pinky, LM.left_index, LM.left_thumb],
  arm_r: [LM.right_elbow, LM.right_wrist, LM.right_pinky, LM.right_index, LM.right_thumb],
  leg_l: [LM.left_knee, LM.left_ankle, LM.left_heel, LM.left_foot_index],
  leg_r: [LM.right_knee, LM.right_ankle, LM.right_heel, LM.right_foot_index],
};

/** Film a truth clip: weak-perspective camera, MediaPipe conventions, optional noise. */
export function captureLandmarks(clip: TruthClip, o: CaptureOptions = {}): LandmarkTrack {
  const fps = o.fps ?? 30;
  const start = o.start_ms ?? 0;
  const duration = o.duration_ms ?? clip.period_ms;
  const image = o.image ?? { width: 1280, height: 720 };
  const yaw = o.view_yaw_deg ?? 0;
  const k = o.px_per_metre ?? 300;
  const noise: NoiseSpec = { ...NO_NOISE, ...(o.noise ?? {}) };
  const rng = new Xoshiro128(noise.seed);
  // Camera basis for an arbitrary yaw (the 8 game directions come out exactly through cameraBasis).
  const cy = cos(yaw * DEG2RAD), sy = sin(yaw * DEG2RAD);
  const eighth = Math.round(yaw / 45);
  const basis = eighth * 45 === yaw ? cameraBasis(standardCamera(96), ((eighth % 8) + 8) % 8) : { right: [cy, 0, sy] as Vec3, up: [0, 1, 0] as Vec3, toward: [-sy, 0, cy] as Vec3 };
  const nFrames = Math.floor((duration * fps) / 1000 + 1e-9) + 1;
  const dt_ms = 1000 / fps;
  const rho = noise.corr_ms > 0 ? exp(-dt_ms / noise.corr_ms) : 0;
  const drive = Math.sqrt(1 - rho * rho);
  const corr = new Float64Array(N_POSE * 3);
  const groupNames = Object.keys(LIMB_GROUPS) as (keyof typeof LIMB_GROUPS)[];
  const groupCorr = new Float64Array(groupNames.length * 3);
  const groupOf = new Int32Array(N_POSE).fill(-1);
  groupNames.forEach((g, gi) => LIMB_GROUPS[g].forEach((lm) => (groupOf[lm] = gi)));
  const dropLeft = new Int32Array(N_POSE);
  const dropOffset = new Float64Array(N_POSE * 3);
  let swapArms = 0, swapLegs = 0;
  const frames: LandmarkFrame[] = [];
  const cx = image.width / 2;
  const cyPx = image.height * 0.9; // image row of the ground under the subject
  for (let f = 0; f < nFrames; f++) {
    const t_us = Math.round((f * 1000000) / fps);
    const t_ms = start + t_us / 1000;
    const travel: Vec3 = o.travel === 'overground' ? [(clip.travel[0] * (t_ms - start - duration / 2)) / 1000, (clip.travel[1] * (t_ms - start - duration / 2)) / 1000, (clip.travel[2] * (t_ms - start - duration / 2)) / 1000] : [0, 0, 0];
    const w = truthWorld(clip, t_ms, travel);
    const hipMid: Vec3 = [(w.landmarks[LM.left_hip][0] + w.landmarks[LM.right_hip][0]) / 2, (w.landmarks[LM.left_hip][1] + w.landmarks[LM.right_hip][1]) / 2, (w.landmarks[LM.left_hip][2] + w.landmarks[LM.right_hip][2]) / 2];
    const hipDepth = vDot(hipMid, basis.toward);
    // noise state advances in a fixed order: groups, then landmarks
    for (let i = 0; i < groupCorr.length; i++) groupCorr[i] = rho * groupCorr[i] + drive * gauss(rng);
    const pose: number[] = new Array(N_POSE * POSE_STRIDE);
    const world: number[] = new Array(N_POSE * 3);
    for (let lm = 0; lm < N_POSE; lm++) {
      const p = w.landmarks[lm];
      let x = cx + k * vDot(p, basis.right);
      let y = cyPx - k * vDot(p, basis.up);
      let z = -k * (vDot(p, basis.toward) - hipDepth);
      let vis = 0.99;
      for (let a = 0; a < 3; a++) corr[lm * 3 + a] = rho * corr[lm * 3 + a] + drive * gauss(rng);
      const g = groupOf[lm];
      const share = g >= 0 ? noise.limb_share : 0;
      const cn = (a: number): number => noise.corr_px * (Math.sqrt(1 - share) * corr[lm * 3 + a] + (g >= 0 ? Math.sqrt(share) * groupCorr[g * 3 + a] : 0));
      const wn0 = gauss(rng), wn1 = gauss(rng), wn2 = gauss(rng);
      x += cn(0) + noise.white_px * wn0;
      y += cn(1) + noise.white_px * wn1;
      z += noise.z_factor * (cn(2) + noise.white_px * wn2);
      // dropouts: the landmark keeps reporting, but far off and with low visibility
      const startDrop = rng.nextFloat() < noise.dropout_rate;
      const d0 = gauss(rng), d1 = gauss(rng), d2 = gauss(rng);
      if (dropLeft[lm] === 0 && startDrop && lm > 10) {
        dropLeft[lm] = noise.dropout_frames;
        dropOffset[lm * 3] = 40 * d0;
        dropOffset[lm * 3 + 1] = 40 * d1;
        dropOffset[lm * 3 + 2] = 80 * d2;
      }
      if (dropLeft[lm] > 0) {
        dropLeft[lm]--;
        x += dropOffset[lm * 3];
        y += dropOffset[lm * 3 + 1];
        z += dropOffset[lm * 3 + 2];
        vis = 0.08;
      }
      pose[lm * POSE_STRIDE] = x / image.width;
      pose[lm * POSE_STRIDE + 1] = y / image.height;
      pose[lm * POSE_STRIDE + 2] = z / image.width;
      pose[lm * POSE_STRIDE + 3] = vis;
      pose[lm * POSE_STRIDE + 4] = vis;
      const wx = gauss(rng), wy = gauss(rng), wz = gauss(rng);
      world[lm * 3] = vDot(p, basis.right) - vDot(hipMid, basis.right) + noise.world_m * wx + (vis < 0.5 ? dropOffset[lm * 3] / k : 0);
      world[lm * 3 + 1] = -(vDot(p, basis.up) - vDot(hipMid, basis.up)) + noise.world_m * wy + (vis < 0.5 ? dropOffset[lm * 3 + 1] / k : 0);
      world[lm * 3 + 2] = -(vDot(p, basis.toward) - hipDepth) + noise.z_factor * noise.world_m * wz + (vis < 0.5 ? dropOffset[lm * 3 + 2] / k : 0);
    }
    // limb swaps: MediaPipe sometimes hands the left limb's landmarks to the right and back
    const sa = rng.nextFloat(), sl = rng.nextFloat();
    if (swapArms === 0 && sa < noise.swap_rate) swapArms = noise.swap_frames;
    if (swapLegs === 0 && sl < noise.swap_rate) swapLegs = noise.swap_frames;
    const swapGroup = (a: number[], b: number[]): void => {
      for (let i = 0; i < a.length; i++) {
        for (let c = 0; c < POSE_STRIDE; c++) {
          const t = pose[a[i] * POSE_STRIDE + c];
          pose[a[i] * POSE_STRIDE + c] = pose[b[i] * POSE_STRIDE + c];
          pose[b[i] * POSE_STRIDE + c] = t;
        }
        for (let c = 0; c < 3; c++) {
          const t = world[a[i] * 3 + c];
          world[a[i] * 3 + c] = world[b[i] * 3 + c];
          world[b[i] * 3 + c] = t;
        }
      }
    };
    if (swapArms > 0) {
      swapArms--;
      swapGroup(LIMB_GROUPS.arm_l, LIMB_GROUPS.arm_r);
    }
    if (swapLegs > 0) {
      swapLegs--;
      swapGroup(LIMB_GROUPS.leg_l, LIMB_GROUPS.leg_r);
    }
    frames.push({ t_us, pose, pose_world: o.with_world === false ? null : world, hand_l: null, hand_r: null, face: null, blendshapes: null });
  }
  return {
    format: LANDMARKS_FORMAT,
    version: LANDMARKS_VERSION,
    source: { kind: 'synthetic', detail: `${clip.id} fps=${fps} yaw=${yaw} seed=${noise.seed}` },
    image,
    camera: { view_yaw_deg: yaw, mirrored: false },
    pose_layout: 'mediapipe_pose_33',
    frames,
  };
}

/**
 * Slice H4: 33-point 3D pose landmarks to a foot-locked humanoid on the rig-core proportions.
 *
 * Input is one frame of MediaPipe pose world landmarks per video frame (metres, origin at the
 * hip midpoint, x right, y down, z away from the camera; `axes: 'yup'` takes x right, y up,
 * z toward the camera). Output joints are y-up world metres, subject facing +Z at yaw 0.
 *
 *  1. Retarget. Every segment keeps the observed direction and takes the rig-core
 *     `humanoidDims` length, so bone lengths are constant across the clip.
 *  2. Angles. Torso yaw / pitch / lean, shoulder flexion / abduction, elbow, hip, knee and
 *     ankle per frame. Yaw is unwrapped frame to frame, so a 360 degree spin reads 360.
 *  3. Contacts. A foot is in stance when its sole is within `contactHeight` of the lower foot
 *     and its world speed (on a provisional root that keeps the lower foot still) is below
 *     `contactSpeed`; runs shorter than `minContactFrames` are dropped, 1-frame holes filled.
 *  4. Root. The hip-centred capture has no root motion, so the root is rebuilt from the
 *     stance feet: xz so a foot that stays in contact does not move, y so it sits on
 *     `groundY`. Flight frames keep the last velocity and interpolate height.
 *  5. Pinning. Each stance span locks heel, toe and ankle to a flat foot on the ground plane at
 *     the span's first frame (exactly, not approximately: 0 mm skate). Ankle targets ease in
 *     and out over `blendFrames` around the span. A 2-bone analytic leg IK with a forward
 *     knee pole places the knee; reach is capped at `reach` of the leg so the knee never locks
 *     or hyperextends, and the pelvis drops (smoothly) whenever a pinned foot needs it.
 * Browser-clean: contracts detMath only.
 */
import { RAD2DEG, acos, atan2, cos, sin, vAdd, vCross, vDot, vNormalize, vScale, vSub, type Vec3 } from '@sakugra/contracts';
import { FRAME_B_PLUS, humanoidDims, type BodyShape, type HumanoidDims } from '@sakugra/rig-core';
import { LM } from './landmarks.ts';

/** 33 pose landmarks: nested `[x, y, z]` triples, a flat array (stride 3, or 5 with visibility / presence), or a frame with `pose_world`. */
export type PoseLandmarkFrame = readonly ArrayLike<number>[] | ArrayLike<number> | { pose_world: ArrayLike<number> | null };

export const HUMANOID_JOINTS = [
  'pelvis', 'chest', 'neck', 'head',
  'shoulder_l', 'elbow_l', 'wrist_l', 'hand_l', 'shoulder_r', 'elbow_r', 'wrist_r', 'hand_r',
  'hip_l', 'knee_l', 'ankle_l', 'heel_l', 'toe_l', 'hip_r', 'knee_r', 'ankle_r', 'heel_r', 'toe_r',
] as const;
export type HumanoidJoint = (typeof HUMANOID_JOINTS)[number];

export interface HumanoidAngles {
  torsoYaw: number;
  hipYaw: number;
  torsoPitch: number;
  torsoLean: number;
  shoulderFlex: [number, number];
  shoulderAbd: [number, number];
  elbow: [number, number];
  hipFlex: [number, number];
  hipAbd: [number, number];
  knee: [number, number];
  ankle: [number, number];
}

export interface RetargetedHumanoidFrame {
  t: number;
  joints: Record<HumanoidJoint, Vec3>;
  /** Chest basis: lateral (+X = subject's left), up, forward. */
  chest: [Vec3, Vec3, Vec3];
  pelvisBasis: [Vec3, Vec3, Vec3];
  /** Per side [left, right]: wrist to knuckles, and pinky to index across the knuckles. */
  handFwd: [Vec3, Vec3];
  handSide: [Vec3, Vec3];
  headFwd: Vec3;
  /** Radians; pairs are [left, right]. */
  angles: HumanoidAngles;
  contact: [boolean, boolean];
  /** Pin blend weight per foot (1 = locked). */
  lockWeight: [number, number];
}

export interface ContactSpan {
  foot: 0 | 1;
  start: number;
  end: number;
}

export interface HumanoidRetargetTelemetry {
  /** Largest heel / toe / ankle drift (and sole height off the ground) inside any stance span, mm. */
  footSkateMmMax: number;
  leftContacts: number;
  rightContacts: number;
  /** Unwrapped torso yaw span over the clip, degrees. */
  yawSpanDeg: number;
  contactFrames: [number, number];
  /** Smallest knee flexion over the clip, degrees (> 0: never hyperextended). */
  kneeMinDeg: number;
  pelvisDropMmMax: number;
  /** Frames where a pinned foot was out of reach horizontally (pin released there). */
  unreachable: number;
}

export interface HumanoidRetargetResult {
  fps: number;
  groundY: number;
  dims: HumanoidDims;
  frames: RetargetedHumanoidFrame[];
  spans: ContactSpan[];
  telemetry: HumanoidRetargetTelemetry;
}

export interface HumanoidRetargetOptions {
  fps?: number;
  shape?: BodyShape;
  axes?: 'mediapipe' | 'yup';
  groundY?: number;
  /** Sole height above the lower foot that still counts as contact, metres. Default 0.045. */
  contactHeight?: number;
  /** World foot speed below which a low foot is planted, m/s. Default 0.6. */
  contactSpeed?: number;
  minContactFrames?: number;
  /** Ease-in / ease-out frames around a stance span. Default 4. */
  blendFrames?: number;
  /** Largest leg extension, fraction of thigh + shin. Default 0.995. */
  reach?: number;
}

const add3 = (a: Vec3, b: Vec3, c: Vec3): Vec3 => [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const dir = (a: Vec3, b: Vec3, fb: Vec3): Vec3 => vNormalize(vSub(b, a), fb);
const ortho = (v: Vec3, n: Vec3): Vec3 => vSub(v, vScale(n, vDot(v, n)));
const len = (v: Vec3): number => Math.sqrt(vDot(v, v));
const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => (t >= 1 ? [b[0], b[1], b[2]] : t <= 0 ? [a[0], a[1], a[2]] : [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
const smooth = (t: number): number => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
const clampUnit = (x: number): number => Math.max(-1, Math.min(1, x));
const unwrap = (prev: number, a: number): number => {
  let v = a;
  while (v - prev > Math.PI) v -= 2 * Math.PI;
  while (v - prev < -Math.PI) v += 2 * Math.PI;
  return v;
};

/** The 33 landmarks of one frame as y-up vectors. */
export function poseFramePoints(f: PoseLandmarkFrame, axes: 'mediapipe' | 'yup' = 'mediapipe'): Vec3[] {
  let flat: ArrayLike<number> | null = null;
  let nested: readonly ArrayLike<number>[] | null = null;
  if (typeof f === 'object' && f !== null && 'pose_world' in f) flat = f.pose_world;
  else if ((f as ArrayLike<unknown>).length > 0 && typeof (f as ArrayLike<unknown>)[0] === 'object') nested = f as readonly ArrayLike<number>[];
  else flat = f as ArrayLike<number>;
  const out: Vec3[] = [];
  const stride = flat && flat.length >= 33 * 5 ? 5 : 3;
  for (let i = 0; i < 33; i++) {
    const p: Vec3 = nested ? [nested[i][0], nested[i][1], nested[i][2]] : flat ? [flat[i * stride], flat[i * stride + 1], flat[i * stride + 2]] : [0, 0, 0];
    out.push(axes === 'mediapipe' ? [p[0], -p[1], -p[2]] : p);
  }
  return out;
}

interface Local {
  j: Record<HumanoidJoint, Vec3>;
  chest: [Vec3, Vec3, Vec3];
  pelvis: [Vec3, Vec3, Vec3];
  handFwd: [Vec3, Vec3];
  handSide: [Vec3, Vec3];
  headFwd: Vec3;
}

interface Body {
  d: HumanoidDims;
  hipDrop: number;
  torso: number;
  heelLen: number;
  heelBack: number;
  footLen: number;
}

function bodyOf(shape: BodyShape): Body {
  const d = humanoidDims(shape);
  const ext = d.hand / 0.1;
  const heelLen = d.ankle * 1.1;
  return { d, hipDrop: d.hip_y - d.ankle - d.lower_leg - d.upper_leg, torso: d.height - d.hip_y - d.head, heelLen, heelBack: Math.sqrt(heelLen * heelLen - d.ankle * d.ankle), footLen: 0.24 * ext };
}

/** Rebuild one frame on the rig proportions, pelvis at the landmark hip midpoint. */
function retargetFrame(P: Vec3[], b: Body): Local {
  const { d } = b;
  const hipMid = mid(P[LM.left_hip], P[LM.right_hip]);
  const shMid = mid(P[LM.left_shoulder], P[LM.right_shoulder]);
  const up = dir(hipMid, shMid, [0, 1, 0]);
  const hx = vNormalize(ortho(vSub(P[LM.left_hip], P[LM.right_hip]), up), [1, 0, 0]);
  const pz = vCross(hx, up);
  const sx = vNormalize(ortho(vSub(P[LM.left_shoulder], P[LM.right_shoulder]), up), hx);
  const sz = vCross(sx, up);
  const pelvis = hipMid;
  const j = { pelvis } as Record<HumanoidJoint, Vec3>;
  j.chest = vAdd(pelvis, vScale(up, b.torso * 0.614));
  j.neck = vAdd(pelvis, vScale(up, b.torso * 0.86));
  const earMid = mid(P[LM.left_ear], P[LM.right_ear]);
  const headDir = vNormalize(vAdd(vScale(dir(shMid, earMid, up), 0.7), vScale(up, 0.3)), up);
  j.head = vAdd(j.neck, vScale(headDir, b.torso * 0.14 + d.head * 0.5));
  const headFwd = vNormalize(ortho(vSub(P[LM.nose], earMid), headDir), sz);
  const handFwd: [Vec3, Vec3] = [[0, 0, 0], [0, 0, 0]];
  const handSide: [Vec3, Vec3] = [[0, 0, 0], [0, 0, 0]];
  const shY = vAdd(pelvis, vScale(up, b.torso * 0.789));
  const sides = [
    { s: 'l', k: 0, sign: 1, sh: LM.left_shoulder, el: LM.left_elbow, wr: LM.left_wrist, pk: LM.left_pinky, ix: LM.left_index, hp: LM.left_hip, kn: LM.left_knee, an: LM.left_ankle, he: LM.left_heel, to: LM.left_foot_index },
    { s: 'r', k: 1, sign: -1, sh: LM.right_shoulder, el: LM.right_elbow, wr: LM.right_wrist, pk: LM.right_pinky, ix: LM.right_index, hp: LM.right_hip, kn: LM.right_knee, an: LM.right_ankle, he: LM.right_heel, to: LM.right_foot_index },
  ] as const;
  for (const q of sides) {
    const sh = vAdd(shY, vScale(sx, q.sign * d.shoulder_half));
    const el = vAdd(sh, vScale(dir(P[q.sh], P[q.el], vScale(up, -1)), d.upper_arm));
    const wr = vAdd(el, vScale(dir(P[q.el], P[q.wr], vScale(up, -1)), d.lower_arm));
    const knuckles = mid(P[q.pk], P[q.ix]);
    const hf = dir(P[q.wr], knuckles, dir(P[q.el], P[q.wr], vScale(up, -1)));
    const hs = vNormalize(ortho(vSub(P[q.ix], P[q.pk]), hf), sz);
    handFwd[q.k] = hf;
    handSide[q.k] = hs;
    const hip = add3(pelvis, vScale(hx, q.sign * d.hip_x), vScale(up, -b.hipDrop));
    const knee = vAdd(hip, vScale(dir(P[q.hp], P[q.kn], vScale(up, -1)), d.upper_leg));
    const ankle = vAdd(knee, vScale(dir(P[q.kn], P[q.an], vScale(up, -1)), d.lower_leg));
    const heel = vAdd(ankle, vScale(dir(P[q.an], P[q.he], vScale(up, -1)), b.heelLen));
    const toe = vAdd(heel, vScale(dir(P[q.he], P[q.to], pz), b.footLen));
    Object.assign(j, { [`shoulder_${q.s}`]: sh, [`elbow_${q.s}`]: el, [`wrist_${q.s}`]: wr, [`hand_${q.s}`]: vAdd(wr, vScale(hf, d.hand)), [`hip_${q.s}`]: hip, [`knee_${q.s}`]: knee, [`ankle_${q.s}`]: ankle, [`heel_${q.s}`]: heel, [`toe_${q.s}`]: toe });
  }
  return { j, chest: [sx, up, sz], pelvis: [hx, up, pz], handFwd, handSide, headFwd };
}

const UPPER: HumanoidJoint[] = ['pelvis', 'chest', 'neck', 'head', 'shoulder_l', 'elbow_l', 'wrist_l', 'hand_l', 'shoulder_r', 'elbow_r', 'wrist_r', 'hand_r', 'hip_l', 'hip_r'];
const FOOT = [
  { hip: 'hip_l', knee: 'knee_l', ankle: 'ankle_l', heel: 'heel_l', toe: 'toe_l' },
  { hip: 'hip_r', knee: 'knee_r', ankle: 'ankle_r', heel: 'heel_r', toe: 'toe_r' },
] as const;

/** Drop runs shorter than `minRun` and fill 1-frame holes. */
function cleanRuns(c: boolean[], minRun: number): boolean[] {
  const out = c.slice();
  for (let i = 1; i + 1 < out.length; i++) if (!out[i] && out[i - 1] && out[i + 1]) out[i] = true;
  let i = 0;
  while (i < out.length) {
    if (!out[i]) {
      i++;
      continue;
    }
    let e = i;
    while (e + 1 < out.length && out[e + 1]) e++;
    if (e - i + 1 < minRun) for (let k = i; k <= e; k++) out[k] = false;
    i = e + 1;
  }
  return out;
}

/** Analytic 2-bone leg: knee on the pole side, reach capped. Returns the knee and the reached ankle. */
function legIK(hip: Vec3, target: Vec3, l1: number, l2: number, pole: Vec3, reach: number): { knee: Vec3; ankle: Vec3; reached: boolean } {
  const D = vSub(target, hip);
  const dist = len(D);
  const u = vNormalize(D, [0, -1, 0]);
  const dMax = reach * (l1 + l2);
  const dMin = Math.abs(l1 - l2) + 1e-6;
  const dc = Math.max(dMin, Math.min(dMax, dist));
  const cosA = clampUnit((l1 * l1 + dc * dc - l2 * l2) / (2 * l1 * dc));
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  let bend = ortho(pole, u);
  if (vDot(bend, bend) < 1e-12) bend = ortho([0, 0, 1], u);
  bend = vNormalize(bend, [0, 0, 1]);
  const knee = add3(hip, vScale(u, l1 * cosA), vScale(bend, l1 * sinA));
  const reached = dc === dist;
  return { knee, ankle: reached ? [target[0], target[1], target[2]] : vAdd(hip, vScale(u, dc)), reached };
}

function anglesOf(L: Local): HumanoidAngles {
  const [sx, up, sz] = L.chest;
  const [hx, pu, pz] = L.pelvis;
  const j = L.j;
  const fwdH = vNormalize([pz[0], 0, pz[2]], [0, 0, 1]);
  const latH = vNormalize([hx[0], 0, hx[2]], [1, 0, 0]);
  const pair = (f: (k: 0 | 1, s: 'l' | 'r', sign: number) => number): [number, number] => [f(0, 'l', 1), f(1, 'r', -1)];
  const arm = (s: 'l' | 'r'): Vec3 => dir(j[`shoulder_${s}`], j[`elbow_${s}`], [0, -1, 0]);
  const fore = (s: 'l' | 'r'): Vec3 => dir(j[`elbow_${s}`], j[`wrist_${s}`], [0, -1, 0]);
  const thigh = (s: 'l' | 'r'): Vec3 => dir(j[`hip_${s}`], j[`knee_${s}`], [0, -1, 0]);
  const shin = (s: 'l' | 'r'): Vec3 => dir(j[`knee_${s}`], j[`ankle_${s}`], [0, -1, 0]);
  const foot = (s: 'l' | 'r'): Vec3 => dir(j[`heel_${s}`], j[`toe_${s}`], [0, 0, 1]);
  return {
    torsoYaw: atan2(sz[0], sz[2]),
    hipYaw: atan2(pz[0], pz[2]),
    torsoPitch: atan2(vDot(up, fwdH), up[1]),
    torsoLean: atan2(vDot(up, latH), up[1]),
    shoulderFlex: pair((_, s) => atan2(vDot(arm(s), sz), -vDot(arm(s), up))),
    shoulderAbd: pair((_, s, sign) => atan2(sign * vDot(arm(s), sx), -vDot(arm(s), up))),
    elbow: pair((_, s) => acos(clampUnit(vDot(arm(s), fore(s))))),
    hipFlex: pair((_, s) => atan2(vDot(thigh(s), pz), -vDot(thigh(s), pu))),
    hipAbd: pair((_, s, sign) => atan2(sign * vDot(thigh(s), hx), -vDot(thigh(s), pu))),
    knee: pair((_, s) => acos(clampUnit(vDot(thigh(s), shin(s))))),
    ankle: pair((_, s) => acos(clampUnit(vDot(shin(s), foot(s)))) - Math.PI / 2),
  };
}

/** Retarget a pose landmark sequence onto the foot-locked rig-core humanoid (see the module comment). */
export function retargetPoseSequenceToHumanoid(frames: readonly PoseLandmarkFrame[], opts: HumanoidRetargetOptions = {}): HumanoidRetargetResult {
  if (frames.length === 0) throw new Error('retargetPoseSequenceToHumanoid: no frames');
  const fps = opts.fps ?? 60;
  const groundY = opts.groundY ?? 0;
  const body = bodyOf(opts.shape ?? FRAME_B_PLUS);
  const { d } = body;
  const reach = opts.reach ?? 0.995;
  const blend = Math.max(0, Math.round(opts.blendFrames ?? 4));
  const n = frames.length;
  const local = frames.map((f) => retargetFrame(poseFramePoints(f, opts.axes), body));
  const sole = (L: Local, k: 0 | 1): number => Math.min(L.j[FOOT[k].heel][1], L.j[FOOT[k].toe][1]);
  const footMid = (L: Local, k: 0 | 1): Vec3 => mid(L.j[FOOT[k].heel], L.j[FOOT[k].toe]);

  // Provisional root: the lower foot never moves.
  const prov: Vec3[] = [[0, 0, 0]];
  for (let i = 1; i < n; i++) {
    const s: 0 | 1 = sole(local[i], 0) <= sole(local[i], 1) ? 0 : 1;
    const dl = vSub(footMid(local[i], s), footMid(local[i - 1], s));
    prov.push([prov[i - 1][0] - dl[0], 0, prov[i - 1][2] - dl[2]]);
  }
  const hThr = opts.contactHeight ?? 0.045;
  const vThr = opts.contactSpeed ?? 0.6;
  const contact: [boolean[], boolean[]] = [[], []];
  for (const k of [0, 1] as const) {
    const raw: boolean[] = [];
    for (let i = 0; i < n; i++) {
      const floor = Math.min(sole(local[i], 0), sole(local[i], 1));
      const a = i > 0 ? i - 1 : 0;
      const b = i > 0 ? i : Math.min(1, n - 1);
      const w0 = vAdd(footMid(local[a], k), prov[a]);
      const w1 = vAdd(footMid(local[b], k), prov[b]);
      raw.push(sole(local[i], k) - floor < hThr && len(vSub(w1, w0)) * fps < vThr);
    }
    contact[k] = cleanRuns(raw, Math.max(1, opts.minContactFrames ?? 3));
  }

  // Root from the stance feet.
  const root: Vec3[] = [[0, 0, 0]];
  for (let i = 1; i < n; i++) {
    const both = ([0, 1] as const).filter((k) => contact[k][i] && contact[k][i - 1]);
    if (both.length) {
      let dx = 0, dz = 0;
      for (const k of both) {
        const dl = vSub(footMid(local[i], k), footMid(local[i - 1], k));
        dx += dl[0] / both.length;
        dz += dl[2] / both.length;
      }
      root.push([root[i - 1][0] - dx, 0, root[i - 1][2] - dz]);
    } else {
      const v = i >= 2 ? vSub(root[i - 1], root[i - 2]) : ([0, 0, 0] as Vec3);
      root.push([root[i - 1][0] + v[0], 0, root[i - 1][2] + v[2]]);
    }
  }
  const ry: (number | null)[] = local.map((L, i) => {
    const on = ([0, 1] as const).filter((k) => contact[k][i]);
    return on.length ? groundY - on.reduce((s: number, k) => s + sole(L, k), 0) / on.length : null;
  });
  const known = ry.map((v, i) => (v === null ? -1 : i)).filter((i) => i >= 0);
  for (let i = 0; i < n; i++) {
    if (ry[i] !== null) continue;
    if (!known.length) ry[i] = groundY - Math.min(sole(local[i], 0), sole(local[i], 1));
    else {
      const nx = known.find((k) => k > i);
      const pv = [...known].reverse().find((k) => k < i);
      ry[i] = pv === undefined ? ry[nx!] : nx === undefined ? ry[pv] : ry[pv]! + ((ry[nx]! - ry[pv]!) * (i - pv)) / (nx - pv);
    }
  }
  for (let i = 0; i < n; i++) root[i][1] = ry[i]!;
  const world = local.map((L, i) => {
    const j = {} as Record<HumanoidJoint, Vec3>;
    for (const name of HUMANOID_JOINTS) j[name] = vAdd(L.j[name], root[i]);
    return j;
  });

  // Stance spans and their locked flat feet.
  const spans: ContactSpan[] = [];
  for (const k of [0, 1] as const) {
    for (let i = 0; i < n; i++) {
      if (!contact[k][i] || (i > 0 && contact[k][i - 1])) continue;
      let e = i;
      while (e + 1 < n && contact[k][e + 1]) e++;
      spans.push({ foot: k, start: i, end: e });
    }
  }
  const locks = spans.map((s) => {
    const J = world[s.start];
    const f = FOOT[s.foot];
    const fd = vNormalize([J[f.toe][0] - J[f.heel][0], 0, J[f.toe][2] - J[f.heel][2]], local[s.start].pelvis[2]);
    const a: Vec3 = [J[f.ankle][0], groundY + d.ankle, J[f.ankle][2]];
    const heel: Vec3 = [a[0] - fd[0] * body.heelBack, groundY, a[2] - fd[2] * body.heelBack];
    return { ankle: a, heel, toe: [heel[0] + fd[0] * body.footLen, groundY, heel[2] + fd[2] * body.footLen] as Vec3, fwd: fd };
  });
  // Per foot and frame: the governing span and its weight.
  const gov: [number, number][][] = [[], []];
  for (const k of [0, 1] as const) {
    for (let i = 0; i < n; i++) {
      let best = -1, bw = 0;
      spans.forEach((s, si) => {
        if (s.foot !== k) return;
        const dist = i < s.start ? s.start - i : i > s.end ? i - s.end : 0;
        const w = dist === 0 ? 1 : dist > blend ? 0 : smooth(1 - dist / (blend + 1));
        if (w > bw) {
          bw = w;
          best = si;
        }
      });
      gov[k].push([best, bw]);
    }
  }
  const legLen = d.upper_leg + d.lower_leg;
  /** Foot targets at frame i with the body lowered by `dy`: the free foot follows the body but never sinks below the ground. */
  const target = (i: number, k: 0 | 1, dy: number): { ankle: Vec3; heel: Vec3; toe: Vec3; w: number; pole: Vec3 } => {
    const f = FOOT[k];
    const J = world[i];
    const [si, w] = gov[k][i];
    const kneeDir = vSub(local[i].j[f.knee], local[i].j[f.hip]);
    const lift = Math.max(0, groundY - (Math.min(J[f.heel][1], J[f.toe][1]) - dy)) - dy;
    const up = (p: Vec3): Vec3 => [p[0], p[1] + lift, p[2]];
    const free = { ankle: up(J[f.ankle]), heel: up(J[f.heel]), toe: up(J[f.toe]) };
    if (si < 0 || w === 0) return { ...free, w: 0, pole: kneeDir };
    const L = locks[si];
    const pole = vAdd(vScale(vNormalize(kneeDir), 1 - w), vScale(vNormalize(vAdd(L.fwd, local[i].pelvis[2])), w));
    return { ankle: lerp3(free.ankle, L.ankle, w), heel: lerp3(free.heel, L.heel, w), toe: lerp3(free.toe, L.toe, w), w, pole };
  };

  // Pelvis drop wherever a pinned ankle is out of reach, dilated then box-blurred so it stays >= the need.
  const need = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (const k of [0, 1] as const) {
      const t = target(i, k, 0);
      if (t.w === 0) continue;
      const D = vSub(t.ankle, world[i][FOOT[k].hip]);
      const rhs = reach * legLen * reach * legLen - D[0] * D[0] - D[2] * D[2];
      if (rhs > 0 && len(D) > reach * legLen) need[i] = Math.max(need[i], -D[1] - Math.sqrt(rhs) + 1e-9);
    }
  }
  const R = Math.max(1, blend);
  const dil = Float64Array.from(need, (_, i) => {
    let m = 0;
    for (let k = Math.max(0, i - R); k <= Math.min(n - 1, i + R); k++) m = Math.max(m, need[k]);
    return m;
  });
  const drop = Float64Array.from(dil, (_, i) => {
    let s = 0, c = 0;
    for (let k = i - R; k <= i + R; k++) {
      s += dil[Math.max(0, Math.min(n - 1, k))];
      c++;
    }
    return Math.max(need[i], s / c);
  });

  let unreachable = 0;
  let kneeMin = Infinity;
  const out: RetargetedHumanoidFrame[] = [];
  for (let i = 0; i < n; i++) {
    const J = world[i];
    for (const name of UPPER) J[name] = [J[name][0], J[name][1] - drop[i], J[name][2]];
    const lockWeight: [number, number] = [0, 0];
    for (const k of [0, 1] as const) {
      const f = FOOT[k];
      const t = target(i, k, drop[i]);
      const ik = legIK(J[f.hip], t.ankle, d.upper_leg, d.lower_leg, t.pole, reach);
      if (!ik.reached && t.w === 1) unreachable++;
      const shift = vSub(ik.ankle, t.ankle);
      J[f.knee] = ik.knee;
      J[f.ankle] = ik.ankle;
      J[f.heel] = ik.reached ? t.heel : vAdd(t.heel, shift);
      J[f.toe] = ik.reached ? t.toe : vAdd(t.toe, shift);
      lockWeight[k] = t.w;
    }
    const L: Local = { ...local[i], j: J };
    const angles = anglesOf(L);
    kneeMin = Math.min(kneeMin, angles.knee[0], angles.knee[1]);
    out.push({ t: i / fps, joints: J, chest: L.chest, pelvisBasis: L.pelvis, handFwd: L.handFwd, handSide: L.handSide, headFwd: L.headFwd, angles, contact: [contact[0][i], contact[1][i]], lockWeight });
  }
  for (let i = 1; i < n; i++) {
    out[i].angles.torsoYaw = unwrap(out[i - 1].angles.torsoYaw, out[i].angles.torsoYaw);
    out[i].angles.hipYaw = unwrap(out[i - 1].angles.hipYaw, out[i].angles.hipYaw);
  }

  let skate = 0;
  for (const s of spans) {
    const f = FOOT[s.foot];
    const J0 = out[s.start].joints;
    for (let i = s.start; i <= s.end; i++) {
      const J = out[i].joints;
      for (const p of [f.ankle, f.heel, f.toe] as const) skate = Math.max(skate, len(vSub(J[p], J0[p])) * 1000);
      skate = Math.max(skate, Math.abs(J[f.heel][1] - groundY) * 1000, Math.abs(J[f.toe][1] - groundY) * 1000);
    }
  }
  const yaws = out.map((f) => f.angles.torsoYaw);
  return {
    fps,
    groundY,
    dims: d,
    frames: out,
    spans,
    telemetry: {
      footSkateMmMax: skate,
      leftContacts: spans.filter((s) => s.foot === 0).length,
      rightContacts: spans.filter((s) => s.foot === 1).length,
      yawSpanDeg: (Math.max(...yaws) - Math.min(...yaws)) * RAD2DEG,
      contactFrames: [contact[0].filter(Boolean).length, contact[1].filter(Boolean).length],
      kneeMinDeg: kneeMin * RAD2DEG,
      pelvisDropMmMax: Math.max(0, ...drop) * 1000,
      unreachable,
    },
  };
}

// ------------------------------------------------------------------ synthetic capture

export interface SynthPoseClipOptions {
  frames?: number;
  fps?: number;
  /** `walk`: forward gait; `spin`: marching in place while turning `turns` full circles. */
  kind?: 'walk' | 'spin';
  turns?: number;
  /** Steps per second per leg. Default 1. */
  cadenceHz?: number;
}

/**
 * A synthetic 33-point MediaPipe world-landmark clip (hip-centred, x right, y down, z away),
 * the CI stand-in for a real capture: a pendulum gait with knee flexion in swing, counter-
 * swinging arms, a head, hands (pinky / index / thumb) and feet (heel / toe).
 */
export function synthPoseLandmarkClip(o: SynthPoseClipOptions = {}): number[][][] {
  const n = o.frames ?? 96;
  const fps = o.fps ?? 60;
  const spin = o.kind === 'spin';
  const turns = spin ? (o.turns ?? 1) : 0;
  const cad = o.cadenceHz ?? 1;
  const out: number[][][] = [];
  for (let i = 0; i < n; i++) {
    const t = i / fps;
    const psi = (turns * 2 * Math.PI * i) / Math.max(1, n - 1);
    const cp = cos(psi), sp = sin(psi);
    const P: Vec3[] = Array.from({ length: 33 }, () => [0, 0, 0] as Vec3);
    const set = (k: number, v: Vec3): void => {
      P[k] = v;
    };
    const ph = 2 * Math.PI * cad * t;
    const amp = spin ? 0.16 : 0.38;
    const twist = 0.1 * sin(ph);
    for (const [s, sign, off] of [[0, 1, 0], [1, -1, Math.PI]] as const) {
      const phi = ph + off;
      const th = amp * sin(phi);
      const cp2 = Math.max(0, cos(phi));
      const kf = 0.08 + (spin ? 1.1 : 0.85) * cp2 * cp2;
      const hip: Vec3 = [sign * 0.1, 0, 0];
      const knee = vAdd(hip, vScale([0, -cos(th), sin(th)], 0.45));
      const ankle = vAdd(knee, vScale([0, -cos(th - kf), sin(th - kf)], 0.43));
      const lift = Math.max(0, kf - 0.08) * 0.3;
      const heel = vAdd(ankle, [0, -0.07, -0.04]);
      const toe = vAdd(heel, [0, 0.21 * sin(lift), 0.21 * cos(lift)]);
      const L = s === 0;
      set(L ? LM.left_hip : LM.right_hip, hip);
      set(L ? LM.left_knee : LM.right_knee, knee);
      set(L ? LM.left_ankle : LM.right_ankle, ankle);
      set(L ? LM.left_heel : LM.right_heel, heel);
      set(L ? LM.left_foot_index : LM.right_foot_index, toe);
      // Arms counter-swing against the same-side leg; the shoulder line counter-twists the hips.
      const al = -0.35 * sin(phi) * (spin ? 0.5 : 1);
      const sh: Vec3 = [sign * 0.19 * cos(twist), 0.5, -sign * 0.19 * sin(twist)];
      const el = vAdd(sh, vScale(vNormalize([sign * 0.08, -cos(al), sin(al)]), 0.28));
      const wr = vAdd(el, vScale(vNormalize([sign * 0.03, -cos(al + 0.35), sin(al + 0.35)]), 0.25));
      const fore = vNormalize(vSub(wr, el));
      set(L ? LM.left_shoulder : LM.right_shoulder, sh);
      set(L ? LM.left_elbow : LM.right_elbow, el);
      set(L ? LM.left_wrist : LM.right_wrist, wr);
      set(L ? LM.left_index : LM.right_index, add3(wr, vScale(fore, 0.09), [0, 0, 0.03]));
      set(L ? LM.left_pinky : LM.right_pinky, add3(wr, vScale(fore, 0.08), [0, 0, -0.03]));
      set(L ? LM.left_thumb : LM.right_thumb, add3(wr, vScale(fore, 0.05), [-sign * 0.01, 0, 0.04]));
      set(L ? LM.left_ear : LM.right_ear, [sign * 0.075, 0.68, 0]);
      set(L ? LM.left_eye : LM.right_eye, [sign * 0.03, 0.7, 0.08]);
      set(L ? LM.left_eye_inner : LM.right_eye_inner, [sign * 0.015, 0.7, 0.085]);
      set(L ? LM.left_eye_outer : LM.right_eye_outer, [sign * 0.045, 0.7, 0.075]);
      set(L ? LM.mouth_left : LM.mouth_right, [sign * 0.025, 0.64, 0.09]);
    }
    set(LM.nose, [0, 0.68, 0.1]);
    out.push(P.map((p) => {
      const x = p[0] * cp + p[2] * sp;
      const z = -p[0] * sp + p[2] * cp;
      return [x, -p[1], -z];
    }));
  }
  return out;
}

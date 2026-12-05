/**
 * Stage 3: confidence-weighted 3D forward-kinematics rig fit.
 *
 * For every body segment the solver keeps the observed 2D direction exactly (zero
 * reprojection error in direction) and recovers the missing depth from bone-length
 * foreshortening, `|dz| = sqrt(L^2 - l^2)`. The sign, and the magnitude where
 * foreshortening is blind (a bone lying in the image plane), come from a maximum a
 * posteriori fuse with the depth hint (MediaPipe world-Z, or image z) and from continuity
 * over time (a two-state Viterbi over the sign). Segment directions then become bone
 * rotations on the target `SkeletonSpec`: the trunk from the hip and shoulder lines, each
 * limb from its two directions with the axial twist taken from the plane the child bone
 * spans (child-plane twist), the head from the ear line and the nose. Authored style
 * priors (torso roll, stance width) are weighted pulls on the result.
 *
 * Only directions are retargeted, never lengths, so the filmed person and the rig may have
 * different proportions.
 */
import {
  DEG2RAD, atan2, clamp, cos, exp, qConj, qFromAxisAngle, qFromTo, qMul, qNormalize, qRotate, qSlerp, sin, vCross, vDot, vLen, vNormalize, vSub,
  type Quat, type SkeletonSpec, type Vec3,
} from '@sakugra/contracts';
import type { DenseLandmarks } from './filter.ts';
import { findLimbs, type Limb } from './ik.ts';
import { LM, N_POSE } from './landmarks.ts';
import { frameRot, median, orthoTo, percentile, quatFromBasis, smoothstep } from './math3.ts';
import { analyzeSkeleton, boneTail, fkTrack, makeTrackContinuous, newRigTrack, poseFromWorld, setPose, trackColumns, type RigTrack, type SkelInfo } from './skeleton.ts';
import { HEAD_FORWARD_PITCH } from './synth.ts';

export interface SolverOptions {
  /** Relative noise of an observed 2D bone length; decides how far foreshortening is trusted. */
  sigma_len: number;
  /** Noise of the depth hint, in bone lengths. */
  sigma_hint: number;
  /** Plausible change of a bone's unit depth per second (continuity of the depth sign). */
  depth_rate: number;
  /** Time one independent landmark observation stands for, ms (a capture frame). */
  evidence_ms: number;
  /** Share of the trunk's lean the pelvis takes (the spine curves to make up the rest). */
  pelvis_lean_share: number;
  /** 'planar' ignores depth entirely (pure 2D sources); 'auto' picks planar when the source has no depth. */
  depth: 'auto' | 'planar';
  /** 'normalize' turns the solved motion so its mean heading is +Z; 'camera' trusts the track's view yaw. */
  heading: 'normalize' | 'camera';
  /** 'in_place' removes the horizontal drift of the root (its velocity is reported); 'keep' leaves it. */
  root_motion: 'in_place' | 'keep';
  /** Nose direction against the ear line in the neutral head, radians. */
  head_forward_pitch: number;
  /** Percentile of the observed 2D length taken as the true length when there are no metric landmarks. */
  length_percentile: number;
  /** Percentile of the lower ankle's height that is declared to be the ground. */
  ground_percentile: number;
  rest_pose?: Record<string, number[]>;
  /** Authored style priors: weight 0 = off, 1 = the prior replaces the observation. */
  priors: { torso_roll?: { target_rad: number; weight: number }; stance_width?: { target_m: number; weight: number } };
}

export const SOLVER_DEFAULTS: SolverOptions = {
  sigma_len: 0.04,
  sigma_hint: 0.25,
  depth_rate: 6,
  evidence_ms: 33,
  pelvis_lean_share: 0.3,
  depth: 'auto',
  heading: 'normalize',
  root_motion: 'in_place',
  head_forward_pitch: HEAD_FORWARD_PITCH,
  length_percentile: 0.9,
  ground_percentile: 0.05,
  priors: {},
};

export interface SolverDiagnostics {
  ticks: number;
  bones: string[];
  planar: boolean;
  /** Pixels per metre of the filmed person, and per metre of the rig (retarget scale). */
  px_per_metre: number;
  px_per_rig_metre: number;
  /** Heading removed by 'normalize', degrees. */
  heading_deg: number;
  /** Depth-sign changes the continuity term allowed, summed over segments. */
  depth_sign_flips: number;
  /** Median measured noise of the depth hint over the segments, in bone lengths. */
  hint_sigma: number;
  /** Segments whose observed 2D length exceeded the bone length (share of samples). */
  overlong_ratio: number;
  /** Confidence-weighted RMS distance between the solved rig's joints and the landmarks, px. */
  reprojection_rms_px: number;
  /** Horizontal root velocity removed by 'in_place', m/s in world axes. */
  root_drift: Vec3;
  ground_shift_m: number;
  /** Rig-space direction of the camera axis: root translation along it was not observed. */
  depth_axis: Vec3;
}

// Extended point indices: the 33 landmarks plus four midpoints.
const P_HIP = 33, P_SH = 34, P_HAND_L = 35, P_HAND_R = 36, P_EAR = 37, NP = 38;

interface Seg {
  a: number;
  b: number;
  mirror: number;
}
const SEG = { uarm_l: 0, larm_l: 1, uarm_r: 2, larm_r: 3, thigh_l: 4, shank_l: 5, thigh_r: 6, shank_r: 7, trunk: 8, hips: 9, shoulders: 10, foot_l: 11, foot_r: 12, hand_l: 13, hand_r: 14, knuckle_l: 15, knuckle_r: 16, ears: 17, face: 18 } as const;
const SEGS: Seg[] = [
  { a: LM.left_shoulder, b: LM.left_elbow, mirror: 2 },
  { a: LM.left_elbow, b: LM.left_wrist, mirror: 3 },
  { a: LM.right_shoulder, b: LM.right_elbow, mirror: 0 },
  { a: LM.right_elbow, b: LM.right_wrist, mirror: 1 },
  { a: LM.left_hip, b: LM.left_knee, mirror: 6 },
  { a: LM.left_knee, b: LM.left_ankle, mirror: 7 },
  { a: LM.right_hip, b: LM.right_knee, mirror: 4 },
  { a: LM.right_knee, b: LM.right_ankle, mirror: 5 },
  { a: P_HIP, b: P_SH, mirror: 8 },
  { a: LM.right_hip, b: LM.left_hip, mirror: 9 },
  { a: LM.right_shoulder, b: LM.left_shoulder, mirror: 10 },
  { a: LM.left_ankle, b: LM.left_foot_index, mirror: 12 },
  { a: LM.right_ankle, b: LM.right_foot_index, mirror: 11 },
  { a: LM.left_wrist, b: P_HAND_L, mirror: 14 },
  { a: LM.right_wrist, b: P_HAND_R, mirror: 13 },
  { a: LM.left_pinky, b: LM.left_index, mirror: 16 },
  { a: LM.right_pinky, b: LM.right_index, mirror: 15 },
  { a: LM.right_ear, b: LM.left_ear, mirror: 17 },
  { a: P_EAR, b: LM.nose, mirror: 18 },
];

function extend(src: Float64Array, n: number): Float64Array {
  const out = new Float64Array(n * NP * 3);
  const mid = (i: number, dst: number, a: number, b: number): void => {
    for (let c = 0; c < 3; c++) out[(i * NP + dst) * 3 + c] = 0.5 * (src[(i * N_POSE + a) * 3 + c] + src[(i * N_POSE + b) * 3 + c]);
  };
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < N_POSE * 3; k++) out[i * NP * 3 + k] = src[i * N_POSE * 3 + k];
    mid(i, P_HIP, LM.left_hip, LM.right_hip);
    mid(i, P_SH, LM.left_shoulder, LM.right_shoulder);
    mid(i, P_HAND_L, LM.left_pinky, LM.left_index);
    mid(i, P_HAND_R, LM.right_pinky, LM.right_index);
    mid(i, P_EAR, LM.left_ear, LM.right_ear);
  }
  return out;
}

function extendConf(src: Float64Array, n: number): Float64Array {
  const out = new Float64Array(n * NP);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < N_POSE; k++) out[i * NP + k] = src[i * N_POSE + k];
    out[i * NP + P_HIP] = Math.min(src[i * N_POSE + LM.left_hip], src[i * N_POSE + LM.right_hip]);
    out[i * NP + P_SH] = Math.min(src[i * N_POSE + LM.left_shoulder], src[i * N_POSE + LM.right_shoulder]);
    out[i * NP + P_HAND_L] = Math.min(src[i * N_POSE + LM.left_pinky], src[i * N_POSE + LM.left_index]);
    out[i * NP + P_HAND_R] = Math.min(src[i * N_POSE + LM.right_pinky], src[i * N_POSE + LM.right_index]);
    out[i * NP + P_EAR] = Math.min(src[i * N_POSE + LM.left_ear], src[i * N_POSE + LM.right_ear]);
  }
  return out;
}

/**
 * Depth of one segment over time, as a signed fraction of its length.
 * Per sample and per sign the MAP depth minimises
 *   c * ((l - sqrt(1 - d^2))^2 / sigma_len^2 + (h - d)^2 / sigma_hint^2)
 * and a two-state Viterbi picks the sign sequence with the least total cost plus the
 * continuity penalty (d_t - d_{t-1})^2 / (sigma_step^2 + var_t + var_{t-1}), where var is the
 * posterior variance of each depth: a sign change through an uncertain near-zero depth is
 * free, one across a well-measured large depth is expensive. `evidence` scales the per-sample
 * cost so that resampling to a finer clock does not count one observation several times.
 */
export function liftSegmentDepth(l: Float64Array, h: Float64Array | null, c: Float64Array, sigmaLen: number, sigmaHint: number, sigmaStep: number, evidence = 1): { d: Float64Array; flips: number } {
  const n = l.length;
  const cand = new Float64Array(n * 2);
  const cost = new Float64Array(n * 2);
  const vari = new Float64Array(n * 2);
  const il2 = 1 / (sigmaLen * sigmaLen);
  const ih2 = h ? 1 / (sigmaHint * sigmaHint) : 0;
  for (let i = 0; i < n; i++) {
    const li = l[i], hi = h ? h[i] : 0, ci = Math.max(1e-3, c[i]);
    const J = (d: number): number => {
      const e = li - Math.sqrt(Math.max(0, 1 - d * d));
      return ci * (e * e * il2 + (hi - d) * (hi - d) * ih2) + 1e-9 * d * d;
    };
    for (let s = 0; s < 2; s++) {
      const sg = s === 0 ? 1 : -1;
      let best = 0, bj = Infinity;
      for (let g = 0; g <= 16; g++) {
        const j = J((sg * g) / 16);
        if (j < bj) {
          bj = j;
          best = g / 16;
        }
      }
      let lo = Math.max(0, best - 1 / 16), hi2 = Math.min(1, best + 1 / 16);
      for (let it = 0; it < 24; it++) {
        const m1 = lo + (hi2 - lo) / 3, m2 = hi2 - (hi2 - lo) / 3;
        if (J(sg * m1) <= J(sg * m2)) hi2 = m2;
        else lo = m1;
      }
      const d = (sg * (lo + hi2)) / 2;
      cand[i * 2 + s] = d;
      cost[i * 2 + s] = evidence * J(d);
      // posterior variance of this candidate (Gauss-Newton): foreshortening is blind near d = 0
      const g2 = (d * d) / Math.max(1e-6, 1 - d * d);
      vari[i * 2 + s] = 1 / (ci * (g2 * il2 + ih2) + 1e-6);
    }
  }
  const acc = new Float64Array(n * 2);
  const from = new Uint8Array(n * 2);
  acc[0] = cost[0];
  acc[1] = cost[1];
  const step2 = sigmaStep * sigmaStep;
  for (let i = 1; i < n; i++) {
    for (let s = 0; s < 2; s++) {
      const d = cand[i * 2 + s];
      const e0 = d - cand[(i - 1) * 2], e1 = d - cand[(i - 1) * 2 + 1];
      // a jump only counts against the uncertainty of the two depths it connects
      const v = vari[i * 2 + s];
      const c0 = acc[(i - 1) * 2] + (e0 * e0) / (step2 + v + vari[(i - 1) * 2]);
      const c1 = acc[(i - 1) * 2 + 1] + (e1 * e1) / (step2 + v + vari[(i - 1) * 2 + 1]);
      if (c0 <= c1) {
        acc[i * 2 + s] = cost[i * 2 + s] + c0;
        from[i * 2 + s] = 0;
      } else {
        acc[i * 2 + s] = cost[i * 2 + s] + c1;
        from[i * 2 + s] = 1;
      }
    }
  }
  const d = new Float64Array(n);
  let s = acc[(n - 1) * 2] <= acc[(n - 1) * 2 + 1] ? 0 : 1;
  let flips = 0;
  for (let i = n - 1; i >= 0; i--) {
    d[i] = cand[i * 2 + s];
    const p = i > 0 ? from[i * 2 + s] : s;
    if (p !== s && Math.abs(d[i]) > 0.05) flips++;
    s = p;
  }
  return { d, flips };
}

function basisFromLines(x: Vec3, t: Vec3, primary: 'x' | 't'): Quat {
  if (primary === 'x') {
    const X = vNormalize(x, [1, 0, 0]);
    const Yv = orthoTo(t, X, [0, 1, 0]);
    return quatFromBasis(X, Yv, vCross(X, Yv));
  }
  const Yv = vNormalize(t, [0, 1, 0]);
  const X = orthoTo(x, Yv, [1, 0, 0]);
  return quatFromBasis(X, Yv, vCross(X, Yv));
}

export interface SolveResult {
  track: RigTrack;
  info: SkelInfo;
  limbs: Limb[];
  diagnostics: SolverDiagnostics;
}

/** Stage 3 entry: conditioned landmarks on the pipeline tick -> a dense rig track on `skeleton`. */
export function solveRig(d: DenseLandmarks, skeleton: SkeletonSpec, o: Partial<SolverOptions> = {}): SolveResult {
  const opt: SolverOptions = { ...SOLVER_DEFAULTS, ...o, priors: { ...(o.priors ?? {}) } };
  const info = analyzeSkeleton(skeleton, opt.rest_pose);
  const limbs = findLimbs(info);
  const n = d.n;
  const img = extend(d.img, n);
  const conf = extendConf(d.conf, n);
  const world = d.world ? extend(d.world, n) : null;
  const planar = opt.depth === 'planar' || !d.has_depth;
  const P = (arr: Float64Array, i: number, p: number): Vec3 => [arr[(i * NP + p) * 3], arr[(i * NP + p) * 3 + 1], arr[(i * NP + p) * 3 + 2]];

  // ---- person bone lengths, in pixels
  const nSeg = SEGS.length;
  const lpx = new Float64Array(nSeg);
  let pxPerMetre = 0;
  const l2d: Float64Array[] = SEGS.map(() => new Float64Array(n));
  const segConf: Float64Array[] = SEGS.map(() => new Float64Array(n));
  for (let s = 0; s < nSeg; s++) {
    for (let i = 0; i < n; i++) {
      const a = P(img, i, SEGS[s].a), b = P(img, i, SEGS[s].b);
      l2d[s][i] = Math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2);
      segConf[s][i] = Math.min(conf[i * NP + SEGS[s].a], conf[i * NP + SEGS[s].b]);
    }
  }
  const good = (s: number, i: number): boolean => segConf[s][i] >= 0.5;
  const lm = new Float64Array(nSeg);
  if (world) {
    const ratios: number[] = [];
    for (let s = 0; s < nSeg; s++) {
      const lens: number[] = [];
      for (let i = 0; i < n; i++) if (good(s, i)) lens.push(vLen(vSub(P(world, i, SEGS[s].b), P(world, i, SEGS[s].a))));
      lm[s] = lens.length ? median(lens) : 0;
    }
    for (let s = 0; s < nSeg; s++) lm[s] = 0.5 * (lm[s] + lm[SEGS[s].mirror]);
    for (let s = 0; s <= SEG.shoulders; s++) {
      for (let i = 0; i < n; i += 1) {
        if (!good(s, i)) continue;
        const a = P(world, i, SEGS[s].a), b = P(world, i, SEGS[s].b);
        const wxy = Math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2);
        if (wxy > 0.6 * lm[s] && wxy > 1e-6) ratios.push(l2d[s][i] / wxy);
      }
    }
    pxPerMetre = ratios.length ? median(ratios) : 0;
  }
  if (pxPerMetre > 0) {
    for (let s = 0; s < nSeg; s++) lpx[s] = lm[s] * pxPerMetre;
  } else {
    for (let s = 0; s < nSeg; s++) {
      const v: number[] = [];
      for (let i = 0; i < n; i++) if (good(s, i)) v.push(l2d[s][i]);
      lpx[s] = v.length ? percentile(v, planar ? 0.5 : opt.length_percentile) : 0;
      if (!planar && v.length) {
        // image depth shares the pixel unit, so the 3D length is measurable; it is trusted
        // only as far as it lengthens the bone by at most half over what the image shows
        const v3: number[] = [];
        for (let i = 0; i < n; i++) if (good(s, i)) v3.push(Math.sqrt(l2d[s][i] ** 2 + (img[(i * NP + SEGS[s].b) * 3 + 2] - img[(i * NP + SEGS[s].a) * 3 + 2]) ** 2));
        lpx[s] = clamp(median(v3), lpx[s], 1.5 * lpx[s]);
      }
    }
    const sym = Float64Array.from(lpx);
    for (let s = 0; s < nSeg; s++) lpx[s] = 0.5 * (sym[s] + sym[SEGS[s].mirror]);
    if (planar) {
      // a flat source never shows the width of the body from the side: take hip and
      // shoulder width from the rig's own proportions against its thigh
      const leg = limbs.find((l) => l.kind === 'leg');
      const width = (a: string, b: string): number => (info.index[a] !== undefined && info.index[b] !== undefined ? vLen(vSub(info.restWorldPos[info.index[a]], info.restWorldPos[info.index[b]])) : 0);
      if (leg && leg.l1 > 1e-6) {
        const k = lpx[SEG.thigh_l] / leg.l1;
        lpx[SEG.hips] = Math.max(lpx[SEG.hips], k * width('LeftUpperLeg', 'RightUpperLeg'));
        lpx[SEG.shoulders] = Math.max(lpx[SEG.shoulders], k * width('LeftUpperArm', 'RightUpperArm'));
      }
    }
  }
  for (let s = 0; s < nSeg; s++) if (!(lpx[s] > 1e-6)) lpx[s] = 1;

  // ---- lift every segment to a unit direction in camera space
  const dirCam: Float64Array[] = [];
  let flips = 0, overlong = 0, samples = 0;
  const hintSigma: number[] = [];
  const sigmaStep = Math.max(0.02, (opt.depth_rate * d.dt_ms) / 1000);
  for (let s = 0; s < nSeg; s++) {
    const out = new Float64Array(n * 3);
    const l = new Float64Array(n);
    const h = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      l[i] = l2d[s][i] / lpx[s];
      if (l[i] > 1.02) overlong++;
      samples++;
      if (world && lm[s] > 1e-6) h[i] = (world[(i * NP + SEGS[s].b) * 3 + 2] - world[(i * NP + SEGS[s].a) * 3 + 2]) / lm[s];
      else h[i] = (img[(i * NP + SEGS[s].b) * 3 + 2] - img[(i * NP + SEGS[s].a) * 3 + 2]) / lpx[s];
    }
    let dz: Float64Array;
    if (planar) {
      dz = new Float64Array(n);
      // The lines across the body (hips, shoulders, ears) are the one place a flat source
      // must not stay flat: seen from the side they shrink to nothing. Their depth is their
      // foreshortening, signed by which side of the subject the stated view looks at.
      const side = -sin(d.view_yaw_deg * DEG2RAD);
      if ((s === SEG.hips || s === SEG.shoulders || s === SEG.ears) && Math.abs(side) > 0.3) {
        for (let i = 0; i < n; i++) dz[i] = (side > 0 ? 1 : -1) * Math.sqrt(Math.max(0, 1 - Math.min(1, l[i]) ** 2));
      }
    } else {
      // How good is this segment's depth hint? Where foreshortening is sharp (the bone clearly
      // leaves the image plane) the two must agree, so their spread there measures the hint.
      const res: number[] = [];
      for (let i = 0; i < n; i++) if (segConf[s][i] >= 0.5 && l[i] < 0.92) res.push(Math.abs(h[i]) - Math.sqrt(1 - l[i] * l[i]));
      let sigmaHint = opt.sigma_hint;
      if (res.length >= 12) {
        const m = median(res);
        sigmaHint = clamp(Math.sqrt(m * m + (1.4826 * median(res.map((x) => Math.abs(x - m)))) ** 2), 0.08, 1.5);
      }
      hintSigma.push(sigmaHint);
      const r = liftSegmentDepth(l, h, segConf[s], opt.sigma_len, sigmaHint, sigmaStep, Math.min(1, d.dt_ms / opt.evidence_ms));
      dz = r.d;
      flips += r.flips;
    }
    let ux = 0, uy = -1;
    for (let i = 0; i < n; i++) {
      const a = P(img, i, SEGS[s].a), b = P(img, i, SEGS[s].b);
      const len = l2d[s][i];
      if (len > 1e-6) {
        ux = (b[0] - a[0]) / len;
        uy = (b[1] - a[1]) / len;
      }
      const dzi = clamp(dz[i], -1, 1);
      const inPlane = Math.sqrt(Math.max(0, 1 - dzi * dzi));
      out[i * 3] = ux * inPlane;
      out[i * 3 + 1] = uy * inPlane;
      out[i * 3 + 2] = dzi;
    }
    dirCam.push(out);
  }

  // ---- camera to world, heading
  const yaw0 = d.view_yaw_deg * DEG2RAD;
  const camBasis = (yaw: number): { r: Vec3; u: Vec3; t: Vec3 } => ({ r: [cos(yaw), 0, sin(yaw)], u: [0, 1, 0], t: [-sin(yaw), 0, cos(yaw)] });
  const toWorldWith = (B: { r: Vec3; u: Vec3; t: Vec3 }, v: ArrayLike<number>, o3 = 0): Vec3 => [
    B.r[0] * v[o3] + B.u[0] * v[o3 + 1] + B.t[0] * v[o3 + 2],
    B.r[1] * v[o3] + B.u[1] * v[o3 + 1] + B.t[1] * v[o3 + 2],
    B.r[2] * v[o3] + B.u[2] * v[o3 + 1] + B.t[2] * v[o3 + 2],
  ];
  let B = camBasis(yaw0);
  let headingDeg = 0;
  if (opt.heading === 'normalize' && !planar) {
    let fx = 0, fz = 0;
    for (let i = 0; i < n; i++) {
      const x = toWorldWith(B, dirCam[SEG.hips], i * 3), t = toWorldWith(B, dirCam[SEG.trunk], i * 3);
      const f = vCross(vNormalize(x), orthoTo(t, vNormalize(x), [0, 1, 0]));
      fx += f[0];
      fz += f[2];
    }
    const psi = atan2(fx, fz);
    headingDeg = psi / DEG2RAD;
    // Rotating the world by -psi about Y is the same as moving the camera yaw by +psi.
    B = camBasis(yaw0 + psi);
  }
  const dirW = (s: number, i: number): Vec3 => toWorldWith(B, dirCam[s], i * 3);

  // ---- rest frames of the target skeleton
  const has = (name: string): boolean => info.index[name] !== undefined;
  const ix = (name: string): number => info.index[name];
  const restPt = (name: string, fallback: Vec3): Vec3 => (has(name) ? info.restWorldPos[ix(name)] : fallback);
  const hipL = restPt('LeftUpperLeg', [0.1, 1, 0]), hipR = restPt('RightUpperLeg', [-0.1, 1, 0]);
  const shL = restPt('LeftUpperArm', [0.2, 1.4, 0]), shR = restPt('RightUpperArm', [-0.2, 1.4, 0]);
  const restHipLine = vNormalize(vSub(hipL, hipR), [1, 0, 0]);
  const restShLine = vNormalize(vSub(shL, shR), [1, 0, 0]);
  const restTrunk = vNormalize(vSub([(shL[0] + shR[0]) / 2, (shL[1] + shR[1]) / 2, (shL[2] + shR[2]) / 2], [(hipL[0] + hipR[0]) / 2, (hipL[1] + hipR[1]) / 2, (hipL[2] + hipR[2]) / 2]), [0, 1, 0]);
  const restPelvis = basisFromLines(restHipLine, restTrunk, 'x');
  const restThorax = basisFromLines(restShLine, restTrunk, 't');
  const headNeutral = qFromAxisAngle([1, 0, 0], -opt.head_forward_pitch);
  const restTrunkUp: Vec3 = [0, 1, 0];

  const trunkChain = ['Hips', 'Spine', 'Chest', 'UpperChest'].filter(has).map(ix);
  const neckChain = ['Neck', 'Head'].filter(has).map(ix);
  const solved = new Set<number>([...trunkChain, ...neckChain]);
  for (const side of ['Left', 'Right']) if (has(`${side}Shoulder`)) solved.add(ix(`${side}Shoulder`));
  for (const l of limbs) {
    solved.add(l.upper);
    solved.add(l.lower);
    if (l.end >= 0) solved.add(l.end);
  }
  const boneIdx = Array.from(solved).sort((a, b) => a - b);
  const track = newRigTrack(boneIdx.map((b) => info.names[b]), n, d.dt_ms, false);
  const cols = trackColumns(info, track);

  // ---- pass A: trunk, head, limb directions and raw hinge candidates
  const worldRot: (Quat | null)[][] = new Array(n);
  const hingeAcc: Float64Array[] = limbs.map(() => new Float64Array(n * 4)); // weighted hinge sum + weight
  const segOf = (l: Limb): [number, number, number] => (l.kind === 'arm' ? (l.side === 'Left' ? [SEG.uarm_l, SEG.larm_l, SEG.hand_l] : [SEG.uarm_r, SEG.larm_r, SEG.hand_r]) : l.side === 'Left' ? [SEG.thigh_l, SEG.shank_l, SEG.foot_l] : [SEG.thigh_r, SEG.shank_r, SEG.foot_r]);
  const roll = opt.priors.torso_roll;
  let lastHead: Quat = [0, 0, 0, 1];
  for (let i = 0; i < n; i++) {
    const wr: (Quat | null)[] = new Array(info.n).fill(null);
    const xHip = dirW(SEG.hips, i);
    let t = dirW(SEG.trunk, i);
    const xSh = dirW(SEG.shoulders, i);
    if (roll && roll.weight > 0) {
      // torso roll = lean of the trunk along the hip line; pull it toward the authored value
      const X = vNormalize(xHip);
      const lat = vDot(t, X);
      const want = sin(roll.target_rad);
      const rest: Vec3 = [t[0] - X[0] * lat, t[1] - X[1] * lat, t[2] - X[2] * lat];
      const nl = lat + (want - lat) * clamp(roll.weight, 0, 1);
      const rl = vLen(rest);
      const k = rl > 1e-9 ? Math.sqrt(Math.max(0, 1 - nl * nl)) / rl : 0;
      t = vNormalize([rest[0] * k + X[0] * nl, rest[1] * k + X[1] * nl, rest[2] * k + X[2] * nl], t);
    }
    // No landmark sits on the spine, so pelvis pitch and spine curvature cannot be told apart.
    // Prior: the pelvis takes `pelvis_lean_share` of the trunk's lean and the top of the chain
    // overshoots by the same amount, so the chain as a whole still points along the trunk line.
    const share = clamp(opt.pelvis_lean_share, 0, 1);
    const Xp = vNormalize(xHip, [1, 0, 0]);
    const upright = orthoTo(restTrunkUp, Xp, t);
    const tp = vNormalize([upright[0] + (t[0] - upright[0]) * share, upright[1] + (t[1] - upright[1]) * share, upright[2] + (t[2] - upright[2]) * share], t);
    const te = vNormalize([2 * t[0] - tp[0], 2 * t[1] - tp[1], 2 * t[2] - tp[2]], t);
    const dPelvis = qNormalize(qMul(basisFromLines(xHip, tp, 'x'), qConj(restPelvis)));
    const dThorax = qNormalize(qMul(basisFromLines(xSh, te, 't'), qConj(restThorax)));
    trunkChain.forEach((b, k) => {
      const f = trunkChain.length > 1 ? k / (trunkChain.length - 1) : 1;
      wr[b] = qNormalize(qMul(qSlerp(dPelvis, dThorax, f), info.restWorldRot[b]));
    });
    // head from the ear line and the ear-to-nose line, both lifted like any other segment
    if (neckChain.length) {
      const hc = Math.min(segConf[SEG.ears][i], segConf[SEG.face][i]);
      let dHead = lastHead;
      if (hc >= 0.5 && !planar) {
        const Xh = vNormalize(dirW(SEG.ears, i));
        const up = orthoTo(vCross(dirW(SEG.face, i), Xh), Xh, [0, 1, 0]);
        dHead = qNormalize(qMul(quatFromBasis(Xh, up, vCross(Xh, up)), qConj(headNeutral)));
      } else if (planar || i === 0) {
        dHead = dThorax;
      }
      lastHead = dHead;
      neckChain.forEach((b, k) => {
        const f = (k + 1) / neckChain.length;
        wr[b] = qNormalize(qMul(qSlerp(dThorax, dHead, f), info.restWorldRot[b]));
      });
    }
    // clavicles carry the tilt of the shoulder line the thorax (trunk-primary) could not take
    const lineNow = qRotate(dThorax, restShLine);
    const delta = qFromTo(vNormalize(lineNow), vNormalize(xSh));
    for (const side of ['Left', 'Right']) {
      if (!has(`${side}Shoulder`)) continue;
      const b = ix(`${side}Shoulder`);
      wr[b] = qNormalize(qMul(delta, qMul(dThorax, info.restWorldRot[b])));
    }
    worldRot[i] = wr;
    // raw hinge candidates
    limbs.forEach((l, li) => {
      const [su, sl, se] = segOf(l);
      const dU = dirW(su, i), dL = dirW(sl, i);
      const pa = info.parent[l.upper];
      const parentW = pa >= 0 ? wr[pa] ?? info.restWorldRot[pa] : ([0, 0, 0, 1] as Quat);
      const base = qMul(parentW, info.restLocal[l.upper]);
      const pred = qRotate(qMul(qFromTo(qRotate(base, [0, 1, 0]), vNormalize(dU)), base), l.hingeUpper);
      const cr = vCross(dU, dL);
      const sn = vLen(cr);
      const c = Math.min(segConf[su][i], segConf[sl][i]);
      let wRaw = c * smoothstep((sn - 0.14) / (0.42 - 0.14));
      const raw: Vec3 = sn > 1e-9 ? [cr[0] / sn, cr[1] / sn, cr[2] / sn] : pred;
      if (l.kind === 'leg' && vDot(raw, pred) < 0) wRaw = 0; // a knee bending backward is noise, not anatomy
      const acc = hingeAcc[li];
      const wPred = 0.15;
      let hx = raw[0] * wRaw + pred[0] * wPred, hy = raw[1] * wRaw + pred[1] * wPred, hz = raw[2] * wRaw + pred[2] * wPred;
      let wTot = wRaw + wPred;
      if (l.kind === 'leg' && !planar) {
        // straight leg: the foot says which way the knee faces
        const f = dirW(se, i);
        const leg = vNormalize([dU[0] + dL[0], dU[1] + dL[1], dU[2] + dL[2]], dU);
        const hf = vCross(f, leg);
        const wf = 0.3 * segConf[se][i] * smoothstep(vLen(hf) / 0.5);
        if (vLen(hf) > 1e-9) {
          const nf = vNormalize(hf);
          hx += nf[0] * wf;
          hy += nf[1] * wf;
          hz += nf[2] * wf;
          wTot += wf;
        }
      }
      acc[i * 4] = hx;
      acc[i * 4 + 1] = hy;
      acc[i * 4 + 2] = hz;
      acc[i * 4 + 3] = wTot;
    });
  }

  // ---- pass B: hinge axes smoothed over time by their own weights (normalised convolution)
  const sigmaT = Math.max(1, 30 / d.dt_ms);
  const rad = Math.ceil(3 * sigmaT);
  const kern = new Float64Array(2 * rad + 1);
  for (let k = -rad; k <= rad; k++) kern[k + rad] = gaussWeight(k / sigmaT);
  const hinge: Float64Array[] = limbs.map((_, li) => {
    const out = new Float64Array(n * 3);
    const acc = hingeAcc[li];
    for (let i = 0; i < n; i++) {
      let x = 0, y = 0, z = 0;
      for (let k = -rad; k <= rad; k++) {
        const j = Math.min(n - 1, Math.max(0, i + k));
        x += kern[k + rad] * acc[j * 4];
        y += kern[k + rad] * acc[j * 4 + 1];
        z += kern[k + rad] * acc[j * 4 + 2];
      }
      const v = vNormalize([x, y, z], [acc[i * 4], acc[i * 4 + 1], acc[i * 4 + 2]]);
      out.set(v, i * 3);
    }
    return out;
  });

  // ---- pass C: limb rotations, hands and feet, conversion to parent-relative poses
  for (let i = 0; i < n; i++) {
    const wr = worldRot[i];
    limbs.forEach((l, li) => {
      const [su, sl, se] = segOf(l);
      const dU = vNormalize(dirW(su, i)), dL = vNormalize(dirW(sl, i));
      const h: Vec3 = [hinge[li][i * 3], hinge[li][i * 3 + 1], hinge[li][i * 3 + 2]];
      wr[l.upper] = frameRot([0, 1, 0], l.hingeUpper, dU, h);
      wr[l.lower] = frameRot([0, 1, 0], l.hingeLower, dL, h);
      if (l.end >= 0) {
        const hingeEnd = qRotate(qConj(info.restWorldRot[l.end]), l.hingeRest);
        const dE = vNormalize(dirW(se, i));
        if (l.kind === 'leg') {
          wr[l.end] = segConf[se][i] >= 0.5 && !planar ? frameRot([0, 1, 0], hingeEnd, dE, h) : qMul(wr[l.lower]!, info.restLocal[l.end]);
        } else {
          const kn = l.side === 'Left' ? SEG.knuckle_l : SEG.knuckle_r;
          const across = qRotate(qConj(info.restWorldRot[l.end]), [0, 0, 1]);
          wr[l.end] = Math.min(segConf[se][i], segConf[kn][i]) >= 0.5 && !planar ? frameRot([0, 1, 0], across, dE, dirW(kn, i)) : qMul(wr[l.lower]!, info.restLocal[l.end]);
        }
      }
    });
    // parent-relative poses, in skeleton order so parents are final first
    const full: Quat[] = new Array(info.n);
    for (let b = 0; b < info.n; b++) {
      const pa = info.parent[b];
      const parentW = pa >= 0 ? full[pa] : null;
      if (wr[b]) {
        full[b] = wr[b]!;
        setPose(track, i, cols[b], qNormalize(poseFromWorld(info, b, parentW, wr[b]!)));
      } else {
        full[b] = parentW ? qMul(parentW, info.restLocal[b]) : info.restLocal[b];
      }
    }
  }
  makeTrackContinuous(track);

  // ---- root: hip midpoint in the image, scaled to the rig by leg length
  const legs = limbs.filter((l) => l.kind === 'leg');
  const rigLeg = legs.length ? legs.reduce((s, l) => s + l.l1 + l.l2, 0) / legs.length : 1;
  const personLegPx = 0.5 * (lpx[SEG.thigh_l] + lpx[SEG.shank_l] + lpx[SEG.thigh_r] + lpx[SEG.shank_r]);
  const pxPerRig = personLegPx / rigLeg;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) {
    mx += img[(i * NP + P_HIP) * 3];
    my += img[(i * NP + P_HIP) * 3 + 1];
  }
  mx /= n;
  my /= n;
  const drift: Vec3 = [0, 0, 0];
  let slope = 0;
  if (opt.root_motion === 'in_place' && n > 2) {
    let st = 0, stt = 0;
    const tm = (n - 1) / 2;
    for (let i = 0; i < n; i++) {
      st += (i - tm) * (img[(i * NP + P_HIP) * 3] - mx);
      stt += (i - tm) * (i - tm);
    }
    slope = stt > 0 ? st / stt : 0; // px per tick
    const v = (slope / pxPerRig / d.dt_ms) * 1000;
    drift[0] = B.r[0] * v;
    drift[2] = B.r[2] * v;
  }
  for (let i = 0; i < n; i++) {
    const x = (img[(i * NP + P_HIP) * 3] - mx - slope * (i - (n - 1) / 2)) / pxPerRig;
    const y = (img[(i * NP + P_HIP) * 3 + 1] - my) / pxPerRig;
    track.root[i * 3] = B.r[0] * x;
    track.root[i * 3 + 1] = y;
    track.root[i * 3 + 2] = B.r[2] * x;
  }

  // ---- ground calibration: the low ankle percentile is the rest ankle height
  let groundShift = 0;
  if (legs.length) {
    const lows: number[] = [];
    const ankle = (posed: ReturnType<typeof fkTrack>, l: Limb): Vec3 => (l.end >= 0 ? posed.pos[l.end] : boneTail(info, posed, l.lower));
    const rest = fkTrack(info, newRigTrack(track.bones, 1, d.dt_ms, false), cols, 0);
    const restAnkle = Math.min(...legs.map((l) => ankle(rest, l)[1]));
    for (let i = 0; i < n; i++) {
      const posed = fkTrack(info, track, cols, i);
      lows.push(Math.min(...legs.map((l) => ankle(posed, l)[1])));
    }
    groundShift = restAnkle - percentile(lows, opt.ground_percentile);
    for (let i = 0; i < n; i++) track.root[i * 3 + 1] += groundShift;
  }

  // ---- reprojection residual of the solved rig against the landmarks
  const pairs: [string, number, boolean][] = [
    ['LeftUpperArm', LM.left_shoulder, false], ['RightUpperArm', LM.right_shoulder, false], ['LeftLowerArm', LM.left_elbow, false], ['RightLowerArm', LM.right_elbow, false],
    ['LeftLowerArm', LM.left_wrist, true], ['RightLowerArm', LM.right_wrist, true], ['LeftUpperLeg', LM.left_hip, false], ['RightUpperLeg', LM.right_hip, false],
    ['LeftLowerLeg', LM.left_knee, false], ['RightLowerLeg', LM.right_knee, false], ['LeftLowerLeg', LM.left_ankle, true], ['RightLowerLeg', LM.right_ankle, true],
  ];
  let se2 = 0, sw = 0;
  const step = Math.max(1, Math.floor(n / 64));
  for (let i = 0; i < n; i += step) {
    const posed = fkTrack(info, track, cols, i);
    const hipMid: Vec3 = [(posed.pos[ix('LeftUpperLeg')]?.[0] ?? 0) / 2 + (posed.pos[ix('RightUpperLeg')]?.[0] ?? 0) / 2, (posed.pos[ix('LeftUpperLeg')]?.[1] ?? 0) / 2 + (posed.pos[ix('RightUpperLeg')]?.[1] ?? 0) / 2, (posed.pos[ix('LeftUpperLeg')]?.[2] ?? 0) / 2 + (posed.pos[ix('RightUpperLeg')]?.[2] ?? 0) / 2];
    for (const [bone, lmk, tail] of pairs) {
      if (!has(bone)) continue;
      const p = tail ? boneTail(info, posed, ix(bone)) : posed.pos[ix(bone)];
      const rel = vSub(p, hipMid);
      const px = vDot(rel, B.r) * pxPerRig, py = vDot(rel, B.u) * pxPerRig;
      const ox = img[(i * NP + lmk) * 3] - img[(i * NP + P_HIP) * 3], oy = img[(i * NP + lmk) * 3 + 1] - img[(i * NP + P_HIP) * 3 + 1];
      const c = conf[i * NP + lmk];
      se2 += c * ((px - ox) ** 2 + (py - oy) ** 2);
      sw += c;
    }
  }

  return {
    track,
    info,
    limbs,
    diagnostics: {
      ticks: n,
      bones: track.bones.slice(),
      planar,
      px_per_metre: pxPerMetre,
      px_per_rig_metre: pxPerRig,
      heading_deg: headingDeg,
      depth_sign_flips: flips,
      hint_sigma: hintSigma.length ? median(hintSigma) : 0,
      overlong_ratio: samples ? overlong / samples : 0,
      reprojection_rms_px: sw > 0 ? Math.sqrt(se2 / sw) : 0,
      root_drift: drift,
      ground_shift_m: groundShift,
      depth_axis: [B.t[0], 0, B.t[2]],
    },
  };
}

function gaussWeight(x: number): number {
  return exp(-0.5 * x * x);
}

/**
 * Stage 7: timing and quantisation. Turns picked key ticks into a `MotionClip`:
 *  - integer `rel_durations` on a display unit that is a whole number of base ticks
 *    (frame k is shown for rel_duration[k] / fps seconds, fps = 1000 / unit), with the
 *    anticipation hold stretched and the smear interval shortened;
 *  - the root quantised to whole texels;
 *  - planted feet snapped so that a foot in contact lands on the same texel at every
 *    contact key (for a travelling clip: the same texel of the ground it stands on, the
 *    travel between keys being a whole number of texels), with the legs re-solved by
 *    2-bone IK against the quantised root.
 */
import { BASE_TICK_MS, MotionClip, assertValid, roundHalfUp, type Quat, type Vec3 } from '@sakugra/contracts';
import type { ContactResult } from './contacts.ts';
import { IK_LIMITS, reachInterval, solveTwoBone, type IkLimits, type Limb } from './ik.ts';
import type { KeyPickResult } from './keys.ts';
import { hyp, imod } from './math3.ts';
import { boneTail, fk, fkTrack, getPose, poseFromWorld, trackColumns, type Posed, type RigTrack, type SkelInfo } from './skeleton.ts';
import { qNormalize, qRotate } from '@sakugra/contracts';

export interface TimingOptions {
  /** Share by which the anticipation hold is stretched and the smear interval shortened. */
  exaggeration: number;
  /** Display unit in ms (a multiple of the base tick), or 'auto' for the coarsest unit that fits. */
  unit_ms: number | 'auto';
  /** 'auto' accepts a unit when no frame's duration moves by more than this share. */
  tolerance: number;
}

export const TIMING_DEFAULTS: TimingOptions = { exaggeration: 0.25, unit_ms: 'auto', tolerance: 0.12 };

export interface TimingResult {
  unit_ms: number;
  fps: number;
  rel_durations: number[];
  /** Captured interval after each key and the interval the durations aim for, ms. */
  captured_ms: number[];
  intended_ms: number[];
  /** Sum of rel_duration * unit, ms. */
  display_ms: number;
}

/** Integer relative durations for keys at `t_ms` (strictly increasing, on the base tick). */
export function relDurations(t_ms: number[], period_ms: number, periodic: boolean, reasons: string[], o: Partial<TimingOptions> = {}): TimingResult {
  const opt = { ...TIMING_DEFAULTS, ...o };
  const K = t_ms.length;
  const tick = BASE_TICK_MS;
  const captured = t_ms.map((t, k) => (k + 1 < K ? t_ms[k + 1] - t : periodic ? t_ms[0] + period_ms - t : Math.max(tick, period_ms - t)));
  const e = periodic ? 0 : Math.max(0, Math.min(0.9, opt.exaggeration));
  const intended = captured.map((d, k) => {
    const f = reasons[k] === 'anticipation' ? 1 + e : reasons[k] === 'smear' ? 1 - e : 1;
    return Math.max(tick, Math.round((d * f) / tick) * tick);
  });
  const total = intended.reduce((a, b) => a + b, 0);
  const tryUnit = (u: number): number[] | null => {
    const rel = intended.map((d) => Math.max(1, Math.round(d / u)));
    if (periodic && rel.reduce((a, b) => a + b, 0) * u !== total) return null;
    for (let k = 0; k < K; k++) if (Math.abs(rel[k] * u - intended[k]) > opt.tolerance * intended[k] + 1e-9) return null;
    return rel;
  };
  let unit = tick;
  let rel: number[] | null = null;
  if (opt.unit_ms === 'auto') {
    for (let m = Math.floor(Math.min(...intended) / tick); m >= 1 && !rel; m--) {
      rel = tryUnit(m * tick);
      if (rel) unit = m * tick;
    }
  } else {
    if (opt.unit_ms % tick !== 0 || opt.unit_ms <= 0) throw new Error(`relDurations: unit ${opt.unit_ms} ms is not a multiple of the ${tick} ms base tick`);
    unit = opt.unit_ms;
    rel = intended.map((d) => Math.max(1, Math.round(d / unit)));
  }
  if (!rel) {
    unit = tick;
    rel = intended.map((d) => d / tick);
  }
  return { unit_ms: unit, fps: 1000 / unit, rel_durations: rel, captured_ms: captured, intended_ms: intended, display_ms: rel.reduce((a, b) => a + b, 0) * unit };
}

export interface ClipBuildOptions {
  id: string;
  cell: [number, number];
  metres_per_texel: number;
  /** Travel velocity the clip stands for, m/s; 'contacts' takes the travel the contact stage found. */
  nominal_velocity: Vec3 | 'contacts';
  /** Loops: round the velocity so one period travels a whole number of texels. */
  quantize_velocity: boolean;
  view_bias: number;
  timing: Partial<TimingOptions>;
  /** Explicit rel_duration per key index (Curve Lab retime). */
  retime: Record<number, number>;
  ik: IkLimits;
  spring: { wn: number; zeta: number } | null;
}

export const CLIP_BUILD_DEFAULTS: ClipBuildOptions = {
  id: 'clip',
  cell: [96, 96],
  metres_per_texel: 0.026,
  nominal_velocity: 'contacts',
  quantize_velocity: true,
  view_bias: 0,
  timing: {},
  retime: {},
  ik: IK_LIMITS,
  spring: null,
};

export interface ClipBuildDiagnostics {
  timing: TimingResult;
  nominal_velocity: Vec3;
  /** Texels the loop travels per period along x and z (0 for a clip that does not travel). */
  stride_texels: [number, number];
  /** Largest distance the root moved when it was put on the texel grid, texels. */
  max_root_snap_texels: number;
  /** Keys whose root had to drop a texel so a planted foot stayed in reach. */
  lowered_keys: number;
  /** Planted-foot targets that stayed out of reach even so. */
  unreachable_feet: number;
  /**
   * Time of the first key on the dense track, ms. A loop's clip starts on its first key
   * (`keys[0].t_ms` is 0): where a loop begins is free, and the cloth's loop state and the
   * sheet's frame 0 are both defined at clip tick 0. Always 0 for a one-shot.
   */
  phase_ms: number;
  /** World position of each foot at each key after snapping: feet[key][foot]. */
  feet: [Vec3, Vec3][];
  /** Whole-texel travel of the ground under the sprite at each key, texels [x, z]. */
  travel_texels: [number, number][];
}

/** Stage 7: build the MotionClip from the dense track and the picked keys. */
export function buildClip(info: SkelInfo, limbs: Limb[], track: RigTrack, picked: KeyPickResult, contacts: ContactResult | null, o: Partial<ClipBuildOptions> & { id: string }): { clip: MotionClip; diagnostics: ClipBuildDiagnostics } {
  const opt: ClipBuildOptions = { ...CLIP_BUILD_DEFAULTS, ...o };
  const mpt = opt.metres_per_texel;
  const n = track.n;
  const tick = track.tick_ms;
  if (tick !== BASE_TICK_MS) throw new Error(`buildClip: the dense track must run on the ${BASE_TICK_MS} ms base tick, got ${tick}`);
  const period_ms = n * tick;
  const per = track.periodic;
  const cols = trackColumns(info, track);
  const ticks = picked.keys.map((k) => k.tick);
  const t_ms = ticks.map((t) => t * tick);

  // ---- travel on the texel grid
  let vel: Vec3 = opt.nominal_velocity === 'contacts' ? (contacts ? [contacts.travel[0], 0, contacts.travel[2]] : [0, 0, 0]) : [opt.nominal_velocity[0], opt.nominal_velocity[1], opt.nominal_velocity[2]];
  const stride: [number, number] = [0, 0];
  if (per && opt.quantize_velocity) {
    const T = period_ms / 1000;
    stride[0] = roundHalfUp((vel[0] * T) / mpt);
    stride[1] = roundHalfUp((vel[2] * T) / mpt);
    vel = [(stride[0] * mpt) / T, vel[1], (stride[1] * mpt) / T];
  }
  /** Whole texels the ground has moved under the sprite by clip time `ms` (may exceed one period). */
  const travelTexels = (ms: number): [number, number] => [roundHalfUp((vel[0] * ms) / 1000 / mpt), roundHalfUp((vel[2] * ms) / 1000 / mpt)];

  const timing = relDurations(t_ms, period_ms, per, picked.keys.map((k) => k.reason), opt.timing);
  for (const key of Object.keys(opt.retime)) {
    const k = Number(key);
    const v = opt.retime[k];
    if (!(k >= 0 && k < ticks.length) || !Number.isInteger(v) || v < 1) throw new Error(`buildClip: retime of key ${key} to ${String(v)} is not valid`);
    timing.rel_durations[k] = v;
  }
  timing.display_ms = timing.rel_durations.reduce((a, b) => a + b, 0) * timing.unit_ms;

  // ---- keys: quantised root, snapped planted feet, legs re-solved
  const legs: [Limb, Limb] | null = (() => {
    const l = limbs.find((x) => x.id === 'leg_l'), r = limbs.find((x) => x.id === 'leg_r');
    return l && r ? [l, r] : null;
  })();
  const ankle = (p: Posed, l: Limb): Vec3 => (l.end >= 0 ? p.pos[l.end] : boneTail(info, p, l.lower));
  const runOf = (foot: number, t: number): { start: number; len: number } | null => {
    if (!contacts) return null;
    for (const r of contacts.runs) if (r.foot === foot && imod(t - r.start, n) < r.len && (per || t >= r.start)) return r;
    return null;
  };
  const phase = per ? t_ms[0] : 0;
  const diag: ClipBuildDiagnostics = { timing, nominal_velocity: vel, stride_texels: stride, phase_ms: phase, max_root_snap_texels: 0, lowered_keys: 0, unreachable_feet: 0, feet: [], travel_texels: [] };
  const rows: Quat[][] = [];
  const roots: [number, number, number][] = [];
  ticks.forEach((t) => {
    const dense = fkTrack(info, track, cols, t);
    const pose: Quat[] = track.bones.map((_, k) => getPose(track, t, k));
    const rootTex: [number, number, number] = [roundHalfUp(track.root[t * 3] / mpt), roundHalfUp(track.root[t * 3 + 1] / mpt), roundHalfUp(track.root[t * 3 + 2] / mpt)];
    diag.max_root_snap_texels = Math.max(diag.max_root_snap_texels, hyp(rootTex[0] - track.root[t * 3] / mpt, rootTex[1] - track.root[t * 3 + 1] / mpt, rootTex[2] - track.root[t * 3 + 2] / mpt));
    const here = travelTexels(t * tick);
    diag.travel_texels.push(here);
    const feet: [Vec3, Vec3] = [[0, 0, 0], [0, 0, 0]];
    if (legs) {
      // where each foot has to be
      const targets = legs.map((l, f): { p: Vec3; planted: boolean } => {
        const r = runOf(f, t);
        if (!r) return { p: ankle(dense, l), planted: false };
        const first = ankle(fkTrack(info, track, cols, r.start), l);
        const tau = imod(t - r.start, n);
        const a = travelTexels(r.start * tick), b = travelTexels((r.start + tau) * tick);
        return { p: [first[0] - (b[0] - a[0]) * mpt, first[1], first[2] - (b[1] - a[1]) * mpt], planted: true };
      });
      const poseOf = (b: number): Quat | null => (cols[b] >= 0 ? pose[cols[b]] : null);
      let posed = fk(info, poseOf, [rootTex[0] * mpt, rootTex[1] * mpt, rootTex[2] * mpt]);
      const dmax = legs.map((l) => reachInterval(l.l1, l.l2, opt.ik)[1]);
      const outOfReach = (): boolean => legs.some((l, f) => targets[f].planted && hyp(posed.pos[l.upper][0] - targets[f].p[0], posed.pos[l.upper][1] - targets[f].p[1], posed.pos[l.upper][2] - targets[f].p[2]) > dmax[f] + 1e-12);
      let lowered = 0;
      while (outOfReach() && lowered < 4) {
        rootTex[1] -= 1;
        lowered++;
        posed = fk(info, poseOf, [rootTex[0] * mpt, rootTex[1] * mpt, rootTex[2] * mpt]);
      }
      if (lowered) diag.lowered_keys++;
      legs.forEach((l, f) => {
        const hinge = qRotate(dense.rot[l.upper], l.hingeUpper);
        const r = solveTwoBone(l, posed.pos[l.upper], targets[f].p, hinge, opt.ik);
        if (r.clamped && targets[f].planted) diag.unreachable_feet++;
        const pa = info.parent[l.upper];
        pose[cols[l.upper]] = qNormalize(poseFromWorld(info, l.upper, pa >= 0 ? posed.rot[pa] : null, r.upper));
        pose[cols[l.lower]] = qNormalize(poseFromWorld(info, l.lower, r.upper, r.lower));
        if (l.end >= 0 && cols[l.end] >= 0) pose[cols[l.end]] = qNormalize(poseFromWorld(info, l.end, r.lower, dense.rot[l.end]));
        feet[f] = r.end;
      });
    }
    diag.feet.push(feet);
    rows.push(pose);
    roots.push(rootTex);
  });
  // hemisphere continuity along the keys
  for (let k = 1; k < rows.length; k++) {
    for (let b = 0; b < rows[k].length; b++) {
      const p = rows[k - 1][b], q = rows[k][b];
      if (p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0) rows[k][b] = [-q[0], -q[1], -q[2], -q[3]];
    }
  }
  const clip: MotionClip = {
    id: opt.id,
    fps: timing.fps,
    base_tick_ms: BASE_TICK_MS,
    periodic: per,
    period_ms,
    nominal_velocity: vel,
    view_bias: opt.view_bias,
    cell: opt.cell,
    bones: track.bones.slice(),
    keys: picked.keys.map((k, i) => ({ t_ms: t_ms[i] - phase, rel_duration: timing.rel_durations[i], root_texels: roots[i], rot: rows[i], flags: { ...k.flags } })),
    ...(opt.spring ? { spring: { wn: opt.spring.wn, zeta: opt.spring.zeta } } : {}),
  };
  assertValid(MotionClip, clip, opt.id);
  return { clip, diagnostics: diag };
}

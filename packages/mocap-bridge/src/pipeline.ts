/**
 * The locked 8-stage order, end to end:
 *   1 `.landmarks.json` capture -> 2 zero-phase Butterworth -> 3 FK rig solve ->
 *   4 foot contacts + planted-foot lock -> 5 dense-track cartoon filter ->
 *   6 DP key picker -> 7 timing + texel quantisation -> 8 spring fit.
 *
 * Stages 1 to 5 run once and are cached; stages 6 to 8 are a pure function of that cache,
 * the options and the Curve Lab overrides, so dragging a key in the studio re-derives the
 * clip deterministically without touching the capture again.
 */
import type { MotionClip, SkeletonSpec, Vec3 } from '@sakugra/contracts';
import { cartoonFilter, type CartoonDiagnostics, type CartoonOptions, type EffectorCurve } from './cartoon.ts';
import { chooseGaitCycle, detectContacts, extractCycle, lockFeet, type ContactOptions, type ContactResult, type GaitCycleOptions, type LockDiagnostics } from './contacts.ts';
import { conditionLandmarks, resampleLandmarks, type ConditionDiagnostics, type ConditionOptions } from './filter.ts';
import type { Limb } from './ik.ts';
import { KEY_PICK_DEFAULTS, pickKeys, withKeyTicks, type KeyPickOptions, type KeyPickResult, type SilhouetteOptions } from './keys.ts';
import type { LandmarkTrack } from './landmarks.ts';
import type { RigTrack, SkelInfo } from './skeleton.ts';
import { solveRig, type SolverDiagnostics, type SolverOptions } from './solver.ts';
import { fitSpring, type SpringFit } from './spring.ts';
import { buildClip, type ClipBuildDiagnostics, type TimingOptions } from './timing.ts';

export const PIPELINE_TICK_MS = 5;

/**
 * Curve Lab overrides. Pins act first, whatever their place in the list: they decide which
 * keys exist. Moves and retimes then apply in the order given and name a key by its index
 * in the clip as the pins left it. On a mirrored gait a move or retime of a key applies to
 * its partner half a cycle away as well. An override that cannot be honoured throws; the
 * earlier result is never modified.
 */
export type KeyOverride =
  /** Force a key at this tick; the picker re-derives the others around it. */
  | { kind: 'pin'; tick: number }
  /** Move key `key` (index in the derived clip) to `to_tick`; every other key stays where it is. */
  | { kind: 'move'; key: number; to_tick: number }
  /** Hold key `key` for `rel_duration` display units. */
  | { kind: 'retime'; key: number; rel_duration: number };

export interface PipelineOptions {
  id: string;
  cell: [number, number];
  metres_per_texel: number;
  rest_pose?: Record<string, number[]>;
  /** 'auto' cuts one gait cycle out of a travelling capture and loops it; 'none' keeps the capture as a one-shot. */
  loop: 'auto' | 'none' | { start_ms: number; period_ms: number };
  /** What 'auto' accepts as a gait (travel speed, period range). */
  gait: Partial<GaitCycleOptions>;
  filter: Partial<ConditionOptions>;
  solver: Partial<SolverOptions>;
  contacts: Partial<ContactOptions>;
  cartoon: Partial<CartoonOptions>;
  keys: Partial<Omit<KeyPickOptions, 'silhouette'>> & { silhouette?: Partial<SilhouetteOptions> };
  timing: Partial<TimingOptions>;
  /** A weapon fixed to a bone: `tip` (and optional `base`) in that bone's local frame. */
  weapon: { bone: string; tip: Vec3; base?: Vec3 } | null;
  nominal_velocity: Vec3 | 'contacts';
  quantize_velocity: boolean;
  view_bias: number;
  /** 'auto' attaches the fitted spring to one-shots when the fit is good; or give it, or switch it off. */
  spring: 'auto' | 'none' | { wn: number; zeta: number };
  /** Largest free-run error at which an automatic spring fit is kept. */
  spring_max_error: number;
  overrides: KeyOverride[];
}

export const PIPELINE_DEFAULTS: PipelineOptions = {
  id: 'clip',
  cell: [96, 96],
  metres_per_texel: 0.026,
  loop: 'auto',
  gait: {},
  filter: {},
  solver: {},
  contacts: {},
  cartoon: {},
  keys: {},
  timing: {},
  weapon: null,
  nominal_velocity: 'contacts',
  quantize_velocity: true,
  view_bias: 0,
  spring: 'auto',
  spring_max_error: 0.2,
  overrides: [],
};

/** Everything stages 6 to 8 need: the result of stages 1 to 5. */
export interface DenseCache {
  info: SkelInfo;
  limbs: Limb[];
  /** Stage 4 output (locked, not exaggerated) and stage 5 output, both on the 5 ms tick. */
  raw: RigTrack;
  track: RigTrack;
  contacts: ContactResult;
  /** End-effector curves before and after the cartoon filter (the Curve Lab overlay). */
  effectors: EffectorCurve[];
}

export interface PipelineDiagnostics {
  condition: ConditionDiagnostics | null;
  solver: SolverDiagnostics | null;
  /** Ticks cut out of the capture when it was looped (and the period the strikes alone suggested). */
  loop: { start_tick: number; ticks: number; strike_period_ticks: number | null } | null;
  lock: LockDiagnostics | null;
  cartoon: CartoonDiagnostics | null;
}

export interface DerivedClip {
  clip: MotionClip;
  keys: KeyPickResult;
  build: ClipBuildDiagnostics;
  spring: SpringFit | null;
}

export interface PipelineResult extends DerivedClip {
  cache: DenseCache;
  diagnostics: PipelineDiagnostics;
  options: PipelineOptions;
}

function resolve(o: Partial<PipelineOptions> & { id: string }): PipelineOptions {
  return { ...PIPELINE_DEFAULTS, ...o };
}

/** Stages 1 to 5: capture to exaggerated dense track. */
export function runDenseStages(capture: LandmarkTrack, skeleton: SkeletonSpec, o: Partial<PipelineOptions> & { id: string }): { cache: DenseCache; diagnostics: PipelineDiagnostics } {
  const opt = resolve(o);
  const cond = conditionLandmarks(capture, opt.filter);
  const dense = resampleLandmarks(cond.dense, PIPELINE_TICK_MS);
  const solved = solveRig(dense, skeleton, { ...opt.solver, ...(opt.rest_pose ? { rest_pose: opt.rest_pose } : {}) });
  const { info, limbs } = solved;
  let track = solved.track;
  // along the camera axis a monocular capture measured nothing: contacts and lock are told
  const contactOpt: Partial<ContactOptions> = { root_depth_axis: solved.diagnostics.depth_axis, ...opt.contacts };
  let contacts = detectContacts(info, limbs, track, contactOpt);
  let loop: PipelineDiagnostics['loop'] = null;
  if (opt.loop === 'auto') {
    const cyc = chooseGaitCycle(info, limbs, track, contacts, opt.gait);
    if (cyc) loop = { start_tick: cyc.start, ticks: cyc.n, strike_period_ticks: cyc.strike_period_ticks };
  } else if (opt.loop !== 'none') {
    const start = Math.round(opt.loop.start_ms / PIPELINE_TICK_MS), ticks = Math.round(opt.loop.period_ms / PIPELINE_TICK_MS);
    loop = { start_tick: start, ticks, strike_period_ticks: null };
  }
  if (loop) {
    track = extractCycle(track, loop.start_tick, loop.ticks);
    contacts = detectContacts(info, limbs, track, contactOpt);
  }
  const lock = lockFeet(info, limbs, track, contacts, contactOpt);
  const cartoon = cartoonFilter(info, limbs, lock.track, contacts.contact, { ...(opt.weapon ? { weapon: { bone: opt.weapon.bone, tip: opt.weapon.tip } } : {}), ...opt.cartoon });
  return {
    cache: { info, limbs, raw: lock.track, track: cartoon.track, contacts, effectors: cartoon.effectors },
    diagnostics: { condition: cond.diagnostics, solver: solved.diagnostics, loop, lock: lock.diagnostics, cartoon: cartoon.diagnostics },
  };
}

/** Stages 6 to 8 from the cache. Pure and deterministic: same cache, options and overrides, same clip. */
export function deriveClip(cache: DenseCache, o: Partial<PipelineOptions> & { id: string }, overrides: KeyOverride[] = o.overrides ?? []): DerivedClip {
  const opt = resolve(o);
  const { info, limbs, track, contacts } = cache;
  const silhouette: SilhouetteOptions = {
    ...KEY_PICK_DEFAULTS.silhouette,
    cell: opt.cell,
    metres_per_texel: opt.metres_per_texel,
    segments: opt.weapon ? [{ bone: opt.weapon.bone, a: opt.weapon.base ?? [0, 0, 0], b: opt.weapon.tip, radius_m: 0.02 }] : [],
    ...(opt.keys.silhouette ?? {}),
  };
  const pins = overrides.filter((v): v is Extract<KeyOverride, { kind: 'pin' }> => v.kind === 'pin').map((v) => v.tick);
  for (const t of pins) if (!Number.isInteger(t) || t < 0 || t >= track.n) throw new Error(`override pin: tick ${t} is outside the clip (0..${track.n - 1})`);
  let picked = pickKeys(info, track, contacts, {
    ...opt.keys,
    silhouette,
    action_point: opt.keys.action_point ?? (opt.weapon ? { bone: opt.weapon.bone, local: opt.weapon.tip } : null),
    extra_pins: [...(opt.keys.extra_pins ?? []), ...pins],
  });
  // moves: the named key goes where it is put, its mirror partner with it, nothing else changes
  const retime: Record<number, number> = {};
  for (const ov of overrides) {
    if (ov.kind === 'move') {
      const K = picked.keys.length;
      if (!Number.isInteger(ov.key) || ov.key < 0 || ov.key >= K) throw new Error(`override move: there is no key ${ov.key} (the clip has ${K})`);
      const ticks = picked.keys.map((k) => k.tick);
      const delta = ov.to_tick - ticks[ov.key];
      const moved = [ov.key];
      ticks[ov.key] = ov.to_tick;
      if (picked.symmetric) {
        const partner = (ov.key + K / 2) % K;
        ticks[partner] += delta;
        moved.push(partner);
      }
      picked = withKeyTicks(info, track, contacts, picked, ticks, silhouette, moved);
    } else if (ov.kind === 'retime') {
      const K = picked.keys.length;
      if (!Number.isInteger(ov.key) || ov.key < 0 || ov.key >= K) throw new Error(`override retime: there is no key ${ov.key} (the clip has ${K})`);
      retime[ov.key] = ov.rel_duration;
      if (picked.symmetric) retime[(ov.key + K / 2) % K] = ov.rel_duration;
    }
  }
  // the spring is the captured settle (stage 4), not the exaggerated one: that is the physical
  // behaviour the game re-uses, and the cartoon filter is deliberately not a spring
  const fit = opt.spring === 'auto' && !track.periodic ? fitSpring(info, cache.raw) : null;
  const spring = opt.spring === 'none' ? null : opt.spring === 'auto' ? (fit && fit.error <= opt.spring_max_error ? { wn: fit.wn, zeta: fit.zeta } : null) : opt.spring;
  const built = buildClip(info, limbs, track, picked, contacts, {
    id: opt.id,
    cell: opt.cell,
    metres_per_texel: opt.metres_per_texel,
    nominal_velocity: opt.nominal_velocity,
    quantize_velocity: opt.quantize_velocity,
    view_bias: opt.view_bias,
    timing: opt.timing,
    retime,
    spring,
    ...(opt.contacts.ik ? { ik: opt.contacts.ik } : {}),
  });
  return { clip: built.clip, keys: picked, build: built.diagnostics, spring: fit };
}

/** The whole pipeline: a capture in, a `MotionClip` out. */
export function runPipeline(capture: LandmarkTrack, skeleton: SkeletonSpec, o: Partial<PipelineOptions> & { id: string }): PipelineResult {
  const opt = resolve(o);
  const dense = runDenseStages(capture, skeleton, opt);
  return { ...deriveClip(dense.cache, opt), cache: dense.cache, diagnostics: dense.diagnostics, options: opt };
}

/**
 * Curve Lab: re-derive the clip of an earlier run with a new list of overrides (the list
 * replaces the earlier one). Stages 1 to 5 are not run again.
 */
export function applyKeyOverrides(result: PipelineResult, overrides: KeyOverride[]): PipelineResult {
  const options = { ...result.options, overrides };
  return { ...result, ...deriveClip(result.cache, options, overrides), options };
}

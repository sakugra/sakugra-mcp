/**
 * DSP render graph, voice, instrument, and effect contracts for Sakugra Music.
 *
 * Whole-note offline rendering in Float64 eliminates block-size dependence.
 */
import { clamp01, pow } from '../detMath.ts';
import type { CdB, Sample } from './time.ts';

export const NOTE_ART_CODE = {
  none: 0,
  staccato: 1,
  legato: 2,
  slide: 3,
  accent: 4,
  ghost: 5,
} as const;

export type NoteArtCode = (typeof NOTE_ART_CODE)[keyof typeof NOTE_ART_CODE];

export const BUS_IDS = ['drums', 'bass', 'music', 'foley', 'vo', 'verb'] as const;
export type BusId = (typeof BUS_IDS)[number];

/**
 * Single breakpoint of a deterministic multi-segment envelope or curve (MSEG).
 * Used for synth modulation envelopes, MPE expression lanes, and `MixPlanDuck` curves.
 */
export interface MsegPoint {
  /** Normalized position in `[0..1]` along the cycle or note/duck duration (monotone non-decreasing). */
  readonly t: number;
  /** Target value at `t` (e.g. `[0..1]` unipolar gain/timbre, `[-1..1]` bipolar mod, or cents for MPE pitchBend). */
  readonly v: number;
  /** Optional curvature into the following segment (`0` = linear, `> 0` concave/exp, `< 0` convex/log). */
  readonly curve?: number;
}

/**
 * Pure deterministic MSEG evaluator using `@sakugra/contracts` `detMath`.
 * Points are assumed sorted ascending by `t`. Zero allocations.
 */
export function evalMseg(points: readonly MsegPoint[], t: number): number {
  const len = points.length;
  if (len === 0) return 0;
  if (len === 1 || t <= points[0].t) return points[0].v;
  const last = points[len - 1];
  if (t >= last.t) return last.v;
  for (let i = 1; i < len; i++) {
    const p1 = points[i];
    if (t <= p1.t) {
      const p0 = points[i - 1];
      const dt = p1.t - p0.t;
      if (dt <= 0) return p1.v;
      const u = clamp01((t - p0.t) / dt);
      const c = p0.curve ?? 0;
      let shaped = u;
      if (c > 1e-9) {
        shaped = pow(u, 1 + c);
      } else if (c < -1e-9) {
        shaped = 1 - pow(1 - u, 1 - c);
      }
      return p0.v + (p1.v - p0.v) * shaped;
    }
  }
  return last.v;
}

export const LFO_SHAPES = [
  'sine',
  'triangle',
  'saw',
  'saw_up',
  'saw_down',
  'square',
  's_and_h',
  'mseg',
] as const;
export type LfoShape = (typeof LFO_SHAPES)[number];

/** Deterministic LFO specification supporting free-running Hz or tempo-synced beats via `NoteCtx.spqAt`. */
export interface LfoSpec {
  /** Optional stable identifier referenced by `ModRoute.source` (e.g. `'lfo1'`, `'lfo2'`). */
  readonly id?: string;
  readonly shape: LfoShape;
  /** Free-running frequency in Hz when `syncBeats` is omitted or `sync === 'free'`. */
  readonly rateHz?: number;
  /** Tempo-synced cycle duration in quarter notes (e.g. `0.25` = 16th, `0.5` = 8th, `1` = 1/4, `4` = 1 bar). */
  readonly syncBeats?: number;
  /** Explicit sync mode override (default: `'tempo'` when `syncBeats !== undefined`, else `'free'`). */
  readonly sync?: 'free' | 'tempo';
  /** Initial phase offset in `[0..1)` (default `0`). */
  readonly phase?: number;
  /** Output polarity: `true` = `[-1..1]` (default), `false` = `[0..1]`. */
  readonly bipolar?: boolean;
  /** Reset phase on note-on (`true` default for deterministic whole-note rendering; `false` locks to absolute sample clock). */
  readonly retrigger?: boolean;
  /** Optional one-pole smoothing time constant in milliseconds (useful for `square` and `s_and_h`). */
  readonly smoothMs?: number;
  /** Custom breakpoint curve when `shape === 'mseg'`. */
  readonly mseg?: readonly MsegPoint[];
  /** Optional integer seed salt for deterministic `s_and_h` sequences. */
  readonly seed?: number;
}

export const MOD_SOURCES = [
  'env_amp',
  'env_filt',
  'env_mod',
  'lfo1',
  'lfo2',
  'lfo3',
  'mseg1',
  'mseg2',
  'velocity',
  'keytrack',
  'tension',
  'pitch_bend',
  'timbre',
  'macro1',
  'macro2',
  'macro3',
  'macro4',
] as const;
export type ModSource = (typeof MOD_SOURCES)[number] | (string & {});

export const MOD_TARGETS = [
  'cutoff',
  'resonance',
  'pitch',
  'detune',
  'spread',
  'wt_pos',
  'warp',
  'fold',
  'pulse_width',
  'morph',
  'drive',
  'sub_mix',
  'pan',
  'gain',
  'amp',
  'fm_index',
  'sync_ratio',
  'notch_hz',
  'shimmer',
  'delay_send',
] as const;
export type ModTarget = (typeof MOD_TARGETS)[number] | (string & {});

/** Modulation matrix routing connecting an internal/MPE/automation source to a synth parameter target. */
export interface ModRoute {
  readonly source: ModSource;
  readonly target: ModTarget;
  /** Modulation depth applied to `target` (target-native units or normalized depth). */
  readonly amount: number;
  /** Optional polarity override (`true` = bipolar `[-1..1]`, `false` = unipolar `[0..1]`). */
  readonly bipolar?: boolean;
  /** Optional secondary source scaling `amount` (e.g. `'velocity'`, `'timbre'`, `'tension'`). */
  readonly via?: ModSource;
  /** Optional curvature applied to source prior to scaling (`0` = linear). */
  readonly curve?: number;
}

export const UNISON_DETUNE_CURVES = ['linear', 'jp8k', 'super_exp'] as const;
export type UnisonDetuneCurve = (typeof UNISON_DETUNE_CURVES)[number];

export interface SynthUnison {
  readonly voices: number;
  readonly detuneCents: number;
  readonly spread: number;
}

export interface CompiledNote {
  readonly id: string;
  readonly track: number;
  readonly start: Sample;
  readonly end: Sample;
  readonly midiCents: number;
  readonly velocity: number;
  readonly seed: number;
  readonly art: number;
  /** Optional per-note MPE pitch-bend curve (`t` in `[0..1]` over note duration, `v` in cents; additive, omitted in v1). */
  readonly pitchBend?: readonly MsegPoint[];
  /** Optional per-note MPE timbre / slide (CC74) curve (`t` in `[0..1]` over note duration, `v` in `[0..1]`; additive, omitted in v1). */
  readonly timbre?: readonly MsegPoint[];
}

/** Whole-note stereo buffer in Float64, tail included, placed at `start` samples. */
export interface Voice {
  readonly start: Sample;
  readonly l: Float64Array;
  readonly r: Float64Array;
}

export interface NoteCtx {
  readonly sampleRate: 48000;
  readonly keyTonicPc: number;
  tension(at: Sample): number;
  /** Optional sample-accurate modulation/automation lane lookup at absolute sample `at` (returns `0` when absent). */
  modAt?(laneId: string, at: Sample): number;
  /** Optional exact samples-per-quarter-note lookup at absolute sample `at` (e.g. `24000` at 120 BPM @ 48 kHz) for tempo-synced LFOs/MSEGs. */
  spqAt?(at: Sample): number;
  /** Continuous quarter-note position in the tempo map, for tempo-synced LFOs that run across notes. */
  quartersAt?(at: Sample): number;
}

export interface Instrument<P = unknown> {
  readonly kind: string;
  readonly version: number;
  renderNote(note: CompiledNote, patch: Readonly<P>, ctx: NoteCtx): Voice;
  /** Optional phrase renderer for mono-legato slides and choke groups. */
  renderTrack?(notes: readonly CompiledNote[], patch: Readonly<P>, ctx: NoteCtx): Voice;
}

export interface EffectSpec {
  readonly kind: string;
  readonly version: number;
  readonly params: Readonly<Record<string, number>>;
}

export interface Effect {
  readonly tailSamples: number;
  process(l: Float64Array, r: Float64Array, spec: EffectSpec): void;
}

export interface Bus {
  readonly id: BusId;
  readonly inserts: readonly EffectSpec[];
  readonly sendToVerbCdB: CdB | null;
  readonly gainCdB: CdB;
}

export interface RenderTrack {
  readonly id: string;
  readonly instrument: string;
  readonly patchSha256: string;
  readonly bus: BusId;
  readonly notes: readonly CompiledNote[];
  readonly inserts?: readonly EffectSpec[];
}

export interface RenderGraph {
  readonly engineVersion: string;
  readonly chainVersion: number;
  readonly seed: number;
  readonly length: Sample;
  readonly buses: readonly Bus[];
  readonly tracks: readonly RenderTrack[];
}

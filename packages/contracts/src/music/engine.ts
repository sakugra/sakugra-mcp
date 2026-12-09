/**
 * DSP render graph, voice, instrument, and effect contracts for Sakugra Music.
 *
 * Whole-note offline rendering in Float64 eliminates block-size dependence.
 */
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

export interface CompiledNote {
  readonly id: string;
  readonly track: number;
  readonly start: Sample;
  readonly end: Sample;
  readonly midiCents: number;
  readonly velocity: number;
  readonly seed: number;
  readonly art: number;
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
}

export interface RenderGraph {
  readonly engineVersion: string;
  readonly chainVersion: number;
  readonly seed: number;
  readonly length: Sample;
  readonly buses: readonly Bus[];
  readonly tracks: readonly RenderTrack[];
}

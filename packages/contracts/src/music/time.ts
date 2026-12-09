/**
 * Deterministic integer time, rational tempo conversion, and identity-keyed seed derivation
 * for the Sakugra Music subsystem.
 *
 * All persisted timestamps are exact integers (ticks, samples, frames, centi-dB, permille).
 * Pure integer arithmetic only: no engine transcendentals, no floats in persisted time math.
 */
import { detHash3U32 } from '../computeMode.ts';

export const SAMPLE_RATE = 48_000 as const;
export const VIDEO_FPS = 60 as const;
export const PPQ = 960 as const;
export const SAMPLES_PER_FRAME = 800 as const;

export type Tick = number;
export type Sample = number;
export type Frame = number;
/** Centi-decibels (100 CdB = 1 dB, e.g. -1400 = -14.00 dB). */
export type CdB = number;
/** Parts per thousand (0..1000). */
export type Permille = number;

/**
 * Tempo segment with exact rational samples-per-quarter `spq = [num, den]`.
 * BPM is a display-only derived value; integer sample boundaries are authoritative.
 */
export interface TempoSeg {
  readonly tick: Tick;
  readonly sample: Sample;
  readonly spq: readonly [num: number, den: number];
}

/** Exact integer floor of `(tick - seg.tick) * spq[0] / (PPQ * spq[1])` added to `seg.sample`. */
export function tickToSample(seg: TempoSeg, tick: Tick): Sample {
  const num = seg.spq[0];
  const den = seg.spq[1];
  if (den <= 0 || num <= 0) {
    throw new Error(`tickToSample: invalid rational spq [${num}, ${den}]`);
  }
  const a = (tick - seg.tick) * num;
  const b = PPQ * den;
  const rem = ((a % b) + b) % b;
  return seg.sample + (a - rem) / b;
}

/** Resolve a tick against an ordered tempo map (sorted ascending by `seg.tick`). */
export function tickToSampleFromMap(tempo: readonly TempoSeg[], tick: Tick): Sample {
  if (tempo.length === 0) {
    throw new Error('tickToSampleFromMap: tempo map must not be empty');
  }
  let seg = tempo[0];
  for (let i = 1; i < tempo.length; i++) {
    if (tempo[i].tick <= tick) {
      seg = tempo[i];
    } else {
      break;
    }
  }
  return tickToSample(seg, tick);
}

/** Exact integer floor rule `floor(sample / 800)` mapping 48 kHz samples to 60 fps frames. */
export function sampleToFrame(s: Sample): Frame {
  const rem = ((s % SAMPLES_PER_FRAME) + SAMPLES_PER_FRAME) % SAMPLES_PER_FRAME;
  return (s - rem) / SAMPLES_PER_FRAME;
}

/** Exact frame start sample (`frame * 800`). */
export function frameToSample(f: Frame): Sample {
  return f * SAMPLES_PER_FRAME;
}

/** Display-only milli-BPM derived from a rational `spq = [num, den]`. */
export function spqToBpmMilli(spq: readonly [num: number, den: number]): number {
  const num = spq[0];
  const den = spq[1];
  if (den <= 0 || num <= 0) {
    throw new Error(`spqToBpmMilli: invalid rational spq [${num}, ${den}]`);
  }
  return Math.round((SAMPLE_RATE * 60 * 1000 * den) / num);
}

/** Deterministic 32-bit unsigned string hash (FNV-1a over UTF-16 code units, integer-only). */
export function detHashStringU32(s: string, seed = 2166136261): number {
  let h = seed >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/** Musical identity coordinates for call-order-independent deterministic randomness. */
export interface MusicSeedKey {
  readonly salt: string;
  readonly seed: number;
  readonly trackId: string;
  readonly bar: number;
  readonly step: number;
  readonly purpose: string;
}

/**
 * Derive a uint32 stream seed strictly from musical identity `(salt, seed, trackId, bar, step, purpose)`
 * using `detHashStringU32` and `detHash3U32`. Editing one bar never shifts seeds in another bar.
 */
export function deriveMusicSeed(key: MusicSeedKey): number {
  const saltH = detHashStringU32(key.salt, 0x811c9dc5);
  const trackH = detHashStringU32(key.trackId, (saltH ^ (key.seed >>> 0)) >>> 0);
  const purposeH = detHashStringU32(key.purpose, trackH);
  const mix = detHash3U32(saltH | 0, trackH | 0, purposeH | 0, key.seed | 0);
  return detHash3U32(key.bar | 0, key.step | 0, mix | 0, purposeH | 0);
}

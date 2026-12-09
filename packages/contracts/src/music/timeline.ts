/**
 * Compiled audio-visual timeline contract (`sakugra.av-timeline/1`).
 *
 * Read by both 60 fps frame workers and audio audit gates. Per-frame signals are pure
 * functions of the frame index so chunked worker pools stay bit-identical.
 */
import type { BusId } from './engine.ts';
import type { MeterSeg, PictureAnchorKind, PictureAnchorWant, ScoreAuthorship, SectionRole } from './score.ts';
import type { CdB, Frame, Sample, TempoSeg } from './time.ts';

export interface TimelineEngineVersions {
  readonly composer: string;
  readonly engine: string;
  readonly chain: number;
}

export interface TimelineClock {
  readonly sampleRate: 48000;
  readonly fps: 60;
  readonly samplesPerFrame: 800;
  readonly ppq: 960;
  readonly totalFrames: number;
  readonly totalSamples: number;
  readonly frameRule: 'floor';
}

export interface TimelineBrief {
  readonly arc: string;
  readonly heroes: readonly string[];
  readonly climaxSample: Sample;
}

export interface TimelineCartridges {
  readonly sonic: string;
  readonly visual: readonly string[];
  readonly accents?: readonly string[];
}

export interface TimelineSection {
  readonly id: string;
  readonly role: SectionRole;
  readonly startSample: Sample;
  readonly endSample: Sample;
}

export interface TimelineEvent {
  readonly id: string;
  readonly type: string;
  readonly track: string;
  readonly sample: Sample;
  readonly dur: Sample;
  readonly frame: Frame;
  readonly vel: number;
  readonly communicates?: string;
  readonly data?: Readonly<Record<string, unknown>>;
}

export type TimelineLeadMap = Readonly<Record<string, Readonly<Record<string, number>>>>;

export interface TimelineAnchor {
  readonly frame: Frame;
  readonly kind: PictureAnchorKind;
  readonly want: PictureAnchorWant;
  readonly errorFrames: number;
}

export interface TimelineSignalChannel {
  readonly source: 'measured' | 'intent';
  readonly unit?: string;
  /** Quantized `u16` values in `0..65535`, one entry per frame. */
  readonly data: readonly number[];
}

export interface TimelineSignals {
  readonly encoding: 'u16';
  readonly channels: Readonly<Record<string, TimelineSignalChannel>>;
}

export interface TimelineMasterRender {
  readonly path: string;
  readonly pcmSha256: string;
  readonly lufsCenti: CdB;
  readonly truePeakCdBtp: CdB;
}

export interface TimelineStemRender {
  readonly bus: BusId;
  readonly path: string;
  readonly pcmSha256: string;
}

export interface TimelineRenders {
  readonly master: TimelineMasterRender;
  readonly stems: readonly TimelineStemRender[];
}

export interface TimelineMerkle {
  readonly chunk: 'bar';
  readonly leaves: number;
  readonly root: string;
}

export type TimelineAssetOrigin = 'human_recording' | 'cc0_recording' | 'deterministic_dsp';

export interface TimelineProvenanceAsset {
  readonly id: string;
  readonly sha256: string;
  readonly license: string;
  readonly origin: TimelineAssetOrigin;
}

export interface TimelineProvenance {
  readonly ai_generated_samples: 0;
  readonly authorship: ScoreAuthorship;
  readonly assets: readonly TimelineProvenanceAsset[];
}

export interface Timeline {
  readonly schema: 'sakugra.av-timeline/1';
  readonly engine: TimelineEngineVersions;
  readonly scoreSha256: string;
  readonly seed: number;
  readonly salt: string;
  readonly clock: TimelineClock;
  readonly tempo: readonly TempoSeg[];
  readonly meter: readonly MeterSeg[];
  readonly brief: TimelineBrief;
  readonly cartridges: TimelineCartridges;
  readonly sections: readonly TimelineSection[];
  readonly events: readonly TimelineEvent[];
  readonly leads: TimelineLeadMap;
  readonly anchors: readonly TimelineAnchor[];
  readonly signals: TimelineSignals;
  readonly renders: TimelineRenders;
  readonly merkle: TimelineMerkle;
  readonly provenance: TimelineProvenance;
}

export interface TimelineQuery {
  next(type: string, f: Frame): { readonly id: string; readonly framesUntil: number } | null;
  since(type: string, f: Frame): number | null;
  /** Normalized `0..1` value decoded from the `u16` signal table at frame `f`. */
  sig(channel: string, f: Frame): number;
  /** Cubic anticipation ramp `u * u * u` over `leadFrames` before the next matching event. */
  anticipation(type: string, f: Frame, leadFrames: number): number;
}

function isInt(v: unknown): v is number {
  return typeof v === 'number' && Number.isInteger(v);
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** Validate structural and integer-clock invariants on a compiled `Timeline`. */
export function validateTimeline(input: unknown): string[] {
  const errors: string[] = [];
  if (!isRecord(input)) return ['timeline must be an object'];
  if (input.schema !== 'sakugra.av-timeline/1') errors.push('schema must be "sakugra.av-timeline/1"');
  if (typeof input.scoreSha256 !== 'string' || input.scoreSha256.length === 0) errors.push('scoreSha256 must be a string');
  if (!isInt(input.seed)) errors.push('seed must be an integer');
  if (typeof input.salt !== 'string' || input.salt.length === 0) errors.push('salt must be a string');

  const clock = input.clock;
  if (!isRecord(clock)) {
    errors.push('clock must be an object');
  } else {
    if (clock.sampleRate !== 48000) errors.push('clock.sampleRate must be 48000');
    if (clock.fps !== 60) errors.push('clock.fps must be 60');
    if (clock.samplesPerFrame !== 800) errors.push('clock.samplesPerFrame must be 800');
    if (clock.ppq !== 960) errors.push('clock.ppq must be 960');
    if (clock.frameRule !== 'floor') errors.push('clock.frameRule must be "floor"');
    if (!isInt(clock.totalFrames) || clock.totalFrames <= 0) errors.push('clock.totalFrames must be a positive integer');
    if (!isInt(clock.totalSamples) || clock.totalSamples !== Number(clock.totalFrames) * 800) {
      errors.push('clock.totalSamples must equal totalFrames * 800');
    }
  }

  const provenance = input.provenance;
  if (!isRecord(provenance) || provenance.ai_generated_samples !== 0) {
    errors.push('provenance.ai_generated_samples must be 0');
  }

  const signals = input.signals;
  if (!isRecord(signals) || signals.encoding !== 'u16' || !isRecord(signals.channels)) {
    errors.push('signals must use encoding "u16" and provide channels');
  }

  if (!Array.isArray(input.sections)) errors.push('sections must be an array');
  if (!Array.isArray(input.events)) errors.push('events must be an array');
  if (!Array.isArray(input.anchors)) errors.push('anchors must be an array');

  return errors;
}

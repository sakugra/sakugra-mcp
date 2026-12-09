/**
 * Frozen integer Score contract (`sakugra.score/1`).
 *
 * The Score JSON is the deterministic source of truth for both music rendering and
 * picture-locked timeline compilation. All persisted quantities are integers.
 */
import type { BusId } from './engine.ts';
import type { MixRole } from './mixPlan.ts';
import type { CdB, Frame, Permille, Sample, TempoSeg, Tick } from './time.ts';

export const MODE_NAMES = [
  'ionian',
  'dorian',
  'phrygian',
  'lydian',
  'mixolydian',
  'aeolian',
  'locrian',
  'harmonic_minor',
  'melodic_minor',
] as const;

export type ModeName = (typeof MODE_NAMES)[number];

export const SCORE_AUTHORSHIPS = ['human', 'rule_engine', 'mixed', 'external_agent'] as const;
export type ScoreAuthorship = (typeof SCORE_AUTHORSHIPS)[number];

export const TAKE_KINDS = ['tap', 'hum', 'curve', 'midi', 'conduct'] as const;
export type TakeKind = (typeof TAKE_KINDS)[number];

export const SECTION_ROLES = ['intro', 'theme', 'build', 'hush', 'drop', 'break', 'outro'] as const;
export type SectionRole = (typeof SECTION_ROLES)[number];

export const PICTURE_ANCHOR_KINDS = ['cut', 'hitstop', 'keypose', 'settle'] as const;
export type PictureAnchorKind = (typeof PICTURE_ANCHOR_KINDS)[number];

export const PICTURE_ANCHOR_WANTS = ['impact', 'downbeat', 'beat'] as const;
export type PictureAnchorWant = (typeof PICTURE_ANCHOR_WANTS)[number];

export type SectionFill = 'roll' | 'dropout' | 'pickup';
export type NoteArticulation = 'staccato' | 'legato' | 'slide' | 'accent' | 'ghost';
export type TrackRole = 'hero' | 'support' | 'bed' | 'perc';

export interface ScoreClock {
  readonly sampleRate: 48000;
  readonly fps: 60;
  readonly ppq: 960;
  readonly totalFrames: number;
}

export interface MeterSeg {
  readonly tick: Tick;
  readonly num: number;
  readonly den: number;
}

export interface ScoreKey {
  readonly tonicPc: number;
  readonly mode: ModeName;
}

export interface ScoreBrief {
  readonly arc: string;
  readonly heroes: readonly string[];
  readonly climaxTick: Tick;
}

export interface ScoreSonicRef {
  readonly cartridge: string;
  readonly visual: readonly string[];
  readonly accents?: readonly string[];
}

export interface ScoreTakeRef {
  readonly kind: TakeKind;
  readonly sha256: string;
}

export interface PictureAnchor {
  readonly frame: Frame;
  readonly kind: PictureAnchorKind;
  readonly want: PictureAnchorWant;
  readonly weight: number;
}

export interface SectionOrderEntry {
  readonly trackId: string;
  readonly patternId: string;
  readonly atBar: number;
  readonly repeat: number;
  readonly transpose?: number;
  readonly fill?: SectionFill;
}

export interface Section {
  readonly id: string;
  readonly role: SectionRole;
  readonly startBar: number;
  readonly bars: number;
  readonly energy: Permille;
  readonly order: readonly SectionOrderEntry[];
}

export type PitchRef =
  | { readonly midi: number }
  | { readonly degree: number; readonly octave: number }
  | { readonly chordTone: number; readonly octave: number };

export interface NoteEvent {
  readonly t: Tick;
  readonly d: Tick;
  readonly p: PitchRef;
  /** Velocity in `1..127`. */
  readonly v: number;
  readonly art?: NoteArticulation;
}

export interface Pattern {
  readonly id: string;
  readonly lengthTicks: Tick;
  readonly notes?: readonly NoteEvent[];
  readonly grid?: string;
}

export interface Track {
  readonly id: string;
  readonly role: TrackRole;
  readonly mixRole: MixRole;
  readonly instrument: string;
  readonly bus: BusId;
  readonly drumKey?: number;
  readonly gainCdB: CdB;
  readonly swingPct: number;
  readonly pocketUs: number;
  readonly sigmaUs: number;
  readonly ostinato?: boolean;
}

export interface ChordEvent {
  readonly tick: Tick;
  readonly durationTicks: Tick;
  readonly rootPc: number;
  readonly quality: string;
  readonly bassPc?: number;
  readonly midi?: readonly number[];
}

export type AutomationPoint = readonly [tick: Tick, value: Permille];

export interface AutomationLane {
  readonly id: string;
  readonly target: string;
  readonly param: string;
  readonly unit?: string;
  readonly points: readonly AutomationPoint[];
}

export type MusicCue =
  | { readonly kind: 'riser'; readonly endSample: Sample; readonly samples: number }
  | { readonly kind: 'vacuum'; readonly endSample: Sample; readonly frames: number }
  | {
      readonly kind: 'impact';
      readonly atSample: Sample;
      readonly layers: readonly [string, string, string, string];
      readonly bloomSamples: number;
      readonly preDelaySamples: number;
      readonly communicates: string;
    };

export interface Song {
  readonly sections: readonly Section[];
  readonly patterns: readonly Pattern[];
  readonly tracks: readonly Track[];
  readonly chords: readonly ChordEvent[];
  readonly automation: readonly AutomationLane[];
  readonly cues: readonly MusicCue[];
}

export interface Score {
  readonly schema: 'sakugra.score/1';
  readonly id: string;
  readonly seed: number;
  readonly salt: string;
  readonly composerVersion: string;
  readonly clock: ScoreClock;
  readonly tempo: readonly TempoSeg[];
  readonly meter: readonly MeterSeg[];
  readonly key: ScoreKey;
  readonly brief: ScoreBrief;
  readonly sonic: ScoreSonicRef;
  readonly tension: readonly (readonly [Permille, Permille])[];
  readonly anchors: readonly PictureAnchor[];
  readonly song: Song;
  readonly takes: readonly ScoreTakeRef[];
  readonly locks: readonly string[];
  readonly authorship: ScoreAuthorship;
}

function isInt(v: unknown): v is number {
  return typeof v === 'number' && Number.isInteger(v);
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** Validate structural and integer-time invariants on a `Score` object. Returns error messages (empty = valid). */
export function validateScore(input: unknown): string[] {
  const errors: string[] = [];
  if (!isRecord(input)) return ['score must be an object'];
  if (input.schema !== 'sakugra.score/1') errors.push('schema must be "sakugra.score/1"');
  if (typeof input.id !== 'string' || input.id.length === 0) errors.push('id must be a non-empty string');
  if (!isInt(input.seed)) errors.push('seed must be an integer');
  if (typeof input.salt !== 'string' || input.salt.length === 0) errors.push('salt must be a non-empty string');
  if (typeof input.composerVersion !== 'string' || input.composerVersion.length === 0) {
    errors.push('composerVersion must be a non-empty string');
  }

  const clock = input.clock;
  if (!isRecord(clock)) {
    errors.push('clock must be an object');
  } else {
    if (clock.sampleRate !== 48000) errors.push('clock.sampleRate must be 48000');
    if (clock.fps !== 60) errors.push('clock.fps must be 60');
    if (clock.ppq !== 960) errors.push('clock.ppq must be 960');
    if (!isInt(clock.totalFrames) || clock.totalFrames <= 0) errors.push('clock.totalFrames must be a positive integer');
  }

  if (!Array.isArray(input.tempo) || input.tempo.length === 0) {
    errors.push('tempo must be a non-empty array');
  } else {
    for (let i = 0; i < input.tempo.length; i++) {
      const seg = input.tempo[i];
      if (!isRecord(seg) || !isInt(seg.tick) || !isInt(seg.sample)) {
        errors.push(`tempo[${i}] must have integer tick and sample`);
        continue;
      }
      if (!Array.isArray(seg.spq) || seg.spq.length !== 2 || !isInt(seg.spq[0]) || !isInt(seg.spq[1]) || seg.spq[0] <= 0 || seg.spq[1] <= 0) {
        errors.push(`tempo[${i}].spq must be [positiveInt, positiveInt]`);
      }
    }
  }

  if (!Array.isArray(input.meter) || input.meter.length === 0) {
    errors.push('meter must be a non-empty array');
  } else {
    for (let i = 0; i < input.meter.length; i++) {
      const m = input.meter[i];
      if (!isRecord(m) || !isInt(m.tick) || !isInt(m.num) || !isInt(m.den) || m.num <= 0 || m.den <= 0) {
        errors.push(`meter[${i}] must have integer tick and positive integer num/den`);
      }
    }
  }

  const key = input.key;
  if (!isRecord(key) || !isInt(key.tonicPc) || key.tonicPc < 0 || key.tonicPc > 11 || !(MODE_NAMES as readonly string[]).includes(String(key.mode))) {
    errors.push('key must have tonicPc 0..11 and valid ModeName');
  }

  const brief = input.brief;
  if (!isRecord(brief) || typeof brief.arc !== 'string' || !Array.isArray(brief.heroes) || !isInt(brief.climaxTick)) {
    errors.push('brief must have arc, heroes[], and integer climaxTick');
  }

  const sonic = input.sonic;
  if (!isRecord(sonic) || typeof sonic.cartridge !== 'string' || !Array.isArray(sonic.visual)) {
    errors.push('sonic must have cartridge string and visual[]');
  }

  if (!Array.isArray(input.tension)) errors.push('tension must be an array');
  if (!Array.isArray(input.anchors)) errors.push('anchors must be an array');
  if (!Array.isArray(input.takes)) errors.push('takes must be an array');
  if (!Array.isArray(input.locks)) errors.push('locks must be an array');

  if (!(SCORE_AUTHORSHIPS as readonly string[]).includes(String(input.authorship))) {
    errors.push('authorship must be one of human | rule_engine | mixed | external_agent');
  }

  const song = input.song;
  if (
    !isRecord(song) ||
    !Array.isArray(song.sections) ||
    !Array.isArray(song.patterns) ||
    !Array.isArray(song.tracks) ||
    !Array.isArray(song.chords) ||
    !Array.isArray(song.automation) ||
    !Array.isArray(song.cues)
  ) {
    errors.push('song must contain sections, patterns, tracks, chords, automation, and cues arrays');
  }

  return errors;
}

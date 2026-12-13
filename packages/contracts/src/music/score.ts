/**
 * Frozen integer Score contract (`sakugra.score/1`).
 *
 * The Score JSON is the deterministic source of truth for both music rendering and
 * picture-locked timeline compilation. All persisted quantities are integers.
 */
import { BUS_IDS, type BusId, type EffectSpec, type MsegPoint, type SynthUnison } from './engine.ts';
import { MIX_PLAN_DUCK_CURVES, type MixPlanDuckCurve, type MixRole } from './mixPlan.ts';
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

/** `composerVersion` of picture-free scores: dry mix, no cues, drop-only Gate 9 checks skipped. */
export const STANDALONE_COMPOSER_VERSION = '0.3.0-standalone';

export const SONIC_CARTRIDGE_IDS = [
  'S-A1',
  'S-B1',
  'S-C1',
  'S-D1',
  'S-E1',
  'S-F1',
  'S-rave',
] as const;
export type SonicCartridgeId = (typeof SONIC_CARTRIDGE_IDS)[number];

export const SCORE_AUTHORSHIPS = [
  'human',
  'rule_engine',
  'mixed',
  'external_agent',
  'midi_import',
] as const;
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
  readonly cartridge: SonicCartridgeId | (string & {});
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
  /** Optional per-note MPE pitch-bend curve (`t` in `[0..1]`, `v` in cents). */
  readonly pitchBend?: readonly MsegPoint[];
  /** Optional per-note MPE timbre / slide (CC74) curve (`t` in `[0..1]`, `v` in `[0..1]`). */
  readonly timbre?: readonly MsegPoint[];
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
  readonly unison?: SynthUnison;
  readonly inserts?: readonly EffectSpec[];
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

/** Tempo-synced sidechain / volume-shaper pump specification on a `Score` (Wave M1, additive). */
export interface ScorePumpSpec {
  /** Target bus to pump (e.g. `'music'`, `'bass'`, `'verb'`). */
  readonly target: BusId;
  /** Pump cycle period in integer ticks (`PPQ = 960`, e.g. `960` = 1/4 note, `480` = 1/8 note). */
  readonly periodTicks: Tick;
  /** Optional phase offset in integer ticks from bar 0 (default `0`). */
  readonly phaseOffsetTicks?: Tick;
  /** Attenuation depth in centi-dB (e.g. `-900` = -9.00 dB). */
  readonly depthCdB: CdB;
  /** Lead-in ramp duration in samples before each onset (default `120` = 2.5 ms @ 48 kHz). */
  readonly leadSamples?: number;
  /** Hold floor duration in samples at full duck depth (default `0`). */
  readonly holdSamples?: number;
  /** Release duration in samples (omitted = spans the remainder of `periodTicks`). */
  readonly releaseSamples?: number;
  /** Envelope curve shape (`'cosine' | 'exp' | 'power' | 'mseg'`, default `'exp'`). */
  readonly curve?: MixPlanDuckCurve;
  /** Optional exponent/steepness for `'power'` or `'exp'` curve. */
  readonly curvePower?: number;
  /** Custom MSEG curve points when `curve === 'mseg'`. */
  readonly mseg?: readonly MsegPoint[];
  /** Optional LR4 crossover frequency in Hz for multiband ducking (e.g. `220` Hz). */
  readonly bandSplitHz?: number;
  /** Optional high-band attenuation in centi-dB when `bandSplitHz` is set (default `0`). */
  readonly highBandDepthCdB?: CdB;
  /** Optional section roles where the pump is active (omitted = build and drop). */
  readonly activeRoles?: readonly SectionRole[];
}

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
  /** Optional human/agent provenance note describing how the score was authored. */
  readonly authorshipNote?: string;
  /** Optional tempo-synced bus pumping lanes compiled into `MixPlan.ducks` (e.g. `S-rave` 4-on-the-floor pump). */
  readonly pump?: readonly ScorePumpSpec[];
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
  if (!isRecord(sonic) || typeof sonic.cartridge !== 'string' || sonic.cartridge.length === 0 || !Array.isArray(sonic.visual)) {
    errors.push('sonic must have non-empty cartridge string and visual[]');
  }

  if (!Array.isArray(input.tension)) errors.push('tension must be an array');
  if (!Array.isArray(input.anchors)) errors.push('anchors must be an array');
  if (!Array.isArray(input.takes)) errors.push('takes must be an array');
  if (!Array.isArray(input.locks)) errors.push('locks must be an array');

  if (!(SCORE_AUTHORSHIPS as readonly string[]).includes(String(input.authorship))) {
    errors.push(`authorship must be one of ${SCORE_AUTHORSHIPS.join(' | ')}`);
  }

  if (input.authorshipNote !== undefined && typeof input.authorshipNote !== 'string') {
    errors.push('authorshipNote must be a string when provided');
  }

  if (input.pump !== undefined) {
    if (!Array.isArray(input.pump)) {
      errors.push('pump must be an array when provided');
    } else {
      for (let i = 0; i < input.pump.length; i++) {
        const p = input.pump[i];
        if (!isRecord(p)) {
          errors.push(`pump[${i}] must be an object`);
          continue;
        }
        if (!(BUS_IDS as readonly string[]).includes(String(p.target))) {
          errors.push(`pump[${i}].target must be a valid BusId`);
        }
        if (!isInt(p.periodTicks) || p.periodTicks <= 0) {
          errors.push(`pump[${i}].periodTicks must be a positive integer`);
        }
        if (p.phaseOffsetTicks !== undefined && !isInt(p.phaseOffsetTicks)) {
          errors.push(`pump[${i}].phaseOffsetTicks must be an integer`);
        }
        if (!isInt(p.depthCdB)) {
          errors.push(`pump[${i}].depthCdB must be an integer`);
        }
        if (p.leadSamples !== undefined && (!isInt(p.leadSamples) || p.leadSamples < 0)) {
          errors.push(`pump[${i}].leadSamples must be a non-negative integer`);
        }
        if (p.holdSamples !== undefined && (!isInt(p.holdSamples) || p.holdSamples < 0)) {
          errors.push(`pump[${i}].holdSamples must be a non-negative integer`);
        }
        if (p.releaseSamples !== undefined && (!isInt(p.releaseSamples) || p.releaseSamples < 0)) {
          errors.push(`pump[${i}].releaseSamples must be a non-negative integer`);
        }
        if (p.curve !== undefined && !(MIX_PLAN_DUCK_CURVES as readonly string[]).includes(String(p.curve))) {
          errors.push(`pump[${i}].curve must be one of ${MIX_PLAN_DUCK_CURVES.join(' | ')}`);
        }
        if (p.bandSplitHz !== undefined && (typeof p.bandSplitHz !== 'number' || !Number.isFinite(p.bandSplitHz) || p.bandSplitHz <= 0)) {
          errors.push(`pump[${i}].bandSplitHz must be a positive finite number`);
        }
        if (p.highBandDepthCdB !== undefined && !isInt(p.highBandDepthCdB)) {
          errors.push(`pump[${i}].highBandDepthCdB must be an integer`);
        }
        if (p.mseg !== undefined) {
          if (!Array.isArray(p.mseg) || p.mseg.length === 0) {
            errors.push(`pump[${i}].mseg must be a non-empty array of MsegPoint`);
          } else {
            for (let k = 0; k < p.mseg.length; k++) {
              const pt = p.mseg[k];
              if (!isRecord(pt) || typeof pt.t !== 'number' || !Number.isFinite(pt.t) || typeof pt.v !== 'number' || !Number.isFinite(pt.v)) {
                errors.push(`pump[${i}].mseg[${k}] must have finite t and v`);
              }
            }
          }
        }
        if (p.activeRoles !== undefined) {
          if (!Array.isArray(p.activeRoles)) {
            errors.push(`pump[${i}].activeRoles must be an array of SectionRole`);
          } else {
            for (let k = 0; k < p.activeRoles.length; k++) {
              if (!(SECTION_ROLES as readonly string[]).includes(String(p.activeRoles[k]))) {
                errors.push(`pump[${i}].activeRoles[${k}] must be a valid SectionRole`);
              }
            }
          }
        }
      }
    }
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

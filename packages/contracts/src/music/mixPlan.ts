/**
 * Plan-driven mix architecture contract (`sakugra.mixplan/1`).
 *
 * Encodes foreground stem roles, plan-driven ducking envelopes, declared S2 hero impacts,
 * declared silences, section gain staging, mastering targets, and bounded self-correction logs.
 */
import type { BusId, MsegPoint } from './engine.ts';
import type { CdB, Sample } from './time.ts';

export const MIX_ROLES = [
  'hero_impact',
  'kick',
  'snare',
  'bass',
  'lead',
  'vo',
  'support',
  'pad',
  'hats',
  'room',
] as const;

export type MixRole = (typeof MIX_ROLES)[number];

export const MIX_PLAN_DUCK_CURVES = ['cosine', 'exp', 'power', 'mseg'] as const;
export type MixPlanDuckCurve = (typeof MIX_PLAN_DUCK_CURVES)[number];

export interface MixPlanStem {
  readonly trackId: string;
  readonly role: MixRole;
  readonly foreground: boolean;
  readonly vaultRef?: string;
  readonly bespoke?: boolean;
  readonly gainCdB: CdB;
  readonly panPermille: number;
  readonly hpfHz?: number;
  readonly lpfHz?: number;
}

export interface MixPlanDuckTiming {
  readonly leadSamples: number;
  readonly holdSamples: number;
  readonly releaseSamples: number;
}

export interface MixPlanDuck extends MixPlanDuckTiming {
  readonly target: BusId;
  readonly onsets: readonly Sample[];
  readonly depthCdB: CdB;
  /** Optional per-onset lengths for tempo changes and active boundaries, in onset order. */
  readonly timings?: readonly MixPlanDuckTiming[];
  /** Duck envelope curve shape (default `'cosine'` for v1 bit-identity; `'exp'`, `'power'`, or `'mseg'` for Wave M1 pump shaping). */
  readonly curve?: MixPlanDuckCurve;
  /** Optional exponent/steepness for `'power'` (default `2.0`) or `'exp'` (default `4.0`) curves. */
  readonly curvePower?: number;
  /** Custom breakpoint curve (`t` in `[0..1]`, `v` in `[0..1]` where `0` = full duck depth and `1` = unity gain) when `curve === 'mseg'`. */
  readonly mseg?: readonly MsegPoint[];
  /** Optional Linkwitz-Riley LR4 crossover frequency in Hz for multiband ducking (ducks low band at `depthCdB` and high band at `highBandDepthCdB`). */
  readonly bandSplitHz?: number;
  /** Optional high-band duck attenuation in centi-dB when `bandSplitHz` is set (default `0` = leave highs un-ducked). */
  readonly highBandDepthCdB?: CdB;
}

export interface MixPlanImpact {
  readonly riserStart: Sample;
  readonly vacuumStart: Sample;
  readonly hit: Sample;
  readonly bloomEnd: Sample;
}

export interface MixPlanSectionGain {
  readonly from: Sample;
  readonly to: Sample;
  readonly cdB: CdB;
}

export interface MixPlanMaster {
  readonly targetLufsCenti: number;
  readonly ceilingCdBtp: -100;
  readonly deliveryCeilingCdBtp: -220;
  readonly monoBelowHz: 120;
  readonly bits: 24 | 16;
}

export interface MixPlanCorrection {
  readonly pass: number;
  readonly move: string;
}

export interface MixPlan {
  readonly schema: 'sakugra.mixplan/1';
  readonly profile: string;
  readonly climaxSample: Sample;
  readonly stems: readonly MixPlanStem[];
  readonly ducks: readonly MixPlanDuck[];
  readonly impacts: readonly MixPlanImpact[];
  readonly declaredSilences: readonly (readonly [Sample, Sample])[];
  readonly sectionGainCdB: readonly MixPlanSectionGain[];
  readonly master: MixPlanMaster;
  readonly corrections: readonly MixPlanCorrection[];
}

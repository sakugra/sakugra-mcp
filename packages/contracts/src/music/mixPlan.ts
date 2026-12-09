/**
 * Plan-driven mix architecture contract (`sakugra.mixplan/1`).
 *
 * Encodes foreground stem roles, plan-driven ducking envelopes, declared S2 hero impacts,
 * declared silences, section gain staging, mastering targets, and bounded self-correction logs.
 */
import type { BusId } from './engine.ts';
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

export interface MixPlanDuck {
  readonly target: BusId;
  readonly onsets: readonly Sample[];
  readonly depthCdB: CdB;
  readonly leadSamples: number;
  readonly holdSamples: number;
  readonly releaseSamples: number;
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
  readonly targetLufsCenti: -1400;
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

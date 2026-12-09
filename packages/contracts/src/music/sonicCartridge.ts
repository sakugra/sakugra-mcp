/**
 * Sonic cartridge and scene-struck prop body contracts for Sakugra Music.
 *
 * Sonic cartridges are data-only specs paired with the 33 visual style cartridges (groups A..F).
 * Restraint mirrors the visual law: one hero sonic cartridge and at most one accent per piece.
 */
import type { ModeName } from './score.ts';
import type { Permille } from './time.ts';

export const SONIC_CARTRIDGE_GROUPS = ['A', 'B', 'C', 'D', 'E', 'F'] as const;
export type SonicCartridgeGroup = (typeof SONIC_CARTRIDGE_GROUPS)[number];

export type SonicCartridgeTier = 'free_core' | 'pro_studio';

export const SONIC_BODY_MATERIALS = [
  'brass',
  'iron',
  'copper',
  'glass',
  'wood',
  'stone',
  'membrane',
  'ceramic',
  'paper',
] as const;
export type SonicBodyMaterial = (typeof SONIC_BODY_MATERIALS)[number];

export const SONIC_BODY_SHAPES = ['bar', 'ring', 'plate', 'tube', 'bell', 'membrane', 'cavity'] as const;
export type SonicBodyShape = (typeof SONIC_BODY_SHAPES)[number];

/** Physical resonance description attached to a vault prop to synthesize a scene-struck modal voice. */
export interface SonicBody {
  readonly material: SonicBodyMaterial;
  readonly shape: SonicBodyShape;
  readonly sizeMm: number;
  readonly dampingPermille: Permille;
  readonly exciterVaultId?: string;
  readonly modeRatios?: readonly number[];
}

/** Per-visual accent override: at most three parameters (hero material, tempo pick, space). */
export interface SonicCartridgeAccentOverride {
  readonly heroMaterial?: string;
  readonly tempoPickBpm?: number;
  readonly spaceId?: string;
}

export interface SonicCartridgeTempoRange {
  readonly minBpm: number;
  readonly maxBpm: number;
  readonly picksBpm: readonly number[];
}

export interface SonicCartridgeSpec {
  readonly id: string;
  readonly title: string;
  readonly group: SonicCartridgeGroup;
  readonly tier: SonicCartridgeTier;
  readonly pairs: readonly string[];
  readonly tempo: SonicCartridgeTempoRange;
  readonly modes: readonly ModeName[];
  readonly mixProfile: string;
  readonly spaceId: string;
  readonly defaultHeroVaultIds: readonly string[];
  readonly accents?: Readonly<Record<string, SonicCartridgeAccentOverride>>;
}

/** Per-profile advisory acoustic window bounds for Gate 9 music reporting. */
export interface SonicMixProfileWindows {
  readonly profile: string;
  readonly group: SonicCartridgeGroup;
  readonly spread400MinDb: number;
  readonly plrMinDb: number;
  readonly subLowPctRange: readonly [min: number, max: number];
  readonly bodyPctRange: readonly [min: number, max: number];
  readonly snapDbRange: readonly [min: number, max: number];
  readonly airDbRange: readonly [min: number, max: number];
  readonly duckDepthDbRange: readonly [min: number, max: number];
  readonly duckReleaseMsRange: readonly [min: number, max: number];
  readonly onsetsPerSecRange: readonly [min: number, max: number];
  readonly reverbVsDryLuRange: readonly [min: number, max: number];
}

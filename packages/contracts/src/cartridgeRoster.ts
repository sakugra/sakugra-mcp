/**
 * 4-Tier Curated Style Roster & Medium Suitability Router (`cartridgeRoster.ts`).
 *
 * Enforces the Stage-1 66-Session Adversarial Audit Verdicts across all 33 canonical IDs
 * without mutating `STYLE_CARTRIDGES` object literals (preserving 100% of pinned receipts & goldens):
 *    hidden from default pickers while cleanly routing legacy calls/receipts to canonical hosts.
 */
import { LEGACY_STYLE_CARTRIDGE_ID_ALIASES } from './styleCartridges.ts';

export type RosterTier =
  | 'tier_a_hero_motion'
  | 'tier_b_still_web'
  | 'tier_c_optic_accent'
  | 'tier_d_merged_retired';

export type MotionSuitability =
  | 'cinema_60fps'
  | 'still_poster_only'
  | 'web_hero_ui'
  | 'accent_optic'
  | 'retired_alias';

export type RenderIntentKind = 'motion_60fps' | 'still_poster' | 'web_hero' | 'optic_accent' | 'any';

export interface CartridgeRosterEntry {
  readonly id: string;
  readonly tier: 'free_core' | 'pro_studio';
  readonly rosterTier: RosterTier;
  readonly motionSuitability: MotionSuitability;
  readonly activeInDefaultPicker: boolean;
  readonly canonicalReplacementId?: string;
  readonly recommendedPairId?: string;
  readonly mediumSummary: string;
}

export const CARTRIDGE_ROSTER_ENTRIES: readonly CartridgeRosterEntry[] = [
  {
    id: 'dore_engraving',
    tier: 'free_core',
    rosterTier: 'tier_a_hero_motion',
    motionSuitability: 'cinema_60fps',
    activeInDefaultPicker: true,
    mediumSummary: 'Surface-anchored octave-nested wood engraving on warm cotton rag (60fps slow push-ins & 4K plates).',
  },
  {
    id: 'maritime_1bit_stipple',
    tier: 'free_core',
    rosterTier: 'tier_b_still_web',
    motionSuitability: 'still_poster_only',
    activeInDefaultPicker: true,
    mediumSummary: 'True 1-bit dithering cluster stipple on warm stock for memory plates and chapter title cards.',
  },
  {
    id: 'sobel_ascii',
    tier: 'free_core',
    rosterTier: 'tier_b_still_web',
    motionSuitability: 'web_hero_ui',
    activeInDefaultPicker: true,
    mediumSummary: 'Structure-tensor edge-directed ASCII glyph lattice for interactive web rigs and terminal dissolves.',
  },
] as const;

const ROSTER_BY_ID: Readonly<Record<string, CartridgeRosterEntry>> = Object.fromEntries(
  CARTRIDGE_ROSTER_ENTRIES.map((e) => [e.id, e]),
);

/** Look up roster metadata for any canonical or legacy cartridge id. */
export function getCartridgeRosterEntry(idOrAlias: string): CartridgeRosterEntry | undefined {
  const canonical = (LEGACY_STYLE_CARTRIDGE_ID_ALIASES as Readonly<Record<string, string>>)[idOrAlias] ?? idOrAlias;
  return Object.hasOwn(ROSTER_BY_ID, canonical) ? ROSTER_BY_ID[canonical] : undefined;
}

/** List curated active cartridge IDs by role (excludes Tier-D retired aliases by default). */
export function listCuratedCartridgeIds(
  opts: {
    readonly motionOnly?: boolean;
    readonly stillOrWebOnly?: boolean;
    readonly includeOptics?: boolean;
    readonly includeRetired?: boolean;
  } = {},
): string[] {
  return CARTRIDGE_ROSTER_ENTRIES.filter((e) => {
    if (!opts.includeRetired && e.rosterTier === 'tier_d_merged_retired') return false;
    if (opts.motionOnly) return e.rosterTier === 'tier_a_hero_motion';
    if (opts.stillOrWebOnly) return e.rosterTier === 'tier_b_still_web';
    if (!opts.includeOptics && e.rosterTier === 'tier_c_optic_accent') return false;
    return true;
  }).map((e) => e.id);
}

/**
 * Automatically route a requested cartridge ID to an appropriate medium-native host
 * when the caller's intent conflicts with medium physics (e.g. requesting a flat poster
 * cutout `F33` or a 3-frame `D19` impact strobe for a continuous 60fps 3D animation).
 * Pass `allowRawOverride: true` to bypass routing.
 */
export function routeCartridgeForIntent(
  requestedId: string,
  intent: RenderIntentKind,
  opts: { readonly allowRawOverride?: boolean } = {},
): {
  readonly effectiveId: string;
  readonly accentOpticId?: string;
  readonly rerouted: boolean;
  readonly rosterEntry?: CartridgeRosterEntry;
  readonly reason?: string;
} {
  const entry = getCartridgeRosterEntry(requestedId);
  if (!entry) return { effectiveId: requestedId, rerouted: false };
  if (opts.allowRawOverride) return { effectiveId: entry.id, rerouted: false, rosterEntry: entry };

  if (entry.rosterTier === 'tier_d_merged_retired' && entry.canonicalReplacementId) {
    const target = getCartridgeRosterEntry(entry.canonicalReplacementId);
    return {
      effectiveId: entry.canonicalReplacementId,
      rerouted: true,
      rosterEntry: target ?? entry,
      reason: `${entry.id} is consolidated into ${entry.canonicalReplacementId} (${entry.mediumSummary})`,
    };
  }

  if (intent === 'motion_60fps') {
    if (entry.rosterTier === 'tier_c_optic_accent') {
      const host = entry.recommendedPairId ?? 'dore_engraving';
      return {
        effectiveId: host,
        accentOpticId: entry.id,
        rerouted: true,
        rosterEntry: getCartridgeRosterEntry(host) ?? entry,
        reason: `${entry.id} is a composable optic/beat accent; paired automatically over motion-native host ${host}.`,
      };
    }
    if (entry.motionSuitability === 'still_poster_only') {
      const fallbackMotion = entry.tier === 'free_core' ? 'dore_engraving' : 'dore_engraving';
      return {
        effectiveId: fallbackMotion,
        rerouted: true,
        rosterEntry: getCartridgeRosterEntry(fallbackMotion) ?? entry,
        reason: `${entry.id} is scope-locked to still_poster_only (breaks 60fps 3D primitive motion); routed to ${fallbackMotion} (pass allowRawOverride: true to force).`,
      };
    }
  }

  return { effectiveId: entry.id, rerouted: false, rosterEntry: entry };
}

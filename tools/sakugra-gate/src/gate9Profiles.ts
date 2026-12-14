/**
 * Gate 9 genre profiles (W2-A). One registry of target overlays layered on the legacy Sound Law S4.2 numbers
 * (`cinematic_impact` = no overlay, byte-identical to the defaults), so feel-first material (felt piano, glass pad,
 * 4-on-the-floor) is judged honestly instead of through per-test waiver lists.
 *
 * BYTE-IDENTICAL between the Gate package and `packages/studio-app/src/mcp/gate9Profiles.ts` (asserted by
 * `s-rave-gate9.test.ts`). Imports nothing from `tools/`.
 */
export type Gate9Profile =
  | 'cinematic_impact'
  | 'ambient_chamber'
  | 'electronic_rave'
  | 'warm_nocturne'
  | 'horror_quiet';

/**
 * Opt-in `S-rave` (`'rave-hyperpop'`) Gate 9 relaxations layered on `resolveComfortTargets('rave-hyperpop')`
 * (Flagship Synth Component 7). Cinematic `S-A1..S-F1` never see this overlay.
 */
export const S_RAVE_GATE9_OVERLAY = {
  lraMinLu: 4,
  minVacuums: 0,
  maxNonPercOnsetsPerSec: 16,
  /** L5 hit crest is advisory (sidechained 4-on-the-floor kicks sit below 6 dB crest). */
  l5Advisory: true,
  /** L9 static tone is advisory (modulated supersaw / wavetable sustains). */
  l9Advisory: true,
} as const;

export interface Gate9ProfileOverlay {
  lraMinLu?: number;
  minVacuums?: number;
  maxNonPercOnsetsPerSec?: number;
  l5Advisory?: boolean;
  l9Advisory?: boolean;
  bodyPctRange?: readonly [number, number];
  snapPctRange?: readonly [number, number];
  snapDbRange?: readonly [number, number];
  airPctRange?: readonly [number, number];
  airDbRange?: readonly [number, number];
  centroidHzRange?: readonly [number, number];
  airSideMidMinDb?: number;
  /** Declared negative-space (quiet-frame) share window, percent: carried as a target for reels that measure it. */
  negativeSpacePct?: readonly [number, number];
}

export interface Gate9ProfileDef {
  /** Comfort profile the Music Gate (`runMusicGate`) resolves for this genre; `undefined` = unchanged default. */
  readonly mixProfile?: string;
  readonly overlay: Readonly<Gate9ProfileOverlay>;
}

export const GATE9_PROFILES: Readonly<Record<Gate9Profile, Gate9ProfileDef>> = {
  cinematic_impact: { overlay: {} },
  ambient_chamber: {
    mixProfile: 'engraved-chamber',
    // soft felt hammers over a continuous bed: no pre-hit vacuum, hit crest advisory, wider body window, fewer onsets
    overlay: { minVacuums: 0, l5Advisory: true, bodyPctRange: [20, 42], maxNonPercOnsetsPerSec: 2 },
  },
  electronic_rave: {
    mixProfile: 'rave-hyperpop',
    overlay: { ...S_RAVE_GATE9_OVERLAY, negativeSpacePct: [12, 40] },
  },
  warm_nocturne: {
    mixProfile: 'engraved-chamber',
    overlay: {
      minVacuums: 0,
      l5Advisory: true,
      lraMinLu: 6,
      bodyPctRange: [22, 65],
      snapPctRange: [0, 18],
      airPctRange: [0, 12],
      centroidHzRange: [320, 2200],
      maxNonPercOnsetsPerSec: 4,
    },
  },
  horror_quiet: {
    mixProfile: 'liminal-hush',
    overlay: {
      minVacuums: 0,
      l5Advisory: true,
      l9Advisory: true,
      lraMinLu: 8,
      bodyPctRange: [18, 58],
      snapPctRange: [0, 20],
      airPctRange: [0, 12],
      maxNonPercOnsetsPerSec: 3,
    },
  },
};

/** Deprecated pre-W2 names (the legacy cinematic default was reached through `widescreen-noir`) plus hyphenated aliases. */
export const GATE9_PROFILE_ALIASES: Readonly<Record<string, Gate9Profile>> = {
  'widescreen-noir': 'cinematic_impact',
  'warm-nocturne': 'warm_nocturne',
  'horror-quiet': 'horror_quiet',
};

/** Exact registry key only: comfort profile ids such as `widescreen-noir` keep resolving through `resolveComfortTargets`. */
export function isGate9Profile(p: string | undefined): p is Gate9Profile {
  return p !== undefined && Object.prototype.hasOwnProperty.call(GATE9_PROFILES, p);
}

/** Registry key, or the deprecated alias mapped onto it (`undefined` when neither). */
export function normalizeGate9Profile(p: string | undefined): Gate9Profile | undefined {
  return isGate9Profile(p) ? p : p !== undefined ? GATE9_PROFILE_ALIASES[p] : undefined;
}

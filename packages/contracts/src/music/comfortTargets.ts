/**
 * Per-pack musical comfort loudness, dynamics, bus-glue, and unified Gate 9 target table
 * (`sakugra_musicality_overhaul_plan.md` §2.1 & §2.4, Wave M1 Sound Law unification).
 *
 * Shared by the mixer/mastering chain (`comfortMaster.ts`, `mixContourV2.ts`),
 * Gate 9 (`acousticComfort.ts`, `acousticLaw.ts`, `acousticSight.ts`, `musicGate.ts`, `gate9.ts`),
 * and Studio MCP (`packages/studio-app/src/mcp/acousticSight.ts`) so targets never drift.
 */

export const COMFORT_PROFILE_IDS = [
  'gloss-pulse',
  'engraved-chamber',
  'break-telemetry',
  'widescreen-noir',
  'liminal-hush',
  'poster-optical',
  'rave-hyperpop',
] as const;

export type ComfortProfileId = (typeof COMFORT_PROFILE_IDS)[number];

/**
 * Canonical 5-band spectral partition + stereo width frequency bounds (Hz) shared across
 * Sound Law S4.2, Gate 9 (`acousticLaw.ts`, `acousticSight.ts`), and Studio MCP (`acousticSight.ts`).
 *
 * The 5 energy-share bands (`sub`, `low`, `body`, `snap`, `air`) partition `[20, 20000]` Hz
 * cleanly with zero gaps and zero overlaps.
 */
export const CANONICAL_SPECTRAL_BANDS = {
  full: [20, 20000] as readonly [minHz: number, maxHz: number],
  sub: [20, 90] as readonly [minHz: number, maxHz: number],
  low: [90, 250] as readonly [minHz: number, maxHz: number],
  subLow: [20, 250] as readonly [minHz: number, maxHz: number],
  lowBassStereo: [90, 150] as readonly [minHz: number, maxHz: number],
  lowMidStereo: [90, 350] as readonly [minHz: number, maxHz: number],
  sub350: [20, 350] as readonly [minHz: number, maxHz: number],
  body: [250, 2500] as readonly [minHz: number, maxHz: number],
  midStereo: [350, 2500] as readonly [minHz: number, maxHz: number],
  snap: [2500, 8000] as readonly [minHz: number, maxHz: number],
  air: [8000, 20000] as readonly [minHz: number, maxHz: number],
} as const;

export type CanonicalSpectralBandId = keyof typeof CANONICAL_SPECTRAL_BANDS;

/** Clips strictly shorter than 60 s report EBU R128 3 s LRA as advisory telemetry rather than a hard fail (Sound Law S3 / A4). */
export const SHORT_CLIP_LRA_THRESHOLD_SEC = 60 as const;

export interface SonicComfortTargets {
  readonly cartridgeId: string;
  readonly profile: ComfortProfileId;
  /** Nominal integrated loudness ceiling in LUFS (report + ceiling, up to 4 LU below allowed). */
  readonly integratedNominalLufs: number;
  /** Maximum 3-second short-term loudness cap in LUFS. */
  readonly maxShortTermLufs: number;
  /** Maximum 400 ms momentary loudness cap in LUFS. */
  readonly maxMomentaryLufs: number;
  /** Peak-to-loudness ratio (true peak minus integrated) target window in dB. */
  readonly plrWindowDb: readonly [min: number, max: number];
  /** Drop section minus theme section short-term loudness contrast window in LU. */
  readonly dropVsThemeLu: readonly [min: number, max: number];
  /** Hard Gate 9 L8 pass range (drop minus theme) in LU. */
  readonly l8ContrastRangeLu: readonly [min: number, max: number];
  /** Hard Gate 9 L7 400 ms spread window in dB. */
  readonly spread400RangeDb: readonly [min: number, max: number];
  /** Hard Gate 9 L14 maximum and P95 true-peak limiter gain reduction caps in dB. */
  readonly limiterMaxGrDb: number;
  readonly limiterP95GrDb: number;
  /** Bus glue compressor settings (§2.4). */
  readonly glueRatio: number;
  /** Tape-warmth ADAA saturator settings (§2.4). */
  readonly tapeG: number;
  readonly tapeB: number;
  readonly tapeShelfDb: number;
  /** Soft-clip enabled on drums & foley buses (off for `S-E1`). */
  readonly busSoftClipEnabled: boolean;
  /** Whether L5 hit crest is hard-enforced (`false` = advisory for `S-E1`). */
  readonly l5HitCrestHard: boolean;
  /** Optional L4 soft-dip threshold in dB (`24` default; `18` for `S-rave`; `12` optional for `S-E1`). */
  readonly vacuumDipDb: number;

  // ---- Unified Gate 9 & Acoustic Sight fields (Wave M1) ----

  /** Maximum allowed `< 250 Hz` (`sub + low`) energy share percentage. */
  readonly sub250MaxPct: number;
  /** Body (`250–2500 Hz`) energy share percentage window. */
  readonly bodyPctRange: readonly [min: number, max: number];
  /** Snap (`2500–8000 Hz`) energy share percentage window. */
  readonly snapPctRange: readonly [min: number, max: number];
  /** Snap (`2500–8000 Hz`) relative band level window in dB (`10*log10(snap/all)`). */
  readonly snapDbRange: readonly [min: number, max: number];
  /** Air (`8000–20000 Hz`) energy share percentage window. */
  readonly airPctRange: readonly [min: number, max: number];
  /** Air (`8000–20000 Hz`) relative band level window in dB (`10*log10(air/all)`). */
  readonly airDbRange: readonly [min: number, max: number];
  /** Advisory spectral centroid window in Hz. */
  readonly centroidHzRange: readonly [min: number, max: number];
  /** Minimum EBU R128 3 s LRA in LU (hard for clips `>= 60 s`, advisory for clips `< 60 s`). */
  readonly lraMinLu: number;
  /** Minimum 5 ms / 50 ms hit transient crest in dB (Gate 9 v2 L5 & Acoustic Sight). */
  readonly transientCrestMinDb: number;
  /** Minimum detected pre-hit vacuums when no explicit `MixPlan.impacts` list is provided. */
  readonly minVacuums: number;
  /** Maximum sub (`20–90 Hz`) Side/Mid ratio in dB (mono bass discipline). */
  readonly subSideMidMaxDb: number;
  /** Maximum low-bass (`90–150 Hz`) Side/Mid ratio in dB (Gate 9 L10). */
  readonly lowBassSideMidMaxDb: number;
  /** Minimum air (`8000–20000 Hz`) Side/Mid ratio in dB (wide air discipline). */
  readonly airSideMidMinDb: number;
  /** Allowed bloom air (`8000–20000 Hz`) Side/Mid range in dB (Gate 9 L6). */
  readonly bloomAirSideMidRangeDb: readonly [min: number, max: number];
  /** Advisory sonic negative space percentage window (`400 ms` blocks >= 8 LU below P95). */
  readonly sonicNegativeSpaceRangePct: readonly [min: number, max: number];
  /** Maximum non-percussion, non-ostinato foreground onsets per second (Gate 9 L13). */
  readonly maxNonPercOnsetsPerSec: number;
  /** Maximum contiguous static-tone run per stem in ms (Gate 9 L9). */
  readonly maxStaticToneRunMs: number;
  /** Maximum contiguous dead air run in ms between first onset and last tail (Gate 9 L16). */
  readonly maxDeadAirMs: number;
  /** Maximum absolute EQ band move in dB (Gate 9 L18). */
  readonly maxEqMoveDb: number;
  /** Maximum final 250 ms RMS level in dBFS for clean ending (Gate 9 L19). */
  readonly final250msMaxRmsDbfs: number;
}

const STANDARD_GATE9_DEFAULTS = {
  sub250MaxPct: 65,
  snapPctRange: [8, 18] as readonly [number, number],
  snapDbRange: [-14, -8] as readonly [number, number],
  airPctRange: [4, 12] as readonly [number, number],
  airDbRange: [-20, -13] as readonly [number, number],
  centroidHzRange: [1200, 2800] as readonly [number, number],
  lraMinLu: 8,
  transientCrestMinDb: 6.0,
  minVacuums: 1,
  subSideMidMaxDb: -24,
  lowBassSideMidMaxDb: -15,
  airSideMidMinDb: -4,
  bloomAirSideMidRangeDb: [-4.0, 3.0] as readonly [number, number],
  sonicNegativeSpaceRangePct: [22, 40] as readonly [number, number],
  maxNonPercOnsetsPerSec: 4,
  maxStaticToneRunMs: 400,
  maxDeadAirMs: 250,
  maxEqMoveDb: 2.0,
  final250msMaxRmsDbfs: -36.0,
} as const;

export const SONIC_COMFORT_TARGETS: Readonly<Record<ComfortProfileId, SonicComfortTargets>> = {
  'gloss-pulse': {
    cartridgeId: 'S-A1',
    profile: 'gloss-pulse',
    integratedNominalLufs: -15.0,
    maxShortTermLufs: -12.0,
    maxMomentaryLufs: -10.5,
    plrWindowDb: [12, 15],
    dropVsThemeLu: [2.5, 3.5],
    l8ContrastRangeLu: [1.5, 5.0],
    spread400RangeDb: [7, 16],
    limiterMaxGrDb: 3.0,
    limiterP95GrDb: 1.0,
    glueRatio: 1.6,
    tapeG: 0.6,
    tapeB: 0.12,
    tapeShelfDb: -1.0,
    busSoftClipEnabled: true,
    l5HitCrestHard: true,
    vacuumDipDb: 24,
    ...STANDARD_GATE9_DEFAULTS,
    bodyPctRange: [20, 35],
  },
  'engraved-chamber': {
    cartridgeId: 'S-B1',
    profile: 'engraved-chamber',
    integratedNominalLufs: -17.0,
    maxShortTermLufs: -14.0,
    maxMomentaryLufs: -12.0,
    plrWindowDb: [14, 17],
    dropVsThemeLu: [2.0, 3.0],
    l8ContrastRangeLu: [1.5, 5.0],
    spread400RangeDb: [7, 16],
    limiterMaxGrDb: 2.5,
    limiterP95GrDb: 1.0,
    glueRatio: 1.6,
    tapeG: 0.5,
    tapeB: 0.1,
    tapeShelfDb: -1.5,
    busSoftClipEnabled: true,
    l5HitCrestHard: true,
    vacuumDipDb: 24,
    ...STANDARD_GATE9_DEFAULTS,
    bodyPctRange: [20, 42],
  },
  'break-telemetry': {
    cartridgeId: 'S-C1',
    profile: 'break-telemetry',
    integratedNominalLufs: -15.0,
    maxShortTermLufs: -12.0,
    maxMomentaryLufs: -10.5,
    plrWindowDb: [12, 15],
    dropVsThemeLu: [3.0, 4.0],
    l8ContrastRangeLu: [1.5, 5.0],
    spread400RangeDb: [7, 16],
    limiterMaxGrDb: 3.5,
    limiterP95GrDb: 1.5,
    glueRatio: 1.6,
    tapeG: 0.6,
    tapeB: 0.12,
    tapeShelfDb: -1.0,
    busSoftClipEnabled: true,
    l5HitCrestHard: true,
    vacuumDipDb: 24,
    ...STANDARD_GATE9_DEFAULTS,
    bodyPctRange: [20, 35],
  },
  'widescreen-noir': {
    cartridgeId: 'S-D1',
    profile: 'widescreen-noir',
    integratedNominalLufs: -18.0,
    maxShortTermLufs: -14.0,
    maxMomentaryLufs: -12.0,
    plrWindowDb: [15, 18],
    dropVsThemeLu: [3.0, 4.0],
    l8ContrastRangeLu: [1.5, 5.0],
    spread400RangeDb: [7, 16],
    limiterMaxGrDb: 3.5,
    limiterP95GrDb: 1.0,
    glueRatio: 1.6,
    tapeG: 0.5,
    tapeB: 0.1,
    tapeShelfDb: -1.5,
    busSoftClipEnabled: true,
    l5HitCrestHard: true,
    vacuumDipDb: 24,
    ...STANDARD_GATE9_DEFAULTS,
    bodyPctRange: [20, 35],
    lraMinLu: 11,
  },
  'liminal-hush': {
    cartridgeId: 'S-E1',
    profile: 'liminal-hush',
    integratedNominalLufs: -20.0,
    maxShortTermLufs: -16.0,
    maxMomentaryLufs: -14.0,
    plrWindowDb: [16, 20],
    dropVsThemeLu: [0.0, 3.0],
    l8ContrastRangeLu: [0.0, 3.5],
    spread400RangeDb: [5, 14],
    limiterMaxGrDb: 1.5,
    limiterP95GrDb: 0.5,
    glueRatio: 1.3,
    tapeG: 0.4,
    tapeB: 0.08,
    tapeShelfDb: -1.5,
    busSoftClipEnabled: false,
    l5HitCrestHard: false,
    vacuumDipDb: 12,
    ...STANDARD_GATE9_DEFAULTS,
    bodyPctRange: [20, 42],
  },
  'poster-optical': {
    cartridgeId: 'S-F1',
    profile: 'poster-optical',
    integratedNominalLufs: -16.0,
    maxShortTermLufs: -13.0,
    maxMomentaryLufs: -11.5,
    plrWindowDb: [13, 16],
    dropVsThemeLu: [2.5, 3.5],
    l8ContrastRangeLu: [1.5, 5.0],
    spread400RangeDb: [7, 16],
    limiterMaxGrDb: 3.0,
    limiterP95GrDb: 1.0,
    glueRatio: 1.6,
    tapeG: 0.6,
    tapeB: 0.12,
    tapeShelfDb: -1.0,
    busSoftClipEnabled: true,
    l5HitCrestHard: true,
    vacuumDipDb: 24,
    ...STANDARD_GATE9_DEFAULTS,
    bodyPctRange: [20, 42],
  },
  'rave-hyperpop': {
    cartridgeId: 'S-rave',
    profile: 'rave-hyperpop',
    integratedNominalLufs: -10.0,
    maxShortTermLufs: -7.5,
    maxMomentaryLufs: -6.0,
    plrWindowDb: [7, 13],
    dropVsThemeLu: [1.5, 4.0],
    l8ContrastRangeLu: [1.0, 5.5],
    spread400RangeDb: [5, 16],
    limiterMaxGrDb: 4.0,
    limiterP95GrDb: 1.5,
    glueRatio: 2.0,
    tapeG: 0.85,
    tapeB: 0.15,
    tapeShelfDb: -0.5,
    busSoftClipEnabled: true,
    l5HitCrestHard: true,
    vacuumDipDb: 18,
    ...STANDARD_GATE9_DEFAULTS,
    sub250MaxPct: 68,
    bodyPctRange: [16, 40],
    snapPctRange: [8, 24],
    snapDbRange: [-14, -6],
    airPctRange: [4, 18],
    airDbRange: [-20, -10],
    centroidHzRange: [1200, 3600],
    lraMinLu: 4,
    minVacuums: 0,
    sonicNegativeSpaceRangePct: [12, 40],
    maxNonPercOnsetsPerSec: 16,
  },
};

export const SONIC_CARTRIDGE_TO_PROFILE: Readonly<Record<string, ComfortProfileId>> = {
  'S-A1': 'gloss-pulse',
  'S-B1': 'engraved-chamber',
  'S-C1': 'break-telemetry',
  'S-D1': 'widescreen-noir',
  'S-E1': 'liminal-hush',
  'S-F1': 'poster-optical',
  'S-rave': 'rave-hyperpop',
};

function lookupCartridgeProfile(id: string): ComfortProfileId | undefined {
  if (id in SONIC_CARTRIDGE_TO_PROFILE) {
    return SONIC_CARTRIDGE_TO_PROFILE[id];
  }
  const low = id.toLowerCase();
  if (low === 's-rave' || low === 'rave') {
    return 'rave-hyperpop';
  }
  const upper = id.toUpperCase();
  if (upper in SONIC_CARTRIDGE_TO_PROFILE) {
    return SONIC_CARTRIDGE_TO_PROFILE[upper];
  }
  return undefined;
}

export function getComfortTargetsForProfile(profile?: string): SonicComfortTargets {
  if (profile && profile in SONIC_COMFORT_TARGETS) {
    return SONIC_COMFORT_TARGETS[profile as ComfortProfileId];
  }
  return SONIC_COMFORT_TARGETS['engraved-chamber'];
}

export function getComfortTargetsForCartridge(cartridgeId?: string): SonicComfortTargets {
  if (cartridgeId) {
    const mapped = lookupCartridgeProfile(cartridgeId);
    if (mapped) return SONIC_COMFORT_TARGETS[mapped];
  }
  return SONIC_COMFORT_TARGETS['engraved-chamber'];
}

/**
 * Authoritative comfort & Gate 9 target resolver shared across mixer/mastering,
 * `tools/sakugra-gate`, and `packages/studio-app/src/mcp/acousticSight.ts`.
 *
 * Accepts either a profile id (e.g. `'rave-hyperpop'`, `'gloss-pulse'`) or a sonic
 * cartridge id (e.g. `'S-rave'`, `'S-A1'`), falling back to `'engraved-chamber'`.
 */
export function resolveComfortTargets(profile?: string, cartridgeId?: string): SonicComfortTargets {
  if (profile) {
    if (profile in SONIC_COMFORT_TARGETS) {
      return SONIC_COMFORT_TARGETS[profile as ComfortProfileId];
    }
    const fromProfileCart = lookupCartridgeProfile(profile);
    if (fromProfileCart) {
      return SONIC_COMFORT_TARGETS[fromProfileCart];
    }
  }
  if (cartridgeId) {
    if (cartridgeId in SONIC_COMFORT_TARGETS) {
      return SONIC_COMFORT_TARGETS[cartridgeId as ComfortProfileId];
    }
    const fromCart = lookupCartridgeProfile(cartridgeId);
    if (fromCart) {
      return SONIC_COMFORT_TARGETS[fromCart];
    }
  }
  return SONIC_COMFORT_TARGETS['engraved-chamber'];
}

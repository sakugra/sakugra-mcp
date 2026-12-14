/**
 * Gate 9 / Acoustic Sight target resolution (Sound Law S4.2 + v2 Comfort Canon, Wave M1c).
 *
 * BYTE-IDENTICAL between the Gate package and `packages/studio-app/src/mcp/acousticSightTargets.ts`
 * (asserted by `s-rave-gate9.test.ts`), so `gate9.ts` and the Studio MCP plate never disagree on the same WAV.
 */
import { CANONICAL_SPECTRAL_BANDS, SHORT_CLIP_LRA_THRESHOLD_SEC, SONIC_COMFORT_TARGETS, resolveComfortTargets, type SonicComfortTargets } from '@sakugra/contracts';
import { GATE9_PROFILES, GATE9_PROFILE_ALIASES, S_RAVE_GATE9_OVERLAY, isGate9Profile, normalizeGate9Profile, type Gate9Profile } from './gate9Profiles.ts';

export { CANONICAL_SPECTRAL_BANDS, SHORT_CLIP_LRA_THRESHOLD_SEC };
export * from './gate9Profiles.ts';

/** Legacy Sound Law S4.2 thresholds: used when no `profile` / `cartridgeId` is given. */
export const ACOUSTIC_SIGHT_TARGETS = {
  sub250MaxPct: 65,
  bodyPct: [20, 35],
  snapPct: [8, 18],
  snapDb: [-14, -8],
  airPct: [4, 12],
  airDb: [-20, -13],
  centroidHz: [1200, 2800],
  lraLu: 8,
  spread400Db: 12,
  transientCrestDb: 7.5,
  minVacuums: 1,
  subSideMidMaxDb: -24,
  airSideMidMinDb: -4,
} as const;

/**
 * Pre-hit vacuum gap window: 60..200 ms (Sound Law S2, Gate 9 L4). The gap is walked on the 5 ms envelope,
 * whose window blurs both gap edges, so the reported gap adds `VACUUM_BLUR_MS` and the upper bound is
 * `200 ms + 5 ms window blur` (corrected gap <= 205 ms, i.e. envelope gap <= 200 ms). Was 250 ms before Wave M1c.
 */
export const VACUUM_GAP_MS = [60, 200] as const;
export const VACUUM_BLUR_MS = 5;
export const VACUUM_MAX_CORRECTED_MS = VACUUM_GAP_MS[1] + VACUUM_BLUR_MS;

export type Gate9SonicTargets = SonicComfortTargets & { readonly l5Advisory: boolean; readonly l9Advisory: boolean; readonly negativeSpacePct?: readonly [number, number] };

function resolveGate9ProfileAlias(p: string | undefined): Gate9Profile | undefined {
  if (isGate9Profile(p)) return p;
  return p !== undefined && !(p in SONIC_COMFORT_TARGETS) ? GATE9_PROFILE_ALIASES[p] : undefined;
}

/**
 * `resolveComfortTargets(profile, cartridgeId)` plus the Gate 9 advisory flags and the opt-in `S-rave` overlay.
 * A `Gate9Profile` key or hyphenated alias (as `profile`, or the third argument) layers its registry overlay on the default comfort targets.
 */
export function resolveGate9SonicTargets(profile?: string, cartridgeId?: string, gate9Profile?: Gate9Profile): Gate9SonicTargets {
  const g = (gate9Profile !== undefined ? normalizeGate9Profile(gate9Profile) : undefined) ?? resolveGate9ProfileAlias(profile);
  if (g) {
    const d = GATE9_PROFILES[g], t = resolveComfortTargets(d.mixProfile);
    return { ...t, l5Advisory: !t.l5HitCrestHard, l9Advisory: false, ...d.overlay };
  }
  const t = resolveComfortTargets(profile, cartridgeId);
  return t.profile === 'rave-hyperpop' ? { ...t, ...S_RAVE_GATE9_OVERLAY } : { ...t, l5Advisory: !t.l5HitCrestHard, l9Advisory: false };
}

export interface AcousticSightOptions {
  /** Comfort profile id (`'gloss-pulse'`, `'rave-hyperpop'`, ...), sonic cartridge id (`'S-A1'`, `'S-rave'`) or a Gate 9 genre profile key. */
  profile?: string;
  cartridgeId?: string;
  /** Gate 9 genre profile (also accepted as a `profile` key): calibrated targets, artifact detectors enforced. */
  gate9Profile?: Gate9Profile;
  /** Make the narrowband-whistle / hiss detectors hard checks (default: only under a Gate 9 genre profile). */
  enforceArtifacts?: boolean;
}

type Range = readonly [number, number];

export interface AcousticSightTargets {
  /** Stamped on the plate header and reports: the resolved comfort profile, or `'sound-law-s4.2'` (legacy). */
  sonicProfile: string;
  sub250MaxPct: number;
  bodyPct: Range;
  snapPct: Range;
  snapDb: Range;
  airPct: Range;
  airDb: Range;
  centroidHz: Range;
  lraLu: number;
  spread400Db: Range;
  transientCrestDb: number;
  crestHard: boolean;
  minVacuums: number;
  subSideMidMaxDb: number;
  airSideMidMinDb: number;
  /** Whistle / hiss detectors hard (`true`) or advisory warnings (`false`, legacy default). */
  artifactsHard: boolean;
}

export function resolveAcousticSightTargets(o: AcousticSightOptions = {}): AcousticSightTargets {
  const g = (o.gate9Profile !== undefined ? normalizeGate9Profile(o.gate9Profile) : undefined) ?? resolveGate9ProfileAlias(o.profile);
  if (g === 'cinematic_impact' || (!g && !o.profile && !o.cartridgeId)) {
    const L = ACOUSTIC_SIGHT_TARGETS;
    return {
      sonicProfile: g ?? 'sound-law-s4.2', sub250MaxPct: L.sub250MaxPct, bodyPct: L.bodyPct, snapPct: L.snapPct, snapDb: L.snapDb,
      airPct: L.airPct, airDb: L.airDb, centroidHz: L.centroidHz, lraLu: L.lraLu, spread400Db: [L.spread400Db, Infinity],
      transientCrestDb: L.transientCrestDb, crestHard: true, minVacuums: L.minVacuums, subSideMidMaxDb: L.subSideMidMaxDb, airSideMidMinDb: L.airSideMidMinDb,
      artifactsHard: o.enforceArtifacts ?? !!g,
    };
  }
  const t = g ? resolveGate9SonicTargets(g) : resolveGate9SonicTargets(o.profile, o.cartridgeId);
  const ov = g ? GATE9_PROFILES[g].overlay : undefined;
  return {
    sonicProfile: g ?? t.profile, sub250MaxPct: t.sub250MaxPct, bodyPct: ov?.bodyPctRange ?? t.bodyPctRange,
    snapPct: ov?.snapPctRange ?? t.snapPctRange, snapDb: ov?.snapDbRange ?? t.snapDbRange,
    airPct: ov?.airPctRange ?? t.airPctRange, airDb: ov?.airDbRange ?? t.airDbRange,
    centroidHz: ov?.centroidHzRange ?? t.centroidHzRange, lraLu: ov?.lraMinLu ?? t.lraMinLu, spread400Db: t.spread400RangeDb,
    transientCrestDb: t.transientCrestMinDb, crestHard: !t.l5Advisory, minVacuums: ov?.minVacuums ?? t.minVacuums,
    subSideMidMaxDb: t.subSideMidMaxDb, airSideMidMinDb: ov?.airSideMidMinDb ?? t.airSideMidMinDb,
    artifactsHard: o.enforceArtifacts ?? !!g,
  };
}

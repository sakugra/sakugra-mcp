/**
 * Gate 9 / Acoustic Sight target resolution (Sound Law S4.2 + v2 Comfort Canon, Wave M1c).
 *
 * BYTE-IDENTICAL between the Gate package and `packages/studio-app/src/mcp/acousticSightTargets.ts`
 * (asserted by `s-rave-gate9.test.ts`), so `gate9.ts` and the Studio MCP plate never disagree on the same WAV.
 */
import { CANONICAL_SPECTRAL_BANDS, SHORT_CLIP_LRA_THRESHOLD_SEC, resolveComfortTargets, type SonicComfortTargets } from '@sakugra/contracts';

export { CANONICAL_SPECTRAL_BANDS, SHORT_CLIP_LRA_THRESHOLD_SEC };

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

export type Gate9SonicTargets = SonicComfortTargets & { readonly l5Advisory: boolean; readonly l9Advisory: boolean };

/** `resolveComfortTargets(profile, cartridgeId)` plus the Gate 9 advisory flags and the opt-in `S-rave` overlay. */
export function resolveGate9SonicTargets(profile?: string, cartridgeId?: string): Gate9SonicTargets {
  const t = resolveComfortTargets(profile, cartridgeId);
  return t.profile === 'rave-hyperpop' ? { ...t, ...S_RAVE_GATE9_OVERLAY } : { ...t, l5Advisory: !t.l5HitCrestHard, l9Advisory: false };
}

export interface AcousticSightOptions {
  /** Comfort profile id (`'gloss-pulse'`, `'rave-hyperpop'`, ...) or sonic cartridge id (`'S-A1'`, `'S-rave'`). */
  profile?: string;
  cartridgeId?: string;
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
}

export function resolveAcousticSightTargets(o: AcousticSightOptions = {}): AcousticSightTargets {
  if (!o.profile && !o.cartridgeId) {
    const L = ACOUSTIC_SIGHT_TARGETS;
    return {
      sonicProfile: 'sound-law-s4.2', sub250MaxPct: L.sub250MaxPct, bodyPct: L.bodyPct, snapPct: L.snapPct, snapDb: L.snapDb,
      airPct: L.airPct, airDb: L.airDb, centroidHz: L.centroidHz, lraLu: L.lraLu, spread400Db: [L.spread400Db, Infinity],
      transientCrestDb: L.transientCrestDb, crestHard: true, minVacuums: L.minVacuums, subSideMidMaxDb: L.subSideMidMaxDb, airSideMidMinDb: L.airSideMidMinDb,
    };
  }
  const t = resolveGate9SonicTargets(o.profile, o.cartridgeId);
  return {
    sonicProfile: t.profile, sub250MaxPct: t.sub250MaxPct, bodyPct: t.bodyPctRange, snapPct: t.snapPctRange, snapDb: t.snapDbRange,
    airPct: t.airPctRange, airDb: t.airDbRange, centroidHz: t.centroidHzRange, lraLu: t.lraMinLu, spread400Db: t.spread400RangeDb,
    transientCrestDb: t.transientCrestMinDb, crestHard: !t.l5Advisory, minVacuums: t.minVacuums, subSideMidMaxDb: t.subSideMidMaxDb, airSideMidMinDb: t.airSideMidMinDb,
  };
}

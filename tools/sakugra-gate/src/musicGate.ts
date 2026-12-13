/**
 * Gate 9 Music Unified Runner (`runMusicGate()`).
 *
 * Enforces Tier T (Acoustic Integrity), Tier L (Sound Law), reports Tier A (Advisory +
 * per-profile windows), and optionally renders the Copperplate `acoustic_sight_plate.png`.
 */
import type { MixPlan, Score, SonicMixProfileWindows } from '@sakugra/contracts';
import {
  checkAcousticIntegrity,
  computeCanonicalS24LePcmSha256,
  type AcousticIntegrityMetrics,
  type AcousticIntegrityResult,
  type AudioBufferLike,
  type MusicGateCheck,
} from './acousticIntegrity.ts';
import {
  checkAcousticLaw,
  type AcousticComfortMetrics,
  type AcousticLawMetrics,
  type AcousticLawResult,
  type AcousticLawStem,
  type SonicMixProfileId,
} from './acousticLaw.ts';
import {
  evaluateAcousticComfort,
  RAVE_PROFILE_WINDOWS,
  resolveComfortTargets,
} from './acousticComfort.ts';
import { GATE9_PROFILES, isGate9Profile, normalizeGate9Profile, type Gate9Profile } from './gate9Profiles.ts';
import {
  MUSIC_SIGHT_PLATE_SIZE,
  renderMusicSightPlate,
  type MusicSightPlateOutput,
} from './acousticSightMusic.ts';

/** Proposed per-profile acoustic windows (S5 / Plan §6.2; advisory until calibrated). */
export const SONIC_MIX_PROFILE_WINDOWS: Readonly<Record<SonicMixProfileId, SonicMixProfileWindows>> = {
  'gloss-pulse': {
    profile: 'gloss-pulse',
    group: 'A',
    spread400MinDb: 12,
    plrMinDb: 9,
    subLowPctRange: [45, 64],
    bodyPctRange: [20, 35],
    snapDbRange: [-12, -9],
    airDbRange: [-16, -13],
    duckDepthDbRange: [4, 7],
    duckReleaseMsRange: [120, 220],
    onsetsPerSecRange: [2, 8],
    reverbVsDryLuRange: [-18, -12],
  },
  'engraved-chamber': {
    profile: 'engraved-chamber',
    group: 'B',
    spread400MinDb: 13,
    plrMinDb: 12,
    subLowPctRange: [40, 60],
    bodyPctRange: [25, 42],
    snapDbRange: [-14, -10],
    airDbRange: [-20, -15],
    duckDepthDbRange: [0, 3],
    duckReleaseMsRange: [200, 300],
    onsetsPerSecRange: [0.5, 4],
    reverbVsDryLuRange: [-16, -10],
  },
  'break-telemetry': {
    profile: 'break-telemetry',
    group: 'C',
    spread400MinDb: 12,
    plrMinDb: 9,
    subLowPctRange: [45, 62],
    bodyPctRange: [20, 35],
    snapDbRange: [-11, -8],
    airDbRange: [-17, -13],
    duckDepthDbRange: [2, 4],
    duckReleaseMsRange: [60, 100],
    onsetsPerSecRange: [6, 14],
    reverbVsDryLuRange: [-20, -14],
  },
  'widescreen-noir': {
    profile: 'widescreen-noir',
    group: 'D',
    spread400MinDb: 15,
    plrMinDb: 12,
    subLowPctRange: [48, 64],
    bodyPctRange: [20, 32],
    snapDbRange: [-13, -9],
    airDbRange: [-19, -14],
    duckDepthDbRange: [3, 6],
    duckReleaseMsRange: [150, 300],
    onsetsPerSecRange: [0.5, 5],
    reverbVsDryLuRange: [-15, -10],
  },
  'liminal-hush': {
    profile: 'liminal-hush',
    group: 'E',
    spread400MinDb: 12,
    plrMinDb: 11,
    subLowPctRange: [40, 62],
    bodyPctRange: [25, 42],
    snapDbRange: [-14, -11],
    airDbRange: [-20, -15],
    duckDepthDbRange: [1, 3],
    duckReleaseMsRange: [300, 500],
    onsetsPerSecRange: [0.2, 2],
    reverbVsDryLuRange: [-13, -8],
  },
  'poster-optical': {
    profile: 'poster-optical',
    group: 'F',
    spread400MinDb: 12,
    plrMinDb: 10,
    subLowPctRange: [42, 60],
    bodyPctRange: [25, 42],
    snapDbRange: [-12, -9],
    airDbRange: [-18, -14],
    duckDepthDbRange: [3, 5],
    duckReleaseMsRange: [120, 180],
    onsetsPerSecRange: [1, 6],
    reverbVsDryLuRange: [-17, -12],
  },
};

export function getSonicMixProfileWindows(profile?: string): SonicMixProfileWindows {
  const mapped = isGate9Profile(profile) ? GATE9_PROFILES[profile].mixProfile : profile;
  if (mapped === 'rave-hyperpop' || mapped === 'S-rave') return RAVE_PROFILE_WINDOWS;
  if (mapped && mapped in SONIC_MIX_PROFILE_WINDOWS) {
    return SONIC_MIX_PROFILE_WINDOWS[mapped as SonicMixProfileId];
  }
  return SONIC_MIX_PROFILE_WINDOWS['engraved-chamber'];
}

export {
  checkAcousticIntegrity,
  checkAcousticLaw,
  computeCanonicalS24LePcmSha256,
  evaluateAcousticComfort,
  renderMusicSightPlate,
  resolveComfortTargets,
  MUSIC_SIGHT_PLATE_SIZE,
  type SonicMixProfileId,
  type AcousticComfortMetrics,
  type AcousticIntegrityMetrics,
  type AcousticIntegrityResult,
  type AcousticLawMetrics,
  type AcousticLawResult,
  type AcousticLawStem,
  type AudioBufferLike,
  type MusicGateCheck,
  type MusicSightPlateOutput,
};

export interface MusicGateStemInput extends AcousticLawStem {}

export interface MusicGateInput {
  readonly left: AudioBufferLike;
  readonly right?: AudioBufferLike;
  readonly sampleRate?: number;
  readonly expectedFrames?: number;
  readonly profile?: Gate9Profile | (string & {});
  /** Gate 9 genre profile (`'widescreen-noir'` accepted as a deprecated `cinematic_impact` alias): supplies the mix profile when `profile` / mix plan / score give none. */
  readonly gate9Profile?: Gate9Profile;
  readonly exportProfile?: 'master' | 'social';
  readonly mixPlan?: MixPlan;
  readonly pcmSha256?: string;
  readonly repeatPcmSha256?: string;
  readonly repeatLeft?: AudioBufferLike;
  readonly repeatRight?: AudioBufferLike;
  readonly stems?: readonly MusicGateStemInput[];
  readonly premaster?: { readonly left: AudioBufferLike; readonly right?: AudioBufferLike };
  readonly pullSheet?: { readonly vaultPct: number; readonly ok: boolean };
  readonly score?: Score;
  readonly nonPercOnsetsSec?: readonly number[];
  readonly limiterGrDb?:
    | AudioBufferLike
    | { readonly maxDb: number; readonly p95Db: number; readonly traceDb?: AudioBufferLike };
  readonly eqMovesDb?: readonly number[];
  readonly gateVersion?: 1 | 2;
  readonly renderSightPlate?: boolean;
  readonly sightPlateTitle?: string;
}

export interface MusicGateResult {
  readonly pass: boolean;
  readonly tierTPass: boolean;
  readonly tierLPass: boolean;
  readonly checks: readonly MusicGateCheck[];
  readonly tierT: AcousticIntegrityResult;
  readonly tierL: AcousticLawResult;
  readonly failures: readonly string[];
  readonly advisories: readonly string[];
  readonly plate?: MusicSightPlateOutput;
}

/**
 * Run Gate 9 Music (Tier T + Tier L + Tier A) on a rendered PCM buffer and MixPlan.
 * Tier T and Tier L failures fail the gate (`pass === false`); Tier A checks are advisory only.
 */
export function runMusicGate(input: MusicGateInput): MusicGateResult {
  const isV2 = (input.gateVersion ?? 1) === 2;
  const g9Prop = normalizeGate9Profile(input.gate9Profile);
  const rawInput =
    input.profile ?? input.mixPlan?.profile ?? (isV2 ? input.score?.sonic?.cartridge : undefined);
  const g9 = isGate9Profile(rawInput) ? rawInput : g9Prop;
  const comfortInput = isGate9Profile(rawInput)
    ? GATE9_PROFILES[rawInput].mixProfile
    : rawInput ?? (g9Prop ? GATE9_PROFILES[g9Prop].mixProfile : undefined);
  const profileName = isV2 ? resolveComfortTargets(comfortInput).profile : comfortInput;
  const lawProfile = g9 ?? profileName;

  const tierT = checkAcousticIntegrity({
    left: input.left,
    right: input.right,
    sampleRate: input.sampleRate,
    expectedFrames: input.expectedFrames,
    profile: profileName,
    exportProfile: input.exportProfile,
    mixPlan: input.mixPlan,
    pcmSha256: input.pcmSha256,
    repeatPcmSha256: input.repeatPcmSha256,
    repeatLeft: input.repeatLeft,
    repeatRight: input.repeatRight,
    stems: input.stems,
    premaster: input.premaster,
    gateVersion: input.gateVersion,
  });

  const profileWindows = getSonicMixProfileWindows(profileName);

  const tierL = checkAcousticLaw(
    {
      left: input.left,
      right: input.right,
      sampleRate: input.sampleRate,
      profile: lawProfile,
      profileWindows,
      mixPlan: input.mixPlan,
      stems: input.stems,
      pullSheet: input.pullSheet,
      score: input.score,
      nonPercOnsetsSec: input.nonPercOnsetsSec,
      limiterGrDb: input.limiterGrDb,
      eqMovesDb: input.eqMovesDb,
      gateVersion: input.gateVersion,
    },
    tierT.metrics,
  );

  const checks: readonly MusicGateCheck[] = [...tierT.checks, ...tierL.checks];
  const failures = [...tierT.failures, ...tierL.failures];
  const advisories = [...tierL.advisories];
  const pass = tierT.pass && tierL.pass;

  const plate =
    input.renderSightPlate !== false
      ? renderMusicSightPlate({
          title: input.sightPlateTitle ?? profileName ?? 'music',
          integrity: tierT.metrics,
          law: tierL.metrics,
          checks,
          profileWindows,
          mixPlan: input.mixPlan,
          limiterGrDb: input.limiterGrDb,
        })
      : undefined;

  return {
    pass,
    tierTPass: tierT.pass,
    tierLPass: tierL.pass,
    checks,
    tierT,
    tierL,
    failures,
    advisories,
    ...(plate ? { plate } : {}),
  };
}

/**
 * Gate 9 Music Tier L (Sound Law `L1..L13`, plus v2 `L14..L19` via `acousticComfort.ts`)
 * and Tier A (Advisory + per-profile windows).
 *
 * Pure TypeScript over PCM using `detMath` from `@sakugra/contracts` (zero engine
 * transcendentals, zero exponentiation operator, zero nondeterministic globals).
 */
import {
  CANONICAL_SPECTRAL_BANDS as B,
  SHORT_CLIP_LRA_THRESHOLD_SEC,
  STANDALONE_COMPOSER_VERSION,
  clamp,
  type MixPlan,
  type Score,
  type SonicMixProfileWindows,
} from '@sakugra/contracts';
import {
  buildKPowerPrefix,
  detDb10,
  detRound,
  integratedLufsFromKPrefix,
  nearestRankPercentile,
  type AcousticIntegrityMetrics,
  type AudioBufferLike,
  type MusicGateCheck,
} from './acousticIntegrity.ts';
import {
  DEFAULT_PROFILE_WINDOWS,
  RAVE_PROFILE_WINDOWS,
  bandEnergy,
  bandpassMidForOnsets,
  computeStemActivity,
  detectAudioOnsetsSec,
  detectMusicVacuums,
  evaluateAcousticComfort,
  extractScoreNonPercOnsetsSec,
  gatedLoudnessRange,
  isPercMixRole,
  maxEventsIn1SecWindow,
  maxStaticToneRunForBuffer,
  parseLimiterGr,
  resolveScoreSectionSpans,
  sectionIntegratedLufs,
  welchMidSide,
  type AcousticComfortMetrics,
  type DetectedMusicVacuum,
  type LimiterGrInput,
} from './acousticComfort.ts';
import { isGate9Profile, resolveGate9SonicTargets } from './acousticSightTargets.ts';

export type { AcousticComfortMetrics, DetectedMusicVacuum };

export type SonicMixProfileId =
  | 'gloss-pulse'
  | 'engraved-chamber'
  | 'break-telemetry'
  | 'widescreen-noir'
  | 'liminal-hush'
  | 'poster-optical';

export interface AcousticLawStem {
  readonly id: string;
  readonly bus?: string;
  readonly role?: string;
  readonly foreground?: boolean;
  readonly ostinato?: boolean;
  readonly left: AudioBufferLike;
  readonly right?: AudioBufferLike;
}

export interface AcousticLawInput {
  readonly left: AudioBufferLike;
  readonly right?: AudioBufferLike;
  readonly sampleRate?: number;
  readonly profile?: string;
  readonly profileWindows?: SonicMixProfileWindows;
  readonly mixPlan?: MixPlan;
  readonly stems?: readonly AcousticLawStem[];
  readonly pullSheet?: { readonly vaultPct: number; readonly ok: boolean };
  readonly score?: Score;
  readonly nonPercOnsetsSec?: readonly number[];
  readonly limiterGrDb?: LimiterGrInput;
  readonly eqMovesDb?: readonly number[];
  readonly gateVersion?: 1 | 2;
}

export interface LoudnessPoint {
  readonly timeSec: number;
  readonly lufs: number;
}

export interface AcousticLawMetrics {
  readonly profile: string;
  readonly durationSec: number;
  readonly momentaryMaxLufs: number;
  readonly momentaryMaxPosPct: number;
  readonly momentaryMaxTimeSec: number;
  readonly climaxDeltaSec: number;
  readonly rivalPeakCount: number;
  readonly planForegroundCount: number;
  readonly maxActiveForegroundStems: number;
  readonly stemActivityPer100ms: readonly number[];
  readonly detectedVacuums: readonly DetectedMusicVacuum[];
  readonly matchedImpactsCount: number;
  readonly declaredImpactsCount: number;
  readonly minHitCrestDb: number;
  readonly maxCrestDb: number;
  readonly bloomAirSideMidDb: number;
  readonly spread400Db: number;
  readonly lraLu: number;
  readonly preClimaxMedianLufs: number;
  readonly climaxSectionLufs: number;
  readonly sectionContrastLu: number;
  readonly maxStaticToneRunMs: number;
  readonly subSideMidDb: number;
  readonly lowBassSideMidDb: number;
  readonly sub250Pct: number;
  readonly bodyPct: number;
  readonly snapDb: number;
  readonly airDb: number;
  readonly centroidHz: number;
  readonly plrDb: number;
  readonly sonicNegativeSpacePct: number;
  readonly vaultPct: number;
  readonly pullSheetOk: boolean;
  readonly maxNonPercOnsetsPerSec: number;
  readonly momentaryCurve: readonly LoudnessPoint[];
  readonly shortTermCurve: readonly LoudnessPoint[];
  readonly spectralProfile: {
    readonly subPct: number;
    readonly lowPct: number;
    readonly subLowPct: number;
    readonly bodyPct: number;
    readonly snapDb: number;
    readonly airDb: number;
  };
  readonly comfort?: AcousticComfortMetrics;
}

export interface AcousticLawResult {
  readonly pass: boolean;
  readonly tierLPass: boolean;
  readonly checks: readonly MusicGateCheck[];
  readonly failures: readonly string[];
  readonly advisories: readonly string[];
  readonly metrics: AcousticLawMetrics;
}

// ------------------------------------------------------------------ Tier L + Tier A

export function checkAcousticLaw(
  input: AcousticLawInput,
  integrityMetrics?: AcousticIntegrityMetrics,
): AcousticLawResult {
  const isV2 = (input.gateVersion ?? 1) === 2;
  const sr = input.sampleRate ?? 48_000;
  const left = input.left;
  const right = input.right ?? input.left;
  const n = Math.min(left.length, right.length);
  const durationSec = n / sr;
  const rawProfile = input.profile ?? input.mixPlan?.profile;
  const hasGate9 = isGate9Profile(rawProfile) && rawProfile !== 'cinematic_impact';
  const comfortTargets = resolveGate9SonicTargets(rawProfile, input.score?.sonic?.cartridge);
  const isRave = (isV2 || hasGate9) && comfortTargets.profile === 'rave-hyperpop';
  const profile = isV2 ? comfortTargets.profile : (rawProfile ?? 'engraved-chamber');
  const winSpec = input.profileWindows ?? (isRave ? RAVE_PROFILE_WINDOWS : { ...DEFAULT_PROFILE_WINDOWS, ...(hasGate9 && comfortTargets.bodyPctRange ? { bodyPctRange: comfortTargets.bodyPctRange } : {}), profile });

  const mid = new Float64Array(n);
  const side = new Float64Array(n);
  const pPre = new Float64Array(n + 1);
  let samplePeak = 0;
  for (let i = 0; i < n; i++) {
    const l = Number.isFinite(left[i]) ? left[i] : 0;
    const r = Number.isFinite(right[i]) ? right[i] : 0;
    mid[i] = 0.5 * (l + r);
    side[i] = 0.5 * (l - r);
    pPre[i + 1] = pPre[i] + (input.right ? 0.5 * (l * l + r * r) : l * l);
    const al = Math.abs(l);
    const ar = Math.abs(r);
    if (al > samplePeak) samplePeak = al;
    if (ar > samplePeak) samplePeak = ar;
  }

  const kPre = n > 0 ? buildKPowerPrefix(left, input.right ?? null, sr) : new Float64Array(1);
  const sectionSpans = resolveScoreSectionSpans(input.score, n);

  // Momentary (400 ms) & Short-Term (3 s) curves
  const w4 = Math.round(0.4 * sr);
  const w3 = Math.round(3.0 * sr);
  const hop100 = Math.round(0.1 * sr);
  const momentaryBlocks: { centerSample: number; timeSec: number; lufs: number }[] = [];
  for (let a = 0; a + w4 <= n; a += hop100) {
    const p = (kPre[a + w4] - kPre[a]) / w4;
    const lufs = p > 0 ? -0.691 + detDb10(p) : -120;
    const centerSample = a + w4 / 2;
    momentaryBlocks.push({ centerSample, timeSec: centerSample / sr, lufs });
  }
  const shortTermCurve: LoudnessPoint[] = [];
  let maxShortTermLufs = -Infinity;
  for (let a = 0; a + w3 <= n; a += hop100) {
    const p = (kPre[a + w3] - kPre[a]) / w3;
    const lufs = p > 0 ? -0.691 + detDb10(p) : -120;
    if (lufs > maxShortTermLufs) maxShortTermLufs = lufs;
    shortTermCurve.push({ timeSec: (a + w3 / 2) / sr, lufs: detRound(lufs, 2) });
  }

  // L1: Momentary max position (v1: 60..85% & <= 0.5s of climaxSample; v2: anywhere in drop section or 60..85%)
  let peakBlockIdx = 0;
  for (let i = 1; i < momentaryBlocks.length; i++) {
    if (momentaryBlocks[i].lufs > momentaryBlocks[peakBlockIdx].lufs) peakBlockIdx = i;
  }
  const peakBlock = momentaryBlocks[peakBlockIdx] ?? { centerSample: 0, timeSec: 0, lufs: -120 };
  const momentaryMaxPosPct = n > 0 ? (peakBlock.centerSample / n) * 100 : 0;
  const declaredClimaxSample = input.mixPlan?.climaxSample;
  const climaxDeltaSec =
    declaredClimaxSample !== undefined ? Math.abs(peakBlock.centerSample - declaredClimaxSample) / sr : 0;
  const dropSpans = sectionSpans.filter((s) => s.role === 'drop');
  const l1Ok = isV2
    ? momentaryBlocks.length > 0 &&
      (dropSpans.length > 0
        ? dropSpans.some((s) => peakBlock.centerSample >= s.startSample && peakBlock.centerSample <= s.endSample)
        : momentaryMaxPosPct >= 60 && momentaryMaxPosPct <= 85)
    : momentaryBlocks.length > 0 &&
      momentaryMaxPosPct >= 60 &&
      momentaryMaxPosPct <= 85 &&
      (declaredClimaxSample === undefined || climaxDeltaSec <= 0.5);

  // L2: 0 rival momentary peaks within 1.0 LU of climax peak more than 4.0 s away (v2 excludes the drop itself)
  const climaxCenterSec = declaredClimaxSample !== undefined ? declaredClimaxSample / sr : peakBlock.timeSec;
  let rivalPeakCount = 0;
  for (const b of momentaryBlocks) {
    if (isV2 && dropSpans.some((s) => b.centerSample >= s.startSample && b.centerSample <= s.endSample)) {
      continue;
    }
    if (Math.abs(b.timeSec - climaxCenterSec) > 4.0 && b.lufs >= peakBlock.lufs - 1.0) {
      rivalPeakCount++;
    }
  }
  const l2Ok = momentaryBlocks.length > 0 && rivalPeakCount === 0;

  // L3: Foreground streams <= 3 (v2 fuses drums+foley, bass, music, vo; verb never counts)
  const planForegroundCount = input.mixPlan ? input.mixPlan.stems.filter((s) => s.foreground).length : 0;
  let stemActivityPer100ms: number[] = [];
  let maxActiveForegroundStems = planForegroundCount;
  if (input.stems && input.stems.length > 0 && n >= hop100) {
    const act = computeStemActivity(input.stems, input.mixPlan, n, sr, hop100, isV2);
    stemActivityPer100ms = act.activity;
    maxActiveForegroundStems = act.maxActive;
  } else {
    for (let a = 0; a + hop100 <= n; a += hop100) stemActivityPer100ms.push(planForegroundCount);
  }
  const l3Ok = planForegroundCount <= 3 && maxActiveForegroundStems <= 3;

  // L4 & L5: 1 ms crest & pre-hit vacuum detector
  const ms = sr / 1000;
  const cells = Math.floor(n / ms);
  const env5Db = new Float64Array(cells);
  const crest = new Float64Array(cells).fill(NaN);
  const winPow = (c: number, halfMs: number): number => {
    const a = clamp(Math.round(c - halfMs * ms), 0, n);
    const b = clamp(Math.round(c + halfMs * ms), 0, n);
    return b > a ? Math.max(0, pPre[b] - pPre[a]) / (b - a) : 0;
  };
  let maxCrestDb = 0;
  for (let i = 0; i < cells; i++) {
    const c = (i + 0.5) * ms;
    const p5 = winPow(c, 2.5);
    env5Db[i] = detDb10(p5 + 1e-30);
    if (env5Db[i] > -45) {
      const p50 = winPow(c, 25);
      crest[i] = detDb10((p5 + 1e-30) / (p50 + 1e-30));
      if (crest[i] > maxCrestDb) maxCrestDb = crest[i];
    }
  }

  const impacts = input.mixPlan?.impacts ?? [];
  const l4DipDb = isV2 ? comfortTargets.vacuumDipDb : 24;
  const l4MinGapMs = isV2 && l4DipDb <= 12 ? 40 : 60;
  const l4CrestSeed = isV2 ? (comfortTargets.l5HitCrestHard ? 6.0 : 2.5) : 7.5;
  const vacResult = detectMusicVacuums(env5Db, crest, cells, sr, impacts, {
    dipDb: l4DipDb,
    minGapMs: l4MinGapMs,
    crestSeedThresh: l4CrestSeed,
    probeDeclared: isV2,
  });
  const detectedVacuums = vacResult.detected;
  const matchedImpactsCount = vacResult.matchedCount;
  const minHitCrestDb = vacResult.minHitCrestDb;
  const l4MinVacuums = isV2 || hasGate9 ? comfortTargets.minVacuums : 1;
  const l4Ok = impacts.length > 0 ? matchedImpactsCount === impacts.length : detectedVacuums.length >= l4MinVacuums;
  const l5Thresh = isV2 ? 6.0 : 7.5;
  const l5Ok = minHitCrestDb >= l5Thresh;
  const l5Tier: 'L' | 'A' = (isV2 || hasGate9) && comfortTargets.l5Advisory ? 'A' : 'L';

  // Global Welch spectrum (8192-pt Hann) for L6, L10, L11, Tier A centroid
  const { pm, ps, df, nFft, totalWinPow } = welchMidSide(mid, side, sr, 0, n);
  const totBand = (f0: number, f1: number): number =>
    bandEnergy(pm, df, nFft, f0, f1) + bandEnergy(ps, df, nFft, f0, f1);
  const allEnergy = totBand(...B.full) || 1e-30;
  const smBand = (f0: number, f1: number): number => {
    const m = bandEnergy(pm, df, nFft, f0, f1);
    const s = bandEnergy(ps, df, nFft, f0, f1);
    if (m + s < allEnergy * 1e-7) return -60;
    return detRound(clamp(detDb10((s + 1e-30) / (m + 1e-30)), -60, 20), 1);
  };

  // L6: Bloom air side/mid in [-4.0, +3.0] dB (v2 passes when air band < -45 dBFS)
  const bloomAirSmValues: number[] = [];
  const bloomChecksOk: boolean[] = [];
  let allBloomAirAbsent = true;
  const evalAirWindow = (
    wPm: Float64Array,
    wPs: Float64Array,
    wDf: number,
    wNfft: number,
    wWinPow: number,
    wTotal: number,
  ): void => {
    const mAir = bandEnergy(wPm, wDf, wNfft, ...B.air);
    const sAir = bandEnergy(wPs, wDf, wNfft, ...B.air);
    const airPow = wWinPow > 0 ? (2 * (mAir + sAir)) / (wNfft * wWinPow) : 0;
    const airDbfs = airPow > 0 ? detDb10(airPow) : -Infinity;
    const sm =
      mAir + sAir < Math.max(1e-18, wTotal * 1e-7)
        ? -60
        : detRound(clamp(detDb10((sAir + 1e-30) / (mAir + 1e-30)), -60, 20), 2);
    bloomAirSmValues.push(sm);
    if (isV2 && airDbfs < -45) {
      bloomChecksOk.push(true);
    } else {
      allBloomAirAbsent = false;
      bloomChecksOk.push(sm >= -4.0 && sm <= 3.0);
    }
  };

  if (impacts.length > 0) {
    for (const imp of impacts) {
      const a = clamp(Math.round(imp.hit), 0, n);
      const b = clamp(Math.round(imp.bloomEnd), a, n);
      if (b - a > 64) {
        const bm = welchMidSide(mid, side, sr, a, b);
        const totalBloom =
          bandEnergy(bm.pm, bm.df, bm.nFft, ...B.full) + bandEnergy(bm.ps, bm.df, bm.nFft, ...B.full);
        evalAirWindow(bm.pm, bm.ps, bm.df, bm.nFft, bm.totalWinPow, totalBloom);
      } else {
        bloomAirSmValues.push(-60);
        bloomChecksOk.push(isV2);
      }
    }
  } else {
    evalAirWindow(pm, ps, df, nFft, totalWinPow, allEnergy);
  }
  const l6Ok = bloomChecksOk.length > 0 && bloomChecksOk.every(Boolean);
  const bloomAirSideMidDb = bloomAirSmValues.reduce(
    (worst, v) => (v < -4 || v > 3 ? v : worst),
    bloomAirSmValues[0] ?? -60,
  );

  // L7: Dynamics (v1: spread400 >= 12; v2: spread400 in targets.spread400RangeDb)
  const sp400 = gatedLoudnessRange(kPre, sr, 0.4);
  const lra = gatedLoudnessRange(kPre, sr, 3.0);
  const spread400Db = Number.isFinite(sp400.range) ? sp400.range : 0;
  const lraLu = Number.isFinite(lra.range) ? lra.range : 0;
  const lraMin = isV2 ? comfortTargets.lraMinLu : profile === 'widescreen-noir' || profile === 'D' ? 11 : 8;
  const shortClip = durationSec < SHORT_CLIP_LRA_THRESHOLD_SEC;
  const [spLo, spHi] = comfortTargets.spread400RangeDb;
  const l7Ok = isV2
    ? shortClip
      ? spread400Db >= spLo && spread400Db <= spHi
      : spread400Db >= spLo && spread400Db <= spHi && lraLu >= lraMin
    : shortClip
      ? spread400Db >= 12
      : spread400Db >= 12 && lraLu >= lraMin;

  // L8: Section contrast (v1: climax vs pre-climax median >= 6 LU; v2: drop section - theme section in target range)
  let climaxSectionLufs = -120;
  let preClimaxMedianLufs = -Infinity;
  let sectionContrastLu = -Infinity;
  let l8Ok = false;
  if (isV2) {
    const themeSpans = sectionSpans.filter((s) => s.role === 'theme');
    const fallbackPreSpans =
      themeSpans.length > 0 ? themeSpans : sectionSpans.filter((s) => s.role === 'intro' || s.role === 'build');
    if (dropSpans.length > 0 && fallbackPreSpans.length > 0) {
      climaxSectionLufs = sectionIntegratedLufs(kPre, dropSpans, sr);
      preClimaxMedianLufs = sectionIntegratedLufs(kPre, fallbackPreSpans, sr);
    } else {
      const dropStart = clamp(declaredClimaxSample ?? Math.round(0.65 * n), 0, n);
      const dropEnd = clamp(dropStart + Math.round(3.0 * sr), dropStart, n);
      const themeStart = Math.min(Math.round(0.2 * sr), Math.floor(dropStart * 0.1));
      const themeEnd = clamp(Math.max(themeStart + Math.round(0.5 * sr), dropStart - Math.round(1.5 * sr)), themeStart, dropStart);
      climaxSectionLufs = sectionIntegratedLufs(
        kPre,
        [{ id: 'drop', role: 'drop', startSample: dropStart, endSample: dropEnd }],
        sr,
      );
      preClimaxMedianLufs = sectionIntegratedLufs(
        kPre,
        [{ id: 'theme', role: 'theme', startSample: themeStart, endSample: themeEnd }],
        sr,
      );
    }
    sectionContrastLu =
      Number.isFinite(climaxSectionLufs) && Number.isFinite(preClimaxMedianLufs)
        ? climaxSectionLufs - preClimaxMedianLufs
        : -Infinity;
    const [cLo, cHi] = comfortTargets.l8ContrastRangeLu;
    l8Ok = Number.isFinite(sectionContrastLu) && sectionContrastLu >= cLo && sectionContrastLu <= cHi;
  } else {
    const climaxSample = declaredClimaxSample ?? peakBlock.centerSample;
    const climaxWinLo = climaxSample - 0.5 * sr;
    const climaxWinHi = climaxSample + 2.0 * sr;
    const preClimaxBlocks: number[] = [];
    for (const b of momentaryBlocks) {
      if (b.centerSample >= climaxWinLo && b.centerSample <= climaxWinHi) {
        if (b.lufs > climaxSectionLufs) climaxSectionLufs = b.lufs;
      } else if (b.centerSample < climaxWinLo && b.lufs > -70) {
        preClimaxBlocks.push(b.lufs);
      }
    }
    preClimaxBlocks.sort((a, b) => a - b);
    preClimaxMedianLufs = preClimaxBlocks.length > 0 ? nearestRankPercentile(preClimaxBlocks, 0.5) : -Infinity;
    sectionContrastLu =
      Number.isFinite(preClimaxMedianLufs) && climaxSectionLufs > -70
        ? climaxSectionLufs - preClimaxMedianLufs
        : -Infinity;
    l8Ok = Number.isFinite(sectionContrastLu) && sectionContrastLu >= 6.0;
  }

  // L9: Static tone check per stem
  let maxStaticToneRunMs = 0;
  if (input.stems && input.stems.length > 0) {
    for (const st of input.stems) {
      const rL = maxStaticToneRunForBuffer(st.left, sr);
      if (rL > maxStaticToneRunMs) maxStaticToneRunMs = rL;
      if (st.right) {
        const rR = maxStaticToneRunForBuffer(st.right, sr);
        if (rR > maxStaticToneRunMs) maxStaticToneRunMs = rR;
      }
    }
  } else {
    maxStaticToneRunMs = maxStaticToneRunForBuffer(mid, sr);
  }
  const l9Ok = maxStaticToneRunMs <= comfortTargets.maxStaticToneRunMs;
  const l9Tier: 'L' | 'A' = isV2 && comfortTargets.l9Advisory ? 'A' : 'L';

  // L10: Low-end side/mid mono discipline
  const subSideMidDb = smBand(...B.sub);
  const lowBassSideMidDb = smBand(...B.lowBassStereo);
  const l10Ok = subSideMidDb <= comfortTargets.subSideMidMaxDb && lowBassSideMidDb <= comfortTargets.lowBassSideMidMaxDb;

  // L11: Spectral balance on CANONICAL_SPECTRAL_BANDS (v2 enforces upper limits only in Tier L; lower bounds advisory in Tier A)
  const subPct = detRound((100 * totBand(...B.sub)) / allEnergy, 1);
  const lowPct = detRound((100 * totBand(...B.low)) / allEnergy, 1);
  const sub250Pct = detRound((100 * totBand(...B.subLow)) / allEnergy, 1);
  const bodyPct = detRound((100 * totBand(...B.body)) / allEnergy, 1);
  const snapDb = detRound(detDb10(Math.max(1e-30, totBand(...B.snap) / allEnergy)), 1);
  const airDb = detRound(detDb10(Math.max(1e-30, totBand(...B.air) / allEnergy)), 1);
  const [snapLo, snapHi] = isV2 ? comfortTargets.snapDbRange : [-14, -8];
  const [airLo, airHi] = isV2 ? comfortTargets.airDbRange : [-20, -13];
  const sub250Max = isV2 ? comfortTargets.sub250MaxPct : 65;
  const l11Ok = isV2
    ? sub250Pct < sub250Max && snapDb <= snapHi && airDb <= airHi
    : sub250Pct < sub250Max && snapDb >= snapLo && snapDb <= snapHi && airDb >= airLo && airDb <= airHi;

  // Centroid (20..20000 Hz)
  let fw = 0;
  for (let k = Math.ceil(20 / df); k * df < 20000 && k <= nFft / 2; k++) {
    fw += k * df * (pm[k] + ps[k]);
  }
  const centroidHz = Math.round(fw / allEnergy);

  // L12: Pull sheet (vaultPct >= 80 && ok === true)
  let vaultPct = 0;
  let pullSheetOk = false;
  if (input.pullSheet) {
    vaultPct = input.pullSheet.vaultPct;
    pullSheetOk = input.pullSheet.ok;
  } else if (input.mixPlan && input.mixPlan.stems.length > 0) {
    const total = input.mixPlan.stems.length;
    const vaulted = input.mixPlan.stems.filter((s) => !s.bespoke && Boolean(s.vaultRef)).length;
    vaultPct = detRound((100 * vaulted) / total, 1);
    pullSheetOk = vaultPct >= 80;
  }
  const l12Ok = pullSheetOk && vaultPct >= 80;

  // L13: Non-percussion, non-ostinato onsets <= 4 per second
  let maxNonPercOnsetsPerSec = 0;
  if (input.nonPercOnsetsSec) {
    maxNonPercOnsetsPerSec = maxEventsIn1SecWindow(input.nonPercOnsetsSec);
  } else if (input.score) {
    maxNonPercOnsetsPerSec = maxEventsIn1SecWindow(extractScoreNonPercOnsetsSec(input.score));
  } else if (input.stems && input.stems.length > 0) {
    const planRoleByTrack = new Map((input.mixPlan?.stems ?? []).map((s) => [s.trackId, s.role]));
    const sumBuf = new Float64Array(n);
    let hasNonPerc = false;
    for (const st of input.stems) {
      const role = st.role ?? planRoleByTrack.get(st.id);
      if (st.ostinato || isPercMixRole(role, st.bus)) continue;
      hasNonPerc = true;
      for (let i = 0; i < Math.min(n, st.left.length); i++) {
        sumBuf[i] += st.right ? 0.5 * (st.left[i] + st.right[i]) : st.left[i];
      }
    }
    if (hasNonPerc) {
      maxNonPercOnsetsPerSec = maxEventsIn1SecWindow(detectAudioOnsetsSec(sumBuf, sr));
    }
  } else {
    maxNonPercOnsetsPerSec = maxEventsIn1SecWindow(detectAudioOnsetsSec(bandpassMidForOnsets(mid, sr), sr));
  }
  const l13Max = isV2 || hasGate9 ? comfortTargets.maxNonPercOnsetsPerSec : 4;
  const l13Ok = maxNonPercOnsetsPerSec <= l13Max;

  // Tier A metrics: PLR, Sonic Negative Space %, Limiter GR
  const integratedLufs = integrityMetrics?.integratedLufs ?? integratedLufsFromKPrefix(kPre, sr);
  const truePeakDbtp =
    integrityMetrics?.truePeakDbtp ?? (samplePeak > 0 ? detDb10(samplePeak * samplePeak) : -Infinity);
  const plrDb =
    Number.isFinite(truePeakDbtp) && Number.isFinite(integratedLufs)
      ? detRound(truePeakDbtp - integratedLufs, 2)
      : 0;

  let negSpaceCount = 0;
  if (Number.isFinite(sp400.p95) && momentaryBlocks.length > 0) {
    const negThresh = sp400.p95 - 8.0;
    for (const b of momentaryBlocks) {
      if (b.lufs <= negThresh && (!isV2 || b.lufs > -45)) negSpaceCount++;
    }
  }
  const sonicNegativeSpacePct =
    momentaryBlocks.length > 0 ? detRound((100 * negSpaceCount) / momentaryBlocks.length, 1) : 0;
  const [nsLo, nsHi] = comfortTargets.negativeSpacePct ?? (isV2 ? comfortTargets.sonicNegativeSpaceRangePct : [22, Infinity]);
  const negSpaceOk = sonicNegativeSpacePct >= nsLo && sonicNegativeSpacePct <= nsHi;
  const [cenLo, cenHi] = isV2 ? comfortTargets.centroidHzRange : [1200, 2800];

  const gr = parseLimiterGr(input.limiterGrDb);

  // v2 Comfort checks (L14..L19)
  const effectiveMaxShortTermLufs = Number.isFinite(maxShortTermLufs) ? maxShortTermLufs : integratedLufs;
  const comfortRes = isV2
    ? evaluateAcousticComfort({
        targets: comfortTargets,
        kPre,
        pPre,
        env5Db,
        n,
        sr,
        integratedLufs,
        maxMomentaryLufs: peakBlock.lufs,
        maxShortTermLufs: effectiveMaxShortTermLufs,
        sectionSpans,
        mixPlan: input.mixPlan,
        score: input.score,
        limiterGrDb: input.limiterGrDb,
        eqMovesDb: input.eqMovesDb,
      })
    : null;

  const mk = (
    tier: 'L' | 'A',
    id: string,
    name: string,
    ok: boolean,
    value: number | string | boolean,
    want: string,
    skipped?: boolean,
  ): MusicGateCheck => ({ tier, id, name, ok, value, want, ...(skipped ? { skipped: true } : {}) });

  const lawChecks: MusicGateCheck[] = [
    mk(
      'L',
      'L1',
      'Climax momentary peak position',
      l1Ok,
      isV2
        ? `${detRound(peakBlock.timeSec, 2)}s (${detRound(momentaryMaxPosPct, 1)}%)`
        : `${detRound(momentaryMaxPosPct, 1)}% (delta ${detRound(climaxDeltaSec, 2)}s)`,
      isV2
        ? dropSpans.length > 0
          ? 'momentary peak inside drop section'
          : '60..85% of runtime'
        : '60..85% of runtime and <= 0.5 s from climaxSample',
    ),
    mk('L', 'L2', 'No rival momentary peaks', l2Ok, rivalPeakCount, '0 blocks within 1.0 LU of climax > 4.0 s away'),
    mk(
      'L',
      'L3',
      'Foreground streams <= 3',
      l3Ok,
      `plan=${planForegroundCount}, activeMax=${maxActiveForegroundStems}`,
      isV2 ? '<= 3 fused foreground streams (drums+foley, bass, music, vo; verb excluded)' : '<= 3 foreground streams',
    ),
    mk(
      'L',
      'L4',
      isV2 ? `Pre-hit vacuum ${l4MinGapMs}..200 ms` : 'Pre-hit vacuum 60..200 ms',
      l4Ok,
      impacts.length > 0 ? `${matchedImpactsCount}/${impacts.length}` : `${detectedVacuums.length} detected`,
      isV2
        ? `100% declared impacts matched (${l4MinGapMs}..200 ms, >= ${l4DipDb} dB dip)${isRave ? `, else >= ${l4MinVacuums} detected (rave-hyperpop)` : ''}`
        : '100% declared impacts matched (60..200 ms)',
    ),
    mk(
      l5Tier,
      'L5',
      'Hit crest 5 ms vs 50 ms',
      l5Ok,
      detRound(minHitCrestDb, 2),
      isV2 ? (l5Tier === 'L' ? '>= 6.0 dB' : `>= 6.0 dB (advisory for ${comfortTargets.profile})`) : '>= 7.5 dB',
    ),
    mk(
      'L',
      'L6',
      'Bloom air side/mid width',
      l6Ok,
      isV2 && allBloomAirAbsent ? 'air_absent (< -45 dBFS)' : detRound(bloomAirSideMidDb, 2),
      isV2 ? '[-4.0, +3.0] dB (or air < -45 dBFS)' : '[-4.0, +3.0] dB',
    ),
    mk(
      'L',
      'L7',
      'Dynamic range (spread400 / LRA)',
      l7Ok,
      `spread400=${detRound(spread400Db, 1)} dB, LRA=${detRound(lraLu, 1)} LU`,
      isV2
        ? shortClip
          ? `spread400 in [${spLo}, ${spHi}] dB`
          : `spread400 in [${spLo}, ${spHi}] dB and LRA >= ${lraMin} LU`
        : shortClip
          ? 'spread400 >= 12 dB'
          : `spread400 >= 12 dB and LRA >= ${lraMin} LU`,
    ),
    mk(
      'L',
      'L8',
      isV2 ? 'Section contrast (drop minus theme)' : 'Section contrast vs pre-climax median',
      l8Ok,
      detRound(sectionContrastLu, 2),
      isV2
        ? `[+${comfortTargets.l8ContrastRangeLu[0]}, +${comfortTargets.l8ContrastRangeLu[1]}] LU`
        : '>= 6.0 LU',
    ),
    mk(l9Tier, 'L9', 'No static tone > 400 ms per stem', l9Ok, maxStaticToneRunMs, l9Tier === 'L' ? '<= 400 ms' : `<= 400 ms (advisory for ${comfortTargets.profile})`),
    mk(
      'L',
      'L10',
      'Low-end side/mid mono discipline',
      l10Ok,
      `20-90=${subSideMidDb} dB, 90-150=${lowBassSideMidDb} dB`,
      `20-90 Hz <= ${comfortTargets.subSideMidMaxDb} dB and 90-150 Hz <= ${comfortTargets.lowBassSideMidMaxDb} dB`,
    ),
    mk(
      'L',
      'L11',
      'Spectral balance (<250 Hz, snap, air)',
      l11Ok,
      `sub250=${sub250Pct}%, snap=${snapDb} dB, air=${airDb} dB`,
      isV2
        ? `<250 Hz < ${sub250Max}%, snap 2.5-8k <= ${snapHi} dB, air 8-20k <= ${airHi} dB`
        : `<250 Hz < ${sub250Max}%, snap 2.5-8k in ${snapLo}..${snapHi} dB, air 8-20k in ${airLo}..${airHi} dB`,
    ),
    mk('L', 'L12', '80/20 asset vault pull sheet', l12Ok, `vaultPct=${vaultPct}%, ok=${String(pullSheetOk)}`, 'vaultPct >= 80 and ok === true'),
    mk('L', 'L13', 'Non-percussion non-ostinato onsets/s', l13Ok, maxNonPercOnsetsPerSec, `<= ${l13Max} onsets/s`),
    ...(comfortRes ? comfortRes.checks : []),
    mk('A', 'A.profile.spread400', 'Profile spread400 window', spread400Db >= winSpec.spread400MinDb, detRound(spread400Db, 1), `>= ${winSpec.spread400MinDb} dB (${winSpec.profile})`),
    mk('A', 'A.profile.plr', 'Profile PLR window', plrDb >= winSpec.plrMinDb, plrDb, `>= ${winSpec.plrMinDb} dB (${winSpec.profile})`),
    mk('A', 'A.profile.sub_low_pct', 'Profile sub+low share', sub250Pct >= winSpec.subLowPctRange[0] && sub250Pct <= winSpec.subLowPctRange[1], sub250Pct, `${winSpec.subLowPctRange[0]}..${winSpec.subLowPctRange[1]}%`),
    mk('A', 'A.profile.body_pct', 'Profile body share', bodyPct >= winSpec.bodyPctRange[0] && bodyPct <= winSpec.bodyPctRange[1], bodyPct, `${winSpec.bodyPctRange[0]}..${winSpec.bodyPctRange[1]}%`),
    mk('A', 'A.profile.snap_db', 'Profile snap band', snapDb >= winSpec.snapDbRange[0] && snapDb <= winSpec.snapDbRange[1], snapDb, `${winSpec.snapDbRange[0]}..${winSpec.snapDbRange[1]} dB`),
    mk('A', 'A.profile.air_db', 'Profile air band', airDb >= winSpec.airDbRange[0] && airDb <= winSpec.airDbRange[1], airDb, `${winSpec.airDbRange[0]}..${winSpec.airDbRange[1]} dB`),
    ...(isV2
      ? [
          mk('A', 'A.l11_snap_floor', 'Snap lower bound advisory', snapDb >= snapLo, snapDb, `>= ${snapLo} dB (advisory)`),
          mk('A', 'A.l11_air_floor', 'Air lower bound advisory', airDb >= airLo, airDb, `>= ${airLo} dB (advisory)`),
        ]
      : [
          mk('A', 'A.limiter_gr', 'Limiter gain reduction', !gr.hasGr || (gr.maxDb <= 6 && gr.p95Db <= 3), gr.hasGr ? `max=${detRound(gr.maxDb, 2)} dB, p95=${detRound(gr.p95Db, 2)} dB` : 'not_provided', 'max <= 6 dB and p95 <= 3 dB', !gr.hasGr),
        ]),
    mk(
      'A',
      'A.sonic_negative_space',
      'Sonic negative space (>= 8 LU below P95)',
      negSpaceOk,
      sonicNegativeSpacePct,
      isV2 ? `${nsLo}..${nsHi}% (blocks > -45 LUFS)` : '>= 22%',
    ),
    mk('A', 'A.centroid_hz', 'Spectral centroid window', centroidHz >= cenLo && centroidHz <= cenHi, centroidHz, `${cenLo}..${cenHi} Hz`),
  ];

  // Standalone scores have no drop or hero impact, so the checks that measure one do not apply.
  const noDrop = input.score?.composerVersion === STANDALONE_COMPOSER_VERSION && impacts.length === 0;
  const checks = noDrop
    ? lawChecks.map((c) =>
        ['L2', 'L4', 'L5', 'L8', 'L17'].includes(c.id)
          ? { ...c, ok: true, skipped: true, value: 'n/a (standalone: no drop or impact)' }
          : c,
      )
    : lawChecks;

  const failures = checks
    .filter((c) => c.tier === 'L' && !c.ok)
    .map((c) => `${c.id} (${c.name}): got ${String(c.value)}, want ${c.want}`);
  const advisories = checks
    .filter((c) => c.tier === 'A' && !c.ok)
    .map((c) => `${c.id} (${c.name}): got ${String(c.value)}, want ${c.want}`);

  const momentaryCurve: LoudnessPoint[] = momentaryBlocks.map((b) => ({
    timeSec: detRound(b.timeSec, 3),
    lufs: detRound(b.lufs, 2),
  }));

  return {
    pass: failures.length === 0,
    tierLPass: failures.length === 0,
    checks,
    failures,
    advisories,
    metrics: {
      profile: winSpec.profile,
      durationSec: detRound(durationSec, 3),
      momentaryMaxLufs: detRound(peakBlock.lufs, 2),
      momentaryMaxPosPct: detRound(momentaryMaxPosPct, 1),
      momentaryMaxTimeSec: detRound(peakBlock.timeSec, 3),
      climaxDeltaSec: detRound(climaxDeltaSec, 3),
      rivalPeakCount,
      planForegroundCount,
      maxActiveForegroundStems,
      stemActivityPer100ms,
      detectedVacuums,
      matchedImpactsCount,
      declaredImpactsCount: impacts.length,
      minHitCrestDb: detRound(minHitCrestDb, 2),
      maxCrestDb: detRound(maxCrestDb, 2),
      bloomAirSideMidDb: detRound(bloomAirSideMidDb, 2),
      spread400Db: detRound(spread400Db, 2),
      lraLu: detRound(lraLu, 2),
      preClimaxMedianLufs: detRound(preClimaxMedianLufs, 2),
      climaxSectionLufs: detRound(climaxSectionLufs, 2),
      sectionContrastLu: detRound(sectionContrastLu, 2),
      maxStaticToneRunMs,
      subSideMidDb,
      lowBassSideMidDb,
      sub250Pct,
      bodyPct,
      snapDb,
      airDb,
      centroidHz,
      plrDb,
      sonicNegativeSpacePct,
      vaultPct,
      pullSheetOk,
      maxNonPercOnsetsPerSec,
      momentaryCurve,
      shortTermCurve,
      spectralProfile: {
        subPct,
        lowPct,
        subLowPct: sub250Pct,
        bodyPct,
        snapDb,
        airDb,
      },
      ...(comfortRes ? { comfort: comfortRes.metrics } : {}),
    },
  };
}

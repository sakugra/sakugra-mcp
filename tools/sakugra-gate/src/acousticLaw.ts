/**
 * Gate 9 Music Tier L (Sound Law `L1..L13`, hard fail) and Tier A (Advisory + per-profile windows).
 *
 * Pure TypeScript over PCM using `detMath` from `@sakugra/contracts` (zero engine
 * transcendentals, zero exponentiation operator, zero nondeterministic globals).
 */
import {
  PI,
  clamp,
  cos,
  sin,
  tickToSampleFromMap,
  type MixPlan,
  type Score,
  type SonicMixProfileWindows,
} from '@sakugra/contracts';
import {
  buildKPowerPrefix,
  detDb10,
  detFft,
  detHann,
  detPow10,
  detRound,
  nearestRankPercentile,
  type AcousticIntegrityMetrics,
  type AudioBufferLike,
  type MusicGateCheck,
} from './acousticIntegrity.ts';

export type SonicMixProfileId =
  | 'gloss-pulse'
  | 'engraved-chamber'
  | 'break-telemetry'
  | 'widescreen-noir'
  | 'liminal-hush'
  | 'poster-optical';

const DEFAULT_PROFILE_WINDOWS: SonicMixProfileWindows = {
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
};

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
  readonly limiterGrDb?:
    | AudioBufferLike
    | { readonly maxDb: number; readonly p95Db: number; readonly traceDb?: AudioBufferLike };
}

export interface DetectedMusicVacuum {
  readonly startSec: number;
  readonly endSec: number;
  readonly hitSec: number;
  readonly durationMs: number;
  readonly crestDb: number;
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
}

export interface AcousticLawResult {
  readonly pass: boolean;
  readonly tierLPass: boolean;
  readonly checks: readonly MusicGateCheck[];
  readonly failures: readonly string[];
  readonly advisories: readonly string[];
  readonly metrics: AcousticLawMetrics;
}

// ------------------------------------------------------------------ Helpers

function gatedLoudnessRange(
  kPre: Float64Array,
  sr: number,
  winSec: number,
): { range: number; p10: number; p95: number } {
  const n = kPre.length - 1;
  const w = Math.round(winSec * sr);
  const hop = Math.round(0.1 * sr);
  if (n < w || w <= 0) return { range: 0, p10: -Infinity, p95: -Infinity };
  const pw: number[] = [];
  for (let a = 0; a + w <= n; a += hop) {
    const p = (kPre[a + w] - kPre[a]) / w;
    if (-0.691 + detDb10(p) > -70) pw.push(p);
  }
  if (pw.length === 0) return { range: 0, p10: -Infinity, p95: -Infinity };
  let sum = 0;
  for (let i = 0; i < pw.length; i++) sum += pw[i];
  const relGate = -0.691 + detDb10(sum / pw.length) - 20;
  const gated: number[] = [];
  for (let i = 0; i < pw.length; i++) {
    const l = -0.691 + detDb10(pw[i]);
    if (l > relGate) gated.push(l);
  }
  if (gated.length === 0) return { range: 0, p10: -Infinity, p95: -Infinity };
  gated.sort((a, b) => a - b);
  const p10 = nearestRankPercentile(gated, 0.1);
  const p95 = nearestRankPercentile(gated, 0.95);
  return { range: p95 - p10, p10, p95 };
}

function welchMidSide(
  mid: Float64Array,
  side: Float64Array,
  sr: number,
  startIdx: number,
  endIdx: number,
): { pm: Float64Array; ps: Float64Array; df: number; nFft: number } {
  const nFft = 8192;
  const df = sr / nFft;
  const pm = new Float64Array(nFft / 2 + 1);
  const ps = new Float64Array(nFft / 2 + 1);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const segLen = Math.max(0, Math.min(mid.length, endIdx) - Math.max(0, startIdx));
  if (segLen === 0) return { pm, ps, df, nFft };

  if (segLen < nFft) {
    const win = detHann(segLen);
    for (let k = 0; k < segLen; k++) {
      re[k] = mid[startIdx + k] * win[k];
      im[k] = side[startIdx + k] * win[k];
    }
    detFft(re, im);
    for (let k = 0; k <= nFft / 2; k++) {
      const q = (nFft - k) % nFft;
      const rm = re[k] + re[q];
      const imd = im[k] - im[q];
      const rs = re[k] - re[q];
      const isd = im[k] + im[q];
      pm[k] += (rm * rm + imd * imd) / 4;
      ps[k] += (rs * rs + isd * isd) / 4;
    }
    return { pm, ps, df, nFft };
  }

  const win = detHann(nFft);
  for (let a = startIdx; a < endIdx; a += nFft / 2) {
    for (let k = 0; k < nFft; k++) {
      const idx = a + k;
      re[k] = idx < endIdx ? mid[idx] * win[k] : 0;
      im[k] = idx < endIdx ? side[idx] * win[k] : 0;
    }
    detFft(re, im);
    for (let k = 0; k <= nFft / 2; k++) {
      const q = (nFft - k) % nFft;
      const rm = re[k] + re[q];
      const imd = im[k] - im[q];
      const rs = re[k] - re[q];
      const isd = im[k] + im[q];
      pm[k] += (rm * rm + imd * imd) / 4;
      ps[k] += (rs * rs + isd * isd) / 4;
    }
    if (a + nFft >= endIdx) break;
  }
  return { pm, ps, df, nFft };
}

function bandEnergy(arr: Float64Array, df: number, nFft: number, f0: number, f1: number): number {
  let s = 0;
  for (let k = Math.ceil(f0 / df); k * df < f1 && k <= nFft / 2; k++) s += arr[k];
  return s;
}

function maxStaticToneRunForBuffer(x: ArrayLike<number>, sr: number): number {
  const n = x.length;
  const hop = Math.round(0.05 * sr); // 50 ms frame
  if (n < hop) return 0;
  const winLen = hop;
  const nFft = 4096;
  const win = detHann(winLen);
  const df = sr / nFft;
  const kLo = Math.ceil(20 / df);
  const kHi = Math.min(nFft / 2, Math.floor(20000 / df));
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);

  const levels: number[] = [];
  const centroids: number[] = [];

  for (let a = 0; a + winLen <= n; a += hop) {
    let powSum = 0;
    re.fill(0);
    im.fill(0);
    for (let k = 0; k < winLen; k++) {
      const s = Number.isFinite(x[a + k]) ? x[a + k] : 0;
      powSum += s * s;
      re[k] = s * win[k];
    }
    const levelDb = detDb10(powSum / winLen + 1e-30);
    if (levelDb < -55) {
      levels.push(NaN);
      centroids.push(NaN);
      continue;
    }
    detFft(re, im);
    let eAll = 0;
    let fWeighted = 0;
    for (let k = kLo; k <= kHi; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      eAll += p;
      fWeighted += k * df * p;
    }
    const c = eAll > 1e-30 ? fWeighted / eAll : 0;
    levels.push(levelDb);
    centroids.push(c);
  }

  let maxRunFrames = 0;
  let start = 0;
  for (let end = 0; end < levels.length; end++) {
    if (!Number.isFinite(levels[end]) || !(centroids[end] > 0)) {
      start = end + 1;
      continue;
    }
    while (start <= end) {
      let minDb = Infinity;
      let maxDb = -Infinity;
      let minC = Infinity;
      let maxC = -Infinity;
      let valid = true;
      for (let j = start; j <= end; j++) {
        if (!Number.isFinite(levels[j]) || !(centroids[j] > 0)) {
          valid = false;
          break;
        }
        if (levels[j] < minDb) minDb = levels[j];
        if (levels[j] > maxDb) maxDb = levels[j];
        if (centroids[j] < minC) minC = centroids[j];
        if (centroids[j] > maxC) maxC = centroids[j];
      }
      if (valid && maxDb - minDb <= 0.5 && (maxC - minC) / Math.max(1, minC) <= 0.01) {
        break;
      }
      start++;
    }
    const runFrames = end - start + 1;
    if (runFrames > maxRunFrames) maxRunFrames = runFrames;
  }
  return maxRunFrames * 50;
}

function bandpassMidForOnsets(mid: Float64Array, sr: number): Float64Array {
  // 150 Hz HPF -> 2500 Hz LPF biquad cascade using detMath
  const hpW = (2 * PI * 150) / sr;
  const hpAl = sin(hpW) / 1.4142135623730951;
  const hpC = cos(hpW);
  const hpB0 = (1 + hpC) / 2;
  const hpB1 = -(1 + hpC);
  const hpA0 = 1 + hpAl;

  const lpW = (2 * PI * 2500) / sr;
  const lpAl = sin(lpW) / 1.4142135623730951;
  const lpC = cos(lpW);
  const lpB0 = (1 - lpC) / 2;
  const lpB1 = 1 - lpC;
  const lpA0 = 1 + lpAl;

  const out = new Float64Array(mid.length);
  let hx1 = 0, hx2 = 0, hy1 = 0, hy2 = 0;
  let lx1 = 0, lx2 = 0, ly1 = 0, ly2 = 0;
  for (let i = 0; i < mid.length; i++) {
    const x = mid[i];
    const hp = (hpB0 * x + hpB1 * hx1 + hpB0 * hx2 + 2 * hpC * hy1 - (1 - hpAl) * hy2) / hpA0;
    hx2 = hx1; hx1 = x; hy2 = hy1; hy1 = hp;
    const lp = (lpB0 * hp + lpB1 * lx1 + lpB0 * lx2 + 2 * lpC * ly1 - (1 - lpAl) * ly2) / lpA0;
    lx2 = lx1; lx1 = hp; ly2 = ly1; ly1 = lp;
    out[i] = lp;
  }
  return out;
}

function detectAudioOnsetsSec(signal: ArrayLike<number>, sr: number): number[] {
  const n = signal.length;
  const ms = sr / 1000;
  const cells = Math.floor(n / ms);
  if (cells < 40) return [];
  const envDb = new Float64Array(cells);
  const pre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(signal[i]) ? signal[i] : 0;
    pre[i + 1] = pre[i] + v * v;
  }
  for (let i = 0; i < cells; i++) {
    const a = Math.max(0, Math.round((i - 2.5) * ms));
    const b = Math.min(n, Math.round((i + 2.5) * ms));
    const p = b > a ? (pre[b] - pre[a]) / (b - a) : 0;
    envDb[i] = detDb10(p + 1e-30);
  }
  const onsets: number[] = [];
  let lastOnsetCell = -1000;
  for (let i = 30; i < cells; i++) {
    if (i - lastOnsetCell < 60) continue;
    if (envDb[i] < -40) continue;
    let prevSum = 0;
    for (let j = i - 30; j < i - 5; j++) prevSum += envDb[j];
    const prevMean = prevSum / 25;
    if (envDb[i] - prevMean >= 6 && envDb[i] >= envDb[i - 1]) {
      onsets.push(i / 1000);
      lastOnsetCell = i;
    }
  }
  return onsets;
}

function extractScoreNonPercOnsetsSec(score: Score): number[] {
  const sr = score.clock.sampleRate;
  const trackMap = new Map(score.song.tracks.map((t) => [t.id, t]));
  const patternMap = new Map(score.song.patterns.map((p) => [p.id, p]));
  const barTicks = (score.meter[0]?.num ?? 4) * score.clock.ppq;
  const out: number[] = [];

  for (const sec of score.song.sections) {
    for (const ord of sec.order) {
      const tr = trackMap.get(ord.trackId);
      if (!tr || tr.role === 'perc' || tr.ostinato) continue;
      const pat = patternMap.get(ord.patternId);
      if (!pat || !pat.notes) continue;
      for (let rep = 0; rep < ord.repeat; rep++) {
        const baseTick = (sec.startBar + ord.atBar) * barTicks + rep * pat.lengthTicks;
        for (const note of pat.notes) {
          const sample = tickToSampleFromMap(score.tempo, baseTick + note.t);
          out.push(sample / sr);
        }
      }
    }
  }
  out.sort((a, b) => a - b);
  return out;
}

function maxEventsIn1SecWindow(timesSec: readonly number[]): number {
  if (timesSec.length === 0) return 0;
  const sorted = [...timesSec].sort((a, b) => a - b);
  let maxCount = 0;
  let left = 0;
  for (let right = 0; right < sorted.length; right++) {
    while (sorted[right] - sorted[left] >= 1.0 - 1e-9) {
      left++;
    }
    const c = right - left + 1;
    if (c > maxCount) maxCount = c;
  }
  return maxCount;
}

function isPercMixRole(role?: string, bus?: string): boolean {
  if (bus === 'drums') return true;
  return role === 'kick' || role === 'snare' || role === 'hats' || role === 'room' || role === 'perc';
}

// ------------------------------------------------------------------ Tier L + Tier A

export function checkAcousticLaw(
  input: AcousticLawInput,
  integrityMetrics?: AcousticIntegrityMetrics,
): AcousticLawResult {
  const sr = input.sampleRate ?? 48_000;
  const left = input.left;
  const right = input.right ?? input.left;
  const n = Math.min(left.length, right.length);
  const durationSec = n / sr;
  const profile = input.profile ?? input.mixPlan?.profile ?? 'engraved-chamber';
  const winSpec = input.profileWindows ?? { ...DEFAULT_PROFILE_WINDOWS, profile };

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
  for (let a = 0; a + w3 <= n; a += hop100) {
    const p = (kPre[a + w3] - kPre[a]) / w3;
    const lufs = p > 0 ? -0.691 + detDb10(p) : -120;
    shortTermCurve.push({ timeSec: (a + w3 / 2) / sr, lufs: detRound(lufs, 2) });
  }

  // L1: Momentary max position in 60..85% and within 0.5s of mixPlan.climaxSample
  let peakBlockIdx = 0;
  for (let i = 1; i < momentaryBlocks.length; i++) {
    if (momentaryBlocks[i].lufs > momentaryBlocks[peakBlockIdx].lufs) peakBlockIdx = i;
  }
  const peakBlock = momentaryBlocks[peakBlockIdx] ?? { centerSample: 0, timeSec: 0, lufs: -120 };
  const momentaryMaxPosPct = n > 0 ? (peakBlock.centerSample / n) * 100 : 0;
  const declaredClimaxSample = input.mixPlan?.climaxSample;
  const climaxDeltaSec =
    declaredClimaxSample !== undefined ? Math.abs(peakBlock.centerSample - declaredClimaxSample) / sr : 0;
  const l1Ok =
    momentaryBlocks.length > 0 &&
    momentaryMaxPosPct >= 60 &&
    momentaryMaxPosPct <= 85 &&
    (declaredClimaxSample === undefined || climaxDeltaSec <= 0.5);

  // L2: 0 rival momentary peaks within 1.0 LU of climax peak more than 4.0 s away
  const climaxCenterSec = declaredClimaxSample !== undefined ? declaredClimaxSample / sr : peakBlock.timeSec;
  let rivalPeakCount = 0;
  for (const b of momentaryBlocks) {
    if (Math.abs(b.timeSec - climaxCenterSec) > 4.0 && b.lufs >= peakBlock.lufs - 1.0) {
      rivalPeakCount++;
    }
  }
  const l2Ok = momentaryBlocks.length > 0 && rivalPeakCount === 0;

  // L3: Foreground streams <= 3 (plan roles + per-100ms active stems within 10 LU of loudest)
  const planForegroundCount = input.mixPlan ? input.mixPlan.stems.filter((s) => s.foreground).length : 0;
  const stemActivityPer100ms: number[] = [];
  let maxActiveForegroundStems = planForegroundCount;
  if (input.stems && input.stems.length > 0 && n >= hop100) {
    const stemKPres = input.stems.map((st) => buildKPowerPrefix(st.left, st.right ?? null, sr));
    maxActiveForegroundStems = 0;
    for (let a = 0; a + hop100 <= n; a += hop100) {
      const levels: number[] = [];
      let loudest = -Infinity;
      for (let s = 0; s < stemKPres.length; s++) {
        const kp = stemKPres[s];
        const bEnd = Math.min(a + hop100, kp.length - 1);
        const len = Math.max(1, bEnd - a);
        const p = Math.max(0, kp[bEnd] - kp[a]) / len;
        const db = p > 0 ? -0.691 + detDb10(p) : -120;
        levels.push(db);
        if (db > loudest) loudest = db;
      }
      let active = 0;
      if (loudest > -60) {
        for (let s = 0; s < levels.length; s++) {
          if (levels[s] >= loudest - 10 && levels[s] > -60) active++;
        }
      }
      stemActivityPer100ms.push(active);
      if (active > maxActiveForegroundStems) maxActiveForegroundStems = active;
    }
  } else {
    for (let a = 0; a + hop100 <= n; a += hop100) stemActivityPer100ms.push(planForegroundCount);
  }
  const l3Ok = planForegroundCount <= 3 && maxActiveForegroundStems <= 3;

  // L4 & L5: 1 ms crest & pre-hit vacuum detector (60..200 ms)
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

  const detectedVacuums: DetectedMusicVacuum[] = [];
  for (let i = 0; i < cells; i++) {
    if (!(crest[i] >= 7.5)) continue;
    let p = i;
    for (let j = i; j < Math.min(cells, i + 50); j++) {
      if (crest[j] > crest[p]) p = j;
    }
    let peakDb = -Infinity;
    for (let j = Math.max(0, p - 5); j < Math.min(cells, p + 10); j++) {
      if (env5Db[j] > peakDb) peakDb = env5Db[j];
    }
    let o = p;
    while (o > 0 && p - o < 30 && env5Db[o - 1] > peakDb - 10) o--;
    let end = o;
    while (end > 0 && o - end < 20 && env5Db[end] > peakDb - 24) end--;
    const thr = Math.min(peakDb - 24, Math.max(env5Db[end] + 10, -80));
    let start = end;
    while (start > 0 && env5Db[start - 1] <= thr && end - start < 260) start--;
    const gapMs = end - start + 1 + 5;
    let preMaxLin = 0;
    for (let j = Math.max(0, start - 100); j < start; j++) {
      const lin = detPow10(env5Db[j] / 10);
      if (lin > preMaxLin) preMaxLin = lin;
    }
    let vacMaxDb = -Infinity;
    for (let j = start; j <= end; j++) {
      if (env5Db[j] > vacMaxDb) vacMaxDb = env5Db[j];
    }
    if (
      env5Db[end] <= peakDb - 24 &&
      gapMs >= 60 &&
      gapMs <= 200 &&
      start > 0 &&
      detDb10(preMaxLin + 1e-30) > -60 &&
      detDb10(preMaxLin + 1e-30) >= vacMaxDb + 12
    ) {
      detectedVacuums.push({
        startSec: detRound(start / 1000, 3),
        endSec: detRound((end + 1) / 1000, 3),
        hitSec: detRound(o / 1000, 3),
        durationMs: gapMs,
        crestDb: detRound(crest[p], 1),
      });
    }
    i = p + 50;
  }

  const impacts = input.mixPlan?.impacts ?? [];
  let matchedImpactsCount = 0;
  let minHitCrestDb = impacts.length > 0 ? Infinity : maxCrestDb;
  for (const imp of impacts) {
    const hitSec = imp.hit / sr;
    const hitCell = Math.round(hitSec * 1000);
    let localMaxCrest = 0;
    for (let j = Math.max(0, hitCell - 50); j < Math.min(cells, hitCell + 50); j++) {
      if (Number.isFinite(crest[j]) && crest[j] > localMaxCrest) localMaxCrest = crest[j];
    }
    if (localMaxCrest < minHitCrestDb) minHitCrestDb = localMaxCrest;
    const matched = detectedVacuums.some((v) => Math.abs(v.hitSec - hitSec) <= 0.08);
    if (matched) matchedImpactsCount++;
  }
  const l4Ok = impacts.length > 0 ? matchedImpactsCount === impacts.length : detectedVacuums.length >= 1;
  const l5Ok = minHitCrestDb >= 7.5;

  // Global Welch spectrum (8192-pt Hann) for L10, L11, Tier A centroid
  const { pm, ps, df, nFft } = welchMidSide(mid, side, sr, 0, n);
  const totBand = (f0: number, f1: number): number =>
    bandEnergy(pm, df, nFft, f0, f1) + bandEnergy(ps, df, nFft, f0, f1);
  const allEnergy = totBand(20, 20000) || 1e-30;
  const smBand = (f0: number, f1: number): number => {
    const m = bandEnergy(pm, df, nFft, f0, f1);
    const s = bandEnergy(ps, df, nFft, f0, f1);
    if (m + s < allEnergy * 1e-7) return -60;
    return detRound(clamp(detDb10((s + 1e-30) / (m + 1e-30)), -60, 20), 1);
  };

  // L6: Bloom air side/mid in [-4.0, +3.0] dB during post-hit bloom window
  const bloomAirSmValues: number[] = [];
  if (impacts.length > 0) {
    for (const imp of impacts) {
      const a = clamp(Math.round(imp.hit), 0, n);
      const b = clamp(Math.round(imp.bloomEnd), a, n);
      if (b - a > 64) {
        const bm = welchMidSide(mid, side, sr, a, b);
        const mAir = bandEnergy(bm.pm, bm.df, bm.nFft, 8000, 20000);
        const sAir = bandEnergy(bm.ps, bm.df, bm.nFft, 8000, 20000);
        const totalBloom =
          bandEnergy(bm.pm, bm.df, bm.nFft, 20, 20000) + bandEnergy(bm.ps, bm.df, bm.nFft, 20, 20000);
        const sm =
          mAir + sAir < Math.max(1e-18, totalBloom * 1e-7)
            ? -60
            : detRound(clamp(detDb10((sAir + 1e-30) / (mAir + 1e-30)), -60, 20), 2);
        bloomAirSmValues.push(sm);
      } else {
        bloomAirSmValues.push(-60);
      }
    }
  } else {
    bloomAirSmValues.push(smBand(8000, 20000));
  }
  const l6Ok = bloomAirSmValues.length > 0 && bloomAirSmValues.every((v) => v >= -4.0 && v <= 3.0);
  const bloomAirSideMidDb = bloomAirSmValues.reduce(
    (worst, v) => (v < -4 || v > 3 ? v : worst),
    bloomAirSmValues[0] ?? -60,
  );

  // L7: Dynamics (spread400 >= 12 dB; at >= 60 s also LRA >= 8 or 11 for widescreen-noir)
  const sp400 = gatedLoudnessRange(kPre, sr, 0.4);
  const lra = gatedLoudnessRange(kPre, sr, 3.0);
  const spread400Db = Number.isFinite(sp400.range) ? sp400.range : 0;
  const lraLu = Number.isFinite(lra.range) ? lra.range : 0;
  const lraMin = profile === 'widescreen-noir' || profile === 'D' ? 11 : 8;
  const l7Ok = durationSec < 60 ? spread400Db >= 12 : spread400Db >= 12 && lraLu >= lraMin;

  // L8: Section contrast (climax momentary/section vs median before climax >= 6.0 LU)
  const climaxSample = declaredClimaxSample ?? peakBlock.centerSample;
  const climaxWinLo = climaxSample - 0.5 * sr;
  const climaxWinHi = climaxSample + 2.0 * sr;
  let climaxSectionLufs = -120;
  const preClimaxBlocks: number[] = [];
  for (const b of momentaryBlocks) {
    if (b.centerSample >= climaxWinLo && b.centerSample <= climaxWinHi) {
      if (b.lufs > climaxSectionLufs) climaxSectionLufs = b.lufs;
    } else if (b.centerSample < climaxWinLo && b.lufs > -70) {
      preClimaxBlocks.push(b.lufs);
    }
  }
  preClimaxBlocks.sort((a, b) => a - b);
  const preClimaxMedianLufs =
    preClimaxBlocks.length > 0 ? nearestRankPercentile(preClimaxBlocks, 0.5) : -Infinity;
  const sectionContrastLu =
    Number.isFinite(preClimaxMedianLufs) && climaxSectionLufs > -70
      ? climaxSectionLufs - preClimaxMedianLufs
      : -Infinity;
  const l8Ok = Number.isFinite(sectionContrastLu) && sectionContrastLu >= 6.0;

  // L9: Static tone check per stem (no run > 400 ms within 0.5 dB AND 1% centroid, ignoring < -55 dBFS)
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
  const l9Ok = maxStaticToneRunMs <= 400;

  // L10: Low-end side/mid (20..90 Hz <= -24 dB, 90..150 Hz <= -15 dB)
  const subSideMidDb = smBand(20, 90);
  const lowBassSideMidDb = smBand(90, 150);
  const l10Ok = subSideMidDb <= -24 && lowBassSideMidDb <= -15;

  // L11: Spectral balance (<250 Hz < 65%, snap 2..6 kHz in -14..-8 dB, air 8..16 kHz in -20..-13 dB)
  const subPct = detRound((100 * totBand(20, 90)) / allEnergy, 1);
  const lowPct = detRound((100 * totBand(90, 250)) / allEnergy, 1);
  const sub250Pct = detRound((100 * totBand(20, 250)) / allEnergy, 1);
  const bodyPct = detRound((100 * totBand(250, 2000)) / allEnergy, 1);
  const snapDb = detRound(detDb10(Math.max(1e-30, totBand(2000, 6000) / allEnergy)), 1);
  const airDb = detRound(detDb10(Math.max(1e-30, totBand(8000, 16000) / allEnergy)), 1);
  const l11Ok = sub250Pct < 65 && snapDb >= -14 && snapDb <= -8 && airDb >= -20 && airDb <= -13;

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
  const l13Ok = maxNonPercOnsetsPerSec <= 4;

  // Tier A metrics: PLR, Sonic Negative Space %, Limiter GR, Centroid, Profile Windows
  const integratedLufs =
    integrityMetrics?.integratedLufs ??
    (momentaryBlocks.length > 0
      ? (() => {
          const absP: number[] = [];
          for (let a = 0; a + w4 <= n; a += hop100) {
            const p = (kPre[a + w4] - kPre[a]) / w4;
            if (-0.691 + detDb10(p) > -70) absP.push(p);
          }
          if (!absP.length) return -Infinity;
          const m = absP.reduce((s, x) => s + x, 0) / absP.length;
          const rg = -0.691 + detDb10(m) - 10;
          const rel = absP.filter((p) => -0.691 + detDb10(p) > rg);
          return rel.length ? -0.691 + detDb10(rel.reduce((s, x) => s + x, 0) / rel.length) : -Infinity;
        })()
      : -Infinity);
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
      if (b.lufs <= negThresh) negSpaceCount++;
    }
  }
  const sonicNegativeSpacePct =
    momentaryBlocks.length > 0 ? detRound((100 * negSpaceCount) / momentaryBlocks.length, 1) : 0;

  // Limiter GR advisory
  let grMaxDb = 0;
  let grP95Db = 0;
  let hasGr = false;
  if (input.limiterGrDb) {
    hasGr = true;
    if ('maxDb' in input.limiterGrDb) {
      grMaxDb = input.limiterGrDb.maxDb;
      grP95Db = input.limiterGrDb.p95Db;
    } else {
      const trace = input.limiterGrDb;
      const arr: number[] = [];
      for (let i = 0; i < trace.length; i++) {
        const v = Math.abs(trace[i]);
        arr.push(v);
        if (v > grMaxDb) grMaxDb = v;
      }
      arr.sort((a, b) => a - b);
      grP95Db = arr.length > 0 ? nearestRankPercentile(arr, 0.95) : 0;
    }
  }

  const mk = (
    tier: 'L' | 'A',
    id: string,
    name: string,
    ok: boolean,
    value: number | string | boolean,
    want: string,
    skipped?: boolean,
  ): MusicGateCheck => ({ tier, id, name, ok, value, want, ...(skipped ? { skipped: true } : {}) });

  const checks: MusicGateCheck[] = [
    mk('L', 'L1', 'Climax momentary peak position', l1Ok, `${detRound(momentaryMaxPosPct, 1)}% (delta ${detRound(climaxDeltaSec, 2)}s)`, '60..85% of runtime and <= 0.5 s from climaxSample'),
    mk('L', 'L2', 'No rival momentary peaks', l2Ok, rivalPeakCount, '0 blocks within 1.0 LU of climax > 4.0 s away'),
    mk('L', 'L3', 'Foreground streams <= 3', l3Ok, `plan=${planForegroundCount}, activeMax=${maxActiveForegroundStems}`, '<= 3 foreground streams'),
    mk('L', 'L4', 'Pre-hit vacuum 60..200 ms', l4Ok, impacts.length > 0 ? `${matchedImpactsCount}/${impacts.length}` : `${detectedVacuums.length} detected`, '100% declared impacts matched (60..200 ms)'),
    mk('L', 'L5', 'Hit crest 5 ms vs 50 ms', l5Ok, detRound(minHitCrestDb, 2), '>= 7.5 dB'),
    mk('L', 'L6', 'Bloom air side/mid width', l6Ok, detRound(bloomAirSideMidDb, 2), '[-4.0, +3.0] dB'),
    mk('L', 'L7', 'Dynamic range (spread400 / LRA)', l7Ok, `spread400=${detRound(spread400Db, 1)} dB, LRA=${detRound(lraLu, 1)} LU`, durationSec < 60 ? 'spread400 >= 12 dB' : `spread400 >= 12 dB and LRA >= ${lraMin} LU`),
    mk('L', 'L8', 'Section contrast vs pre-climax median', l8Ok, detRound(sectionContrastLu, 2), '>= 6.0 LU'),
    mk('L', 'L9', 'No static tone > 400 ms per stem', l9Ok, maxStaticToneRunMs, '<= 400 ms'),
    mk('L', 'L10', 'Low-end side/mid mono discipline', l10Ok, `20-90=${subSideMidDb} dB, 90-150=${lowBassSideMidDb} dB`, '20-90 Hz <= -24 dB and 90-150 Hz <= -15 dB'),
    mk('L', 'L11', 'Spectral balance (<250 Hz, snap, air)', l11Ok, `sub250=${sub250Pct}%, snap=${snapDb} dB, air=${airDb} dB`, '<250 Hz < 65%, snap 2-6k in -14..-8 dB, air 8-16k in -20..-13 dB'),
    mk('L', 'L12', '80/20 asset vault pull sheet', l12Ok, `vaultPct=${vaultPct}%, ok=${String(pullSheetOk)}`, 'vaultPct >= 80 and ok === true'),
    mk('L', 'L13', 'Non-percussion non-ostinato onsets/s', l13Ok, maxNonPercOnsetsPerSec, '<= 4 onsets/s'),
    mk('A', 'A.profile.spread400', 'Profile spread400 window', spread400Db >= winSpec.spread400MinDb, detRound(spread400Db, 1), `>= ${winSpec.spread400MinDb} dB (${winSpec.profile})`),
    mk('A', 'A.profile.plr', 'Profile PLR window', plrDb >= winSpec.plrMinDb, plrDb, `>= ${winSpec.plrMinDb} dB (${winSpec.profile})`),
    mk('A', 'A.profile.sub_low_pct', 'Profile sub+low share', sub250Pct >= winSpec.subLowPctRange[0] && sub250Pct <= winSpec.subLowPctRange[1], sub250Pct, `${winSpec.subLowPctRange[0]}..${winSpec.subLowPctRange[1]}%`),
    mk('A', 'A.profile.body_pct', 'Profile body share', bodyPct >= winSpec.bodyPctRange[0] && bodyPct <= winSpec.bodyPctRange[1], bodyPct, `${winSpec.bodyPctRange[0]}..${winSpec.bodyPctRange[1]}%`),
    mk('A', 'A.profile.snap_db', 'Profile snap band', snapDb >= winSpec.snapDbRange[0] && snapDb <= winSpec.snapDbRange[1], snapDb, `${winSpec.snapDbRange[0]}..${winSpec.snapDbRange[1]} dB`),
    mk('A', 'A.profile.air_db', 'Profile air band', airDb >= winSpec.airDbRange[0] && airDb <= winSpec.airDbRange[1], airDb, `${winSpec.airDbRange[0]}..${winSpec.airDbRange[1]} dB`),
    mk('A', 'A.limiter_gr', 'Limiter gain reduction', !hasGr || (grMaxDb <= 6 && grP95Db <= 3), hasGr ? `max=${detRound(grMaxDb, 2)} dB, p95=${detRound(grP95Db, 2)} dB` : 'not_provided', 'max <= 6 dB and p95 <= 3 dB', !hasGr),
    mk('A', 'A.sonic_negative_space', 'Sonic negative space (>= 8 LU below P95)', sonicNegativeSpacePct >= 22, sonicNegativeSpacePct, '>= 22%'),
    mk('A', 'A.centroid_hz', 'Spectral centroid window', centroidHz >= 1200 && centroidHz <= 2800, centroidHz, '1200..2800 Hz'),
  ];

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
    },
  };
}

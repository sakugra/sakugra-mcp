/**
 * Gate 9 Music v2 Comfort Law (`L14..L19`) and shared pure `detMath` DSP helpers.
 *
 * Extracted alongside `acousticLaw.ts` to enforce Musicality Overhaul Plan §2.9 while keeping
 * every gate module strictly under 35 KB, LF-only, and 100% deterministic.
 */
import {
  PI,
  clamp,
  cos,
  resolveComfortTargets,
  SONIC_COMFORT_TARGETS,
  sin,
  tickToSampleFromMap,
  type MixPlan,
  type Score,
  type SonicComfortTargets,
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
  type AudioBufferLike,
  type MusicGateCheck,
} from './acousticIntegrity.ts';

export const DEFAULT_PROFILE_WINDOWS: SonicMixProfileWindows = {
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

const raveTargets = SONIC_COMFORT_TARGETS['rave-hyperpop'];
export const RAVE_PROFILE_WINDOWS: SonicMixProfileWindows = {
  profile: raveTargets.profile,
  group: 'A',
  spread400MinDb: raveTargets.spread400RangeDb[0],
  plrMinDb: raveTargets.plrWindowDb[0],
  subLowPctRange: [0, raveTargets.sub250MaxPct],
  bodyPctRange: raveTargets.bodyPctRange,
  snapDbRange: raveTargets.snapDbRange,
  airDbRange: raveTargets.airDbRange,
  duckDepthDbRange: [3, 9],
  duckReleaseMsRange: [100, 235],
  onsetsPerSecRange: [0, raveTargets.maxNonPercOnsetsPerSec],
  reverbVsDryLuRange: [-20, -12],
};

export interface SectionSpan {
  readonly id: string;
  readonly role: string;
  readonly startSample: number;
  readonly endSample: number;
}

export interface DetectedMusicVacuum {
  readonly startSec: number;
  readonly endSec: number;
  readonly hitSec: number;
  readonly durationMs: number;
  readonly crestDb: number;
}

export interface AcousticComfortStemLike {
  readonly id: string;
  readonly bus?: string;
  readonly role?: string;
  readonly foreground?: boolean;
  readonly ostinato?: boolean;
  readonly left: AudioBufferLike;
  readonly right?: AudioBufferLike;
}

export type LimiterGrInput =
  | AudioBufferLike
  | { readonly maxDb: number; readonly p95Db: number; readonly traceDb?: AudioBufferLike };

export interface AcousticComfortMetrics {
  readonly targetProfile: string;
  readonly targetNominalLufs: number;
  readonly maxShortTermLufs: number;
  readonly maxMomentaryLufs: number;
  readonly shortTermOverIntegratedLu: number;
  readonly limiterMaxGrDb: number | null;
  readonly limiterP95GrDb: number | null;
  readonly maxDeadAirMs: number;
  readonly maxPreDrop1sLufs: number;
  readonly maxDrop1sLufs: number;
  readonly dropOverPreDropLu: number;
  readonly maxAbsEqMoveDb: number | null;
  readonly final250msRmsDbfs: number;
}

export interface AcousticComfortEvalInput {
  readonly targets: SonicComfortTargets;
  readonly kPre: Float64Array;
  readonly pPre: Float64Array;
  readonly env5Db: Float64Array;
  readonly n: number;
  readonly sr: number;
  readonly integratedLufs: number;
  readonly maxMomentaryLufs: number;
  readonly maxShortTermLufs: number;
  readonly sectionSpans: readonly SectionSpan[];
  readonly mixPlan?: MixPlan;
  readonly score?: Score;
  readonly limiterGrDb?: LimiterGrInput;
  readonly eqMovesDb?: readonly number[];
}

export interface AcousticComfortEvalResult {
  readonly checks: readonly MusicGateCheck[];
  readonly metrics: AcousticComfortMetrics;
}

// ------------------------------------------------------------------ Target & Section Resolvers

/** Single source of truth: the `@sakugra/contracts` resolver (re-exported for `musicGate.ts` callers). */
export { resolveComfortTargets };

export function resolveScoreSectionSpans(score: Score | undefined, n: number): SectionSpan[] {
  if (!score || !score.song?.sections || score.song.sections.length === 0 || !score.tempo || score.tempo.length === 0) {
    return [];
  }
  const num = score.meter[0]?.num ?? 4;
  const den = score.meter[0]?.den ?? 4;
  const barTicks = Math.round((num * 4 * score.clock.ppq) / den);
  const out: SectionSpan[] = [];
  for (const sec of score.song.sections) {
    const startSample = clamp(tickToSampleFromMap(score.tempo, sec.startBar * barTicks), 0, n);
    const endSample = clamp(tickToSampleFromMap(score.tempo, (sec.startBar + sec.bars) * barTicks), startSample, n);
    out.push({ id: sec.id, role: sec.role, startSample, endSample });
  }
  return out;
}

/** BS.1770 integrated loudness across one or more sample spans, falling back to mean K-power if short. */
export function sectionIntegratedLufs(
  kPre: Float64Array,
  spans: readonly SectionSpan[],
  sr: number,
): number {
  const n = kPre.length - 1;
  const w4 = Math.round(0.4 * sr);
  const hop = Math.round(0.1 * sr);
  if (spans.length === 0 || n <= 0) return -Infinity;

  const absPowers: number[] = [];
  let totalK = 0;
  let totalLen = 0;
  for (const sp of spans) {
    const s0 = clamp(Math.round(sp.startSample), 0, n);
    const s1 = clamp(Math.round(sp.endSample), s0, n);
    if (s1 <= s0) continue;
    totalK += Math.max(0, kPre[s1] - kPre[s0]);
    totalLen += s1 - s0;
    for (let a = s0; a + w4 <= s1; a += hop) {
      const p = Math.max(0, kPre[a + w4] - kPre[a]) / w4;
      if (p > 0 && -0.691 + detDb10(p) > -70) absPowers.push(p);
    }
  }
  if (absPowers.length > 0) {
    let sum = 0;
    for (let i = 0; i < absPowers.length; i++) sum += absPowers[i];
    const relGate = -0.691 + detDb10(sum / absPowers.length) - 10;
    let relSum = 0;
    let relCount = 0;
    for (let i = 0; i < absPowers.length; i++) {
      if (-0.691 + detDb10(absPowers[i]) > relGate) {
        relSum += absPowers[i];
        relCount++;
      }
    }
    if (relCount > 0) return -0.691 + detDb10(relSum / relCount);
  }
  if (totalLen > 0 && totalK > 0) {
    return -0.691 + detDb10(totalK / totalLen);
  }
  return -Infinity;
}

// ------------------------------------------------------------------ Shared detMath Analysis Helpers

export function gatedLoudnessRange(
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

export function welchMidSide(
  mid: Float64Array,
  side: Float64Array,
  sr: number,
  startIdx: number,
  endIdx: number,
): { pm: Float64Array; ps: Float64Array; df: number; nFft: number; totalWinPow: number } {
  const nFft = 8192;
  const df = sr / nFft;
  const pm = new Float64Array(nFft / 2 + 1);
  const ps = new Float64Array(nFft / 2 + 1);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const segLen = Math.max(0, Math.min(mid.length, endIdx) - Math.max(0, startIdx));
  if (segLen === 0) return { pm, ps, df, nFft, totalWinPow: 0 };

  let totalWinPow = 0;
  if (segLen < nFft) {
    const win = detHann(segLen);
    for (let k = 0; k < segLen; k++) {
      re[k] = mid[startIdx + k] * win[k];
      im[k] = side[startIdx + k] * win[k];
      totalWinPow += win[k] * win[k];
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
    return { pm, ps, df, nFft, totalWinPow };
  }

  const win = detHann(nFft);
  for (let a = startIdx; a < endIdx; a += nFft / 2) {
    for (let k = 0; k < nFft; k++) {
      const idx = a + k;
      if (idx < endIdx) {
        re[k] = mid[idx] * win[k];
        im[k] = side[idx] * win[k];
        totalWinPow += win[k] * win[k];
      } else {
        re[k] = 0;
        im[k] = 0;
      }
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
  return { pm, ps, df, nFft, totalWinPow };
}

export function bandEnergy(arr: Float64Array, df: number, nFft: number, f0: number, f1: number): number {
  let s = 0;
  for (let k = Math.ceil(f0 / df); k * df < f1 && k <= nFft / 2; k++) s += arr[k];
  return s;
}

export function maxStaticToneRunForBuffer(x: ArrayLike<number>, sr: number): number {
  const n = x.length;
  const hop = Math.round(0.05 * sr);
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

export function bandpassMidForOnsets(mid: Float64Array, sr: number): Float64Array {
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

export function detectAudioOnsetsSec(signal: ArrayLike<number>, sr: number): number[] {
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

export function extractScoreNonPercOnsetsSec(score: Score): number[] {
  const sr = score.clock.sampleRate;
  const trackMap = new Map(score.song.tracks.map((t) => [t.id, t]));
  const patternMap = new Map(score.song.patterns.map((p) => [p.id, p]));
  const num = score.meter[0]?.num ?? 4;
  const den = score.meter[0]?.den ?? 4;
  const barTicks = Math.round((num * 4 * score.clock.ppq) / den);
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

export function maxEventsIn1SecWindow(timesSec: readonly number[]): number {
  if (timesSec.length === 0) return 0;
  const sorted = [...timesSec].sort((a, b) => a - b);
  let maxCount = 0;
  let left = 0;
  for (let right = 0; right < sorted.length; right++) {
    while (sorted[right] - sorted[left] >= 1.0 - 1e-9) left++;
    const c = right - left + 1;
    if (c > maxCount) maxCount = c;
  }
  return maxCount;
}

export function isPercMixRole(role?: string, bus?: string): boolean {
  if (bus === 'drums') return true;
  return role === 'kick' || role === 'snare' || role === 'hats' || role === 'room' || role === 'perc';
}

export function parseLimiterGr(input?: LimiterGrInput): { hasGr: boolean; maxDb: number; p95Db: number } {
  if (!input) return { hasGr: false, maxDb: 0, p95Db: 0 };
  if ('maxDb' in input) {
    return { hasGr: true, maxDb: input.maxDb, p95Db: input.p95Db };
  }
  let maxDb = 0;
  const arr: number[] = [];
  for (let i = 0; i < input.length; i++) {
    const v = Math.abs(input[i]);
    arr.push(v);
    if (v > maxDb) maxDb = v;
  }
  arr.sort((a, b) => a - b);
  return { hasGr: true, maxDb, p95Db: arr.length > 0 ? nearestRankPercentile(arr, 0.95) : 0 };
}

// ------------------------------------------------------------------ Fused Stream Activity (v2 L3)

function fusedStreamBucket(stem: AcousticComfortStemLike, planRole?: string): string | null {
  const busOrId = (stem.bus ?? stem.id).toLowerCase();
  const idLow = stem.id.toLowerCase();
  const role = (stem.role ?? planRole ?? '').toLowerCase();

  if (busOrId === 'verb' || busOrId === 'reverb' || busOrId === 'fx_verb' || idLow === 'verb' || idLow === 'reverb' || role === 'room') {
    return null;
  }
  if (
    busOrId === 'drums' ||
    busOrId === 'foley' ||
    idLow === 'drums' ||
    idLow === 'foley' ||
    role === 'kick' ||
    role === 'snare' ||
    role === 'hats' ||
    role === 'perc' ||
    role === 'hero_impact'
  ) {
    return 'drums+foley';
  }
  if (busOrId === 'bass' || idLow === 'bass' || role === 'bass') return 'bass';
  if (busOrId === 'vo' || busOrId === 'voice' || busOrId === 'vocal' || idLow === 'vo' || role === 'vo') return 'vo';
  if (busOrId === 'music' || idLow === 'music' || role === 'lead' || role === 'support' || role === 'pad') return 'music';
  return stem.bus ?? stem.id;
}

export function computeStemActivity(
  stems: readonly AcousticComfortStemLike[],
  mixPlan: MixPlan | undefined,
  n: number,
  sr: number,
  hop100: number,
  fusedV2: boolean,
): { activity: number[]; maxActive: number } {
  const planRoleByTrack = new Map((mixPlan?.stems ?? []).map((s) => [s.trackId, s.role]));
  const stemKPres: Float64Array[] = [];

  if (fusedV2) {
    const groups = new Map<string, { left: Float64Array; right: Float64Array; hasRight: boolean }>();
    for (const st of stems) {
      const bucket = fusedStreamBucket(st, planRoleByTrack.get(st.id));
      if (bucket === null) continue;
      let grp = groups.get(bucket);
      if (!grp) {
        grp = { left: new Float64Array(n), right: new Float64Array(n), hasRight: false };
        groups.set(bucket, grp);
      }
      const len = Math.min(n, st.left.length);
      if (st.right) grp.hasRight = true;
      for (let i = 0; i < len; i++) {
        const l = Number.isFinite(st.left[i]) ? st.left[i] : 0;
        const r = st.right && i < st.right.length && Number.isFinite(st.right[i]) ? st.right[i] : l;
        grp.left[i] += l;
        grp.right[i] += r;
      }
    }
    for (const grp of groups.values()) {
      stemKPres.push(buildKPowerPrefix(grp.left, grp.hasRight ? grp.right : null, sr));
    }
  } else {
    for (const st of stems) {
      stemKPres.push(buildKPowerPrefix(st.left, st.right ?? null, sr));
    }
  }

  const activity: number[] = [];
  let maxActive = 0;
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
    activity.push(active);
    if (active > maxActive) maxActive = active;
  }
  return { activity, maxActive };
}

// ------------------------------------------------------------------ Vacuum Detector (v1 & v2 L4)

function probeVacuumAtCell(
  env5Db: Float64Array,
  crest: Float64Array,
  cells: number,
  peakCell: number,
  dipDb: number,
  minGapMs: number,
  preRiseMin: number,
): DetectedMusicVacuum | null {
  let peakDb = -Infinity;
  for (let j = Math.max(0, peakCell - 5); j < Math.min(cells, peakCell + 10); j++) {
    if (env5Db[j] > peakDb) peakDb = env5Db[j];
  }
  let o = peakCell;
  while (o > 0 && peakCell - o < 30 && env5Db[o - 1] > peakDb - 10) o--;
  let end = o;
  while (end > 0 && o - end < 20 && env5Db[end] > peakDb - dipDb) end--;
  // Continue descending down a smooth anti-click onset edge (<= 20 ms) to reach the actual vacuum floor
  while (end > 0 && o - end < 20 && env5Db[end] > -80 && env5Db[end - 1] <= env5Db[end] - 1.0) end--;
  const thr = Math.min(peakDb - dipDb, Math.max(env5Db[end] + 10, -80));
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
    env5Db[end] <= peakDb - dipDb &&
    gapMs >= minGapMs &&
    gapMs <= 200 &&
    start > 0 &&
    detDb10(preMaxLin + 1e-30) > -60 &&
    detDb10(preMaxLin + 1e-30) >= vacMaxDb + preRiseMin
  ) {
    return {
      startSec: detRound(start / 1000, 3),
      endSec: detRound((end + 1) / 1000, 3),
      hitSec: detRound(o / 1000, 3),
      durationMs: gapMs,
      crestDb: detRound(Number.isFinite(crest[peakCell]) ? crest[peakCell] : 0, 1),
    };
  }
  return null;
}

export function detectMusicVacuums(
  env5Db: Float64Array,
  crest: Float64Array,
  cells: number,
  sr: number,
  impacts: readonly { readonly vacuumStart: number; readonly hit: number }[],
  opts: { readonly dipDb: number; readonly minGapMs: number; readonly crestSeedThresh: number; readonly probeDeclared: boolean },
): { detected: DetectedMusicVacuum[]; matchedCount: number; minHitCrestDb: number } {
  const preRiseMin = opts.dipDb <= 12 ? 6 : 12;
  const detected: DetectedMusicVacuum[] = [];

  for (let i = 0; i < cells; i++) {
    if (!(crest[i] >= opts.crestSeedThresh)) continue;
    let p = i;
    for (let j = i; j < Math.min(cells, i + 50); j++) {
      if (crest[j] > crest[p]) p = j;
    }
    const vac = probeVacuumAtCell(env5Db, crest, cells, p, opts.dipDb, opts.minGapMs, preRiseMin);
    if (vac) detected.push(vac);
    i = p + 50;
  }

  let maxCrestDb = 0;
  for (let i = 0; i < cells; i++) {
    if (Number.isFinite(crest[i]) && crest[i] > maxCrestDb) maxCrestDb = crest[i];
  }

  let matchedCount = 0;
  let minHitCrestDb = impacts.length > 0 ? Infinity : maxCrestDb;
  for (const imp of impacts) {
    const hitSec = imp.hit / sr;
    const hitCell = clamp(Math.round(hitSec * 1000), 0, Math.max(0, cells - 1));
    let localMaxCrest = 0;
    for (let j = Math.max(0, hitCell - 50); j < Math.min(cells, hitCell + 50); j++) {
      if (Number.isFinite(crest[j]) && crest[j] > localMaxCrest) localMaxCrest = crest[j];
    }
    if (localMaxCrest < minHitCrestDb) minHitCrestDb = localMaxCrest;
    let matched = detected.some((v) => Math.abs(v.hitSec - hitSec) <= 0.08);
    if (!matched && opts.probeDeclared && cells > 0) {
      let bestCell = hitCell;
      for (let j = Math.max(0, hitCell - 5); j < Math.min(cells, hitCell + 35); j++) {
        if (env5Db[j] > env5Db[bestCell]) bestCell = j;
      }
      const vac = probeVacuumAtCell(env5Db, crest, cells, bestCell, opts.dipDb, opts.minGapMs, preRiseMin);
      if (vac && Math.abs(vac.hitSec - hitSec) <= 0.08) {
        detected.push(vac);
        matched = true;
      }
    }
    if (matched) matchedCount++;
  }
  return { detected, matchedCount, minHitCrestDb };
}

// ------------------------------------------------------------------ Gate 9 v2 Hard Checks L14..L19

function extractExcludedVacuumIntervalsMs(
  mixPlan: MixPlan | undefined,
  score: Score | undefined,
  sr: number,
): readonly (readonly [number, number])[] {
  const ms = sr / 1000;
  const intervals: [number, number][] = [];
  if (mixPlan) {
    for (const imp of mixPlan.impacts) {
      intervals.push([imp.vacuumStart / ms - 50, imp.hit / ms + 50]);
    }
    for (const [a, b] of mixPlan.declaredSilences) {
      intervals.push([a / ms - 50, b / ms + 50]);
    }
  }
  if (score?.song?.cues) {
    for (const cue of score.song.cues) {
      if (cue.kind === 'vacuum') {
        const startSample = cue.endSample - cue.frames * 800;
        intervals.push([startSample / ms - 50, cue.endSample / ms + 50]);
      }
    }
  }
  return intervals;
}

export function evaluateAcousticComfort(input: AcousticComfortEvalInput): AcousticComfortEvalResult {
  const { targets, kPre, pPre, env5Db, n, sr, integratedLufs, maxMomentaryLufs, maxShortTermLufs } = input;

  // L14: Limiter comfort (max GR <= min(4.0, target), p95 GR <= min(1.5, target))
  const gr = parseLimiterGr(input.limiterGrDb);
  const grMaxCap = Math.min(4.0, targets.limiterMaxGrDb);
  const grP95Cap = Math.min(1.5, targets.limiterP95GrDb);
  const l14Ok = !gr.hasGr || (gr.maxDb <= grMaxCap && gr.p95Db <= grP95Cap);

  // L15: Loudness caps (ST - I <= 5.0 LU, ST <= target, M <= target)
  const stOverI =
    Number.isFinite(maxShortTermLufs) && Number.isFinite(integratedLufs)
      ? maxShortTermLufs - integratedLufs
      : Infinity;
  const l15Ok =
    Number.isFinite(integratedLufs) &&
    Number.isFinite(maxShortTermLufs) &&
    Number.isFinite(maxMomentaryLufs) &&
    stOverI <= 5.0 &&
    maxShortTermLufs <= targets.maxShortTermLufs &&
    maxMomentaryLufs <= targets.maxMomentaryLufs;

  // L16: No dead air (> 250 ms contiguous below -50 dBFS between first > -45 onset and last > -45 tail)
  const cells = env5Db.length;
  let firstOnset = -1;
  let lastAudible = -1;
  for (let i = 0; i < cells; i++) {
    if (env5Db[i] > -45) {
      if (firstOnset === -1) firstOnset = i;
      lastAudible = i;
    }
  }
  const excludedVacuums = extractExcludedVacuumIntervalsMs(input.mixPlan, input.score, sr);
  let maxDeadAirMs = 0;
  if (firstOnset === -1) {
    maxDeadAirMs = Math.round((n * 1000) / sr);
  } else {
    let runMs = 0;
    for (let i = firstOnset; i <= lastAudible; i++) {
      let inVac = false;
      for (let v = 0; v < excludedVacuums.length; v++) {
        if (i >= excludedVacuums[v][0] && i <= excludedVacuums[v][1]) {
          inVac = true;
          break;
        }
      }
      if (inVac) {
        runMs = 0;
        continue;
      }
      if (env5Db[i] < -50) {
        runMs++;
        if (runMs > maxDeadAirMs) maxDeadAirMs = runMs;
      } else {
        runMs = 0;
      }
    }
  }
  const l16Ok = firstOnset !== -1 && maxDeadAirMs <= 250;

  // L17: No early pre-drop spike (no pre-drop 1s window within 1.0 LU of loudest drop 1s window)
  const dropSpans = input.sectionSpans.filter((s) => s.role === 'drop');
  let dropStartSample =
    dropSpans.length > 0
      ? dropSpans.reduce((m, s) => Math.min(m, s.startSample), n)
      : input.mixPlan?.climaxSample !== undefined
        ? clamp(input.mixPlan.climaxSample, 0, n)
        : Math.round(0.6 * n);
  let dropEndSample =
    dropSpans.length > 0
      ? dropSpans.reduce((m, s) => Math.max(m, s.endSample), 0)
      : n;
  dropStartSample = clamp(dropStartSample, 0, n);
  dropEndSample = clamp(dropEndSample, dropStartSample, n);

  const w1 = sr;
  const hop100 = Math.round(0.1 * sr);
  let maxPreDrop1sLufs = -Infinity;
  for (let a = 0; a + w1 <= dropStartSample; a += hop100) {
    const p = Math.max(0, kPre[a + w1] - kPre[a]) / w1;
    const lufs = p > 0 ? -0.691 + detDb10(p) : -120;
    if (lufs > maxPreDrop1sLufs) maxPreDrop1sLufs = lufs;
  }
  let maxDrop1sLufs = -Infinity;
  if (dropEndSample - dropStartSample >= w1) {
    for (let a = dropStartSample; a + w1 <= dropEndSample; a += hop100) {
      const p = Math.max(0, kPre[a + w1] - kPre[a]) / w1;
      const lufs = p > 0 ? -0.691 + detDb10(p) : -120;
      if (lufs > maxDrop1sLufs) maxDrop1sLufs = lufs;
    }
  } else if (dropEndSample > dropStartSample) {
    const len = dropEndSample - dropStartSample;
    const p = Math.max(0, kPre[dropEndSample] - kPre[dropStartSample]) / len;
    maxDrop1sLufs = p > 0 ? -0.691 + detDb10(p) : -120;
  }
  const dropOverPreDropLu =
    Number.isFinite(maxDrop1sLufs) && Number.isFinite(maxPreDrop1sLufs)
      ? maxDrop1sLufs - maxPreDrop1sLufs
      : maxDrop1sLufs > -70
        ? Infinity
        : -Infinity;
  const l17Ok = maxDrop1sLufs > -70 && (!Number.isFinite(maxPreDrop1sLufs) || dropOverPreDropLu >= 1.0);

  // L18: EQ sanity (all reported mix EQ band moves within +-2.0 dB)
  const hasEq = input.eqMovesDb !== undefined;
  let maxAbsEqMoveDb: number | null = null;
  let l18Ok = true;
  if (hasEq) {
    let maxAbs = 0;
    let allFinite = true;
    for (let i = 0; i < input.eqMovesDb!.length; i++) {
      const v = input.eqMovesDb![i];
      if (!Number.isFinite(v)) {
        allFinite = false;
      } else {
        const av = Math.abs(v);
        if (av > maxAbs) maxAbs = av;
      }
    }
    maxAbsEqMoveDb = detRound(maxAbs, 2);
    l18Ok = allFinite && maxAbs <= 2.0;
  }

  // L19: Clean ending (final 250 ms RMS <= -36.0 dBFS)
  const tailSamples = Math.min(n, Math.round(0.25 * sr));
  const tailPow = tailSamples > 0 ? Math.max(0, pPre[n] - pPre[n - tailSamples]) / tailSamples : 0;
  const final250msRmsDbfs = tailPow > 0 ? detDb10(tailPow) : -120;
  const l19Ok = final250msRmsDbfs <= -36.0;

  const checks: MusicGateCheck[] = [
    {
      id: 'L14',
      tier: 'L',
      name: 'Limiter comfort gain reduction',
      ok: l14Ok,
      value: gr.hasGr ? `max=${detRound(gr.maxDb, 2)} dB, p95=${detRound(gr.p95Db, 2)} dB` : 'not_provided',
      want: `max <= ${grMaxCap} dB and p95 <= ${grP95Cap} dB`,
      ...(!gr.hasGr ? { skipped: true } : {}),
    },
    {
      id: 'L15',
      tier: 'L',
      name: 'Short-term & momentary loudness caps',
      ok: l15Ok,
      value: `ST=${detRound(maxShortTermLufs, 1)} (ST-I=${detRound(stOverI, 1)}), M=${detRound(maxMomentaryLufs, 1)} LUFS`,
      want: `ST-I <= 5.0 LU, ST <= ${targets.maxShortTermLufs}, M <= ${targets.maxMomentaryLufs} LUFS`,
    },
    {
      id: 'L16',
      tier: 'L',
      name: 'No dead air > 250 ms outside declared vacuums',
      ok: l16Ok,
      value: `${maxDeadAirMs} ms`,
      want: '<= 250 ms below -50 dBFS between onset and tail',
    },
    {
      id: 'L17',
      tier: 'L',
      name: 'No early pre-drop spike within 1.0 LU of drop',
      ok: l17Ok,
      value: `drop-pre=${detRound(dropOverPreDropLu, 2)} LU (drop=${detRound(maxDrop1sLufs, 1)}, pre=${detRound(maxPreDrop1sLufs, 1)})`,
      want: 'drop 1s max - pre-drop 1s max >= 1.0 LU',
    },
    {
      id: 'L18',
      tier: 'L',
      name: 'Mix EQ move sanity',
      ok: l18Ok,
      value: maxAbsEqMoveDb !== null ? `${maxAbsEqMoveDb} dB` : 'not_provided',
      want: 'all EQ moves within +-2.0 dB',
      ...(!hasEq ? { skipped: true } : {}),
    },
    {
      id: 'L19',
      tier: 'L',
      name: 'Clean ending tail (final 250 ms RMS)',
      ok: l19Ok,
      value: `${detRound(final250msRmsDbfs, 2)} dBFS`,
      want: '<= -36.0 dBFS',
    },
  ];

  return {
    checks,
    metrics: {
      targetProfile: targets.profile,
      targetNominalLufs: targets.integratedNominalLufs,
      maxShortTermLufs: detRound(maxShortTermLufs, 2),
      maxMomentaryLufs: detRound(maxMomentaryLufs, 2),
      shortTermOverIntegratedLu: detRound(stOverI, 2),
      limiterMaxGrDb: gr.hasGr ? detRound(gr.maxDb, 2) : null,
      limiterP95GrDb: gr.hasGr ? detRound(gr.p95Db, 2) : null,
      maxDeadAirMs,
      maxPreDrop1sLufs: detRound(maxPreDrop1sLufs, 2),
      maxDrop1sLufs: detRound(maxDrop1sLufs, 2),
      dropOverPreDropLu: detRound(dropOverPreDropLu, 2),
      maxAbsEqMoveDb,
      final250msRmsDbfs: detRound(final250msRmsDbfs, 2),
    },
  };
}

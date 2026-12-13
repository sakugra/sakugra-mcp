/**
 * Gate 9 Music Tier T — Acoustic Integrity Checks (`T1..T10`).
 *
 * Pure TypeScript over PCM using `detMath` from `@sakugra/contracts` (zero engine
 * transcendentals, zero exponentiation operator, zero nondeterministic globals).
 */
import {
  PI,
  clamp,
  cos,
  log,
  resolveComfortTargets,
  pow,
  sha256Hex,
  sin,
  tan,
  type MixPlan,
} from '@sakugra/contracts';
import { GATE9_PROFILES, isGate9Profile } from './gate9Profiles.ts';

export type AudioBufferLike = Float32Array | Float64Array | readonly number[];

export interface MusicGateCheck {
  readonly id: string;
  readonly tier: 'T' | 'L' | 'A';
  readonly name: string;
  readonly ok: boolean;
  readonly value: number | string | boolean;
  readonly want: string;
  readonly detail?: string;
  readonly skipped?: boolean;
}

export interface AcousticIntegrityStem {
  readonly id: string;
  readonly left: AudioBufferLike;
  readonly right?: AudioBufferLike;
}

export interface AcousticIntegrityInput {
  readonly left: AudioBufferLike;
  readonly right?: AudioBufferLike;
  readonly sampleRate?: number;
  readonly expectedFrames?: number;
  readonly profile?: string;
  readonly exportProfile?: 'master' | 'social';
  readonly mixPlan?: MixPlan;
  readonly pcmSha256?: string;
  readonly repeatPcmSha256?: string;
  readonly repeatLeft?: AudioBufferLike;
  readonly repeatRight?: AudioBufferLike;
  readonly stems?: readonly AcousticIntegrityStem[];
  readonly premaster?: { readonly left: AudioBufferLike; readonly right?: AudioBufferLike };
  readonly gateVersion?: 1 | 2;
}

export interface AcousticIntegrityMetrics {
  readonly sampleRate: number;
  readonly sampleCount: number;
  readonly channels: 1 | 2;
  readonly durationSec: number;
  readonly integratedLufs: number;
  readonly monoFoldLufs: number;
  readonly monoFoldLossDb: number;
  readonly truePeakDbtp: number;
  readonly samplePeakDbfs: number;
  readonly clippedRuns: number;
  readonly dcOffsetLeft: number;
  readonly dcOffsetRight: number;
  readonly maxDcOffset: number;
  readonly undeclaredDropoutCount: number;
  readonly maxUndeclaredDropoutMs: number;
  readonly clickCount: number;
  readonly nonFiniteCount: number;
  readonly stemNullRmsDbfs: number | null;
  readonly stemNullPeakDbfs: number | null;
  readonly computedPcmSha256: string | null;
}

export interface AcousticIntegrityResult {
  readonly pass: boolean;
  readonly checks: readonly MusicGateCheck[];
  readonly failures: readonly string[];
  readonly metrics: AcousticIntegrityMetrics;
}

// ------------------------------------------------------------------ detMath DSP primitives

const LN10 = 2.302585092994046;
const INV_LN10 = 0.4342944819032518;
const INV_LN2 = 1.4426950408889634;

export function detLog10(x: number): number {
  return log(x) * INV_LN10;
}

export function detLog2(x: number): number {
  return log(x) * INV_LN2;
}

export function detPow10(x: number): number {
  return pow(10, x);
}

export function detDb10(p: number): number {
  if (!(p > 0)) return p === 0 ? -Infinity : NaN;
  return 10 * detLog10(p);
}

export function detDb20(a: number): number {
  const absA = Math.abs(a);
  if (absA === 0) return -Infinity;
  return 20 * detLog10(absA);
}

export function detRound(x: number, decimals: number): number {
  if (!Number.isFinite(x)) return x;
  const s = decimals === 1 ? 10 : decimals === 2 ? 100 : decimals === 3 ? 1000 : detPow10(decimals);
  return Math.round(x * s) / s;
}

export function toFloat64(buf: AudioBufferLike): Float64Array {
  if (buf instanceof Float64Array) return buf;
  const out = new Float64Array(buf.length);
  for (let i = 0; i < buf.length; i++) out[i] = buf[i];
  return out;
}

const hannCache = new Map<number, Float64Array>();
export function detHann(n: number): Float64Array {
  let w = hannCache.get(n);
  if (!w) {
    w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * cos((2 * PI * i) / n);
    hannCache.set(n, w);
  }
  return w;
}

const twiddleCache = new Map<number, Float64Array>();
export function detFft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  let tw = twiddleCache.get(n);
  if (!tw) {
    tw = new Float64Array(n);
    for (let k = 0; k < n / 2; k++) {
      tw[2 * k] = cos((2 * PI * k) / n);
      tw[2 * k + 1] = -sin((2 * PI * k) / n);
    }
    twiddleCache.set(n, tw);
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const step = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const wr = tw[2 * k * step];
        const wi = tw[2 * k * step + 1];
        const a = i + k;
        const b = a + half;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

/** BS.1770 K-weighting filter (stage 1 shelf + stage 2 RLB high-pass) using `detMath`. */
export function detKWeight(x: ArrayLike<number>, sr: number): Float64Array {
  const out = new Float64Array(x.length);
  let k = tan((PI * 1681.974450955533) / sr);
  const q1 = 0.7071752369554196;
  const vh = detPow10(3.999843853973347 / 20);
  const vb = pow(vh, 0.4996667741545416);
  let a0 = 1 + k / q1 + k * k;
  const s0 = (vh + (vb * k) / q1 + k * k) / a0;
  const s1 = (2 * (k * k - vh)) / a0;
  const s2 = (vh - (vb * k) / q1 + k * k) / a0;
  const s3 = (2 * (k * k - 1)) / a0;
  const s4 = (1 - k / q1 + k * k) / a0;

  k = tan((PI * 38.13547087602444) / sr);
  const q2 = 0.5003270373238773;
  a0 = 1 + k / q2 + k * k;
  const h3 = (2 * (k * k - 1)) / a0;
  const h4 = (1 - k / q2 + k * k) / a0;

  let x1 = 0, x2 = 0, y1 = 0, y2 = 0, z1 = 0, z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const xi = Number.isFinite(x[i]) ? x[i] : 0;
    const y = s0 * xi + s1 * x1 + s2 * x2 - s3 * y1 - s4 * y2;
    const z = y - 2 * y1 + y2 - h3 * z1 - h4 * z2;
    x2 = x1;
    x1 = xi;
    y2 = y1;
    y1 = y;
    z2 = z1;
    z1 = z;
    out[i] = z;
  }
  return out;
}

/** Nearest-rank percentile on a sorted ascending numeric array (`q` in `[0, 1]`). */
export function nearestRankPercentile(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length;
  if (n === 0) return NaN;
  if (q <= 0) return sorted[0];
  if (q >= 1) return sorted[n - 1];
  const idx = clamp(Math.ceil(q * n) - 1, 0, n - 1);
  return sorted[idx];
}

/** Build prefix sum of K-weighted power (`kL^2 + kR^2`, or `kL^2` for mono). */
export function buildKPowerPrefix(left: ArrayLike<number>, right: ArrayLike<number> | null, sr: number): Float64Array {
  const n = left.length;
  const kL = detKWeight(left, sr);
  const kR = right ? detKWeight(right, sr) : null;
  const pre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    pre[i + 1] = pre[i] + kL[i] * kL[i] + (kR ? kR[i] * kR[i] : 0);
  }
  return pre;
}

/** BS.1770 integrated loudness (LUFS) from K-weighted power prefix sum. */
export function integratedLufsFromKPrefix(kPre: Float64Array, sr: number): number {
  const n = kPre.length - 1;
  const w4 = Math.round(0.4 * sr);
  const hop = Math.round(0.1 * sr);
  if (n < w4 || w4 <= 0) return -Infinity;
  const absPowers: number[] = [];
  for (let a = 0; a + w4 <= n; a += hop) {
    const p = (kPre[a + w4] - kPre[a]) / w4;
    if (-0.691 + detDb10(p) > -70) absPowers.push(p);
  }
  if (absPowers.length === 0) return -Infinity;
  let absSum = 0;
  for (let i = 0; i < absPowers.length; i++) absSum += absPowers[i];
  const relGate = -0.691 + detDb10(absSum / absPowers.length) - 10;
  let relSum = 0;
  let relCount = 0;
  for (let i = 0; i < absPowers.length; i++) {
    if (-0.691 + detDb10(absPowers[i]) > relGate) {
      relSum += absPowers[i];
      relCount++;
    }
  }
  if (relCount === 0) return -Infinity;
  return -0.691 + detDb10(relSum / relCount);
}

/** Canonical `s24le` interleaved PCM SHA-256 (`sakugra.pcm/1` header). */
export function computeCanonicalS24LePcmSha256(left: ArrayLike<number>, right?: ArrayLike<number>): string {
  const n = left.length;
  const chCount = right ? 2 : 1;
  const header = 'sakugra.pcm/1\n';
  const out = new Uint8Array(header.length + n * chCount * 3);
  for (let i = 0; i < header.length; i++) out[i] = header.charCodeAt(i);
  let o = header.length;
  const scale = 8388607;
  for (let i = 0; i < n; i++) {
    const l = Math.round(clamp(Number.isFinite(left[i]) ? left[i] : 0, -1, 1) * scale);
    out[o++] = l & 255;
    out[o++] = (l >> 8) & 255;
    out[o++] = (l >> 16) & 255;
    if (right) {
      const r = Math.round(clamp(Number.isFinite(right[i]) ? right[i] : 0, -1, 1) * scale);
      out[o++] = r & 255;
      out[o++] = (r >> 8) & 255;
      out[o++] = (r >> 16) & 255;
    }
  }
  return sha256Hex(out);
}

// ------------------------------------------------------------------ 4x True Peak (Kaiser beta 9 sinc)

function besselI0(x: number): number {
  let sum = 1;
  let term = 1;
  for (let k = 1; k < 40; k++) {
    const q = x / (2 * k);
    term *= q * q;
    sum += term;
  }
  return sum;
}

const TP_TAPS = 16;
const TP_PHASES: readonly Float64Array[] = [1, 2, 3].map((p) => {
  const h = new Float64Array(2 * TP_TAPS);
  let sum = 0;
  for (let j = 0; j < 2 * TP_TAPS; j++) {
    const x = j - TP_TAPS + 1 - p / 4;
    const w = x / TP_TAPS;
    const v = (sin(PI * x) / (PI * x)) * besselI0(9 * Math.sqrt(Math.max(0, 1 - w * w)));
    h[j] = v;
    sum += v;
  }
  for (let j = 0; j < h.length; j++) h[j] /= sum;
  return h;
});

const TP_L1_BOUND = (() => {
  let m = 0;
  for (const h of TP_PHASES) {
    let s = 0;
    for (let j = 0; j < h.length; j++) s += Math.abs(h[j]);
    if (s > m) m = s;
  }
  return m;
})();

function measureChannelTruePeak(x: ArrayLike<number>, n: number, initPeak: number): number {
  let maxPeak = initPeak;
  const mirror = (m: number): number => (m < 0 ? Math.min(n - 1, -m) : m >= n ? Math.max(0, 2 * (n - 1) - m) : m);
  const block = 32;
  for (let b0 = 0; b0 < n; b0 += block) {
    const b1 = Math.min(n, b0 + block);
    let localMax = 0;
    const s0 = Math.max(0, b0 - TP_TAPS + 1);
    const s1 = Math.min(n, b1 + TP_TAPS);
    for (let k = s0; k < s1; k++) {
      const a = Number.isFinite(x[k]) ? Math.abs(x[k]) : 0;
      if (a > localMax) localMax = a;
    }
    if (localMax * TP_L1_BOUND <= maxPeak) continue;

    for (let i = b0; i < b1; i++) {
      const xi = Number.isFinite(x[i]) ? Math.abs(x[i]) : 0;
      if (xi > maxPeak) maxPeak = xi;
      const base = i - TP_TAPS + 1;
      const interior = base >= 0 && base + 2 * TP_TAPS <= n;
      for (const h of TP_PHASES) {
        let v = 0;
        if (interior) {
          for (let j = 0; j < 2 * TP_TAPS; j++) {
            const s = x[base + j];
            v += (Number.isFinite(s) ? s : 0) * h[j];
          }
        } else {
          for (let j = 0; j < 2 * TP_TAPS; j++) {
            const s = x[mirror(base + j)];
            v += (Number.isFinite(s) ? s : 0) * h[j];
          }
        }
        const av = Math.abs(v);
        if (av > maxPeak) maxPeak = av;
      }
    }
  }
  return maxPeak;
}

// ------------------------------------------------------------------ Tier T Checks

function countClippedRuns(ch: ArrayLike<number>, n: number): number {
  let runs = 0;
  let streak = 0;
  for (let i = 0; i < n; i++) {
    const s = ch[i];
    if (Number.isFinite(s) && Math.abs(s) >= 0.9999) {
      streak++;
    } else {
      if (streak >= 3) runs++;
      streak = 0;
    }
  }
  if (streak >= 3) runs++;
  return runs;
}

function countSampleStepClicks(ch: ArrayLike<number>, n: number): number {
  let clicks = 0;
  for (let i = 1; i < n; i++) {
    const a = ch[i];
    const b = ch[i - 1];
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    const jump = Math.abs(a - b);
    if (jump < 0.35) continue;

    let maxBefore = 0;
    const beforeLo = Math.max(1, i - 24);
    const beforeHi = i - 3;
    for (let k = beforeLo; k <= beforeHi; k++) {
      const d = Math.abs(ch[k] - ch[k - 1]);
      if (Number.isFinite(d) && d > maxBefore) maxBefore = d;
    }

    let maxAfter = 0;
    const afterLo = i + 3;
    const afterHi = Math.min(n - 1, i + 24);
    for (let k = afterLo; k <= afterHi; k++) {
      const d = Math.abs(ch[k] - ch[k - 1]);
      if (Number.isFinite(d) && d > maxAfter) maxAfter = d;
    }

    if (maxBefore <= jump * 0.2 && maxAfter <= jump * 0.2) {
      clicks++;
      i += 2;
    }
  }
  return clicks;
}

function isInsideDeclaredSilence(sample: number, declared: readonly (readonly [number, number])[]): boolean {
  for (let i = 0; i < declared.length; i++) {
    const [a, b] = declared[i];
    if (sample >= a && sample < b) return true;
  }
  return false;
}

export function checkAcousticIntegrity(input: AcousticIntegrityInput): AcousticIntegrityResult {
  const sr = input.sampleRate ?? 48_000;
  const left = input.left;
  const right = input.right;
  const nL = left.length;
  const nR = right ? right.length : nL;
  const n = Math.min(nL, nR);
  const channels: 1 | 2 = right ? 2 : 1;

  // T9: NaN / Infinity scan + DC offset + sample peak
  let nonFiniteCount = 0;
  let sumL = 0;
  let sumR = 0;
  let finiteL = 0;
  let finiteR = 0;
  let samplePeak = 0;

  for (let i = 0; i < nL; i++) {
    const v = left[i];
    if (!Number.isFinite(v)) {
      nonFiniteCount++;
    } else {
      sumL += v;
      finiteL++;
      const av = Math.abs(v);
      if (av > samplePeak) samplePeak = av;
    }
  }
  if (right) {
    for (let i = 0; i < nR; i++) {
      const v = right[i];
      if (!Number.isFinite(v)) {
        nonFiniteCount++;
      } else {
        sumR += v;
        finiteR++;
        const av = Math.abs(v);
        if (av > samplePeak) samplePeak = av;
      }
    }
  }

  const dcOffsetLeft = finiteL > 0 ? sumL / finiteL : 0;
  const dcOffsetRight = right && finiteR > 0 ? sumR / finiteR : 0;
  const maxDcOffset = Math.max(Math.abs(dcOffsetLeft), Math.abs(dcOffsetRight));

  // T1 & T8: Stereo integrated LUFS + mono fold-down LUFS
  const kPre = n > 0 ? buildKPowerPrefix(left, right ?? null, sr) : new Float64Array(1);
  const integratedLufs = integratedLufsFromKPrefix(kPre, sr);

  let monoFoldLufs = integratedLufs;
  if (right && n > 0) {
    const mid = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const l = Number.isFinite(left[i]) ? left[i] : 0;
      const r = Number.isFinite(right[i]) ? right[i] : 0;
      mid[i] = 0.5 * (l + r);
    }
    const kMid = detKWeight(mid, sr);
    const kMonoPre = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) kMonoPre[i + 1] = kMonoPre[i] + 2 * kMid[i] * kMid[i];
    monoFoldLufs = integratedLufsFromKPrefix(kMonoPre, sr);
  }
  const monoFoldLossDb =
    Number.isFinite(monoFoldLufs) && Number.isFinite(integratedLufs) ? monoFoldLufs - integratedLufs : -Infinity;

  // T2: 4x oversampled true peak
  let tpLin = samplePeak;
  if (n > 0) {
    tpLin = measureChannelTruePeak(left, nL, tpLin);
    if (right) tpLin = measureChannelTruePeak(right, nR, tpLin);
  }
  const truePeakDbtp = tpLin > 0 ? detDb20(tpLin) : -Infinity;
  const samplePeakDbfs = samplePeak > 0 ? detDb20(samplePeak) : -Infinity;
  const isSocial = input.exportProfile === 'social' || input.profile === 'social';
  const tpCeiling = isSocial ? -2.2 : -1.0;

  // T3: Clipped runs (3+ consecutive samples >= 0.9999)
  const clippedRuns = countClippedRuns(left, nL) + (right ? countClippedRuns(right, nR) : 0);

  // T5: Undeclared digital dropout > 5 ms (outside first/last 200 ms & declaredSilences) + clicks
  const margin = Math.round(0.2 * sr);
  const maxDropoutSamples = Math.round(0.005 * sr);
  const declared = input.mixPlan?.declaredSilences ?? [];
  let undeclaredDropoutCount = 0;
  let maxUndeclaredDropoutSamples = 0;
  let runLen = 0;
  const scanEnd = n - margin;
  for (let i = margin; i < scanEnd; i++) {
    if (isInsideDeclaredSilence(i, declared)) {
      if (runLen > maxDropoutSamples) {
        undeclaredDropoutCount++;
        if (runLen > maxUndeclaredDropoutSamples) maxUndeclaredDropoutSamples = runLen;
      }
      runLen = 0;
      continue;
    }
    const l = left[i];
    const r = right ? right[i] : 0;
    const silent = Number.isFinite(l) && Number.isFinite(r) && Math.abs(l) < 1e-6 && (!right || Math.abs(r) < 1e-6);
    if (silent) {
      runLen++;
    } else {
      if (runLen > maxDropoutSamples) {
        undeclaredDropoutCount++;
        if (runLen > maxUndeclaredDropoutSamples) maxUndeclaredDropoutSamples = runLen;
      }
      runLen = 0;
    }
  }
  if (runLen > maxDropoutSamples) {
    undeclaredDropoutCount++;
    if (runLen > maxUndeclaredDropoutSamples) maxUndeclaredDropoutSamples = runLen;
  }
  const maxUndeclaredDropoutMs = (maxUndeclaredDropoutSamples * 1000) / sr;
  const clickCount = countSampleStepClicks(left, nL) + (right ? countSampleStepClicks(right, nR) : 0);

  // T6: Exact sample length
  const expectedSamples = input.expectedFrames !== undefined ? input.expectedFrames * 800 : null;
  const t6Ok = n > 0 && nL === nR && (expectedSamples === null || nL === expectedSamples);

  // T7: Repeat PCM hash
  let t7Ok = true;
  let t7Skipped = false;
  let t7Value: string | boolean = 'not_provided';
  let computedPcmSha256: string | null = input.pcmSha256 ?? null;
  if (input.pcmSha256 !== undefined && input.repeatPcmSha256 !== undefined) {
    t7Ok = input.repeatPcmSha256 === input.pcmSha256;
    t7Value = t7Ok ? 'match' : `mismatch (${input.repeatPcmSha256.slice(0, 12)} !== ${input.pcmSha256.slice(0, 12)})`;
  } else if (input.repeatLeft) {
    const hA = input.pcmSha256 ?? computeCanonicalS24LePcmSha256(left, right);
    const hB = computeCanonicalS24LePcmSha256(input.repeatLeft, input.repeatRight ?? (right ? input.repeatLeft : undefined));
    computedPcmSha256 = hA;
    t7Ok = hA === hB;
    t7Value = t7Ok ? 'match' : `mismatch (${hB.slice(0, 12)} !== ${hA.slice(0, 12)})`;
  } else {
    t7Skipped = true;
  }

  // T10: Stem null test <= -90 dBFS
  let stemNullRmsDbfs: number | null = null;
  let stemNullPeakDbfs: number | null = null;
  let t10Ok = true;
  let t10Skipped = false;
  if (input.stems && input.premaster) {
    const pmL = input.premaster.left;
    const pmR = input.premaster.right;
    const pmLen = pmL.length;
    const pmRlen = pmR ? pmR.length : pmLen;
    if (pmLen !== pmRlen || pmLen === 0) {
      t10Ok = false;
      stemNullRmsDbfs = 0;
      stemNullPeakDbfs = 0;
    } else {
      const sumStemsL = new Float64Array(pmLen);
      const sumStemsR = new Float64Array(pmLen);
      let lengthMismatch = false;
      for (const st of input.stems) {
        if (st.left.length !== pmLen || (st.right && st.right.length !== pmLen)) {
          lengthMismatch = true;
          break;
        }
        for (let i = 0; i < pmLen; i++) {
          sumStemsL[i] += st.left[i];
          sumStemsR[i] += st.right ? st.right[i] : st.left[i];
        }
      }
      if (lengthMismatch) {
        t10Ok = false;
        stemNullRmsDbfs = 0;
        stemNullPeakDbfs = 0;
      } else {
        let diffPow = 0;
        let diffPk = 0;
        for (let i = 0; i < pmLen; i++) {
          const dl = pmL[i] - sumStemsL[i];
          const dr = pmR ? pmR[i] - sumStemsR[i] : 0;
          diffPow += pmR ? 0.5 * (dl * dl + dr * dr) : dl * dl;
          const adl = Math.abs(dl);
          const adr = Math.abs(dr);
          if (adl > diffPk) diffPk = adl;
          if (adr > diffPk) diffPk = adr;
        }
        const rms = Math.sqrt(diffPow / pmLen);
        stemNullRmsDbfs = rms > 0 ? detDb20(rms) : -150;
        stemNullPeakDbfs = diffPk > 0 ? detDb20(diffPk) : -150;
        t10Ok = stemNullRmsDbfs <= -90;
      }
    }
  } else {
    t10Skipped = true;
  }

  const isV2 = (input.gateVersion ?? 1) === 2;
  const rawComfort =
    input.profile && input.profile !== 'social' ? input.profile : input.mixPlan?.profile;
  const comfortProfile = isGate9Profile(rawComfort) ? GATE9_PROFILES[rawComfort].mixProfile : rawComfort;
  const comfortTargets = isV2 ? resolveComfortTargets(comfortProfile) : null;
  const t1Lo = comfortTargets ? comfortTargets.integratedNominalLufs - 4.0 : -14.5;
  const t1Hi = comfortTargets ? comfortTargets.integratedNominalLufs + 0.5 : -13.5;
  const t1Ok = isV2
    ? Number.isFinite(integratedLufs) && integratedLufs >= t1Lo && integratedLufs <= t1Hi
    : Number.isFinite(integratedLufs) && Math.abs(integratedLufs + 14.0) <= 0.5;
  const t1Want = isV2
    ? `[${detRound(t1Lo, 1)}, ${detRound(t1Hi, 1)}] LUFS (${comfortTargets!.profile})`
    : '-14.0 +- 0.5 LUFS';

  const checks: MusicGateCheck[] = [
    {
      id: 'T1',
      tier: 'T',
      name: 'Integrated loudness',
      ok: t1Ok,
      value: detRound(integratedLufs, 2),
      want: t1Want,
    },
    {
      id: 'T2',
      tier: 'T',
      name: 'True peak ceiling',
      ok: Number.isFinite(truePeakDbtp) && truePeakDbtp <= tpCeiling,
      value: detRound(truePeakDbtp, 2),
      want: `<= ${tpCeiling} dBTP`,
    },
    {
      id: 'T3',
      tier: 'T',
      name: 'Zero clipped runs',
      ok: clippedRuns === 0,
      value: clippedRuns,
      want: '0 runs of 3+ samples >= 0.9999',
    },
    {
      id: 'T4',
      tier: 'T',
      name: 'DC offset',
      ok: maxDcOffset <= 0.001,
      value: detRound(maxDcOffset, 6),
      want: '<= 0.001 per channel',
    },
    {
      id: 'T5',
      tier: 'T',
      name: 'Zero undeclared dropouts or sample-step clicks',
      ok: undeclaredDropoutCount === 0 && clickCount === 0,
      value: `dropouts=${undeclaredDropoutCount}, clicks=${clickCount}`,
      want: '0 undeclared dropouts > 5 ms and 0 clicks',
    },
    {
      id: 'T6',
      tier: 'T',
      name: 'Exact frame-locked sample length',
      ok: t6Ok,
      value: expectedSamples !== null ? `${nL} vs ${expectedSamples}` : nL,
      want: expectedSamples !== null ? `${expectedSamples} samples (frames * 800)` : 'equal L/R positive length',
    },
    {
      id: 'T7',
      tier: 'T',
      name: 'Repeat PCM hash match',
      ok: t7Ok,
      value: t7Value,
      want: 'repeatPcmSha256 === pcmSha256',
      ...(t7Skipped ? { skipped: true } : {}),
    },
    {
      id: 'T8',
      tier: 'T',
      name: 'Mono fold-down loudness retention',
      ok: Number.isFinite(monoFoldLossDb) && monoFoldLossDb >= -3.0,
      value: detRound(monoFoldLossDb, 2),
      want: '>= -3.0 dB',
    },
    {
      id: 'T9',
      tier: 'T',
      name: 'Zero NaN or Infinity samples',
      ok: nonFiniteCount === 0,
      value: nonFiniteCount,
      want: '0 non-finite samples',
    },
    {
      id: 'T10',
      tier: 'T',
      name: 'Stem null test',
      ok: t10Ok,
      value: stemNullRmsDbfs !== null ? detRound(stemNullRmsDbfs, 2) : 'not_provided',
      want: '<= -90 dBFS',
      ...(t10Skipped ? { skipped: true } : {}),
    },
  ];

  const failures = checks.filter((c) => !c.ok).map((c) => `${c.id} (${c.name}): got ${String(c.value)}, want ${c.want}`);

  return {
    pass: failures.length === 0,
    checks,
    failures,
    metrics: {
      sampleRate: sr,
      sampleCount: n,
      channels,
      durationSec: detRound(n / sr, 3),
      integratedLufs: detRound(integratedLufs, 2),
      monoFoldLufs: detRound(monoFoldLufs, 2),
      monoFoldLossDb: detRound(monoFoldLossDb, 2),
      truePeakDbtp: detRound(truePeakDbtp, 2),
      samplePeakDbfs: detRound(samplePeakDbfs, 2),
      clippedRuns,
      dcOffsetLeft: detRound(dcOffsetLeft, 6),
      dcOffsetRight: detRound(dcOffsetRight, 6),
      maxDcOffset: detRound(maxDcOffset, 6),
      undeclaredDropoutCount,
      maxUndeclaredDropoutMs: detRound(maxUndeclaredDropoutMs, 2),
      clickCount,
      nonFiniteCount,
      stemNullRmsDbfs: stemNullRmsDbfs !== null ? detRound(stemNullRmsDbfs, 2) : null,
      stemNullPeakDbfs: stemNullPeakDbfs !== null ? detRound(stemNullPeakDbfs, 2) : null,
      computedPcmSha256,
    },
  };
}

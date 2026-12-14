/**
 * Gate 9 shared DSP math (FFT, Hann, BS.1770 K-weighting, EBU loudness range) plus the advisory
 * perceptual harshness check: continuous AM-modulated noise buzz above 2 kHz and sustained 2.2-5.5 kHz
 * upper-mid glare. Rhythmic percussive foley (short clicks between quiet gaps) clears it; a steady
 * 16-120 Hz amplitude-modulated hiss lasting > 400 ms does not. Pure TS over PCM, deterministic.
 */
import { TAU, clamp, cos, exp, sin } from '@sakugra/contracts';

export const db10 = (p: number): number => 10 * Math.log10(p);
export const r1 = (x: number): number => (Number.isFinite(x) ? Math.round(x * 10) / 10 : x);
export const r3 = (x: number): number => Math.round(x * 1000) / 1000;

const twiddles = new Map<number, Float64Array>();

/** In-place radix-2 complex FFT (n a power of two). */
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  let tw = twiddles.get(n);
  if (!tw) {
    tw = new Float64Array(n);
    for (let k = 0; k < n / 2; k++) {
      tw[2 * k] = cos((2 * Math.PI * k) / n);
      tw[2 * k + 1] = -sin((2 * Math.PI * k) / n);
    }
    twiddles.set(n, tw);
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, step = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const wr = tw[2 * k * step], wi = tw[2 * k * step + 1];
        const a = i + k, b = a + half;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

const hannCache = new Map<number, Float64Array>();
export function hann(n: number): Float64Array {
  let w = hannCache.get(n);
  if (!w) {
    w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * cos((2 * Math.PI * i) / n);
    hannCache.set(n, w);
  }
  return w;
}

/** BS.1770 K-weighting (pre-filter shelf + RLB high-pass) for any sample rate. */
export function kWeight(x: Float32Array, sr: number): Float64Array {
  const out = new Float64Array(x.length);
  let K = Math.tan((Math.PI * 1681.974450955533) / sr);
  const Q1 = 0.7071752369554196, Vh = Math.pow(10, 3.999843853973347 / 20), Vb = Math.pow(Vh, 0.4996667741545416);
  let a0 = 1 + K / Q1 + K * K;
  const s = [(Vh + (Vb * K) / Q1 + K * K) / a0, (2 * (K * K - Vh)) / a0, (Vh - (Vb * K) / Q1 + K * K) / a0, (2 * (K * K - 1)) / a0, (1 - K / Q1 + K * K) / a0];
  K = Math.tan((Math.PI * 38.13547087602444) / sr);
  const Q2 = 0.5003270373238773;
  a0 = 1 + K / Q2 + K * K;
  const h = [1, -2, 1, (2 * (K * K - 1)) / a0, (1 - K / Q2 + K * K) / a0];
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0, z1 = 0, z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const y = s[0] * x[i] + s[1] * x1 + s[2] * x2 - s[3] * y1 - s[4] * y2;
    const z = h[0] * y + h[1] * y1 + h[2] * y2 - h[3] * z1 - h[4] * z2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = y; z2 = z1; z1 = z;
    out[i] = z;
  }
  return out;
}

function percentile(sorted: ArrayLike<number>, q: number): number {
  if (!sorted.length) return NaN;
  const k = q * (sorted.length - 1), i = Math.floor(k);
  return i + 1 < sorted.length ? sorted[i] + (sorted[i + 1] - sorted[i]) * (k - i) : sorted[i];
}

/** EBU Tech 3342-style range: blocks of `win` s every 100 ms, gated at -70 LUFS and -20 LU relative, p95 - p10. */
export function loudnessRange(kPre: Float64Array, sr: number, win: number): number {
  const n = kPre.length - 1, w = Math.round(win * sr), hop = Math.round(0.1 * sr);
  const pw: number[] = [];
  for (let a = 0; a + w <= n; a += hop) {
    const p = (kPre[a + w] - kPre[a]) / w;
    if (-0.691 + db10(p) > -70) pw.push(p);
  }
  if (!pw.length) return 0;
  const rel = -0.691 + db10(pw.reduce((s, p) => s + p, 0) / pw.length) - 20;
  const l = pw.map((p) => -0.691 + db10(p)).filter((x) => x > rel).sort((a, b) => a - b);
  return percentile(l, 0.95) - percentile(l, 0.1);
}

// ------------------------------------------------------------------ perceptual harshness

export const HARSHNESS_TARGETS = {
  /** AM-buzz windows on a 1 ms envelope grid. */
  winMs: 400,
  hopMs: 100,
  gateDbfs: -50,
  /** RMS of 16-120 Hz envelope modulation over envelope mean (sine AM of depth d reads ~d / sqrt 2). */
  minModIndex: 0.2,
  /** Normalized envelope autocorrelation peak at an 8-62 ms lag: periodic AM ~0.9, one-off hits / random flutter low. */
  minPeriodicity: 0.5,
  /** Envelope p50 / p95: steady noise ~0.5+, click trains with quiet gaps ~0.1. */
  minContinuity: 0.3,
  /** Spectral flatness above 2 kHz: white noise ~0.5, tonal partials < 0.1. */
  minFlatness: 0.3,
  glareShare: 0.5,
  maxGlarePct: 25,
} as const;

export interface PerceptualHarshness {
  /** 0 = clean, 1 = continuous AM noise buzz or wall-to-wall upper-mid glare. */
  perceptualHarshnessScore: number;
  amBuzzDetected: boolean;
  /** Longest flagged AM-buzz span, ms. */
  amBuzzMs: number;
  /** Percent of active 21 ms frames with >= 50% of their energy in 2.2-5.5 kHz. */
  upperMidGlarePct: number;
  warnings: string[];
}

/** Advisory Gate 9 harshness scan of a mono (Mid) signal. */
export function measurePerceptualHarshness(x: Float64Array, sr: number): PerceptualHarshness {
  const T = HARSHNESS_TARGETS, n = x.length, ms = sr / 1000, cells = Math.floor(n / ms);
  // 2 kHz RBJ high-pass, then a 1 ms RMS envelope (1 kHz rate resolves 16-120 Hz modulation)
  const w0 = (TAU * 2000) / sr, c0 = cos(w0), al = sin(w0) * Math.SQRT1_2, a0 = 1 + al;
  const b0 = (1 + c0) / 2 / a0, b1 = -(1 + c0) / a0, a1 = (-2 * c0) / a0, a2 = (1 - al) / a0;
  const pw = new Float64Array(cells), cnt = new Float64Array(cells);
  for (let i = 0, x1 = 0, x2 = 0, y1 = 0, y2 = 0; i < n; i++) {
    const y = b0 * x[i] + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
    const k = Math.floor(i / ms);
    if (k < cells) { pw[k] += y * y; cnt[k]++; }
  }
  const env = pw.map((p, k) => Math.sqrt(p / cnt[k]));

  // 1024-pt Hann STFT (50% hop): per-frame flatness above 2 kHz and 2.2-5.5 kHz energy share
  const N = 1024, hop = N / 2, win = hann(N), df = sr / N, frames = Math.max(0, Math.floor((n - N) / hop) + 1);
  const flat = new Float64Array(frames);
  const re = new Float64Array(N), im = new Float64Array(N);
  const kHf0 = Math.ceil(2000 / df), kHf1 = Math.min(N / 2, Math.floor(16000 / df));
  const kUm0 = Math.ceil(2200 / df), kUm1 = Math.floor(5500 / df), kLo = Math.ceil(20 / df), kHi = Math.min(N / 2, Math.floor(20000 / df));
  let active = 0, glare = 0;
  for (let f = 0; f < frames; f++) {
    let e = 0;
    for (let k = 0; k < N; k++) {
      const v = x[f * hop + k];
      e += v * v;
      re[k] = v * win[k];
      im[k] = 0;
    }
    fft(re, im);
    let logSum = 0, hf = 0, um = 0, all = 0;
    for (let k = kLo; k <= kHi; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      all += p;
      if (k >= kUm0 && k <= kUm1) um += p;
      if (k >= kHf0 && k <= kHf1) { hf += p; logSum += Math.log(p + 1e-30); }
    }
    const m = kHf1 - kHf0 + 1;
    flat[f] = hf > 0 ? exp(logSum / m) / (hf / m) : 0;
    if (db10(e / N) > -60) {
      active++;
      // shortcut: glare = sustained 2.2-5.5 kHz share, no inharmonicity/roughness model; add one if tonal brass false-flags
      if (um >= T.glareShare * all) glare++;
    }
  }

  // 400 ms windows: continuity (p50/p95), 16-120 Hz modulation depth and its periodicity, flatness.
  // Envelope band-pass = 4 ms box minus 62 ms box, so steps and decays (hits, swells) drop out.
  const pre = new Float64Array(cells + 1);
  for (let k = 0; k < cells; k++) pre[k + 1] = pre[k] + env[k];
  const box = (c: number, half: number): number => {
    const lo = Math.max(0, c - half), hi = Math.min(cells, c + half);
    return (pre[hi] - pre[lo]) / (hi - lo);
  };
  const L = T.winMs, y = new Float64Array(L), r = new Float64Array(67);
  let buzzScore = 0, run = 0, best = 0, bestAt = 0;
  for (let a = 0; a + L <= cells; a += T.hopMs) {
    const seg = env.subarray(a, a + L);
    let dc = 0;
    for (let j = 0; j < L; j++) dc += seg[j];
    dc /= L;
    let hit = false;
    if (20 * Math.log10(dc) > T.gateDbfs) {
      const sorted = Float64Array.from(seg).sort();
      const cont = percentile(sorted, 0.5) / percentile(sorted, 0.95);
      let e2 = 0;
      for (let j = 0; j < L; j++) {
        y[j] = box(a + j, 2) - box(a + j, 31);
        e2 += y[j] * y[j];
      }
      const modIdx = Math.sqrt(e2 / L) / dc;
      // periodicity: highest local autocorrelation peak at an 8-62 ms lag (16-120 Hz)
      for (let lag = 7; lag <= 66; lag++) {
        let c = 0;
        for (let j = 0; j + lag < L; j++) c += y[j] * y[j + lag];
        r[lag] = e2 > 0 ? c / e2 : 0;
      }
      let per = 0;
      for (let lag = 8; lag <= 65; lag++) if (r[lag] >= r[lag - 1] && r[lag] >= r[lag + 1]) per = Math.max(per, r[lag]);
      const f0 = Math.floor((a * ms) / hop), f1 = Math.min(frames, Math.floor(((a + L) * ms) / hop));
      let fl = 0;
      for (let f = f0; f < f1; f++) fl += flat[f];
      fl /= Math.max(1, f1 - f0);
      hit = cont >= T.minContinuity && modIdx >= T.minModIndex && per >= T.minPeriodicity && fl >= T.minFlatness;      buzzScore = Math.max(buzzScore, clamp(modIdx / 0.4, 0, 1) * clamp(per / 0.7, 0, 1) * clamp(cont / 0.6, 0, 1) * clamp(fl / 0.6, 0, 1));
    }
    run = hit ? run + 1 : 0;
    if (run > best) { best = run; bestAt = a - (run - 1) * T.hopMs; }
  }
  const amBuzzMs = best ? L + (best - 1) * T.hopMs : 0;
  const amBuzzDetected = amBuzzMs > 400;
  const upperMidGlarePct = r1(active ? (100 * glare) / active : 0);
  const warnings: string[] = [];
  if (amBuzzDetected) warnings.push(`harshness.am_buzz: continuous 16-120 Hz AM noise above 2 kHz for ${amBuzzMs} ms from ${r3(bestAt / 1000)} s`);
  if (upperMidGlarePct > T.maxGlarePct) warnings.push(`harshness.upper_mid_glare: ${upperMidGlarePct}% of active frames >= 50% in 2.2-5.5 kHz, want <= ${T.maxGlarePct}%`);
  const perceptualHarshnessScore = r3(Math.max(amBuzzDetected ? Math.max(buzzScore, 0.5) : Math.min(buzzScore, 0.49), clamp(upperMidGlarePct / (2 * T.maxGlarePct), 0, 1)));
  return { perceptualHarshnessScore, amBuzzDetected, amBuzzMs, upperMidGlarePct, warnings };
}

// ------------------------------------------------------------------ narrowband whistle + vacuum hiss (W2-A)

export const ARTIFACT_TARGETS = {
  whistleMinHz: 2000,
  /** Peak must sit this far over the median of its +-12 bins. */
  whistleOverMedianDb: 12,
  whistleMinWindows: 3,
  /** Windows quieter than this (RMS dBFS) are not scanned. */
  whistleGateDbfs: -60,
  hissMinHz: 6000,
  /** Constant HF floor above this level (dBFS, band power) inside a vacuum is audible hiss. */
  hissFloorDbfs: -72,
  /** ... and "constant" means the per-frame HF level moves less than this (dB) across the vacuum. */
  hissMaxSpreadDb: 3,
} as const;

export interface NarrowbandWhistle {
  detected: boolean;
  /** Longest run of consecutive 8192-sample windows holding the same flagged peak. */
  maxRunWindows: number;
  freqHz: number;
  /** Peak level over the surrounding median, dB. */
  overMedianDb: number;
}

function overLocalMedianDb(p: Float64Array, k: number, nb: number[]): number {
  const lo = Math.max(0, k - 12), hi = Math.min(p.length - 1, k + 12);
  nb.length = 0;
  for (let j = lo; j <= hi; j++) if (j !== k) nb.push(p[j]);
  nb.sort((u, v) => u - v);
  const mid = nb.length >> 1;
  const med = nb.length % 2 ? nb[mid] : (nb[mid - 1] + nb[mid]) / 2;
  return db10(p[k] / (med + 1e-30));
}

function isSupportedHarmonic(
  p: Float64Array,
  hitK: number,
  df: number,
  sub2kTotalPow: number,
  maxSub2kPeak: number,
  nb: number[],
): boolean {
  const pk = p[hitK];
  if (pk > sub2kTotalPow * 0.25 || pk > maxSub2kPeak * 2.0) return false;
  const f = hitK * df;
  const minPow = pk * 0.25;
  for (let m = 2; m <= 8; m++) {
    const fSub = f / m;
    if (fSub < 100 || fSub > 1950) continue;
    const center = Math.round(fSub / df);
    const kLo = Math.max(1, center - 2), kHi = Math.min(p.length - 2, center + 2);
    for (let kSub = kLo; kSub <= kHi; kSub++) {
      if (p[kSub] < minPow || p[kSub] < p[kSub - 1] || p[kSub] < p[kSub + 1]) continue;
      if (overLocalMedianDb(p, kSub, nb) >= 10) return true;
    }
  }
  return false;
}

/** 8192-sample Hann FFT, 50% hop: a peak > 2 kHz >= 12 dB over its +-12 bin median, on the same bin (+-2) for >= 3 consecutive windows. */
export function detectNarrowbandWhistle(x: ArrayLike<number>, sr: number): NarrowbandWhistle {
  const T = ARTIFACT_TARGETS, N = 8192, hop = N / 2, win = hann(N), df = sr / N, n = x.length;
  const re = new Float64Array(N), im = new Float64Array(N), p = new Float64Array(N / 2 + 1), nb: number[] = [];
  const k0 = Math.max(13, Math.ceil(T.whistleMinHz / df)), k1 = Math.min(N / 2 - 13, Math.floor(20000 / df));
  const kLow0 = Math.max(1, Math.ceil(80 / df)), kLow1 = Math.min(N / 2 - 1, Math.floor(1950 / df));
  let run = 0, prevK = -99, best = 0, bestK = 0, bestDb = 0;
  for (let a = 0; a + N <= n; a += hop) {
    let e = 0;
    for (let k = 0; k < N; k++) {
      e += x[a + k] * x[a + k];
      re[k] = x[a + k] * win[k];
      im[k] = 0;
    }
    let hitK = -1, hitDb = 0;
    if (db10(e / N + 1e-30) > T.whistleGateDbfs) {
      fft(re, im);
      let mean = 0;
      for (let k = 0; k <= N / 2; k++) mean += p[k] = re[k] * re[k] + im[k] * im[k];
      mean /= N / 2 + 1;
      let sub2kTotalPow = 0, maxSub2kPeak = 0;
      for (let j = kLow0; j <= kLow1; j++) {
        sub2kTotalPow += p[j];
        if (p[j] > maxSub2kPeak) maxSub2kPeak = p[j];
      }
      for (let k = k0; k <= k1; k++) {
        if (p[k] < mean || p[k] < p[k - 1] || p[k] < p[k + 1]) continue;
        const over = overLocalMedianDb(p, k, nb);
        if (over >= T.whistleOverMedianDb && over > hitDb && !isSupportedHarmonic(p, k, df, sub2kTotalPow, maxSub2kPeak, nb)) {
          hitK = k;
          hitDb = over;
        }
      }
    }
    run = hitK >= 0 && Math.abs(hitK - prevK) <= 2 ? run + 1 : hitK >= 0 ? 1 : 0;
    prevK = hitK >= 0 ? hitK : -99;
    if (run > best) { best = run; bestK = hitK; bestDb = hitDb; }
  }
  return { detected: best >= T.whistleMinWindows, maxRunWindows: best, freqHz: Math.round(bestK * df), overMedianDb: r1(bestDb) };
}

export interface VacuumHiss {
  detected: boolean;
  vacuumsChecked: number;
  /** Highest constant HF (> 6 kHz) floor found inside a vacuum, dBFS (-Infinity when none qualifies). */
  floorDb: number;
}

/** Broadband noise floor above 6 kHz that stays constant (spread <= 3 dB over >= 3 frames) inside a declared vacuum. */
export function detectHiss(x: ArrayLike<number>, sr: number, vacuums: readonly { startSec: number; endSec: number }[]): VacuumHiss {
  const T = ARTIFACT_TARGETS, N = 512, hop = N / 2, win = hann(N), df = sr / N, k0 = Math.ceil(T.hissMinHz / df);
  let wn = 0;
  for (let k = 0; k < N; k++) wn += win[k] * win[k];
  const re = new Float64Array(N), im = new Float64Array(N);
  let floorDb = -Infinity, checked = 0;
  for (const v of vacuums) {
    const a0 = Math.max(0, Math.round(v.startSec * sr)), a1 = Math.min(x.length, Math.round(v.endSec * sr)), lv: number[] = [];
    for (let a = a0; a + N <= a1; a += hop) {
      for (let k = 0; k < N; k++) { re[k] = x[a + k] * win[k]; im[k] = 0; }
      fft(re, im);
      let hf = 0;
      for (let k = k0; k < N / 2; k++) hf += re[k] * re[k] + im[k] * im[k];
      lv.push(db10((2 * hf) / (N * wn) + 1e-30));
    }
    if (lv.length < 3) continue;
    checked++;
    const lo = Math.min(...lv), hi = Math.max(...lv);
    if (hi - lo <= T.hissMaxSpreadDb && lo > T.hissFloorDbfs) floorDb = Math.max(floorDb, lo);
  }
  return { detected: floorDb > -Infinity, vacuumsChecked: checked, floorDb: r1(floorDb) };
}

export interface ArtifactCheck {
  id: string;
  ok: boolean;
  value: number;
  want: string;
  hard: boolean;
}

/** Whistle + hiss for the sight analysis: hard checks when `hard`, else advisory warnings (legacy default profile). */
export function measureSpectralArtifacts(x: ArrayLike<number>, sr: number, vacuums: readonly { startSec: number; endSec: number }[], hard: boolean): { checks: ArtifactCheck[]; warnings: string[] } {
  const w = detectNarrowbandWhistle(x, sr), h = detectHiss(x, sr, vacuums);
  if (hard) {
    return {
      checks: [
        { id: 'spectral.narrowband_whistle', ok: !w.detected, value: w.maxRunWindows, want: `< ${ARTIFACT_TARGETS.whistleMinWindows} windows on one > 2 kHz peak >= 12 dB over its median`, hard },
        { id: 'spectral.vacuum_hiss', ok: !h.detected, value: h.floorDb, want: `no constant > 6 kHz floor above ${ARTIFACT_TARGETS.hissFloorDbfs} dBFS inside a vacuum`, hard },
      ],
      warnings: [],
    };
  }
  const warnings: string[] = [];
  if (w.detected) warnings.push(`harshness.narrowband_whistle: ${w.freqHz} Hz peak ${w.overMedianDb} dB over its median for ${w.maxRunWindows} consecutive 8192-sample windows`);
  if (h.detected) warnings.push(`harshness.vacuum_hiss: constant > 6 kHz floor ${h.floorDb} dBFS inside a vacuum`);
  return { checks: [], warnings };
}

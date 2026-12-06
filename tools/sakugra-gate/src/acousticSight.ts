/**
 * Acoustic Sight Plate (Sound Law S4.2): one 1600x1120 PNG a vision model can Read to judge a mix,
 * plus the forensic numbers behind it. (A) 20 Hz - 20 kHz log-frequency spectrogram, (B) short-term
 * loudness, 5ms/50ms transient crest and pre-impact vacuum detector, (C) band-split Side/Mid width,
 * (D) 5-band energy share against the Sakugra target curve with a scorecard. Pure TS over PCM; the
 * same samples always encode to the same PNG bytes.
 */
import { clamp, cos, drawVectorTextRgba, encodePng, measureVectorTextWidth, sha256Hex, sin } from '@sakugra/contracts';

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

export interface AcousticSightInput {
  left: Float32Array;
  /** Omit for mono (Side is then silent). */
  right?: Float32Array;
  sampleRate: number;
}

export interface AcousticSightCheck {
  id: string;
  ok: boolean;
  value: number;
  want: string;
  /** Hard checks decide `pass`; the rest are advisory (WARN on the plate). */
  hard: boolean;
}

export interface AcousticVacuum {
  startSec: number;
  endSec: number;
  hitSec: number;
  crestDb: number;
}

export interface AcousticSightMetrics {
  durationSec: number;
  sampleRate: number;
  channels: number;
  integratedLufs: number;
  samplePeakDbfs: number;
  lraLu: number;
  spread400Db: number;
  maxTransientCrestDb: number;
  vacuumCount: number;
  vacuums: AcousticVacuum[];
  /** Energy share of 20 Hz - 20 kHz, percent: sub 20-90, low 90-250, body 250-2.5k, snap 2.5-8k, air 8-20k. */
  sharePct: { sub: number; low: number; body: number; snap: number; air: number };
  sub250Pct: number;
  sub350Pct: number;
  centroidHz: number;
  /** 20*log10(Side_RMS / Mid_RMS) per band: sub 20-90, lowMid 90-350, mid 350-2.5k, snap 2.5-8k, air 8-20k. */
  sideMidDb: { sub: number; lowMid: number; mid: number; snap: number; air: number };
  subSideMidDb: number;
  airSideMidDb: number;
  /** Sub wider than air: the upside-down stereo image of P1-P4. */
  invertedWidth: boolean;
  spectralPass: boolean;
  pass: boolean;
  checks: AcousticSightCheck[];
  failures: string[];
}

export interface AcousticSightReport extends AcousticSightMetrics {
  pngBytes: number;
  sha256: string;
}

export interface AcousticSightPlate {
  width: number;
  height: number;
  png: Uint8Array;
  report: AcousticSightReport;
}

// ------------------------------------------------------------------ WAV decode

/** Decode a RIFF WAV (PCM 8/16/24/32-bit, IEEE float 32/64, incl. WAVE_FORMAT_EXTENSIBLE) to the first two channels. */
export function decodeWav(bytes: Uint8Array): AcousticSightInput {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o: number): string => String.fromCharCode(bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]);
  if (bytes.length < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('decodeWav: not a RIFF/WAVE file');
  let fmt = -1, channels = 0, sampleRate = 0, bits = 0, dataAt = -1, dataLen = 0;
  for (let o = 12; o + 8 <= bytes.length; ) {
    const id = tag(o);
    const len = dv.getUint32(o + 4, true);
    if (id === 'fmt ') {
      fmt = dv.getUint16(o + 8, true);
      channels = dv.getUint16(o + 10, true);
      sampleRate = dv.getUint32(o + 12, true);
      bits = dv.getUint16(o + 22, true);
      if (fmt === 0xfffe && len >= 26) fmt = dv.getUint16(o + 32, true);
    } else if (id === 'data') {
      dataAt = o + 8;
      dataLen = Math.min(len, bytes.length - dataAt);
      break;
    }
    o += 8 + len + (len & 1);
  }
  if (fmt < 0 || dataAt < 0 || !channels || !sampleRate) throw new Error('decodeWav: missing fmt or data chunk');
  const size = bits / 8;
  const read =
    fmt === 3 && bits === 32 ? (o: number) => dv.getFloat32(o, true)
    : fmt === 3 && bits === 64 ? (o: number) => dv.getFloat64(o, true)
    : fmt === 1 && bits === 8 ? (o: number) => (bytes[o] - 128) / 128
    : fmt === 1 && bits === 16 ? (o: number) => dv.getInt16(o, true) / 32768
    : fmt === 1 && bits === 24 ? (o: number) => (((bytes[o] | (bytes[o + 1] << 8) | (bytes[o + 2] << 16)) << 8) >> 8) / 8388608
    : fmt === 1 && bits === 32 ? (o: number) => dv.getInt32(o, true) / 2147483648
    : null;
  if (!read) throw new Error(`decodeWav: unsupported format ${fmt} at ${bits} bits`);
  const frames = Math.floor(dataLen / (size * channels));
  const left = new Float32Array(frames);
  const right = channels > 1 ? new Float32Array(frames) : undefined;
  for (let i = 0; i < frames; i++) {
    const o = dataAt + i * size * channels;
    left[i] = read(o);
    if (right) right[i] = read(o + size);
  }
  return { left, right, sampleRate };
}

// ------------------------------------------------------------------ DSP

const twiddles = new Map<number, Float64Array>();

/** In-place radix-2 complex FFT (n a power of two). */
function fft(re: Float64Array, im: Float64Array): void {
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
function hann(n: number): Float64Array {
  let w = hannCache.get(n);
  if (!w) {
    w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * cos((2 * Math.PI * i) / n);
    hannCache.set(n, w);
  }
  return w;
}

/** BS.1770 K-weighting (pre-filter shelf + RLB high-pass) for any sample rate. */
function kWeight(x: Float32Array, sr: number): Float64Array {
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

const db10 = (p: number): number => 10 * Math.log10(p);
const r1 = (x: number): number => (Number.isFinite(x) ? Math.round(x * 10) / 10 : x);
const r3 = (x: number): number => Math.round(x * 1000) / 1000;

function percentile(sorted: number[], q: number): number {
  if (!sorted.length) return NaN;
  const k = q * (sorted.length - 1), i = Math.floor(k);
  return i + 1 < sorted.length ? sorted[i] + (sorted[i + 1] - sorted[i]) * (k - i) : sorted[i];
}

/** EBU Tech 3342-style range: blocks of `win` s every 100 ms, gated at -70 LUFS and -20 LU relative, p95 - p10. */
function loudnessRange(kPre: Float64Array, sr: number, win: number): number {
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

interface Analysis {
  metrics: AcousticSightMetrics;
  n: number;
  sr: number;
  mid: Float64Array;
  /** Prefix sums of K-weighted power (sum over channels) and of unweighted (L^2 + R^2) / 2. */
  kPre: Float64Array;
  pPre: Float64Array;
  /** 1 ms grid: 5 ms level (dBFS) and 5ms/50ms crest (dB, NaN where gated out). */
  env5Db: Float64Array;
  crest: Float64Array;
}

const CREST_GATE_DBFS = -45;

function analyze(input: AcousticSightInput): Analysis {
  const { left, sampleRate: sr } = input;
  const right = input.right ?? input.left;
  const n = left.length;
  if (!n || right.length !== n || !(sr > 0)) throw new Error('acoustic sight: need equal-length, non-empty PCM and a sample rate');
  const channels = input.right ? 2 : 1;
  const mid = new Float64Array(n), side = new Float64Array(n);
  const kL = kWeight(left, sr), kR = input.right ? kWeight(input.right, sr) : null;
  const kPre = new Float64Array(n + 1), pPre = new Float64Array(n + 1);
  let peak = 0;
  for (let i = 0; i < n; i++) {
    mid[i] = (left[i] + right[i]) / 2;
    side[i] = (left[i] - right[i]) / 2;
    kPre[i + 1] = kPre[i] + kL[i] * kL[i] + (kR ? kR[i] * kR[i] : 0);
    pPre[i + 1] = pPre[i] + (left[i] * left[i] + right[i] * right[i]) / 2;
    peak = Math.max(peak, Math.abs(left[i]), Math.abs(right[i]));
  }

  // Integrated loudness (BS.1770: 400 ms blocks, 75% overlap, -70 abs / -10 rel gates)
  const w4 = Math.round(0.4 * sr), hop = Math.round(0.1 * sr);
  const blocks: number[] = [];
  for (let a = 0; a + w4 <= n; a += hop) blocks.push((kPre[a + w4] - kPre[a]) / w4);
  const abs = blocks.filter((p) => -0.691 + db10(p) > -70);
  const mean = (a: number[]): number => a.reduce((s, p) => s + p, 0) / a.length;
  const relGate = abs.length ? -0.691 + db10(mean(abs)) - 10 : -Infinity;
  const gated = abs.filter((p) => -0.691 + db10(p) > relGate);
  const integratedLufs = gated.length ? -0.691 + db10(mean(gated)) : -Infinity;
  const lraLu = loudnessRange(kPre, sr, 3);
  const spread400Db = loudnessRange(kPre, sr, 0.4);

  // 1 ms grid: 5 ms and 50 ms centred power, crest, transient hits, vacuums
  const ms = sr / 1000, cells = Math.floor(n / ms);
  const env5Db = new Float64Array(cells), crest = new Float64Array(cells).fill(NaN);
  const pow = (c: number, half: number): number => {
    const a = clamp(Math.round(c - half * ms), 0, n), b = clamp(Math.round(c + half * ms), 0, n);
    return b > a ? Math.max(0, pPre[b] - pPre[a]) / (b - a) : 0;
  };
  let maxCrest = 0;
  for (let i = 0; i < cells; i++) {
    const c = (i + 0.5) * ms, p5 = pow(c, 2.5);
    env5Db[i] = db10(p5);
    if (env5Db[i] > CREST_GATE_DBFS) {
      crest[i] = db10(p5 / pow(c, 25));
      maxCrest = Math.max(maxCrest, crest[i]);
    }
  }
  const T = ACOUSTIC_SIGHT_TARGETS;
  const vacuums: AcousticVacuum[] = [];
  for (let i = 0; i < cells; i++) {
    if (!(crest[i] >= T.transientCrestDb)) continue;
    let p = i;
    for (let j = i; j < Math.min(cells, i + 50); j++) if (crest[j] > crest[p]) p = j;
    let peakDb = -Infinity;
    for (let j = Math.max(0, p - 5); j < Math.min(cells, p + 10); j++) peakDb = Math.max(peakDb, env5Db[j]);
    let o = p;
    while (o > 0 && p - o < 30 && env5Db[o - 1] > peakDb - 10) o--;
    let end = o;
    while (end > 0 && o - end < 20 && env5Db[end] > peakDb - 24) end--;
    // the gap is walked back from its own floor, so a quiet bed before the vacuum does not count as gap
    const thr = Math.min(peakDb - 24, Math.max(env5Db[end] + 10, -80));
    let start = end;
    while (start > 0 && env5Db[start - 1] <= thr && end - start < 260) start--;
    const gapMs = end - start + 1 + 5; // + the 5 ms window that blurs both gap edges
    let pre = 0;
    for (let j = Math.max(0, start - 100); j < start; j++) pre = Math.max(pre, Math.pow(10, env5Db[j] / 10));
    if (env5Db[end] <= peakDb - 24 && gapMs >= 60 && gapMs <= 250 && start > 0 && db10(pre) > -60 && db10(pre) >= Math.max(...env5Db.subarray(start, end + 1)) + 12) {
      vacuums.push({ startSec: r3(start / 1000), endSec: r3((end + 1) / 1000), hitSec: r3(o / 1000), crestDb: r1(crest[p]) });
    }
    i = p + 50;
  }

  // Welch spectrum (8192-point Hann, 50% overlap) of Mid and Side via one packed complex FFT
  const N = 8192, win = hann(N), df = sr / N;
  const pm = new Float64Array(N / 2 + 1), ps = new Float64Array(N / 2 + 1);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let a = 0; a < n; a += N / 2) {
    for (let k = 0; k < N; k++) {
      re[k] = a + k < n ? mid[a + k] * win[k] : 0;
      im[k] = a + k < n ? side[a + k] * win[k] : 0;
    }
    fft(re, im);
    for (let k = 0; k <= N / 2; k++) {
      const q = (N - k) % N;
      pm[k] += ((re[k] + re[q]) ** 2 + (im[k] - im[q]) ** 2) / 4;
      ps[k] += ((re[k] - re[q]) ** 2 + (im[k] + im[q]) ** 2) / 4;
    }
    if (a + N >= n) break;
  }
  const band = (arr: Float64Array, f0: number, f1: number): number => {
    let s = 0;
    for (let k = Math.ceil(f0 / df); k * df < f1 && k <= N / 2; k++) s += arr[k];
    return s;
  };
  const tot = (f0: number, f1: number): number => band(pm, f0, f1) + band(ps, f0, f1);
  const all = tot(20, 20000) || 1e-30;
  const pct = (f0: number, f1: number): number => r1((100 * tot(f0, f1)) / all);
  const sharePct = { sub: pct(20, 90), low: pct(90, 250), body: pct(250, 2500), snap: pct(2500, 8000), air: pct(8000, 20000) };
  let fw = 0;
  for (let k = Math.ceil(20 / df); k * df < 20000 && k <= N / 2; k++) fw += k * df * (pm[k] + ps[k]);
  const centroidHz = Math.round(fw / all);
  const sm = (f0: number, f1: number): number => {
    const m = band(pm, f0, f1), s = band(ps, f0, f1);
    return m + s < all * 1e-7 ? -60 : r1(clamp(db10((s + 1e-30) / (m + 1e-30)), -60, 20));
  };
  const sideMidDb = { sub: sm(20, 90), lowMid: sm(90, 350), mid: sm(350, 2500), snap: sm(2500, 8000), air: sm(8000, 20000) };

  const sub250Pct = r1(sharePct.sub + sharePct.low);
  const sub350Pct = pct(20, 350);
  const snapDb = r1(db10(Math.max(sharePct.snap, 1e-6) / 100)), airDb = r1(db10(Math.max(sharePct.air, 1e-6) / 100));
  const within = (x: number, [lo, hi]: readonly [number, number]): boolean => x >= lo && x <= hi;
  const checks: AcousticSightCheck[] = [
    { id: 'spectral.sub250_pct', ok: sub250Pct < T.sub250MaxPct, value: sub250Pct, want: `< ${T.sub250MaxPct}%`, hard: true },
    { id: 'spectral.body_pct', ok: within(sharePct.body, T.bodyPct), value: sharePct.body, want: `${T.bodyPct[0]}-${T.bodyPct[1]}%`, hard: true },
    { id: 'spectral.snap_pct', ok: within(sharePct.snap, T.snapPct) || within(snapDb, T.snapDb), value: sharePct.snap, want: `${T.snapPct[0]}-${T.snapPct[1]}% or ${T.snapDb[0]}..${T.snapDb[1]} dB`, hard: true },
    { id: 'spectral.air_pct', ok: within(sharePct.air, T.airPct) || within(airDb, T.airDb), value: sharePct.air, want: `${T.airPct[0]}-${T.airPct[1]}% or ${T.airDb[0]}..${T.airDb[1]} dB`, hard: true },
    { id: 'spectral.centroid_hz', ok: within(centroidHz, T.centroidHz), value: centroidHz, want: `${T.centroidHz[0]}-${T.centroidHz[1]} Hz`, hard: false },
    { id: 'dynamics.lra_lu', ok: lraLu >= T.lraLu, value: r1(lraLu), want: `>= ${T.lraLu} LU`, hard: true },
    { id: 'dynamics.spread400_db', ok: spread400Db >= T.spread400Db, value: r1(spread400Db), want: `>= ${T.spread400Db} dB`, hard: false },
    { id: 'dynamics.transient_crest_db', ok: maxCrest >= T.transientCrestDb, value: r1(maxCrest), want: `>= ${T.transientCrestDb} dB`, hard: true },
    { id: 'dynamics.vacuum_count', ok: vacuums.length >= T.minVacuums, value: vacuums.length, want: `>= ${T.minVacuums} (60-200 ms gap before a hit)`, hard: true },
    { id: 'stereo.sub_side_mid_db', ok: sideMidDb.sub <= T.subSideMidMaxDb, value: sideMidDb.sub, want: `<= ${T.subSideMidMaxDb} dB (mono)`, hard: true },
    { id: 'stereo.air_side_mid_db', ok: sideMidDb.air >= T.airSideMidMinDb, value: sideMidDb.air, want: `>= ${T.airSideMidMinDb} dB (wide)`, hard: true },
  ];
  const failures = checks.filter((c) => c.hard && !c.ok).map((c) => `${c.id}: got ${c.value}, want ${c.want}`);
  return {
    n, sr, mid, kPre, pPre, env5Db, crest,
    metrics: {
      durationSec: r3(n / sr),
      sampleRate: sr,
      channels,
      integratedLufs: r1(integratedLufs),
      samplePeakDbfs: r1(20 * Math.log10(peak)),
      lraLu: r1(lraLu),
      spread400Db: r1(spread400Db),
      maxTransientCrestDb: r1(maxCrest),
      vacuumCount: vacuums.length,
      vacuums,
      sharePct,
      sub250Pct,
      sub350Pct,
      centroidHz,
      sideMidDb,
      subSideMidDb: sideMidDb.sub,
      airSideMidDb: sideMidDb.air,
      invertedWidth: sideMidDb.sub > sideMidDb.air,
      spectralPass: checks.filter((c) => c.id.startsWith('spectral.') && c.hard).every((c) => c.ok),
      pass: failures.length === 0,
      checks,
      failures,
    },
  };
}


/** The forensic numbers alone (no PNG): what Gate 9 enforces and what `cf_motion_audio_plate` reports. */
export function measureAcousticSight(audio: AcousticSightInput | Uint8Array): AcousticSightMetrics {
  return analyze(audio instanceof Uint8Array ? decodeWav(audio) : audio).metrics;
}

// ------------------------------------------------------------------ plate

type RGB = readonly [number, number, number];
const COL = {
  bg: [9, 11, 17], panel: [16, 20, 30], plot: [11, 14, 21], border: [48, 57, 78], grid: [38, 46, 64],
  text: [236, 241, 250], muted: [140, 152, 175], green: [74, 222, 128], red: [248, 96, 96], amber: [251, 191, 36],
  cyan: [56, 189, 248], dark: [8, 10, 14],
} satisfies Record<string, RGB>;

/** Inferno-like perceptual ramp, 0..1. */
const RAMP: RGB[] = [[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51], [249, 140, 10], [249, 201, 50], [252, 255, 164]];
function ramp(t: number): RGB {
  const x = clamp(t, 0, 1) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x)), u = x - i;
  const a = RAMP[i], b = RAMP[i + 1];
  return [Math.round(a[0] + (b[0] - a[0]) * u), Math.round(a[1] + (b[1] - a[1]) * u), Math.round(a[2] + (b[2] - a[2]) * u)];
}

const fmt = (x: number, d = 1): string => (Number.isFinite(x) ? x.toFixed(d) : x > 0 ? 'INF' : '-INF');
const hz = (f: number): string => (f >= 1000 ? `${+(f / 1000).toFixed(1)}K` : `${f}`);

export const ACOUSTIC_SIGHT_SIZE = { width: 1600, height: 1120 } as const;

/** Render `acoustic_sight_plate.png` (1600x1120) for PCM or a WAV file's bytes. */
export function renderAcousticSightPlate(audio: AcousticSightInput | Uint8Array, opts: { title?: string } = {}): AcousticSightPlate {
  const A = analyze(audio instanceof Uint8Array ? decodeWav(audio) : audio);
  const m = A.metrics, T = ACOUSTIC_SIGHT_TARGETS;
  const { width: W, height: H } = ACOUSTIC_SIGHT_SIZE;
  const rgba = new Uint8Array(W * H * 4);

  const rect = (x: number, y: number, w: number, h: number, c: RGB, alpha = 1): void => {
    const xa = Math.max(0, Math.round(x)), xb = Math.min(W, Math.round(x + w)), ya = Math.max(0, Math.round(y)), yb = Math.min(H, Math.round(y + h));
    for (let yy = ya; yy < yb; yy++) {
      for (let xx = xa; xx < xb; xx++) {
        const o = (yy * W + xx) * 4;
        rgba[o] = Math.round(rgba[o] + (c[0] - rgba[o]) * alpha);
        rgba[o + 1] = Math.round(rgba[o + 1] + (c[1] - rgba[o + 1]) * alpha);
        rgba[o + 2] = Math.round(rgba[o + 2] + (c[2] - rgba[o + 2]) * alpha);
        rgba[o + 3] = 255;
      }
    }
  };
  const line = (x0: number, y0: number, x1: number, y1: number, c: RGB, t = 1): void => {
    const steps = Math.max(1, Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
    for (let s = 0; s <= steps; s++) rect(x0 + ((x1 - x0) * s) / steps - (t - 1) / 2, y0 + ((y1 - y0) * s) / steps - (t - 1) / 2, t, t, c);
  };
  const dashH = (x0: number, x1: number, y: number, c: RGB): void => {
    for (let x = x0; x < x1; x += 8) rect(x, y, Math.min(4, x1 - x), 1, c);
  };
  const text = (s: string, x: number, y: number, c: RGB = COL.text, cap = 11, align: 'l' | 'r' | 'c' = 'l'): number => {
    const o = { capHeightPx: cap, weightFrac: cap >= 16 ? 0.15 : 0.13, trackingFrac: 0.16 };
    const w = measureVectorTextWidth(s, o);
    drawVectorTextRgba(rgba, W, H, Math.round(align === 'l' ? x : align === 'r' ? x - w : x - w / 2), Math.round(y), s, c, o);
    return w;
  };
  const badge = (x: number, y: number, ok: boolean, hard = true, align: 'l' | 'r' = 'l'): number => {
    const label = ok ? 'PASS' : hard ? 'FAIL' : 'WARN';
    const w = 46, x0 = align === 'l' ? x : x - w;
    rect(x0, y, w, 17, ok ? COL.green : hard ? COL.red : COL.amber);
    text(label, x0 + w / 2, y + 3.5, COL.dark, 10, 'c');
    return w;
  };
  const panel = (x: number, y: number, w: number, h: number, title: string, ok?: boolean): void => {
    rect(x, y, w, h, COL.border);
    rect(x + 1, y + 1, w - 2, h - 2, COL.panel);
    text(title, x + 14, y + 12, COL.text, 13);
    if (ok !== undefined) badge(x + w - 14, y + 9, ok, true, 'r');
  };
  const check = (id: string): AcousticSightCheck => m.checks.find((c) => c.id === id)!;

  rect(0, 0, W, H, COL.bg);

  // ---- header
  const hardChecks = m.checks.filter((c) => c.hard);
  rect(0, 0, W, 60, [15, 19, 29]);
  rect(0, 60, W, 2, m.pass ? COL.green : COL.red);
  text(`ACOUSTIC SIGHT PLATE  //  ${(opts.title ?? 'MIX').toUpperCase()}`, 22, 13, COL.text, 20);
  text(`${fmt(m.durationSec, 2)} S   ${m.sampleRate} HZ   ${m.channels === 2 ? 'STEREO' : 'MONO'}   I ${fmt(m.integratedLufs)} LUFS   PEAK ${fmt(m.samplePeakDbfs)} DBFS   CENTROID ${m.centroidHz} HZ   SOUND LAW S4.2`, 22, 41, COL.muted, 11);
  text(`${hardChecks.filter((c) => c.ok).length}/${hardChecks.length} HARD CHECKS`, W - 110, 24, COL.muted, 11, 'r');
  rect(W - 98, 12, 78, 36, m.pass ? COL.green : COL.red);
  text(m.pass ? 'PASS' : 'FAIL', W - 59, 21, COL.dark, 18, 'c');

  // shared time axis for A and B
  const PX0 = 84, PW = 1230;
  const xOf = (t: number): number => PX0 + (t / m.durationSec) * PW;
  const tStep = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120].find((s) => m.durationSec / s <= 14) ?? 300;
  const timeAxis = (yTop: number, yBot: number): void => {
    for (let t = 0; t <= m.durationSec + 1e-9; t += tStep) {
      const x = Math.round(xOf(t));
      rect(x, yTop, 1, yBot - yTop, COL.grid, 0.55);
      rect(x, yBot, 1, 5, COL.muted);
      text(`${tStep < 1 ? t.toFixed(tStep < 0.1 ? 2 : 1) : Math.round(t)}S`, x, yBot + 9, COL.muted, 10, 'c');
    }
  };

  // ---- Panel A: log-frequency spectrogram
  const aY = 72, aH = 440, PY0 = aY + 40, PH = 356;
  panel(12, aY, W - 24, aH, 'A  //  LOG-FREQUENCY SPECTROGRAM 20 HZ - 20 KHZ  (MID, 2048-PT HANN STFT, -72..0 DBFS)');
  const yOf = (f: number): number => PY0 + PH * (1 - Math.log(f / 20) / Math.log(1000));
  {
    const N = 2048, win = hann(N), df = A.sr / N, re = new Float64Array(N), im = new Float64Array(N);
    const powDb = new Float64Array(N / 2 + 1);
    const norm = 16 / (N * N);
    for (let c = 0; c < PW; c++) {
      const centre = Math.round(((c + 0.5) / PW) * A.n);
      for (let k = 0; k < N; k++) {
        const i = centre - N / 2 + k;
        re[k] = i >= 0 && i < A.n ? A.mid[i] * win[k] : 0;
        im[k] = 0;
      }
      fft(re, im);
      for (let k = 0; k <= N / 2; k++) powDb[k] = (re[k] * re[k] + im[k] * im[k]) * norm;
      for (let y = 0; y < PH; y++) {
        const fHi = 20 * Math.pow(1000, 1 - y / PH), fLo = 20 * Math.pow(1000, 1 - (y + 1) / PH);
        const k0 = Math.ceil(fLo / df), k1 = Math.floor(fHi / df);
        let p = 0;
        if (k1 >= k0) for (let k = k0; k <= Math.min(k1, N / 2); k++) p = Math.max(p, powDb[k]);
        else {
          const b = Math.sqrt(fLo * fHi) / df, i = Math.floor(b), u = b - i;
          p = powDb[i] * (1 - u) + powDb[Math.min(N / 2, i + 1)] * u;
        }
        const o = ((PY0 + y) * W + PX0 + c) * 4, col = ramp((db10(p) + 72) / 72);
        rgba[o] = col[0]; rgba[o + 1] = col[1]; rgba[o + 2] = col[2]; rgba[o + 3] = 255;
      }
    }
  }
  for (const f of [20, 50, 90, 250, 500, 1000, 2500, 8000, 16000, 20000]) {
    const y = Math.round(yOf(f));
    dashH(PX0, PX0 + PW, y, [200, 210, 230]);
    rect(PX0 - 6, y, 6, 1, COL.muted);
    text(`${hz(f)}`, PX0 - 10, y - 5 + (f === 20000 ? -4 : f === 16000 ? 4 : 0), COL.muted, 10, 'r');
  }
  timeAxis(PY0, PY0 + PH);
  for (const v of m.vacuums) {
    rect(xOf(v.startSec), PY0 - 7, Math.max(2, xOf(v.endSec) - xOf(v.startSec)), 5, COL.cyan);
    rect(xOf(v.hitSec) - 1, PY0 - 9, 2, 9, COL.red);
  }
  // colorbar
  const cbX = PX0 + PW + 18;
  for (let y = 0; y < PH; y++) rect(cbX, PY0 + y, 16, 1, ramp(1 - y / (PH - 1)));
  for (let d = 0; d >= -72; d -= 12) {
    const y = PY0 + (-d / 72) * (PH - 1);
    rect(cbX + 16, y, 4, 1, COL.muted);
    text(`${d}`, cbX + 24, y - 5, COL.muted, 10);
  }
  text('DBFS', cbX - 2, PY0 - 21, COL.muted, 10);
  // side notes
  const nX = cbX + 70;
  const note = (label: string, value: string, ok: boolean | null, y: number): void => {
    text(label, nX, y, COL.muted, 10);
    text(value, nX, y + 15, ok === null ? COL.text : ok ? COL.green : COL.red, 15);
  };
  note('BELOW 350 HZ (MUD)', `${fmt(m.sub350Pct)}%`, m.sub350Pct < 65, PY0 + 4);
  note('BELOW 250 HZ', `${fmt(m.sub250Pct)}%`, check('spectral.sub250_pct').ok, PY0 + 50);
  note('AIR 8-20 KHZ', `${fmt(m.sharePct.air)}%`, check('spectral.air_pct').ok, PY0 + 96);
  note('CENTROID', `${m.centroidHz} HZ`, check('spectral.centroid_hz').ok, PY0 + 142);
  note('PRE-HIT VACUUMS', `${m.vacuumCount}`, m.vacuumCount >= T.minVacuums, PY0 + 188);
  text('CYAN BAR = VACUUM', nX, PY0 + 246, COL.cyan, 10);
  text('RED TICK = HIT', nX, PY0 + 262, COL.red, 10);
  text('MUD: BRIGHT < 350 HZ', nX, PY0 + 290, COL.muted, 10);
  text('AIR: SPARKLE > 8 KHZ', nX, PY0 + 306, COL.muted, 10);

  // ---- Panel B: loudness, crest, vacuums
  const bY = aY + aH + 8, bH = 300;
  const dynOk = check('dynamics.lra_lu').ok && check('dynamics.transient_crest_db').ok && check('dynamics.vacuum_count').ok;
  panel(12, bY, W - 24, bH, 'B  //  SHORT-TERM LOUDNESS (400 MS + 50 MS K-WEIGHTED), 5MS/50MS TRANSIENT CREST & PRE-IMPACT VACUUMS', dynOk);
  const lY0 = bY + 48, lH = 148, cY0 = lY0 + lH + 12, cH = 52;
  rect(PX0, lY0, PW, lH, COL.plot);
  rect(PX0, cY0, PW, cH, COL.plot);
  const dbY = (d: number): number => lY0 + lH * (clamp(d, -60, 0) / -60);
  for (let d = 0; d >= -60; d -= 12) {
    rect(PX0, Math.round(dbY(d)), PW, 1, COL.grid);
    text(`${d}`, PX0 - 10, dbY(d) - 5, COL.muted, 10, 'r');
  }
  text('LUFS', PX0 - 10, lY0 - 20, COL.muted, 10, 'r');
  for (const v of m.vacuums) rect(xOf(v.startSec), lY0, Math.max(2, xOf(v.endSec) - xOf(v.startSec)), cY0 + cH - lY0, COL.cyan, 0.35);
  const lufsAt = (t: number, win: number): number => {
    const a = clamp(Math.round((t - win / 2) * A.sr), 0, A.n), b = clamp(Math.round((t + win / 2) * A.sr), 0, A.n);
    return b > a ? -0.691 + db10(Math.max(1e-20, A.kPre[b] - A.kPre[a]) / (b - a)) : -Infinity;
  };
  if (Number.isFinite(m.integratedLufs)) {
    dashH(PX0, PX0 + PW, Math.round(dbY(m.integratedLufs)), COL.muted);
    text(`I ${fmt(m.integratedLufs)}`, PX0 + PW - 4, dbY(m.integratedLufs) - 15, COL.muted, 10, 'r');
  }
  for (const [win, col, th] of [[0.05, [70, 130, 180] as RGB, 1], [0.4, COL.amber, 2]] as const) {
    let prev = NaN;
    for (let c = 0; c < PW; c++) {
      const y = dbY(lufsAt(((c + 0.5) / PW) * m.durationSec, win));
      if (c) line(PX0 + c - 1, prev, PX0 + c, y, col, th);
      prev = y;
    }
  }
  // crest strip: per-column max of the 1 ms crest trace
  const crY = (d: number): number => cY0 + cH - (clamp(d, 0, 16) / 16) * cH;
  dashH(PX0, PX0 + PW, Math.round(crY(T.transientCrestDb)), COL.green);
  text('CREST DB', PX0 - 10, cY0 + 2, COL.muted, 10, 'r');
  text(`${T.transientCrestDb}`, PX0 - 10, crY(T.transientCrestDb) - 5, COL.green, 10, 'r');
  {
    const cells = A.crest.length;
    for (let c = 0; c < PW; c++) {
      const a = Math.floor((c / PW) * cells), b = Math.max(a + 1, Math.floor(((c + 1) / PW) * cells));
      let mx = NaN;
      for (let i = a; i < b && i < cells; i++) if (!(A.crest[i] <= mx)) mx = A.crest[i];
      if (Number.isFinite(mx)) rect(PX0 + c, crY(mx), 1, cY0 + cH - crY(mx), mx >= T.transientCrestDb ? COL.red : [96, 112, 140]);
    }
  }
  for (const v of m.vacuums) rect(xOf(v.hitSec) - 1, lY0, 2, lH, COL.red);
  timeAxis(cY0 + cH, cY0 + cH);
  text('400 MS', PX0 + 10, lY0 + 8, COL.amber, 10);
  text('50 MS', PX0 + 70, lY0 + 8, [110, 170, 220], 10);
  // readouts
  const rX = PX0 + PW + 30;
  const readout = (label: string, value: string, c: AcousticSightCheck, y: number): void => {
    badge(rX, y, c.ok, c.hard);
    text(label, rX + 56, y + 3, COL.muted, 10);
    text(value, rX + 56, y + 20, c.ok ? COL.text : c.hard ? COL.red : COL.amber, 15);
    text(`TARGET ${c.want.toUpperCase()}`, rX + 56, y + 41, COL.muted, 9);
  };
  readout('LRA (3 S, P95-P10)', `${fmt(m.lraLu)} LU`, check('dynamics.lra_lu'), lY0 - 2);
  readout('400 MS SPREAD', `${fmt(m.spread400Db)} DB`, check('dynamics.spread400_db'), lY0 + 58);
  readout('TOP TRANSIENT CREST', `${fmt(m.maxTransientCrestDb)} DB`, check('dynamics.transient_crest_db'), lY0 + 118);
  readout('PRE-HIT VACUUMS', `${m.vacuumCount}`, { ...check('dynamics.vacuum_count'), want: '>= 1, 60-200 MS' }, lY0 + 178);

  // ---- Panel C: band-split Side/Mid width
  const cPY = bY + bH + 8, cPH = H - cPY - 10, cW = 640;
  const smOk = check('stereo.sub_side_mid_db').ok && check('stereo.air_side_mid_db').ok;
  panel(12, cPY, cW, cPH, 'C  //  SIDE/MID WIDTH PER BAND  20LOG10(S/M)', smOk);
  {
    const gx0 = 76, gy0 = cPY + 46, gw = cW - 90, gh = cPH - 110, lo = -42, hi = 6;
    const vy = (d: number): number => gy0 + gh * ((hi - clamp(d, lo, hi)) / (hi - lo));
    rect(gx0, gy0, gw, gh, COL.plot);
    for (let d = 6; d >= lo; d -= 6) {
      rect(gx0, Math.round(vy(d)), gw, 1, d === 0 ? COL.muted : COL.grid);
      if (d < 6) text(`${d}`, gx0 - 8, vy(d) - 5, COL.muted, 10, 'r');
    }
    text('DB', gx0 - 8, gy0 - 16, COL.muted, 10, 'r');
    const bands: [string, string, number, 'mono' | 'wide' | null][] = [
      ['SUB', '20-90', m.sideMidDb.sub, 'mono'], ['LOW-MID', '90-350', m.sideMidDb.lowMid, null], ['MID', '350-2.5K', m.sideMidDb.mid, null],
      ['SNAP', '2.5-8K', m.sideMidDb.snap, null], ['AIR', '8-20K', m.sideMidDb.air, 'wide'],
    ];
    const slot = gw / bands.length;
    bands.forEach(([name, range, v, rule], i) => {
      const x = gx0 + i * slot;
      if (rule === 'mono') {
        rect(x + 4, vy(T.subSideMidMaxDb), slot - 8, vy(lo) - vy(T.subSideMidMaxDb), COL.green, 0.16);
        rect(x + 4, vy(hi), slot - 8, vy(-12) - vy(hi), COL.red, 0.16);
        dashH(x + 4, x + slot - 4, Math.round(vy(T.subSideMidMaxDb)), COL.green);
      } else if (rule === 'wide') {
        rect(x + 4, vy(hi), slot - 8, vy(T.airSideMidMinDb) - vy(hi), COL.green, 0.16);
        rect(x + 4, vy(-10), slot - 8, vy(lo) - vy(-10), COL.red, 0.16);
        dashH(x + 4, x + slot - 4, Math.round(vy(T.airSideMidMinDb)), COL.green);
      }
      const ok = rule === 'mono' ? v <= T.subSideMidMaxDb : rule === 'wide' ? v >= T.airSideMidMinDb : null;
      const col: RGB = ok === null ? COL.cyan : ok ? COL.green : COL.red;
      rect(x + slot * 0.28, vy(v), slot * 0.44, vy(lo) - vy(v), col);
      text(`${fmt(v)}`, x + slot / 2, vy(v) - 17, col, 12, 'c');
      text(name, x + slot / 2, gy0 + gh + 10, COL.text, 11, 'c');
      text(range, x + slot / 2, gy0 + gh + 26, COL.muted, 9, 'c');
      if (rule) text(rule === 'mono' ? '<= -24 MONO' : '>= -4 WIDE', x + slot / 2, gy0 + gh + 40, COL.muted, 9, 'c');
    });
    if (m.invertedWidth) text('INVERTED IMAGE: SUB WIDER THAN AIR', gx0 + gw / 2, cPY + 34, COL.red, 10, 'c');
  }

  // ---- Panel D: 5-band energy share + scorecard
  const dX = 12 + cW + 8, dW = W - dX - 12;
  panel(dX, cPY, dW, cPH, 'D  //  5-BAND ENERGY SHARE VS TARGET CURVE  +  SCORECARD', m.spectralPass);
  {
    const lx = dX + 16, bx = dX + 150, bw = 220, y0 = cPY + 50, rowH = 34;
    const rows: [string, string, number, readonly [number, number] | null, boolean | null][] = [
      ['<250', 'SUB+LOW', m.sub250Pct, [0, T.sub250MaxPct], check('spectral.sub250_pct').ok],
      ['SUB', '20-90 HZ', m.sharePct.sub, null, null],
      ['LOW', '90-250 HZ', m.sharePct.low, null, null],
      ['BODY', '250-2.5K', m.sharePct.body, T.bodyPct, check('spectral.body_pct').ok],
      ['SNAP', '2.5-8K', m.sharePct.snap, T.snapPct, check('spectral.snap_pct').ok],
      ['AIR', '8-20K', m.sharePct.air, T.airPct, check('spectral.air_pct').ok],
    ];
    text('0%', bx, y0 - 16, COL.muted, 9, 'c');
    text('50%', bx + bw / 2, y0 - 16, COL.muted, 9, 'c');
    text('100%', bx + bw, y0 - 16, COL.muted, 9, 'c');
    rows.forEach(([name, range, v, target, ok], i) => {
      const y = y0 + i * rowH;
      text(name, lx, y + 2, COL.text, 11);
      text(range, lx + 64, y + 3, COL.muted, 9);
      rect(bx, y, bw, 18, COL.plot);
      rect(bx + bw / 2, y, 1, 18, COL.grid);
      if (target) rect(bx + (bw * target[0]) / 100, y, Math.max(2, (bw * (target[1] - target[0])) / 100), 18, COL.green, 0.28);
      const col: RGB = ok === null ? COL.cyan : ok ? COL.green : COL.red;
      rect(bx, y + 4, Math.max(1, (bw * clamp(v, 0, 100)) / 100), 10, col);
      text(`${fmt(v)}%  ${fmt(db10(Math.max(v, 1e-6) / 100))} DB`, bx + bw + 10, y + 3, col, 11);
    });
    // scorecard
    const sx = dX + 515, sy = cPY + 40;
    text('SCORECARD', sx, sy, COL.muted, 10);
    const labels: Record<string, string> = {
      'spectral.sub250_pct': '<250 HZ SHARE', 'spectral.body_pct': 'BODY 250-2.5K', 'spectral.snap_pct': 'SNAP 2.5-8K', 'spectral.air_pct': 'AIR 8-20K',
      'spectral.centroid_hz': 'CENTROID', 'dynamics.lra_lu': 'LRA', 'dynamics.spread400_db': '400MS SPREAD', 'dynamics.transient_crest_db': 'CREST 5/50MS',
      'dynamics.vacuum_count': 'VACUUMS', 'stereo.sub_side_mid_db': 'SUB S/M', 'stereo.air_side_mid_db': 'AIR S/M',
    };
    const units: Record<string, string> = { spectral: '%', 'spectral.centroid_hz': ' HZ', 'dynamics.lra_lu': ' LU', 'dynamics.vacuum_count': '', dynamics: ' DB', stereo: ' DB' };
    m.checks.forEach((c, i) => {
      const y = sy + 14 + i * 19;
      badge(sx, y, c.ok, c.hard);
      text(labels[c.id] ?? c.id, sx + 56, y + 3.5, COL.text, 10);
      const unit = units[c.id] ?? units[c.id.split('.')[0]];
      text(`${c.id === 'spectral.centroid_hz' || c.id === 'dynamics.vacuum_count' ? c.value : fmt(c.value)}${unit}`, sx + 245, y + 3.5, c.ok ? COL.text : c.hard ? COL.red : COL.amber, 10, 'r');
      text(c.want.toUpperCase().replace(' (60-200 MS GAP BEFORE A HIT)', '').replace(' OR ', '|'), sx + 256, y + 4, COL.muted, 9);
    });
  }

  const png = encodePng(W, H, rgba);
  return { width: W, height: H, png, report: { ...m, pngBytes: png.length, sha256: sha256Hex(png) } };
}

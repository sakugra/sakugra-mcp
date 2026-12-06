/**
 * Multi-Bus Cinema Foley Mixer, Sidechain Ducker & `-14.0 LUFS` / `-1.0 dBTP` Master (`cinemaMixer.ts`).
 *
 * Browser-safe and deterministic (detMath only): ITU-R BS.1770-4 K-weighted gated loudness, a 4x oversampled
 * polyphase true-peak meter, and a 4x oversampled look-ahead true-peak limiter.
 */
import {
  PI,
  clamp,
  cos,
  exp,
  log,
  pow,
  sin,
  tan,
  type AcousticSpace,
  type FoleyCueSpec,
  type TimeWarpPoint,
} from '@sakugra/contracts';
import { applyStereoSpaceReverb } from './convolutionReverb.ts';
import { FOLEY_SAMPLE_RATE, synthesizeFoleyCueWithBank, type FoleyStemBank } from './foleySynth.ts';

export interface MasteredCinemaAudio {
  sampleRate: number;
  durationSec: number;
  left: Float32Array;
  right: Float32Array;
  wavBytes: Uint8Array;
  integratedLufs: number;
  truePeakDbTp: number;
  cuesRendered: number;
  reversedCues: number;
}

const LN10 = 2.302585092994046;
const log10 = (x: number): number => log(x) / LN10;
const dbToLin = (db: number): number => pow(10, db / 20);
const round2 = (x: number): number => Math.round(x * 100) / 100;

/** `[b0, b1, b2, a1, a2]` with `a0 = 1`. */
type Biquad = readonly [number, number, number, number, number];

/** BS.1770-4 K-weighting: stage 1 pre-filter (high shelf) + stage 2 RLB high-pass. */
function kWeightingBiquads(sr: number): readonly [Biquad, Biquad] {
  if (sr === 48000) {
    return [
      [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585],
      [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621],
    ];
  }
  // Other rates: bilinear transform (pre-warped) of the analog prototypes that reproduce the 48 kHz table.
  let K = tan((PI * 1681.974450955533) / sr);
  const Q1 = 0.7071752369554196;
  const Vh = pow(10, 3.999843853973347 / 20);
  const Vb = pow(Vh, 0.4996667741545416);
  let a0 = 1 + K / Q1 + K * K;
  const pre: Biquad = [(Vh + (Vb * K) / Q1 + K * K) / a0, (2 * (K * K - Vh)) / a0, (Vh - (Vb * K) / Q1 + K * K) / a0, (2 * (K * K - 1)) / a0, (1 - K / Q1 + K * K) / a0];
  K = tan((PI * 38.13547087602444) / sr);
  const Q2 = 0.5003270373238773;
  a0 = 1 + K / Q2 + K * K;
  const rlb: Biquad = [1, -2, 1, (2 * (K * K - 1)) / a0, (1 - K / Q2 + K * K) / a0];
  return [pre, rlb];
}

/** Adds the K-weighted squared samples of `x[0..n)` into 100 ms segment buckets `segE`. */
function addKWeightedSegmentEnergy(x: Float32Array, n: number, sr: number, seg: number, segE: Float64Array): void {
  const [p, r] = kWeightingBiquads(sr);
  let s1 = 0, s2 = 0, t1 = 0, t2 = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i];
    const y1 = p[0] * v + s1;
    s1 = p[1] * v - p[3] * y1 + s2;
    s2 = p[2] * v - p[4] * y1;
    const y2 = r[0] * y1 + t1;
    t1 = r[1] * y1 - r[3] * y2 + t2;
    t2 = r[2] * y1 - r[4] * y2;
    const k = Math.floor(i / seg);
    if (k < segE.length) segE[k] += y2 * y2;
  }
}

/**
 * ITU-R BS.1770-4 integrated loudness (LUFS) of a stereo signal: K-weighting, 400 ms blocks with 75 % overlap,
 * -70 LUFS absolute gate, -10 LU relative gate. Returns -70 when no block passes the absolute gate.
 */
export function measureIntegratedLufs(left: Float32Array, right: Float32Array, sampleRate = FOLEY_SAMPLE_RATE): number {
  const n = Math.min(left.length, right.length);
  const seg = Math.max(1, Math.round(sampleRate * 0.1));
  const segE = new Float64Array(Math.floor(n / seg));
  addKWeightedSegmentEnergy(left, n, sampleRate, seg, segE);
  addKWeightedSegmentEnergy(right, n, sampleRate, seg, segE);
  const blocks: number[] = [];
  for (let s = 0; s + 4 <= segE.length; s++) {
    const z = (segE[s] + segE[s + 1] + segE[s + 2] + segE[s + 3]) / (4 * seg);
    if (z > 0 && -0.691 + 10 * log10(z) > -70) blocks.push(z);
  }
  if (blocks.length === 0) return -70;
  const mean = (a: number[]): number => a.reduce((acc, v) => acc + v, 0) / a.length;
  const relGate = mean(blocks) * 0.1; // -10 LU
  return round2(-0.691 + 10 * log10(mean(blocks.filter((z) => z > relGate))));
}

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

// 4x polyphase FIR interpolator (BS.1770-4 Annex 2 structure), 2 * TP_TAPS taps per phase, phases at n + 1/4,
// 1/2, 3/4 (phase 0 = the sample itself). Kaiser beta 9 windowed sinc. Cutoff is 1.0, not libswresample's 0.97:
// at 0.97 the limiter missed near-Nyquist transient energy and real foley mixes metered -1.05 here but -0.8 dBTP
// in ffmpeg ebur128 (wave-1 bench); at 1.0 ffmpeg reads -1.1. Annex 2's example coefficients sit on a 1/8-offset
// grid that under-reads an fs/4 45deg peak by 0.17 dB.
const TP_TAPS = 16;
const TP_CUTOFF = 1.0;
const TP_PHASES: readonly Float64Array[] = [1, 2, 3].map((p) => {
  const h = Float64Array.from({ length: 2 * TP_TAPS }, (_, j) => {
    const x = j - TP_TAPS + 1 - p / 4;
    const w = x / TP_TAPS;
    return (sin(PI * x * TP_CUTOFF) / (PI * x * TP_CUTOFF)) * besselI0(9 * Math.sqrt(Math.max(0, 1 - w * w)));
  });
  const sum = h.reduce((a, v) => a + v, 0);
  return h.map((v) => v / sum);
});

/**
 * Per-sample max of `|x|` over every channel at the sample and its three 4x interpolated neighbours after it.
 * Past either end the signal is mirrored about the end sample, as libswresample pads, so a file that starts or
 * stops hard meters the same here and in ffmpeg.
 */
function interSamplePeaks(chs: readonly Float32Array[], n: number): Float32Array {
  const pk = new Float32Array(n);
  const mirror = (m: number): number => (m < 0 ? Math.min(n - 1, -m) : m >= n ? Math.max(0, 2 * (n - 1) - m) : m);
  for (const x of chs) {
    for (let i = 0; i < n; i++) {
      let m = Math.abs(x[i]);
      const base = i - TP_TAPS + 1;
      const interior = base >= 0 && base + 2 * TP_TAPS <= n;
      for (const h of TP_PHASES) {
        let v = 0;
        if (interior) for (let j = 0; j < 2 * TP_TAPS; j++) v += x[base + j] * h[j];
        else for (let j = 0; j < 2 * TP_TAPS; j++) v += x[mirror(base + j)] * h[j];
        if (v > m) m = v;
        else if (-v > m) m = -v;
      }
      if (m > pk[i]) pk[i] = m;
    }
  }
  return pk;
}

/** 4x oversampled true peak (dBTP) of a stereo signal. */
export function measureTruePeakDbTp(left: Float32Array, right: Float32Array): number {
  const pk = interSamplePeaks([left, right], Math.min(left.length, right.length));
  let peak = 1e-9;
  for (let i = 0; i < pk.length; i++) if (pk[i] > peak) peak = pk[i];
  return round2(20 * log10(peak));
}

/** min of `a` over `[o - back, o + fwd]` for every `o` (monotone deque). */
function slidingMin(a: Float32Array, back: number, fwd: number): Float32Array {
  const n = a.length;
  const out = new Float32Array(n);
  const dq = new Int32Array(n);
  let h = 0, t = 0;
  for (let i = 0; i < n + fwd; i++) {
    if (i < n) {
      while (t > h && a[dq[t - 1]] >= a[i]) t--;
      dq[t++] = i;
    }
    const o = i - fwd;
    if (o < 0) continue;
    while (dq[h] < o - back) h++;
    out[o] = a[dq[h]];
  }
  return out;
}

/** Internal target below the ceiling, covering meter-to-meter interpolation differences. */
const TP_MARGIN_DB = 0.05;

/**
 * 4x oversampled look-ahead true-peak limiter: delivered true peak (this module's meter) <= `ceilingDbTp`
 * minus a 0.05 dB margin (`-1.05 dBTP` at the default `-1.0`). Gain needed by each inter-sample peak is held
 * 40 ms over the interpolator's support and smoothed over a 1.5 ms look-ahead.
 */
export function truePeakLimit(
  left: Float32Array,
  right: Float32Array,
  ceilingDbTp = -1.0,
  sampleRate = FOLEY_SAMPLE_RATE,
): { left: Float32Array; right: Float32Array } {
  const n = Math.min(left.length, right.length);
  const c = dbToLin(ceilingDbTp - TP_MARGIN_DB);
  const la = Math.max(1, Math.round(0.0015 * sampleRate));
  const hold = Math.max(TP_TAPS + la, Math.round(0.04 * sampleRate));
  let L = left.slice(0, n);
  let R = right.slice(0, n);
  // Gain varies across the FIR support, so re-check; a few passes converge.
  for (let pass = 0; pass < 4; pass++) {
    const pk = interSamplePeaks([L, R], n);
    const need = new Float32Array(n).fill(1);
    let over = false;
    for (let i = 0; i < n; i++) {
      if (pk[i] > c) {
        need[i] = c / pk[i];
        over = true;
      }
    }
    if (!over) return { left: L, right: R };
    // Every sample in peak i's FIR support gets gain <= need[i]: min over [o - hold, o + la + TAPS], then a
    // moving average over [o - la, o + la] (an average of values that are all <= need[i]).
    const g1 = slidingMin(need, hold, la + TP_TAPS);
    const prefix = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + g1[i];
    const nextL = new Float32Array(n);
    const nextR = new Float32Array(n);
    for (let o = 0; o < n; o++) {
      const a = Math.max(0, o - la);
      const b = Math.min(n, o + la + 1);
      const g = (prefix[b] - prefix[a]) / (b - a);
      nextL[o] = L[o] * g;
      nextR[o] = R[o] * g;
    }
    L = nextL;
    R = nextR;
  }
  // Guarantee: whatever the passes left over gets a final static trim.
  let peak = 0;
  const pk = interSamplePeaks([L, R], n);
  for (let i = 0; i < n; i++) if (pk[i] > peak) peak = pk[i];
  if (peak > c) {
    const g = c / peak;
    L = L.map((v) => v * g);
    R = R.map((v) => v * g);
  }
  return { left: L, right: R };
}

/** Gain to `targetLufs` through the true-peak limiter, re-solving the gain until loudness lands within 0.02 LU. */
function normalizeAndLimit(
  mixL: Float32Array,
  mixR: Float32Array,
  sr: number,
  targetLufs: number,
  ceilingDbTp: number,
): { left: Float32Array; right: Float32Array } {
  const raw = measureIntegratedLufs(mixL, mixR, sr);
  if (raw <= -70) return truePeakLimit(mixL, mixR, ceilingDbTp, sr);
  let gainDb = clamp(targetLufs - raw, -40, 40);
  let prevGain = 0;
  let prevLufs = raw;
  let out = { left: mixL, right: mixR };
  for (let it = 0; it < 12; it++) {
    const g = dbToLin(gainDb);
    out = truePeakLimit(mixL.map((v) => v * g), mixR.map((v) => v * g), ceilingDbTp, sr);
    const lufs = measureIntegratedLufs(out.left, out.right, sr);
    const err = targetLufs - lufs;
    if (Math.abs(err) <= 0.02) break;
    // Secant step: the limiter makes loudness grow slower than gain.
    const slope = gainDb === prevGain ? 1 : clamp((lufs - prevLufs) / (gainDb - prevGain), 0.1, 1);
    prevGain = gainDb;
    prevLufs = lufs;
    const next = clamp(gainDb + err / slope, -40, 40);
    if (next === gainDb) break;
    gainDb = next;
  }
  return out;
}

export function encodeStereoWav16AtRate(left: Float32Array, right: Float32Array, sampleRate = FOLEY_SAMPLE_RATE): Uint8Array {
  const frames = Math.min(left.length, right.length);
  const out = new Uint8Array(44 + frames * 4);
  const v = new DataView(out.buffer);
  out.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
  v.setUint32(4, 36 + frames * 4, true);
  out.set([0x57, 0x41, 0x56, 0x45, 0x66, 0x6d, 0x74, 0x20], 8); // "WAVEfmt "
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 2, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 4, true);
  v.setUint16(32, 4, true);
  v.setUint16(34, 16, true);
  out.set([0x64, 0x61, 0x74, 0x61], 36); // data
  v.setUint32(40, frames * 4, true);
  for (let i = 0; i < frames; i++) {
    const sL = Math.max(-1, Math.min(1, left[i]));
    const sR = Math.max(-1, Math.min(1, right[i]));
    v.setInt16(44 + i * 4, Math.round(sL * 32767), true);
    v.setInt16(44 + i * 4 + 2, Math.round(sR * 32767), true);
  }
  return out;
}

/**
 * Synthesized dark Reese sub-bass + kick pulse bed. Explicit opt-in only: nothing injects it into a mix any more.
 * Everything here sits at or near the sub, so it is strictly mono (left and right are the same samples).
 */
export function synthesizeDarkReesePulseBed(durationSec: number, bpm: number, sampleRate: number): { left: Float32Array; right: Float32Array } {
  const n = Math.max(1, Math.floor(durationSec * sampleRate));
  const left = new Float32Array(n);
  const beatSec = 60 / Math.max(40, bpm);
  const f0 = 55.0;
  let kickPhase = 0;
  let prevBeat = -1;
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const beat = Math.floor(t / beatSec);
    const beatT = t - beat * beatSec;
    if (beat !== prevBeat) {
      kickPhase = 0;
      prevBeat = beat;
    }
    const reese = 0.45 * sin(2 * PI * f0 * t) + 0.14 * sin(2 * PI * (f0 * 1.006) * t) + 0.14 * sin(2 * PI * (f0 * 0.994) * t) + 0.14 * sin(2 * PI * f0 * 2 * t);
    const kick = exp(-(beatT / beatSec) * 11) * sin(kickPhase) * 0.55;
    kickPhase += (2 * PI * (108 * exp(-(beatT / beatSec) * 7) + 44)) / sampleRate;
    left[i] = (reese * 0.42 + kick) * 0.48;
  }
  return { left, right: left.slice() };
}

/** A cue list to mix and master without a full `CinemaSceneDoc`. */
export interface CinemaAudioDoc {
  cues: readonly FoleyCueSpec[];
  durationSec: number;
  /** Default `FOLEY_SAMPLE_RATE` (48 kHz). */
  sampleRate?: number;
  timeWarp?: readonly TimeWarpPoint[];
  /** Missing bed is silence; no music is substituted. */
  musicBed?: { left: Float32Array; right: Float32Array } | null;
  /** Default -14.0 LUFS. */
  targetLufs?: number;
  /** Default -1.0 dBTP. */
  ceilingDbTp?: number;
  /** Decoded stems; kinds missing here render their physical layer only. */
  stemBank?: FoleyStemBank;
  /** Space for cues without their own `space`; default `blasted_rock_tunnel`. */
  acousticSpace?: AcousticSpace;
  voiceoverMono?: Float32Array | null;
  /** Lift the +-300 cent stem pitch cap (Law S4); off by default. */
  unsafeAllowWidePitchShift?: boolean;
}

/**
 * Render all cues + acoustic-space convolution reverb + music/voiceover sidechain ducking, then master to
 * `targetLufs` through the true-peak limiter.
 */
export function masterCueList(doc: CinemaAudioDoc): MasteredCinemaAudio {
  const sr = doc.sampleRate ?? FOLEY_SAMPLE_RATE;
  const totalSamples = Math.max(1024, Math.floor(doc.durationSec * sr));
  const targetLufs = doc.targetLufs ?? -14.0;
  const ceilingDbTp = doc.ceilingDbTp ?? -1.0;
  const defaultSpace: AcousticSpace = doc.acousticSpace ?? 'blasted_rock_tunnel';
  const bed = doc.musicBed;

  // Group foley cues by acoustic space so each space runs one clean FFT convolution pass!
  const spaceBuffers = new Map<AcousticSpace, { left: Float32Array; right: Float32Array }>();
  const rrCounters = new Map<string, number>();
  let reversedCues = 0;

  for (const cue of doc.cues) {
    const space = cue.space ?? defaultSpace;
    let bus = spaceBuffers.get(space);
    if (!bus) {
      bus = { left: new Float32Array(totalSamples), right: new Float32Array(totalSamples) };
      spaceBuffers.set(space, bus);
    }
    const rr = rrCounters.get(cue.kind) ?? 0;
    rrCounters.set(cue.kind, rr + 1);

    const rendered = synthesizeFoleyCueWithBank(cue, rr, {
      stemBank: doc.stemBank,
      timeWarp: doc.timeWarp,
      sampleRate: sr,
      unsafeAllowWidePitchShift: doc.unsafeAllowWidePitchShift,
    });
    if (rendered.reversed) reversedCues++;

    const linGain = dbToLin(cue.gainDb);
    // Constant-power stereo panner (-1 .. +1)
    const panAngle = ((clamp(cue.pan, -1, 1) + 1) * 0.25) * PI;
    const gainL = cos(panAngle) * linGain;
    const gainR = sin(panAngle) * linGain;

    const startIdx = Math.max(0, Math.floor(cue.startSec * sr));
    const maxCopy = Math.min(rendered.samples.length, totalSamples - startIdx);
    for (let i = 0; i < maxCopy; i++) {
      const s = rendered.samples[i];
      bus.left[startIdx + i] += s * gainL;
      bus.right[startIdx + i] += s * gainR;
    }
  }

  const foleyL = new Float32Array(totalSamples);
  const foleyR = new Float32Array(totalSamples);
  for (const [space, bus] of spaceBuffers) {
    const rev = applyStereoSpaceReverb(bus.left, bus.right, space, undefined, sr);
    for (let i = 0; i < totalSamples; i++) {
      foleyL[i] += rev.left[i];
      foleyR[i] += rev.right[i];
    }
  }

  // Optional voiceover sidechain ducking (-4.5 dB on music + foley when VO envelope is active)
  const mixL = new Float32Array(totalSamples);
  const mixR = new Float32Array(totalSamples);
  const vo = doc.voiceoverMono;
  let voEnv = 0;
  const atk = 1 - exp(-1 / (0.015 * sr));
  const rel = 1 - exp(-1 / (0.18 * sr));

  for (let i = 0; i < totalSamples; i++) {
    const v = vo && i < vo.length ? vo[i] : 0;
    const absVo = Math.abs(v);
    voEnv += (absVo - voEnv) * (absVo > voEnv ? atk : rel);
    const duck = voEnv > 0.03 ? Math.max(0.58, 1 - voEnv * 1.4) : 1.0;

    const bL = bed && i < bed.left.length ? bed.left[i] : 0;
    const bR = bed && i < bed.right.length ? bed.right[i] : 0;
    mixL[i] = (bL + foleyL[i]) * duck + v;
    mixR[i] = (bR + foleyR[i]) * duck + v;
  }

  const out = normalizeAndLimit(mixL, mixR, sr, targetLufs, ceilingDbTp);
  return {
    sampleRate: sr,
    durationSec: doc.durationSec,
    left: out.left,
    right: out.right,
    wavBytes: encodeStereoWav16AtRate(out.left, out.right, sr),
    integratedLufs: measureIntegratedLufs(out.left, out.right, sr),
    truePeakDbTp: measureTruePeakDbTp(out.left, out.right),
    cuesRendered: doc.cues.length,
    reversedCues,
  };
}

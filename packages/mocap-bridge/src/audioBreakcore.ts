/**
 * Pure-TS Breakcore audio synthesizer, biquad band-splitter, 60fps envelope follower &
 * 55ms Amen transient detector. Replaces `breakcore-studio/backend/audio_breakcore.py`
 * (`numpy` + `scipy.signal` + `scipy.ndimage`) with 100% deterministic TypeScript that runs
 * identically in Node and in browser Web Workers.
 */
import { AudioAnalysisSpec, TAU, Xoshiro128, assertValid, cos, exp, sin } from '@sakugra/contracts';

export interface BiquadCoeffs {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

/** Robert Bristow-Johnson 2nd-order Butterworth bandpass biquad between `fLowHz` and `fHighHz`. */
export function designBandpassBiquad(fLowHz: number, fHighHz: number, sampleRate: number): BiquadCoeffs {
  const f0 = Math.sqrt(fLowHz * fHighHz);
  const bw = Math.max(1, fHighHz - fLowHz);
  const q = Math.max(0.25, f0 / bw);
  const w0 = (TAU * f0) / sampleRate;
  const cw = cos(w0);
  const sw = sin(w0);
  const alpha = sw / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: alpha / a0,
    b1: 0,
    b2: -alpha / a0,
    a1: (-2 * cw) / a0,
    a2: (1 - alpha) / a0,
  };
}

/** 2nd-order Butterworth highpass biquad at `cutoffHz`. */
export function designHighpassBiquad(cutoffHz: number, sampleRate: number): BiquadCoeffs {
  const w0 = (TAU * cutoffHz) / sampleRate;
  const cw = cos(w0);
  const sw = sin(w0);
  const alpha = sw / Math.SQRT2;
  const a0 = 1 + alpha;
  const half = (1 + cw) * 0.5;
  return {
    b0: half / a0,
    b1: -(1 + cw) / a0,
    b2: half / a0,
    a1: (-2 * cw) / a0,
    a2: (1 - alpha) / a0,
  };
}

/** Apply a biquad filter in-place or into a new Float32Array (Direct Form II Transposed). */
export function applyBiquad(input: Float32Array, c: BiquadCoeffs): Float32Array {
  const out = new Float32Array(input.length);
  let z1 = 0, z2 = 0;
  const { b0, b1, b2, a1, a2 } = c;
  for (let i = 0; i < input.length; i++) {
    const x = input[i];
    const y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    out[i] = y;
  }
  return out;
}

function softTanh(x: number): number {
  if (x > 9) return 1;
  if (x < -9) return -1;
  const e2 = exp(2 * x);
  return (e2 - 1) / (e2 + 1);
}

function percentile(arr: Float32Array, p01: number): number {
  if (arr.length === 0) return 0;
  const copy = Float32Array.from(arr).sort();
  const idx = Math.min(copy.length - 1, Math.max(0, Math.floor(p01 * (copy.length - 1))));
  return copy[idx];
}

function uniformFilter1d(arr: Float32Array, windowSize: number): Float32Array {
  const w = Math.max(1, Math.floor(windowSize));
  if (w <= 1 || arr.length === 0) return arr.slice();
  const n = arr.length;
  const out = new Float32Array(n);
  const half = w >> 1;
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + arr[i];
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - half);
    const b = Math.min(n, a + w);
    out[i] = (prefix[b] - prefix[a]) / Math.max(1, b - a);
  }
  return out;
}

/** Pitch-drop laws (Hz at seconds since onset) of the drum/impact bodies: all positive and monotonically falling. */
export const BREAKCORE_DROP_HZ = {
  kick: (t: number): number => 150 * exp(-t * 26) + 46,
  snare: (t: number, pitch = 230): number => pitch * exp(-t * 12),
  boom: (t: number): number => 95 * exp(-t * 8) + 38,
} as const;

/** Tape wow of the pads: frequency multiplier at absolute time `t` (+-4.3 cents, never accumulating). */
export function breakcorePadWow(t: number): number {
  return 1 + 0.0025 * sin(TAU * 0.85 * t);
}

/**
 * Deterministically synthesize the 196 BPM 3-act Atmospheric Breakcore starter track
 * (`0..4.2s` detuned tape pad + `1.48s` vessel shatter crash, `4.2..10.2s` 196 BPM chopped Amen
 * breaks + Reese sub, `10.2..16.2s` Sanctuary pad + crystalline bells).
 */
export function synthesizeStarterBreakcoreStereo(durationSec = 16.2, sr = 44100, seedOrOpts: number | { seed?: number; bpm?: number } = 196): { left: Float32Array; right: Float32Array; mono: Float32Array; sampleRate: number } {
  const { seed = 196, bpm = 196.0 } = typeof seedOrOpts === 'number' ? { seed: seedOrOpts } : seedOrOpts;
  const n = Math.max(1, Math.floor(durationSec * sr));
  const mixL = new Float64Array(n);
  const mixR = new Float64Array(n);
  const rng = new Xoshiro128(seed);

  const gauss = (): number => {
    const u1 = Math.max(1e-7, rng.nextFloat());
    const u2 = rng.nextFloat();
    return Math.sqrt(-2 * Math.log(u1)) * cos(TAU * u2);
  };

  // 1. Lush detuned atmospheric breakcore chords (Fm9 -> Dbmaj7 -> Bbm7 -> C7sus4)
  const chords: [number, number, number[]][] = [
    [0.0, 4.2, [174.61, 207.65, 261.63, 311.13, 392.0]],
    [4.2, 7.2, [138.59, 174.61, 207.65, 261.63]],
    [7.2, 10.2, [116.54, 174.61, 207.65, 277.18]],
    [10.2, durationSec, [138.59, 207.65, 261.63, 311.13, 415.3]],
  ];
  for (const [t0, t1, freqs] of chords) {
    if (t0 >= durationSec) continue;
    const endSec = Math.min(durationSec, t1);
    const i0 = Math.floor(t0 * sr);
    const i1 = Math.min(n, Math.floor(endSec * sr));
    const amp = t0 >= 4.2 && t0 < 10.2 ? 0.14 : 0.24;
    const scale = (amp * 2.2) / freqs.length;
    // Integrated phase per partial: scaling the elapsed phase by wow(t) adds f * elapsed * wow'(t) (+-137 cents after 6 s).
    const phase = new Float64Array(freqs.length);
    for (let i = i0; i < i1; i++) {
      const t = i / sr;
      const segT = t - t0;
      const env = Math.min(1, segT / 0.25) * Math.min(1, (endSec - t) / 0.3);
      const wow = breakcorePadWow(t);
      let l = 0, r = 0;
      for (let k = 0; k < freqs.length; k++) {
        const basePhase = phase[k];
        phase[k] += (TAU * freqs[k] * wow) / sr;
        const s1 = sin(basePhase * 0.997 + k);
        const s2 = sin(basePhase * 1.003 - k);
        l += s1 * 0.7 + s2 * 0.3;
        r += s2 * 0.7 + s1 * 0.3;
      }
      mixL[i] += env * scale * l;
      mixR[i] += env * scale * r;
    }
  }

  // 2. 1.48s Vessel Shatter Crash + Sub Impact
  const impIdx = Math.floor(1.48 * sr);
  if (impIdx < n) {
    const impLen = Math.min(Math.floor(0.85 * sr), n - impIdx);
    let boomPhase = 0;
    for (let j = 0; j < impLen; j++) {
      const it = j / sr;
      const crash = gauss() * exp(-it * 6.5) * 0.55;
      const boom = sin(boomPhase) * exp(-it * 4.2) * 0.65;
      boomPhase += (TAU * BREAKCORE_DROP_HZ.boom(it)) / sr;
      mixL[impIdx + j] += crash + boom;
      mixR[impIdx + j] += crash * 0.92 + boom;
    }
  }

  // 3. 196 BPM Chopped Breakcore Amen Drums (4.2s .. 10.2s)
  const sixteenth = 60.0 / bpm / 4.0;
  const hpCoeffs = designHighpassBiquad(5500, sr);
  let stepT = 4.2;
  let stepNum = 0;
  while (stepT < Math.min(durationSec - 0.05, 10.15)) {
    const s = stepNum % 16;
    const bar = Math.floor(stepNum / 16) % 4;
    const i0 = Math.floor(stepT * sr);

    if ((s === 0 || s === 2 || s === 10) && !(bar === 3 && s >= 8)) {
      const kl = Math.min(Math.floor(0.14 * sr), n - i0);
      let kickPhase = 0;
      for (let j = 0; j < kl; j++) {
        const kt = j / sr;
        const kick = softTanh(sin(kickPhase) * 2.2) * exp(-kt * 14) * 0.62;
        kickPhase += (TAU * BREAKCORE_DROP_HZ.kick(kt)) / sr;
        mixL[i0 + j] += kick;
        mixR[i0 + j] += kick;
      }
    }

    const isRoll = ((bar === 1 || bar === 3) && s >= 12) || s === 4 || s === 12 || s === 15;
    const subHits = bar === 3 && s >= 13 ? 2 : 1;
    if (isRoll) {
      for (let sh = 0; sh < subHits; sh++) {
        const si = i0 + Math.floor(sh * sixteenth * 0.5 * sr);
        const sl = Math.min(Math.floor(0.09 * sr), n - si);
        const pitch = 230 * (1 + 0.12 * sh + (bar === 3 ? 0.18 : 0));
        const pan = sh % 2 === 0 ? 0.85 : 1.15;
        let snarePhase = 0;
        for (let j = 0; j < sl; j++) {
          const st = j / sr;
          const body = sin(snarePhase) * exp(-st * 22) * 0.42;
          snarePhase += (TAU * BREAKCORE_DROP_HZ.snare(st, pitch)) / sr;
          const snap = gauss() * exp(-st * 28) * 0.48;
          mixL[si + j] += (body + snap) * pan;
          mixR[si + j] += (body + snap) * (2 - pan);
        }
      }
    }

    const hl = Math.min(Math.floor(0.045 * sr), n - i0);
    if (hl > 0) {
      const rawHat = new Float32Array(hl);
      for (let j = 0; j < hl; j++) {
        const ht = j / sr;
        rawHat[j] = gauss() * exp(-ht * 65) * 0.16;
      }
      const hat = applyBiquad(rawHat, hpCoeffs);
      for (let j = 0; j < hl; j++) {
        mixL[i0 + j] += hat[j];
        mixR[i0 + j] += hat[j] * 0.9;
      }
    }

    stepT += sixteenth;
    stepNum++;
  }

  // 4. Distorted Reese Sub (4.2..10.2s) + Sanctuary Warm Sub & Bells (10.2..end)
  const s2A = Math.min(n, Math.floor(4.2 * sr));
  const s2B = Math.min(n, Math.floor(10.2 * sr));
  for (let i = s2A; i < s2B; i++) {
    const t = i / sr;
    const reese = softTanh((sin(TAU * 43.65 * t) + sin(TAU * 44.1 * t)) * 1.8) * 0.26;
    mixL[i] += reese;
    mixR[i] += reese;
  }

  const s3A = Math.min(n, Math.floor(10.2 * sr));
  for (let i = s3A; i < n; i++) {
    const t = i / sr;
    const warm = sin(TAU * 55.0 * t) * 0.24 * Math.min(1, (durationSec - t) / 0.8);
    mixL[i] += warm;
    mixR[i] += warm;
  }

  const arpFreqs = [523.25, 622.25, 783.99, 932.33, 1046.5, 783.99];
  let arpT = 10.35;
  let arpIdx = 0;
  while (arpT < durationSec - 0.3) {
    const ai = Math.floor(arpT * sr);
    const al = Math.min(Math.floor(0.28 * sr), n - ai);
    const f = arpFreqs[arpIdx % arpFreqs.length];
    const panL = arpIdx % 2 ? 0.6 : 1.2;
    const panR = arpIdx % 2 ? 1.2 : 0.6;
    for (let j = 0; j < al; j++) {
      const att = j / sr;
      const bell = sin(TAU * f * att) * exp(-att * 9.5) * 0.14;
      mixL[ai + j] += bell * panL;
      mixR[ai + j] += bell * panR;
    }
    arpT += sixteenth * 2.0;
    arpIdx++;
  }

  const left = new Float32Array(n);
  const right = new Float32Array(n);
  const mono = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const l = softTanh(mixL[i] * 1.15) * 0.92;
    const r = softTanh(mixR[i] * 1.15) * 0.92;
    left[i] = l;
    right[i] = r;
    mono[i] = 0.5 * (l + r);
  }
  return { left, right, mono, sampleRate: sr };
}

/** Encode stereo Float32 [-1..1] buffers into standard 16-bit PCM RIFF WAV bytes. */
export function encodeStereoWav16(left: Float32Array, right: Float32Array, sampleRate = 44100): Uint8Array {
  const n = Math.min(left.length, right.length);
  const dataBytes = n * 4;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeAscii = (off: number, s: string): void => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 2, true); // stereo
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataBytes, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const sl = Math.max(-32768, Math.min(32767, Math.round(left[i] * 32767)));
    const sr = Math.max(-32768, Math.min(32767, Math.round(right[i] * 32767)));
    view.setInt16(off, sl, true);
    view.setInt16(off + 2, sr, true);
    off += 4;
  }
  return new Uint8Array(buf);
}

/**
 * Analyze mono Float32 PCM samples into DAW waveform peaks, 60fps `sub` / `snare` / `pad`
 * modulation envelopes, and sample-accurate 55ms Amen transient snap markers (`AudioAnalysisSpec`).
 * `thresholdRatio` is the minimum normalised snare flux for a transient (default 0.3);
 * `percentile` is the flux quantile that normalises it to 1 (default 0.985).
 */
export function analyzeBreakcorePcm(mono: Float32Array, sampleRate = 44100, fps = 60, waveformHz = 160, { thresholdRatio = 0.3, percentile: fluxPercentile = 0.985 }: { thresholdRatio?: number; percentile?: number } = {}): AudioAnalysisSpec {
  if (mono.length < Math.floor(sampleRate / 10)) {
    const minimal: AudioAnalysisSpec = {
      duration: 0.1,
      waveformHz,
      waveform: [0],
      envelopes: { fps, sub: [0], snare: [0], pad: [0] },
      transients: [],
    };
    assertValid(AudioAnalysisSpec, minimal, 'AudioAnalysisSpec');
    return minimal;
  }

  const duration = Math.round((mono.length / sampleRate) * 10000) / 10000;
  const wfHop = Math.max(1, Math.floor(sampleRate / waveformHz));
  const nWf = Math.max(1, Math.floor(mono.length / wfHop));
  const waveform: number[] = [];
  for (let i = 0; i < nWf; i++) {
    let pk = 0;
    const base = i * wfHop;
    for (let j = 0; j < wfHop; j++) {
      const a = Math.abs(mono[base + j]);
      if (a > pk) pk = a;
    }
    waveform.push(Math.min(2, Math.round(pk * 10000) / 10000));
  }

  const subSig = applyBiquad(mono, designBandpassBiquad(35, 130, sampleRate));
  const snrSig = applyBiquad(mono, designBandpassBiquad(200, 5200, sampleRate));

  const envHop = Math.max(1, Math.floor(sampleRate / fps));
  const nEnv = Math.max(1, Math.ceil(mono.length / envHop));
  const subRms = new Float32Array(nEnv);
  const snrRms = new Float32Array(nEnv);
  const totRms = new Float32Array(nEnv);

  for (let i = 0; i < nEnv; i++) {
    const s0 = i * envHop;
    const s1 = Math.min(mono.length, s0 + envHop);
    const len = s1 - s0;
    if (len <= 0) continue;
    let sumSub = 0, sumSnr = 0, sumTot = 0;
    for (let j = s0; j < s1; j++) {
      sumSub += subSig[j] * subSig[j];
      sumSnr += snrSig[j] * snrSig[j];
      sumTot += mono[j] * mono[j];
    }
    subRms[i] = Math.sqrt(sumSub / len);
    snrRms[i] = Math.sqrt(sumSnr / len);
    totRms[i] = Math.sqrt(sumTot / len);
  }

  const p98Sub = Math.max(percentile(subRms, 0.98), 0.05);
  const subNorm = new Float32Array(nEnv);
  const snrFlux = new Float32Array(nEnv);
  for (let i = 0; i < nEnv; i++) {
    subNorm[i] = Math.max(0, Math.min(1, subRms[i] / p98Sub));
    const prev = i === 0 ? snrRms[0] : snrRms[i - 1];
    snrFlux[i] = Math.max(0, snrRms[i] - prev);
  }
  const p985Flux = Math.max(percentile(snrFlux, fluxPercentile), 0.02);
  const snrNorm = new Float32Array(nEnv);
  for (let i = 0; i < nEnv; i++) snrNorm[i] = Math.max(0, Math.min(1, snrFlux[i] / p985Flux));

  const smoothTot = uniformFilter1d(totRms, Math.max(1, Math.floor(fps / 2)));
  const smoothChop = uniformFilter1d(snrNorm, Math.max(1, Math.floor(fps / 3)));
  const p95Tot = Math.max(percentile(smoothTot, 0.95), 0.04);
  const padCalm = new Float32Array(nEnv);
  for (let i = 0; i < nEnv; i++) {
    const totN = Math.max(0, Math.min(1, smoothTot[i] / p95Tot));
    padCalm[i] = Math.max(0, Math.min(1, totN * (1 - smoothChop[i] * 0.85)));
  }

  // Discrete Transient Snap Markers (55 ms spacing -> catches 196 BPM 32nd-note Amen rolls)
  const minDist = Math.max(1, Math.floor(0.055 * fps));
  const candidates: number[] = [];
  for (let i = 1; i + 1 < nEnv; i++) {
    if (snrNorm[i] >= thresholdRatio && snrNorm[i] >= snrNorm[i - 1] && snrNorm[i] > snrNorm[i + 1]) {
      candidates.push(i);
    }
  }
  // Greedy highest-peak-first non-maximum suppression with radius `minDist` (matches scipy.signal.find_peaks(distance=minDist))
  candidates.sort((a, b) => snrNorm[b] - snrNorm[a] || a - b);
  const kept: number[] = [];
  for (const idx of candidates) {
    if (kept.every((k) => Math.abs(k - idx) >= minDist)) kept.push(idx);
  }
  kept.sort((a, b) => a - b);

  const transients: AudioAnalysisSpec['transients'] = kept.map((idx) => {
    const strength = Math.round(snrNorm[idx] * 1000) / 1000;
    const kind = strength > 0.72 ? 'chop_burst' : subNorm[idx] > 0.55 ? 'kick' : 'snare';
    return {
      t: Math.round((idx / fps) * 10000) / 10000,
      strength,
      kind,
    };
  });

  const roundArr = (a: Float32Array): number[] => Array.from(a, (v) => Math.round(v * 1000) / 1000);
  const spec: AudioAnalysisSpec = {
    duration,
    waveformHz,
    waveform,
    envelopes: {
      fps,
      sub: roundArr(subNorm),
      snare: roundArr(snrNorm),
      pad: roundArr(padCalm),
    },
    transients,
  };
  assertValid(AudioAnalysisSpec, spec, 'AudioAnalysisSpec');
  return spec;
}

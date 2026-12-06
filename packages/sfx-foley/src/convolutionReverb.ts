/**
 * Partitioned Radix-2 FFT Stereo Convolution Reverb & Acoustic Space IR Generator (`convolutionReverb.ts`).
 *
 * Synthesizes physically modeled early-reflection + Velvet-noise diffuse stereo impulse responses
 * for Sakugra's 4 canonical `AcousticSpace` environments (`tight_chronograph_booth`,
 * `blasted_rock_tunnel`, `open_mountain_ridge`, `vast_sanctuary`) and convolves mono/stereo buses
 * in fast `O(N log N)` overlap-add blocks.
 */
import { Xoshiro128, cos, exp, pow, sin, type AcousticSpace } from '@sakugra/contracts';
import { FOLEY_SAMPLE_RATE } from './foleySynth.ts';

export interface StereoImpulseResponse {
  space: AcousticSpace;
  sampleRate: number;
  rt60Sec: number;
  wetMix: number;
  left: Float32Array;
  right: Float32Array;
}

const SPACE_PARAMS: Record<
  AcousticSpace,
  { rt60Sec: number; preDelayMs: number; wetMix: number; dampingLp: number; earlyMs: readonly number[] }
> = {
  tight_chronograph_booth: {
    rt60Sec: 0.18,
    preDelayMs: 4,
    wetMix: 0.16,
    dampingLp: 0.42,
    earlyMs: [4.2, 7.8, 11.5, 16.4],
  },
  blasted_rock_tunnel: {
    rt60Sec: 0.92,
    preDelayMs: 14,
    wetMix: 0.32,
    dampingLp: 0.24,
    earlyMs: [14.0, 23.5, 37.0, 52.8, 74.0],
  },
  open_mountain_ridge: {
    rt60Sec: 1.35,
    preDelayMs: 28,
    wetMix: 0.26,
    dampingLp: 0.18,
    earlyMs: [28.0, 61.0, 108.0, 164.0],
  },
  vast_sanctuary: {
    rt60Sec: 1.85,
    preDelayMs: 22,
    wetMix: 0.36,
    dampingLp: 0.20,
    earlyMs: [22.0, 41.0, 68.0, 103.0, 149.0],
  },
};

const irCache = new Map<string, StereoImpulseResponse>();

export function getAcousticSpaceIr(space: AcousticSpace, sampleRate = FOLEY_SAMPLE_RATE): StereoImpulseResponse {
  const key = `${space}@${sampleRate}`;
  const cached = irCache.get(key);
  if (cached) return cached;

  const cfg = SPACE_PARAMS[space];
  const sr = sampleRate;
  const len = Math.max(1024, Math.min(sr * 2, Math.floor(cfg.rt60Sec * sr)));
  const left = new Float32Array(len);
  const right = new Float32Array(len);
  const rng = new Xoshiro128(7717 + space.length * 997);

  // Early reflections (decorrelated L/R tap delays)
  for (let i = 0; i < cfg.earlyMs.length; i++) {
    const gain = pow(0.74, i) * 0.48;
    const idxL = Math.min(len - 1, Math.floor((cfg.earlyMs[i] / 1000) * sr));
    const idxR = Math.min(len - 1, Math.floor(((cfg.earlyMs[i] * 1.07 + 1.3) / 1000) * sr));
    left[idxL] += (i % 2 === 0 ? 1 : -1) * gain;
    right[idxR] += (i % 2 === 0 ? -1 : 1) * gain * 0.96;
  }

  // Diffuse exponential tail (-60 dB at rt60Sec => exp(-6.9078 * t / rt60))
  const preSamples = Math.floor((cfg.preDelayMs / 1000) * sr);
  let lpL = 0;
  let lpR = 0;
  for (let i = preSamples; i < len; i++) {
    const t = (i - preSamples) / sr;
    const decay = exp((-6.9078 * t) / cfg.rt60Sec);
    // Velvet sparse pulse train (~2400 pulses/sec) for smooth metallic-free natural room decay
    const wL = rng.nextFloat() < 0.05 ? (rng.nextFloat() < 0.5 ? 1 : -1) : 0;
    const wR = rng.nextFloat() < 0.05 ? (rng.nextFloat() < 0.5 ? 1 : -1) : 0;
    lpL += (wL - lpL) * cfg.dampingLp;
    lpR += (wR - lpR) * cfg.dampingLp;
    left[i] += lpL * decay * 0.55;
    right[i] += lpR * decay * 0.55;
  }

  // Normalize IR energy so wetMix scales predictably across spaces
  let energy = 0;
  for (let i = 0; i < len; i++) energy += left[i] * left[i] + right[i] * right[i];
  const norm = energy > 1e-9 ? 1 / Math.sqrt(energy * 0.5) : 1;
  for (let i = 0; i < len; i++) {
    left[i] *= norm;
    right[i] *= norm;
  }

  const built: StereoImpulseResponse = { space, sampleRate: sr, rt60Sec: cfg.rt60Sec, wetMix: cfg.wetMix, left, right };
  irCache.set(key, built);
  return built;
}

function fftRadix2(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wlenRe = cos(ang);
    const wlenIm = sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

export function convolveMonoRealFft(signal: Float32Array, kernel: Float32Array): Float32Array {
  if (signal.length === 0 || kernel.length === 0) return new Float32Array(signal.length);
  const totalOut = signal.length + kernel.length - 1;
  let fftSize = 1;
  while (fftSize < Math.min(totalOut, kernel.length * 2)) fftSize <<= 1;
  fftSize = Math.max(2048, fftSize);
  // Ensure fftSize >= kernel.length + blockLen - 1
  while (fftSize < kernel.length * 2) fftSize <<= 1;
  const blockLen = fftSize - kernel.length + 1;

  const hRe = new Float64Array(fftSize);
  const hIm = new Float64Array(fftSize);
  for (let i = 0; i < kernel.length; i++) hRe[i] = kernel[i];
  fftRadix2(hRe, hIm, false);

  const out = new Float32Array(signal.length);
  const xRe = new Float64Array(fftSize);
  const xIm = new Float64Array(fftSize);

  for (let offset = 0; offset < signal.length; offset += blockLen) {
    xRe.fill(0);
    xIm.fill(0);
    const take = Math.min(blockLen, signal.length - offset);
    for (let i = 0; i < take; i++) xRe[i] = signal[offset + i];
    fftRadix2(xRe, xIm, false);
    for (let i = 0; i < fftSize; i++) {
      const r = xRe[i] * hRe[i] - xIm[i] * hIm[i];
      const im = xRe[i] * hIm[i] + xIm[i] * hRe[i];
      xRe[i] = r;
      xIm[i] = im;
    }
    fftRadix2(xRe, xIm, true);
    const writeCount = Math.min(fftSize, signal.length - offset);
    for (let i = 0; i < writeCount; i++) {
      out[offset + i] += xRe[i];
    }
  }
  return out;
}

export function applyStereoSpaceReverb(
  dryLeft: Float32Array,
  dryRight: Float32Array,
  space: AcousticSpace,
  wetOverride?: number,
  sampleRate = FOLEY_SAMPLE_RATE,
): { left: Float32Array; right: Float32Array } {
  const ir = getAcousticSpaceIr(space, sampleRate);
  const wet = wetOverride ?? ir.wetMix;
  const dryGain = 1 - wet * 0.35;
  const monoSend = new Float32Array(dryLeft.length);
  for (let i = 0; i < monoSend.length; i++) monoSend[i] = (dryLeft[i] + dryRight[i]) * 0.5;
  const wetL = convolveMonoRealFft(monoSend, ir.left);
  const wetR = convolveMonoRealFft(monoSend, ir.right);
  const outL = new Float32Array(dryLeft.length);
  const outR = new Float32Array(dryRight.length);
  for (let i = 0; i < dryLeft.length; i++) {
    outL[i] = dryLeft[i] * dryGain + wetL[i] * wet;
    outR[i] = dryRight[i] * dryGain + wetR[i] * wet;
  }
  return { left: outL, right: outR };
}

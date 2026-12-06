/**
 * Partitioned Radix-2 FFT Stereo Convolution Reverb & Acoustic Space IR Generator (`convolutionReverb.ts`).
 *
 * Synthesizes physically modeled early-reflection + Velvet-noise diffuse stereo impulse responses
 * for Sakugra's 4 canonical `AcousticSpace` environments (`tight_chronograph_booth`,
 * `blasted_rock_tunnel`, `open_mountain_ridge`, `vast_sanctuary`) and convolves stereo buses true-stereo
 * (pan-preserving) in fast `O(N log N)` overlap-add blocks, keeping the full tail.
 */
import { PI, Xoshiro128, cos, exp, pow, sin, type AcousticSpace } from '@sakugra/contracts';
import { FOLEY_SAMPLE_RATE } from './foleySynth.ts';

export interface StereoImpulseResponse {
  space: AcousticSpace;
  sampleRate: number;
  rt60Sec: number;
  wetMix: number;
  left: Float32Array;
  right: Float32Array;
}

/**
 * `rt60Sec` is the warm-body (below ~1.6 kHz) decay; `hfRt60Ratio` shortens the air band's RT60 so the tail
 * darkens as it decays. `preDelayMs` (28-45 ms) keeps sub-25 ms snaps dry and upfront; `earlyMs` are offsets
 * after the pre-delay.
 */
const SPACE_PARAMS: Record<
  AcousticSpace,
  { rt60Sec: number; hfRt60Ratio: number; preDelayMs: number; wetMix: number; earlyMs: readonly number[] }
> = {
  tight_chronograph_booth: { rt60Sec: 0.18, hfRt60Ratio: 0.5, preDelayMs: 28, wetMix: 0.16, earlyMs: [0, 3.6, 7.3, 12.2] },
  blasted_rock_tunnel: { rt60Sec: 0.92, hfRt60Ratio: 0.4, preDelayMs: 32, wetMix: 0.32, earlyMs: [0, 9.5, 23.0, 38.8, 60.0] },
  open_mountain_ridge: { rt60Sec: 1.35, hfRt60Ratio: 0.35, preDelayMs: 45, wetMix: 0.26, earlyMs: [0, 33.0, 80.0, 136.0] },
  vast_sanctuary: { rt60Sec: 1.85, hfRt60Ratio: 0.45, preDelayMs: 40, wetMix: 0.36, earlyMs: [0, 19.0, 46.0, 81.0, 127.0] },
};

/** Default pre-delay of a space in milliseconds. */
export function defaultPreDelayMs(space: AcousticSpace): number {
  return SPACE_PARAMS[space].preDelayMs;
}

/** Cross-feed of each input side into the opposite output: keeps a hard-left source's tail on the left. */
const TRUE_STEREO_CROSS = 0.15;
/** One-pole split between the warm body band and the HF air band of the late tail. */
const DAMPING_SPLIT_HZ = 1600;
const WET_HPF_HZ = 200;

const irCache = new Map<string, StereoImpulseResponse>();

/** RBJ 2nd-order high-pass (Q = 0.7071), in place. */
function highPassInPlace(x: Float32Array, hz: number, sr: number): void {
  const w0 = (2 * PI * hz) / sr;
  const cw = cos(w0);
  const alpha = sin(w0) / (2 * 0.7071067811865476);
  const a0 = 1 + alpha;
  const b0 = (1 + cw) / 2 / a0, b1 = -(1 + cw) / a0, b2 = b0, a1 = (-2 * cw) / a0, a2 = (1 - alpha) / a0;
  let z1 = 0, z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    const y = b0 * v + z1;
    z1 = b1 * v - a1 * y + z2;
    z2 = b2 * v - a2 * y;
    x[i] = y;
  }
}

/**
 * Stereo IR pair for a space: `left` is the kernel for the left input (and the cross-feed of the right input),
 * `right` the decorrelated kernel for the right input. Late tail = velvet noise split into a warm band decaying at
 * `rt60Sec` and an air band decaying at `rt60Sec * hfRt60Ratio`; whole IR delayed by `preDelayMs` and high-passed
 * at 200 Hz (2nd order) so the wet never muddies the sub.
 */
export function getAcousticSpaceIr(space: AcousticSpace, sampleRate = FOLEY_SAMPLE_RATE, preDelayMs?: number): StereoImpulseResponse {
  const cfg = SPACE_PARAMS[space];
  const pre = Math.max(0, preDelayMs ?? cfg.preDelayMs);
  const key = `${space}@${sampleRate}@${pre}`;
  const cached = irCache.get(key);
  if (cached) return cached;

  const sr = sampleRate;
  const preSamples = Math.floor((pre / 1000) * sr);
  const len = preSamples + Math.max(1024, Math.floor(cfg.rt60Sec * sr));
  const left = new Float32Array(len);
  const right = new Float32Array(len);
  const rng = new Xoshiro128(7717 + space.length * 997);

  // Early reflections (decorrelated L/R tap delays), all at or after the pre-delay.
  for (let i = 0; i < cfg.earlyMs.length; i++) {
    const gain = pow(0.74, i) * 0.48;
    const idxL = Math.min(len - 1, preSamples + Math.floor((cfg.earlyMs[i] / 1000) * sr));
    const idxR = Math.min(len - 1, preSamples + Math.floor(((cfg.earlyMs[i] * 1.07 + 1.3) / 1000) * sr));
    left[idxL] += (i % 2 === 0 ? 1 : -1) * gain;
    right[idxR] += (i % 2 === 0 ? -1 : 1) * gain * 0.96;
  }

  // Frequency-dependent diffuse tail (-60 dB at RT60 => exp(-6.9078 * t / rt60)).
  const split = 1 - exp((-2 * PI * DAMPING_SPLIT_HZ) / sr);
  const hfRt60 = cfg.rt60Sec * cfg.hfRt60Ratio;
  let lpL = 0;
  let lpR = 0;
  for (let i = preSamples; i < len; i++) {
    const t = (i - preSamples) / sr;
    const lowDecay = exp((-6.9078 * t) / cfg.rt60Sec);
    const highDecay = exp((-6.9078 * t) / hfRt60);
    // Velvet sparse pulse train (~2400 pulses/sec) for smooth metallic-free natural room decay
    const wL = rng.nextFloat() < 0.05 ? (rng.nextFloat() < 0.5 ? 1 : -1) : 0;
    const wR = rng.nextFloat() < 0.05 ? (rng.nextFloat() < 0.5 ? 1 : -1) : 0;
    lpL += (wL - lpL) * split;
    lpR += (wR - lpR) * split;
    left[i] += (lpL * lowDecay * 2.2 + (wL - lpL) * highDecay) * 0.55;
    right[i] += (lpR * lowDecay * 2.2 + (wR - lpR) * highDecay) * 0.55;
  }
  highPassInPlace(left, WET_HPF_HZ, sr);
  highPassInPlace(right, WET_HPF_HZ, sr);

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

  const out = new Float32Array(totalOut);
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
    const writeCount = Math.min(fftSize, totalOut - offset);
    for (let i = 0; i < writeCount; i++) {
      out[offset + i] += xRe[i];
    }
  }
  return out;
}

/**
 * Pan-preserving true-stereo wet signal (full tail, `input + ir - 1` samples): each input side convolves with its
 * own decorrelated kernel and feeds the opposite output at `TRUE_STEREO_CROSS`.
 */
export function trueStereoReverbWet(dryLeft: Float32Array, dryRight: Float32Array, ir: StereoImpulseResponse): { left: Float32Array; right: Float32Array } {
  const fromL = convolveMonoRealFft(dryLeft, ir.left);
  const fromR = convolveMonoRealFft(dryRight, ir.right);
  const n = Math.max(fromL.length, fromR.length);
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = i < fromL.length ? fromL[i] : 0;
    const b = i < fromR.length ? fromR[i] : 0;
    left[i] = a + TRUE_STEREO_CROSS * b;
    right[i] = b + TRUE_STEREO_CROSS * a;
  }
  return { left, right };
}

/** Dry + true-stereo wet; the output keeps the whole reverb tail (`dry.length + ir.length - 1` samples). */
export function applyStereoSpaceReverb(
  dryLeft: Float32Array,
  dryRight: Float32Array,
  space: AcousticSpace,
  wetOverride?: number,
  sampleRate = FOLEY_SAMPLE_RATE,
  opts: { preDelayMs?: number } = {},
): { left: Float32Array; right: Float32Array } {
  const ir = getAcousticSpaceIr(space, sampleRate, opts.preDelayMs);
  const wet = wetOverride ?? ir.wetMix;
  const dryGain = 1 - wet * 0.35;
  const w = trueStereoReverbWet(dryLeft, dryRight, ir);
  for (let i = 0; i < w.left.length; i++) {
    w.left[i] = (i < dryLeft.length ? dryLeft[i] * dryGain : 0) + w.left[i] * wet;
    w.right[i] = (i < dryRight.length ? dryRight[i] * dryGain : 0) + w.right[i] * wet;
  }
  return w;
}

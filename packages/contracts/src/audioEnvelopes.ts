/**
 * Deterministic Zero-AI multi-band WAV envelope analyzer & audio-reactive shader modulation contract.
 *
 * Uses strictly bit-exact `detMath` (`exp`, `pow`, `clamp01`, `TAU`) and IEEE-754 arithmetic (`+ - * / Math.sqrt`)
 * with zero Node imports so it runs identically in Node CLI, worker_threads, and Browser Web Workers.
 */
import { TAU, clamp01, exp, pow } from './detMath.ts';

export type AudioModBandName = 'subBass' | 'body' | 'transient';

export const AUDIO_MOD_PARAM_KEYS = [
  'bloom',
  'chromeExposure',
  'rimEnergy',
  'sparkGain',
  'causticIntensity',
] as const;
export type AudioModParamKey = (typeof AUDIO_MOD_PARAM_KEYS)[number];

export interface AudioModBindingSpec {
  readonly band: AudioModBandName;
  readonly gain: number;
  readonly bias?: number;
}

export type StageAudioModMap = Partial<Record<AudioModParamKey, AudioModBindingSpec>>;

export interface AudioModEvalState {
  readonly bloom?: number;
  readonly chromeExposure?: number;
  readonly rimEnergy?: number;
  readonly sparkGain?: number;
  readonly causticIntensity?: number;
  readonly subBass?: number;
  readonly body?: number;
  readonly transient?: number;
}

export interface MultiBandAudioEnvelopes {
  readonly fps: number;
  readonly frames: number;
  readonly sampleRate: number;
  /** `20-120 Hz` sub-bass normalized `0..1`. */
  readonly subBass: Float32Array;
  /** `250-2000 Hz` warm body normalized `0..1`. */
  readonly body: Float32Array;
  /** `2000-8000 Hz` crisp transient normalized `0..1`. */
  readonly transient: Float32Array;
  /** `540x960` fullscreen-safe drum registration (`1.0-1.4 px` base + `<= 1.1 px` kick, `0.0 px` in S2 vacuums). */
  readonly drumSlipPx: Float32Array;
}

export interface AnalyzeWavEnvelopesOptions {
  readonly totalFrames?: number;
  /** Explicit S2 vacuum intervals `[startSec, endSec]` where `drumSlipPx` locks strictly to `0.0 px`. */
  readonly vacuumRangesSec?: readonly (readonly [number, number])[];
}

function readAscii4(b: Uint8Array, off: number): string {
  return String.fromCharCode(b[off], b[off + 1], b[off + 2], b[off + 3]);
}

function parseWavMonoPcm(wavBytes: Uint8Array): { sampleRate: number; mono: Float32Array } {
  if (wavBytes.byteLength < 44 || readAscii4(wavBytes, 0) !== 'RIFF' || readAscii4(wavBytes, 8) !== 'WAVE') {
    throw new Error('analyzeWavEnvelopes: invalid RIFF/WAVE header');
  }
  const dv = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  let off = 12;
  let fmtCode = 1;
  let channels = 1;
  let sampleRate = 48000;
  let bitsPerSample = 16;
  let dataOff = 44;
  let dataBytes = wavBytes.byteLength - 44;

  while (off + 8 <= wavBytes.byteLength) {
    const id = readAscii4(wavBytes, off);
    const sz = dv.getUint32(off + 4, true);
    if (id === 'fmt ' && off + 8 + sz <= wavBytes.byteLength) {
      fmtCode = dv.getUint16(off + 8, true);
      channels = Math.max(1, dv.getUint16(off + 10, true));
      sampleRate = Math.max(1000, dv.getUint32(off + 12, true));
      bitsPerSample = dv.getUint16(off + 22, true);
    } else if (id === 'data') {
      dataOff = off + 8;
      dataBytes = Math.min(sz, wavBytes.byteLength - dataOff);
      break;
    }
    off += 8 + sz + (sz & 1);
  }

  const bytesPerSample = Math.max(1, Math.floor(bitsPerSample / 8));
  const frameStride = bytesPerSample * channels;
  const totalSamples = Math.max(0, Math.floor(dataBytes / frameStride));
  const mono = new Float32Array(totalSamples);

  for (let i = 0; i < totalSamples; i++) {
    let sum = 0;
    const base = dataOff + i * frameStride;
    for (let c = 0; c < channels; c++) {
      const p = base + c * bytesPerSample;
      if (fmtCode === 3 && bitsPerSample === 32) {
        sum += dv.getFloat32(p, true);
      } else if (bitsPerSample === 24) {
        const v = (wavBytes[p] | (wavBytes[p + 1] << 8) | (wavBytes[p + 2] << 16)) << 8 >> 8;
        sum += v / 8388608;
      } else if (bitsPerSample === 32) {
        sum += dv.getInt32(p, true) / 2147483648;
      } else {
        sum += dv.getInt16(p, true) / 32768;
      }
    }
    mono[i] = sum / channels;
  }
  return { sampleRate, mono };
}

function onePoleLowPass(src: Float32Array, cutoffHz: number, sr: number): Float32Array {
  const alpha = 1 - exp((-TAU * cutoffHz) / sr);
  const out = new Float32Array(src.length);
  let y = 0;
  for (let i = 0; i < src.length; i++) {
    y += alpha * (src[i] - y);
    out[i] = y;
  }
  return out;
}

function bandPassDiff(src: Float32Array, loHz: number, hiHz: number, sr: number): Float32Array {
  const lpHi = onePoleLowPass(src, hiHz, sr);
  const lpLo = onePoleLowPass(lpHi, loHz, sr);
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = lpHi[i] - lpLo[i];
  return out;
}

function sampleFrameEnvelope(
  band: Float32Array,
  sr: number,
  fps: number,
  frames: number,
  winSec: number,
  attack: number,
  release: number,
  floor: number,
  span: number,
): Float32Array {
  const out = new Float32Array(frames);
  let env = 0;
  for (let f = 0; f < frames; f++) {
    const t = f / fps;
    const s0 = Math.max(0, Math.floor((t - winSec) * sr));
    const s1 = Math.min(band.length, Math.ceil((t + winSec) * sr));
    let sumSq = 0;
    for (let i = s0; i < s1; i++) sumSq += band[i] * band[i];
    const rms = s1 > s0 ? Math.sqrt(sumSq / (s1 - s0)) : 0;
    env = rms > env ? env + attack * (rms - env) : env * release;
    out[f] = clamp01((env - floor) / Math.max(1e-6, span));
  }
  return out;
}

/**
 * Deterministic multi-band WAV envelope extraction (`20-120 Hz` sub-bass, `250-2k Hz` body, `2-8 kHz` transient)
 * plus `540x960` fullscreen-safe `drumSlipPx` registration.
 */
export function analyzeWavEnvelopes(
  wavBytes: Uint8Array,
  fps: number,
  opts: AnalyzeWavEnvelopesOptions = {},
): MultiBandAudioEnvelopes {
  if (!(fps > 0)) throw new Error('analyzeWavEnvelopes: fps must be > 0');
  const { sampleRate, mono } = parseWavMonoPcm(wavBytes);
  const frames = Math.max(1, opts.totalFrames ?? Math.max(1, Math.round((mono.length / sampleRate) * fps)));

  const subBand = bandPassDiff(mono, 20, 120, sampleRate);
  const bodyBand = bandPassDiff(mono, 250, 2000, sampleRate);
  const transBand = bandPassDiff(mono, 2000, Math.min(8000, sampleRate * 0.45), sampleRate);

  const subBass = sampleFrameEnvelope(subBand, sampleRate, fps, frames, 0.014, 0.55, 0.88, 0.02, 0.20);
  const body = sampleFrameEnvelope(bodyBand, sampleRate, fps, frames, 0.012, 0.50, 0.86, 0.015, 0.18);
  const transient = sampleFrameEnvelope(transBand, sampleRate, fps, frames, 0.006, 0.72, 0.78, 0.006, 0.11);

  const drumSlipPx = new Float32Array(frames);
  const vacuums = opts.vacuumRangesSec ?? [];
  for (let f = 0; f < frames; f++) {
    const t = f / fps;
    let inVacuum = false;
    for (let v = 0; v < vacuums.length; v++) {
      if (t >= vacuums[v][0] && t < vacuums[v][1]) {
        inVacuum = true;
        break;
      }
    }
    const quietVacuum = subBass[f] < 0.025 && body[f] < 0.025 && transient[f] < 0.02;
    if (inVacuum || quietVacuum) {
      drumSlipPx[f] = 0.0;
    } else if (t < 1.95) {
      drumSlipPx[f] = 1.0 + 0.4 * pow(subBass[f], 1.8);
    } else {
      drumSlipPx[f] = 1.4 + 1.1 * pow(subBass[f], 1.8);
    }
  }

  return { fps, frames, sampleRate, subBass, body, transient, drumSlipPx };
}

/** Evaluate mapped `AudioModEvalState` at `frameIndex` from `MultiBandAudioEnvelopes` and optional `StageAudioModMap`. */
export function evalAudioModAtFrame(
  env: MultiBandAudioEnvelopes,
  bindings: StageAudioModMap | undefined,
  frameIndex: number,
): AudioModEvalState {
  const f = Math.max(0, Math.min(env.frames - 1, Math.floor(frameIndex)));
  const subBass = env.subBass[f];
  const body = env.body[f];
  const transient = env.transient[f];
  const bandVal = (b: AudioModBandName): number => (b === 'subBass' ? subBass : b === 'body' ? body : transient);
  const evalKey = (k: AudioModParamKey): number | undefined => {
    const spec = bindings?.[k];
    if (!spec) return undefined;
    return clamp01((spec.bias ?? 0) + bandVal(spec.band) * spec.gain);
  };
  return {
    subBass,
    body,
    transient,
    bloom: evalKey('bloom'),
    chromeExposure: evalKey('chromeExposure'),
    rimEnergy: evalKey('rimEnergy'),
    sparkGain: evalKey('sparkGain'),
    causticIntensity: evalKey('causticIntensity'),
  };
}

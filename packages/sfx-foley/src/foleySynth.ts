/**
 * Browser-safe broadband foley synthesis (`foleySynth.ts`): pure functions of (cue, stem samples, round-robin
 * index), built on `@sakugra/contracts` detMath so output is bit-identical on every JS engine.
 *
 *  - Broadband waveguide, modal-plate, and filtered-noise physical layers across `< 80 Hz` sub,
 *    `1..6 kHz` transient crack, and `8..16 kHz` crystalline air
 *  - Deterministic round-robin micro-variation (`+-45 cents` pitch resampling + formant tilt)
 *  - Automatic `simTime(t)` reverse-playback sync when `followTimeWarp: true` spans a negative-rate rewind!
 *
 * Stem loading from disk lives in `foleyBank.ts`; browsers pass decoded stems in a `FoleyStemBank`.
 */
import { PI, TAU, Xoshiro128, clamp, cos, exp, pow, sin, type FoleyCueKind, type FoleyCueSpec, type TimeWarpPoint } from '@sakugra/contracts';

export const FOLEY_SAMPLE_RATE = 48000;

/** Decoded mono stems (at `FOLEY_SAMPLE_RATE`) keyed by cue kind; a missing kind renders the physical layer only. */
export type FoleyStemBank = Partial<Record<FoleyCueKind, Float32Array>>;

/** Deterministic tanh from detMath `exp`. */
export function tanh(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return -1;
  const e = exp(2 * x);
  return (e - 1) / (e + 1);
}

/**
 * RIFF WAV -> mono Float32 (all channels averaged). `fmt ` audioFormat 1 = integer PCM (8-bit unsigned,
 * 16/24/32-bit signed), 3 = IEEE float (32/64-bit), 0xFFFE = WAVE_FORMAT_EXTENSIBLE (subformat GUID picks 1 or 3).
 */
export function decodeMonoOrStereoWavToFloat32(bytes: Uint8Array): { samples: Float32Array; sampleRate: number; channels: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 44) throw new Error('WAV too short');
  let fmt: { format: number; channels: number; sampleRate: number; bits: number } | null = null;
  let off = 12;
  while (off + 8 <= bytes.byteLength) {
    const chunkId = String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
    const chunkLen = view.getUint32(off + 4, true);
    const dataStart = off + 8;
    if (chunkId === 'fmt ' && chunkLen >= 16) {
      let format = view.getUint16(dataStart, true);
      if (format === 0xfffe && chunkLen >= 40) format = view.getUint16(dataStart + 24, true);
      fmt = { format, channels: Math.max(1, view.getUint16(dataStart + 2, true)), sampleRate: view.getUint32(dataStart + 4, true), bits: view.getUint16(dataStart + 14, true) };
    } else if (chunkId === 'data') {
      if (!fmt) throw new Error('WAV data chunk before fmt chunk');
      const { format, channels, sampleRate, bits } = fmt;
      const read =
        format === 1 && bits === 8 ? (p: number) => (view.getUint8(p) - 128) / 128
        : format === 1 && bits === 16 ? (p: number) => view.getInt16(p, true) / 32768
        : format === 1 && bits === 24 ? (p: number) => ((view.getUint8(p) | (view.getUint8(p + 1) << 8) | (view.getInt8(p + 2) << 16)) / 8388608)
        : format === 1 && bits === 32 ? (p: number) => view.getInt32(p, true) / 2147483648
        : format === 3 && bits === 32 ? (p: number) => view.getFloat32(p, true)
        : format === 3 && bits === 64 ? (p: number) => view.getFloat64(p, true)
        : null;
      if (!read) throw new Error(`Unsupported WAV encoding: audioFormat ${format}, ${bits}-bit`);
      const bytesPerSample = bits >> 3;
      const frameCount = Math.floor(Math.min(chunkLen, bytes.byteLength - dataStart) / (bytesPerSample * channels));
      const out = new Float32Array(frameCount);
      for (let i = 0; i < frameCount; i++) {
        let sum = 0;
        for (let ch = 0; ch < channels; ch++) sum += read(dataStart + (i * channels + ch) * bytesPerSample);
        out[i] = sum / channels;
      }
      return { samples: out, sampleRate, channels };
    }
    off = dataStart + chunkLen + (chunkLen & 1);
  }
  throw new Error('WAV missing data chunk');
}

/** Default cap on stem pitch shifting; past it, pick a different vault recording (Law S4). */
export const MAX_SAFE_PITCH_SHIFT_CENTS = 300;

const SINC_ZEROS = 16; // kernel half-width in zero crossings of the (scaled) cutoff
const SINC_OVERSAMPLE = 512;
/** Blackman-windowed sinc, tabulated over [0, SINC_ZEROS] at SINC_OVERSAMPLE points per zero crossing. */
const SINC_TABLE: Float64Array = (() => {
  const n = SINC_ZEROS * SINC_OVERSAMPLE + 2;
  const t = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const u = i / SINC_OVERSAMPLE;
    const w = u >= SINC_ZEROS ? 0 : 0.42 + 0.5 * cos((PI * u) / SINC_ZEROS) + 0.08 * cos((2 * PI * u) / SINC_ZEROS);
    t[i] = u === 0 ? 1 : (w * sin(PI * u)) / (PI * u);
  }
  return t;
})();

/**
 * Band-limited windowed-sinc resampler: reads `src` at `ratio` input samples per output sample (`> 1` raises
 * pitch). The low-pass cutoff is scaled by `min(1, 1 / ratio)` so upward shifts never fold content above the new
 * Nyquist back into the midrange.
 */
export function resampleSinc(src: Float32Array, ratio: number): Float32Array {
  if (src.length === 0) return src;
  const r = clamp(ratio, 0.25, 4.0);
  const fc = Math.min(1, 1 / r) * 0.9; // 10 % margin puts the Blackman transition band below the new Nyquist
  const half = Math.ceil(SINC_ZEROS / fc);
  const outLen = Math.max(1, Math.floor(src.length / r));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * r;
    const k0 = Math.floor(pos);
    let acc = 0;
    for (let k = Math.max(0, k0 - half + 1); k <= Math.min(src.length - 1, k0 + half); k++) {
      const u = Math.abs(pos - k) * fc * SINC_OVERSAMPLE;
      const j = Math.floor(u);
      if (j >= SINC_TABLE.length - 1) continue;
      const f = u - j;
      acc += src[k] * (SINC_TABLE[j] + (SINC_TABLE[j + 1] - SINC_TABLE[j]) * f);
    }
    out[i] = acc * fc;
  }
  return out;
}

/** Integrated phase (radians) of a swept oscillator: `phase += TAU * f(t) / sr`, so d(phase)/dt is exactly `f(t)`. */
export function sweepPhase(freqHz: (tSec: number) => number, n: number, sampleRate = FOLEY_SAMPLE_RATE): Float64Array {
  const ph = new Float64Array(n);
  let p = 0;
  for (let i = 0; i < n; i++) {
    ph[i] = p;
    p += (TAU * freqHz(i / sampleRate)) / sampleRate;
  }
  return ph;
}

/** Pitch-drop laws of the swept sub/body layers; every one stays positive and falls monotonically to its floor. */
export const FOLEY_DROP_HZ = {
  glass_sub: (t: number): number => 92 * exp(-t * 4) + 42,
  rock_sub: (t: number): number => 68 * exp(-t * 2.4) + 31,
  braam: (t: number): number => 86 * exp(-t * 1.45) + 33,
} as const;

function isRewindWindow(timeWarp: readonly TimeWarpPoint[] | undefined, tSec: number): boolean {
  if (!timeWarp || timeWarp.length < 2) return false;
  for (let i = 0; i + 1 < timeWarp.length; i++) {
    const a = timeWarp[i];
    const b = timeWarp[i + 1];
    if (tSec >= a.t && tSec <= b.t) {
      return b.simTime < a.simTime;
    }
  }
  return false;
}

const DEFAULT_DUR: Record<FoleyCueKind, number> = {
  watch_escapement_tick: 0.08,
  glass_shatter_heavy: 0.95,
  crystal_shards_settle: 0.72,
  rock_dynamite_blast: 1.15,
  granite_tunnel_crumble: 1.25,
  high_voltage_arc: 0.65,
  microwave_dish_servo: 0.85,
  mountain_altitude_wind: 1.8,
  cloth_whip_fast: 0.26,
  sub_braam_drop: 1.45,
};

/**
 * Synthesize + layer a broadband mono foley event over a given acoustic stem (at `FOLEY_SAMPLE_RATE`) with
 * deterministic round-robin pitch/formant variation (`+-45 cents`) and optional `simTime(t)` reverse sync.
 */
export function synthesizeFoleyFromStem(
  cue: FoleyCueSpec,
  stem: Float32Array,
  roundRobinIndex = 0,
  opts: { timeWarp?: readonly TimeWarpPoint[]; sampleRate?: number; unsafeAllowWidePitchShift?: boolean } = {},
): { samples: Float32Array; reversed: boolean; pitchCentsApplied: number } {
  const sr = opts.sampleRate ?? FOLEY_SAMPLE_RATE;
  const rng = new Xoshiro128(19001 + roundRobinIndex * 7919 + cue.kind.length * 313);

  // Round-robin +-45 cent natural pitch/formant variation so consecutive hits never sound machine-gun identical!
  const rrOffsets = [-38, 29, -17, 44, -42, 19, 35, -24];
  const rrCents = rrOffsets[roundRobinIndex % rrOffsets.length];
  const requestedCents = (cue.pitchCents ?? 0) + rrCents;
  const totalCents = opts.unsafeAllowWidePitchShift
    ? requestedCents
    : clamp(requestedCents, -MAX_SAFE_PITCH_SHIFT_CENTS, MAX_SAFE_PITCH_SHIFT_CENTS);
  const pitchRatio = pow(2, totalCents / 1200);

  const baseStem = resampleSinc(stem, (pitchRatio * FOLEY_SAMPLE_RATE) / sr);
  const durSec = cue.durationSec ?? DEFAULT_DUR[cue.kind];
  const len = Math.max(64, Math.floor(durSec * sr));
  const out = new Float32Array(len);

  // Layer 1: CC0 acoustic stem
  for (let i = 0; i < Math.min(len, baseStem.length); i++) {
    out[i] += baseStem[i] * 0.82;
  }

  // Layer 2: Physical broadband modal / sub / granular body tailored to cue kind
  const grainPeriod = Math.round(0.04 * sr);
  const grainOn = Math.round((110 * sr) / 48000);
  let lp = 0;
  let hpPrev = 0;
  // Swept layers read an integrated phase; sin(TAU * f(t) * t) would add t * f'(t) and dive below the floor.
  const dropPhase =
    cue.kind === 'glass_shatter_heavy' ? sweepPhase(FOLEY_DROP_HZ.glass_sub, len, sr)
    : cue.kind === 'rock_dynamite_blast' || cue.kind === 'granite_tunnel_crumble' ? sweepPhase(FOLEY_DROP_HZ.rock_sub, len, sr)
    : cue.kind === 'sub_braam_drop' ? sweepPhase(FOLEY_DROP_HZ.braam, len, sr)
    : null;
  const servoPhase =
    cue.kind === 'microwave_dish_servo'
      ? sweepPhase((t) => (340 + 180 * sin((t / Math.max(0.1, durSec)) * PI)) * pitchRatio, len, sr)
      : null;
  for (let i = 0; i < len; i++) {
    const t = i / sr;
    const wn = rng.nextFloat() * 2 - 1;
    lp += (wn - lp) * 0.065;
    const hp = wn - hpPrev;
    hpPrev = wn * 0.68 + hpPrev * 0.32;

    if (cue.kind === 'watch_escapement_tick') {
      const spring = exp(-t * 210) * sin(TAU * 5280 * pitchRatio * t);
      out[i] += spring * 0.35 + exp(-t * 620) * hp * 0.25;
    } else if (cue.kind === 'glass_shatter_heavy' || cue.kind === 'crystal_shards_settle') {
      const subThump = dropPhase ? exp(-t * 18) * sin(dropPhase[i]) * 0.68 : 0;
      const shimmer =
        exp(-t * 4.2) *
        (0.26 * sin(TAU * 3140 * pitchRatio * t) +
          0.22 * sin(TAU * 6890 * pitchRatio * t) +
          0.18 * sin(TAU * 11920 * pitchRatio * t));
      const grainGate = ((i + roundRobinIndex * 317) % grainPeriod) < grainOn ? 1 : 0.08;
      out[i] += subThump + shimmer + hp * 0.28 * grainGate * exp(-t * 2.8);
    } else if (cue.kind === 'rock_dynamite_blast' || cue.kind === 'granite_tunnel_crumble') {
      const subBoom = exp(-t * 5.2) * sin(dropPhase![i]) * 0.85;
      const rubble = lp * 1.45 * exp(-t * 2.4) * (0.65 + 0.35 * sin(TAU * 13 * t));
      const dustAir = hp * 0.22 * exp(-t * 3.8);
      out[i] += subBoom + rubble + dustAir;
    } else if (cue.kind === 'high_voltage_arc') {
      const hum = (sin(TAU * 120 * t) + 0.5 * sin(TAU * 240 * t) + 0.35 * sin(TAU * 600 * t)) * 0.22;
      const crackle = (rng.nextFloat() > 0.94 ? hp * 0.95 : hp * 0.12);
      const env = Math.min(1, t / 0.02) * Math.min(1, (durSec - t) / 0.06);
      out[i] += (hum + crackle) * Math.max(0, env);
    } else if (cue.kind === 'microwave_dish_servo') {
      const ph = servoPhase![i];
      const motor = (0.35 * sin(ph) + 0.18 * sin(ph * 2.02)) * Math.min(1, t / 0.04) * Math.min(1, (durSec - t) / 0.08);
      out[i] += motor + lp * 0.12;
    } else if (cue.kind === 'mountain_altitude_wind') {
      const gust = 0.55 + 0.45 * sin(TAU * 0.65 * t + roundRobinIndex);
      const fade = Math.min(1, t / 0.12) * Math.min(1, (durSec - t) / 0.18);
      out[i] += (lp * 0.72 + hp * 0.09) * gust * Math.max(0, fade);
    } else if (cue.kind === 'cloth_whip_fast') {
      const u = t / Math.max(0.05, durSec);
      const whoosh = sin(u * Math.PI) * (lp * 0.65 + hp * 0.32);
      out[i] += whoosh;
    } else if (cue.kind === 'sub_braam_drop') {
      const ph = dropPhase![i];
      const saw = 0.65 * sin(ph) + 0.35 * sin(ph * 2) + 0.2 * sin(ph * 3.01);
      out[i] += tanh(saw * 1.6) * exp(-t * 1.8) * 0.85; // braam timbre waveshaper on one layer, not a cue clipper
    }
  }

  // Automatic reverse-playback when cue sits inside a negative-rate timeWarp rewind! No output soft-clip: the
  // master's true-peak limiter owns headroom, so dry transients keep their crest.
  const reversed = Boolean(cue.followTimeWarp) && isRewindWindow(opts.timeWarp, cue.startSec);
  if (reversed) {
    out.reverse();
    // Apply smooth 12ms attack fade on reversed buffer so reversed tail never clicks at entry
    const fadeSamples = Math.min(len, Math.floor(0.012 * sr));
    for (let i = 0; i < fadeSamples; i++) out[i] *= i / fadeSamples;
  }

  return { samples: out, reversed, pitchCentsApplied: totalCents };
}

const NO_STEM = new Float32Array(0);

/** Browser entry for one cue: looks the stem up in `stemBank` (physical layer only when absent). */
export function synthesizeFoleyCueWithBank(
  cue: FoleyCueSpec,
  roundRobinIndex = 0,
  opts: { stemBank?: FoleyStemBank; timeWarp?: readonly TimeWarpPoint[]; sampleRate?: number; unsafeAllowWidePitchShift?: boolean } = {},
): { samples: Float32Array; reversed: boolean; pitchCentsApplied: number } {
  return synthesizeFoleyFromStem(cue, opts.stemBank?.[cue.kind] ?? NO_STEM, roundRobinIndex, opts);
}

/**
 * Hybrid CC0 Real-Stem + Broadband Physical Foley Bank (`foleyBank.ts`).
 *
 * Combines:
 *  - Vendored `CC0-1.0` `48 kHz` impulse/grain WAV stems in `packages/sfx-foley/vendor/cc0/`
 *    (plus optional user `.tools/foley-local/<kind>.wav` overrides when present)
 *  - Broadband waveguide, modal-plate, and filtered-noise physical layers across `< 80 Hz` sub,
 *    `1..6 kHz` transient crack, and `8..16 kHz` crystalline air
 *  - Deterministic round-robin micro-variation (`+-45 cents` pitch resampling + formant tilt)
 *  - Automatic `simTime(t)` reverse-playback sync when `followTimeWarp: true` spans a negative-rate rewind!
 */
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { TAU, Xoshiro128, clamp, cos, sin, type FoleyCueKind, type FoleyCueSpec, type TimeWarpPoint } from '@sakugra/contracts';

export const FOLEY_SAMPLE_RATE = 48000;
const VENDOR_CC0_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'vendor', 'cc0');

const STEM_MAP: Record<FoleyCueKind, string> = {
  watch_escapement_tick: 'watch_tick_impulse.wav',
  glass_shatter_heavy: 'glass_modal_grain.wav',
  crystal_shards_settle: 'glass_modal_grain.wav',
  rock_dynamite_blast: 'rock_blast_transient.wav',
  granite_tunnel_crumble: 'rock_blast_transient.wav',
  high_voltage_arc: 'arc_discharge_burst.wav',
  microwave_dish_servo: 'arc_discharge_burst.wav',
  mountain_altitude_wind: 'cloth_whip_transient.wav',
  cloth_whip_fast: 'cloth_whip_transient.wav',
  sub_braam_drop: 'rock_blast_transient.wav',
};

const stemCache = new Map<string, Float32Array>();

export function decodeMonoOrStereoWavToFloat32(bytes: Uint8Array): { samples: Float32Array; sampleRate: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 44) throw new Error('WAV too short');
  let channels = 1;
  let sampleRate = FOLEY_SAMPLE_RATE;
  let bitsPerSample = 16;
  let off = 12;
  while (off + 8 <= bytes.byteLength) {
    const chunkId = String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
    const chunkLen = view.getUint32(off + 4, true);
    const dataStart = off + 8;
    if (chunkId === 'fmt ' && chunkLen >= 16) {
      channels = Math.max(1, view.getUint16(dataStart + 2, true));
      sampleRate = view.getUint32(dataStart + 4, true);
      bitsPerSample = view.getUint16(dataStart + 14, true);
    } else if (chunkId === 'data') {
      const bytesPerSample = Math.max(2, bitsPerSample >> 3);
      const frameCount = Math.floor(Math.min(chunkLen, bytes.byteLength - dataStart) / (bytesPerSample * channels));
      const out = new Float32Array(frameCount);
      for (let i = 0; i < frameCount; i++) {
        let sum = 0;
        for (let ch = 0; ch < channels; ch++) {
          const p = dataStart + (i * channels + ch) * bytesPerSample;
          sum += bitsPerSample === 16 ? view.getInt16(p, true) / 32768 : view.getFloat32(p, true);
        }
        out[i] = sum / channels;
      }
      return { samples: out, sampleRate };
    }
    off = dataStart + chunkLen + (chunkLen & 1);
  }
  throw new Error('WAV missing data chunk');
}

function loadStemSamples(kind: FoleyCueKind, repoRoot?: string): Float32Array {
  if (repoRoot) {
    const localOverride = join(resolve(repoRoot), '.tools', 'foley-local', `${kind}.wav`);
    if (existsSync(localOverride)) {
      const hit = stemCache.get(localOverride);
      if (hit) return hit;
      const decoded = decodeMonoOrStereoWavToFloat32(new Uint8Array(readFileSync(localOverride))).samples;
      stemCache.set(localOverride, decoded);
      return decoded;
    }
  }
  const stemFile = join(VENDOR_CC0_DIR, STEM_MAP[kind]);
  let cached = stemCache.get(stemFile);
  if (!cached) {
    cached = decodeMonoOrStereoWavToFloat32(new Uint8Array(readFileSync(stemFile))).samples;
    stemCache.set(stemFile, cached);
  }
  return cached;
}

function resampleLinear(src: Float32Array, ratio: number): Float32Array {
  const safeRatio = clamp(ratio, 0.25, 4.0);
  const outLen = Math.max(1, Math.floor(src.length / safeRatio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * safeRatio;
    const i0 = Math.min(src.length - 1, Math.floor(pos));
    const i1 = Math.min(src.length - 1, i0 + 1);
    const f = pos - i0;
    out[i] = src[i0] * (1 - f) + src[i1] * f;
  }
  return out;
}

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

/**
 * Synthesize + layer a broadband `48 kHz` mono foley event with deterministic round-robin
 * pitch/formant variation (`+-45 cents`) and optional `simTime(t)` reverse-playback sync.
 */
export function synthesizeFoleyCueMono(
  cue: FoleyCueSpec,
  roundRobinIndex = 0,
  opts: { repoRoot?: string; timeWarp?: readonly TimeWarpPoint[] } = {},
): { samples: Float32Array; reversed: boolean; pitchCentsApplied: number } {
  const sr = FOLEY_SAMPLE_RATE;
  const rng = new Xoshiro128(19001 + roundRobinIndex * 7919 + cue.kind.length * 313);

  // Round-robin +-45 cent natural pitch/formant variation so consecutive hits never sound machine-gun identical!
  const rrOffsets = [-38, 29, -17, 44, -42, 19, 35, -24];
  const rrCents = rrOffsets[roundRobinIndex % rrOffsets.length];
  const totalCents = (cue.pitchCents ?? 0) + rrCents;
  const pitchRatio = Math.pow(2, totalCents / 1200);

  const baseStem = resampleLinear(loadStemSamples(cue.kind, opts.repoRoot), pitchRatio);
  const defaultDur: Record<FoleyCueKind, number> = {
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
  const durSec = cue.durationSec ?? defaultDur[cue.kind];
  const len = Math.max(64, Math.floor(durSec * sr));
  const out = new Float32Array(len);

  // Layer 1: CC0 acoustic stem
  for (let i = 0; i < Math.min(len, baseStem.length); i++) {
    out[i] += baseStem[i] * 0.82;
  }

  // Layer 2: Physical broadband modal / sub / granular body tailored to cue kind
  let lp = 0;
  let hpPrev = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sr;
    const wn = rng.nextFloat() * 2 - 1;
    lp += (wn - lp) * 0.065;
    const hp = wn - hpPrev;
    hpPrev = wn * 0.68 + hpPrev * 0.32;

    if (cue.kind === 'watch_escapement_tick') {
      const spring = Math.exp(-t * 210) * sin(TAU * 5280 * pitchRatio * t);
      out[i] += spring * 0.35 + Math.exp(-t * 620) * hp * 0.25;
    } else if (cue.kind === 'glass_shatter_heavy' || cue.kind === 'crystal_shards_settle') {
      const subThump = cue.kind === 'glass_shatter_heavy' ? Math.exp(-t * 18) * sin(TAU * (92 * Math.exp(-t * 4) + 42) * t) * 0.68 : 0;
      const shimmer =
        Math.exp(-t * 4.2) *
        (0.26 * sin(TAU * 3140 * pitchRatio * t) +
          0.22 * sin(TAU * 6890 * pitchRatio * t) +
          0.18 * sin(TAU * 11920 * pitchRatio * t));
      const grainGate = ((i + roundRobinIndex * 317) % 1920) < 110 ? 1 : 0.08;
      out[i] += subThump + shimmer + hp * 0.28 * grainGate * Math.exp(-t * 2.8);
    } else if (cue.kind === 'rock_dynamite_blast' || cue.kind === 'granite_tunnel_crumble') {
      const subBoom = Math.exp(-t * 5.2) * sin(TAU * (68 * Math.exp(-t * 2.4) + 31) * t) * 0.85;
      const rubble = lp * 1.45 * Math.exp(-t * 2.4) * (0.65 + 0.35 * sin(TAU * 13 * t));
      const dustAir = hp * 0.22 * Math.exp(-t * 3.8);
      out[i] += subBoom + rubble + dustAir;
    } else if (cue.kind === 'high_voltage_arc') {
      const hum = (sin(TAU * 120 * t) + 0.5 * sin(TAU * 240 * t) + 0.35 * sin(TAU * 600 * t)) * 0.22;
      const crackle = (rng.nextFloat() > 0.94 ? hp * 0.95 : hp * 0.12);
      const env = Math.min(1, t / 0.02) * Math.min(1, (durSec - t) / 0.06);
      out[i] += (hum + crackle) * Math.max(0, env);
    } else if (cue.kind === 'microwave_dish_servo') {
      const sweepF = (340 + 180 * sin((t / Math.max(0.1, durSec)) * Math.PI)) * pitchRatio;
      const motor = (0.35 * sin(TAU * sweepF * t) + 0.18 * sin(TAU * sweepF * 2.02 * t)) * Math.min(1, t / 0.04) * Math.min(1, (durSec - t) / 0.08);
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
      const fDrop = 86 * Math.exp(-t * 1.45) + 33;
      const saw = (0.65 * sin(TAU * fDrop * t) + 0.35 * sin(TAU * fDrop * 2 * t) + 0.2 * sin(TAU * fDrop * 3.01 * t));
      out[i] += Math.tanh(saw * 1.6) * Math.exp(-t * 1.8) * 0.85;
    }
  }

  // Soft-clip saturation + automatic reverse-playback when cue sits inside a negative-rate timeWarp rewind!
  const reversed = Boolean(cue.followTimeWarp) && isRewindWindow(opts.timeWarp, cue.startSec);
  if (reversed) {
    out.reverse();
    // Apply smooth 12ms attack fade on reversed buffer so reversed tail never clicks at entry
    const fadeSamples = Math.min(len, Math.floor(0.012 * sr));
    for (let i = 0; i < fadeSamples; i++) out[i] *= i / fadeSamples;
  }

  for (let i = 0; i < len; i++) {
    out[i] = Math.tanh(out[i] * 1.15);
  }

  return { samples: out, reversed, pitchCentsApplied: totalCents };
}

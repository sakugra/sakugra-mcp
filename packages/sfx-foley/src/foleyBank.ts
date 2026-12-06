/**
 * Node-only CC0 stem loader (`foleyBank.ts`): reads vendored `CC0-1.0` `48 kHz` impulse/grain WAV stems from
 * `packages/sfx-foley/vendor/cc0/` (plus optional user `.tools/foley-local/<kind>.wav` overrides) and feeds
 * them to the pure synthesis in `foleySynth.ts` / mastering in `cinemaMixer.ts`. Browsers use `./browser`.
 */
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { CinemaSceneDoc, FoleyCueKind, FoleyCueSpec, TimeWarpPoint } from '@sakugra/contracts';
import { masterCueList, type MasteredCinemaAudio } from './cinemaMixer.ts';
import { FOLEY_SAMPLE_RATE, decodeMonoOrStereoWavToFloat32, resampleSinc, synthesizeFoleyFromStem, type FoleyStemBank } from './foleySynth.ts';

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

/** Decode any supported WAV to mono at `FOLEY_SAMPLE_RATE` (44.1 kHz studio stems are sinc-resampled, not pitched). */
function decodeStemFile(file: string): Float32Array {
  const { samples, sampleRate } = decodeMonoOrStereoWavToFloat32(new Uint8Array(readFileSync(file)));
  return sampleRate === FOLEY_SAMPLE_RATE ? samples : resampleSinc(samples, sampleRate / FOLEY_SAMPLE_RATE);
}

function loadStemSamples(kind: FoleyCueKind, repoRoot?: string): Float32Array {
  if (repoRoot) {
    const localOverride = join(resolve(repoRoot), '.tools', 'foley-local', `${kind}.wav`);
    if (existsSync(localOverride)) {
      const hit = stemCache.get(localOverride);
      if (hit) return hit;
      const decoded = decodeStemFile(localOverride);
      stemCache.set(localOverride, decoded);
      return decoded;
    }
  }
  const stemFile = join(VENDOR_CC0_DIR, STEM_MAP[kind]);
  let cached = stemCache.get(stemFile);
  if (!cached) {
    cached = decodeStemFile(stemFile);
    stemCache.set(stemFile, cached);
  }
  return cached;
}

/** Every cue kind's stem from disk, ready for `masterCueList({ stemBank })` / `synthesizeFoleyCueWithBank`. */
export function loadFoleyStemBank(repoRoot?: string): FoleyStemBank {
  const bank: FoleyStemBank = {};
  for (const kind of Object.keys(STEM_MAP) as FoleyCueKind[]) bank[kind] = loadStemSamples(kind, repoRoot);
  return bank;
}

/** Node convenience: `synthesizeFoleyFromStem` with the stem read from disk. */
export function synthesizeFoleyCueMono(
  cue: FoleyCueSpec,
  roundRobinIndex = 0,
  opts: { repoRoot?: string; timeWarp?: readonly TimeWarpPoint[]; unsafeAllowWidePitchShift?: boolean } = {},
): { samples: Float32Array; reversed: boolean; pitchCentsApplied: number } {
  return synthesizeFoleyFromStem(cue, loadStemSamples(cue.kind, opts.repoRoot), roundRobinIndex, opts);
}

export function renderSingleFoleyCuePreview(cue: FoleyCueSpec, roundRobinIndex = 0) {
  return synthesizeFoleyCueMono(cue, roundRobinIndex);
}

/**
 * Render and master all `FoleyCueSpec` stems + acoustic-space convolution reverb + music/voiceover
 * sidechain ducking for a `CinemaSceneDoc` at `48 kHz`, normalized to `-14.0 LUFS` (`-1.0 dBTP` ceiling).
 * A missing `musicBed` is silence: no drone is substituted (Law S3 bans the static default bed).
 */
export function renderAndMasterCinemaAudio(
  doc: CinemaSceneDoc,
  opts: {
    repoRoot?: string;
    musicBed?: { left: Float32Array; right: Float32Array } | null;
    voiceoverMono?: Float32Array | null;
    targetLufs?: number;
  } = {},
): MasteredCinemaAudio {
  return masterCueList({
    cues: doc.foleyCues,
    durationSec: doc.duration,
    timeWarp: doc.timeWarp,
    acousticSpace: doc.acousticSpace,
    musicBed: opts.musicBed,
    voiceoverMono: opts.voiceoverMono,
    targetLufs: opts.targetLufs,
    stemBank: loadFoleyStemBank(opts.repoRoot),
  });
}

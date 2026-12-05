/**
 * 48 kHz Multi-Bus Cinema Foley Mixer, Sidechain Ducker & `-14.0 LUFS` (`-1.0 dBTP`) Master (`cinemaMixer.ts`).
 */
import { clamp, cos, sin, type AcousticSpace, type CinemaSceneDoc, type FoleyCueSpec } from '@sakugra/contracts';
import { applyStereoSpaceReverb } from './convolutionReverb.ts';
import { FOLEY_SAMPLE_RATE, synthesizeFoleyCueMono } from './foleyBank.ts';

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

/** K-weighted BS.1770-style integrated loudness estimator (LUFS) for stereo `48 kHz` signals. */
export function measureIntegratedLufs(left: Float32Array, right: Float32Array, sampleRate = FOLEY_SAMPLE_RATE): number {
  const n = Math.min(left.length, right.length);
  if (n === 0) return -70;

  // Stage 1 high-shelf (+4 dB above 1.5 kHz) + Stage 2 RLB high-pass (~38 Hz) approximation
  const hpAlpha = Math.exp((-2 * Math.PI * 38) / sampleRate);
  let prevXL = 0, prevYL = 0, prevXR = 0, prevYR = 0;
  let hsL = 0, hsR = 0;

  const blockSize = Math.max(1, Math.floor(sampleRate * 0.4));
  const hop = Math.max(1, Math.floor(sampleRate * 0.1));
  const kwSqL = new Float64Array(n);
  const kwSqR = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const xL = left[i];
    const xR = right[i];
    const yL = hpAlpha * (prevYL + xL - prevXL);
    const yR = hpAlpha * (prevYR + xR - prevXR);
    prevXL = xL; prevYL = yL;
    prevXR = xR; prevYR = yR;

    hsL += (yL - hsL) * 0.22;
    hsR += (yR - hsR) * 0.22;
    const kL = yL + (yL - hsL) * 0.58;
    const kR = yR + (yR - hsR) * 0.58;
    kwSqL[i] = kL * kL;
    kwSqR[i] = kR * kR;
  }

  const blockEnergies: number[] = [];
  for (let start = 0; start + blockSize <= n; start += hop) {
    let sum = 0;
    for (let i = start; i < start + blockSize; i++) sum += kwSqL[i] + kwSqR[i];
    const meanSq = sum / blockSize;
    const lufs = -0.691 + 10 * Math.log10(Math.max(1e-12, meanSq));
    if (lufs > -70) blockEnergies.push(meanSq);
  }
  if (blockEnergies.length === 0) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += kwSqL[i] + kwSqR[i];
    return Math.round((-0.691 + 10 * Math.log10(Math.max(1e-12, sum / n))) * 100) / 100;
  }

  const unGatedMean = blockEnergies.reduce((a, b) => a + b, 0) / blockEnergies.length;
  const relGateLinear = unGatedMean * 0.1; // -10 LU relative gate per BS.1770
  const gated = blockEnergies.filter((e) => e >= relGateLinear);
  const finalMean = (gated.length > 0 ? gated : blockEnergies).reduce((a, b) => a + b, 0) / Math.max(1, gated.length || blockEnergies.length);
  return Math.round((-0.691 + 10 * Math.log10(Math.max(1e-12, finalMean))) * 100) / 100;
}

export function measureTruePeakDbTp(left: Float32Array, right: Float32Array): number {
  let peak = 1e-9;
  const n = Math.min(left.length, right.length);
  for (let i = 0; i < n; i++) {
    const aL = Math.abs(left[i]);
    const aR = Math.abs(right[i]);
    if (aL > peak) peak = aL;
    if (aR > peak) peak = aR;
    if (i + 1 < n) {
      // 2x midpoint inter-sample peak check
      const midL = Math.abs((left[i] + left[i + 1]) * 0.5);
      const midR = Math.abs((right[i] + right[i + 1]) * 0.5);
      if (midL > peak) peak = midL;
      if (midR > peak) peak = midR;
    }
  }
  return Math.round(20 * Math.log10(peak) * 100) / 100;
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

function synthesizeDarkReesePulseBed(durationSec: number, bpm: number, sampleRate: number): { left: Float32Array; right: Float32Array } {
  const n = Math.max(1, Math.floor(durationSec * sampleRate));
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  const beatSec = 60 / Math.max(40, bpm);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const beatPhase = (t % beatSec) / beatSec;
    // Detuned dark Reese sub-bass + crisp transient pulse
    const f0 = 55.0;
    const reeseL = 0.45 * sin(2 * Math.PI * f0 * t) + 0.28 * sin(2 * Math.PI * (f0 * 1.006) * t) + 0.14 * sin(2 * Math.PI * f0 * 2 * t);
    const reeseR = 0.45 * sin(2 * Math.PI * f0 * t) + 0.28 * sin(2 * Math.PI * (f0 * 0.994) * t) + 0.14 * sin(2 * Math.PI * f0 * 2 * t + 0.4);
    const kick = Math.exp(-beatPhase * 11) * sin(2 * Math.PI * (108 * Math.exp(-beatPhase * 7) + 44) * (beatPhase * beatSec)) * 0.55;
    left[i] = (reeseL * 0.42 + kick) * 0.48;
    right[i] = (reeseR * 0.42 + kick) * 0.48;
  }
  return { left, right };
}

/**
 * Render and master all `FoleyCueSpec` stems + acoustic-space convolution reverb + music/voiceover
 * sidechain ducking for a `CinemaSceneDoc` at `48 kHz`, normalized to `-14.0 LUFS` (`-1.0 dBTP` ceiling).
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
  const sr = FOLEY_SAMPLE_RATE;
  const totalSamples = Math.max(1024, Math.floor(doc.duration * sr));
  const targetLufs = opts.targetLufs ?? -14.0;
  const defaultSpace: AcousticSpace = doc.acousticSpace ?? 'blasted_rock_tunnel';

  const bed = opts.musicBed ?? synthesizeDarkReesePulseBed(doc.duration, doc.bpm, sr);

  // Group foley cues by acoustic space so each space runs one clean FFT convolution pass!
  const spaceBuffers = new Map<AcousticSpace, { left: Float32Array; right: Float32Array }>();
  const rrCounters = new Map<string, number>();
  let reversedCues = 0;

  for (const cue of doc.foleyCues) {
    const space = cue.space ?? defaultSpace;
    let bus = spaceBuffers.get(space);
    if (!bus) {
      bus = { left: new Float32Array(totalSamples), right: new Float32Array(totalSamples) };
      spaceBuffers.set(space, bus);
    }
    const rr = rrCounters.get(cue.kind) ?? 0;
    rrCounters.set(cue.kind, rr + 1);

    const rendered = synthesizeFoleyCueMono(cue, rr, { repoRoot: opts.repoRoot, timeWarp: doc.timeWarp });
    if (rendered.reversed) reversedCues++;

    const linGain = Math.pow(10, cue.gainDb / 20);
    // Constant-power stereo panner (-1 .. +1)
    const panAngle = ((clamp(cue.pan, -1, 1) + 1) * 0.25) * Math.PI;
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
    const rev = applyStereoSpaceReverb(bus.left, bus.right, space);
    for (let i = 0; i < totalSamples; i++) {
      foleyL[i] += rev.left[i];
      foleyR[i] += rev.right[i];
    }
  }

  // Optional voiceover sidechain ducking (-4.5 dB on music + foley when VO envelope is active)
  const mixL = new Float32Array(totalSamples);
  const mixR = new Float32Array(totalSamples);
  let voEnv = 0;
  const atk = 1 - Math.exp(-1 / (0.015 * sr));
  const rel = 1 - Math.exp(-1 / (0.18 * sr));

  for (let i = 0; i < totalSamples; i++) {
    const vo = opts.voiceoverMono && i < opts.voiceoverMono.length ? opts.voiceoverMono[i] : 0;
    const absVo = Math.abs(vo);
    voEnv += (absVo - voEnv) * (absVo > voEnv ? atk : rel);
    const duck = voEnv > 0.03 ? Math.max(0.58, 1 - voEnv * 1.4) : 1.0;

    const bL = i < bed.left.length ? bed.left[i] : 0;
    const bR = i < bed.right.length ? bed.right[i] : 0;
    mixL[i] = (bL + foleyL[i]) * duck + vo;
    mixR[i] = (bR + foleyR[i]) * duck + vo;
  }

  // Normalize to targetLufs (-14.0 LUFS) + -1.0 dBTP lookahead brickwall ceiling (`0.89125`)
  const ceiling = Math.pow(10, -1.05 / 20); // -1.05 dBTP safe ceiling
  const rawLufs = measureIntegratedLufs(mixL, mixR, sr);
  const makeupGain = clamp(Math.pow(10, (targetLufs - rawLufs) / 20), 0.05, 18.0);

  let gainEnv = 1.0;
  const limRel = 1 - Math.exp(-1 / (0.065 * sr));
  for (let i = 0; i < totalSamples; i++) {
    const sL = mixL[i] * makeupGain;
    const sR = mixR[i] * makeupGain;
    const pk = Math.max(Math.abs(sL), Math.abs(sR));
    const needed = pk > ceiling ? ceiling / pk : 1.0;
    if (needed < gainEnv) gainEnv = needed;
    else gainEnv += (1.0 - gainEnv) * limRel;
    mixL[i] = clamp(sL * gainEnv, -ceiling, ceiling);
    mixR[i] = clamp(sR * gainEnv, -ceiling, ceiling);
  }

  // Second fine trim pass if heavy limiting pulled integrated LUFS > 0.8 dB below target
  const postLimLufs = measureIntegratedLufs(mixL, mixR, sr);
  if (targetLufs - postLimLufs > 0.6) {
    const boost = clamp(Math.pow(10, (targetLufs - postLimLufs) * 0.75 / 20), 1.0, 2.2);
    for (let i = 0; i < totalSamples; i++) {
      mixL[i] = Math.tanh((mixL[i] * boost) / ceiling) * ceiling;
      mixR[i] = Math.tanh((mixR[i] * boost) / ceiling) * ceiling;
    }
  }

  const integratedLufs = measureIntegratedLufs(mixL, mixR, sr);
  const truePeakDbTp = measureTruePeakDbTp(mixL, mixR);
  const wavBytes = encodeStereoWav16AtRate(mixL, mixR, sr);

  return {
    sampleRate: sr,
    durationSec: doc.duration,
    left: mixL,
    right: mixR,
    wavBytes,
    integratedLufs,
    truePeakDbTp,
    cuesRendered: doc.foleyCues.length,
    reversedCues,
  };
}

export function renderSingleFoleyCuePreview(cue: FoleyCueSpec, roundRobinIndex = 0) {
  return synthesizeFoleyCueMono(cue, roundRobinIndex);
}

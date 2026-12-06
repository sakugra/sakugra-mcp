/**
 * Sweeping musicality and hero-impact primitives (`musicality.ts`). Browser-safe and deterministic: detMath only,
 * every oscillator runs on an integrated phase accumulator.
 *
 *  - `renderPolyBlepOsc` / `renderUnisonVoice`: band-limited polyBLEP saw/pulse/morph, 5-7 voice stereo unison
 *    (fundamentals under 90 Hz collapse to one centred voice)
 *  - `CytomicSvf`: zero-delay-feedback state-variable filter (lp/bp/hp/notch/bell/highshelf), per-sample cutoff
 *  - `renderHeroImpactChain`: Law S2 riser -> vacuum -> 4-layer hit (snap/air/body/sub) -> pre-delayed true-stereo bloom
 *  - `CARTRIDGE_SONIC_PALETTES` + `composeShowcaseScoreStereo`: Law S5 group presets and a mastered showcase cue
 */
import { PI, TAU, Xoshiro128, clamp, cos, exp, pow, sin, tan, type AcousticSpace } from '@sakugra/contracts';
import { masterCueList, type MasteredCinemaAudio } from './cinemaMixer.ts';
import { getAcousticSpaceIr, trueStereoReverbWet } from './convolutionReverb.ts';
import { FOLEY_SAMPLE_RATE } from './foleySynth.ts';

/** A constant or a function of seconds since the start of the render. */
export type Param = number | ((tSec: number) => number);
const at = (p: Param, t: number): number => (typeof p === 'number' ? p : p(t));
const midiHz = (m: number): number => 440 * pow(2, (m - 69) / 12);

export interface Stereo {
  left: Float32Array;
  right: Float32Array;
}

// ---------------------------------------------------------------------------------------------------------------
// Oscillators

export type OscShape = 'saw' | 'pulse' | 'morph';

export interface PolyBlepOscOpts {
  sampleRate?: number;
  shape?: OscShape;
  /** Pulse duty cycle 0.05..0.95 (default 0.5). */
  pulseWidth?: Param;
  /** `morph` shape blend: 0 = saw, 1 = pulse. */
  morph?: Param;
  /** Start phase in cycles. */
  phase0?: number;
}

/** polyBLEP residual for a unit-height (2.0 jump) discontinuity at phase 0. */
function polyBlep(p: number, dt: number): number {
  if (p < dt) {
    const x = p / dt;
    return x + x - x * x - 1;
  }
  if (p > 1 - dt) {
    const x = (p - 1) / dt;
    return x * x + x + x + 1;
  }
  return 0;
}

/** Band-limited polyBLEP oscillator. `freqHz` may sweep: phase is integrated (`p += f / sr`), so sweeps never chirp. */
export function renderPolyBlepOsc(freqHz: Param, n: number, opts: PolyBlepOscOpts = {}): Float32Array {
  const sr = opts.sampleRate ?? FOLEY_SAMPLE_RATE;
  const shape = opts.shape ?? 'saw';
  const out = new Float32Array(n);
  let p = (((opts.phase0 ?? 0) % 1) + 1) % 1;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const dt = clamp(at(freqHz, t) / sr, 0, 0.5);
    const saw = shape === 'pulse' ? 0 : 2 * p - 1 - polyBlep(p, dt);
    let pulse = 0;
    if (shape !== 'saw') {
      const pw = clamp(at(opts.pulseWidth ?? 0.5, t), 0.05, 0.95);
      pulse = (p < pw ? 1 : -1) + polyBlep(p, dt) - polyBlep((p - pw + 1) % 1, dt);
    }
    const m = shape === 'saw' ? 0 : shape === 'pulse' ? 1 : clamp(at(opts.morph ?? 0.5, t), 0, 1);
    out[i] = (1 - m) * saw + m * pulse;
    p += dt;
    if (p >= 1) p -= 1;
  }
  return out;
}

export interface UnisonVoiceOpts extends PolyBlepOscOpts {
  /** 5..7 voices (default 7). */
  voices?: number;
  /** Outer voice detune, clamped to 8..22 cents (default 15). */
  detuneCents?: number;
  /** Stereo spread 0 (centre) .. 1 (hard L/R); may move over time. */
  spread?: Param;
  seed?: number;
  /** Fundamentals below this stay one centred voice (default 90 Hz). */
  monoBelowHz?: number;
}

/**
 * 5-7 detuned polyBLEP voices with decorrelated start phases, interleaved across L/R (neighbouring detunes land on
 * opposite sides). A fundamental under `monoBelowHz` renders one voice, identical in both channels.
 */
export function renderUnisonVoice(freqHz: Param, n: number, opts: UnisonVoiceOpts = {}): Stereo {
  const sr = opts.sampleRate ?? FOLEY_SAMPLE_RATE;
  if (Math.min(at(freqHz, 0), at(freqHz, (n - 1) / sr)) < (opts.monoBelowHz ?? 90)) {
    const mono = renderPolyBlepOsc(freqHz, n, opts);
    return { left: mono, right: mono.slice() };
  }
  const voices = clamp(Math.round(opts.voices ?? 7), 5, 7);
  const detune = clamp(opts.detuneCents ?? 15, 8, 22);
  const spread = opts.spread ?? 1;
  const rng = new Xoshiro128(opts.seed ?? 4099);
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  const gain = 1 / Math.sqrt(voices);
  for (let v = 0; v < voices; v++) {
    const x = (2 * v) / (voices - 1) - 1;
    const ratio = pow(2, (x * detune) / 1200);
    const osc = renderPolyBlepOsc(typeof freqHz === 'number' ? freqHz * ratio : (t) => freqHz(t) * ratio, n, { ...opts, phase0: rng.nextFloat() });
    const pan = x * (v % 2 === 0 ? 1 : -1);
    if (typeof spread === 'number') {
      const a = (clamp(pan * spread, -1, 1) + 1) * 0.25 * PI;
      const gl = cos(a) * gain, gr = sin(a) * gain;
      for (let i = 0; i < n; i++) {
        left[i] += osc[i] * gl;
        right[i] += osc[i] * gr;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const a = (clamp(pan * spread(i / sr), -1, 1) + 1) * 0.25 * PI;
        left[i] += osc[i] * cos(a) * gain;
        right[i] += osc[i] * sin(a) * gain;
      }
    }
  }
  return { left, right };
}

// ---------------------------------------------------------------------------------------------------------------
// Zero-delay-feedback state-variable filter (Andrew Simper / Cytomic, trapezoidal integration)

export type SvfMode = 'lp' | 'bp' | 'hp' | 'notch' | 'bell' | 'highshelf';

export interface CytomicSvfOpts {
  mode: SvfMode;
  sampleRate?: number;
  /** Resonance Q (default 0.7071). */
  q?: number;
  /** Bell / high-shelf gain in dB. */
  gainDb?: number;
  /** One-pole cutoff glide time constant, so per-sample cutoff moves never zipper (default 4 ms; 0 = none). */
  smoothMs?: number;
}

/** Cytomic ZDF SVF. `bp` is normalised to 0 dB at the centre frequency. */
export class CytomicSvf {
  private ic1 = 0;
  private ic2 = 0;
  private fc = -1;
  private readonly sr: number;
  private readonly glide: number;
  readonly mode: SvfMode;
  q: number;
  gainDb: number;

  constructor(opts: CytomicSvfOpts) {
    this.mode = opts.mode;
    this.sr = opts.sampleRate ?? FOLEY_SAMPLE_RATE;
    this.q = opts.q ?? 0.7071067811865476;
    this.gainDb = opts.gainDb ?? 0;
    const smooth = opts.smoothMs ?? 4;
    this.glide = smooth > 0 ? 1 - exp(-1000 / (smooth * this.sr)) : 1;
  }

  reset(): void {
    this.ic1 = 0;
    this.ic2 = 0;
    this.fc = -1;
  }

  /** Filter one sample toward `cutoffHz`. */
  process(x: number, cutoffHz: number): number {
    const target = clamp(cutoffHz, 10, this.sr * 0.49);
    this.fc = this.fc < 0 ? target : this.fc + (target - this.fc) * this.glide;
    const A = this.mode === 'bell' || this.mode === 'highshelf' ? pow(10, this.gainDb / 40) : 1;
    let g = tan((PI * this.fc) / this.sr);
    let k = 1 / this.q;
    if (this.mode === 'highshelf') g *= Math.sqrt(A);
    if (this.mode === 'bell') k = 1 / (this.q * A);
    const a1 = 1 / (1 + g * (g + k));
    const a2 = g * a1;
    const a3 = g * a2;
    const v3 = x - this.ic2;
    const v1 = a1 * this.ic1 + a2 * v3;
    const v2 = this.ic2 + a2 * this.ic1 + a3 * v3;
    this.ic1 = 2 * v1 - this.ic1;
    this.ic2 = 2 * v2 - this.ic2;
    switch (this.mode) {
      case 'lp': return v2;
      case 'bp': return k * v1;
      case 'hp': return x - k * v1 - v2;
      case 'notch': return x - k * v1;
      case 'bell': return x + k * (A * A - 1) * v1;
      case 'highshelf': return A * A * x + k * (1 - A) * A * v1 + (1 - A * A) * v2;
    }
  }

  /** Filter a buffer; `cutoffHz` may be a function of seconds for continuous sweeps. */
  processBuffer(x: Float32Array, cutoffHz: Param): Float32Array {
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = this.process(x[i], at(cutoffHz, i / this.sr));
    return out;
  }
}

/** Louder = brighter: velocity/swell 0..1 -> cutoff, exponential between `minHz` and `maxHz`. */
export function velocityToCutoffHz(velocity: number, minHz = 300, maxHz = 8000): number {
  return minHz * pow(maxHz / minHz, clamp(velocity, 0, 1));
}

function filtered(x: Float32Array, mode: SvfMode, hz: Param, sr: number, q?: number): Float32Array {
  return new CytomicSvf({ mode, sampleRate: sr, q, smoothMs: 0 }).processBuffer(x, hz);
}

function whiteNoise(n: number, rng: Xoshiro128): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = rng.nextFloat() * 2 - 1;
  return out;
}

function peakNormalize(x: Float32Array, peak: number): Float32Array {
  let m = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
  const g = m > 0 ? peak / m : 0;
  for (let i = 0; i < x.length; i++) x[i] *= g;
  return x;
}

// ---------------------------------------------------------------------------------------------------------------
// Law S2 hero impact chain

export interface HeroImpactOpts {
  sampleRate?: number;
  /** Riser length, clamped to 0.6..1.8 s (default 1.2). */
  riserSec?: number;
  /** Pre-hit silence, clamped to 60..200 ms (default 120). */
  vacuumMs?: number;
  /** Bloom length after the hit, clamped to 1.5..3.5 s (default 2.5). */
  tailSec?: number;
  space?: AcousticSpace;
  /** Bloom reverb pre-delay, clamped to 25..50 ms (default 35). */
  preDelayMs?: number;
  /** Riser start pitch (default 220 Hz) and rise in semitones (min 7, default 12). */
  riserStartHz?: number;
  riserSemitones?: number;
  riserShape?: OscShape;
  /** Air sparkle trim in dB (default 0). */
  airDb?: number;
  seed?: number;
}

export interface HeroImpactChain extends Stereo {
  sampleRate: number;
  vacuumStartIndex: number;
  impactIndex: number;
  /**
   * Gain for every OTHER bus (music bed included): 1, then -30 dB through the vacuum, -6 dB under the hit for
   * 200 ms, then a 150 ms release back to 1.
   */
  duck: Float32Array;
  stems: { riser: Stereo; snap: Float32Array; air: Stereo; body: Float32Array; sub: Float32Array; bloom: Stereo };
}

/** Sub-drop pitch law of the hero chain: 85 Hz falling monotonically to 32 Hz. */
export const HERO_SUB_DROP_HZ = (t: number): number => 32 + 53 * exp(-t / 0.11);

/**
 * Law S2: (1) sweeping riser (ZDF low-pass 300 Hz -> 8 kHz + pitch sweep, stereo narrowing toward centre),
 * (2) vacuum (silence here, `duck` mask for the other buses), (3) 4-layer hit: dry 3-10 kHz snap (< 25 ms),
 * wide 10-18 kHz air, 150-1200 Hz body, strictly mono phase-integrated 85 -> 32 Hz sub, (4) pre-delayed true-stereo
 * 200 Hz high-passed, HF-damped bloom.
 */
export function renderHeroImpactChain(opts: HeroImpactOpts = {}): HeroImpactChain {
  const sr = opts.sampleRate ?? FOLEY_SAMPLE_RATE;
  const riserSec = clamp(opts.riserSec ?? 1.2, 0.6, 1.8);
  const vacuumSec = clamp(opts.vacuumMs ?? 120, 60, 200) / 1000;
  const tailSec = clamp(opts.tailSec ?? 2.5, 1.5, 3.5);
  const rng = new Xoshiro128(opts.seed ?? 8191);
  const vacuumStartIndex = Math.round(riserSec * sr);
  const impactIndex = vacuumStartIndex + Math.round(vacuumSec * sr);
  const n = impactIndex + Math.round(tailSec * sr);
  const left = new Float32Array(n);
  const right = new Float32Array(n);

  // (1) Riser: unison saw sweeping up >= 7 semitones through an opening resonant ZDF low-pass, narrowing to centre.
  const nr = vacuumStartIndex;
  const startHz = opts.riserStartHz ?? 220;
  const semis = Math.max(7, opts.riserSemitones ?? 12);
  const u = (t: number): number => clamp(t / riserSec, 0, 1);
  const width = (t: number): number => 1 - 0.85 * u(t);
  const tone = renderUnisonVoice((t) => startHz * pow(2, (semis / 12) * u(t)), nr, { sampleRate: sr, shape: opts.riserShape ?? 'saw', spread: width, seed: rng.nextU32() });
  const wash = { mid: whiteNoise(nr, rng), side: whiteNoise(nr, rng) };
  const cutoff = (t: number): number => velocityToCutoffHz(u(t), 300, 8000);
  const riser: Stereo = {
    left: new CytomicSvf({ mode: 'lp', sampleRate: sr, q: 1.6 }).processBuffer(tone.left, cutoff),
    right: new CytomicSvf({ mode: 'lp', sampleRate: sr, q: 1.6 }).processBuffer(tone.right, cutoff),
  };
  const washMid = filtered(wash.mid, 'bp', (t) => velocityToCutoffHz(u(t), 600, 9000), sr, 0.9);
  const washSide = filtered(wash.side, 'bp', (t) => velocityToCutoffHz(u(t), 600, 9000), sr, 0.9);
  for (let i = 0; i < nr; i++) {
    const t = i / sr;
    const env = 0.04 + 0.96 * u(t) * u(t);
    const fade = Math.min(1, (nr - i) / (0.002 * sr)); // 2 ms hard-cut ramp into the vacuum
    const s = washSide[i] * width(t);
    riser.left[i] = (riser.left[i] * 0.55 + (washMid[i] + s) * 0.35) * env * fade;
    riser.right[i] = (riser.right[i] * 0.55 + (washMid[i] - s) * 0.35) * env * fade;
  }

  // (3) Four-layer hit, all starting at impactIndex.
  const layerLen = (sec: number): number => Math.min(n - impactIndex, Math.round(sec * sr));
  const ns = layerLen(0.025);
  const snapRaw = filtered(filtered(filtered(filtered(whiteNoise(ns, rng), 'hp', 3400, sr), 'hp', 3400, sr), 'lp', 8000, sr), 'lp', 8000, sr);
  const snap = peakNormalize(snapRaw.map((v, i) => v * exp(-i / (0.004 * sr)) * Math.min(1, i / (0.0003 * sr)) * Math.min(1, (ns - i) / (0.002 * sr))), 1.0);

  const na = layerLen(0.25);
  const airGain = 0.42 * pow(10, (opts.airDb ?? 0) / 20);
  const airEnv = (i: number): number => Math.min(1, i / (0.002 * sr)) * exp(-i / (0.07 * sr)) * Math.min(1, (na - i) / (0.01 * sr));
  const airBand = (x: Float32Array): Float32Array => filtered(filtered(filtered(filtered(x, 'hp', 10500, sr), 'hp', 10500, sr), 'lp', 17000, sr), 'lp', 17000, sr);
  const airL = airBand(whiteNoise(na, rng));
  const airR = airBand(whiteNoise(na, rng));
  const air: Stereo = { left: peakNormalize(airL.map((v, i) => v * airEnv(i)), airGain), right: peakNormalize(airR.map((v, i) => v * airEnv(i)), airGain) };

  const nb = layerLen(0.3);
  const modes = [
    [180, 0.09],
    [330, 0.07],
    [560, 0.05],
    [870, 0.035],
  ] as const;
  const bodyNoise = filtered(whiteNoise(nb, rng), 'bp', 450, sr, 0.8);
  const body = new Float32Array(nb);
  const modePhase = new Float64Array(modes.length);
  for (let i = 0; i < nb; i++) {
    const t = i / sr;
    let v = bodyNoise[i] * 0.5 * exp(-t / 0.05);
    for (let m = 0; m < modes.length; m++) {
      v += sin(modePhase[m]) * exp(-t / modes[m][1]) * 0.35;
      modePhase[m] += (TAU * modes[m][0]) / sr;
    }
    body[i] = v * Math.min(1, i / (0.001 * sr)) * Math.min(1, (nb - i) / (0.02 * sr));
  }
  peakNormalize(body, 0.6);

  const nsub = layerLen(0.6);
  const sub = new Float32Array(nsub);
  let subPhase = 0;
  for (let i = 0; i < nsub; i++) {
    const t = i / sr;
    sub[i] = sin(subPhase) * Math.min(1, t / 0.003) * exp(-t / 0.2) * Math.min(1, (nsub - i) / (0.03 * sr)) * 0.85;
    subPhase += (TAU * HERO_SUB_DROP_HZ(t)) / sr;
  }

  // (4) Bloom: body + air + a little snap into a pre-delayed true-stereo space, wet only.
  const sendLen = Math.max(nb, na, ns);
  const sendL = new Float32Array(sendLen);
  const sendR = new Float32Array(sendLen);
  for (let i = 0; i < sendLen; i++) {
    const c = (i < ns ? snap[i] * 0.25 : 0) + (i < nb ? body[i] * 0.8 : 0);
    sendL[i] = c + (i < na ? air.left[i] * 0.6 : 0);
    sendR[i] = c + (i < na ? air.right[i] * 0.6 : 0);
  }
  const ir = getAcousticSpaceIr(opts.space ?? 'vast_sanctuary', sr, clamp(opts.preDelayMs ?? 35, 25, 50));
  const wet = trueStereoReverbWet(sendL, sendR, ir);
  const nbl = Math.min(wet.left.length, n - impactIndex);
  const bloom: Stereo = { left: wet.left.slice(0, nbl).map((v) => v * 0.55), right: wet.right.slice(0, nbl).map((v) => v * 0.55) };

  for (let i = 0; i < nr; i++) {
    left[i] += riser.left[i];
    right[i] += riser.right[i];
  }
  const addMono = (x: Float32Array): void => {
    for (let i = 0; i < x.length; i++) {
      left[impactIndex + i] += x[i];
      right[impactIndex + i] += x[i];
    }
  };
  const addStereo = (x: Stereo): void => {
    for (let i = 0; i < x.left.length; i++) {
      left[impactIndex + i] += x.left[i];
      right[impactIndex + i] += x.right[i];
    }
  };
  addMono(snap);
  addMono(body);
  addMono(sub);
  addStereo(air);
  addStereo(bloom);

  const duck = new Float32Array(n).fill(1);
  const floor = pow(10, -30 / 20);
  const ramp = Math.round(0.003 * sr);
  const hold = Math.round(0.2 * sr);
  const release = 0.15 * sr;
  for (let i = vacuumStartIndex - ramp; i < n; i++) {
    if (i < vacuumStartIndex) duck[i] = 1 - (1 - floor) * ((i - (vacuumStartIndex - ramp)) / ramp);
    else if (i < impactIndex) duck[i] = floor;
    else if (i < impactIndex + hold) duck[i] = 0.5;
    else duck[i] = 1 - 0.5 * exp(-(i - impactIndex - hold) / release);
  }

  return { left, right, sampleRate: sr, vacuumStartIndex, impactIndex, duck, stems: { riser, snap, air, body, sub, bloom } };
}

// ---------------------------------------------------------------------------------------------------------------
// Law S5 cartridge-group palettes and the showcase score

export type CartridgeGroup = 'A' | 'B' | 'C' | 'D' | 'E';

export interface CartridgeSonicPalette {
  group: CartridgeGroup;
  label: string;
  musicalPalette: string;
  heroImpact: string;
  spatial: string;
  padShape: OscShape;
  unisonVoices: number;
  detuneCents: number;
  /** Slow pad vibrato depth (integrated phase), cents. */
  wowCents: number;
  riserSec: number;
  vacuumMs: number;
  space: AcousticSpace;
  airDb: number;
  /** Four chords as MIDI note numbers. */
  chords: readonly (readonly number[])[];
}

export const CARTRIDGE_SONIC_PALETTES: Readonly<Record<CartridgeGroup, CartridgeSonicPalette>> = {
  A: {
    group: 'A',
    label: 'Neo-Y2K / Chrome / Zine',
    musicalPalette: 'Glossy 7-voice supersaw chords, FM glass bells, liquid resonant arps, tape-stop transitions',
    heroImpact: 'Reverse metallic shimmer riser -> 80 ms tape-vacuum -> chrome shing + clipped 808 sub',
    spatial: 'Ultra-wide M/S gloss, bright 12-18 kHz air sheen',
    padShape: 'saw',
    unisonVoices: 7,
    detuneCents: 18,
    wowCents: 3,
    riserSec: 1.0,
    vacuumMs: 80,
    space: 'open_mountain_ridge',
    airDb: 3,
    chords: [[53, 60, 64, 67, 72], [50, 57, 60, 65, 69], [55, 62, 65, 70, 74], [52, 59, 64, 67, 71]],
  },
  B: {
    group: 'B',
    label: 'Engraving / Woodblock / Riso',
    musicalPalette: 'Bowed cello/contrabass stems, felt piano, low horn fifths, taiko/frame drum, burin/paper textures',
    heroImpact: 'Breath/bow crescendo -> hard silence -> dry woodblock/iron crack + deep concert bass drum',
    spatial: 'Intimate dry centre transient + warm cathedral tail',
    padShape: 'morph',
    unisonVoices: 5,
    detuneCents: 9,
    wowCents: 4,
    riserSec: 1.4,
    vacuumMs: 160,
    space: 'vast_sanctuary',
    airDb: -2,
    chords: [[55, 60, 63, 67], [51, 56, 60, 63], [53, 58, 62, 65], [50, 55, 59, 62]],
  },
  C: {
    group: 'C',
    label: 'Breakcore / Telemetry / CRT',
    musicalPalette: 'Sliced acoustic 160+ BPM breaks, ZDF-swept Reese bass, cold crystalline chimes',
    heroImpact: 'Stutter-gate pitch riser -> 1-beat hard mute -> crisp snare/glass crack + mono sub-drop',
    spatial: 'Razor-sharp transient crest, ping-pong micro-delays',
    padShape: 'saw',
    unisonVoices: 6,
    detuneCents: 12,
    wowCents: 2,
    riserSec: 0.8,
    vacuumMs: 176, // one eighth note at 170 BPM
    space: 'blasted_rock_tunnel',
    airDb: 0,
    chords: [[53, 56, 60, 63, 67], [49, 56, 60, 65], [46, 53, 56, 61], [48, 55, 58, 65]],
  },
  D: {
    group: 'D',
    label: 'Cauchy Noir / Sakuga / 3D',
    musicalPalette: 'Widescreen orchestral brass/string swells, cinematic braams, taiko ensembles, dispersive glass harmonics',
    heroImpact: '1.5 s coaxial harmonic riser -> 120 ms hitstop vacuum -> whoosh, steel-ring, sub-boom',
    spatial: 'Widest dynamic range (LRA >= 11 LU), huge stereo bloom',
    padShape: 'saw',
    unisonVoices: 7,
    detuneCents: 14,
    wowCents: 3,
    riserSec: 1.5,
    vacuumMs: 120,
    space: 'vast_sanctuary',
    airDb: 1,
    chords: [[50, 57, 62, 65, 69], [46, 53, 58, 62, 65], [48, 55, 60, 64, 67], [45, 52, 57, 61, 64]],
  },
  E: {
    group: 'E',
    label: 'Liminal / Sfumato / Torch',
    musicalPalette: 'Slowed felt piano, detuned tape choir/harmonium pads, music-box celesta, real room-tone air beds',
    heroImpact: 'Reverse vocal/reverb suction -> uncanny hush -> soft sub-thump + long shimmering bioluminescent tail',
    spatial: 'Lush 10-16 kHz breath/air halo, subtle tape wow/flutter',
    padShape: 'morph',
    unisonVoices: 5,
    detuneCents: 20,
    wowCents: 6,
    riserSec: 1.8,
    vacuumMs: 200,
    space: 'vast_sanctuary',
    airDb: 2,
    chords: [[52, 59, 64, 66, 71], [48, 55, 60, 64, 67], [45, 52, 57, 60, 64], [47, 54, 59, 62, 66]],
  },
};

export interface ShowcaseCue {
  startSec: number;
  durationSec: number;
  layer: 'pad' | 'bass' | 'air_bed' | 'riser' | 'vacuum' | 'impact' | 'bloom';
  /** Law S1: what the audience feels. */
  communicates: string;
}

export interface ShowcaseScore extends MasteredCinemaAudio {
  group: CartridgeGroup;
  climaxSec: number;
  cueSheet: ShowcaseCue[];
}

/** Piecewise-linear interpolation over `[t, value]` knots. */
function knots(pts: readonly (readonly [number, number])[]): (t: number) => number {
  return (t) => {
    if (t <= pts[0][0]) return pts[0][1];
    for (let i = 1; i < pts.length; i++) {
      if (t <= pts[i][0]) {
        const [t0, v0] = pts[i - 1];
        const [t1, v1] = pts[i];
        return v0 + ((v1 - v0) * (t - t0)) / Math.max(1e-9, t1 - t0);
      }
    }
    return pts[pts.length - 1][1];
  };
}

/** Showcase voicing tuned against Gate 9 Acoustic Sight (`tools/sakugra-gate/src/acousticSight.ts`) for groups A-E. */
const SHOWCASE_SHELF_DB = 10;
const SHOWCASE_SCOOP_DB = -4;
const SHOWCASE_SNAP_GAIN = 2.4;
const SHOWCASE_BOOM_ATTACK_MS = 45;

/**
 * A mastered 12-16 s showcase cue for a cartridge group: hushed opening pad -> building chords + mono bass ->
 * one Law S2 hero chain landing at 70 % of the runtime -> blooming climax -> settling outro. Every sustained note
 * moves cutoff (louder = brighter), width and pitch drift. Mastered to `targetLufs` (default -14) at <= -1 dBTP.
 */
export function composeShowcaseScoreStereo(opts: { group?: CartridgeGroup; durationSec?: number; sampleRate?: number; seed?: number; targetLufs?: number } = {}): ShowcaseScore {
  const group = opts.group ?? 'D';
  const pal = CARTRIDGE_SONIC_PALETTES[group];
  const sr = opts.sampleRate ?? FOLEY_SAMPLE_RATE;
  const D = clamp(opts.durationSec ?? 14, 12, 16);
  const n = Math.floor(D * sr);
  const rng = new Xoshiro128(opts.seed ?? 1414);
  const climaxSec = 0.7 * D;

  const chain = renderHeroImpactChain({ sampleRate: sr, riserSec: pal.riserSec, vacuumMs: pal.vacuumMs, space: pal.space, airDb: pal.airDb, riserShape: pal.padShape, seed: rng.nextU32() });
  const chainStart = Math.round(climaxSec * sr) - chain.impactIndex;
  const riserSec = chain.vacuumStartIndex / sr;
  const vacuumSec = (chain.impactIndex - chain.vacuumStartIndex) / sr;

  // Dynamic arc: hushed opening, build, climax bloom, settle (drives level AND cutoff: louder = brighter).
  const swell = knots([
    [0, 0.05],
    [0.3 * D, 0.12],
    [climaxSec - vacuumSec - riserSec, 0.45],
    [climaxSec, 0.6],
    [climaxSec + 0.4, 1.0],
    [0.88 * D, 0.55],
    [D, 0.04],
  ]);
  const duckAt = (i: number): number => {
    const j = i - chainStart;
    return j >= 0 && j < chain.duck.length ? chain.duck[j] : 1;
  };

  const padL = new Float32Array(n);
  const padR = new Float32Array(n);
  const bass = new Float32Array(n);
  const bounds = [0, 0.3 * D, 0.5 * D, climaxSec, 0.85 * D, D];
  const wowDepth = pal.wowCents / 1731.234; // cents -> frequency ratio (ln2 / 1200)
  const cueSheet: ShowcaseCue[] = [];
  for (let c = 0; c < 5; c++) {
    const chord = pal.chords[c % 4]; // fifth section returns home to the first chord
    const t0 = bounds[c];
    const segEnd = bounds[c + 1];
    const i0 = Math.floor(t0 * sr);
    const len = Math.min(n - i0, Math.floor((segEnd - t0 + 0.35) * sr));
    for (let k = 0; k < chord.length; k++) {
      const hz = midiHz(chord[k]);
      const v = renderUnisonVoice((t) => hz * (1 + wowDepth * sin(TAU * (0.37 + 0.11 * k) * (t + t0))), len, {
        sampleRate: sr,
        shape: pal.padShape,
        morph: (t) => 0.3 + 0.4 * swell(t + t0),
        voices: pal.unisonVoices,
        detuneCents: pal.detuneCents,
        seed: rng.nextU32(),
      });
      for (let i = 0; i < len; i++) {
        const t = i / sr;
        const env = Math.min(1, t / 0.25) * clamp((segEnd - t0 + 0.35 - t) / 0.35, 0, 1) / chord.length;
        padL[i0 + i] += v.left[i] * env;
        padR[i0 + i] += v.right[i] * env;
      }
    }
    let m = chord[0] - 12;
    while (midiHz(m) >= 90) m -= 12;
    const b = renderPolyBlepOsc(midiHz(m), len, { sampleRate: sr, shape: 'saw', phase0: rng.nextFloat() });
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      bass[i0 + i] += b[i] * Math.min(1, t / 0.08) * clamp((segEnd - t0 + 0.35 - t) / 0.35, 0, 1);
    }
    cueSheet.push({ startSec: t0, durationSec: segEnd - t0, layer: 'pad', communicates: c === 0 ? 'a held breath before the story starts' : c >= 3 ? 'the world opening wide after the blow' : 'pressure building toward something inevitable' });
  }

  // Pad bus: swell-driven ZDF low-pass (louder = brighter), width swell, then a true-stereo space.
  const padCut = (t: number): number => velocityToCutoffHz(swell(t), 350, 9000);
  // Crispy harmonic sweep: after the low-pass, a 2.5 kHz high shelf lifts the upper partials as the cutoff opens
  // and a broad 800 Hz scoop keeps dense 5-note voicings from boxing up the body band.
  const svf = (mode: SvfMode, gainDb: number, q?: number): CytomicSvf => new CytomicSvf({ mode, sampleRate: sr, gainDb, q, smoothMs: 0 });
  const crisp = (x: Float32Array): Float32Array =>
    svf('highshelf', SHOWCASE_SHELF_DB).processBuffer(svf('bell', SHOWCASE_SCOOP_DB, 0.6).processBuffer(new CytomicSvf({ mode: 'lp', sampleRate: sr, q: 0.9 }).processBuffer(x, padCut), 800), 2500);
  const fpL = crisp(padL);
  const fpR = crisp(padR);
  const fb = new CytomicSvf({ mode: 'lp', sampleRate: sr, q: 1.1 }).processBuffer(bass, (t) => 120 + 380 * swell(t));
  const padWet = trueStereoReverbWet(fpL, fpR, getAcousticSpaceIr(pal.space, sr));
  const airBed = { l: filtered(filtered(whiteNoise(n, rng), 'hp', 9000, sr), 'hp', 9000, sr), r: filtered(filtered(whiteNoise(n, rng), 'hp', 9000, sr), 'hp', 9000, sr) };

  const left = new Float32Array(n);
  const right = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const s = swell(t);
    const g = s * s * duckAt(i);
    const w = 0.55 + 0.45 * s; // width swells with the arc
    const pm = (fpL[i] + fpR[i]) * 0.5;
    const ps = ((fpL[i] - fpR[i]) * 0.5) * w;
    left[i] = (pm + ps + padWet.left[i] * 0.35) * g * 0.9 + fb[i] * g * 0.28 + airBed.l[i] * g * 0.2;
    right[i] = (pm - ps + padWet.right[i] * 0.35) * g * 0.9 + fb[i] * g * 0.28 + airBed.r[i] * g * 0.2;
  }
  // The hit cracks first: the dry snap rings alone while body and sub swell in under it, so the blow reads as a
  // 5 ms / 50 ms transient (Gate 9 crest) right out of the vacuum instead of a sub-heavy thud.
  const { snap, body, sub } = chain.stems;
  for (let j = 0; j < chain.left.length; j++) {
    const i = chainStart + j;
    if (i < 0 || i >= n) continue;
    const k = j - chain.impactIndex;
    let hit = 0;
    if (k >= 0) {
      const swellIn = Math.min(1, k / (SHOWCASE_BOOM_ATTACK_MS * sr / 1000)) ** 2;
      hit = (k < snap.length ? snap[k] * (SHOWCASE_SNAP_GAIN - 1) : 0) - (1 - swellIn) * ((k < body.length ? body[k] : 0) + (k < sub.length ? sub[k] : 0));
    }
    left[i] += (chain.left[j] + hit) * 0.8;
    right[i] += (chain.right[j] + hit) * 0.8;
  }

  cueSheet.push(
    { startSec: 0, durationSec: D, layer: 'bass', communicates: 'a floor under the feet, centred and steady' },
    { startSec: 0, durationSec: D, layer: 'air_bed', communicates: 'open space and light around the image' },
    { startSec: chainStart / sr, durationSec: riserSec, layer: 'riser', communicates: 'everything narrowing toward one point' },
    { startSec: chainStart / sr + riserSec, durationSec: vacuumSec, layer: 'vacuum', communicates: 'the breath held before the strike' },
    { startSec: climaxSec, durationSec: 0.6, layer: 'impact', communicates: 'the decisive blow lands' },
    { startSec: climaxSec, durationSec: (chain.left.length - chain.impactIndex) / sr, layer: 'bloom', communicates: 'awe spreading out after the blow' },
  );
  cueSheet.sort((a, b) => a.startSec - b.startSec);

  const mastered = masterCueList({ cues: [], durationSec: D, sampleRate: sr, musicBed: { left, right }, targetLufs: opts.targetLufs ?? -14 });
  return { ...mastered, group, climaxSec, cueSheet };
}

/**
 * Stage 2: offline zero-phase filtering (forward-backward Butterworth, `filtfilt`), plus the
 * 1-Euro filter, which is for live preview only and never touches an export.
 *
 * Also the conditioning that has to happen before a linear filter can be trusted: frames
 * are put on a uniform clock, left/right limb swaps are undone, and low-confidence samples
 * are bridged from their confident neighbours.
 */
import { PI, SQRT2, pow, sin, tan } from '@sakugra/contracts';
import { LM, N_POSE, POSE_STRIDE, unmirrorLandmarks, type LandmarkTrack } from './landmarks.ts';
import { median } from './math3.ts';

export interface Biquad {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

/**
 * Low-pass Butterworth of even `order` as second-order sections (bilinear transform with
 * pre-warping). With `zeroPhase` the design cutoff is raised so that the forward-backward
 * result, whose magnitude is the square of one pass, has its -3 dB point at `cutoff_hz`.
 */
export function butterworthSos(order: number, cutoff_hz: number, fs_hz: number, zeroPhase = false): Biquad[] {
  if (order < 2 || order % 2 !== 0) throw new Error('butterworthSos: order must be even and >= 2');
  if (!(cutoff_hz > 0 && cutoff_hz < fs_hz / 2)) throw new Error(`butterworthSos: cutoff ${cutoff_hz} Hz must lie below Nyquist ${fs_hz / 2} Hz`);
  let K = tan((PI * cutoff_hz) / fs_hz);
  if (zeroPhase) K /= pow(SQRT2 - 1, 1 / (2 * order));
  const out: Biquad[] = [];
  for (let k = 0; k < order / 2; k++) {
    // section k of the normalised prototype: s^2 + 2 sin(phi_k) s + 1
    const phi = (PI * (2 * k + 1)) / (2 * order);
    const invQ = 2 * sin(phi);
    const norm = 1 / (1 + K * invQ + K * K);
    out.push({ b0: K * K * norm, b1: 2 * K * K * norm, b2: K * K * norm, a1: 2 * (K * K - 1) * norm, a2: (1 - K * invQ + K * K) * norm });
  }
  return out;
}

/** One causal pass of a section cascade, each section started in its steady state for `x[0]`. */
function sosPass(sos: Biquad[], x: Float64Array): Float64Array {
  let cur = x;
  for (const s of sos) {
    const y = new Float64Array(cur.length);
    const c = cur[0];
    let z2 = (s.b2 - s.a2) * c;
    let z1 = (s.b1 - s.a1) * c + z2;
    for (let i = 0; i < cur.length; i++) {
      const xi = cur[i];
      const yi = s.b0 * xi + z1;
      z1 = s.b1 * xi - s.a1 * yi + z2;
      z2 = s.b2 * xi - s.a2 * yi;
      y[i] = yi;
    }
    cur = y;
  }
  return cur;
}

/**
 * Zero-phase forward-backward filtering. The signal is extended at both ends by odd
 * reflection (so a ramp continues as a ramp) before the two passes.
 */
export function filtfilt(sos: Biquad[], x: ArrayLike<number>, padlen?: number): Float64Array {
  const n = x.length;
  if (n === 0) return new Float64Array(0);
  if (n === 1) return Float64Array.of(x[0]);
  const pad = Math.max(0, Math.min(n - 1, padlen ?? 6 * (sos.length * 2 + 1)));
  const ext = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) {
    ext[i] = 2 * x[0] - x[pad - i];
    ext[pad + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  }
  for (let i = 0; i < n; i++) ext[pad + i] = x[i];
  const fwd = sosPass(sos, ext);
  fwd.reverse();
  const back = sosPass(sos, fwd);
  back.reverse();
  return back.slice(pad, pad + n);
}

/** Zero-phase low-pass with its -3 dB point at `cutoff_hz` (stage 2 default: order 4, 7 Hz). */
export function lowpassZeroPhase(x: ArrayLike<number>, fs_hz: number, cutoff_hz = 7, order = 4): Float64Array {
  if (cutoff_hz >= fs_hz / 2) return Float64Array.from(x as ArrayLike<number>);
  const sos = butterworthSos(order, cutoff_hz, fs_hz, true);
  // long enough for the slowest section to settle: about three periods of the cutoff
  return filtfilt(sos, x, Math.ceil((3 * fs_hz) / cutoff_hz));
}

export interface OneEuroParams {
  minCutoff: number;
  beta: number;
  dCutoff: number;
}

/**
 * The 1-Euro defaults, tuned for PIXEL coordinates (`beta` multiplies a speed in px/s).
 * Applied unchanged to MediaPipe's normalized [0..1] landmarks the speed is ~1000x smaller,
 * the adaptive cutoff never opens and the output over-smooths and lags.
 */
export const ONE_EURO_PX: OneEuroParams = { minCutoff: 1.4, beta: 0.04, dCutoff: 1 };

/**
 * Parameters for normalized [0..1] coordinates used as they are (about 1000 px per unit):
 * `beta` is ~10^4 times the px one because speed in units/s is ~10^3 smaller, and the cutoff
 * floor is raised to 3 Hz. Found by a grid search on three synthetic 60 fps tracks (0.6, 1.2
 * and 2 Hz motion, 3 to 5 px noise at 1080 px) for the zero-phase path; it is a trade of
 * noise against lag, not a universal optimum. Pass `frameSizePx` instead to keep
 * `ONE_EURO_PX` and the exact px behaviour.
 */
export const ONE_EURO_NORM: OneEuroParams = { minCutoff: 3, beta: 400, dCutoff: 1 };

/**
 * 1-Euro filter (Casiez, Roussel, Vogel 2012): an adaptive causal low-pass for the LIVE
 * preview only. It has phase lag by construction, so it is never used on the export path
 * (offline, `filterOneEuroZeroPhase` removes the lag).
 *
 * Units: the defaults are for pixels. `frameSizePx` is the pixel size of one normalized unit
 * (image width or height); when given, values are scaled by it on the way in and back on
 * the way out, so the filter behaves exactly as if it ran on pixels of the same motion.
 */
export class OneEuro {
  private x = 0;
  private dx = 0;
  private t: number | null = null;
  readonly minCutoff: number;
  readonly beta: number;
  readonly dCutoff: number;
  readonly frameSizePx: number;

  constructor(minCutoff = ONE_EURO_PX.minCutoff, beta = ONE_EURO_PX.beta, dCutoff = ONE_EURO_PX.dCutoff, frameSizePx = 1) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.frameSizePx = frameSizePx;
  }

  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  filter(v: number, t_s: number): number {
    const s = this.frameSizePx;
    const value = v * s;
    if (this.t === null || t_s <= this.t) {
      this.t = t_s;
      this.x = value;
      this.dx = 0;
      return v;
    }
    const dt = Math.min(t_s - this.t, 0.25);
    this.t = t_s;
    const raw = (value - this.x) / dt;
    this.dx += OneEuro.alpha(this.dCutoff, dt) * (raw - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += OneEuro.alpha(cutoff, dt) * (value - this.x);
    return this.x / s;
  }

  reset(): void {
    this.t = null;
  }
}

/** One causal 1-Euro pass over a uniformly sampled series. */
function oneEuroPass(x: ArrayLike<number>, fs_hz: number, p: OneEuroParams, frameSizePx: number): Float64Array {
  const f = new OneEuro(p.minCutoff, p.beta, p.dCutoff, frameSizePx);
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = f.filter(x[i], i / fs_hz);
  return y;
}

/**
 * Offline zero-phase 1-Euro: one forward pass, then a pass over the reversed result, then
 * reversed again, so the lag of the first pass is undone by the second. Same shape as
 * `lowpassZeroPhase` (uniform series in, `Float64Array` of the same length out). `frameSizePx`
 * as for `OneEuro`; `params` default to `ONE_EURO_PX` (use it with `frameSizePx` for normalized
 * input, or `ONE_EURO_NORM` without).
 */
export function filterOneEuroZeroPhase(x: ArrayLike<number>, fs_hz: number, params: Partial<OneEuroParams> = {}, frameSizePx = 1): Float64Array {
  const p = { ...ONE_EURO_PX, ...params };
  const fwd = oneEuroPass(x, fs_hz, p, frameSizePx);
  fwd.reverse();
  const back = oneEuroPass(fwd, fs_hz, p, frameSizePx);
  back.reverse();
  return back;
}

// ---------------------------------------------------------- landmark conditioning

/**
 * Landmarks on a uniform clock in camera space: x right, y UP, z TOWARD the camera.
 * `img` is in pixels, `world` in metres about the hip midpoint.
 */
export interface DenseLandmarks {
  n: number;
  dt_ms: number;
  t0_ms: number;
  /** n * 33 * 3 */
  img: Float64Array;
  /** n * 33 */
  conf: Float64Array;
  /** n * 33 * 3, or null when the source has no metric landmarks. */
  world: Float64Array | null;
  /** False when the source carries no depth at all (pure 2D tools). */
  has_depth: boolean;
  image: { width: number; height: number };
  view_yaw_deg: number;
}

export interface ConditionOptions {
  /** Zero-phase low-pass cutoff, Hz (ARCHITECTURE: 6 to 8). */
  cutoff_hz: number;
  order: number;
  /** Samples below this confidence are bridged from their neighbours. */
  min_confidence: number;
  repair_swaps: boolean;
  /** Standing cost of an exchanged frame, in units of the clip's typical acceleration residual. */
  swap_bias: number;
}

export const CONDITION_DEFAULTS: ConditionOptions = { cutoff_hz: 7, order: 4, min_confidence: 0.5, repair_swaps: true, swap_bias: 6 };

export interface ConditionDiagnostics {
  frames_in: number;
  frames_uniform: number;
  fps: number;
  swap_frames_repaired: { arms: number; legs: number };
  samples_bridged: number;
  cutoff_hz: number;
}

/** Put a capture on a uniform clock (linear interpolation of the timestamps actually recorded). */
export function toDenseLandmarks(track0: LandmarkTrack): DenseLandmarks {
  const track = unmirrorLandmarks(track0);
  const fr = track.frames;
  const W = track.image.width, H = track.image.height;
  const t0 = fr[0].t_us;
  const diffs: number[] = [];
  for (let i = 1; i < fr.length; i++) diffs.push(fr[i].t_us - fr[i - 1].t_us);
  // a steady camera keeps its exact mean interval (no drift against the frames); an
  // irregular one (lost frames) is put on its median interval
  const med = fr.length > 1 ? median(diffs) : 33333;
  const steady = diffs.every((x) => Math.abs(x - med) <= 0.02 * med);
  const dt_us = fr.length > 1 && steady ? (fr[fr.length - 1].t_us - t0) / (fr.length - 1) : med;
  const n = fr.length > 1 ? Math.floor((fr[fr.length - 1].t_us - t0) / dt_us + 1e-6) + 1 : 1;
  const hasWorld = fr.every((f) => f.pose_world !== null || f.pose === null) && fr.some((f) => f.pose_world !== null);
  const img = new Float64Array(n * N_POSE * 3);
  const conf = new Float64Array(n * N_POSE);
  const world = hasWorld ? new Float64Array(n * N_POSE * 3) : null;
  let anyDepth = false;
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i * dt_us;
    while (j + 1 < fr.length - 1 && fr[j + 1].t_us <= t) j++;
    const a = fr[j];
    const b = fr[Math.min(fr.length - 1, j + 1)];
    let u = b.t_us > a.t_us ? Math.min(1, Math.max(0, (t - a.t_us) / (b.t_us - a.t_us))) : 0;
    // a clock tick that falls on a recorded frame takes that frame alone
    if (u < 1e-3) u = 0;
    else if (u > 1 - 1e-3) u = 1;
    for (let lm = 0; lm < N_POSE; lm++) {
      const pa = a.pose, pb = b.pose;
      const ca = pa ? Math.min(pa[lm * POSE_STRIDE + 3], pa[lm * POSE_STRIDE + 4]) : 0;
      const cb = pb ? Math.min(pb[lm * POSE_STRIDE + 3], pb[lm * POSE_STRIDE + 4]) : 0;
      const src = pa && pb ? null : pa ?? pb;
      const get = (c: number): number => (src ? src[lm * POSE_STRIDE + c] : pa && pb ? pa[lm * POSE_STRIDE + c] * (1 - u) + pb[lm * POSE_STRIDE + c] * u : 0);
      const o = (i * N_POSE + lm) * 3;
      const z = get(2);
      if (z !== 0) anyDepth = true;
      img[o] = get(0) * W;
      img[o + 1] = -get(1) * H;
      img[o + 2] = -z * W;
      conf[i * N_POSE + lm] = pa && pb ? ca * (1 - u) + cb * u : 0;
      if (world) {
        const wa = a.pose_world, wb = b.pose_world;
        const ws = wa && wb ? null : wa ?? wb;
        const gw = (c: number): number => (ws ? ws[lm * 3 + c] : wa && wb ? wa[lm * 3 + c] * (1 - u) + wb[lm * 3 + c] * u : 0);
        world[o] = gw(0);
        world[o + 1] = -gw(1);
        world[o + 2] = -gw(2);
      }
    }
  }
  return { n, dt_ms: dt_us / 1000, t0_ms: t0 / 1000, img, conf, world, has_depth: anyDepth || world !== null, image: { width: W, height: H }, view_yaw_deg: track.camera.view_yaw_deg };
}

const SWAP_GROUPS: { name: 'arms' | 'legs'; left: number[]; right: number[] }[] = [
  { name: 'arms', left: [LM.left_elbow, LM.left_wrist, LM.left_pinky, LM.left_index, LM.left_thumb], right: [LM.right_elbow, LM.right_wrist, LM.right_pinky, LM.right_index, LM.right_thumb] },
  { name: 'legs', left: [LM.left_knee, LM.left_ankle, LM.left_heel, LM.left_foot_index], right: [LM.right_knee, LM.right_ankle, LM.right_heel, LM.right_foot_index] },
];

/**
 * Undo left/right limb swaps. Every frame of a limb pair is either as recorded or exchanged;
 * the labelling of the whole clip is chosen at once (Viterbi over the labels of two
 * consecutive frames) so that the limbs move with the least acceleration, with a small
 * standing cost on "exchanged". Deciding the clip as a whole is what keeps one missed swap
 * from inverting everything after it. `bias` is that standing cost in units of the clip's
 * own typical acceleration residual.
 */
export function repairLimbSwaps(d: DenseLandmarks, bias: number, minConf: number): { arms: number; legs: number } {
  const count = { arms: 0, legs: 0 };
  const n = d.n;
  if (n < 3) return count;
  for (const g of SWAP_GROUPS) {
    const m = g.left.length;
    const at = (i: number, s: number, k: number, side: number, c: number): number => d.img[(i * N_POSE + ((side ^ s) === 1 ? g.right[k] : g.left[k])) * 3 + c];
    const ok = (i: number, k: number): boolean => d.conf[i * N_POSE + g.left[k]] >= minConf && d.conf[i * N_POSE + g.right[k]] >= minConf;
    /** Mean squared constant-velocity residual of frame i under labels (a, b, c) of frames i-2, i-1, i; -1 = no evidence. */
    const resid = (i: number, a: number, b: number, c: number): number => {
      let sum = 0, used = 0;
      for (let k = 0; k < m; k++) {
        if (!ok(i, k) || !ok(i - 1, k) || !ok(i - 2, k)) continue;
        for (let side = 0; side < 2; side++) {
          for (let ax = 0; ax < 2; ax++) {
            const e = at(i, c, k, side, ax) - 2 * at(i - 1, b, k, side, ax) + at(i - 2, a, k, side, ax);
            sum += e * e;
          }
        }
        used++;
      }
      return used >= 2 ? sum / used : -1;
    };
    const base: number[] = [];
    for (let i = 2; i < n; i++) {
      const r = resid(i, 0, 0, 0);
      if (r >= 0) base.push(r);
    }
    if (base.length === 0) continue;
    const floor = (0.002 * d.image.height) ** 2;
    const lambda = bias * Math.max(median(base), floor);
    // state = label(i-1) * 2 + label(i)
    let cost = new Float64Array(4);
    for (let a = 0; a < 2; a++) {
      for (let b = 0; b < 2; b++) {
        let first = 0, used = 0;
        for (let k = 0; k < m; k++) {
          if (!ok(0, k) || !ok(1, k)) continue;
          for (let side = 0; side < 2; side++) for (let ax = 0; ax < 2; ax++) first += (at(1, b, k, side, ax) - at(0, a, k, side, ax)) ** 2;
          used++;
        }
        cost[a * 2 + b] = lambda * (a + b) + (used >= 2 ? first / used : 0);
      }
    }
    const back = new Uint8Array(n * 4);
    for (let i = 2; i < n; i++) {
      const next = new Float64Array(4);
      for (let b = 0; b < 2; b++) {
        for (let c = 0; c < 2; c++) {
          let best = Infinity, arg = 0;
          for (let a = 0; a < 2; a++) {
            const r = resid(i, a, b, c);
            const v = cost[a * 2 + b] + (r >= 0 ? r : 0);
            if (v < best) {
              best = v;
              arg = a;
            }
          }
          next[b * 2 + c] = best + lambda * c;
          back[i * 4 + b * 2 + c] = arg;
        }
      }
      cost = next;
    }
    let state = 0;
    for (let s = 1; s < 4; s++) if (cost[s] < cost[state]) state = s;
    const label = new Uint8Array(n);
    for (let i = n - 1; i >= 2; i--) {
      label[i] = state & 1;
      state = back[i * 4 + state] * 2 + (state >> 1);
    }
    label[1] = state & 1;
    label[0] = state >> 1;
    for (let i = 0; i < n; i++) {
      if (!label[i]) continue;
      for (let k = 0; k < m; k++) {
        const l = (i * N_POSE + g.left[k]) * 3, r = (i * N_POSE + g.right[k]) * 3;
        for (let c = 0; c < 3; c++) {
          const t = d.img[l + c];
          d.img[l + c] = d.img[r + c];
          d.img[r + c] = t;
          if (d.world) {
            const w = d.world[l + c];
            d.world[l + c] = d.world[r + c];
            d.world[r + c] = w;
          }
        }
        const cl = i * N_POSE + g.left[k], cr = i * N_POSE + g.right[k];
        const tc = d.conf[cl];
        d.conf[cl] = d.conf[cr];
        d.conf[cr] = tc;
      }
      count[g.name]++;
    }
  }
  return count;
}

/** Replace low-confidence samples by linear interpolation between confident neighbours (held at the ends). */
export function bridgeGaps(d: DenseLandmarks, minConf: number): number {
  let bridged = 0;
  for (let lm = 0; lm < N_POSE; lm++) {
    let prev = -1;
    let i = 0;
    while (i < d.n) {
      if (d.conf[i * N_POSE + lm] >= minConf) {
        prev = i;
        i++;
        continue;
      }
      let next = i;
      while (next < d.n && d.conf[next * N_POSE + lm] < minConf) next++;
      if (prev < 0 && next >= d.n) break; // never confident: leave as is
      for (let j = i; j < next; j++) {
        const u = prev >= 0 && next < d.n ? (j - prev) / (next - prev) : 0;
        const a = prev >= 0 ? prev : next;
        const b = next < d.n ? next : prev;
        for (const arr of d.world ? [d.img, d.world] : [d.img]) {
          for (let c = 0; c < 3; c++) arr[(j * N_POSE + lm) * 3 + c] = arr[(a * N_POSE + lm) * 3 + c] * (1 - u) + arr[(b * N_POSE + lm) * 3 + c] * u;
        }
        bridged++;
      }
      i = next;
    }
  }
  return bridged;
}

/** Stage 2 on a capture: uniform clock, swap repair, gap bridging, zero-phase Butterworth. */
export function conditionLandmarks(track: LandmarkTrack, o: Partial<ConditionOptions> = {}): { dense: DenseLandmarks; diagnostics: ConditionDiagnostics } {
  const opt = { ...CONDITION_DEFAULTS, ...o };
  const d = toDenseLandmarks(track);
  const swaps = opt.repair_swaps ? repairLimbSwaps(d, opt.swap_bias, opt.min_confidence) : { arms: 0, legs: 0 };
  const bridged = bridgeGaps(d, opt.min_confidence);
  const fs = 1000 / d.dt_ms;
  const cutoff = Math.min(opt.cutoff_hz, 0.45 * fs);
  if (d.n >= 4) {
    const col = new Float64Array(d.n);
    for (const arr of d.world ? [d.img, d.world] : [d.img]) {
      for (let k = 0; k < N_POSE * 3; k++) {
        for (let i = 0; i < d.n; i++) col[i] = arr[i * N_POSE * 3 + k];
        const y = lowpassZeroPhase(col, fs, cutoff, opt.order);
        for (let i = 0; i < d.n; i++) arr[i * N_POSE * 3 + k] = y[i];
      }
    }
  }
  return { dense: d, diagnostics: { frames_in: track.frames.length, frames_uniform: d.n, fps: fs, swap_frames_repaired: swaps, samples_bridged: bridged, cutoff_hz: cutoff } };
}

/** Resample conditioned landmarks onto the pipeline tick (Catmull-Rom positions, linear confidence). */
export function resampleLandmarks(d: DenseLandmarks, tick_ms: number): DenseLandmarks {
  const dur = (d.n - 1) * d.dt_ms;
  const n = Math.floor(dur / tick_ms + 1e-9) + 1;
  const img = new Float64Array(n * N_POSE * 3);
  const conf = new Float64Array(n * N_POSE);
  const world = d.world ? new Float64Array(n * N_POSE * 3) : null;
  const S = N_POSE * 3;
  for (let i = 0; i < n; i++) {
    const f = Math.min(d.n - 1, (i * tick_ms) / d.dt_ms);
    const i1 = Math.min(d.n - 1, Math.floor(f));
    const i2 = Math.min(d.n - 1, i1 + 1);
    const i0 = Math.max(0, i1 - 1);
    const i3 = Math.min(d.n - 1, i2 + 1);
    const u = f - i1;
    const u2 = u * u, u3 = u2 * u;
    const w0 = -0.5 * u3 + u2 - 0.5 * u;
    const w1 = 1.5 * u3 - 2.5 * u2 + 1;
    const w2 = -1.5 * u3 + 2 * u2 + 0.5 * u;
    const w3 = 0.5 * u3 - 0.5 * u2;
    for (const [src, dst] of world ? ([[d.img, img], [d.world!, world]] as const) : ([[d.img, img]] as const)) {
      for (let k = 0; k < S; k++) dst[i * S + k] = w0 * src[i0 * S + k] + w1 * src[i1 * S + k] + w2 * src[i2 * S + k] + w3 * src[i3 * S + k];
    }
    for (let k = 0; k < N_POSE; k++) conf[i * N_POSE + k] = d.conf[i1 * N_POSE + k] * (1 - u) + d.conf[i2 * N_POSE + k] * u;
  }
  return { n, dt_ms: tick_ms, t0_ms: d.t0_ms, img, conf, world, has_depth: d.has_depth, image: d.image, view_yaw_deg: d.view_yaw_deg };
}

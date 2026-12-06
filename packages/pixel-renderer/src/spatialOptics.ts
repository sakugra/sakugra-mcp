/**
 * T2: zero-allocation 2D spatial optics pass (`spatialOptics.ts`).
 *
 * Four composable deterministic operators on an RGBA8 plate, always run in this canonical order:
 * `domainWarp` -> `flutedGlass` -> `directionalSmear` -> `halationBloom`. Work happens in module-level
 * pooled Float32 buffers that only grow (never shrink), so a 60 fps loop that passes `out` allocates
 * nothing per frame. Mirrors `vault/visual/vfx/godot/cartridge_post.gdshader` (same parameters and
 * order; the shader is a single-pass gather approximation of these scatter/IIR passes).
 * Pure TS, no Node imports; trig/exp only through `@sakugra/contracts` detMath.
 */
import { PI, TAU, exp, sin } from '@sakugra/contracts';

export interface DomainWarpOptions {
  /** Peak displacement in px (each extra octave halves it). */
  readonly ampPx: number;
  /** Cycles of the vertical displacement wave across the image width. */
  readonly freqX: number;
  /** Cycles of the horizontal displacement wave across the image height. */
  readonly freqY: number;
  /** Phase in radians (animate this). Default 0. */
  readonly phase?: number;
  /** Nested octaves `1..6` (each doubles frequency, halves amplitude, warps the previous). Default 2. */
  readonly octaves?: number;
}

export interface FlutedGlassOptions {
  /** Cylindrical ribs across the region. */
  readonly ribCount: number;
  /** Peak refraction shift in px at a rib edge. */
  readonly ampPx: number;
  /** Direction across the ribs in radians (`0` = vertical ribs, shift along x). Default 0. */
  readonly angleRad?: number;
  /** Extra blue-vs-green shift in px at a rib edge; red follows Cauchy `n = A + B / lambda^2`. Default 0. */
  readonly dispersionPx?: number;
  /** Pixel rect `[x0, x1) x [y0, y1)` behind the glass. Default: the whole image. */
  readonly region?: { readonly x0: number; readonly y0: number; readonly x1: number; readonly y1: number };
  /** Per-texel mask (`w * h`): only texels with `mask[k] !== 0` are behind glass. */
  readonly mask?: Uint8Array;
}

export interface DirectionalSmearOptions {
  /** Direction the streaks trail toward, radians in image space (x right, y down). */
  readonly angleRad: number;
  /** Trail length in px (where the trail has decayed by `exp(-decay)`). */
  readonly lengthPx: number;
  /** Exponential falloff over `lengthPx`. Default 3 (trail is ~5% at `lengthPx`). */
  readonly decay?: number;
  /** `0..1` blend toward the max(plate, trail) long exposure. Default 1. */
  readonly mix?: number;
  /** Only texels with Rec.601 luma >= this (`0..1`) emit trails. Default 0. */
  readonly lumaThreshold?: number;
}

export interface HalationBloomOptions {
  /** Luma (`0..1`) where halation starts (soft knee up to 1). */
  readonly threshold: number;
  /** Tight glow radius in px (two separable box passes = tent); the neon outer glow is 3x wider. */
  readonly radiusPx: number;
  /** Additive glow gain. */
  readonly strength: number;
  /** Glow tint (`0..1` per channel). Default white. */
  readonly tintRgb?: readonly [number, number, number];
}

export interface SpatialOpticsOptions {
  readonly domainWarp?: DomainWarpOptions;
  readonly flutedGlass?: FlutedGlassOptions;
  readonly directionalSmear?: DirectionalSmearOptions;
  readonly halationBloom?: HalationBloomOptions;
  /** Write RGBA8 here (`w * h * 4`; may be the input buffer itself). Default: a new buffer. */
  readonly out?: Uint8Array;
}

// ------------------------------------------------------------------ deterministic sine LUT

const LUT_N = 4096;
const SIN_LUT = new Float64Array(LUT_N + 1);
for (let i = 0; i <= LUT_N; i++) SIN_LUT[i] = sin((i * TAU) / LUT_N);

/** Linear-interpolated 4096-entry sine table built from detMath `sin` (fast, bit-identical everywhere). */
export function lutSin(x: number): number {
  const t = x * (LUT_N / TAU);
  const i = Math.floor(t);
  const j = ((i % LUT_N) + LUT_N) % LUT_N;
  return SIN_LUT[j] + (SIN_LUT[j + 1] - SIN_LUT[j]) * (t - i);
}

// Cauchy dispersion: channel shift is proportional to 1/lambda^2 relative to green (B = +1, G = 0).
const INV2 = (um: number): number => 1 / (um * um);
const CAUCHY_K: readonly [number, number, number] = [
  (INV2(0.65) - INV2(0.55)) / (INV2(0.45) - INV2(0.55)),
  0,
  1,
];

// ------------------------------------------------------------------ pooled scratch

let coreN = 0;
let A = new Float32Array(0);
let B = new Float32Array(0);
let haloN = 0;
let HA = new Float32Array(0);
let HB = new Float32Array(0);
let HC = new Float32Array(0);
let allocations = 0;

/** Pool introspection: texel capacity and how many times the pool has (re)allocated. */
export function spatialOpticsPoolStats(): { readonly capacityTexels: number; readonly haloCapacityTexels: number; readonly allocations: number } {
  return { capacityTexels: coreN, haloCapacityTexels: haloN, allocations };
}

function ensureCore(n: number): void {
  if (n <= coreN) return;
  coreN = n;
  A = new Float32Array(n * 4);
  B = new Float32Array(n * 4);
  allocations++;
}

function ensureHalo(n: number): void {
  if (n <= haloN) return;
  haloN = n;
  HA = new Float32Array(n * 3);
  HB = new Float32Array(n * 3);
  HC = new Float32Array(n * 3);
  allocations++;
}

const WHITE: readonly [number, number, number] = [1, 1, 1];
const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const cosD = (a: number): number => sin(a + PI * 0.5);

/** Bilinear clamp-to-edge sample of one channel of a 4-channel float image. */
function tap1(src: Float32Array, w: number, h: number, x: number, y: number, c: number): number {
  x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 < w - 1 ? x0 + 1 : x0;
  const y1 = y0 < h - 1 ? y0 + 1 : y0;
  const fx = x - x0;
  const fy = y - y0;
  const a = src[(y0 * w + x0) * 4 + c];
  const b = src[(y0 * w + x1) * 4 + c];
  const d = src[(y1 * w + x0) * 4 + c];
  const e = src[(y1 * w + x1) * 4 + c];
  const top = a + (b - a) * fx;
  return top + (d + (e - d) * fx - top) * fy;
}

function tap4(src: Float32Array, w: number, h: number, x: number, y: number, dst: Float32Array, o: number): void {
  for (let c = 0; c < 4; c++) dst[o + c] = tap1(src, w, h, x, y, c);
}

// ------------------------------------------------------------------ operators

function domainWarp(src: Float32Array, dst: Float32Array, w: number, h: number, o: DomainWarpOptions): void {
  const oct = Math.max(1, Math.min(6, Math.floor(o.octaves ?? 2)));
  const ph = o.phase ?? 0;
  const ky = (TAU * o.freqY) / h;
  const kx = (TAU * o.freqX) / w;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let px = x;
      let py = y;
      let a = o.ampPx;
      let s = 1;
      for (let k = 0; k < oct; k++) {
        const ox = a * lutSin(ky * s * py + ph + k * 1.7);
        const oy = a * lutSin(kx * s * px + ph * 1.3 + k * 2.9);
        px += ox;
        py += oy;
        a *= 0.5;
        s *= 2;
      }
      tap4(src, w, h, px, py, dst, (y * w + x) * 4);
    }
  }
}

function flutedGlass(src: Float32Array, dst: Float32Array, w: number, h: number, o: FlutedGlassOptions): void {
  for (let i = 0; i < w * h * 4; i++) dst[i] = src[i];
  if (o.mask && o.mask.length !== w * h) throw new Error(`flutedGlass.mask has ${o.mask.length} bytes, need ${w * h}`);
  const r = o.region;
  const x0 = r ? Math.max(0, Math.floor(r.x0)) : 0;
  const y0 = r ? Math.max(0, Math.floor(r.y0)) : 0;
  const x1 = r ? Math.min(w, Math.ceil(r.x1)) : w;
  const y1 = r ? Math.min(h, Math.ceil(r.y1)) : h;
  if (x1 <= x0 || y1 <= y0) return;
  const ang = o.angleRad ?? 0;
  const ca = cosD(ang);
  const sa = sin(ang);
  // Rib period from the region's extent across the ribs.
  const ux = x0 * ca, uX = x1 * ca, vy = y0 * sa, vY = y1 * sa;
  const umin = Math.min(ux, uX) + Math.min(vy, vY);
  const umax = Math.max(ux, uX) + Math.max(vy, vY);
  const period = (umax - umin) / Math.max(1, o.ribCount);
  if (!(period > 0)) return;
  const disp = o.dispersionPx ?? 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const k = y * w + x;
      if (o.mask && !o.mask[k]) continue;
      const t = ((x + 0.5) * ca + (y + 0.5) * sa - umin) / period;
      const tf = t - Math.floor(t) - 0.5; // [-0.5, 0.5) across one rib
      const n = 2 * tf; // cylinder surface slope proxy in [-1, 1)
      const prof = (0.5 * n) / Math.sqrt(1 - 0.75 * n * n); // refraction grows toward the rib edge, |prof| <= 1
      const at = tf < 0 ? -tf : tf;
      const edge = clamp01((at - 0.42) / 0.08);
      const shade = (0.92 + 0.16 * (0.5 - at)) * (1 - 0.35 * edge * edge * (3 - 2 * edge));
      const spec = 0.07 * clamp01(1 - (tf + 0.36 < 0 ? -(tf + 0.36) : tf + 0.36) / 0.05);
      const oc = k * 4;
      for (let c = 0; c < 3; c++) {
        const off = o.ampPx * prof + disp * n * CAUCHY_K[c];
        dst[oc + c] = tap1(src, w, h, x - off * ca, y - off * sa, c) * shade + spec;
      }
      const offG = o.ampPx * prof;
      dst[oc + 3] = tap1(src, w, h, x - offG * ca, y - offG * sa, 3);
    }
  }
}

/** Trail column/row step: `dst` already holds the upstream line, linear-interpolated across `frac`. */
function smearLine(src: Float32Array, dst: Float32Array, i: number, j0: number, j1: number, frac: number, valid: boolean, k: number, thr: number): void {
  const o = i * 4;
  const lum = 0.299 * src[o] + 0.587 * src[o + 1] + 0.114 * src[o + 2];
  const emit = lum >= thr;
  for (let c = 0; c < 4; c++) {
    const e = emit ? src[o + c] : 0;
    let p = 0;
    if (valid) {
      const a = dst[j0 * 4 + c];
      p = (a + (dst[j1 * 4 + c] - a) * frac) * k;
    }
    dst[o + c] = e > p ? e : p;
  }
}

function directionalSmear(src: Float32Array, dst: Float32Array, w: number, h: number, o: DirectionalSmearOptions): void {
  const len = Math.max(1e-3, o.lengthPx);
  const decay = o.decay ?? 3;
  const mix = clamp01(o.mix ?? 1);
  const thr = o.lumaThreshold ?? 0;
  const ca = cosD(o.angleRad);
  const sa = sin(o.angleRad);
  const aca = ca < 0 ? -ca : ca;
  const asa = sa < 0 ? -sa : sa;
  if (aca >= asa) {
    // March columns along the trail; the upstream texel is one column back, `sa / |ca|` rows up.
    const sx = ca >= 0 ? 1 : -1;
    const dy = sa / aca;
    const k = exp((-decay * (1 / aca)) / len);
    for (let xi = 0; xi < w; xi++) {
      const x = sx > 0 ? xi : w - 1 - xi;
      const px = x - sx;
      for (let y = 0; y < h; y++) {
        const py = y - dy;
        const valid = px >= 0 && px < w && py >= 0 && py <= h - 1;
        const r0 = valid ? Math.floor(py) : 0;
        const r1 = r0 < h - 1 ? r0 + 1 : r0;
        smearLine(src, dst, y * w + x, r0 * w + px, r1 * w + px, py - r0, valid, k, thr);
      }
    }
  } else {
    const sy = sa >= 0 ? 1 : -1;
    const dx = ca / asa;
    const k = exp((-decay * (1 / asa)) / len);
    for (let yi = 0; yi < h; yi++) {
      const y = sy > 0 ? yi : h - 1 - yi;
      const py = y - sy;
      for (let x = 0; x < w; x++) {
        const px = x - dx;
        const valid = py >= 0 && py < h && px >= 0 && px <= w - 1;
        const c0 = valid ? Math.floor(px) : 0;
        const c1 = c0 < w - 1 ? c0 + 1 : c0;
        smearLine(src, dst, y * w + x, py * w + c0, py * w + c1, px - c0, valid, k, thr);
      }
    }
  }
  for (let i = 0; i < w * h * 4; i++) {
    const s = src[i];
    const t = dst[i];
    dst[i] = t > s ? s + mix * (t - s) : s;
  }
}

/** Running-sum box blur of a 3-channel buffer along x (`axis` 0) or y (`axis` 1); off-image is black. */
function box3(src: Float32Array, dst: Float32Array, w: number, h: number, r: number, axis: 0 | 1): void {
  const inv = 1 / (2 * r + 1);
  const lines = axis === 0 ? h : w;
  const len = axis === 0 ? w : h;
  const stride = axis === 0 ? 3 : w * 3;
  for (let l = 0; l < lines; l++) {
    const base = axis === 0 ? l * w * 3 : l * 3;
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let i = 0; i <= r && i < len; i++) s += src[base + i * stride + c];
      for (let i = 0; i < len; i++) {
        dst[base + i * stride + c] = s * inv;
        const add = i + r + 1;
        const rem = i - r;
        if (add < len) s += src[base + add * stride + c];
        if (rem >= 0) s -= src[base + rem * stride + c];
      }
    }
  }
}

/** Separable tent (box twice per axis) of `buf` in place, using `tmp`. */
function tent3(buf: Float32Array, tmp: Float32Array, w: number, h: number, r: number): void {
  box3(buf, tmp, w, h, r, 0);
  box3(tmp, buf, w, h, r, 0);
  box3(buf, tmp, w, h, r, 1);
  box3(tmp, buf, w, h, r, 1);
}

function halationBloom(img: Float32Array, w: number, h: number, o: HalationBloomOptions): void {
  const n = w * h;
  ensureHalo(n);
  const thr = o.threshold;
  const knee = Math.max(1e-6, 1 - thr);
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const q = i * 3;
    const l = 0.299 * img[p] + 0.587 * img[p + 1] + 0.114 * img[p + 2];
    const wgt = clamp01((l - thr) / knee) * img[p + 3];
    HA[q] = img[p] * wgt;
    HA[q + 1] = img[p + 1] * wgt;
    HA[q + 2] = img[p + 2] * wgt;
  }
  const r = Math.max(1, Math.round(o.radiusPx));
  tent3(HA, HB, w, h, r);
  for (let i = 0; i < n * 3; i++) HC[i] = HA[i];
  tent3(HC, HB, w, h, r * 3);
  const t = o.tintRgb ?? WHITE;
  const g = o.strength;
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const q = i * 3;
    let m = 0;
    for (let c = 0; c < 3; c++) {
      const add = g * t[c] * (0.45 * HA[q + c] + 0.75 * HC[q + c]);
      img[p + c] += add;
      if (add > m) m = add;
    }
    if (m > img[p + 3]) img[p + 3] = m > 1 ? 1 : m;
  }
}

// ------------------------------------------------------------------ entry point

/**
 * Run the enabled operators over `rgba` (`w * h * 4`) in canonical order and return RGBA8.
 * With no operator enabled the output is byte-identical to the input.
 */
export function applySpatialOpticsPass(rgba: Uint8Array, w: number, h: number, opts: SpatialOpticsOptions = {}): Uint8Array {
  if (!(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0)) throw new Error(`applySpatialOpticsPass: bad size ${w}x${h}`);
  const n = w * h;
  if (rgba.length !== n * 4) throw new Error(`applySpatialOpticsPass: rgba has ${rgba.length} bytes, need ${n * 4}`);
  const out = opts.out ?? new Uint8Array(n * 4);
  if (out.length !== n * 4) throw new Error(`applySpatialOpticsPass: out has ${out.length} bytes, need ${n * 4}`);
  ensureCore(n);
  let src = A;
  let dst = B;
  let tmp = A;
  for (let i = 0; i < n * 4; i++) src[i] = rgba[i] / 255;
  if (opts.domainWarp && opts.domainWarp.ampPx !== 0) {
    domainWarp(src, dst, w, h, opts.domainWarp);
    tmp = src;
    src = dst;
    dst = tmp;
  }
  if (opts.flutedGlass && opts.flutedGlass.ribCount > 0) {
    flutedGlass(src, dst, w, h, opts.flutedGlass);
    tmp = src;
    src = dst;
    dst = tmp;
  }
  if (opts.directionalSmear && opts.directionalSmear.lengthPx > 0) {
    directionalSmear(src, dst, w, h, opts.directionalSmear);
    tmp = src;
    src = dst;
    dst = tmp;
  }
  if (opts.halationBloom && opts.halationBloom.strength > 0) halationBloom(src, w, h, opts.halationBloom);
  for (let i = 0; i < n * 4; i++) {
    const v = src[i];
    out[i] = v <= 0 ? 0 : v >= 1 ? 255 : Math.floor(v * 255 + 0.5);
  }
  return out;
}

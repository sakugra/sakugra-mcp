/**
 * T5: contour spark reveal (`contourReveal.ts`).
 *
 * Extracts ordered silhouette / ridge polylines from a cartridge surface field (`sdf` zero-crossings plus
 * non-max-suppressed `mag` ridges, `rim` as strength) or from a plain RGBA plate, sorted outward from a
 * focus. `renderContourSparkRevealFrame` animates comet sparks racing along them, leaving luminous etched
 * lines, then blooms the shaded plate outward from the focus behind a radial FBM-feathered front.
 * Pure TS, no Node imports; trig/exp only through `@sakugra/contracts` detMath, hashes are integer ops.
 */
import { TAU, exp, sin } from '@sakugra/contracts';
import type { CartridgeSurfaceField } from './cartridgeBridge.ts';

export interface ContourExtractOptions {
  /** Focus `[fx, fy]` in `0..1` of the image; polylines are sorted and oriented outward from it. Default `[0.5, 0.5]`. */
  readonly focusRel?: readonly [number, number];
  /** Interior ridge threshold on the `0..1` edge strength. Default 0.3. */
  readonly ridgeThreshold?: number;
  /** Chains with fewer points are dropped. Default 4. */
  readonly minPoints?: number;
  /** Keep at most this many polylines (nearest the focus first). Default 256. */
  readonly maxPolylines?: number;
}

export interface ContourPolyline {
  /** Pixel-centre `x, y` pairs, starting at the end nearest the focus. */
  readonly points: Float32Array;
  /** Cumulative arc length (px) at each point; `cum[0] = 0`. */
  readonly cum: Float32Array;
  readonly length: number;
  readonly closed: boolean;
  /** Distance (px) from the focus to the nearest point. */
  readonly focusDist: number;
  /** Mean `0..1` edge strength along the chain (silhouette = 1). */
  readonly strength: number;
}

export interface ContourPolylineSet {
  readonly w: number;
  readonly h: number;
  /** Focus in px. */
  readonly focus: readonly [number, number];
  /** Sorted by `focusDist` ascending. */
  readonly polylines: readonly ContourPolyline[];
  readonly totalLength: number;
}

export interface ContourRevealFrameParams {
  readonly contours: ContourPolylineSet;
  /** The fully shaded cartridge plate (`w * h * 4`) the fill blooms into. */
  readonly shadedRgba: Uint8Array;
  /** `0..1` (clamped). `0` = background only; `1` = the shaded plate (+ `etchHold` lines). */
  readonly progress: number;
  /** Comet sparks `N`: the first one per polyline leads the etch front, the rest race over etched lines. Default 24. */
  readonly sparks?: number;
  /** Comet tail length in px. Default 18. */
  readonly segLen?: number;
  /** Laps per unit progress for the racing sparks. Default 2.5. */
  readonly segSpeed?: number;
  /** Deterministic star twinkles on etched vertices. Default 32. */
  readonly twinkles?: number;
  /** Progress where every etch front has finished. Default 0.7. */
  readonly sparkEnd?: number;
  /** Progress where the fill bloom starts. Default 0.45. */
  readonly fillStart?: number;
  /** FBM feather of the fill front, as a fraction of the max focus radius. Default 0.18. */
  readonly feather?: number;
  /** Soft edge width of the fill front (same units). Default 0.08. */
  readonly softness?: number;
  /** Fraction of the etched glow kept once filled. Default 0.25. */
  readonly etchHold?: number;
  /** Etched line colour (`0..255`). Default warm white. */
  readonly etchRgb?: readonly [number, number, number];
  /** Spark / twinkle colour (`0..255`). Default white. */
  readonly sparkRgb?: readonly [number, number, number];
  /** Background RGBA (`0..255`). Default transparent black. */
  readonly background?: readonly [number, number, number, number];
  readonly seed?: number;
  /** Write RGBA8 here (`w * h * 4`) instead of allocating. */
  readonly out?: Uint8Array;
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (a: number, b: number, x: number): number => {
  if (!(b > a)) return x >= b ? 1 : 0;
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};

/** Integer hash of `(x, y, seed)` to `[0, 1)`. */
function hash(x: number, y: number, s: number): number {
  let h = Math.imul(x | 0, 0x27d4eb2d) ^ Math.imul(y | 0, 0x165667b1) ^ Math.imul(s | 0, 0x2f6b4a3d);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

// ------------------------------------------------------------------ extraction

const NB = [1, 0, 0, 1, -1, 0, 0, -1, 1, 1, -1, 1, -1, -1, 1, -1];

/** Edge strength per texel (`0` = not an edge): `solid` boundary = 1, else NMS ridges of `mag >= thr`. */
function edgeStrength(w: number, h: number, solid: Uint8Array, gx: ArrayLike<number>, gy: ArrayLike<number>, mag: ArrayLike<number>, thr: number, interiorOnly: boolean, rim?: ArrayLike<number>): Float32Array {
  const s = new Float32Array(w * h);
  const at = (x: number, y: number): number => (x < 0 || y < 0 || x >= w || y >= h ? 0 : mag[y * w + x]);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      if (solid[k] && ((x > 0 && !solid[k - 1]) || (x < w - 1 && !solid[k + 1]) || (y > 0 && !solid[k - w]) || (y < h - 1 && !solid[k + w]))) {
        s[k] = 1;
        continue;
      }
      if (interiorOnly && !solid[k]) continue;
      const m = mag[k];
      if (!(m >= thr && m > 0)) continue;
      const gl = Math.sqrt(gx[k] * gx[k] + gy[k] * gy[k]);
      if (gl > 1e-9) {
        const dx = Math.round(gx[k] / gl);
        const dy = Math.round(gy[k] / gl);
        if (!(m >= at(x + dx, y + dy) && m > at(x - dx, y - dy))) continue;
      }
      s[k] = rim && rim[k] > m ? rim[k] : m;
    }
  }
  return s;
}

/** Link 8-connected edge texels into chains (endpoints first, then loops), oriented and sorted from the focus. */
function trace(w: number, h: number, str: Float32Array, o: ContourExtractOptions): ContourPolylineSet {
  const fr = o.focusRel ?? [0.5, 0.5];
  const fx = fr[0] * w;
  const fy = fr[1] * h;
  const minPts = Math.max(2, o.minPoints ?? 4);
  const seen = new Uint8Array(w * h);
  const lines: ContourPolyline[] = [];
  const nb = (x: number, y: number, i: number): number => {
    const xx = x + NB[i];
    const yy = y + NB[i + 1];
    return xx < 0 || yy < 0 || xx >= w || yy >= h ? -1 : yy * w + xx;
  };
  const walk = (k0: number): void => {
    const pts: number[] = [];
    let sum = 0;
    for (let k = k0; k >= 0; ) {
      seen[k] = 1;
      const x = k % w;
      const y = (k - x) / w;
      pts.push(x + 0.5, y + 0.5);
      sum += str[k];
      let next = -1;
      for (let i = 0; i < 16 && next < 0; i += 2) {
        const q = nb(x, y, i);
        if (q >= 0 && str[q] > 0 && !seen[q]) next = q;
      }
      k = next;
    }
    const np = pts.length / 2;
    if (np < minPts) return;
    const closed = np > 2 && Math.abs(pts[0] - pts[np * 2 - 2]) <= 1 && Math.abs(pts[1] - pts[np * 2 - 1]) <= 1;
    let best = 0;
    let bd = Infinity;
    for (let i = 0; i < np; i++) {
      const d = (pts[i * 2] - fx) ** 2 + (pts[i * 2 + 1] - fy) ** 2;
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    const n = closed ? np + 1 : np;
    const P = new Float32Array(n * 2);
    const flip = !closed && (pts[np * 2 - 2] - fx) ** 2 + (pts[np * 2 - 1] - fy) ** 2 < (pts[0] - fx) ** 2 + (pts[1] - fy) ** 2;
    for (let i = 0; i < n; i++) {
      const j = closed ? (best + i) % np : flip ? np - 1 - i : i;
      P[i * 2] = pts[j * 2];
      P[i * 2 + 1] = pts[j * 2 + 1];
    }
    const cum = new Float32Array(n);
    let L = 0;
    for (let i = 1; i < n; i++) {
      const dx = P[i * 2] - P[i * 2 - 2];
      const dy = P[i * 2 + 1] - P[i * 2 - 1];
      L += Math.sqrt(dx * dx + dy * dy);
      cum[i] = L;
    }
    lines.push({ points: P, cum, length: L, closed, focusDist: Math.sqrt(bd), strength: sum / np });
  };
  const deg = (k: number): number => {
    const x = k % w;
    const y = (k - x) / w;
    let c = 0;
    for (let i = 0; i < 16; i += 2) {
      const q = nb(x, y, i);
      if (q >= 0 && str[q] > 0) c++;
    }
    return c;
  };
  for (let k = 0; k < w * h; k++) if (str[k] > 0 && !seen[k] && deg(k) === 1) walk(k);
  for (let k = 0; k < w * h; k++) if (str[k] > 0 && !seen[k]) walk(k);
  lines.sort((a, b) => a.focusDist - b.focusDist || b.length - a.length);
  const polylines = lines.slice(0, Math.max(0, o.maxPolylines ?? 256));
  let totalLength = 0;
  for (const p of polylines) totalLength += p.length;
  return { w, h, focus: [fx, fy], polylines, totalLength };
}

/** Ordered contour polylines of a cartridge surface field: silhouette (`sdf` zero-crossing) + interior ridges. */
export function extractSurfaceContours(field: CartridgeSurfaceField, opts: ContourExtractOptions = {}): ContourPolylineSet {
  const { w, h } = field;
  const solid = new Uint8Array(w * h);
  for (let k = 0; k < w * h; k++) solid[k] = field.sdf[k] <= 0 ? 1 : 0;
  return trace(w, h, edgeStrength(w, h, solid, field.gx, field.gy, field.mag, opts.ridgeThreshold ?? 0.3, true, field.rim), opts);
}

/** Ordered contour polylines of an RGBA8 plate: alpha silhouette + Sobel luma ridges (normalised to the max). */
export function extractImageContours(rgba: Uint8Array, w: number, h: number, opts: ContourExtractOptions = {}): ContourPolylineSet {
  if (!(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0)) throw new Error(`extractImageContours: bad size ${w}x${h}`);
  if (rgba.length !== w * h * 4) throw new Error(`extractImageContours: rgba has ${rgba.length} bytes, need ${w * h * 4}`);
  const n = w * h;
  const lum = new Float32Array(n);
  const solid = new Uint8Array(n);
  for (let k = 0; k < n; k++) {
    lum[k] = (0.299 * rgba[k * 4] + 0.587 * rgba[k * 4 + 1] + 0.114 * rgba[k * 4 + 2]) / 255;
    solid[k] = rgba[k * 4 + 3] >= 128 ? 1 : 0;
  }
  const L = (x: number, y: number): number => lum[(y < 0 ? 0 : y >= h ? h - 1 : y) * w + (x < 0 ? 0 : x >= w ? w - 1 : x)];
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const mag = new Float32Array(n);
  let mx = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      gx[k] = L(x + 1, y - 1) + 2 * L(x + 1, y) + L(x + 1, y + 1) - L(x - 1, y - 1) - 2 * L(x - 1, y) - L(x - 1, y + 1);
      gy[k] = L(x - 1, y + 1) + 2 * L(x, y + 1) + L(x + 1, y + 1) - L(x - 1, y - 1) - 2 * L(x, y - 1) - L(x + 1, y - 1);
      mag[k] = Math.sqrt(gx[k] * gx[k] + gy[k] * gy[k]);
      if (mag[k] > mx) mx = mag[k];
    }
  }
  if (mx > 0) for (let k = 0; k < n; k++) mag[k] /= mx;
  return trace(w, h, edgeStrength(w, h, solid, gx, gy, mag, opts.ridgeThreshold ?? 0.3, false), opts);
}

// ------------------------------------------------------------------ reveal frame

let poolN = 0;
let E = new Float32Array(0);
let S = new Float32Array(0);
let noiseKey = '';
let NOISE = new Float32Array(0);

function valueNoise(x: number, y: number, s: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  let fx = x - xi;
  let fy = y - yi;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  const a = hash(xi, yi, s);
  const top = a + (hash(xi + 1, yi, s) - a) * fx;
  const c = hash(xi, yi + 1, s);
  const bot = c + (hash(xi + 1, yi + 1, s) - c) * fx;
  return top + (bot - top) * fy;
}

/** Cached 4-octave FBM in `[0, 1]` for this size + seed. */
function fbmField(w: number, h: number, seed: number): Float32Array {
  const key = `${w}x${h}:${seed}`;
  if (key === noiseKey) return NOISE;
  NOISE = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      let amp = 0.5;
      let f = 1 / 32;
      for (let o = 0; o < 4; o++) {
        v += amp * valueNoise(x * f, y * f, seed + o * 101);
        amp *= 0.5;
        f *= 2;
      }
      NOISE[y * w + x] = v / 0.9375;
    }
  }
  noiseKey = key;
  return NOISE;
}

/** Radial tent^2 splat; `add` accumulates, otherwise keeps the max. Weights below 1/32 are dropped. */
function splat(buf: Float32Array, w: number, h: number, x: number, y: number, r: number, amp: number, add: boolean): void {
  const x0 = Math.max(0, Math.floor(x - r));
  const x1 = Math.min(w - 1, Math.floor(x + r));
  const y0 = Math.max(0, Math.floor(y - r));
  const y1 = Math.min(h - 1, Math.floor(y + r));
  for (let yy = y0; yy <= y1; yy++) {
    for (let xx = x0; xx <= x1; xx++) {
      const dx = xx + 0.5 - x;
      const dy = yy + 0.5 - y;
      const t = 1 - Math.sqrt(dx * dx + dy * dy) / r;
      if (t * t < 1 / 32) continue;
      const k = yy * w + xx;
      const v = amp * t * t;
      if (add) buf[k] += v;
      else if (v > buf[k]) buf[k] = v;
    }
  }
}

/** Point at arc length `s` (clamped) on a polyline. */
function pointAt(pl: ContourPolyline, s: number, out: [number, number]): void {
  const c = pl.cum;
  const n = c.length;
  if (s <= 0 || n < 2) {
    out[0] = pl.points[0];
    out[1] = pl.points[1];
    return;
  }
  let lo = 0;
  let hi = n - 1;
  if (s >= c[hi]) {
    out[0] = pl.points[hi * 2];
    out[1] = pl.points[hi * 2 + 1];
    return;
  }
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (c[m] <= s) lo = m;
    else hi = m;
  }
  const t = (s - c[lo]) / (c[hi] - c[lo] || 1);
  out[0] = pl.points[lo * 2] + (pl.points[hi * 2] - pl.points[lo * 2]) * t;
  out[1] = pl.points[lo * 2 + 1] + (pl.points[hi * 2 + 1] - pl.points[lo * 2 + 1]) * t;
}

/**
 * One frame of the contour spark reveal. Etched pixels and fill coverage only grow with `progress`;
 * the same params always give the same bytes.
 */
export function renderContourSparkRevealFrame(params: ContourRevealFrameParams): Uint8Array {
  const { w, h, focus, polylines } = params.contours;
  const n = w * h;
  const sh = params.shadedRgba;
  if (sh.length !== n * 4) throw new Error(`renderContourSparkRevealFrame: shadedRgba has ${sh.length} bytes, need ${n * 4}`);
  const out = params.out ?? new Uint8Array(n * 4);
  if (out.length !== n * 4) throw new Error(`renderContourSparkRevealFrame: out has ${out.length} bytes, need ${n * 4}`);
  const p = clamp01(params.progress);
  const N = Math.max(0, Math.floor(params.sparks ?? 24));
  const segLen = Math.max(0, params.segLen ?? 18);
  const segSpeed = params.segSpeed ?? 2.5;
  const T = Math.max(0, Math.floor(params.twinkles ?? 32));
  const sparkEnd = clamp01(params.sparkEnd ?? 0.7);
  const fillStart = Math.min(0.999, Math.max(0, params.fillStart ?? 0.45));
  const feather = Math.max(0, params.feather ?? 0.18);
  const soft = Math.max(1e-3, params.softness ?? 0.08);
  const hold = clamp01(params.etchHold ?? 0.25);
  const eRgb = params.etchRgb ?? [255, 236, 190];
  const sRgb = params.sparkRgb ?? [255, 255, 255];
  const bg = params.background ?? [0, 0, 0, 0];
  const seed = params.seed ?? 1;

  if (n > poolN) {
    poolN = n;
    E = new Float32Array(n);
    S = new Float32Array(n);
  }
  E.fill(0, 0, n);
  S.fill(0, 0, n);

  // Fill front position: u = 0 nothing filled, u = 1 everything filled.
  const u = clamp01((p - fillStart) / (1 - fillStart));
  const sparkAlpha = 1 - smooth(sparkEnd, Math.min(1, sparkEnd + 0.15), p);
  let dMax = 1e-6;
  for (const pl of polylines) if (pl.focusDist > dMax) dMax = pl.focusDist;
  const travel = Math.max(1e-6, 0.6 * sparkEnd);
  const pt: [number, number] = [0, 0];
  const P = polylines.length;
  const heads = new Float64Array(P);
  const starts = new Float64Array(P);

  // Etched lines: max-blended, a hot glow trails right behind the front.
  for (let q = 0; q < P; q++) {
    const pl = polylines[q];
    starts[q] = 0.4 * sparkEnd * (pl.focusDist / dMax);
    const H = clamp01((p - starts[q]) / travel) * pl.length;
    heads[q] = H;
    if (!(H > 0)) continue;
    const base = 0.55 + 0.45 * pl.strength;
    // Fixed 0.5 px arc stations (plus the moving head) so earlier frames' deposits are a subset of later ones.
    const steps = Math.ceil(H / 0.5);
    for (let st = 0; st <= steps; st++) {
      const s = Math.min(H, st * 0.5);
      pointAt(pl, s, pt);
      splat(E, w, h, pt[0], pt[1], 1.3, base * (1 + 0.8 * exp(-(H - s) / 12)), false);
    }
  }

  // Comet sparks: lap 0 rides the etch front, later laps race over the already-etched part.
  if (sparkAlpha > 0 && P > 0) {
    for (let j = 0; j < N; j++) {
      const q = j % P;
      const pl = polylines[q];
      const H = heads[q];
      if (!(H > 0) || !(pl.length > 0)) continue;
      let pos = H;
      let amp = sparkAlpha * (1 - (H / pl.length) ** 8);
      if (j >= P) {
        const r = hash(j, 7, seed) * pl.length + (p - starts[q]) * segSpeed * pl.length;
        pos = r - Math.floor(r / pl.length) * pl.length;
        if (pos > H) continue;
        amp = sparkAlpha * 0.8;
      }
      if (!(amp > 0)) continue;
      const steps = Math.max(1, Math.ceil(segLen / 0.75));
      for (let st = 0; st <= steps; st++) {
        const s = pos - (segLen * st) / steps;
        if (s < 0) break;
        const f = 1 - st / steps;
        pointAt(pl, s, pt);
        splat(S, w, h, pt[0], pt[1], st === 0 ? 2.2 : 1.2, amp * f * f, true);
      }
    }
  }

  // Twinkles: four-point stars on etched vertices, never fully dark once lit.
  const fade = 1 - u * (1 - hold);
  for (let t = 0; t < T && P > 0; t++) {
    const q = Math.floor(hash(t, 1, seed) * P);
    const pl = polylines[q];
    const H = heads[q];
    const vi = Math.floor(hash(t, 2, seed) * pl.cum.length);
    if (!(H > 0) || pl.cum[vi] > H) continue;
    const tw = 0.35 + 0.65 * (0.5 + 0.5 * sin(TAU * (p * (3 + 4 * hash(t, 4, seed)) + hash(t, 3, seed))));
    const amp = 0.9 * tw * fade;
    const x = pl.points[vi * 2];
    const y = pl.points[vi * 2 + 1];
    splat(S, w, h, x, y, 1.6, amp, true);
    for (let a = 1; a <= 4; a++) {
      const v = amp * 0.8 * (1 - a / 5) ** 2;
      splat(S, w, h, x + a, y, 0.75, v, true);
      splat(S, w, h, x - a, y, 0.75, v, true);
      splat(S, w, h, x, y + a, 0.75, v, true);
      splat(S, w, h, x, y - a, 0.75, v, true);
    }
  }

  // Composite: radial + FBM-feathered fill front, then additive glow.
  const noise = fbmField(w, h, seed);
  let rMax = 0;
  for (const [cx, cy] of [[0, 0], [w, 0], [0, h], [w, h]]) rMax = Math.max(rMax, Math.sqrt((cx - focus[0]) ** 2 + (cy - focus[1]) ** 2));
  rMax = Math.max(rMax, 1e-6);
  const lo = -feather / 2 - soft;
  const front = lo + u * (1 + feather / 2 + soft - lo);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      const dx = x + 0.5 - focus[0];
      const dy = y + 0.5 - focus[1];
      const v = Math.sqrt(dx * dx + dy * dy) / rMax + feather * (noise[k] - 0.5);
      const t = clamp01((front - v) / soft);
      const f = t * t * (3 - 2 * t);
      const e = E[k] * (1 - f * (1 - hold));
      const sp = S[k];
      const o = k * 4;
      for (let c = 0; c < 3; c++) {
        const val = bg[c] + (sh[o + c] - bg[c]) * f + eRgb[c] * e + sRgb[c] * sp;
        out[o + c] = val <= 0 ? 0 : val >= 255 ? 255 : Math.floor(val + 0.5);
      }
      const baseA = bg[3] + (sh[o + 3] - bg[3]) * f;
      const glowA = 255 * (e + sp > 1 ? 1 : e + sp);
      const a = baseA > glowA ? baseA : glowA;
      out[o + 3] = a <= 0 ? 0 : a >= 255 ? 255 : Math.floor(a + 0.5);
    }
  }
  return out;
}

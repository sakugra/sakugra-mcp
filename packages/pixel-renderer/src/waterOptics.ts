/**
 * Procedural Zero-AI Water Optics: Perspective-Foreshortened Shimmer & 5-Rule Wave-Muddled Reflections. MIT open-core safe.
 * Outputs are two-drum ink densities (`blue`, `red` in 0..1) plus `clarity` C (0 = stochastic FM grain, 1 = crisp threshold);
 * `waterRgba` composites them onto warm-white paper for non-drum renders. All trig/exp goes through `detMath`.
 */
import { PI, atan2, clamp01, exp, pow, sin, smoothFalloff, smoothstep } from '@sakugra/contracts';

export interface RisoDrumSample {
  readonly blue: number;
  readonly red: number;
  readonly clarity: number;
}

/** Two-ink palette (sRGB bytes): Warm-White paper, Soy-Blue and Fluorescent-Red drums. */
export const WATER_WARM_WHITE: readonly number[] = [0xfa, 0xf6, 0xee];
export const WATER_SOY_BLUE: readonly number[] = [0x19, 0x33, 0x5a];
export const WATER_FLUO_RED: readonly number[] = [0xf9, 0x48, 0x39];
/** Reflected stars stay hidden wherever `starEclipse` exceeds this. */
export const STAR_ECLIPSE_THRESHOLD = 0.25;

const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
/** Subtractive blue-carve: a red-lit pixel never keeps near-solid blue, so crests stay punchy instead of plum-muddy. */
const carve = (b: number, r: number): number => (r >= 0.36 && b > 0.85 ? 0.85 : b);

// ------------------------------------------------------------------ foreshortened shimmer

export interface ForeshortenedWaterShimmerParams {
  readonly u: number;
  readonly v: number;
  readonly horizonY: number;
  readonly bottomY: number;
  readonly waveSpeedT: number;
  /** Column of the light source (moon, lantern, sun) whose glitter path lies on the water. */
  readonly emitterX: number;
  readonly emitterRadius: number;
  readonly subBass?: number;
}

export interface WaterShimmerSample extends RisoDrumSample {
  readonly depth: number;
  readonly wave: number;
  readonly rippleU: number;
  /** Pure Warm-White glitter core (blue 0, red 0.28, C = 1 so the thin red thresholds away to bare paper). */
  readonly core: boolean;
}

export function evalForeshortenedWaterShimmer(p: ForeshortenedWaterShimmerParams): WaterShimmerSample {
  const dv = p.v - p.horizonY;
  const depth = clamp01(dv / Math.max(1, p.bottomY - p.horizonY));
  // Perspective phase: 24 / (0.08 + depth) packs crests tight at the horizon and spreads them toward the viewer.
  const wave = sin(24 / (0.08 + depth) - p.waveSpeedT + 2.5 * sin(p.u * 0.05));
  const rippleU = p.u + wave * (1.2 + 4.5 * depth) * (1 + 0.25 * (p.subBass ?? 0));
  const nearHoriz = exp(-Math.max(0, dv) / 24);
  let b = 0.89 - 0.48 * nearHoriz + 0.04 * wave;
  let r = 0.48 * nearHoriz + 0.14 * (1 - depth);
  let core = false;
  const dCol = Math.abs(rippleU - p.emitterX), width = p.emitterRadius * (0.9 - 0.28 * depth);
  if (dCol < width * 1.45) {
    const m = exp(-Math.max(0, dCol - width * 0.55) / 14);
    if (wave > 0.16 - 0.42 * m) {
      core = dCol < width * 0.44 && wave > 0.6;
      b = core ? 0 : mix(b, 0.05, m * 0.9);
      r = core ? 0.28 : Math.max(r, 0.98 * m);
    } else r = Math.max(r, 0.58 * m);
  }
  r = clamp01(r);
  return { blue: carve(clamp01(b), r), red: r, clarity: core ? 1 : 0, depth, wave, rippleU, core };
}

/** Composite drum densities onto Warm-White paper (multiplied translucent inks) into `out[o..o+3]`; C snaps densities solid/none. */
export function waterRgba(s: RisoDrumSample, out: Uint8Array = new Uint8Array(4), o = 0): Uint8Array {
  const c = clamp01(s.clarity), crisp = (d: number): number => mix(clamp01(d), d >= 0.5 ? 1 : 0, c);
  const b = crisp(s.blue), r = crisp(s.red);
  for (let k = 0; k < 3; k++) {
    out[o + k] = Math.round(WATER_WARM_WHITE[k] * (1 - b * (1 - WATER_SOY_BLUE[k] / 255)) * (1 - r * (1 - WATER_FLUO_RED[k] / 255)));
  }
  out[o + 3] = 255;
  return out;
}

// ------------------------------------------------------------------ reflected-form fields

/** One tap of a reflected form at refracted coords. `sdf` is signed px (negative inside); the rest are 0..1 presences/tints. */
export interface ReflectionTap {
  readonly sdf: number;
  readonly tint?: number;
  readonly fin?: number;
  readonly finRay?: number;
  readonly strand?: number;
  readonly strandTint?: number;
}
/** Continuous outline-free Smooth-SDF callback: return a signed distance, or a full tap for fins/strands. */
export type ReflectionFieldFn = (u: number, v: number) => number | ReflectionTap;

export interface ReflectionJoint { readonly x: number; readonly y: number; readonly r: number }
/** Polar veil-fin rooted at (rx, ry), opening along unit (ux, uy); `forked` notches the centre like a twin-lobe tail. */
export interface ReflectionFin {
  readonly rx: number; readonly ry: number;
  readonly ux: number; readonly uy: number;
  readonly L: number; readonly halfAng: number; readonly rays: number;
  readonly forked?: boolean;
}
export interface ReflectionStrand {
  readonly x0: number; readonly y0: number; readonly r0: number;
  readonly x1: number; readonly y1: number; readonly r1: number;
  readonly tint: number;
}
export interface SpineFinsStrands {
  readonly spine: readonly ReflectionJoint[];
  readonly fins?: readonly ReflectionFin[];
  readonly strands?: readonly ReflectionStrand[];
  readonly tint?: number;
}

let segH = 0; // segment parameter of the last `segDist` call (avoids a tuple per tap)
function segDist(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax, dy = by - ay, qx = px - ax, qy = py - ay, l2 = dx * dx + dy * dy;
  const h = l2 > 0 ? clamp01((qx * dx + qy * dy) / l2) : 0;
  segH = h;
  const ex = qx - dx * h, ey = qy - dy * h;
  return Math.sqrt(ex * ex + ey * ey);
}

const sfsBoundsCache = new WeakMap<SpineFinsStrands, readonly [number, number, number, number]>();
function getSpineFinsStrandsBounds(d: SpineFinsStrands): readonly [number, number, number, number] {
  const hit = sfsBoundsCache.get(d);
  if (hit) return hit;
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  const grow = (x: number, y: number, pad: number): void => {
    if (x - pad < minX) minX = x - pad;
    if (y - pad < minY) minY = y - pad;
    if (x + pad > maxX) maxX = x + pad;
    if (y + pad > maxY) maxY = y + pad;
  };
  for (const j of d.spine) grow(j.x, j.y, j.r + 2);
  for (const f of d.fins ?? []) grow(f.rx, f.ry, f.L * 1.08 + 4);
  for (const s of d.strands ?? []) {
    const pad = Math.max(s.r0, s.r1) + 3;
    grow(s.x0, s.y0, pad);
    grow(s.x1, s.y1, pad);
  }
  const b: readonly [number, number, number, number] = [minX, minY, maxX, maxY];
  sfsBoundsCache.set(d, b);
  return b;
}

/** Evaluate a spine (tapered capsule chain) + polar veil-fins + slender strands descriptor at (u, v). */
export function evalSpineFinsStrands(d: SpineFinsStrands, u: number, v: number, t = 0): ReflectionTap {
  const [minX, minY, maxX, maxY] = getSpineFinsStrandsBounds(d);
  if (u < minX || u > maxX || v < minY || v > maxY) return { sdf: 1e6, tint: d.tint ?? 0, fin: 0, finRay: 0.5, strand: 0, strandTint: 0 };
  const sp = d.spine;
  let sdf = 1e6;
  if (sp.length === 1) sdf = segDist(u, v, sp[0].x, sp[0].y, sp[0].x, sp[0].y) - sp[0].r;
  for (let i = 0; i + 1 < sp.length; i++) {
    const dist = segDist(u, v, sp[i].x, sp[i].y, sp[i + 1].x, sp[i + 1].y);
    sdf = Math.min(sdf, dist - (sp[i].r + (sp[i + 1].r - sp[i].r) * segH));
  }
  let fin = 0, finRay = 0.5;
  const fins = d.fins ?? [];
  for (let fi = 0; fi < fins.length; fi++) {
    const f = fins[fi], qx = u - f.rx, qy = v - f.ry, al = qx * f.ux + qy * f.uy;
    if (al <= -4) continue;
    const rad = Math.sqrt(qx * qx + qy * qy);
    if (rad > f.L * 1.06) continue;
    const ang = atan2(qy * f.ux - qx * f.uy, Math.max(0.1, al)) + 0.08 * sin(rad * 0.11 - t * 1.5 + fi);
    const q = Math.abs(ang) / f.halfAng;
    if (q >= 1) continue;
    const q4 = q * q * q * q;
    const Lr = f.forked
      ? f.L * (0.26 + 0.74 * pow(sin(q * PI * 0.86), 0.75)) * Math.sqrt(clamp01(1 - q4 * q4))
      : f.L * Math.sqrt(clamp01(1 - q4));
    if (rad > Lr) continue;
    // 16 px radial feather so veil-fins dissolve into the ripples instead of ending on a rim.
    const edge = smoothstep(0, 16, Lr - rad) * smoothFalloff(0.68, 1, q);
    if (edge > fin) { fin = edge; finRay = 0.5 + 0.5 * sin(ang * f.rays); }
  }
  let strand = 0, strandTint = 0;
  for (const s of d.strands ?? []) {
    const dist = segDist(u, v, s.x0, s.y0, s.x1, s.y1), reach = s.r0 + (s.r1 - s.r0) * segH + 2.4;
    const sv = dist < reach ? smoothFalloff(0, reach, dist) : 0;
    if (sv > strand) { strand = sv; strandTint = s.tint; }
  }
  return { sdf, tint: d.tint ?? 0, fin, finRay, strand, strandTint };
}

// ------------------------------------------------------------------ 5-rule muddled reflection

export interface MuddledWaterReflectionParams {
  readonly u: number;
  readonly v: number;
  readonly t: number;
  readonly field: ReflectionFieldFn | SpineFinsStrands;
  /** Caller turbulence sample in -1..1 (e.g. a cloud LUT remapped); default 0. */
  readonly turb?: number;
  /** Rule 1 feather width, clamped to 9..16 px; default 9.5. */
  readonly featherPx?: number;
  readonly waterBlue?: number;
  readonly waterRed?: number;
}

export interface MuddledWaterSample extends RisoDrumSample {
  readonly presence: number;
  /** Rule 5 mask: hide reflected stars where this exceeds `STAR_ECLIPSE_THRESHOLD`. */
  readonly starEclipse: number;
}

/**
 * Dark-water reflection of a form gliding overhead:
 * (1) feathered outline-free Smooth-SDF, (2) C = 0 stochastic veiling with blue kept in 0.28..0.68 and crimson blue-carve,
 * (3) multi-harmonic wave + turbulence refraction (~3.8 px bend), (4) spine-protected horizontal wave-combing,
 * (5) `starEclipse` mask; sharp C = 1 surface occluders go on top via `compositeSurfaceOccluder`.
 */
export function evalMuddledWaterReflection(p: MuddledWaterReflectionParams): MuddledWaterSample {
  const turb = p.turb ?? 0;
  const w1 = sin(p.v * 0.3 - p.t * 2.3 + 1.5 * sin(p.u * 0.045));
  const w2 = sin(p.v * 0.72 - p.t * 3.6 - p.u * 0.065 + sin(p.v * 0.09));
  const wave = 0.62 * w1 + 0.38 * w2;
  let b = p.waterBlue ?? 0.91 + 0.03 * wave, r = p.waterRed ?? 0.08;

  // Rule 3: refraction — sample the form at wave-bent coordinates.
  const uR = p.u + 2.8 * w1 + 1.4 * w2 + 1.25 * turb, vR = p.v + w1 + 0.5 * w2 + 0.85 * turb;
  const raw = typeof p.field === 'function' ? p.field(uR, vR) : evalSpineFinsStrands(p.field, uR, vR, p.t);
  const tap: ReflectionTap = typeof raw === 'number' ? { sdf: raw } : raw;

  // Rule 1: feathered Smooth-SDF body, never a hard rim.
  const feather = Math.min(16, Math.max(9, p.featherPx ?? 9.5));
  const body = tap.sdf < 0 ? smoothstep(0, feather, -tap.sdf) : 0;
  const fin = tap.fin ?? 0, strand = tap.strand ?? 0, tint = clamp01(tap.tint ?? 0);
  const presence = Math.max(body, fin * 0.9, strand * 0.88);

  if (presence > 0.03) {
    // Rule 4: the spine core stays continuous (floor 0.62) while flanks, fins and strands comb into water bands (floor 0.18).
    const troughFloor = mix(0.18, 0.62, smoothstep(0.25, 0.95, body));
    const comb = mix(troughFloor, 1, smoothstep(-0.68, 0.8, wave + 0.16 * turb));
    if (fin > 0.02) {
      const vis = clamp01(fin * comb * 0.88), ray = tap.finRay ?? 0.5;
      b = mix(b, 0.42 + 0.14 * ray, vis);
      r = Math.max(r, mix(0.08, 0.92 - 0.14 * ray, clamp01(vis * 1.05)));
    }
    if (strand > 0.02) {
      const vis = clamp01(strand * comb * 0.82), st = clamp01(tap.strandTint ?? 0);
      b = mix(b, mix(0.34, 0.42, st), vis);
      r = Math.max(r, mix(0.08, mix(0.14, 0.92, st), clamp01(vis * 1.04)));
    }
    if (body > 0.01) {
      // Rule 2: veiled body luminance targets the 0.30..0.38 band (inside 0.28..0.68), composited over fins with no root seam.
      b = mix(b, mix(0.3, 0.38, tint), clamp01(body * comb * 0.92));
      r = mix(r, mix(0.1, 0.93, tint), clamp01(body * (0.65 + 0.35 * tint)));
    }
    // Rule 2: translucent crimson carves blue down to <= 0.54 inside the form, easing back to the 0.85 water cap at its feather.
    if (r >= 0.36) b = Math.min(b, mix(0.85, 0.54, smoothstep(0.3, 0.7, presence)));
  }
  r = clamp01(r);
  return { blue: carve(clamp01(b), r), red: r, clarity: 0, presence: presence > 0.03 ? presence : 0, starEclipse: presence > 0.03 ? clamp01(presence * 1.3) : 0 };
}

/** Rule 5: a sharp C = 1 surface occluder (dock, pier, reed bank) sits on top of the veiled water wherever `mask >= 0.5`. */
export function compositeSurfaceOccluder(water: RisoDrumSample, occluder: { readonly blue: number; readonly red: number }, mask: number): RisoDrumSample {
  if (mask < 0.5) return water;
  const r = clamp01(occluder.red);
  return { blue: carve(clamp01(occluder.blue), r), red: r, clarity: 1 };
}

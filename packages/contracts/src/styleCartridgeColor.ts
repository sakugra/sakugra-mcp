/**
 * T1 Multi-Material Color Preservation for `evalStyleCartridgePixel` (`styleCartridgeColor.ts`).
 *
 * `evalStyleCartridgePixel` only routes here when a spec opts into `materialColorMode`
 * (`part_ramps` / `preserve_hue_shaded`), `paperGrain`, or a sample carries `shadow < 1`;
 * the 25 registry cartridges with default samples never touch this file (zero byte diff).
 *
 * Math law: `+ - * /`, `Math.sqrt/floor/round/imul` only; no `Math.sin/cos/exp/pow`.
 */
import type { CartridgeSurfaceSample, StyleCartridgeSpec } from './styleCartridges.ts';

type Rgb = [number, number, number];

/**
 * Zero-allocation kernel result register: every cartridge kernel writes its raw (unclamped)
 * `[r, g, b, a]` here, so the tuple and `...Into` entry points read back the exact same numbers.
 */
export const CARTRIDGE_PX = new Float64Array(4);

/** A kernel core that writes `CARTRIDGE_PX` for an already pxScale/T1-routed sample. */
export type CartridgeKernelInto = (spec: StyleCartridgeSpec, s: CartridgeSurfaceSample) => void;

const PART_ACCENT = 4;

export function detHash01(x: number, y: number, seed = 1337): number {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(seed | 0, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

/** Deterministic 3-octave value-noise FBM in `[0..1]` (smoothstepped lattice of `detHash01`). */
export function detFbm(x: number, y: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let cell = 16;
  for (let o = 0; o < 3; o++) {
    const gx = Math.floor(x / cell);
    const gy = Math.floor(y / cell);
    const fx = x / cell - gx;
    const fy = y / cell - gy;
    const u = fx * fx * (3 - 2 * fx);
    const v = fy * fy * (3 - 2 * fy);
    const a = detHash01(gx, gy, seed + o);
    const b = detHash01(gx + 1, gy, seed + o);
    const c = detHash01(gx, gy + 1, seed + o);
    const d = detHash01(gx + 1, gy + 1, seed + o);
    sum += amp * (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v);
    amp *= 0.5;
    cell /= 2;
  }
  return sum / 0.875;
}

/** True when a spec/sample pair needs the T1 path (cheap; checked once per pixel). */
export function needsMaterialColor(spec: StyleCartridgeSpec, s: CartridgeSurfaceSample): boolean {
  return (
    (spec.materialColorMode !== undefined && spec.materialColorMode !== 'single_ramp') ||
    (spec.paperGrain !== undefined && spec.paperGrain > 0) ||
    (s.shadow !== undefined && s.shadow < 1)
  );
}

/** Per-spec T1 state, parsed once (hex never re-parsed per pixel). */
interface T1Spec {
  /** Spec with every T1 field stripped, so the kernel call below never re-enters this module. */
  readonly plain: StyleCartridgeSpec;
  readonly parts: Map<number, StyleCartridgeSpec>;
  /** Deep umbra: darkest ramp stop pulled 30% toward a cool slate-indigo shadow tint. */
  readonly umbra: Rgb;
  readonly accent: Rgb;
  readonly ramp: readonly Rgb[];
}

// shortcut: keyed by spec identity (same immutability contract as the `styleCartridges.ts` hex cache).
const T1_CACHE = new WeakMap<StyleCartridgeSpec, T1Spec>();
let t1LastSpec: StyleCartridgeSpec | undefined;
let t1Last: T1Spec | undefined;

const T1_OFF = { materialColorMode: undefined, partRamps: undefined, paperGrain: undefined } as const;

function hexRgb(hex: string): Rgb {
  const c = hex.replace(/^#/, '');
  return [Number.parseInt(c.slice(0, 2), 16) || 0, Number.parseInt(c.slice(2, 4), 16) || 0, Number.parseInt(c.slice(4, 6), 16) || 0];
}

function t1Of(spec: StyleCartridgeSpec): T1Spec {
  if (spec === t1LastSpec) return t1Last!;
  let t = T1_CACHE.get(spec);
  if (!t) {
    const d = hexRgb(spec.paletteRamp[0] ?? spec.bgHex);
    t = {
      plain: { ...spec, ...T1_OFF },
      parts: new Map(),
      umbra: [d[0] * 0.7 + 14 * 0.3, d[1] * 0.7 + 18 * 0.3, d[2] * 0.7 + 36 * 0.3],
      accent: hexRgb(spec.accentHex),
      ramp: spec.paletteRamp.map(hexRgb),
    };
    T1_CACHE.set(spec, t);
  }
  t1LastSpec = spec;
  t1Last = t;
  return t;
}

function partSpec(spec: StyleCartridgeSpec, t: T1Spec, partId: number, ramp: readonly string[]): StyleCartridgeSpec {
  let p = t.parts.get(partId);
  if (!p) {
    p = { ...spec, ...T1_OFF, paletteRamp: ramp };
    t.parts.set(partId, p);
  }
  return p;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function byte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
}

function lum(r: number, g: number, b: number): number {
  return (r * 0.2126 + g * 0.7152 + b * 0.0722) / 255;
}

/** Ramp luminance at `t` (matches `sampleRamp` lerp, pre-rounding) — the kernel's untextured tone. */
function rampLum(ramp: readonly Rgb[], t: number): number {
  if (ramp.length === 0) return 0;
  const u = clamp01(t) * (ramp.length - 1);
  const i0 = Math.min(Math.max(0, ramp.length - 2), Math.floor(u));
  const a = ramp[i0];
  const b = ramp[Math.min(ramp.length - 1, i0 + 1)];
  const f = u - i0;
  return lum(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f);
}

/**
 * T1 pixel into `CARTRIDGE_PX`: kernel (per-part ramp / plain) -> optional albedo hue preservation
 * (albedo `0..255` bytes shaded by lit tone, edge ink and the kernel's own texture) -> cast-shadow
 * umbra -> mineral paper tooth. Always clamped bytes with alpha 255.
 *
 * `s` reaches the kernel as-is: kernel cores never read `shadow` / `pxScale`, so this matches the
 * shadow-stripped copy the T1 path used to allocate per pixel, bit for bit.
 */
export function evalMaterialColorInto(spec: StyleCartridgeSpec, s: CartridgeSurfaceSample, kernel: CartridgeKernelInto): void {
  const t = t1Of(spec);
  const shadow = s.shadow === undefined ? 1 : clamp01(s.shadow);
  const mode = spec.materialColorMode ?? 'single_ramp';
  const partRamp = mode === 'part_ramps' && s.partId > 0 ? spec.partRamps?.[s.partId] : undefined;
  kernel(partRamp && partRamp.length > 0 ? partSpec(spec, t, s.partId, partRamp) : t.plain, s);
  const px = CARTRIDGE_PX;
  let r = px[0];
  let g = px[1];
  let b = px[2];

  if (mode === 'preserve_hue_shaded' && s.sdf <= 0 && s.albedoR !== undefined && s.albedoG !== undefined && s.albedoB !== undefined) {
    if (s.partId === PART_ACCENT) {
      r = t.accent[0];
      g = t.accent[1];
      b = t.accent[2];
    } else {
      const kl = lum(r, g, b);
      const tex = Math.min(1.25, Math.max(0.55, 1 + (kl - rampLum(t.ramp, s.luma)) * 0.9));
      const ink = 1 - 0.7 * clamp01(s.edgeMag);
      const lit = (0.16 + 0.84 * clamp01(s.luma)) * tex * ink;
      const spec01 = clamp01((s.luma - 0.88) * 4) * 0.35;
      const ar = s.albedoR;
      const ag = s.albedoG;
      const ab = s.albedoB;
      r = ar * lit + (255 - ar * lit) * spec01;
      g = ag * lit + (255 - ag * lit) * spec01;
      b = ab * lit + (255 - ab * lit) * spec01;
    }
  }

  if (shadow < 1) {
    const k = (1 - shadow) * 0.85;
    const u = t.umbra;
    r += (u[0] - r) * k;
    g += (u[1] - g) * k;
    b += (u[2] - b) * k;
  }

  const grain = spec.paperGrain ?? 0;
  if (grain > 0) {
    // Mineral tooth: per-pixel speck + 2px pulp clump + FBM fibre cloud, centred on 0.
    const tooth =
      (detHash01(s.x, s.y, 4401) - 0.5) * 0.5 +
      (detHash01(s.x >> 1, s.y >> 1, 4402) - 0.5) * 0.25 +
      (detFbm(s.x, s.y, 4403) - 0.5) * 0.5;
    const d = tooth * grain * 96;
    r += d;
    g += d * 0.97;
    b += d * 0.9;
  }

  px[0] = byte(r);
  px[1] = byte(g);
  px[2] = byte(b);
  px[3] = 255;
}

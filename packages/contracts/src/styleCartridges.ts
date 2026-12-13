/**
 * Declarative 33-Style Deterministic Cartridge Registry & Unified Pixel Kernel (`styleCartridges.ts`).
 *
 * Implements the 33 composable Zero-AI Style Cartridges across Groups A-F:
 *  - Group A: Neo-Y2K, Cybersigilism & Underground Print (1..5)
 *  - Group B: Engraving, Woodcut & Monochrome (6..10)
 *  - Group C: Breakcore, Terminal & Signal Telemetry (11..15)
 *  - Group D: Stylized 3D Raymarching, Retro & Sakuga (16..20)
 *  - Group E: Liminal, Dark-Romantic & Spatial (21..25)
 *
 * Math law: only `detMath` transcendentals (`sin`, `atan2`, `exp`, `log`) plus IEEE-exact
 * `+ - * /` and `Math.sqrt`; never `Math.sin/cos/exp/pow`.
 *
 * 3 Free Open-Core Starters (`sakugra-mcp`):
 *  - `dore_engraving` (#6), `maritime_1bit_stipple` (#7), `sobel_ascii` (#11)
 * The 30 Pro Studio cartridges ship in the commercial `sakugra-pro` pack.
 */
import * as detMath from './detMath.ts';
import * as vectorSdf from './vectorSdf.ts';
import * as cartridgeColor from './styleCartridgeColor.ts';

// Module runners (vitest, vite SSR) compile every imported-binding read into a namespace getter call;
// the kernels read these once per texel, so they are pinned to module locals at load.
const { PI, TAU, atan2, exp, log, sin } = detMath;
const { smoothstep } = vectorSdf;
const { CARTRIDGE_PX, detFbm, detHash01, evalMaterialColorInto, needsMaterialColor } = cartridgeColor;

function hypot(x: number, y: number): number {
  return Math.sqrt(x * x + y * y);
}

export type StyleCartridgeGroup =
  | 'A_NEO_Y2K_PRINT'
  | 'B_ENGRAVING_MONOCHROME'
  | 'C_BREAKCORE_TELEMETRY'
  | 'D_RAYMARCH_RETRO_SAKUGA'
  | 'E_LIMINAL_DARK_SPATIAL'
  | 'F_POSTER_OPTICAL_SURREAL';

export type StyleCartridgeTier = 'free_core' | 'pro_studio';

export type DitherKernelKind =
  | 'dore_flow_hatch'
  | 'maritime_cluster_1bit'
  | 'sobel_ascii_glyph';

export interface StyleCartridgeSpec {
  readonly index: number;
  readonly id: string;
  readonly title: string;
  readonly shortCode: string;
  readonly group: StyleCartridgeGroup;
  readonly tier: StyleCartridgeTier;
  readonly kernel: DitherKernelKind;
  /** Hex colors without `#`, ordered darkest -> brightest, plus signature accent. */
  readonly paletteRamp: readonly string[];
  readonly accentHex: string;
  readonly bgHex: string;
  /** Declarative shader uniform preset shared by WebGL2 (`sakugra.com`) & Godot 4.7 `.gdshader`. */
  readonly glslPreset: {
    readonly cellPx: number;
    readonly edgeThreshold: number;
    readonly contrast: number;
    readonly chromaticDispersion: number;
    readonly bloom: number;
  };
  /** T1 (`styleCartridgeColor.ts`): unset / `single_ramp` is the exact legacy path. */
  readonly materialColorMode?: MaterialColorMode;
  /** `part_ramps`: `partId -> paletteRamp` override (hex, darkest -> brightest). */
  readonly partRamps?: Readonly<Record<number, readonly string[]>>;
  /** Mineral paper tooth strength (`0` off, `~0.2..1`). */
  readonly paperGrain?: number;
}

export type MaterialColorMode = 'single_ramp' | 'part_ramps' | 'preserve_hue_shaded';

export const SAKUGRA_BRAND_TOKENS = {
  voidObsidian: '07080c',
  draftingSlate: '0f131c',
  sakugaVermilion: 'ff3b2f',
  telemetryCyan: '38f2ff',
  vellumIvory: 'f4efe6',
  compassBrass: 'f2bd3f',
  titaniumMist: '9aa6bc',
} as const;

export const STYLE_CARTRIDGES: readonly StyleCartridgeSpec[] = [
  {
    index: 6,
    id: 'dore_engraving',
    title: 'Gustave Dore Contour Engraving',
    shortCode: 'B06 // DORE-ETCH',
    group: 'B_ENGRAVING_MONOCHROME',
    tier: 'free_core',
    kernel: 'dore_flow_hatch',
    paletteRamp: ['0e0c0a', '2b241f', '6e6052', 'bfb09c', 'f4efe6'],
    accentHex: 'ff3b2f',
    bgHex: '12100e',
    glslPreset: { cellPx: 4, edgeThreshold: 0.2, contrast: 1.4, chromaticDispersion: 0.0, bloom: 0.0 },
  },
  {
    index: 7,
    id: 'maritime_1bit_stipple',
    title: '1-Bit Maritime Stipple',
    shortCode: 'B07 // 1BIT-STIPPLE',
    group: 'B_ENGRAVING_MONOCHROME',
    tier: 'free_core',
    kernel: 'maritime_cluster_1bit',
    paletteRamp: ['12100e', 'ebe2d0'],
    accentHex: 'ebe2d0',
    bgHex: '12100e',
    glslPreset: { cellPx: 4, edgeThreshold: 0.25, contrast: 1.85, chromaticDispersion: 0.0, bloom: 0.0 },
  },
  {
    index: 11,
    id: 'sobel_ascii',
    title: 'Edge-Directed Sobel ASCII',
    shortCode: 'C11 // SOBEL-ASCII',
    group: 'C_BREAKCORE_TELEMETRY',
    tier: 'free_core',
    kernel: 'sobel_ascii_glyph',
    paletteRamp: ['07080c', '102636', '1f6f8b', '38f2ff', 'eaffff'],
    accentHex: '38f2ff',
    bgHex: '07080c',
    glslPreset: { cellPx: 8, edgeThreshold: 0.16, contrast: 1.4, chromaticDispersion: 0.18, bloom: 0.45 },
  },
] as const;

/** Pre-rename ids (saved scenes, MCP calls, receipts) -> trademark-clean canonical ids. */
export const LEGACY_STYLE_CARTRIDGE_ID_ALIASES = {
  obra_dinn_stipple: 'maritime_1bit_stipple',
} as const;

/** Pre-rename kernel names -> canonical kernels; `evalStyleCartridgePixel` accepts both. */
export const LEGACY_STYLE_KERNEL_ALIASES = {
  obra_cluster_1bit: 'maritime_cluster_1bit',
} as const;

/** 33 canonical ids plus read-only legacy alias keys pointing at the same spec objects. */
export const STYLE_CARTRIDGE_BY_ID: Readonly<Record<string, StyleCartridgeSpec>> = (() => {
  const byId: Record<string, StyleCartridgeSpec> = Object.fromEntries(STYLE_CARTRIDGES.map((c) => [c.id, c]));
  for (const [legacy, canonical] of Object.entries(LEGACY_STYLE_CARTRIDGE_ID_ALIASES)) byId[legacy] = byId[canonical];
  return Object.freeze(byId);
})();

/** Canonical or legacy id -> spec; `undefined` for unknown ids (never prototype keys). */
export function resolveStyleCartridge(idOrAlias: string): StyleCartridgeSpec | undefined {
  return Object.hasOwn(STYLE_CARTRIDGE_BY_ID, idOrAlias) ? STYLE_CARTRIDGE_BY_ID[idOrAlias] : undefined;
}

const BANNED_REGISTRY_TOKENS = ['OBRA', 'TRINITRON', 'PS1', 'PSX', 'PLAYSTATION', 'SONY', 'SPIDER'] as const;

/**
 * Third-party trademark tokens in canonical ids, kernels, titles and short codes, as
 * `"<id>.<field>: <TOKEN>"`. Word match after folding `_ - . /`; tokens of 5+ chars also match inside words.
 */
export function auditStyleCartridgeRegistryTokens(specs: readonly StyleCartridgeSpec[] = STYLE_CARTRIDGES): string[] {
  const out: string[] = [];
  for (const c of specs) {
    for (const field of ['id', 'kernel', 'title', 'shortCode'] as const) {
      const text = c[field].toUpperCase();
      const words = ` ${text.replace(/[^A-Z0-9]+/g, ' ')} `;
      const joined = text.replace(/[^A-Z0-9]+/g, '');
      for (const t of BANNED_REGISTRY_TOKENS) {
        if (words.includes(` ${t} `) || (t.length >= 5 && joined.includes(t))) out.push(`${c.id}.${field}: ${t}`);
      }
    }
  }
  return out;
}

export const STARTER_STYLE_IDS: readonly string[] = Object.freeze(
  STYLE_CARTRIDGES.filter((c) => c.tier === 'free_core').map((c) => c.id),
);

export const PRO_STYLE_IDS: readonly string[] = Object.freeze(
  STYLE_CARTRIDGES.filter((c) => c.tier === 'pro_studio').map((c) => c.id),
);

// ----------------------------------------- Deterministic Surface Evaluation Kernel

export interface CartridgeSurfaceSample {
  /** Pixel coordinates on output plate. */
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  /** Signed distance (`< 0` inside subject silhouette, `> 0` background). */
  readonly sdf: number;
  /** Unit surface normal (`nx, ny, nz`). */
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  /** Optional camera-space key direction for dynamic chiaroscuro. */
  readonly lightX?: number;
  readonly lightY?: number;
  readonly lightZ?: number;
  /** Base lit tone in `[0..1]`. */
  readonly luma: number;
  /** Edge gradient `(gx, gy)` and magnitude in `[0..1]`. */
  readonly edgeGx: number;
  readonly edgeGy: number;
  readonly edgeMag: number;
  /** Semantic part index (`0` = background). */
  readonly partId: number;
  /** Optional construction lines (`[0..1]`) and focal impact spark (`[0..1]`). */
  readonly constructionMask: number;
  readonly sparkMask: number;
  readonly rimMask: number;
  /**
   * Output px per design px (e.g. `>1` for 1080p / 3200px plates). Scales every absolute-pixel
   * grid, cell, hatch, dither and scanline period; `undefined` or `1` is the exact default path.
   */
  readonly pxScale?: number;
  /** T1 material base colour (`0..255` bytes) for `preserve_hue_shaded`. */
  readonly albedoR?: number;
  readonly albedoG?: number;
  readonly albedoB?: number;
  /** Cast-shadow visibility: `0` = crisp umbra, `1` / `undefined` = sunlit. */
  readonly shadow?: number;
  /** v14 G-buffer linear view depth (`0..1`, `0` = near, `1` = far). */
  readonly depth?: number;
  /** v14 `gObjPos` quantized rest/bind-pose surface coordinates (`0..65535`) & 1-sided screen derivatives. */
  readonly objX?: number;
  readonly objY?: number;
  readonly objZ?: number;
  readonly objDxX?: number;
  readonly objDxY?: number;
  readonly objDxZ?: number;
  readonly objDyX?: number;
  readonly objDyY?: number;
  readonly objDyZ?: number;
  /** v14 `SurfaceReliefPlate` physical micro-relief channels (`N_macro` stays pure on `nx,ny,nz`). */
  readonly cavityAO?: number;
  readonly microNx?: number;
  readonly microNy?: number;
  readonly inkCatch?: number;
}

/** Semantic `partId` of the focal accent part (sigil / impact star) every kernel paints in its accent. */
export const PART_ACCENT = 4 as const;

type Rgb = [number, number, number];
type RgbIn = readonly number[];
const VERMILION: Rgb = [255, 59, 47];
const CYAN: Rgb = [56, 242, 255];
const VELLUM: Rgb = [244, 239, 230];

interface ParsedCartridgeHex {
  readonly bg: Rgb;
  readonly accent: Rgb;
  readonly ramp: Rgb[];
  /** Canonical kernel (legacy aliases resolved once per spec). */
  readonly kernel: DitherKernelKind;
}

// shortcut: keyed by spec identity, so a spec object mutated after its first pixel keeps stale colours; specs are treated as immutable.
const HEX_CACHE = new WeakMap<StyleCartridgeSpec, ParsedCartridgeHex>();
// One-entry memo in front of the WeakMap: a scanline shades thousands of pixels with the same spec.
let hexLastSpec: StyleCartridgeSpec | undefined;
let hexLast: ParsedCartridgeHex | undefined;

function parsedHex(c: StyleCartridgeSpec): ParsedCartridgeHex {
  if (c === hexLastSpec) return hexLast!;
  let p = HEX_CACHE.get(c);
  if (!p) {
    const kernel = (LEGACY_STYLE_KERNEL_ALIASES as Readonly<Record<string, DitherKernelKind>>)[c.kernel] ?? c.kernel;
    p = { bg: hexToRgbTuple(c.bgHex), accent: hexToRgbTuple(c.accentHex), ramp: c.paletteRamp.map(hexToRgbTuple), kernel };
    HEX_CACHE.set(c, p);
  }
  hexLastSpec = c;
  hexLast = p;
  return p;
}

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5] as const;
const CLUSTER4 = [12, 5, 6, 13, 4, 0, 1, 7, 11, 3, 2, 8, 15, 10, 9, 14] as const;

export function hexToRgbTuple(hex: string): [number, number, number] {
  const clean = hex.replace(/^#/, '');
  return [
    Number.parseInt(clean.slice(0, 2), 16) || 0,
    Number.parseInt(clean.slice(2, 4), 16) || 0,
    Number.parseInt(clean.slice(4, 6), 16) || 0,
  ];
}

// Scratch colour register for intermediate mixes (kernels are synchronous; never escapes a call).
const C0: Rgb = [0, 0, 0];

/** Write the kernel result register (`CARTRIDGE_PX`). */
function px(r: number, g: number, b: number): void {
  const p = CARTRIDGE_PX;
  p[0] = r;
  p[1] = g;
  p[2] = b;
  p[3] = 255;
}

function pxRgb(c: RgbIn): void {
  px(c[0], c[1], c[2]);
}

/** `d = round(a + (b - a) * clamp01(t))` per channel; `d` may alias `a` or `b` (channels are independent). */
function mixTo(d: Rgb, a: RgbIn, b: RgbIn, t: number): Rgb {
  const u = t < 0 ? 0 : t > 1 ? 1 : t;
  d[0] = Math.round(a[0] + (b[0] - a[0]) * u);
  d[1] = Math.round(a[1] + (b[1] - a[1]) * u);
  d[2] = Math.round(a[2] + (b[2] - a[2]) * u);
  return d;
}

/** `mixTo` with scalar endpoints (no per-pixel colour literals). */
function mix6To(d: Rgb, ar: number, ag: number, ab: number, br: number, bg: number, bb: number, t: number): Rgb {
  const u = t < 0 ? 0 : t > 1 ? 1 : t;
  d[0] = Math.round(ar + (br - ar) * u);
  d[1] = Math.round(ag + (bg - ag) * u);
  d[2] = Math.round(ab + (bb - ab) * u);
  return d;
}

function rampTo(d: Rgb, ramp: readonly Rgb[], t: number): Rgb {
  if (ramp.length === 0) {
    d[0] = 0;
    d[1] = 0;
    d[2] = 0;
    return d;
  }
  if (ramp.length === 1) {
    d[0] = ramp[0][0];
    d[1] = ramp[0][1];
    d[2] = ramp[0][2];
    return d;
  }
  const u = (t < 0 ? 0 : t > 1 ? 1 : t) * (ramp.length - 1);
  const i0 = Math.min(ramp.length - 2, Math.floor(u));
  const f = u - i0;
  return mixTo(d, ramp[i0], ramp[i0 + 1], f);
}

function asciiGlyphBit(lx: number, ly: number, slot: number): number {
  // 8x8 procedural edge-directed glyph mask (`[+]`=4, `|`=3, `-`=2, `/`=1, `\`=0, `.`=-1)
  if (slot === 4) {
    const border = lx === 0 || lx === 7 || ly === 0 || ly === 7 ? 1 : 0;
    const cross = (lx === 3 || lx === 4) && ly >= 2 && ly <= 5 ? 1 : (ly === 3 || ly === 4) && lx >= 2 && lx <= 5 ? 1 : 0;
    return border || cross ? 1 : 0;
  }
  if (slot === 3) return lx === 3 || lx === 4 ? 1 : 0;
  if (slot === 2) return ly === 3 || ly === 4 ? 1 : 0;
  if (slot === 1) return Math.abs(lx + ly - 7) <= 1 ? 1 : 0;
  if (slot === 0) return Math.abs(lx - ly) <= 1 ? 1 : 0;
  return (lx === 3 || lx === 4) && (ly === 3 || ly === 4) ? 1 : 0;
}

// `round(sin(x * 0.03) * 1.5)` depends on the column only: memoised per integer x (same detMath value, in -2..2).
let skyRow = new Int8Array(0);

function skyRowOffset(x: number): number {
  if (!(x >= 0 && x < 65536 && Math.floor(x) === x)) return Math.round(sin(x * 0.03) * 1.5);
  if (x >= skyRow.length) {
    const next = new Int8Array(Math.max(x + 1, skyRow.length * 2, 256));
    for (let i = 0; i < next.length; i++) next[i] = Math.round(sin(i * 0.03) * 1.5);
    skyRow = next;
  }
  return skyRow[x];
}

type MutableSample ={ -readonly [K in keyof CartridgeSurfaceSample]: CartridgeSurfaceSample[K] };
// Scratch sample for the `pxScale` design-px lattice (one per call, never nested).
const SCALED: MutableSample = {
  x: 0, y: 0, width: 0, height: 0, sdf: 0, nx: 0, ny: 0, nz: 1, luma: 0, edgeGx: 0, edgeGy: 0, edgeMag: 0, partId: 0,
  lightX: undefined, lightY: undefined, lightZ: undefined,
  constructionMask: 0, sparkMask: 0, rimMask: 0, pxScale: 1, albedoR: undefined, albedoG: undefined, albedoB: undefined, shadow: undefined,
};

/** Route pxScale + T1, then run the kernel; the raw result lands in `CARTRIDGE_PX`. */
function evalCartridgeCore(cartridge: StyleCartridgeSpec, s: CartridgeSurfaceSample): void {
  const k = s.pxScale;
  if (k !== undefined && k !== 1) {
    if (!(k > 0 && Number.isFinite(k))) throw new RangeError(`pxScale must be a finite number > 0, got ${k}`);
    // Evaluate on the design-px lattice: every integer period (grid, cell, hatch, Bayer, scanline) stretches by k.
    const t = SCALED;
    t.x = Math.floor(s.x / k);
    t.y = Math.floor(s.y / k);
    t.width = s.width / k;
    t.height = s.height / k;
    t.sdf = s.sdf;
    t.nx = s.nx;
    t.ny = s.ny;
    t.nz = s.nz;
    t.lightX = s.lightX;
    t.lightY = s.lightY;
    t.lightZ = s.lightZ;
    t.luma = s.luma;
    t.edgeGx = s.edgeGx;
    t.edgeGy = s.edgeGy;
    t.edgeMag = s.edgeMag;
    t.partId = s.partId;
    t.constructionMask = s.constructionMask;
    t.sparkMask = s.sparkMask;
    t.rimMask = s.rimMask;
    t.albedoR = s.albedoR;
    t.albedoG = s.albedoG;
    t.albedoB = s.albedoB;
    t.shadow = s.shadow;
    s = t;
  }
  if (needsMaterialColor(cartridge, s)) evalMaterialColorInto(cartridge, s, evalKernelInto);
  else evalKernelInto(cartridge, s);
}

/**
 * Evaluate a single pixel `(x, y)` through any of the 33 declarative `StyleCartridgeSpec` kernels.
 * Deterministic across Node, Browser Workers, and Linux/Windows architectures.
 */
export function evalStyleCartridgePixel(
  cartridge: StyleCartridgeSpec,
  s: CartridgeSurfaceSample,
): [number, number, number, number] {
  evalCartridgeCore(cartridge, s);
  const p = CARTRIDGE_PX;
  return [p[0], p[1], p[2], p[3]];
}

/**
 * Zero-allocation twin of `evalStyleCartridgePixel`: writes the exact same `[r, g, b, a]` into
 * `out[offset..offset + 3]` (the same bytes a typed-array store of the returned tuple would give).
 */
export function evalStyleCartridgePixelInto(
  spec: StyleCartridgeSpec,
  sample: CartridgeSurfaceSample,
  out: Uint8Array | Uint8ClampedArray,
  offset: number,
): void {
  evalCartridgeCore(spec, sample);
  const p = CARTRIDGE_PX;
  out[offset] = p[0];
  out[offset + 1] = p[1];
  out[offset + 2] = p[2];
  out[offset + 3] = p[3];
}

/** Kernel core on an already routed sample (never reads `pxScale` / `shadow`); writes `CARTRIDGE_PX`. */
function evalKernelInto(cartridge: StyleCartridgeSpec, s: CartridgeSurfaceSample): void {
  const inside = s.sdf <= 0;
  const { bg, accent, ramp, kernel } = parsedHex(cartridge);
  const vermilion = VERMILION;
  const cyan = CYAN;
  const vellum = VELLUM;
  const bayer = BAYER4[((s.y & 3) << 2) | (s.x & 3)] / 15;
  const cluster = CLUSTER4[((s.y & 3) << 2) | (s.x & 3)] / 15;

  switch (kernel) {
    case 'dore_flow_hatch': {
      // Gustave Dore Normal-Tangent Copperplate Engraving
      if (!inside) {
        // Subtle horizontal sky engraving lines on dark obsidian-sepia ground
        const skyWave = (s.y + skyRowOffset(s.x)) % 5 === 0 ? 0.14 : 0;
        return pxRgb(mix6To(C0, 14, 12, 11, 44, 38, 33, skyWave + s.constructionMask * 0.18));
      }
      if (s.partId === PART_ACCENT) return pxRgb(vermilion);
      if (s.rimMask > 0.62) return pxRgb(vellum);
      if (s.luma > 0.82) return pxRgb(vellum);
      if (s.luma < 0.20) return px(15, 13, 11);
      const period = 4.5;
      const hl = hypot(s.nx, s.ny);
      const gx = hl > 0.08 ? s.nx / hl : 0.7071;
      const gy = hl > 0.08 ? -s.ny / hl : 0.7071;
      const wave = sin(((s.x * gx + s.y * gy) * TAU) / period);
      const threshold = 1 - 1.85 * (1 - s.luma);
      return wave >= threshold ? px(15, 13, 11) : pxRgb(vellum);
    }

    case 'maritime_cluster_1bit': {
      if (!inside) {
        const dot = s.constructionMask > 0.45 && (s.x + s.y) % 2 === 0;
        return dot ? px(235, 226, 208) : px(16, 14, 12);
      }
      const lit = s.rimMask > 0.55 || s.partId === PART_ACCENT || s.luma > cluster * 0.78 + 0.12;
      return lit ? px(235, 226, 208) : px(16, 14, 12);
    }

    case 'sobel_ascii_glyph': {
      // Edge-Directed Sobel ASCII (`| - / \` + `[+]`) over deep void obsidian
      const cell = 8;
      const lx = ((s.x % cell) + cell) % cell;
      const ly = ((s.y % cell) + cell) % cell;
      if (!inside && s.edgeMag < 0.12) {
        const bgGrid = s.constructionMask > 0.5 && lx === 3 && ly === 3 ? 0.35 : 0;
        return pxRgb(mix6To(C0, 7, 8, 12, cyan[0], cyan[1], cyan[2], bgGrid));
      }
      let slot = -1;
      if (s.rimMask > 0.42 || s.edgeMag > 0.28 || s.partId === PART_ACCENT) {
        if (s.partId === PART_ACCENT || s.edgeMag > 0.62) slot = 4;
        else if (Math.abs(s.edgeGx) > Math.abs(s.edgeGy) * 1.4) slot = 3;
        else if (Math.abs(s.edgeGy) > Math.abs(s.edgeGx) * 1.4) slot = 2;
        else slot = s.edgeGx * s.edgeGy >= 0 ? 1 : 0;
      } else if (s.luma > 0.55) {
        slot = 2;
      }
      if (!asciiGlyphBit(lx, ly, slot)) return pxRgb(mix6To(C0, 10, 14, 22, 22, 46, 66, s.luma));
      return s.partId === PART_ACCENT ? pxRgb(vermilion) : pxRgb(mix6To(C0, 34, 150, 188, 220, 252, 255, s.luma));
    }

    default: {
      // Shared Bayer ramp quantizer (safety net for unknown kernels)
      if (!inside) return pxRgb(mixTo(C0, bg, accent, s.constructionMask * 0.18));
      if (s.partId === PART_ACCENT) return pxRgb(accent);
      const tone = clamp01(s.luma + (bayer - 0.5) * 0.18);
      return pxRgb(rampTo(C0, ramp, tone));
    }
  }
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** `x^y` for `x >= 0` through detMath `exp`/`log` (never `Math.pow`). */
function detPow(x: number, y: number): number {
  return x > 0 ? exp(y * log(x)) : 0;
}

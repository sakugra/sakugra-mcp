/**
 * Declarative 25-Style Deterministic Cartridge Registry & Unified Pixel Kernel (`styleCartridges.ts`).
 *
 * Implements the 25 composable Zero-AI Style Cartridges across Groups A-E:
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
 * The 22 Pro Studio cartridges ship in the commercial `sakugra-pro` pack.
 */
import { PI, TAU, atan2, exp, log, sin } from './detMath.ts';
import { smoothstep } from './vectorSdf.ts';

function hypot(x: number, y: number): number {
  return Math.sqrt(x * x + y * y);
}

export type StyleCartridgeGroup =
  | 'A_NEO_Y2K_PRINT'
  | 'B_ENGRAVING_MONOCHROME'
  | 'C_BREAKCORE_TELEMETRY'
  | 'D_RAYMARCH_RETRO_SAKUGA'
  | 'E_LIMINAL_DARK_SPATIAL';

export type StyleCartridgeTier = 'free_core' | 'pro_studio';

export type DitherKernelKind =
  | 'chrome_reflection'
  | 'y2k_lcd_scan'
  | 'phosphor_grain'
  | 'punk_halftone'
  | 'silver_starburst'
  | 'dore_flow_hatch'
  | 'maritime_cluster_1bit'
  | 'linocut_chisel'
  | 'chiaroscuro_bayer'
  | 'risograph_2drum'
  | 'sobel_ascii_glyph'
  | 'quadtree_reticle'
  | 'causal_datamosh'
  | 'crt_aperture_grille'
  | 'xray_4pass'
  | 'cauchy_pbr_noir'
  | 'affine_rgb555_dither'
  | 'comic_benday_dot'
  | 'sakuga_impact_strobe'
  | 'cad_blueprint_iso'
  | 'webcore_cutout_collage'
  | 'liminal_jpeg_monolith'
  | 'sfumato_mist_portal'
  | 'chalk_tooth_biolum'
  | 'hologram_pointcloud';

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
}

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
  ps1_affine_wobble: 'affine_vertex_wobble',
} as const;

/** Pre-rename kernel names -> canonical kernels; `evalStyleCartridgePixel` accepts both. */
export const LEGACY_STYLE_KERNEL_ALIASES = {
  obra_cluster_1bit: 'maritime_cluster_1bit',
  ps1_rgb555_dither: 'affine_rgb555_dither',
} as const;

/** 25 canonical ids plus read-only legacy alias keys pointing at the same spec objects. */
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
}

/** Semantic `partId` of the focal accent part (sigil / impact star) every kernel paints in its accent. */
export const PART_ACCENT = 4 as const;

type Rgb = [number, number, number];
const VERMILION: Rgb = [255, 59, 47];
const CYAN: Rgb = [56, 242, 255];
const VELLUM: Rgb = [244, 239, 230];

interface ParsedCartridgeHex {
  bg: Rgb;
  accent: Rgb;
  ramp: Rgb[];
}

// shortcut: keyed by spec identity, so a spec object mutated after its first pixel keeps stale colours; specs are treated as immutable.
const HEX_CACHE = new WeakMap<StyleCartridgeSpec, ParsedCartridgeHex>();

function parsedHex(c: StyleCartridgeSpec): ParsedCartridgeHex {
  let p = HEX_CACHE.get(c);
  if (!p) {
    p = { bg: hexToRgbTuple(c.bgHex), accent: hexToRgbTuple(c.accentHex), ramp: c.paletteRamp.map(hexToRgbTuple) };
    HEX_CACHE.set(c, p);
  }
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

function mixRgb(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
  t: number,
): [number, number, number] {
  const u = t < 0 ? 0 : t > 1 ? 1 : t;
  return [
    Math.round(a[0] + (b[0] - a[0]) * u),
    Math.round(a[1] + (b[1] - a[1]) * u),
    Math.round(a[2] + (b[2] - a[2]) * u),
  ];
}

function sampleRamp(ramp: readonly Rgb[], t: number): [number, number, number] {
  if (ramp.length === 0) return [0, 0, 0];
  if (ramp.length === 1) return [ramp[0][0], ramp[0][1], ramp[0][2]];
  const u = (t < 0 ? 0 : t > 1 ? 1 : t) * (ramp.length - 1);
  const i0 = Math.min(ramp.length - 2, Math.floor(u));
  const f = u - i0;
  return mixRgb(ramp[i0], ramp[i0 + 1], f);
}

function detHash01(x: number, y: number, seed = 1337): number {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(seed | 0, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

/** Deterministic 3-octave value-noise FBM in `[0..1]` (smoothstepped lattice of `detHash01`). */
function detFbm(x: number, y: number, seed: number): number {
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

/**
 * Evaluate a single pixel `(x, y)` through any of the 25 declarative `StyleCartridgeSpec` kernels.
 * Deterministic across Node, Browser Workers, and Linux/Windows architectures.
 */
export function evalStyleCartridgePixel(
  cartridge: StyleCartridgeSpec,
  s: CartridgeSurfaceSample,
): [number, number, number, number] {
  const k = s.pxScale;
  if (k !== undefined && k !== 1) {
    if (!(k > 0 && Number.isFinite(k))) throw new RangeError(`pxScale must be a finite number > 0, got ${k}`);
    // Evaluate on the design-px lattice: every integer period (grid, cell, hatch, Bayer, scanline) stretches by k.
    return evalStyleCartridgePixel(cartridge, { ...s, x: Math.floor(s.x / k), y: Math.floor(s.y / k), width: s.width / k, height: s.height / k, pxScale: 1 });
  }
  const inside = s.sdf <= 0;
  const { bg, accent, ramp } = parsedHex(cartridge);
  const vermilion = VERMILION;
  const cyan = CYAN;
  const vellum = VELLUM;
  const bayer = BAYER4[((s.y & 3) << 2) | (s.x & 3)] / 15;
  const cluster = CLUSTER4[((s.y & 3) << 2) | (s.x & 3)] / 15;
  const kernel: DitherKernelKind = (LEGACY_STYLE_KERNEL_ALIASES as Readonly<Record<string, DitherKernelKind>>)[cartridge.kernel] ?? cartridge.kernel;

  switch (kernel) {
    case 'dore_flow_hatch': {
      // Gustave Dore Normal-Tangent Copperplate Engraving
      const paper = vellum;
      const ink: [number, number, number] = [15, 13, 11];
      if (!inside) {
        // Subtle horizontal sky engraving lines on dark obsidian-sepia ground
        const skyWave = (s.y + Math.round(sin(s.x * 0.03) * 1.5)) % 5 === 0 ? 0.14 : 0;
        const c = mixRgb([14, 12, 11], [44, 38, 33], skyWave + s.constructionMask * 0.18);
        return [c[0], c[1], c[2], 255];
      }
      if (s.partId === PART_ACCENT) {
        return [vermilion[0], vermilion[1], vermilion[2], 255];
      }
      if (s.rimMask > 0.62) {
        return [paper[0], paper[1], paper[2], 255];
      }
      const period = 4.5;
      const gx = hypot(s.nx, s.ny) > 0.08 ? s.nx / hypot(s.nx, s.ny) : 0.7071;
      const gy = hypot(s.nx, s.ny) > 0.08 ? -s.ny / hypot(s.nx, s.ny) : 0.7071;
      const wave = sin(((s.x * gx + s.y * gy) * TAU) / period);
      const threshold = 1 - 1.85 * (1 - s.luma);
      const etched = s.luma > 0.82 ? false : s.luma < 0.20 ? true : wave >= threshold;
      const c = etched ? ink : paper;
      return [c[0], c[1], c[2], 255];
    }

    case 'maritime_cluster_1bit': {
      const dark: [number, number, number] = [16, 14, 12];
      const light: [number, number, number] = [235, 226, 208];
      if (!inside) {
        const dot = s.constructionMask > 0.45 && (s.x + s.y) % 2 === 0;
        const c = dot ? light : dark;
        return [c[0], c[1], c[2], 255];
      }
      const lit = s.rimMask > 0.55 || s.partId === PART_ACCENT || s.luma > cluster * 0.78 + 0.12;
      const c = lit ? light : dark;
      return [c[0], c[1], c[2], 255];
    }

    case 'sobel_ascii_glyph': {
      // Edge-Directed Sobel ASCII (`| - / \` + `[+]`) over deep void obsidian
      const cell = 8;
      const lx = ((s.x % cell) + cell) % cell;
      const ly = ((s.y % cell) + cell) % cell;
      if (!inside && s.edgeMag < 0.12) {
        const bgGrid = s.constructionMask > 0.5 && lx === 3 && ly === 3 ? 0.35 : 0;
        const c = mixRgb([7, 8, 12], cyan, bgGrid);
        return [c[0], c[1], c[2], 255];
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
      const bit = asciiGlyphBit(lx, ly, slot);
      const glyphCol = s.partId === PART_ACCENT ? vermilion : mixRgb([34, 150, 188], [220, 252, 255], s.luma);
      const baseFill = mixRgb([10, 14, 22], [22, 46, 66], s.luma);
      const c = bit ? glyphCol : baseFill;
      return [c[0], c[1], c[2], 255];
    }

    default: {
      // Shared ramp quantizer for y2k_lcd_scan / linocut_chisel / causal_datamosh (Bayer only as a safety net)
      if (!inside) {
        const c = mixRgb(bg, accent, s.constructionMask * 0.18);
        return [c[0], c[1], c[2], 255];
      }
      if (s.partId === PART_ACCENT) return [accent[0], accent[1], accent[2], 255];
      let tone = s.luma;
      if (kernel === 'linocut_chisel') {
        const groove = (s.x + s.y) % 5 === 0 && tone > 0.25 && tone < 0.72;
        tone = groove ? 0.1 : tone;
      } else if (kernel === 'y2k_lcd_scan') {
        tone = s.y % 2 === 0 ? tone * 1.08 : tone * 0.84;
      } else if (kernel === 'causal_datamosh') {
        const blockTear = ((s.y >> 3) % 7 === 0) ? 0.35 : 0;
        tone = clamp01(tone + blockTear);
      } else {
        tone = clamp01(tone + (bayer - 0.5) * 0.18);
      }
      const c = sampleRamp(ramp, tone);
      return [c[0], c[1], c[2], 255];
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

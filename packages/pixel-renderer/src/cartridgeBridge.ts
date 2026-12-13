/**
 * S4/B1: 3D G-buffer -> 25 Style Cartridge bridge (`cartridgeBridge.ts`).
 *
 * Feeds every texel of a rendered sheet cell (diffuse + optional camera-space normal map,
 * emission and part ids) through `evalStyleCartridgePixelInto` (zero-allocation scanlines), explains single texels, and
 * composes the 5-column Sunshine Genga Zine proof poster with a provenance receipt.
 * Pure TS, no Node imports: safe for browser workers. Only exact IEEE ops (+ - * / sqrt).
 */
import {
  STYLE_CARTRIDGES,
  STYLE_CARTRIDGE_BY_ID,
  createProvenanceReceipt,
  drawVectorTextRgba,
  encodePng,
  evalStyleCartridgePixel,
  evalStyleCartridgePixelInto,
  measureVectorTextWidth,
  sha256Hex,
  type AudioModEvalState,
  type CartridgeSurfaceSample,
  type Image,
  type ProvenanceAssetEntry,
  type SakugraProvenanceReceipt,
  type StyleCartridgeSpec,
  compileDetailProfile,
} from '@sakugra/contracts';
import { upscaleInkEdgeTangent2x } from './edgeTangentUpscale2x.ts';
import { computeThreePointShading, type ResolvedLightRig } from './lightRig.ts';

export interface CartridgeGbuffer {
  readonly width: number;
  readonly height: number;
  /** RGBA8; alpha > 0 is the subject silhouette. */
  readonly diffuseRgba: Uint8Array;
  /** Godot-convention camera-space normal map (R = +X right, G = +Y up, B toward viewer). */
  readonly normalRgba?: Uint8Array;
  readonly emissionRgba?: Uint8Array;
  /** Semantic part id per texel (`0` = background). */
  readonly partIds?: ArrayLike<number>;
  /** Linear view depth per texel (larger = farther); a >5% jump to an inside neighbour marks an interior edge. */
  readonly depth?: Float32Array | Float64Array;
  /** Interior crease/edge strength per texel (Uint8 `0..255` or Float `0..1`). */
  readonly crease?: Uint8Array | Float32Array;
  /** Alias for `crease` (used when `crease` is absent). */
  readonly edge?: Uint8Array | Float32Array;
  /** Construction-line mask per texel (`0..255`), max-combined with the background grid, inside too. */
  readonly construction?: Uint8Array;
  /** T3 cast-shadow mask per texel (`0` = crisp umbra, `255` = sunlit), e.g. from `renderDirectionalShadowMask`. */
  readonly shadowMask?: Uint8Array;
}

export interface CartridgeApplyOptions {
  /** Light direction (x right, y up, z toward viewer); normalised internally. */
  readonly lightDir?: readonly [number, number, number];
  /** Camera-space three-point lighting. Overrides `lightDir`. */
  readonly lightRig?: ResolvedLightRig;
  /** Let the rig's key direction drive the chiaroscuro kernel. Default false. */
  readonly dynamicKey?: boolean;
  /** Paint the cartridge's own ground instead of keeping the background transparent. */
  readonly ground?: boolean;
  /** Render texels per design texel (`2` = a 2x G-buffer): sets `pxScale` and scales rim/pillow/Sobel/grid radii. Default 1. */
  readonly texelScale?: number;
  /** Background construction grid every 16 design texels. Default true. */
  readonly grid?: boolean;
  /** `auto` levels tone per frame; a rig defaults to fixed exposure (`{ lo: 0, hi: 1 }`). */
  readonly luma?: 'auto' | { readonly lo: number; readonly hi: number };
  /** Write RGBA8 into this buffer (`width * height * 4`) instead of allocating. */
  readonly out?: Uint8Array;
  /**
   * Reuse a field. Apply/explain: a field from `buildCartridgeSurfaceField` for this same gbuf (its
   * build options win unless a different rig is supplied). Build: a previous field to overwrite in place.
   */
  readonly field?: CartridgeSurfaceField;
  /**
   * Shade only the disc `|p - (cx, cy)| <= r` (or its complement with `outside`); every other texel is written
   * transparent. For radial wipes where each side of the front reads only its own cartridge.
   */
  readonly region?: { readonly cx: number; readonly cy: number; readonly r: number; readonly outside?: boolean };
  /** Per-texel mask (`width * height`): texels with `mask[k] === 0` are written transparent and never shaded. */
  readonly mask?: Uint8Array;
  // v13.1 screen-pass inputs below: passing any of them lets a registered screen override take the frame;
  // without them every cartridge stays byte-identical to the scanline path (pinned goldens).
  /** Per-texel Focal Clarity `C` (`0..1` Float32Array or `0..255` Uint8Array) for B10 v2 halftone tightening & registration lock. */
  readonly clarity?: Float32Array | Uint8Array;
  /** Audio-reactive drum micro-registration offset in pixels (`0.0 px` during S2 vacuums or where `C > 0.55`). */
  readonly drumSlipPx?: number;
  /** Render at native `2x` subpixel drum precision (`540x960 -> 1080x1920`). */
  readonly subpixel2x?: boolean;
  /** Audio-reactive multi-band shader modulation state (`bloom`, `chromeExposure`, `rimEnergy`, `sparkGain`, `causticIntensity`). */
  readonly audioMod?: AudioModEvalState;
  /** Detail dial `0..100` (`compileDetailProfile`): `>= 70` folds the plate through the halo-free 2x ink upscaler. */
  readonly detail?: number;
  /** Force (`true`) or veto (`false`) the 2x ink upscale regardless of `detail`. Omit both to keep the plate untouched. */
  readonly upscale2x?: boolean;
}

export type CartridgeScreenOverrideFn = (
  spec: StyleCartridgeSpec,
  field: CartridgeSurfaceField,
  gbuf: CartridgeGbuffer,
  opts: CartridgeApplyOptions,
) => Image | null;

const CARTRIDGE_SCREEN_OVERRIDES = new Map<string, CartridgeScreenOverrideFn>();

/**
 * Register a full-frame cartridge screen pass under `overrideId` (re-registering replaces it). Every apply offers the
 * frame to each override in registration order; it returns `null` to decline (wrong `spec.kernel`, not opted in), so
 * the open-core MIT bridge never names a Pro cartridge or kernel.
 */
export function registerCartridgeScreenOverride(overrideId: string, fn: CartridgeScreenOverrideFn): void {
  CARTRIDGE_SCREEN_OVERRIDES.set(overrideId, fn);
}

function screenOverride(c: StyleCartridgeSpec, f: CartridgeSurfaceField, gbuf: CartridgeGbuffer, opts: CartridgeApplyOptions): Image | null {
  for (const fn of CARTRIDGE_SCREEN_OVERRIDES.values()) {
    const img = fn(c, f, gbuf, opts);
    if (img) {
      const rgb = f.lighting?.rgb;
      if (rgb) for (let y = 0; y < img.height; y++) {
        const row = Math.floor(y * f.h / img.height) * f.w;
        for (let x = 0; x < img.width; x++) {
          const k = row + Math.floor(x * f.w / img.width);
          if (f.sdf[k] <= 0) tintTexel(img.rgba, (y * img.width + x) * 4, rgb, k);
        }
      }
      return img;
    }
  }
  return null;
}

/** Kernel part id painted in the cartridge accent colour. */
export const PART_ACCENT = 4 as const;

const DEFAULT_LIGHT: readonly [number, number, number] = [-0.45, 0.6, 0.66];
const DEPTH_JUMP = 0.05;

export function gbufferFromRenderedSheets(sheets: { diffuse: Image; normal?: Image; emission?: Image; partIds?: ArrayLike<number> }): CartridgeGbuffer {
  const { width, height } = sheets.diffuse;
  for (const [name, img] of [['normal', sheets.normal], ['emission', sheets.emission]] as const) {
    if (img && (img.width !== width || img.height !== height)) throw new Error(`gbufferFromRenderedSheets: ${name} is ${img.width}x${img.height}, diffuse is ${width}x${height}`);
  }
  const gbuf: CartridgeGbuffer = { width, height, diffuseRgba: sheets.diffuse.rgba, normalRgba: sheets.normal?.rgba, emissionRgba: sheets.emission?.rgba, partIds: sheets.partIds };
  checkGbuffer(gbuf);
  return gbuf;
}

function checkGbuffer(g: CartridgeGbuffer): void {
  const n = g.width * g.height;
  if (!(g.width > 0 && g.height > 0) || g.diffuseRgba.length !== n * 4) throw new Error('CartridgeGbuffer: diffuseRgba size mismatch');
  if (g.normalRgba && g.normalRgba.length !== n * 4) throw new Error('CartridgeGbuffer: normalRgba size mismatch');
  if (g.emissionRgba && g.emissionRgba.length !== n * 4) throw new Error('CartridgeGbuffer: emissionRgba size mismatch');
  if (g.partIds && g.partIds.length !== n) throw new Error('CartridgeGbuffer: partIds size mismatch');
  for (const name of ['depth', 'crease', 'edge', 'construction', 'shadowMask'] as const) {
    if (g[name] && g[name].length !== n) throw new Error(`CartridgeGbuffer: ${name} size mismatch`);
  }
}

function cartridgeOrThrow(id: string): StyleCartridgeSpec {
  const c = STYLE_CARTRIDGE_BY_ID[id];
  if (!c) throw new Error(`unknown style cartridge "${id}"`);
  return c;
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const luma601 = (r: number, g: number, b: number): number => (299 * r + 587 * g + 114 * b) / 255000;

/** Two-pass (1, sqrt2) chamfer distance into `d` to the nearest `target` texel; off-image counts as `border`. */
function chamfer(target: Uint8Array, w: number, h: number, borderIsTarget: boolean, d: Float64Array): Float64Array {
  const BIG = 1e9;
  const D = Math.SQRT2;
  for (let k = 0; k < w * h; k++) d[k] = target[k] ? 0 : BIG;
  const edge = borderIsTarget ? 0 : BIG;
  const at = (x: number, y: number): number => (x < 0 || y < 0 || x >= w || y >= h ? edge : d[y * w + x]);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      if (d[k] === 0) continue;
      d[k] = Math.min(d[k], at(x - 1, y) + 1, at(x - 1, y - 1) + D, at(x, y - 1) + 1, at(x + 1, y - 1) + D);
    }
  }
  for (let y = h - 1; y >= 0; y--) {
    for (let x = w - 1; x >= 0; x--) {
      const k = y * w + x;
      if (d[k] === 0) continue;
      d[k] = Math.min(d[k], at(x + 1, y) + 1, at(x + 1, y + 1) + D, at(x, y + 1) + 1, at(x - 1, y + 1) + D);
    }
  }
  return d;
}

/** Per-texel surface samples for one G-buffer; build once, shade any number of cartridges from it. */
export interface CartridgeSurfaceField {
  readonly w: number;
  readonly h: number;
  /** `texelScale` the field was built with; reaches the kernel as `pxScale`. */
  texelScale: number;
  readonly sdf: Float64Array;
  readonly nx: Float64Array;
  readonly ny: Float64Array;
  readonly nz: Float64Array;
  readonly luma: Float64Array;
  readonly gx: Float64Array;
  readonly gy: Float64Array;
  readonly mag: Float64Array;
  readonly part: Int32Array;
  readonly construction: Float64Array;
  readonly spark: Float64Array;
  readonly rim: Float64Array;
  /** T1: unlit diffuse albedo `0..255` bytes, as `CartridgeSurfaceSample.albedo*` expects (`0` outside the silhouette). */
  readonly albedoR: Float64Array;
  readonly albedoG: Float64Array;
  readonly albedoB: Float64Array;
  /** Cast-shadow visibility `0..1`; neutral where a three-point rig already applied the shadow. */
  readonly shadow: Float64Array;
  /** Baked RGB light per texel for the cartridge's palette tint. */
  lighting?: { rig: ResolvedLightRig; rgb: Float32Array };
  lightKeyDir?: readonly [number, number, number];
}

/** Kernel input; `pxScale` / albedo / shadow are contract fields that kernels predating them ignore. */
type KernelSample = { -readonly [K in keyof CartridgeSurfaceSample]: CartridgeSurfaceSample[K] } & {
  pxScale: number; albedoR: number; albedoG: number; albedoB: number; shadow: number;
};

const makeScratch = (n: number) => ({
  n, inside: new Uint8Array(n), outside: new Uint8Array(n), edgeOut: new Uint8Array(n),
  dToOut: new Float64Array(n), dToIn: new Float64Array(n), dToEdge: new Float64Array(n),
  sdfPx: new Float64Array(n), bevel: new Float64Array(n), edge: new Float64Array(n),
});
// Intermediate buffers shared by every build of the same size (builds are synchronous), so live frames allocate nothing.
let scratch = makeScratch(0);

function newField(w: number, h: number): CartridgeSurfaceField {
  const n = w * h;
  const F = (): Float64Array => new Float64Array(n);
  return {
    w, h, texelScale: 1, sdf: F(), nx: F(), ny: F(), nz: F(), luma: F(), gx: F(), gy: F(), mag: F(), part: new Int32Array(n), construction: F(), spark: F(), rim: F(),
    albedoR: F(), albedoG: F(), albedoB: F(), shadow: F(),
  };
}

/**
 * Derive the full per-texel surface sample set once; shared by every cartridge. Pass the previous
 * frame's field as `opts.field` to overwrite it in place (same size) instead of allocating.
 */
export function buildCartridgeSurfaceField(g: CartridgeGbuffer, opts: CartridgeApplyOptions = {}): CartridgeSurfaceField {
  checkGbuffer(g);
  const s = opts.texelScale ?? 1;
  if (!(Number.isFinite(s) && s > 0)) throw new Error(`buildCartridgeSurfaceField: texelScale must be a finite number > 0, got ${s}`);
  const fixed = opts.luma && opts.luma !== 'auto' ? opts.luma : null;
  if (fixed && !(Number.isFinite(fixed.lo) && Number.isFinite(fixed.hi) && fixed.hi > fixed.lo)) throw new Error('buildCartridgeSurfaceField: luma needs finite lo < hi');
  const lightDir = opts.lightDir ?? DEFAULT_LIGHT;
  const grid = opts.grid ?? true;
  const w = g.width;
  const h = g.height;
  const n = w * h;
  if (scratch.n !== n) scratch = makeScratch(n);
  const { inside, outside, edgeOut, dToOut, dToIn, dToEdge, sdfPx, bevel, edge } = scratch;
  for (let k = 0; k < n; k++) {
    inside[k] = g.diffuseRgba[k * 4 + 3] > 0 ? 1 : 0;
    outside[k] = 1 - inside[k];
  }
  chamfer(outside, w, h, true, dToOut);
  chamfer(inside, w, h, false, dToIn);
  for (let k = 0; k < n; k++) sdfPx[k] = inside[k] ? 0.5 - dToOut[k] : dToIn[k] - 0.5;
  const norm = 1 / Math.max(w, h);

  // Interior edges (depth steps, crease marks) feed rim + edge, and bevel pillow normals like the contour does.
  const crease = g.crease ?? g.edge;
  const depth = g.depth;
  const hasEdges = !!(depth || crease);
  let bev = sdfPx;
  if (hasEdges) {
    const cs = crease instanceof Uint8Array ? 1 / 255 : 1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const k = y * w + x;
        let e = 0;
        if (inside[k]) {
          if (crease) e = clamp01(crease[k] * cs);
          if (depth && e < 1) {
            // The nearer side of a depth step is the occluding edge.
            const z = depth[k];
            const lim = DEPTH_JUMP * Math.abs(z);
            const far = (q: number): boolean => inside[q] === 1 && depth[q] - z > lim;
            if ((x > 0 && far(k - 1)) || (x + 1 < w && far(k + 1)) || (y > 0 && far(k - w)) || (y + 1 < h && far(k + w))) e = 1;
          }
        }
        edge[k] = e;
        edgeOut[k] = outside[k] || e >= 0.5 ? 1 : 0;
      }
    }
    chamfer(edgeOut, w, h, true, dToEdge);
    for (let k = 0; k < n; k++) bevel[k] = inside[k] ? 0.5 - dToEdge[k] : sdfPx[k];
    bev = bevel;
  }

  const ll = Math.sqrt(lightDir[0] * lightDir[0] + lightDir[1] * lightDir[1] + lightDir[2] * lightDir[2]) || 1;
  const lx = lightDir[0] / ll, ly = lightDir[1] / ll, lz = lightDir[2] / ll;
  const pillowR = Math.max(2 * s, Math.min(w, h) / 24);

  const f = opts.field && opts.field.w === w && opts.field.h === h ? opts.field : newField(w, h);
  f.texelScale = s;
  const rig = opts.lightRig;
  f.lightKeyDir = rig?.key?.direction;
  if (rig) f.lighting = { rig, rgb: f.lighting?.rgb ?? new Float32Array(n * 3) };
  else if (f.lighting) delete f.lighting;
  const rgb = f.lighting?.rgb;
  const normal: [number, number, number] = [0, 0, 1];
  const lit = { rgb: [0, 0, 0] as typeof normal, luma: 0, rim: 0 };
  let lo = Infinity;
  let hi = -Infinity;
  const sd = (x: number, y: number): number => bev[(y < 0 ? 0 : y >= h ? h - 1 : y) * w + (x < 0 ? 0 : x >= w ? w - 1 : x)];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      f.sdf[k] = sdfPx[k] * norm;
      const o = k * 4;
      f.spark[k] = g.emissionRgba && g.emissionRgba[o + 3] > 0 ? luma601(g.emissionRgba[o], g.emissionRgba[o + 1], g.emissionRgba[o + 2]) : 0;
      const cm = g.construction ? g.construction[k] / 255 : 0;
      f.albedoR[k] = inside[k] ? g.diffuseRgba[o] : 0;
      f.albedoG[k] = inside[k] ? g.diffuseRgba[o + 1] : 0;
      f.albedoB[k] = inside[k] ? g.diffuseRgba[o + 2] : 0;
      f.shadow[k] = g.shadowMask ? g.shadowMask[k] / 255 : 1;
      if (!inside[k]) {
        if (rgb) rgb[k * 3] = rgb[k * 3 + 1] = rgb[k * 3 + 2] = 0;
        f.nx[k] = 0;
        f.ny[k] = 0;
        f.nz[k] = 1;
        f.luma[k] = 0;
        f.part[k] = 0;
        f.rim[k] = 0;
        // Grid every 16 design texels (x / 1 === x, so texelScale 1 is the original grid).
        const gv = grid && (Math.floor(x / s) % 16 === 0 || Math.floor(y / s) % 16 === 0) ? 0.6 : 0;
        f.construction[k] = Math.max(gv, cm);
        continue;
      }
      f.construction[k] = cm;
      let nx = 0, ny = 0, nz = 1;
      if (g.normalRgba && g.normalRgba[o + 3] > 0) {
        nx = g.normalRgba[o] / 127.5 - 1;
        ny = g.normalRgba[o + 1] / 127.5 - 1;
        nz = g.normalRgba[o + 2] / 127.5 - 1;
      } else {
        // Pillow normal from the silhouette SDF: tilt outward near the contour (image y is down).
        const ux = (sd(x + 1, y) - sd(x - 1, y)) * 0.5;
        const uy = (sd(x, y + 1) - sd(x, y - 1)) * 0.5;
        const ul = Math.sqrt(ux * ux + uy * uy);
        const t = clamp01(1 + bev[k] / pillowR);
        if (ul > 1e-9) {
          nx = (ux / ul) * t;
          ny = (-uy / ul) * t;
        }
        nz = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny));
      }
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
      if (nl > 1e-9) {
        nx /= nl; ny /= nl; nz /= nl;
      } else {
        nx = 0; ny = 0; nz = 1;
      }
      f.nx[k] = nx;
      f.ny[k] = ny;
      f.nz[k] = nz;
      if (rig && rgb) {
        normal[0] = nx; normal[1] = ny; normal[2] = nz;
        computeThreePointShading(normal, f.shadow[k], rig, lit);
        rgb.set(lit.rgb, k * 3);
        f.shadow[k] = 1;
      }
      const lambert = rig ? lit.luma : Math.max(0, nx * lx + ny * ly + nz * lz);
      const l = 0.6 * luma601(g.diffuseRgba[o], g.diffuseRgba[o + 1], g.diffuseRgba[o + 2]) + 0.4 * lambert;
      if (fixed) f.luma[k] = clamp01((l - fixed.lo) / (fixed.hi - fixed.lo));
      else {
        f.luma[k] = l;
        if (l < lo) lo = l;
        if (l > hi) hi = l;
      }
      f.part[k] = g.partIds ? g.partIds[k] : 1;
      const fres = 1 - nz;
      const rim = Math.max(clamp01(1 - (dToOut[k] / s - 1) / 2), fres * fres);
      f.rim[k] = hasEdges ? Math.max(rim, edge[k]) : rim;
      if (rig) f.rim[k] = clamp01(f.rim[k] + lit.rim);
    }
  }
  // Auto-level legacy plates and rigs that explicitly opt in.
  if (!fixed && (!rig || opts.luma === 'auto') && hi - lo > 0.05) for (let k = 0; k < n; k++) if (inside[k]) f.luma[k] = (f.luma[k] - lo) / (hi - lo);
  // 3x3 Sobel on the luma field (background = 0, so the silhouette is a strong edge); taps span `r` texels = one design texel.
  const r = Math.max(1, Math.round(s));
  const L = (x: number, y: number): number => f.luma[(y < 0 ? 0 : y >= h ? h - 1 : y) * w + (x < 0 ? 0 : x >= w ? w - 1 : x)];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      const gx = L(x + r, y - r) + 2 * L(x + r, y) + L(x + r, y + r) - L(x - r, y - r) - 2 * L(x - r, y) - L(x - r, y + r);
      const gy = L(x - r, y + r) + 2 * L(x, y + r) + L(x + r, y + r) - L(x - r, y - r) - 2 * L(x, y - r) - L(x + r, y - r);
      f.gx[k] = gx / 4;
      f.gy[k] = gy / 4;
      const mag = clamp01(Math.sqrt(gx * gx + gy * gy) / 4);
      f.mag[k] = hasEdges ? Math.max(mag, edge[k]) : mag;
    }
  }
  return f;
}

function fieldFor(g: CartridgeGbuffer, opts: CartridgeApplyOptions): CartridgeSurfaceField {
  if (!opts.field) return buildCartridgeSurfaceField(g, opts);
  checkGbuffer(g);
  if (opts.field.w !== g.width || opts.field.h !== g.height) throw new Error(`CartridgeApplyOptions.field is ${opts.field.w}x${opts.field.h}, gbuf is ${g.width}x${g.height}`);
  if (opts.lightRig && opts.lightRig !== opts.field.lighting?.rig) return buildCartridgeSurfaceField(g, { ...opts, field: undefined });
  return opts.field;
}

function sampleAt(f: CartridgeSurfaceField, x: number, y: number, dynamicKey?: boolean): KernelSample {
  const k = y * f.w + x;
  const key = dynamicKey === true ? f.lightKeyDir : undefined;
  return {
    x, y, width: f.w, height: f.h,
    sdf: f.sdf[k], nx: f.nx[k], ny: f.ny[k], nz: f.nz[k], luma: f.luma[k],
    lightX: key?.[0], lightY: key?.[1], lightZ: key?.[2],
    edgeGx: f.gx[k], edgeGy: f.gy[k], edgeMag: f.mag[k], partId: f.part[k],
    constructionMask: f.construction[k], sparkMask: f.spark[k], rimMask: f.rim[k], pxScale: f.texelScale,
    albedoR: f.albedoR[k], albedoG: f.albedoG[k], albedoB: f.albedoB[k], shadow: f.shadow[k],
  };
}

/**
 * Scanline sample: a cursor (`x`, `y`, texel `k`) over the field's columns, so moving one texel writes
 * 2 numbers instead of copying 20; kernels only read the fields they use (same values as `sampleAt`).
 */
class FieldSample implements CartridgeSurfaceSample {
  x = 0;
  y = 0;
  k = 0;
  readonly width: number;
  readonly height: number;
  readonly pxScale: number;
  readonly f: CartridgeSurfaceField;
  readonly lightX?: number;
  readonly lightY?: number;
  readonly lightZ?: number;
  constructor(f: CartridgeSurfaceField, key?: CartridgeSurfaceField['lightKeyDir']) {
    this.f = f;
    this.width = f.w;
    this.height = f.h;
    this.pxScale = f.texelScale;
    this.lightX = key?.[0];
    this.lightY = key?.[1];
    this.lightZ = key?.[2];
  }
  get sdf(): number { return this.f.sdf[this.k]; }
  get nx(): number { return this.f.nx[this.k]; }
  get ny(): number { return this.f.ny[this.k]; }
  get nz(): number { return this.f.nz[this.k]; }
  get luma(): number { return this.f.luma[this.k]; }
  get edgeGx(): number { return this.f.gx[this.k]; }
  get edgeGy(): number { return this.f.gy[this.k]; }
  get edgeMag(): number { return this.f.mag[this.k]; }
  get partId(): number { return this.f.part[this.k]; }
  get constructionMask(): number { return this.f.construction[this.k]; }
  get sparkMask(): number { return this.f.spark[this.k]; }
  get rimMask(): number { return this.f.rim[this.k]; }
  get albedoR(): number { return this.f.albedoR[this.k]; }
  get albedoG(): number { return this.f.albedoG[this.k]; }
  get albedoB(): number { return this.f.albedoB[this.k]; }
  get shadow(): number { return this.f.shadow[this.k]; }
}

function tintTexel(out: Uint8Array | number[], o: number, rgb: Float32Array, k: number): void {
  if (out[o + 3] === 0) return;
  for (let c = 0; c < 3; c++) out[o + c] = Math.round(out[o + c] * (0.65 + 0.35 * rgb[k * 3 + c]));
}

export type CartridgeScanlineOptions = Pick<CartridgeApplyOptions, 'ground' | 'out' | 'region' | 'mask' | 'dynamicKey'>;

/**
 * Zero-allocation scanline fast path: shade every texel of a prebuilt field through `c` with one reused
 * sample object and `evalStyleCartridgePixelInto` (bytes identical to per-pixel `evalStyleCartridgePixel`).
 * `applyStyleCartridgeToGbuffer` and the proof poster run through here.
 */
export function renderStyleCartridgeScanlines(c: StyleCartridgeSpec, f: CartridgeSurfaceField, opts: CartridgeScanlineOptions = {}): Image {
  const ground = opts.ground ?? false;
  const { region, mask } = opts;
  const w = f.w;
  const rgba = opts.out ?? new Uint8Array(w * f.h * 4);
  if (rgba.length !== w * f.h * 4) throw new Error(`CartridgeApplyOptions.out has ${rgba.length} bytes, need ${w * f.h * 4}`);
  if (mask && mask.length !== w * f.h) throw new Error(`CartridgeApplyOptions.mask has ${mask.length} bytes, need ${w * f.h}`);
  const s = new FieldSample(f, opts.dynamicKey === true ? f.lightKeyDir : undefined);
  const sdf = f.sdf;
  const rgb = f.lighting?.rgb;
  const evalInto = evalStyleCartridgePixelInto;
  const span = (y: number, xa: number, xb: number): void => {
    s.y = y;
    for (let x = xa, k = y * w + xa; x < xb; x++, k++) {
      const o = k * 4;
      if ((mask && !mask[k]) || (!ground && sdf[k] > 0)) {
        rgba[o] = rgba[o + 1] = rgba[o + 2] = rgba[o + 3] = 0;
        continue;
      }
      s.x = x;
      s.k = k;
      evalInto(c, s, rgba, o);
      if (rgb && sdf[k] <= 0) tintTexel(rgba, o, rgb, k);
    }
  };
  const blank = (y: number, xa: number, xb: number): void => { if (xb > xa) rgba.fill(0, (y * w + xa) * 4, (y * w + xb) * 4); };
  for (let y = 0; y < f.h; y++) {
    if (!region) { span(y, 0, w); continue; }
    // Disc chord on this row; both spans are padded 1 px so a texel on the boundary is shaded by either side.
    const dy = y - region.cy, q = region.r * region.r - dy * dy, h = q >= 0 ? Math.sqrt(q) : -1;
    const lo = (v: number): number => Math.min(w, Math.max(0, v));
    if (region.outside) {
      const a = h < 0 ? w : lo(Math.ceil(region.cx - h) + 1), b = h < 0 ? w : lo(Math.floor(region.cx + h) - 1);
      if (b <= a) { span(y, 0, w); continue; }
      span(y, 0, a); blank(y, a, b); span(y, b, w);
    } else {
      const a = h < 0 ? 0 : lo(Math.floor(region.cx - h) - 1), b = h < 0 ? 0 : lo(Math.ceil(region.cx + h) + 2);
      blank(y, 0, a); span(y, a, b); blank(y, Math.max(a, b), w);
    }
  }
  return { width: w, height: f.h, rgba };
}

export function applyStyleCartridgeToGbuffer(cartridgeId: string, gbuf: CartridgeGbuffer, opts: CartridgeApplyOptions = {}): Image {
  const c = cartridgeOrThrow(cartridgeId);
  const f = fieldFor(gbuf, opts);
  const plate = screenOverride(c, f, gbuf, opts) ?? renderStyleCartridgeScanlines(c, f, opts);
  return opts.detail === undefined && opts.upscale2x === undefined ? plate : applyDetailToCartridgePlate(plate, gbuf, opts);
}

/**
 * Deterministic 5-stop Detail tonal & bare-paper deadzone pass (`gradePlateForDetail`):
 *  - At `55` (Balanced default), returns `plate` untouched.
 *  - Below `55` (Gesture / Block-In), opens bare `#F7F3EA` rag paper via `whiteDeadzoneDelta` while keeping dark keylines anchored.
 *  - Above `55` (Fine Burin / Master 2x), deepens midtone burin relief via `hatchDensityScale` & `reliefGain`.
 */
export function gradePlateForDetail(plate: Image, detail?: number): Image {
  if (detail === undefined) return plate;
  const prof = compileDetailProfile(detail);
  if (prof.detail === 55) return plate;
  const src = plate.rgba;
  const dst = new Uint8Array(src.length);
  const PR = 247, PG = 243, PB = 234;
  const dz = prof.whiteDeadzoneDelta;
  const gamma = 1 / Math.max(0.45, Math.min(1.65, prof.hatchDensityScale * 0.7 + prof.reliefGain * 0.3));
  for (let i = 0; i < src.length; i += 4) {
    const a = src[i + 3];
    if (a === 0) { dst[i + 3] = 0; continue; }
    const r = src[i], g = src[i + 1], b = src[i + 2];
    const lum = luma601(r, g, b);
    if (lum <= 0.20 || lum >= 0.968) {
      dst[i] = r; dst[i + 1] = g; dst[i + 2] = b; dst[i + 3] = a;
      continue;
    }
    const norm = clamp01((lum - 0.20) / 0.768);
    const curved = clamp01(Math.pow(norm, gamma) + dz * 1.15 * norm);
    if (curved >= norm) {
      const lift = clamp01((curved - norm) / Math.max(1e-6, 1 - norm));
      dst[i] = Math.round(r + (PR - r) * lift);
      dst[i + 1] = Math.round(g + (PG - g) * lift);
      dst[i + 2] = Math.round(b + (PB - b) * lift);
    } else {
      const sink = clamp01(curved / Math.max(1e-6, norm));
      const scale = 0.20 / Math.max(0.20, lum) + (1 - 0.20 / Math.max(0.20, lum)) * sink;
      dst[i] = Math.round(r * scale);
      dst[i + 1] = Math.round(g * scale);
      dst[i + 2] = Math.round(b * scale);
    }
    dst[i + 3] = a;
  }
  return { width: plate.width, height: plate.height, rgba: dst };
}

/**
 * Detail dial post-pass on a finished plate: returns `plate` itself unless `upscale2x` (or, when omitted,
 * `compileDetailProfile(detail).autoUpscale2x`) asks for 2x; then a `2w x 2h` plate guided by the G-buffer's
 * base tone, normals and part ids when they match the plate size.
 */
export function applyDetailToCartridgePlate(plate: Image, gbuf?: CartridgeGbuffer, opts: Pick<CartridgeApplyOptions, 'detail' | 'upscale2x'> = {}): Image {
  const up = opts.upscale2x ?? (opts.detail !== undefined && compileDetailProfile(opts.detail).autoUpscale2x);
  if (!up) return plate;
  const guides = gbuf && gbuf.width === plate.width && gbuf.height === plate.height
    ? { baseToneRgba: gbuf.diffuseRgba, normalRgba: gbuf.normalRgba, partIds: gbuf.partIds }
    : {};
  return { width: plate.width * 2, height: plate.height * 2, rgba: upscaleInkEdgeTangent2x(plate.rgba, plate.width, plate.height, guides) };
}

export interface CartridgeTexelExplanation {
  readonly cartridge: Pick<StyleCartridgeSpec, 'index' | 'id' | 'title' | 'shortCode' | 'group' | 'tier' | 'kernel'>;
  readonly x: number;
  readonly y: number;
  readonly inside: boolean;
  readonly sample: {
    readonly sdf: number;
    readonly nx: number;
    readonly ny: number;
    readonly nz: number;
    readonly luma: number;
    readonly edgeGx: number;
    readonly edgeGy: number;
    readonly edgeMag: number;
    readonly partId: number;
    readonly rimMask: number;
    readonly sparkMask: number;
    readonly constructionMask: number;
  };
  readonly outputRgba: readonly [number, number, number, number];
  readonly hex: string;
  readonly summary: string;
}

export function explainCartridgeTexel(cartridgeId: string, gbuf: CartridgeGbuffer, x: number, y: number, opts: CartridgeApplyOptions = {}): CartridgeTexelExplanation {
  const c = cartridgeOrThrow(cartridgeId);
  if (!(Number.isInteger(x) && Number.isInteger(y) && x >= 0 && y >= 0 && x < gbuf.width && y < gbuf.height)) throw new Error(`explainCartridgeTexel: (${x}, ${y}) is outside ${gbuf.width}x${gbuf.height}`);
  const f = fieldFor(gbuf, opts);
  const s = sampleAt(f, x, y, opts.dynamicKey);
  // A screen override owns the whole frame: report its texel (top-left of the block when it renders at 2x).
  const custom = screenOverride(c, f, gbuf, { ...opts, out: undefined });
  const sc = custom ? custom.width / gbuf.width : 1;
  const co = custom ? (y * sc * custom.width + x * sc) * 4 : 0;
  const out: [number, number, number, number] = custom ? [custom.rgba[co], custom.rgba[co + 1], custom.rgba[co + 2], custom.rgba[co + 3]]
    : opts.ground || s.sdf <= 0 ? evalStyleCartridgePixel(c, s) : [0, 0, 0, 0];
  if (!custom && s.sdf <= 0 && f.lighting) tintTexel(out, 0, f.lighting.rgb, y * f.w + x);
  const hex = '#' + out.slice(0, 3).map((v) => v.toString(16).padStart(2, '0')).join('');
  const inside = s.sdf <= 0;
  const r3 = (v: number): number => Math.round(v * 1000) / 1000;
  const where = inside
    ? `inside the subject (part ${s.partId}, ${r3(-s.sdf * Math.max(gbuf.width, gbuf.height))} px from the contour)`
    : `in the background (${r3(s.sdf * Math.max(gbuf.width, gbuf.height))} px outside the contour)`;
  const summary =
    `${c.shortCode} [${c.kernel}] texel (${x}, ${y}) is ${where}; ` +
    `luma ${r3(s.luma)}, edge ${r3(s.edgeMag)}, rim ${r3(s.rimMask)}, normal (${r3(s.nx)}, ${r3(s.ny)}, ${r3(s.nz)}) -> ` +
    (out[3] === 0 ? 'transparent (background kept clear).' : `${hex}.`);
  return {
    cartridge: { index: c.index, id: c.id, title: c.title, shortCode: c.shortCode, group: c.group, tier: c.tier, kernel: c.kernel },
    x, y, inside,
    sample: {
      sdf: s.sdf, nx: s.nx, ny: s.ny, nz: s.nz, luma: s.luma, edgeGx: s.edgeGx, edgeGy: s.edgeGy, edgeMag: s.edgeMag,
      partId: s.partId, rimMask: s.rimMask, sparkMask: s.sparkMask, constructionMask: s.constructionMask,
    },
    outputRgba: out,
    hex,
    summary,
  };
}

// ----------------------------------------------------------------- 5 x ceil(N/5) proof matrix poster

const ZINE_YELLOW: readonly [number, number, number] = [0xff, 0xe8, 0x45];
const ZINE_PAPER: readonly [number, number, number] = [0xff, 0xf9, 0xed];
const ZINE_SUMI: readonly [number, number, number] = [0x26, 0x17, 0x0a];

function fillRect(rgba: Uint8Array, W: number, x0: number, y0: number, w: number, h: number, c: readonly [number, number, number]): void {
  for (let y = y0; y < y0 + h; y++) {
    for (let x = x0; x < x0 + w; x++) {
      const o = (y * W + x) * 4;
      rgba[o] = c[0];
      rgba[o + 1] = c[1];
      rgba[o + 2] = c[2];
      rgba[o + 3] = 255;
    }
  }
}

function fitCap(text: string, maxW: number, cap: number): number {
  const w = measureVectorTextWidth(text, { capHeightPx: cap });
  return w <= maxW ? cap : Math.max(4, Math.floor((cap * maxW) / w));
}

export function render20StyleProofMatrixPng(
  gbuf: CartridgeGbuffer,
  opts: { title?: string; scale?: number } = {},
): { png: Uint8Array; width: number; height: number; receipt: SakugraProvenanceReceipt; perStyleSha256: Record<string, string> } {
  const field = buildCartridgeSurfaceField(gbuf);
  const scale = Math.max(1, Math.floor(opts.scale ?? Math.round(192 / Math.max(gbuf.width, gbuf.height))));
  const title = opts.title ?? `SAKUGRA ${STYLE_CARTRIDGES.length}-STYLE PROOF MATRIX`;
  const COLS = 5;
  const ROWS = Math.ceil(STYLE_CARTRIDGES.length / COLS);
  const margin = 24, gap = 14, pad = 8, border = 3, labelH = 34, headerH = 64, footerH = 30;
  const tileW = gbuf.width * scale;
  const tileH = gbuf.height * scale;
  const cardW = tileW + 2 * pad;
  const cardH = tileH + 2 * pad + labelH;
  const width = 2 * margin + COLS * cardW + (COLS - 1) * gap;
  const height = headerH + ROWS * cardH + (ROWS - 1) * gap + footerH + margin;
  const rgba = new Uint8Array(width * height * 4);
  fillRect(rgba, width, 0, 0, width, height, ZINE_YELLOW);
  const titleCap = fitCap(title, width - 2 * margin, 26);
  drawVectorTextRgba(rgba, width, height, margin, (headerH - titleCap) >> 1, title, ZINE_SUMI, { capHeightPx: titleCap });

  const perStyleSha256: Record<string, string> = {};
  const assets: ProvenanceAssetEntry[] = [];
  STYLE_CARTRIDGES.forEach((c, i) => {
    const tile = renderStyleCartridgeScanlines(c, field, { ground: true });
    const tilePng = encodePng(tile.width, tile.height, tile.rgba);
    const sha = sha256Hex(tilePng);
    perStyleSha256[c.id] = sha;
    assets.push({ path: `styles/${c.id}.png`, bytes: tilePng.length, sha256: sha, dimensions: [tile.width, tile.height], format: 'png' });

    const cx = margin + (i % COLS) * (cardW + gap);
    const cy = headerH + Math.floor(i / COLS) * (cardH + gap);
    fillRect(rgba, width, cx - border, cy - border, cardW + 2 * border, cardH + 2 * border, ZINE_SUMI);
    fillRect(rgba, width, cx, cy, cardW, cardH, ZINE_PAPER);
    for (let y = 0; y < tileH; y++) {
      const sy = Math.floor(y / scale);
      for (let x = 0; x < tileW; x++) {
        const s = (sy * tile.width + Math.floor(x / scale)) * 4;
        rgba.set(tile.rgba.subarray(s, s + 4), ((cy + pad + y) * width + cx + pad + x) * 4);
      }
    }
    const codeCap = fitCap(c.shortCode, tileW, 10);
    drawVectorTextRgba(rgba, width, height, cx + pad, cy + pad + tileH + 6, c.shortCode, ZINE_SUMI, { capHeightPx: codeCap });
    const nameCap = fitCap(c.title, tileW, 7);
    drawVectorTextRgba(rgba, width, height, cx + pad, cy + pad + tileH + 22, c.title, ZINE_SUMI, { capHeightPx: nameCap, weightFrac: 0.13 });
  });
  const foot = `ZERO-AI // SAME 3D G-BUFFER // ${STYLE_CARTRIDGES.length} DETERMINISTIC CARTRIDGES`;
  const footCap = fitCap(foot, width - 2 * margin, 11);
  drawVectorTextRgba(rgba, width, height, margin, height - margin - footCap - 4, foot, ZINE_SUMI, { capHeightPx: footCap });

  const png = encodePng(width, height, rgba);
  assets.push({ path: 'proof_matrix.png', bytes: png.length, sha256: sha256Hex(png), dimensions: [width, height], format: 'png' });
  const receipt = createProvenanceReceipt({
    bundleId: 'sakugra_20style_proof_matrix',
    seed: 0,
    styleCartridges: STYLE_CARTRIDGES.map((c) => c.id),
    kernels: [...new Set(STYLE_CARTRIDGES.map((c) => c.kernel))],
    assets,
  });
  return { png, width, height, receipt, perStyleSha256 };
}

/** Count-neutral name for the proof poster (5 columns x ceil(N / 5) rows). */
export const renderStyleProofMatrixPng = render20StyleProofMatrixPng;

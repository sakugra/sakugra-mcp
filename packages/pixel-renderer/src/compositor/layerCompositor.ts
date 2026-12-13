import {
  clamp01, operatorLayerRefs, sha256Hex, smoothstep,
  type AtomicOperatorSpec, type BlendMode, type LayerMaskSpec,
} from '@sakugra/contracts';
import type { ResolvedLightRig } from '../lightRig.ts';
import { applySpatialOpticsPass } from '../spatialOptics.ts';
import type { OpticalGlassPreset, ResolvedOpticalMaterial } from '../surfaceOverrides.ts';
import { applyOperatorChain } from './atomicOperators.ts';
import { blendRgbaLayer } from './blendModes.ts';
import { computeLayerMask } from './layerMasks.ts';
import { checkLength, lumaByte, pixelCount, toByte, type LayerChannelMap, type LayerChannels } from './rasterMath.ts';

export { applyAtomicOperator, applyOperatorChain } from './atomicOperators.ts';
export { blendRgbaLayer } from './blendModes.ts';
export { computeLayerMask } from './layerMasks.ts';
export type { LayerChannelMap, LayerChannels } from './rasterMath.ts';

/** Per-layer 3D G-buffer optical transmission & carved stone parameters evaluated over the composited backdrop. */
export interface CompositorOpticalSurface {
  readonly normalRgba: Uint8Array;
  readonly depth?: Float32Array;
  readonly partIds?: ArrayLike<number>;
  readonly materials: ReadonlyMap<number, ResolvedOpticalMaterial>;
  readonly lightRig?: ResolvedLightRig;
}

export interface CompositorLayer {
  readonly id: string;
  readonly rgba: Uint8Array;
  readonly blendMode: BlendMode;
  readonly opacity: number;
  readonly mask?: LayerMaskSpec;
  readonly operators?: readonly AtomicOperatorSpec[];
  readonly visible?: boolean;
  readonly opticalSurface?: CompositorOpticalSurface;
  /** Opt-in fluted-glass pane that refracts the already composited backdrop before this layer draws. */
  readonly backdropOptics?: CompositorBackdropOptics;
  /** Per-pixel view depth (smaller = nearer). Only read when the stack sets `depthSort: true`. */
  readonly depth?: Float32Array;
}

/** Resolved (per-frame, tracks already evaluated) fluted-glass pane. */
export interface CompositorBackdropOptics {
  readonly kind: 'fluted_glass';
  readonly ribCount: number;
  readonly ampPx: number;
  readonly dispersionPx?: number;
  readonly angleRad?: number;
  readonly xCenterNorm: number;
  readonly widthNorm: number;
  readonly featherPx?: number;
  readonly opacity?: number;
}

export interface CompositeLayerStackOptions {
  readonly width: number;
  readonly height: number;
  /** Bottom to top in draw order. */
  readonly layers: readonly CompositorLayer[];
  readonly baseRgba?: Uint8Array;
  /**
   * Opt-in (default `false`, byte-identical). Layers that carry `depth` attenuate their post-operator
   * alpha by `1 - frontCoverage`, where front coverage is the combined post-mask alpha of the other
   * depth layers that are nearer at that pixel.
   */
  readonly depthSort?: boolean;
}

export interface CompositeLayerStackResult {
  readonly rgba: Uint8Array;
  /** Per-layer channels after effects and masks, before draw opacity and visibility. */
  readonly layerChannels: LayerChannelMap;
  /** SHA-256 of the final row-major RGBA bytes. */
  readonly sha256: string;
}

interface ResolvedLayer {
  readonly source: Uint8Array;
  readonly mask?: Uint8Array;
}

const mixNum = (a: number, b: number, t: number): number => a + (b - a) * t;
const filmicClamp = (x: number): number => (x <= 0.85 ? (x < 0 ? 0 : x) : 0.85 + 0.15 * ((x - 0.85) / (0.15 + (x - 0.85))));

/** Bilinear sample of a single RGB channel (0..2) in [0, 1] from an RGBA8 backdrop buffer. */
function sampleBackdropCh(buf: Uint8Array, w: number, h: number, fx: number, fy: number, ch: number): number {
  const cx = fx < 0 ? 0 : fx > w - 1 ? w - 1 : fx;
  const cy = fy < 0 ? 0 : fy > h - 1 ? h - 1 : fy;
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const tx = cx - x0;
  const ty = cy - y0;
  const i00 = (y0 * w + x0) * 4 + ch;
  const i10 = (y0 * w + x1) * 4 + ch;
  const i01 = (y1 * w + x0) * 4 + ch;
  const i11 = (y1 * w + x1) * 4 + ch;
  const top = buf[i00] + (buf[i10] - buf[i00]) * tx;
  const bot = buf[i01] + (buf[i11] - buf[i01]) * tx;
  return (top + (bot - top) * ty) / 255;
}

/**
 * Deterministic optical glass transmission (Snell refraction, grazing RGB dispersion, Beer-Lambert
 * absorption, Schlick-Fresnel rims, internal crystal reflections & caustics) and carved obsidian
 * stone compositing over the already-composited backdrop `dst`.
 */
export function compositeOpticalSurfaceLayer(
  dst: Uint8Array, src: Uint8Array, width: number, height: number,
  optical: CompositorOpticalSurface, opacity: number, maskAlpha?: Uint8Array,
): Uint8Array {
  const count = pixelCount(width, height);
  checkLength(dst, count * 4, 'Optical destination');
  checkLength(src, count * 4, 'Optical source');
  checkLength(optical.normalRgba, count * 4, 'Optical normal map');
  if (maskAlpha) checkLength(maskAlpha, count, 'Optical mask');
  if (!Number.isFinite(opacity)) throw new RangeError('Layer opacity must be finite');
  const strength = clamp01(opacity);
  if (strength === 0) return dst;

  const { normalRgba, depth, partIds, materials, lightRig } = optical;
  let hasGlass = false;
  for (const m of materials.values()) {
    if (m.preset.kind === 'glass') { hasGlass = true; break; }
  }
  const backdrop = hasGlass ? dst.slice() : dst;

  // Compute covered depth span for normalized thickness / optical-path modulation.
  let dMin = Infinity;
  let dMax = -Infinity;
  if (depth) {
    for (let p = 0; p < count; p++) {
      if (src[p * 4 + 3] === 0) continue;
      const d = depth[p];
      if (!Number.isFinite(d)) continue;
      if (d < dMin) dMin = d;
      if (d > dMax) dMax = d;
    }
  }
  const hasDepthSpan = dMax > dMin && Number.isFinite(dMin) && Number.isFinite(dMax);
  const dSpan = hasDepthSpan ? dMax - dMin : 1;

  // Derive scene lighting state (intro cold ice-cobalt vs post-drop clear silver + warm vermilion caustics).
  const key = lightRig?.key;
  const fill = lightRig?.fill;
  const rim = lightRig?.rim;
  const keyDir = key?.direction ?? [0.62, 0.56, 0.55];
  const keyCol = key?.color ?? [0.92, 0.95, 1.0];
  const keyInt = key ? clamp01(key.intensity * 0.58) : 0.72;
  const fillDir = fill?.direction ?? [-0.7, -0.2, 0.68];
  const fillCol = fill?.color ?? [0.06, 0.14, 0.30];
  const fillInt = fill ? clamp01(fill.intensity * 0.75) : 0.1;
  const rimDir = rim?.direction ?? [-0.6, 0.5, -0.6];
  const rimCol = rim?.color ?? [0.28, 0.58, 1.0];
  const rimInt = rim ? clamp01(rim.intensity * 0.42) : 0.65;

  // Blinn-Phong half vector for key light (viewer V = [0, 0, 1]).
  let hkx = keyDir[0];
  let hky = keyDir[1];
  let hkz = keyDir[2] + 1;
  const hkl = Math.sqrt(hkx * hkx + hky * hky + hkz * hkz) || 1;
  hkx /= hkl; hky /= hkl; hkz /= hkl;

  const fillWarmth = fill ? clamp01((fill.color[0] - fill.color[2]) * fill.intensity * 1.15) : 0;
  const rimWarmth = rim ? clamp01((rim.color[0] - rim.color[2]) * rim.intensity * 0.42) : 0;
  const warmShift = clamp01(fillWarmth * 0.82 + rimWarmth * 0.32);

  // Resolution-independent pixel scale (calibrated at 1080px reference width).
  const resScale = width / 1080;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      const i = p * 4;
      const srcA = src[i + 3];
      if (srcA === 0) continue;
      const maskByte = maskAlpha ? maskAlpha[p] : 255;
      if (maskByte === 0) continue;
      const cov = (srcA / 255) * (maskByte / 255) * strength;
      if (cov <= 0) continue;

      const partId = partIds ? partIds[p] : 1;
      const mat = materials.get(partId);
      const srcR = src[i] / 255;
      const srcG = src[i + 1] / 255;
      const srcB = src[i + 2] / 255;

      if (!mat) {
        // Fallback normal source-over blend for parts without an optical/stone preset.
        const keep = 1 - cov;
        dst[i] = toByte(srcR * cov * 255 + backdrop[i] * keep);
        dst[i + 1] = toByte(srcG * cov * 255 + backdrop[i + 1] * keep);
        dst[i + 2] = toByte(srcB * cov * 255 + backdrop[i + 2] * keep);
        dst[i + 3] = toByte(255 * (cov + (backdrop[i + 3] / 255) * keep));
        continue;
      }

      // Decode camera-space unit normal N = (nx, ny, nz), with +X right, +Y up, +Z toward viewer.
      let nx = 0;
      let ny = 0;
      let nz = 1;
      if (normalRgba[i + 3] > 0) {
        nx = normalRgba[i] / 127.5 - 1;
        ny = normalRgba[i + 1] / 127.5 - 1;
        nz = normalRgba[i + 2] / 127.5 - 1;
        const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
      }
      const cosI = clamp01(nz);
      const grazing = 1 - cosI;

      // Local normal curvature / facet ridge from 4-connected neighbors inside the silhouette.
      let ridge = 0;
      if (x > 0 && x + 1 < width) {
        const il = (p - 1) * 4;
        const ir = (p + 1) * 4;
        if (normalRgba[il + 3] > 0 && normalRgba[ir + 3] > 0) {
          ridge += (
            Math.abs(normalRgba[ir] - normalRgba[il])
            + Math.abs(normalRgba[ir + 1] - normalRgba[il + 1])
            + Math.abs(normalRgba[ir + 2] - normalRgba[il + 2])
          ) / 255;
        }
      }
      if (y > 0 && y + 1 < height) {
        const iu = (p - width) * 4;
        const id = (p + width) * 4;
        if (normalRgba[iu + 3] > 0 && normalRgba[id + 3] > 0) {
          ridge += (
            Math.abs(normalRgba[id] - normalRgba[iu])
            + Math.abs(normalRgba[id + 1] - normalRgba[iu + 1])
            + Math.abs(normalRgba[id + 2] - normalRgba[iu + 2])
          ) / 255;
        }
      }
      if (hasDepthSpan && depth && x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
        const dL = depth[p - 1];
        const dR = depth[p + 1];
        const dU = depth[p - width];
        const dD = depth[p + width];
        if (Number.isFinite(dL) && Number.isFinite(dR) && Number.isFinite(dU) && Number.isFinite(dD)) {
          const dd = (Math.abs(dR - dL) + Math.abs(dD - dU)) / dSpan;
          ridge += clamp01(dd * 5.5) * 0.55;
        }
      }
      ridge = clamp01(ridge * 0.72);

      const srcLuma = 0.2126 * srcR + 0.7152 * srcG + 0.0722 * srcB;
      let outR: number;
      let outG: number;
      let outB: number;

      if (mat.preset.kind === 'obsidian_stone') {
        const stone = mat.preset;
        const base = mat.tintRgb ?? stone.baseRgb;
        const ndl = clamp01(nx * keyDir[0] + ny * keyDir[1] + nz * keyDir[2]);
        const fillNdl = clamp01(0.5 + 0.5 * (nx * fillDir[0] + ny * fillDir[1] + nz * fillDir[2]));
        const rimDot = clamp01(0.5 + 0.5 * (nx * rimDir[0] + ny * rimDir[1] + nz * rimDir[2]));
        const g2 = grazing * grazing;
        // Heavy matte/carved obsidian shading: dark stone body, subtle chiselled bevel highlights, zero transmission.
        const shade = 0.24 + (0.62 * ndl * keyInt + 0.14 * fillNdl * fillInt) * (1 + stone.lightResponse);
        const detail = 1 - stone.detailWeight + stone.detailWeight * (0.45 + 0.9 * srcLuma);
        const chisel = ridge * stone.chiselRim * (0.30 + 0.70 * ndl);
        const rimGlow = g2 * rimDot * rimInt * 0.20;
        outR = filmicClamp(base[0] * shade * detail + chisel * (base[0] * 1.35 + 0.09 * keyCol[0]) + rimGlow * rimCol[0] * 0.45);
        outG = filmicClamp(base[1] * shade * detail + chisel * (base[1] * 1.35 + 0.09 * keyCol[1]) + rimGlow * rimCol[1] * 0.45);
        outB = filmicClamp(base[2] * shade * detail + chisel * (base[2] * 1.35 + 0.09 * keyCol[2]) + rimGlow * rimCol[2] * 0.45);
      } else {
        const glass: OpticalGlassPreset = mat.preset;
        const depthNear = hasDepthSpan && depth && Number.isFinite(depth[p])
          ? clamp01(1 - (depth[p] - dMin) / dSpan) : 0.5;

        // 1. Snell's law refraction with IOR ~ 1.50 and grazing RGB chromatic dispersion.
        const eta = 1 / glass.ior;
        const sin2T = eta * eta * (1 - cosI * cosI);
        const cosT = Math.sqrt(Math.max(0, 1 - sin2T));
        const refractCoeff = eta * cosI - cosT; // negative: bends convex glass rays inward toward normal
        const dispPx = glass.refractionPx * resScale * (0.72 + 0.46 * depthNear);
        const dxG = refractCoeff * nx * dispPx;
        const dyG = -refractCoeff * ny * dispPx;
        const dispSplit = glass.dispersion * (0.28 + 0.72 * grazing);
        const bgR = sampleBackdropCh(backdrop, width, height, x + dxG * (1 - dispSplit), y + dyG * (1 - dispSplit), 0);
        const bgG = sampleBackdropCh(backdrop, width, height, x + dxG, y + dyG, 1);
        const bgB = sampleBackdropCh(backdrop, width, height, x + dxG * (1 + dispSplit * 1.15), y + dyG * (1 + dispSplit * 1.15), 2);
        const bgLuma = 0.2126 * bgR + 0.7152 * bgG + 0.0722 * bgB;

        // 2. Schlick-Fresnel reflection (F0 = ((ior-1)/(ior+1))^2).
        const r0 = (glass.ior - 1) / (glass.ior + 1);
        const f0 = r0 * r0;
        const g2 = grazing * grazing;
        const g5 = g2 * g2 * grazing;
        const fresnel = clamp01(f0 + (1 - f0) * g5);

        // 3. Beer-Lambert translucent center absorption:
        //    cold ice-cobalt in intro (warmShift ~ 0), clear translucent silver after 4.4s drop (warmShift ~ 1).
        const baseAbs = mat.tintRgb ?? glass.absorptionRgb;
        const absR0 = mixNum(baseAbs[0] * 0.72, 0.94, warmShift);
        const absG0 = mixNum(baseAbs[1] * 0.92, 0.96, warmShift);
        const absB0 = mixNum(Math.min(1, baseAbs[2] * 1.08), 1.00, warmShift);
        const absAmt = glass.absorptionStrength * (0.44 + 0.56 * grazing);
        const transGain = clamp01(glass.transmission * (1 - fresnel * 0.68)) * (1.10 + 0.18 * cosI);
        const trR = bgR * mixNum(1, absR0, absAmt) * transGain;
        const trG = bgG * mixNum(1, absG0, absAmt) * transGain;
        const trB = bgB * mixNum(1, absB0, absAmt) * transGain;

        // 4. Subtle sculpted crystal volume scatter so glass retains 3D solidity even over dark negative space,
        //    while keeping face-on interior optically clear so refracted backlight shafts & arch dominate.
        const bodyScale = (0.032 + 0.068 * srcLuma * (0.35 + 0.65 * grazing)) * (1 - clamp01(bgLuma * 1.25) * 0.78);
        const bodyR = mixNum(0.14, 0.38, warmShift) * bodyScale;
        const bodyG = mixNum(0.34, 0.42, warmShift) * bodyScale;
        const bodyB = mixNum(0.72, 0.50, warmShift) * bodyScale;

        // 5. Internal crystal reflection: second-bounce reflection of the cathedral backdrop along reflected normal.
        const reflPx = glass.refractionPx * resScale * 1.45;
        const rx = x - nx * reflPx;
        const ry = y + ny * reflPx;
        const rcx = rx < 0 ? 0 : rx > width - 1 ? width - 1 : rx;
        const rcy = ry < 0 ? 0 : ry > height - 1 ? height - 1 : ry;
        const rx0 = Math.floor(rcx);
        const ry0 = Math.floor(rcy);
        const rx1 = rx0 + 1 < width ? rx0 + 1 : rx0;
        const ry1 = ry0 + 1 < height ? ry0 + 1 : ry0;
        const rtx = rcx - rx0;
        const rty = rcy - ry0;
        const ri00 = (ry0 * width + rx0) * 4;
        const ri10 = (ry0 * width + rx1) * 4;
        const ri01 = (ry1 * width + rx0) * 4;
        const ri11 = (ry1 * width + rx1) * 4;
        const rfR = ((backdrop[ri00] + (backdrop[ri10] - backdrop[ri00]) * rtx) * (1 - rty)
          + (backdrop[ri01] + (backdrop[ri11] - backdrop[ri01]) * rtx) * rty) / 255;
        const rfG = ((backdrop[ri00 + 1] + (backdrop[ri10 + 1] - backdrop[ri00 + 1]) * rtx) * (1 - rty)
          + (backdrop[ri01 + 1] + (backdrop[ri11 + 1] - backdrop[ri01 + 1]) * rtx) * rty) / 255;
        const rfB = ((backdrop[ri00 + 2] + (backdrop[ri10 + 2] - backdrop[ri00 + 2]) * rtx) * (1 - rty)
          + (backdrop[ri01 + 2] + (backdrop[ri11 + 2] - backdrop[ri01 + 2]) * rtx) * rty) / 255;
        const reflWeight = glass.internalReflection * clamp01(fresnel * 1.42 + ridge * 0.62);

        // 6. Specular highlights (3D Blinn-Phong key + Schlick-Fresnel rim + cartridge foil specular peaks).
        const ndh = clamp01(nx * hkx + ny * hky + nz * hkz);
        const ndh2 = ndh * ndh;
        const ndh4 = ndh2 * ndh2;
        const ndh8 = ndh4 * ndh4;
        const specKey = (ndh8 * ndh8 * ndh8 * ndh8 * 0.96 + ndh8 * 0.12) * keyInt;
        const rimDot = 0.35 + 0.65 * clamp01(0.5 + 0.5 * (nx * rimDir[0] + ny * rimDir[1] + nz * rimDir[2]));
        const fresRim = clamp01(g2 * 0.38 + g5 * 1.30) * glass.fresnelBoost * rimDot * (0.45 + 0.55 * rimInt);
        const hotFoil = smoothstep(0.60, 0.98, srcLuma);
        const foilSpec = glass.surfaceReflectance * (fresnel * 0.95 + hotFoil * 0.66 + ridge * 0.32);
        const ridgeGlint = ridge * glass.ridgeStrength * (0.20 + 0.56 * fresnel + 0.24 * keyInt);

        // 7. Internal caustics: icy crystal shimmer in intro, glowing warm vermilion caustics after drop.
        const fillDot = clamp01(0.5 + 0.5 * (nx * fillDir[0] + ny * fillDir[1] + nz * fillDir[2]));
        const causticFocus = clamp01(ridge * 0.64 + g2 * 0.38 + smoothstep(0.08, 0.68, bgLuma) * 0.52 * (0.35 + 0.65 * grazing));
        const causticAmp = glass.causticStrength * (
          (1 - warmShift) * 0.24
          + warmShift * (0.40 + 0.60 * fillDot) * (0.48 + 0.52 * fillInt) * 0.84
        );
        const caustR = mixNum(0.36, Math.max(0.95, fillCol[0]), warmShift);
        const caustG = mixNum(0.76, fillCol[1] * 1.10, warmShift);
        const caustB = mixNum(1.00, fillCol[2] * 0.90, warmShift);

        const rimTintR = mixNum(0.68, rimCol[0], 0.55);
        const rimTintG = mixNum(0.84, rimCol[1], 0.55);
        const rimTintB = mixNum(1.00, rimCol[2], 0.55);

        outR = filmicClamp(
          trR + bodyR + rfR * reflWeight + srcR * foilSpec
          + keyCol[0] * specKey * 0.76 + rimTintR * fresRim * 0.56
          + mixNum(0.84, 1.0, warmShift) * ridgeGlint * 0.46
          + caustR * causticFocus * causticAmp,
        );
        outG = filmicClamp(
          trG + bodyG + rfG * reflWeight + srcG * foilSpec
          + keyCol[1] * specKey * 0.76 + rimTintG * fresRim * 0.56
          + mixNum(0.92, 0.94, warmShift) * ridgeGlint * 0.46
          + caustG * causticFocus * causticAmp,
        );
        outB = filmicClamp(
          trB + bodyB + rfB * reflWeight + srcB * foilSpec
          + keyCol[2] * specKey * 0.76 + rimTintB * fresRim * 0.56
          + 1.0 * ridgeGlint * 0.46
          + caustB * causticFocus * causticAmp,
        );
      }

      const keep = 1 - cov;
      dst[i] = toByte(outR * 255 * cov + backdrop[i] * keep);
      dst[i + 1] = toByte(outG * 255 * cov + backdrop[i + 1] * keep);
      dst[i + 2] = toByte(outB * 255 * cov + backdrop[i + 2] * keep);
      dst[i + 3] = toByte(255 * (cov + (backdrop[i + 3] / 255) * keep));
    }
  }
  return dst;
}

const VOID_LUMA = 0.045;
const DEFAULT_GLASS_FEATHER_PX = 16;

/** Refract the accumulated backdrop inside one vertical strip, feathered at both edges, in place. */
function applyBackdropOptics(
  dst: Uint8Array, width: number, height: number, optics: CompositorBackdropOptics, layerOpacity: number,
): void {
  const mix = clamp01(layerOpacity * (optics.opacity ?? 1));
  if (!(mix > 0) || !(optics.widthNorm > 0)) return;
  const half = optics.widthNorm * width * 0.5;
  const centre = optics.xCenterNorm * width;
  const x0 = Math.max(0, Math.min(width, Math.round(centre - half)));
  const x1 = Math.max(0, Math.min(width, Math.round(centre + half)));
  if (x1 <= x0) return;
  const refracted = applySpatialOpticsPass(dst, width, height, {
    flutedGlass: {
      ribCount: optics.ribCount, ampPx: optics.ampPx, dispersionPx: optics.dispersionPx, angleRad: optics.angleRad,
      region: { x0, y0: 0, x1, y1: height },
    },
  });
  const feather = optics.featherPx ?? DEFAULT_GLASS_FEATHER_PX;
  for (let x = x0; x < x1; x++) {
    const edge = Math.min(x - x0, x1 - 1 - x) + 0.5;
    const w = mix * (feather > 0 ? smoothstep(0, feather, edge) : 1);
    if (w <= 0) continue;
    for (let y = 0; y < height; y++) {
      const i = (y * width + x) * 4;
      // Dark-void protection: suppress specular rib lift over near-black backdrop.
      const t = Math.min(1, lumaByte(dst, i) / 255 / VOID_LUMA);
      const lift = t * t * t * t * t * t * t * t;
      for (let c = 0; c < 3; c++) {
        const o = dst[i + c];
        const r = refracted[i + c];
        const target = r > o ? o + (r - o) * lift : r;
        dst[i + c] = toByte(o + (target - o) * w);
      }
    }
  }
}

/**
 * For each depth layer, a function scaling a source's alpha by the transmittance (`1 - frontCoverage`)
 * left by nearer depth layers. Layers that no nearer layer covers get no entry.
 */
function resolveDepthOcclusion(
  layers: readonly CompositorLayer[], channels: ReadonlyMap<string, LayerChannels>, count: number,
): Map<string, (source: Uint8Array) => Uint8Array> {
  const out = new Map<string, (source: Uint8Array) => Uint8Array>();
  const depthLayers = layers.filter((l) => l.depth !== undefined && l.visible !== false);
  for (const l of depthLayers) checkLength(l.depth!, count, `Depth of layer ${l.id}`);
  for (const back of depthLayers) {
    const backDepth = back.depth!;
    const backAlpha = channels.get(back.id)!.alpha;
    let transmittance: Float32Array | undefined;
    for (const front of depthLayers) {
      if (front === back) continue;
      const frontDepth = front.depth!;
      const frontAlpha = channels.get(front.id)!.alpha;
      const frontOpacity = clamp01(front.opacity);
      for (let p = 0; p < count; p++) {
        const fa = frontAlpha[p];
        if (fa === 0 || backAlpha[p] === 0) continue;
        const df = frontDepth[p];
        const db = backDepth[p];
        if (!Number.isFinite(df) || !Number.isFinite(db) || !(df < db)) continue;
        transmittance ??= new Float32Array(count).fill(1);
        transmittance[p] *= 1 - (fa / 255) * frontOpacity;
      }
    }
    if (!transmittance) continue;
    const t = transmittance;
    out.set(back.id, (source) => {
      const next = new Uint8Array(source);
      for (let p = 0, i = 3; p < count; p++, i += 4) if (t[p] < 1) next[i] = Math.round(source[i] * t[p]);
      return next;
    });
  }
  return out;
}

/** Resolve processed channels by dependency, then composite in the supplied order. */
export function compositeLayerStack(opts: CompositeLayerStackOptions): CompositeLayerStackResult {
  const { width, height, layers, baseRgba } = opts;
  const count = pixelCount(width, height);
  if (baseRgba) checkLength(baseRgba, count * 4, 'Base RGBA');
  const rgba = baseRgba ? new Uint8Array(baseRgba) : new Uint8Array(count * 4);
  const byId = new Map<string, CompositorLayer>();
  for (const layer of layers) {
    if (byId.has(layer.id)) throw new Error(`Duplicate compositor layer ${layer.id}`);
    byId.set(layer.id, layer);
  }

  const layerChannels = new Map<string, LayerChannels>();
  const resolved = new Map<string, ResolvedLayer>();
  const resolving = new Set<string>();

  function resolve(id: string): ResolvedLayer {
    const cached = resolved.get(id);
    if (cached) return cached;
    if (resolving.has(id)) throw new Error(`Compositor layer dependency cycle: ${[...resolving, id].join(' -> ')}`);
    const layer = byId.get(id);
    if (!layer) throw new Error(`Unknown compositor layer ${id}`);
    resolving.add(id);

    const ops = layer.operators ?? [];
    for (const op of ops) {
      for (const ref of operatorLayerRefs(op)) resolve(ref);
    }
    const source = applyOperatorChain(layer.rgba, width, height, ops, layerChannels);
    const spec = layer.mask;
    if (spec?.sourceLayerId !== undefined && spec.kind !== 'vector_cutout' && spec.kind !== 'starburst_cutout') {
      resolve(spec.sourceLayerId);
    }
    const mask = spec && computeLayerMask(spec, width, height, layerChannels);
    const layerRgba = mask ? new Uint8Array(source) : source;
    const alpha = new Uint8Array(count);
    const luma = new Uint8Array(count);
    for (let p = 0, i = 0; p < count; p++, i += 4) {
      const coverage = mask ? Math.round(source[i + 3] * mask[p] / 255) : source[i + 3];
      layerRgba[i + 3] = alpha[p] = coverage;
      luma[p] = Math.round(lumaByte(source, i));
    }
    layerChannels.set(id, { rgba: layerRgba, alpha, luma });
    const result = { source, mask };
    resolved.set(id, result);
    resolving.delete(id);
    return result;
  }

  for (const layer of layers) resolve(layer.id);
  const occlusion = opts.depthSort ? resolveDepthOcclusion(layers, layerChannels, count) : undefined;

  for (const layer of layers) {
    const { source: rawSource, mask } = resolve(layer.id);
    const source = occlusion?.get(layer.id)?.(rawSource) ?? rawSource;
    if (layer.visible !== false) {
      if (layer.backdropOptics && layer.backdropOptics.kind === 'fluted_glass') {
        applyBackdropOptics(rgba, width, height, layer.backdropOptics, layer.opacity);
      }
      if (layer.opticalSurface) {
        compositeOpticalSurfaceLayer(rgba, source, width, height, layer.opticalSurface, layer.opacity, mask);
      } else {
        blendRgbaLayer(rgba, source, width, height, layer.blendMode, layer.opacity, mask);
      }
    }
  }
  return { rgba, layerChannels, sha256: sha256Hex(rgba) };
}

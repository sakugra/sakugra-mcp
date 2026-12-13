import {
  clamp01, decodePng, detHash01, hexToRgbTuple, roundHalfUp, VIDEO_FPS, vNormalize,
  type CelOverlaySpec, type FilmDoc, type Image, type Vec3,
} from '@sakugra/contracts';
import { applyStyleCartridgeToGbuffer, type CartridgeApplyOptions, type CartridgeGbuffer } from './cartridgeBridge.ts';
import {
  fallbackStageLayerSource, STAGE_DEFAULT_CEL_CANVAS_PX, type StageLayerSourceProvider,
} from './stage/perspectiveStage.ts';

type SurfaceOverrides = Readonly<FilmDoc['lanes']['surface']>;

interface SurfaceMaterialPreset {
  readonly toneOffset: number;
  readonly contrast: number;
  readonly shadowResponse: number;
  readonly specular: number;
  readonly rim: number;
  /** Camera-space normal displacement along X and Y. */
  readonly relief: readonly [number, number];
  readonly emission?: number;
}

export const SURFACE_MATERIAL_PRESETS = {
  matte_paper:          { toneOffset: 0.10, contrast: 0.84, shadowResponse: 0.65, specular: 0.01, rim: 0.01, relief: [0.022, 0.022] },
  brushed_brass:       { toneOffset: 0.03, contrast: 1.18, shadowResponse: 0.92, specular: 0.20, rim: 0.13, relief: [0.055, 0.008] },
  obsidian_gloss:      { toneOffset: -0.16, contrast: 1.25, shadowResponse: 1.22, specular: 0.27, rim: 0.12, relief: [0.006, 0.006] },
  velvet_cape:         { toneOffset: -0.12, contrast: 0.93, shadowResponse: 1.18, specular: 0.02, rim: 0.23, relief: [0.018, 0.032] },
  cel_ink:             { toneOffset: -0.06, contrast: 1.44, shadowResponse: 1.12, specular: 0.01, rim: 0.02, relief: [0.006, 0.006] },
  chrome_mirror:       { toneOffset: -0.02, contrast: 1.48, shadowResponse: 1.28, specular: 0.36, rim: 0.29, relief: [0.005, 0.005] },
  chalk_pastel:        { toneOffset: 0.12, contrast: 0.72, shadowResponse: 0.55, specular: 0.01, rim: 0.04, relief: [0.044, 0.044] },
  emissive_vermilion:  { toneOffset: 0.16, contrast: 0.80, shadowResponse: 0.24, specular: 0.04, rim: 0.10, relief: [0.014, 0.014], emission: 0.82 },
} as const satisfies Record<string, SurfaceMaterialPreset>;

export type OpticalSurfaceKind = 'glass' | 'obsidian_stone';

export interface OpticalGlassPreset {
  readonly kind: 'glass';
  /** Index of refraction (optical glass ~ 1.50). */
  readonly ior: number;
  /** RGB chromatic dispersion spread at grazing angles (fraction of refraction offset). */
  readonly dispersion: number;
  /** Base screen-space refraction offset in pixels at 1080px reference width. */
  readonly refractionPx: number;
  /** Center optical transmission at normal incidence (0..1). */
  readonly transmission: number;
  /** Base translucent center absorption tint RGB in [0, 1]. */
  readonly absorptionRgb: readonly [number, number, number];
  /** Absorption density (0..1). */
  readonly absorptionStrength: number;
  /** Schlick-Fresnel rim multiplier for crisp specular silhouettes and facet edges. */
  readonly fresnelBoost: number;
  /** Weight of the styled cartridge foil highlights preserved on specular peaks / grazing facets. */
  readonly surfaceReflectance: number;
  /** Internal crystal second-bounce reflection strength (0..1). */
  readonly internalReflection: number;
  /** Internal caustic intensity driven by scene lighting and normal curvature (0..1). */
  readonly causticStrength: number;
  /** Normal-curvature facet ridge glint intensity (0..1). */
  readonly ridgeStrength: number;
}

export interface CarvedObsidianStonePreset {
  readonly kind: 'obsidian_stone';
  /** Base dark obsidian albedo RGB in [0, 1]. */
  readonly baseRgb: readonly [number, number, number];
  /** Fraction of cartridge-styled shading detail folded into carved stone relief (0..1). */
  readonly detailWeight: number;
  /** Subtle chiselled ridge highlight strength on sharp normal edges (0..1). */
  readonly chiselRim: number;
  /** Diffuse light response (low for heavy matte carved stone). */
  readonly lightResponse: number;
}

export type OpticalSurfacePreset = OpticalGlassPreset | CarvedObsidianStonePreset;

/**
 * Deterministic compositor-stage optical surface presets (separate from `SURFACE_MATERIAL_PRESETS`
 * so existing 8 G-buffer presets remain 100% backwards-compatible).
 */
export const OPTICAL_SURFACE_PRESETS = {
  optical_crystal_glass: {
    kind: 'glass',
    ior: 1.50,
    dispersion: 0.28,
    refractionPx: 46,
    transmission: 0.86,
    absorptionRgb: [0.56, 0.80, 1.0],
    absorptionStrength: 0.58,
    fresnelBoost: 1.62,
    surfaceReflectance: 0.42,
    internalReflection: 0.48,
    causticStrength: 0.82,
    ridgeStrength: 0.72,
  },
  optical_crystal_shard: {
    kind: 'glass',
    ior: 1.52,
    dispersion: 0.34,
    refractionPx: 54,
    transmission: 0.88,
    absorptionRgb: [0.64, 0.86, 1.0],
    absorptionStrength: 0.50,
    fresnelBoost: 1.72,
    surfaceReflectance: 0.38,
    internalReflection: 0.56,
    causticStrength: 0.88,
    ridgeStrength: 0.84,
  },
  carved_obsidian_stone: {
    kind: 'obsidian_stone',
    baseRgb: [0.10, 0.12, 0.16],
    detailWeight: 0.20,
    chiselRim: 0.24,
    lightResponse: 0.26,
  },
} as const satisfies Record<string, OpticalSurfacePreset>;

export type OpticalSurfaceRef = keyof typeof OPTICAL_SURFACE_PRESETS;

export interface ResolvedOpticalMaterial {
  readonly preset: OpticalSurfacePreset;
  /** Optional normalized RGB tint in [0, 1] from `tintHex`. */
  readonly tintRgb?: readonly [number, number, number];
}

/** Resolve any compositor-stage optical glass or carved obsidian stone overrides keyed by part ID. */
export function resolveOpticalSurfaceOverrides(overrides: SurfaceOverrides | undefined): Map<number, ResolvedOpticalMaterial> | undefined {
  if (!overrides) return undefined;
  let resolved: Map<number, ResolvedOpticalMaterial> | undefined;
  for (const [id, { materialRef, tintHex }] of Object.entries(overrides)) {
    const partId = Number(id);
    if (!Number.isInteger(partId) || partId < 0 || String(partId) !== id) continue;
    if (!materialRef || !Object.hasOwn(OPTICAL_SURFACE_PRESETS, materialRef)) continue;
    const preset = OPTICAL_SURFACE_PRESETS[materialRef as OpticalSurfaceRef];
    const tint = tintHex && /^#?[\da-f]{6}$/i.test(tintHex) ? hexToRgbTuple(tintHex) : undefined;
    resolved ??= new Map<number, ResolvedOpticalMaterial>();
    resolved.set(partId, {
      preset,
      tintRgb: tint ? [tint[0] / 255, tint[1] / 255, tint[2] / 255] : undefined,
    });
  }
  return resolved;
}

type MaterialRef = keyof typeof SURFACE_MATERIAL_PRESETS;
type ResolvedOverride = { material?: SurfaceMaterialPreset; tint?: Vec3 };

const VERMILION: Vec3 = [214, 54, 31];
const FRONT: Vec3 = [0, 0, 1];
const toByte = (channel: number): number => roundHalfUp(255 * clamp01(channel));

function resolveOverrides(overrides: SurfaceOverrides): Map<number, ResolvedOverride> {
  const resolved = new Map<number, ResolvedOverride>();
  for (const [id, { materialRef, tintHex }] of Object.entries(overrides)) {
    const partId = Number(id);
    if (!Number.isInteger(partId) || partId < 0 || String(partId) !== id) continue;
    const material = materialRef && Object.hasOwn(SURFACE_MATERIAL_PRESETS, materialRef)
      ? SURFACE_MATERIAL_PRESETS[materialRef as MaterialRef] : undefined;
    const tint = tintHex && /^#?[\da-f]{6}$/i.test(tintHex) ? hexToRgbTuple(tintHex) : undefined;
    if (material || tint) resolved.set(partId, { material, tint });
  }
  return resolved;
}

function materialTone(
  material: SurfaceMaterialPreset, tone: number, visibility: number, facing: number,
): number {
  const base = (tone - 0.5) * material.contrast + 0.5 + material.toneOffset;
  const facing2 = facing * facing;
  const facing4 = facing2 * facing2;
  const reflection = facing4 * facing4 * material.specular * visibility;
  const grazing = 1 - facing;
  const rim = grazing * grazing * material.rim;
  return clamp01(base * (0.65 + 0.35 * visibility) + reflection + rim);
}

/**
 * Copy planes on their first write. Missing optional planes keep their neutral values for other
 * parts (zero alpha for normals/emission). Unknown material refs leave the tint usable.
 */
export function applyPartSurfaceOverridesToGbuffer(
  gbuffer: CartridgeGbuffer, surfaceOverrides: SurfaceOverrides,
): CartridgeGbuffer {
  const { width, partIds } = gbuffer;
  const overrides = resolveOverrides(surfaceOverrides);
  if (!partIds || overrides.size === 0) return { ...gbuffer };

  let diffuseRgba: Uint8Array | undefined;
  let normalRgba: Uint8Array | undefined;
  let emissionRgba: Uint8Array | undefined;
  let shadowMask: Uint8Array | undefined;
  for (let k = 0; k < partIds.length; k++) {
    const override = overrides.get(partIds[k]);
    const o = k * 4;
    const alpha = gbuffer.diffuseRgba[o + 3];
    if (!override || !alpha) continue;
    const { material, tint } = override;
    diffuseRgba ??= gbuffer.diffuseRgba.slice();
    const r = diffuseRgba[o] / 255;
    const g = diffuseRgba[o + 1] / 255;
    const b = diffuseRgba[o + 2] / 255;
    const tone = 0.299 * r + 0.587 * g + 0.114 * b;
    let shaped = tone;
    if (material) {
      normalRgba ??= gbuffer.normalRgba?.slice() ?? new Uint8Array(diffuseRgba.length);
      const sourceNormal = normalRgba[o + 3]
        ? vNormalize([normalRgba[o] / 127.5 - 1, normalRgba[o + 1] / 127.5 - 1, normalRgba[o + 2] / 127.5 - 1], FRONT)
        : FRONT;
      const x = k % width;
      const y = Math.floor(k / width);
      const part = partIds[k];
      const dx = (2 * detHash01(x, y, part) - 1) * material.relief[0];
      const dy = (2 * detHash01(x, y, part ^ 0x9e3779b9) - 1) * material.relief[1];
      const [nx, ny, nz] = vNormalize([sourceNormal[0] + dx, sourceNormal[1] + dy, sourceNormal[2]], FRONT);
      normalRgba[o] = toByte(0.5 + 0.5 * nx);
      normalRgba[o + 1] = toByte(0.5 + 0.5 * ny);
      normalRgba[o + 2] = toByte(0.5 + 0.5 * nz);
      normalRgba[o + 3] ||= alpha;

      let visibility = 1;
      if (gbuffer.shadowMask) {
        shadowMask ??= gbuffer.shadowMask.slice();
        visibility = clamp01(1 - (1 - shadowMask[k] / 255) * material.shadowResponse);
        shadowMask[k] = toByte(visibility);
      }
      shaped = materialTone(material, tone, visibility, clamp01(nz));
      if (material.emission !== undefined) {
        emissionRgba ??= gbuffer.emissionRgba?.slice() ?? new Uint8Array(diffuseRgba.length);
        const swatch = tint ?? VERMILION;
        const strength = material.emission * (0.4 + 0.6 * shaped);
        const hasEmission = emissionRgba[o + 3] > 0;
        for (let channel = 0; channel < 3; channel++) {
          emissionRgba[o + channel] = Math.max(hasEmission ? emissionRgba[o + channel] : 0, roundHalfUp(swatch[channel] * strength));
        }
        emissionRgba[o + 3] = Math.max(emissionRgba[o + 3], alpha);
      }
    }
    const shift = shaped - tone;
    diffuseRgba[o] = tint ? roundHalfUp(tint[0] * shaped) : toByte(r + shift);
    diffuseRgba[o + 1] = tint ? roundHalfUp(tint[1] * shaped) : toByte(g + shift);
    diffuseRgba[o + 2] = tint ? roundHalfUp(tint[2] * shaped) : toByte(b + shift);
  }

  if (!diffuseRgba) return { ...gbuffer };
  return {
    ...gbuffer, diffuseRgba, normalRgba: normalRgba ?? gbuffer.normalRgba,
    emissionRgba: emissionRgba ?? gbuffer.emissionRgba, shadowMask: shadowMask ?? gbuffer.shadowMask,
  };
}

/** Apply the surface lane before the cartridge builds its per-texel samples. */
export function applyStyleCartridgeWithSurfaceOverrides(
  cartridgeId: string, gbuffer: CartridgeGbuffer, surfaceOverrides: SurfaceOverrides, opts: CartridgeApplyOptions = {},
): Image {
  const prepared = applyPartSurfaceOverridesToGbuffer(gbuffer, surfaceOverrides);
  const field = opts.field;
  // A field built from the original planes is stale after a surface edit.
  if (field && prepared.diffuseRgba !== gbuffer.diffuseRgba) {
    return applyStyleCartridgeToGbuffer(cartridgeId, prepared, {
      ...opts, lightRig: opts.lightRig ?? field.lighting?.rig, texelScale: opts.texelScale ?? field.texelScale, field: undefined,
    });
  }
  return applyStyleCartridgeToGbuffer(cartridgeId, prepared, opts);
}

type CelSequenceFrames = Readonly<Record<string, Uint8Array | Image | { readonly png: Uint8Array }>>;
const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

function sequenceSource(path: string, frames: CelSequenceFrames | undefined): Image {
  const asset = frames && Object.hasOwn(frames, path) ? frames[path] : undefined;
  if (!asset) throw new Error(`cel overlay: missing sequence frame ${path}`);
  const size = STAGE_DEFAULT_CEL_CANVAS_PX;
  const image = asset instanceof Uint8Array
    ? (PNG_SIGNATURE.every((byte, i) => asset[i] === byte) ? decodePng(asset) : { width: size, height: size, rgba: asset })
    : 'png' in asset ? decodePng(asset.png) : asset;
  const { width, height, rgba } = image;
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1 || rgba.length !== width * height * 4) {
    throw new RangeError(`cel overlay: invalid RGBA dimensions for sequence frame ${path}`);
  }
  return image;
}

/**
 * Supply cel tracks by stage layer ID on the 60 fps film clock. Stroke coordinates and raw
 * RGBA sequence frames use the default stage cel canvas. PNG and sized images use their own
 * dimensions. Sequence assets are supplied by frame path.
 */
export function makeCelStageLayerProvider(
  celTracksByLayerId: Readonly<Record<string, CelOverlaySpec>>, sequenceFrames?: CelSequenceFrames,
): StageLayerSourceProvider {
  return {
    sourceFor(layer, { frame, pixelsPerUnit }) {
      if (layer.kind !== 'cel_overlay' || !Object.hasOwn(celTracksByLayerId, layer.id)) return undefined;
      const cel = celTracksByLayerId[layer.id];
      const index = Math.floor(frame * cel.fps / VIDEO_FPS);
      if (cel.mode === 'sequence') {
        const path = cel.framePaths?.[index];
        return path === undefined ? { width: 1, height: 1, rgba: new Uint8Array(4) } : sequenceSource(path, sequenceFrames);
      }

      // Sample the first film frame of the exposure, rounding up at fractional boundaries.
      // Hand the active strokes to the stage rasterizer at frame zero to avoid quantizing twice.
      const sample = Math.ceil(index * VIDEO_FPS / cel.fps);
      const strokes = cel.strokes
        ?.filter(({ fromFrame, toFrame }) => sample >= fromFrame && sample <= toFrame)
        .map((stroke) => ({ ...stroke, fromFrame: 0, toFrame: 0 }));
      return fallbackStageLayerSource({ ...layer, cel: { ...cel, strokes } }, 0, pixelsPerUnit);
    },
  };
}

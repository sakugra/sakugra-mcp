import { VIDEO_FPS, clamp01, sha256Hex, type PhotoPlateSpec, type VideoPlateSpec } from '@sakugra/contracts';
import type { StageLayerSource, StageLayerSourceProvider } from '../stage/perspectiveStage.ts';

export interface PlateKeyOptions extends Partial<PhotoPlateSpec & VideoPlateSpec> {
  /** RGB8 backdrop color. Defaults to green for the chroma key. */
  readonly chromaRgb?: readonly [number, number, number];
}

export interface KeyedRealWorldPlate {
  readonly rgba: Uint8Array;
  readonly alphaMask: Uint8Array;
  /** SHA-256 of the unmodified decoded RGBA frame. */
  readonly inputSha256: string;
  /** Original asset digest when supplied by the plate spec. */
  readonly sourceSha256?: string;
  readonly ai_generated_pixels: 0;
}

const luma = (rgba: Uint8Array, i: number): number =>
  (2126 * rgba[i] + 7152 * rgba[i + 1] + 722 * rgba[i + 2]) / 2_550_000;

/**
 * Luma keeps bright pixels. Chroma keeps pixels outside the backdrop's RGB distance threshold.
 * Silhouette makes a binary matte from existing transparency, or from luma on an opaque frame.
 * Inverting luma/chroma flips the key while retaining the input alpha as coverage.
 */
export function keyRealWorldPlate(
  rgba: Uint8Array, width: number, height: number, spec: PlateKeyOptions = {},
): KeyedRealWorldPlate {
  const pixels = width * height;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 || rgba.length !== pixels * 4) {
    throw new Error('real-world plate dimensions must match the decoded RGBA byte length');
  }
  if (spec.ai_generated_pixels !== undefined && spec.ai_generated_pixels !== 0) {
    throw new Error('real-world plates require ai_generated_pixels: 0');
  }
  if ((spec.width !== undefined && spec.width !== width) || (spec.height !== undefined && spec.height !== height)) {
    throw new Error('decoded dimensions do not match the plate spec');
  }
  if (spec.inputSha256 !== undefined && !/^[a-f0-9]{64}$/.test(spec.inputSha256)) {
    throw new Error('plate inputSha256 must be a lowercase SHA-256 digest');
  }
  const mode = spec.keyMode ?? 'none';
  const threshold = spec.keyThreshold ?? (mode === 'chroma' ? 0.25 : 0.5);
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error('plate keyThreshold must be in [0, 1]');
  }
  const [r, g, b] = spec.chromaRgb ?? [0, 255, 0];
  const chromaDistance2 = threshold * threshold * 3 * 255 * 255;
  const silhouetteFromAlpha = mode === 'silhouette' && rgba.some((value, i) => (i & 3) === 3 && value < 255);
  const keyed = new Uint8Array(rgba);
  const alphaMask = new Uint8Array(pixels);
  for (let p = 0, i = 0; p < pixels; p++, i += 4) {
    const alpha = rgba[i + 3];
    let coverage: number;
    if (mode === 'none') {
      coverage = spec.invertKey ? 255 - alpha : alpha;
    } else {
      let keep: boolean;
      switch (mode) {
        case 'silhouette':
          keep = silhouetteFromAlpha ? alpha > 0 && alpha / 255 >= threshold : luma(rgba, i) >= threshold;
          break;
        case 'luma':
          keep = luma(rgba, i) >= threshold;
          break;
        case 'chroma': {
          const dr = rgba[i] - r, dg = rgba[i + 1] - g, db = rgba[i + 2] - b;
          keep = dr * dr + dg * dg + db * db > chromaDistance2;
          break;
        }
      }
      coverage = keep !== Boolean(spec.invertKey) ? (mode === 'silhouette' ? 255 : alpha) : 0;
    }
    keyed[i + 3] = alphaMask[p] = coverage;
  }
  return {
    rgba: keyed, alphaMask, inputSha256: sha256Hex(rgba), ai_generated_pixels: 0,
    ...(spec.inputSha256 === undefined ? {} : { sourceSha256: spec.inputSha256 }),
  };
}

export interface PlateGbufferOptions extends PlateKeyOptions {
  /** Scale of Sobel luminance relief. Default 2. */
  readonly normalStrength?: number;
  /** Semantic part id of the keyed subject. Default 1. */
  readonly partId?: number;
}

export interface PlateGbuffer extends Omit<KeyedRealWorldPlate, 'rgba'> {
  readonly width: number;
  readonly height: number;
  readonly diffuseRgba: Uint8Array;
  readonly normalRgba: Uint8Array;
  readonly shadowMask: Uint8Array;
  readonly partIds: Uint16Array;
}

/** Project a keyed plate into the same Base Tone, camera normal and part-id passes as rendered geometry. */
export function plateToGbuffer(
  rgba: Uint8Array, width: number, height: number, opts: PlateGbufferOptions = {},
): PlateGbuffer {
  const { rgba: diffuseRgba, ...keyed } = keyRealWorldPlate(rgba, width, height, opts);
  const { alphaMask } = keyed;
  const strength = opts.normalStrength ?? 2;
  const partId = opts.partId ?? 1;
  if (!Number.isFinite(strength) || strength < 0 || !Number.isInteger(partId) || partId < 1 || partId > 65535) {
    throw new Error('plate normalStrength must be finite and nonnegative, and partId must be in [1, 65535]');
  }
  const normalRgba = new Uint8Array(rgba.length);
  const shadowMask = new Uint8Array(alphaMask.length);
  const partIds = new Uint16Array(alphaMask.length);
  const heights = Float64Array.from(alphaMask, (a, p) => (a / 255) * (0.3 + 0.7 * luma(diffuseRgba, p * 4)));
  for (let y = 0; y < height; y++) {
    const row = y * width, top = Math.max(0, y - 1) * width, bottom = Math.min(height - 1, y + 1) * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      if (!alphaMask[p]) continue;
      const left = Math.max(0, x - 1), right = Math.min(width - 1, x + 1);
      const dx = heights[top + right] - heights[top + left] + 2 * (heights[row + right] - heights[row + left])
        + heights[bottom + right] - heights[bottom + left];
      const dy = heights[bottom + left] - heights[top + left] + 2 * (heights[bottom + x] - heights[top + x])
        + heights[bottom + right] - heights[top + right];
      // Rescale before taking the length to keep the squares bounded.
      const nx = (-dx / 4) * strength, ny = (dy / 4) * strength;
      const normScale = Math.max(Math.abs(nx), Math.abs(ny), 1);
      const sx = nx / normScale, sy = ny / normScale, sz = 1 / normScale;
      const len = Math.sqrt(sx * sx + sy * sy + sz * sz);
      const o = p * 4;
      normalRgba[o] = Math.round(127.5 + 127.5 * sx / len);
      normalRgba[o + 1] = Math.round(127.5 + 127.5 * sy / len);
      normalRgba[o + 2] = Math.round(127.5 + 127.5 * sz / len);
      normalRgba[o + 3] = alphaMask[p];
      shadowMask[p] = Math.round(255 * clamp01(0.5 + heights[p] * 0.5));
      partIds[p] = partId;
    }
  }
  return { ...keyed, width, height, diffuseRgba, normalRgba, shadowMask, partIds };
}

interface DecodedPlateBase extends Omit<StageLayerSource, 'rgba'> {
  /** Digest of the source asset identified by the stage spec, as supplied by the decoder. */
  readonly inputSha256: string;
  readonly ai_generated_pixels: 0;
}

export type DecodedPlateSource = DecodedPlateBase & (
  | { readonly kind: 'photo_plate'; readonly rgba: Uint8Array }
  | { readonly kind: 'video_plate'; frameAt(sourceFrame: number): Uint8Array | null | undefined }
);

/** Supply keyed RGBA to the perspective stage. Video playback starts with the active layer. */
export function makePlateLayerSourceProvider(
  platesByLayerId: Readonly<Record<string, DecodedPlateSource>>,
): StageLayerSourceProvider {
  return {
    sourceFor(layer, { frame }) {
      if (layer.kind !== 'photo_plate' && layer.kind !== 'video_plate') return undefined;
      if (!Object.hasOwn(platesByLayerId, layer.id)) return undefined;
      const source = platesByLayerId[layer.id];
      const { plate } = layer;
      if (source.kind !== layer.kind) throw new Error(`plate ${layer.id}: decoded source kind does not match stage layer`);
      if (source.ai_generated_pixels !== 0 || plate.ai_generated_pixels !== 0) {
        throw new Error(`plate ${layer.id}: ai_generated_pixels must be 0`);
      }
      if (!/^[a-f0-9]{64}$/.test(source.inputSha256) || plate.inputSha256 !== source.inputSha256) {
        throw new Error(`plate ${layer.id}: source SHA-256 does not match stage spec`);
      }
      const { width, height, worldWidth, worldHeight, filter } = source;
      let rgba: Uint8Array | null | undefined;
      if (source.kind === 'photo_plate') {
        rgba = source.rgba;
      } else if (layer.kind === 'video_plate') {
        const sourceFrame = (layer.plate.startFrame ?? 0) + Math.floor((frame - (layer.fromFrame ?? 0)) * (layer.plate.fps ?? VIDEO_FPS) / VIDEO_FPS);
        rgba = source.frameAt(sourceFrame);
      }
      if (!rgba) return undefined;
      const keyed = keyRealWorldPlate(rgba, width, height, plate);
      return { width, height, worldWidth, worldHeight, filter, rgba: keyed.rgba };
    },
  };
}

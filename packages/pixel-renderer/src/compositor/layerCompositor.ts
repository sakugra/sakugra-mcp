import { operatorLayerRefs, sha256Hex, type AtomicOperatorSpec, type BlendMode, type LayerMaskSpec } from '@sakugra/contracts';
import { applyOperatorChain } from './atomicOperators.ts';
import { blendRgbaLayer } from './blendModes.ts';
import { computeLayerMask } from './layerMasks.ts';
import { checkLength, lumaByte, pixelCount, type LayerChannelMap, type LayerChannels } from './rasterMath.ts';

export { applyAtomicOperator, applyOperatorChain } from './atomicOperators.ts';
export { blendRgbaLayer } from './blendModes.ts';
export { computeLayerMask } from './layerMasks.ts';
export type { LayerChannelMap, LayerChannels } from './rasterMath.ts';

export interface CompositorLayer {
  readonly id: string;
  readonly rgba: Uint8Array;
  readonly blendMode: BlendMode;
  readonly opacity: number;
  readonly mask?: LayerMaskSpec;
  readonly operators?: readonly AtomicOperatorSpec[];
  readonly visible?: boolean;
}

export interface CompositeLayerStackOptions {
  readonly width: number;
  readonly height: number;
  /** Bottom to top in draw order. */
  readonly layers: readonly CompositorLayer[];
  readonly baseRgba?: Uint8Array;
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

  for (const layer of layers) {
    const { source, mask } = resolve(layer.id);
    if (layer.visible !== false) blendRgbaLayer(rgba, source, width, height, layer.blendMode, layer.opacity, mask);
  }
  return { rgba, layerChannels, sha256: sha256Hex(rgba) };
}

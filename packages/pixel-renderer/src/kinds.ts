/** Shared texel constants of the kernel. */

export const TRANSPARENT = 255;
/** Texel kinds. `patch` marks a texel painted by a PixelPatch. */
export const KIND = { none: 0, mesh: 1, stroke: 2, ink: 3, outline: 4, glow_stroke: 5, patch: 6 } as const;

/** Why a texel looks the way it does: bit flags set by the passes that touched it (CellResult.rule). */
export const RULE = {
  /** Guided normal-Z occlusion contour: this texel is the farther one of a pair over the threshold. */
  ink_occlusion: 1,
  /** It was marked as occlusion ink but stood alone, so the mark was dropped. */
  ink_dropped_lone: 2,
  /** Silhouette outline (outside or inside, per the look). */
  outline: 4,
  /** A single-texel colour island that took a neighbour's colour (or was erased). */
  orphan_absorbed: 8,
  /** The 3x3 intra-part mode filter replaced its shade step. */
  cluster_filtered: 16,
  /** The light-sweep anti-confetti pass replaced its normal. */
  confetti_fixed: 32,
  /** A stroke texel the L-corner cleaner removed. */
  stroke_corner_cleaned: 64,
  /** Look-specific ink (woodcut hatch line, cel terminator). */
  style_ink: 128,
} as const;

/** One validated hand edit of a diffuse texel: a palette index, or -1 to erase. */
export interface TexelEdit {
  x: number;
  y: number;
  index: number;
}

/** Passes that leave a snapshot in a CellTrace, in the order they run. */
export const TRACE_PASSES = ['resolve', 'ink', 'shade', 'stroke', 'outline', 'orphan', 'patch'] as const;
export type TracePass = (typeof TRACE_PASSES)[number];

/**
 * What the kernel records for explainTexel when RenderOptions.trace is set: the diffuse state
 * after each pass, and the resolver's own per-texel results before strokes overwrite them.
 */
export interface CellTrace {
  stages: { pass: TracePass; kind: Uint8Array; index: Uint8Array; part: Int32Array }[];
  /** Resolved mesh depth, occlusion group and material per texel (before strokes). */
  depth: Float64Array | null;
  group: Uint8Array | null;
  material: Uint8Array | null;
  /** 1 where the occlusion rule marked ink (kept or dropped), and its group pair as low * 256 + high. */
  inkMark: Uint8Array | null;
  inkCode: Uint16Array | null;
}

export function newCellTrace(): CellTrace {
  return { stages: [], depth: null, group: null, material: null, inkMark: null, inkCode: null };
}

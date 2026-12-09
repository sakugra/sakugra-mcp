/**
 * Deterministic Stylus Sketch & Redline Annotation Contracts (`sketchStroke.ts`).
 *
 * MIT open-core safe (zero Node-only APIs, zero Pro IDs).
 * Serializes raw/stabilized stylus input (`PointerEvent` pressure/tilt or mouse)
 * for deterministic 2D-to-3D normal lifting and redline spatial corrections.
 */

export const SKETCH_LAYER_KINDS = ['silhouette', 'crease', 'gesture_bone', 'redline_fix'] as const;
export type SketchLayerKind = (typeof SKETCH_LAYER_KINDS)[number];

export const SKETCH_GUIDE_MODES = [
  'none',
  'thirds',
  'perspective_1pt',
  'perspective_2pt',
  'head_loomis',
  'figure_gesture',
] as const;
export type SketchGuideMode = (typeof SKETCH_GUIDE_MODES)[number];

export interface SketchPoint {
  /** Normalized canvas X in `[0, 1]`. */
  readonly x: number;
  /** Normalized canvas Y in `[0, 1]`. */
  readonly y: number;
  /** Stylus or synthesized pressure in `[0, 1]`. */
  readonly pressure: number;
  /** Optional stylus X tilt in degrees `[-90, 90]`. */
  readonly tiltX?: number;
  /** Optional stylus Y tilt in degrees `[-90, 90]`. */
  readonly tiltY?: number;
  /** Monotonic stroke timestamp in milliseconds (starts at `0`). */
  readonly tMs: number;
}

export interface SketchStroke {
  readonly id: string;
  readonly layer: SketchLayerKind;
  readonly closed: boolean;
  readonly widthPx: number;
  /** Optional polarity for `crease` strokes: `+1` raised ridge, `-1` carved valley. */
  readonly polarity?: 1 | -1;
  readonly points: readonly SketchPoint[];
  readonly note?: string;
}

export interface SketchDocument {
  readonly width: number;
  readonly height: number;
  /** `0` raw hand .. `100` strong stabilization + curve assist. */
  readonly craftAssist: number;
  readonly symmetryX: boolean;
  readonly guideMode: SketchGuideMode;
  readonly strokes: readonly SketchStroke[];
}

export interface RedlineHint {
  readonly strokeId: string;
  readonly bbox: { readonly minX: number; readonly minY: number; readonly maxX: number; readonly maxY: number };
  readonly centroid: { readonly x: number; readonly y: number };
  readonly areaFrac: number;
  readonly directionDeg: number;
  readonly closedLoop: boolean;
  readonly regionLabel: string;
  readonly note?: string;
}

export interface RedlineHintReport {
  readonly count: number;
  readonly hints: readonly RedlineHint[];
  readonly combinedBbox: { readonly minX: number; readonly minY: number; readonly maxX: number; readonly maxY: number } | null;
  readonly summary: string;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function isSketchLayerKind(v: unknown): v is SketchLayerKind {
  return typeof v === 'string' && (SKETCH_LAYER_KINDS as readonly string[]).includes(v);
}

export function isSketchGuideMode(v: unknown): v is SketchGuideMode {
  return typeof v === 'string' && (SKETCH_GUIDE_MODES as readonly string[]).includes(v);
}

export function validateSketchDocument(raw: unknown): SketchDocument | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const o = raw as Record<string, unknown>;
  const width = typeof o.width === 'number' && Number.isFinite(o.width) ? Math.max(64, Math.min(2048, Math.round(o.width))) : 480;
  const height = typeof o.height === 'number' && Number.isFinite(o.height) ? Math.max(64, Math.min(2048, Math.round(o.height))) : 360;
  const craftAssist =
    typeof o.craftAssist === 'number' && Number.isFinite(o.craftAssist)
      ? Math.max(0, Math.min(100, Math.round(o.craftAssist)))
      : 60;
  const symmetryX = Boolean(o.symmetryX);
  const guideMode: SketchGuideMode = isSketchGuideMode(o.guideMode) ? o.guideMode : 'none';
  if (!Array.isArray(o.strokes) || o.strokes.length > 256) return null;

  const strokes: SketchStroke[] = [];
  for (let i = 0; i < o.strokes.length; i++) {
    const s = o.strokes[i] as Record<string, unknown> | null;
    if (!s || typeof s !== 'object' || !isSketchLayerKind(s.layer) || !Array.isArray(s.points) || s.points.length === 0) {
      continue;
    }
    const pts: SketchPoint[] = [];
    for (let j = 0; j < Math.min(s.points.length, 4096); j++) {
      const p = s.points[j] as Record<string, unknown> | null;
      if (!p || typeof p !== 'object') continue;
      if (typeof p.x !== 'number' || typeof p.y !== 'number') continue;
      pts.push({
        x: clamp01(p.x),
        y: clamp01(p.y),
        pressure: typeof p.pressure === 'number' ? clamp01(p.pressure) : 0.5,
        ...(typeof p.tiltX === 'number' && Number.isFinite(p.tiltX) ? { tiltX: Math.max(-90, Math.min(90, p.tiltX)) } : {}),
        ...(typeof p.tiltY === 'number' && Number.isFinite(p.tiltY) ? { tiltY: Math.max(-90, Math.min(90, p.tiltY)) } : {}),
        tMs: typeof p.tMs === 'number' && Number.isFinite(p.tMs) && p.tMs >= 0 ? p.tMs : j * 8,
      });
    }
    if (pts.length === 0) continue;
    strokes.push({
      id: typeof s.id === 'string' && s.id.trim() ? s.id.slice(0, 64) : `s_${i}`,
      layer: s.layer,
      closed: Boolean(s.closed),
      widthPx: typeof s.widthPx === 'number' && Number.isFinite(s.widthPx) ? Math.max(1, Math.min(64, s.widthPx)) : 4,
      ...(s.polarity === -1 || s.polarity === 1 ? { polarity: s.polarity } : {}),
      points: pts,
      ...(typeof s.note === 'string' && s.note.trim() ? { note: s.note.trim().slice(0, 240) } : {}),
    });
  }

  return { width, height, craftAssist, symmetryX, guideMode, strokes };
}

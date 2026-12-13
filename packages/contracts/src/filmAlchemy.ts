/**
 * Film layer algebra: blend modes, masks, atomic operators, signal coupling, edit events
 * (visual silence), editorial typography, captions, diegetic HUD and audio hit markers.
 * All optional extensions of `sakugra.film/1`; omitting them leaves film hashes unchanged.
 */
import { SAMPLE_RATE, SAMPLES_PER_FRAME } from './music/time.ts';
import { arr, bool, int, lit, num, obj, opt, refine, str, tup, type Infer, type Schema } from './schema.ts';

// Shared film primitives. These mirror the private ones in film.ts.
export const filmId = str({ pattern: /^[a-z0-9][a-z0-9_-]*$/ });
export const filmRef = str({ min: 1 });
export const filmFrame = int({ min: 0, max: Math.floor(Number.MAX_SAFE_INTEGER / SAMPLES_PER_FRAME) });
export const filmPositiveFrames = refine(filmFrame, (value) => value === 0 ? 'expected at least one frame' : null);
export const filmColor = str({ pattern: /^[0-9a-fA-F]{6}$/ });
export const filmVec3 = tup(num(), num(), num());
const unit = num({ min: 0, max: 1 });

/**
 * Discriminated union keyed on `key`. Unlike `union`, a bad variant reports its own field errors.
 * Every variant schema must itself declare `key: lit('<tag>')`.
 */
export function taggedUnion<const T extends Record<string, Schema<unknown>>>(key: string, variants: T): Schema<Infer<T[keyof T]>> {
  const tags = Object.keys(variants);
  return {
    kind: 'union',
    check(v, p, e) {
      const tag = typeof v === 'object' && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>)[key] : undefined;
      if (typeof tag !== 'string' || !Object.hasOwn(variants, tag)) {
        e.push(`${p}.${key}: expected one of ${JSON.stringify(tags)}`);
        return;
      }
      variants[tag].check(v, p, e);
    },
  };
}

export const BLEND_MODES = ['Normal', 'Multiply', 'Screen', 'Add', 'Overlay', 'SoftLight', 'Difference', 'Lighten'] as const;
export const BlendMode = lit(...BLEND_MODES);
export type BlendMode = Infer<typeof BlendMode>;

export const LAYER_MASK_KINDS = [
  'alpha', 'alpha_inverted', 'luma', 'luma_inverted', 'vector_cutout', 'starburst_cutout',
] as const;

/** Track-matte kinds (`alpha*`, `luma*`) need `sourceLayerId`; cutouts need their geometry. Points are normalized 0..1. */
export const LayerMaskSpec = refine(
  obj({
    kind: lit(...LAYER_MASK_KINDS),
    sourceLayerId: opt(filmId),
    points: opt(arr(tup(num(), num()))),
    innerRadius: opt(num({ min: 0 })),
    outerRadius: opt(num({ min: 0 })),
    rays: opt(int({ min: 3 })),
    featherPx: opt(num({ min: 0 })),
    invert: opt(bool()),
  }),
  (mask) => {
    if (/^(alpha|luma)/.test(mask.kind) && mask.sourceLayerId === undefined) return `${mask.kind} mask requires sourceLayerId`;
    if (mask.kind === 'vector_cutout' && (mask.points?.length ?? 0) < 3) return 'vector_cutout mask requires at least 3 points';
    if (mask.kind === 'starburst_cutout') {
      if (mask.innerRadius === undefined || mask.outerRadius === undefined || mask.rays === undefined) {
        return 'starburst_cutout mask requires innerRadius, outerRadius and rays';
      }
      if (mask.innerRadius >= mask.outerRadius) return 'starburst_cutout innerRadius must be < outerRadius';
    }
    return null;
  },
);
export type LayerMaskSpec = Infer<typeof LayerMaskSpec>;

const GradientStops = refine(
  arr(obj({ pos: unit, hex: filmColor }), { min: 2 }),
  (stops) => stops.every((stop, i) => i === 0 || stop.pos >= stops[i - 1].pos) ? null : 'gradient stops must be sorted by pos',
);

export const KEYFRAME_INTERPS = ['linear', 'step', 'bezier', 'spring'] as const;

/**
 * One key. `interp` shapes the segment from this key to the next (default linear).
 * Bezier tangents are CSS cubic-bezier control points in normalized segment space:
 * this key's `outTangent` is P1, the next key's `inTangent` is P2. x must lie in [0, 1].
 */
export const KeyframeCurve = obj({
  frame: filmFrame,
  value: num(),
  interp: opt(lit(...KEYFRAME_INTERPS)),
  inTangent: opt(tup(num({ min: 0, max: 1 }), num())),
  outTangent: opt(tup(num({ min: 0, max: 1 }), num())),
  stiffness: opt(num({ gt: 0 })),
  damping: opt(num({ min: 0 })),
});
export type KeyframeCurve = Infer<typeof KeyframeCurve>;

const posNum = num({ gt: 0 });
const nonNegNum = num({ min: 0 });

/** Opt-in fluted-glass pane refracting the composited backdrop under a stage layer. */
export const BackdropOpticsSpec = obj({
  kind: lit('fluted_glass'),
  ribCount: posNum,
  ampPx: nonNegNum,
  dispersionPx: opt(nonNegNum),
  angleRad: opt(num()),
  xCenterNorm: unit,
  widthNorm: unit,
  featherPx: opt(nonNegNum),
  opacity: opt(unit),
  xCenterTrack: opt(arr(KeyframeCurve)),
  opacityTrack: opt(arr(KeyframeCurve)),
});
export type BackdropOpticsSpec = Infer<typeof BackdropOpticsSpec>;

const OPERATOR_VARIANTS = {
  GaussianBlur: obj({ op: lit('GaussianBlur'), radiusPx: num({ min: 0 }), radiusTrack: opt(arr(KeyframeCurve)) }),
  Threshold: obj({
    op: lit('Threshold'), cutoff: unit, softness: opt(num({ min: 0 })), inkHex: opt(filmColor), paperHex: opt(filmColor),
  }),
  FindEdges: obj({ op: lit('FindEdges'), strength: num({ min: 0 }), inkHex: opt(filmColor), invert: opt(bool()) }),
  GradientMap: obj({ op: lit('GradientMap'), stops: GradientStops }),
  LuminanceDisplace: obj({
    op: lit('LuminanceDisplace'), sourceLayerId: opt(filmId), maxOffsetPx: num(), axis: opt(lit('xy', 'x', 'y')),
  }),
  SelectiveBloom: obj({
    op: lit('SelectiveBloom'), threshold: unit, radiusPx: num({ min: 0 }), intensity: num({ min: 0 }), sourceLayerId: opt(filmId),
  }),
  VerticalCRTColumns: obj({ op: lit('VerticalCRTColumns'), pitchPx: lit(1, 2), strength: unit, phosphorTint: opt(filmColor) }),
  AnamorphicFlare: obj({
    op: lit('AnamorphicFlare'), threshold: unit, streakLengthPx: num({ min: 0 }), intensity: num({ min: 0 }),
    tintHex: opt(filmColor), trackLayerId: opt(filmId),
  }),
  HalftoneDotGrid: obj({
    op: lit('HalftoneDotGrid'), cellPx: num({ gt: 0 }), angleDeg: num(), inkHex: opt(filmColor), paperHex: opt(filmColor),
  }),
};
export const ATOMIC_OPERATORS = Object.keys(OPERATOR_VARIANTS) as (keyof typeof OPERATOR_VARIANTS)[];
/** Discriminated on `op`. */
export const AtomicOperatorSpec = taggedUnion('op', OPERATOR_VARIANTS);
export type AtomicOperatorSpec = Infer<typeof AtomicOperatorSpec>;

/** Layer ids an operator reads from, for reference validation. */
export function operatorLayerRefs(operator: AtomicOperatorSpec): string[] {
  const refs: (string | undefined)[] = [];
  if (operator.op === 'LuminanceDisplace' || operator.op === 'SelectiveBloom') refs.push(operator.sourceLayerId);
  if (operator.op === 'AnamorphicFlare') refs.push(operator.trackLayerId);
  return refs.filter((ref): ref is string => ref !== undefined);
}

export const SIGNAL_CHANNELS = ['alpha', 'luma', 'depth', 'audio_rms', 'audio_transient'] as const;
/** Audio channels read a sound source, so their `sourceLayerId` is not checked against stage layers. */
export const SignalDriverSpec = obj({
  id: filmId,
  sourceLayerId: filmRef,
  channel: lit(...SIGNAL_CHANNELS),
  targetLayerId: filmId,
  targetParam: str({ min: 1 }),
  gain: num(),
  bias: opt(num()),
  threshold: opt(num()),
  invert: opt(bool()),
});
export type SignalDriverSpec = Infer<typeof SignalDriverSpec>;

const EDIT_EVENT_VARIANTS = {
  blackout_vacuum: obj({ kind: lit('blackout_vacuum'), fromFrame: filmFrame, toFrame: filmFrame, colorHex: opt(filmColor) }),
  blackout_punch: obj({
    kind: lit('blackout_punch'), fromFrame: filmFrame, durationFrames: filmPositiveFrames, colorHex: opt(filmColor),
    /** Sample the named audio transient envelope at the first frame and hold the result. */
    trigger: opt(obj({ audioSourceId: filmRef, minTransient: unit })),
  }),
  polarity_flip: obj({
    kind: lit('polarity_flip'), frame: filmFrame, mode: lit('paper_white', 'void_black', 'solid_ink'), inkHex: opt(filmColor),
  }),
  ab_contrast_hold: obj({
    kind: lit('ab_contrast_hold'), fromFrame: filmFrame, splitFrame: filmFrame, toFrame: filmFrame,
    rawLayerId: filmId, styledLayerId: filmId,
  }),
};
export const EDIT_EVENT_KINDS = Object.keys(EDIT_EVENT_VARIANTS) as (keyof typeof EDIT_EVENT_VARIANTS)[];
/** Discriminated on `kind`. Frames are inclusive. */
export const EditEventSpec = taggedUnion('kind', EDIT_EVENT_VARIANTS);
export type EditEventSpec = Infer<typeof EditEventSpec>;

/** Inclusive [fromFrame, toFrame] span covered by an edit event. */
export function editEventSpan(event: EditEventSpec): [number, number] {
  switch (event.kind) {
    case 'blackout_vacuum': return [event.fromFrame, event.toFrame];
    case 'blackout_punch': return [event.fromFrame, event.fromFrame + event.durationFrames - 1];
    case 'polarity_flip': return [event.frame, event.frame];
    case 'ab_contrast_hold': return [event.fromFrame, event.toFrame];
  }
}

export const PEEL_STAGES = ['cartridge', 'cloth_keypose', 'normals_shadow', 'base_tone', 'bare_rig'] as const;
export const ShotPeelSpec = obj({
  fromFrame: filmFrame,
  toFrame: filmFrame,
  direction: lit('styled_to_rig', 'rig_to_styled'),
  stages: opt(arr(lit(...PEEL_STAGES), { min: 1 })),
  wipeAxis: opt(lit('x', 'y', 'radial')),
});
export type ShotPeelSpec = Infer<typeof ShotPeelSpec>;

export const ReceiptCardSpec = obj({
  fromFrame: filmFrame,
  toFrame: filmFrame,
  title: opt(str({ min: 1 })),
  showHash: opt(bool()),
  showZeroAiBadge: opt(bool()),
  scope: opt(lit('shot', 'film')),
});
export type ReceiptCardSpec = Infer<typeof ReceiptCardSpec>;

export const EDITORIAL_PRIMITIVE_KINDS = [
  'swiss_grid', 'serial_header', 'barcode', 'crosshair_reticle', 'stretched_masthead', 'vertical_stack',
] as const;
export const EditorialPrimitiveSpec = obj({
  kind: lit(...EDITORIAL_PRIMITIVE_KINDS),
  text: opt(str({ min: 1 })),
  serialNo: opt(str({ min: 1 })),
  columns: opt(int({ min: 1 })),
  rows: opt(int({ min: 1 })),
  colorHex: opt(filmColor),
});
export type EditorialPrimitiveSpec = Infer<typeof EditorialPrimitiveSpec>;

export const CaptionCueSpec = obj({
  id: filmId,
  fromFrame: filmFrame,
  toFrame: filmFrame,
  text: str({ min: 1 }),
  position: opt(lit('bottom', 'center', 'top')),
  style: opt(lit('clean', 'editorial', 'terminal')),
  colorHex: opt(filmColor),
  bgHex: opt(filmColor),
});
export type CaptionCueSpec = Infer<typeof CaptionCueSpec>;

export const DiegeticHudSpec = obj({
  showTimeline: opt(bool()),
  showWaveform: opt(bool()),
  showCartridgeCode: opt(bool()),
  showFrameCounter: opt(bool()),
  accentHex: opt(filmColor),
  glowIntensity: opt(num({ min: 0 })),
});
export type DiegeticHudSpec = Infer<typeof DiegeticHudSpec>;

export const AUDIO_HIT_MARKER_KINDS = [
  'style_swap_kick', 'print_thunk', 'riser', 'silence_vacuum', 'drop', 'rig_peel_low', 'custom',
] as const;
export const AudioHitMarkerSpec = refine(obj({
  id: filmId,
  frame: filmFrame,
  kind: lit(...AUDIO_HIT_MARKER_KINDS),
  durationFrames: opt(filmPositiveFrames),
  gainDb: opt(num()),
  pitchCents: opt(num()),
  cueRef: opt(filmRef),
  /** Sample-accurate lead-in for a silence marker placed on its drop frame. */
  vacuumSamples: opt(int({ min: SAMPLE_RATE * 0.06, max: SAMPLE_RATE * 0.2 })),
}), (marker) => marker.vacuumSamples !== undefined
  && (marker.kind !== 'silence_vacuum' || marker.durationFrames !== undefined)
  ? 'vacuumSamples requires a silence_vacuum marker without durationFrames' : null);
export type AudioHitMarkerSpec = Infer<typeof AudioHitMarkerSpec>;

export const FilmEditLane = obj({
  events: opt(arr(EditEventSpec)),
  captions: opt(arr(CaptionCueSpec)),
  editorial: opt(arr(EditorialPrimitiveSpec)),
  receiptCard: opt(ReceiptCardSpec),
});
export type FilmEditLane = Infer<typeof FilmEditLane>;

/** First duplicate id, if any. */
export function firstDuplicateId(items: readonly { id: string }[]): string | undefined {
  const seen = new Set<string>();
  for (const { id } of items) {
    if (seen.has(id)) return id;
    seen.add(id);
  }
  return undefined;
}

/** Null when [from, to] is ordered and inside the film. */
export function spanError(label: string, from: number, to: number, durationFrames: number): string | null {
  if (to < from) return `${label} ends before it starts`;
  return to >= durationFrames ? `${label} ends outside durationFrames` : null;
}

/** Cross-field checks for the edit lane. `layerIds` are the stage lane's layer ids. */
export function editLaneError(edit: FilmEditLane, durationFrames: number, layerIds: ReadonlySet<string>): string | null {
  for (const [index, event] of (edit.events ?? []).entries()) {
    const [from, to] = editEventSpan(event);
    const error = spanError(`edit event ${index} (${event.kind})`, from, to, durationFrames);
    if (error) return error;
    if (event.kind === 'ab_contrast_hold') {
      if (event.splitFrame < event.fromFrame || event.splitFrame > event.toFrame) {
        return `edit event ${index} splitFrame must lie within fromFrame..toFrame`;
      }
      for (const layerId of [event.rawLayerId, event.styledLayerId]) {
        if (!layerIds.has(layerId)) return `edit event ${index} references unknown layer ${layerId}`;
      }
    }
  }
  const captions = edit.captions ?? [];
  const duplicate = firstDuplicateId(captions);
  if (duplicate) return `duplicate caption id ${duplicate}`;
  for (const caption of captions) {
    const error = spanError(`caption ${caption.id}`, caption.fromFrame, caption.toFrame, durationFrames);
    if (error) return error;
  }
  return edit.receiptCard
    ? spanError('edit receiptCard', edit.receiptCard.fromFrame, edit.receiptCard.toFrame, durationFrames)
    : null;
}

export function hitMarkersError(
  markers: readonly AudioHitMarkerSpec[], durationFrames: number, impactHitPoints: readonly number[] = [],
): string | null {
  const duplicate = firstDuplicateId(markers);
  if (duplicate) return `duplicate hit marker id ${duplicate}`;
  const drops = new Set([...impactHitPoints, ...markers.filter(({ kind }) => kind === 'drop').map(({ frame }) => frame)]);
  for (const marker of markers) {
    const error = spanError(`hit marker ${marker.id}`, marker.frame, marker.frame + (marker.durationFrames ?? 1) - 1, durationFrames);
    if (error) return error;
    if (marker.vacuumSamples !== undefined
        && (!drops.has(marker.frame) || marker.frame * SAMPLES_PER_FRAME < marker.vacuumSamples)) {
      return `hit marker ${marker.id} requires a drop with room for its sample-accurate lead-in`;
    }
  }
  return null;
}

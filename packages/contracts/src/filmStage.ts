/**
 * Unified 2.5D/3D perspective stage for `sakugra.film/1`: keyframe tracks, perspective camera,
 * null rigs, layer transforms, photo/video plates, cel overlays, subjects and stage layers.
 * `evalKeyframeTrack` is the single deterministic curve evaluator shared by every renderer.
 */
import { cos, exp, sin } from './detMath.ts';
import {
  BlendMode, DiegeticHudSpec, EditorialPrimitiveSpec, LayerMaskSpec, ShotPeelSpec, SignalDriverSpec, AtomicOperatorSpec,
  filmColor, filmFrame, filmId, filmRef, filmVec3, firstDuplicateId, operatorLayerRefs, spanError, taggedUnion,
} from './filmAlchemy.ts';
import { VIDEO_FPS } from './music/time.ts';
import { arr, bool, int, lit, num, obj, opt, rec, refine, str, tup, type Infer } from './schema.ts';
import { resolveStyleCartridge } from './styleCartridges.ts';

export const KEYFRAME_INTERPS = ['linear', 'step', 'bezier', 'spring'] as const;
/** Default spring constants (unit mass, time in seconds on the 60 fps film clock). */
export const SPRING_DEFAULT_STIFFNESS = 170;
export const SPRING_DEFAULT_DAMPING = 26;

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

export const KeyframeTrack = refine(
  arr(KeyframeCurve, { min: 1 }),
  (keys) => keys.every((key, i) => i === 0 || key.frame > keys[i - 1].frame) ? null : 'keyframe frames must strictly increase',
);
export type KeyframeTrack = Infer<typeof KeyframeTrack>;

const axes = (name: string) => [`${name}.x`, `${name}.y`, `${name}.z`];
export const CAMERA_TRACK_PARAMS = [
  'fovDeg', 'near', 'far', ...axes('position'), ...axes('target'), ...axes('up'), 'rollDeg', 'motionBlurShutter',
] as const;
export const NULL_RIG_TRACK_PARAMS = [...axes('position'), ...axes('rotationDeg'), ...axes('scale'), 'orbitSpeedDegPerSec'] as const;
export const TRANSFORM_TRACK_PARAMS = [
  ...axes('position'), ...axes('rotationDeg'), ...axes('scale'), ...axes('anchor'), 'opacity',
] as const;

/** Animated parameters keyed by param path (e.g. `position.x`); keys outside `params` are rejected. */
function tracks(params: readonly string[]) {
  return opt(refine(rec(KeyframeTrack), (value) => {
    const bad = Object.keys(value).find((key) => !params.includes(key));
    return bad === undefined ? null : `unknown track param ${bad}`;
  }));
}

function bezierProgress(t: number, out: readonly [number, number], into: readonly [number, number]): number {
  const [x1, y1] = out;
  const [x2, y2] = into;
  const curve = (s: number, p1: number, p2: number) => {
    const u = 1 - s;
    return 3 * u * u * s * p1 + 3 * u * s * s * p2 + s * s * s;
  };
  // Fixed-count bisection: x(s) is monotonic for x1, x2 in [0, 1], and the result is bit-stable.
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 52; i++) {
    const mid = (lo + hi) / 2;
    if (curve(mid, x1, x2) < t) lo = mid;
    else hi = mid;
  }
  return curve((lo + hi) / 2, y1, y2);
}

/** Damped spring released from `from` at rest toward `to`, `seconds` after release. */
function springValue(from: number, to: number, seconds: number, stiffness: number, damping: number): number {
  const x0 = from - to;
  const w0 = Math.sqrt(stiffness);
  const zeta = damping / (2 * w0);
  let x: number;
  if (zeta < 1) {
    const wd = w0 * Math.sqrt(1 - zeta * zeta);
    x = exp(-zeta * w0 * seconds) * (x0 * cos(wd * seconds) + ((zeta * w0 * x0) / wd) * sin(wd * seconds));
  } else if (zeta === 1) {
    x = exp(-w0 * seconds) * x0 * (1 + w0 * seconds);
  } else {
    const root = w0 * Math.sqrt(zeta * zeta - 1);
    const r1 = -zeta * w0 + root;
    const r2 = -zeta * w0 - root;
    x = (x0 * r2 * exp(r1 * seconds) - x0 * r1 * exp(r2 * seconds)) / (r2 - r1);
  }
  return to + x;
}

/**
 * Evaluate a keyframe track at a (possibly fractional) film frame. Holds the first value before
 * the first key and the last value from the last key on. Springs run on film seconds and land
 * exactly on the next key's value at that key. detMath only, so every backend gets the same bits.
 */
export function evalKeyframeTrack(track: readonly KeyframeCurve[], frame: number): number {
  if (track.length === 0) throw new Error('evalKeyframeTrack: empty track');
  if (frame <= track[0].frame) return track[0].value;
  const last = track[track.length - 1];
  if (frame >= last.frame) return last.value;
  let i = 0;
  while (track[i + 1].frame <= frame) i++;
  const a = track[i];
  const b = track[i + 1];
  const t = (frame - a.frame) / (b.frame - a.frame);
  switch (a.interp ?? 'linear') {
    case 'step': return a.value;
    case 'bezier': {
      const progress = bezierProgress(t, a.outTangent ?? [1 / 3, 1 / 3], b.inTangent ?? [2 / 3, 2 / 3]);
      return a.value + (b.value - a.value) * progress;
    }
    case 'spring': {
      const seconds = (frame - a.frame) / VIDEO_FPS;
      return springValue(a.value, b.value, seconds, a.stiffness ?? SPRING_DEFAULT_STIFFNESS, a.damping ?? SPRING_DEFAULT_DAMPING);
    }
    default: return a.value + (b.value - a.value) * t;
  }
}

/** `motionBlurShutter` is the open fraction of a frame (0.5 = 180 degrees). */
export const PerspectiveCameraSpec = refine(
  obj({
    fovDeg: num({ gt: 0, max: 179 }),
    near: num({ gt: 0 }),
    far: num({ gt: 0 }),
    position: filmVec3,
    target: filmVec3,
    up: opt(filmVec3),
    rollDeg: opt(num()),
    motionBlurShutter: opt(num({ min: 0, max: 1 })),
    tracks: tracks(CAMERA_TRACK_PARAMS),
  }),
  (camera) => camera.far > camera.near ? null : 'camera far must be > near',
);
export type PerspectiveCameraSpec = Infer<typeof PerspectiveCameraSpec>;

/** 3D null parent for carousels and orbits. `orbitSpeedDegPerSec` spins about the null's local Y. */
export const NullRigSpec = obj({
  id: filmId,
  parentNullId: opt(filmId),
  position: filmVec3,
  rotationDeg: filmVec3,
  scale: opt(filmVec3),
  orbitSpeedDegPerSec: opt(num()),
  tracks: tracks(NULL_RIG_TRACK_PARAMS),
});
export type NullRigSpec = Infer<typeof NullRigSpec>;

export const Transform3DSpec = obj({
  position: filmVec3,
  rotationDeg: opt(filmVec3),
  scale: opt(filmVec3),
  anchor: opt(filmVec3),
  parentNullId: opt(filmId),
  autoOrient: opt(lit('none', 'camera', 'y_axis')),
  opacity: opt(num({ min: 0, max: 1 })),
  visible: opt(bool()),
  tracks: tracks(TRANSFORM_TRACK_PARAMS),
});
export type Transform3DSpec = Infer<typeof Transform3DSpec>;

const sha256 = str({ pattern: /^[0-9a-f]{64}$/ });
const plateKey = {
  keyMode: opt(lit('none', 'luma', 'chroma', 'silhouette')),
  keyThreshold: opt(num({ min: 0, max: 1 })),
  invertKey: opt(bool()),
};
/** Real-photo plate. `ai_generated_pixels` must be the literal 0 (Zero-AI Raster Asset Law). */
export const PhotoPlateSpec = obj({
  path: filmRef,
  inputSha256: sha256,
  ai_generated_pixels: lit(0),
  width: opt(int({ min: 1 })),
  height: opt(int({ min: 1 })),
  ...plateKey,
});
export type PhotoPlateSpec = Infer<typeof PhotoPlateSpec>;

/** Real-footage plate. `startFrame` is the first source frame played. */
export const VideoPlateSpec = obj({
  path: filmRef,
  inputSha256: sha256,
  ai_generated_pixels: lit(0),
  width: opt(int({ min: 1 })),
  height: opt(int({ min: 1 })),
  fps: opt(num({ gt: 0 })),
  startFrame: opt(filmFrame),
  ...plateKey,
});
export type VideoPlateSpec = Infer<typeof VideoPlateSpec>;

const CelStroke = obj({
  fromFrame: filmFrame,
  toFrame: filmFrame,
  colorHex: filmColor,
  widthPx: num({ gt: 0 }),
  points: arr(tup(num(), num()), { min: 1 }),
});

/** Hand-drawn cel layer held on 8s to 12s. */
export const CelOverlaySpec = refine(
  obj({
    fps: int({ min: 8, max: 12 }),
    mode: lit('sequence', 'strokes'),
    framePaths: opt(arr(filmRef)),
    strokes: opt(arr(CelStroke)),
  }),
  (cel) => cel.mode === 'sequence'
    ? (cel.framePaths?.length ? null : 'sequence cel requires framePaths')
    : (cel.strokes?.length ? null : 'strokes cel requires strokes'),
);
export type CelOverlaySpec = Infer<typeof CelOverlaySpec>;

export const SUBJECT_KINDS = ['caped_figure', 'parametric_rig', 'vault_cast', 'mesh_import', 'sketch_lift'] as const;
export const SUBJECT_ACTIONS = ['idle', 'leap', 'run', 'slash', 'turn', 'custom'] as const;
export const SubjectBriefSpec = refine(
  obj({
    kind: lit(...SUBJECT_KINDS),
    prompt: opt(str({ min: 1 })),
    castRef: opt(filmRef),
    meshPath: opt(filmRef),
    capeCloth: opt(bool()),
    action: opt(lit(...SUBJECT_ACTIONS)),
    poseClipRef: opt(filmRef),
  }),
  (subject) => {
    if (subject.kind === 'vault_cast' && subject.castRef === undefined) return 'vault_cast subject requires castRef';
    if (subject.kind === 'mesh_import' && subject.meshPath === undefined) return 'mesh_import subject requires meshPath';
    if (subject.action === 'custom' && subject.poseClipRef === undefined) return 'custom action requires poseClipRef';
    return null;
  },
);
export type SubjectBriefSpec = Infer<typeof SubjectBriefSpec>;

/** Fields shared by every stage layer. `fromFrame`/`toFrame` are inclusive and default to the whole film. */
const layerBase = {
  id: filmId,
  zIndex: int(),
  transform: Transform3DSpec,
  blendMode: opt(BlendMode),
  mask: opt(LayerMaskSpec),
  operators: opt(arr(AtomicOperatorSpec)),
  fromFrame: opt(filmFrame),
  toFrame: opt(filmFrame),
  cartridgeId: opt(filmId),
  peel: opt(ShotPeelSpec),
};
const PartOverrides = refine(
  rec(obj({ materialRef: opt(filmRef), tintHex: opt(filmColor) })),
  (overrides) => Object.keys(overrides).every((partId) => /^(0|[1-9][0-9]*)$/.test(partId))
    ? null : 'part override keys must be non-negative integer partIds',
);

const STAGE_LAYER_VARIANTS = {
  mesh_cartridge: obj({ ...layerBase, kind: lit('mesh_cartridge'), subject: SubjectBriefSpec, partOverrides: opt(PartOverrides) }),
  photo_plate: obj({ ...layerBase, kind: lit('photo_plate'), plate: PhotoPlateSpec }),
  video_plate: obj({ ...layerBase, kind: lit('video_plate'), plate: VideoPlateSpec }),
  sprite_voxel: obj({ ...layerBase, kind: lit('sprite_voxel'), spriteRef: filmRef, pixelScale: opt(int({ min: 1 })) }),
  kinetic_text: obj({
    ...layerBase,
    kind: lit('kinetic_text'),
    text: str({ min: 1 }),
    fontRef: opt(filmRef),
    behavior: lit('static', 'char_stagger', 'cursor_block', 'object_sub', 'scatter_3d'),
    editorial: opt(EditorialPrimitiveSpec),
    colorHex: filmColor,
    sizePx: num({ gt: 0 }),
  }),
  cel_overlay: obj({ ...layerBase, kind: lit('cel_overlay'), cel: CelOverlaySpec }),
  hud_overlay: obj({ ...layerBase, kind: lit('hud_overlay'), hud: DiegeticHudSpec }),
  solid_slab: obj({ ...layerBase, kind: lit('solid_slab'), colorHex: filmColor, width: num({ gt: 0 }), height: num({ gt: 0 }) }),
};
export const STAGE_LAYER_KINDS = Object.keys(STAGE_LAYER_VARIANTS) as (keyof typeof STAGE_LAYER_VARIANTS)[];
/** Discriminated on `kind`. */
export const StageLayerSpec = taggedUnion('kind', STAGE_LAYER_VARIANTS);
export type StageLayerSpec = Infer<typeof StageLayerSpec>;

export const FilmStageLane = obj({
  nullRigs: opt(arr(NullRigSpec)),
  layers: arr(StageLayerSpec),
  signalDrivers: opt(arr(SignalDriverSpec)),
  processProof4Panel: opt(bool()),
});
export type FilmStageLane = Infer<typeof FilmStageLane>;

export function stageLayerIds(stage: FilmStageLane | undefined): Set<string> {
  return new Set(stage?.layers.map(({ id }) => id));
}

/** Cross-field checks: unique ids, resolvable references, acyclic nulls, frame bounds and cartridges. */
export function stageLaneError(stage: FilmStageLane, durationFrames: number): string | null {
  const nulls = stage.nullRigs ?? [];
  const drivers = stage.signalDrivers ?? [];
  const duplicateNull = firstDuplicateId(nulls);
  if (duplicateNull) return `duplicate null rig id ${duplicateNull}`;
  const duplicateLayer = firstDuplicateId(stage.layers);
  if (duplicateLayer) return `duplicate layer id ${duplicateLayer}`;
  const duplicateDriver = firstDuplicateId(drivers);
  if (duplicateDriver) return `duplicate signal driver id ${duplicateDriver}`;

  const parents = new Map(nulls.map((rig) => [rig.id, rig.parentNullId]));
  for (const rig of nulls) {
    const seen = new Set([rig.id]);
    for (let parent = rig.parentNullId; parent !== undefined; parent = parents.get(parent)) {
      if (!parents.has(parent)) return `null rig ${rig.id} references unknown parent null ${parent}`;
      if (seen.has(parent)) return `null rig ${rig.id} has a parent cycle`;
      seen.add(parent);
    }
  }

  const layerIds = stageLayerIds(stage);
  for (const layer of stage.layers) {
    const label = `layer ${layer.id}`;
    const error = spanError(label, layer.fromFrame ?? 0, layer.toFrame ?? durationFrames - 1, durationFrames)
      ?? (layer.peel && spanError(`${label} peel`, layer.peel.fromFrame, layer.peel.toFrame, durationFrames));
    if (error) return error;
    const nullId = layer.transform.parentNullId;
    if (nullId !== undefined && !parents.has(nullId)) return `${label} references unknown null ${nullId}`;
    if (layer.cartridgeId !== undefined && !resolveStyleCartridge(layer.cartridgeId)) {
      return `${label} references unknown cartridge ${layer.cartridgeId}`;
    }
    const refs = [layer.mask?.sourceLayerId, ...(layer.operators ?? []).flatMap(operatorLayerRefs)];
    for (const ref of refs) {
      if (ref === undefined) continue;
      if (ref === layer.id) return `${label} cannot reference itself`;
      if (!layerIds.has(ref)) return `${label} references unknown layer ${ref}`;
    }
    if (layer.kind === 'cel_overlay') {
      for (const [index, stroke] of (layer.cel.strokes ?? []).entries()) {
        const strokeError = spanError(`${label} stroke ${index}`, stroke.fromFrame, stroke.toFrame, durationFrames);
        if (strokeError) return strokeError;
      }
    }
  }

  for (const driver of drivers) {
    if (!layerIds.has(driver.targetLayerId)) return `signal driver ${driver.id} targets unknown layer ${driver.targetLayerId}`;
    if (!driver.channel.startsWith('audio_') && !layerIds.has(driver.sourceLayerId)) {
      return `signal driver ${driver.id} reads unknown layer ${driver.sourceLayerId}`;
    }
  }
  return null;
}

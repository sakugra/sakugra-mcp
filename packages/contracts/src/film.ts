import { roundHalfUp } from './detMath.ts';
import { AudioHitMarkerSpec, FilmEditLane, ReceiptCardSpec, ShotPeelSpec, editLaneError, hitMarkersError } from './filmAlchemy.ts';
import { FilmStageLane, PerspectiveCameraSpec, SubjectBriefSpec, stageLaneError, stageLayerIds } from './filmStage.ts';
import { canonicalJson } from './music/receipt.ts';
import { SAMPLE_RATE, SAMPLES_PER_FRAME, VIDEO_FPS, frameToSample, sampleToFrame } from './music/time.ts';
import { arr, assertValid, bool, int, lit, num, obj, opt, rec, refine, str, tup, union, type Infer, type Schema } from './schema.ts';
import {
  ACOUSTIC_SPACES, CinemaCameraRigSpec, CinemaPostFxSpec, StageCameraSpec, StageFxRackSpec,
  type CinemaCameraCut, type CinemaSceneDoc, type MemoryStageSpec, type StageCameraCut, type StageSceneDoc,
} from './schemas.ts';
import { sha256Hex, utf8 } from './sha256.ts';
import { resolveStyleCartridge } from './styleCartridges.ts';

export const FILM_SCHEMA_VERSION = 'sakugra.film/1';
/** Timeline traversal order, independent of JSON object key order. */
export const FILM_LANES = ['model', 'surface', 'light', 'motion', 'shots', 'comp', 'sound'] as const;

type LegacyTransition =
  | StageCameraCut['transition']
  | MemoryStageSpec['cuts'][number]['transition']
  | CinemaCameraCut['transition'];

export const FILM_TRANSITIONS = [
  'HARD_CUT', 'NEGATIVE_FLASH', 'DATAMOSH_BLEED', 'WHIP_BLUR', 'FLASH_CUT', 'ASCII_LOCK',
] as const satisfies readonly LegacyTransition[];

export type FilmTransition = (typeof FILM_TRANSITIONS)[number];

// Fail typechecking if any legacy contract gains a transition missing from the film vocabulary.
const FilmTransitionSpec: Exclude<LegacyTransition, FilmTransition> extends never ? Schema<FilmTransition> : never =
  lit(...FILM_TRANSITIONS);

const id = str({ pattern: /^[a-z0-9][a-z0-9_-]*$/ });
const ref = str({ min: 1 });
const frame = int({ min: 0, max: Math.floor(Number.MAX_SAFE_INTEGER / SAMPLES_PER_FRAME) });
const positiveFrames = refine(frame, (value) => value === 0 ? 'expected at least one frame' : null);
const color = str({ pattern: /^[0-9a-fA-F]{6}$/ });
const vec3 = tup(num(), num(), num());

const LightKeyframe = obj({
  frame,
  position: vec3,
  target: opt(vec3),
  colorHex: color,
  intensity: num({ min: 0 }),
});

const FilmShot = obj({
  id,
  fromFrame: frame,
  /** Inclusive. The next shot starts at toFrame + 1. */
  toFrame: frame,
  camera: union(StageCameraSpec, CinemaCameraRigSpec),
  cartridgeId: id,
  transition: FilmTransitionSpec,
  label: opt(str({ min: 1 })),
  beatSyncMode: opt(lit('transient', 'narrative_hold')),
  /** Optional 2.5D/3D stage camera. Renderers that predate the stage keep using `camera`. */
  perspectiveCamera: opt(PerspectiveCameraSpec),
  /** Inclusive spans that must lie within the shot. */
  peel: opt(ShotPeelSpec),
  receiptCard: opt(ReceiptCardSpec),
  subject: opt(SubjectBriefSpec),
});
export type FilmShot = Infer<typeof FilmShot>;

const FilmFoleyCue = obj({
  id,
  frame,
  cueRef: ref,
  durationFrames: opt(positiveFrames),
  gainDb: opt(num()),
  pan: opt(num({ min: -1, max: 1 })),
  pitchCents: opt(num()),
  space: opt(lit(...ACOUSTIC_SPACES)),
  followTimeWarp: opt(bool()),
});

function nearestBarFrame(fromFrame: number, bpm: number): number {
  const samplesPerBar = (4 * 60 * SAMPLE_RATE) / bpm;
  const bar = Math.floor(frameToSample(fromFrame) / samplesPerBar);
  // Match the music timeline's containing-frame rule for a 4/4 downbeat.
  const before = sampleToFrame(Math.floor(bar * samplesPerBar));
  const after = sampleToFrame(Math.floor((bar + 1) * samplesPerBar));
  return fromFrame - before < after - fromFrame ? before : after;
}

export const FilmDoc = refine(
  obj({
    schema_version: lit(FILM_SCHEMA_VERSION),
    header: obj({
      slug: id,
      title: str({ min: 1 }),
      fps: lit(VIDEO_FPS),
      aspect: lit('16:9', '9:16', '1:1'),
      durationFrames: positiveFrames,
      bpm: opt(num({ gt: 20, max: 400 })),
      scoreRef: opt(ref),
    }),
    clock: obj({
      sampleRate: lit(SAMPLE_RATE),
      samplesPerFrame: lit(SAMPLES_PER_FRAME),
      snapCutsToBars: opt(bool()),
    }),
    /** Optional raster delivery profile. The editing and audio clock stays at 60 fps. */
    output: opt(obj({
      width: int({ min: 1 }),
      height: int({ min: 1 }),
      fps: int({ min: 1, max: VIDEO_FPS }),
    })),
    lanes: obj({
      model: obj({ castRefs: arr(ref), propRefs: arr(ref) }),
      surface: refine(
        rec(obj({ materialRef: opt(ref), tintHex: opt(color) })),
        (overrides) => Object.keys(overrides).every((partId) => /^(0|[1-9][0-9]*)$/.test(partId))
          ? null : 'surface override keys must be non-negative integer partIds',
      ),
      /** Omit the light lane to use the selected cartridge's lighting. */
      light: opt(obj({ key: opt(arr(LightKeyframe)), fill: opt(arr(LightKeyframe)), rim: opt(arr(LightKeyframe)) })),
      motion: obj({ poseClipRefs: arr(ref), clothClipRefs: arr(ref), mocapClipRefs: arr(ref) }),
      shots: arr(FilmShot, { min: 1 }),
      comp: obj({
        postFx: arr(union(
          obj({ kind: lit('stage'), spec: StageFxRackSpec }),
          obj({ kind: lit('cinema'), spec: CinemaPostFxSpec }),
          obj({ kind: lit('ref'), effectRef: ref }),
        )),
        grade: opt(ref),
      }),
      sound: obj({
        foleyCues: arr(FilmFoleyCue),
        duckHitPoints: arr(frame),
        impactHitPoints: arr(frame),
        mixPlanRef: opt(ref),
        hitMarkers: opt(arr(AudioHitMarkerSpec)),
      }),
      /** Optional additive lanes. Omitted lanes serialize to the same bytes as before. */
      stage: opt(FilmStageLane),
      edit: opt(FilmEditLane),
    }),
  }),
  ({ header, clock, lanes }) => {
    const snapBpm = clock.snapCutsToBars ? header.bpm : undefined;
    if (clock.snapCutsToBars && snapBpm === undefined) return 'bar snapping requires bpm';
    let nextFrame = 0;
    for (const shot of lanes.shots) {
      if (shot.fromFrame < nextFrame) return `shot ${shot.id} overlaps or is out of order at frame ${shot.fromFrame}`;
      if (shot.fromFrame > nextFrame) return `gap before shot ${shot.id} at frame ${nextFrame}`;
      if (shot.toFrame < shot.fromFrame) return `shot ${shot.id} ends before it starts`;
      if (shot.toFrame >= header.durationFrames) return `shot ${shot.id} ends outside durationFrames`;
      if (!resolveStyleCartridge(shot.cartridgeId)) return `shot ${shot.id} references unknown cartridge ${shot.cartridgeId}`;
      if (snapBpm !== undefined && shot.fromFrame !== nearestBarFrame(shot.fromFrame, snapBpm)) {
        return `shot ${shot.id} must start on a bar boundary`;
      }
      for (const [name, span] of [['peel', shot.peel], ['receiptCard', shot.receiptCard]] as const) {
        if (span && span.toFrame < span.fromFrame) return `shot ${shot.id} ${name} ends before it starts`;
        if (span && (span.fromFrame < shot.fromFrame || span.toFrame > shot.toFrame)) {
          return `shot ${shot.id} ${name} must lie within the shot`;
        }
      }
      nextFrame = shot.toFrame + 1;
    }
    if (nextFrame !== header.durationFrames) return `gap after the final shot at frame ${nextFrame}`;
    return (lanes.stage && stageLaneError(lanes.stage, header.durationFrames))
      || (lanes.edit && editLaneError(lanes.edit, header.durationFrames, stageLayerIds(lanes.stage)))
      || (lanes.sound.hitMarkers && hitMarkersError(lanes.sound.hitMarkers, header.durationFrames, lanes.sound.impactHitPoints))
      || null;
  },
);
export type FilmDoc = Infer<typeof FilmDoc>;

/** Snap interior cuts to the nearest 4/4 bar on the music clock. Throws if snapping collapses a shot. */
export function snapFilmCutsToBars(film: FilmDoc): FilmDoc {
  assertValid(FilmDoc, { ...film, clock: { ...film.clock, snapCutsToBars: false } });
  const { bpm } = film.header;
  if (bpm === undefined) throw new Error('bar snapping requires bpm');
  const starts = film.lanes.shots.map((shot) => nearestBarFrame(shot.fromFrame, bpm));
  const shots = film.lanes.shots.map((shot, index) => ({
    ...shot,
    fromFrame: starts[index],
    toFrame: (starts[index + 1] ?? film.header.durationFrames) - 1,
  }));
  const snapped = { ...film, clock: { ...film.clock, snapCutsToBars: true }, lanes: { ...film.lanes, shots } };
  assertValid(FilmDoc, snapped);
  return snapped;
}

/** Legacy cuts are half-open in seconds. Take the first film frame whose time reaches the cut. */
function firstFrameAt(seconds: number): number {
  const nearest = roundHalfUp(seconds * VIDEO_FPS);
  return nearest / VIDEO_FPS < seconds ? nearest + 1 : nearest;
}

type LegacyScene = StageSceneDoc | CinemaSceneDoc;
const LEGACY_FILM_CARTRIDGE = 'dore_engraving';

function filmFromScene(
  scene: LegacyScene,
  cameraForCut: (index: number) => FilmShot['camera'] | undefined,
  lanes: Omit<FilmDoc['lanes'], 'shots' | 'surface' | 'light'>,
): FilmDoc {
  const { slug, title, bpm, aspect } = scene;
  // Both legacy exports round their duration to a frame count. Pin their terminal cut to that count.
  const durationFrames = Math.max(1, roundHalfUp(scene.duration * VIDEO_FPS));
  const shots = scene.cameraCuts.map(({ id, start, end, transition, label, beatSyncMode }, index) => {
    const camera = cameraForCut(index);
    if (!camera) throw new Error(`cut ${id} references an unknown camera`);
    return {
      id, camera, transition, label, beatSyncMode,
      fromFrame: firstFrameAt(start),
      toFrame: (end === scene.duration ? durationFrames : firstFrameAt(end)) - 1,
      cartridgeId: LEGACY_FILM_CARTRIDGE,
    };
  });
  const film: FilmDoc = {
    schema_version: FILM_SCHEMA_VERSION,
    header: { slug, title, fps: VIDEO_FPS, aspect, durationFrames, bpm },
    clock: { sampleRate: SAMPLE_RATE, samplesPerFrame: SAMPLES_PER_FRAME },
    lanes: {
      model: lanes.model, surface: {}, motion: lanes.motion, shots, comp: lanes.comp, sound: lanes.sound,
    },
  };
  assertValid(FilmDoc, film);
  return film;
}

/** Project stage cuts onto the film clock. Legacy scenes carry no cartridge id. */
export function filmFromStageScene(scene: StageSceneDoc): FilmDoc {
  const cameras = new Map(scene.cameras.map((camera) => [camera.id, camera]));
  return filmFromScene(scene, (index) => cameras.get(scene.cameraCuts[index].cameraId), {
    model: { castRefs: scene.actors.map(({ id }) => id), propRefs: scene.props.map(({ id }) => id) },
    motion: {
      poseClipRefs: scene.actors.flatMap(({ clips }) => clips.map(({ stateOrClip }) => stateOrClip)),
      clothClipRefs: [],
      mocapClipRefs: [],
    },
    comp: { postFx: [{ kind: 'stage', spec: scene.fxRack }] },
    sound: { foleyCues: [], duckHitPoints: [], impactHitPoints: [] },
  });
}

/** Project cinema cuts and foley onto the film clock. */
export function filmFromCinemaScene(scene: CinemaSceneDoc): FilmDoc {
  const cameras = new Map(scene.cameraRigs.map((rig) => [rig.id, rig]));
  const cast = scene.nodes.filter(({ kind }) => kind === 'SAKUGRA_CAST_GLB');
  return filmFromScene(scene, (index) => cameras.get(scene.cameraCuts[index].rigId), {
    model: {
      castRefs: cast.map(({ id }) => id),
      propRefs: scene.nodes.filter(({ kind }) => kind !== 'SAKUGRA_CAST_GLB').map(({ id }) => id),
    },
    motion: { poseClipRefs: [], clothClipRefs: [], mocapClipRefs: [] },
    comp: { postFx: [{ kind: 'cinema', spec: scene.postFx }] },
    sound: {
      foleyCues: scene.foleyCues.map(({ kind, startSec, durationSec, ...cue }) => ({
        ...cue,
        cueRef: kind,
        frame: firstFrameAt(startSec),
        durationFrames: durationSec === undefined ? undefined : Math.max(1, roundHalfUp(durationSec * VIDEO_FPS)),
      })),
      duckHitPoints: [],
      impactHitPoints: [],
    },
  });
}

export function serializeFilm(film: FilmDoc): Uint8Array {
  assertValid(FilmDoc, film);
  return utf8(canonicalJson(film));
}

export function deserializeFilm(bytes: Uint8Array): FilmDoc {
  const film: unknown = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
  assertValid(FilmDoc, film);
  return film;
}

export function hashFilm(film: FilmDoc): string {
  return sha256Hex(serializeFilm(film));
}

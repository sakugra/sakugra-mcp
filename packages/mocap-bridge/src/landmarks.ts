/**
 * Stage 1: the canonical `.landmarks.json` capture format.
 *
 * One file holds one capture: every video frame's MediaPipe-layout landmarks with the
 * frame's own timestamp. Parsers for other tools (Sports2D, myogait, FreeMoCap) write the
 * same structure, so the rest of the pipeline has exactly one input type.
 *
 * Conventions (the reader never guesses, the writer always states them):
 *  - `pose`: 33 landmarks * [x, y, z, visibility, presence]. x and y are image-normalised
 *    (0..1, x right, y down). z follows MediaPipe: unit = image width, origin = hip
 *    midpoint, smaller = nearer the camera.
 *  - `pose_world`: 33 * [x, y, z] metres, MediaPipe axes (x right, y down, z away from the
 *    camera), origin at the hip midpoint.
 *  - `hand_l` / `hand_r`: 21 * [x, y, z] image-normalised, the subject's own left and right.
 *  - `face`: 478 * [x, y, z] image-normalised; `blendshapes`: 52 scores in `ARKIT_52` order.
 *  - `t_us`: integer microseconds of the video frame, strictly increasing.
 *  - `camera.view_yaw_deg`: the contracts `cameraBasis` yaw the camera sees the subject from
 *    when the subject faces its own +Z (0 = camera in front of the subject, row 's';
 *    90 = row 'e', camera at the subject's right, the subject faces image right).
 *
 * The writer is deterministic: fixed key order, one frame per line, coordinates rounded to
 * 6 decimals and scores to 4, `-0` never written. write(read(text)) === text for any file
 * the writer produced.
 */
import { arr, assertValid, bool, int, lit, nullable, num, obj, opt, refine, str, validate, type Infer } from '@sakugra/contracts';

export const LANDMARKS_FORMAT = 'sakugra.landmarks';
export const LANDMARKS_VERSION = 1;

/** MediaPipe Pose landmark names, index = landmark id. */
export const POSE_33 = [
  'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 'right_eye', 'right_eye_outer',
  'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
  'left_pinky', 'right_pinky', 'left_index', 'right_index', 'left_thumb', 'right_thumb',
  'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
  'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index',
] as const;
export type PoseLandmarkName = (typeof POSE_33)[number];
export const LM: Record<PoseLandmarkName, number> = Object.fromEntries(POSE_33.map((n, i) => [n, i])) as Record<PoseLandmarkName, number>;

/** Left/right landmark pairs (used by mirroring and by the limb-swap repair). */
export const LR_PAIRS: [number, number][] = POSE_33.map((n, i) => (n.startsWith('left_') ? ([i, POSE_33.indexOf(('right_' + n.slice(5)) as PoseLandmarkName)] as [number, number]) : null)).filter((p): p is [number, number] => p !== null);

/** MediaPipe FaceLandmarker blendshape names in output order (index 0 is `_neutral`). */
export const ARKIT_52 = [
  '_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
  'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
  'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
  'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft',
  'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower',
  'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight',
  'noseSneerLeft', 'noseSneerRight',
] as const;

export const POSE_STRIDE = 5;
export const N_POSE = 33;
export const N_HAND = 21;
export const N_FACE = 478;
export const N_BLEND = 52;

const flat = (len: number) => nullable(arr(num(), { len }));

export const LandmarkFrame = obj({
  t_us: int({ min: 0 }),
  pose: flat(N_POSE * POSE_STRIDE),
  pose_world: flat(N_POSE * 3),
  hand_l: flat(N_HAND * 3),
  hand_r: flat(N_HAND * 3),
  face: flat(N_FACE * 3),
  blendshapes: flat(N_BLEND),
  /** MediaPipe hand world landmarks, 21 * [x, y, z] metres about the wrist; absent unless the capture carried them. */
  hand_world_l: opt(flat(N_HAND * 3)),
  hand_world_r: opt(flat(N_HAND * 3)),
});
export type LandmarkFrame = Infer<typeof LandmarkFrame>;

export const LandmarkTrack = refine(
  obj({
    format: lit(LANDMARKS_FORMAT),
    version: lit(LANDMARKS_VERSION),
    source: obj({ kind: str({ pattern: /^[a-z0-9_]+$/ }), detail: str() }),
    image: obj({ width: int({ min: 1 }), height: int({ min: 1 }) }),
    camera: obj({ view_yaw_deg: num({ min: -360, max: 360 }), mirrored: bool() }),
    pose_layout: lit('mediapipe_pose_33'),
    frames: arr(LandmarkFrame, { min: 1 }),
  }),
  (t) => {
    let prev = -1;
    for (let i = 0; i < t.frames.length; i++) {
      if (t.frames[i].t_us <= prev) return `frames[${i}].t_us must be strictly increasing`;
      prev = t.frames[i].t_us;
    }
    return null;
  },
);
export type LandmarkTrack = Infer<typeof LandmarkTrack>;

export function emptyFrame(t_us: number): LandmarkFrame {
  return { t_us, pose: null, pose_world: null, hand_l: null, hand_r: null, face: null, blendshapes: null };
}

const P6 = 1000000;
const P4 = 10000;
function q(x: number, p: number): string {
  const r = Math.round(x * p) / p;
  return r === 0 ? '0' : String(r);
}

function list(v: number[] | null, stride: number, scoreFrom: number): string {
  if (v === null) return 'null';
  const out: string[] = new Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = q(v[i], i % stride >= scoreFrom ? P4 : P6);
  return '[' + out.join(',') + ']';
}

/** Round a track to the writer's precision in memory (so a freshly built track equals its own reload). */
export function quantizeLandmarkTrack(track: LandmarkTrack): LandmarkTrack {
  return readLandmarks(writeLandmarks(track));
}

/** Deterministic canonical text of a landmark track (validates first). */
export function writeLandmarks(track: LandmarkTrack): string {
  assertValid(LandmarkTrack, track, 'landmarks');
  const head =
    `{"format":${JSON.stringify(track.format)},"version":${track.version},` +
    `"source":{"kind":${JSON.stringify(track.source.kind)},"detail":${JSON.stringify(track.source.detail)}},` +
    `"image":{"width":${track.image.width},"height":${track.image.height}},` +
    `"camera":{"view_yaw_deg":${q(track.camera.view_yaw_deg, P6)},"mirrored":${track.camera.mirrored}},` +
    `"pose_layout":"mediapipe_pose_33",\n"frames":[\n`;
  const lines = track.frames.map(
    (f) =>
      `{"t_us":${f.t_us},"pose":${list(f.pose, POSE_STRIDE, 3)},"pose_world":${list(f.pose_world, 3, 3)},` +
      `"hand_l":${list(f.hand_l, 3, 3)},"hand_r":${list(f.hand_r, 3, 3)},"face":${list(f.face, 3, 3)},"blendshapes":${list(f.blendshapes, 1, 0)}` +
      // written only when present, so captures without hand world landmarks keep their exact bytes
      `${f.hand_world_l !== undefined ? `,"hand_world_l":${list(f.hand_world_l, 3, 3)}` : ''}${f.hand_world_r !== undefined ? `,"hand_world_r":${list(f.hand_world_r, 3, 3)}` : ''}}`,
  );
  return head + lines.join(',\n') + '\n]}\n';
}

/** Parse and validate canonical landmark text. Throws with every problem listed. */
export function readLandmarks(text: string): LandmarkTrack {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch (e) {
    throw new Error(`landmarks: not JSON (${String(e)})`);
  }
  assertValid(LandmarkTrack, v, 'landmarks');
  return v;
}

/** All problems with a would-be landmark track (empty = valid). */
export function validateLandmarks(v: unknown): string[] {
  return validate(LandmarkTrack, v, 'landmarks');
}

/**
 * Undo a selfie-mirrored capture: flips x and exchanges left and right landmarks, so the
 * track describes the subject as a non-mirrored camera would have seen it.
 */
export function unmirrorLandmarks(track: LandmarkTrack): LandmarkTrack {
  if (!track.camera.mirrored) return track;
  const swapPose = (v: number[] | null, stride: number, flip: (x: number) => number): number[] | null => {
    if (!v) return null;
    const o = v.slice();
    for (let i = 0; i < N_POSE; i++) o[i * stride] = flip(v[i * stride]);
    for (const [l, r] of LR_PAIRS) {
      for (let c = 0; c < stride; c++) {
        const t = o[l * stride + c];
        o[l * stride + c] = o[r * stride + c];
        o[r * stride + c] = t;
      }
    }
    return o;
  };
  const flipFlat = (v: number[] | null): number[] | null => (v ? v.map((x, i) => (i % 3 === 0 ? 1 - x : x)) : null);
  const flipWorld = (v: number[] | null | undefined): number[] | null => (v ? v.map((x, i) => (i % 3 === 0 ? -x : x)) : null);
  return {
    ...track,
    camera: { ...track.camera, mirrored: false },
    frames: track.frames.map((f) => {
      const out: LandmarkFrame = {
        t_us: f.t_us,
        pose: swapPose(f.pose, POSE_STRIDE, (x) => 1 - x),
        pose_world: swapPose(f.pose_world, 3, (x) => -x),
        hand_l: flipFlat(f.hand_r),
        hand_r: flipFlat(f.hand_l),
        face: flipFlat(f.face),
        blendshapes: f.blendshapes ? f.blendshapes.slice() : null,
      };
      if (f.hand_world_r !== undefined) out.hand_world_l = flipWorld(f.hand_world_r);
      if (f.hand_world_l !== undefined) out.hand_world_r = flipWorld(f.hand_world_l);
      return out;
    }),
  };
}

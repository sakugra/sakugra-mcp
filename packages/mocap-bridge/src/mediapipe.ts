/**
 * MediaPipe Tasks results to `.landmarks.json` frames.
 *
 * Pure functions over plain result objects (the shapes `PoseLandmarker.detectForVideo`,
 * `HandLandmarker.detectForVideo` and `FaceLandmarker.detectForVideo` return), so they run
 * and are tested in Node with no model loaded. The Web Worker that owns the three tasks and
 * the capture UI belong to the studio; they call `mediapipeResultToFrame` once per video
 * frame and `mediapipeTrack` at the end.
 *
 * Left and right. A frame keeps the labels the POSE task gave on the image as it was fed
 * in; `camera.mirrored` on the track says whether that image was a selfie mirror, and
 * `unmirrorLandmarks` undoes it once for everything. Hands are attached to the pose wrist
 * they sit on. Only without a pose is the hand task's own label used, and exchanged: that
 * task names hands as if the image were mirrored, the pose task as if it were not.
 */
import { ARKIT_52, LANDMARKS_FORMAT, LANDMARKS_VERSION, LM, N_BLEND, N_FACE, N_HAND, N_POSE, POSE_STRIDE, validateLandmarks, type LandmarkFrame, type LandmarkTrack } from './landmarks.ts';

/**
 * The vendored MediaPipe bundle is not silent: it carries a usage logger. The address it posts
 * to, and what was measured about it, are in `mediapipeTelemetry.ts`. That constant is kept out
 * of this module and out of the package index on purpose, so no app bundle that imports
 * mocap-bridge names an outside host.
 */

/**
 * The Content-Security-Policy to send with the page that hosts the tasks. `connect-src
 * 'self'` is the part that keeps the logger's requests inside the browser;
 * `'wasm-unsafe-eval'` is what the WebAssembly build needs. Measured by
 * `scripts/offline-proof.ts --csp --strict` with the tasks on the page's main thread: the
 * three landmarkers load and run under it and no request reaches the network layer.
 * NOT measured: the tasks inside a Web Worker. A worker takes its policy from the response
 * that delivered its own script, so the studio must send this header with the worker script
 * too and re-run the proof there.
 */
export const MEDIAPIPE_CSP = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; img-src 'self' blob: data:; worker-src 'self' blob:; base-uri 'none'; form-action 'none'";

export interface MediapipeLandmark {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
  presence?: number;
}

export interface MediapipeCategory {
  categoryName?: string;
  displayName?: string;
  score: number;
  index?: number;
}

export interface MediapipePoseResult {
  landmarks: MediapipeLandmark[][];
  worldLandmarks?: MediapipeLandmark[][];
}

export interface MediapipeHandResult {
  landmarks: MediapipeLandmark[][];
  worldLandmarks?: MediapipeLandmark[][];
  /** One list of categories per hand (newer builds); `handednesses` is the older name. */
  handedness?: MediapipeCategory[][];
  handednesses?: MediapipeCategory[][];
}

export interface MediapipeFaceResult {
  faceLandmarks: MediapipeLandmark[][];
  faceBlendshapes?: { categories: MediapipeCategory[] }[];
}

export interface MediapipeResults {
  pose?: MediapipePoseResult | null;
  hands?: MediapipeHandResult | null;
  face?: MediapipeFaceResult | null;
}

export interface MediapipeFrameOptions {
  /** Which detected person and face to keep when the tasks return several. */
  person: number;
  /** A hand further than this from both pose wrists (image-normalised) is somebody else's. */
  max_wrist_distance: number;
  /** Receives one line for everything that was dropped (wrong counts, stray hands, unknown blendshapes). */
  notes?: string[];
}

const DEFAULTS: MediapipeFrameOptions = { person: 0, max_wrist_distance: 0.15 };

const fin = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function flat3(points: MediapipeLandmark[]): number[] | null {
  const out: number[] = new Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (!p || !fin(p.x) || !fin(p.y)) return null;
    out[i * 3] = p.x;
    out[i * 3 + 1] = p.y;
    out[i * 3 + 2] = fin(p.z) ? p.z : 0;
  }
  return out;
}

/**
 * One video frame of MediaPipe results as one `.landmarks.json` frame.
 * `timestamp_ms` is the video frame's own time (the value given to `detectForVideo`).
 * A task that found nothing, or was not run, leaves its part of the frame null.
 */
export function mediapipeResultToFrame(results: MediapipeResults, timestamp_ms: number, o: Partial<MediapipeFrameOptions> = {}): LandmarkFrame {
  const opt = { ...DEFAULTS, ...o };
  const note = (s: string): void => void opt.notes?.push(s);
  if (!fin(timestamp_ms) || timestamp_ms < 0) throw new Error(`mediapipe: the frame timestamp must be a non-negative number of milliseconds, got ${String(timestamp_ms)}`);
  const frame: LandmarkFrame = { t_us: Math.round(timestamp_ms * 1000), pose: null, pose_world: null, hand_l: null, hand_r: null, face: null, blendshapes: null };

  // ---- pose
  const pose = results.pose?.landmarks?.[opt.person];
  if (pose) {
    if (pose.length !== N_POSE) note(`pose: ${pose.length} landmarks, expected ${N_POSE}; dropped`);
    else {
      const out: number[] = new Array(N_POSE * POSE_STRIDE);
      let ok = true;
      for (let i = 0; i < N_POSE; i++) {
        const p = pose[i];
        if (!p || !fin(p.x) || !fin(p.y)) {
          ok = false;
          break;
        }
        // the web task reports visibility only; presence falls back to it (and both to 1)
        const vis = fin(p.visibility) ? p.visibility : fin(p.presence) ? p.presence : 1;
        out[i * POSE_STRIDE] = p.x;
        out[i * POSE_STRIDE + 1] = p.y;
        out[i * POSE_STRIDE + 2] = fin(p.z) ? p.z : 0;
        out[i * POSE_STRIDE + 3] = vis;
        out[i * POSE_STRIDE + 4] = fin(p.presence) ? p.presence : vis;
      }
      if (ok) frame.pose = out;
      else note('pose: a landmark has no finite x, y; dropped');
    }
    const world = results.pose?.worldLandmarks?.[opt.person];
    if (frame.pose && world) {
      if (world.length !== N_POSE) note(`pose world: ${world.length} landmarks, expected ${N_POSE}; dropped`);
      else {
        frame.pose_world = flat3(world);
        if (!frame.pose_world) note('pose world: a landmark has no finite x, y; dropped');
      }
    }
  }

  // ---- hands
  const hands = results.hands?.landmarks ?? [];
  const labels = results.hands?.handedness ?? results.hands?.handednesses ?? [];
  const usable: { pts: number[]; world: number[] | null; label: string }[] = [];
  hands.forEach((h, i) => {
    if (h.length !== N_HAND) return note(`hand ${i}: ${h.length} landmarks, expected ${N_HAND}; dropped`);
    const pts = flat3(h);
    if (!pts) return note(`hand ${i}: a landmark has no finite x, y; dropped`);
    // world landmarks (metres, wrist-relative) ride along with their hand; a bad set is dropped alone
    const w = results.hands?.worldLandmarks?.[i];
    let world: number[] | null = null;
    if (w) {
      world = w.length === N_HAND ? flat3(w) : null;
      if (!world) note(`hand ${i} world: not ${N_HAND} finite landmarks; dropped`);
    }
    usable.push({ pts, world, label: (labels[i]?.[0]?.categoryName ?? labels[i]?.[0]?.displayName ?? '').toLowerCase() });
  });
  const setHand = (side: 'l' | 'r', h: (typeof usable)[number]): void => {
    frame[`hand_${side}`] = h.pts;
    if (h.world) frame[`hand_world_${side}`] = h.world;
  };
  if (usable.length) {
    if (frame.pose) {
      // each hand goes to the pose wrist it sits on; the best pairing over both wrists wins
      const wrist = [LM.left_wrist, LM.right_wrist].map((lm) => [frame.pose![lm * POSE_STRIDE], frame.pose![lm * POSE_STRIDE + 1]]);
      const dist = (h: number, w: number): number => Math.sqrt((usable[h].pts[0] - wrist[w][0]) ** 2 + (usable[h].pts[1] - wrist[w][1]) ** 2);
      let best: [number, number] = [-1, -1];
      let bestCost = Infinity;
      for (let a = -1; a < usable.length; a++) {
        for (let b = -1; b < usable.length; b++) {
          if (a === b && a >= 0) continue;
          if ((a >= 0 && dist(a, 0) > opt.max_wrist_distance) || (b >= 0 && dist(b, 1) > opt.max_wrist_distance)) continue;
          // an unassigned wrist costs more than any accepted hand, so hands are used when they fit
          const cost = (a >= 0 ? dist(a, 0) : opt.max_wrist_distance * 2) + (b >= 0 ? dist(b, 1) : opt.max_wrist_distance * 2);
          if (cost < bestCost) {
            bestCost = cost;
            best = [a, b];
          }
        }
      }
      if (best[0] >= 0) setHand('l', usable[best[0]]);
      if (best[1] >= 0) setHand('r', usable[best[1]]);
      const strays = usable.length - (best[0] >= 0 ? 1 : 0) - (best[1] >= 0 ? 1 : 0);
      if (strays > 0) note(`hands: ${strays} not on a wrist of person ${opt.person}; dropped`);
    } else {
      // no pose to attach to: the hand task's label, exchanged (it assumes a mirrored image)
      for (const h of usable) {
        const side = h.label === 'left' ? 'r' : h.label === 'right' ? 'l' : null;
        if (!side) note('hands: a hand without a pose and without a Left/Right label; dropped');
        else if (frame[`hand_${side}`]) note(`hands: two hands labelled for hand_${side}; kept the first`);
        else setHand(side, h);
      }
    }
  }

  // ---- face
  const face = results.face?.faceLandmarks?.[opt.person];
  if (face) {
    if (face.length !== N_FACE) note(`face: ${face.length} landmarks, expected ${N_FACE} (the model with iris refinement); dropped`);
    else {
      frame.face = flat3(face);
      if (!frame.face) note('face: a landmark has no finite x, y; dropped');
    }
    const shapes = results.face?.faceBlendshapes?.[opt.person]?.categories;
    if (frame.face && shapes && shapes.length) {
      const out: number[] = new Array(N_BLEND).fill(0);
      const index: Record<string, number> = {};
      ARKIT_52.forEach((n, i) => (index[n] = i));
      let matched = 0;
      for (const c of shapes) {
        const i = index[c.categoryName ?? c.displayName ?? ''];
        if (i === undefined || !fin(c.score)) {
          note(`blendshapes: unknown or unscored category ${String(c.categoryName ?? c.displayName)}; ignored`);
          continue;
        }
        out[i] = c.score;
        matched++;
      }
      if (matched > 0) frame.blendshapes = out;
      else note('blendshapes: no known category; dropped');
    }
  }
  return frame;
}

export interface MediapipeTrackOptions {
  image: { width: number; height: number };
  /** Was the image given to the tasks a selfie mirror? */
  mirrored: boolean;
  /** Where the camera stood: contracts `cameraBasis` yaw (0 = in front of the subject). */
  view_yaw_deg: number;
  detail?: string;
}

/**
 * Frames in capture order as one `LandmarkTrack`. Frames whose timestamp does not advance
 * (a video element that delivered the same frame twice) are left out; frames with no pose
 * are kept, so later stages see the gap as a gap.
 */
export function mediapipeTrack(frames: LandmarkFrame[], o: MediapipeTrackOptions): { track: LandmarkTrack; dropped_frames: number } {
  const kept: LandmarkFrame[] = [];
  let prev = -1;
  for (const f of frames) {
    if (f.t_us <= prev) continue;
    kept.push(f);
    prev = f.t_us;
  }
  if (kept.length === 0) throw new Error('mediapipe: no frames');
  const track: LandmarkTrack = {
    format: LANDMARKS_FORMAT,
    version: LANDMARKS_VERSION,
    source: { kind: 'mediapipe_tasks', detail: o.detail ?? '' },
    image: { width: o.image.width, height: o.image.height },
    camera: { view_yaw_deg: o.view_yaw_deg, mirrored: o.mirrored },
    pose_layout: 'mediapipe_pose_33',
    frames: kept,
  };
  const problems = validateLandmarks(track);
  if (problems.length) throw new Error(`mediapipe: the track is not valid:\n  ${problems.slice(0, 6).join('\n  ')}`);
  return { track, dropped_frames: frames.length - kept.length };
}

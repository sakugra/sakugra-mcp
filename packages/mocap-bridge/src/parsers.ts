/**
 * Stage 1 parsers: files written by other motion tools, read into the one canonical
 * `LandmarkTrack`. No code from those tools is used; each parser reads the file format.
 *
 *   Sports2D   `.trc`  marker positions (2D, pixels or metres)      -> planar landmarks
 *   Sports2D   `.mot`  joint and segment angles (sagittal plane)    -> planar stick figure
 *   myogait    `.json` per-frame MediaPipe landmarks                -> landmarks as they are
 *   FreeMoCap  `.csv`  3D MediaPipe body points (millimetres)       -> landmarks + metric landmarks
 *   FreeMoCap  `.bvh`  joint hierarchy + rotations                  -> forward kinematics -> landmarks
 *
 * A landmark the source does not have is written with visibility 0, so every later stage
 * ignores it. STATE.md lists which format details are assumptions (the fixtures are
 * hand-written; no file from the real tools was available on the build machine).
 */
import { DEG2RAD, PI, cos, qFromAxisAngle, qMul, qRotate, sin, type Quat, type Vec3 } from '@sakugra/contracts';
import { LANDMARKS_FORMAT, LANDMARKS_VERSION, LM, N_POSE, POSE_33, POSE_STRIDE, validateLandmarks, type LandmarkFrame, type LandmarkTrack, type PoseLandmarkName } from './landmarks.ts';

const norm = (s: string): string => s.toLowerCase().replace(/[^a-z0-9]/g, '');

/** A point per landmark (null = the source does not have it). */
export type LandmarkPoints = (Vec3 | null)[];
type Pts = LandmarkPoints;
const emptyPts = (): Pts => new Array<Vec3 | null>(N_POSE).fill(null);

export interface ParsedMeta {
  /** Names in the file that were used, and names that were not understood. */
  used: string[];
  ignored: string[];
  frames: number;
  fps: number;
}

function finish(track: LandmarkTrack, what: string): LandmarkTrack {
  const problems = validateLandmarks(track);
  if (problems.length) throw new Error(`${what}: the parsed track is not valid:\n  ${problems.slice(0, 6).join('\n  ')}`);
  return track;
}

/** Strictly increasing integer microsecond stamps from seconds. */
function stamps(t_s: number[]): number[] {
  const out: number[] = [];
  let prev = -1;
  for (const t of t_s) {
    let us = Math.round((t - t_s[0]) * 1e6);
    if (us <= prev) us = prev + 1;
    out.push(us);
    prev = us;
  }
  return out;
}

/** Flat 2D points in pixels (x right, y DOWN) into a track with no depth. */
export function trackFrom2D(frames: Pts[], conf: (number[] | null)[], t_s: number[], image: { width: number; height: number }, view_yaw_deg: number, kind: string, detail: string): LandmarkTrack {
  const us = stamps(t_s);
  const out: LandmarkFrame[] = frames.map((pts, f) => {
    const pose = new Array<number>(N_POSE * POSE_STRIDE).fill(0);
    for (let lm = 0; lm < N_POSE; lm++) {
      const p = pts[lm];
      const c = p ? (conf[f]?.[lm] ?? 1) : 0;
      pose[lm * POSE_STRIDE] = p ? p[0] / image.width : 0;
      pose[lm * POSE_STRIDE + 1] = p ? p[1] / image.height : 0;
      pose[lm * POSE_STRIDE + 3] = c;
      pose[lm * POSE_STRIDE + 4] = c;
    }
    return { t_us: us[f], pose, pose_world: null, hand_l: null, hand_r: null, face: null, blendshapes: null };
  });
  return finish({ format: LANDMARKS_FORMAT, version: LANDMARKS_VERSION, source: { kind, detail }, image, camera: { view_yaw_deg, mirrored: false }, pose_layout: 'mediapipe_pose_33', frames: out }, kind);
}

/**
 * Metric 3D points in camera axes (x right, y up, z TOWARD the camera, metres) into a track
 * with image landmarks (orthographic, `px_per_metre`) and metric landmarks.
 */
export function trackFrom3D(frames: Pts[], t_s: number[], view_yaw_deg: number, kind: string, detail: string, px_per_metre = 300): LandmarkTrack {
  const image = { width: 1280, height: 720 };
  const k = px_per_metre;
  // centre the subject's mean hip position, put the lowest ankle on the ground row
  let mx = 0, cnt = 0, low = Infinity;
  for (const pts of frames) {
    const l = pts[LM.left_hip], r = pts[LM.right_hip];
    if (l && r) {
      mx += (l[0] + r[0]) / 2;
      cnt++;
    }
    for (const a of [pts[LM.left_ankle], pts[LM.right_ankle], pts[LM.left_heel], pts[LM.right_heel]]) if (a) low = Math.min(low, a[1]);
  }
  mx = cnt ? mx / cnt : 0;
  if (low === Infinity) low = 0;
  const us = stamps(t_s);
  const out: LandmarkFrame[] = frames.map((pts, f) => {
    const pose = new Array<number>(N_POSE * POSE_STRIDE).fill(0);
    const world = new Array<number>(N_POSE * 3).fill(0);
    const l = pts[LM.left_hip], r = pts[LM.right_hip];
    const hip: Vec3 = l && r ? [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2, (l[2] + r[2]) / 2] : [mx, low + 0.9, 0];
    for (let lm = 0; lm < N_POSE; lm++) {
      const p = pts[lm];
      if (!p) continue;
      pose[lm * POSE_STRIDE] = (image.width / 2 + k * (p[0] - mx)) / image.width;
      pose[lm * POSE_STRIDE + 1] = (image.height * 0.9 - k * (p[1] - low)) / image.height;
      pose[lm * POSE_STRIDE + 2] = (-k * (p[2] - hip[2])) / image.width;
      pose[lm * POSE_STRIDE + 3] = 1;
      pose[lm * POSE_STRIDE + 4] = 1;
      world[lm * 3] = p[0] - hip[0];
      world[lm * 3 + 1] = -(p[1] - hip[1]);
      world[lm * 3 + 2] = -(p[2] - hip[2]);
    }
    return { t_us: us[f], pose, pose_world: world, hand_l: null, hand_r: null, face: null, blendshapes: null };
  });
  return finish({ format: LANDMARKS_FORMAT, version: LANDMARKS_VERSION, source: { kind, detail }, image, camera: { view_yaw_deg, mirrored: false }, pose_layout: 'mediapipe_pose_33', frames: out }, kind);
}

// ------------------------------------------------------------------ marker names

const MARKER_ALIASES: Record<string, PoseLandmarkName> = (() => {
  const m: Record<string, PoseLandmarkName> = {};
  for (const n of POSE_33) m[norm(n)] = n;
  const pair = (alias: string, lm: string): void => {
    m[norm('l' + alias)] = ('left_' + lm) as PoseLandmarkName;
    m[norm('r' + alias)] = ('right_' + lm) as PoseLandmarkName;
    m[norm('left' + alias)] = ('left_' + lm) as PoseLandmarkName;
    m[norm('right' + alias)] = ('right_' + lm) as PoseLandmarkName;
  };
  pair('shoulder', 'shoulder');
  pair('elbow', 'elbow');
  pair('wrist', 'wrist');
  pair('hip', 'hip');
  pair('knee', 'knee');
  pair('ankle', 'ankle');
  pair('heel', 'heel');
  pair('bigtoe', 'foot_index');
  pair('toe', 'foot_index');
  pair('footindex', 'foot_index');
  pair('ear', 'ear');
  pair('eye', 'eye');
  pair('index', 'index');
  pair('pinky', 'pinky');
  pair('thumb', 'thumb');
  m.nose = 'nose';
  return m;
})();

/** MediaPipe landmark a marker name stands for, or null. */
export function markerLandmark(name: string): PoseLandmarkName | null {
  return MARKER_ALIASES[norm(name)] ?? null;
}

function facingYaw(frames: Pts[], yDown: boolean): number {
  // the toes are ahead of the heels: +x = the subject faces image right = view yaw 90
  let s = 0;
  for (const pts of frames) {
    for (const [toe, heel] of [[LM.left_foot_index, LM.left_heel], [LM.right_foot_index, LM.right_heel]]) {
      const a = pts[toe], b = pts[heel];
      if (a && b) s += a[0] - b[0];
    }
  }
  void yDown;
  return s < 0 ? 270 : 90;
}

// ---------------------------------------------------------------- Sports2D .trc

export interface TrcOptions {
  /** Camera yaw the markers were filmed from; 'auto' reads the walking side from toes against heels. */
  view_yaw_deg: number | 'auto';
  /** Image size for a pixel file whose header does not carry one. */
  image: { width: number; height: number } | null;
  /** Pixel files: is +y down (image rows)? Metre files are always +y up. */
  px_y_down: boolean;
  px_per_metre: number;
}

/**
 * OpenSim TRC as Sports2D writes it: tab separated, a 5-line header (file type, the data
 * rate block, marker names every third column, X/Y/Z labels), then `frame  time  x y z ...`.
 * Sports2D is a 2D tool, so Z is ignored and the result is planar.
 */
export function parseTrc(text: string, o: Partial<TrcOptions> = {}): { track: LandmarkTrack; meta: ParsedMeta & { units: string } } {
  const opt: TrcOptions = { view_yaw_deg: 'auto', image: null, px_y_down: true, px_per_metre: 300, ...o };
  const lines = text.split(/\r?\n/);
  if (!/^PathFileType/i.test(lines[0] ?? '')) throw new Error('trc: the first line must start with PathFileType');
  const keys = (lines[1] ?? '').split('\t').map((s) => s.trim());
  const vals = (lines[2] ?? '').split('\t').map((s) => s.trim());
  const head: Record<string, string> = {};
  keys.forEach((k, i) => (head[k] = vals[i] ?? ''));
  const rate = Number(head.DataRate);
  const nMarkers = Number(head.NumMarkers);
  if (!(rate > 0) || !(nMarkers > 0)) throw new Error('trc: DataRate and NumMarkers are needed in the header');
  const units = (head.Units || 'm').toLowerCase();
  const nameCols = (lines[3] ?? '').split('\t');
  if (!/^Frame#/i.test(nameCols[0] ?? '')) throw new Error('trc: line 4 must start with Frame#');
  const names: string[] = [];
  for (let m = 0; m < nMarkers; m++) names.push((nameCols[2 + m * 3] ?? '').trim());
  if (names.some((n) => n === '')) throw new Error(`trc: the header names ${names.filter((n) => n).length} markers, NumMarkers says ${nMarkers}`);
  const used: string[] = [], ignored: string[] = [];
  const target = names.map((n) => {
    const lm = markerLandmark(n);
    (lm ? used : ignored).push(n);
    return lm ? LM[lm] : -1;
  });
  const frames: Pts[] = [];
  const t_s: number[] = [];
  for (let r = 5; r < lines.length; r++) {
    if (lines[r].trim() === '') continue;
    const c = lines[r].split('\t');
    const t = Number(c[1]);
    if (!Number.isFinite(t)) throw new Error(`trc: line ${r + 1} has no time`);
    const pts = emptyPts();
    for (let m = 0; m < nMarkers; m++) {
      if (target[m] < 0) continue;
      const xs = c[2 + m * 3], ys = c[3 + m * 3];
      if (xs === undefined || ys === undefined || xs.trim() === '' || ys.trim() === '') continue;
      const x = Number(xs), y = Number(ys);
      if (Number.isFinite(x) && Number.isFinite(y)) pts[target[m]] = [x, y, 0];
    }
    frames.push(pts);
    t_s.push(t);
  }
  if (frames.length === 0) throw new Error('trc: no data rows');
  const yDown = units === 'px' ? opt.px_y_down : false;
  // into pixels, y down
  let image = opt.image;
  if (units !== 'px' || !yDown) {
    const k = units === 'px' ? 1 : opt.px_per_metre;
    let lo = Infinity, hi = -Infinity, xl = Infinity, xh = -Infinity;
    for (const pts of frames) for (const p of pts) if (p) {
      lo = Math.min(lo, p[1]);
      hi = Math.max(hi, p[1]);
      xl = Math.min(xl, p[0]);
      xh = Math.max(xh, p[0]);
    }
    const W = image?.width ?? 1280, H = image?.height ?? 720;
    for (const pts of frames) for (let i = 0; i < N_POSE; i++) {
      const p = pts[i];
      if (p) pts[i] = [W / 2 + k * (p[0] - (xl + xh) / 2), H * 0.9 - k * (p[1] - lo), 0];
    }
    image = { width: W, height: H };
  }
  if (!image) {
    let xh = 0, yh = 0;
    for (const pts of frames) for (const p of pts) if (p) {
      xh = Math.max(xh, p[0]);
      yh = Math.max(yh, p[1]);
    }
    image = { width: Math.max(16, Math.ceil(xh * 1.1)), height: Math.max(16, Math.ceil(yh * 1.1)) };
  }
  const yaw = opt.view_yaw_deg === 'auto' ? facingYaw(frames, true) : opt.view_yaw_deg;
  const track = trackFrom2D(frames, frames.map(() => null), t_s, image, yaw, 'sports2d_trc', `markers=${used.length}/${nMarkers} units=${units}`);
  return { track, meta: { used, ignored, frames: frames.length, fps: rate, units } };
}

// ---------------------------------------------------------------- Sports2D .mot

export interface MotOptions {
  /** 90 = the subject faces image right (the convention the angles are read in). */
  view_yaw_deg: number;
  px_per_metre: number;
  /**
   * Which way along a segment the angle is measured. 'up_body' takes the file at its word
   * (see parseMot). 'auto' turns a segment by half a turn when its angle points down the
   * body for most of the clip (a tool that measures hip to knee instead of knee to hip);
   * right for upright motion, wrong for a handstand.
   */
  segment_direction: 'auto' | 'up_body';
}

/** Nominal segment lengths of the stick figure, metres (only directions reach the solver). */
const STICK = { thigh: 0.42, shank: 0.42, foot: 0.22, trunk: 0.5, arm: 0.3, forearm: 0.27, head: 0.16 };

/**
 * OpenSim MOT / STO as Sports2D writes its angles: a header ending in `endheader`, one line
 * of column names, then rows starting with the time.
 *
 * Read convention (see STATE.md, unverified against a real file): SEGMENT angles in the
 * image plane, anticlockwise positive with +y up and the subject facing image right,
 * measured for the vector that points up the body when standing (knee to hip, ankle to
 * knee, hip to neck, neck to head, elbow to shoulder, wrist to elbow), so every one of
 * them is 90 degrees in an upright stance; the foot is heel to toe, 0 degrees when flat.
 * A segment the file does not carry stands at its upright value.
 */
export function parseMot(text: string, o: Partial<MotOptions> = {}): { track: LandmarkTrack; meta: ParsedMeta & { in_degrees: boolean; turned: string[] } } {
  const opt: MotOptions = { view_yaw_deg: 90, px_per_metre: 300, segment_direction: 'auto', ...o };
  const lines = text.split(/\r?\n/);
  let end = -1, inDegrees = true;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i].trim();
    const m = /^inDegrees\s*=\s*(\w+)/i.exec(l);
    if (m) inDegrees = /^y/i.test(m[1]);
    if (/^endheader/i.test(l)) {
      end = i;
      break;
    }
  }
  if (end < 0) throw new Error('mot: no endheader line');
  let h = end + 1;
  while (h < lines.length && lines[h].trim() === '') h++;
  const cols = (lines[h] ?? '').split('\t').map((s) => s.trim());
  if (norm(cols[0] ?? '') !== 'time') throw new Error('mot: the column line after endheader must start with time');
  const col: Record<string, number> = {};
  cols.forEach((c, i) => (col[norm(c)] = i));
  const SEGS = ['rightthigh', 'leftthigh', 'rightshank', 'leftshank', 'rightfoot', 'leftfoot', 'trunk', 'head', 'rightarm', 'leftarm', 'rightforearm', 'leftforearm'];
  const used = SEGS.filter((s) => col[s] !== undefined);
  const ignored = cols.slice(1).filter((c) => !SEGS.includes(norm(c)));
  if (used.length === 0) throw new Error(`mot: none of the segment angle columns were found (looked for ${SEGS.join(', ')})`);
  const frames: Pts[] = [];
  const t_s: number[] = [];
  const k = inDegrees ? DEG2RAD : 1;
  // which segments are measured down the body (auto mode): the sign of the clip's mean sine
  const turn: Record<string, number> = {};
  const turned: string[] = [];
  if (opt.segment_direction === 'auto') {
    const down = (name: string): boolean => {
      const i = col[name];
      if (i === undefined) return false;
      let s = 0;
      for (let r = h + 1; r < lines.length; r++) {
        const v = Number(lines[r].split('	')[i]);
        if (lines[r].trim() !== '' && Number.isFinite(v)) s += sin(v * k);
      }
      return s < 0;
    };
    for (const name of ['rightthigh', 'leftthigh', 'rightshank', 'leftshank', 'trunk', 'head']) if (down(name)) turn[name] = PI;
    // arms swing through every direction, so they follow the thigh on their side of the file
    for (const side of ['right', 'left']) if (turn[side + 'thigh']) {
      turn[side + 'arm'] = PI;
      turn[side + 'forearm'] = PI;
    }
    for (const name of Object.keys(turn)) if (col[name] !== undefined) turned.push(name);
  }
  for (let r = h + 1; r < lines.length; r++) {
    if (lines[r].trim() === '') continue;
    const c = lines[r].split('\t');
    const t = Number(c[0]);
    if (!Number.isFinite(t)) throw new Error(`mot: line ${r + 1} has no time`);
    const ang = (name: string, upright: number): number => {
      const i = col[name];
      const v = i === undefined ? NaN : Number(c[i]);
      return Number.isFinite(v) ? v * k + (turn[name] ?? 0) : upright;
    };
    const u = (a: number): [number, number] => [cos(a), sin(a)];
    const up = 90 * DEG2RAD;
    const pts = emptyPts();
    const hip: [number, number] = [0, 0];
    const leg = (side: 'left' | 'right'): void => {
      const th = u(ang(side + 'thigh', up)), sh = u(ang(side + 'shank', up)), ft = u(ang(side + 'foot', 0));
      const knee: [number, number] = [hip[0] - STICK.thigh * th[0], hip[1] - STICK.thigh * th[1]];
      const ankle: [number, number] = [knee[0] - STICK.shank * sh[0], knee[1] - STICK.shank * sh[1]];
      const nrm: [number, number] = [-ft[1], ft[0]];
      const heel: [number, number] = [ankle[0] - 0.05 * ft[0] - 0.07 * nrm[0], ankle[1] - 0.05 * ft[1] - 0.07 * nrm[1]];
      const toe: [number, number] = [heel[0] + STICK.foot * ft[0], heel[1] + STICK.foot * ft[1]];
      pts[LM[`${side}_hip`]] = [hip[0], hip[1], 0];
      pts[LM[`${side}_knee`]] = [knee[0], knee[1], 0];
      pts[LM[`${side}_ankle`]] = [ankle[0], ankle[1], 0];
      pts[LM[`${side}_heel`]] = [heel[0], heel[1], 0];
      pts[LM[`${side}_foot_index`]] = [toe[0], toe[1], 0];
    };
    leg('left');
    leg('right');
    const tr = u(ang('trunk', up));
    const neck: [number, number] = [hip[0] + STICK.trunk * tr[0], hip[1] + STICK.trunk * tr[1]];
    for (const side of ['left', 'right'] as const) {
      const a = u(ang(side + 'arm', up)), f = u(ang(side + 'forearm', up));
      const elbow: [number, number] = [neck[0] - STICK.arm * a[0], neck[1] - STICK.arm * a[1]];
      const wrist: [number, number] = [elbow[0] - STICK.forearm * f[0], elbow[1] - STICK.forearm * f[1]];
      pts[LM[`${side}_shoulder`]] = [neck[0], neck[1], 0];
      pts[LM[`${side}_elbow`]] = [elbow[0], elbow[1], 0];
      pts[LM[`${side}_wrist`]] = [wrist[0], wrist[1], 0];
    }
    const hd = u(ang('head', up));
    const ear: [number, number] = [neck[0] + STICK.head * hd[0], neck[1] + STICK.head * hd[1]];
    pts[LM.left_ear] = [ear[0], ear[1], 0];
    pts[LM.right_ear] = [ear[0], ear[1], 0];
    pts[LM.nose] = [ear[0] + 0.09 * hd[1], ear[1] - 0.09 * hd[0], 0]; // a quarter turn clockwise from "up the head": the face
    // the lowest foot point stands on the ground: that is where the vertical root motion comes from
    let low = Infinity;
    for (const i of [LM.left_heel, LM.right_heel, LM.left_foot_index, LM.right_foot_index]) low = Math.min(low, pts[i]![1]);
    for (let i = 0; i < N_POSE; i++) if (pts[i]) pts[i] = [pts[i]![0], pts[i]![1] - low, 0];
    frames.push(pts);
    t_s.push(t);
  }
  if (frames.length === 0) throw new Error('mot: no data rows');
  const image = { width: 1280, height: 720 };
  // metres (y up) to pixels (y down); yaw 270 is the same figure seen from the other side
  const flip = opt.view_yaw_deg > 180 ? -1 : 1;
  for (const pts of frames) for (let i = 0; i < N_POSE; i++) if (pts[i]) pts[i] = [image.width / 2 + flip * opt.px_per_metre * pts[i]![0], image.height * 0.9 - opt.px_per_metre * pts[i]![1], 0];
  const fps = t_s.length > 1 ? (t_s.length - 1) / (t_s[t_s.length - 1] - t_s[0]) : 30;
  const track = trackFrom2D(frames, frames.map(() => null), t_s, image, opt.view_yaw_deg, 'sports2d_mot', `segments=${used.length}`);
  return { track, meta: { used, ignored, frames: frames.length, fps, in_degrees: inDegrees, turned } };
}

// ----------------------------------------------------------------- myogait .json

export interface MyogaitOptions {
  view_yaw_deg: number | 'auto';
  /** Used when the file states no frame rate and no per-frame time. */
  fps: number;
  image: { width: number; height: number } | null;
}

/**
 * myogait pose JSON, read as: `{ meta: { fps, width, height }, frames: [ { frame_idx,
 * time_s, landmarks: { NAME: { x, y, z?, visibility? } } } ] }` with MediaPipe landmark
 * names in any case and image-normalised x, y (y down). A `landmarks` array of 33 entries
 * (`[x, y, z?, visibility?]` or objects) is accepted too. See STATE.md: this layout is an
 * assumption, no real myogait file was available.
 */
export function parseMyogait(text: string, o: Partial<MyogaitOptions> = {}): { track: LandmarkTrack; meta: ParsedMeta } {
  const opt: MyogaitOptions = { view_yaw_deg: 'auto', fps: 30, image: null, ...o };
  let doc: unknown;
  try {
    doc = JSON.parse(text);
  } catch (e) {
    throw new Error(`myogait: not JSON (${String(e)})`);
  }
  const root = doc as { meta?: Record<string, unknown>; frames?: unknown };
  if (!root || typeof root !== 'object' || !Array.isArray(root.frames) || root.frames.length === 0) throw new Error('myogait: a non-empty "frames" array is needed');
  const meta = (root.meta ?? {}) as Record<string, unknown>;
  const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  const fps = num(meta.fps) ?? num(meta.frame_rate) ?? opt.fps;
  const W = num(meta.width) ?? num(meta.image_width) ?? opt.image?.width ?? 1280;
  const H = num(meta.height) ?? num(meta.image_height) ?? opt.image?.height ?? 720;
  const used = new Set<string>(), ignored = new Set<string>();
  const frames: Pts[] = [];
  const conf: number[][] = [];
  const t_s: number[] = [];
  let anyZ = false;
  const zs: (number | null)[][] = [];
  (root.frames as unknown[]).forEach((fr, f) => {
    const frame = fr as Record<string, unknown>;
    const lms = frame.landmarks ?? frame.pose_landmarks;
    const pts = emptyPts();
    const cf = new Array<number>(N_POSE).fill(0);
    const z = new Array<number | null>(N_POSE).fill(null);
    const put = (lm: number, v: unknown): void => {
      let x: number | null, y: number | null, zz: number | null, vis: number | null;
      if (Array.isArray(v)) [x, y, zz, vis] = [num(v[0]), num(v[1]), num(v[2]), num(v[3])];
      else {
        const p = (v ?? {}) as Record<string, unknown>;
        [x, y, zz, vis] = [num(p.x), num(p.y), num(p.z), num(p.visibility) ?? num(p.confidence) ?? num(p.score)];
      }
      if (x === null || y === null) return;
      pts[lm] = [x * W, y * H, 0];
      cf[lm] = vis ?? 1;
      if (zz !== null) {
        z[lm] = zz;
        if (zz !== 0) anyZ = true;
      }
    };
    if (Array.isArray(lms)) {
      if (lms.length !== N_POSE) throw new Error(`myogait: frame ${f} has ${lms.length} landmarks, a list needs ${N_POSE}`);
      lms.forEach((v, i) => put(i, v));
      used.add('list of 33');
    } else if (lms && typeof lms === 'object') {
      for (const name of Object.keys(lms as object)) {
        const lm = markerLandmark(name);
        if (!lm) {
          ignored.add(name);
          continue;
        }
        used.add(name);
        put(LM[lm], (lms as Record<string, unknown>)[name]);
      }
    } else throw new Error(`myogait: frame ${f} has no "landmarks"`);
    frames.push(pts);
    conf.push(cf);
    zs.push(z);
    t_s.push(num(frame.time_s) ?? num(frame.time) ?? (num(frame.frame_idx) ?? f) / fps);
  });
  const yaw = opt.view_yaw_deg === 'auto' ? facingYaw(frames, true) : opt.view_yaw_deg;
  const track = trackFrom2D(frames, conf, t_s, { width: W, height: H }, yaw, 'myogait_json', `fps=${fps}`);
  if (anyZ) track.frames.forEach((fr, f) => zs[f].forEach((z, lm) => void (z !== null && (fr.pose![lm * POSE_STRIDE + 2] = z))));
  return { track, meta: { used: Array.from(used), ignored: Array.from(ignored), frames: frames.length, fps } };
}

// ---------------------------------------------------------------- FreeMoCap .csv

export interface FreemocapCsvOptions {
  fps: number;
  /** Length of one file unit in metres (FreeMoCap writes millimetres). */
  unit_m: number;
  /** Which file axis points up (FreeMoCap's aligned output is z-up). */
  up_axis: 'y' | 'z';
}

/**
 * FreeMoCap `mediapipe_body_3d_xyz.csv`: a header of `<landmark>_x, <landmark>_y,
 * <landmark>_z` for the 33 MediaPipe body points (an optional `body_` prefix is accepted),
 * one row per frame, millimetres, no time column. The capture's yaw is arbitrary; the
 * solver's heading normalisation removes it.
 */
export function parseFreemocapCsv(text: string, o: Partial<FreemocapCsvOptions> = {}): { track: LandmarkTrack; meta: ParsedMeta } {
  const opt: FreemocapCsvOptions = { fps: 30, unit_m: 0.001, up_axis: 'z', ...o };
  if (!(opt.fps > 0)) throw new Error('freemocap csv: fps must be positive');
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== '');
  if (lines.length < 2) throw new Error('freemocap csv: a header and at least one row are needed');
  const head = lines[0].split(',').map((s) => s.trim());
  const colOf: number[][] = Array.from({ length: N_POSE }, () => [-1, -1, -1]);
  const used = new Set<string>(), ignored: string[] = [];
  head.forEach((h, i) => {
    const m = /^(?:body_)?(.+)_([xyz])$/i.exec(h);
    const lm = m ? markerLandmark(m[1]) : null;
    if (!m || !lm) {
      ignored.push(h);
      return;
    }
    colOf[LM[lm]]['xyz'.indexOf(m[2].toLowerCase())] = i;
    used.add(lm);
  });
  if (used.size === 0) throw new Error('freemocap csv: no <landmark>_x/_y/_z columns in the header');
  const frames: Pts[] = [];
  for (let r = 1; r < lines.length; r++) {
    const c = lines[r].split(',');
    const pts = emptyPts();
    for (let lm = 0; lm < N_POSE; lm++) {
      const [ix, iy, iz] = colOf[lm];
      if (ix < 0 || iy < 0 || iz < 0) continue;
      const x = Number(c[ix]), y = Number(c[iy]), z = Number(c[iz]);
      if (c[ix]?.trim() === '' || c[iy]?.trim() === '' || c[iz]?.trim() === '' || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      // file axes to camera axes (right, up, toward), right-handed both ways
      pts[lm] = opt.up_axis === 'z' ? [x * opt.unit_m, z * opt.unit_m, -y * opt.unit_m] : [x * opt.unit_m, y * opt.unit_m, z * opt.unit_m];
    }
    frames.push(pts);
  }
  const track = trackFrom3D(frames, frames.map((_, f) => f / opt.fps), 0, 'freemocap_csv', `points=${used.size} fps=${opt.fps}`);
  return { track, meta: { used: Array.from(used), ignored, frames: frames.length, fps: opt.fps } };
}

// ---------------------------------------------------------------- FreeMoCap .bvh

export interface BvhJoint {
  name: string;
  parent: number;
  offset: Vec3;
  channels: string[];
  end_site: boolean;
}

export interface BvhMotion {
  joints: BvhJoint[];
  frame_time_s: number;
  /** frames[f][channel index in file order] */
  frames: number[][];
}

/** Parse BVH text into its hierarchy and channel values. */
export function parseBvh(text: string): BvhMotion {
  const tok = text.split(/\s+/).filter((t) => t !== '');
  let i = 0;
  const next = (): string => {
    if (i >= tok.length) throw new Error('bvh: the file ends early');
    return tok[i++];
  };
  const expect = (w: string): void => {
    const t = next();
    if (t.toUpperCase() !== w.toUpperCase()) throw new Error(`bvh: expected ${w}, found ${t}`);
  };
  const number = (what: string): number => {
    const v = Number(next());
    if (!Number.isFinite(v)) throw new Error(`bvh: ${what} is not a number`);
    return v;
  };
  expect('HIERARCHY');
  const joints: BvhJoint[] = [];
  const read = (parent: number): void => {
    const kind = next().toUpperCase();
    let name: string, end = false;
    if (kind === 'END') {
      expect('Site');
      name = `${joints[parent].name}_end`;
      end = true;
    } else if (kind === 'ROOT' || kind === 'JOINT') name = next();
    else throw new Error(`bvh: expected ROOT, JOINT or End Site, found ${kind}`);
    expect('{');
    expect('OFFSET');
    const offset: Vec3 = [number('OFFSET'), number('OFFSET'), number('OFFSET')];
    const channels: string[] = [];
    const me = joints.length;
    joints.push({ name, parent, offset, channels, end_site: end });
    for (;;) {
      const t = tok[i];
      if (t === undefined) throw new Error('bvh: the file ends inside the hierarchy');
      if (t === '}') {
        i++;
        return;
      }
      if (t.toUpperCase() === 'CHANNELS') {
        i++;
        const n = number('CHANNELS');
        for (let k = 0; k < n; k++) channels.push(next());
      } else read(me);
    }
  };
  read(-1);
  expect('MOTION');
  expect('Frames:');
  const nFrames = number('Frames');
  expect('Frame');
  expect('Time:');
  const dt = number('Frame Time');
  const nCh = joints.reduce((s, j) => s + j.channels.length, 0);
  const frames: number[][] = [];
  for (let f = 0; f < nFrames; f++) {
    const row: number[] = [];
    for (let c = 0; c < nCh; c++) row.push(number(`frame ${f} value ${c}`));
    frames.push(row);
  }
  if (!(dt > 0) || nFrames < 1) throw new Error('bvh: Frames and Frame Time must be positive');
  return { joints, frame_time_s: dt, frames };
}

/**
 * World joint positions and rotations of one BVH frame (file units and axes). Rotation
 * channels apply in the order the file lists them. A position channel REPLACES that axis
 * of the joint's OFFSET, which is how Blender (FreeMoCap's exporter) reads and writes it;
 * files whose root OFFSET is zero read the same either way.
 */
export function bvhForwardKinematics(m: BvhMotion, f: number): { pos: Vec3[]; rot: Quat[] } {
  const pos: Vec3[] = [];
  const rot: Quat[] = [];
  let c = 0;
  const row = m.frames[f];
  const AX: Record<string, Vec3> = { X: [1, 0, 0], Y: [0, 1, 0], Z: [0, 0, 1] };
  m.joints.forEach((j, k) => {
    const t: Vec3 = [j.offset[0], j.offset[1], j.offset[2]];
    let q: Quat = [0, 0, 0, 1];
    for (const ch of j.channels) {
      const v = row[c++];
      const axis = ch[0].toUpperCase();
      if (/position$/i.test(ch)) t['XYZ'.indexOf(axis)] = v; // a position channel replaces the offset (Blender's reading)
      else if (/rotation$/i.test(ch)) q = qMul(q, qFromAxisAngle(AX[axis], v * DEG2RAD));
      else throw new Error(`bvh: unknown channel ${ch}`);
    }
    if (j.parent < 0) {
      pos[k] = t;
      rot[k] = q;
    } else {
      const r = qRotate(rot[j.parent], t);
      pos[k] = [pos[j.parent][0] + r[0], pos[j.parent][1] + r[1], pos[j.parent][2] + r[2]];
      rot[k] = qMul(rot[j.parent], q);
    }
  });
  return { pos, rot };
}

const BVH_ALIASES: Record<string, string[]> = {
  hip: ['upleg', 'upperleg', 'thigh', 'hip'],
  knee: ['leg', 'lowerleg', 'shin', 'calf', 'knee'],
  ankle: ['foot', 'ankle'],
  toe: ['toebase', 'toe', 'toes', 'footindex', 'ball'],
  shoulder: ['arm', 'upperarm', 'shldr'],
  elbow: ['forearm', 'lowerarm', 'elbow'],
  wrist: ['hand', 'wrist'],
};

/** Which body joint a BVH joint name stands for: `left_knee`, `head`, ... or null. */
export function bvhJointRole(name: string): string | null {
  const n = norm(name);
  if (n === 'head') return 'head';
  const tries: [string, string][] = [];
  for (const [pre, s] of [['left', 'left'], ['right', 'right'], ['l', 'left'], ['r', 'right']] as const) if (n.startsWith(pre) && n.length > pre.length) tries.push([s, n.slice(pre.length)]);
  // Blender style: thigh.L, shin_R
  const m = /^(.+)[._]([lr])$/i.exec(name.trim());
  if (m) tries.push([m[2].toLowerCase() === 'l' ? 'left' : 'right', norm(m[1])]);
  for (const [side, core] of tries) for (const role of Object.keys(BVH_ALIASES)) if (BVH_ALIASES[role].includes(core)) return `${side}_${role}`;
  return null;
}

export interface BvhOptions {
  /** Length of one file unit in metres (most BVH files are centimetres). */
  unit_m: number;
  /** Axis that points up in the file's rest pose; the character faces the remaining horizontal axis (+z for y-up, -y for z-up). */
  up_axis: 'y' | 'z';
}

/**
 * BVH (FreeMoCap's Blender export, or any other): the hierarchy is run through forward
 * kinematics and the joints that have a MediaPipe counterpart become landmarks. Nose and
 * ears are placed from the head joint's rotation; a heel is placed behind its ankle.
 */
export function parseBvhLandmarks(text: string, o: Partial<BvhOptions> = {}): { track: LandmarkTrack; meta: ParsedMeta } {
  const opt: BvhOptions = { unit_m: 0.01, up_axis: 'y', ...o };
  const m = parseBvh(text);
  const role: Record<string, number> = {};
  const used: string[] = [], ignored: string[] = [];
  m.joints.forEach((j, k) => {
    const r = j.end_site ? null : bvhJointRole(j.name);
    if (r && role[r] === undefined) {
      role[r] = k;
      used.push(j.name);
    } else if (!j.end_site) ignored.push(j.name);
  });
  for (const need of ['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']) if (role[need] === undefined) throw new Error(`bvh: no joint found for ${need} (joints: ${m.joints.map((j) => j.name).join(', ')})`);
  // file axes -> camera axes (right, up, toward); both right-handed
  const cam = (p: Vec3): Vec3 => (opt.up_axis === 'y' ? [p[0] * opt.unit_m, p[1] * opt.unit_m, p[2] * opt.unit_m] : [p[0] * opt.unit_m, p[2] * opt.unit_m, -p[1] * opt.unit_m]);
  const local = (v: Vec3): Vec3 => (opt.up_axis === 'y' ? v : [v[0], -v[2], v[1]]); // (left, up, forward) in file axes
  const frames: Pts[] = [];
  for (let f = 0; f < m.frames.length; f++) {
    const w = bvhForwardKinematics(m, f);
    const pts = emptyPts();
    const at = (r: string): Vec3 | null => (role[r] !== undefined ? cam(w.pos[role[r]]) : null);
    for (const side of ['left', 'right'] as const) {
      pts[LM[`${side}_hip`]] = at(`${side}_hip`);
      pts[LM[`${side}_knee`]] = at(`${side}_knee`);
      pts[LM[`${side}_ankle`]] = at(`${side}_ankle`);
      pts[LM[`${side}_shoulder`]] = at(`${side}_shoulder`);
      pts[LM[`${side}_elbow`]] = at(`${side}_elbow`);
      pts[LM[`${side}_wrist`]] = at(`${side}_wrist`);
      const toe = at(`${side}_toe`), ankle = pts[LM[`${side}_ankle`]];
      if (toe && ankle) {
        pts[LM[`${side}_foot_index`]] = toe;
        pts[LM[`${side}_heel`]] = [ankle[0] - 0.3 * (toe[0] - ankle[0]), toe[1], ankle[2] - 0.3 * (toe[2] - ankle[2])];
      }
    }
    if (role.head !== undefined) {
      const hp = w.pos[role.head], hr = w.rot[role.head];
      const put = (v: Vec3): Vec3 => {
        const r = qRotate(hr, local([v[0] / opt.unit_m, v[1] / opt.unit_m, v[2] / opt.unit_m]));
        return cam([hp[0] + r[0], hp[1] + r[1], hp[2] + r[2]]);
      };
      pts[LM.nose] = put([0, 0.1, 0.1]);
      pts[LM.left_ear] = put([0.075, 0.11, 0]);
      pts[LM.right_ear] = put([-0.075, 0.11, 0]);
    }
    frames.push(pts);
  }
  const track = trackFrom3D(frames, frames.map((_, f) => f * m.frame_time_s), 0, 'bvh', `joints=${used.length}/${m.joints.length}`);
  return { track, meta: { used, ignored, frames: frames.length, fps: 1 / m.frame_time_s } };
}

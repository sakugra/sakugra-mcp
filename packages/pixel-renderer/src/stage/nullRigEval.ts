/**
 * Stage transform math for the 2.5D/3D perspective stage (Wave A / S2a).
 *
 * Matrices are row-major `number[16]` (`m[row * 4 + col]`) acting on column vectors, so
 * `mat4Mul(parent, local)` applies `local` first. World space is right-handed, +Y up; the camera
 * looks down -Z in view space and view-space depth is `-z`. Trig comes from contracts `detMath`
 * only (never the engine-defined Math trig), so every backend gets the same bits.
 */
import {
  DEG2RAD, VIDEO_FPS, atan2, cos, evalKeyframeTrack, sin, tan, vCross, vDot, vNormalize, vSub,
  type KeyframeCurve, type NullRigSpec, type PerspectiveCameraSpec, type Transform3DSpec, type Vec3,
} from '@sakugra/contracts';

export type StageMat4 = number[];
type Tracks = Readonly<Record<string, readonly KeyframeCurve[]>> | undefined;

export function mat4Identity(): StageMat4 {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

export function mat4Mul(a: StageMat4, b: StageMat4): StageMat4 {
  const out = new Array<number>(16);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      out[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
    }
  }
  return out;
}

export function mat4Translate(x: number, y: number, z: number): StageMat4 {
  return [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1];
}

export function mat4Scale(x: number, y: number, z: number): StageMat4 {
  return [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1];
}

export function mat4RotateX(deg: number): StageMat4 {
  const c = cos(deg * DEG2RAD);
  const s = sin(deg * DEG2RAD);
  return [1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0, 0, 0, 0, 1];
}

export function mat4RotateY(deg: number): StageMat4 {
  const c = cos(deg * DEG2RAD);
  const s = sin(deg * DEG2RAD);
  return [c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0, 0, 0, 0, 1];
}

export function mat4RotateZ(deg: number): StageMat4 {
  const c = cos(deg * DEG2RAD);
  const s = sin(deg * DEG2RAD);
  return [c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

/** Euler degrees applied X, then Y, then Z (`Rz * Ry * Rx`). */
export function mat4RotateXYZ(deg: Vec3): StageMat4 {
  return mat4Mul(mat4RotateZ(deg[2]), mat4Mul(mat4RotateY(deg[1]), mat4RotateX(deg[0])));
}

/** Matrix whose columns are the given basis axes, placed at `origin`. */
export function mat4FromBasis(x: Vec3, y: Vec3, z: Vec3, origin: Vec3 = [0, 0, 0]): StageMat4 {
  return [x[0], y[0], z[0], origin[0], x[1], y[1], z[1], origin[1], x[2], y[2], z[2], origin[2], 0, 0, 0, 1];
}

export function mat4TransformPoint(m: StageMat4, p: Vec3): [number, number, number, number] {
  const [x, y, z] = p;
  return [
    m[0] * x + m[1] * y + m[2] * z + m[3],
    m[4] * x + m[5] * y + m[6] * z + m[7],
    m[8] * x + m[9] * y + m[10] * z + m[11],
    m[12] * x + m[13] * y + m[14] * z + m[15],
  ];
}

export function mat4Origin(m: StageMat4): Vec3 {
  return [m[3], m[7], m[11]];
}

/** Column `axis` (0 = X, 1 = Y, 2 = Z) of the upper 3x3. */
export function mat4Axis(m: StageMat4, axis: 0 | 1 | 2): Vec3 {
  return [m[axis], m[4 + axis], m[8 + axis]];
}

function track(tracks: Tracks, key: string, frame: number, base: number): number {
  const keys = tracks?.[key];
  return keys && keys.length > 0 ? evalKeyframeTrack(keys, frame) : base;
}

function trackVec(tracks: Tracks, name: string, frame: number, base: Vec3): Vec3 {
  return [
    track(tracks, `${name}.x`, frame, base[0]),
    track(tracks, `${name}.y`, frame, base[1]),
    track(tracks, `${name}.z`, frame, base[2]),
  ];
}

/**
 * Accumulated orbit angle in degrees at `frame` on the 60 fps film clock. A constant speed is
 * exact; an animated speed is integrated with the trapezoid rule on whole-frame steps.
 */
export function nullOrbitAngleDeg(rig: NullRigSpec, frame: number): number {
  const base = rig.orbitSpeedDegPerSec ?? 0;
  const keys = rig.tracks?.orbitSpeedDegPerSec;
  if (!keys || keys.length === 0) return (base * frame) / VIDEO_FPS;
  const t = frame < 0 ? 0 : frame;
  const whole = Math.floor(t);
  let deg = 0;
  let prev = evalKeyframeTrack(keys, 0);
  for (let f = 1; f <= whole; f++) {
    const next = evalKeyframeTrack(keys, f);
    deg += (prev + next) / 2 / VIDEO_FPS;
    prev = next;
  }
  const rest = t - whole;
  if (rest > 0) deg += ((prev + evalKeyframeTrack(keys, t)) / 2) * rest / VIDEO_FPS;
  return deg;
}

/** Null local matrix: `T(position) * Ry(orbit) * R(rotationDeg) * S(scale)`. */
export function nullRigLocalMatrix(rig: NullRigSpec, frame: number): StageMat4 {
  const p = trackVec(rig.tracks, 'position', frame, rig.position);
  const r = trackVec(rig.tracks, 'rotationDeg', frame, rig.rotationDeg);
  const s = trackVec(rig.tracks, 'scale', frame, rig.scale ?? [1, 1, 1]);
  return mat4Mul(
    mat4Translate(p[0], p[1], p[2]),
    mat4Mul(mat4RotateY(nullOrbitAngleDeg(rig, frame)), mat4Mul(mat4RotateXYZ(r), mat4Scale(s[0], s[1], s[2]))),
  );
}

/**
 * World matrices for every null rig at `frame`. Parents resolve depth-first in id order with a
 * memo, so the result is independent of array order. Unknown parents and any link that would
 * close a cycle are treated as the world root (identity) rather than throwing.
 */
export function evalNullRigs(rigs: readonly NullRigSpec[] | undefined, frame: number): Map<string, StageMat4> {
  const byId = new Map<string, NullRigSpec>();
  for (const rig of rigs ?? []) if (!byId.has(rig.id)) byId.set(rig.id, rig);
  const world = new Map<string, StageMat4>();
  const visiting = new Set<string>();
  const resolve = (id: string): StageMat4 => {
    const done = world.get(id);
    if (done) return done;
    const rig = byId.get(id)!;
    visiting.add(id);
    const parentId = rig.parentNullId;
    const parent = parentId !== undefined && byId.has(parentId) && !visiting.has(parentId) ? resolve(parentId) : mat4Identity();
    visiting.delete(id);
    const m = mat4Mul(parent, nullRigLocalMatrix(rig, frame));
    world.set(id, m);
    return m;
  };
  for (const id of [...byId.keys()].sort()) resolve(id);
  return world;
}

export interface ResolvedStageCamera {
  fovDeg: number;
  near: number;
  far: number;
  position: Vec3;
  target: Vec3;
  up: Vec3;
  rollDeg: number;
  motionBlurShutter: number;
}

export function evalPerspectiveCamera(camera: PerspectiveCameraSpec, frame: number): ResolvedStageCamera {
  const t = camera.tracks;
  return {
    fovDeg: track(t, 'fovDeg', frame, camera.fovDeg),
    near: track(t, 'near', frame, camera.near),
    far: track(t, 'far', frame, camera.far),
    position: trackVec(t, 'position', frame, camera.position),
    target: trackVec(t, 'target', frame, camera.target),
    up: trackVec(t, 'up', frame, camera.up ?? [0, 1, 0]),
    rollDeg: track(t, 'rollDeg', frame, camera.rollDeg ?? 0),
    motionBlurShutter: track(t, 'motionBlurShutter', frame, camera.motionBlurShutter ?? 0),
  };
}

export interface StageCameraBasis {
  right: Vec3;
  up: Vec3;
  /** Unit vector from the camera toward its target. */
  forward: Vec3;
}

/** Orthonormal camera basis with roll applied about the forward axis. */
export function stageCameraBasis(cam: ResolvedStageCamera): StageCameraBasis {
  const forward = vNormalize(vSub(cam.target, cam.position), [0, 0, -1]);
  let right = vNormalize(vCross(forward, cam.up), [0, 0, 0]);
  if (right[0] === 0 && right[1] === 0 && right[2] === 0) {
    right = vNormalize(vCross(forward, Math.abs(forward[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1]), [1, 0, 0]);
  }
  const up = vCross(right, forward);
  const c = cos(cam.rollDeg * DEG2RAD);
  const s = sin(cam.rollDeg * DEG2RAD);
  return {
    right: [right[0] * c + up[0] * s, right[1] * c + up[1] * s, right[2] * c + up[2] * s],
    up: [up[0] * c - right[0] * s, up[1] * c - right[1] * s, up[2] * c - right[2] * s],
    forward,
  };
}

export function stageViewMatrix(cam: ResolvedStageCamera): StageMat4 {
  const { right: r, up: u, forward: f } = stageCameraBasis(cam);
  const p = cam.position;
  return [
    r[0], r[1], r[2], -vDot(r, p),
    u[0], u[1], u[2], -vDot(u, p),
    -f[0], -f[1], -f[2], vDot(f, p),
    0, 0, 0, 1,
  ];
}

/** OpenGL-style projection: clip `w = -z_view`, NDC z in [-1, 1] between near and far. */
export function stageProjectionMatrix(cam: ResolvedStageCamera, aspect: number): StageMat4 {
  const f = 1 / tan((cam.fovDeg * DEG2RAD) / 2);
  const { near: n, far: fa } = cam;
  return [
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (fa + n) / (n - fa), (2 * fa * n) / (n - fa),
    0, 0, -1, 0,
  ];
}

export interface StageCameraFrame {
  camera: ResolvedStageCamera;
  basis: StageCameraBasis;
  view: StageMat4;
  projection: StageMat4;
  viewProjection: StageMat4;
}

export function stageCameraFrame(camera: PerspectiveCameraSpec, frame: number, aspect: number): StageCameraFrame {
  const cam = evalPerspectiveCamera(camera, frame);
  const view = stageViewMatrix(cam);
  const projection = stageProjectionMatrix(cam, aspect);
  return { camera: cam, basis: stageCameraBasis(cam), view, projection, viewProjection: mat4Mul(projection, view) };
}

export interface ResolvedStageTransform {
  /** Local layer space (quad in the XY plane, anchor at origin) to world. */
  world: StageMat4;
  opacity: number;
  visible: boolean;
}

/**
 * Resolve a layer `Transform3DSpec` at `frame`. Local matrix is
 * `T(position) * R(rotationDeg) * S(scale) * T(-anchor)`, parented under its null.
 * `autoOrient: 'camera'` replaces the parent and own rotation with a basis whose +Z faces the
 * camera (upright to the camera's up, `rotationDeg.z` spins in-plane); `'y_axis'` only yaws about
 * world Y toward the camera. Parent scale is dropped for oriented layers so billboards stay square.
 */
export function resolveStageTransform(
  transform: Transform3DSpec,
  frame: number,
  nullWorld: ReadonlyMap<string, StageMat4>,
  camera?: StageCameraFrame,
): ResolvedStageTransform {
  const t = transform.tracks;
  const p = trackVec(t, 'position', frame, transform.position);
  const r = trackVec(t, 'rotationDeg', frame, transform.rotationDeg ?? [0, 0, 0]);
  const s = trackVec(t, 'scale', frame, transform.scale ?? [1, 1, 1]);
  const a = trackVec(t, 'anchor', frame, transform.anchor ?? [0, 0, 0]);
  const opacity = track(t, 'opacity', frame, transform.opacity ?? 1);
  const parent = (transform.parentNullId !== undefined ? nullWorld.get(transform.parentNullId) : undefined) ?? mat4Identity();
  const tail = mat4Mul(mat4Scale(s[0], s[1], s[2]), mat4Translate(-a[0], -a[1], -a[2]));
  const mode = transform.autoOrient ?? 'none';
  let world: StageMat4;
  if (mode === 'none' || !camera) {
    world = mat4Mul(parent, mat4Mul(mat4Translate(p[0], p[1], p[2]), mat4Mul(mat4RotateXYZ(r), tail)));
  } else {
    const origin = mat4Origin(mat4Mul(parent, mat4Translate(p[0], p[1], p[2])));
    const toCam = vSub(camera.camera.position, origin);
    let orient: StageMat4;
    if (mode === 'camera') {
      const z = vNormalize(toCam, [0, 0, 1]);
      let x = vNormalize(vCross(camera.basis.up, z), [0, 0, 0]);
      if (x[0] === 0 && x[1] === 0 && x[2] === 0) x = camera.basis.right;
      orient = mat4FromBasis(x, vCross(z, x), z, origin);
    } else {
      orient = mat4Mul(mat4Translate(origin[0], origin[1], origin[2]), mat4RotateY(atan2(toCam[0], toCam[2]) / DEG2RAD));
    }
    world = mat4Mul(orient, mat4Mul(mat4RotateZ(r[2]), tail));
  }
  return { world, opacity: opacity < 0 ? 0 : opacity > 1 ? 1 : opacity, visible: transform.visible ?? true };
}

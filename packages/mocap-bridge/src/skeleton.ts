/**
 * Skeleton analysis and forward kinematics. The FK here is the same arithmetic as
 * rig-core's `poseTrack` (local = rest_rot * rest_pose * pose), so a pose solved in this
 * package lands on exactly the joints the rig will draw. A test cross-checks the two.
 */
import { qConj, qMul, qRotate, vAdd, type Quat, type SkeletonSpec, type Vec3 } from '@sakugra/contracts';

const IDENT: Quat = [0, 0, 0, 1];

export interface SkelInfo {
  spec: SkeletonSpec;
  n: number;
  names: string[];
  index: Record<string, number>;
  parent: number[];
  /** rest_rot * rest_pose per bone. */
  restLocal: Quat[];
  restPos: Vec3[];
  length: number[];
  /** World transforms in the rest stance (root offset zero, every pose identity). */
  restWorldRot: Quat[];
  restWorldPos: Vec3[];
}

export function analyzeSkeleton(spec: SkeletonSpec, restPose?: Record<string, number[]>): SkelInfo {
  const names = spec.bones.map((b) => b.name);
  const index: Record<string, number> = {};
  names.forEach((n, i) => (index[n] = i));
  const parent = spec.bones.map((b) => (b.parent === null ? -1 : index[b.parent]));
  const restLocal = spec.bones.map((b) => qMul(b.rest_rot as Quat, (restPose?.[b.name] as Quat | undefined) ?? IDENT));
  const restPos = spec.bones.map((b) => [b.rest_pos[0], b.rest_pos[1], b.rest_pos[2]] as Vec3);
  const info: SkelInfo = { spec, n: names.length, names, index, parent, restLocal, restPos, length: spec.bones.map((b) => b.length), restWorldRot: [], restWorldPos: [] };
  const rest = fk(info, () => null, [0, 0, 0]);
  info.restWorldRot = rest.rot;
  info.restWorldPos = rest.pos;
  return info;
}

export interface Posed {
  pos: Vec3[];
  rot: Quat[];
}

/** World joint transforms for parent-relative pose rotations (null = identity) and a root offset. */
export function fk(info: SkelInfo, poseOf: (bone: number) => Quat | null, root: ArrayLike<number>): Posed {
  const pos: Vec3[] = new Array(info.n);
  const rot: Quat[] = new Array(info.n);
  for (let b = 0; b < info.n; b++) {
    const p = poseOf(b);
    const local = p ? qMul(info.restLocal[b], p) : info.restLocal[b];
    const pa = info.parent[b];
    if (pa < 0) {
      pos[b] = [info.restPos[b][0] + root[0], info.restPos[b][1] + root[1], info.restPos[b][2] + root[2]];
      rot[b] = local;
    } else {
      pos[b] = vAdd(pos[pa], qRotate(rot[pa], info.restPos[b]));
      rot[b] = qMul(rot[pa], local);
    }
  }
  return { pos, rot };
}

/** World position of a bone's tail (joint + length along bone-local +Y). */
export function boneTail(info: SkelInfo, posed: Posed, b: number): Vec3 {
  return vAdd(posed.pos[b], qRotate(posed.rot[b], [0, info.length[b], 0]));
}

/** Parent-relative pose rotation that gives bone `b` the world rotation `world` under `parentWorld`. */
export function poseFromWorld(info: SkelInfo, b: number, parentWorld: Quat | null, world: Quat): Quat {
  const base = parentWorld ? qMul(parentWorld, info.restLocal[b]) : info.restLocal[b];
  return qMul(qConj(base), world);
}

/**
 * A dense, uniformly sampled rig track: parent-relative pose rotations for a subset of the
 * skeleton's bones plus the root offset from the rest stance. This is what stages 3 to 8 pass
 * along (the landmark stages 1 and 2 work on `LandmarkTrack`).
 */
export interface RigTrack {
  tick_ms: number;
  n: number;
  periodic: boolean;
  /** Posed bone names, in skeleton order. */
  bones: string[];
  /** n * bones.length * 4 pose quaternions. */
  pose: Float64Array;
  /** n * 3 root offsets, metres. */
  root: Float64Array;
}

export function newRigTrack(bones: string[], n: number, tick_ms: number, periodic: boolean): RigTrack {
  const pose = new Float64Array(n * bones.length * 4);
  for (let i = 3; i < pose.length; i += 4) pose[i] = 1;
  return { tick_ms, n, periodic, bones: bones.slice(), pose, root: new Float64Array(n * 3) };
}

export function cloneRigTrack(t: RigTrack): RigTrack {
  return { tick_ms: t.tick_ms, n: t.n, periodic: t.periodic, bones: t.bones.slice(), pose: t.pose.slice(), root: t.root.slice() };
}

export function getPose(t: RigTrack, i: number, k: number): Quat {
  const o = (i * t.bones.length + k) * 4;
  return [t.pose[o], t.pose[o + 1], t.pose[o + 2], t.pose[o + 3]];
}

export function setPose(t: RigTrack, i: number, k: number, q: Quat): void {
  t.pose.set(q, (i * t.bones.length + k) * 4);
}

export function getRoot(t: RigTrack, i: number): Vec3 {
  return [t.root[i * 3], t.root[i * 3 + 1], t.root[i * 3 + 2]];
}

/** Map from skeleton bone index to the track's bone column (-1 = not posed). */
export function trackColumns(info: SkelInfo, t: RigTrack): number[] {
  return info.names.map((n) => t.bones.indexOf(n));
}

export function fkTrack(info: SkelInfo, t: RigTrack, cols: number[], i: number): Posed {
  return fk(info, (b) => (cols[b] >= 0 ? getPose(t, i, cols[b]) : null), getRoot(t, i));
}

/** Enforce hemisphere continuity (`dot(q_i, q_{i-1}) >= 0`) for every bone, in place. */
export function makeTrackContinuous(t: RigTrack): void {
  const nb = t.bones.length;
  for (let k = 0; k < nb; k++) {
    for (let i = 1; i < t.n; i++) {
      const a = ((i - 1) * nb + k) * 4;
      const b = (i * nb + k) * 4;
      const d = t.pose[a] * t.pose[b] + t.pose[a + 1] * t.pose[b + 1] + t.pose[a + 2] * t.pose[b + 2] + t.pose[a + 3] * t.pose[b + 3];
      if (d < 0) for (let c = 0; c < 4; c++) t.pose[b + c] = -t.pose[b + c];
    }
  }
}

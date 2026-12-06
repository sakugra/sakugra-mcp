/**
 * Hero hand actor for Stage / Trailer close-ups: a watertight Surface-Nets hand mesh, a
 * 16-bone skeleton, a procedural whip-glide strike, a landmark retargeter and a headless
 * linear-blend skinner. No renderer dependency: everything is plain arrays and typed arrays,
 * and every trig / exponential call is the deterministic contracts detMath, so a pose hashes
 * the same on every runtime. Gameplay sprites (48-160 px) keep the loft body of this package.
 *
 * 16-Bone skeleton (`HERO_HAND_BONES`, index = bone id, parents always precede children):
 *    0  Wrist     root, at the base of the palm; its rotation turns the whole hand
 *    1  Thumb_1    2  Thumb_2    3  Thumb_3        (Thumb_1 hangs from the Wrist)
 *    4  Index_1    5  Index_2    6  Index_3
 *    7  Middle_1   8  Middle_2   9  Middle_3
 *   10  Ring_1    11  Ring_2    12  Ring_3
 *   13  Pinky_1   14  Pinky_2   15  Pinky_3
 * That is the wrist plus five fingers of 3 phalanges (1 + 5 x 3 = 16). Every bone rests
 * with an identity rotation and a pure offset from its parent, so a pose is just 16 local
 * quaternions (`HandPose`). Positive rotation about local +X curls a finger toward the palm.
 *
 * Handedness. The rest model is a LEFT hand: fingers along +Y, palm normal +Z, thumb on -X.
 * A RIGHT hand is its exact mirror across the YZ plane (x -> -x): rest positions and normals
 * negate x, triangle winding flips, and a rotation (x, y, z, w) becomes (x, -y, -z, w), so
 * "curl by 30 degrees about X" means the same flexion on both hands. Every function takes
 * `handedness` ('left' | 'right', default 'left').
 */
import { exp, qConj, qFromAxisAngle, qFromTo, qMul, qNormalize, qRotate, sin, vAdd, vCross, vDot, vNormalize, vScale, vSub, type Quat, type Vec3 } from '@sakugra/contracts';
import { qFromBasis } from './mathx.ts';

export type Handedness = 'left' | 'right';
/** 16 local bone rotations, in `HERO_HAND_BONES` order. */
export type HandPose = Quat[];

export interface HandBoneSeg {
  id: number;
  name: string;
  parent: number;
  head: Vec3;
  tail: Vec3;
  r0: number;
  r1: number;
}

export interface HandMeshData {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  skinIndices: Uint16Array;
  skinWeights: Float32Array;
  boneSegs: HandBoneSeg[];
}

const FINGER_NAMES = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'];
export const HERO_HAND_BONES: readonly string[] = ['Wrist', ...FINGER_NAMES.flatMap((f) => [1, 2, 3].map((s) => `${f}_${s}`))];

const FINGER_BASES: Vec3[] = [
  [-0.27, -0.17, 0.045], // Thumb CMC
  [-0.195, 0.21, 0.014], // Index MCP
  [-0.06, 0.238, 0.02], // Middle MCP
  [0.078, 0.214, 0.012], // Ring MCP
  [0.2, 0.168, -0.004], // Pinky MCP
];

const FINGER_DIRS: Vec3[] = [
  [-0.68, 0.72, 0.14],
  [-0.11, 0.994, 0.0],
  [0.0, 1.0, 0.0],
  [0.09, 0.996, 0.0],
  [0.2, 0.98, 0.0],
];

const FINGER_LENS: Vec3[] = [
  [0.145, 0.115, 0.095],
  [0.175, 0.118, 0.088],
  [0.192, 0.13, 0.094],
  [0.176, 0.118, 0.088],
  [0.142, 0.094, 0.076],
];

const FINGER_RADII: [number, number, number, number][] = [
  [0.064, 0.054, 0.046, 0.038],
  [0.055, 0.047, 0.041, 0.034],
  [0.058, 0.049, 0.042, 0.035],
  [0.054, 0.046, 0.04, 0.033],
  [0.048, 0.041, 0.035, 0.029],
];

const IDENTITY: Quat = [0, 0, 0, 1];

const len3 = (x: number, y: number, z: number): number => Math.sqrt(x * x + y * y + z * z);

/** Mirror a rotation across the YZ plane (the left-hand to right-hand map). */
export const mirrorQuat = (q: Quat): Quat => [q[0], -q[1], -q[2], q[3]];
const mirrorVec = (v: Vec3): Vec3 => [-v[0], v[1], v[2]];

/** Euler XYZ in radians (rotate about X, then Y, then Z in the fixed frame order Rx * Ry * Rz). */
function eulerXYZ(x: number, y: number, z: number): Quat {
  return qMul(qMul(qFromAxisAngle([1, 0, 0], x), qFromAxisAngle([0, 1, 0], y)), qFromAxisAngle([0, 0, 1], z));
}

function segDist3D(px: number, py: number, pz: number, a: Vec3, b: Vec3): { dist: number; t: number } {
  const abx = b[0] - a[0];
  const aby = b[1] - a[1];
  const abz = b[2] - a[2];
  const lenSq = abx * abx + aby * aby + abz * abz;
  const t = lenSq > 1e-10 ? Math.max(0, Math.min(1, ((px - a[0]) * abx + (py - a[1]) * aby + (pz - a[2]) * abz) / lenSq)) : 0;
  return { dist: len3(px - (a[0] + abx * t), py - (a[1] + aby * t), pz - (a[2] + abz * t)), t };
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/** The 16 rest bone segments of the left hand (`right` mirrors them). */
export function buildRestHandBoneSegs(handedness: Handedness = 'left'): HandBoneSeg[] {
  const m = handedness === 'right' ? mirrorVec : (v: Vec3): Vec3 => v;
  const segs: HandBoneSeg[] = [{ id: 0, name: 'Wrist', parent: -1, head: m([0, -0.26, 0]), tail: m([0, 0.22, 0.015]), r0: 0.135, r1: 0.155 }];
  for (let f = 0; f < 5; f++) {
    const dir = vNormalize(FINGER_DIRS[f]);
    let cur: Vec3 = [...FINGER_BASES[f]];
    for (let s = 0; s < 3; s++) {
      const next = vAdd(cur, vScale(dir, FINGER_LENS[f][s]));
      const id = 1 + f * 3 + s;
      segs.push({ id, name: HERO_HAND_BONES[id], parent: s === 0 ? 0 : id - 1, head: m(cur), tail: m(next), r0: FINGER_RADII[f][s], r1: FINGER_RADII[f][s + 1] });
      cur = next;
    }
  }
  return segs;
}

const cache: Partial<Record<Handedness, HandMeshData>> = {};

/** Area-weighted vertex normals of an indexed triangle mesh. */
function vertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const n = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const e1x = positions[b] - positions[a], e1y = positions[b + 1] - positions[a + 1], e1z = positions[b + 2] - positions[a + 2];
    const e2x = positions[c] - positions[a], e2y = positions[c + 1] - positions[a + 1], e2z = positions[c + 2] - positions[a + 2];
    const fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
    for (const o of [a, b, c]) {
      n[o] += fx;
      n[o + 1] += fy;
      n[o + 2] += fz;
    }
  }
  for (let v = 0; v < n.length; v += 3) {
    const l = len3(n[v], n[v + 1], n[v + 2]) || 1;
    n[v] /= l;
    n[v + 1] /= l;
    n[v + 2] /= l;
  }
  return n;
}

function buildLeftHandMesh(): HandMeshData {
  const boneSegs = buildRestHandBoneSegs('left');
  const palmCaps: [Vec3, Vec3, number, number][] = [
    [[0, -0.26, -0.01], [0, 0.04, 0.01], 0.115, 0.135],
    [[-0.17, -0.14, 0.01], [-0.19, 0.18, 0.012], 0.078, 0.068],
    [[-0.06, -0.16, 0.012], [-0.06, 0.21, 0.018], 0.085, 0.072],
    [[0.07, -0.16, 0.008], [0.075, 0.19, 0.01], 0.082, 0.068],
    [[0.16, -0.14, -0.004], [0.19, 0.15, -0.004], 0.074, 0.06],
    [[-0.19, 0.18, 0.012], [0.19, 0.15, -0.004], 0.064, 0.056],
  ];

  const evalSdf = (x: number, y: number, z: number): number => {
    let dPalm = 1e9;
    for (let i = 0; i < palmCaps.length; i++) {
      const [a, b, r0, r1] = palmCaps[i];
      // Anisotropic dorsopalmar flattening on the palm.
      const { dist, t } = segDist3D(x, y, z * 1.45, a, b);
      const r = r0 + (r1 - r0) * t;
      dPalm = i === 0 ? dist - r : smin(dPalm, dist - r, 0.065);
    }
    let dAll = dPalm;
    for (let f = 0; f < 5; f++) {
      let dFinger = 1e9;
      for (let s = 0; s < 3; s++) {
        const seg = boneSegs[1 + f * 3 + s];
        const { dist, t } = segDist3D(x, y, z, seg.head, seg.tail);
        const r = seg.r0 + (seg.r1 - seg.r0) * t;
        dFinger = s === 0 ? dist - r : smin(dFinger, dist - r, 0.025);
      }
      // Tight blend into the palm keeps the inter-digital clefts crisp.
      dAll = Math.min(dAll, smin(dPalm, dFinger, 0.032));
    }
    return dAll;
  };

  const NX = 38, NY = 44, NZ = 20;
  const minX = -0.62, maxX = 0.42;
  const minY = -0.44, maxY = 0.74;
  const minZ = -0.22, maxZ = 0.24;
  const dx = (maxX - minX) / (NX - 1);
  const dy = (maxY - minY) / (NY - 1);
  const dz = (maxZ - minZ) / (NZ - 1);
  const idx3 = (ix: number, iy: number, iz: number): number => (iz * NY + iy) * NX + ix;

  const grid = new Float32Array(NX * NY * NZ);
  for (let iz = 0; iz < NZ; iz++) for (let iy = 0; iy < NY; iy++) for (let ix = 0; ix < NX; ix++) grid[idx3(ix, iy, iz)] = evalSdf(minX + ix * dx, minY + iy * dy, minZ + iz * dz);

  const cellVert = new Int32Array(NX * NY * NZ).fill(-1);
  const positions: number[] = [];
  const EDGE_PAIRS: [number, number, number, number, number, number][] = [
    [0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 1], [1, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 1], [1, 0, 0, 1, 0, 1], [0, 1, 0, 0, 1, 1], [1, 1, 0, 1, 1, 1],
  ];

  for (let iz = 0; iz < NZ - 1; iz++) {
    for (let iy = 0; iy < NY - 1; iy++) {
      for (let ix = 0; ix < NX - 1; ix++) {
        let mask = 0;
        for (let c = 0; c < 8; c++) if (grid[idx3(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1))] < 0) mask |= 1 << c;
        if (mask === 0 || mask === 255) continue;
        let sx = 0, sy = 0, sz = 0, crossings = 0;
        for (let e = 0; e < 12; e++) {
          const [ax, ay, az, bx, by, bz] = EDGE_PAIRS[e];
          const va = grid[idx3(ix + ax, iy + ay, iz + az)];
          const vb = grid[idx3(ix + bx, iy + by, iz + bz)];
          if ((va < 0) !== (vb < 0)) {
            const t = va / (va - vb);
            sx += minX + (ix + ax + (bx - ax) * t) * dx;
            sy += minY + (iy + ay + (by - ay) * t) * dy;
            sz += minZ + (iz + az + (bz - az) * t) * dz;
            crossings++;
          }
        }
        if (crossings > 0) {
          cellVert[idx3(ix, iy, iz)] = positions.length / 3;
          positions.push(sx / crossings, sy / crossings, sz / crossings);
        }
      }
    }
  }

  const indices: number[] = [];
  const emitQuad = (v0: number, v1: number, v2: number, v3: number): void => {
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
    const cx = (positions[v0 * 3] + positions[v1 * 3] + positions[v2 * 3] + positions[v3 * 3]) * 0.25;
    const cy = (positions[v0 * 3 + 1] + positions[v1 * 3 + 1] + positions[v2 * 3 + 1] + positions[v3 * 3 + 1]) * 0.25;
    const cz = (positions[v0 * 3 + 2] + positions[v1 * 3 + 2] + positions[v2 * 3 + 2] + positions[v3 * 3 + 2]) * 0.25;
    const gx = evalSdf(cx + 0.004, cy, cz) - evalSdf(cx - 0.004, cy, cz);
    const gy = evalSdf(cx, cy + 0.004, cz) - evalSdf(cx, cy - 0.004, cz);
    const gz = evalSdf(cx, cy, cz + 0.004) - evalSdf(cx, cy, cz - 0.004);
    const e1x = positions[v1 * 3] - positions[v0 * 3], e1y = positions[v1 * 3 + 1] - positions[v0 * 3 + 1], e1z = positions[v1 * 3 + 2] - positions[v0 * 3 + 2];
    const e2x = positions[v2 * 3] - positions[v0 * 3], e2y = positions[v2 * 3 + 1] - positions[v0 * 3 + 1], e2z = positions[v2 * 3 + 2] - positions[v0 * 3 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    if (nx * gx + ny * gy + nz * gz >= 0) indices.push(v0, v1, v2, v0, v2, v3);
    else indices.push(v0, v2, v1, v0, v3, v2);
  };

  for (let iz = 1; iz < NZ - 1; iz++) {
    for (let iy = 1; iy < NY - 1; iy++) {
      for (let ix = 1; ix < NX - 1; ix++) {
        const vHere = grid[idx3(ix, iy, iz)] < 0;
        if (vHere !== grid[idx3(ix + 1, iy, iz)] < 0) emitQuad(cellVert[idx3(ix, iy - 1, iz - 1)], cellVert[idx3(ix, iy, iz - 1)], cellVert[idx3(ix, iy, iz)], cellVert[idx3(ix, iy - 1, iz)]);
        if (vHere !== grid[idx3(ix, iy + 1, iz)] < 0) emitQuad(cellVert[idx3(ix - 1, iy, iz - 1)], cellVert[idx3(ix - 1, iy, iz)], cellVert[idx3(ix, iy, iz)], cellVert[idx3(ix, iy, iz - 1)]);
        if (vHere !== grid[idx3(ix, iy, iz + 1)] < 0) emitQuad(cellVert[idx3(ix - 1, iy - 1, iz)], cellVert[idx3(ix, iy - 1, iz)], cellVert[idx3(ix, iy, iz)], cellVert[idx3(ix - 1, iy, iz)]);
      }
    }
  }

  // Two passes of volume-preserving Taubin smoothing (lambda = +0.36, mu = -0.37).
  const vCount = positions.length / 3;
  const adj: number[][] = Array.from({ length: vCount }, () => []);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    adj[a].push(b, c);
    adj[b].push(a, c);
    adj[c].push(a, b);
  }
  const tmpPos = new Float32Array(positions.length);
  const smoothStep = (factor: number): void => {
    for (let v = 0; v < vCount; v++) {
      const nb = adj[v];
      if (!nb.length) {
        for (let k = 0; k < 3; k++) tmpPos[v * 3 + k] = positions[v * 3 + k];
        continue;
      }
      for (let k = 0; k < 3; k++) {
        let acc = 0;
        for (let j = 0; j < nb.length; j++) acc += positions[nb[j] * 3 + k];
        tmpPos[v * 3 + k] = positions[v * 3 + k] + factor * (acc / nb.length - positions[v * 3 + k]);
      }
    }
    for (let i = 0; i < positions.length; i++) positions[i] = tmpPos[i];
  };
  for (let p = 0; p < 2; p++) {
    smoothStep(0.36);
    smoothStep(-0.37);
  }

  // Voronoi-isolated 4-bone skin: palm plus the 3 phalanges of the nearest finger.
  const skinIndices = new Uint16Array(vCount * 4);
  const skinWeights = new Float32Array(vCount * 4);
  for (let v = 0; v < vCount; v++) {
    const vx = positions[v * 3], vy = positions[v * 3 + 1], vz = positions[v * 3 + 2];
    let dPalmMin = 1e9;
    for (const [a, b] of palmCaps) dPalmMin = Math.min(dPalmMin, segDist3D(vx, vy, vz, a, b).dist);
    let bestFinger = 0;
    let bestFingerDist = 1e9;
    for (let f = 0; f < 5; f++) {
      for (let s = 0; s < 3; s++) {
        const { dist } = segDist3D(vx, vy, vz, boneSegs[1 + f * 3 + s].head, boneSegs[1 + f * 3 + s].tail);
        if (dist < bestFingerDist) {
          bestFingerDist = dist;
          bestFinger = f;
        }
      }
    }
    const b1 = 1 + bestFinger * 3;
    const d = [0, 1, 2].map((s) => segDist3D(vx, vy, vz, boneSegs[b1 + s].head, boneSegs[b1 + s].tail).dist);
    const sigma = 0.028;
    let w0 = exp(-(dPalmMin * dPalmMin) / (sigma * sigma * 1.35));
    let w1 = exp(-(d[0] * d[0]) / (sigma * sigma));
    let w2 = exp(-(d[1] * d[1]) / (sigma * sigma * 0.85));
    let w3 = exp(-(d[2] * d[2]) / (sigma * sigma * 0.75));
    if (vy < -0.02 && bestFinger !== 0) {
      w1 = 0;
      w2 = 0;
      w3 = 0;
      w0 = 1;
    }
    const sum = w0 + w1 + w2 + w3 || 1;
    const o = v * 4;
    skinIndices[o] = 0;
    skinIndices[o + 1] = b1;
    skinIndices[o + 2] = b1 + 1;
    skinIndices[o + 3] = b1 + 2;
    skinWeights[o] = w0 / sum;
    skinWeights[o + 1] = w1 / sum;
    skinWeights[o + 2] = w2 / sum;
    skinWeights[o + 3] = w3 / sum;
  }

  const posF32 = new Float32Array(positions);
  const idxU32 = new Uint32Array(indices);
  return { positions: posF32, normals: vertexNormals(posF32, idxU32), indices: idxU32, skinIndices, skinWeights, boneSegs };
}

/** The mesh, mirrored for a right hand (positions and normals negate x, winding flips). Built once per handedness. */
export function getWatertightHandMeshData(handedness: Handedness = 'left'): HandMeshData {
  const hit = cache[handedness];
  if (hit) return hit;
  const left = (cache.left ??= buildLeftHandMesh());
  if (handedness === 'left') return left;
  const positions = Float32Array.from(left.positions);
  const normals = Float32Array.from(left.normals);
  for (let i = 0; i < positions.length; i += 3) {
    positions[i] = -positions[i];
    normals[i] = -normals[i];
  }
  const indices = Uint32Array.from(left.indices);
  for (let t = 0; t < indices.length; t += 3) {
    const tmp = indices[t + 1];
    indices[t + 1] = indices[t + 2];
    indices[t + 2] = tmp;
  }
  return (cache.right = { positions, normals, indices, skinIndices: left.skinIndices, skinWeights: left.skinWeights, boneSegs: buildRestHandBoneSegs('right') });
}

export interface HeroHandOptions {
  strikeTime?: number;
  basePos?: readonly [number, number, number];
  scale?: number;
  handedness?: Handedness;
}

export interface HeroHandPose {
  palmWorld: Vec3;
  /** Palm orientation as Euler XYZ radians (the palm group's rotation). */
  palmEuler: Vec3;
  segments: { a: Vec3; b: Vec3; r0: number; r1: number }[];
  curl: number;
}

/**
 * Analytical 42 rad/s whip-glide hand choreography at time `t` (swipe strike at `strikeTime`
 * with a clenched fist, then a splayed recoil), as a capsule list for headless renders.
 */
export function evaluateHeroHandPose(t: number, opts: HeroHandOptions = {}): HeroHandPose {
  const strike = opts.strikeTime ?? 1.48;
  const base = opts.basePos ?? [-0.45, 1.08, 0.35];
  const sc = opts.scale ?? 1;
  const mx = opts.handedness === 'right' ? -1 : 1;
  const dt = t - strike;

  const omega = 42;
  let sweepX = 0;
  let curl = 0.22 + 0.08 * sin(t * 2.6);
  let rollZ = -0.18;
  if (dt < -0.22) {
    sweepX = -0.48;
    curl = 0.35;
  } else if (dt < 0) {
    const u = (dt + 0.22) / 0.22;
    const ease = u * u * (3 - 2 * u);
    sweepX = -0.48 + 0.62 * ease;
    curl = 0.35 + 0.52 * ease;
    rollZ = -0.18 + 0.45 * ease;
  } else {
    const env = exp(-dt * 7.5);
    sweepX = 0.14 + 0.24 * (1 - env) + 0.05 * env * sin(omega * dt);
    curl = Math.max(0.08, 0.87 * env + 0.14 * (1 - env));
    rollZ = 0.27 * env - 0.12 * (1 - env);
  }

  const palmWorld: Vec3 = [base[0] + sweepX * sc, base[1] + 0.04 * sin(t * 3.2) * sc, base[2] + (dt >= -0.05 && dt < 0.25 ? 0.12 : 0) * sc];
  const palmEuler: Vec3 = [0.22 * curl, -0.35 + sweepX * 0.5, rollZ];
  const qPalm = eulerXYZ(palmEuler[0], palmEuler[1], palmEuler[2]);
  // Points are authored on the left hand; a right hand mirrors them in the hand's own frame.
  const toWorld = (lx: number, ly: number, lz: number): Vec3 => vAdd(palmWorld, qRotate(qPalm, [mx * lx * sc, ly * sc, lz * sc]));

  const segments: HeroHandPose['segments'] = [{ a: toWorld(0, -0.24, 0), b: toWorld(0, 0.2, 0.015), r0: 0.13 * sc, r1: 0.145 * sc }];
  for (let f = 0; f < 5; f++) {
    let cur: Vec3 = [...FINGER_BASES[f]];
    let dir = vNormalize(FINGER_DIRS[f]);
    const axis = f === 0 ? vNormalize([0.35, 0.9, 0.2]) : ([1, 0, 0] as Vec3);
    const fCurl = Math.max(0, Math.min(1.15, curl * (1 + f * 0.06 * 0.3)));
    for (let s = 0; s < 3; s++) {
      const bend = fCurl * (s === 0 ? 0.52 : s === 1 ? 0.78 : 0.56);
      dir = vNormalize(qRotate(qFromAxisAngle(axis, bend), dir));
      const next = vAdd(cur, vScale(dir, FINGER_LENS[f][s]));
      segments.push({ a: toWorld(cur[0], cur[1], cur[2]), b: toWorld(next[0], next[1], next[2]), r0: FINGER_RADII[f][s] * sc, r1: FINGER_RADII[f][s + 1] * sc });
      cur = next;
    }
  }
  return { palmWorld, palmEuler, segments, curl };
}

// ------------------------------------------------------------------ skinning

export type HandSkinSource = Pick<HandMeshData, 'positions' | 'skinIndices' | 'skinWeights' | 'boneSegs'>;
/** The bone fields forward kinematics needs (a `HandBoneSeg` qualifies). */
export type HandSeg = Pick<HandBoneSeg, 'parent' | 'head' | 'tail'>;

/**
 * Forward kinematics of a `HandPose` in the hand's own frame: per bone the world rotation, the
 * posed head and the posed tail. Parents precede children, a missing pose entry is identity.
 */
export function handBoneWorld(segs: readonly HandSeg[], pose: readonly Quat[]): { rot: Quat[]; head: Vec3[]; tail: Vec3[] } {
  const rot: Quat[] = [];
  const head: Vec3[] = [];
  const tail: Vec3[] = [];
  for (let i = 0; i < segs.length; i++) {
    const p = segs[i].parent;
    const q = pose[i] ?? IDENTITY;
    if (p < 0) {
      rot[i] = q;
      head[i] = segs[i].head;
    } else {
      rot[i] = qMul(rot[p], q);
      head[i] = vAdd(head[p], qRotate(rot[p], vSub(segs[i].head, segs[p].head)));
    }
    tail[i] = vAdd(head[i], qRotate(rot[i], vSub(segs[i].tail, segs[i].head)));
  }
  return { rot, head, tail };
}

/**
 * Headless linear-blend skinning: rest vertices, 4 bone indices and weights per vertex and a
 * `HandPose` (16 local rotations about each bone's head) give the skinned positions. An
 * identity pose returns the rest vertices. Writes into `out` when given.
 */
export function poseHandMesh(mesh: HandSkinSource, pose: readonly Quat[], out: Float32Array = new Float32Array(mesh.positions.length)): Float32Array {
  const segs = mesh.boneSegs;
  const { rot, head } = handBoneWorld(segs, pose);
  const n = mesh.positions.length / 3;
  for (let v = 0; v < n; v++) {
    let x = 0, y = 0, z = 0;
    for (let k = 0; k < 4; k++) {
      const w = mesh.skinWeights[v * 4 + k];
      if (w === 0) continue;
      const b = mesh.skinIndices[v * 4 + k];
      const r = qRotate(rot[b], [mesh.positions[v * 3] - segs[b].head[0], mesh.positions[v * 3 + 1] - segs[b].head[1], mesh.positions[v * 3 + 2] - segs[b].head[2]]);
      x += w * (head[b][0] + r[0]);
      y += w * (head[b][1] + r[1]);
      z += w * (head[b][2] + r[2]);
    }
    out[v * 3] = x;
    out[v * 3 + 1] = y;
    out[v * 3 + 2] = z;
  }
  return out;
}

// ------------------------------------------------------------------ retargeting

/** One landmark: `[x, y, z]` or `{ x, y, z }` (the MediaPipe shape). */
export type HandLandmark = ArrayLike<number> | { x: number; y: number; z: number };

export interface RetargetOptions {
  handedness?: Handedness;
  /** Landmarks are in image space (x right, y down, z toward the viewer negative): flip y and z to y-up. */
  imageSpace?: boolean;
}

const landmarkVec = (l: HandLandmark, flip: boolean): Vec3 => {
  const v: Vec3 = 'x' in l ? [l.x, l.y, l.z] : [l[0], l[1], l[2]];
  return flip ? [v[0], -v[1], -v[2]] : v;
};

/** Wrist frame of 21 landmarks: +Y wrist to middle knuckle, +Z the palm normal, +X = Y x Z. */
function wristFrame(L: Vec3[], handedness: Handedness): Quat {
  const w = L[0];
  const n = vNormalize(vCross(vSub(L[5], w), vSub(L[17], w)), [0, 0, 1]);
  const z = handedness === 'left' ? vScale(n, -1) : n;
  const y0 = vSub(L[9], w);
  const y = vNormalize(vSub(y0, vScale(z, vDot(y0, z))));
  return qFromBasis(vCross(y, z), y, z);
}

/** The 21 MediaPipe-order landmarks of the rest hand (wrist, then four joints per finger). */
function restLandmarks(handedness: Handedness): Vec3[] {
  const segs = buildRestHandBoneSegs(handedness);
  const L: Vec3[] = [segs[0].head];
  for (let f = 0; f < 5; f++) {
    for (let s = 0; s < 3; s++) L.push(segs[1 + f * 3 + s].head);
    L.push(segs[3 + f * 3].tail);
  }
  return L;
}

/**
 * 21 MediaPipe-style hand landmarks (0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring,
 * 17-20 pinky; y up unless `imageSpace`) to the 16 local bone rotations of the hero hand.
 * Only directions are used, so the hand's size and distance do not matter. Bone 0 is the
 * wrist rotation against the rest hand (identity for a rest-shaped, rest-oriented hand);
 * each finger bone is the shortest-arc rotation from its rest direction to the observed
 * phalanx direction, expressed against its parent, so flexion about +X reads directly.
 */
export function retargetHand(landmarks: readonly HandLandmark[], opts: RetargetOptions = {}): HandPose {
  if (landmarks.length < 21) throw new Error(`retargetHand: need 21 landmarks, got ${landmarks.length}`);
  const hand = opts.handedness ?? 'left';
  const L = landmarks.slice(0, 21).map((l) => landmarkVec(l, opts.imageSpace ?? false));
  const rest = restLandmarks(hand);
  const wrist = qNormalize(qMul(wristFrame(L, hand), qConj(wristFrame(rest, hand))));
  const inv = qConj(wrist);
  const pose: HandPose = [wrist];
  for (let f = 0; f < 5; f++) {
    let parentWorld: Quat = IDENTITY;
    for (let s = 0; s < 3; s++) {
      const j = 1 + 4 * f + s;
      const restDir = vNormalize(vSub(rest[j + 1], rest[j]));
      const obs = vNormalize(qRotate(inv, vSub(L[j + 1], L[j])), restDir);
      const world = qFromTo(restDir, obs);
      pose.push(qNormalize(qMul(qConj(parentWorld), world)));
      parentWorld = world;
    }
  }
  return pose;
}

// ------------------------------------------------------------------ actor

/**
 * The hero hand as plain state: a mesh, 16 local rotations and a palm placement. `update(t)`
 * plays the whip-glide strike, `retarget` takes a landmark frame, `skin` returns the posed
 * vertices. The palm group transform (`palmWorld`, `palmEuler`, `scale`) is left to the
 * caller's renderer; `pose` is expressed in the hand's own frame.
 */
export class HeroHandActor {
  readonly handedness: Handedness;
  readonly mesh: HandMeshData;
  pose: HandPose = HERO_HAND_BONES.map(() => [0, 0, 0, 1] as Quat);
  palmWorld: Vec3 = [0, 0, 0];
  palmEuler: Vec3 = [0, 0, 0];
  scale = 1;

  constructor(handedness: Handedness = 'left') {
    this.handedness = handedness;
    this.mesh = getWatertightHandMeshData(handedness);
  }

  /** Pose the fingers and the palm placement for time `t` (the wrist's own rotation stays identity). */
  update(t: number, opts: Omit<HeroHandOptions, 'handedness'> = {}): this {
    const p = evaluateHeroHandPose(t, { ...opts, handedness: this.handedness });
    const mirror = this.handedness === 'right' ? mirrorQuat : (q: Quat): Quat => q;
    this.palmWorld = p.palmWorld;
    this.palmEuler = p.palmEuler;
    this.scale = opts.scale ?? 1;
    this.pose = HERO_HAND_BONES.map((_, i): Quat => {
      if (i === 0) return IDENTITY;
      const f = (i - 1) / 3 | 0;
      const s = (i - 1) % 3;
      const bend = p.curl * (s === 0 ? 0.52 : s === 1 ? 0.78 : 0.56);
      return mirror(f === 0 ? eulerXYZ(bend * 0.55, 0, -bend * 0.65) : eulerXYZ(bend, 0, 0));
    });
    return this;
  }

  /** Pose from a landmark frame (see `retargetHand`). */
  retarget(landmarks: readonly HandLandmark[], opts: Omit<RetargetOptions, 'handedness'> = {}): this {
    this.pose = retargetHand(landmarks, { ...opts, handedness: this.handedness });
    return this;
  }

  /** Skinned vertex positions for the current pose. */
  skin(out?: Float32Array): Float32Array {
    return poseHandMesh(this.mesh, this.pose, out);
  }
}

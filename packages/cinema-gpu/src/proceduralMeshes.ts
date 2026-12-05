/**
 * Deterministic 3D Procedural Scene Meshes & Reversible `simTime(t)` Voronoi Shatter (`proceduralMeshes.ts`).
 *
 * Pure TypeScript geometry + physics evaluators (zero AI pixels, zero external binaries) shared between
 * headless node telemetry/bounds checks and the Godot 4.7.2 Forward+ Vulkan runtime.
 */
import { TAU, Xoshiro128, cos, sin, type Vec3 } from '@sakugra/contracts';

export interface IndexedMeshData {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
}

export interface VoronoiShardState {
  index: number;
  position: Vec3;
  rotationDeg: Vec3;
  scale: Vec3;
}

function ridgedHeight(x: number, z: number, seed: number): number {
  const s = seed * 0.137;
  const n1 = 1 - Math.abs(sin(x * 0.21 + s) * cos(z * 0.17 - s * 0.7));
  const n2 = 1 - Math.abs(sin(x * 0.53 - z * 0.39 + s * 1.9));
  const ridge = n1 * n1 * 0.68 + n2 * 0.32;
  // Carve a central valley/ridge silhouette
  const ridgeSpine = Math.exp(-(x * x) / 90);
  return ridge * (0.45 + 0.75 * ridgeSpine);
}

/** Generate a mountain heightfield mesh with an optional cylindrical blasted rock bore tunnel along Z or X. */
export function generateTerrainHeightfield(opts: {
  widthM: number;
  depthM: number;
  reliefM: number;
  gridX?: number;
  gridZ?: number;
  seed?: number;
  boreTunnel?: { radiusM: number; axisZ: boolean };
}): IndexedMeshData {
  const gx = Math.max(8, opts.gridX ?? 48);
  const gz = Math.max(8, opts.gridZ ?? 48);
  const seed = opts.seed ?? 827;
  const vCount = (gx + 1) * (gz + 1);
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);

  const hAt = (wx: number, wz: number): number => {
    let h = ridgedHeight(wx, wz, seed) * opts.reliefM;
    if (opts.boreTunnel) {
      const r = opts.boreTunnel.radiusM;
      const perp = opts.boreTunnel.axisZ ? Math.abs(wx) : Math.abs(wz);
      if (perp < r * 1.45) {
        // Carve blasted rock gorge/shaft channel around y = 1.15 so camera can fly straight through!
        const t = Math.max(0, 1 - perp / (r * 1.45));
        h = h * (1 - t * 0.88) - t * 0.35;
      }
    }
    return h;
  };

  let vi = 0;
  for (let iz = 0; iz <= gz; iz++) {
    const vz = iz / gz;
    const wz = (vz - 0.5) * opts.depthM;
    for (let ix = 0; ix <= gx; ix++) {
      const vx = ix / gx;
      const wx = (vx - 0.5) * opts.widthM;
      const wy = hAt(wx, wz);
      positions[vi * 3] = wx;
      positions[vi * 3 + 1] = wy;
      positions[vi * 3 + 2] = wz;
      const eps = 0.25;
      const hx = (hAt(wx + eps, wz) - hAt(wx - eps, wz)) / (2 * eps);
      const hz = (hAt(wx, wz + eps) - hAt(wx, wz - eps)) / (2 * eps);
      const nl = Math.hypot(-hx, 1, -hz) || 1;
      normals[vi * 3] = -hx / nl;
      normals[vi * 3 + 1] = 1 / nl;
      normals[vi * 3 + 2] = -hz / nl;
      uvs[vi * 2] = vx * 8;
      uvs[vi * 2 + 1] = vz * 8;
      vi++;
    }
  }

  const indices = new Uint32Array(gx * gz * 6);
  let ii = 0;
  for (let iz = 0; iz < gz; iz++) {
    for (let ix = 0; ix < gx; ix++) {
      const a = iz * (gx + 1) + ix;
      const b = a + 1;
      const c = a + (gx + 1);
      const d = c + 1;
      indices[ii++] = a;
      indices[ii++] = c;
      indices[ii++] = b;
      indices[ii++] = b;
      indices[ii++] = c;
      indices[ii++] = d;
    }
  }
  return { positions, normals, uvs, indices };
}

/** Generate a surface-of-revolution mesh (parabolic microwave relay dish, feedhorn, bezel ring). */
export function generateLatheRevolution(
  profile: readonly (readonly [number, number])[],
  segments = 32,
): IndexedMeshData {
  const rings = profile.length;
  const cols = Math.max(6, segments);
  const vCount = rings * (cols + 1);
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);

  let vi = 0;
  for (let r = 0; r < rings; r++) {
    const [rad, y] = profile[r];
    const pPrev = profile[Math.max(0, r - 1)];
    const pNext = profile[Math.min(rings - 1, r + 1)];
    const dr = pNext[0] - pPrev[0];
    const dy = pNext[1] - pPrev[1];
    const nRad = dy;
    const nY = -dr;
    const nLen = Math.hypot(nRad, nY) || 1;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const ang = u * TAU;
      const ca = cos(ang), sa = sin(ang);
      positions[vi * 3] = rad * ca;
      positions[vi * 3 + 1] = y;
      positions[vi * 3 + 2] = rad * sa;
      normals[vi * 3] = (nRad / nLen) * ca;
      normals[vi * 3 + 1] = nY / nLen;
      normals[vi * 3 + 2] = (nRad / nLen) * sa;
      uvs[vi * 2] = u;
      uvs[vi * 2 + 1] = r / Math.max(1, rings - 1);
      vi++;
    }
  }

  const indices = new Uint32Array((rings - 1) * cols * 6);
  let ii = 0;
  for (let r = 0; r + 1 < rings; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * (cols + 1) + c;
      const b = a + 1;
      const d = a + (cols + 1);
      const e = d + 1;
      indices[ii++] = a;
      indices[ii++] = d;
      indices[ii++] = b;
      indices[ii++] = b;
      indices[ii++] = d;
      indices[ii++] = e;
    }
  }
  return { positions, normals, uvs, indices };
}

/**
 * Evaluate reversible 3D Voronoi crystal/rock shard states at `simTime`.
 * When `simTime <= triggerSimTime`, all shards remain locked in the intact lattice (`dt <= 0`).
 * When `simTime` freezes (`0.03x`) or rewinds backward (`rate < 0`), shards freeze in mid-air
 * and reassemble along the exact deterministic ballistic curve!
 */
export function evaluateVoronoiShatterShards(opts: {
  origin: Vec3;
  triggerSimTime: number;
  simTime: number;
  shardCount: number;
  impulse: number;
  seed?: number;
}): { intact: boolean; shards: VoronoiShardState[] } {
  const dt = opts.simTime - opts.triggerSimTime;
  const rng = new Xoshiro128(opts.seed ?? 14809);
  const shards: VoronoiShardState[] = [];
  const intact = dt <= 0;

  for (let i = 0; i < opts.shardCount; i++) {
    const theta = rng.nextFloat() * TAU;
    const phi = (rng.nextFloat() - 0.35) * Math.PI * 0.85;
    const speed = (0.38 + rng.nextFloat() * 0.88) * opts.impulse;
    const vx = cos(phi) * cos(theta) * speed;
    const vy = sin(phi) * speed + 1.15;
    const vz = cos(phi) * sin(theta) * speed;

    const restOffX = (rng.nextFloat() - 0.5) * 0.28;
    const restOffY = (rng.nextFloat() - 0.5) * 0.42;
    const restOffZ = (rng.nextFloat() - 0.5) * 0.28;

    const spinX = (rng.nextFloat() - 0.5) * 520;
    const spinY = (rng.nextFloat() - 0.5) * 640;
    const spinZ = (rng.nextFloat() - 0.5) * 480;

    const sx = 0.08 + rng.nextFloat() * 0.14;
    const sy = 0.06 + rng.nextFloat() * 0.18;
    const sz = 0.07 + rng.nextFloat() * 0.13;

    if (intact) {
      shards.push({
        index: i,
        position: [opts.origin[0] + restOffX, opts.origin[1] + restOffY, opts.origin[2] + restOffZ],
        rotationDeg: [0, 0, 0],
        scale: [sx, sy, sz],
      });
    } else {
      const drag = (1 - Math.exp(-dt * 1.45)) / 1.45;
      shards.push({
        index: i,
        position: [
          opts.origin[0] + restOffX + vx * drag,
          Math.max(0.06, opts.origin[1] + restOffY + vy * drag - 0.5 * 4.8 * dt * dt),
          opts.origin[2] + restOffZ + vz * drag,
        ],
        rotationDeg: [spinX * dt, spinY * dt, spinZ * dt],
        scale: [sx, sy, sz],
      });
    }
  }
  return { intact, shards };
}

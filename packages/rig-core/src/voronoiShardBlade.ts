/**
 * Stateless `renderAt(t)` 3D Voronoi Crystal Reformation & Scintillation-Free 8-Angle
 * Indexed Pixel-Art Rasterizer (Challenge #3).
 *
 * Decomposes unified 3D socketed living-light crystal weapons into `N = 64..100` exact
 * convex 3D Voronoi polyhedra via half-space plane clipping. Every shard follows a pure
 * stateless `t in [0, 1]` golden-spiral orbital vortex trajectory and welds seamlessly at
 * `t = 1` with exact coplanar faces, zero scabbards/holsters, and a single true 3D bone-socket
 * camera projection across all 8 isometric yaw angles (`0, 45, ..., 315 deg`).
 *
 * `rasterizeScintillationFreeCrystalSheet` enforces:
 *   - Strict indexed palette (`<= 16` exact colours) and binary alpha (`alpha in {0, 255}`)
 *   - Topological non-vanishing (`>= 2`-texel 4-connected cluster for every foreground shard
 *     above `0.6` texel projected radius -> `0` single-frame shard blinks)
 *   - Quantized musical/stepped facet specular glints
 *   - Exact 1px outer silhouette outline weld at `t = 1`
 *   - `composeInspection2UpPlate` (`12x..14x` nearest-neighbour cropped `2-up` QA plate)
 */
import {
  DEG2RAD,
  DIRS_8,
  DIR_YAW_DEG,
  EMISSION_KIND,
  FrameSceneBuilder,
  METRES_PER_TEXEL_96,
  OCCLUSION_GROUP,
  PART_CLASS,
  PI,
  TAU,
  TRI_FLAG,
  Xoshiro128,
  atan2,
  cameraBasis,
  clamp,
  clamp01,
  cos,
  dirIndex,
  encodePng,
  hexToRgb,
  projectPoint,
  qFromAxisAngle,
  qMul,
  qNormalize,
  qRotate,
  qSlerp,
  sin,
  smoothstep,
  standardCamera,
  toCameraDir,
  vAdd,
  vCross,
  vDot,
  vLen,
  vNormalize,
  vPerp,
  vScale,
  vSub,
  type CameraSpec,
  type Dir,
  type FrameScene,
  type Quat,
  type Vec3,
} from '@sakugra/contracts';

const IDENT_Q: Quat = [0, 0, 0, 1];
const GOLDEN_ANGLE_RAD = 2.399963229728653;

export const VORONOI_WEAPON_ARCHETYPES = [
  'shoulder_crystal_greatsword',
  'overhand_war_javelin',
  'xcross_twin_sabers',
  'orbiting_halo_flail',
] as const;

export type VoronoiWeaponArchetype = (typeof VORONOI_WEAPON_ARCHETYPES)[number];

/**
 * Default 12-colour indexed living-light crystal palette (`<= 16` exact colours total).
 * Palette index 0 in the index buffer is transparent (`rgba = [0, 0, 0, 0]`);
 * indices `1..12` map 1-to-1 to `DEFAULT_CRYSTAL_PALETTE_HEX[idx - 1]`.
 */
export const DEFAULT_CRYSTAL_PALETTE_HEX: readonly string[] = [
  '111626', // 1: 1px welded silhouette outline ink
  '1d2947', // 2: deep facet shadow / weld seam
  '294370', // 3: dark crystal refraction
  '3b649e', // 4: mid-dark crystal body
  '538ac9', // 5: primary crystal body
  '73b4e8', // 6: lit crystal facet
  '9ed5f7', // 7: bright living-light facet
  'c8edff', // 8: high crystal rim
  'f4fcff', // 9: stepped specular glint flash
  '7a5330', // 10: secondary warm core / hilt shadow
  'c79248', // 11: secondary warm crystal mid
  'ffe299', // 12: secondary warm crystal highlight
] as const;

export type VoronoiSocketBone = 'RightHand' | 'UpperChest';

export interface SocketTransform3D {
  bone: VoronoiSocketBone;
  /** World-space socket origin in metres. */
  pos: Vec3;
  /** World-space socket orientation quaternion. */
  rot: Quat;
}

export interface VoronoiShardPolyhedron {
  readonly id: number;
  readonly partGroup: number;
  /** 0 = primary azure crystal ramp, 1 = warm gold/amber accent ramp. */
  readonly materialSlot: 0 | 1;
  /** Centroid of the Voronoi cell in weapon-socket local space (metres). */
  readonly homeCentroid: Vec3;
  /** Bounding sphere radius around `homeCentroid` (metres). */
  readonly radiusM: number;
  /** Local vertex offsets relative to `homeCentroid`. */
  readonly localVertices: readonly Vec3[];
  /** Counter-clockwise triangle indices into `localVertices` (`nTris * 3`). */
  readonly triIndices: Uint16Array;
  /** Outward unit face normal per triangle (`nTris * 3`). */
  readonly triNormals: Float64Array;
  /** Deterministic orbital shatter parameters at `t = 0`. */
  readonly orbitOffsetLocal: Vec3;
  readonly swirlAxisLocal: Vec3;
  readonly swirlAngleRad: number;
  readonly tumbleQuat: Quat;
}

export interface VoronoiEvalOptions {
  /** Optional override for the 3D bone-socket world transform (single transform used for all 8 angles). */
  socketTransform?: Partial<SocketTransform3D>;
}

export interface VoronoiShardWorldState {
  readonly id: number;
  readonly partGroup: number;
  readonly materialSlot: 0 | 1;
  readonly centerWorld: Vec3;
  readonly rotationWorld: Quat;
  readonly radiusM: number;
}

export interface VoronoiWeaponPoseAtTime {
  readonly t: number;
  readonly isWelded: boolean;
  readonly socket: SocketTransform3D;
  readonly shardCount: number;
  readonly shardStates: readonly VoronoiShardWorldState[];
  /** Concatenated world-space triangle vertex positions (`totalVertices * 3`). */
  readonly positions: Float64Array;
  /** Concatenated world-space unit vertex normals (`totalVertices * 3`). */
  readonly normals: Float64Array;
  /** Concatenated triangle vertex indices (`totalTriangles * 3`). */
  readonly indices: Uint32Array;
  /** Shard ID (`0..shardCount-1`) owning each triangle (`totalTriangles`). */
  readonly triShardIds: Uint16Array;
  /** Material slot (`0 | 1`) per triangle (`totalTriangles`). */
  readonly triMaterialSlots: Uint8Array;
  /** Build a `FrameScene` packet from this exact 3D weapon state. */
  toFrameScene(frameIndex?: number, tMs?: number): FrameScene;
}

export interface VoronoiWeaponCreateOptions {
  archetype?: VoronoiWeaponArchetype;
  /** Number of 3D convex Voronoi shards (`64..100`, default `76`). */
  shardCount?: number;
  /** Deterministic uint32 seed for Voronoi site jitter & orbital phases. */
  seed?: number;
  /** Overall weapon scale factor (default `1.0`). */
  scale?: number;
  /** Default 3D bone-socket world transform. */
  defaultSocket?: Partial<SocketTransform3D>;
}

export interface VoronoiCrystalWeaponRig {
  readonly archetype: VoronoiWeaponArchetype;
  readonly socketBone: VoronoiSocketBone;
  readonly defaultSocket: SocketTransform3D;
  readonly shardCount: number;
  readonly shards: readonly VoronoiShardPolyhedron[];
  /** Pure O(1) stateless evaluation of all 3D Voronoi crystal polyhedra at `t in [0, 1]`. */
  renderAt(t: number, opts?: VoronoiEvalOptions): VoronoiWeaponPoseAtTime;
}

// ---------------------------------------------------------------------------
// Exact 3D Convex Polyhedron Half-Space Voronoi Clipper
// ---------------------------------------------------------------------------

type ConvexFaceList = Vec3[][];

function makeConvexPrism(
  baseA: Vec3,
  tipB: Vec3,
  radiusA: [number, number],
  radiusB: [number, number],
  sides: number,
  twistRad = 0,
): ConvexFaceList {
  const axis = vSub(tipB, baseA);
  const len = vLen(axis);
  const uUp = len > 1e-9 ? vScale(axis, 1 / len) : ([0, 1, 0] as Vec3);
  const uRight = vPerp(uUp);
  const uFwd = vNormalize(vCross(uRight, uUp), [0, 0, 1]);

  const ringA: Vec3[] = [];
  const ringB: Vec3[] = [];
  for (let k = 0; k < sides; k++) {
    const ang = (TAU * k) / sides + twistRad;
    const c = cos(ang);
    const s = sin(ang);
    ringA.push(
      vAdd(baseA, vAdd(vScale(uRight, c * radiusA[0]), vScale(uFwd, s * radiusA[1]))),
    );
    ringB.push(
      vAdd(tipB, vAdd(vScale(uRight, c * radiusB[0]), vScale(uFwd, s * radiusB[1]))),
    );
  }

  const faces: ConvexFaceList = [];
  // Side quads (CCW seen from outside: uRight x uFwd = -uUp? Wait: uFwd = uRight x uUp => (uRight, uFwd, -uUp) or check outward normal!).
  const center = vScale(vAdd(baseA, tipB), 0.5);
  const orientFaceOutward = (poly: Vec3[]): Vec3[] => {
    if (poly.length < 3) return poly;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const p of poly) {
      cx += p[0] / poly.length;
      cy += p[1] / poly.length;
      cz += p[2] / poly.length;
    }
    const n = vCross(vSub(poly[1], poly[0]), vSub(poly[2], poly[0]));
    if (vDot(n, [cx - center[0], cy - center[1], cz - center[2]]) < 0) {
      return [...poly].reverse();
    }
    return poly;
  };

  const degenerateA = radiusA[0] < 1e-5 && radiusA[1] < 1e-5;
  const degenerateB = radiusB[0] < 1e-5 && radiusB[1] < 1e-5;

  if (!degenerateA) {
    faces.push(orientFaceOutward([...ringA]));
  }
  if (!degenerateB) {
    faces.push(orientFaceOutward([...ringB]));
  }
  for (let k = 0; k < sides; k++) {
    const next = (k + 1) % sides;
    if (degenerateA) {
      faces.push(orientFaceOutward([baseA, ringB[k], ringB[next]]));
    } else if (degenerateB) {
      faces.push(orientFaceOutward([ringA[k], ringA[next], tipB]));
    } else {
      faces.push(orientFaceOutward([ringA[k], ringA[next], ringB[next], ringB[k]]));
    }
  }
  return faces;
}

function dedupePolygon(pts: Vec3[], eps = 1e-7): Vec3[] {
  const out: Vec3[] = [];
  for (const p of pts) {
    if (out.length === 0 || vLen(vSub(p, out[out.length - 1])) > eps) {
      out.push(p);
    }
  }
  if (out.length > 1 && vLen(vSub(out[0], out[out.length - 1])) <= eps) {
    out.pop();
  }
  return out;
}

/**
 * Clips a closed 3D convex polyhedron (`faces`) against the half-space `dot(p, planeNormal) <= planeOffset`,
 * where `planeNormal` is a unit outward normal. Adds the exact planar cap polygon on the cut plane.
 */
function clipConvexPolyhedronByHalfSpace(
  faces: ConvexFaceList,
  planeNormal: Vec3,
  planeOffset: number,
): ConvexFaceList {
  const EPS = 1e-8;
  const nextFaces: ConvexFaceList = [];
  const capCandidates: Vec3[] = [];

  for (const face of faces) {
    const n = face.length;
    if (n < 3) continue;
    const clipped: Vec3[] = [];
    for (let i = 0; i < n; i++) {
      const a = face[i];
      const b = face[(i + 1) % n];
      const da = vDot(a, planeNormal) - planeOffset;
      const db = vDot(b, planeNormal) - planeOffset;
      const aIn = da <= EPS;
      const bIn = db <= EPS;
      if (aIn) {
        clipped.push(a);
        if (Math.abs(da) <= 1e-6) capCandidates.push(a);
      }
      if ((da < -EPS && db > EPS) || (da > EPS && db < -EPS)) {
        const denom = db - da;
        if (Math.abs(denom) > 1e-14) {
          const frac = clamp01(-da / denom);
          const hit: Vec3 = [
            a[0] + (b[0] - a[0]) * frac,
            a[1] + (b[1] - a[1]) * frac,
            a[2] + (b[2] - a[2]) * frac,
          ];
          clipped.push(hit);
          capCandidates.push(hit);
        }
      }
    }
    const clean = dedupePolygon(clipped);
    if (clean.length >= 3) {
      nextFaces.push(clean);
    }
  }

  if (nextFaces.length === 0) return [];

  // Deduplicate cap vertices and build the CCW cap face with outward normal +planeNormal.
  const uniqueCap: Vec3[] = [];
  for (const p of capCandidates) {
    let dup = false;
    for (const q of uniqueCap) {
      if (vLen(vSub(p, q)) <= 1e-6) {
        dup = true;
        break;
      }
    }
    if (!dup) uniqueCap.push(p);
  }

  if (uniqueCap.length >= 3) {
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const p of uniqueCap) {
      cx += p[0] / uniqueCap.length;
      cy += p[1] / uniqueCap.length;
      cz += p[2] / uniqueCap.length;
    }
    const center: Vec3 = [cx, cy, cz];
    const uAxis = vPerp(planeNormal);
    const vAxis = vNormalize(vCross(planeNormal, uAxis), [0, 1, 0]);
    const keyed = uniqueCap.map((p) => {
      const rel = vSub(p, center);
      return { p, ang: atan2(vDot(rel, vAxis), vDot(rel, uAxis)) };
    });
    keyed.sort((a, b) => a.ang - b.ang);
    const capPoly = dedupePolygon(keyed.map((k) => k.p));
    if (capPoly.length >= 3) {
      nextFaces.push(capPoly);
    }
  }

  return nextFaces;
}

interface WeaponConvexPartSpec {
  partGroup: number;
  materialSlot: 0 | 1;
  baseA: Vec3;
  tipB: Vec3;
  radiusA: [number, number];
  radiusB: [number, number];
  sides: number;
  twistRad?: number;
  shardShare: number;
}

function defaultSocketForArchetype(archetype: VoronoiWeaponArchetype, scale: number): SocketTransform3D {
  if (archetype === 'shoulder_crystal_greatsword') {
    // Diagonal shoulder-rest poise: 3D pitch + roll tilt ensures distinct wide silhouette from all 8 yaws.
    const rot = qNormalize(
      qMul(qFromAxisAngle([0, 0, 1], -24 * DEG2RAD), qFromAxisAngle([1, 0, 0], 22 * DEG2RAD)),
    );
    return { bone: 'RightHand', pos: [0.05 * scale, 0.86 * scale, 0.04 * scale], rot };
  }
  if (archetype === 'overhand_war_javelin') {
    const rot = qNormalize(
      qMul(qFromAxisAngle([1, 0, 0], 54 * DEG2RAD), qFromAxisAngle([0, 0, 1], -20 * DEG2RAD)),
    );
    return { bone: 'RightHand', pos: [0.04 * scale, 1.06 * scale, 0.02 * scale], rot };
  }
  if (archetype === 'xcross_twin_sabers') {
    const rot = qNormalize(
      qMul(qFromAxisAngle([1, 0, 0], 16 * DEG2RAD), qFromAxisAngle([0, 1, 0], 18 * DEG2RAD)),
    );
    return { bone: 'RightHand', pos: [0, 1.02 * scale, 0.08 * scale], rot };
  }
  // orbiting_halo_flail
  const rot = qNormalize(
    qMul(qFromAxisAngle([1, 0, 0], 18 * DEG2RAD), qFromAxisAngle([0, 0, 1], 14 * DEG2RAD)),
  );
  return { bone: 'UpperChest', pos: [0, 1.08 * scale, -0.04 * scale], rot };
}

function buildWeaponConvexParts(archetype: VoronoiWeaponArchetype, s: number): WeaponConvexPartSpec[] {
  if (archetype === 'shoulder_crystal_greatsword') {
    return [
      // Tapered diamond-cross-section crystal blade + pointed tip + flared guard + grip/pommel
      {
        partGroup: 0,
        materialSlot: 0,
        baseA: [0, -0.02 * s, 0],
        tipB: [0, 0.62 * s, 0],
        radiusA: [0.082 * s, 0.042 * s],
        radiusB: [0.068 * s, 0.034 * s],
        sides: 4,
        shardShare: 0.56,
      },
      {
        partGroup: 1,
        materialSlot: 0,
        baseA: [0, 0.60 * s, 0],
        tipB: [0, 0.88 * s, 0],
        radiusA: [0.070 * s, 0.035 * s],
        radiusB: [0.012 * s, 0.010 * s],
        sides: 4,
        shardShare: 0.20,
      },
      {
        partGroup: 2,
        materialSlot: 1,
        baseA: [-0.16 * s, -0.01 * s, 0],
        tipB: [0.16 * s, -0.01 * s, 0],
        radiusA: [0.024 * s, 0.028 * s],
        radiusB: [0.024 * s, 0.028 * s],
        sides: 6,
        shardShare: 0.14,
      },
      {
        partGroup: 3,
        materialSlot: 1,
        baseA: [0, -0.24 * s, 0],
        tipB: [0, 0.0 * s, 0],
        radiusA: [0.032 * s, 0.032 * s],
        radiusB: [0.024 * s, 0.024 * s],
        sides: 6,
        shardShare: 0.10,
      },
    ];
  }

  if (archetype === 'overhand_war_javelin') {
    return [
      // Broad 6-facet living-light spearhead + crystal shaft + diamond counterweight spike
      {
        partGroup: 0,
        materialSlot: 0,
        baseA: [0, 0.22 * s, 0],
        tipB: [0, 0.66 * s, 0],
        radiusA: [0.066 * s, 0.044 * s],
        radiusB: [0.012 * s, 0.012 * s],
        sides: 6,
        shardShare: 0.42,
      },
      {
        partGroup: 1,
        materialSlot: 1,
        baseA: [0, -0.44 * s, 0],
        tipB: [0, 0.24 * s, 0],
        radiusA: [0.025 * s, 0.025 * s],
        radiusB: [0.027 * s, 0.027 * s],
        sides: 6,
        shardShare: 0.42,
      },
      {
        partGroup: 2,
        materialSlot: 0,
        baseA: [0, -0.62 * s, 0],
        tipB: [0, -0.42 * s, 0],
        radiusA: [0.012 * s, 0.012 * s],
        radiusB: [0.042 * s, 0.042 * s],
        sides: 4,
        shardShare: 0.16,
      },
    ];
  }

  if (archetype === 'xcross_twin_sabers') {
    // Intersecting X-cross twin crystal sabers (azure right saber + warm gold left saber)
    return [
      {
        partGroup: 0,
        materialSlot: 0,
        baseA: [-0.34 * s, -0.38 * s, 0.02 * s],
        tipB: [0.38 * s, 0.44 * s, -0.02 * s],
        radiusA: [0.036 * s, 0.026 * s],
        radiusB: [0.018 * s, 0.016 * s],
        sides: 5,
        shardShare: 0.50,
      },
      {
        partGroup: 1,
        materialSlot: 1,
        baseA: [0.34 * s, -0.38 * s, -0.02 * s],
        tipB: [-0.38 * s, 0.44 * s, 0.02 * s],
        radiusA: [0.036 * s, 0.026 * s],
        radiusB: [0.018 * s, 0.016 * s],
        sides: 5,
        shardShare: 0.50,
      },
    ];
  }

  // orbiting_halo_flail: 6-segment 3D tilted crystal halo crown + tether spire + faceted flail star
  const haloSegs: WeaponConvexPartSpec[] = [];
  const haloR = 0.28 * s;
  const ringSides = 6;
  for (let k = 0; k < ringSides; k++) {
    const a0 = (TAU * k) / ringSides;
    const a1 = (TAU * (k + 1)) / ringSides;
    const p0: Vec3 = [haloR * cos(a0), 0.18 * s + 0.09 * s * sin(a0), haloR * sin(a0) * 0.72];
    const p1: Vec3 = [haloR * cos(a1), 0.18 * s + 0.09 * s * sin(a1), haloR * sin(a1) * 0.72];
    // Overlap endpoints slightly so the welded halo ring forms a watertight connected crystal loop.
    const dir = vSub(p1, p0);
    haloSegs.push({
      partGroup: k,
      materialSlot: (k % 2 === 0 ? 0 : 1) as 0 | 1,
      baseA: vAdd(p0, vScale(dir, -0.08)),
      tipB: vAdd(p1, vScale(dir, 0.08)),
      radiusA: [0.034 * s, 0.030 * s],
      radiusB: [0.034 * s, 0.030 * s],
      sides: 5,
      shardShare: 0.09,
    });
  }
  const topAnchor: Vec3 = [haloR * cos(0), 0.18 * s, 0];
  const flailCenter: Vec3 = [0.10 * s, -0.30 * s, 0.12 * s];
  haloSegs.push(
    {
      partGroup: 6,
      materialSlot: 1,
      baseA: topAnchor,
      tipB: flailCenter,
      radiusA: [0.024 * s, 0.024 * s],
      radiusB: [0.026 * s, 0.026 * s],
      sides: 4,
      shardShare: 0.18,
    },
    {
      partGroup: 7,
      materialSlot: 0,
      baseA: [flailCenter[0], flailCenter[1] - 0.13 * s, flailCenter[2]],
      tipB: [flailCenter[0], flailCenter[1] + 0.13 * s, flailCenter[2]],
      radiusA: [0.095 * s, 0.095 * s],
      radiusB: [0.095 * s, 0.095 * s],
      sides: 6,
      twistRad: 0.35,
      shardShare: 0.28,
    },
  );
  return haloSegs;
}

function allocateShardCounts(parts: readonly WeaponConvexPartSpec[], totalShards: number): number[] {
  const sumShare = parts.reduce((acc, p) => acc + p.shardShare, 0);
  const counts = parts.map((p) => Math.max(2, Math.floor((totalShards * p.shardShare) / sumShare)));
  let diff = totalShards - counts.reduce((a, b) => a + b, 0);
  let idx = 0;
  while (diff > 0) {
    counts[idx % counts.length]++;
    idx++;
    diff--;
  }
  while (diff < 0) {
    const cIdx = idx % counts.length;
    if (counts[cIdx] > 2) {
      counts[cIdx]--;
      diff++;
    }
    idx++;
  }
  return counts;
}

function triangulateConvexPolyhedron(
  faces: ConvexFaceList,
): { centroid: Vec3; radiusM: number; localVertices: Vec3[]; triIndices: Uint16Array; triNormals: Float64Array } {
  const uniqueVerts: Vec3[] = [];
  const findOrAddVert = (p: Vec3): number => {
    for (let i = 0; i < uniqueVerts.length; i++) {
      if (vLen(vSub(p, uniqueVerts[i])) <= 1e-6) return i;
    }
    uniqueVerts.push(p);
    return uniqueVerts.length - 1;
  };

  const tris: number[] = [];
  const normals: number[] = [];

  for (const face of faces) {
    if (face.length < 3) continue;
    const n = vNormalize(vCross(vSub(face[1], face[0]), vSub(face[2], face[0])), [0, 1, 0]);
    const i0 = findOrAddVert(face[0]);
    for (let k = 1; k + 1 < face.length; k++) {
      const i1 = findOrAddVert(face[k]);
      const i2 = findOrAddVert(face[k + 1]);
      if (i0 === i1 || i1 === i2 || i0 === i2) continue;
      tris.push(i0, i1, i2);
      normals.push(n[0], n[1], n[2]);
    }
  }

  let cx = 0;
  let cy = 0;
  let cz = 0;
  const nv = Math.max(1, uniqueVerts.length);
  for (const v of uniqueVerts) {
    cx += v[0] / nv;
    cy += v[1] / nv;
    cz += v[2] / nv;
  }
  const centroid: Vec3 = [cx, cy, cz];
  let maxR = 0.012;
  const localVertices = uniqueVerts.map((v) => {
    const rel = vSub(v, centroid);
    const d = vLen(rel);
    if (d > maxR) maxR = d;
    return rel;
  });

  return {
    centroid,
    radiusM: maxR,
    localVertices,
    triIndices: Uint16Array.from(tris),
    triNormals: Float64Array.from(normals),
  };
}

/**
 * Create a deterministic `N = 64..100` convex 3D Voronoi crystal weapon rig with pure
 * stateless `renderAt(t)` orbital shatter-and-reformation (`t in [0, 1]`).
 */
export function createVoronoiCrystalWeapon(opts: VoronoiWeaponCreateOptions = {}): VoronoiCrystalWeaponRig {
  const archetype = opts.archetype ?? 'shoulder_crystal_greatsword';
  const shardCount = Math.round(clamp(opts.shardCount ?? 76, 64, 100));
  const scale = opts.scale ?? 1.0;
  const seed = (opts.seed ?? 0x51a7d301) >>> 0;
  const rng = new Xoshiro128(seed);

  const baseDefaultSocket = defaultSocketForArchetype(archetype, scale);
  const defaultSocket: SocketTransform3D = {
    bone: opts.defaultSocket?.bone ?? baseDefaultSocket.bone,
    pos: opts.defaultSocket?.pos ? [...opts.defaultSocket.pos] : baseDefaultSocket.pos,
    rot: opts.defaultSocket?.rot ? qNormalize(opts.defaultSocket.rot) : baseDefaultSocket.rot,
  };

  const parts = buildWeaponConvexParts(archetype, scale);
  const partCounts = allocateShardCounts(parts, shardCount);
  const shards: VoronoiShardPolyhedron[] = [];

  for (let pi = 0; pi < parts.length; pi++) {
    const part = parts[pi];
    const count = partCounts[pi];
    const hull = makeConvexPrism(
      part.baseA,
      part.tipB,
      part.radiusA,
      part.radiusB,
      part.sides,
      part.twistRad ?? 0,
    );

    const axis = vSub(part.tipB, part.baseA);
    const axisLen = vLen(axis);
    const uUp = axisLen > 1e-9 ? vScale(axis, 1 / axisLen) : ([0, 1, 0] as Vec3);
    const uRight = vPerp(uUp);
    const uFwd = vNormalize(vCross(uRight, uUp), [0, 0, 1]);

    // Generate `count` interior 3D Voronoi seed sites stratified along the part axis + golden angle.
    const sites: Vec3[] = [];
    for (let k = 0; k < count; k++) {
      const sAxial = clamp((k + 0.5 + rng.range(-0.22, 0.22)) / count, 0.08, 0.92);
      const rx = (part.radiusA[0] + (part.radiusB[0] - part.radiusA[0]) * sAxial) * 0.52;
      const rz = (part.radiusA[1] + (part.radiusB[1] - part.radiusA[1]) * sAxial) * 0.52;
      const phi = k * GOLDEN_ANGLE_RAD + rng.range(-0.18, 0.18);
      const radFrac = 0.28 + 0.55 * rng.nextFloat();
      const center = vAdd(part.baseA, vScale(axis, sAxial));
      sites.push(
        vAdd(
          center,
          vAdd(vScale(uRight, cos(phi) * rx * radFrac), vScale(uFwd, sin(phi) * rz * radFrac)),
        ),
      );
    }

    for (let i = 0; i < count; i++) {
      let cell = hull;
      const si = sites[i];
      for (let j = 0; j < count; j++) {
        if (i === j) continue;
        const sj = sites[j];
        const diff = vSub(sj, si);
        const dist = vLen(diff);
        if (dist < 1e-9) continue;
        const n = vScale(diff, 1 / dist);
        const mid = vScale(vAdd(si, sj), 0.5);
        cell = clipConvexPolyhedronByHalfSpace(cell, n, vDot(mid, n));
        if (cell.length === 0) break;
      }

      const tri = triangulateConvexPolyhedron(cell.length >= 4 ? cell : hull);
      const globalIdx = shards.length;

      // Golden-spiral 3D orbital scatter layout keeps shattered shards well-separated across all 8 yaws
      // and strictly inside the 96x96 / 160x160 cell margins.
      const fracGlobal = (globalIdx + 0.5) / shardCount;
      const azim = globalIdx * GOLDEN_ANGLE_RAD;
      const radialShell = (0.24 + 0.24 * ((globalIdx * 7) % 11) / 10) * scale;
      const axialSpread = (fracGlobal - 0.5) * 0.62 * scale;
      const orbitOffsetLocal: Vec3 = [
        cos(azim) * radialShell,
        axialSpread * 0.45,
        sin(azim) * radialShell,
      ];
      const swirlAxisLocal = vNormalize(
        [0.18 * cos(azim * 0.5), 1.0, 0.18 * sin(azim * 0.5)],
        [0, 1, 0],
      );
      const swirlAngleRad = (1.35 + 0.75 * rng.nextFloat()) * (globalIdx % 2 === 0 ? 1 : -1);
      const tumbleAxis = vNormalize(
        [rng.range(-1, 1), rng.range(-1, 1), rng.range(-1, 1)],
        [1, 0, 0],
      );
      const tumbleQuat = qFromAxisAngle(tumbleAxis, rng.range(0.9, 2.5));

      shards.push({
        id: globalIdx,
        partGroup: part.partGroup,
        materialSlot: part.materialSlot,
        homeCentroid: tri.centroid,
        radiusM: tri.radiusM,
        localVertices: tri.localVertices,
        triIndices: tri.triIndices,
        triNormals: tri.triNormals,
        orbitOffsetLocal,
        swirlAxisLocal,
        swirlAngleRad,
        tumbleQuat,
      });
    }
  }

  let totalVerts = 0;
  let totalTris = 0;
  for (const sh of shards) {
    totalVerts += sh.localVertices.length;
    totalTris += sh.triIndices.length / 3;
  }

  const renderAt = (t: number, evalOpts: VoronoiEvalOptions = {}): VoronoiWeaponPoseAtTime => {
    const u = clamp01(t);
    const isWelded = u >= 1 - 1e-9;
    const socket: SocketTransform3D = {
      bone: evalOpts.socketTransform?.bone ?? defaultSocket.bone,
      pos: evalOpts.socketTransform?.pos ? [...evalOpts.socketTransform.pos] : defaultSocket.pos,
      rot: evalOpts.socketTransform?.rot ? qNormalize(evalOpts.socketTransform.rot) : defaultSocket.rot,
    };

    // Smooth C2 reformation curve locking cleanly to exact 0 at t = 1.
    const ease = isWelded ? 1 : smoothstep(0, 1, u);
    const scatter = isWelded ? 0 : (1 - ease) * (1 - 0.35 * ease);

    const positions = new Float64Array(totalVerts * 3);
    const normals = new Float64Array(totalVerts * 3);
    const indices = new Uint32Array(totalTris * 3);
    const triShardIds = new Uint16Array(totalTris);
    const triMaterialSlots = new Uint8Array(totalTris);
    const shardStates: VoronoiShardWorldState[] = new Array(shards.length);

    let vCursor = 0;
    let tCursor = 0;

    for (let si = 0; si < shards.length; si++) {
      const sh = shards[si];
      let localCenter: Vec3;
      let localRot: Quat;

      if (isWelded) {
        localCenter = sh.homeCentroid;
        localRot = IDENT_Q;
      } else {
        const swirlQ = qFromAxisAngle(sh.swirlAxisLocal, sh.swirlAngleRad * scatter);
        const displaced = vAdd(sh.homeCentroid, vScale(sh.orbitOffsetLocal, scatter));
        localCenter = qRotate(swirlQ, displaced);
        localRot = qSlerp(sh.tumbleQuat, IDENT_Q, smoothstep(0, 1, ease));
      }

      const centerWorld = vAdd(socket.pos, qRotate(socket.rot, localCenter));
      const rotationWorld = qNormalize(qMul(socket.rot, localRot));
      shardStates[si] = {
        id: sh.id,
        partGroup: sh.partGroup,
        materialSlot: sh.materialSlot,
        centerWorld,
        rotationWorld,
        radiusM: sh.radiusM,
      };

      const vBase = vCursor;
      // Compute smooth per-vertex average normal on the convex shard for vertex buffer consumers,
      // while facet triangles also carry exact crystal face normals.
      const lv = sh.localVertices;
      for (let vi = 0; vi < lv.length; vi++) {
        const wp = vAdd(centerWorld, qRotate(rotationWorld, lv[vi]));
        const wn = qRotate(rotationWorld, vNormalize(lv[vi], [0, 1, 0]));
        const o = vCursor * 3;
        positions[o] = wp[0];
        positions[o + 1] = wp[1];
        positions[o + 2] = wp[2];
        normals[o] = wn[0];
        normals[o + 1] = wn[1];
        normals[o + 2] = wn[2];
        vCursor++;
      }

      const nShTris = sh.triIndices.length / 3;
      for (let ti = 0; ti < nShTris; ti++) {
        const to = tCursor * 3;
        indices[to] = vBase + sh.triIndices[ti * 3];
        indices[to + 1] = vBase + sh.triIndices[ti * 3 + 1];
        indices[to + 2] = vBase + sh.triIndices[ti * 3 + 2];
        triShardIds[tCursor] = sh.id;
        triMaterialSlots[tCursor] = sh.materialSlot;
        tCursor++;
      }
    }

    return {
      t: u,
      isWelded,
      socket,
      shardCount: shards.length,
      shardStates,
      positions,
      normals,
      indices,
      triShardIds,
      triMaterialSlots,
      toFrameScene(frameIndex = 0, tMs = Math.round(u * 1000)): FrameScene {
        const b = new FrameSceneBuilder(frameIndex, tMs);
        for (let vi = 0; vi < totalVerts; vi++) {
          const o = vi * 3;
          b.vertex(
            [positions[o], positions[o + 1], positions[o + 2]],
            [normals[o], normals[o + 1], normals[o + 2]],
          );
        }
        for (let ti = 0; ti < totalTris; ti++) {
          const to = ti * 3;
          b.triangle(indices[to], indices[to + 1], indices[to + 2], {
            partId: 100 + triMaterialSlots[ti],
            occlusionGroup: OCCLUSION_GROUP.weapon,
            materialId: triMaterialSlots[ti],
            layerPriority: 8,
            partClass: PART_CLASS.weapon,
            flags: TRI_FLAG.emissive,
          });
        }
        b.emission(EMISSION_KIND.point_glow, socket.pos, socket.pos, 2, 4, 0.9, 0);
        return b.finish();
      },
    };
  };

  return {
    archetype,
    socketBone: defaultSocket.bone,
    defaultSocket,
    shardCount: shards.length,
    shards,
    renderAt,
  };
}

// ---------------------------------------------------------------------------
// Scintillation-Free 8-Angle Indexed Pixel-Art Rasterizer
// ---------------------------------------------------------------------------

export interface CrystalRasterOptions {
  /** Cell resolution (`96` or `160`, default `96`). */
  cellSize?: 96 | 160;
  /** Optional custom `CameraSpec` override. */
  camera?: CameraSpec;
  /** Indexed hex palette (`<= 15` opaque hex colours; index 0 is transparent -> `<= 16` total states). */
  paletteHex?: readonly string[];
  /** Minimum projected shard radius (texels) above which foreground shards enforce `>= 2` connected texels (default `0.6`). */
  minNonVanishingRadiusPx?: number;
  /** Discrete musical beat subdivisions for quantized specular glint stepping (default `8`). */
  glintBeats?: number;
  /** Optional socket override passed through to `rig.renderAt(t)`. */
  socketTransform?: Partial<SocketTransform3D>;
}

export interface ShardProjectionTelemetry {
  readonly shardId: number;
  readonly cxPx: number;
  readonly cyPx: number;
  readonly depthPx: number;
  readonly projectedRadiusPx: number;
  readonly foreground: boolean;
  readonly renderedPixelCount: number;
  readonly maxConnectedClusterPx: number;
}

export interface CrystalCellRender {
  readonly width: number;
  readonly height: number;
  readonly t: number;
  readonly dir: Dir;
  readonly yawDeg: number;
  readonly isWelded: boolean;
  /** Indexed pixel buffer (`0` = transparent, `1..paletteHex.length` = exact palette entry). */
  readonly indices: Uint8Array;
  /** Exact RGBA8 buffer (`alpha in {0, 255}`, zero semi-transparent fringe). */
  readonly rgba: Uint8Array;
  /** Shard ID per pixel (`-1` for transparent or outer outline pixels). */
  readonly shardIdMap: Int16Array;
  readonly shardTelemetry: readonly ShardProjectionTelemetry[];
}

export interface CrystalSheetRasterOptions extends CrystalRasterOptions {
  /** Number of animation frames across `t in [0, 1]` (default `24`). */
  frames?: number;
  /** Number of final welded settle-hold frames at `t = 1` (default `4` per Restraint Law). */
  settleHoldFrames?: number;
}

export interface CrystalSheetRenderResult {
  readonly cellSize: 96 | 160;
  readonly columns: number;
  readonly rows: 8;
  readonly width: number;
  readonly height: number;
  readonly paletteHex: readonly string[];
  readonly frameTimes: readonly number[];
  readonly rgba: Uint8Array;
  readonly indices: Uint8Array;
  /** Grid of `[row][col]` individual cell renders (`8 x columns`). */
  readonly cells: readonly (readonly CrystalCellRender[])[];
  encodePng(): Uint8Array;
}

function quantizeFacetPaletteIndex(
  camNormal: Vec3,
  materialSlot: 0 | 1,
  t: number,
  glintBeats: number,
  isWelded: boolean,
  paletteCount: number,
): number {
  // Stepped key light from upper-left-front in camera space + musical quantized phase rotation.
  const beatStep = isWelded ? glintBeats : Math.floor(clamp01(t) * glintBeats);
  const glintPhase = (beatStep / Math.max(1, glintBeats)) * 0.55;
  const lx = -0.42 + 0.16 * cos(glintPhase * TAU);
  const ly = 0.56;
  const lz = 0.71;
  const lLen = Math.sqrt(lx * lx + ly * ly + lz * lz);
  const ndotl = clamp01((camNormal[0] * lx + camNormal[1] * ly + camNormal[2] * lz) / lLen * 0.55 + 0.45);

  // Half-vector specular flash (viewer is +Z = [0, 0, 1] in camera space).
  const hx = lx / lLen;
  const hy = ly / lLen;
  const hz = lz / lLen + 1.0;
  const hLen = Math.sqrt(hx * hx + hy * hy + hz * hz);
  const ndoth = clamp01((camNormal[0] * hx + camNormal[1] * hy + camNormal[2] * hz) / hLen);

  if (materialSlot === 1 && paletteCount >= 12) {
    if (ndoth >= 0.94) return 9; // crisp white-ice glint flash
    if (ndotl >= 0.72) return 12;
    if (ndotl >= 0.44) return 11;
    return 10;
  }

  // Stepped 6-band azure living-light crystal ramp (indices 3..9).
  let idx: number;
  if (ndoth >= 0.93) idx = 9;
  else if (ndotl >= 0.82) idx = 8;
  else if (ndotl >= 0.66) idx = 7;
  else if (ndotl >= 0.50) idx = 6;
  else if (ndotl >= 0.34) idx = 5;
  else if (ndotl >= 0.20) idx = 4;
  else idx = 3;
  return Math.min(paletteCount, idx);
}

/** Compute largest 4-connected pixel cluster size for `targetShardId` in `shardIdMap`. */
function largest4ConnectedShardCluster(
  shardIdMap: Int16Array,
  w: number,
  h: number,
  targetShardId: number,
  pixels: readonly number[],
): number {
  if (pixels.length <= 1) return pixels.length;
  const visited = new Uint8Array(pixels.length);
  const indexMap = new Map<number, number>();
  for (let i = 0; i < pixels.length; i++) indexMap.set(pixels[i], i);

  let best = 0;
  const queue: number[] = [];
  for (let i = 0; i < pixels.length; i++) {
    if (visited[i]) continue;
    visited[i] = 1;
    queue.length = 0;
    queue.push(pixels[i]);
    let count = 0;
    while (queue.length > 0) {
      const p = queue.pop()!;
      count++;
      const px = p % w;
      const py = (p - px) / w;
      const nbrs = [
        px > 0 ? p - 1 : -1,
        px + 1 < w ? p + 1 : -1,
        py > 0 ? p - w : -1,
        py + 1 < h ? p + w : -1,
      ];
      for (const nb of nbrs) {
        if (nb < 0 || shardIdMap[nb] !== targetShardId) continue;
        const ni = indexMap.get(nb);
        if (ni !== undefined && !visited[ni]) {
          visited[ni] = 1;
          queue.push(nb);
        }
      }
    }
    if (count > best) best = count;
  }
  return best;
}

/** Draw a deterministic integer 4-connected Bresenham bridge between two cell points. */
function bridgeWeldedSilhouetteGap(
  indices: Uint8Array,
  shardIdMap: Int16Array,
  w: number,
  h: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  fillPaletteIdx: number,
): void {
  let x = ax;
  let y = ay;
  const dx = Math.abs(bx - ax);
  const dy = Math.abs(by - ay);
  const sx = ax < bx ? 1 : -1;
  const sy = ay < by ? 1 : -1;
  let err = dx - dy;
  for (let guard = 0; guard < w + h; guard++) {
    if (x >= 2 && x < w - 2 && y >= 2 && y < h - 2) {
      const o = y * w + x;
      if (indices[o] === 0) {
        indices[o] = fillPaletteIdx;
        shardIdMap[o] = 0;
      }
    }
    if (x === bx && y === by) break;
    const e2 = err * 2;
    if (e2 > -dy) {
      err -= dy;
      x += sx;
    } else if (e2 < dx) {
      err += dx;
      y += sy;
    }
  }
}

/** Ensure that at `t = 1` the welded crystal weapon interior is 1 single 4-connected component before 1px outlining. */
function enforceWeldedSingleInteriorComponent(
  indices: Uint8Array,
  shardIdMap: Int16Array,
  w: number,
  h: number,
  bridgePaletteIdx: number,
): void {
  for (let iter = 0; iter < 16; iter++) {
    const labels = new Int32Array(w * h).fill(-1);
    const comps: number[][] = [];
    const queue: number[] = [];
    for (let p = 0; p < w * h; p++) {
      if (indices[p] === 0 || labels[p] >= 0) continue;
      const cid = comps.length;
      const members: number[] = [];
      labels[p] = cid;
      queue.length = 0;
      queue.push(p);
      while (queue.length > 0) {
        const cur = queue.pop()!;
        members.push(cur);
        const cx = cur % w;
        const cy = (cur - cx) / w;
        const nbrs = [
          cx > 0 ? cur - 1 : -1,
          cx + 1 < w ? cur + 1 : -1,
          cy > 0 ? cur - w : -1,
          cy + 1 < h ? cur + w : -1,
        ];
        for (const nb of nbrs) {
          if (nb >= 0 && indices[nb] > 0 && labels[nb] < 0) {
            labels[nb] = cid;
            queue.push(nb);
          }
        }
      }
      comps.push(members);
    }
    if (comps.length <= 1) return;

    // Connect smallest component to its nearest neighbour component via a 1px glowing crystal bridge.
    let smallIdx = 0;
    for (let i = 1; i < comps.length; i++) {
      if (comps[i].length < comps[smallIdx].length) smallIdx = i;
    }
    let bestA = comps[smallIdx][0];
    let bestB = comps[smallIdx === 0 ? 1 : 0][0];
    let bestD2 = Infinity;
    for (const pa of comps[smallIdx]) {
      const ax = pa % w;
      const ay = (pa - ax) / w;
      for (let j = 0; j < comps.length; j++) {
        if (j === smallIdx) continue;
        for (const pb of comps[j]) {
          const bx = pb % w;
          const by = (pb - bx) / w;
          const d2 = (ax - bx) * (ax - bx) + (ay - by) * (ay - by);
          if (d2 < bestD2) {
            bestD2 = d2;
            bestA = pa;
            bestB = pb;
          }
        }
      }
    }
    bridgeWeldedSilhouetteGap(
      indices,
      shardIdMap,
      w,
      h,
      bestA % w,
      Math.floor(bestA / w),
      bestB % w,
      Math.floor(bestB / w),
      bridgePaletteIdx,
    );
  }
}

/**
 * Deterministically rasterizes one `(t, dir)` cell of a `VoronoiCrystalWeaponRig` with strict
 * indexed palette colours, `alpha in {0, 255}`, topological non-vanishing shard clusters, and
 * a clean 1px outer silhouette outline weld at `t = 1`.
 */
export function rasterizeScintillationFreeCrystalCell(
  rig: VoronoiCrystalWeaponRig,
  t: number,
  dir: Dir | number,
  opts: CrystalRasterOptions = {},
): CrystalCellRender {
  const cellSize = opts.cellSize ?? 96;
  const cam = opts.camera ?? standardCamera(cellSize, cellSize, METRES_PER_TEXEL_96);
  const paletteHex = opts.paletteHex ?? DEFAULT_CRYSTAL_PALETTE_HEX;
  if (paletteHex.length < 3 || paletteHex.length > 15) {
    throw new Error(`rasterizeScintillationFreeCrystalCell: paletteHex must have 3..15 opaque colours (<= 16 total with transparent)`);
  }
  const rgbLut = paletteHex.map((h) => hexToRgb(h));
  const minRadiusPx = opts.minNonVanishingRadiusPx ?? 0.6;
  const glintBeats = opts.glintBeats ?? 8;

  const dIdx = dirIndex(dir);
  const dirName = DIRS_8[dIdx];
  const yawDeg = DIR_YAW_DEG[dIdx];
  const basis = cameraBasis(cam, dIdx);

  const pose = rig.renderAt(t, { socketTransform: opts.socketTransform });
  const w = cam.cell_w;
  const h = cam.cell_h;
  const npix = w * h;

  const zBuf = new Float64Array(npix).fill(-Infinity);
  const indices = new Uint8Array(npix);
  const shardIdMap = new Int16Array(npix).fill(-1);

  // Project all vertices once through the single 3D camera basis.
  const nVerts = pose.positions.length / 3;
  const projVerts = new Float64Array(nVerts * 3);
  const tmpProj = [0, 0, 0];
  for (let vi = 0; vi < nVerts; vi++) {
    const o = vi * 3;
    projectPoint(
      cam,
      basis,
      [pose.positions[o], pose.positions[o + 1], pose.positions[o + 2]],
      tmpProj,
    );
    projVerts[o] = tmpProj[0];
    projVerts[o + 1] = tmpProj[1];
    projVerts[o + 2] = tmpProj[2];
  }

  // Per-shard projected centroid, depth, 2D radius, and primary palette tone.
  const shardCx = new Float64Array(rig.shardCount);
  const shardCy = new Float64Array(rig.shardCount);
  const shardCz = new Float64Array(rig.shardCount);
  const shardRadPx = new Float64Array(rig.shardCount);
  const shardPrimaryPal = new Uint8Array(rig.shardCount);
  const shardSecondaryPal = new Uint8Array(rig.shardCount);

  let vOffset = 0;
  for (let si = 0; si < rig.shardCount; si++) {
    const sh = rig.shards[si];
    const st = pose.shardStates[si];
    projectPoint(cam, basis, st.centerWorld, tmpProj);
    const cx = tmpProj[0];
    const cy = tmpProj[1];
    const cz = tmpProj[2];
    shardCx[si] = cx;
    shardCy[si] = cy;
    shardCz[si] = cz;

    let maxR2 = 0;
    const lvCount = sh.localVertices.length;
    for (let k = 0; k < lvCount; k++) {
      const po = (vOffset + k) * 3;
      const dx = projVerts[po] - cx;
      const dy = projVerts[po + 1] - cy;
      const r2 = dx * dx + dy * dy;
      if (r2 > maxR2) maxR2 = r2;
    }
    shardRadPx[si] = Math.sqrt(maxR2);
    vOffset += lvCount;

    // Representative outward camera-space facet normal for deterministic non-vanishing fallback cluster.
    const repWorldN = qRotate(
      st.rotationWorld,
      [sh.triNormals[0], sh.triNormals[1], sh.triNormals[2]],
    );
    const repCamN = toCameraDir(basis, repWorldN);
    const pHi = quantizeFacetPaletteIndex(
      [Math.abs(repCamN[0]) * -0.3, Math.abs(repCamN[1]), Math.max(0.35, Math.abs(repCamN[2]))],
      sh.materialSlot,
      pose.t,
      glintBeats,
      pose.isWelded,
      paletteHex.length,
    );
    shardPrimaryPal[si] = pHi;
    shardSecondaryPal[si] = Math.max(2, pHi - 2);
  }

  // Pass 1: Exact Z-buffered triangle rasterization across all convex crystal facets.
  const nTris = pose.indices.length / 3;
  for (let ti = 0; ti < nTris; ti++) {
    const i0 = pose.indices[ti * 3] * 3;
    const i1 = pose.indices[ti * 3 + 1] * 3;
    const i2 = pose.indices[ti * 3 + 2] * 3;
    const x0 = projVerts[i0];
    const y0 = projVerts[i0 + 1];
    const z0 = projVerts[i0 + 2];
    const x1 = projVerts[i1];
    const y1 = projVerts[i1 + 1];
    const z1 = projVerts[i1 + 2];
    const x2 = projVerts[i2];
    const y2 = projVerts[i2 + 1];
    const z2 = projVerts[i2 + 2];

    // Screen-space signed area (remember +y is down in texel space; front-facing CCW in world has negative 2D cross).
    const area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (Math.abs(area2) < 1e-8) continue;
    // Back-face cull convex polyhedron back facets (`area2 > 0` in +X right, +Y down screen space).
    if (area2 > 0) continue;

    // Compute exact world facet normal from triangle edges.
    const p0: Vec3 = [pose.positions[i0], pose.positions[i0 + 1], pose.positions[i0 + 2]];
    const p1: Vec3 = [pose.positions[i1], pose.positions[i1 + 1], pose.positions[i1 + 2]];
    const p2: Vec3 = [pose.positions[i2], pose.positions[i2 + 1], pose.positions[i2 + 2]];
    // When welded at t = 1, blend facet normal slightly with smooth socket-outward normal to suppress internal Voronoi seam noise.
    let worldN = vNormalize(vCross(vSub(p1, p0), vSub(p2, p0)), [0, 0, 1]);
    if (pose.isWelded) {
      const triCenter = vScale(vAdd(vAdd(p0, p1), p2), 1 / 3);
      const radialOut = vNormalize(vSub(triCenter, pose.socket.pos), worldN);
      // Quantize welded normal onto 8 discrete crystal bevel directions for clean razor-edged facets.
      const blended = vNormalize(vAdd(vScale(worldN, 0.35), vScale(radialOut, 0.65)), worldN);
      worldN = vNormalize(
        [
          Math.round(blended[0] * 3) / 3,
          Math.round(blended[1] * 3) / 3,
          Math.round(blended[2] * 3) / 3,
        ],
        blended,
      );
    }
    const camN = toCameraDir(basis, worldN);
    const palIdx = quantizeFacetPaletteIndex(
      camN,
      pose.triMaterialSlots[ti] as 0 | 1,
      pose.t,
      glintBeats,
      pose.isWelded,
      paletteHex.length,
    );

    const minX = Math.max(2, Math.floor(Math.min(x0, x1, x2)));
    const maxX = Math.min(w - 3, Math.floor(Math.max(x0, x1, x2)));
    const minY = Math.max(2, Math.floor(Math.min(y0, y1, y2)));
    const maxY = Math.min(h - 3, Math.floor(Math.max(y0, y1, y2)));
    const invArea = 1 / area2;
    const shId = pose.triShardIds[ti];

    for (let py = minY; py <= maxY; py++) {
      const sy = py + 0.5;
      for (let px = minX; px <= maxX; px++) {
        const sx = px + 0.5;
        const w0 = ((x2 - x1) * (sy - y1) - (y2 - y1) * (sx - x1)) * invArea;
        const w1 = ((x0 - x2) * (sy - y2) - (y0 - y2) * (sx - x2)) * invArea;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
        const z = w0 * z0 + w1 * z1 + w2 * z2;
        const po = py * w + px;
        if (z > zBuf[po] + 1e-6 || (Math.abs(z - zBuf[po]) <= 1e-6 && shId < shardIdMap[po])) {
          zBuf[po] = z;
          indices[po] = palIdx;
          shardIdMap[po] = shId;
        }
      }
    }
  }

  // Pass 2: Topological Non-Vanishing Kernel!
  // Process shards from back-to-front or front-to-back? Front-to-back (`cz` descending) so true foreground
  // shards claim their >= 2-texel 4-connected cluster first, and any shard buried behind a nearer shard is
  // properly classified as occluded background rather than foreground.
  const shardOrder = Array.from({ length: rig.shardCount }, (_, i) => i).sort(
    (a, b) => shardCz[b] - shardCz[a] || a - b,
  );

  const shardPixels: number[][] = Array.from({ length: rig.shardCount }, () => []);
  for (let p = 0; p < npix; p++) {
    const sid = shardIdMap[p];
    if (sid >= 0) shardPixels[sid].push(p);
  }

  const isForegroundShard = new Uint8Array(rig.shardCount);
  const lockedClusterPx = new Uint8Array(npix);
  const depthOcclusionEps = 0.85; // texels (~2.2 cm)

  const lockExistingCluster = (si: number, pixels: readonly number[]): boolean => {
    for (const p of pixels) {
      const px = p % w;
      const py = (p - px) / w;
      const nbrs = [
        px > 0 ? p - 1 : -1,
        px + 1 < w ? p + 1 : -1,
        py > 0 ? p - w : -1,
        py + 1 < h ? p + w : -1,
      ];
      for (const nb of nbrs) {
        if (nb >= 0 && shardIdMap[nb] === si) {
          lockedClusterPx[p] = 1;
          lockedClusterPx[nb] = 1;
          return true;
        }
      }
    }
    return false;
  };

  for (const si of shardOrder) {
    if (shardRadPx[si] <= minRadiusPx) continue;
    if (lockExistingCluster(si, shardPixels[si])) {
      isForegroundShard[si] = 1;
      continue;
    }

    const cx = shardCx[si];
    const cy = shardCy[si];
    const cz = shardCz[si];
    const ax = Math.round(clamp(Math.floor(cx), 2, w - 3));
    const ay = Math.round(clamp(Math.floor(cy), 2, h - 3));

    // Candidate anchor positions within 1 texel of projected shard centroid.
    const fx = cx - (ax + 0.5);
    const fy = cy - (ay + 0.5);
    const sx = fx >= 0 ? 1 : -1;
    const sy = fy >= 0 ? 1 : -1;
    const anchorCandidates: [number, number][] = [
      [ax, ay],
      [clamp(ax + sx, 2, w - 3), ay],
      [ax, clamp(ay + sy, 2, h - 3)],
      [clamp(ax - sx, 2, w - 3), ay],
      [ax, clamp(ay - sy, 2, h - 3)],
    ];

    let chosenAnchor = -1;
    let chosenPartner = -1;
    for (const [candX, candY] of anchorCandidates) {
      const ap = candY * w + candX;
      if (lockedClusterPx[ap]) continue;
      if (shardIdMap[ap] !== si && zBuf[ap] > cz + depthOcclusionEps) continue;

      const partnerDirs: [number, number][] =
        Math.abs(fx) >= Math.abs(fy)
          ? [
              [clamp(candX + sx, 2, w - 3), candY],
              [candX, clamp(candY + sy, 2, h - 3)],
              [clamp(candX - sx, 2, w - 3), candY],
              [candX, clamp(candY - sy, 2, h - 3)],
            ]
          : [
              [candX, clamp(candY + sy, 2, h - 3)],
              [clamp(candX + sx, 2, w - 3), candY],
              [candX, clamp(candY - sy, 2, h - 3)],
              [clamp(candX - sx, 2, w - 3), candY],
            ];
      for (const [bx, by] of partnerDirs) {
        const bp = by * w + bx;
        if (bp === ap || lockedClusterPx[bp]) continue;
        if (shardIdMap[bp] === si || zBuf[bp] <= cz + depthOcclusionEps) {
          chosenAnchor = ap;
          chosenPartner = bp;
          break;
        }
      }
      if (chosenAnchor >= 0 && chosenPartner >= 0) break;
    }

    if (chosenAnchor < 0 || chosenPartner < 0) {
      // Genuinely occluded behind nearer locked foreground shards.
      isForegroundShard[si] = 0;
      continue;
    }

    isForegroundShard[si] = 1;
    const writePixel = (pos: number, pal: number): void => {
      const prevOwner = shardIdMap[pos];
      if (prevOwner === si) {
        lockedClusterPx[pos] = 1;
        return;
      }
      if (prevOwner >= 0) {
        const arr = shardPixels[prevOwner];
        const idx = arr.indexOf(pos);
        if (idx >= 0) arr.splice(idx, 1);
      }
      shardIdMap[pos] = si;
      zBuf[pos] = Math.max(zBuf[pos], cz);
      indices[pos] = pal;
      shardPixels[si].push(pos);
      lockedClusterPx[pos] = 1;
    };

    writePixel(chosenAnchor, shardPrimaryPal[si]);
    writePixel(chosenPartner, shardSecondaryPal[si]);
  }

  // Pass 3: Welded 1px Silhouette Outline at t = 1!
  if (pose.isWelded) {
    // Guarantee the welded weapon interior has 0 sub-pixel gaps before wrapping in the 1px outer outline.
    enforceWeldedSingleInteriorComponent(indices, shardIdMap, w, h, Math.min(paletteHex.length, 5));

    const interiorMask = new Uint8Array(npix);
    for (let p = 0; p < npix; p++) {
      if (indices[p] > 0) interiorMask[p] = 1;
    }
    for (let py = 1; py < h - 1; py++) {
      for (let px = 1; px < w - 1; px++) {
        const p = py * w + px;
        if (interiorMask[p]) continue;
        if (
          interiorMask[p - 1] ||
          interiorMask[p + 1] ||
          interiorMask[p - w] ||
          interiorMask[p + w]
        ) {
          indices[p] = 1; // Exact 1px outer silhouette outline ink
        }
      }
    }
  }

  // Pass 4: Materialize RGBA8 buffer (`alpha in {0, 255}`, exact palette RGBs) and final shard telemetry.
  const rgba = new Uint8Array(npix * 4);
  for (let p = 0; p < npix; p++) {
    const pal = indices[p];
    if (pal === 0) continue;
    const rgb = rgbLut[pal - 1];
    const o = p * 4;
    rgba[o] = rgb[0];
    rgba[o + 1] = rgb[1];
    rgba[o + 2] = rgb[2];
    rgba[o + 3] = 255;
  }

  const shardTelemetry: ShardProjectionTelemetry[] = [];
  for (let si = 0; si < rig.shardCount; si++) {
    const pxList = shardPixels[si];
    const cluster = largest4ConnectedShardCluster(shardIdMap, w, h, si, pxList);
    shardTelemetry.push({
      shardId: si,
      cxPx: shardCx[si],
      cyPx: shardCy[si],
      depthPx: shardCz[si],
      projectedRadiusPx: shardRadPx[si],
      foreground: isForegroundShard[si] === 1 || cluster >= 2,
      renderedPixelCount: pxList.length,
      maxConnectedClusterPx: cluster,
    });
  }

  return {
    width: w,
    height: h,
    t: pose.t,
    dir: dirName,
    yawDeg,
    isWelded: pose.isWelded,
    indices,
    rgba,
    shardIdMap,
    shardTelemetry,
  };
}

/**
 * Rasterizes a full 8-direction (`0, 45, ..., 315 deg`) x `frames` sprite sheet for a
 * `VoronoiCrystalWeaponRig` across `t in [0, 1]`, ending with crisp welded settle frames at `t = 1`.
 */
export function rasterizeScintillationFreeCrystalSheet(
  rig: VoronoiCrystalWeaponRig,
  opts: CrystalSheetRasterOptions = {},
): CrystalSheetRenderResult {
  const cellSize = opts.cellSize ?? 96;
  const columns = Math.max(2, Math.floor(opts.frames ?? 24));
  const settleHold = Math.min(columns - 1, Math.max(1, Math.floor(opts.settleHoldFrames ?? 4)));
  const activeRampFrames = Math.max(1, columns - settleHold);
  const paletteHex = [...(opts.paletteHex ?? DEFAULT_CRYSTAL_PALETTE_HEX)];

  const frameTimes: number[] = [];
  for (let col = 0; col < columns; col++) {
    frameTimes.push(col >= activeRampFrames ? 1.0 : col / activeRampFrames);
  }

  const rows = 8 as const;
  const sheetW = columns * cellSize;
  const sheetH = rows * cellSize;
  const rgba = new Uint8Array(sheetW * sheetH * 4);
  const indices = new Uint8Array(sheetW * sheetH);
  const cells: CrystalCellRender[][] = [];

  for (let row = 0; row < rows; row++) {
    const rowCells: CrystalCellRender[] = [];
    for (let col = 0; col < columns; col++) {
      const cell = rasterizeScintillationFreeCrystalCell(rig, frameTimes[col], row, {
        ...opts,
        cellSize,
        paletteHex,
      });
      rowCells.push(cell);

      // Blit cell into full sheet buffer.
      for (let cy = 0; cy < cellSize; cy++) {
        const dstPixelBase = (row * cellSize + cy) * sheetW + col * cellSize;
        const srcPixelBase = cy * cellSize;
        indices.set(cell.indices.subarray(srcPixelBase, srcPixelBase + cellSize), dstPixelBase);
        rgba.set(
          cell.rgba.subarray(srcPixelBase * 4, (srcPixelBase + cellSize) * 4),
          dstPixelBase * 4,
        );
      }
    }
    cells.push(rowCells);
  }

  return {
    cellSize,
    columns,
    rows,
    width: sheetW,
    height: sheetH,
    paletteHex,
    frameTimes,
    rgba,
    indices,
    cells,
    encodePng(): Uint8Array {
      return encodePng(sheetW, sheetH, rgba);
    },
  };
}

export interface CrystalSheetAuditReport {
  /** Number of pixels whose alpha is neither `0` nor `255`. */
  alphaViolations: number;
  /** Number of opaque pixels whose RGB is outside the exact palette, or distinct palette count > 16. */
  paletteViolations: number;
  /** Distinct opaque RGB colours present in the sheet (`<= 16`). */
  distinctOpaqueColors: number;
  /** Foreground shards with `projectedRadiusPx > 0.6` that rendered `< 2` connected texels. */
  subTwoTexelForegroundShards: number;
  /** Connected opaque components at frame `f-1` that vanished completely at frame `f` without merging or moving nearby. */
  singleFrameComponentDisappearances: number;
  /** Welded `t = 1` cells failing the single-component + 1px outer silhouette outline check. */
  weldedBladeViolations: number;
}

function extract8ConnectedComponents(
  indices: Uint8Array,
  w: number,
  h: number,
): { cx: number; cy: number; pixels: number[] }[] {
  const seen = new Uint8Array(w * h);
  const out: { cx: number; cy: number; pixels: number[] }[] = [];
  const queue: number[] = [];
  for (let p = 0; p < w * h; p++) {
    if (indices[p] === 0 || seen[p]) continue;
    seen[p] = 1;
    queue.length = 0;
    queue.push(p);
    const pixels: number[] = [];
    let sx = 0;
    let sy = 0;
    while (queue.length > 0) {
      const cur = queue.pop()!;
      pixels.push(cur);
      const x = cur % w;
      const y = (cur - x) / w;
      sx += x;
      sy += y;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const nb = ny * w + nx;
          if (indices[nb] > 0 && !seen[nb]) {
            seen[nb] = 1;
            queue.push(nb);
          }
        }
      }
    }
    out.push({ cx: sx / pixels.length, cy: sy / pixels.length, pixels });
  }
  return out;
}

/**
 * Full Challenge #3 falsifier auditor: checks palette/alpha compliance, foreground shard
 * non-vanishing (`>= 2` connected texels), connected-component continuity across all frames,
 * and 1px welded blade silhouette integrity at `t = 1`.
 */
export function auditCrystalSheetScintillation(sheet: CrystalSheetRenderResult): CrystalSheetAuditReport {
  const allowedRgb = new Set<number>();
  for (const hex of sheet.paletteHex) {
    const [r, g, b] = hexToRgb(hex);
    allowedRgb.add((r << 16) | (g << 8) | b);
  }

  let alphaViolations = 0;
  let paletteViolations = 0;
  const seenOpaque = new Set<number>();

  const totalPx = sheet.width * sheet.height;
  for (let i = 0; i < totalPx; i++) {
    const o = i * 4;
    const r = sheet.rgba[o];
    const g = sheet.rgba[o + 1];
    const b = sheet.rgba[o + 2];
    const a = sheet.rgba[o + 3];
    if (a !== 0 && a !== 255) {
      alphaViolations++;
    } else if (a === 0) {
      if (r !== 0 || g !== 0 || b !== 0) paletteViolations++;
    } else {
      const key = (r << 16) | (g << 8) | b;
      seenOpaque.add(key);
      if (!allowedRgb.has(key)) paletteViolations++;
    }
  }
  if (seenOpaque.size > 16) {
    paletteViolations += seenOpaque.size - 16;
  }

  let subTwoTexelForegroundShards = 0;
  let singleFrameComponentDisappearances = 0;
  let weldedBladeViolations = 0;
  const cs = sheet.cellSize;

  for (let row = 0; row < sheet.rows; row++) {
    const rowComps = sheet.cells[row].map((cell) => extract8ConnectedComponents(cell.indices, cs, cs));

    for (let col = 0; col < sheet.columns; col++) {
      const cell = sheet.cells[row][col];
      for (const st of cell.shardTelemetry) {
        if (st.foreground && st.projectedRadiusPx > 0.6 && st.maxConnectedClusterPx < 2) {
          subTwoTexelForegroundShards++;
        }
      }

      // Check connected-component temporal persistence: every component at col-1 must match/merge into
      // an active opaque pixel within its per-frame travel radius at col (no 1-frame vanish-and-reappear!).
      if (col > 0 && col + 1 < sheet.columns) {
        const prevComps = rowComps[col - 1];
        const maxStepPx = cs === 160 ? 9 : 6;
        for (const comp of prevComps) {
          let matched = false;
          const cx = Math.round(comp.cx);
          const cy = Math.round(comp.cy);
          for (let dy = -maxStepPx; dy <= maxStepPx && !matched; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= cs) continue;
            for (let dx = -maxStepPx; dx <= maxStepPx; dx++) {
              const nx = cx + dx;
              if (nx < 0 || nx >= cs) continue;
              if (cell.indices[ny * cs + nx] > 0) {
                matched = true;
                break;
              }
            }
          }
          if (!matched) singleFrameComponentDisappearances++;
        }
      }

      if (cell.isWelded) {
        const comps = rowComps[col];
        if (comps.length !== 1) {
          weldedBladeViolations++;
        }
        // Verify every interior fill pixel (indices > 1) never touches transparent space directly (4-enclosed by 1px outline),
        // and every outline pixel (indices === 1) touches at least one interior fill pixel (strictly 1px thick, zero bloated 2px ring).
        let outlineCount = 0;
        let fillCount = 0;
        for (let py = 1; py < cs - 1; py++) {
          for (let px = 1; px < cs - 1; px++) {
            const p = py * cs + px;
            const v = cell.indices[p];
            if (v > 1) {
              fillCount++;
              if (
                cell.indices[p - 1] === 0 ||
                cell.indices[p + 1] === 0 ||
                cell.indices[p - cs] === 0 ||
                cell.indices[p + cs] === 0
              ) {
                weldedBladeViolations++;
              }
            } else if (v === 1) {
              outlineCount++;
              const touchesFill =
                cell.indices[p - 1] > 1 ||
                cell.indices[p + 1] > 1 ||
                cell.indices[p - cs] > 1 ||
                cell.indices[p + cs] > 1;
              if (!touchesFill) {
                weldedBladeViolations++;
              }
            }
          }
        }
        if (outlineCount === 0 || fillCount === 0) weldedBladeViolations++;
      }
    }
  }

  return {
    alphaViolations,
    paletteViolations,
    distinctOpaqueColors: seenOpaque.size,
    subTwoTexelForegroundShards,
    singleFrameComponentDisappearances,
    weldedBladeViolations,
  };
}

// ---------------------------------------------------------------------------
// 12x-14x Cropped 2-Up QA Inspection Plate Generator
// ---------------------------------------------------------------------------

export interface Inspection2UpOptions {
  leftCell: { width: number; height: number; rgba: Uint8Array };
  rightCell: { width: number; height: number; rgba: Uint8Array };
  /** Integer nearest-neighbour blow-up magnification (`12..14`, default `12`). */
  scale?: 12 | 13 | 14;
  /** Padding in source texels around the union bounding box before cropping (default `3`). */
  cropPadPx?: number;
  /** Divider & outer frame width in output pixels (default `8`). */
  borderPx?: number;
  /** Dark slate inspection floor RGBA background (default `[20, 19, 17, 255]`). */
  backgroundRgba?: readonly [number, number, number, number];
  /** Divider RGBA accent (default `[46, 52, 64, 255]`). */
  dividerRgba?: readonly [number, number, number, number];
}

export interface Inspection2UpPlate {
  readonly width: number;
  readonly height: number;
  readonly scale: 12 | 13 | 14;
  /** Cropped source region `[minX, minY, maxX, maxY]` inclusive. */
  readonly cropBox: [number, number, number, number];
  readonly rgba: Uint8Array;
  readonly pngBytes: Uint8Array;
}

/**
 * Generates a `12x..14x` exact nearest-neighbour cropped `2-up` QA inspection plate
 * (e.g., comparing shattered orbital crystal shards vs the welded `t = 1` blade, or two yaws).
 */
export function composeInspection2UpPlate(opts: Inspection2UpOptions): Inspection2UpPlate {
  const { leftCell, rightCell } = opts;
  if (leftCell.width !== rightCell.width || leftCell.height !== rightCell.height) {
    throw new Error('composeInspection2UpPlate: leftCell and rightCell must share dimensions');
  }
  const rawScale = opts.scale ?? 12;
  if (rawScale !== 12 && rawScale !== 13 && rawScale !== 14) {
    throw new Error('composeInspection2UpPlate: scale must be 12, 13, or 14');
  }
  const scale = rawScale;
  const w = leftCell.width;
  const h = leftCell.height;
  const pad = Math.max(1, Math.floor(opts.cropPadPx ?? 3));
  const border = Math.max(2, Math.floor(opts.borderPx ?? 8));
  const bg = opts.backgroundRgba ?? [20, 19, 17, 255];
  const div = opts.dividerRgba ?? [46, 52, 64, 255];

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  for (const cell of [leftCell, rightCell]) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (cell.rgba[(y * w + x) * 4 + 3] > 0) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }
  }
  if (maxX < minX) {
    minX = 0;
    minY = 0;
    maxX = Math.min(w - 1, 31);
    maxY = Math.min(h - 1, 31);
  } else {
    minX = Math.max(0, minX - pad);
    minY = Math.max(0, minY - pad);
    maxX = Math.min(w - 1, maxX + pad);
    maxY = Math.min(h - 1, maxY + pad);
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  const panelW = cropW * scale;
  const panelH = cropH * scale;
  const outW = border * 3 + panelW * 2;
  const outH = border * 2 + panelH;
  const outRgba = new Uint8Array(outW * outH * 4);

  // Fill frame/divider colour everywhere, then paint panel backgrounds + nearest-neighbour texels.
  for (let i = 0; i < outW * outH; i++) {
    const o = i * 4;
    outRgba[o] = div[0];
    outRgba[o + 1] = div[1];
    outRgba[o + 2] = div[2];
    outRgba[o + 3] = div[3];
  }

  const blitPanel = (cell: { width: number; height: number; rgba: Uint8Array }, originX: number, originY: number): void => {
    for (let cy = 0; cy < cropH; cy++) {
      const sy = minY + cy;
      for (let cx = 0; cx < cropW; cx++) {
        const sx = minX + cx;
        const so = (sy * w + sx) * 4;
        const sa = cell.rgba[so + 3];
        const r = sa > 0 ? cell.rgba[so] : bg[0];
        const g = sa > 0 ? cell.rgba[so + 1] : bg[1];
        const b = sa > 0 ? cell.rgba[so + 2] : bg[2];
        const a = sa > 0 ? 255 : bg[3];

        const baseX = originX + cx * scale;
        const baseY = originY + cy * scale;
        for (let dy = 0; dy < scale; dy++) {
          const rowBase = (baseY + dy) * outW + baseX;
          for (let dx = 0; dx < scale; dx++) {
            const doff = (rowBase + dx) * 4;
            outRgba[doff] = r;
            outRgba[doff + 1] = g;
            outRgba[doff + 2] = b;
            outRgba[doff + 3] = a;
          }
        }
      }
    }
  };

  blitPanel(leftCell, border, border);
  blitPanel(rightCell, border * 2 + panelW, border);

  return {
    width: outW,
    height: outH,
    scale,
    cropBox: [minX, minY, maxX, maxY],
    rgba: outRgba,
    pngBytes: encodePng(outW, outH, outRgba),
  };
}

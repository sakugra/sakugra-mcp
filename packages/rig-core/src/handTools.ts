/**
 * Atelier hand tools: a true 3D pinch socket on the hero hand and three welded tool meshes
 * (brass ruling pen, risograph squeegee, engraved burin) that ride it.
 *
 * Socket frame. `computeHandPinchSocket` anchors at the midpoint of the thumb tip and the index
 * tip (`tail[3]`, `tail[6]`). The tool axis (+Y of the tool) runs from the index knuckle
 * (`head[4]`) through that midpoint, so a held tool points past the fingertips. Roll comes from
 * column 2 of the wrist rotation (the palm normal), projected off the axis; a pen or swatter
 * capture can refine it toward a measured in-plane direction. `rot` maps tool-local
 * (+X right, +Y forward, +Z up) to the hand frame.
 *
 * Meshes. Every builder returns welded positions, fresh area-weighted normals, CCW-outward
 * triangles and a per-vertex part id (`TOOL_PART`). Tool-local units are hero-hand units (the
 * rest hand is about 1 unit from wrist to middle tip). `placeToolMesh` moves a tool onto a
 * socket; after any skinning or placement call `recomputeMeshVertexNormals` so lighting always
 * reads the current frame's surface. Everything is plain typed arrays and contracts detMath.
 */
import { TAU, cos, qFromAxisAngle, qMul, qRotate, sin, vAdd, vCross, vDot, vNormalize, vScale, vSub, type Quat, type Vec3 } from '@sakugra/contracts';
import { hairTufts, type ClothPiece } from '@sakugra/cloth-sim';
import { buildRestHandBoneSegs, handBoneWorld, mirrorQuat, type HandMeshData, type HandPose, type HandSeg, type Handedness } from './heroHand.ts';
import { qFromBasis } from './mathx.ts';

/** Per-vertex part ids of the tool meshes (`accent` is the working edge every cartridge paints in its accent). */
export const TOOL_PART = { body: 1, accent: 2, trim: 3, rubber_b: 5 } as const;

export interface HandPinchSocket {
  origin: Vec3;
  /** Tool forward (+Y of the tool), unit. */
  axis: Vec3;
  /** Tool +X, unit. */
  right: Vec3;
  /** Tool +Z (roll reference), unit. */
  up: Vec3;
  /** Tool-local to hand frame. */
  rot: Quat;
  /** Distance between the thumb tip and the index tip, hand units. */
  pinchGap: number;
}

export interface PinchSocketOptions {
  /** Measured in-plane direction (hand frame) the roll is refined toward, e.g. a tracked pen tilt. */
  inPlaneRefineDir?: Vec3;
  /** 0 keeps the palm-normal roll, 1 takes the refine direction fully. Default 0.5. */
  refineWeight?: number;
}

const ortho = (v: Vec3, n: Vec3): Vec3 => vSub(v, vScale(n, vDot(v, n)));

/** The pinch socket of a posed hand (see the module comment). */
export function computeHandPinchSocket(segs: readonly HandSeg[], pose: readonly Quat[], opts: PinchSocketOptions = {}): HandPinchSocket {
  const { rot, head, tail } = handBoneWorld(segs, pose);
  const origin = vScale(vAdd(tail[3], tail[6]), 0.5);
  const axis = vNormalize(vSub(origin, head[4]), [0, 1, 0]);
  const palm = qRotate(rot[0], [0, 0, 1]);
  let up = ortho(palm, axis);
  // Palm normal along the axis (degenerate): fall back to the wrist's own +X.
  if (vDot(up, up) < 1e-12) up = ortho(qRotate(rot[0], [1, 0, 0]), axis);
  up = vNormalize(up, [0, 0, 1]);
  const ref = opts.inPlaneRefineDir;
  if (ref) {
    const r = ortho(ref, axis);
    if (vDot(r, r) > 1e-12) {
      const w = Math.max(0, Math.min(1, opts.refineWeight ?? 0.5));
      const blended = vAdd(vScale(up, 1 - w), vScale(vNormalize(r), w));
      if (vDot(blended, blended) > 1e-12) up = vNormalize(blended);
    }
  }
  const right = vNormalize(vCross(axis, up));
  up = vCross(right, axis);
  const d = vSub(tail[3], tail[6]);
  return { origin, axis, right, up, rot: qFromBasis(right, axis, up), pinchGap: Math.sqrt(vDot(d, d)) };
}

/**
 * A precision-grip pose: index curl and thumb opposition (flexion, adduction, distal flexion)
 * chosen by a coarse grid plus coordinate descent so the thumb and index tips close to `gap`
 * (hand units); the other fingers rest at a relaxed curl. Deterministic; right mirrors left.
 */
export function handPinchPose(handedness: Handedness = 'left', opts: { gap?: number; relax?: number } = {}): HandPose {
  const segs = buildRestHandBoneSegs('left');
  const relax = opts.relax ?? 0.4;
  const gap = opts.gap ?? 0.03;
  const X: Vec3 = [1, 0, 0];
  const make = (p: readonly number[]): Quat[] => {
    const [ci, tx, tz, tf] = p;
    const pose: Quat[] = [[0, 0, 0, 1]];
    for (let f = 0; f < 5; f++) for (let s = 0; s < 3; s++) {
      const w = s === 0 ? 0.52 : s === 1 ? 0.78 : 0.56;
      if (f === 0) pose.push(s === 0 ? qMul(qFromAxisAngle(X, tx), qFromAxisAngle([0, 0, 1], tz)) : qFromAxisAngle(X, tf * w));
      else pose.push(qFromAxisAngle(X, (f === 1 ? ci : relax + 0.12 * f) * w));
    }
    return pose;
  };
  const cost = (p: readonly number[]): number => {
    const { tail } = handBoneWorld(segs, make(p));
    const d = vSub(tail[3], tail[6]);
    return Math.abs(Math.sqrt(vDot(d, d)) - gap) + 0.01 * (p[0] + p[1] + Math.abs(p[2]) + p[3]);
  };
  const lo = [0, 0, -1.2, 0], hi = [1.8, 1.6, 0.4, 1.6];
  let best = [0.9, 0.6, -0.4, 0.6];
  let bc = cost(best);
  const steps = 6;
  for (let a = 0; a <= steps; a++) for (let b = 0; b <= steps; b++) for (let c = 0; c <= steps; c++) for (let d = 0; d <= steps; d++) {
    const p = [a, b, c, d].map((k, i) => lo[i] + ((hi[i] - lo[i]) * k) / steps);
    const v = cost(p);
    if (v < bc) {
      bc = v;
      best = p;
    }
  }
  for (let h = 0.12; h > 1e-4; h *= 0.5) {
    let moved = true;
    while (moved) {
      moved = false;
      for (let i = 0; i < 4; i++) for (const sgn of [1, -1]) {
        const p = best.slice();
        p[i] = Math.max(lo[i], Math.min(hi[i], p[i] + sgn * h));
        const v = cost(p);
        if (v < bc - 1e-12) {
          bc = v;
          best = p;
          moved = true;
        }
      }
    }
  }
  const pose = make(best);
  return handedness === 'right' ? pose.map(mirrorQuat) : pose;
}

// ------------------------------------------------------------------ meshes

export interface ToolMesh {
  name: string;
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  /** One `TOOL_PART` id per vertex. */
  partIds: Uint8Array;
  /** Working tip and its direction / face normal, tool-local. */
  tip: Vec3;
  tipDir: Vec3;
  tipNormal: Vec3;
}

/** Area-weighted vertex normals of an indexed triangle mesh, written into `outNormals` when given. */
export function recomputeMeshVertexNormals(positions: ArrayLike<number>, indices: ArrayLike<number>, outNormals: Float32Array = new Float32Array(positions.length)): Float32Array {
  const n = outNormals;
  n.fill(0);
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
    const l = Math.sqrt(n[v] * n[v] + n[v + 1] * n[v + 1] + n[v + 2] * n[v + 2]) || 1;
    n[v] /= l;
    n[v + 1] /= l;
    n[v + 2] /= l;
  }
  return n;
}

/** Fresh normals for skinned hero-hand positions (`poseHandMesh` output). */
export function recomputeHandNormals(skinned: Float32Array, mesh: Pick<HandMeshData, 'indices'>, outNormals?: Float32Array): Float32Array {
  return recomputeMeshVertexNormals(skinned, mesh.indices, outNormals);
}

class MeshBuilder {
  readonly p: number[] = [];
  readonly idx: number[] = [];
  readonly part: number[] = [];
  vert(x: number, y: number, z: number, part: number): number {
    this.p.push(x, y, z);
    this.part.push(part);
    return this.part.length - 1;
  }
  tri(a: number, b: number, c: number): void {
    if (a !== b && b !== c && a !== c) this.idx.push(a, b, c);
  }
  /** Quad between ring vertices: (a0, b0) on the lower ring, (a1, b1) on the upper, a -> b counter-clockwise seen from +Y. */
  quad(a0: number, a1: number, b1: number, b0: number): void {
    this.tri(a0, a1, b1);
    this.tri(a0, b1, b0);
  }
  /** Stitch consecutive rings (same length, equal entries mean a pole) and cap open ends with a centre fan. */
  stitch(rings: number[][], centres: Vec3[], parts: number[]): void {
    const m = rings[0].length;
    for (let k = 0; k + 1 < rings.length; k++) for (let j = 0; j < m; j++) this.quad(rings[k][j], rings[k + 1][j], rings[k + 1][(j + 1) % m], rings[k][(j + 1) % m]);
    const first = rings[0];
    if (first[0] !== first[1]) {
      const c = this.vert(centres[0][0], centres[0][1], centres[0][2], parts[0]);
      for (let j = 0; j < m; j++) this.tri(c, first[j], first[(j + 1) % m]);
    }
    const last = rings[rings.length - 1];
    if (last[0] !== last[1]) {
      const l = centres.length - 1;
      const c = this.vert(centres[l][0], centres[l][1], centres[l][2], parts[l]);
      for (let j = 0; j < m; j++) this.tri(c, last[(j + 1) % m], last[j]);
    }
  }
  finish(name: string, tip: Vec3, tipDir: Vec3, tipNormal: Vec3): ToolMesh {
    const positions = new Float32Array(this.p);
    const indices = new Uint32Array(this.idx);
    return { name, positions, normals: recomputeMeshVertexNormals(positions, indices), indices, partIds: Uint8Array.from(this.part), tip, tipDir: vNormalize(tipDir), tipNormal: vNormalize(tipNormal) };
  }
}

interface Station {
  y: number;
  /** Section scale in x and z (0 in both = pole). */
  sx: number;
  sz: number;
  ox?: number;
  oz?: number;
  part: number;
  /** Alternating radial ripple (knurl), fraction of the radius. */
  knurl?: number;
}

/** Loft a closed (x, z) section (ordered +X toward +Z) through stations along +Y. */
function loft(b: MeshBuilder, section: readonly [number, number][], stations: readonly Station[]): void {
  const rings: number[][] = [];
  const centres: Vec3[] = [];
  stations.forEach((s, k) => {
    const ox = s.ox ?? 0, oz = s.oz ?? 0;
    centres.push([ox, s.y, oz]);
    if (s.sx === 0 && s.sz === 0) {
      const v = b.vert(ox, s.y, oz, s.part);
      rings.push(section.map(() => v));
      return;
    }
    rings.push(section.map(([x, z], j) => {
      const r = 1 + (s.knurl ? s.knurl * ((j + k) % 2 === 0 ? 1 : -1) : 0);
      return b.vert(ox + x * s.sx * r, s.y, oz + z * s.sz * r, s.part);
    }));
  });
  b.stitch(rings, centres, stations.map((s) => s.part));
}

const circle = (n: number): [number, number][] => Array.from({ length: n }, (_, j) => [cos((TAU * j) / n), sin((TAU * j) / n)] as [number, number]);
/** Rectangle of half extents (1, 1) with chamfered corners of `c`, ordered +X toward +Z. */
const chamferRect = (cx: number, cz: number): [number, number][] => [
  [1, -1 + cz], [1, 1 - cz], [1 - cx, 1], [-1 + cx, 1], [-1, 1 - cz], [-1, -1 + cz], [-1 + cx, -1], [1 - cx, -1],
];
const LOZENGE: [number, number][] = [[1, 0], [0, 1], [-1, 0], [0, -1]];

export interface RulingPenOptions {
  /** Overall length, hand units. Default 0.95. */
  length?: number;
  /** Barrel radius. Default 0.034. */
  radius?: number;
  /** Gap between the two nib blades. Default 0.012. */
  nibGap?: number;
  segments?: number;
}

/** Brass ruling pen: turned tapered barrel, knurled collar, two split nib blades ahead of the pinch. */
export function buildBrassRulingPenTool(opts: RulingPenOptions = {}): ToolMesh {
  const L = opts.length ?? 0.95;
  const r = opts.radius ?? 0.034;
  const gap = opts.nibGap ?? 0.012;
  const seg = Math.max(8, (opts.segments ?? 16) & ~1);
  const b = new MeshBuilder();
  const back = -0.72 * L;
  const { body, trim, accent } = TOOL_PART;
  // Turned barrel: rounded end cap, long taper toward the grip, knurled collar, ferrule.
  loft(b, circle(seg), [
    { y: back, sx: 0, sz: 0, part: body },
    { y: back + 0.012, sx: r * 0.55, sz: r * 0.55, part: body },
    { y: back + 0.035, sx: r * 0.92, sz: r * 0.92, part: body },
    { y: -0.3 * L, sx: r, sz: r, part: body },
    { y: -0.12 * L, sx: r * 1.12, sz: r * 1.12, part: trim, knurl: 0.07 },
    { y: -0.06 * L, sx: r * 1.12, sz: r * 1.12, part: trim, knurl: 0.07 },
    { y: -0.02 * L, sx: r * 0.9, sz: r * 0.9, part: body },
    { y: 0.08 * L, sx: r * 0.6, sz: r * 0.6, part: trim },
    { y: 0.1 * L, sx: r * 0.42, sz: r * 0.42, part: trim },
  ]);
  // Split nib: two thin blades either side of the ink slot, tapering to rounded points.
  const nibStart = 0.09 * L;
  const nibEnd = 0.28 * L;
  for (const side of [1, -1]) {
    const oz = side * (gap / 2 + 0.006);
    loft(b, chamferRect(0.3, 0.3), [
      { y: nibStart, sx: r * 0.42, sz: 0.006, oz, part: accent },
      { y: (nibStart + nibEnd) / 2, sx: r * 0.34, sz: 0.005, oz: oz * 0.8, part: accent },
      { y: nibEnd - 0.01, sx: r * 0.12, sz: 0.004, oz: oz * 0.55, part: accent },
      { y: nibEnd, sx: 0, sz: 0, oz: oz * 0.5, part: accent },
    ]);
  }
  return b.finish('brass_ruling_pen', [0, nibEnd, 0], [0, 1, 0], [0, 0, 1]);
}

export interface SqueegeeOptions {
  /** Blade width (tool X), hand units. Default 0.7. */
  width?: number;
  /** Handle height along the tool axis. Default 0.2. */
  handle?: number;
  /** Rubber blade reach past the handle. Default 0.12. */
  blade?: number;
}

/** Risograph squeegee: wide bevelled wooden handle and a dual cobalt (accent) / vermilion rubber blade. */
export function buildRisographSqueegeeTool(opts: SqueegeeOptions = {}): ToolMesh {
  const hw = (opts.width ?? 0.7) / 2;
  const H = opts.handle ?? 0.2;
  const B = opts.blade ?? 0.12;
  const b = new MeshBuilder();
  const { body, accent, rubber_b } = TOOL_PART;
  const y0 = -H * 0.75;
  const y1 = H * 0.25;
  // Handle: chamfered bar, bevelled top edge (narrower first station) and a crowned grip.
  loft(b, chamferRect(0.08, 0.45), [
    { y: y0, sx: hw * 0.92, sz: 0.04, part: body },
    { y: y0 + 0.03, sx: hw, sz: 0.07, part: body },
    { y: y1 - 0.02, sx: hw, sz: 0.07, part: body },
    { y: y1, sx: hw * 0.97, sz: 0.05, part: body },
  ]);
  // Two rubber strips side by side across the full width.
  for (const [oz, part] of [[0.018, accent], [-0.018, rubber_b]] as const) {
    loft(b, chamferRect(0.04, 0.3), [
      { y: y1 - 0.01, sx: hw * 0.96, sz: 0.017, oz, part },
      { y: y1 + B - 0.012, sx: hw * 0.96, sz: 0.017, oz, part },
      { y: y1 + B, sx: hw * 0.95, sz: 0.008, oz: oz * 0.8, part },
    ]);
  }
  return b.finish('risograph_squeegee', [0, y1 + B, 0], [0, 1, 0], [0, 0, 1]);
}

export interface BristleOptions {
  /** Tufts along the blade edge, 1 to 5. Default 5. */
  count?: number;
  /** Bone name the tufts hang from (the caller's track drives it with the socket). Default 'ToolSocket'. */
  bone?: string;
  /** Material (RampSpec index) of the bristles. Default 0. */
  material?: number;
  /** Metres per hand unit of the caller's world. Default 0.2. */
  metresPerUnit?: number;
  squeegee?: SqueegeeOptions;
}

/**
 * Fude bristles for the squeegee edge: cloth-sim `hairTufts` Verlet chains hung from the blade
 * edge in tool-local space (metres). Simulate them with cloth-sim `buildWorld` against a track
 * whose `bone` follows the pinch socket.
 */
export function squeegeeFudeBristles(opts: BristleOptions = {}): ClothPiece[] {
  const mpu = opts.metresPerUnit ?? 0.2;
  const sq = opts.squeegee ?? {};
  const edge = (sq.handle ?? 0.2) * 0.25 + (sq.blade ?? 0.12);
  return hairTufts({ count: opts.count ?? 5, scale: mpu * 2.5, anchor: { bone: opts.bone ?? 'ToolSocket', pos: [0, edge * mpu, 0] }, material_front: opts.material ?? 0, id: 'fude', wind: { curl_amp: 0 } });
}

export interface BurinOptions {
  /** Shaft length ahead of the pinch, hand units. Default 0.42. */
  shaft?: number;
  /** Mushroom handle radius. Default 0.11. */
  knob?: number;
}

/** Engraved burin: mushroom wooden palm handle, faceted steel lozenge graver whose bevelled tip drives the raking light. */
export function buildEngravedBurinCursorTool(opts: BurinOptions = {}): ToolMesh {
  const S = opts.shaft ?? 0.42;
  const R = opts.knob ?? 0.11;
  const b = new MeshBuilder();
  const { body, trim, accent } = TOOL_PART;
  const seg = 16;
  // Mushroom: flat-bottomed dome sitting in the palm behind the pinch.
  const yb = -0.42;
  loft(b, circle(seg), [
    { y: yb, sx: 0, sz: 0, part: body },
    { y: yb + 0.005, sx: R * 0.8, sz: R * 0.8, part: body },
    { y: yb + 0.04, sx: R, sz: R, part: body },
    { y: yb + 0.1, sx: R * 0.86, sz: R * 0.86, part: body },
    { y: yb + 0.16, sx: R * 0.42, sz: R * 0.42, part: body },
    { y: yb + 0.24, sx: R * 0.3, sz: R * 0.3, part: trim },
    { y: yb + 0.27, sx: R * 0.28, sz: R * 0.28, part: trim },
  ]);
  // Lozenge shaft from the ferrule to the bevelled graver face; the tip drops below the axis.
  const y0 = yb + 0.26;
  const tipY = S;
  const w = 0.022, d = 0.03;
  loft(b, LOZENGE, [
    { y: y0, sx: w, sz: d, part: trim },
    { y: tipY - 0.09, sx: w, sz: d, part: accent },
    { y: tipY - 0.03, sx: w * 0.8, sz: d * 0.55, oz: -d * 0.35, part: accent },
    { y: tipY, sx: 0, sz: 0, oz: -d * 0.9, part: accent },
  ]);
  const tipDir = vNormalize([0, 0.06, -d * 0.55]);
  return b.finish('engraved_burin', [0, tipY, -d * 0.9], tipDir, vNormalize(vCross([1, 0, 0], tipDir)));
}

export const ATELIER_TOOLS = {
  brass_ruling_pen: buildBrassRulingPenTool,
  risograph_squeegee: buildRisographSqueegeeTool,
  engraved_burin: buildEngravedBurinCursorTool,
} as const;

export interface PlacedTool {
  positions: Float32Array;
  normals: Float32Array;
  tip: Vec3;
  tipDir: Vec3;
  tipNormal: Vec3;
}

/** Tool-local mesh onto a socket (`scale` in socket units per tool unit), with freshly recomputed normals. */
export function placeToolMesh(tool: ToolMesh, socket: Pick<HandPinchSocket, 'origin' | 'rot'>, scale = 1, out?: Float32Array): PlacedTool {
  const positions = out ?? new Float32Array(tool.positions.length);
  for (let i = 0; i < tool.positions.length; i += 3) {
    const w = vAdd(socket.origin, qRotate(socket.rot, [tool.positions[i] * scale, tool.positions[i + 1] * scale, tool.positions[i + 2] * scale]));
    positions[i] = w[0];
    positions[i + 1] = w[1];
    positions[i + 2] = w[2];
  }
  return {
    positions,
    normals: recomputeMeshVertexNormals(positions, tool.indices),
    tip: vAdd(socket.origin, qRotate(socket.rot, vScale(tool.tip, scale))),
    tipDir: qRotate(socket.rot, tool.tipDir),
    tipNormal: qRotate(socket.rot, tool.tipNormal),
  };
}

/** Raking light from a placed tool tip: grazing along the face, lifted by the face normal (unit, hand frame). */
export function toolRakingLightDir(placed: Pick<PlacedTool, 'tipDir' | 'tipNormal'>): Vec3 {
  return vNormalize(vAdd(vScale(placed.tipDir, -0.8), vScale(placed.tipNormal, 0.6)), [0, 0, 1]);
}

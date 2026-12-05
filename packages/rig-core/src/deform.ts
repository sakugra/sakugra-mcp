/**
 * Per-ring rigid swing-twist loft deformation (ARCHITECTURE 4, Workstream 1).
 *
 * Every loft ring is moved rigidly, never sheared. For a ring at `s` along bone B whose pose
 * rotation decomposes as q = q_swing * q_twist about the bone axis a, the ring frame is
 *     R(s) = W_parent * rest_B * q_swing * rot(a, tau(s) * theta_twist)
 * with tau running 0 -> 1 along the bone for the bones that carry twist along their length
 * (spine, neck, forearm, shin) and tau = 1 for the first bone of a tube and for the rigid
 * end bones (head, hand, foot). Where the loft crosses a joint it passes through
 * JOINT_SEGMENTS + 1 full-width rings centred on the joint, swept by slerp(I, q, sigma) from
 * the last frame of the parent to the first frame of the child, so a bend never pinches to
 * cos(angle / 2) and a twist never candy-wraps: every cross-section stays a rigid copy of
 * its rest shape, and every loft span keeps >= 85% of its rest width (gate 4).
 */
import {
  PART_CLASS,
  TAU,
  cos,
  pow,
  qConj,
  qFromAxisAngle,
  qMul,
  qRotate,
  qSlerp,
  sin,
  swingTwist,
  vAdd,
  vCross,
  vDist,
  vDot,
  vNormalize,
  vSub,
  type FrameSceneBuilder,
  type PosedRigTrack,
  type Quat,
  type RigPreset,
  type TriAttrs,
  type TubeSpec,
  type Vec3,
} from '@sakugra/contracts';
import { JOINT_SEGMENTS, type LimbRingTelemetry } from './rig.ts';
import { PART } from './humanoid.ts';

const IDENT: Quat = [0, 0, 0, 1];
const Y: Vec3 = [0, 1, 0];

/** Bones whose own twist is spread along their length (tau 0 -> 1). Every other bone is rigid. */
export const TWIST_ALONG = new Set(['Spine', 'Chest', 'UpperChest', 'Neck', 'LeftLowerArm', 'RightLowerArm', 'LeftLowerLeg', 'RightLowerLeg']);

export interface LoftOptions {
  /** Ball-joint rings per bone crossing. 0 lofts straight across the joint (the pinching hinge; negative tests only). */
  jointSegments?: number;
  /** `distributed` is the swing-twist law above; `rigid` moves every ring with its bone (twist concentrates at the joint). */
  twist?: 'distributed' | 'rigid';
  /** Leave the cap rings out (width telemetry measures the open loft). */
  noCaps?: boolean;
}

export const RING_KIND = { base: 0, joint: 1, cap: 2 } as const;

export interface LoftRingEx {
  centre: Vec3;
  pts: Vec3[];
  /** World frame of the ring: +Y is the tube direction, X and Z span the cross-section. */
  rot: Quat;
  /** Unit tube direction at this ring. */
  normal: Vec3;
  material: number;
  bone: string;
  /** Loft-space position along the tube, 0 at the first base ring and 1 at the last (rest arc length). */
  u: number;
  kind: number;
  /** Index into tube.rings of the base ring this ring belongs to (joint and cap rings: the ring they were made from). */
  src: number;
}

interface RigIndex {
  byName: Map<string, number>;
  parent: number[];
  restLocal: Quat[];
  length: number[];
}
const indexCache = new WeakMap<RigPreset, RigIndex>();

export function rigIndex(preset: RigPreset): RigIndex {
  let ix = indexCache.get(preset);
  if (ix) return ix;
  const bones = preset.skeleton.bones;
  const byName = new Map<string, number>(bones.map((b, i) => [b.name, i]));
  ix = {
    byName,
    parent: bones.map((b) => (b.parent === null ? -1 : byName.get(b.parent)!)),
    restLocal: bones.map((b) => qMul(b.rest_rot as Quat, (preset.rest_pose?.[b.name] as Quat | undefined) ?? IDENT)),
    length: bones.map((b) => b.length),
  };
  indexCache.set(preset, ix);
  return ix;
}

const worldRot = (track: PosedRigTrack, tick: number, b: number): Quat => {
  const q = (tick * track.bones.length + b) * 4;
  return [track.rot[q], track.rot[q + 1], track.rot[q + 2], track.rot[q + 3]];
};
const worldPos = (track: PosedRigTrack, tick: number, b: number): Vec3 => {
  const o = (tick * track.bones.length + b) * 3;
  return [track.pos[o], track.pos[o + 1], track.pos[o + 2]];
};

/** Pose rotation of a bone (parent-relative, rest removed) recovered from a posed track. */
export function bonePose(preset: RigPreset, track: PosedRigTrack, tick: number, bone: string): Quat {
  const ix = rigIndex(preset);
  const b = ix.byName.get(bone);
  if (b === undefined) throw new Error(`preset ${preset.id} has no bone ${bone}`);
  const w = worldRot(track, tick, b);
  const local = ix.parent[b] < 0 ? w : qMul(qConj(worldRot(track, tick, ix.parent[b])), w);
  return qMul(qConj(ix.restLocal[b]), local);
}

function superCorner(c: number, e: number): number {
  const a = c < 0 ? -c : c;
  const v = pow(a, 2 / e);
  return c < 0 ? -v : v;
}

/** Rest arc-length position of every base ring of a tube, normalised to 0..1. */
export function tubeU(preset: RigPreset, tube: TubeSpec): number[] {
  const ix = rigIndex(preset);
  const start = new Map<string, number>();
  let acc = 0;
  for (const r of tube.rings) {
    if (!start.has(r.bone)) {
      start.set(r.bone, acc);
      acc += ix.length[ix.byName.get(r.bone)!];
    }
  }
  const at = tube.rings.map((r) => start.get(r.bone)! + r.s * ix.length[ix.byName.get(r.bone)!]);
  const lo = at[0];
  const span = at[at.length - 1] - lo;
  return at.map((v) => (span > 0 ? (v - lo) / span : 0));
}

/** Rest length of a tube between its first and last base ring, metres. */
export function tubeLength(preset: RigPreset, tube: TubeSpec): number {
  const ix = rigIndex(preset);
  const seen = new Set<string>();
  let acc = 0;
  let first = 0;
  let last = 0;
  tube.rings.forEach((r, i) => {
    const L = ix.length[ix.byName.get(r.bone)!];
    if (!seen.has(r.bone)) {
      seen.add(r.bone);
      acc += L;
    }
    const at = acc - L + r.s * L;
    if (i === 0) first = at;
    last = at;
  });
  return last - first;
}

/** World-space rings of a tube at one tick under the swing-twist law, with joint and cap rings. */
export function loftRings(preset: RigPreset, tube: TubeSpec, track: PosedRigTrack, tick: number, opts: LoftOptions = {}): LoftRingEx[] {
  const ix = rigIndex(preset);
  const n = tube.verts_per_ring;
  const segs = opts.jointSegments ?? JOINT_SEGMENTS;
  const distributed = (opts.twist ?? 'distributed') === 'distributed';
  const us = tubeU(preset, tube);
  const firstBone = tube.rings[0].bone;
  const rings: LoftRingEx[] = [];
  const ringAt = (origin: Vec3, rot: Quat, rx: number, rz: number, exponent: number, material: number, bone: string, u: number, kind: number, src: number): LoftRingEx => {
    const pts: Vec3[] = [];
    for (let k = 0; k < n; k++) {
      const th = (TAU * k) / n;
      pts.push(vAdd(origin, qRotate(rot, [rx * superCorner(cos(th), exponent), 0, rz * superCorner(sin(th), exponent)])));
    }
    return { centre: origin, pts, rot, normal: qRotate(rot, Y), material, bone, u, kind, src };
  };
  const twistOf = new Map<string, number>();
  let prev: { i: number; ring: LoftRingEx } | null = null;
  tube.rings.forEach((r, i) => {
    const b = ix.byName.get(r.bone);
    if (b === undefined) throw new Error(`tube ${tube.id}: unknown bone ${r.bone}`);
    const wr = worldRot(track, tick, b);
    const wp = worldPos(track, tick, b);
    let rot = wr;
    if (distributed && r.bone !== firstBone && TWIST_ALONG.has(r.bone)) {
      let theta = twistOf.get(r.bone);
      if (theta === undefined) {
        theta = swingTwist(bonePose(preset, track, tick, r.bone), Y).twistAngle;
        twistOf.set(r.bone, theta);
      }
      const tau = r.s <= 0 ? 0 : r.s >= 1 ? 1 : r.s;
      if (theta !== 0 && tau < 1) rot = qMul(wr, qFromAxisAngle(Y, (tau - 1) * theta));
    }
    const centre = vAdd(wp, qRotate(rot, [r.offset[0], r.s * ix.length[b], r.offset[1]]));
    const ring = ringAt(centre, rot, r.rx, r.rz, r.exponent, r.material, r.bone, us[i], RING_KIND.base, i);
    if (prev && tube.rings[prev.i].bone !== r.bone && segs > 0) {
      const p = tube.rings[prev.i];
      const dA = vDist(prev.ring.centre, wp);
      const dB = vDist(wp, ring.centre);
      const f = dA + dB > 0 ? dA / (dA + dB) : 0.5;
      const mix = (a: number, c: number): number => a + (c - a) * f;
      const uj = mix(us[prev.i], us[i]);
      for (let k = 0; k <= segs; k++) {
        const jr = qSlerp(prev.ring.rot, rot, k / segs);
        const jc = vAdd(wp, qRotate(jr, [mix(p.offset[0], r.offset[0]), 0, mix(p.offset[1], r.offset[1])]));
        rings.push(ringAt(jc, jr, mix(p.rx, r.rx), mix(p.rz, r.rz), mix(p.exponent, r.exponent), p.material, p.bone, uj, RING_KIND.joint, prev.i));
      }
    }
    rings.push(ring);
    prev = { i, ring };
  });
  if (opts.noCaps) return rings;
  const cap = (atStart: boolean): LoftRingEx[] => {
    if ((atStart ? tube.cap_start : tube.cap_end) !== 'round') return [];
    const edge = atStart ? rings[0] : rings[rings.length - 1];
    const spec = tube.rings[edge.src];
    const out: Vec3 = atStart ? [-edge.normal[0], -edge.normal[1], -edge.normal[2]] : edge.normal;
    const bulge = Math.min(spec.rx, spec.rz);
    const extra: LoftRingEx[] = [];
    for (const [shrink, push] of [[0.8660254037844386, 0.5], [0.5, 0.8660254037844386]] as const) {
      const centre: Vec3 = [edge.centre[0] + out[0] * bulge * push, edge.centre[1] + out[1] * bulge * push, edge.centre[2] + out[2] * bulge * push];
      extra.push({ ...edge, centre, pts: edge.pts.map((p) => [centre[0] + (p[0] - edge.centre[0]) * shrink, centre[1] + (p[1] - edge.centre[1]) * shrink, centre[2] + (p[2] - edge.centre[2]) * shrink] as Vec3), kind: RING_KIND.cap });
    }
    return atStart ? extra.reverse() : extra;
  };
  return [...cap(true), ...rings, ...cap(false)];
}

/** Part id and class of a loft span from the bone its lower ring rides on. */
export function partOfBone(tube: TubeSpec, bone: string): { partId: number; partClass: number; layerPriority: number } {
  const left = tube.id.endsWith('_l');
  if (bone === 'Head') return { partId: PART.head, partClass: PART_CLASS.face, layerPriority: 3 };
  if (bone.endsWith('Hand')) return { partId: left ? PART.hand_l : PART.hand_r, partClass: PART_CLASS.hand, layerPriority: 3 };
  if (bone.endsWith('Foot') || bone.endsWith('Toes')) return { partId: left ? PART.foot_l : PART.foot_r, partClass: PART_CLASS.limb, layerPriority: 2 };
  if (tube.id === 'trunk') return { partId: PART.torso, partClass: PART_CLASS.trunk, layerPriority: 1 };
  if (tube.id.startsWith('arm')) return { partId: left ? PART.arm_l : PART.arm_r, partClass: PART_CLASS.limb, layerPriority: 2 };
  if (tube.id.startsWith('leg')) return { partId: left ? PART.leg_l : PART.leg_r, partClass: PART_CLASS.limb, layerPriority: 2 };
  return { partId: PART.torso, partClass: tube.part_class, layerPriority: 1 };
}

/** One quad of a loft: the span between ring r and r + 1 at vertex k. */
export interface LoftQuad {
  tube: TubeSpec;
  /** Loft-space centre of the quad. */
  u: number;
  theta_deg: number;
  bone: string;
  material: number;
  /** True on the generated cap fans. */
  cap: boolean;
}

/** Decides the attributes of one quad; return null to cull it (covered by a shell). */
export type QuadShader = (q: LoftQuad, base: TriAttrs) => TriAttrs | null;

/**
 * Append welded rings as a smooth-shaded closed loft. `shade` may repaint or cull quads;
 * culled quads leave no triangle, the vertices stay shared so the rest stays welded.
 */
export function appendLoft(b: FrameSceneBuilder, tube: TubeSpec, rings: LoftRingEx[], shade?: QuadShader): void {
  const n = tube.verts_per_ring;
  const nr = rings.length;
  const verts: Vec3[] = [];
  for (const r of rings) verts.push(...r.pts);
  const pole = (atStart: boolean): number => {
    const style = atStart ? tube.cap_start : tube.cap_end;
    if (style === 'none') return -1;
    const edge = atStart ? rings[0] : rings[nr - 1];
    if (style === 'flat') return verts.push(edge.centre) - 1;
    const spec = tube.rings[edge.src];
    const d = Math.min(spec.rx, spec.rz) * (1 - 0.8660254037844386);
    const s = atStart ? -1 : 1;
    return verts.push([edge.centre[0] + s * edge.normal[0] * d, edge.centre[1] + s * edge.normal[1] * d, edge.centre[2] + s * edge.normal[2] * d]) - 1;
  };
  const i0 = pole(true);
  const i1 = pole(false);
  const tris: [number, number, number, TriAttrs][] = [];
  const push = (a: number, bb: number, c: number, inside: Vec3, at: TriAttrs): void => {
    const fn = vCross(vSub(verts[bb], verts[a]), vSub(verts[c], verts[a]));
    const centroid: Vec3 = [(verts[a][0] + verts[bb][0] + verts[c][0]) / 3, (verts[a][1] + verts[bb][1] + verts[c][1]) / 3, (verts[a][2] + verts[bb][2] + verts[c][2]) / 3];
    if (vDot(fn, vSub(centroid, inside)) >= 0) tris.push([a, bb, c, at]);
    else tris.push([a, c, bb, at]);
  };
  const attrs = (r: LoftRingEx, r2: LoftRingEx, k: number, cap: boolean): TriAttrs | null => {
    const part = partOfBone(tube, r.bone);
    const base: TriAttrs = { partId: part.partId, occlusionGroup: tube.occlusion_group, materialId: r.material, layerPriority: part.layerPriority, partClass: part.partClass };
    if (!shade) return base;
    return shade({ tube, u: (r.u + r2.u) / 2, theta_deg: (360 * (k + 0.5)) / n, bone: r.bone, material: r.material, cap }, base);
  };
  for (let r = 0; r + 1 < nr; r++) {
    const inside: Vec3 = [(rings[r].centre[0] + rings[r + 1].centre[0]) / 2, (rings[r].centre[1] + rings[r + 1].centre[1]) / 2, (rings[r].centre[2] + rings[r + 1].centre[2]) / 2];
    // A span takes the attributes of the ring nearer the tube root, except across the start cap.
    const owner = rings[r].kind === RING_KIND.cap && rings[r + 1].kind !== RING_KIND.cap ? rings[r + 1] : rings[r];
    for (let k = 0; k < n; k++) {
      const at = attrs(owner, rings[r].kind === RING_KIND.cap ? owner : rings[r + 1], k, rings[r].kind === RING_KIND.cap || rings[r + 1].kind === RING_KIND.cap);
      if (!at) continue;
      const a = r * n + k;
      const bq = r * n + ((k + 1) % n);
      const c = (r + 1) * n + ((k + 1) % n);
      const d = (r + 1) * n + k;
      push(a, bq, c, inside, at);
      push(a, c, d, inside, at);
    }
  }
  if (i0 >= 0) {
    for (let k = 0; k < n; k++) {
      const at = attrs(rings[0], rings[0], k, true);
      if (at) push(i0, k, (k + 1) % n, rings[1].centre, at);
    }
  }
  if (i1 >= 0) {
    for (let k = 0; k < n; k++) {
      const at = attrs(rings[nr - 1], rings[nr - 1], k, true);
      if (at) push(i1, (nr - 1) * n + k, (nr - 1) * n + ((k + 1) % n), rings[nr - 2].centre, at);
    }
  }
  // Smooth normals come from every face of the closed loft, culled or not, so a culled
  // patch never changes the shading of what is left.
  const normals: Vec3[] = verts.map(() => [0, 0, 0]);
  const accumulate = (a: number, bq: number, c: number, inside: Vec3): void => {
    let fn = vCross(vSub(verts[bq], verts[a]), vSub(verts[c], verts[a]));
    const centroid: Vec3 = [(verts[a][0] + verts[bq][0] + verts[c][0]) / 3, (verts[a][1] + verts[bq][1] + verts[c][1]) / 3, (verts[a][2] + verts[bq][2] + verts[c][2]) / 3];
    if (vDot(fn, vSub(centroid, inside)) < 0) fn = [-fn[0], -fn[1], -fn[2]];
    for (const v of [a, bq, c]) {
      normals[v][0] += fn[0];
      normals[v][1] += fn[1];
      normals[v][2] += fn[2];
    }
  };
  for (let r = 0; r + 1 < nr; r++) {
    const inside: Vec3 = [(rings[r].centre[0] + rings[r + 1].centre[0]) / 2, (rings[r].centre[1] + rings[r + 1].centre[1]) / 2, (rings[r].centre[2] + rings[r + 1].centre[2]) / 2];
    for (let k = 0; k < n; k++) {
      const a = r * n + k;
      const bq = r * n + ((k + 1) % n);
      const c = (r + 1) * n + ((k + 1) % n);
      const d = (r + 1) * n + k;
      accumulate(a, bq, c, inside);
      accumulate(a, c, d, inside);
    }
  }
  if (i0 >= 0) for (let k = 0; k < n; k++) accumulate(i0, k, (k + 1) % n, rings[1].centre);
  if (i1 >= 0) for (let k = 0; k < n; k++) accumulate(i1, (nr - 1) * n + k, (nr - 1) * n + ((k + 1) % n), rings[nr - 2].centre);
  const base = b.vertexCount;
  verts.forEach((v, i) => {
    const ring = i < nr * n ? rings[Math.floor(i / n)] : i === i0 ? rings[0] : rings[nr - 1];
    const fallback: Vec3 = i < nr * n ? vNormalize(vSub(v, ring.centre), ring.normal) : i === i0 ? [-ring.normal[0], -ring.normal[1], -ring.normal[2]] : ring.normal;
    b.vertex(v, vNormalize(normals[i], fallback));
  });
  for (const [a, bq, c, at] of tris) b.triangle(base + a, base + bq, base + c, at);
}

/** Smallest caliper width of a closed ring in the plane across `axis`. */
export function minCaliper(pts: Vec3[], axis: Vec3): number {
  const u = vNormalize(vCross(axis, Math.abs(axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
  const v = vCross(axis, u);
  let best = Infinity;
  for (let k = 0; k < 16; k++) {
    const a = (TAU * k) / 32;
    const dx = cos(a), dy = sin(a);
    let lo = Infinity, hi = -Infinity;
    for (const p of pts) {
      const d = vDot(p, u) * dx + vDot(p, v) * dy;
      lo = Math.min(lo, d);
      hi = Math.max(hi, d);
    }
    best = Math.min(best, hi - lo);
  }
  return best;
}

/**
 * Gate 4 telemetry for the swing-twist loft: the narrowest caliper width of every span's
 * mid cross-section over the given ticks (default: every tick) against the same span at rest.
 */
export function measureLoft(preset: RigPreset, track: PosedRigTrack, rest: PosedRigTrack, opts: LoftOptions = {}, ticks?: number[]): LimbRingTelemetry[] {
  const out: LimbRingTelemetry[] = [];
  const o: LoftOptions = { ...opts, noCaps: true };
  const mid = (a: LoftRingEx, b: LoftRingEx): { pts: Vec3[]; axis: Vec3 } => ({
    pts: a.pts.map((p, i) => [(p[0] + b.pts[i][0]) / 2, (p[1] + b.pts[i][1]) / 2, (p[2] + b.pts[i][2]) / 2] as Vec3),
    axis: vNormalize([a.normal[0] + b.normal[0], a.normal[1] + b.normal[1], a.normal[2] + b.normal[2]], vNormalize(vSub(b.centre, a.centre), [0, 1, 0])),
  });
  const all = ticks ?? Array.from({ length: track.n_ticks }, (_, i) => i);
  for (const tube of preset.tubes) {
    const restRings = loftRings(preset, tube, rest, 0, o);
    const spans = restRings.length - 1;
    const restW: number[] = [];
    const minW: number[] = new Array(spans).fill(Infinity);
    for (let r = 0; r < spans; r++) {
      const m = mid(restRings[r], restRings[r + 1]);
      restW.push(minCaliper(m.pts, m.axis));
    }
    for (const t of all) {
      const rings = loftRings(preset, tube, track, t, o);
      for (let r = 0; r < spans; r++) {
        const m = mid(rings[r], rings[r + 1]);
        minW[r] = Math.min(minW[r], minCaliper(m.pts, m.axis));
      }
    }
    for (let r = 0; r < spans; r++) out.push({ tube: tube.id, ring: r, rest_width_m: restW[r], min_width_m: minW[r] });
  }
  return out;
}

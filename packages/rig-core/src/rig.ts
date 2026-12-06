/**
 * rig-core, Phase 0.5 scope: forward kinematics through the shared cyclic C1 law,
 * rigid per-ring superellipse lofts from a RigPreset, the single-socket weapon, anchors
 * and loft-span width telemetry. Swing-twist ring blending, clavicle coupling, attire
 * layers and the four living-light weapons are Phase 1 work in this package.
 */
import {
  ANCHOR,
  BASE_TICK_MS,
  EMISSION_KIND,
  PART_CLASS,
  STROKE_FLAG,
  TAU,
  assertValid,
  cos,
  pow,
  PosedRigTrack,
  qMul,
  qRotate,
  qSlerp,
  vDist,
  sin,
  splineRot,
  splineVec,
  vAdd,
  vCross,
  vDot,
  vNormalize,
  vSub,
  type FrameSceneBuilder,
  type MotionClip,
  type Quat,
  type RigPreset,
  type TubeSpec,
  type Vec3,
  type WeaponSpec,
} from '@sakugra/contracts';

const IDENT: Quat = [0, 0, 0, 1];

/** Sample a MotionClip into world joint transforms on the base tick. */
export function poseTrack(preset: RigPreset, clip: MotionClip): PosedRigTrack {
  const sk = preset.skeleton;
  const nb = sk.bones.length;
  const tick = BASE_TICK_MS;
  const nTicks = clip.period_ms / tick;
  const times = clip.keys.map((k) => k.t_ms);
  const clipBone = sk.bones.map((b) => clip.bones.indexOf(b.name));
  const parent = sk.bones.map((b) => (b.parent === null ? -1 : sk.bones.findIndex((x) => x.name === b.parent)));
  const perBone: Quat[][] = clip.bones.map((_, bi) => clip.keys.map((k) => k.rot[bi] as Quat));
  const rootKeys = clip.keys.map((k) => k.root_texels.map((v) => v * preset.metres_per_texel));
  const pos = new Float64Array(nTicks * nb * 3);
  const rot = new Float64Array(nTicks * nb * 4);
  for (let t = 0; t < nTicks; t++) {
    const ms = t * tick;
    const root = splineVec(times, rootKeys, clip.periodic, clip.period_ms, ms);
    for (let b = 0; b < nb; b++) {
      const spec = sk.bones[b];
      const restRot = (preset.rest_pose?.[spec.name] as Quat | undefined) ?? IDENT;
      const pose = clipBone[b] >= 0 ? splineRot(times, perBone[clipBone[b]], clip.periodic, clip.period_ms, ms) : IDENT;
      const local = qMul(qMul(spec.rest_rot as Quat, restRot), pose);
      let wp: Vec3;
      let wr: Quat;
      if (parent[b] < 0) {
        wp = [spec.rest_pos[0] + root[0], spec.rest_pos[1] + root[1], spec.rest_pos[2] + root[2]];
        wr = local;
      } else {
        const o = (t * nb + parent[b]) * 3;
        const q = (t * nb + parent[b]) * 4;
        const pr: Quat = [rot[q], rot[q + 1], rot[q + 2], rot[q + 3]];
        wp = vAdd([pos[o], pos[o + 1], pos[o + 2]], qRotate(pr, spec.rest_pos as Vec3));
        wr = qMul(pr, local);
      }
      pos.set(wp, (t * nb + b) * 3);
      rot.set(wr, (t * nb + b) * 4);
    }
  }
  const track: PosedRigTrack = {
    clip_id: clip.id,
    preset_id: preset.id,
    periodic: clip.periodic,
    period_ms: clip.period_ms,
    tick_ms: tick,
    n_ticks: nTicks,
    bones: sk.bones.map((b) => b.name),
    pos,
    rot,
    key_ticks: clip.keys.map((k) => k.t_ms / tick),
    nominal_velocity: [clip.nominal_velocity[0], clip.nominal_velocity[1], clip.nominal_velocity[2]],
    capsules: preset.capsules,
  };
  assertValid(PosedRigTrack, track, 'PosedRigTrack');
  return track;
}

export interface BoneXf {
  pos: Vec3;
  rot: Quat;
}

export function boneXf(track: PosedRigTrack, tick: number, bone: string): BoneXf {
  const b = track.bones.indexOf(bone);
  if (b < 0) throw new Error(`track has no bone ${bone}`);
  const o = (tick * track.bones.length + b) * 3;
  const q = (tick * track.bones.length + b) * 4;
  return { pos: [track.pos[o], track.pos[o + 1], track.pos[o + 2]], rot: [track.rot[q], track.rot[q + 1], track.rot[q + 2], track.rot[q + 3]] };
}

/** Bone-local point to world. */
export function toWorld(xf: BoneXf, local: ArrayLike<number>): Vec3 {
  return vAdd(xf.pos, qRotate(xf.rot, [local[0], local[1], local[2]]));
}

interface Ring {
  centre: Vec3;
  pts: Vec3[];
  material: number;
  /** Unit tube direction at this ring (the bone's +Y, or the blended direction on a joint ring). */
  normal: Vec3;
}

/**
 * A loft that runs straight from the last ring of one bone to the first ring of its child
 * pinches like a hinge: at a bend of theta the cross-section thins to cos(theta / 2).
 * Instead the loft passes through JOINT_SEGMENTS + 1 full-width rings centred on the joint,
 * swept from the parent's orientation to the child's, which is a ball joint: the silhouette
 * through the bend stays at full width (>= cos(15 deg) = 96.6% up to a 150 degree bend).
 */
export const JOINT_SEGMENTS = 5;

function superCorner(c: number, e: number): number {
  const a = c < 0 ? -c : c;
  const v = pow(a, 2 / e);
  return c < 0 ? -v : v;
}

/** World-space rings of a tube at one tick, including generated round/flat cap rings. */
export function tubeRings(preset: RigPreset, tube: TubeSpec, track: PosedRigTrack, tick: number): Ring[] {
  const n = tube.verts_per_ring;
  const rings: Ring[] = [];
  const ringAt = (origin: Vec3, rot: Quat, rx: number, rz: number, exponent: number, material: number): Ring => {
    const pts: Vec3[] = [];
    for (let k = 0; k < n; k++) {
      const th = (TAU * k) / n;
      pts.push(vAdd(origin, qRotate(rot, [rx * superCorner(cos(th), exponent), 0, rz * superCorner(sin(th), exponent)])));
    }
    return { centre: origin, pts, material, normal: qRotate(rot, [0, 1, 0]) };
  };
  let prev: { spec: TubeSpec['rings'][number]; ring: Ring; rot: Quat } | null = null;
  for (const r of tube.rings) {
    const spec = preset.skeleton.bones.find((b) => b.name === r.bone);
    if (!spec) throw new Error(`tube ${tube.id}: unknown bone ${r.bone}`);
    const xf = boneXf(track, tick, r.bone);
    const ring = ringAt(toWorld(xf, [r.offset[0], r.s * spec.length, r.offset[1]]), xf.rot, r.rx, r.rz, r.exponent, r.material);
    if (prev && prev.spec.bone !== r.bone && spec.parent === prev.spec.bone) {
      // Joint crossing: sweep full-width rings about the joint from the parent's frame to the child's.
      const dA = vDist(prev.ring.centre, xf.pos);
      const dB = vDist(xf.pos, ring.centre);
      const u = dA + dB > 0 ? dA / (dA + dB) : 0.5;
      const mix = (a: number, b: number): number => a + (b - a) * u;
      for (let i = 0; i <= JOINT_SEGMENTS; i++) {
        const rot = qSlerp(prev.rot, xf.rot, i / JOINT_SEGMENTS);
        const centre = vAdd(xf.pos, qRotate(rot, [mix(prev.spec.offset[0], r.offset[0]), 0, mix(prev.spec.offset[1], r.offset[1])]));
        rings.push(ringAt(centre, rot, mix(prev.spec.rx, r.rx), mix(prev.spec.rz, r.rz), mix(prev.spec.exponent, r.exponent), prev.spec.material));
      }
    }
    rings.push(ring);
    prev = { spec: r, ring, rot: xf.rot };
  }
  const cap = (atStart: boolean): Ring[] => {
    const style = atStart ? tube.cap_start : tube.cap_end;
    if (style !== 'round') return [];
    const edge = atStart ? rings[0] : rings[rings.length - 1];
    const next = atStart ? rings[1] : rings[rings.length - 2];
    const spec = atStart ? tube.rings[0] : tube.rings[tube.rings.length - 1];
    const out = vNormalize(vSub(edge.centre, next.centre));
    const bulge = Math.min(spec.rx, spec.rz);
    const extra: Ring[] = [];
    for (const [shrink, push] of [[0.8660254037844386, 0.5], [0.5, 0.8660254037844386]] as const) {
      const centre: Vec3 = [edge.centre[0] + out[0] * bulge * push, edge.centre[1] + out[1] * bulge * push, edge.centre[2] + out[2] * bulge * push];
      extra.push({ centre, pts: edge.pts.map((p) => [centre[0] + (p[0] - edge.centre[0]) * shrink, centre[1] + (p[1] - edge.centre[1]) * shrink, centre[2] + (p[2] - edge.centre[2]) * shrink] as Vec3), material: edge.material, normal: edge.normal });
    }
    return atStart ? extra.reverse() : extra;
  };
  return [...cap(true), ...rings, ...cap(false)];
}

/** Append every tube of the preset to the FrameScene as smooth-shaded welded lofts. */
export function appendBody(b: FrameSceneBuilder, preset: RigPreset, track: PosedRigTrack, tick: number): void {
  preset.tubes.forEach((tube, ti) => {
    const rings = tubeRings(preset, tube, track, tick);
    const n = tube.verts_per_ring;
    const nr = rings.length;
    // Poles close both ends (round and flat caps); 'none' leaves the end open.
    const poleOf = (atStart: boolean): Vec3 | null => {
      const style = atStart ? tube.cap_start : tube.cap_end;
      if (style === 'none') return null;
      const edge = atStart ? rings[0] : rings[nr - 1];
      if (style === 'flat') return edge.centre;
      const next = atStart ? rings[1] : rings[nr - 2];
      const spec = atStart ? tube.rings[0] : tube.rings[tube.rings.length - 1];
      const out = vNormalize(vSub(edge.centre, next.centre));
      const d = Math.min(spec.rx, spec.rz) * (1 - 0.8660254037844386);
      return [edge.centre[0] + out[0] * d, edge.centre[1] + out[1] * d, edge.centre[2] + out[2] * d];
    };
    const verts: Vec3[] = [];
    for (const r of rings) verts.push(...r.pts);
    const p0 = poleOf(true);
    const p1 = poleOf(false);
    const i0 = p0 ? verts.push(p0) - 1 : -1;
    const i1 = p1 ? verts.push(p1) - 1 : -1;
    const tris: [number, number, number, number][] = [];
    // Interior reference point per ring keeps the winding outward regardless of bone orientation.
    const push = (a: number, bb: number, c: number, inside: Vec3, material: number): void => {
      const fn = vCross(vSub(verts[bb], verts[a]), vSub(verts[c], verts[a]));
      const centroid: Vec3 = [(verts[a][0] + verts[bb][0] + verts[c][0]) / 3, (verts[a][1] + verts[bb][1] + verts[c][1]) / 3, (verts[a][2] + verts[bb][2] + verts[c][2]) / 3];
      if (vDot(fn, vSub(centroid, inside)) >= 0) tris.push([a, bb, c, material]);
      else tris.push([a, c, bb, material]);
    };
    for (let r = 0; r + 1 < nr; r++) {
      const inside: Vec3 = [(rings[r].centre[0] + rings[r + 1].centre[0]) / 2, (rings[r].centre[1] + rings[r + 1].centre[1]) / 2, (rings[r].centre[2] + rings[r + 1].centre[2]) / 2];
      for (let k = 0; k < n; k++) {
        const a = r * n + k;
        const bq = r * n + ((k + 1) % n);
        const c = (r + 1) * n + ((k + 1) % n);
        const d = (r + 1) * n + k;
        push(a, bq, c, inside, rings[r].material);
        push(a, c, d, inside, rings[r].material);
      }
    }
    if (i0 >= 0) for (let k = 0; k < n; k++) push(i0, k, (k + 1) % n, rings[1].centre, rings[0].material);
    if (i1 >= 0) for (let k = 0; k < n; k++) push(i1, (nr - 1) * n + k, (nr - 1) * n + ((k + 1) % n), rings[nr - 2].centre, rings[nr - 1].material);
    const normals: Vec3[] = verts.map(() => [0, 0, 0]);
    for (const [a, bq, c] of tris) {
      const fn = vCross(vSub(verts[bq], verts[a]), vSub(verts[c], verts[a]));
      for (const v of [a, bq, c]) {
        normals[v][0] += fn[0];
        normals[v][1] += fn[1];
        normals[v][2] += fn[2];
      }
    }
    const base = b.vertexCount;
    verts.forEach((v, i) => b.vertex(v, vNormalize(normals[i], [0, 1, 0])));
    for (const [a, bq, c, material] of tris) {
      b.triangle(base + a, base + bq, base + c, { partId: ti + 1, occlusionGroup: tube.occlusion_group, materialId: material, layerPriority: tube.part_class === PART_CLASS.trunk ? 1 : 2, partClass: tube.part_class });
    }
  });
}

/** Weapon socket transform in world space. */
export function socketXf(weapon: WeaponSpec, track: PosedRigTrack, tick: number): BoneXf {
  const xf = boneXf(track, tick, weapon.socket.bone);
  return { pos: toWorld(xf, weapon.socket.pos), rot: qMul(xf.rot, weapon.socket.rot as Quat) };
}

/** World transform of a named skeleton socket (`CF_Weapon_R`, any `extraSockets` entry) at a tick. */
export function namedSocketXf(preset: RigPreset, track: PosedRigTrack, tick: number, name: string): BoneXf {
  const s = preset.skeleton.sockets.find((x) => x.name === name);
  if (!s) throw new Error(`preset ${preset.id} has no socket ${name}`);
  const xf = boneXf(track, tick, s.bone);
  return { pos: toWorld(xf, s.pos), rot: qMul(xf.rot, s.rot as Quat) };
}

/** Append weapon shafts (strokes), emission primitives and the weapon_tip anchor. */
export function appendWeapon(b: FrameSceneBuilder, weapon: WeaponSpec, track: PosedRigTrack, tick: number, partId: number): void {
  const xf = socketXf(weapon, track, tick);
  for (const s of weapon.shafts) {
    b.stroke(toWorld(xf, s.a), toWorld(xf, s.b), {
      partId,
      occlusionGroup: weapon.occlusion_group,
      materialId: s.material,
      layerPriority: s.layer_priority,
      partClass: PART_CLASS.weapon,
      widthPx: s.width_px,
      flags: (s.depth_test ? STROKE_FLAG.depth_test : 0) | (s.dotted ? STROKE_FLAG.dotted : 0) | (weapon.emission.some((e) => e.material === s.material) ? STROKE_FLAG.emissive : 0),
      dash: s.dotted ? [s.dotted.on_px, s.dotted.off_px] : undefined,
    });
  }
  for (const e of weapon.emission) {
    b.emission(e.kind === 'core_segment' ? EMISSION_KIND.core_segment : EMISSION_KIND.point_glow, toWorld(xf, e.a), toWorld(xf, e.b), e.core_width_px, e.halo_radius_px, e.intensity, e.material);
  }
  b.anchorPoint(ANCHOR.weapon_tip, toWorld(xf, weapon.tip));
}

/** Standard gameplay anchors from named bones (skipped when a bone is absent). */
export function appendAnchors(b: FrameSceneBuilder, preset: RigPreset, track: PosedRigTrack, tick: number): void {
  const has = (n: string): boolean => track.bones.includes(n);
  const tail = (n: string): Vec3 => toWorld(boneXf(track, tick, n), [0, preset.skeleton.bones.find((x) => x.name === n)!.length, 0]);
  b.anchorPoint(ANCHOR.root, boneXf(track, tick, track.bones[0]).pos);
  if (has('Head')) b.anchorPoint(ANCHOR.head_top, tail('Head'));
  for (const [id, bone] of [[ANCHOR.hand_r, 'RightLowerArm'], [ANCHOR.hand_l, 'LeftLowerArm'], [ANCHOR.foot_l, 'LeftLowerLeg'], [ANCHOR.foot_r, 'RightLowerLeg']] as const) {
    if (has(bone)) b.anchorPoint(id, tail(bone));
  }
  let minY = Infinity, maxY = -Infinity, r = 0;
  for (let i = 0; i < track.bones.length; i++) {
    const y = track.pos[(tick * track.bones.length + i) * 3 + 1];
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  for (const c of preset.capsules) r = Math.max(r, c.radius);
  const root = boneXf(track, tick, track.bones[0]).pos;
  if (has('Head')) maxY = Math.max(maxY, tail('Head')[1]);
  b.anchorBox(ANCHOR.hurtbox, [root[0] - r, Math.max(0, root[1]), root[2] - r], [root[0] + r, maxY, root[2] + r]);
}

/** Smallest caliper width of a closed ring in the plane across `axis`. */
function minCaliper(pts: Vec3[], axis: Vec3): number {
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

export interface LimbRingTelemetry {
  tube: string;
  ring: number;
  rest_width_m: number;
  min_width_m: number;
}

/**
 * Width of every loft span's mid cross-section over the whole clip against the same
 * span in the rest pose (gate 4 requires >= 85%). `rest` is a track of the rest pose.
 */
export function measureLimbRings(preset: RigPreset, track: PosedRigTrack, rest: PosedRigTrack): LimbRingTelemetry[] {
  const out: LimbRingTelemetry[] = [];
  const mid = (a: Ring, b: Ring): { pts: Vec3[]; axis: Vec3 } => ({
    pts: a.pts.map((p, i) => [(p[0] + b.pts[i][0]) / 2, (p[1] + b.pts[i][1]) / 2, (p[2] + b.pts[i][2]) / 2] as Vec3),
    // Across the blended tube direction; rings that share a centre (joint rings) still have one.
    axis: vNormalize([a.normal[0] + b.normal[0], a.normal[1] + b.normal[1], a.normal[2] + b.normal[2]], vNormalize(vSub(b.centre, a.centre), [0, 1, 0])),
  });
  for (const tube of preset.tubes) {
    const restRings = tubeRings(preset, { ...tube, cap_start: 'none', cap_end: 'none' }, rest, 0);
    const spans = restRings.length - 1;
    const restW: number[] = [];
    const minW: number[] = new Array(spans).fill(Infinity);
    for (let r = 0; r < spans; r++) {
      const m = mid(restRings[r], restRings[r + 1]);
      restW.push(minCaliper(m.pts, m.axis));
    }
    for (let t = 0; t < track.n_ticks; t++) {
      const rings = tubeRings(preset, { ...tube, cap_start: 'none', cap_end: 'none' }, track, t);
      for (let r = 0; r < spans; r++) {
        const m = mid(rings[r], rings[r + 1]);
        minW[r] = Math.min(minW[r], minCaliper(m.pts, m.axis));
      }
    }
    for (let r = 0; r < spans; r++) out.push({ tube: tube.id, ring: r, rest_width_m: restW[r], min_width_m: minW[r] });
  }
  return out;
}

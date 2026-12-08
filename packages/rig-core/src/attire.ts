/**
 * Attire and anatomy layering, texel-budgeted.
 *
 * - Paint layers: zero thickness, a repaint of loft quads chosen in (u, theta) loft space
 *   (wraps, ties, boots, trousers, the tunic body at the 48 tier). No geometry, no z-fighting.
 * - Shell layers: a second surface offset >= 0.75 texel along the ring normal, the body faces
 *   under it culled, with a deterministic ragged hem (the torn charcoal tunic).
 * - Attachments: rigid shapes riding one bone (Hair B clumps, armour plates).
 * - Surface strokes: anatomy lines pinned to the loft surface, depth-tested by the renderer so
 *   a line on the far side of the body is never drawn.
 */
import {
  OCCLUSION_GROUP,
  PART_CLASS,
  STROKE_FLAG,
  TAU,
  TRI_FLAG,
  Xoshiro128,
  acos,
  cos,
  qMul,
  qRotate,
  sin,
  vAdd,
  vAddScaled,
  vCross,
  vDot,
  vLen,
  vNormalize,
  vScale,
  vSub,
  type AttireLayer,
  type FrameSceneBuilder,
  type PosedRigTrack,
  type Quat,
  type RigPreset,
  type SurfaceStroke,
  type TriAttrs,
  type TubeSpec,
  type Vec3,
} from '@sakugra/contracts';
import { HAKAMA, HAORI, SANDOGASA, SHIN_HANGA_PIECES, TABI_GETA, type ShinHangaMaterials, type ShinHangaPiece } from './attireShinHanga.ts';
import { RING_KIND, rigIndex, tubeLength, tubeU, type LoftQuad, type LoftRingEx, type QuadShader } from './deform.ts';
import { PART } from './humanoid.ts';
import { QI } from './mathx.ts';
import { boneXf, toWorld } from './rig.ts';

export * from './attireShinHanga.ts';

/** Shell layers must sit at least this far off the body, texels. */
export const SHELL_MIN_OFFSET_TEXELS = 0.75;
/** Ragged hems must swing at least this much, px. */
export const HEM_MIN_NOISE_PX = 2;

/** Loft-space u of a point `s` along `bone` on a tube (rest arc length, 0..1 between the first and last ring). */
export function uAt(preset: RigPreset, tube: TubeSpec, bone: string, s: number): number {
  const ix = rigIndex(preset);
  let acc = 0;
  let first: number | null = null;
  const seen = new Set<string>();
  let at: number | null = null;
  let last = 0;
  for (const r of tube.rings) {
    const L = ix.length[ix.byName.get(r.bone)!];
    if (!seen.has(r.bone)) {
      seen.add(r.bone);
      if (r.bone === bone) at = acc + s * L;
      acc += L;
    }
    const pos = acc - L + r.s * L;
    if (first === null) first = pos;
    last = pos;
  }
  if (at === null || first === null) throw new Error(`tube ${tube.id} does not run along ${bone}`);
  return (at - first) / (last - first);
}

function inTheta(theta: number, range: readonly [number, number] | undefined): boolean {
  if (!range) return true;
  const t = ((theta % 360) + 360) % 360;
  const a = ((range[0] % 360) + 360) % 360;
  const b = ((range[1] % 360) + 360) % 360;
  if (range[1] - range[0] >= 360) return true;
  return a <= b ? t >= a && t <= b : t >= a || t <= b;
}

const inU = (u: number, range: readonly [number, number] | undefined): boolean => !range || (u >= range[0] && u <= range[1]);

/** The paint layer that owns a quad, or null. Highest layer_priority wins; later layers win ties. */
export function paintAt(layers: AttireLayer[], tubeId: string, u: number, theta_deg: number): AttireLayer | null {
  let best: AttireLayer | null = null;
  for (const l of layers) {
    if (l.kind !== 'paint' || l.tube !== tubeId || !inU(u, l.u_range) || !inTheta(theta_deg, l.theta_range_deg)) continue;
    if (!best || l.layer_priority >= best.layer_priority) best = l;
  }
  return best;
}

/** Highest base-ring u a shell layer reaches on its tube (the shell's top edge sits on that ring). */
export function shellTopU(preset: RigPreset, layer: AttireLayer, tube: TubeSpec): number {
  const hi = (layer.u_range ?? [0, 1])[1];
  let top = 0;
  for (const u of tubeU(preset, tube)) if (u <= hi + 1e-9 && u > top) top = u;
  return top;
}

/** True when a shell layer covers this loft quad, so the body face under it is culled. */
export function shellCovers(preset: RigPreset, q: LoftQuad): boolean {
  if (q.cap) return false;
  for (const l of preset.layers) {
    if (l.kind !== 'shell' || l.tube !== q.tube.id) continue;
    if (q.u < shellTopU(preset, l, q.tube) - 1e-9 && inTheta(q.theta_deg, l.theta_range_deg)) return true;
  }
  return false;
}

/** QuadShader for a preset: paint layers repaint, shell layers cull the body faces they cover. */
export function attireShader(preset: RigPreset, opts: { cullUnderShells?: boolean } = {}): QuadShader {
  const cull = opts.cullUnderShells ?? true;
  return (q: LoftQuad, base: TriAttrs): TriAttrs | null => {
    if (cull && shellCovers(preset, q)) return null;
    const paint = paintAt(preset.layers, q.tube.id, q.u, q.theta_deg);
    if (!paint) return base;
    return { ...base, materialId: paint.material, ...(paint.part_class !== undefined ? { partClass: paint.part_class } : {}) };
  };
}

export interface TexelBudgetLine {
  layer: string;
  kind: string;
  /** Height of the band along the tube and width around it, texels. */
  along_px: number;
  around_px: number;
  ok: boolean;
  reason: string;
}

/**
 * The live texel calculator for attire: a paint band thinner than one texel flickers between
 * directions, a shell closer than 0.75 texel z-fights, a hem noise under 2 px does not read.
 */
export function texelBudget(preset: RigPreset): TexelBudgetLine[] {
  const out: TexelBudgetLine[] = [];
  const mpt = preset.metres_per_texel;
  for (const l of preset.layers) {
    if (l.kind === 'attachment') continue;
    const tube = preset.tubes.find((t) => t.id === l.tube);
    if (!tube) {
      out.push({ layer: l.id, kind: l.kind, along_px: 0, around_px: 0, ok: false, reason: `unknown tube ${l.tube}` });
      continue;
    }
    const us = tubeU(preset, tube);
    const r = l.u_range ?? [0, 1];
    const along = ((r[1] - r[0]) * tubeLength(preset, tube)) / mpt;
    // Mean girth of the rings the band crosses.
    let girth = 0;
    let n = 0;
    tube.rings.forEach((ring, i) => {
      if (us[i] >= r[0] - 1e-9 && us[i] <= r[1] + 1e-9) {
        girth += ring.rx + ring.rz;
        n++;
      }
    });
    if (n === 0) {
      const mid = (r[0] + r[1]) / 2;
      let bi = 0;
      us.forEach((u, i) => {
        if (Math.abs(u - mid) < Math.abs(us[bi] - mid)) bi = i;
      });
      girth = tube.rings[bi].rx + tube.rings[bi].rz;
      n = 1;
    }
    const th = l.theta_range_deg ? Math.min(360, l.theta_range_deg[1] - l.theta_range_deg[0]) : 360;
    const around = ((girth / n) * (th / 360) * 3.141592653589793) / mpt;
    let ok = along >= 1 && around >= 1;
    let reason = ok ? '' : `band is ${along.toFixed(2)} x ${around.toFixed(2)} px (needs >= 1 px each way)`;
    if (l.kind === 'shell') {
      if ((l.offset_texels ?? 0) < SHELL_MIN_OFFSET_TEXELS) {
        ok = false;
        reason = `shell offset ${(l.offset_texels ?? 0).toFixed(2)} texel (needs >= ${SHELL_MIN_OFFSET_TEXELS})`;
      } else if ((l.hem_noise_px ?? 0) > 0 && (l.hem_noise_px ?? 0) < HEM_MIN_NOISE_PX) {
        ok = false;
        reason = `hem noise ${(l.hem_noise_px ?? 0).toFixed(2)} px (needs >= ${HEM_MIN_NOISE_PX})`;
      }
    }
    out.push({ layer: l.id, kind: l.kind, along_px: along, around_px: around, ok, reason });
  }
  return out;
}

// ---------------------------------------------------------------- shells

/** Geometry a shell layer needs beyond the contract's AttireLayer (see PROPOSED_CONTRACT_DELTA.md). */
export interface ShellParams {
  /** Layer id this belongs to. */
  id: string;
  /** How far the hem hangs past the tube's first ring, metres (the skirt of a tunic). */
  skirt_m: number;
  /** Radial flare of the skirt at the hem against the first ring (1 = straight). */
  skirt_flare: number;
  /** Rings in the skirt. */
  skirt_rings: number;
  /** Capsule ids (preset.capsules) the skirt drapes over instead of passing through. */
  drape_over: string[];
  part_id: number;
}

/** A rigid shape riding one bone. */
export interface AttachmentSpec {
  id: string;
  bone: string;
  /** `ellipsoid`: radii = size. `cone`: base radii size[0], size[2], length size[1] along +Y. */
  shape: 'ellipsoid' | 'cone';
  /** Bone-local centre (ellipsoid) or base centre (cone), metres. */
  pos: Vec3;
  rot: Quat;
  size: Vec3;
  /** Ellipsoid only: keep the part with local y >= cut_y * size[1] (a dome); -1 keeps all. */
  cut_y: number;
  material: number;
  occlusion_group: number;
  part_class: number;
  part_id: number;
  layer_priority: number;
}

export interface RigExtras {
  shells: ShellParams[];
  attachments: AttachmentSpec[];
}

export const NO_EXTRAS: RigExtras = { shells: [], attachments: [] };

/** Deterministic hem profile: one offset per ring vertex, in [-1, 1], with two deep tears. */
export function hemProfile(n: number, seed: number): number[] {
  const rng = new Xoshiro128(seed >>> 0);
  const out: number[] = [];
  for (let k = 0; k < n; k++) out.push(rng.range(-1, 1));
  // Alternate the sign of weak neighbours so the hem never runs flat for more than two vertices.
  for (let k = 1; k < n; k++) if (Math.abs(out[k] - out[k - 1]) < 0.5) out[k] = out[k - 1] > 0 ? out[k] - 0.9 : out[k] + 0.9;
  for (let k = 0; k < n; k++) out[k] = out[k] < -1 ? -1 : out[k] > 1 ? 1 : out[k];
  const tear = rng.nextInt(n);
  out[tear] = -1;
  out[(tear + Math.floor(n / 2) + 1) % n] = -1;
  return out;
}

/** Slack between a draped skirt and the limb under it, texels (covers the chord sag between skirt vertices). */
export const DRAPE_MARGIN_TEXELS = 0.4;

/**
 * Radius a skirt keeps clear around a bone: the widest loft ring on that bone, or the cloth
 * collision capsule if that is wider. The capsules are slimmer than the lofts they stand for,
 * so draping over the capsule alone lets the thigh show through the cloth.
 */
export function drapeRadius(preset: RigPreset, bone: string, capsuleRadius: number): number {
  let r = capsuleRadius;
  for (const t of preset.tubes) for (const ring of t.rings) if (ring.bone === bone) r = Math.max(r, ring.rx, ring.rz);
  return r;
}

/**
 * Append one shell layer: the loft rings inside its u range pushed out along the ring plane
 * by `offset_texels`, tapered onto the body at the top edge, plus the skirt rings below the
 * tube's first ring ending in the ragged hem. Returns the highest u the shell covers.
 */
export function appendShell(b: FrameSceneBuilder, preset: RigPreset, layer: AttireLayer, params: ShellParams, tube: TubeSpec, rings: LoftRingEx[], track: PosedRigTrack, tick: number): void {
  const mpt = preset.metres_per_texel;
  const off = (layer.offset_texels ?? SHELL_MIN_OFFSET_TEXELS) * mpt;
  const n = tube.verts_per_ring;
  const range = layer.u_range ?? [0, 1];
  const body = rings.filter((r) => r.kind !== RING_KIND.cap && r.u >= -1e-9 && r.u <= range[1] + 1e-9);
  if (body.length < 2) return;
  const hem = hemProfile(n, layer.seed ?? 1);
  const amp = (layer.hem_noise_px ?? 0) * mpt * 0.5;
  const loops: { pts: Vec3[]; centre: Vec3 }[] = [];
  // Skirt: rigid to the first ring's frame, hanging below it.
  const first = body[0];
  const down: Vec3 = [-first.normal[0], -first.normal[1], -first.normal[2]];
  const caps = params.drape_over.map((id) => preset.capsules.find((c) => c.id === id)).filter((c): c is NonNullable<typeof c> => !!c);
  // Each limb the skirt drapes over, as a chain of spheres along its capsule axis.
  const DRAPE_SPHERES = 8;
  const spheres: { c: Vec3; r: number }[] = [];
  const chain = (bone: string, a: Vec3, e: Vec3, radius: number): void => {
    const xf = boneXf(track, tick, bone);
    const wa = toWorld(xf, a), we = toWorld(xf, e);
    const r = drapeRadius(preset, bone, radius) + off + DRAPE_MARGIN_TEXELS * mpt;
    for (let i = 0; i <= DRAPE_SPHERES; i++) spheres.push({ c: vAdd(vScale(wa, 1 - i / DRAPE_SPHERES), vScale(we, i / DRAPE_SPHERES)), r });
  };
  const listed = new Set(caps.map((c) => c.bone));
  for (const c of caps) {
    chain(c.bone, c.a as Vec3, c.b as Vec3, c.radius);
    // The next bone down the limb is draped too (the shin under a tunic, the foot under a
    // robe), so a raised knee or a kicked-back heel never comes through the cloth.
    for (const child of preset.skeleton.bones) {
      if (child.parent !== c.bone || listed.has(child.name)) continue;
      if (!preset.tubes.some((t) => t.rings.some((ring) => ring.bone === child.name))) continue;
      chain(child.name, [0, 0, 0], [0, child.length, 0], 0);
    }
  }
  // Drape: a vertex slides out along its own spoke until the shell clears every limb sphere.
  // Each vertex answers for the whole fan of directions between its two neighbours (sampled
  // at 5 angles about the loop axis), and the result is divided by cos(pi/n) for the chord
  // between vertices, so a limb can never slip out between two shell vertices.
  const FAN = [-1, -0.5, 0, 0.5, 1].map((f) => {
    const a = (TAU * f) / n;
    return [cos(a), sin(a)] as const;
  });
  const chord = cos(3.141592653589793 / n);
  const drape = (origin: Vec3, dirOut: Vec3, axis: Vec3, rho0: number): number => {
    let rho = rho0;
    const side = vCross(axis, dirOut);
    for (const [ca, sa] of FAN) {
      const u = vAdd(vScale(dirOut, ca), vScale(side, sa));
      for (const s of spheres) {
        const rel = vSub(s.c, origin);
        const along = vDot(rel, u);
        if (along <= 0) continue;
        const perp = vLen(vAddScaled(rel, u, -along));
        if (perp >= s.r) continue;
        const need = (along + Math.sqrt(s.r * s.r - perp * perp)) / chord;
        if (need > rho) rho = need;
      }
    }
    return rho;
  };
  for (let j = params.skirt_rings; j >= 1; j--) {
    const f = j / params.skirt_rings;
    const flare = 1 + (params.skirt_flare - 1) * f;
    const pts: Vec3[] = [];
    for (let k = 0; k < n; k++) {
      const radial = vSub(first.pts[k], first.centre);
      const len = vLen(radial);
      const dirOut = vScale(radial, 1 / (len || 1));
      // The hem ring carries the ragged profile; rings above it hang straight.
      const drop = params.skirt_m * f + (j === params.skirt_rings ? hem[k] * amp : 0);
      const origin = vAddScaled(first.centre, down, drop);
      pts.push(vAddScaled(origin, dirOut, drape(origin, dirOut, down, len * flare + off)));
    }
    loops.push({ pts, centre: vAddScaled(first.centre, down, params.skirt_m * f) });
  }
  body.forEach((r, i) => {
    // The last ring tapers onto the body so the shell closes at its top edge.
    const o = i === body.length - 1 ? 0.15 * off : off;
    // The rings over the pelvis drape over the hip joints too (the leg roots are wider than the pelvis).
    const overHips = i < 2 && i < body.length - 1;
    loops.push({
      pts: r.pts.map((p) => {
        const radial = vSub(p, r.centre);
        const dirOut = vNormalize(radial, r.normal);
        const rho0 = vLen(radial) + o;
        return vAddScaled(r.centre, dirOut, overHips ? drape(r.centre, dirOut, r.normal, rho0) : rho0);
      }),
      centre: r.centre,
    });
  });
  const verts: Vec3[] = [];
  for (const l of loops) verts.push(...l.pts);
  const normals: Vec3[] = verts.map(() => [0, 0, 0]);
  const tris: [number, number, number][] = [];
  const thetaOk = (k: number): boolean => inTheta((360 * (k + 0.5)) / n, layer.theta_range_deg);
  for (let r = 0; r + 1 < loops.length; r++) {
    const inside: Vec3 = vScale(vAdd(loops[r].centre, loops[r + 1].centre), 0.5);
    for (let k = 0; k < n; k++) {
      if (!thetaOk(k)) continue;
      const a = r * n + k, bq = r * n + ((k + 1) % n), c = (r + 1) * n + ((k + 1) % n), d = (r + 1) * n + k;
      for (const [i0, i1, i2] of [[a, bq, c], [a, c, d]] as const) {
        const fn = vCross(vSub(verts[i1], verts[i0]), vSub(verts[i2], verts[i0]));
        const centroid = vScale(vAdd(vAdd(verts[i0], verts[i1]), verts[i2]), 1 / 3);
        const outward = vDot(fn, vSub(centroid, inside)) >= 0;
        tris.push(outward ? [i0, i1, i2] : [i0, i2, i1]);
        for (const v of [i0, i1, i2]) {
          normals[v][0] += outward ? fn[0] : -fn[0];
          normals[v][1] += outward ? fn[1] : -fn[1];
          normals[v][2] += outward ? fn[2] : -fn[2];
        }
      }
    }
  }
  const base = b.vertexCount;
  verts.forEach((v, i) => b.vertex(v, vNormalize(normals[i], vNormalize(vSub(v, loops[Math.floor(i / n)].centre), [0, 0, 1]))));
  const at: TriAttrs = { partId: params.part_id, occlusionGroup: tube.occlusion_group, materialId: layer.material, layerPriority: layer.layer_priority, partClass: layer.part_class ?? PART_CLASS.attire, flags: TRI_FLAG.double_sided | TRI_FLAG.shell };
  for (const [a, bq, c] of tris) b.triangle(base + a, base + bq, base + c, at);
}

// ------------------------------------------------------------ attachments

/** Append a rigid attachment in its bone's frame. */
export function appendAttachment(b: FrameSceneBuilder, a: AttachmentSpec, track: PosedRigTrack, tick: number): void {
  const xf = boneXf(track, tick, a.bone);
  const rot = qMul(xf.rot, a.rot);
  const origin = toWorld(xf, a.pos);
  const at: TriAttrs = { partId: a.part_id, occlusionGroup: a.occlusion_group, materialId: a.material, layerPriority: a.layer_priority, partClass: a.part_class };
  const world = (p: Vec3): Vec3 => vAdd(origin, qRotate(rot, p));
  const seg = a.shape === 'cone' ? 6 : 12;
  if (a.shape === 'cone') {
    const baseIdx = b.vertexCount;
    for (let k = 0; k < seg; k++) {
      const th = (TAU * k) / seg;
      const p: Vec3 = [a.size[0] * cos(th), 0, a.size[2] * sin(th)];
      b.vertex(world(p), vNormalize(qRotate(rot, [cos(th), 0.35, sin(th)])));
    }
    const tip = b.vertex(world([0, a.size[1], 0]), vNormalize(qRotate(rot, [0, 1, 0])));
    const root = b.vertex(world([0, 0, 0]), vNormalize(qRotate(rot, [0, -1, 0])));
    for (let k = 0; k < seg; k++) {
      b.triangle(baseIdx + ((k + 1) % seg), baseIdx + k, tip, at);
      b.triangle(baseIdx + k, baseIdx + ((k + 1) % seg), root, at);
    }
    return;
  }
  // Ellipsoid as latitude rings from the top pole down to the cut plane.
  const lat = 6;
  const yCut = a.cut_y < -1 ? -1 : a.cut_y > 0.95 ? 0.95 : a.cut_y;
  const loops: number[][] = [];
  const top = b.vertex(world([0, a.size[1], 0]), vNormalize(qRotate(rot, [0, 1, 0])));
  for (let j = 1; j <= lat; j++) {
    // Latitudes spaced in angle between the pole and the cut plane.
    const yn = cos((j / lat) * acos(yCut));
    const rr = Math.sqrt(Math.max(0, 1 - yn * yn));
    const loop: number[] = [];
    for (let k = 0; k < seg; k++) {
      const th = (TAU * k) / seg;
      const unit: Vec3 = [rr * cos(th), yn, rr * sin(th)];
      const nrm: Vec3 = [unit[0] / a.size[0], unit[1] / a.size[1], unit[2] / a.size[2]];
      loop.push(b.vertex(world([unit[0] * a.size[0], unit[1] * a.size[1], unit[2] * a.size[2]]), vNormalize(qRotate(rot, vNormalize(nrm)))));
    }
    loops.push(loop);
  }
  const flags = yCut > -1 ? TRI_FLAG.double_sided : 0;
  const att = { ...at, flags };
  for (let k = 0; k < seg; k++) b.triangle(top, loops[0][(k + 1) % seg], loops[0][k], att);
  for (let j = 0; j + 1 < lat; j++) {
    for (let k = 0; k < seg; k++) {
      const k1 = (k + 1) % seg;
      b.triangle(loops[j][k], loops[j][k1], loops[j + 1][k1], att);
      b.triangle(loops[j][k], loops[j + 1][k1], loops[j + 1][k], att);
    }
  }
}

// --------------------------------------------------------- surface strokes

/** World point on the deformed loft surface at loft-space (u, theta), lifted `lift` metres off it. */
export function surfacePoint(tube: TubeSpec, rings: LoftRingEx[], u: number, theta_deg: number, lift: number): { p: Vec3; n: Vec3 } {
  const body = rings.filter((r) => r.kind !== RING_KIND.cap);
  let i = 0;
  while (i + 2 < body.length && body[i + 1].u < u) i++;
  const a = body[i];
  const c = body[i + 1];
  const f = c.u > a.u ? Math.min(1, Math.max(0, (u - a.u) / (c.u - a.u))) : 0;
  const n = tube.verts_per_ring;
  const t = ((((theta_deg % 360) + 360) % 360) / 360) * n;
  const k = Math.floor(t) % n;
  const g = t - Math.floor(t);
  const onRing = (r: LoftRingEx): Vec3 => vAdd(vScale(r.pts[k], 1 - g), vScale(r.pts[(k + 1) % n], g));
  const pa = onRing(a);
  const pc = onRing(c);
  const p = vAdd(vScale(pa, 1 - f), vScale(pc, f));
  const centre = vAdd(vScale(a.centre, 1 - f), vScale(c.centre, f));
  const nrm = vNormalize(vSub(p, centre), a.normal);
  return { p: vAddScaled(p, nrm, lift), n: nrm };
}

/** Append one anatomy stroke as depth-tested segments riding the loft surface. */
export function appendSurfaceStroke(b: FrameSceneBuilder, preset: RigPreset, s: SurfaceStroke, tube: TubeSpec, rings: LoftRingEx[], lift_m: number): void {
  const part = PART.torso;
  for (let i = 0; i + 1 < s.points.length; i++) {
    const a = surfacePoint(tube, rings, s.points[i].u, s.points[i].theta_deg, lift_m);
    const c = surfacePoint(tube, rings, s.points[i + 1].u, s.points[i + 1].theta_deg, lift_m);
    b.stroke(a.p, c.p, { partId: part, occlusionGroup: tube.occlusion_group, materialId: s.material, layerPriority: s.layer_priority, partClass: tube.part_class, widthPx: s.width_px, flags: STROKE_FLAG.depth_test });
  }
  void preset;
}

// ------------------------------------------------------ shin-hanga presets

/**
 * Dress a humanoid in Shin-hanga pieces: paint / shell / attachment layers and pleat strokes go
 * on the preset, the shell and attachment geometry into `extras` (rendered by appendShell /
 * appendAttachment and the attireShader like every other layer).
 */
export function dressShinHanga(preset: RigPreset, extras: RigExtras, mats: ShinHangaMaterials, pieces: readonly ShinHangaPiece[] = SHIN_HANGA_PIECES): void {
  const tube = (id: string): TubeSpec => {
    const t = preset.tubes.find((x) => x.id === id);
    if (!t) throw new Error(`no tube ${id}`);
    return t;
  };
  const boneLen = (name: string): number => {
    const b = preset.skeleton.bones.find((x) => x.name === name);
    if (!b) throw new Error(`no bone ${name}`);
    return b.length;
  };
  const u = (tid: string, at: readonly [string, number]): number => uAt(preset, tube(tid), at[0], at[1]);
  const paint = (id: string, tid: string, u0: number, u1: number, material: number, priority: number): void => {
    preset.layers.push({ id, kind: 'paint', tube: tid, material, u_range: [u0, u1], layer_priority: priority });
  };
  const crease = (id: string, tid: string, u0: number, u1: number, theta: number): void => {
    preset.strokes.push({ id, tube: tid, points: [{ u: u0, theta_deg: theta }, { u: u1, theta_deg: theta }], width_px: 1, material: mats.crease, layer_priority: 5 });
  };
  const attach = (a: Omit<AttachmentSpec, 'rot' | 'cut_y' | 'occlusion_group' | 'part_class' | 'layer_priority'>): void => {
    preset.layers.push({ id: a.id, kind: 'attachment', bone: a.bone, material: a.material, layer_priority: 4, part_class: PART_CLASS.attire });
    extras.attachments.push({ ...a, rot: QI, cut_y: -1, occlusion_group: OCCLUSION_GROUP.attachment, part_class: PART_CLASS.attire, layer_priority: 4 });
  };
  const sides = [['Left', 'l'], ['Right', 'r']] as const;
  const want = new Set(pieces);

  if (want.has('sandogasa')) {
    const headR = Math.max(...tube('trunk').rings.filter((r) => r.bone === 'Head').map((r) => Math.max(r.rx, r.rz)));
    const brim = SANDOGASA.brimOfHeadR * headR;
    attach({ id: 'sandogasa', bone: 'Head', shape: 'cone', pos: [0, SANDOGASA.seatAt * boneLen('Head'), 0], size: [brim, SANDOGASA.crownOfHeadR * headR, brim], material: mats.straw, part_id: PART.hair });
  }
  if (want.has('haori')) {
    paint('haori_kosode', 'trunk', u('trunk', HAKAMA.waist), u('trunk', ['Neck', 0.3]), mats.kosode, 1);
    const trunkLen = ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head'].reduce((a, b) => a + boneLen(b), 0);
    const skirt = HAORI.skirtOfUpperLeg * boneLen('LeftUpperLeg');
    const [open0, open1] = HAORI.openFrontDeg;
    preset.layers.push({ id: 'haori', kind: 'shell', tube: 'trunk', material: mats.coat, u_range: [-skirt / trunkLen, u('trunk', HAORI.top)], theta_range_deg: [open1, open0 + 360], offset_texels: HAORI.offsetTexels, hem_noise_px: 0, layer_priority: 3, part_class: PART_CLASS.attire, seed: 1 });
    extras.shells.push({ id: 'haori', skirt_m: skirt, skirt_flare: HAORI.flare, skirt_rings: 3, drape_over: ['thigh_l', 'thigh_r'], part_id: PART.shell });
    for (const [side, p] of sides) paint(`haori_sleeve_${p}`, `arm_${p}`, 0, u(`arm_${p}`, [`${side}${HAORI.sleeveTo[0]}`, HAORI.sleeveTo[1]]), mats.coat, 3);
  }
  if (want.has('hakama')) {
    paint('hakama_seat', 'trunk', 0, u('trunk', HAKAMA.waist), mats.hakama, 2);
    for (const [side, p] of sides) {
      const hem = u(`leg_${p}`, [`${side}${HAKAMA.hem[0]}`, HAKAMA.hem[1]]);
      paint(`hakama_leg_${p}`, `leg_${p}`, 0, hem, mats.hakama, 2);
      const top = u(`leg_${p}`, [`${side}UpperLeg`, 0.15]);
      HAKAMA.pleatThetasDeg.forEach((th, i) => crease(`hakama_pleat_${p}_${i}`, `leg_${p}`, top, hem, th));
    }
  }
  if (want.has('tabi_geta')) {
    for (const [side, p] of sides) {
      const legId = `leg_${p}`;
      paint(`tabi_${p}`, legId, u(legId, [`${side}${HAKAMA.hem[0]}`, HAKAMA.hem[1]]), 1, mats.tabi, 2);
      // The split runs toward the big toe: the inner side is -X on the left foot, +X on the right.
      crease(`tabi_split_${p}`, legId, u(legId, [`${side}Toes`, TABI_GETA.toeSplitFrom]), 1, 90 + (p === 'l' ? 1 : -1) * TABI_GETA.toeSplitInsetDeg);
      const foot = tube(legId).rings.filter((r) => r.bone === `${side}Foot`);
      const soleZ = Math.min(...foot.map((r) => r.offset[1] - r.rz));
      const halfW = Math.max(...foot.map((r) => r.rx)) * TABI_GETA.getaWidthOfFoot;
      const len = boneLen(`${side}Foot`);
      const th = TABI_GETA.getaThicknessM;
      attach({ id: `geta_${p}`, bone: `${side}Foot`, shape: 'ellipsoid', pos: [0, len * 0.55, soleZ - th / 2], size: [halfW, len * TABI_GETA.getaLengthOfFoot, th / 2], material: mats.geta, part_id: p === 'l' ? PART.foot_l : PART.foot_r });
    }
  }
}

export { OCCLUSION_GROUP };

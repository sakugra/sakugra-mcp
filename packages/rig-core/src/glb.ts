/**
 * Binary glTF 2.0 (.glb) exporter for a cast preset: the dressed character in its rest pose
 * as one skinned mesh on the full humanoid skeleton, with the CF_ sockets as nodes and any
 * number of MotionClips as animations.
 *
 * Pure TypeScript, no Node or DOM imports. The bytes are deterministic: fixed JSON key order,
 * float32 through Math.fround, detMath for the one colour-space conversion, no dates.
 *
 * What the file is and is not:
 * - The skin is rigid per loft ring (every vertex follows one bone). The engine's swing-twist
 *   law (twist spread along a bone, swept joint rings) is baked into the rest shape only; a
 *   DCC that poses the .glb gets ordinary linear skinning.
 * - Materials are flat colours: one glTF material per palette ramp, base colour taken from
 *   the middle of the ramp, emissive ramps exported as emissive.
 * - Animations carry the clip's keys with LINEAR interpolation (the engine's C1 spline is
 *   not reproduced), plus a closing key for looping clips.
 * - Strokes, emission primitives, smears and anchors are sprite-pipeline features and are
 *   not exported.
 */
import {
  FrameSceneBuilder,
  PALETTES,
  RAMP_SPECS,
  TRI_FLAG,
  paletteRgb,
  pow,
  qMul,
  qRotate,
  type FrameScene,
  type MotionClip,
  type Quat,
  type RigPreset,
  type Vec3,
  type WeaponSpec,
} from '@sakugra/contracts';
import { appendAttachment, appendShell, attireShader } from './attire.ts';
import { RING_KIND, appendLoft, loftRings, rigIndex, type LoftRingEx } from './deform.ts';
import { Poser, assembleClip } from './pose.ts';
import { castExtras, type CastExtras } from './presets.ts';
import { poseTrack } from './rig.ts';
import { WEAPON_SWITCH_BASE, appendWeaponEx } from './weapons.ts';

export interface GlbOptions {
  /** Clips exported as glTF animations (bones the skeleton does not have are skipped). */
  clips?: MotionClip[];
  /** Weapons exported as rigid meshes on their socket bones (crystal geometry only). */
  weapons?: WeaponSpec[];
  /** Attire geometry; defaults to the cast registry entry of the preset. */
  extras?: CastExtras;
  /** Body only: no paint, shells or attachments. */
  bare?: boolean;
}

export const GLB_GENERATOR = 'sakugra rig-core glb exporter';

const GL = { FLOAT: 5126, UNSIGNED_BYTE: 5121, UNSIGNED_SHORT: 5123, UNSIGNED_INT: 5125, ARRAY_BUFFER: 34962, ELEMENT_ARRAY_BUFFER: 34963, TRIANGLES: 4 } as const;

interface Mesh {
  pos: number[];
  nrm: number[];
  joint: number[];
  /** Triangles per material id. */
  tris: Map<number, number[]>;
  doubleSided: Set<number>;
}

function addScene(mesh: Mesh, sc: FrameScene, jointOf: (vertex: number) => number): void {
  const base = mesh.pos.length / 3;
  const nv = sc.positions.length / 3;
  for (let i = 0; i < nv; i++) {
    mesh.pos.push(sc.positions[i * 3], sc.positions[i * 3 + 1], sc.positions[i * 3 + 2]);
    mesh.nrm.push(sc.normals[i * 3], sc.normals[i * 3 + 1], sc.normals[i * 3 + 2]);
    mesh.joint.push(jointOf(i));
  }
  for (let t = 0; t < sc.triMaterialId.length; t++) {
    const m = sc.triMaterialId[t];
    let list = mesh.tris.get(m);
    if (!list) mesh.tris.set(m, (list = []));
    list.push(base + sc.indices[t * 3], base + sc.indices[t * 3 + 1], base + sc.indices[t * 3 + 2]);
    if (sc.triFlags[t] & TRI_FLAG.double_sided) mesh.doubleSided.add(m);
  }
}

/** sRGB byte to linear float (glTF colour factors are linear). */
function linear(byte: number): number {
  const c = byte / 255;
  return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

/** Column-major inverse of a rigid transform (rotation q, translation p). */
function inverseRigid(q: Quat, p: Vec3): number[] {
  const x = qRotate(q, [1, 0, 0]);
  const y = qRotate(q, [0, 1, 0]);
  const z = qRotate(q, [0, 0, 1]);
  // R has columns x, y, z; R^T has them as rows. Translation is -R^T p.
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -(x[0] * p[0] + x[1] * p[1] + x[2] * p[2]), -(y[0] * p[0] + y[1] * p[1] + y[2] * p[2]), -(z[0] * p[0] + z[1] * p[1] + z[2] * p[2]), 1];
}

class BinWriter {
  private parts: Uint8Array[] = [];
  private len = 0;
  readonly views: { buffer: 0; byteOffset: number; byteLength: number; target?: number }[] = [];
  private pad(): void {
    const r = this.len % 4;
    if (r) {
      this.parts.push(new Uint8Array(4 - r));
      this.len += 4 - r;
    }
  }
  private view(bytes: Uint8Array, target?: number): number {
    this.pad();
    this.views.push({ buffer: 0, byteOffset: this.len, byteLength: bytes.length, ...(target ? { target } : {}) });
    this.parts.push(bytes);
    this.len += bytes.length;
    return this.views.length - 1;
  }
  f32(values: number[], target?: number): number {
    const out = new Uint8Array(values.length * 4);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < values.length; i++) dv.setFloat32(i * 4, Math.fround(values[i]), true);
    return this.view(out, target);
  }
  u32(values: number[], target?: number): number {
    const out = new Uint8Array(values.length * 4);
    const dv = new DataView(out.buffer);
    for (let i = 0; i < values.length; i++) dv.setUint32(i * 4, values[i], true);
    return this.view(out, target);
  }
  u8(values: number[], target?: number): number {
    return this.view(Uint8Array.from(values), target);
  }
  finish(): Uint8Array {
    this.pad();
    const out = new Uint8Array(this.len);
    let o = 0;
    for (const p of this.parts) {
      out.set(p, o);
      o += p.length;
    }
    return out;
  }
}

/** A clip of one key holding the rest pose, to get the rest transforms through the shared FK. */
function restPoseClip(preset: RigPreset): MotionClip {
  return assembleClip(preset, { id: 'rest', fps: 10, periodic: false, cell: [preset.cell[0], preset.cell[1]] }, [new Poser(preset).key({ contact_l: true, contact_r: true })]);
}

/** Export a preset as a binary glTF 2.0 file. */
export function exportGlb(preset: RigPreset, o: GlbOptions = {}): Uint8Array {
  const ix = rigIndex(preset);
  const bones = preset.skeleton.bones;
  const jointIndex = (bone: string): number => {
    const j = ix.byName.get(bone);
    if (j === undefined) throw new Error(`exportGlb: preset ${preset.id} has no bone ${bone}`);
    return j;
  };
  const track = poseTrack(preset, restPoseClip(preset));
  const extras = o.extras ?? castExtras(preset.id);
  const mesh: Mesh = { pos: [], nrm: [], joint: [], tris: new Map(), doubleSided: new Set() };
  const one = (build: (b: FrameSceneBuilder) => void): FrameScene => {
    const b = new FrameSceneBuilder(0, 0);
    build(b);
    return b.finish();
  };

  // ---- body lofts: every ring vertex follows the bone of its ring
  const shade = o.bare ? undefined : attireShader(preset);
  const ringsByTube = new Map<string, LoftRingEx[]>();
  for (const tube of preset.tubes) {
    const rings = loftRings(preset, tube, track, 0);
    ringsByTube.set(tube.id, rings);
    const n = tube.verts_per_ring;
    const sc = one((b) => appendLoft(b, tube, rings, shade));
    const nv = sc.positions.length / 3;
    const poles = nv - rings.length * n;
    addScene(mesh, sc, (v) => {
      if (v < rings.length * n) return jointIndex(rings[Math.floor(v / n)].bone);
      // Cap poles come after the rings: the start pole first when both exist.
      const startPole = poles === 2 ? v === rings.length * n : tube.cap_start !== 'none';
      return jointIndex(startPole ? rings[0].bone : rings[rings.length - 1].bone);
    });
  }
  if (!o.bare) {
    // ---- shells: skirt rings follow the bone of the tube's first ring, the rest their own ring
    for (const layer of preset.layers) {
      if (layer.kind !== 'shell') continue;
      const tube = preset.tubes.find((t) => t.id === layer.tube);
      const params = extras.shells.find((s) => s.id === layer.id);
      if (!tube || !params) continue;
      const rings = ringsByTube.get(tube.id)!;
      const n = tube.verts_per_ring;
      const body = rings.filter((r) => r.kind !== RING_KIND.cap && r.u >= -1e-9 && r.u <= (layer.u_range ?? [0, 1])[1] + 1e-9);
      const sc = one((b) => appendShell(b, preset, layer, params, tube, rings, track, 0));
      addScene(mesh, sc, (v) => {
        const loop = Math.floor(v / n);
        return jointIndex(loop < params.skirt_rings ? body[0].bone : body[Math.min(body.length - 1, loop - params.skirt_rings)].bone);
      });
    }
    // ---- attachments: rigid on their bone
    for (const a of extras.attachments) addScene(mesh, one((b) => appendAttachment(b, a, track, 0)), () => jointIndex(a.bone));
  }
  // ---- weapons: crystal meshes, rigid on the socket bone (the halo on its pivot bone)
  (o.weapons ?? []).forEach((w, wi) => {
    const bone = w.halo ? w.halo.center_bone : w.socket.bone;
    addScene(mesh, one((b) => appendWeaponEx(b, w, track, 0, { switchBase: WEAPON_SWITCH_BASE + wi * 4, noAnchor: true })), () => jointIndex(bone));
  });

  // ---- buffers
  const bin = new BinWriter();
  const accessors: Record<string, unknown>[] = [];
  const acc = (a: Record<string, unknown>): number => accessors.push(a) - 1;
  const nv = mesh.pos.length / 3;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < nv; i++) {
    for (let c = 0; c < 3; c++) {
      const v = Math.fround(mesh.pos[i * 3 + c]);
      if (v < lo[c]) lo[c] = v;
      if (v > hi[c]) hi[c] = v;
    }
  }
  // Normals are re-normalised after rounding to float32 so validators accept them as unit.
  const nrm: number[] = [];
  for (let i = 0; i < nv; i++) {
    const x = mesh.nrm[i * 3], y = mesh.nrm[i * 3 + 1], z = mesh.nrm[i * 3 + 2];
    const l = Math.sqrt(x * x + y * y + z * z) || 1;
    nrm.push(x / l, y / l, z / l);
  }
  const aPos = acc({ bufferView: bin.f32(mesh.pos, GL.ARRAY_BUFFER), componentType: GL.FLOAT, count: nv, type: 'VEC3', min: lo, max: hi });
  const aNrm = acc({ bufferView: bin.f32(nrm, GL.ARRAY_BUFFER), componentType: GL.FLOAT, count: nv, type: 'VEC3' });
  const joints: number[] = [];
  const weights: number[] = [];
  for (let i = 0; i < nv; i++) {
    joints.push(mesh.joint[i], 0, 0, 0);
    weights.push(1, 0, 0, 0);
  }
  const aJoint = acc({ bufferView: bin.u8(joints, GL.ARRAY_BUFFER), componentType: GL.UNSIGNED_BYTE, count: nv, type: 'VEC4' });
  const aWeight = acc({ bufferView: bin.f32(weights, GL.ARRAY_BUFFER), componentType: GL.FLOAT, count: nv, type: 'VEC4' });

  // ---- materials and primitives, in ascending material id
  const ramps = RAMP_SPECS[preset.ramp_spec];
  const rgb = paletteRgb(PALETTES[preset.ramp_spec]);
  const materialIds = [...mesh.tris.keys()].sort((a, b) => a - b);
  const materials = materialIds.map((m) => {
    const ramp = ramps.ramps[m];
    const idx = ramp.indices[ramp.indices.length >> 1];
    const col = [linear(rgb[idx * 3]), linear(rgb[idx * 3 + 1]), linear(rgb[idx * 3 + 2])].map((v) => Math.fround(v));
    return {
      name: ramp.name,
      pbrMetallicRoughness: { baseColorFactor: [col[0], col[1], col[2], 1], metallicFactor: 0, roughnessFactor: 1 },
      ...(ramp.emissive ? { emissiveFactor: col } : {}),
      ...(mesh.doubleSided.has(m) ? { doubleSided: true } : {}),
    };
  });
  const primitives = materialIds.map((m, i) => {
    const list = mesh.tris.get(m)!;
    const aIdx = acc({ bufferView: bin.u32(list, GL.ELEMENT_ARRAY_BUFFER), componentType: GL.UNSIGNED_INT, count: list.length, type: 'SCALAR' });
    return { attributes: { POSITION: aPos, NORMAL: aNrm, JOINTS_0: aJoint, WEIGHTS_0: aWeight }, indices: aIdx, material: i, mode: GL.TRIANGLES };
  });

  // ---- nodes: one per bone (index = bone index), then the sockets, then the mesh node
  const nb = bones.length;
  const f = (v: number): number => Math.fround(v);
  const nodes: Record<string, unknown>[] = bones.map((b, i) => {
    const q = ix.restLocal[i];
    return { name: b.name, translation: [f(b.rest_pos[0]), f(b.rest_pos[1]), f(b.rest_pos[2])], rotation: [f(q[0]), f(q[1]), f(q[2]), f(q[3])] };
  });
  const children: number[][] = bones.map(() => []);
  bones.forEach((_, i) => {
    if (ix.parent[i] >= 0) children[ix.parent[i]].push(i);
  });
  preset.skeleton.sockets.forEach((s) => {
    const node = nodes.push({ name: s.name, translation: [f(s.pos[0]), f(s.pos[1]), f(s.pos[2])], rotation: [f(s.rot[0]), f(s.rot[1]), f(s.rot[2]), f(s.rot[3])] }) - 1;
    children[jointIndex(s.bone)].push(node);
  });
  children.forEach((c, i) => {
    if (c.length) nodes[i].children = c;
  });
  const roots = bones.map((_, i) => i).filter((i) => ix.parent[i] < 0);
  const ibm: number[] = [];
  for (let b = 0; b < nb; b++) {
    const p: Vec3 = [track.pos[b * 3], track.pos[b * 3 + 1], track.pos[b * 3 + 2]];
    const q: Quat = [track.rot[b * 4], track.rot[b * 4 + 1], track.rot[b * 4 + 2], track.rot[b * 4 + 3]];
    ibm.push(...inverseRigid(q, p));
  }
  const aIbm = acc({ bufferView: bin.f32(ibm), componentType: GL.FLOAT, count: nb, type: 'MAT4' });
  const meshNode = nodes.push({ name: preset.id, mesh: 0, skin: 0 }) - 1;

  // ---- animations
  const animations = (o.clips ?? []).map((clip) => {
    const samplers: Record<string, unknown>[] = [];
    const channels: Record<string, unknown>[] = [];
    const times = clip.keys.map((k) => k.t_ms / 1000);
    const wrap = clip.periodic;
    if (wrap) times.push((clip.keys[0].t_ms + clip.period_ms) / 1000);
    const aTime = acc({ bufferView: bin.f32(times), componentType: GL.FLOAT, count: times.length, type: 'SCALAR', min: [f(times[0])], max: [f(times[times.length - 1])] });
    const keyIdx = clip.keys.map((_, i) => i);
    if (wrap) keyIdx.push(0);
    clip.bones.forEach((name, bi) => {
      const j = ix.byName.get(name);
      if (j === undefined) return;
      const out: number[] = [];
      let prev: Quat | null = null;
      for (const k of keyIdx) {
        let q = qMul(ix.restLocal[j], clip.keys[k].rot[bi] as Quat);
        // Keep neighbouring keys in one hemisphere so LINEAR takes the short way round.
        if (prev && prev[0] * q[0] + prev[1] * q[1] + prev[2] * q[2] + prev[3] * q[3] < 0) q = [-q[0], -q[1], -q[2], -q[3]];
        const l = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) || 1;
        q = [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
        out.push(q[0], q[1], q[2], q[3]);
        prev = q;
      }
      const aOut = acc({ bufferView: bin.f32(out), componentType: GL.FLOAT, count: keyIdx.length, type: 'VEC4' });
      channels.push({ sampler: samplers.push({ input: aTime, output: aOut, interpolation: 'LINEAR' }) - 1, target: { node: j, path: 'rotation' } });
    });
    // Root travel: whole texels on the root bone.
    const root = roots[0];
    const tr: number[] = [];
    for (const k of keyIdx) {
      const rt = clip.keys[k].root_texels;
      for (let c = 0; c < 3; c++) tr.push(bones[root].rest_pos[c] + rt[c] * preset.metres_per_texel);
    }
    const aTr = acc({ bufferView: bin.f32(tr), componentType: GL.FLOAT, count: keyIdx.length, type: 'VEC3' });
    channels.push({ sampler: samplers.push({ input: aTime, output: aTr, interpolation: 'LINEAR' }) - 1, target: { node: root, path: 'translation' } });
    return { name: clip.id, samplers, channels };
  });

  const binBytes = bin.finish();
  const json: Record<string, unknown> = {
    asset: { version: '2.0', generator: GLB_GENERATOR },
    scene: 0,
    scenes: [{ name: preset.id, nodes: [...roots, meshNode] }],
    nodes,
    meshes: [{ name: preset.id, primitives }],
    skins: [{ name: preset.skeleton.id, joints: bones.map((_, i) => i), inverseBindMatrices: aIbm, skeleton: roots[0] }],
    materials,
    ...(animations.length ? { animations } : {}),
    accessors,
    bufferViews: bin.views,
    buffers: [{ byteLength: binBytes.length }],
    extras: { preset: preset.id, ramp_spec: preset.ramp_spec, metres_per_texel: preset.metres_per_texel },
  };
  return packGlb(json, binBytes);
}

function packGlb(json: unknown, bin: Uint8Array): Uint8Array {
  const text = JSON.stringify(json);
  const jsonLen = Math.ceil(text.length / 4) * 4;
  const total = 12 + 8 + jsonLen + 8 + bin.length;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true);
  dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
  for (let i = 0; i < jsonLen; i++) {
    const c = i < text.length ? text.charCodeAt(i) : 0x20;
    if (c > 0x7e) throw new Error('exportGlb: non-ASCII character in the glTF JSON');
    out[20 + i] = c;
  }
  dv.setUint32(20 + jsonLen, bin.length, true);
  dv.setUint32(24 + jsonLen, 0x004e4942, true); // 'BIN\0'
  out.set(bin, 28 + jsonLen);
  return out;
}

// -------------------------------------------------------------- reading

export interface GltfAccessor {
  bufferView: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT4';
  min?: number[];
  max?: number[];
}

export interface GltfJson {
  asset: { version: string; generator: string };
  scene: number;
  scenes: { name: string; nodes: number[] }[];
  nodes: { name: string; translation?: number[]; rotation?: number[]; children?: number[]; mesh?: number; skin?: number }[];
  meshes: { name: string; primitives: { attributes: Record<string, number>; indices: number; material: number; mode: number }[] }[];
  skins: { name: string; joints: number[]; inverseBindMatrices: number; skeleton: number }[];
  materials: { name: string; pbrMetallicRoughness: { baseColorFactor: number[]; metallicFactor: number; roughnessFactor: number }; emissiveFactor?: number[]; doubleSided?: boolean }[];
  animations?: { name: string; samplers: { input: number; output: number; interpolation: string }[]; channels: { sampler: number; target: { node: number; path: string } }[] }[];
  accessors: GltfAccessor[];
  bufferViews: { buffer: number; byteOffset: number; byteLength: number; target?: number }[];
  buffers: { byteLength: number }[];
  extras: { preset: string; ramp_spec: string; metres_per_texel: number };
}

export interface ParsedGlb {
  json: GltfJson;
  bin: Uint8Array;
}

/** Parse a .glb container: header, JSON chunk, BIN chunk. Throws on any structural fault. */
export function parseGlb(bytes: Uint8Array): ParsedGlb {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < 28) throw new Error('glb: file too short');
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('glb: bad magic');
  if (dv.getUint32(4, true) !== 2) throw new Error('glb: not version 2');
  if (dv.getUint32(8, true) !== bytes.length) throw new Error('glb: length field does not match the file');
  const jsonLen = dv.getUint32(12, true);
  if (dv.getUint32(16, true) !== 0x4e4f534a) throw new Error('glb: first chunk is not JSON');
  if (jsonLen % 4 || 20 + jsonLen + 8 > bytes.length) throw new Error('glb: bad JSON chunk length');
  let text = '';
  for (let i = 0; i < jsonLen; i++) text += String.fromCharCode(bytes[20 + i]);
  const json = JSON.parse(text) as GltfJson;
  const binLen = dv.getUint32(20 + jsonLen, true);
  if (dv.getUint32(24 + jsonLen, true) !== 0x004e4942) throw new Error('glb: second chunk is not BIN');
  if (binLen % 4 || 28 + jsonLen + binLen !== bytes.length) throw new Error('glb: bad BIN chunk length');
  return { json, bin: bytes.subarray(28 + jsonLen, 28 + jsonLen + binLen) };
}

const COMPONENTS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

/** Read an accessor as a flat number array (bounds-checked against its bufferView). */
export function readAccessor(glb: ParsedGlb, index: number): number[] {
  const a = glb.json.accessors[index];
  if (!a) throw new Error(`glb: no accessor ${index}`);
  const view = glb.json.bufferViews[a.bufferView];
  if (!view) throw new Error(`glb: accessor ${index} has no bufferView`);
  const size = a.componentType === GL.FLOAT || a.componentType === GL.UNSIGNED_INT ? 4 : a.componentType === GL.UNSIGNED_SHORT ? 2 : 1;
  const comps = COMPONENTS[a.type];
  const need = a.count * comps * size;
  const start = view.byteOffset + (a.byteOffset ?? 0);
  if (start % size) throw new Error(`glb: accessor ${index} is not aligned`);
  if ((a.byteOffset ?? 0) + need > view.byteLength || start + need > glb.bin.length) throw new Error(`glb: accessor ${index} runs past its bufferView`);
  const dv = new DataView(glb.bin.buffer, glb.bin.byteOffset + start, need);
  const out: number[] = [];
  for (let i = 0; i < a.count * comps; i++) {
    out.push(a.componentType === GL.FLOAT ? dv.getFloat32(i * 4, true) : a.componentType === GL.UNSIGNED_INT ? dv.getUint32(i * 4, true) : a.componentType === GL.UNSIGNED_SHORT ? dv.getUint16(i * 2, true) : dv.getUint8(i));
  }
  return out;
}

/** Structural faults of a parsed .glb as written by `exportGlb` (empty = sound). */
export function checkGlb(glb: ParsedGlb): string[] {
  const out: string[] = [];
  const j = glb.json;
  if (j.asset.version !== '2.0') out.push('asset.version is not 2.0');
  if (j.buffers.length !== 1 || j.buffers[0].byteLength !== glb.bin.length) out.push('buffer length does not match the BIN chunk');
  j.bufferViews.forEach((v, i) => {
    if (v.byteOffset % 4) out.push(`bufferView ${i} is not 4-byte aligned`);
    if (v.byteOffset + v.byteLength > glb.bin.length) out.push(`bufferView ${i} runs past the buffer`);
  });
  for (let i = 0; i < j.accessors.length; i++) {
    try {
      readAccessor(glb, i);
    } catch (e) {
      out.push((e as Error).message);
    }
  }
  if (out.length) return out;
  const nodeCount = j.nodes.length;
  for (const s of j.scenes) for (const n of s.nodes) if (n < 0 || n >= nodeCount) out.push(`scene node ${n} out of range`);
  const parents = new Array<number>(nodeCount).fill(0);
  j.nodes.forEach((n) => (n.children ?? []).forEach((c) => (c < 0 || c >= nodeCount ? out.push(`child ${c} out of range`) : parents[c]++)));
  parents.forEach((p, i) => {
    if (p > 1) out.push(`node ${i} has ${p} parents`);
  });
  for (const m of j.meshes) {
    for (const p of m.primitives) {
      const nv = j.accessors[p.attributes.POSITION].count;
      for (const k of Object.keys(p.attributes)) if (j.accessors[p.attributes[k]].count !== nv) out.push(`attribute ${k} count differs from POSITION`);
      const idx = readAccessor(glb, p.indices);
      if (idx.length % 3) out.push('index count is not a multiple of 3');
      for (const i of idx) {
        if (i >= nv) {
          out.push('index out of range');
          break;
        }
      }
      if (p.material < 0 || p.material >= j.materials.length) out.push('primitive material out of range');
      const joints = readAccessor(glb, p.attributes.JOINTS_0);
      const nj = j.skins[0].joints.length;
      for (const q of joints) {
        if (q >= nj) {
          out.push('joint index out of range');
          break;
        }
      }
      const w = readAccessor(glb, p.attributes.WEIGHTS_0);
      for (let i = 0; i < w.length; i += 4) {
        if (Math.abs(w[i] + w[i + 1] + w[i + 2] + w[i + 3] - 1) > 1e-6) {
          out.push('weights do not sum to 1');
          break;
        }
      }
      const nrm = readAccessor(glb, p.attributes.NORMAL);
      for (let i = 0; i < nrm.length; i += 3) {
        if (Math.abs(Math.sqrt(nrm[i] * nrm[i] + nrm[i + 1] * nrm[i + 1] + nrm[i + 2] * nrm[i + 2]) - 1) > 1e-3) {
          out.push('normal is not unit length');
          break;
        }
      }
    }
  }
  for (const s of j.skins) {
    if (j.accessors[s.inverseBindMatrices].count !== s.joints.length) out.push('inverse bind matrix count differs from joint count');
    for (const n of s.joints) if (n < 0 || n >= nodeCount) out.push(`skin joint ${n} out of range`);
  }
  for (const a of j.animations ?? []) {
    for (const c of a.channels) {
      const s = a.samplers[c.sampler];
      if (!s) {
        out.push(`animation ${a.name}: channel without sampler`);
        continue;
      }
      const tIn = readAccessor(glb, s.input);
      for (let i = 1; i < tIn.length; i++) if (!(tIn[i] > tIn[i - 1])) out.push(`animation ${a.name}: times not increasing`);
      const comps = c.target.path === 'rotation' ? 4 : 3;
      if (j.accessors[s.output].count !== tIn.length || COMPONENTS[j.accessors[s.output].type] !== comps) out.push(`animation ${a.name}: output does not match input`);
      if (c.target.node < 0 || c.target.node >= nodeCount) out.push(`animation ${a.name}: target node out of range`);
    }
  }
  return out;
}

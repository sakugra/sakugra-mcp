/**
 * FrameScene — the flat TypedArray geometry packet that is the only thing the pixel
 * renderer consumes (one-way pipeline). World-space, camera-independent: the same
 * FrameScene is rendered for all 8 directions. Serialises to a little-endian byte
 * stream whose SHA-256 identifies the geometry (PixelPatch keys on it).
 */
import { sha256Hex } from './sha256.ts';

export const FRAME_SCENE_MAGIC = 0x53464643; // 'CFFS' little-endian
export const FRAME_SCENE_VERSION = 1;

export interface FrameScene {
  version: number;
  frame_index: number;
  t_ms: number;
  /** Vertex positions (metres) and unit normals, 3 per vertex. */
  positions: Float64Array;
  normals: Float64Array;
  /** Triangle vertex indices, counter-clockwise seen from outside. */
  indices: Uint32Array;
  triPartId: Uint16Array;
  triOcclusionGroup: Uint8Array;
  triMaterialId: Uint8Array;
  triLayerPriority: Uint8Array;
  triPartClass: Uint8Array;
  /** 0 = always drawn; otherwise the mesh/stroke switch group decided per (clip, dir). */
  triSwitchGroup: Uint8Array;
  triFlags: Uint8Array;
  /** Stroke segment endpoints, 6 per stroke (a.xyz, b.xyz). */
  strokeEnds: Float64Array;
  strokeWidthPx: Float64Array;
  strokePartId: Uint16Array;
  strokeOcclusionGroup: Uint8Array;
  strokeMaterialId: Uint8Array;
  strokeLayerPriority: Uint8Array;
  strokePartClass: Uint8Array;
  strokeSwitchGroup: Uint8Array;
  strokeFlags: Uint8Array;
  /** Dash on/off lengths in px, 2 per stroke (used when the dotted flag is set). */
  strokeDash: Uint8Array;
  emissionKind: Uint8Array;
  emissionMaterialId: Uint8Array;
  /** 6 per emission primitive (a.xyz, b.xyz). */
  emissionGeom: Float64Array;
  /** 3 per emission primitive: core_width_px, halo_radius_px, intensity. */
  emissionParams: Float64Array;
  anchorId: Uint8Array;
  /** 6 per anchor: point (xyz, 0, 0, 0) or box (min.xyz, max.xyz). */
  anchorData: Float64Array;
}

export interface TriAttrs {
  partId: number;
  occlusionGroup: number;
  materialId: number;
  layerPriority: number;
  partClass: number;
  switchGroup?: number;
  flags?: number;
}

export interface StrokeAttrs extends TriAttrs {
  widthPx: number;
  dash?: [number, number];
}

/** Incremental FrameScene builder used by rig-core and cloth-sim. */
export class FrameSceneBuilder {
  private pos: number[] = [];
  private nrm: number[] = [];
  private idx: number[] = [];
  private tri: number[][] = [[], [], [], [], [], [], []];
  private sEnds: number[] = [];
  private sWidth: number[] = [];
  private sAttr: number[][] = [[], [], [], [], [], [], []];
  private sDash: number[] = [];
  private eKind: number[] = [];
  private eMat: number[] = [];
  private eGeom: number[] = [];
  private eParams: number[] = [];
  private aId: number[] = [];
  private aData: number[] = [];

  readonly frame_index: number;
  readonly t_ms: number;

  constructor(frame_index: number, t_ms: number) {
    this.frame_index = frame_index;
    this.t_ms = t_ms;
  }

  get vertexCount(): number {
    return this.pos.length / 3;
  }

  /** Add a vertex; returns its index. The normal is stored as given (callers pass unit normals). */
  vertex(p: ArrayLike<number>, n: ArrayLike<number>): number {
    this.pos.push(p[0], p[1], p[2]);
    this.nrm.push(n[0], n[1], n[2]);
    return this.pos.length / 3 - 1;
  }

  triangle(a: number, b: number, c: number, at: TriAttrs): void {
    this.idx.push(a, b, c);
    const v = [at.partId, at.occlusionGroup, at.materialId, at.layerPriority, at.partClass, at.switchGroup ?? 0, at.flags ?? 0];
    for (let i = 0; i < 7; i++) this.tri[i].push(v[i]);
  }

  quad(a: number, b: number, c: number, d: number, at: TriAttrs): void {
    this.triangle(a, b, c, at);
    this.triangle(a, c, d, at);
  }

  stroke(a: ArrayLike<number>, b: ArrayLike<number>, at: StrokeAttrs): void {
    this.sEnds.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    this.sWidth.push(at.widthPx);
    const v = [at.partId, at.occlusionGroup, at.materialId, at.layerPriority, at.partClass, at.switchGroup ?? 0, at.flags ?? 0];
    for (let i = 0; i < 7; i++) this.sAttr[i].push(v[i]);
    this.sDash.push(at.dash ? at.dash[0] : 0, at.dash ? at.dash[1] : 0);
  }

  emission(kind: number, a: ArrayLike<number>, b: ArrayLike<number>, coreWidthPx: number, haloRadiusPx: number, intensity: number, materialId: number): void {
    this.eKind.push(kind);
    this.eMat.push(materialId);
    this.eGeom.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    this.eParams.push(coreWidthPx, haloRadiusPx, intensity);
  }

  anchorPoint(id: number, p: ArrayLike<number>): void {
    this.aId.push(id);
    this.aData.push(p[0], p[1], p[2], 0, 0, 0);
  }

  anchorBox(id: number, min: ArrayLike<number>, max: ArrayLike<number>): void {
    this.aId.push(id);
    this.aData.push(min[0], min[1], min[2], max[0], max[1], max[2]);
  }

  finish(): FrameScene {
    return {
      version: FRAME_SCENE_VERSION,
      frame_index: this.frame_index,
      t_ms: this.t_ms,
      positions: Float64Array.from(this.pos),
      normals: Float64Array.from(this.nrm),
      indices: Uint32Array.from(this.idx),
      triPartId: Uint16Array.from(this.tri[0]),
      triOcclusionGroup: Uint8Array.from(this.tri[1]),
      triMaterialId: Uint8Array.from(this.tri[2]),
      triLayerPriority: Uint8Array.from(this.tri[3]),
      triPartClass: Uint8Array.from(this.tri[4]),
      triSwitchGroup: Uint8Array.from(this.tri[5]),
      triFlags: Uint8Array.from(this.tri[6]),
      strokeEnds: Float64Array.from(this.sEnds),
      strokeWidthPx: Float64Array.from(this.sWidth),
      strokePartId: Uint16Array.from(this.sAttr[0]),
      strokeOcclusionGroup: Uint8Array.from(this.sAttr[1]),
      strokeMaterialId: Uint8Array.from(this.sAttr[2]),
      strokeLayerPriority: Uint8Array.from(this.sAttr[3]),
      strokePartClass: Uint8Array.from(this.sAttr[4]),
      strokeSwitchGroup: Uint8Array.from(this.sAttr[5]),
      strokeFlags: Uint8Array.from(this.sAttr[6]),
      strokeDash: Uint8Array.from(this.sDash),
      emissionKind: Uint8Array.from(this.eKind),
      emissionMaterialId: Uint8Array.from(this.eMat),
      emissionGeom: Float64Array.from(this.eGeom),
      emissionParams: Float64Array.from(this.eParams),
      anchorId: Uint8Array.from(this.aId),
      anchorData: Float64Array.from(this.aData),
    };
  }
}

type Field = [keyof FrameScene, 'f64' | 'u32' | 'u16' | 'u8', 'v' | 't' | 's' | 'e' | 'a', number];
// Order is part of the binary contract. [field, element type, count class, elements per item]
const FIELDS: Field[] = [
  ['positions', 'f64', 'v', 3], ['normals', 'f64', 'v', 3],
  ['indices', 'u32', 't', 3], ['triPartId', 'u16', 't', 1], ['triOcclusionGroup', 'u8', 't', 1], ['triMaterialId', 'u8', 't', 1],
  ['triLayerPriority', 'u8', 't', 1], ['triPartClass', 'u8', 't', 1], ['triSwitchGroup', 'u8', 't', 1], ['triFlags', 'u8', 't', 1],
  ['strokeEnds', 'f64', 's', 6], ['strokeWidthPx', 'f64', 's', 1], ['strokePartId', 'u16', 's', 1], ['strokeOcclusionGroup', 'u8', 's', 1],
  ['strokeMaterialId', 'u8', 's', 1], ['strokeLayerPriority', 'u8', 's', 1], ['strokePartClass', 'u8', 's', 1], ['strokeSwitchGroup', 'u8', 's', 1],
  ['strokeFlags', 'u8', 's', 1], ['strokeDash', 'u8', 's', 2],
  ['emissionKind', 'u8', 'e', 1], ['emissionMaterialId', 'u8', 'e', 1], ['emissionGeom', 'f64', 'e', 6], ['emissionParams', 'f64', 'e', 3],
  ['anchorId', 'u8', 'a', 1], ['anchorData', 'f64', 'a', 6],
];
const SIZE = { f64: 8, u32: 4, u16: 2, u8: 1 } as const;

function counts(s: FrameScene): Record<'v' | 't' | 's' | 'e' | 'a', number> {
  return { v: s.positions.length / 3, t: s.indices.length / 3, s: s.strokeWidthPx.length, e: s.emissionKind.length, a: s.anchorId.length };
}

/** Structural problems with a FrameScene (empty = valid). */
export function validateFrameScene(s: FrameScene): string[] {
  const errs: string[] = [];
  const n = counts(s);
  for (const [name, type, cls, per] of FIELDS) {
    const a = s[name] as unknown as ArrayLike<number> & { constructor: { name: string } };
    const want = type === 'f64' ? 'Float64Array' : type === 'u32' ? 'Uint32Array' : type === 'u16' ? 'Uint16Array' : 'Uint8Array';
    if (!a || a.constructor.name !== want) errs.push(`${name}: expected ${want}`);
    else if (a.length !== n[cls] * per) errs.push(`${name}: length ${a.length}, expected ${n[cls] * per}`);
  }
  if (errs.length) return errs;
  if (s.version !== FRAME_SCENE_VERSION) errs.push(`version ${s.version}, expected ${FRAME_SCENE_VERSION}`);
  for (let i = 0; i < s.indices.length; i++) if (s.indices[i] >= n.v) return [`indices[${i}] = ${s.indices[i]} out of range`];
  for (const name of ['positions', 'normals', 'strokeEnds', 'strokeWidthPx', 'emissionGeom', 'emissionParams', 'anchorData'] as const) {
    const a = s[name];
    for (let i = 0; i < a.length; i++) if (a[i] !== a[i] || a[i] === Infinity || a[i] === -Infinity) return [`${name}[${i}] is not finite`];
  }
  for (let i = 0; i < n.v; i++) {
    const x = s.normals[i * 3];
    const y = s.normals[i * 3 + 1];
    const z = s.normals[i * 3 + 2];
    if (Math.abs(x * x + y * y + z * z - 1) > 1e-6) return [`normal ${i} is not unit length`];
  }
  return errs;
}

/** Little-endian byte stream: magic, version, frame_index, t_ms, 5 counts, then every array in FIELDS order. */
export function serializeFrameScene(s: FrameScene): Uint8Array {
  const n = counts(s);
  let size = 36;
  for (const [, type, cls, per] of FIELDS) size += n[cls] * per * SIZE[type];
  const out = new Uint8Array(size);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, FRAME_SCENE_MAGIC, true);
  dv.setUint32(4, s.version, true);
  dv.setInt32(8, s.frame_index, true);
  dv.setInt32(12, s.t_ms, true);
  dv.setUint32(16, n.v, true);
  dv.setUint32(20, n.t, true);
  dv.setUint32(24, n.s, true);
  dv.setUint32(28, n.e, true);
  dv.setUint32(32, n.a, true);
  let o = 36;
  for (const [name, type] of FIELDS) {
    const a = s[name] as unknown as ArrayLike<number>;
    for (let i = 0; i < a.length; i++) {
      if (type === 'f64') dv.setFloat64(o, a[i], true);
      else if (type === 'u32') dv.setUint32(o, a[i], true);
      else if (type === 'u16') dv.setUint16(o, a[i], true);
      else out[o] = a[i];
      o += SIZE[type];
    }
  }
  return out;
}

export function deserializeFrameScene(bytes: Uint8Array): FrameScene {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < 36 || dv.getUint32(0, true) !== FRAME_SCENE_MAGIC) throw new Error('FrameScene: bad magic');
  const n = { v: dv.getUint32(16, true), t: dv.getUint32(20, true), s: dv.getUint32(24, true), e: dv.getUint32(28, true), a: dv.getUint32(32, true) };
  const s = { version: dv.getUint32(4, true), frame_index: dv.getInt32(8, true), t_ms: dv.getInt32(12, true) } as Record<string, unknown>;
  let o = 36;
  for (const [name, type, cls, per] of FIELDS) {
    const len = n[cls] * per;
    if (o + len * SIZE[type] > bytes.length) throw new Error('FrameScene: truncated');
    const a = type === 'f64' ? new Float64Array(len) : type === 'u32' ? new Uint32Array(len) : type === 'u16' ? new Uint16Array(len) : new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      a[i] = type === 'f64' ? dv.getFloat64(o, true) : type === 'u32' ? dv.getUint32(o, true) : type === 'u16' ? dv.getUint16(o, true) : bytes[o];
      o += SIZE[type];
    }
    s[name] = a;
  }
  if (o !== bytes.length) throw new Error('FrameScene: trailing bytes');
  return s as unknown as FrameScene;
}

/** SHA-256 (hex) of the canonical little-endian serialisation. */
export function hashFrameScene(s: FrameScene): string {
  return sha256Hex(serializeFrameScene(s));
}

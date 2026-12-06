/**
 * Deterministic `.obj` / `.glb` mesh importer into a flat `ImportedMesh`, with normalisation (align, span,
 * flat or welded smooth normals), a `FrameScene` bridge for the pixel renderer and a fixed-precision `.obj`
 * writer. Pure TypeScript (typed arrays, `DataView`, `TextDecoder`); IEEE-exact ops + detMath `sin` / `cos`.
 */
import { FrameSceneBuilder, PART_CLASS, TRI_FLAG, cos, qMul, qRotate, sin, type FrameScene, type Quat, type Vec3 } from '@sakugra/contracts';

export interface ImportedMesh {
  /** Interleaved xyz in metres, length = vertexCount * 3. */
  readonly positions: Float32Array;
  /** Interleaved unit vertex normals xyz, length = vertexCount * 3. */
  readonly normals: Float32Array;
  /** Triangle vertex indices (CCW front-facing), length = triangleCount * 3. */
  readonly indices: Uint32Array;
  /** Per-triangle semantic part id (1..255), length = triangleCount. */
  readonly partIds: Uint8Array;
  /** Per-triangle diffuse brightness/tone (0..1), length = triangleCount. */
  readonly tones: Float32Array;
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly bounds: {
    readonly min: readonly [number, number, number];
    readonly max: readonly [number, number, number];
    readonly center: readonly [number, number, number];
    readonly span: number;
  };
  readonly format: 'obj' | 'glb' | 'procedural';
  readonly name: string;
}

export interface MeshImportOptions {
  readonly name?: string;
  /** Normalize longest bounding-box axis to `targetSpanM` (default `2.0`; `0` keeps raw scale). */
  readonly targetSpanM?: number;
  /** Center X/Z at 0 and place `center` at origin (`'origin'`, default) or base minY at 0 (`'ground'`). */
  readonly align?: 'origin' | 'ground' | 'none';
  /** `'smooth'` (default when file normals missing, or force recompute when `recomputeNormals: true`) or `'flat'`. */
  readonly shading?: 'smooth' | 'flat';
  readonly recomputeNormals?: boolean;
  /** Max triangles guard (default `250_000`). */
  readonly maxTriangles?: number;
}

export interface RawMeshInput {
  positions: Float32Array;
  normals?: Float32Array | null;
  indices: Uint32Array;
  partIds?: Uint8Array;
  tones?: Float32Array;
  format?: ImportedMesh['format'];
  name?: string;
}

/** Tone used when a file carries no colour. */
export const MESH_IMPORT_DEFAULT_TONE = 0.85;
export const MESH_IMPORT_MAX_TRIANGLES = 250_000;
/** Smooth-normal weld grid (metres, after normalisation). */
const WELD_Q = 1e5;

/** Align, rescale and (re)build normals; validates indices and finiteness. */
export function normalizeImportedMesh(raw: RawMeshInput, opts: MeshImportOptions = {}): ImportedMesh {
  const fmt = raw.format ?? 'procedural';
  const E = (m: string): Error => new Error(`normalizeImportedMesh(${opts.name ?? raw.name ?? fmt}): ${m}`);
  const P = raw.positions, I = raw.indices;
  if (P.length % 3 || I.length % 3) throw E(`positions (${P.length}) and indices (${I.length}) must be multiples of 3`);
  const nv = P.length / 3, nt = I.length / 3, maxT = opts.maxTriangles ?? MESH_IMPORT_MAX_TRIANGLES;
  if (nv === 0 || nt === 0) throw E(`empty geometry (${nv} vertices, ${nt} triangles)`);
  if (nt > maxT) throw E(`${nt} triangles exceeds maxTriangles ${maxT}`);
  for (let i = 0; i < I.length; i++) if (I[i] >= nv) throw E(`index ${I[i]} at ${i} is out of range (${nv} vertices)`);
  for (let i = 0; i < P.length; i++) if (!Number.isFinite(P[i])) throw E(`position component ${i} is not finite`);
  if ((raw.partIds && raw.partIds.length !== nt) || (raw.tones && raw.tones.length !== nt)) throw E(`partIds / tones need one entry per triangle (${nt})`);
  if (raw.normals && raw.normals.length !== P.length) throw E('normals length differs from positions length');

  // Bounds of the raw cloud, then one affine map p' = (p - anchor) * s.
  const [lo, hi] = bbox(P);
  const align = opts.align ?? 'origin';
  const anchor = align === 'none' ? [0, 0, 0] : [(lo[0] + hi[0]) / 2, align === 'ground' ? lo[1] : (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const rawSpan = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const target = opts.targetSpanM ?? 2;
  if (!(Number.isFinite(target) && target >= 0)) throw E('targetSpanM must be a finite number >= 0');
  const s = target > 0 && rawSpan > 0 ? target / rawSpan : 1;
  const X = Float64Array.from(P, (x, i) => (x - anchor[i % 3]) * s);

  const parts = Uint8Array.from({ length: nt }, (_, t) => raw.partIds?.[t] || 1);
  const tones = Float32Array.from({ length: nt }, (_, t) => {
    const k = raw.tones?.[t] ?? MESH_IMPORT_DEFAULT_TONE;
    return Number.isFinite(k) ? Math.min(1, Math.max(0, k)) : MESH_IMPORT_DEFAULT_TONE;
  });

  let pos: Float64Array, nrm: Float64Array, idx: Uint32Array;
  if (opts.shading === 'flat') {
    // Unshared corners, exact face normals.
    pos = new Float64Array(nt * 9);
    nrm = new Float64Array(nt * 9);
    idx = Uint32Array.from({ length: nt * 3 }, (_, i) => i);
    for (let i = 0; i < nt * 9; i++) pos[i] = X[I[(i / 3) | 0] * 3 + (i % 3)];
    for (let t = 0; t < nt; t++) {
      const n = faceNormal(pos, t * 9, t * 9 + 3, t * 9 + 6);
      for (let k = 0; k < 3; k++) putUnit(nrm, t * 9 + k * 3, n[0], n[1], n[2]);
    }
  } else {
    pos = X;
    idx = Uint32Array.from(I);
    const given = raw.normals && !opts.recomputeNormals ? unitNormals(raw.normals) : null;
    nrm = given ?? smoothNormals(X, I);
  }

  const vc = pos.length / 3, positions = Float32Array.from(pos), normals = Float32Array.from(nrm), [mn, mx] = bbox(positions);
  return {
    positions, normals, indices: idx, partIds: parts, tones, vertexCount: vc, triangleCount: nt,
    bounds: { min: mn, max: mx, center: [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2], span: Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) },
    format: fmt, name: opts.name ?? raw.name ?? fmt,
  };
}

function bbox(p: ArrayLike<number>): [Vec3, Vec3] {
  const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i++) {
    const c = i % 3;
    if (p[i] < lo[c]) lo[c] = p[i];
    if (p[i] > hi[c]) hi[c] = p[i];
  }
  return [lo, hi];
}

/** Unnormalised face normal (b - a) x (c - a), length = 2 * area. */
function faceNormal(p: ArrayLike<number>, a: number, b: number, c: number): [number, number, number] {
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
  const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
  return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
}

/** Write unit (x, y, z) at `out[o]`; +y and false when degenerate or non-finite. */
function putUnit(out: Float64Array, o: number, x: number, y: number, z: number): boolean {
  const l = Math.sqrt(x * x + y * y + z * z), ok = l > 1e-30 && l < Infinity;
  out[o] = ok ? x / l : 0;
  out[o + 1] = ok ? y / l : 1;
  out[o + 2] = ok ? z / l : 0;
  return ok;
}

/** Renormalised copy of file normals, or null when any is zero / non-finite (caller recomputes). */
function unitNormals(n: Float32Array): Float64Array | null {
  const out = new Float64Array(n.length);
  for (let i = 0; i < n.length; i += 3) if (!putUnit(out, i, n[i], n[i + 1], n[i + 2])) return null;
  return out;
}

/** Area-weighted smooth normals, welding coincident positions on a 1e-5 m grid. */
function smoothNormals(X: Float64Array, I: Uint32Array): Float64Array {
  const nv = X.length / 3, group = new Uint32Array(nv), keys = new Map<string, number>();
  for (let v = 0; v < nv; v++) {
    const k = `${Math.round(X[v * 3] * WELD_Q)},${Math.round(X[v * 3 + 1] * WELD_Q)},${Math.round(X[v * 3 + 2] * WELD_Q)}`;
    let g = keys.get(k);
    if (g === undefined) keys.set(k, (g = keys.size));
    group[v] = g;
  }
  const acc = new Float64Array(keys.size * 3);
  for (let t = 0; t < I.length; t += 3) {
    const n = faceNormal(X, I[t] * 3, I[t + 1] * 3, I[t + 2] * 3);
    for (let k = 0; k < 3; k++) {
      const g = group[I[t + k]] * 3;
      acc[g] += n[0]; acc[g + 1] += n[1]; acc[g + 2] += n[2];
    }
  }
  const out = new Float64Array(nv * 3);
  for (let v = 0; v < nv; v++) putUnit(out, v * 3, acc[group[v] * 3], acc[group[v] * 3 + 1], acc[group[v] * 3 + 2]);
  return out;
}

/**
 * Parse `.obj`: `v` / `vn` / `vt` / `f` (`v`, `v/vt`, `v//vn`, `v/vt/vn`, 1-based or negative indices, N-gons fanned
 * `(0, k, k + 1)`); each new `o` / `g` / `usemtl` name takes the next part id in 1..15. File normals are
 * kept only when every corner has one.
 */
export function parseObjMesh(source: string, opts: MeshImportOptions = {}): ImportedMesh {
  const maxT = opts.maxTriangles ?? MESH_IMPORT_MAX_TRIANGLES;
  const vs: number[] = [], vns: number[] = [];
  const corner = new Map<string, number>(), cv: number[] = [], cn: number[] = [];
  const idx: number[] = [], parts: number[] = [], names = new Map<string, number>();
  let part = 1, allNormals = true, objName = '', vtCount = 0;
  const lines = source.replace(/^\uFEFF/, '').split(/\r\n|\r|\n/);
  const bad = (ln: number, msg: string): Error => new Error(`parseObjMesh: line ${ln + 1}: ${msg}`);
  const resolve = (ln: number, tok: string, count: number, what: string): number => {
    const i = Number(tok);
    if (!Number.isInteger(i) || i === 0) throw bad(ln, `bad ${what} index '${tok}'`);
    const r = i > 0 ? i - 1 : count + i;
    if (r < 0 || r >= count) throw bad(ln, `${what} index ${i} is out of range (${count} defined)`);
    return r;
  };
  for (let ln = 0; ln < lines.length; ln++) {
    const hash = lines[ln].indexOf('#');
    const line = (hash >= 0 ? lines[ln].slice(0, hash) : lines[ln]).trim();
    if (!line) continue;
    const tok = line.split(/\s+/), op = tok[0];
    if (op === 'v' || op === 'vn') {
      if (tok.length < 4) throw bad(ln, `'${op}' needs 3 coordinates`);
      const xyz = [Number(tok[1]), Number(tok[2]), Number(tok[3])];
      if (!xyz.every(Number.isFinite)) throw bad(ln, `non-finite coordinate in '${line}'`);
      (op === 'v' ? vs : vns).push(xyz[0], xyz[1], xyz[2]);
    } else if (op === 'vt') vtCount++;
    else if (op === 'o' || op === 'g' || op === 'usemtl') {
      const name = tok.slice(1).join(' '), key = `${op}:${name}`;
      if (op === 'o' && !objName) objName = name;
      if (!names.has(key)) names.set(key, (names.size % 15) + 1);
      part = names.get(key)!;
    } else if (op === 'f') {
      if (tok.length < 4) throw bad(ln, 'face needs at least 3 vertices');
      const face: number[] = [];
      for (let k = 1; k < tok.length; k++) {
        const s = tok[k].split('/');
        const vi = resolve(ln, s[0], vs.length / 3, 'vertex');
        if (s.length > 1 && s[1] !== '') resolve(ln, s[1], vtCount, 'texture');
        const ni = s.length > 2 && s[2] !== '' ? resolve(ln, s[2], vns.length / 3, 'normal') : -1;
        if (ni < 0) allNormals = false;
        const key = `${vi}/${ni}`;
        if (!corner.has(key)) {
          corner.set(key, cv.push(vi) - 1);
          cn.push(ni);
        }
        face.push(corner.get(key)!);
      }
      for (let k = 1; k + 1 < face.length; k++) {
        idx.push(face[0], face[k], face[k + 1]);
        parts.push(part);
      }
      if (parts.length > maxT) throw bad(ln, `more than maxTriangles ${maxT} triangles`);
    }
  }
  if (!idx.length) throw new Error(`parseObjMesh: empty geometry (${vs.length / 3} vertices, no faces)`);
  const positions = Float32Array.from({ length: cv.length * 3 }, (_, i) => vs[cv[(i / 3) | 0] * 3 + (i % 3)]);
  const normals = allNormals ? Float32Array.from({ length: cv.length * 3 }, (_, i) => vns[cn[(i / 3) | 0] * 3 + (i % 3)]) : null;
  return normalizeImportedMesh({ positions, normals, indices: Uint32Array.from(idx), partIds: Uint8Array.from(parts), format: 'obj', name: objName || 'obj' }, opts);
}

interface GltfNode { matrix?: number[]; translation?: number[]; rotation?: number[]; scale?: number[]; children?: number[]; mesh?: number; skin?: number }
interface GltfDoc {
  scene?: number; scenes?: { nodes?: number[] }[]; nodes?: GltfNode[]; buffers?: { uri?: string }[];
  meshes?: { name?: string; primitives: { attributes: Record<string, number>; indices?: number; material?: number; mode?: number }[] }[];
  materials?: { pbrMetallicRoughness?: { baseColorFactor?: number[] } }[];
  accessors?: { bufferView?: number; byteOffset?: number; componentType: number; normalized?: boolean; count: number; type: string; sparse?: unknown }[];
  bufferViews?: { buffer: number; byteOffset?: number; byteLength: number; byteStride?: number }[];
}

const COMP: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
const CSIZE: Record<number, number> = { 5121: 1, 5123: 2, 5125: 4, 5126: 4 };
type M4 = Float64Array;

/** Column-major a * b: out[c * 4 + r] = sum_k a[k * 4 + r] * b[c * 4 + k]. */
const m4Mul = (a: M4, b: M4): M4 => Float64Array.from({ length: 16 }, (_, i) => a[i & 3] * b[i & 12] + a[4 + (i & 3)] * b[(i & 12) + 1] + a[8 + (i & 3)] * b[(i & 12) + 2] + a[12 + (i & 3)] * b[(i & 12) + 3]);

/** Column-major local matrix: `matrix`, or T * R * S. */
function localMatrix(n: GltfNode): M4 {
  if (n.matrix) {
    if (n.matrix.length !== 16 || !n.matrix.every(Number.isFinite)) throw new Error('parseGlbMesh: node.matrix must be 16 finite numbers');
    return Float64Array.from(n.matrix);
  }
  const [tx, ty, tz] = n.translation ?? [0, 0, 0], [x, y, z, w] = n.rotation ?? [0, 0, 0, 1], [sx, sy, sz] = n.scale ?? [1, 1, 1];
  return Float64Array.from([
    (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
    tx, ty, tz, 1,
  ]);
}

const IDENTITY: M4 = Float64Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/**
 * Parse binary glTF 2.0: the default scene's node tree (world = parent * local), triangle primitives with
 * POSITION, optional NORMAL (inverse-transpose; mirrored nodes flip winding), COLOR_0 / baseColorFactor
 * tone, u8 / u16 / u32 or implicit indices. Part id = material + 1; skinned meshes stay in bind pose.
 */
export function parseGlbMesh(bytes: Uint8Array, opts: MeshImportOptions = {}): ImportedMesh {
  const E = (m: string): Error => new Error(`parseGlbMesh: ${m}`);
  if (bytes.byteLength < 20) throw E('file too short for a GLB header');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) throw E("bad magic (expected 'glTF')");
  if (dv.getUint32(4, true) !== 2) throw E(`unsupported version ${dv.getUint32(4, true)} (expected 2)`);
  const total = dv.getUint32(8, true);
  if (total > bytes.byteLength || total < 20) throw E(`length field ${total} does not fit the ${bytes.byteLength}-byte input`);
  let doc: GltfDoc | null = null, bin: Uint8Array | null = null;
  for (let o = 12; o + 8 <= total;) {
    const len = dv.getUint32(o, true), type = dv.getUint32(o + 4, true);
    if (o + 8 + len > total) throw E(`chunk at ${o} runs past the file`);
    const body = bytes.subarray(o + 8, o + 8 + len);
    if (o === 12) {
      if (type !== 0x4e4f534a) throw E('first chunk is not JSON');
      try { doc = JSON.parse(new TextDecoder('utf-8').decode(body)) as GltfDoc; } catch (e) { throw E(`JSON chunk does not parse (${(e as Error).message})`); }
    } else if (type === 0x004e4942 && !bin) bin = body;
    o += 8 + len + ((4 - (len % 4)) % 4);
  }
  if (!doc) throw E('missing JSON chunk');
  const j = doc;
  const accessors = j.accessors ?? [], views = j.bufferViews ?? [], nodes = j.nodes ?? [], meshes = j.meshes ?? [];

  /** Accessor as float64 (normalized ints scaled); `cts` restricts componentType. */
  const read = (ai: number, want: readonly string[], cts: readonly number[]): { data: Float64Array; comps: number; count: number } => {
    const a = accessors[ai];
    if (!a) throw E(`no accessor ${ai}`);
    if (a.sparse || !want.includes(a.type) || !cts.includes(a.componentType)) throw E(`accessor ${ai}: unsupported ${a.sparse ? 'sparse' : `${a.type}/${a.componentType}`}, want ${want}/${cts}`);
    const comps = COMP[a.type], size = CSIZE[a.componentType], ct = a.componentType, data = new Float64Array(a.count * comps);
    if (a.bufferView === undefined) return { data, comps, count: a.count };
    const v = views[a.bufferView];
    if (!v || v.buffer !== 0 || j.buffers?.[0]?.uri !== undefined || !bin) throw E(`accessor ${ai}: bufferView ${a.bufferView} is missing or not in the GLB BIN chunk`);
    const stride = v.byteStride ?? comps * size, base = (v.byteOffset ?? 0) + (a.byteOffset ?? 0);
    const need = a.count ? (a.count - 1) * stride + comps * size : 0;
    if ((a.byteOffset ?? 0) + need > v.byteLength || base + need > bin.byteLength) throw E(`accessor ${ai} runs past its bufferView`);
    const bv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength), k = a.normalized ? (ct === 5121 ? 1 / 255 : ct === 5123 ? 1 / 65535 : 1) : 1;
    for (let i = 0; i < a.count; i++) for (let c = 0; c < comps; c++) {
      const at = base + i * stride + c * size;
      data[i * comps + c] = (ct === 5126 ? bv.getFloat32(at, true) : ct === 5125 ? bv.getUint32(at, true) : ct === 5123 ? bv.getUint16(at, true) : bv.getUint8(at)) * k;
    }
    return { data, comps, count: a.count };
  };

  const P: number[] = [], N: number[] = [], I: number[] = [], parts: number[] = [], tones: number[] = [];
  let allNormals = true, name = '';
  const maxT = opts.maxTriangles ?? MESH_IMPORT_MAX_TRIANGLES;
  const emitMesh = (mi: number, M: M4): void => {
    const mesh = meshes[mi];
    if (!mesh) throw E(`no mesh ${mi}`);
    if (!name && mesh.name) name = mesh.name;
    // Normal matrix = cofactor of the upper 3x3 (inverse-transpose up to det), sign-fixed.
    const a = M[0], b = M[4], c = M[8], d = M[1], e = M[5], f = M[9], g = M[2], h = M[6], k = M[10];
    const C = [e * k - f * h, -(d * k - f * g), d * h - e * g, -(b * k - c * h), a * k - c * g, -(a * h - b * g), b * f - c * e, -(a * f - c * d), a * e - b * d];
    const sg = a * C[0] + b * C[1] + c * C[2] < 0 ? -1 : 1;
    for (const prim of mesh.primitives) {
      if (prim.mode !== undefined && prim.mode !== 4) continue;
      const at = prim.attributes;
      if (at.POSITION === undefined) throw E(`mesh ${mi}: primitive without POSITION`);
      const pos = read(at.POSITION, ['VEC3'], [5126]), nv = pos.count, base = P.length / 3;
      const nrm = at.NORMAL !== undefined ? read(at.NORMAL, ['VEC3'], [5126]) : null;
      const col = at.COLOR_0 !== undefined ? read(at.COLOR_0, ['VEC3', 'VEC4'], [5126, 5121, 5123]) : null;
      if ((nrm && nrm.count !== nv) || (col && col.count !== nv)) throw E(`mesh ${mi}: NORMAL / COLOR_0 count differs from POSITION (${nv})`);
      if (!nrm) allNormals = false;
      for (let v = 0; v < nv; v++) {
        const x = pos.data[v * 3], y = pos.data[v * 3 + 1], z = pos.data[v * 3 + 2];
        P.push(M[0] * x + M[4] * y + M[8] * z + M[12], M[1] * x + M[5] * y + M[9] * z + M[13], M[2] * x + M[6] * y + M[10] * z + M[14]);
        const p = nrm ? nrm.data[v * 3] : 0, q = nrm ? nrm.data[v * 3 + 1] : 0, r = nrm ? nrm.data[v * 3 + 2] : 0;
        N.push(sg * (C[0] * p + C[1] * q + C[2] * r), sg * (C[3] * p + C[4] * q + C[5] * r), sg * (C[6] * p + C[7] * q + C[8] * r));
      }
      // Tone: luma of baseColorFactor x COLOR_0, gamma-2 encoded; default tone when neither exists.
      const bcf = prim.material !== undefined ? j.materials?.[prim.material]?.pbrMetallicRoughness?.baseColorFactor : undefined, bc = bcf ?? [1, 1, 1];
      const luma = (v: number): number => {
        const ch = (i: number): number => bc[i] * (col ? col.data[v * col.comps + i] : 1);
        return Math.sqrt(Math.max(0, Math.min(1, 0.2126 * ch(0) + 0.7152 * ch(1) + 0.0722 * ch(2))));
      };
      const part = prim.material !== undefined ? (prim.material % 255) + 1 : 1;
      const ix = prim.indices !== undefined ? read(prim.indices, ['SCALAR'], [5121, 5123, 5125]).data : Float64Array.from({ length: nv - (nv % 3) }, (_, i) => i);
      if (ix.length % 3) throw E(`mesh ${mi}: index count ${ix.length} is not a multiple of 3`);
      for (let t = 0; t < ix.length; t += 3) {
        for (let q = 0; q < 3; q++) if (ix[t + q] >= nv) throw E(`mesh ${mi}: index ${ix[t + q]} out of range (${nv} vertices)`);
        I.push(base + ix[t], base + ix[sg < 0 ? t + 2 : t + 1], base + ix[sg < 0 ? t + 1 : t + 2]);
        parts.push(part);
        tones.push(col || bcf ? (luma(ix[t]) + luma(ix[t + 1]) + luma(ix[t + 2])) / 3 : MESH_IMPORT_DEFAULT_TONE);
      }
      if (parts.length > maxT) throw E(`more than maxTriangles ${maxT} triangles`);
    }
  };

  // Default scene roots, or every node nobody lists as a child when `scenes` is omitted.
  const child = new Set(nodes.flatMap((n) => n.children ?? []));
  const sc = j.scenes?.length ? j.scenes[j.scene ?? 0] : { nodes: nodes.map((_, i) => i).filter((i) => !child.has(i)) };
  if (!sc) throw E(`no scene ${j.scene}`);
  const seen = new Set<number>();
  const stack: [number, M4][] = (sc.nodes ?? []).slice().reverse().map((r) => [r, IDENTITY]);
  while (stack.length) {
    const [ni, parent] = stack.pop()!;
    const n = nodes[ni];
    if (!n) throw E(`node ${ni} does not exist`);
    if (seen.has(ni)) throw E(`node ${ni} is reached twice (cycle or shared child)`);
    seen.add(ni);
    const world = m4Mul(parent, localMatrix(n));
    if (n.mesh !== undefined) emitMesh(n.mesh, n.skin !== undefined ? IDENTITY : world);
    const kids = n.children ?? [];
    for (let i = kids.length - 1; i >= 0; i--) stack.push([kids[i], world]);
  }
  if (!I.length) throw E('empty geometry (no triangle primitives in the scene)');
  return normalizeImportedMesh({
    positions: Float32Array.from(P), normals: allNormals ? Float32Array.from(N) : null, indices: Uint32Array.from(I),
    partIds: Uint8Array.from(parts), tones: Float32Array.from(tones), format: 'glb', name: name || 'glb',
  }, opts);
}

/** Rotate (roll about z, then pitch about x, then yaw about y), scale, offset; one tri per mesh triangle. */
export function importedMeshToFrameScene(
  mesh: ImportedMesh,
  opts: { yawRad?: number; pitchRad?: number; rollRad?: number; scale?: number; offset?: Vec3; materialId?: number; doubleSided?: boolean } = {},
): FrameScene {
  const half = (ax: 0 | 1 | 2, a: number): Quat => {
    const q: Quat = [0, 0, 0, cos(a / 2)];
    q[ax] = sin(a / 2);
    return q;
  };
  const q = qMul(half(1, opts.yawRad ?? 0), qMul(half(0, opts.pitchRad ?? 0), half(2, opts.rollRad ?? 0)));
  const s = opts.scale ?? 1, off = opts.offset ?? [0, 0, 0], b = new FrameSceneBuilder(0, 0), n = new Float64Array(3);
  for (let v = 0; v < mesh.vertexCount; v++) {
    const p = qRotate(q, at3(mesh.positions, v)), r = qRotate(q, at3(mesh.normals, v));
    putUnit(n, 0, r[0], r[1], r[2]);
    b.vertex([p[0] * s + off[0], p[1] * s + off[1], p[2] * s + off[2]], n);
  }
  const flags = opts.doubleSided === false ? 0 : TRI_FLAG.double_sided, I = mesh.indices;
  for (let t = 0; t < mesh.triangleCount; t++) {
    b.triangle(I[t * 3], I[t * 3 + 1], I[t * 3 + 2], { partId: mesh.partIds[t], occlusionGroup: 0, materialId: opts.materialId ?? 0, layerPriority: 4, partClass: PART_CLASS.prop, flags });
  }
  return b.finish();
}

const at3 = (a: ArrayLike<number>, v: number): Vec3 => [a[v * 3], a[v * 3 + 1], a[v * 3 + 2]];
const fx = (v: Vec3): string => v.map((x) => x.toFixed(5).replace(/^-(0\.0+)$/, '$1')).join(' ');

/** Deterministic `.obj`: `v` / `vn` at 5 decimals, `g part_<id>` on part changes, `f i//i j//j k//k`. */
export function exportImportedMeshToObj(mesh: ImportedMesh): string {
  const out: string[] = [`# ${mesh.name}: ${mesh.vertexCount} vertices, ${mesh.triangleCount} triangles (deterministic mesh export)`, `o ${mesh.name}`];
  for (let v = 0; v < mesh.vertexCount; v++) out.push(`v ${fx(at3(mesh.positions, v))}`);
  for (let v = 0; v < mesh.vertexCount; v++) out.push(`vn ${fx(at3(mesh.normals, v))}`);
  let part = -1;
  for (let t = 0; t < mesh.triangleCount; t++) {
    if (mesh.partIds[t] !== part) out.push(`g part_${(part = mesh.partIds[t])}`);
    const a = mesh.indices[t * 3] + 1, b = mesh.indices[t * 3 + 1] + 1, c = mesh.indices[t * 3 + 2] + 1;
    out.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
  }
  return out.join('\n') + '\n';
}

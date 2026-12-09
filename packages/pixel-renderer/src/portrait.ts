/**
 * Portrait entry: a face-only woodcut from a 468-point face landmark mesh.
 *
 *   landmarks (468 x,y,z)  ->  faceMesh (triangles + vertex normals)  ->  faceScene (one face
 *   part)  ->  the kernel with the portrait_chiaroscuro look (tone, masked blur, difference of
 *   Gaussians, Bayer steps, Sobel ink; see shade.ts)  ->  one CellResult.
 *
 * Landmarks are x to the image right, y up, z toward the viewer, all in one unit of any size
 * (`landmarksFromMediaPipe` converts the normalised, y-down, z-away form face trackers emit).
 * Only the first 468 points are read, so a 478-point set with iris points is accepted.
 *
 * Triangles. When the caller has the tracker's own triangle table it passes it in. Otherwise
 * the landmarks are triangulated here: a Delaunay triangulation of their x,y in the capture
 * view, computed on a 4096-step integer grid so that every predicate is exact in doubles and
 * the result is the same on every machine. Landmarks that share a grid point with an earlier
 * one get no triangles and are listed in the report.
 *
 * Everything is deterministic: integer predicates, IEEE + - * / and sqrt, detMath sin/cos/exp,
 * and the contracts PRNG for the synthetic landmark set.
 */
import {
  DEG2RAD,
  EMISSION_KIND,
  FACE_BROW_RIDGE_INDICES,
  FACE_BUCCAL_HOLLOW_INDICES,
  FACE_CANONICAL_XY,
  FACE_CHEEKBONE_INDICES,
  FACE_INNER_MOUTH_LOOP,
  FACE_JAWLINE_INDICES,
  FACE_LEFT_EYE_LOOP,
  FACE_LOWER_JAW_MOVING_INDICES,
  FACE_OVAL_LOOP,
  FACE_RIGHT_EYE_LOOP,
  FACE_TRIANGLES_852,
  FrameSceneBuilder,
  METRES_PER_TEXEL_96,
  OCCLUSION_GROUP,
  PART_CLASS,
  TAU,
  TRI_FLAG,
  Xoshiro128,
  cos,
  exp,
  hashFrameScene,
  paletteRgb,
  sin,
  type CameraSpec,
  type FrameScene,
  type LookSpec,
  type PaletteSpec,
  type RampSpec,
} from '@sakugra/contracts';
import { KIND, RULE, TRANSPARENT } from './kinds.ts';
import { PORTRAIT_CHIAROSCURO } from './looks.ts';
import { renderCellWith, type CellResult } from './render.ts';
import { DEFAULT_OPTIONS, styleParams, type RenderOptions } from './shade.ts';
import { cellRgba } from './sheet.ts';

export const FACE_LANDMARK_COUNT = 468;
/** Part id of the face in a portrait scene. */
export const FACE_PART_ID = 1;
/** Steps of the integer grid the triangulation runs on. */
export const TRIANGULATION_GRID = 4096;
/** Face height in texels at which the look's Sobel ink threshold is used as written (a 96 px cell, margin 6). */
export const SOBEL_REFERENCE_FACE_PX = 84;

/** x, y, z per landmark: x right, y up, z toward the viewer. */
export type FaceLandmarks = ArrayLike<number>;

/** What is wrong with a landmark set, one sentence each; empty when it can be used. */
export function faceLandmarkProblems(lm: FaceLandmarks): string[] {
  const out: string[] = [];
  if (lm.length % 3 !== 0) out.push(`landmark array length ${lm.length} is not a multiple of 3`);
  if (lm.length < FACE_LANDMARK_COUNT * 3) {
    out.push(`a face needs ${FACE_LANDMARK_COUNT} landmarks, got ${Math.floor(lm.length / 3)}`);
    return out;
  }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < FACE_LANDMARK_COUNT; i++) {
    for (let a = 0; a < 3; a++) {
      const v = lm[i * 3 + a];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        out.push(`landmark ${i} is not finite`);
        return out;
      }
    }
    const x = lm[i * 3], y = lm[i * 3 + 1];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  if (!(x1 > x0) || !(y1 > y0)) out.push('landmarks have no extent in x or y');
  return out;
}

/**
 * Face tracker output to FaceLandmarks. Trackers give x and y as fractions of the image width
 * and height with y down, and z on the scale of x with smaller meaning nearer.
 * `aspect` is image width / height.
 */
export function landmarksFromMediaPipe(points: ArrayLike<{ x: number; y: number; z: number }>, aspect = 1): Float64Array {
  if (points.length < FACE_LANDMARK_COUNT) throw new Error(`a face needs ${FACE_LANDMARK_COUNT} landmarks, got ${points.length}`);
  const out = new Float64Array(FACE_LANDMARK_COUNT * 3);
  for (let i = 0; i < FACE_LANDMARK_COUNT; i++) {
    const p = points[i];
    out[i * 3] = p.x * aspect;
    out[i * 3 + 1] = -p.y;
    out[i * 3 + 2] = -p.z * aspect;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Exact Delaunay triangulation (Bowyer-Watson with ghost triangles, no super-triangle)
// ---------------------------------------------------------------------------------------------

export interface Triangulation {
  /** Vertex indices, three per triangle, counter-clockwise in the x-right y-up view. */
  triangles: Uint32Array;
  /** Points that share a grid point with an earlier point: they are in no triangle. */
  skipped: number[];
}

/**
 * Delaunay triangulation of `count` points given as integer grid coordinates (|coordinate|
 * differences below 4096, so the in-circle determinant stays under 2^53 and is exact).
 */
export function delaunayGrid(gx: ArrayLike<number>, gy: ArrayLike<number>, count: number): Triangulation {
  for (let i = 0; i < count; i++) {
    if (!Number.isInteger(gx[i]) || !Number.isInteger(gy[i]) || gx[i] < 0 || gy[i] < 0 || gx[i] >= TRIANGULATION_GRID || gy[i] >= TRIANGULATION_GRID) {
      throw new Error(`point ${i} (${gx[i]}, ${gy[i]}) is not on the ${TRIANGULATION_GRID}-step grid`);
    }
  }
  const skipped: number[] = [];
  const seen = new Map<number, number>();
  const use: number[] = [];
  for (let i = 0; i < count; i++) {
    const key = gy[i] * TRIANGULATION_GRID + gx[i];
    if (seen.has(key)) skipped.push(i);
    else {
      seen.set(key, i);
      use.push(i);
    }
  }
  const orient = (a: number, b: number, c: number): number => (gx[b] - gx[a]) * (gy[c] - gy[a]) - (gy[b] - gy[a]) * (gx[c] - gx[a]);
  if (use.length < 3) throw new Error('fewer than three distinct points');
  const i0 = use[0], i1 = use[1];
  let third = -1;
  for (let k = 2; k < use.length; k++) {
    if (orient(i0, i1, use[k]) !== 0) {
      third = k;
      break;
    }
  }
  if (third < 0) throw new Error('all points are on one line');
  const i2 = use[third];

  // triangles: (a, b, c) counter-clockwise; a ghost triangle has c = GHOST and its edge a->b
  // has the outside of the hull on its left
  const GHOST = -1;
  const ta: number[] = [], tb: number[] = [], tc: number[] = [];
  const alive: number[] = [];
  const add = (a: number, b: number, c: number): void => {
    // keep the ghost vertex in slot c
    if (a === GHOST) {
      ta.push(b);
      tb.push(c);
      tc.push(GHOST);
    } else if (b === GHOST) {
      ta.push(c);
      tb.push(a);
      tc.push(GHOST);
    } else {
      ta.push(a);
      tb.push(b);
      tc.push(c);
    }
    alive.push(1);
  };
  if (orient(i0, i1, i2) > 0) add(i0, i1, i2);
  else add(i0, i2, i1);
  {
    const a = ta[0], b = tb[0], c = tc[0];
    add(b, a, GHOST);
    add(c, b, GHOST);
    add(a, c, GHOST);
  }

  const inDisk = (t: number, p: number): boolean => {
    const a = ta[t], b = tb[t], c = tc[t];
    if (c === GHOST) {
      const o = orient(a, b, p);
      if (o > 0) return true;
      if (o < 0) return false;
      // on the hull edge's line: inside only strictly between its ends
      const d1 = (gx[p] - gx[a]) * (gx[b] - gx[a]) + (gy[p] - gy[a]) * (gy[b] - gy[a]);
      const d2 = (gx[p] - gx[b]) * (gx[a] - gx[b]) + (gy[p] - gy[b]) * (gy[a] - gy[b]);
      return d1 > 0 && d2 > 0;
    }
    const ax = gx[a] - gx[p], ay = gy[a] - gy[p];
    const bx = gx[b] - gx[p], by = gy[b] - gy[p];
    const cx = gx[c] - gx[p], cy = gy[c] - gy[p];
    const det = (ax * ax + ay * ay) * (bx * cy - by * cx) - (bx * bx + by * by) * (ax * cy - ay * cx) + (cx * cx + cy * cy) * (ax * by - ay * bx);
    return det > 0;
  };

  const N1 = count + 1; // edge key base; the ghost vertex is `count`
  const id = (v: number): number => (v === GHOST ? count : v);
  const bad: number[] = [];
  const edges = new Set<number>();
  for (let k = 2; k < use.length; k++) {
    if (k === third) continue;
    const p = use[k];
    bad.length = 0;
    for (let t = 0; t < ta.length; t++) if (alive[t] && inDisk(t, p)) bad.push(t);
    if (bad.length === 0) throw new Error(`triangulation lost point ${p}`);
    edges.clear();
    for (const t of bad) {
      const a = id(ta[t]), b = id(tb[t]), c = id(tc[t]);
      edges.add(a * N1 + b);
      edges.add(b * N1 + c);
      edges.add(c * N1 + a);
    }
    for (const t of bad) {
      alive[t] = 0;
      const v = [ta[t], tb[t], tc[t]];
      for (let e = 0; e < 3; e++) {
        const a = v[e], b = v[(e + 1) % 3];
        // an edge whose reverse is also in the cavity is inside it
        if (edges.has(id(b) * N1 + id(a))) continue;
        add(a, b, p);
      }
    }
  }
  const out: number[] = [];
  for (let t = 0; t < ta.length; t++) if (alive[t] && tc[t] !== GHOST) out.push(ta[t], tb[t], tc[t]);
  return { triangles: Uint32Array.from(out), skipped };
}

/** Delaunay triangulation of the landmarks' x,y (the capture view). */
export function triangulateLandmarks(lm: FaceLandmarks): Triangulation {
  const problems = faceLandmarkProblems(lm);
  if (problems.length) throw new Error(problems.join('; '));
  const n = FACE_LANDMARK_COUNT;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = lm[i * 3], y = lm[i * 3 + 1];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  const span = x1 - x0 > y1 - y0 ? x1 - x0 : y1 - y0;
  const k = (TRIANGULATION_GRID - 1) / span;
  const gx = new Int32Array(n), gy = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    gx[i] = Math.floor((lm[i * 3] - x0) * k + 0.5);
    gy[i] = Math.floor((lm[i * 3 + 1] - y0) * k + 0.5);
  }
  return delaunayGrid(gx, gy, n);
}

// ---------------------------------------------------------------------------------------------
// Mesh, scene, camera
// ---------------------------------------------------------------------------------------------

export interface FaceMesh {
  /** 468 x,y,z. */
  positions: Float64Array;
  /** 468 unit normals, pointing out of the face. */
  normals: Float64Array;
  /** Counter-clockwise seen from the front of the face. */
  triangles: Uint32Array;
  /** Landmarks in no triangle. */
  skipped: number[];
}

export interface FaceMeshOptions {
  /**
   * When true (or when `triangles === FACE_TRIANGLES_852`), preserve the manifold triangle
   * winding `(a, b, c)` and compute true 3D outward normals without flipping `nz < 0` on
   * turned-head overhangs or undercut lips/nostrils.
   */
  canonicalWinding?: boolean;
}

/**
 * Triangles and smooth vertex normals for a landmark set. `triangles` is the tracker's own
 * table when the caller has it (any winding; it is wound to face +z unless canonicalWinding
 * is set or `triangles === FACE_TRIANGLES_852`); omitted, the landmarks are triangulated here.
 */
export function faceMesh(lm: FaceLandmarks, triangles?: ArrayLike<number>, opts?: FaceMeshOptions): FaceMesh {
  const problems = faceLandmarkProblems(lm);
  if (problems.length) throw new Error(problems.join('; '));
  const n = FACE_LANDMARK_COUNT;
  const positions = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i++) positions[i] = lm[i];
  let tri: ArrayLike<number>;
  let skipped: number[] = [];
  const preserve3dWinding = opts?.canonicalWinding === true || triangles === FACE_TRIANGLES_852;
  if (triangles) {
    if (triangles.length === 0 || triangles.length % 3 !== 0) throw new Error(`triangle table length ${triangles.length} is not a positive multiple of 3`);
    for (let i = 0; i < triangles.length; i++) {
      if (!Number.isInteger(triangles[i]) || triangles[i] < 0 || triangles[i] >= n) throw new Error(`triangle table entry ${i} = ${triangles[i]} is not a landmark index`);
    }
    tri = triangles;
  } else {
    const t = triangulateLandmarks(lm);
    tri = t.triangles;
    skipped = t.skipped;
  }
  const out: number[] = [];
  const acc = new Float64Array(n * 3);
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t];
    let b = tri[t + 1], c = tri[t + 2];
    const ux = positions[b * 3] - positions[a * 3], uy = positions[b * 3 + 1] - positions[a * 3 + 1], uz = positions[b * 3 + 2] - positions[a * 3 + 2];
    const vx = positions[c * 3] - positions[a * 3], vy = positions[c * 3 + 1] - positions[a * 3 + 1], vz = positions[c * 3 + 2] - positions[a * 3 + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    if (preserve3dWinding) {
      if (nx * nx + ny * ny + nz * nz <= 1e-24) continue;
    } else {
      if (nz === 0) continue;
      if (nz < 0) {
        const s = b;
        b = c;
        c = s;
        nx = -nx;
        ny = -ny;
        nz = -nz;
      }
    }
    out.push(a, b, c);
    // the cross product's length is twice the area: the sum is area weighted
    for (const v of [a, b, c]) {
      acc[v * 3] += nx;
      acc[v * 3 + 1] += ny;
      acc[v * 3 + 2] += nz;
    }
  }
  if (out.length === 0) throw new Error('no triangle has area');
  const normals = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const x = acc[i * 3], y = acc[i * 3 + 1], z = acc[i * 3 + 2];
    const l = Math.sqrt(x * x + y * y + z * z);
    if (l > 0) {
      normals[i * 3] = x / l;
      normals[i * 3 + 1] = y / l;
      normals[i * 3 + 2] = z / l;
    } else normals[i * 3 + 2] = 1;
  }
  if (triangles) {
    const used = new Uint8Array(n);
    for (const v of out) used[v] = 1;
    for (let i = 0; i < n; i++) if (!used[i]) skipped.push(i);
  }
  return { positions, normals, triangles: Uint32Array.from(out), skipped };
}

/** The portrait camera: one cell, the pivot in its centre. */
export function portraitCamera(cell_w = 96, cell_h = cell_w): CameraSpec {
  if (!Number.isInteger(cell_w) || !Number.isInteger(cell_h) || cell_w < 16 || cell_h < 16 || cell_w % 2 !== 0 || cell_w > 512 || cell_h > 512) {
    throw new Error(`portrait cell ${cell_w}x${cell_h}: sides must be integers 16..512 and the width even`);
  }
  return { cell_w, cell_h, origin_px: [cell_w / 2, cell_h >> 1], ground_y_px: cell_h - 2, metres_per_texel: METRES_PER_TEXEL_96, phi_deg: 0 };
}

/** The ramp a face is drawn on: the one named `skin`, else the first that is not emissive. */
export function portraitMaterial(ramps: RampSpec): number {
  const skin = ramps.ramps.findIndex((r) => r.name === 'skin');
  if (skin >= 0) return skin;
  const first = ramps.ramps.findIndex((r) => !r.emissive);
  return first >= 0 ? first : 0;
}

export interface FacePose {
  /** Turn of the head in degrees: positive yaw brings the nose to the image right. */
  yaw_deg?: number;
  /** Positive pitch lifts the chin. */
  pitch_deg?: number;
  /** Positive roll tips the head counter-clockwise in the image. */
  roll_deg?: number;
  /** Mirror left and right before anything else (a selfie view). */
  mirror?: boolean;
}

export interface FaceSceneOptions extends FacePose {
  /** Texels left free between the unturned face and the cell edge (default 6, at least 2). */
  margin?: number;
  /** Material id = ramp index (default portraitMaterial). */
  material: number;
  /** The tracker's own triangle table, when the caller has it. */
  triangles?: ArrayLike<number>;
}

export interface FaceScene {
  scene: FrameScene;
  mesh: FaceMesh;
  /** Texels per landmark unit. */
  scale: number;
  /** Landmarks that project outside the cell or onto its 1 px border: the kernel crops there. */
  outside: number;
  /** Height of the unturned face in texels. */
  face_px: number;
}

/**
 * The landmark mesh as a FrameScene of one face part, scaled so the unturned face fits the
 * cell inside `margin` and centred on the cell. The head turns about the centre of its
 * bounding box at the depth of its rearmost landmark.
 */
export function faceScene(lm: FaceLandmarks, cam: CameraSpec, opts: FaceSceneOptions): FaceScene {
  const n = FACE_LANDMARK_COUNT;
  const problems = faceLandmarkProblems(lm);
  if (problems.length) throw new Error(problems.join('; '));
  const margin = opts.margin ?? 6;
  // 2 = the outline texel and the cell's free border texel
  if (!(margin >= 2)) throw new Error(`margin ${margin} is below 2: the outline and the cell's 1 px border need a texel each`);
  if (margin * 2 >= cam.cell_w - 8 || margin * 2 >= cam.cell_h - 8) throw new Error(`margin ${margin} leaves no room in a ${cam.cell_w}x${cam.cell_h} cell`);
  for (const [k, v] of [['yaw_deg', opts.yaw_deg], ['pitch_deg', opts.pitch_deg], ['roll_deg', opts.roll_deg]] as const) {
    if (v !== undefined && !(v >= -60 && v <= 60)) throw new Error(`${k} ${v} is outside -60..60`);
  }
  const src = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i++) src[i] = lm[i];
  if (opts.mirror) for (let i = 0; i < n; i++) src[i * 3] = -src[i * 3];
  const mesh = faceMesh(src, opts.triangles);

  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity;
  for (let i = 0; i < n; i++) {
    const x = src[i * 3], y = src[i * 3 + 1], z = src[i * 3 + 2];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
    if (z < z0) z0 = z;
  }
  const sx = (cam.cell_w - 2 * margin) / (x1 - x0), sy = (cam.cell_h - 2 * margin) / (y1 - y0);
  const scale = sx < sy ? sx : sy;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;

  const yaw = (opts.yaw_deg ?? 0) * DEG2RAD, pitch = (opts.pitch_deg ?? 0) * DEG2RAD, roll = (opts.roll_deg ?? 0) * DEG2RAD;
  const cyw = cos(yaw), syw = sin(yaw), cp = cos(pitch), sp = sin(pitch), cr = cos(roll), sr = sin(roll);
  // roll about z, then yaw about y, then pitch about x
  const rot = (x: number, y: number, z: number, out: number[]): void => {
    const xr = x * cr - y * sr, yr = x * sr + y * cr;
    const xy = xr * cyw + z * syw, zy = -xr * syw + z * cyw;
    out[0] = xy;
    out[1] = yr * cp + zy * sp;
    out[2] = -yr * sp + zy * cp;
  };
  const m = cam.metres_per_texel;
  // world Y of the cell's centre row boundary: texel y = ground_y_px + 1 - Y / m
  const yMid = (cam.ground_y_px + 1 - cam.cell_h / 2) * m;
  const k = scale * m;
  const b = new FrameSceneBuilder(0, 0);
  const p = [0, 0, 0], q = [0, 0, 0];
  let outside = 0;
  for (let i = 0; i < n; i++) {
    rot(src[i * 3] - cx, src[i * 3 + 1] - cy, src[i * 3 + 2] - z0, p);
    rot(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2], q);
    b.vertex([p[0] * k, p[1] * k + yMid, p[2] * k], q);
    // texel position of the landmark: x = W / 2 + offset, y = H / 2 - offset
    const tx = cam.cell_w / 2 + p[0] * scale, ty = cam.cell_h / 2 - p[1] * scale;
    if (tx < 1 || tx > cam.cell_w - 1 || ty < 1 || ty > cam.cell_h - 1) outside++;
  }
  const at = { partId: FACE_PART_ID, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: opts.material, layerPriority: 1, partClass: PART_CLASS.face, flags: 0 };
  for (let t = 0; t < mesh.triangles.length; t += 3) b.triangle(mesh.triangles[t], mesh.triangles[t + 1], mesh.triangles[t + 2], at);
  return { scene: b.finish(), mesh, scale, outside, face_px: (y1 - y0) * scale };
}

export interface PortraitOptions extends FacePose {
  /** Cell side, or [width, height] (default 96). */
  cell?: number | [number, number];
  margin?: number;
  /** Default LOOKS.portrait_chiaroscuro. Any look renders; the woodcut is this one. */
  look?: LookSpec;
  material?: number;
  triangles?: ArrayLike<number>;
  /**
   * Kernel options: style parameter overrides, patch edits, a trace.
   * The Sobel ink threshold is a tone difference per texel, so a bigger face has gentler
   * gradients and loses its lines: unless `render.style.sobel_ink` is given, a face taller
   * than SOBEL_REFERENCE_FACE_PX gets the look's threshold times sqrt(reference / height).
   * (The full ratio inks the mesh facets; the square root was chosen by eye at 160 px.)
   * Smaller faces keep the look's threshold.
   */
  render?: RenderOptions;
}

export interface PortraitReport {
  landmarks: number;
  triangles: number;
  /** Landmarks in no triangle. */
  skipped: number[];
  /** Landmarks outside the cell or on its 1 px border: the face does not fit and is cropped there. */
  outside: number;
  /** Opaque texels on the cell's 1 px border (the sheet gates want 0). */
  border: number;
  /** Opaque texels of the diffuse layer. */
  opaque: number;
  /** hashFrameScene of the scene: what a PixelPatch of this portrait is keyed to. */
  geometry_hash: string;
  /** Texels per landmark unit. */
  scale: number;
  /** Height of the unturned face in texels. */
  face_px: number;
  /** The Sobel ink threshold the cell was rendered with (0 = no Sobel ink in this look). */
  sobel_ink: number;
}

export interface Portrait {
  cell: CellResult;
  scene: FrameScene;
  camera: CameraSpec;
  look: LookSpec;
  material: number;
  mesh: FaceMesh;
  report: PortraitReport;
}

/** Render a face landmark set as one portrait cell. */
export function renderPortrait(lm: FaceLandmarks, ramps: RampSpec, opts: PortraitOptions = {}): Portrait {
  const size = opts.cell ?? 96;
  const camera = typeof size === 'number' ? portraitCamera(size) : portraitCamera(size[0], size[1]);
  const look = opts.look ?? PORTRAIT_CHIAROSCURO;
  const material = opts.material ?? portraitMaterial(ramps);
  if (!Number.isInteger(material) || material < 0 || material >= ramps.ramps.length) throw new Error(`material ${material} is not a ramp of ${ramps.id}`);
  const fs = faceScene(lm, camera, { margin: opts.margin, material, triangles: opts.triangles, yaw_deg: opts.yaw_deg, pitch_deg: opts.pitch_deg, roll_deg: opts.roll_deg, mirror: opts.mirror });
  let render = opts.render ?? DEFAULT_OPTIONS;
  let sobel = styleParams(look, render).sobel_ink;
  if (sobel > 0 && render.style?.sobel_ink === undefined) {
    const scaled = fs.face_px > SOBEL_REFERENCE_FACE_PX ? Math.max(1, Math.floor(sobel * Math.sqrt(SOBEL_REFERENCE_FACE_PX / fs.face_px) + 0.5)) : sobel;
    if (scaled !== sobel) {
      sobel = scaled;
      render = { ...render, style: { ...render.style, sobel_ink: scaled } };
    }
  }
  const cell = renderCellWith(fs.scene, camera, 0, look, ramps, new Map(), render);
  let opaque = 0, border = 0;
  for (let y = 0; y < cell.h; y++) {
    for (let x = 0; x < cell.w; x++) {
      if (cell.index[y * cell.w + x] === TRANSPARENT) continue;
      opaque++;
      if (x === 0 || y === 0 || x === cell.w - 1 || y === cell.h - 1) border++;
    }
  }
  return {
    cell,
    scene: fs.scene,
    camera,
    look,
    material,
    mesh: fs.mesh,
    report: { landmarks: FACE_LANDMARK_COUNT, triangles: fs.mesh.triangles.length / 3, skipped: fs.mesh.skipped, outside: fs.outside, border, opaque, geometry_hash: hashFrameScene(fs.scene), scale: fs.scale, face_px: fs.face_px, sobel_ink: sobel },
  };
}

// ---------------------------------------------------------------------------------------------
// Synthetic landmark set
// ---------------------------------------------------------------------------------------------

export interface SyntheticFaceOptions {
  /** Seed of the fill points (default 1). */
  seed?: number;
  /** Height of brow, nose, lips, sockets and chin: 1 is the modelled face, 0 a bare egg. */
  relief?: number;
}

/** Half-width of the synthetic face outline at height y (the unit is the face's half-width). */
function ovalHalfWidth(y: number): number {
  if (y >= 0) {
    const t = y / 1.25;
    return t >= 1 ? 0 : Math.sqrt(1 - t * t);
  }
  const t = -y / 1.5;
  return t >= 1 ? 0 : Math.sqrt(1 - t * t) * (1 - 0.22 * t * t);
}

function bump(x: number, y: number, cx: number, cy: number, sx: number, sy: number): number {
  const u = (x - cx) / sx, v = (y - cy) / sy;
  return exp(-(u * u + v * v));
}

/** Height of the synthetic face above its back plane. */
export function syntheticFaceHeight(x: number, y: number, relief = 1): number {
  let w = ovalHalfWidth(y);
  if (w < 0.05) w = 0.05;
  let r2 = (x / w) * (x / w);
  if (r2 > 1) r2 = 1;
  const ty = y >= 0 ? y / 1.25 : -y / 1.5;
  const v2 = ty > 1 ? 1 : ty * ty;
  // fourth powers: the front of the face is nearly flat, the sides and the crown turn away fast
  const z = 0.8 * Math.sqrt(1 - 0.93 * r2 * r2) * Math.sqrt(1 - 0.72 * v2 * v2);
  if (relief === 0) return z;
  // every feature off the centre line is the sum of a left and a right bump, so the surface
  // has no crease at x = 0
  const pair = (cx: number, cy: number, sx: number, sy: number): number => bump(x, y, cx, cy, sx, sy) + bump(x, y, -cx, cy, sx, sy);
  let f = 0;
  // brow ridge, eye socket, eyeball
  f += 0.09 * pair(0.42, 0.44, 0.3, 0.085);
  f -= 0.15 * pair(0.42, 0.2, 0.22, 0.12);
  f += 0.07 * pair(0.42, 0.19, 0.12, 0.07);
  // nose: a ridge that grows toward the tip, the tip, the wings
  if (y < 0.4 && y > -0.5) {
    const along = (0.4 - y) / 0.68;
    const grow = along > 1 ? 1 : along;
    const end = y > -0.28 ? 1 : exp(-((y + 0.28) / 0.07) * ((y + 0.28) / 0.07));
    f += 0.24 * grow * end * exp(-(x / 0.095) * (x / 0.095));
  }
  f += 0.16 * bump(x, y, 0, -0.27, 0.16, 0.13);
  f += 0.1 * pair(0.17, -0.33, 0.08, 0.07);
  // cheekbone
  f += 0.05 * pair(0.62, -0.05, 0.25, 0.2);
  // lips and the line between them
  f += 0.1 * bump(x, y, 0, -0.665, 0.28, 0.055);
  f += 0.11 * bump(x, y, 0, -0.8, 0.24, 0.065);
  f -= 0.08 * bump(x, y, 0, -0.73, 0.3, 0.028);
  // chin
  f += 0.1 * bump(x, y, 0, -1.15, 0.3, 0.17);
  return z + relief * f;
}

/**
 * A synthetic 468-landmark face: feature points laid on the outline, eyes, brows, nose and
 * lips of a modelled face surface, the rest spread evenly by best-candidate sampling.
 * It is NOT a captured face and its point order is not a tracker's: use it to test the
 * portrait path, not to stand in for the tracker's triangle table.
 */
export function syntheticFaceLandmarks(opts: SyntheticFaceOptions = {}): Float64Array {
  const relief = opts.relief ?? 1;
  const xs: number[] = [], ys: number[] = [];
  const put = (x: number, y: number): void => {
    xs.push(x);
    ys.push(y);
  };
  // outline, 40 points, slightly inside the oval; the half step keeps a polygon edge, not a
  // corner, at the top, the chin and the widest row
  for (let i = 0; i < 40; i++) {
    const a = (TAU * (i + 0.5)) / 40;
    const s = sin(a), c = cos(a);
    if (c >= 0) put(0.985 * s, 0.985 * 1.25 * c);
    else put(0.985 * s * (1 - 0.22 * c * c), 0.985 * 1.5 * c);
  }
  const ring = (cx: number, cy: number, rx: number, ry: number, count: number, phase = 0): void => {
    for (let i = 0; i < count; i++) {
      const a = (TAU * (i + phase)) / count;
      put(cx + rx * cos(a), cy + ry * sin(a));
    }
  };
  for (const side of [-1, 1]) {
    // eye: lid ring, inner ring, centre
    ring(side * 0.42, 0.2, 0.17, 0.075, 12);
    ring(side * 0.42, 0.2, 0.08, 0.04, 6, 0.5);
    put(side * 0.42, 0.2);
    // brow: two rows
    for (let i = 0; i < 6; i++) {
      const t = i / 5;
      put(side * (0.16 + 0.54 * t), 0.4 + 0.06 * (1 - (2 * t - 1) * (2 * t - 1)));
    }
    for (let i = 0; i < 5; i++) {
      const t = i / 4;
      put(side * (0.2 + 0.46 * t), 0.49 + 0.05 * (1 - (2 * t - 1) * (2 * t - 1)));
    }
    // nose side, wing, cheekbone
    for (let i = 0; i < 6; i++) put(side * (0.07 + 0.018 * i), 0.3 - 0.11 * i);
    ring(side * 0.17, -0.34, 0.07, 0.06, 4, 0.5);
    ring(side * 0.62, -0.05, 0.14, 0.12, 4);
  }
  // nose ridge, tip, under the nose
  for (let i = 0; i < 7; i++) put(0, 0.32 - 0.1 * i);
  ring(0, -0.27, 0.1, 0.09, 8, 0.5);
  for (let i = -1; i <= 1; i++) put(0.09 * i, -0.47);
  // lips: outer ring, the line, inner rows
  ring(0, -0.73, 0.34, 0.13, 16);
  for (let i = 0; i < 9; i++) put(-0.28 + 0.07 * i, -0.73);
  for (let i = 0; i < 5; i++) put(-0.2 + 0.1 * i, -0.675);
  for (let i = 0; i < 5; i++) put(-0.2 + 0.1 * i, -0.795);
  // chin
  ring(0, -1.15, 0.2, 0.12, 5, 0.25);

  if (xs.length > FACE_LANDMARK_COUNT) throw new Error('synthetic face: too many feature points');
  // fill: of 16 random candidates inside the oval, keep the one farthest from every point so far
  const rng = new Xoshiro128(opts.seed ?? 1);
  while (xs.length < FACE_LANDMARK_COUNT) {
    let bestX = 0, bestY = 0, bestD = -1;
    for (let c = 0; c < 16; ) {
      const x = rng.nextFloat() * 2 - 1;
      const y = rng.nextFloat() * 2.75 - 1.5;
      const ax = x < 0 ? -x : x;
      if (ax > 0.96 * ovalHalfWidth(y / 0.97)) continue;
      c++;
      let d = Infinity;
      for (let i = 0; i < xs.length; i++) {
        const dx = xs[i] - x, dy = ys[i] - y;
        const dd = dx * dx + dy * dy;
        if (dd < d) d = dd;
      }
      if (d > bestD) {
        bestD = d;
        bestX = x;
        bestY = y;
      }
    }
    put(bestX, bestY);
  }
  const out = new Float64Array(FACE_LANDMARK_COUNT * 3);
  for (let i = 0; i < FACE_LANDMARK_COUNT; i++) {
    out[i * 3] = xs[i];
    out[i * 3 + 1] = ys[i];
    out[i * 3 + 2] = syntheticFaceHeight(xs[i], ys[i], relief);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// 2.2.0 Hybrid 3D Portrait Forge: canonical 468 sculpt, cranium/hair/collar, Bayer bust & talk strip
// ---------------------------------------------------------------------------------------------

export type PortraitHeadPreset =
  | 'hero_vagabond'
  | 'hero_child'
  | 'hero_youth'
  | 'sage_human'
  | 'ranger_cloak'
  | 'smith'
  | 'iron_knight'
  | 'drowned_wraith';

export interface CanonicalFaceOptions {
  preset?: PortraitHeadPreset;
  relief?: number;
  /** Sunken buccal cheek hollow depth (0..2). */
  cheek_hollow?: number;
  /** Jawline width/squareness (0..1.5). */
  jaw_square?: number;
  /** Supraorbital brow ridge overhang (0..2). */
  brow_depth?: number;
  /** ARKit-style lower jaw opening (0..1) for animated talk strips. */
  jaw_open?: number;
  /** Lip rounding / funnel (0..1) for 'oh'/'oo' visemes. */
  mouth_funnel?: number;
  /** Eyelid closure (0..1) for idle blinks. */
  blink?: number;
}

interface HeadPresetDefaults {
  relief: number;
  cheek_hollow: number;
  jaw_square: number;
  brow_depth: number;
  brow_veil: number;
  jaw_stubble: number;
  width_scale: number;
  height_scale: number;
  hair_kind: 'hair_b' | 'child_tousle' | 'sage_long' | 'jane_hood' | 'smith_tied' | 'iron_knight_helm' | 'husk_shroud';
}

export const HEAD_PRESET_DEFAULTS: Record<PortraitHeadPreset, HeadPresetDefaults> = {
  hero_vagabond: {
    relief: 1.18,
    cheek_hollow: 1.15,
    jaw_square: 0.75,
    brow_depth: 1.15,
    brow_veil: 0.48,
    jaw_stubble: 0.62,
    width_scale: 0.98,
    height_scale: 1.02,
    hair_kind: 'hair_b',
  },
  hero_child: {
    relief: 0.72,
    cheek_hollow: 0.18,
    jaw_square: 0.15,
    brow_depth: 0.38,
    brow_veil: 0.12,
    jaw_stubble: 0,
    width_scale: 0.93,
    height_scale: 0.96,
    hair_kind: 'child_tousle',
  },
  hero_youth: {
    relief: 0.92,
    cheek_hollow: 0.55,
    jaw_square: 0.45,
    brow_depth: 0.72,
    brow_veil: 0.26,
    jaw_stubble: 0.12,
    width_scale: 0.99,
    height_scale: 0.98,
    hair_kind: 'hair_b',
  },
  sage_human: {
    relief: 1.22,
    cheek_hollow: 1.35,
    jaw_square: 0.35,
    brow_depth: 1.05,
    brow_veil: 0.52,
    jaw_stubble: 0,
    width_scale: 0.92,
    height_scale: 1.06,
    hair_kind: 'sage_long',
  },
  ranger_cloak: {
    relief: 0.96,
    cheek_hollow: 0.65,
    jaw_square: 0.25,
    brow_depth: 0.65,
    brow_veil: 0.42,
    jaw_stubble: 0,
    width_scale: 0.94,
    height_scale: 0.99,
    hair_kind: 'jane_hood',
  },
  smith: {
    relief: 0.86,
    cheek_hollow: 0.35,
    jaw_square: 0.2,
    brow_depth: 0.45,
    brow_veil: 0.14,
    jaw_stubble: 0,
    width_scale: 0.97,
    height_scale: 0.97,
    hair_kind: 'smith_tied',
  },
  iron_knight: {
    relief: 1.24,
    cheek_hollow: 0.48,
    jaw_square: 0.95,
    brow_depth: 1.20,
    brow_veil: 0.40,
    jaw_stubble: 0.72,
    width_scale: 1.00,
    height_scale: 0.99,
    hair_kind: 'iron_knight_helm',
  },
  drowned_wraith: {
    relief: 1.38,
    cheek_hollow: 1.75,
    jaw_square: 0.55,
    brow_depth: 1.35,
    brow_veil: 0.58,
    jaw_stubble: 0,
    width_scale: 0.90,
    height_scale: 1.05,
    hair_kind: 'husk_shroud',
  },
};

const BUCCAL_SET = new Set<number>(FACE_BUCCAL_HOLLOW_INDICES);
const CHEEKBONE_SET = new Set<number>(FACE_CHEEKBONE_INDICES);
const JAWLINE_SET = new Set<number>(FACE_JAWLINE_INDICES);
const BROW_SET = new Set<number>(FACE_BROW_RIDGE_INDICES);
const LOWER_JAW_SET = new Set<number>(FACE_LOWER_JAW_MOVING_INDICES);
const LEFT_UPPER_LID = new Set<number>([398, 384, 385, 386, 387, 388, 466]);
const RIGHT_UPPER_LID = new Set<number>([173, 157, 158, 159, 160, 161, 246]);
const INNER_MOUTH_SET = new Set<number>(FACE_INNER_MOUTH_LOOP);

/**
 * Canonical 468-landmark face indexed in MediaPipe order (`FACE_TRIANGLES_852` compatible),
 * with anatomical bone sculpting (buccal hollows, cheekbones, square jaw, brow ridge) and
 * speech/idle viseme deformation (`jaw_open`, `mouth_funnel`, `blink`).
 */
export function canonicalFaceLandmarks(opts: CanonicalFaceOptions = {}): Float64Array {
  const preset = opts.preset ? HEAD_PRESET_DEFAULTS[opts.preset] : HEAD_PRESET_DEFAULTS.hero_vagabond;
  const relief = opts.relief ?? preset.relief;
  const cheekHollow = opts.cheek_hollow ?? preset.cheek_hollow;
  const jawSquare = opts.jaw_square ?? preset.jaw_square;
  const browDepth = opts.brow_depth ?? preset.brow_depth;
  const jawOpen = Math.max(0, Math.min(1, opts.jaw_open ?? 0));
  const funnel = Math.max(0, Math.min(1, opts.mouth_funnel ?? 0));
  const blink = Math.max(0, Math.min(1, opts.blink ?? 0));

  const out = new Float64Array(FACE_LANDMARK_COUNT * 3);
  for (let i = 0; i < FACE_LANDMARK_COUNT; i++) {
    const rawX = FACE_CANONICAL_XY[i * 2];
    const rawY = FACE_CANONICAL_XY[i * 2 + 1];
    let x = rawX * preset.width_scale;
    let y = rawY * preset.height_scale;
    // Remap Y slightly when sampling syntheticFaceHeight so nose relief aligns with canonical landmarks,
    // and wrap lateral temple/cheek depth smoothly around the skull cylinder so yaw turns never bulge like a flat mask.
    let z = syntheticFaceHeight(rawX / 0.94, rawY / 0.90, relief * 0.80) - 0.18 * Math.pow(Math.min(1, Math.abs(rawX) / 0.78), 2.1);

    // 1. Almond palpebral fissure & classical portrait proportion resculpt:
    // Balanced 3:4 portrait oval with proportionate lower-third chin length and soft nose bridge relief.
    const rawAx = Math.abs(rawX);
    x *= 0.955;
    if (rawY > 0.18) {
      const foreheadBlend = Math.min(1, (rawY - 0.18) / 0.65);
      x *= 1 + 0.05 * foreheadBlend;
    }
    if (rawY > 0.68) {
      // Curve upper forehead dome smoothly backward into the skull hairline so top-row face triangles never poke through hair locks.
      const crownCurve = Math.min(1.3, (rawY - 0.68) / 0.34);
      z -= 0.16 * crownCurve * crownCurve;
      y -= 0.05 * crownCurve * preset.height_scale;
    }
    if (rawY < -0.52) {
      // Compact lower-jaw/chin vertical stretch slightly for classical 1:1:1 facial thirds (prevents elongated pointy cone chin).
      const chinLift = Math.min(1, (-rawY - 0.52) / 0.92);
      y += 0.125 * chinLift * preset.height_scale;
    }
    // Soften steep lateral nose-wall step slightly so Sobel draws a clean nose contour rather than a thick gash.
    const noseBridgeField = exp(-(rawX * rawX) / 0.022 - ((rawY + 0.04) * (rawY + 0.04)) / 0.14);
    if (noseBridgeField > 0.02) {
      z -= 0.045 * relief * noseBridgeField;
    }
    const eyeField = exp(-((rawAx - 0.352) * (rawAx - 0.352)) / 0.026 - ((rawY - 0.245) * (rawY - 0.245)) / 0.040);
    if (eyeField > 0.02) {
      const targetEyeY = 0.215 * preset.height_scale;
      y = targetEyeY + (y - targetEyeY) * (1 - 0.38 * eyeField) - 0.018 * eyeField * preset.height_scale;
      const eyeCenterX = Math.sign(x || 1) * 0.342 * preset.width_scale;
      x = eyeCenterX + (x - eyeCenterX) * (1 + 0.20 * eyeField);
      z -= 0.024 * eyeField;
    }

    // 2. Natural horizontal mouth & lips: suppress syntheticFaceHeight's narrow legacy lip bump smoothly
    // across a broad oral field (zero sharp lateral X-compression that could light a bright corner "fang" texel!).
    const mouthYCenter = -0.535 * preset.height_scale;
    const wideMouthField = exp(-(rawX * rawX) / 0.24 - ((rawY + 0.585) * (rawY + 0.585)) / 0.085);
    const mouthField = exp(-(rawX * rawX) / 0.115 - ((rawY + 0.586) * (rawY + 0.586)) / 0.050);
    if (wideMouthField > 0.01) {
      const smoothJawZ = syntheticFaceHeight(0, -0.50, relief * 0.76) - 0.065 - 0.24 * (rawX * rawX);
      z = z * (1 - 0.88 * mouthField) + smoothJawZ * (0.88 * mouthField);
      x *= 1 + 0.32 * wideMouthField;
      const closeFactor = 0.62 * mouthField;
      y = mouthYCenter + (y - mouthYCenter) * (1 - closeFactor);
      const dyM = (y - mouthYCenter) / Math.max(0.7, preset.height_scale);
      const lateralTaper = exp(-(x * x) / 0.065);
      const upperVermilion = exp(-((dyM - 0.032) * (dyM - 0.032)) / 0.0022) * lateralTaper;
      const lowerVermilion = exp(-((dyM + 0.038) * (dyM + 0.038)) / 0.0026) * exp(-(x * x) / 0.056);
      z += relief * (0.008 * upperVermilion + 0.012 * lowerVermilion);
    }

    // 3. Smooth buccal hollow, malar cheekbone prominence, and balanced jaw/chin oval.
    const ax = Math.abs(x);
    const buccalField = exp(-((ax - 0.48) * (ax - 0.48)) / 0.036 - ((y + 0.34) * (y + 0.34)) / 0.082);
    const malarField = exp(-((ax - 0.56) * (ax - 0.56)) / 0.038 - ((y + 0.05) * (y + 0.05)) / 0.044);
    z -= cheekHollow * (0.068 * buccalField + (BUCCAL_SET.has(i) ? 0.022 : 0));
    z += cheekHollow * (0.040 * malarField + (CHEEKBONE_SET.has(i) ? 0.018 : 0));
    x -= Math.sign(x) * (0.028 + cheekHollow * 0.018) * buccalField;

    // 4. Anatomical lower-cheek & rounded chin/jawline taper (`y < -0.06`), modulated by character `jawSquare`.
    if (y < -0.06) {
      const tJaw = Math.min(1, (-y - 0.06) / 0.88);
      const cheekSlim = 0.088 * Math.pow(tJaw, 0.90) * (1 - 0.38 * jawSquare);
      x *= 1 - cheekSlim;
      // Gently broaden the chin pad (`y < -0.82`) slightly so the chin tip stays rounded/chiseled rather than needle-pointed.
      if (y < -0.82) {
        const chinRound = Math.min(1, (-y - 0.82) / 0.45);
        x *= 1 + 0.065 * chinRound;
      }
      const jawField = exp(-((y + 0.76) * (y + 0.76)) / 0.12);
      x += Math.sign(x) * jawSquare * (0.038 * jawField * ax + (JAWLINE_SET.has(i) ? 0.012 : 0));
      z += jawSquare * 0.022 * jawField;
    }

    // 5. Supraorbital brow overhang & deep eye-socket contrast.
    const browField = exp(-((y - 0.37) * (y - 0.37)) / 0.016) * exp(-((ax - 0.36) * (ax - 0.36)) / 0.085);
    z += browDepth * (0.068 * browField + (BROW_SET.has(i) ? 0.022 : 0));

    // 6. Eyelid blink: bring upper lid arc down to the lower lid line (~0.165).
    if (blink > 0 && (LEFT_UPPER_LID.has(i) || RIGHT_UPPER_LID.has(i))) {
      const lowerY = 0.165 * preset.height_scale;
      y = y + (lowerY - y) * blink * 0.95;
      z += 0.018 * blink;
    }

    // 7. Speech visemes: hinge lower jaw around TMJ condyles (y = -0.15, z = 0.25) + lip funnel.
    if (jawOpen > 0 && LOWER_JAW_SET.has(i)) {
      const weight = INNER_MOUTH_SET.has(i) ? 1.0 : Math.min(1, Math.max(0.28, (-y - 0.48) / 0.52));
      const ang = jawOpen * 0.25 * weight;
      const dy = y - -0.15;
      const dz = z - 0.25;
      const ca = cos(ang), sa = sin(ang);
      y = -0.15 + dy * ca - dz * sa - jawOpen * 0.072 * weight;
      z = 0.25 + dy * sa + dz * ca;
    }
    if (funnel > 0 && ax < 0.48 && y < -0.42 && y > -0.88) {
      const lipW = exp(-((y - mouthYCenter) * (y - mouthYCenter)) / 0.022);
      x *= 1 - 0.32 * funnel * lipW;
      z += 0.058 * funnel * lipW;
    }

    out[i * 3] = x;
    out[i * 3 + 1] = y;
    out[i * 3 + 2] = z;
  }
  return out;
}

const CALIB_RIGID_INDICES = [1, 4, 6, 8, 9, 10, 33, 133, 263, 362, 152, 234, 454];

/**
 * Calibrate monocular MediaPipe Z-depth scale from a frontal capture and a turned capture
 * (`yawDeg` != 0) by linear least-squares over rigid skull landmarks. Pure deterministic math.
 */
export function calibrateTurnaroundDepth(frontLm: FaceLandmarks, turnedLm: FaceLandmarks, yawDeg: number): { zScale: number; calibrated: Float64Array } {
  const p0 = faceLandmarkProblems(frontLm);
  if (p0.length) throw new Error(`front landmarks: ${p0.join('; ')}`);
  const p1 = faceLandmarkProblems(turnedLm);
  if (p1.length) throw new Error(`turned landmarks: ${p1.join('; ')}`);
  if (!Number.isFinite(yawDeg) || Math.abs(yawDeg) < 5 || Math.abs(yawDeg) > 75) {
    throw new Error(`turnaround yawDeg ${yawDeg} must be between 5 and 75 degrees in magnitude`);
  }
  const centerMean = (lm: FaceLandmarks): [number, number] => {
    let sx = 0, sz = 0;
    for (const i of CALIB_RIGID_INDICES) {
      sx += lm[i * 3];
      sz += lm[i * 3 + 2];
    }
    return [sx / CALIB_RIGID_INDICES.length, sz / CALIB_RIGID_INDICES.length];
  };
  const [cx0, cz0] = centerMean(frontLm);
  const [cx1] = centerMean(turnedLm);
  const rad = yawDeg * DEG2RAD;
  const cyw = cos(rad), syw = sin(rad);
  let num = 0, den = 0;
  for (const i of CALIB_RIGID_INDICES) {
    const xf = frontLm[i * 3] - cx0;
    const zf = frontLm[i * 3 + 2] - cz0;
    const xt = turnedLm[i * 3] - cx1;
    const rhs = xt - xf * cyw;
    const lhs = zf * syw;
    num += lhs * rhs;
    den += lhs * lhs;
  }
  const rawScale = den > 1e-9 ? num / den : 1;
  const zScale = Math.max(0.35, Math.min(2.5, rawScale));
  const calibrated = new Float64Array(FACE_LANDMARK_COUNT * 3);
  for (let i = 0; i < FACE_LANDMARK_COUNT; i++) {
    calibrated[i * 3] = frontLm[i * 3];
    calibrated[i * 3 + 1] = frontLm[i * 3 + 1];
    calibrated[i * 3 + 2] = cz0 + (frontLm[i * 3 + 2] - cz0) * zScale;
  }
  return { zScale, calibrated };
}

export interface PhotoLumaMap {
  width: number;
  height: number;
  /** Row-major 0..255 integer luminance (`(77*R + 150*G + 29*B) >> 8`). */
  luma: Uint8Array;
}

/** Deterministic integer RGBA -> PhotoLumaMap converter (zero float drift). */
export function rgbaToPhotoLuma(width: number, height: number, rgba: ArrayLike<number>): PhotoLumaMap {
  if (width < 1 || height < 1 || rgba.length < width * height * 4) throw new Error(`invalid RGBA photo buffer for ${width}x${height}`);
  const luma = new Uint8Array(width * height);
  for (let i = 0, o = 0; i < width * height; i++, o += 4) {
    luma[i] = (77 * rgba[o] + 150 * rgba[o + 1] + 29 * rgba[o + 2]) >> 8;
  }
  return { width, height, luma };
}

function findMaterial(ramps: RampSpec, names: readonly string[], fallback: number): number {
  for (const name of names) {
    const idx = ramps.ramps.findIndex((r) => r.name === name);
    if (idx >= 0) return idx;
  }
  return fallback;
}

function addFanCap(
  b: FrameSceneBuilder,
  loop: readonly number[],
  facePositions: Float64Array,
  rotPos: (x: number, y: number, z: number) => [number, number, number],
  rotNrm: (nx: number, ny: number, nz: number) => [number, number, number],
  recessZ: number,
  normalLocal: [number, number, number],
  attrs: { partId: number; occlusionGroup: number; materialId: number; layerPriority: number; partClass: number; flags: number },
): void {
  let mx = 0, my = 0, mz = 0;
  for (const idx of loop) {
    mx += facePositions[idx * 3];
    my += facePositions[idx * 3 + 1];
    mz += facePositions[idx * 3 + 2];
  }
  mx /= loop.length;
  my /= loop.length;
  mz = mz / loop.length + recessZ;
  const cIdx = b.vertex(rotPos(mx, my, mz), rotNrm(normalLocal[0], normalLocal[1], normalLocal[2]));
  const ringVerts: number[] = [];
  for (const idx of loop) {
    ringVerts.push(b.vertex(rotPos(facePositions[idx * 3], facePositions[idx * 3 + 1], facePositions[idx * 3 + 2] + recessZ * 0.25), rotNrm(normalLocal[0], normalLocal[1], normalLocal[2])));
  }
  // Boundary half-edges of FACE_TRIANGLES_852 run `loop[i] -> loop[i+1]` on interior face tris,
  // so capping the hole outward requires `(ringVerts[(i+1)%N], ringVerts[i], cIdx)`.
  for (let i = 0; i < ringVerts.length; i++) {
    const u = ringVerts[i];
    const v = ringVerts[(i + 1) % ringVerts.length];
    b.triangle(v, u, cIdx, attrs);
  }
}

function addLatLonPatch(
  b: FrameSceneBuilder,
  rows: number,
  cols: number,
  evalPt: (u: number, v: number) => { p: [number, number, number]; n: [number, number, number] },
  rotPos: (x: number, y: number, z: number) => [number, number, number],
  rotNrm: (nx: number, ny: number, nz: number) => [number, number, number],
  attrs: { partId: number; occlusionGroup: number; materialId: number; layerPriority: number; partClass: number; flags: number },
  ccwFront = false,
): void {
  const grid: number[][] = [];
  for (let r = 0; r <= rows; r++) {
    const row: number[] = [];
    const v = r / rows;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const { p, n } = evalPt(u, v);
      const nl = Math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) || 1;
      row.push(b.vertex(rotPos(p[0], p[1], p[2]), rotNrm(n[0] / nl, n[1] / nl, n[2] / nl)));
    }
    grid.push(row);
  }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i00 = grid[r][c], i10 = grid[r][c + 1], i01 = grid[r + 1][c], i11 = grid[r + 1][c + 1];
      if (ccwFront) {
        b.triangle(i00, i11, i01, attrs);
        b.triangle(i00, i10, i11, attrs);
      } else {
        b.triangle(i00, i01, i11, attrs);
        b.triangle(i00, i11, i10, attrs);
      }
    }
  }
}

export interface SculptedPortraitOptions extends FacePose {
  preset?: PortraitHeadPreset;
  /** Optional custom or MediaPipe-captured 468 landmarks (overrides canonicalFaceLandmarks). */
  landmarks?: FaceLandmarks;
  cell?: number | [number, number];
  margin?: number;
  look?: LookSpec;
  relief?: number;
  cheek_hollow?: number;
  jaw_square?: number;
  brow_depth?: number;
  brow_veil?: number;
  jaw_stubble?: number;
  seed?: number;
  jaw_open?: number;
  mouth_funnel?: number;
  blink?: number;
  /** Add 3D cranium dome, character Hair B / hood / helm, and eye/mouth cavity caps (default true). */
  cranium_hair?: boolean;
  /** Extend neck, trapezius shoulders, and collar/scarf bust below the jaw (default false on square icons, true on busts). */
  bust?: boolean;
  /** Apply 4x4 Bayer binary-alpha stipple fade along the lower bust edge (default false, true on renderPortraitBust). */
  bayer_neck_fade?: boolean;
  /** Optional captured photo luminance + mocap_blend (0 = photo tone, 1 = pure 3D sculpt). */
  photo?: PhotoLumaMap;
  mocap_blend?: number;
  render?: RenderOptions;
}

const CRANIUM_PART_ID = 2;
const NECK_PART_ID = 3;
const COLLAR_PART_ID = 4;
const HAIR_PART_ID = 5;
const CAVITY_PART_ID = 6;

/**
 * Render a full 3D sculpted portrait (canonical 852-tri manifold face + eye/mouth cavities +
 * cranium + Hair B / hood / helm + optional collar/scarf bust + brow veil / stubble / photo-luma blend).
 * Runs 100% through the pure-TS deterministic CPU kernel, so every pixel is strictly `.hex` palette-legal.
 */
export function renderSculptedPortrait(ramps: RampSpec, opts: SculptedPortraitOptions = {}): Portrait {
  const presetId = opts.preset ?? 'hero_vagabond';
  const preset = HEAD_PRESET_DEFAULTS[presetId];
  const size = opts.cell ?? 96;
  const camera = typeof size === 'number' ? portraitCamera(size) : portraitCamera(size[0], size[1]);
  const look = opts.look ?? PORTRAIT_CHIAROSCURO;
  const skinMat = portraitMaterial(ramps);
  const darkMat = findMaterial(ramps, ['boot_dark', 'tunic_charcoal', 'husk_rot', 'leather'], skinMat);
  const scleraMat = findMaterial(ramps, ['steel', 'hair_silver', 'cloth_ash', 'shawl_ash', 'iron', 'husk_pallor', 'moon_silver', 'skin'], skinMat);
  const irisMat = findMaterial(ramps, ['robe_violet', 'cloak_green', 'dress_ochre', 'leather', 'gambeson_rust', 'drown_glow', 'hair'], darkMat);
  const hairMat = findMaterial(ramps, ['hair', 'hair_silver', 'hair_auburn', 'hair_dark', 'husk_rot'], darkMat);
  const lipShadeMat = findMaterial(ramps, ['leather', 'gambeson_rust', 'scarf_crimson', 'dress_ochre', 'husk_rot'], skinMat);
  const collarMat =
    presetId === 'hero_vagabond'
      ? findMaterial(ramps, ['scarf_crimson', 'tunic_charcoal'], darkMat)
      : presetId === 'sage_human'
        ? findMaterial(ramps, ['robe_violet', 'trim_gold'], darkMat)
        : presetId === 'ranger_cloak'
          ? findMaterial(ramps, ['cloak_green', 'leather'], darkMat)
          : presetId === 'smith'
            ? findMaterial(ramps, ['shawl_ash', 'dress_ochre'], darkMat)
            : presetId === 'iron_knight'
              ? findMaterial(ramps, ['gambeson_rust', 'iron'], darkMat)
              : findMaterial(ramps, ['tunic_charcoal', 'husk_rot', 'leather'], darkMat);
  const tunicMat = findMaterial(ramps, ['tunic_charcoal', 'robe_violet', 'cloak_green', 'dress_ochre', 'gambeson_rust', 'husk_rot', 'leather'], darkMat);
  const headgearMat =
    preset.hair_kind === 'jane_hood'
      ? findMaterial(ramps, ['cloak_green'], hairMat)
      : preset.hair_kind === 'iron_knight_helm'
        ? findMaterial(ramps, ['iron', 'steel'], hairMat)
        : hairMat;

  const lm =
    opts.landmarks ??
    canonicalFaceLandmarks({
      preset: presetId,
      relief: opts.relief,
      cheek_hollow: opts.cheek_hollow,
      jaw_square: opts.jaw_square,
      brow_depth: opts.brow_depth,
      jaw_open: opts.jaw_open,
      mouth_funnel: opts.mouth_funnel,
      blink: opts.blink,
    });

  const n = FACE_LANDMARK_COUNT;
  const problems = faceLandmarkProblems(lm);
  if (problems.length) throw new Error(problems.join('; '));
  const src = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i++) src[i] = lm[i];
  if (opts.mirror) for (let i = 0; i < n; i++) src[i * 3] = -src[i * 3];
  const mesh = faceMesh(src, FACE_TRIANGLES_852, { canonicalWinding: true });

  const withCranium = opts.cranium_hair !== false;
  const withBust = opts.bust === true;
  const margin = opts.margin ?? (camera.cell_w <= 64 ? 4 : 6);
  if (margin < 2) throw new Error(`margin ${margin} is below 2`);

  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity;
  for (let i = 0; i < n; i++) {
    const x = src[i * 3], y = src[i * 3 + 1], z = src[i * 3 + 2];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
    if (z < z0) z0 = z;
  }
  // Account for cranium crown (+0.34 above forehead), hair/cowl width, and anatomical clavicle/deltoid bust (-1.18 below chin)
  // plus head rotation margin so 3/4 poses never clip the 1 px cell border.
  const boxX0 = x0 - (withCranium ? 0.38 : 0.04) - (withBust ? 0.56 : 0);
  const boxX1 = x1 + (withCranium ? 0.38 : 0.04) + (withBust ? 0.56 : 0);
  const boxY1 = y1 + (withCranium ? (preset.hair_kind === 'iron_knight_helm' ? 0.46 : preset.hair_kind === 'jane_hood' ? 0.42 : 0.36) : 0.04);
  const boxY0 = y0 - (withBust ? 1.18 : withCranium ? 0.26 : 0.04);

  const sx = (camera.cell_w - 2 * margin) / (boxX1 - boxX0);
  const sy = (camera.cell_h - 2 * margin) / (boxY1 - boxY0);
  const scale = sx < sy ? sx : sy;
  const cx = (boxX0 + boxX1) / 2;
  const cy = (boxY0 + boxY1) / 2;
  const pivotZ = z0 + 0.12;

  const yaw = (opts.yaw_deg ?? 0) * DEG2RAD, pitch = (opts.pitch_deg ?? 0) * DEG2RAD, roll = (opts.roll_deg ?? 0) * DEG2RAD;
  const cyw = cos(yaw), syw = sin(yaw), cp = cos(pitch), sp = sin(pitch), cr = cos(roll), sr = sin(roll);
  const m = camera.metres_per_texel;
  const yMid = (camera.ground_y_px + 1 - camera.cell_h / 2) * m;
  const kScale = scale * m;

  const rotVec = (x: number, y: number, z: number): [number, number, number] => {
    const xr = x * cr - y * sr, yr = x * sr + y * cr;
    const xy = xr * cyw + z * syw, zy = -xr * syw + z * cyw;
    return [xy, yr * cp + zy * sp, -yr * sp + zy * cp];
  };
  const rotPos = (x: number, y: number, z: number): [number, number, number] => {
    const r = rotVec(x - cx, y - cy, z - pivotZ);
    return [r[0] * kScale, r[1] * kScale + yMid, r[2] * kScale];
  };
  const rotNrm = (nx: number, ny: number, nz: number): [number, number, number] => rotVec(nx, ny, nz);

  const b = new FrameSceneBuilder(0, 0);
  let outside = 0;
  for (let i = 0; i < n; i++) {
    const wp = rotPos(src[i * 3], src[i * 3 + 1], src[i * 3 + 2]);
    const wn = rotNrm(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2]);
    b.vertex(wp, wn);
    const r = rotVec(src[i * 3] - cx, src[i * 3 + 1] - cy, src[i * 3 + 2] - pivotZ);
    const tx = camera.cell_w / 2 + r[0] * scale, ty = camera.cell_h / 2 - r[1] * scale;
    if (tx < 1 || tx > camera.cell_w - 1 || ty < 1 || ty > camera.cell_h - 1) outside++;
  }
  const faceAttrs = { partId: FACE_PART_ID, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: skinMat, layerPriority: 3, partClass: PART_CLASS.face, flags: 0 };
  for (let t = 0; t < mesh.triangles.length; t += 3) b.triangle(mesh.triangles[t], mesh.triangles[t + 1], mesh.triangles[t + 2], faceAttrs);

  // Manifold aperture caps + 3D eyeball spheres, iris/pupil discs, catchlights, eyelid rims & sculpted eyebrows.
  const blinkAmt = Math.max(0, Math.min(1, opts.blink ?? 0));
  const eyeCapMat = blinkAmt >= 0.8 ? skinMat : darkMat;
  const eyeSocketAttrs = { partId: CAVITY_PART_ID, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: eyeCapMat, layerPriority: 2, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
  // Recess socket backing deeply (-0.22) when open so its ring vertices (-0.055) never occlude medial/lateral white sclera!
  addFanCap(b, FACE_LEFT_EYE_LOOP, src, rotPos, rotNrm, blinkAmt >= 0.8 ? -0.006 : -0.22, [0, -0.15, 0.988], eyeSocketAttrs);
  addFanCap(b, FACE_RIGHT_EYE_LOOP, src, rotPos, rotNrm, blinkAmt >= 0.8 ? -0.006 : -0.22, [0, -0.15, 0.988], eyeSocketAttrs);

  if (withCranium && blinkAmt < 0.8) {
    // CRITICAL: `addLatLonPatch` winds `(u=+X, v=+Y)` clockwise in camera space, so `TRI_FLAG.double_sided`
    // is required on eyeball/iris/pupil patches to prevent backface culling from turning eyes into black socket holes!
    const scleraAttrs = { partId: CAVITY_PART_ID + 20, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: scleraMat, layerPriority: 3, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
    const irisAttrs = { partId: CAVITY_PART_ID + 21, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: irisMat, layerPriority: 4, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
    const pupilAttrs = { partId: CAVITY_PART_ID + 22, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: darkMat, layerPriority: 5, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
    const lashAttrs = { partId: CAVITY_PART_ID + 23, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: darkMat, layerPriority: 5, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
    const browAttrs = { partId: HAIR_PART_ID + 10, occlusionGroup: OCCLUSION_GROUP.hair, materialId: hairMat, layerPriority: 5, partClass: PART_CLASS.hair, flags: TRI_FLAG.double_sided };

    for (const eyeLoop of [FACE_LEFT_EYE_LOOP, FACE_RIGHT_EYE_LOOP]) {
      let ex = 0, ey = 0, ez = 0, ezMax = -Infinity;
      for (const idx of eyeLoop) {
        ex += src[idx * 3];
        ey += src[idx * 3 + 1];
        ez += src[idx * 3 + 2];
        ezMax = Math.max(ezMax, src[idx * 3 + 2]);
      }
      ex /= eyeLoop.length;
      ey /= eyeLoop.length;
      ez /= eyeLoop.length;
      const side = ex < 0 ? -1 : 1;

      // Measure actual brow-ridge skin Z directly above this eye so sculpted eyebrows always sit ON top of the forehead skin!
      let browSkinZ = ezMax + 0.08;
      for (const bi of FACE_BROW_RIDGE_INDICES) {
        if (Math.sign(src[bi * 3]) === side) browSkinZ = Math.max(browSkinZ, src[bi * 3 + 2]);
      }

      // 1. Bright 3D sclera cushion wound CCW (`ccwFront = true`) so `rasterCore` treats it as front-facing
      // (preventing `back[t] = 1` normal negation!) and shades white sclera on the top bright ramp step (`> 0.80`).
      const rBallX = 0.165 * preset.width_scale;
      const rBallY = 0.082 * preset.height_scale;
      const rBallZ = 0.064;
      const ballCz = ezMax - 0.044;
      addLatLonPatch(
        b,
        6,
        12,
        (u, v) => {
          const th = (u - 0.5) * 0.90 * Math.PI;
          const ph = (v - 0.5) * 0.76 * Math.PI;
          const cph = cos(ph), sph = sin(ph), sth = sin(th), cth = cos(th);
          return {
            p: [ex + rBallX * cph * sth, ey + rBallY * sph, ballCz + rBallZ * cph * cth],
            n: [-0.72, 0.38, 0.58],
          };
        },
        rotPos,
        rotNrm,
        scleraAttrs,
        true,
      );

      // 2. Grounded, soulful iris disc (`rIris = 0.082` spanning full vertical lid aperture so upper lash overlaps top rim — zero wide-eyed sanpaku stare!)
      const rIris = 0.080 * preset.width_scale;
      addLatLonPatch(
        b,
        4,
        12,
        (u, v) => {
          const ang = u * TAU;
          const rad = v * rIris;
          const dome = Math.sqrt(Math.max(0, 1 - v * v * 0.40));
          // Clip iris slightly inside vertical palpebral height so it never spills below lower lid
          const iy = Math.max(-0.068 * preset.height_scale, Math.min(0.066 * preset.height_scale, 0.008 * preset.height_scale + rad * sin(ang) * 0.92));
          return {
            p: [ex + rad * cos(ang), ey + iy, ballCz + rBallZ * dome + 0.009],
            n: [-0.62 + 0.20 * v * cos(ang), 0.36 + 0.18 * v * sin(ang), 0.68],
          };
        },
        rotPos,
        rotNrm,
        irisAttrs,
        true,
      );

      const rPupil = 0.036 * preset.width_scale;
      addLatLonPatch(
        b,
        2,
        10,
        (u, v) => {
          const ang = u * TAU;
          const rad = v * rPupil;
          return {
            p: [ex + rad * cos(ang), ey + 0.008 * preset.height_scale + rad * sin(ang) * 0.92, ballCz + rBallZ + 0.015],
            n: [0.68, -0.45, -0.58],
          };
        },
        rotPos,
        rotNrm,
        pupilAttrs,
        true,
      );

      // Crisp 2-tri corneal catchlight quad on upper-left iris/pupil border
      const clX = ex - 0.026 * preset.width_scale;
      const clY = ey + 0.024 * preset.height_scale;
      const clZ = ballCz + rBallZ + 0.020;
      const clR = 0.016 * preset.width_scale;
      const c0 = b.vertex(rotPos(clX - clR, clY - clR * 0.85, clZ), rotNrm(-0.74, 0.40, 0.54));
      const c1 = b.vertex(rotPos(clX + clR, clY - clR * 0.85, clZ), rotNrm(-0.74, 0.40, 0.54));
      const c2 = b.vertex(rotPos(clX + clR, clY + clR * 0.95, clZ), rotNrm(-0.74, 0.40, 0.54));
      const c3 = b.vertex(rotPos(clX - clR, clY + clR * 0.95, clZ), rotNrm(-0.74, 0.40, 0.54));
      b.triangle(c0, c1, c2, scleraAttrs);
      b.triangle(c0, c2, c3, scleraAttrs);

      // 3. Relaxed upper eyelid & lash arch gently overlapping the top 15% of the iris for a calm, natural gaze
      addLatLonPatch(
        b,
        2,
        10,
        (u, v) => {
          const s = (u - 0.5) * 2;
          const archY = ey + (0.062 - 0.038 * s * s + (v - 0.5) * 0.022 * (1 - 0.30 * s * s)) * preset.height_scale;
          const archX = ex + s * 0.166 * preset.width_scale;
          const archZ = ballCz + rBallZ + 0.022 - 0.020 * s * s;
          return {
            p: [archX, archY, archZ],
            n: [0.68, -0.45, -0.58],
          };
        },
        rotPos,
        rotNrm,
        lashAttrs,
        true,
      );

      // 4. Sculpted 3D anatomical eyebrow arch seated ON TOP of `browSkinZ` (`medial head -> lateral peak -> fine tail`)
      if (preset.hair_kind !== 'iron_knight_helm') {
        const browThick = (presetId === 'hero_vagabond' ? 0.032 : presetId === 'sage_human' ? 0.026 : 0.023) * preset.height_scale;
        addLatLonPatch(
          b,
          3,
          10,
          (u, v) => {
            const t = u;
            const archLift = 0.044 * Math.sin(Math.min(1, t * 1.15) * Math.PI) - 0.020 * t * t;
            const taper = (0.74 + 0.36 * Math.sin(t * Math.PI)) * (1 - 0.64 * t * t * t);
            const bx = side * (0.150 + t * 0.410) * preset.width_scale;
            const by = ey + (0.155 + archLift) * preset.height_scale + (v - 0.5) * 2 * browThick * taper;
            const bz = browSkinZ + 0.032 - 0.105 * t * t;
            return {
              p: [bx, by, bz],
              n: [-0.35 + side * 0.25 * t, 0.35 + (v - 0.5) * 0.45, 0.78],
            };
          },
          rotPos,
          rotNrm,
          browAttrs,
          side > 0,
        );
      }
    }
  }

  const jawOpenAmt = Math.max(0, Math.min(1, opts.jaw_open ?? 0));
  const isMouthOpen = jawOpenAmt > 0.08;
  if (isMouthOpen) {
    const mouthAttrs = { partId: CAVITY_PART_ID, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: darkMat, layerPriority: 2, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
    addFanCap(b, FACE_INNER_MOUTH_LOOP, src, rotPos, rotNrm, -0.16 - 0.12 * jawOpenAmt, [0, -0.55, 0.835], mouthAttrs);
  } else {
    // Share the face mesh's own vertex indices (0..467) and interpolated vertex normals so the closed mouth interior
    // is C1-continuous with the surrounding lips — zero normal discontinuity, zero Sobel "buck-tooth" ticks!
    let mx = 0, my = 0, mz = 0, mnx = 0, mny = 0, mnz = 0;
    for (const idx of FACE_INNER_MOUTH_LOOP) {
      mx += src[idx * 3];
      my += src[idx * 3 + 1];
      mz += src[idx * 3 + 2];
      mnx += mesh.normals[idx * 3];
      mny += mesh.normals[idx * 3 + 1];
      mnz += mesh.normals[idx * 3 + 2];
    }
    const invL = 1 / FACE_INNER_MOUTH_LOOP.length;
    const nLen = Math.hypot(mnx, mny, mnz) || 1;
    const cIdx = b.vertex(rotPos(mx * invL, my * invL, mz * invL), rotNrm(mnx / nLen, mny / nLen, mnz / nLen));
    for (let i = 0; i < FACE_INNER_MOUTH_LOOP.length; i++) {
      const u = FACE_INNER_MOUTH_LOOP[i];
      const v = FACE_INNER_MOUTH_LOOP[(i + 1) % FACE_INNER_MOUTH_LOOP.length];
      b.triangle(v, u, cIdx, faceAttrs);
    }
  }
  // Wide, calm anatomical mouth parting line (`halfSpan = 0.295`) + subtle upper-lip shadow plane & lower-lip catchlight.
  if (withCranium && !isMouthOpen) {
    let mY = 0, mZ = -Infinity;
    for (const idx of FACE_INNER_MOUTH_LOOP) {
      mY += src[idx * 3 + 1];
      mZ = Math.max(mZ, src[idx * 3 + 2]);
    }
    mY /= FACE_INNER_MOUTH_LOOP.length;
    const halfSpan = 0.295 * preset.width_scale;
    const upperLipAttrs = { partId: CAVITY_PART_ID + 25, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: skinMat, layerPriority: 4, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
    const lipLineAttrs = { partId: CAVITY_PART_ID + 24, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: darkMat, layerPriority: 5, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };

    // Shaded upper-lip M-bow plane (`skinMat` tilted downward away from overhead key light so it shades 1 ramp step darker than philtrum)
    addLatLonPatch(
      b,
      2,
      12,
      (u, v) => {
        const s = (u - 0.5) * 2;
        const taper = Math.max(0.0, 1 - s * s);
        const bow = 1 - 0.24 * exp(-(s * s) / 0.05);
        const cornerLift = 0.014 * s * s;
        const yBot = mY + cornerLift - 0.004 * exp(-(s * s) / 0.08);
        const yTop = yBot + 0.036 * taper * bow * preset.height_scale;
        return {
          p: [s * halfSpan * 0.98, yBot + v * (yTop - yBot), mZ + 0.016 - 0.032 * s * s],
          n: [0.22 * s, -0.58, 0.78],
        };
      },
      rotPos,
      rotNrm,
      upperLipAttrs,
      true,
    );

    // Crisp horizontal commissure parting line tapering delicately to both corners
    addLatLonPatch(
      b,
      2,
      14,
      (u, v) => {
        const s = (u - 0.5) * 2;
        const taper = Math.max(0.14, 1 - 0.84 * s * s);
        const cornerLift = 0.015 * s * s;
        const bowDip = -0.005 * exp(-(s * s) / 0.08);
        const halfThick = 0.0095 * taper;
        const lx = s * halfSpan;
        const ly = mY + cornerLift + bowDip + (v - 0.5) * 2 * halfThick;
        const lz = mZ + 0.022 - 0.034 * s * s;
        return { p: [lx, ly, lz], n: [0.68, -0.45, -0.58] };
      },
      rotPos,
      rotNrm,
      lipLineAttrs,
      true,
    );
  }

  if (withCranium) {
    // 1. Upper cranial dome ONLY above the occipital/ear line (`phi >= -0.06 * PI`). Use hair/headgear material on the scalp crown!
    const coveredCrown = preset.hair_kind === 'jane_hood' || preset.hair_kind === 'iron_knight_helm' || preset.hair_kind === 'husk_shroud';
    const craniumAttrs = { partId: CRANIUM_PART_ID, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: coveredCrown ? headgearMat : hairMat, layerPriority: 1, partClass: PART_CLASS.trunk, flags: 0 };
    addLatLonPatch(
      b,
      9,
      16,
      (u, v) => {
        const theta = (u - 0.5) * TAU;
        const phi = -0.06 * Math.PI + v * 0.56 * Math.PI; // ear/occiput base up to skull crown
        const cp2 = cos(phi), sp2 = sin(phi), st2 = sin(theta), ct2 = cos(theta);
        const basePinch = v < 0.25 ? 0.84 + 0.16 * (v / 0.25) : 1.0;
        const rx = 0.74 * basePinch * preset.width_scale;
        const ry = 1.12 * preset.height_scale;
        const rz = 0.72 * basePinch;
        return {
          p: [rx * cp2 * st2, 0.20 + ry * sp2, -0.18 + rz * cp2 * ct2 * (ct2 > 0 ? 0.52 : 1.0)],
          n: [cp2 * st2, sp2 * 0.85, cp2 * ct2],
        };
      },
      rotPos,
      rotNrm,
      craniumAttrs,
    );

    // 1b. Sculpted 3D anatomical ears aligned to the eye-to-nose vertical third (`y = -0.12 .. +0.26`)
    if (!coveredCrown) {
      const earAttrs = { partId: CRANIUM_PART_ID + 1, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: skinMat, layerPriority: 2, partClass: PART_CLASS.face, flags: TRI_FLAG.double_sided };
      for (const side of [-1, 1] as const) {
        addLatLonPatch(
          b,
          6,
          6,
          (u, v) => {
            const ang = (u - 0.5) * Math.PI;
            const t = (v - 0.5) * 2;
            const earW = (0.095 - 0.025 * t * t + 0.018 * t) * preset.width_scale;
            const earH = 0.185 * preset.height_scale;
            const cup = Math.cos(ang);
            const px = side * (0.665 * preset.width_scale + earW * cup);
            const py = (0.06 + t * earH) * preset.height_scale;
            const pz = -0.10 - 0.04 * cup + 0.03 * Math.sin(ang);
            return {
              p: [px, py, pz],
              n: [side * (0.58 + 0.32 * Math.sin(ang)), 0.22 * t, 0.50 * cup + 0.25],
            };
          },
          rotPos,
          rotNrm,
          earAttrs,
        );
      }
    }

    // 2. Neck column + anatomical sternocleidomastoid / trapezius slope.
    const neckAttrs = { partId: NECK_PART_ID, occlusionGroup: OCCLUSION_GROUP.trunk, materialId: skinMat, layerPriority: 1, partClass: PART_CLASS.trunk, flags: 0 };
    const neckBottom = withBust ? -2.32 : -1.44;
    addLatLonPatch(
      b,
      withBust ? 8 : 4,
      16,
      (u, v) => {
        const theta = (u - 0.5) * TAU;
        const y = -0.82 + v * (neckBottom - -0.82);
        const trap = withBust && v > 0.32 ? Math.sin(((v - 0.32) / 0.68) * Math.PI * 0.5) : 0;
        const rx = (0.46 + 0.92 * trap) * preset.width_scale;
        const rz = 0.42 + 0.28 * trap;
        return {
          p: [rx * sin(theta), y, -0.22 + rz * cos(theta)],
          n: [sin(theta) * (1 - 0.25 * trap), 0.36 * trap, cos(theta)],
        };
      },
      rotPos,
      rotNrm,
      neckAttrs,
    );

    if (withBust) {
      // Anatomical clavicle + rounded deltoid shoulders + V-neck draped tunic/mantle + collar/scarf wrap.
      const tunicAttrs = { partId: COLLAR_PART_ID, occlusionGroup: OCCLUSION_GROUP.cloth, materialId: tunicMat, layerPriority: 2, partClass: PART_CLASS.attire, flags: TRI_FLAG.double_sided };
      addLatLonPatch(
        b,
        8,
        20,
        (u, v) => {
          const theta = (u - 0.5) * TAU;
          const st = sin(theta), ct = cos(theta);
          // Broaden quickly across the clavicles into rounded deltoid caps, then hang vertically along upper arms!
          const shoulderCurve = Math.sin(Math.min(1, v * 1.45) * Math.PI * 0.5);
          const rx = (0.54 + 0.94 * shoulderCurve) * preset.width_scale;
          const rz = 0.46 + 0.28 * shoulderCurve;
          const deltoidDrop = 0.16 * st * st * (1 - v);
          const vNeckDip = ct > 0 ? 0.12 * ct * (1 - v) : 0;
          const y = -1.16 - deltoidDrop - vNeckDip + v * (neckBottom - -1.16);
          const fold = 0.025 * sin(theta * 5) * v;
          return {
            p: [(rx + fold) * st, y, -0.20 + (rz + fold) * ct],
            n: [st * 0.82, 0.48 * (1 - v * 0.65), ct * 0.85],
          };
        },
        rotPos,
        rotNrm,
        tunicAttrs,
      );

      const scarfAttrs = { partId: COLLAR_PART_ID + 10, occlusionGroup: OCCLUSION_GROUP.cloth_b, materialId: collarMat, layerPriority: 4, partClass: PART_CLASS.scarf, flags: TRI_FLAG.double_sided };
      addLatLonPatch(
        b,
        6,
        18,
        (u, v) => {
          const theta = (u - 0.5) * TAU;
          const st = sin(theta), ct = cos(theta);
          // Asymmetric layered cowl/scarf drape dipping diagonally across the sternum
          const frontDrape = ct > 0 ? (0.24 + 0.08 * st) * ct * v : 0.06 * v;
          const y = -1.14 - v * 0.42 - frontDrape;
          const puff = sin(v * Math.PI);
          const rx = (0.56 + 0.24 * v + 0.11 * puff) * preset.width_scale;
          const rz = 0.50 + 0.14 * v + 0.09 * puff;
          return {
            p: [rx * st, y, -0.18 + rz * ct],
            n: [st * 0.85, 0.35 - 0.55 * v, ct * 0.88],
          };
        },
        rotPos,
        rotNrm,
        scarfAttrs,
      );
    }

    // Helper for sculpted 3D tapered hair locks along a cubic Bezier spine (eliminates boxy forehead slots & flat bob cuts).
    const addHairLock = (
      p0: [number, number, number],
      p1: [number, number, number],
      p2: [number, number, number],
      p3: [number, number, number],
      widthHalf: number,
      thickHalf: number,
      attrs = hairAttrsForKind(),
    ): void => {
      addLatLonPatch(
        b,
        7,
        8,
        (u, v) => {
          const om = 1 - v;
          const bx = om * om * om * p0[0] + 3 * om * om * v * p1[0] + 3 * om * v * v * p2[0] + v * v * v * p3[0];
          const by = om * om * om * p0[1] + 3 * om * om * v * p1[1] + 3 * om * v * v * p2[1] + v * v * v * p3[1];
          const bz = om * om * om * p0[2] + 3 * om * om * v * p1[2] + 3 * om * v * v * p2[2] + v * v * v * p3[2];
          // Taper smoothly from root swell to a pointed lock tip at v = 1!
          const taper = Math.sin(Math.min(1, v * 0.82 + 0.18) * Math.PI) * (1 - 0.86 * v * v * v);
          const ang = u * TAU;
          const ca = cos(ang), sa = sin(ang);
          const outLen = Math.hypot(bx, bz) || 1;
          const radX = bx / outLen, radZ = bz / outLen;
          const tanX = -radZ, tanZ = radX;
          const w = widthHalf * taper * preset.width_scale;
          const th = thickHalf * taper;
          return {
            p: [
              bx * preset.width_scale + tanX * w * ca + radX * th * sa,
              by * preset.height_scale + 0.04 * th * sa,
              bz + tanZ * w * ca + radZ * th * sa,
            ],
            n: [tanX * ca * 0.55 + radX * (sa * 0.7 + 0.35), 0.25 * (1 - v), tanZ * ca * 0.55 + radZ * (sa * 0.7 + 0.35)],
          };
        },
        rotPos,
        rotNrm,
        attrs,
      );
    };

    function hairAttrsForKind(matOverride = headgearMat, partOffset = 0) {
      return {
        partId: HAIR_PART_ID + partOffset,
        occlusionGroup: OCCLUSION_GROUP.hair,
        materialId: matOverride,
        layerPriority: 4,
        partClass: PART_CLASS.hair,
        flags: TRI_FLAG.double_sided,
      };
    }

    // 3. Character-specific Hair B / Draped Ranger Cowl / Iron Helm volume.
    const hairAttrs = hairAttrsForKind();
    if (preset.hair_kind === 'iron_knight_helm') {
      // Wide-brimmed iron iron_knight helm sitting low above the brow with dome ridge.
      addLatLonPatch(
        b,
        8,
        20,
        (u, v) => {
          const theta = (u - 0.5) * TAU;
          const brim = v < 0.30 ? (0.30 - v) / 0.30 : 0;
          const dome = sin(v * 0.5 * Math.PI);
          const rx = (1.04 * (1 - 0.55 * v * v) + 0.30 * brim) * preset.width_scale;
          const rz = 0.92 * (1 - 0.52 * v * v) + 0.25 * brim;
          const y = 0.44 + 0.98 * dome - 0.10 * brim;
          return {
            p: [rx * sin(theta), y, -0.14 + rz * cos(theta)],
            n: [sin(theta) * (1 - 0.4 * v), 0.35 + 0.65 * v - 0.5 * brim, cos(theta) * (1 - 0.4 * v)],
          };
        },
        rotPos,
        rotNrm,
        hairAttrs,
      );
    } else if (preset.hair_kind === 'jane_hood') {
      // Peaked medieval ranger cowl: natural hooded brow line framing upper forehead & cheeks (v = 0),
      // sweeping backward over the skull crown into a draped rear hood tail & shoulder mantle (v = 1).
      addLatLonPatch(
        b,
        12,
        22,
        (u, v) => {
          const phi = (u - 0.5) * 1.72 * Math.PI;
          const sPhi = sin(phi), cPhi = cos(phi);
          const browPeak = 0.10 * exp(-(phi * phi) / 0.12);
          const rimX = 1.06 * sPhi * (1 - 0.05 * cPhi);
          const rimY = -0.08 + 0.96 * cPhi + browPeak;
          const rimZ = 0.68 * cPhi + 0.20;
          const crownLift = sin(v * Math.PI) * (0.48 * Math.max(0, cPhi) + 0.16);
          const rearTaper = 1 - 0.50 * v * v;
          const shoulderSpread = cPhi < -0.10 ? (-cPhi - 0.10) * 0.68 * v : 0;
          const px = (rimX * rearTaper + Math.sign(sPhi) * shoulderSpread) * preset.width_scale;
          const py = (rimY * (1 - 0.48 * v) + (-0.96) * (0.48 * v) + crownLift) * preset.height_scale;
          const pz = rimZ * (1 - v) + (-0.98 + 0.18 * Math.abs(sPhi)) * v;
          return {
            p: [px, py, pz],
            n: [-sPhi * (0.85 - 0.30 * v), -(cPhi * 0.58 + 0.30 * (1 - v)), -(0.42 - 0.82 * v)],
          };
        },
        rotPos,
        rotNrm,
        hairAttrs,
      );
      // Warm auburn side-swept bangs & temple locks framing Jane's face inside her green ranger cowl
      const auburnMat = findMaterial(ramps, ['hair_auburn', 'leather', 'hair'], hairMat);
      const auburnAttrs = hairAttrsForKind(auburnMat, 2);
      addHairLock([-0.14, 0.82, 0.62], [-0.56, 0.72, 0.58], [-0.82, 0.10, 0.44], [-0.70, -0.64, 0.30], 0.24, 0.13, auburnAttrs);
      addHairLock([0.14, 0.82, 0.62], [0.56, 0.72, 0.58], [0.82, 0.10, 0.44], [0.70, -0.64, 0.30], 0.24, 0.13, auburnAttrs);
    } else if (preset.hair_kind === 'husk_shroud') {
      // Wet tattered shroud sitting naturally over the upper skull & forehead + faint bioluminescent socket ember.
      addLatLonPatch(
        b,
        10,
        18,
        (u, v) => {
          const phi = (u - 0.5) * 1.68 * Math.PI;
          const sPhi = sin(phi), cPhi = cos(phi);
          const tatter = 0.05 * sin(u * 7 * Math.PI);
          const crownLift = sin(v * Math.PI) * (0.44 * Math.max(0, cPhi) + 0.18);
          const px = (0.98 * sPhi * (1 - 0.50 * v * v) + tatter) * preset.width_scale;
          const py = ((0.06 + 1.02 * cPhi) * (1 - 0.48 * v) - 0.52 * v + crownLift) * preset.height_scale;
          const pz = (0.66 * cPhi + 0.18) * (1 - v) - 0.90 * v;
          return {
            p: [px, py, pz],
            n: [-sPhi * 0.8, -(cPhi * 0.55 + 0.2), -(0.3 - 0.8 * v)],
          };
        },
        rotPos,
        rotNrm,
        hairAttrs,
      );
      const glowIdx = ramps.ramps.findIndex((r) => r.emissive);
      if (glowIdx >= 0) {
        b.emission(EMISSION_KIND.point_glow, rotPos(-0.35, 0.20, 0.58), rotPos(-0.35, 0.20, 0.58), 1.5, 5, 0.78, glowIdx);
        b.emission(EMISSION_KIND.point_glow, rotPos(0.35, 0.20, 0.58), rotPos(0.35, 0.20, 0.58), 1.5, 5, 0.78, glowIdx);
      }
    } else {
      // Full seamless 3D cranial hair dome projecting cleanly over the upper skull crown (zero bald skin strip above bangs!)
      addLatLonPatch(
        b,
        10,
        18,
        (u, v) => {
          const theta = (u - 0.5) * TAU;
          const phi = (-0.18 + v * 0.70) * Math.PI;
          const cp2 = cos(phi), sp2 = sin(phi), st2 = sin(theta), ct2 = cos(theta);
          const frontLift = ct2 > 0 ? (0.36 + 0.08 * ct2 * ct2) * Math.pow(ct2, 0.45) * (1 - v) : 0;
          const rx = (0.91 + 0.03 * sin(u * 5 * TAU)) * preset.width_scale;
          const ry = 1.18 * preset.height_scale;
          const rz = 0.92;
          return {
            p: [rx * cp2 * st2, 0.24 + ry * sp2 + frontLift, -0.16 + rz * cp2 * ct2 * (ct2 > 0 ? 0.76 : 1.02)],
            n: [cp2 * st2, sp2 * 0.88 + 0.18, cp2 * ct2],
          };
        },
        rotPos,
        rotNrm,
        hairAttrs,
      );

      // Sculpted character-specific swept front bangs, temple curtains & tapered side locks!
      if (preset.hair_kind === 'sage_long') {
        // Regal parted silver locks framing upper forehead, sweeping past cheekbones & cascading smoothly onto the shoulders
        addHairLock([-0.04, 1.04, 0.58], [-0.58, 0.86, 0.56], [-0.92, 0.08, 0.24], [-0.78, -1.14, 0.08], 0.34, 0.18);
        addHairLock([0.04, 1.04, 0.58], [0.58, 0.86, 0.56], [0.92, 0.08, 0.24], [0.78, -1.14, 0.08], 0.34, 0.18);
        addHairLock([-0.38, 1.06, 0.28], [-0.92, 0.50, 0.08], [-0.98, -0.36, -0.10], [-0.84, -1.24, -0.18], 0.30, 0.16);
        addHairLock([0.38, 1.06, 0.28], [0.92, 0.50, 0.08], [0.98, -0.36, -0.10], [0.84, -1.24, -0.18], 0.30, 0.16);
        addHairLock([-0.10, 0.98, 0.62], [-0.46, 0.76, 0.60], [-0.70, 0.28, 0.44], [-0.72, -0.34, 0.26], 0.22, 0.12);
        addHairLock([0.10, 0.98, 0.62], [0.46, 0.76, 0.60], [0.70, 0.28, 0.44], [0.72, -0.34, 0.26], 0.22, 0.12);
      } else if (preset.hair_kind === 'smith_tied') {
        // Soft parted waves framing forehead & swept neatly back behind the ears into a fuller crown/nape bun
        addHairLock([-0.04, 0.98, 0.58], [-0.52, 0.82, 0.54], [-0.92, 0.34, 0.18], [-0.78, -0.28, -0.32], 0.29, 0.15);
        addHairLock([0.04, 0.98, 0.58], [0.52, 0.82, 0.54], [0.92, 0.34, 0.18], [0.78, -0.28, -0.32], 0.29, 0.15);
        addHairLock([-0.46, 0.78, 0.40], [-0.84, 0.36, 0.28], [-0.88, -0.12, 0.18], [-0.78, -0.50, 0.12], 0.14, 0.08);
        addHairLock([0.46, 0.78, 0.40], [0.84, 0.36, 0.28], [0.88, -0.12, 0.18], [0.78, -0.50, 0.12], 0.14, 0.08);
        // Sculpted 3D crown/nape bun visible in 3/4 turns
        addLatLonPatch(
          b,
          6,
          10,
          (u, v) => {
            const th = u * TAU, ph = (v - 0.5) * Math.PI;
            return {
              p: [0.34 * cos(ph) * sin(th) * preset.width_scale, (0.48 + 0.34 * sin(ph)) * preset.height_scale, -0.88 + 0.28 * cos(ph) * cos(th)],
              n: [cos(ph) * sin(th), sin(ph), cos(ph) * cos(th)],
            };
          },
          rotPos,
          rotNrm,
          hairAttrs,
        );
      } else if (preset.hair_kind === 'child_tousle') {
        // Tousled youthful bangs across the forehead and feathered ear tufts
        addHairLock([-0.08, 1.00, 0.58], [-0.46, 0.84, 0.60], [-0.78, 0.48, 0.44], [-0.88, 0.04, 0.18], 0.28, 0.15);
        addHairLock([0.04, 1.02, 0.58], [0.42, 0.86, 0.60], [0.74, 0.50, 0.44], [0.88, 0.06, 0.18], 0.29, 0.15);
        addHairLock([-0.04, 1.00, 0.60], [0.14, 0.84, 0.66], [0.24, 0.60, 0.62], [0.30, 0.42, 0.54], 0.20, 0.10);
        addHairLock([-0.55, 0.88, 0.22], [-0.94, 0.46, 0.08], [-0.98, -0.02, -0.04], [-0.88, -0.34, -0.10], 0.19, 0.10);
        addHairLock([0.55, 0.88, 0.22], [0.94, 0.46, 0.08], [0.98, -0.02, -0.04], [0.88, -0.34, -0.10], 0.19, 0.10);
      } else {
        // Capsule Man Hair B: rugged off-center windswept curtains & layered brow-framing locks with tapered tips
        addHairLock([-0.12, 1.02, 0.58], [0.28, 0.88, 0.64], [0.74, 0.46, 0.46], [0.88, -0.22, 0.18], 0.30, 0.16);
        addHairLock([-0.16, 1.00, 0.58], [-0.56, 0.80, 0.58], [-0.86, 0.38, 0.38], [-0.90, -0.28, 0.14], 0.28, 0.15);
        addHairLock([-0.10, 1.00, 0.60], [0.08, 0.82, 0.66], [0.28, 0.58, 0.60], [0.42, 0.38, 0.52], 0.20, 0.10);
        addHairLock([0.48, 0.94, 0.24], [0.94, 0.46, 0.12], [1.02, -0.14, -0.04], [0.90, -0.66, -0.14], 0.22, 0.11);
        addHairLock([-0.48, 0.94, 0.24], [-0.94, 0.46, 0.12], [-1.02, -0.14, -0.04], [-0.90, -0.66, -0.14], 0.22, 0.11);
      }
    }
  }

  const scene = b.finish();
  const face_px = (y1 - y0) * scale;

  // Build deterministic per-texel tone multipliers (brow_veil + jaw_stubble) and optional photo luminance map.
  const W = camera.cell_w, H = camera.cell_h;
  const browVeil = opts.brow_veil ?? preset.brow_veil;
  const jawStubble = opts.jaw_stubble ?? preset.jaw_stubble;
  const seed = opts.seed ?? 1;
  let toneMulQ8: Uint16Array | undefined;
  if (browVeil > 0 || jawStubble > 0) {
    toneMulQ8 = new Uint16Array(W * H).fill(256);
    for (let y = 0; y < H; y++) {
      // Normalized face-space height at texel row y
      const fy = cy + (H / 2 - (y + 0.5)) / scale;
      const rowBand = browVeil > 0 && fy > 0.18 && fy < 0.52 ? exp(-((fy - 0.34) * (fy - 0.34)) / 0.016) : 0;
      for (let x = 0; x < W; x++) {
        const fxRaw = cx + (x + 0.5 - W / 2) / scale;
        const fx = Math.abs(fxRaw);
        // Confine subtle orbital brow shadow strictly to the inner glabella/brow pocket (zero horizontal temple stripe, zero sclera darkening!)
        const inEyeAperture = fy > 0.10 && fy < 0.33 && fx > 0.17 * preset.width_scale && fx < 0.55 * preset.width_scale;
        const horizFalloff = exp(-(fx * fx) / (0.22 * preset.width_scale * preset.width_scale));
        let mul = inEyeAperture || rowBand <= 0 ? 256 : Math.max(128, Math.floor(256 * (1 - browVeil * 0.38 * rowBand * horizFalloff) + 0.5));
        // Keep beard/jaw stubble strictly along the jawline, chin & outer jowl—never cluttering the lips or philtrum!
        if (jawStubble > 0 && fy < -0.56 && fy > -1.36) {
          const onLipsOrPhiltrum = fx < 0.44 && fy > -0.80;
          if (!onLipsOrPhiltrum && fx < 0.72) {
            const h32 = (((x * 73856093) ^ (y * 19349663) ^ (seed * 83492791)) >>> 0) & 255;
            if (h32 < 88) {
              const grain = Math.floor(jawStubble * 70 * (1 - h32 / 88));
              mul = Math.max(72, (mul * (256 - grain)) >> 8);
            }
          }
        }
        toneMulQ8[y * W + x] = mul;
      }
    }
  }

  let photoLuma: Uint8Array | undefined;
  let mocapBlendQ8: number | undefined;
  if (opts.photo && opts.mocap_blend !== undefined && opts.mocap_blend < 1) {
    mocapBlendQ8 = Math.max(0, Math.min(256, Math.floor(opts.mocap_blend * 256 + 0.5)));
    photoLuma = new Uint8Array(W * H);
    const pw = opts.photo.width, ph = opts.photo.height, srcLuma = opts.photo.luma;
    for (let y = 0; y < H; y++) {
      const v = Math.max(0, Math.min(ph - 1, Math.floor(((y + 0.5) / H) * ph)));
      for (let x = 0; x < W; x++) {
        const u = Math.max(0, Math.min(pw - 1, Math.floor(((x + 0.5) / W) * pw)));
        photoLuma[y * W + x] = srcLuma[v * pw + u];
      }
    }
  }

  let render: RenderOptions = {
    ...(opts.render ?? DEFAULT_OPTIONS),
    ...(toneMulQ8 ? { toneMulQ8 } : {}),
    ...(photoLuma ? { photoLuma, mocapBlendQ8 } : {}),
  };
  let sobel = styleParams(look, render).sobel_ink;
  if (sobel > 0 && opts.render?.style?.sobel_ink === undefined) {
    const scaled = face_px > SOBEL_REFERENCE_FACE_PX ? Math.max(1, Math.floor(sobel * Math.sqrt(SOBEL_REFERENCE_FACE_PX / face_px) + 0.5)) : sobel;
    if (scaled !== sobel) {
      sobel = scaled;
      render = { ...render, style: { ...render.style, sobel_ink: scaled } };
    }
  }

  const cell = renderCellWith(scene, camera, 0, look, ramps, new Map(), render);
  if (opts.bayer_neck_fade) {
    applyBayerNeckFade(cell, ramps.outline);
  }

  let opaque = 0, border = 0;
  for (let y = 0; y < cell.h; y++) {
    for (let x = 0; x < cell.w; x++) {
      if (cell.index[y * cell.w + x] === TRANSPARENT) continue;
      opaque++;
      if (x === 0 || y === 0 || x === cell.w - 1 || y === cell.h - 1) border++;
    }
  }

  return {
    cell,
    scene,
    camera,
    look,
    material: skinMat,
    mesh,
    report: {
      landmarks: FACE_LANDMARK_COUNT,
      triangles: scene.indices.length / 3,
      skipped: mesh.skipped,
      outside,
      border,
      opaque,
      geometry_hash: hashFrameScene(scene),
      scale,
      face_px,
      sobel_ink: sobel,
    },
  };
}

const BAYER4_NECK = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

/**
 * Apply deterministic 4x4 Bayer binary-alpha (`0/255` via TRANSPARENT) stipple fade along the
 * bottom edge of a frameless dialogue bust, then absorb any 1-texel orphan island so Gate 3
 * and `stripcheck` pass cleanly.
 */
export function applyBayerNeckFade(cell: CellResult, outlineIndex: number): void {
  const W = cell.w, H = cell.h;
  const fadeRows = Math.min(28, Math.max(8, Math.floor(H * 0.14)));
  const yStart = H - 1 - fadeRows;
  for (let y = yStart; y < H; y++) {
    // Row H - 1 must always stay 100% transparent border.
    const keep16 = y >= H - 1 ? 0 : Math.floor(((H - 1 - y) * 16) / fadeRows);
    for (let x = 0; x < W; x++) {
      const k = y * W + x;
      if (cell.index[k] === TRANSPARENT) continue;
      const b = BAYER4_NECK[(y & 3) * 4 + (x & 3)];
      if (b >= keep16) {
        cell.index[k] = TRANSPARENT;
        cell.kind[k] = KIND.none;
        cell.part[k] = -1;
        cell.emission[k] = TRANSPARENT;
      }
    }
  }
  // Clean up any isolated 1-texel islands created by the stipple cutoff in the fade zone.
  for (let pass = 0; pass < 2; pass++) {
    for (let y = Math.max(1, yStart - 1); y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const k = y * W + x;
        const ik = cell.index[k];
        if (ik === TRANSPARENT) continue;
        let same = false;
        let anyOpaque = -1;
        for (let dy = -1; dy <= 1 && !same; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const q = (y + dy) * W + (x + dx);
            if (cell.index[q] === TRANSPARENT) continue;
            anyOpaque = q;
            if (cell.index[q] === ik) {
              same = true;
              break;
            }
          }
        }
        if (same) continue;
        if (anyOpaque < 0) {
          cell.index[k] = TRANSPARENT;
          cell.kind[k] = KIND.none;
          cell.part[k] = -1;
          cell.emission[k] = TRANSPARENT;
        } else {
          cell.index[k] = cell.index[anyOpaque] === TRANSPARENT ? outlineIndex : cell.index[anyOpaque];
          cell.kind[k] = cell.kind[anyOpaque];
          if (cell.rule) cell.rule[k] |= RULE.orphan_absorbed;
        }
      }
    }
  }
}

/** Render a frameless `180x216` dialogue bust with cranium, hair/collar, and 4x4 Bayer neck stippling. */
export function renderPortraitBust(ramps: RampSpec, opts: SculptedPortraitOptions = {}): Portrait {
  return renderSculptedPortrait(ramps, {
    ...opts,
    cell: opts.cell ?? [180, 216],
    margin: opts.margin ?? 8,
    cranium_hair: opts.cranium_hair ?? true,
    bust: true,
    bayer_neck_fade: opts.bayer_neck_fade ?? true,
  });
}

export interface PortraitTalkStrip {
  width: number;
  height: number;
  cell_w: number;
  cell_h: number;
  cols: number;
  rows: number;
  cells: Portrait[];
  rgba: Uint8Array;
}

const VISEME_FRAMES: readonly { jaw_open: number; mouth_funnel: number; blink: number; pitch_delta: number; yaw_delta: number }[] = [
  // Row 0: Idle subtle life (rest, inhale lift, blink, settle)
  { jaw_open: 0.0, mouth_funnel: 0.0, blink: 0.0, pitch_delta: 0.0, yaw_delta: 0.0 },
  { jaw_open: 0.02, mouth_funnel: 0.0, blink: 0.0, pitch_delta: 2.2, yaw_delta: 1.4 },
  { jaw_open: 0.0, mouth_funnel: 0.0, blink: 0.95, pitch_delta: 0.8, yaw_delta: 0.6 },
  { jaw_open: 0.0, mouth_funnel: 0.0, blink: 0.15, pitch_delta: -1.6, yaw_delta: -1.0 },
  // Row 1: Speech viseme cycle ('eh', 'ah', 'mm', 'oh')
  { jaw_open: 0.34, mouth_funnel: 0.10, blink: 0.0, pitch_delta: 0.8, yaw_delta: 0.5 },
  { jaw_open: 0.78, mouth_funnel: 0.05, blink: 0.0, pitch_delta: 2.6, yaw_delta: 1.2 },
  { jaw_open: 0.05, mouth_funnel: 0.42, blink: 0.1, pitch_delta: -1.2, yaw_delta: -0.8 },
  { jaw_open: 0.54, mouth_funnel: 0.82, blink: 0.0, pitch_delta: 1.4, yaw_delta: 0.0 },
];

/**
 * Render a `224x112` (`4x2` of `56x56`) 8-frame idle + talk viseme strip compatible with
 * Sakugra v2's `C8DialogueBox.gd` and `stripcheck --rows 2 --cols 4 --require-motion`.
 */
export function renderPortraitTalkStrip(ramps: RampSpec, palette: PaletteSpec, opts: SculptedPortraitOptions = {}): PortraitTalkStrip {
  const cols = 4, rows = 2;
  const cell_w = 56, cell_h = 56;
  const width = cols * cell_w, height = rows * cell_h;
  const rgb = paletteRgb(palette);
  const rgba = new Uint8Array(width * height * 4);
  const cells: Portrait[] = [];
  const baseYaw = opts.yaw_deg ?? 0;
  const basePitch = opts.pitch_deg ?? 0;

  for (let i = 0; i < 8; i++) {
    const vf = VISEME_FRAMES[i];
    const p = renderSculptedPortrait(ramps, {
      ...opts,
      landmarks: undefined, // animate canonical rig with visemes unless caller overrides per-frame
      cell: [cell_w, cell_h],
      margin: 4,
      cranium_hair: opts.cranium_hair ?? true,
      bust: false,
      bayer_neck_fade: false,
      jaw_open: vf.jaw_open,
      mouth_funnel: vf.mouth_funnel,
      blink: vf.blink,
      yaw_deg: Math.max(-58, Math.min(58, baseYaw + vf.yaw_delta)),
      pitch_deg: Math.max(-58, Math.min(58, basePitch + vf.pitch_delta)),
    });
    cells.push(p);
    const cellBytes = cellRgba(p.cell, rgb);
    const col = i % cols, row = Math.floor(i / cols);
    for (let y = 0; y < cell_h; y++) {
      const dstOff = ((row * cell_h + y) * width + col * cell_w) * 4;
      rgba.set(cellBytes.subarray(y * cell_w * 4, (y + 1) * cell_w * 4), dstOff);
    }
  }
  return { width, height, cell_w, cell_h, cols, rows, cells, rgba };
}

/**
 * Quantitative `[0..1]` chiaroscuro readability score: measures tonal balance (shadow vs lit mass),
 * active ramp step richness, and feature ink presence without washing out or crushing to solid black.
 */
export function portraitChiaroscuroScore(cell: CellResult): number {
  let meshCount = 0;
  let shadowCount = 0;
  let inkCount = 0;
  const steps = new Set<number>();
  for (let k = 0; k < cell.index.length; k++) {
    if (cell.index[k] === TRANSPARENT) continue;
    const kd = cell.kind[k];
    if (kd === KIND.ink) inkCount++;
    else if (kd === KIND.mesh) {
      meshCount++;
      steps.add(cell.shade[k]);
      if (cell.shade[k] <= 1) shadowCount++;
    }
  }
  if (meshCount === 0) return 0;
  const shadowRatio = shadowCount / meshCount;
  // Ideal chiaroscuro shadow mass sits around 0.45 (penalize < 0.15 flat lit or > 0.85 crushed dark)
  const balance = Math.max(0, 1 - Math.abs(shadowRatio - 0.46) / 0.46);
  const richness = Math.min(1, steps.size / 3);
  const inkFrac = inkCount / Math.max(1, meshCount + inkCount);
  const inkScore = inkFrac > 0.35 ? Math.max(0, 1 - (inkFrac - 0.35) / 0.35) : Math.min(1, inkFrac / 0.025);
  return Math.round((0.45 * balance + 0.35 * richness + 0.20 * inkScore) * 1000) / 1000;
}

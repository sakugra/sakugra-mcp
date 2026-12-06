/**
 * Slice H4: an 8-direction sprite sheet from a foot-locked mocap clip.
 *
 * One retargeted clip drives the rig-core humanoid proportions as one unified capsule body
 * (overlapping pelvis / abdomen / chest capsules: no torso seam), one true 3D right-hand
 * weapon socket and a cloth-sim Verlet throat scarf (`throatScarf` on `buildWorld`) driven by
 * a PosedRigTrack of the clip and pre-warmed by a held settle (no frame-0 pop). Each heading
 * (0..315 degrees; 90 = subject faces image right) turns the posed scene rigidly about the
 * vertical, so body, weapon and cloth agree across the 8 rows; cells centre on their own
 * pelvis unless `rootMotion: world`. An orthographic z-buffer rasterizer (exact capsule hits,
 * double-sided triangles) fills a G-buffer that any `StyleCartridgeSpec` shades. Sheet: rows =
 * headings, columns = frames, transparent background.
 *
 * Metrics: border pixels (`clippedEdgePx`), background on the pelvis-to-neck line
 * (`torsoCutLines`), extra 8-connected silhouette islands, weapon socket length per heading,
 * scarf motion in the chest frame (`clothFollowMm`) and the settle residual. detMath only.
 */
import { DEG2RAD, atan2, evalStyleCartridgePixel, resolveStyleCartridge, STYLE_CARTRIDGES, cos, hexToRgbTuple, qConj, qRotate, sin, vAdd, vDot, vNormalize, vScale, vSub, type PosedRigTrack, type Quat, type StyleCartridgeSpec, type Vec3 } from '@sakugra/contracts';
import { buildWorld, throatScarf } from '@sakugra/cloth-sim';
import { PART } from '@sakugra/rig-core';
import { hyp, quatFromBasis } from './math3.ts';
import { retargetPoseSequenceToHumanoid, synthPoseLandmarkClip, type HumanoidJoint, type HumanoidRetargetOptions, type HumanoidRetargetResult, type PoseLandmarkFrame, type RetargetedHumanoidFrame } from './humanoidRetarget.ts';

// ------------------------------------------------------------------ orthographic z-buffer

export interface OrthoCapsule {
  a: Vec3;
  b: Vec3;
  r: number;
  part: number;
}

export interface OrthoMesh {
  positions: ArrayLike<number>;
  indices: ArrayLike<number>;
  /** Vertex normals for smooth shading; flat face normals when absent. */
  normals?: ArrayLike<number>;
  /** One part id for the mesh, or one per vertex. */
  part: number | ArrayLike<number>;
}

export interface OrthoScene {
  capsules: OrthoCapsule[];
  meshes: OrthoMesh[];
}

/** World (x right, y up, z toward the camera) to pixels: px = cx + x * scale, py = cy - y * scale. */
export interface OrthoView {
  width: number;
  height: number;
  scale: number;
  cx: number;
  cy: number;
  /** Min capsule radius, px (keeps thin parts connected). Default 0.55. */
  minRadiusPx?: number;
}

export interface GBuffer {
  width: number;
  height: number;
  /** View z of the nearest hit (-Infinity = empty). */
  depth: Float64Array;
  normal: Float32Array;
  part: Uint8Array;
}

const ZFAR = 1e3;

export function newGBuffer(width: number, height: number): GBuffer {
  return { width, height, depth: new Float64Array(width * height).fill(-Infinity), normal: new Float32Array(width * height * 3), part: new Uint8Array(width * height) };
}

function writeHit(g: GBuffer, i: number, z: number, n: Vec3, part: number): void {
  if (z <= g.depth[i]) return;
  g.depth[i] = z;
  const l = Math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) || 1;
  g.normal[i * 3] = n[0] / l;
  g.normal[i * 3 + 1] = n[1] / l;
  g.normal[i * 3 + 2] = n[2] / l;
  g.part[i] = part;
}

/** Nearest z (largest) where the line x = wx, y = wy enters the capsule, or null. */
function capsuleZ(wx: number, wy: number, a: Vec3, b: Vec3, r: number): number | null {
  const bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
  const oax = wx - a[0], oay = wy - a[1], oaz = ZFAR - a[2];
  const baba = bax * bax + bay * bay + baz * baz;
  const sphere = (cx: number, cy: number, cz: number): number | null => {
    const dx = wx - cx, dy = wy - cy;
    const h = r * r - dx * dx - dy * dy;
    return h >= 0 ? cz + Math.sqrt(h) : null;
  };
  // Ray d = (0, 0, -1).
  const bard = -baz;
  const a2 = baba - bard * bard;
  if (baba < 1e-14 || a2 < 1e-12 * baba) {
    const s0 = sphere(a[0], a[1], a[2]);
    const s1 = sphere(b[0], b[1], b[2]);
    return s0 === null ? s1 : s1 === null ? s0 : Math.max(s0, s1);
  }
  const baoa = bax * oax + bay * oay + baz * oaz;
  const rdoa = -oaz;
  const oaoa = oax * oax + oay * oay + oaz * oaz;
  const bq = baba * rdoa - baoa * bard;
  const c = baba * oaoa - baoa * baoa - r * r * baba;
  const h = bq * bq - a2 * c;
  if (h < 0) return null;
  const t = (-bq - Math.sqrt(h)) / a2;
  const y = baoa + t * bard;
  if (y > 0 && y < baba) return ZFAR - t;
  return y <= 0 ? sphere(a[0], a[1], a[2]) : sphere(b[0], b[1], b[2]);
}

/** Rasterize a scene into a G-buffer (nearest hit wins; triangles are double-sided). */
export function rasterizeOrtho(scene: OrthoScene, view: OrthoView, g: GBuffer = newGBuffer(view.width, view.height)): GBuffer {
  const { width: W, height: H, scale: s, cx, cy } = view;
  const minR = (view.minRadiusPx ?? 0.55) / s;
  for (const c of scene.capsules) {
    const r = Math.max(c.r, minR);
    const x0 = Math.max(0, Math.floor(cx + (Math.min(c.a[0], c.b[0]) - r) * s));
    const x1 = Math.min(W - 1, Math.ceil(cx + (Math.max(c.a[0], c.b[0]) + r) * s));
    const y0 = Math.max(0, Math.floor(cy - (Math.max(c.a[1], c.b[1]) + r) * s));
    const y1 = Math.min(H - 1, Math.ceil(cy - (Math.min(c.a[1], c.b[1]) - r) * s));
    for (let py = y0; py <= y1; py++) {
      const wy = (cy - (py + 0.5)) / s;
      for (let px = x0; px <= x1; px++) {
        const wx = (px + 0.5 - cx) / s;
        const z = capsuleZ(wx, wy, c.a, c.b, r);
        if (z === null) continue;
        const i = py * W + px;
        if (z <= g.depth[i]) continue;
        const ba = vSub(c.b, c.a);
        const bb = vDot(ba, ba);
        const p: Vec3 = [wx, wy, z];
        const t = bb > 1e-14 ? Math.max(0, Math.min(1, vDot(vSub(p, c.a), ba) / bb)) : 0;
        writeHit(g, i, z, vSub(p, vAdd(c.a, vScale(ba, t))), c.part);
      }
    }
  }
  for (const m of scene.meshes) {
    const P = m.positions, I = m.indices, N = m.normals;
    for (let t = 0; t < I.length; t += 3) {
      const ia = I[t], ib = I[t + 1], ic = I[t + 2];
      const ax = cx + P[ia * 3] * s, ay = cy - P[ia * 3 + 1] * s, az = P[ia * 3 + 2];
      const bx = cx + P[ib * 3] * s, by = cy - P[ib * 3 + 1] * s, bz = P[ib * 3 + 2];
      const qx = cx + P[ic * 3] * s, qy = cy - P[ic * 3 + 1] * s, qz = P[ic * 3 + 2];
      const area = (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
      if (Math.abs(area) < 1e-12) continue;
      const part = typeof m.part === 'number' ? m.part : m.part[ia];
      let fn: Vec3 | null = null;
      if (!N) {
        const e1 = vSub([P[ib * 3], P[ib * 3 + 1], P[ib * 3 + 2]], [P[ia * 3], P[ia * 3 + 1], P[ia * 3 + 2]]);
        const e2 = vSub([P[ic * 3], P[ic * 3 + 1], P[ic * 3 + 2]], [P[ia * 3], P[ia * 3 + 1], P[ia * 3 + 2]]);
        fn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        if (fn[2] < 0) fn = vScale(fn, -1);
      }
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx, qx))), x1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx, qx)));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by, qy))), y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, qy)));
      for (let py = y0; py <= y1; py++) {
        for (let px = x0; px <= x1; px++) {
          const X = px + 0.5, Y = py + 0.5;
          const w0 = ((bx - X) * (qy - Y) - (by - Y) * (qx - X)) / area;
          const w1 = ((qx - X) * (ay - Y) - (qy - Y) * (ax - X)) / area;
          const w2 = 1 - w0 - w1;
          if (w0 < 0 || w1 < 0 || w2 < 0) continue;
          const z = w0 * az + w1 * bz + w2 * qz;
          const i = py * W + px;
          if (z <= g.depth[i]) continue;
          let n: Vec3;
          if (N) {
            n = [w0 * N[ia * 3] + w1 * N[ib * 3] + w2 * N[ic * 3], w0 * N[ia * 3 + 1] + w1 * N[ib * 3 + 1] + w2 * N[ic * 3 + 1], w0 * N[ia * 3 + 2] + w1 * N[ib * 3 + 2] + w2 * N[ic * 3 + 2]];
            if (n[2] < 0) n = vScale(n, -1);
          } else n = fn!;
          writeHit(g, i, z, n, part);
        }
      }
    }
  }
  return g;
}

export interface ShadeOptions {
  /** View-space light direction (toward the light). */
  lightDir?: Vec3;
  /** Material base colour per part (for `preserve_hue_shaded` cartridges). */
  albedo?: (part: number) => [number, number, number];
  /** Depth step (scene units) read as an inner contour. Default 0.06. */
  edgeDepth?: number;
  /** Buffer offset in the plate (continuous dither across cells). */
  plateX?: number;
  plateY?: number;
  plateW?: number;
  plateH?: number;
}

/** Shade a G-buffer through a style cartridge: RGBA, alpha 0 outside the silhouette. */
export function shadeGBuffer(g: GBuffer, cartridge: StyleCartridgeSpec, o: ShadeOptions = {}): Uint8Array {
  const L = vNormalize(o.lightDir ?? [-0.45, 0.75, 0.5]);
  const ed = o.edgeDepth ?? 0.06;
  const { width: W, height: H } = g;
  const out = new Uint8Array(W * H * 4);
  const filled = (x: number, y: number): boolean => x >= 0 && y >= 0 && x < W && y < H && g.depth[y * W + x] > -Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!filled(x, y)) continue;
      const nx = g.normal[i * 3], ny = g.normal[i * 3 + 1], nz = g.normal[i * 3 + 2];
      const d = g.depth[i];
      let gx = 0, gy = 0, edge = 0;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        if (!filled(x + dx, y + dy)) {
          edge = 1;
          gx += dx;
          gy += dy;
          continue;
        }
        const j = (y + dy) * W + x + dx;
        const dz = d - g.depth[j];
        if (dz > ed || g.part[j] !== g.part[i]) {
          if (dz > ed) edge = Math.max(edge, 0.85);
          else edge = Math.max(edge, 0.35);
          gx += dx * Math.max(0, Math.sign(dz));
          gy += dy * Math.max(0, Math.sign(dz));
        }
      }
      const lam = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2] + 0.25) / 1.25);
      const rim = Math.max(0, 1 - Math.abs(nz));
      const alb = o.albedo?.(g.part[i]);
      const rgba = evalStyleCartridgePixel(cartridge, {
        x: x + (o.plateX ?? 0),
        y: y + (o.plateY ?? 0),
        width: o.plateW ?? W,
        height: o.plateH ?? H,
        sdf: -1,
        nx,
        ny,
        nz,
        luma: 0.12 + 0.88 * lam,
        edgeGx: gx,
        edgeGy: gy,
        edgeMag: edge,
        partId: g.part[i],
        constructionMask: 0,
        sparkMask: 0,
        rimMask: rim * rim * rim,
        albedoR: alb?.[0],
        albedoG: alb?.[1],
        albedoB: alb?.[2],
      });
      out.set([rgba[0], rgba[1], rgba[2], 255], i * 4);
    }
  }
  return out;
}

// ------------------------------------------------------------------ the bake

export interface TurntableBakeOptions {
  /** A retargeted clip; otherwise `landmarks` (or a synthetic walk) is retargeted here. */
  retarget?: HumanoidRetargetResult;
  landmarks?: readonly PoseLandmarkFrame[];
  retargetOptions?: HumanoidRetargetOptions;
  /** Columns sampled evenly across the clip (or `frameIndices`). Default 8. */
  frames?: number;
  frameIndices?: number[];
  /** Cell edge in pixels (64, 96, 128 ...). Default 96. */
  cellSize?: number;
  cartridge?: StyleCartridgeSpec | string;
  headingsDeg?: number[];
  /** Turn the clip so heading 0 faces the camera (removes the clip's mean torso yaw). Default true. */
  faceForward?: boolean;
  /** `in_place` (default): each cell centred on its pelvis; `world`: keep the clip's travel. */
  rootMotion?: 'in_place' | 'world';
  weapon?: boolean;
  cloth?: boolean;
  /** Held settle before frame 0, base ticks. Default 120. */
  settleTicks?: number;
  lightDir?: Vec3;
  /** Pixel margin kept clear on every cell edge. Default 2. */
  marginPx?: number;
}

export interface TurntableMetrics {
  clippedEdgePx: number;
  torsoCutLines: number;
  floatingIslands: number;
  /** Grip to blade tip, metres, per heading (one sampled frame). */
  weaponSocketLenM: number[];
  weaponSocketSpreadM: number;
  clothFollowMm: number;
  clothPrewarmResidualMm: number;
  /** Silhouette pixels per cell, row-major (heading, frame). */
  coveragePx: number[];
}

export interface TurntableSheet {
  width: number;
  height: number;
  cellSize: number;
  /** Columns = frames, rows = headings. */
  cols: number;
  rows: number;
  rgba: Uint8Array;
  headingsDeg: number[];
  frameIndices: number[];
  pxPerMetre: number;
  cartridgeId: string;
  metrics: TurntableMetrics;
  retarget: HumanoidRetargetResult;
  /** Pixel joint positions per cell (row-major). */
  cellJoints: Record<HumanoidJoint, [number, number]>[];
}

export const TURNTABLE_HEADINGS_DEG: readonly number[] = [0, 45, 90, 135, 180, 225, 270, 315];

const rotY = (p: Vec3, a: number): Vec3 => {
  const c = cos(a), s = sin(a);
  return [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c];
};

const ALBEDO: Record<number, [number, number, number]> = {
  [PART.torso]: [64, 74, 118],
  [PART.head]: [226, 178, 146],
  [PART.arm_l]: [64, 74, 118],
  [PART.arm_r]: [64, 74, 118],
  [PART.hand_r]: [226, 178, 146],
  [PART.leg_l]: [74, 62, 54],
  [PART.leg_r]: [74, 62, 54],
  [PART.foot_l]: [46, 38, 34],
  [PART.foot_r]: [46, 38, 34],
  [PART.weapon]: [206, 212, 222],
  [PART.weapon_b]: [96, 64, 40],
  [PART.cloth]: [196, 44, 40],
};

/** Capsules of the unified body. Left hand uses the arm id (contracts reserves part 4 for the accent). */
function bodyCapsules(f: RetargetedHumanoidFrame, headR: number): OrthoCapsule[] {
  const j = f.joints;
  const c = (a: HumanoidJoint, b: HumanoidJoint, r: number, part: number): OrthoCapsule => ({ a: j[a], b: j[b], r, part });
  return [
    c('hip_l', 'hip_r', 0.105, PART.torso),
    c('pelvis', 'chest', 0.12, PART.torso),
    c('chest', 'neck', 0.13, PART.torso),
    c('shoulder_l', 'shoulder_r', 0.07, PART.torso),
    c('neck', 'head', 0.05, PART.head),
    { a: j.head, b: j.head, r: headR, part: PART.head },
    c('shoulder_l', 'elbow_l', 0.052, PART.arm_l),
    c('elbow_l', 'wrist_l', 0.043, PART.arm_l),
    c('wrist_l', 'hand_l', 0.042, PART.arm_l),
    c('shoulder_r', 'elbow_r', 0.052, PART.arm_r),
    c('elbow_r', 'wrist_r', 0.043, PART.arm_r),
    c('wrist_r', 'hand_r', 0.042, PART.hand_r),
    c('hip_l', 'knee_l', 0.078, PART.leg_l),
    c('knee_l', 'ankle_l', 0.058, PART.leg_l),
    c('ankle_l', 'heel_l', 0.045, PART.foot_l),
    c('heel_l', 'toe_l', 0.04, PART.foot_l),
    c('hip_r', 'knee_r', 0.078, PART.leg_r),
    c('knee_r', 'ankle_r', 0.058, PART.leg_r),
    c('ankle_r', 'heel_r', 0.045, PART.foot_r),
    c('heel_r', 'toe_r', 0.04, PART.foot_r),
  ];
}

/** Right-hand weapon socket: grip at the knuckles, +Y out of the thumb side, +X along the hand (the edge). */
export function weaponSocket(f: RetargetedHumanoidFrame): { origin: Vec3; rot: Quat } {
  const hf = f.handFwd[1];
  const y = vNormalize(f.handSide[1], f.chest[2]);
  const z = vNormalize([y[1] * hf[2] - y[2] * hf[1], y[2] * hf[0] - y[0] * hf[2], y[0] * hf[1] - y[1] * hf[0]], f.chest[0]);
  const x: Vec3 = [y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0]];
  return { origin: vAdd(f.joints.wrist_r, vScale(vSub(f.joints.hand_r, f.joints.wrist_r), 0.55)), rot: quatFromBasis(x, y, z) };
}

/** Socket-local blade (diamond section, point), cross guard, grip and pommel, metres. */
const BLADE_LEN = 0.66;
function weaponGeometry(): { mesh: OrthoMesh; capsules: OrthoCapsule[]; tip: Vec3 } {
  const p: number[] = [];
  const idx: number[] = [];
  const part: number[] = [];
  const box = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, pt: number): void => {
    const b = p.length / 3;
    for (let k = 0; k < 8; k++) {
      p.push(k & 1 ? x1 : x0, k & 2 ? y1 : y0, k & 4 ? z1 : z0);
      part.push(pt);
    }
    for (const [a, c, d, e] of [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]) idx.push(b + a, b + c, b + d, b + a, b + d, b + e);
  };
  box(-0.095, 0.095, 0.035, 0.065, -0.018, 0.018, PART.weapon_b);
  // Blade: diamond section (edge along X, thin in Z), tapering to the point.
  const y0 = 0.065, y1 = y0 + BLADE_LEN * 0.82, tipY = y0 + BLADE_LEN;
  const b = p.length / 3;
  for (const [yy, w] of [[y0, 0.026], [y1, 0.021]] as const) for (const [x, z] of [[w, 0], [0, 0.007], [-w, 0], [0, -0.007]]) {
    p.push(x, yy, z);
    part.push(PART.weapon);
  }
  p.push(0, tipY, 0);
  part.push(PART.weapon);
  for (let k = 0; k < 4; k++) {
    const k1 = (k + 1) % 4;
    idx.push(b + k, b + 4 + k, b + 4 + k1, b + k, b + 4 + k1, b + k1, b + 4 + k, b + 8, b + 4 + k1);
  }
  return {
    mesh: { positions: p, indices: idx, part },
    capsules: [
      { a: [0, -0.12, 0], b: [0, 0.035, 0], r: 0.019, part: PART.weapon_b },
      { a: [0, -0.15, 0], b: [0, -0.15, 0], r: 0.028, part: PART.weapon },
      { a: [0, y0, 0], b: [0, tipY - 0.01, 0], r: 0.004, part: PART.weapon },
    ],
    tip: [0, tipY, 0],
  };
}

const TRACK_BONES = ['Hips', 'Spine', 'Head'];

/** PosedRigTrack of the clip (Hips at the pelvis, Spine on the chest frame, Head) for cloth-sim. */
export function humanoidClothTrack(r: HumanoidRetargetResult): PosedRigTrack {
  const n = r.frames.length;
  const tick = Math.max(1, Math.round(1000 / r.fps));
  const pos = new Float64Array(n * 3 * 3);
  const rot = new Float64Array(n * 3 * 4);
  const torso = r.dims.height - r.dims.hip_y - r.dims.head;
  r.frames.forEach((f, i) => {
    const q = quatFromBasis(f.chest[0], f.chest[1], f.chest[2]);
    const spine = vAdd(f.joints.pelvis, vScale(f.chest[1], torso * 0.175));
    [f.joints.pelvis, spine, f.joints.head].forEach((p, b) => {
      pos.set(p, (i * 3 + b) * 3);
      rot.set(q, (i * 3 + b) * 4);
    });
  });
  return { clip_id: 'h4_turntable', preset_id: 'h4_humanoid', periodic: false, period_ms: tick * n, tick_ms: tick, n_ticks: n, bones: TRACK_BONES, pos, rot, key_ticks: [0], nominal_velocity: [0, 0, 0], capsules: [{ id: 'torso', bone: 'Spine', a: [0, -0.05, 0], b: [0, 0.3, 0], radius: 0.13 }] };
}

interface ClothRun {
  /** Per clip frame: quads (4 world points each) and rail capsules. */
  quads: Vec3[][][];
  rails: [Vec3, Vec3][][];
  knot: Vec3[];
  followMm: number;
  residualMm: number;
}

function runCloth(r: HumanoidRetargetResult, settleTicks: number): ClothRun {
  const track = humanoidClothTrack(r);
  const mpt = 0.026;
  const world = buildWorld(throatScarf({ material_front: 0, rungs: [6, 7] }), track, mpt);
  const S = world.plan.substeps;
  world.reset();
  world.sampleWind(0);
  for (let k = 0; k < settleTicks * S; k++) world.step(0, true);
  let residual = 0;
  for (let i = 0; i < world.n * 3; i += 3) residual = Math.max(residual, hyp(world.x[i] - world.prev[i], world.x[i + 1] - world.prev[i + 1], world.x[i + 2] - world.prev[i + 2]) * S * 1000);
  const n = r.frames.length;
  const snaps: Float64Array[] = [Float64Array.from(world.x)];
  for (let t = 0; t + 1 < n; t++) {
    world.sampleWind(t);
    for (let s = 0; s < S; s++) world.step(t * S + s);
    snaps.push(Float64Array.from(world.x));
  }
  const pt = (x: Float64Array, i: number): Vec3 => [x[i * 3], x[i * 3 + 1], x[i * 3 + 2]];
  const quads: Vec3[][][] = [];
  const rails: [Vec3, Vec3][][] = [];
  const knot: Vec3[] = [];
  // Scarf motion in the chest frame: rigid riding would leave every particle fixed there.
  const localOf: Vec3[][] = [];
  snaps.forEach((x, i) => {
    const qs: Vec3[][] = [];
    const rs: [Vec3, Vec3][] = [];
    for (const p of world.pieces) {
      for (let row = 0; row + 1 < p.rows; row++) {
        const id = (rr: number, c: number): number => p.offset + rr * p.cols + c;
        qs.push([pt(x, id(row, 0)), pt(x, id(row, 1)), pt(x, id(row + 1, 1)), pt(x, id(row + 1, 0))]);
        for (let c = 0; c < p.cols; c++) rs.push([pt(x, id(row, c)), pt(x, id(row + 1, c))]);
      }
    }
    quads.push(qs);
    rails.push(rs);
    const pin = world.pieces.map((p) => pt(x, p.offset));
    knot.push(vScale(pin.reduce((a, b) => vAdd(a, b), [0, 0, 0] as Vec3), 1 / pin.length));
    const f = r.frames[i];
    const inv = qConj(quatFromBasis(f.chest[0], f.chest[1], f.chest[2]));
    localOf.push(Array.from({ length: world.n }, (_, k) => qRotate(inv, vSub(pt(x, k), f.joints.chest))));
  });
  let follow = 0;
  for (let k = 0; k < world.n; k++) {
    const m = vScale(localOf.reduce((a, l) => vAdd(a, l[k]), [0, 0, 0] as Vec3), 1 / localOf.length);
    for (const l of localOf) follow = Math.max(follow, hyp(l[k][0] - m[0], l[k][1] - m[1], l[k][2] - m[2]) * 1000);
  }
  return { quads, rails, knot, followMm: follow, residualMm: residual };
}

const resolveCartridge = (c: StyleCartridgeSpec | string | undefined): StyleCartridgeSpec => {
  if (c && typeof c === 'object') return c;
  const hit = c ? resolveStyleCartridge(c) : undefined;
  if (c && !hit) throw new Error(`bake8DirMocapSpriteSheet: unknown cartridge ${c}`);
  return hit ?? STYLE_CARTRIDGES[0];
};

/** Bake the 8-direction (rows) by N-frame (columns) sprite sheet of a foot-locked mocap clip. */
export function bake8DirMocapSpriteSheet(opts: TurntableBakeOptions = {}): TurntableSheet {
  const rt = opts.retarget ?? retargetPoseSequenceToHumanoid(opts.landmarks ?? synthPoseLandmarkClip(), opts.retargetOptions);
  const cart = resolveCartridge(opts.cartridge);
  const cell = opts.cellSize ?? 96;
  const headings = opts.headingsDeg ?? [...TURNTABLE_HEADINGS_DEG];
  const n = rt.frames.length;
  const N = opts.frameIndices?.length ?? Math.min(opts.frames ?? 8, n);
  const fIdx = opts.frameIndices ?? Array.from({ length: N }, (_, k) => Math.min(n - 1, Math.round((k * (n - 1)) / Math.max(1, N - 1))));
  const cloth = opts.cloth === false ? null : runCloth(rt, opts.settleTicks ?? 120);
  const weapon = opts.weapon === false ? null : weaponGeometry();
  const headR = rt.dims.head * 0.43;

  // Recentre on the sampled frames' mean root and remove their mean torso yaw.
  let sx = 0, sz = 0, ys = 0, yc = 0;
  for (const i of fIdx) {
    sx += rt.frames[i].joints.pelvis[0] / N;
    sz += rt.frames[i].joints.pelvis[2] / N;
    ys += sin(rt.frames[i].angles.torsoYaw);
    yc += cos(rt.frames[i].angles.torsoYaw);
  }
  const yaw0 = opts.faceForward === false ? 0 : atan2(ys, yc);

  type CellScene = { scene: OrthoScene; joints: Record<HumanoidJoint, Vec3>; grip: Vec3; tip: Vec3 };
  const scenes: CellScene[] = [];
  for (const h of headings) {
    const a = h * DEG2RAD - yaw0;
    for (const i of fIdx) {
      const f = rt.frames[i];
      const centre: Vec3 = opts.rootMotion === 'world' ? [sx, rt.groundY, sz] : [f.joints.pelvis[0], rt.groundY, f.joints.pelvis[2]];
      const V = (p: Vec3): Vec3 => rotY(vSub(p, centre), a);
      const capsules = bodyCapsules(f, headR).map((c) => ({ ...c, a: V(c.a), b: V(c.b) }));
      const meshes: OrthoMesh[] = [];
      let grip: Vec3 = [0, 0, 0], tip: Vec3 = [0, 0, 0];
      if (weapon) {
        const ws = weaponSocket(f);
        const W = (p: Vec3): Vec3 => V(vAdd(ws.origin, qRotate(ws.rot, p)));
        const wp = weapon.mesh.positions as number[];
        const pos: number[] = [];
        for (let k = 0; k < wp.length; k += 3) pos.push(...W([wp[k], wp[k + 1], wp[k + 2]]));
        meshes.push({ ...weapon.mesh, positions: pos });
        for (const c of weapon.capsules) capsules.push({ ...c, a: W(c.a), b: W(c.b) });
        grip = W([0, 0, 0]);
        tip = W(weapon.tip);
      }
      if (cloth) {
        const pos: number[] = [];
        const idx: number[] = [];
        for (const q of cloth.quads[i]) {
          const b = pos.length / 3;
          for (const p of q) pos.push(...V(p));
          idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
        }
        meshes.push({ positions: pos, indices: idx, part: PART.cloth });
        for (const [p, q] of cloth.rails[i]) capsules.push({ a: V(p), b: V(q), r: 0.006, part: PART.cloth });
        capsules.push({ a: V(f.joints.neck), b: V(cloth.knot[i]), r: 0.035, part: PART.cloth });
      }
      const joints = {} as Record<HumanoidJoint, Vec3>;
      for (const k of Object.keys(f.joints) as HumanoidJoint[]) joints[k] = V(f.joints[k]);
      scenes.push({ scene: { capsules, meshes }, joints, grip, tip });
    }
  }

  // One fit for every cell: the same pixels per metre and ground row across the sheet.
  let maxX = 0, minY = Infinity, maxY = -Infinity;
  const grow = (x: number, y: number, r: number): void => {
    maxX = Math.max(maxX, Math.abs(x) + r);
    minY = Math.min(minY, y - r);
    maxY = Math.max(maxY, y + r);
  };
  for (const { scene } of scenes) {
    for (const c of scene.capsules) for (const p of [c.a, c.b]) grow(p[0], p[1], c.r);
    for (const m of scene.meshes) for (let k = 0; k < m.positions.length; k += 3) grow(m.positions[k], m.positions[k + 1], 0);
  }
  const margin = (opts.marginPx ?? 2) + 1;
  const scale = Math.min((cell - 2 * margin) / (2 * maxX), (cell - 2 * margin) / (maxY - minY));
  const view: OrthoView = { width: cell, height: cell, scale, cx: cell / 2, cy: cell - margin - (cell - 2 * margin - (maxY - minY) * scale) / 2 + minY * scale };

  const W = N * cell, H = headings.length * cell;
  const rgba = new Uint8Array(W * H * 4);
  const metrics: TurntableMetrics = { clippedEdgePx: 0, torsoCutLines: 0, floatingIslands: 0, weaponSocketLenM: [], weaponSocketSpreadM: 0, clothFollowMm: cloth?.followMm ?? 0, clothPrewarmResidualMm: cloth?.residualMm ?? 0, coveragePx: [] };
  const cellJoints: TurntableSheet['cellJoints'] = [];
  const toPx = (p: Vec3): [number, number] => [view.cx + p[0] * scale, view.cy - p[1] * scale];
  const albedo = (part: number): [number, number, number] => ALBEDO[part] ?? hexToRgbTuple(cart.accentHex);
  scenes.forEach(({ scene, joints, grip, tip }, c) => {
    const row = Math.floor(c / N), col = c % N;
    const g = rasterizeOrtho(scene, view);
    const px = shadeGBuffer(g, cart, { lightDir: opts.lightDir, albedo, plateX: col * cell, plateY: row * cell, plateW: W, plateH: H });
    for (let y = 0; y < cell; y++) rgba.set(px.subarray(y * cell * 4, (y + 1) * cell * 4), ((row * cell + y) * W + col * cell) * 4);
    const on = (x: number, y: number): boolean => x >= 0 && y >= 0 && x < cell && y < cell && g.depth[y * cell + x] > -Infinity;
    let cover = 0;
    for (let y = 0; y < cell; y++) for (let x = 0; x < cell; x++) if (on(x, y)) {
      cover++;
      if (x === 0 || y === 0 || x === cell - 1 || y === cell - 1) metrics.clippedEdgePx++;
    }
    metrics.coveragePx.push(cover);
    // Torso cut lines: every pixel row on the pelvis-to-neck line must be covered.
    const [p0x, p0y] = toPx(joints.pelvis), [p1x, p1y] = toPx(joints.neck);
    const rows = Math.max(1, Math.round(Math.abs(p1y - p0y)));
    for (let k = 0; k <= rows; k++) if (!on(Math.floor(p0x + ((p1x - p0x) * k) / rows), Math.floor(p0y + ((p1y - p0y) * k) / rows))) metrics.torsoCutLines++;
    metrics.floatingIslands += Math.max(0, silhouetteIslands(g) - 1);
    if (weapon && col === 0) metrics.weaponSocketLenM.push(hyp(tip[0] - grip[0], tip[1] - grip[1], tip[2] - grip[2]));
    const cj = {} as Record<HumanoidJoint, [number, number]>;
    for (const k of Object.keys(joints) as HumanoidJoint[]) cj[k] = toPx(joints[k]);
    cellJoints.push(cj);
  });
  if (metrics.weaponSocketLenM.length) metrics.weaponSocketSpreadM = Math.max(...metrics.weaponSocketLenM) - Math.min(...metrics.weaponSocketLenM);
  return { width: W, height: H, cellSize: cell, cols: N, rows: headings.length, rgba, headingsDeg: headings, frameIndices: fIdx, pxPerMetre: scale, cartridgeId: cart.id, metrics, retarget: rt, cellJoints };
}

/** 8-connected components of the silhouette (body, weapon and cloth together). */
function silhouetteIslands(g: GBuffer): number {
  const { width: W, height: H } = g;
  const seen = new Uint8Array(W * H);
  const isBody = (i: number): boolean => g.depth[i] > -Infinity;
  let count = 0;
  const stack: number[] = [];
  for (let s = 0; s < W * H; s++) {
    if (seen[s] || !isBody(s)) continue;
    count++;
    seen[s] = 1;
    stack.push(s);
    while (stack.length) {
      const i = stack.pop()!;
      const x = i % W, y = (i - x) / W;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const j = ny * W + nx;
        if (!seen[j] && isBody(j)) {
          seen[j] = 1;
          stack.push(j);
        }
      }
    }
  }
  return count;
}

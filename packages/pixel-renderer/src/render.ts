/**
 * Pure-TS deterministic CPU kernel, part 2: priority resolve, guided occlusion ink,
 * index-space shading, StrokeSpec pass, outline, `_e` emission and `_n` normals.
 * Everything stays in uint8 palette indices until the sheet is encoded.
 *
 * Every pass after rasterization walks only the texel box the figure touched, and all
 * working memory comes from the pooled Scratch (see raster.ts). The only allocations per
 * cell are the CellResult buffers that are handed to the caller.
 */
import {
  ANCHOR_IS_BOX,
  ANCHOR_NAMES,
  EMISSION_KIND,
  LIGHT_SWEEP,
  STROKE_FLAG,
  STROKE_SWITCH_PX,
  projectPoint,
  vNormalize,
  type CameraSpec,
  type FrameScene,
  type LookSpec,
  type RampSpec,
} from '@sakugra/contracts';
import { SUB, acquireScratch, pixelCleanLine, projectSceneInto, rasterizeInto, type Projected, type Scratch } from './raster.ts';
import { KIND, RULE, TRANSPARENT, type CellTrace, type TexelEdit, type TracePass } from './kinds.ts';
import { DEFAULT_OPTIONS, shadeCell, type RenderOptions } from './shade.ts';

export { KIND, RULE, TRANSPARENT };

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const BAYER2 = [0, 2, 3, 1];
const STEP = 256 / SUB;
const HALF = STEP / 2;

export interface CellResult {
  w: number;
  h: number;
  /** Diffuse palette index per texel (TRANSPARENT = empty). */
  index: Uint8Array;
  /** Emission palette index per texel (TRANSPARENT = empty). */
  emission: Uint8Array;
  /** Normal map RGB per texel (meaningful where index is opaque). */
  normal: Uint8Array;
  kind: Uint8Array;
  part: Int32Array;
  group: Uint8Array;
  material: Uint8Array;
  /** Sub-sample coverage count (0..64) of the mesh pass. */
  coverage: Uint8Array;
  depth: Float64Array;
  /** Camera-space unit normal per mesh texel before smoothing. */
  rawNormal: Float64Array;
  /** Shade step inside the material ramp per mesh texel. */
  shade: Uint8Array;
  inkPairs: Record<string, number>;
  /** Cell-local anchors: [x, y] or [x, y, w, h]; null when the anchor is absent. */
  anchors: Record<string, number[]>;
  /** RULE bit flags per texel. Present on every cell this package renders. */
  rule?: Uint8Array;
  /** True when every emitter of the scene was hidden in this cell and the through-glow rule drew the emission. */
  throughGlow?: boolean;
}

export type StrokeModes = Map<number, 'mesh' | 'stroke'>;

function hasSwitchGroups(scene: FrameScene): boolean {
  const a = scene.triSwitchGroup;
  for (let i = 0; i < a.length; i++) if (a[i]) return true;
  const b = scene.strokeSwitchGroup;
  for (let i = 0; i < b.length; i++) if (b[i]) return true;
  return false;
}

/** Fold one projected scene's mean switch-group widths into `width` (max over the clip). */
function accumulateWidths(scene: FrameScene, p: Projected, cam: CameraSpec, width: Map<number, number>): void {
  const areaBy = new Map<number, number>();
  const lenBy = new Map<number, number>();
  for (let t = 0; t < scene.indices.length / 3; t++) {
    const g = scene.triSwitchGroup[t];
    if (!g) continue;
    const a = scene.indices[t * 3], b = scene.indices[t * 3 + 1], c = scene.indices[t * 3 + 2];
    const a2 = Math.abs((p.x[b] - p.x[a]) * (p.y[c] - p.y[a]) - (p.y[b] - p.y[a]) * (p.x[c] - p.x[a]));
    areaBy.set(g, (areaBy.get(g) ?? 0) + a2 / (2 * 256 * 256));
  }
  const pa = [0, 0, 0];
  const pb = [0, 0, 0];
  for (let s = 0; s < scene.strokeWidthPx.length; s++) {
    const g = scene.strokeSwitchGroup[s];
    if (!g) continue;
    projectPoint(cam, p.basis, scene.strokeEnds.subarray(s * 6, s * 6 + 3), pa);
    projectPoint(cam, p.basis, scene.strokeEnds.subarray(s * 6 + 3, s * 6 + 6), pb);
    lenBy.set(g, (lenBy.get(g) ?? 0) + Math.sqrt((pb[0] - pa[0]) * (pb[0] - pa[0]) + (pb[1] - pa[1]) * (pb[1] - pa[1])));
  }
  for (const [g, area] of areaBy) {
    const len = lenBy.get(g) ?? 0;
    const wpx = len > 1e-9 ? area / len : Infinity;
    width.set(g, Math.max(width.get(g) ?? 0, wpx));
  }
  for (const g of lenBy.keys()) if (!areaBy.has(g)) width.set(g, Math.max(width.get(g) ?? 0, 0));
}

function modesFromWidths(width: Map<number, number>): StrokeModes {
  const modes: StrokeModes = new Map();
  for (const g of [...width.keys()].sort((a, b) => a - b)) modes.set(g, width.get(g)! < STROKE_SWITCH_PX ? 'stroke' : 'mesh');
  return modes;
}

/**
 * Decide mesh vs StrokeSpec per switch group for one (clip, dir): the group's mean projected
 * width (triangle area / twin stroke length) is taken as its maximum over every frame of the
 * clip, so the choice never flickers inside a clip.
 */
export function decideStrokeModes(scenes: FrameScene[], cam: CameraSpec, dir: number): StrokeModes {
  const width = new Map<number, number>();
  let p: Projected | undefined;
  for (const scene of scenes) {
    if (!hasSwitchGroups(scene)) continue;
    p = projectSceneInto(scene, cam, dir, p);
    accumulateWidths(scene, p, cam, width);
  }
  return modesFromWidths(width);
}

/** decideStrokeModes over projections the caller already has (one per scene, same camera and direction). */
export function decideStrokeModesProjected(scenes: FrameScene[], projected: Projected[], cam: CameraSpec): StrokeModes {
  const width = new Map<number, number>();
  for (let i = 0; i < scenes.length; i++) if (hasSwitchGroups(scenes[i])) accumulateWidths(scenes[i], projected[i], cam, width);
  return modesFromWidths(width);
}

/**
 * The guided normal-Z occlusion measure of ARCHITECTURE Section 4 (Workstream 4), in texels:
 * D = |n* . (P_B - P_A)| with n* the normal of the less grazing surface (larger |n_z|).
 * Points are camera-space texel coordinates (x right, y up, z toward the viewer).
 */
export function guidedOcclusionD(nA: ArrayLike<number>, nB: ArrayLike<number>, pA: ArrayLike<number>, pB: ArrayLike<number>): number {
  const n = Math.abs(nA[2]) >= Math.abs(nB[2]) ? nA : nB;
  return Math.abs(n[0] * (pB[0] - pA[0]) + n[1] * (pB[1] - pA[1]) + n[2] * (pB[2] - pA[2]));
}

// Per-texel owner candidates: at most 64 distinct parts can share one texel's sub-samples.
const pIds = new Int32Array(64);
const pCount = new Int32Array(64);
const pPrio = new Int32Array(64);
const pClass = new Int32Array(64);
const mIds = new Int32Array(64);
const mCount = new Int32Array(64);
const SKIP = new Uint8Array(256);
const votes = new Int32Array(16);
const candIndex = new Int32Array(8);
const candSrc = new Int32Array(8);
const candScore = new Int32Array(8);
const neutralRows = new Map<number, Uint8Array>();
const SWEEP_X = new Float64Array(16);
const SWEEP_Y = new Float64Array(16);

/** Texel box [x0, y0, x1, y1] the passes share (empty when x0 > x1). */
const BOX = new Int32Array(4);

/** Render one FrameScene for one direction into index/normal/emission buffers. */
export function renderCell(scene: FrameScene, cam: CameraSpec, dir: number, look: LookSpec, ramps: RampSpec, modes: StrokeModes): CellResult {
  return renderCellWith(scene, cam, dir, look, ramps, modes, DEFAULT_OPTIONS);
}

/** renderCell with explicit options (see RenderOptions). The defaults reproduce renderCell byte for byte. */
export function renderCellWith(scene: FrameScene, cam: CameraSpec, dir: number, look: LookSpec, ramps: RampSpec, modes: StrokeModes, opts: RenderOptions, projected?: Projected): CellResult {
  const W = cam.cell_w;
  const H = cam.cell_h;
  const N = W * H;
  const S = acquireScratch(W, H, scene.indices.length / 3);
  const p = projected ?? (S.proj = projectSceneInto(scene, cam, dir, S.proj));
  let skip: Uint8Array | null = null;
  if (modes.size > 0) {
    skip = SKIP;
    skip.fill(0);
    for (const [g, m] of modes) if (m === 'stroke' && g > 0 && g < 256) skip[g] = 1;
  }
  rasterizeInto(scene, p, S, skip);

  const c: CellResult = {
    w: W,
    h: H,
    index: new Uint8Array(N).fill(TRANSPARENT),
    emission: new Uint8Array(N).fill(TRANSPARENT),
    normal: new Uint8Array(N * 3),
    kind: new Uint8Array(N),
    part: new Int32Array(N).fill(-1),
    group: new Uint8Array(N),
    material: new Uint8Array(N),
    coverage: new Uint8Array(N),
    depth: new Float64Array(N).fill(-Infinity),
    rawNormal: new Float64Array(N * 3),
    shade: new Uint8Array(N),
    inkPairs: {},
    anchors: {},
    rule: new Uint8Array(N),
  };

  // Texel box the mesh pass can have touched; later passes grow it by what they draw.
  const sbox = S.box;
  let bx0 = W, by0 = H, bx1 = -1, by1 = -1;
  if (sbox[0] <= sbox[2]) {
    bx0 = sbox[0] >> 3;
    by0 = sbox[1] >> 3;
    bx1 = sbox[2] >> 3;
    by1 = sbox[3] >> 3;
  }
  const tr = opts.trace;
  resolvePass(scene, p, S, look, c, bx0, by0, bx1, by1);
  if (tr) {
    snapshot(tr, 'resolve', c);
    tr.depth = c.depth.slice();
    tr.group = c.group.slice();
    tr.material = c.material.slice();
  }
  inkPass(look, ramps, S, c, bx0, by0, bx1, by1);
  if (tr) {
    snapshot(tr, 'ink', c);
    tr.inkMark = S.mark.slice();
    tr.inkCode = S.code.slice();
  }
  shadeCell(look, ramps, opts, W, H, bx0, by0, bx1, by1, c.kind, c.part, c.material, c.rawNormal, c.shade, c.index, c.rule!, votes, S);
  if (tr) snapshot(tr, 'shade', c);
  BOX[0] = bx0;
  BOX[1] = by0;
  BOX[2] = bx1;
  BOX[3] = by1;
  strokePass(scene, cam, p, ramps, modes, c, BOX, opts.strokeCornerClean === true ? S : null);
  if (tr) snapshot(tr, 'stroke', c);
  bx0 = BOX[0];
  by0 = BOX[1];
  bx1 = BOX[2];
  by1 = BOX[3];
  const edits = opts.edits;
  if (edits && edits.length > 0) {
    // hand edits may paint outside what the figure touched: the later passes must reach them
    for (const e of edits) {
      if (e.index < 0 || e.x < 0 || e.y < 0 || e.x >= W || e.y >= H) continue;
      if (e.x < bx0) bx0 = e.x;
      if (e.x > bx1) bx1 = e.x;
      if (e.y < by0) by0 = e.y;
      if (e.y > by1) by1 = e.y;
    }
  }
  if (bx0 <= bx1) {
    // From here on passes also touch the 1 px ring around what was drawn.
    const ex0 = bx0 > 0 ? bx0 - 1 : 0;
    const ey0 = by0 > 0 ? by0 - 1 : 0;
    const ex1 = bx1 < W - 1 ? bx1 + 1 : W - 1;
    const ey1 = by1 < H - 1 ? by1 + 1 : H - 1;
    if (look.outline_mode !== 'none') outlinePass(look.outline_mode === 'outside', ramps, S, c, ex0, ey0, ex1, ey1);
    if (tr) snapshot(tr, 'outline', c);
    orphanPass(S, c, ex0, ey0, ex1, ey1, bx0, by0, bx1, by1);
    if (tr) snapshot(tr, 'orphan', c);
    if (edits && edits.length > 0) {
      editPass(edits, c);
      if (tr) snapshot(tr, 'patch', c);
    }
    emissionPass(scene, cam, p, look, ramps, c);
    normalPass(c, ex0, ey0, ex1, ey1);
    confettiPass(S, c, ex0, ey0, ex1, ey1);
  } else {
    emissionPass(scene, cam, p, look, ramps, c);
    normalPass(c, 1, 1, 0, 0);
  }
  anchorPass(scene, cam, p, c);
  return c;
}

function snapshot(tr: CellTrace, pass: TracePass, c: CellResult): void {
  tr.stages.push({ pass, kind: c.kind.slice(), index: c.index.slice(), part: c.part.slice() });
}

/**
 * Pass 5c, hand edits (PixelPatch). Runs after the orphan pass, so a painted texel is never
 * recoloured, and before normals, so a painted texel is neutral and the anti-confetti pass sees
 * the final set of surface texels.
 */
function editPass(edits: readonly TexelEdit[], c: CellResult): void {
  const W = c.w;
  for (const e of edits) {
    if (e.x < 0 || e.y < 0 || e.x >= W || e.y >= c.h) continue;
    const k = e.y * W + e.x;
    if (e.index < 0) {
      c.index[k] = TRANSPARENT;
      c.kind[k] = KIND.none;
      c.part[k] = -1;
    } else {
      c.index[k] = e.index;
      c.kind[k] = KIND.patch;
    }
  }
}

/** Output of accumulateOwner: nx, ny, nz, depth sum, sample count, occlusion group, material id, owner part id. */
const ACC = new Float64Array(8);

/**
 * Sum the owner's interpolated normal and depth over one texel's 8x8 sub-samples, in sample
 * order. With `owner` < 0 the first part seen is taken as the owner and the function gives up
 * (returns false) as soon as a second part shows up; that is the common single-part texel
 * resolved in one scan. Edge functions are exact integers, so the barycentrics are the same
 * bits baryAt returns.
 */
function accumulateOwner(
  tri: Int32Array,
  sdepth: Float64Array,
  order: Int32Array,
  area: Float64Array,
  backA: Uint8Array,
  triPart: Uint16Array,
  triGroup: Uint8Array,
  triMat: Uint8Array,
  px: Float64Array,
  py: Float64Array,
  pn: Float64Array,
  base: number,
  sw: number,
  sxBase: number,
  syBase: number,
  owner: number,
): boolean {
  const speculative = owner < 0;
  let nx = 0, ny = 0, nz = 0, dsum = 0, cnt = 0, nm = 0, grp = 0;
  let curT = -1, curM = 0, curG = 0;
  let x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0, a = 1, f = 1, oa = 0, ob = 0, oc = 0;
  let dx01 = 0, dy01 = 0, dx12 = 0, dy12 = 0, dx20 = 0, dy20 = 0;
  for (let j = 0; j < SUB; j++) {
    const row = base + j * sw;
    const sy = syBase + j * STEP;
    for (let i = 0; i < SUB; i++) {
      const t = tri[row + i];
      if (t < 0) continue;
      if (t !== curT) {
        const id = triPart[t];
        if (id !== owner) {
          if (!speculative) continue;
          if (owner >= 0) return false;
          owner = id;
        }
        curT = t;
        const i0 = order[t * 3], i1 = order[t * 3 + 1], i2 = order[t * 3 + 2];
        x0 = px[i0];
        y0 = py[i0];
        x1 = px[i1];
        y1 = py[i1];
        x2 = px[i2];
        y2 = py[i2];
        dx01 = x1 - x0;
        dy01 = y1 - y0;
        dx12 = x2 - x1;
        dy12 = y2 - y1;
        dx20 = x0 - x2;
        dy20 = y0 - y2;
        a = area[t];
        f = backA[t] ? -1 : 1;
        oa = i0 * 3;
        ob = i1 * 3;
        oc = i2 * 3;
        curG = triGroup[t];
        const m = triMat[t];
        let q = 0;
        while (q < nm && mIds[q] !== m) q++;
        if (q === nm) {
          mIds[nm] = m;
          mCount[nm] = 0;
          nm++;
        }
        curM = q;
      }
      const sx = sxBase + i * STEP;
      const e01 = dx01 * (sy - y0) - dy01 * (sx - x0);
      const e12 = dx12 * (sy - y1) - dy12 * (sx - x1);
      const e20 = dx20 * (sy - y2) - dy20 * (sx - x2);
      const b0 = e12 / a, b1 = e20 / a, b2 = e01 / a;
      nx += f * (b0 * pn[oa] + b1 * pn[ob] + b2 * pn[oc]);
      ny += f * (b0 * pn[oa + 1] + b1 * pn[ob + 1] + b2 * pn[oc + 1]);
      nz += f * (b0 * pn[oa + 2] + b1 * pn[ob + 2] + b2 * pn[oc + 2]);
      dsum += sdepth[row + i];
      cnt++;
      grp = curG;
      mCount[curM]++;
    }
  }
  let bm = 0;
  for (let q = 1; q < nm; q++) if (mCount[q] > mCount[bm] || (mCount[q] === mCount[bm] && mIds[q] < mIds[bm])) bm = q;
  ACC[0] = nx;
  ACC[1] = ny;
  ACC[2] = nz;
  ACC[3] = dsum;
  ACC[4] = cnt;
  ACC[5] = grp;
  ACC[6] = nm > 0 ? mIds[bm] : 0;
  ACC[7] = owner;
  return true;
}

/**
 * Pass 1, priority resolve. A texel is opaque when its sub-sample coverage reaches the look's
 * threshold; its owner is the part with the largest sample_count * class_weight (ties: higher
 * layerPriority, then lower part id; never depth).
 */
function resolvePass(scene: FrameScene, p: Projected, S: Scratch, look: LookSpec, c: CellResult, bx0: number, by0: number, bx1: number, by1: number): void {
  const W = c.w;
  const { kind, part, group, material, coverage, depth, rawNormal } = c;
  const tri = S.tri, sdepth = S.depth, order = S.order, area = S.area, backA = S.back, sw = S.sw;
  const need = Math.ceil(look.coverage_threshold * SUB * SUB);
  const cw = look.class_weights;
  const triPart = scene.triPartId, triPrio = scene.triLayerPriority, triClass = scene.triPartClass, triGroup = scene.triOcclusionGroup, triMat = scene.triMaterialId;
  const px = p.x, py = p.y, pn = p.n;
  const touched = S.touched;
  for (let ty = by0; ty <= by1; ty++) {
    for (let tx = bx0; tx <= bx1; tx++) {
      const k = ty * W + tx;
      if (touched[k] === 0) continue;
      const base = ty * SUB * sw + tx * SUB;
      const sxBase = tx * SUB * STEP + HALF;
      const syBase = ty * SUB * STEP + HALF;
      if (accumulateOwner(tri, sdepth, order, area, backA, triPart, triGroup, triMat, px, py, pn, base, sw, sxBase, syBase, -1)) {
        // one part only: every covered sample was the owner's
        coverage[k] = ACC[4];
        if (ACC[4] < need) continue;
      } else {
        let np = 0;
        let covered = 0;
        let lastT = -1;
        let lastQ = 0;
        for (let j = 0; j < SUB; j++) {
          const row = base + j * sw;
          for (let i = 0; i < SUB; i++) {
            const t = tri[row + i];
            if (t < 0) continue;
            covered++;
            if (t === lastT) {
              pCount[lastQ]++;
              continue;
            }
            const id = triPart[t];
            let q = 0;
            while (q < np && pIds[q] !== id) q++;
            if (q === np) {
              pIds[np] = id;
              pCount[np] = 0;
              pPrio[np] = triPrio[t];
              pClass[np] = triClass[t];
              np++;
            }
            pCount[q]++;
            if (triPrio[t] > pPrio[q]) pPrio[q] = triPrio[t];
            lastT = t;
            lastQ = q;
          }
        }
        coverage[k] = covered;
        if (covered < need) continue;
        let best = 0;
        let bestScore = -1;
        for (let q = 0; q < np; q++) {
          const score = pCount[q] * cw[pClass[q]];
          if (score > bestScore || (score === bestScore && (pPrio[q] > pPrio[best] || (pPrio[q] === pPrio[best] && pIds[q] < pIds[best])))) {
            best = q;
            bestScore = score;
          }
        }
        accumulateOwner(tri, sdepth, order, area, backA, triPart, triGroup, triMat, px, py, pn, base, sw, sxBase, syBase, pIds[best]);
      }
      const nx = ACC[0], ny = ACC[1], nz = ACC[2];
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
      kind[k] = KIND.mesh;
      part[k] = ACC[7];
      group[k] = ACC[5];
      material[k] = ACC[6];
      depth[k] = ACC[3] / ACC[4];
      if (nl < 1e-300) rawNormal[k * 3 + 2] = 1;
      else {
        rawNormal[k * 3] = nx / nl;
        rawNormal[k * 3 + 1] = ny / nl;
        rawNormal[k * 3 + 2] = nz / nl;
      }
    }
  }
}

function inkPass(look: LookSpec, ramps: RampSpec, S: Scratch, c: CellResult, bx0: number, by0: number, bx1: number, by1: number): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 2. guided normal-z occlusion contours between distinct occlusion groups
  const inkMark = S.mark;
  const inkCode = S.code;
  inkMark.fill(0);
  {
    const tau = look.crease_tau_px;
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0; x <= bx1; x++) {
        const a = y * W + x;
        if (kind[a] !== KIND.mesh) continue;
        for (let side = 0; side < 2; side++) {
          // right neighbour (dx = 1), then the neighbour below (dy = 1)
          if (side === 0 ? x + 1 >= W : y + 1 >= H) continue;
          const b = side === 0 ? a + 1 : a + W;
          if (kind[b] !== KIND.mesh || group[a] === group[b]) continue;
          const o = Math.abs(rawNormal[a * 3 + 2]) >= Math.abs(rawNormal[b * 3 + 2]) ? a * 3 : b * 3;
          // D_guided = |n* . (P_B - P_A)| with P_B - P_A = (1, 0, dz) to the right and (0, -1, dz) downward (y is up)
          const d = Math.abs((side === 0 ? rawNormal[o] : -rawNormal[o + 1]) + rawNormal[o + 2] * (depth[b] - depth[a]));
          if (d <= tau) continue;
          const far = depth[a] <= depth[b] ? a : b;
          inkMark[far] = 1;
          const g0 = group[a] < group[b] ? group[a] : group[b];
          const g1 = group[a] < group[b] ? group[b] : group[a];
          inkCode[far] = g0 * 256 + g1;
        }
      }
    }
    // A lone ink texel reads as noise: keep ink only where it continues into a neighbour.
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0; x <= bx1; x++) {
        const k = y * W + x;
        if (!inkMark[k]) continue;
        let friends = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if ((dx || dy) && x + dx >= 0 && x + dx < W && y + dy >= 0 && y + dy < H && inkMark[k + dy * W + dx]) friends++;
          }
        }
        if (friends > 0) {
          kind[k] = KIND.ink;
          rule[k] |= RULE.ink_occlusion;
        } else rule[k] |= RULE.ink_dropped_lone;
      }
    }
    for (let y = by0; y <= by1; y++) for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) if (kind[k] === KIND.ink) index[k] = ramps.ink;
  }
}

/**
 * Pass 4, StrokeSpec. Each stroke is drawn at output resolution with the L-corner-free DDA
 * (pixelCleanLine), depth-tested against the resolved mesh depth (0.5 texel bias) and against
 * earlier strokes. A stroke whose switch group was decided 'mesh' for this (clip, dir) is skipped.
 *
 * With `clean` (RenderOptions.strokeCornerClean) every texel a stroke overwrites is logged, and
 * afterwards the corner texel of an L formed where two 1 px segments of one part meet is put
 * back to what was under it, so a polyline bends through a diagonal like a single clean line.
 */
function strokePass(scene: FrameScene, cam: CameraSpec, p: Projected, ramps: RampSpec, modes: StrokeModes, c: CellResult, box: Int32Array, clean: Scratch | null): void {
  const W = c.w;
  const H = c.h;
  const { index, kind, part, group, material, depth } = c;
  // undo log (corner clean only): slot[k] = 1 + log position of texel k, thin[k] = 1 when only 1 px strokes drew it
  let nLog = 0;
  const slot = clean ? clean.i32 : null;
  const thin = clean ? clean.flag : null;
  const logK = clean ? clean.list : null;
  const logPart = clean ? clean.list2 : null;
  const logDepth = clean ? clean.f0 : null;
  const logIndex = clean ? clean.u8[0] : null;
  const logKind = clean ? clean.u8[1] : null;
  const logGroup = clean ? clean.u8[2] : null;
  const logMaterial = clean ? clean.u8[3] : null;
  if (slot) slot.fill(0);
  const pa = [0, 0, 0];
  const pb = [0, 0, 0];
  for (let si = 0; si < scene.strokeWidthPx.length; si++) {
    const g = scene.strokeSwitchGroup[si];
    if (g && modes.get(g) !== 'stroke') continue;
    projectPoint(cam, p.basis, scene.strokeEnds.subarray(si * 6, si * 6 + 3), pa);
    projectPoint(cam, p.basis, scene.strokeEnds.subarray(si * 6 + 3, si * 6 + 6), pb);
    const flags = scene.strokeFlags[si];
    const ramp = ramps.ramps[scene.strokeMaterialId[si]].indices;
    const glow = (flags & STROKE_FLAG.emissive) !== 0;
    const colour = glow ? ramp[ramp.length - 1] : ramp[ramp.length >> 1];
    const wpx = Math.max(1, Math.floor(scene.strokeWidthPx[si] + 0.5));
    const steep = Math.abs(pb[1] - pa[1]) > Math.abs(pb[0] - pa[0]);
    const on = scene.strokeDash[si * 2] || 1;
    const off = scene.strokeDash[si * 2 + 1] || 1;
    pixelCleanLine(Math.floor(pa[0]), Math.floor(pa[1]), Math.floor(pb[0]), Math.floor(pb[1]), (x0, y0, t, step) => {
      if (flags & STROKE_FLAG.dotted && step % (on + off) >= on) return;
      const d = pa[2] + (pb[2] - pa[2]) * t;
      for (let e = 0; e < wpx; e++) {
        const off2 = e === 0 ? 0 : e % 2 ? (e + 1) >> 1 : -(e >> 1);
        const x = steep ? x0 + off2 : x0;
        const y = steep ? y0 : y0 + off2;
        if (x < 0 || x >= W || y < 0 || y >= H) continue;
        const k = y * W + x;
        if (flags & STROKE_FLAG.depth_test && (kind[k] === KIND.mesh || kind[k] === KIND.ink) && depth[k] > d + 0.5) continue;
        if ((kind[k] === KIND.stroke || kind[k] === KIND.glow_stroke) && depth[k] > d) continue;
        if (slot !== null) {
          if (slot[k] === 0) {
            slot[k] = nLog + 1;
            logK![nLog] = k;
            logIndex![nLog] = index[k];
            logKind![nLog] = kind[k];
            logPart![nLog] = part[k];
            logGroup![nLog] = group[k];
            logMaterial![nLog] = material[k];
            logDepth![nLog] = depth[k];
            thin![k] = wpx === 1 ? 1 : 0;
            nLog++;
          } else if (wpx !== 1) thin![k] = 0;
        }
        kind[k] = glow ? KIND.glow_stroke : KIND.stroke;
        index[k] = colour;
        part[k] = scene.strokePartId[si];
        group[k] = scene.strokeOcclusionGroup[si];
        material[k] = scene.strokeMaterialId[si];
        depth[k] = d;
        if (x < box[0]) box[0] = x;
        if (x > box[2]) box[2] = x;
        if (y < box[1]) box[1] = y;
        if (y > box[3]) box[3] = y;
      }
    });
  }
  if (slot !== null && nLog > 0) {
    const rule = c.rule!;
    // A texel is the corner of an L when its only 4-neighbours on the same thin stroke part are one
    // horizontal and one vertical texel. Those two touch diagonally, so the line stays connected.
    const on = (q: number, pk: number): boolean => slot[q] !== 0 && thin![q] === 1 && part[q] === pk && (kind[q] === KIND.stroke || kind[q] === KIND.glow_stroke);
    for (let y = box[1]; y <= box[3]; y++) {
      for (let x = box[0]; x <= box[2]; x++) {
        const k = y * W + x;
        if (slot[k] === 0 || thin![k] !== 1) continue;
        const pk = part[k];
        const l = x > 0 && on(k - 1, pk), r = x + 1 < W && on(k + 1, pk), u = y > 0 && on(k - W, pk), d = y + 1 < H && on(k + W, pk);
        if ((l ? 1 : 0) + (r ? 1 : 0) !== 1 || (u ? 1 : 0) + (d ? 1 : 0) !== 1) continue;
        const n = slot[k] - 1;
        index[k] = logIndex![n];
        kind[k] = logKind![n];
        part[k] = logPart![n];
        group[k] = logGroup![n];
        material[k] = logMaterial![n];
        depth[k] = logDepth![n];
        slot[k] = 0;
        rule[k] |= RULE.stroke_corner_cleaned;
      }
    }
  }
}

function outlinePass(outside: boolean, ramps: RampSpec, S: Scratch, c: CellResult, ex0: number, ey0: number, ex1: number, ey1: number): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 5. silhouette outline
  {
    const marks = S.list;
    let nMarks = 0;
    for (let y = ey0; y <= ey1; y++) {
      for (let x = ex0; x <= ex1; x++) {
        const k = y * W + x;
        const kk = kind[k];
        if (outside) {
          if (kk !== KIND.none) continue;
          // any solid (mesh, ink or stroke) 4-neighbour
          let q: number;
          if (
            (x > 0 && ((q = kind[k - 1]) === KIND.mesh || q === KIND.ink || q === KIND.stroke)) ||
            (x + 1 < W && ((q = kind[k + 1]) === KIND.mesh || q === KIND.ink || q === KIND.stroke)) ||
            (y > 0 && ((q = kind[k - W]) === KIND.mesh || q === KIND.ink || q === KIND.stroke)) ||
            (y + 1 < H && ((q = kind[k + W]) === KIND.mesh || q === KIND.ink || q === KIND.stroke))
          )
            marks[nMarks++] = k;
        } else {
          if (kk !== KIND.mesh) continue;
          // any non-solid 4-neighbour, or the cell edge
          let q: number;
          if (
            x === 0 ||
            y === 0 ||
            x === W - 1 ||
            y === H - 1 ||
            !((q = kind[k - 1]) === KIND.mesh || q === KIND.ink || q === KIND.stroke) ||
            !((q = kind[k + 1]) === KIND.mesh || q === KIND.ink || q === KIND.stroke) ||
            !((q = kind[k - W]) === KIND.mesh || q === KIND.ink || q === KIND.stroke) ||
            !((q = kind[k + W]) === KIND.mesh || q === KIND.ink || q === KIND.stroke)
          )
            marks[nMarks++] = k;
        }
      }
    }
    for (let m = 0; m < nMarks; m++) {
      const k = marks[m];
      kind[k] = KIND.outline;
      index[k] = ramps.outline;
      rule[k] |= RULE.outline;
    }
  }
}

function orphanPass(S: Scratch, c: CellResult, ex0: number, ey0: number, ex1: number, ey1: number, bx0: number, by0: number, bx1: number, by1: number): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 5b. no single-texel colour islands: a lone texel takes the colour its neighbours vote for.
  // Stroke texels are intentionally thin and are exported as flagged instead.
  {
    const inkMark = S.mark;
    const inkCode = S.code;
    const inkPairs = c.inkPairs;
    for (let y = ey0; y <= ey1; y++) {
      for (let x = ex0; x <= ex1; x++) {
        const k = y * W + x;
        const kk = kind[k];
        if (kk !== KIND.mesh && kk !== KIND.ink && kk !== KIND.outline) continue;
        let same = false;
        let nc = 0;
        const ik = index[k];
        for (let dy = -1; dy <= 1 && !same; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if ((!dx && !dy) || x + dx < 0 || x + dx >= W) continue;
            const q = k + dy * W + dx;
            const kq = kind[q];
            if (kq === KIND.none) continue;
            if (index[q] === ik) {
              same = true;
              break;
            }
            // Prefer the texel's own part, then its material, then any body colour; ink and outline last.
            const wgt = kq === KIND.mesh ? (part[q] === part[k] ? 16 : material[q] === material[k] ? 8 : 4) : kq === KIND.ink || kq === KIND.outline ? 1 : 2;
            let c = 0;
            while (c < nc && candIndex[c] !== index[q]) c++;
            if (c === nc) {
              candIndex[nc] = index[q];
              candSrc[nc] = q;
              candScore[nc] = 0;
              nc++;
            }
            candScore[c] += wgt;
          }
        }
        if (same) continue;
        rule[k] |= RULE.orphan_absorbed;
        if (nc === 0) {
          kind[k] = KIND.none;
          index[k] = TRANSPARENT;
          part[k] = -1;
          continue;
        }
        let best = 0;
        for (let c = 1; c < nc; c++) if (candScore[c] > candScore[best] || (candScore[c] === candScore[best] && candIndex[c] < candIndex[best])) best = c;
        const src = candSrc[best];
        index[k] = index[src];
        if (kind[src] === KIND.mesh) kind[k] = KIND.mesh;
        else if (kind[src] === KIND.ink || kind[src] === KIND.outline) kind[k] = kind[src];
      }
    }
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
        if (kind[k] !== KIND.ink || !inkMark[k]) continue;
        const key = `${inkCode[k] >> 8}-${inkCode[k] & 255}`;
        inkPairs[key] = (inkPairs[key] ?? 0) + 1;
      }
    }
  }
}

function emissionPass(scene: FrameScene, cam: CameraSpec, p: Projected, look: LookSpec, ramps: RampSpec, c: CellResult): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 6. living-light emission sheet: opaque cores + cell-locked Bayer halo
  const pa = [0, 0, 0];
  const pb = [0, 0, 0];
  const bayer = look.emission_bayer === 4 ? BAYER4 : BAYER2;
  const bn = look.emission_bayer;
  // Light is not hidden by the lit body it sits in: a texel whose own material is an emissive
  // ramp (the halo's ball, a crystal prism) never blocks an emitter. Before this rule a glow at
  // the centre of a ball wider than its own halo was fully hidden by the ball's front face.
  const hidden = (k: number, d: number): boolean => (kind[k] === KIND.mesh || kind[k] === KIND.ink) && depth[k] > d + 0.5 && !(kind[k] === KIND.mesh && ramps.ramps[material[k]].emissive);
  let drew = false;
  for (let e = 0; e < scene.emissionKind.length; e++) {
    projectPoint(cam, p.basis, scene.emissionGeom.subarray(e * 6, e * 6 + 3), pa);
    if (scene.emissionKind[e] === EMISSION_KIND.point_glow) {
      pb[0] = pa[0];
      pb[1] = pa[1];
      pb[2] = pa[2];
    } else {
      projectPoint(cam, p.basis, scene.emissionGeom.subarray(e * 6 + 3, e * 6 + 6), pb);
    }
    const ramp = ramps.ramps[scene.emissionMaterialId[e]].indices;
    const core = scene.emissionParams[e * 3];
    const radius = scene.emissionParams[e * 3 + 1];
    const intensity = scene.emissionParams[e * 3 + 2];
    const ax = pa[0], ay = pa[1], bx = pb[0], by = pb[1];
    const vx = bx - ax, vy = by - ay;
    const len2 = vx * vx + vy * vy;
    if (radius > 0) {
      const x0 = Math.max(1, Math.floor(Math.min(ax, bx) - radius));
      const x1 = Math.min(W - 2, Math.ceil(Math.max(ax, bx) + radius));
      const y0 = Math.max(1, Math.floor(Math.min(ay, by) - radius));
      const y1 = Math.min(H - 2, Math.ceil(Math.max(ay, by) + radius));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const cx = x + 0.5 - ax;
          const cy = y + 0.5 - ay;
          let t = len2 > 0 ? (cx * vx + cy * vy) / len2 : 0;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
          const ex = cx - vx * t;
          const ey = cy - vy * t;
          const dist = Math.sqrt(ex * ex + ey * ey);
          if (dist > radius) continue;
          const k = y * W + x;
          if (hidden(k, pa[2] + (pb[2] - pa[2]) * t)) continue;
          const f = intensity * (1 - dist / radius);
          if (f * (bn * bn) <= bayer[(y % bn) * bn + (x % bn)] + 0.5) continue;
          const step = Math.min(ramp.length - 2, Math.floor(f * (ramp.length - 1)));
          const col = ramp[step < 0 ? 0 : step];
          if (emission[k] === TRANSPARENT) emission[k] = col;
          drew = true;
        }
      }
    }
    if (core > 0) {
      pixelCleanLine(Math.floor(ax), Math.floor(ay), Math.floor(bx), Math.floor(by), (x, y, t) => {
        if (x < 1 || x > W - 2 || y < 1 || y > H - 2) return;
        const k = y * W + x;
        if (hidden(k, pa[2] + (pb[2] - pa[2]) * t)) return;
        emission[k] = ramp[ramp.length - 1];
        drew = true;
      });
    }
  }
  // ---- 6b. through-glow. A living-light emitter is never fully dark: when body or cloth hides
  // every emissive texel of a cell (a blade held in front of a caped figure seen from behind),
  // the light shows through as a dim checker dither along the hidden core, in the darkest step
  // of the emitter's ramp. It runs only when the cell's emission would otherwise be empty, so a
  // cell with any visible glow is drawn exactly as before.
  if (scene.emissionKind.length === 0 || drew) return;
  for (let k = 0; k < W * H; k++) if (emission[k] !== TRANSPARENT) return; // an emissive stroke already shows
  let first = -1;
  let firstCol = 0;
  let lit = 0;
  for (let e = 0; e < scene.emissionKind.length; e++) {
    projectPoint(cam, p.basis, scene.emissionGeom.subarray(e * 6, e * 6 + 3), pa);
    if (scene.emissionKind[e] === EMISSION_KIND.point_glow) {
      pb[0] = pa[0];
      pb[1] = pa[1];
    } else {
      projectPoint(cam, p.basis, scene.emissionGeom.subarray(e * 6 + 3, e * 6 + 6), pb);
    }
    const dim = ramps.ramps[scene.emissionMaterialId[e]].indices[0];
    pixelCleanLine(Math.floor(pa[0]), Math.floor(pa[1]), Math.floor(pb[0]), Math.floor(pb[1]), (x, y) => {
      if (x < 1 || x > W - 2 || y < 1 || y > H - 2) return;
      const k = y * W + x;
      if (first < 0) {
        first = k;
        firstCol = dim;
      }
      if (((x + y) & 1) !== 0) return;
      emission[k] = dim;
      lit++;
    });
  }
  if (lit === 0 && first >= 0) emission[first] = firstCol;
  if (lit > 0 || first >= 0) c.throughGlow = true;
}

function normalPass(c: CellResult, ex0: number, ey0: number, ex1: number, ey1: number): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 7. Godot-convention normal map (R = +X right, G = +Y up, B = +Z), smoothed per part
  {
    // Everything that is not a mesh texel is neutral (128, 128, 255).
    let neutral = neutralRows.get(W);
    if (!neutral) {
      neutral = new Uint8Array(W * 3);
      for (let x = 0; x < W; x++) {
        neutral[x * 3] = 128;
        neutral[x * 3 + 1] = 128;
        neutral[x * 3 + 2] = 255;
      }
      neutralRows.set(W, neutral);
    }
    for (let y = 0; y < H; y++) normal.set(neutral, y * W * 3);
    if (ex0 <= ex1) {
      for (let y = ey0; y <= ey1; y++) {
        for (let x = ex0; x <= ex1; x++) {
          const k = y * W + x;
          if (kind[k] !== KIND.mesh) continue;
          let nx = 0, ny = 0, nz = 0;
          const pk = part[k];
          for (let dy = -1; dy <= 1; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= H) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= W) continue;
              const q = yy * W + xx;
              if (kind[q] !== KIND.mesh || part[q] !== pk) continue;
              const wgt = dx || dy ? 1 : 2;
              nx += wgt * rawNormal[q * 3];
              ny += wgt * rawNormal[q * 3 + 1];
              nz += wgt * rawNormal[q * 3 + 2];
            }
          }
          if (nz < 0.05) nz = 0.05;
          const l = Math.sqrt(nx * nx + ny * ny + nz * nz);
          nx /= l;
          ny /= l;
          nz /= l;
          normal[k * 3] = Math.floor(255 * (nx * 0.5 + 0.5) + 0.5);
          normal[k * 3 + 1] = Math.floor(255 * (ny * 0.5 + 0.5) + 0.5);
          normal[k * 3 + 2] = Math.floor(255 * (nz * 0.5 + 0.5) + 0.5);
        }
      }
    }
  }
}

function confettiPass(S: Scratch, c: CellResult, ex0: number, ey0: number, ex1: number, ey1: number): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 7b. anti-confetti: under the LIGHT_SWEEP no texel may be lit or shadowed alone.
  // A lone texel copies its most similar participating neighbour, which locks the pair together
  // for every light angle, so the pass terminates.
  //
  // The sweep is held as bit masks: lm[k] has bit a set when texel k is lit at angle a, and
  // im[k] has bit a set when k is an island at angle a (>= 3 participating neighbours, none in
  // its lit state). Fixes are applied in the reference order (angle, then raster order, repeated
  // until a whole round is clean) and the masks around a fixed texel are refreshed at once, so
  // the result is the same as re-evaluating every texel at every angle.
  {
    const lit = S.lit; // 0 = takes part in the sweep, -1 = transparent or neutral
    lit.fill(-1);
    const who = S.list;
    const inner = S.list2;
    const isInner = S.flag;
    isInner.fill(0);
    const dn0 = S.f0, dn1 = S.f1, dn2 = S.f2;
    const lm = S.m16a, im = S.m16b;
    let nWho = 0;
    let nInner = 0;
    for (let y = ey0; y <= ey1; y++) {
      for (let x = ex0, k = y * W + ex0; x <= ex1; x++, k++) {
        if (kind[k] === KIND.none) continue;
        if (normal[k * 3] === 128 && normal[k * 3 + 1] === 128 && normal[k * 3 + 2] === 255) continue;
        who[nWho++] = k;
        lit[k] = 0;
        // decoded normal components, exactly as gate 7 decodes them
        dn0[k] = normal[k * 3] / 127.5 - 1;
        dn1[k] = normal[k * 3 + 1] / 127.5 - 1;
        dn2[k] = normal[k * 3 + 2] / 127.5 - 1;
        if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
          inner[nInner++] = k;
          isInner[k] = 1;
        }
      }
    }
    if (nInner > 0) {
      const sweepNorm = 1 / Math.sqrt(1 + LIGHT_SWEEP.light_z * LIGHT_SWEEP.light_z);
      const thr = LIGHT_SWEEP.lit_threshold;
      const lz = LIGHT_SWEEP.light_z * sweepNorm;
      for (let ang = 0; ang < 16; ang++) {
        SWEEP_X[ang] = LIGHT_SWEEP.cos[ang] * sweepNorm;
        SWEEP_Y[ang] = LIGHT_SWEEP.cos[(ang + 12) % 16] * sweepNorm;
      }
      for (let m = 0; m < nWho; m++) {
        const k = who[m];
        const a = dn0[k], b = dn1[k], c = dn2[k] * lz;
        let mask = 0;
        for (let ang = 0; ang < 16; ang++) if (a * SWEEP_X[ang] + b * SWEEP_Y[ang] + c > thr) mask |= 1 << ang;
        lm[k] = mask;
      }
      const islandMask = (k: number): number => {
        const own = lm[k];
        let peers = 0;
        let acc = 0xffff;
        let q = k - W - 1;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k - W;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k - W + 1;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k - 1;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k + 1;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k + W - 1;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k + W;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        q = k + W + 1;
        if (lit[q] === 0) {
          peers++;
          acc &= lm[q] ^ own;
        }
        return peers >= 3 ? acc : 0;
      };
      let pending = 0;
      for (let m = 0; m < nInner; m++) {
        const k = inner[m];
        if ((im[k] = islandMask(k)) !== 0) pending++;
      }
      for (let iter = 0; iter < 64 && pending > 0; iter++) {
        let fixed = 0;
        for (let ang = 0; ang < 16; ang++) {
          const bit = 1 << ang;
          for (let m = 0; m < nInner; m++) {
            const k = inner[m];
            if ((im[k] & bit) === 0) continue;
            let bestQ = -1;
            let bestDot = -Infinity;
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                const q = k + dy * W + dx;
                if (lit[q] < 0) continue;
                const dot = (normal[q * 3] - 127.5) * (normal[k * 3] - 127.5) + (normal[q * 3 + 1] - 127.5) * (normal[k * 3 + 1] - 127.5) + (normal[q * 3 + 2] - 127.5) * (normal[k * 3 + 2] - 127.5);
                if (dot > bestDot) {
                  bestDot = dot;
                  bestQ = q;
                }
              }
            }
            normal[k * 3] = normal[bestQ * 3];
            normal[k * 3 + 1] = normal[bestQ * 3 + 1];
            normal[k * 3 + 2] = normal[bestQ * 3 + 2];
            lm[k] = lm[bestQ];
            rule[k] |= RULE.confetti_fixed;
            fixed++;
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const q = k + dy * W + dx;
                if (isInner[q] === 0) continue;
                const was = im[q];
                const now = islandMask(q);
                im[q] = now;
                if (was !== 0 && now === 0) pending--;
                else if (was === 0 && now !== 0) pending++;
              }
            }
          }
        }
        if (!fixed) break;
      }
    }
  }
}

function anchorPass(scene: FrameScene, cam: CameraSpec, p: Projected, c: CellResult): void {
  const W = c.w;
  const H = c.h;
  const { index, emission, normal, kind, part, group, material, depth, rawNormal } = c;
  const rule = c.rule!;
  // ---- 8. anchors projected to cell-local texels
  const pa = [0, 0, 0];
  const anchors = c.anchors;
  const clampX = (v: number): number => (v < 0 ? 0 : v > W - 1 ? W - 1 : v);
  const clampY = (v: number): number => (v < 0 ? 0 : v > H - 1 ? H - 1 : v);
  for (let a = 0; a < scene.anchorId.length; a++) {
    const id = scene.anchorId[a];
    const name = ANCHOR_NAMES[id] ?? `anchor_${id}`;
    const d = scene.anchorData.subarray(a * 6, a * 6 + 6);
    if (ANCHOR_IS_BOX[id]) {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (let c = 0; c < 8; c++) {
        projectPoint(cam, p.basis, [c & 1 ? d[3] : d[0], c & 2 ? d[4] : d[1], c & 4 ? d[5] : d[2]], pa);
        minX = Math.min(minX, pa[0]);
        maxX = Math.max(maxX, pa[0]);
        minY = Math.min(minY, pa[1]);
        maxY = Math.max(maxY, pa[1]);
      }
      const x0 = clampX(Math.floor(minX));
      const y0 = clampY(Math.floor(minY));
      anchors[name] = [x0, y0, clampX(Math.ceil(maxX) - 1) - x0 + 1, clampY(Math.ceil(maxY) - 1) - y0 + 1];
    } else {
      projectPoint(cam, p.basis, d, pa);
      anchors[name] = [clampX(Math.floor(pa[0])), clampY(Math.floor(pa[1]))];
    }
  }
}


/** Key light of a look as a unit camera-space vector. */
export function lookLight(look: LookSpec): [number, number, number] {
  return vNormalize([look.light_dir[0], look.light_dir[1], look.light_dir[2]]);
}

export type { Projected };

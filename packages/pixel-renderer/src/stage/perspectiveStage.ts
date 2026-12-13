/**
 * Deterministic 2.5D/3D perspective stage runner (Wave A / S2a).
 *
 * Every `StageLayerSpec` is a textured quad in its local XY plane, placed by its resolved
 * `Transform3DSpec` (null parenting, billboarding) and projected through one shared
 * `PerspectiveCameraSpec` frustum. Quads are clipped to the near plane in view space and filled
 * with perspective-correct (`1/w`) UV and depth interpolation, then composited per pixel
 * back-to-front by view depth (ties broken by `zIndex`, then array order), so a near layer
 * occludes a far one regardless of array order and intersecting planes resolve correctly.
 * `camera.motionBlurShutter > 0` averages a fixed number of centered shutter sub-samples.
 *
 * Blend modes, masks, operators and peel are S6 compositor territory: this runner composites
 * with straight `over` and hands S6/S8 per-layer `rgba`/`alpha`/`luma`/`depth` channels.
 * Pure TS, no `node:*`, detMath trig only (via ./nullRigEval.ts).
 */
import { sha256, utf8, type FilmStageLane, type PerspectiveCameraSpec, type StageLayerSpec } from '@sakugra/contracts';
import { evalNullRigs, evalPerspectiveCamera, mat4Mul, mat4TransformPoint, resolveStageTransform, stageCameraFrame } from './nullRigEval.ts';

/** A layer's pixels: straight-alpha RGBA, row-major, top row first. */
export interface StageLayerSource {
  width: number;
  height: number;
  rgba: Uint8Array;
  /** Quad size in world units; defaults to `width / pixelsPerUnit` by `height / pixelsPerUnit`. */
  worldWidth?: number;
  worldHeight?: number;
  /** Texture filter; defaults to `bilinear`. */
  filter?: 'nearest' | 'bilinear';
  /** Optional G-buffer camera-space normal map (RGBA8) projected with the quad for optical compositing. */
  opticalNormalRgba?: Uint8Array;
  /** Optional G-buffer linear view depth per texel projected with the quad for optical compositing. */
  opticalDepth?: Float32Array | Float64Array;
  /** Optional G-buffer semantic part id per texel projected with the quad for optical compositing. */
  opticalPartIds?: ArrayLike<number>;
}

export interface StageLayerSourceContext {
  /** Integer film frame being rendered (sources are fetched once per frame, shared by blur sub-samples). */
  frame: number;
  pixelsPerUnit: number;
}

/**
 * Callers supply deterministic planes for any layer kind (`mesh_cartridge` G-buffer renders,
 * decoded `photo_plate`/`video_plate` frames, `kinetic_text`, `hud_overlay`, ...). Return
 * null/undefined to fall back to the built-in rasterizers (`solid_slab`, `sprite_voxel`,
 * `cel_overlay` strokes); layers with neither are reported in `skippedLayerIds`.
 */
export interface StageLayerSourceProvider {
  sourceFor(layer: StageLayerSpec, ctx: StageLayerSourceContext): StageLayerSource | null | undefined;
}

export interface PerspectiveStageFrameOptions {
  stage: FilmStageLane;
  camera: PerspectiveCameraSpec;
  /** Integer film frame (60 fps clock). */
  frame: number;
  width: number;
  height: number;
  provider?: StageLayerSourceProvider;
  /** Opaque background, `RRGGBB`. Default `000000`. */
  backgroundHex?: string;
  /** Shutter sub-samples when `motionBlurShutter > 0`. Default 8. */
  motionBlurSamples?: number;
  /** Texels per world unit for sources without an explicit world size. Default 32. */
  pixelsPerUnit?: number;
  /** Square canvas size (px) that cel stroke points live in. Default 128. */
  celCanvasPx?: number;
}

export interface StageLayerBuffers {
  /** Straight-alpha color, shutter-averaged. */
  rgba: Uint8Array;
  alpha: Uint8Array;
  /** Rec.709 luma of the premultiplied color (0 where the layer is empty). */
  luma: Uint8Array;
  /** Closest view-space depth across shutter samples; `Infinity` where empty. */
  depth: Float32Array;
  /** Projected G-buffer camera-space normal map (present only when supplied by the layer source). */
  opticalNormalRgba?: Uint8Array;
  /** Projected G-buffer linear depth (present only when supplied by the layer source). */
  opticalDepth?: Float32Array;
  /** Projected G-buffer part IDs (present only when supplied by the layer source). */
  opticalPartIds?: Uint16Array;
}

export interface PerspectiveStageFrameResult {
  width: number;
  height: number;
  rgba: Uint8Array;
  /** Closest view-space depth over all layers; `Infinity` where only background shows. */
  depthBuffer: Float32Array;
  layerBuffers: Record<string, StageLayerBuffers>;
  /** Covered layers, back to front by mean view depth (zIndex, then array order on ties). */
  layerOrder: string[];
  /** Active layers with no provider source and no built-in fallback. */
  skippedLayerIds: string[];
  /** Shutter sub-samples actually rendered. */
  samples: number;
}

export const STAGE_DEFAULT_PIXELS_PER_UNIT = 32;
export const STAGE_DEFAULT_CEL_CANVAS_PX = 128;
export const STAGE_DEFAULT_MOTION_BLUR_SAMPLES = 8;
const SPRITE_GRID = 16;
const DEPTH_TIE_EPS = 1e-6;

function hexRgb(hex: string): [number, number, number] {
  return [parseInt(hex.slice(0, 2), 16), parseInt(hex.slice(2, 4), 16), parseInt(hex.slice(4, 6), 16)];
}

function solidSource(hex: string, worldWidth: number, worldHeight: number): StageLayerSource {
  const [r, g, b] = hexRgb(hex);
  return { width: 1, height: 1, rgba: Uint8Array.of(r, g, b, 255), worldWidth, worldHeight, filter: 'nearest' };
}

/** Mirrored 16x16 voxel sprite seeded by SHA-256 of `spriteRef`, lit from the top. */
function spriteVoxelSource(spriteRef: string, pixelScale: number, pixelsPerUnit: number): StageLayerSource {
  const h = sha256(utf8(spriteRef));
  const base = [64 + (h[0] & 191), 64 + (h[1] & 191), 64 + (h[2] & 191)];
  const rgba = new Uint8Array(SPRITE_GRID * SPRITE_GRID * 4);
  const half = SPRITE_GRID / 2;
  for (let y = 0; y < SPRITE_GRID; y++) {
    const shade = 1 - (0.4 * y) / (SPRITE_GRID - 1);
    for (let x = 0; x < half; x++) {
      const bit = y * half + x;
      if (((h[4 + (bit >> 3)] >> (bit & 7)) & 1) === 0) continue;
      for (const px of [x, SPRITE_GRID - 1 - x]) {
        const o = (y * SPRITE_GRID + px) * 4;
        rgba[o] = Math.round(base[0] * shade);
        rgba[o + 1] = Math.round(base[1] * shade);
        rgba[o + 2] = Math.round(base[2] * shade);
        rgba[o + 3] = 255;
      }
    }
  }
  const world = (SPRITE_GRID * pixelScale) / pixelsPerUnit;
  return { width: SPRITE_GRID, height: SPRITE_GRID, rgba, worldWidth: world, worldHeight: world, filter: 'nearest' };
}

/** Film frame a cel held on `fps` (8-12) shows at `frame`. */
export function celHeldFrame(frame: number, fps: number): number {
  return Math.floor((Math.floor((Math.floor(frame) * fps) / 60) * 60) / fps);
}

/** Anti-aliased capsule strokes active at the held cel frame; points are canvas pixels. */
function celStrokeSource(layer: Extract<StageLayerSpec, { kind: 'cel_overlay' }>, frame: number, size: number, pixelsPerUnit: number): StageLayerSource | null {
  const strokes = layer.cel.strokes;
  if (layer.cel.mode !== 'strokes' || !strokes) return null;
  const held = celHeldFrame(frame, layer.cel.fps);
  const rgba = new Uint8Array(size * size * 4);
  for (const stroke of strokes) {
    if (held < stroke.fromFrame || held > stroke.toFrame) continue;
    const [r, g, b] = hexRgb(stroke.colorHex);
    const hw = stroke.widthPx / 2;
    const pts = stroke.points.length === 1 ? [stroke.points[0], stroke.points[0]] : stroke.points;
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = pts[i];
      const [bx, by] = pts[i + 1];
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - hw - 1));
      const x1 = Math.min(size - 1, Math.ceil(Math.max(ax, bx) + hw + 1));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by) - hw - 1));
      const y1 = Math.min(size - 1, Math.ceil(Math.max(ay, by) + hw + 1));
      const dx = bx - ax;
      const dy = by - ay;
      const len2 = dx * dx + dy * dy;
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const px = x + 0.5 - ax;
          const py = y + 0.5 - ay;
          let t = len2 > 0 ? (px * dx + py * dy) / len2 : 0;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
          const ex = px - t * dx;
          const ey = py - t * dy;
          const cover = hw + 0.5 - Math.sqrt(ex * ex + ey * ey);
          if (cover <= 0) continue;
          const a = Math.round((cover > 1 ? 1 : cover) * 255);
          const o = (y * size + x) * 4;
          if (a <= rgba[o + 3]) continue;
          rgba[o] = r;
          rgba[o + 1] = g;
          rgba[o + 2] = b;
          rgba[o + 3] = a;
        }
      }
    }
  }
  const world = size / pixelsPerUnit;
  return { width: size, height: size, rgba, worldWidth: world, worldHeight: world, filter: 'bilinear' };
}

/** Built-in deterministic rasterization for `solid_slab`, `sprite_voxel` and `cel_overlay` strokes. */
export function fallbackStageLayerSource(
  layer: StageLayerSpec,
  frame: number,
  pixelsPerUnit = STAGE_DEFAULT_PIXELS_PER_UNIT,
  celCanvasPx = STAGE_DEFAULT_CEL_CANVAS_PX,
): StageLayerSource | null {
  switch (layer.kind) {
    case 'solid_slab': return solidSource(layer.colorHex, layer.width, layer.height);
    case 'sprite_voxel': return spriteVoxelSource(layer.spriteRef, layer.pixelScale ?? 1, pixelsPerUnit);
    case 'cel_overlay': return celStrokeSource(layer, frame, celCanvasPx, pixelsPerUnit);
    default: return null;
  }
}

interface LayerPlan {
  layer: StageLayerSpec;
  index: number;
  source: StageLayerSource;
  worldW: number;
  worldH: number;
}

interface ClipVert { x: number; y: number; z: number; u: number; v: number }

/** Premultiplied, clamp-to-edge texture sample into `out[0..3]` (0..1). */
function sampleSource(src: StageLayerSource, u: number, v: number, out: Float64Array): void {
  const { width: w, height: h, rgba } = src;
  const fx = (u < 0 ? 0 : u > 1 ? 1 : u) * w - 0.5;
  const fy = (v < 0 ? 0 : v > 1 ? 1 : v) * h - 0.5;
  if (src.filter === 'nearest' || (w === 1 && h === 1)) {
    const x = Math.min(w - 1, Math.max(0, Math.round(fx)));
    const y = Math.min(h - 1, Math.max(0, Math.round(fy)));
    const o = (y * w + x) * 4;
    const a = rgba[o + 3] / 255;
    out[0] = (rgba[o] / 255) * a; out[1] = (rgba[o + 1] / 255) * a; out[2] = (rgba[o + 2] / 255) * a; out[3] = a;
    return;
  }
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const tx = fx - x0;
  const ty = fy - y0;
  out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0;
  for (let j = 0; j < 2; j++) {
    const y = Math.min(h - 1, Math.max(0, y0 + j));
    const wy = j === 0 ? 1 - ty : ty;
    for (let i = 0; i < 2; i++) {
      const x = Math.min(w - 1, Math.max(0, x0 + i));
      const wgt = wy * (i === 0 ? 1 - tx : tx);
      const o = (y * w + x) * 4;
      const a = (rgba[o + 3] / 255) * wgt;
      out[0] += (rgba[o] / 255) * a; out[1] += (rgba[o + 1] / 255) * a; out[2] += (rgba[o + 2] / 255) * a; out[3] += a;
    }
  }
}

/** Sutherland-Hodgman clip of a view-space polygon against `-z >= near`. */
function clipNear(poly: ClipVert[], near: number): ClipVert[] {
  const out: ClipVert[] = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const ina = -a.z >= near;
    const inb = -b.z >= near;
    if (ina) out.push(a);
    if (ina !== inb) {
      const t = (-near - a.z) / (b.z - a.z);
      out.push({
        x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: -near,
        u: a.u + (b.u - a.u) * t, v: a.v + (b.v - a.v) * t,
      });
    }
  }
  return out;
}

interface ProjectedOpticalBuffers {
  readonly normalRgba: Uint8Array;
  readonly depth?: Float32Array;
  readonly partIds?: Uint16Array;
}

/** Alpha-weighted bilinear normal + nearest covered depth/part sample for projected optical G-buffers. */
function sampleOptical(
  src: StageLayerSource, u: number, v: number, pix: number, dst: ProjectedOpticalBuffers,
): void {
  const { width: w, height: h, opticalNormalRgba: nrm, opticalDepth: dep, opticalPartIds: parts } = src;
  if (!nrm) return;
  const fx = (u < 0 ? 0 : u > 1 ? 1 : u) * w - 0.5;
  const fy = (v < 0 ? 0 : v > 1 ? 1 : v) * h - 0.5;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const tx = fx - x0;
  const ty = fy - y0;
  let nx = 0;
  let ny = 0;
  let nz = 0;
  let wSum = 0;
  let bestW = -1;
  let bestIdx = 0;
  for (let j = 0; j < 2; j++) {
    const y = Math.min(h - 1, Math.max(0, y0 + j));
    const wy = j === 0 ? 1 - ty : ty;
    for (let i = 0; i < 2; i++) {
      const x = Math.min(w - 1, Math.max(0, x0 + i));
      const wgt = wy * (i === 0 ? 1 - tx : tx);
      const idx = y * w + x;
      const o = idx * 4;
      const a = nrm[o + 3];
      if (a === 0) continue;
      const aw = wgt * (a / 255);
      nx += (nrm[o] / 127.5 - 1) * aw;
      ny += (nrm[o + 1] / 127.5 - 1) * aw;
      nz += (nrm[o + 2] / 127.5 - 1) * aw;
      wSum += aw;
      if (aw > bestW) { bestW = aw; bestIdx = idx; }
    }
  }
  const out = pix * 4;
  if (wSum > 0) {
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    nx /= len; ny /= len; nz /= len;
    dst.normalRgba[out] = to8(0.5 + 0.5 * nx);
    dst.normalRgba[out + 1] = to8(0.5 + 0.5 * ny);
    dst.normalRgba[out + 2] = to8(0.5 + 0.5 * nz);
    dst.normalRgba[out + 3] = 255;
    if (dst.depth && dep) dst.depth[pix] = dep[bestIdx];
    if (dst.partIds && parts) dst.partIds[pix] = parts[bestIdx];
  } else {
    const rx = Math.min(w - 1, Math.max(0, Math.round(fx)));
    const ry = Math.min(h - 1, Math.max(0, Math.round(fy)));
    const idx = ry * w + rx;
    const o = idx * 4;
    dst.normalRgba[out] = nrm[o];
    dst.normalRgba[out + 1] = nrm[o + 1];
    dst.normalRgba[out + 2] = nrm[o + 2];
    dst.normalRgba[out + 3] = nrm[o + 3];
    if (dst.depth && dep) dst.depth[pix] = dep[idx];
    if (dst.partIds && parts) dst.partIds[pix] = parts[idx];
  }
}

/**
 * Fill one layer quad into its fragment slice (premultiplied RGBA + view depth). The quad is
 * planar, so `1/w`, `u/w` and `v/w` are affine in screen space over the whole clipped polygon.
 */
function rasterizeQuad(
  plan: LayerPlan, world: number[], opacity: number, view: number[], projection: number[],
  near: number, far: number, W: number, H: number, color: Float32Array, depth: Float32Array, slot: number,
  optical?: ProjectedOpticalBuffers,
): void {
  const modelView = mat4Mul(view, world);
  const hw = plan.worldW / 2;
  const hh = plan.worldH / 2;
  const corners: [number, number, number, number][] = [[-hw, hh, 0, 0], [hw, hh, 1, 0], [hw, -hh, 1, 1], [-hw, -hh, 0, 1]];
  const poly = clipNear(corners.map(([x, y, u, v]) => {
    const p = mat4TransformPoint(modelView, [x, y, 0]);
    return { x: p[0], y: p[1], z: p[2], u, v };
  }), near);
  if (poly.length < 3) return;
  const sx: number[] = [];
  const sy: number[] = [];
  const iw: number[] = [];
  const uw: number[] = [];
  const vw: number[] = [];
  for (const p of poly) {
    const c = mat4TransformPoint(projection, [p.x, p.y, p.z]);
    const inv = 1 / c[3];
    sx.push(((c[0] * inv) * 0.5 + 0.5) * W);
    sy.push((0.5 - (c[1] * inv) * 0.5) * H);
    iw.push(inv);
    uw.push(p.u * inv);
    vw.push(p.v * inv);
  }
  const n = poly.length;
  let area = 0;
  let best = 0;
  let bi = 1;
  for (let i = 1; i + 1 < n; i++) {
    const a = (sx[i] - sx[0]) * (sy[i + 1] - sy[0]) - (sx[i + 1] - sx[0]) * (sy[i] - sy[0]);
    area += a;
    if (Math.abs(a) > best) { best = Math.abs(a); bi = i; }
  }
  if (best < 1e-12) return;
  const sign = area < 0 ? -1 : 1;
  const x0 = sx[0], y0 = sy[0];
  const dx1 = sx[bi] - x0, dy1 = sy[bi] - y0, dx2 = sx[bi + 1] - x0, dy2 = sy[bi + 1] - y0;
  const den = dx1 * dy2 - dx2 * dy1;
  const grad = (vals: number[]): [number, number, number] => {
    const d1 = vals[bi] - vals[0];
    const d2 = vals[bi + 1] - vals[0];
    return [vals[0], (d1 * dy2 - d2 * dy1) / den, (d2 * dx1 - d1 * dx2) / den];
  };
  const gW = grad(iw);
  const gU = grad(uw);
  const gV = grad(vw);
  const minX = Math.max(0, Math.floor(Math.min(...sx)));
  const maxX = Math.min(W - 1, Math.ceil(Math.max(...sx)));
  const minY = Math.max(0, Math.floor(Math.min(...sy)));
  const maxY = Math.min(H - 1, Math.ceil(Math.max(...sy)));
  const texel = new Float64Array(4);
  const P = W * H;
  for (let y = minY; y <= maxY; y++) {
    const py = y + 0.5;
    for (let x = minX; x <= maxX; x++) {
      const px = x + 0.5;
      let inside = true;
      for (let i = 0; i < n; i++) {
        const j = i + 1 === n ? 0 : i + 1;
        if (sign * ((sx[j] - sx[i]) * (py - sy[i]) - (sy[j] - sy[i]) * (px - sx[i])) < 0) { inside = false; break; }
      }
      if (!inside) continue;
      const ex = px - x0;
      const ey = py - y0;
      const inv = gW[0] + gW[1] * ex + gW[2] * ey;
      if (inv <= 0) continue;
      const d = 1 / inv;
      if (d > far) continue;
      const u = (gU[0] + gU[1] * ex + gU[2] * ey) / inv;
      const v = (gV[0] + gV[1] * ex + gV[2] * ey) / inv;
      sampleSource(plan.source, u, v, texel);
      const a = texel[3] * opacity;
      if (a <= 0) continue;
      const pix = y * W + x;
      const o = (slot * P + pix) * 4;
      color[o] = texel[0] * opacity;
      color[o + 1] = texel[1] * opacity;
      color[o + 2] = texel[2] * opacity;
      color[o + 3] = a;
      depth[slot * P + pix] = d;
      if (optical) sampleOptical(plan.source, u, v, pix, optical);
    }
  }
}

function layerActive(layer: StageLayerSpec, frame: number): boolean {
  return frame >= (layer.fromFrame ?? 0) && (layer.toFrame === undefined || frame <= layer.toFrame);
}

const to8 = (v: number): number => {
  const r = Math.round(v * 255);
  return r < 0 ? 0 : r > 255 ? 255 : r;
};

const luma709 = (r: number, g: number, b: number): number => 0.2126 * r + 0.7152 * g + 0.0722 * b;

/** Render one stage frame: composited RGBA, closest-depth buffer and per-layer channels. */
export function renderPerspectiveStageFrame(opts: PerspectiveStageFrameOptions): PerspectiveStageFrameResult {
  const { stage, camera, width: W, height: H } = opts;
  const frame = Math.floor(opts.frame);
  const ppu = opts.pixelsPerUnit ?? STAGE_DEFAULT_PIXELS_PER_UNIT;
  const celPx = opts.celCanvasPx ?? STAGE_DEFAULT_CEL_CANVAS_PX;
  const P = W * H;

  const plans: LayerPlan[] = [];
  const skippedLayerIds: string[] = [];
  stage.layers.forEach((layer, index) => {
    if (!layerActive(layer, frame)) return;
    const source = opts.provider?.sourceFor(layer, { frame, pixelsPerUnit: ppu }) ?? fallbackStageLayerSource(layer, frame, ppu, celPx);
    if (!source) { skippedLayerIds.push(layer.id); return; }
    plans.push({ layer, index, source, worldW: source.worldWidth ?? source.width / ppu, worldH: source.worldHeight ?? source.height / ppu });
  });
  const N = plans.length;

  const shutter = evalPerspectiveCamera(camera, frame).motionBlurShutter;
  const samples = shutter > 0 ? Math.max(1, Math.floor(opts.motionBlurSamples ?? STAGE_DEFAULT_MOTION_BLUR_SAMPLES)) : 1;
  const [bgR, bgG, bgB] = hexRgb(opts.backgroundHex ?? '000000').map((c) => c / 255);

  const color = new Float32Array(N * P * 4);
  const depth = new Float32Array(N * P);
  const layerAcc = new Float32Array(N * P * 4);
  const layerDepth = new Float32Array(N * P).fill(Infinity);
  const finalAcc = new Float64Array(P * 3);
  const depthBuffer = new Float32Array(P).fill(Infinity);
  const order = new Int32Array(N);
  const opticalBySlot: (ProjectedOpticalBuffers | undefined)[] = plans.map((plan) => (
    plan.source.opticalNormalRgba ? {
      normalRgba: new Uint8Array(P * 4),
      depth: plan.source.opticalDepth ? new Float32Array(P).fill(Infinity) : undefined,
      partIds: plan.source.opticalPartIds ? new Uint16Array(P) : undefined,
    } : undefined
  ));

  for (let s = 0; s < samples; s++) {
    const t = samples === 1 ? frame : frame + shutter * ((s + 0.5) / samples - 0.5);
    const cam = stageCameraFrame(camera, t, W / H);
    const nulls = evalNullRigs(stage.nullRigs, t);
    color.fill(0);
    depth.fill(Infinity);
    plans.forEach((plan, slot) => {
      const xf = resolveStageTransform(plan.layer.transform, t, nulls, cam);
      if (!xf.visible || xf.opacity <= 0) return;
      rasterizeQuad(
        plan, xf.world, xf.opacity, cam.view, cam.projection, cam.camera.near, cam.camera.far,
        W, H, color, depth, slot, s === 0 ? opticalBySlot[slot] : undefined,
      );
    });
    for (let pix = 0; pix < P; pix++) {
      let count = 0;
      for (let slot = 0; slot < N; slot++) {
        const o = (slot * P + pix) * 4;
        const a = color[o + 3];
        if (a <= 0) continue;
        layerAcc[o] += color[o]; layerAcc[o + 1] += color[o + 1]; layerAcc[o + 2] += color[o + 2]; layerAcc[o + 3] += a;
        const d = depth[slot * P + pix];
        if (d < layerDepth[slot * P + pix]) layerDepth[slot * P + pix] = d;
        if (d < depthBuffer[pix]) depthBuffer[pix] = d;
        // Insertion sort, back to front: farther first; near-equal depth -> lower zIndex, then array order first.
        let k = count++;
        while (k > 0 && behind(plans, slot, order[k - 1], d, depth[order[k - 1] * P + pix])) { order[k] = order[k - 1]; k--; }
        order[k] = slot;
      }
      let r = bgR, g = bgG, b = bgB;
      for (let k = 0; k < count; k++) {
        const o = (order[k] * P + pix) * 4;
        const keep = 1 - color[o + 3];
        r = color[o] + r * keep; g = color[o + 1] + g * keep; b = color[o + 2] + b * keep;
      }
      finalAcc[pix * 3] += r; finalAcc[pix * 3 + 1] += g; finalAcc[pix * 3 + 2] += b;
    }
  }

  const rgba = new Uint8Array(P * 4);
  for (let pix = 0; pix < P; pix++) {
    rgba[pix * 4] = to8(finalAcc[pix * 3] / samples);
    rgba[pix * 4 + 1] = to8(finalAcc[pix * 3 + 1] / samples);
    rgba[pix * 4 + 2] = to8(finalAcc[pix * 3 + 2] / samples);
    rgba[pix * 4 + 3] = 255;
  }

  const layerBuffers: Record<string, StageLayerBuffers> = {};
  const meanDepth: { id: string; d: number; z: number; i: number }[] = [];
  plans.forEach((plan, slot) => {
    const opt = opticalBySlot[slot];
    const buf: StageLayerBuffers = {
      rgba: new Uint8Array(P * 4), alpha: new Uint8Array(P), luma: new Uint8Array(P), depth: layerDepth.slice(slot * P, (slot + 1) * P),
      ...(opt ? { opticalNormalRgba: opt.normalRgba, opticalDepth: opt.depth, opticalPartIds: opt.partIds } : {}),
    };
    let sum = 0;
    let covered = 0;
    for (let pix = 0; pix < P; pix++) {
      const o = (slot * P + pix) * 4;
      const a = layerAcc[o + 3] / samples;
      if (a <= 0) continue;
      const r = layerAcc[o] / samples, g = layerAcc[o + 1] / samples, b = layerAcc[o + 2] / samples;
      buf.rgba[pix * 4] = to8(r / a); buf.rgba[pix * 4 + 1] = to8(g / a); buf.rgba[pix * 4 + 2] = to8(b / a);
      buf.rgba[pix * 4 + 3] = to8(a);
      buf.alpha[pix] = to8(a);
      buf.luma[pix] = to8(luma709(r, g, b));
      sum += buf.depth[pix];
      covered++;
    }
    layerBuffers[plan.layer.id] = buf;
    if (covered > 0) meanDepth.push({ id: plan.layer.id, d: sum / covered, z: plan.layer.zIndex, i: plan.index });
  });
  meanDepth.sort((a, b) => (Math.abs(a.d - b.d) > DEPTH_TIE_EPS * Math.max(a.d, b.d) ? b.d - a.d : a.z - b.z || a.i - b.i));

  return { width: W, height: H, rgba, depthBuffer, layerBuffers, layerOrder: meanDepth.map(({ id }) => id), skippedLayerIds, samples };
}

/** True when fragment `a` (depth `da`) must be drawn before fragment `b` (depth `db`). */
function behind(plans: LayerPlan[], a: number, b: number, da: number, db: number): boolean {
  if (Math.abs(da - db) > DEPTH_TIE_EPS * Math.max(da, db)) return da > db;
  const za = plans[a].layer.zIndex;
  const zb = plans[b].layer.zIndex;
  return za !== zb ? za < zb : plans[a].index < plans[b].index;
}

/** Fixed false-color palette for the Active Layers panel (index = back-to-front order). */
export const STAGE_PROOF_LAYER_PALETTE: readonly (readonly [number, number, number])[] = [
  [230, 57, 70], [42, 157, 143], [233, 196, 106], [69, 123, 157], [244, 162, 97], [168, 218, 220], [131, 56, 236], [255, 0, 110],
];

export interface StageProcessProofPlate {
  width: number;
  height: number;
  rgba: Uint8Array;
  frame: PerspectiveStageFrameResult;
}

/**
 * Deterministic 2x2 process proof plate: Raw/Plate (back-most layer over the background) |
 * Depth & Parallax (near bright, far dark) / Active Layers (front-most layer false color) |
 * Final Perspective Composite. Pass an existing `frame` result to skip re-rendering.
 */
export function renderProcessProof4Panel(
  opts: PerspectiveStageFrameOptions,
  frame: PerspectiveStageFrameResult = renderPerspectiveStageFrame(opts),
): StageProcessProofPlate {
  const { width: W, height: H } = frame;
  const P = W * H;
  const out = new Uint8Array(P * 16);
  const [bgR, bgG, bgB] = hexRgb(opts.backgroundHex ?? '000000');
  const put = (panel: number, pix: number, r: number, g: number, b: number) => {
    const x = (pix % W) + (panel & 1) * W;
    const y = Math.floor(pix / W) + (panel >> 1) * H;
    const o = (y * 2 * W + x) * 4;
    out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = 255;
  };

  let dMin = Infinity;
  let dMax = -Infinity;
  for (let pix = 0; pix < P; pix++) {
    const d = frame.depthBuffer[pix];
    if (d === Infinity) continue;
    if (d < dMin) dMin = d;
    if (d > dMax) dMax = d;
  }
  const span = dMax > dMin ? dMax - dMin : 1;
  const plate = frame.layerOrder.length > 0 ? frame.layerBuffers[frame.layerOrder[0]] : undefined;
  const ordered = frame.layerOrder.map((id) => frame.layerBuffers[id]);

  for (let pix = 0; pix < P; pix++) {
    if (plate) {
      const a = plate.alpha[pix] / 255;
      put(0, pix,
        Math.round(plate.rgba[pix * 4] * a + bgR * (1 - a)),
        Math.round(plate.rgba[pix * 4 + 1] * a + bgG * (1 - a)),
        Math.round(plate.rgba[pix * 4 + 2] * a + bgB * (1 - a)));
    } else put(0, pix, bgR, bgG, bgB);

    const d = frame.depthBuffer[pix];
    const v = d === Infinity ? 0 : Math.round(48 + 207 * (1 - (d - dMin) / span));
    put(1, pix, v, v, v);

    let front = -1;
    let frontDepth = Infinity;
    for (let k = 0; k < ordered.length; k++) {
      if (ordered[k].alpha[pix] > 0 && ordered[k].depth[pix] <= frontDepth) { front = k; frontDepth = ordered[k].depth[pix]; }
    }
    if (front >= 0) {
      const [r, g, b] = STAGE_PROOF_LAYER_PALETTE[front % STAGE_PROOF_LAYER_PALETTE.length];
      const a = ordered[front].alpha[pix] / 255;
      put(2, pix, Math.round(r * a + 16 * (1 - a)), Math.round(g * a + 16 * (1 - a)), Math.round(b * a + 16 * (1 - a)));
    } else put(2, pix, 16, 16, 16);

    put(3, pix, frame.rgba[pix * 4], frame.rgba[pix * 4 + 1], frame.rgba[pix * 4 + 2]);
  }
  return { width: W * 2, height: H * 2, rgba: out, frame };
}

/**
 * Deterministic Multi-Pass Spatial Portal & FIFO Echo-Trail Compositor (`PortalCompositorEngine`).
 *
 * Every frame: one two-sided turntable G-buffer, a full-canvas base pass, then each portal layer stamps its
 * echo trail (oldest first) and its live window on top. An echo `k` is the layer's window at historical frame
 * `f_k = max(0, f - k * frameStep)`: `snapshot` trails replay the client pixels that window revealed at `f_k`
 * (cached per frame in a 32-entry LRU of crops), `live_stencil` trails re-sample the current frame's pass
 * through the historical rect. Crops are pure functions of `(frame, layer)`, so a cold jump to frame N is
 * byte-identical to sequential 0..N playback. Pure TS, no Node/DOM imports, detMath only.
 */
import {
  DEG2RAD,
  TAU,
  assertValid,
  cos,
  drawVectorTextRgba,
  evalPortalRectAt,
  hexToRgbTuple,
  measureVectorTextWidth,
  normalizeHex6,
  sin,
  PortalCompositorDoc,
  type Image,
  type PortalExternalInput,
  type PortalWindowLayerSpec,
} from '@sakugra/contracts';
import { buildCartridgeSurfaceField, type CartridgeSurfaceField } from './cartridgeBridge.ts';
import { rasterizeMeshTwoSidedGbuffer, shadeGbufferWithOverride, type MeshGeometryBuffers, type TwoSidedMeshGbuffer } from './xrayAndOverrides.ts';

type Rgb = readonly [number, number, number];
interface Rect { x: number; y: number; w: number; h: number }
/** Client pixels a layer revealed at one frame (clipped to the canvas). */
interface Crop { readonly x: number; readonly y: number; readonly w: number; readonly h: number; readonly rgba: Uint8Array }

export interface PortalCompositorInput {
  readonly doc: PortalCompositorDoc;
  readonly mesh: MeshGeometryBuffers;
  readonly ext?: PortalExternalInput;
  /** LRU frame-crop cache size (default 32). */
  readonly maxCacheEntries?: number;
}

const TITLE_FILL: Rgb = [0xf4, 0xf6, 0xfc];
const TITLE_BORDER: Rgb = [0x1c, 0x25, 0x40];
const TITLE_TEXT: Rgb = [0x14, 0x19, 0x26];
const DOT_MUTED: Rgb = [0xb4, 0xbd, 0xd2];
const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const lumaOf = (c: Rgb): number => (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255;

export class PortalCompositorEngine {
  readonly doc: PortalCompositorDoc;
  readonly mesh: MeshGeometryBuffers;
  readonly width: number;
  readonly height: number;
  readonly totalFrames: number;
  /** Layers that render: visible, and soloed ones only when any layer is soloed. */
  readonly activeLayers: readonly PortalWindowLayerSpec[];
  ext: PortalExternalInput | undefined;
  private readonly maxEntries: number;
  private readonly cache = new Map<number, Map<string, Crop>>();
  private geom: { f: number; gbuf: TwoSidedMeshGbuffer; field: CartridgeSurfaceField } | null = null;
  /** Diagnostics: number of mesh rasterizations so far. */
  rasterCount = 0;

  constructor(input: PortalCompositorInput) {
    assertValid(PortalCompositorDoc, input.doc, 'PortalCompositorDoc');
    this.doc = input.doc;
    this.mesh = input.mesh;
    this.ext = input.ext;
    this.width = input.doc.width;
    this.height = input.doc.height;
    this.totalFrames = Math.max(1, Math.round(input.doc.durationSec * input.doc.fps));
    this.maxEntries = Math.max(1, input.maxCacheEntries ?? 32);
    const visible = input.doc.portals.filter((p) => p.visible !== false);
    const solo = visible.filter((p) => p.solo === true);
    this.activeLayers = solo.length > 0 ? solo : visible;
  }

  /** Light direction from the doc's azimuth / elevation (x right, y up, z toward viewer). */
  private lightDir(): [number, number, number] {
    const az = (this.doc.mesh.lightAzDeg ?? -38) * DEG2RAD;
    const el = (this.doc.mesh.lightElDeg ?? 36) * DEG2RAD;
    return [cos(el) * sin(az), sin(el), cos(el) * cos(az)];
  }

  private geometry(f: number): { gbuf: TwoSidedMeshGbuffer; field: CartridgeSurfaceField } {
    if (this.geom && this.geom.f === f) return this.geom;
    const m = this.doc.mesh;
    const yaw = (m.yawOffsetDeg ?? 0) * DEG2RAD + TAU * (m.turntableTurnsPerLoop ?? 1) * (f / this.totalFrames);
    const lightDir = this.lightDir();
    const gbuf = rasterizeMeshTwoSidedGbuffer(this.mesh, this.width, this.height, {
      yawRad: yaw, pitchRad: (m.pitchDeg ?? 8) * DEG2RAD, zoom: m.cameraZoom ?? 1, lightDir,
    });
    this.rasterCount++;
    const field = buildCartridgeSurfaceField(gbuf, { lightDir, field: this.geom?.field });
    this.geom = { f, gbuf, field };
    return this.geom;
  }

  private layerPass(f: number, layer: PortalWindowLayerSpec): Uint8Array {
    const { gbuf, field } = this.geometry(f);
    return shadeGbufferWithOverride(gbuf, layer.cartridgeId, layer.styleOverride, { field, lightDir: this.lightDir() }).rgba;
  }

  private rectAt(layer: PortalWindowLayerSpec, f: number): Rect {
    return evalPortalRectAt(layer, f / this.doc.fps, this.doc.durationSec, this.width, this.height, this.ext);
  }

  private titleH(): number {
    return Math.max(18, Math.round(this.width * 0.038));
  }

  /** Content area of a window card (canvas coords, unclipped). */
  private clientRect(layer: PortalWindowLayerSpec, r: Rect): Rect {
    if (layer.shape === 'os_window' && layer.showTitlebar !== false) {
      const t = Math.min(this.titleH(), r.h - 1);
      return { x: r.x, y: r.y + t, w: r.w, h: r.h - t };
    }
    if (layer.shape === 'split') {
      const cx = r.x + (r.w >> 1);
      return { x: cx, y: 0, w: this.width - cx, h: this.height };
    }
    return r;
  }

  private cropFrom(pass: Uint8Array, c: Rect): Crop {
    const x0 = Math.max(0, c.x), y0 = Math.max(0, c.y);
    const x1 = Math.min(this.width, c.x + c.w), y1 = Math.min(this.height, c.y + c.h);
    const w = Math.max(0, x1 - x0), h = Math.max(0, y1 - y0);
    const rgba = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      const src = ((y0 + y) * this.width + x0) * 4;
      rgba.set(pass.subarray(src, src + w * 4), y * w * 4);
    }
    return { x: x0, y: y0, w, h, rgba };
  }

  /** Crops of every active layer at frame `f` (LRU-cached); `passes` reuses already shaded current-frame passes. */
  private crops(f: number, passes?: Map<string, Uint8Array>): Map<string, Crop> {
    const hit = this.cache.get(f);
    if (hit) {
      this.cache.delete(f);
      this.cache.set(f, hit);
      return hit;
    }
    const out = new Map<string, Crop>();
    for (const layer of this.activeLayers) {
      const pass = passes?.get(layer.id) ?? this.layerPass(f, layer);
      out.set(layer.id, this.cropFrom(pass, this.clientRect(layer, this.rectAt(layer, f))));
    }
    this.cache.set(f, out);
    while (this.cache.size > this.maxEntries) this.cache.delete(this.cache.keys().next().value as number);
    return out;
  }

  /** Cached frame indices, least recently used first. */
  cachedFrames(): number[] {
    return [...this.cache.keys()];
  }

  renderFrame(frameIndex: number): Image {
    if (!Number.isInteger(frameIndex) || frameIndex < 0 || frameIndex >= this.totalFrames) {
      throw new Error(`renderFrame: frameIndex ${frameIndex} outside 0..${this.totalFrames - 1}`);
    }
    const f = frameIndex;
    const W = this.width, H = this.height;
    const { gbuf, field } = this.geometry(f);
    const canvas = shadeGbufferWithOverride(gbuf, this.doc.baseCartridgeId, this.doc.baseStyleOverride, { field, lightDir: this.lightDir() }).rgba;
    // Current-frame passes: shaded once, shared by the live window crop and every live_stencil echo.
    const passes = new Map<string, Uint8Array>();
    const needsPass = (l: PortalWindowLayerSpec): boolean => !this.cache.has(f) || (l.trail.mode === 'live_stencil' && l.trail.echoCount > 0);
    for (const layer of this.activeLayers) if (needsPass(layer)) passes.set(layer.id, this.layerPass(f, layer));
    const current = this.crops(f, passes);
    for (const layer of this.activeLayers) {
      const step = layer.trail.frameStep;
      for (let k = layer.trail.echoCount; k >= 0; k--) {
        const fk = Math.max(0, f - k * step);
        const rect = this.rectAt(layer, fk);
        const client = this.clientRect(layer, rect);
        let crop: Crop | undefined;
        if (k === 0) crop = current.get(layer.id);
        else if (layer.trail.mode === 'live_stencil') crop = this.cropFrom(passes.get(layer.id)!, client);
        else crop = this.crops(fk).get(layer.id);
        this.stampCard(canvas, layer, rect, client, crop!, fk);
      }
    }
    return { width: W, height: H, rgba: canvas };
  }

  private stampCard(canvas: Uint8Array, layer: PortalWindowLayerSpec, rect: Rect, client: Rect, crop: Crop, fk: number): void {
    const ov = layer.styleOverride;
    const accent = hexToRgbTuple(normalizeHex6(ov?.accentHex, '0028ff'));
    const bg = hexToRgbTuple(normalizeHex6(ov?.bgHex, '05070d'));
    const hud: Rgb = lumaOf(bg) > 0.5 ? [0x14, 0x19, 0x26] : [0xf0, 0xf4, 0xff];
    const shadow = layer.trail.shadowOpacity ?? 0.35;
    if (layer.shape !== 'split' && shadow > 0) this.dropShadow(canvas, layer.shape === 'circle' ? null : rect, rect, shadow);
    this.blitCrop(canvas, crop, layer.shape === 'circle' ? rect : null);
    if (layer.shape === 'os_window') {
      if (layer.showTitlebar !== false) this.titlebar(canvas, layer, rect, accent, fk);
      this.strokeRect(canvas, rect, TITLE_BORDER);
    } else if (layer.shape === 'rect') this.strokeRect(canvas, rect, hud);
    else if (layer.shape === 'circle') this.ring(canvas, rect, hud);
    else this.fillRect(canvas, { x: client.x, y: 0, w: 1, h: this.height }, hud, 1);
    if (layer.shape !== 'circle' && layer.shape !== 'split' && layer.showCornerReticles !== false) this.reticles(canvas, client, hud);
    if (layer.showCoordsHud !== false) {
      const label = `x${rect.x} y${rect.y} . ${layer.hudTag}`;
      const rawCap = Math.max(5, Math.round(this.titleH() * 0.34));
      const avail = Math.max(24, client.w - 22);
      const mw = measureVectorTextWidth(label, { capHeightPx: rawCap });
      const cap = mw > avail ? Math.max(4, Math.floor((rawCap * avail) / mw)) : rawCap;
      if (layer.shape === 'circle') {
        const r = Math.min(rect.w, rect.h) >> 1;
        this.text(canvas, rect.x + (rect.w >> 1) - r + 4, rect.y + (rect.h >> 1) + r + 4, label, hud, cap);
      } else if (layer.shape === 'split') this.text(canvas, client.x + 8, 8, label, hud, cap);
      else this.text(canvas, client.x + 10, client.y + client.h - 8 - cap - 2, label, hud, cap, client.x + client.w - 8);
    }
  }

  private blend(canvas: Uint8Array, x: number, y: number, c: Rgb, a: number): void {
    if (x < 0 || y < 0 || x >= this.width || y >= this.height || a <= 0) return;
    const o = (y * this.width + x) * 4;
    const t = a > 1 ? 1 : a;
    canvas[o] = Math.round(canvas[o] + (c[0] - canvas[o]) * t);
    canvas[o + 1] = Math.round(canvas[o + 1] + (c[1] - canvas[o + 1]) * t);
    canvas[o + 2] = Math.round(canvas[o + 2] + (c[2] - canvas[o + 2]) * t);
    canvas[o + 3] = 255;
  }

  private fillRect(canvas: Uint8Array, r: Rect, c: Rgb, a: number): void {
    const x0 = Math.max(0, r.x), y0 = Math.max(0, r.y), x1 = Math.min(this.width, r.x + r.w), y1 = Math.min(this.height, r.y + r.h);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) this.blend(canvas, x, y, c, a);
  }

  private strokeRect(canvas: Uint8Array, r: Rect, c: Rgb): void {
    this.fillRect(canvas, { x: r.x, y: r.y, w: r.w, h: 1 }, c, 1);
    this.fillRect(canvas, { x: r.x, y: r.y + r.h - 1, w: r.w, h: 1 }, c, 1);
    this.fillRect(canvas, { x: r.x, y: r.y, w: 1, h: r.h }, c, 1);
    this.fillRect(canvas, { x: r.x + r.w - 1, y: r.y, w: 1, h: r.h }, c, 1);
  }

  /** Soft 4px-offset darken behind a card (rect) or iris (circle when `box` is null); the card overwrites its own area. */
  private dropShadow(canvas: Uint8Array, box: Rect | null, r: Rect, opacity: number): void {
    const off = 4, soft = 3;
    const sx0 = r.x + off, sy0 = r.y + off, sx1 = r.x + r.w + off, sy1 = r.y + r.h + off;
    const cx = r.x + r.w * 0.5 + off, cy = r.y + r.h * 0.5 + off, rad = Math.min(r.w, r.h) >> 1;
    const black: Rgb = [0, 0, 0];
    for (let y = Math.max(0, sy0 - soft); y < Math.min(this.height, sy1 + soft); y++) {
      for (let x = Math.max(0, sx0 - soft); x < Math.min(this.width, sx1 + soft); x++) {
        let inset: number;
        if (box) {
          if (x >= box.x && x < box.x + box.w && y >= box.y && y < box.y + box.h) continue;
          inset = Math.min(x + 0.5 - sx0, sx1 - x - 0.5, y + 0.5 - sy0, sy1 - y - 0.5);
        } else {
          const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
          inset = rad - Math.sqrt(dx * dx + dy * dy);
        }
        this.blend(canvas, x, y, black, opacity * clamp01((inset + soft) / (2 * soft)));
      }
    }
  }

  /** Copy crop pixels; `iris` masks to the inscribed circle of that rect. */
  private blitCrop(canvas: Uint8Array, c: Crop, iris: Rect | null): void {
    const W = this.width;
    const cx = iris ? iris.x + iris.w * 0.5 : 0, cy = iris ? iris.y + iris.h * 0.5 : 0;
    const r = iris ? Math.min(iris.w, iris.h) * 0.5 : 0;
    for (let y = 0; y < c.h; y++) {
      if (!iris) {
        canvas.set(c.rgba.subarray(y * c.w * 4, (y + 1) * c.w * 4), ((c.y + y) * W + c.x) * 4);
        continue;
      }
      for (let x = 0; x < c.w; x++) {
        const dx = c.x + x + 0.5 - cx, dy = c.y + y + 0.5 - cy;
        if (dx * dx + dy * dy > r * r) continue;
        const s = (y * c.w + x) * 4, o = ((c.y + y) * W + c.x + x) * 4;
        canvas[o] = c.rgba[s];
        canvas[o + 1] = c.rgba[s + 1];
        canvas[o + 2] = c.rgba[s + 2];
        canvas[o + 3] = 255;
      }
    }
  }

  private titlebar(canvas: Uint8Array, layer: PortalWindowLayerSpec, r: Rect, accent: Rgb, fk: number): void {
    const tH = Math.min(this.titleH(), r.h - 1);
    this.fillRect(canvas, { x: r.x, y: r.y, w: r.w, h: tH }, TITLE_FILL, 1);
    this.fillRect(canvas, { x: r.x, y: r.y + tH - 1, w: r.w, h: 1 }, TITLE_BORDER, 1);
    const dr = Math.max(2, Math.round(tH * 0.18));
    const cy = r.y + tH * 0.5;
    let x = r.x + 6 + dr;
    for (let i = 0; i < 3; i++, x += dr * 2 + 4) {
      const col = i === 0 ? accent : DOT_MUTED;
      for (let py = Math.floor(cy - dr - 1); py <= Math.ceil(cy + dr + 1); py++) {
        for (let px = x - dr - 1; px <= x + dr + 1; px++) {
          const dx = px + 0.5 - x, dy = py + 0.5 - cy;
          this.blend(canvas, px, py, col, clamp01(dr + 0.5 - Math.sqrt(dx * dx + dy * dy)));
        }
      }
    }
    const spawn = (layer.trail.baseSpawnNumber ?? 7200) + fk;
    const title = `${layer.title}${layer.showFrameId !== false ? ` - #${spawn}` : ''}`;
    const tx = x - dr + 4;
    const avail = Math.max(20, r.x + r.w - 6 - tx);
    const rawCap = Math.max(5, Math.round(tH * 0.4));
    const mw = measureVectorTextWidth(title, { capHeightPx: rawCap });
    const cap = mw > avail ? Math.max(4, Math.floor((rawCap * avail) / mw)) : rawCap;
    this.text(canvas, tx, r.y + ((tH - cap) >> 1), title, TITLE_TEXT, cap, r.x + r.w - 4);
  }

  private reticles(canvas: Uint8Array, c: Rect, ink: Rgb): void {
    const arm = 10, ins = 6;
    const x0 = c.x + ins, y0 = c.y + ins, x1 = c.x + c.w - 1 - ins, y1 = c.y + c.h - 1 - ins;
    if (x1 - x0 < arm * 2 || y1 - y0 < arm * 2) return;
    for (const [px, py, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]] as const) {
      for (let i = 0; i < arm; i++) {
        this.blend(canvas, px + i * sx, py, ink, 1);
        this.blend(canvas, px, py + i * sy, ink, 1);
      }
    }
  }

  private ring(canvas: Uint8Array, r: Rect, ink: Rgb): void {
    const cx = r.x + r.w * 0.5, cy = r.y + r.h * 0.5, rad = Math.min(r.w, r.h) * 0.5;
    for (let y = Math.floor(cy - rad - 2); y <= Math.ceil(cy + rad + 2); y++) {
      for (let x = Math.floor(cx - rad - 2); x <= Math.ceil(cx + rad + 2); x++) {
        const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
        this.blend(canvas, x, y, ink, clamp01(1.25 - Math.abs(Math.sqrt(dx * dx + dy * dy) - rad + 0.75)));
      }
    }
    // Crosshair ticks pointing inward at N / E / S / W.
    const t = 6, ix = Math.floor(cx), iy = Math.floor(cy), ir = Math.floor(rad) - 2;
    for (let i = 0; i < t; i++) {
      this.blend(canvas, ix, iy - ir + i, ink, 1);
      this.blend(canvas, ix, iy + ir - i, ink, 1);
      this.blend(canvas, ix - ir + i, iy, ink, 1);
      this.blend(canvas, ix + ir - i, iy, ink, 1);
    }
  }

  /** Vector text clipped to `[.., maxX)` (titles never spill past their card). */
  private text(canvas: Uint8Array, x: number, y: number, s: string, c: Rgb, cap: number, maxX?: number): void {
    if (maxX === undefined) {
      drawVectorTextRgba(canvas, this.width, this.height, x, y, s, c, { capHeightPx: cap });
      return;
    }
    const clipW = Math.max(0, Math.min(this.width, maxX));
    if (clipW <= x) return;
    // Draw into a clipped view: rows keep the canvas stride, so render into a narrower scratch then copy back.
    const y0 = Math.max(0, Math.floor(y - cap)), y1 = Math.min(this.height, Math.ceil(y + cap * 2.4));
    const rows = y1 - y0;
    if (rows <= 0) return;
    const tmp = new Uint8Array(clipW * rows * 4);
    for (let r = 0; r < rows; r++) tmp.set(canvas.subarray(((y0 + r) * this.width) * 4, ((y0 + r) * this.width + clipW) * 4), r * clipW * 4);
    drawVectorTextRgba(tmp, clipW, rows, x, y - y0, s, c, { capHeightPx: cap });
    for (let r = 0; r < rows; r++) canvas.set(tmp.subarray(r * clipW * 4, (r + 1) * clipW * 4), ((y0 + r) * this.width) * 4);
  }
}

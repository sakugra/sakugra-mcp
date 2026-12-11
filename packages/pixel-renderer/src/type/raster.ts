import { clamp01, sdCircle, sdSegment } from '@sakugra/contracts';

export type Rgb = readonly [number, number, number];

export const RAG = [247, 243, 234] as const;
export const INK = [20, 19, 17] as const;
export const VERMILION = [214, 54, 31] as const;
export const COBALT = [30, 63, 115] as const;

export interface PixelRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface RgbaSurface {
  rgba: Uint8Array;
  width: number;
  height: number;
}

export function rgbFromHex(hex: string | undefined, fallback: Rgb): Rgb {
  if (hex === undefined || !/^#?[\da-fA-F]{6}$/.test(hex)) return fallback;
  const rgb = Number.parseInt(hex.replace(/^#/, ''), 16);
  return [rgb >>> 16, (rgb >>> 8) & 255, rgb & 255];
}

/** Source over on straight RGBA8. Empty pixels retain transparent black. */
export function blendPixel(rgba: Uint8Array, offset: number, color: Rgb, coverage: number): void {
  const src = Math.round(clamp01(coverage) * 255);
  if (src === 0) return;
  const dst = rgba[offset + 3] * (255 - src) / 255;
  const alpha = src + dst;
  rgba[offset] = Math.round((color[0] * src + rgba[offset] * dst) / alpha);
  rgba[offset + 1] = Math.round((color[1] * src + rgba[offset + 1] * dst) / alpha);
  rgba[offset + 2] = Math.round((color[2] * src + rgba[offset + 2] * dst) / alpha);
  rgba[offset + 3] = Math.round(alpha);
}

/** Rectangles snap to pixel edges so rules and barcode modules stay crisp. */
export function fillRect(
  { rgba, width, height }: RgbaSurface,
  left: number, top: number, right: number, bottom: number,
  color: Rgb, opacity = 1,
): void {
  const x0 = Math.max(0, Math.round(left));
  const x1 = Math.min(width, Math.round(right));
  const y0 = Math.max(0, Math.round(top));
  const y1 = Math.min(height, Math.round(bottom));
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) blendPixel(rgba, (y * width + x) * 4, color, opacity);
  }
}

function paintDistance(
  { rgba, width, height }: RgbaSurface, bounds: PixelRect, color: Rgb,
  distance: (x: number, y: number) => number, opacity: number, feather: number,
): void {
  const x0 = Math.max(0, Math.floor(bounds.left - feather));
  const y0 = Math.max(0, Math.floor(bounds.top - feather));
  const x1 = Math.min(width, Math.ceil(bounds.right + feather));
  const y1 = Math.min(height, Math.ceil(bounds.bottom + feather));
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const coverage = clamp01(0.5 - distance(x + 0.5, y + 0.5) / feather);
      blendPixel(rgba, (y * width + x) * 4, color, coverage * opacity);
    }
  }
}

export function strokeLine(
  surface: RgbaSurface, ax: number, ay: number, bx: number, by: number,
  thickness: number, color: Rgb, opacity = 1, feather = 1,
): void {
  const radius = thickness / 2;
  paintDistance(surface, {
    left: Math.min(ax, bx) - radius, top: Math.min(ay, by) - radius,
    right: Math.max(ax, bx) + radius, bottom: Math.max(ay, by) + radius,
  }, color, (x, y) => sdSegment(x, y, ax, ay, bx, by) - radius, opacity, feather);
}

export function strokeRing(
  surface: RgbaSurface, x: number, y: number, radius: number, thickness: number, color: Rgb,
): void {
  const extent = radius + thickness / 2;
  paintDistance(surface, {
    left: x - extent, top: y - extent, right: x + extent, bottom: y + extent,
  }, color, (px, py) => Math.abs(sdCircle(px, py, x, y, radius)) - thickness / 2, 1, 1);
}

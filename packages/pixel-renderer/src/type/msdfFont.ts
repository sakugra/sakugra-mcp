import { clamp01 } from '@sakugra/contracts';
import { glyphPath, type GlyphPath } from './glyphPaths.ts';
import { blendPixel, INK, rgbFromHex, type PixelRect, type Rgb, type RgbaSurface } from './raster.ts';

const FACES = {
  grotesk_display: { width: 1, radius: 0.69, spacing: 0.15, cell: 0 },
  editorial_mono: { width: 0.86, radius: 0.57, spacing: 0, cell: 9.3 },
  condensed_poster: { width: 0.63, radius: 0.86, spacing: 0.22, cell: 0 },
};

const WEIGHTS = { light: 0.72, regular: 1, bold: 1.32 };
const KERNING: Readonly<Record<string, number>> = {
  AV: -0.95, AW: -0.75, AY: -0.95, AT: -0.74, FA: -0.63, LT: -0.86, LY: -0.85,
  PA: -0.74, TA: -0.8, Ta: -0.8, Te: -0.8, To: -0.83, Tr: -0.48, Ty: -0.66,
  VA: -0.95, Va: -0.63, Vo: -0.63, WA: -0.75, Wo: -0.55, YA: -0.95,
  Ya: -0.71, Yo: -0.78, 'T.': -0.95, 'V.': -0.9, 'Y.': -0.9,
};

export type DeterministicFontFace = keyof typeof FACES;
export type DeterministicFontWeight = keyof typeof WEIGHTS;

export interface DeterministicTextStyle {
  /** Cap height in pixels at scaleY 1. */
  sizePx: number;
  face?: DeterministicFontFace;
  weight?: DeterministicFontWeight;
  /** Extra spacing in pixels before horizontal scaling. */
  trackingPx?: number;
  kerning?: boolean;
  scaleX?: number;
  scaleY?: number;
}

export interface DeterministicTextOptions extends DeterministicTextStyle {
  /** Block anchor, measured from the top edge. */
  x?: number;
  y?: number;
  align?: 'left' | 'center' | 'right';
  colorHex?: string;
  opacity?: number;
}

export interface TextMetrics {
  width: number;
  height: number;
}

interface PlacedGlyph {
  char: string;
  path: GlyphPath | undefined;
  left: number;
  top: number;
  advance: number;
  x: number;
  y: number;
  sx: number;
  sy: number;
  radius: number;
}

interface LineLayout {
  glyphs: PlacedGlyph[];
  endX: number;
  top: number;
}

export function resolveFontFace(fontRef: string | undefined): DeterministicFontFace | undefined {
  return fontRef !== undefined && Object.hasOwn(FACES, fontRef) ? fontRef as DeterministicFontFace : undefined;
}

export function layoutText(text: string, options: DeterministicTextOptions) {
  const { sizePx, align = 'left', x = 0, y = 0 } = options;
  const face = FACES[options.face ?? 'grotesk_display'];
  const radius = face.radius * WEIGHTS[options.weight ?? 'regular'];
  const scaleX = options.scaleX ?? 1;
  const scaleY = options.scaleY ?? 1;
  const unitX = sizePx * scaleX / 10;
  const sy = sizePx * scaleY / 10;
  const sx = unitX * face.width;
  if (!text || !Number.isFinite(sx) || !Number.isFinite(sy) || sx <= 0 || sy <= 0) {
    return { width: 0, height: 0, lines: [], glyphs: [], capHeight: 0, cellWidth: 0 };
  }

  const track = (options.trackingPx ?? face.spacing * sizePx / 10) * scaleX;
  const kern = options.kerning !== false && face.cell === 0;
  const lines: LineLayout[] = [];
  let width = 0;
  for (const line of text.split(/\r\n|\r|\n/)) {
    const glyphs: PlacedGlyph[] = [];
    const top = y + lines.length * 15.2 * sy;
    let cursor = 0;
    let endX = 0;
    let previous = '';
    for (const char of line) {
      const path = glyphPath(char);
      const inkWidth = path ? (path.maxX - path.minX + 2 * radius) * sx : 0;
      const natural = path ? inkWidth + 1.04 * sx : 3.65 * unitX;
      const advance = char === '\t'
        ? (face.cell ? face.cell * unitX : natural) * 4
        : (face.cell ? face.cell * unitX : natural);
      if (previous) {
        const pair = kern ? (KERNING[previous + char] ?? 0) * sx : 0;
        cursor += Math.max(0, glyphs[glyphs.length - 1].advance + track + pair);
      }
      endX = Math.max(endX, cursor + advance);
      const bearing = path ? (advance - inkWidth) / 2 - (path.minX - radius) * sx : 0;
      glyphs.push({ char, path, left: cursor, top, advance, x: cursor + bearing, y: top + radius * sy, sx, sy, radius });
      previous = char;
    }
    width = Math.max(width, endX);
    const origin = x - (align === 'center' ? endX / 2 : align === 'right' ? endX : 0);
    for (const glyph of glyphs) {
      glyph.left += origin;
      glyph.x += origin;
    }
    lines.push({ glyphs, endX: origin + endX, top });
  }
  return {
    width, height: ((lines.length - 1) * 15.2 + 13 + 2 * radius) * sy,
    lines, glyphs: lines.flatMap(line => line.glyphs), capHeight: sy * 10,
    cellWidth: (face.cell || 6.8) * unitX,
  };
}

export function measureDeterministicText(text: string, style: DeterministicTextStyle): TextMetrics {
  const { width, height } = layoutText(text, style);
  return { width, height };
}

interface GlyphPose {
  dx?: number;
  dy?: number;
  scaleX?: number;
  scaleY?: number;
  opacity?: number;
}

/** Rasterize a union of rounded segments in glyph space with a one-pixel SDF edge in device space. */
export function paintGlyph(
  { rgba, width, height }: RgbaSurface, glyph: PlacedGlyph, color: Rgb,
  pose: GlyphPose = {}, clip: PixelRect = { left: 0, top: 0, right: width, bottom: height },
): void {
  const { path, radius } = glyph;
  const { dx = 0, dy = 0, scaleX = 1, scaleY = 1, opacity = 1 } = pose;
  if (!path || opacity <= 0 || scaleX <= 0 || scaleY <= 0) return;
  const sx = glyph.sx * scaleX;
  const sy = glyph.sy * scaleY;
  const center = glyph.left + glyph.advance / 2;
  const x0 = center + (glyph.x - center) * scaleX + dx;
  const y0 = glyph.y + 10 * (glyph.sy - sy) + dy;
  const rx = radius * sx + 0.5;
  const ry = radius * sy + 0.5;
  const left = Math.max(0, clip.left, Math.floor(x0 + path.minX * sx - rx));
  const right = Math.min(width, clip.right, Math.ceil(x0 + path.maxX * sx + rx));
  const top = Math.max(0, clip.top, Math.floor(y0 + path.minY * sy - ry));
  const bottom = Math.min(height, clip.bottom, Math.ceil(y0 + path.maxY * sy + ry));
  if (left >= right || top >= bottom) return;

  const stride = right - left;
  const mask = new Uint8Array(stride * (bottom - top));
  const edge = 0.5 / Math.min(sx, sy);
  const outer = (radius + edge) * (radius + edge);
  const innerRadius = Math.max(0, radius - edge);
  const inner = innerRadius * innerRadius;

  for (const [ax, ay, bx, by] of path.segments) {
    const segLeft = Math.max(left, Math.floor(x0 + Math.min(ax, bx) * sx - rx));
    const segRight = Math.min(right, Math.ceil(x0 + Math.max(ax, bx) * sx + rx));
    const segTop = Math.max(top, Math.floor(y0 + Math.min(ay, by) * sy - ry));
    const segBottom = Math.min(bottom, Math.ceil(y0 + Math.max(ay, by) * sy + ry));
    const vx = bx - ax;
    const vy = by - ay;
    const lengthSquared = vx * vx + vy * vy;
    for (let y = segTop; y < segBottom; y++) {
      const py = (y + 0.5 - y0) / sy - ay;
      for (let x = segLeft; x < segRight; x++) {
        const index = (y - top) * stride + x - left;
        if (mask[index] === 255) continue;
        const px = (x + 0.5 - x0) / sx - ax;
        const along = lengthSquared ? clamp01((px * vx + py * vy) / lengthSquared) : 0;
        const nx = px - vx * along;
        const ny = py - vy * along;
        const distanceSquared = nx * nx + ny * ny;
        if (distanceSquared >= outer) continue;
        if (distanceSquared <= inner && inner > 0) {
          mask[index] = 255;
          continue;
        }
        // The inverse-transformed SDF normal converts the edge width to device pixels.
        const distance = Math.sqrt(distanceSquared);
        const tx = nx / sx;
        const ty = ny / sy;
        const gradient = distance ? Math.sqrt(tx * tx + ty * ty) / distance : 1 / Math.min(sx, sy);
        const cover = Math.round(255 * clamp01(0.5 - (distance - radius) / gradient));
        mask[index] = Math.max(mask[index], cover);
      }
    }
  }

  for (let y = top; y < bottom; y++) {
    for (let x = left; x < right; x++) {
      const coverage = mask[(y - top) * stride + x - left];
      if (coverage) blendPixel(rgba, (y * width + x) * 4, color, coverage * opacity / 255);
    }
  }
}

/** Draw into a straight-alpha RGBA8 surface and return the logical text bounds in pixels. */
export function renderDeterministicText(
  rgba: Uint8Array, width: number, height: number, text: string, options: DeterministicTextOptions,
): TextMetrics {
  const layout = layoutText(text, options);
  const color = rgbFromHex(options.colorHex, INK);
  const surface = { rgba, width, height };
  for (const glyph of layout.glyphs) paintGlyph(surface, glyph, color, { opacity: options.opacity });
  return { width: layout.width, height: layout.height };
}

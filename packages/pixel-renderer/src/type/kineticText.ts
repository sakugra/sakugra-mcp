import { clamp01, cos, PI, type StageLayerSpec } from '@sakugra/contracts';
import { renderEditorialPrimitive } from './editorialPrimitives.ts';
import { layoutText, paintGlyph, resolveFontFace } from './msdfFont.ts';
import { fillRect, INK, rgbFromHex, strokeLine, strokeRing, type Rgb, type RgbaSurface } from './raster.ts';

type KineticTextLayer = Extract<StageLayerSpec, { kind: 'kinetic_text' }>;
type TextLayout = ReturnType<typeof layoutText>;
type Glyph = TextLayout['glyphs'][number];

export interface KineticTextOptions {
  /** Frames between successive character entrances or cursor advances. Defaults to 3. */
  framesPerCharacter?: number;
  /** Frames in each on/off phase of the block cursor. Defaults to 12. */
  cursorBlinkFrames?: number;
  /** Replace the first occurrence of this character. Defaults to O, with o as a fallback. */
  substituteCharacter?: string;
}

function cursorText(
  surface: RgbaSurface, layout: TextLayout, color: Rgb, elapsed: number, step: number, blink: number,
): void {
  const count = Math.min(layout.glyphs.length, Math.floor(elapsed / step));
  for (let i = 0; i < count; i++) paintGlyph(surface, layout.glyphs[i], color);
  if (Math.floor(elapsed / blink) % 2 !== 0) return;

  const next = layout.glyphs[count];
  const lastLine = layout.lines[layout.lines.length - 1];
  const x = next?.left ?? lastLine.endX;
  const y = next?.top ?? lastLine.top;
  const blockWidth = next?.advance ?? layout.cellWidth;
  fillRect(surface, x, y, x + blockWidth, y + layout.capHeight * 1.12, color);
}

function springText(surface: RgbaSurface, layout: TextLayout, color: Rgb, elapsed: number, step: number): void {
  for (const [index, glyph] of layout.glyphs.entries()) {
    const age = elapsed - index * step;
    if (age < 0) break;
    const t = clamp01(age / 16);
    const decay = (1 - t) * (1 - t);
    const spring = decay * cos(t * PI * 2.6);
    paintGlyph(surface, glyph, color, {
      dy: -layout.capHeight * 0.49 * spring,
      scaleY: 1 - 0.14 * spring,
      opacity: clamp01(0.18 + age / 5),
    });
  }
}

function emblem(surface: RgbaSurface, glyph: Glyph, capHeight: number, color: Rgb): void {
  const x = glyph.left + glyph.advance / 2;
  const y = glyph.y + capHeight / 2;
  const radius = Math.min(glyph.advance * 0.34, capHeight * 0.33);
  const line = Math.max(0.7, radius * 0.18);
  strokeRing(surface, x, y, radius, line, color);
  strokeLine(surface, x - radius * 1.25, y, x + radius * 1.25, y, line, color);
  strokeLine(surface, x, y - radius * 1.25, x, y + radius * 1.25, line, color);
}

function substituteText(
  surface: RgbaSurface, layout: TextLayout, color: Rgb, target: string | undefined,
): void {
  let slot = layout.glyphs.findIndex(glyph => glyph.char === (target ?? 'O'));
  if (slot === -1 && target === undefined) slot = layout.glyphs.findIndex(glyph => glyph.char === 'o');
  for (const [index, glyph] of layout.glyphs.entries()) {
    if (index === slot) emblem(surface, glyph, layout.capHeight, color);
    else paintGlyph(surface, glyph, color);
  }
}

function mix32(value: number): number {
  value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
  return (value ^ (value >>> 16)) >>> 0;
}

function scatterText(surface: RgbaSurface, layout: TextLayout, color: Rgb, elapsed: number, id: string): void {
  let seed = 0x811c9dc5;
  for (const char of id) seed = Math.imul(seed ^ char.codePointAt(0)!, 0x01000193);
  const scattered = layout.glyphs.map((glyph, index) => {
    const hash = mix32(seed + index);
    const unit = (shift: number) => ((hash >>> shift) & 255) / 127.5 - 1;
    const t = 1 - clamp01(elapsed / (28 + (hash >>> 28)));
    const drift = t * t;
    const z = unit(16) * drift;
    const scale = 1 / (1 + 0.48 * z);
    const turn = cos(1.25 * unit(24) * drift);
    return {
      glyph, index, z,
      pose: {
        dx: unit(0) * drift * surface.width * 0.32 * scale,
        dy: unit(8) * drift * surface.height * 0.34 * scale,
        scaleX: scale * turn,
        scaleY: scale,
        opacity: 1 - 0.45 * Math.max(0, z),
      },
    };
  }).sort((a, b) => b.z - a.z || a.index - b.index);
  for (const { glyph, pose } of scattered) paintGlyph(surface, glyph, color, pose);
}

/** Produce a straight-alpha stage source. The perspective stage places the source using layer.transform. */
export function renderKineticTextLayer(
  layer: KineticTextLayer, width: number, height: number, frame: number, options: KineticTextOptions = {},
): RgbaSurface {
  const rgba = new Uint8Array(width * height * 4);
  const surface = { rgba, width, height };
  const start = layer.fromFrame ?? 0;
  if (width <= 0 || height <= 0 || frame < start || frame > (layer.toFrame ?? Infinity)) return surface;

  if (layer.editorial) renderEditorialPrimitive(rgba, width, height, layer.editorial);
  const elapsed = Math.floor(frame - start);
  const cursor = layer.behavior === 'cursor_block';
  const style = {
    face: resolveFontFace(layer.fontRef) ?? (cursor ? 'editorial_mono' as const : 'grotesk_display' as const),
    sizePx: layer.sizePx,
    align: 'center' as const,
  };
  const initial = layoutText(layer.text, style);
  if (initial.glyphs.length === 0) return surface;
  const requiredWidth = initial.width + (cursor ? initial.cellWidth * 2 : 0);
  const fit = Math.min(1, width * 0.94 / requiredWidth, height * 0.92 / initial.height);
  const layout = layoutText(layer.text, {
    ...style, sizePx: style.sizePx * fit, x: width / 2, y: (height - initial.height * fit) / 2,
  });
  const color = rgbFromHex(layer.colorHex, INK);
  const step = Math.max(1, Math.floor(options.framesPerCharacter ?? 3));
  switch (layer.behavior) {
    case 'static':
      for (const glyph of layout.glyphs) paintGlyph(surface, glyph, color);
      break;
    case 'char_stagger': springText(surface, layout, color, elapsed, step); break;
    case 'cursor_block':
      cursorText(surface, layout, color, elapsed, step, Math.max(1, Math.floor(options.cursorBlinkFrames ?? 12)));
      break;
    case 'object_sub': substituteText(surface, layout, color, options.substituteCharacter); break;
    case 'scatter_3d': scatterText(surface, layout, color, elapsed, layer.id); break;
  }
  return surface;
}

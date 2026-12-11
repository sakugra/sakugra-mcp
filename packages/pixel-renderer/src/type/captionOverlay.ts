import { SAFE_ZONE_9X16, type CaptionCueSpec } from '@sakugra/contracts';
import { layoutText, measureDeterministicText, paintGlyph, type DeterministicTextStyle } from './msdfFont.ts';
import { COBALT, fillRect, INK, RAG, rgbFromHex, VERMILION, type PixelRect, type RgbaSurface } from './raster.ts';

const STYLES = {
  clean: { face: 'grotesk_display', foreground: RAG, background: INK, opacity: 0.89 },
  editorial: { face: 'grotesk_display', foreground: INK, background: RAG, opacity: 0.97, rule: COBALT },
  terminal: { face: 'editorial_mono', foreground: RAG, background: INK, opacity: 0.95, rule: VERMILION },
} as const;

type Position = NonNullable<CaptionCueSpec['position']>;

interface CaptionBlock {
  cue: CaptionCueSpec;
  style: DeterministicTextStyle;
  text: string;
  width: number;
  height: number;
  padding: number;
}

function wrapCaption(text: string, width: number, style: DeterministicTextStyle): string {
  const lines: string[] = [];
  const fits = (line: string) => measureDeterministicText(line, style).width <= width;
  for (const paragraph of text.split(/\r\n|\r|\n/)) {
    let line = '';
    for (const word of paragraph.trim().split(/\s+/).filter(Boolean)) {
      const joined = line ? line + ' ' + word : word;
      if (fits(joined)) {
        line = joined;
        continue;
      }
      if (line) lines.push(line);
      line = '';
      if (fits(word)) {
        line = word;
        continue;
      }
      for (const char of word) {
        if (line && !fits(line + char)) {
          lines.push(line);
          line = '';
        }
        line += char;
      }
    }
    lines.push(line);
  }
  return lines.join('\n');
}

function captionBlock(cue: CaptionCueSpec, width: number, sizePx: number): CaptionBlock {
  const preset = STYLES[cue.style ?? 'clean'];
  const style = { face: preset.face, sizePx, weight: 'regular' as const };
  const padding = sizePx * 0.36;
  const text = wrapCaption(cue.text, width - padding * 2, style);
  const metrics = measureDeterministicText(text, style);
  return { cue, style, text, width: metrics.width + padding * 2, height: metrics.height + padding * 2, padding };
}

function paintCaption(surface: RgbaSurface, safe: PixelRect, block: CaptionBlock, top: number, scale: number): void {
  const { cue, text, style } = block;
  const preset = STYLES[cue.style ?? 'clean'];
  const center = (safe.left + safe.right) / 2;
  const half = block.width * scale / 2;
  const left = Math.max(safe.left, Math.round(center - half));
  const right = Math.min(safe.right, Math.round(center + half));
  const y0 = Math.max(safe.top, Math.round(top));
  const y1 = Math.min(safe.bottom, Math.round(top + block.height * scale));
  if (left >= right || y0 >= y1) return;
  fillRect(surface, left, y0, right, y1, rgbFromHex(cue.bgHex, preset.background), cue.bgHex ? 1 : preset.opacity);
  if ('rule' in preset && y1 - y0 >= 2) fillRect(surface, left, y0, right, y0 + 1, preset.rule);

  const layout = layoutText(text, {
    ...style, sizePx: style.sizePx * scale, x: center, y: top + block.padding * scale, align: 'center',
  });
  const foreground = rgbFromHex(cue.colorHex, preset.foreground);
  for (const glyph of layout.glyphs) paintGlyph(surface, glyph, foreground, {}, safe);
}

/** Burn active cues into straight-alpha RGBA8. Both cue endpoints are inclusive. */
export function renderTimedCaptions(
  rgba: Uint8Array, width: number, height: number, frame: number, captions: readonly CaptionCueSpec[],
): void {
  const active = captions.filter(cue => frame >= cue.fromFrame && frame <= cue.toFrame && cue.text.trim());
  if (!active.length) return;
  const safe = {
    left: Math.ceil(width * SAFE_ZONE_9X16.fx0), right: Math.floor(width * SAFE_ZONE_9X16.fx1),
    top: Math.ceil(height * SAFE_ZONE_9X16.fy0), bottom: Math.floor(height * SAFE_ZONE_9X16.fy1),
  };
  const safeWidth = safe.right - safe.left;
  const safeHeight = safe.bottom - safe.top;
  if (safeWidth <= 0 || safeHeight <= 0) return;

  const sizePx = Math.min(64, Math.max(10, width * 0.045), safeWidth * 0.2, safeHeight * 0.24);
  const groups: Record<Position, CaptionBlock[]> = { top: [], center: [], bottom: [] };
  for (const cue of active) groups[cue.position ?? 'bottom'].push(captionBlock(cue, safeWidth, sizePx));
  const gap = sizePx * 0.45;
  const occupied = (blocks: readonly CaptionBlock[]) =>
    blocks.reduce((sum, block) => sum + block.height + gap, 0) - (blocks.length ? gap : 0);
  const topHeight = occupied(groups.top);
  const centerHeight = occupied(groups.center);
  const bottomHeight = occupied(groups.bottom);
  const groupGaps = Math.max(0, Object.values(groups).filter(group => group.length > 0).length - 1);
  const scale = Math.min(1, safeHeight / (topHeight + centerHeight + bottomHeight + gap * groupGaps));
  const topEnd = safe.top + (topHeight + (topHeight ? gap : 0)) * scale;
  const bottomStart = safe.bottom - (bottomHeight + (bottomHeight ? gap : 0)) * scale;
  const centerStart = (safe.top + safe.bottom - centerHeight * scale) / 2;
  const starts = {
    top: safe.top,
    center: Math.max(topEnd, Math.min(centerStart, bottomStart - centerHeight * scale)),
    bottom: safe.bottom - bottomHeight * scale,
  };
  const surface = { rgba, width, height };
  for (const position of ['top', 'center', 'bottom'] as const) {
    let top = starts[position];
    for (const block of groups[position]) {
      paintCaption(surface, safe, block, top, scale);
      top += (block.height + gap) * scale;
    }
  }
}

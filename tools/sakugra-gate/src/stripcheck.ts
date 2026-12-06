/**
 * Pure-TypeScript port of `stripcheck` (~150 LOC).
 *
 * Eliminates the external Python + Pillow + `harness-dev` dependency so `@sakugra/mcp`
 * runs 100% standalone across Windows, CachyOS Linux, macOS, and CI while preserving
 * exact diagnostic message parity with `stripcheck`.
 */
import { existsSync, readFileSync } from 'node:fs';
import { encodePng, parseHex, type Image } from '@sakugra/contracts';
import { sliceRow, type ExportData, type StripcheckLine } from './gates.ts';

const GLYPHS_3X5: Record<string, readonly [string, string, string, string, string]> = {
  '0': ['111', '101', '101', '101', '111'],
  '1': ['010', '110', '010', '010', '111'],
  '2': ['111', '001', '111', '100', '111'],
  '3': ['111', '001', '111', '001', '111'],
  '4': ['101', '101', '111', '001', '001'],
  '5': ['111', '100', '111', '001', '111'],
  '6': ['111', '100', '111', '101', '111'],
  '7': ['111', '001', '001', '010', '010'],
  '8': ['111', '101', '111', '101', '111'],
  '9': ['111', '101', '111', '001', '111'],
  F: ['111', '100', '110', '100', '100'],
};

function rgbKey(r: number, g: number, b: number): number {
  return ((r & 0xff) << 16) | ((g & 0xff) << 8) | (b & 0xff);
}

function formatHexKey(rgb: number): string {
  return `#${rgb.toString(16).padStart(6, '0')}`;
}

export function paletteSetFromHexColors(hexColors: readonly string[]): Set<number> {
  const out = new Set<number>();
  for (const raw of hexColors) {
    const clean = raw.trim().replace(/^#/, '').toLowerCase();
    if (clean.length >= 6) {
      const n = Number.parseInt(clean.slice(0, 6), 16);
      if (Number.isFinite(n)) out.add(n);
    }
  }
  return out;
}

export function loadPaletteHexSet(paletteFilePath: string): Set<number> {
  const text = readFileSync(paletteFilePath, 'utf8');
  return paletteSetFromHexColors(parseHex(text));
}

/**
 * Pure-TS equivalent of `stripcheck.check(path, w, h, n, palette)`.
 * Returns plain-sentence problem strings (empty array = PASS).
 */
export function checkStripImage(
  im: Image,
  frameW: number,
  frameH: number,
  frameCount: number,
  palette: ReadonlySet<number>,
): string[] {
  const probs: string[] = [];
  if (im.width !== frameW * frameCount || im.height !== frameH) {
    probs.push(
      `size ${im.width}x${im.height}, should be ${frameW * frameCount}x${frameH} (${frameCount} frames of ${frameW}x${frameH})`,
    );
    return probs;
  }

  let soft = 0;
  let offTotal = 0;
  const off = new Map<number, number>();
  const rgba = im.rgba;
  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3];
    if (a !== 0 && a !== 255) {
      soft++;
    } else if (a === 255) {
      const k = rgbKey(rgba[i], rgba[i + 1], rgba[i + 2]);
      if (!palette.has(k)) {
        off.set(k, (off.get(k) ?? 0) + 1);
        offTotal++;
      }
    }
  }

  if (soft > 0) {
    probs.push(`${soft} pixels have soft alpha (use 0 or 255 only)`);
  }
  if (offTotal > 0) {
    const top = [...off.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([k, count]) => `${formatHexKey(k)} x${count}`)
      .join(', ');
    probs.push(`${offTotal} pixels off the palette: ${top}`);
  }

  for (let f = 0; f < frameCount; f++) {
    const x0 = f * frameW;
    let hasOpaque = false;
    for (let y = 0; y < frameH && !hasOpaque; y++) {
      const rowBase = (y * im.width + x0) * 4;
      for (let x = 0; x < frameW; x++) {
        if (rgba[rowBase + x * 4 + 3] !== 0) {
          hasOpaque = true;
          break;
        }
      }
    }
    if (!hasOpaque) {
      probs.push(`frame ${f + 1} is empty`);
    }
  }

  return probs;
}

export function extractStripFrames(im: Image, frameW: number, frameH: number, frameCount: number): Image[] {
  const frames: Image[] = [];
  for (let f = 0; f < frameCount; f++) {
    const out = new Uint8Array(frameW * frameH * 4);
    for (let y = 0; y < frameH; y++) {
      const srcOff = (y * im.width + f * frameW) * 4;
      out.set(im.rgba.subarray(srcOff, srcOff + frameW * 4), y * frameW * 4);
    }
    frames.push({ width: frameW, height: frameH, rgba: out });
  }
  return frames;
}

/** Detect frozen multi-frame animations where every frame has byte-identical RGBA pixels. */
export function checkStripMotion(frames: readonly Image[]): string[] {
  if (frames.length < 2) return [];
  const ref = frames[0].rgba;
  for (let i = 1; i < frames.length; i++) {
    const cur = frames[i].rgba;
    if (cur.length !== ref.length) return [];
    for (let b = 0; b < ref.length; b++) {
      if (cur[b] !== ref[b]) return [];
    }
  }
  return [`all ${frames.length} frames are identical (frozen animation)`];
}

/** `--require-motion`: fold a frozen-strip finding into each Gate 1 line (same lines, so the strip count still matches). */
export function applyStripMotion(d: ExportData, lines: StripcheckLine[] | { error: string }): StripcheckLine[] | { error: string } {
  if ('error' in lines) return lines;
  const [W, H] = d.manifest.cell;
  return lines.map((l) => {
    const im = l.sheet === 'emission' ? d.emission : d.diffuse;
    if (!im) return l;
    const probs = checkStripMotion(extractStripFrames(sliceRow(im, H, l.row), W, H, d.manifest.columns));
    return probs.length ? { ...l, pass: false, detail: [l.detail, ...probs].filter(Boolean).join('; ') } : l;
  });
}

function drawLabel3x5(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  text: string,
  color: readonly [number, number, number, number] = [224, 224, 232, 255],
  px = 2,
): void {
  let cx = x0;
  for (const ch of text.toUpperCase()) {
    const rows = GLYPHS_3X5[ch];
    if (!rows) {
      cx += 2 * px;
      continue;
    }
    for (let ry = 0; ry < 5; ry++) {
      const row = rows[ry];
      for (let rx = 0; rx < 3; rx++) {
        if (row[rx] === '1') {
          for (let dy = 0; dy < px; dy++) {
            for (let dx = 0; dx < px; dx++) {
              const xx = cx + rx * px + dx;
              const yy = y0 + ry * px + dy;
              if (xx >= 0 && xx < canvasW && yy >= 0 && yy < canvasH) {
                const o = (yy * canvasW + xx) * 4;
                rgba[o] = color[0];
                rgba[o + 1] = color[1];
                rgba[o + 2] = color[2];
                rgba[o + 3] = color[3];
              }
            }
          }
        }
      }
    }
    cx += 4 * px;
  }
}

/** Compose a numbered, nearest-neighbor enlarged PNG contact sheet for vision grading (pure TS). */
export function renderStripContactSheetPng(
  frames: readonly Image[],
  opts: { minTilePx?: number; cols?: number } = {},
): Uint8Array {
  if (frames.length === 0) throw new Error('no frames provided for contact sheet');
  const fw = frames[0].width;
  const fh = frames[0].height;
  const minTilePx = opts.minTilePx ?? 96;
  const scale = Math.max(1, Math.min(12, Math.ceil(minTilePx / Math.max(1, Math.max(fw, fh)))));
  const tw = fw * scale;
  const th = fh * scale;
  const cols = Math.max(1, Math.min(opts.cols ?? 4, frames.length));
  const rows = Math.ceil(frames.length / cols);
  const pad = 12;
  const labelH = 14;
  const cellW = Math.max(tw, 36);
  const cellH = th + labelH;
  const sheetW = pad + cols * (cellW + pad);
  const sheetH = pad + rows * (cellH + pad);
  const rgba = new Uint8Array(sheetW * sheetH * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 20;
    rgba[i + 1] = 20;
    rgba[i + 2] = 24;
    rgba[i + 3] = 255;
  }

  for (let idx = 0; idx < frames.length; idx++) {
    const frame = frames[idx];
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x0 = pad + col * (cellW + pad);
    const y0 = pad + row * (cellH + pad);

    for (let ty = 0; ty < th; ty++) {
      const sy = Math.floor(ty / scale);
      for (let tx = 0; tx < tw; tx++) {
        const sx = Math.floor(tx / scale);
        const so = (sy * fw + sx) * 4;
        const doff = ((y0 + labelH + ty) * sheetW + (x0 + tx)) * 4;
        const sa = frame.rgba[so + 3] / 255;
        rgba[doff] = Math.round(42 * (1 - sa) + frame.rgba[so] * sa);
        rgba[doff + 1] = Math.round(42 * (1 - sa) + frame.rgba[so + 1] * sa);
        rgba[doff + 2] = Math.round(48 * (1 - sa) + frame.rgba[so + 2] * sa);
        rgba[doff + 3] = 255;
      }
    }
    drawLabel3x5(rgba, sheetW, sheetH, x0 + 1, y0 + 2, `F${idx + 1}`);
  }

  return encodePng(sheetW, sheetH, rgba);
}

/** Run Gate 1 row-sliced stripcheck completely in-memory in pure TypeScript. */
export function runStripcheckPureTs(d: ExportData, paletteFile: string): StripcheckLine[] | { error: string } {
  if (!existsSync(paletteFile)) {
    return { error: `palette file not found: ${paletteFile}` };
  }
  let palette: Set<number>;
  try {
    palette = loadPaletteHexSet(paletteFile);
  } catch (e) {
    return { error: `failed reading palette ${paletteFile}: ${(e as Error).message}` };
  }
  const [W, H] = d.manifest.cell;
  const lines: StripcheckLine[] = [];
  for (const [sheet, im] of [['diffuse', d.diffuse], ['emission', d.emission]] as const) {
    if (!im) continue;
    for (let row = 0; row < 8; row++) {
      const strip = sliceRow(im, H, row);
      const probs = checkStripImage(strip, W, H, d.manifest.columns, palette);
      lines.push({
        sheet,
        row,
        pass: probs.length === 0,
        detail: probs.join('; '),
      });
    }
  }
  return lines;
}

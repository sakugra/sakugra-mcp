/**
 * Multimodal Visual Diagnostic Plates (`diagnostics.ts`) for Frontier Models.
 *
 * Pure deterministic RGBA plate builders (zero DOM/Canvas/Node globals; runs identically in
 * browser Workers, Node CLI, and MCP servers):
 *  - `renderRuleredPlate`: `12x-14x` `2-up` tightly cropped comparison plate with `8 px` coordinate
 *    ruler ticks, crisp `3x5` pixel numerals, silhouette bbox outline, and `1 px` anchor crosshairs.
 *  - `renderPassQuad`: `2x2` `4-Channel Pass Quad` (`DIFFUSE | EMISSION | NORMAL | PART+KIND`)
 *    for instant root-cause diagnosis of geometry clipping vs normal seam vs stroke priority.
 *  - `renderStoryboardStrip`: Beat/transient-aligned contact filmstrip with timecode, camera cut ID,
 *    and top waveform/transient sparkline.
 */
import { type AudioAnalysisSpec } from '@sakugra/contracts';
import { KIND, TRANSPARENT } from './kinds.ts';
import { type CellResult } from './render.ts';

export interface DiagnosticImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

const FONT_3X5: Record<string, readonly number[]> = {
  '0': [0b111, 0b101, 0b101, 0b101, 0b111],
  '1': [0b010, 0b110, 0b010, 0b010, 0b111],
  '2': [0b111, 0b001, 0b111, 0b100, 0b111],
  '3': [0b111, 0b001, 0b111, 0b001, 0b111],
  '4': [0b101, 0b101, 0b111, 0b001, 0b001],
  '5': [0b111, 0b100, 0b111, 0b001, 0b111],
  '6': [0b111, 0b100, 0b111, 0b101, 0b111],
  '7': [0b111, 0b001, 0b010, 0b010, 0b010],
  '8': [0b111, 0b101, 0b111, 0b101, 0b111],
  '9': [0b111, 0b101, 0b111, 0b001, 0b111],
  A: [0b010, 0b101, 0b111, 0b101, 0b101],
  B: [0b110, 0b101, 0b110, 0b101, 0b110],
  C: [0b011, 0b100, 0b100, 0b100, 0b011],
  D: [0b110, 0b101, 0b101, 0b101, 0b110],
  E: [0b111, 0b100, 0b110, 0b100, 0b111],
  F: [0b111, 0b100, 0b110, 0b100, 0b100],
  G: [0b011, 0b100, 0b101, 0b101, 0b011],
  H: [0b101, 0b101, 0b111, 0b101, 0b101],
  I: [0b111, 0b010, 0b010, 0b010, 0b111],
  J: [0b001, 0b001, 0b001, 0b101, 0b010],
  K: [0b101, 0b110, 0b100, 0b110, 0b101],
  L: [0b100, 0b100, 0b100, 0b100, 0b111],
  M: [0b101, 0b111, 0b111, 0b101, 0b101],
  N: [0b101, 0b111, 0b111, 0b111, 0b101],
  O: [0b010, 0b101, 0b101, 0b101, 0b010],
  P: [0b110, 0b101, 0b110, 0b100, 0b100],
  Q: [0b010, 0b101, 0b101, 0b011, 0b001],
  R: [0b110, 0b101, 0b110, 0b101, 0b101],
  S: [0b011, 0b100, 0b010, 0b001, 0b110],
  T: [0b111, 0b010, 0b010, 0b010, 0b010],
  U: [0b101, 0b101, 0b101, 0b101, 0b111],
  V: [0b101, 0b101, 0b101, 0b101, 0b010],
  W: [0b101, 0b101, 0b111, 0b111, 0b101],
  X: [0b101, 0b101, 0b010, 0b101, 0b101],
  Y: [0b101, 0b101, 0b010, 0b010, 0b010],
  Z: [0b111, 0b001, 0b010, 0b100, 0b111],
  '.': [0b000, 0b000, 0b000, 0b000, 0b010],
  ':': [0b000, 0b010, 0b000, 0b010, 0b000],
  '-': [0b000, 0b000, 0b111, 0b000, 0b000],
  '+': [0b000, 0b010, 0b111, 0b010, 0b000],
  '/': [0b001, 0b001, 0b010, 0b100, 0b100],
  '_': [0b000, 0b000, 0b000, 0b000, 0b111],
  '@': [0b111, 0b101, 0b111, 0b100, 0b111],
  '#': [0b101, 0b111, 0b101, 0b111, 0b101],
  '(': [0b010, 0b100, 0b100, 0b100, 0b010],
  ')': [0b010, 0b001, 0b001, 0b001, 0b010],
  '[': [0b110, 0b100, 0b100, 0b100, 0b110],
  ']': [0b011, 0b001, 0b001, 0b001, 0b011],
  '%': [0b101, 0b001, 0b010, 0b100, 0b101],
  '=': [0b000, 0b111, 0b000, 0b111, 0b000],
  '<': [0b001, 0b010, 0b100, 0b010, 0b001],
  '>': [0b100, 0b010, 0b001, 0b010, 0b100],
  '!': [0b010, 0b010, 0b010, 0b000, 0b010],
  ' ': [0, 0, 0, 0, 0],
};

function putPx(img: DiagnosticImage, x: number, y: number, r: number, g: number, b: number, a = 255): void {
  if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
  const o = (y * img.width + x) * 4;
  img.rgba[o] = r;
  img.rgba[o + 1] = g;
  img.rgba[o + 2] = b;
  img.rgba[o + 3] = a;
}

function fillRect(img: DiagnosticImage, x0: number, y0: number, w: number, h: number, r: number, g: number, b: number): void {
  const xa = Math.max(0, x0), xb = Math.min(img.width, x0 + w);
  const ya = Math.max(0, y0), yb = Math.min(img.height, y0 + h);
  for (let y = ya; y < yb; y++) {
    for (let x = xa; x < xb; x++) {
      const o = (y * img.width + x) * 4;
      img.rgba[o] = r;
      img.rgba[o + 1] = g;
      img.rgba[o + 2] = b;
      img.rgba[o + 3] = 255;
    }
  }
}

export function drawDiagnosticText(
  img: DiagnosticImage,
  text: string,
  x0: number,
  y0: number,
  rgb: readonly [number, number, number],
  fontScale = 2,
): void {
  drawText(img, text, x0, y0, rgb, fontScale);
}

function drawText(
  img: DiagnosticImage,
  text: string,
  x0: number,
  y0: number,
  rgb: readonly [number, number, number],
  fontScale = 2,
): void {
  const upper = text.toUpperCase();
  let cx = x0;
  for (let i = 0; i < upper.length; i++) {
    const rows = FONT_3X5[upper[i]] ?? FONT_3X5[' '];
    for (let ry = 0; ry < 5; ry++) {
      const bits = rows[ry];
      for (let rx = 0; rx < 3; rx++) {
        if ((bits >> (2 - rx)) & 1) {
          fillRect(img, cx + rx * fontScale, y0 + ry * fontScale, fontScale, fontScale, rgb[0], rgb[1], rgb[2]);
        }
      }
    }
    cx += 4 * fontScale;
  }
}

function findTightCrop(
  rgba: Uint8Array,
  w: number,
  h: number,
  padTexels = 4,
): [number, number, number, number] {
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (rgba[(y * w + x) * 4 + 3] > 0) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX) return [0, 0, w - 1, h - 1];
  const x0 = Math.max(0, (minX - padTexels) & ~1);
  const y0 = Math.max(0, (minY - padTexels) & ~1);
  const x1 = Math.min(w - 1, maxX + padTexels);
  const y1 = Math.min(h - 1, maxY + padTexels);
  return [x0, y0, x1, y1];
}

export interface RuleredPanelInput {
  rgba: Uint8Array;
  width: number;
  height: number;
  label?: string;
  anchors?: Record<string, readonly number[]>;
}

/**
 * Renders a `12x-14x` `1-up` or `2-up` tightly cropped comparison plate with `8 px` coordinate
 * ruler ticks along the top & left borders, silhouette bbox outline, and anchor crosshairs.
 */
export function renderRuleredPlate(opts: {
  left: RuleredPanelInput;
  right?: RuleredPanelInput | null;
  scale?: 12 | 13 | 14;
  tightCrop?: boolean;
}): DiagnosticImage {
  const scale = opts.scale ?? 12;
  const panels = opts.right ? [opts.left, opts.right] : [opts.left];
  const crops = panels.map((p) =>
    opts.tightCrop !== false ? findTightCrop(p.rgba, p.width, p.height, 4) : ([0, 0, p.width - 1, p.height - 1] as [number, number, number, number]),
  );

  // Use union crop when dimensions match so 2-up comparison aligns pixel-for-pixel
  if (panels.length === 2 && panels[0].width === panels[1].width && panels[0].height === panels[1].height) {
    const ux0 = Math.min(crops[0][0], crops[1][0]);
    const uy0 = Math.min(crops[0][1], crops[1][1]);
    const ux1 = Math.max(crops[0][2], crops[1][2]);
    const uy1 = Math.max(crops[0][3], crops[1][3]);
    crops[0] = [ux0, uy0, ux1, uy1];
    crops[1] = [ux0, uy0, ux1, uy1];
  }

  const rulerLeft = 34;
  const rulerTop = 28;
  const gap = 20;
  const pad = 12;

  const panelWidths = crops.map(([x0, , x1]) => rulerLeft + (x1 - x0 + 1) * scale);
  const panelHeights = crops.map(([, y0, , y1]) => rulerTop + (y1 - y0 + 1) * scale);
  const totalW = pad * 2 + panelWidths.reduce((a, b) => a + b, 0) + (panels.length - 1) * gap;
  const totalH = pad * 2 + Math.max(...panelHeights);

  const img: DiagnosticImage = { width: totalW, height: totalH, rgba: new Uint8Array(totalW * totalH * 4) };
  fillRect(img, 0, 0, totalW, totalH, 16, 20, 28);

  let curX = pad;
  for (let idx = 0; idx < panels.length; idx++) {
    const p = panels[idx];
    const [cx0, cy0, cx1, cy1] = crops[idx];
    const cw = cx1 - cx0 + 1;
    const ch = cy1 - cy0 + 1;
    const ox = curX + rulerLeft;
    const oy = pad + rulerTop;

    const title = `${p.label ?? (idx === 0 ? 'A' : 'B')} ${p.width}X${p.height} @${scale}X`;
    drawText(img, title, ox, pad + 2, [205, 220, 244], 2);

    // Checkerboard & upscaled texels
    let bMinX = p.width, bMinY = p.height, bMaxX = -1, bMaxY = -1;
    for (let ty = cy0; ty <= cy1; ty++) {
      for (let tx = cx0; tx <= cx1; tx++) {
        const checker = ((tx + ty) & 1) === 0 ? 30 : 38;
        const srcOff = (ty * p.width + tx) * 4;
        const a = p.rgba[srcOff + 3];
        let r = checker, g = checker + 2, b = checker + 8;
        if (a > 0) {
          const af = a / 255;
          r = Math.round(r * (1 - af) + p.rgba[srcOff] * af);
          g = Math.round(g * (1 - af) + p.rgba[srcOff + 1] * af);
          b = Math.round(b * (1 - af) + p.rgba[srcOff + 2] * af);
          if (tx < bMinX) bMinX = tx;
          if (tx > bMaxX) bMaxX = tx;
          if (ty < bMinY) bMinY = ty;
          if (ty > bMaxY) bMaxY = ty;
        }
        fillRect(img, ox + (tx - cx0) * scale, oy + (ty - cy0) * scale, scale, scale, r, g, b);
      }
    }

    // Subtle 8-texel grid lines + coordinate ruler ticks & labels
    for (let tx = cx0; tx <= cx1; tx++) {
      if (tx % 8 === 0) {
        const px = ox + (tx - cx0) * scale;
        fillRect(img, px, oy - 6, 1, 6, 130, 152, 186);
        for (let py = oy; py < oy + ch * scale; py += 2) putPx(img, px, py, 56, 68, 92);
        drawText(img, String(tx), px + 2, oy - 14, [152, 176, 212], 1);
      }
    }
    for (let ty = cy0; ty <= cy1; ty++) {
      if (ty % 8 === 0) {
        const py = oy + (ty - cy0) * scale;
        fillRect(img, ox - 6, py, 6, 1, 130, 152, 186);
        for (let px = ox; px < ox + cw * scale; px += 2) putPx(img, px, py, 56, 68, 92);
        drawText(img, String(ty), curX + 2, py + 2, [152, 176, 212], 1);
      }
    }

    // Tight silhouette bounding box outline
    if (bMaxX >= bMinX) {
      const bx0 = ox + (bMinX - cx0) * scale;
      const by0 = oy + (bMinY - cy0) * scale;
      const bw = (bMaxX - bMinX + 1) * scale;
      const bh = (bMaxY - bMinY + 1) * scale;
      fillRect(img, bx0, by0, bw, 1, 78, 196, 255);
      fillRect(img, bx0, by0 + bh - 1, bw, 1, 78, 196, 255);
      fillRect(img, bx0, by0, 1, bh, 78, 196, 255);
      fillRect(img, bx0 + bw - 1, by0, 1, bh, 78, 196, 255);
    }

    // Anchor crosshairs
    if (p.anchors) {
      for (const [, vals] of Object.entries(p.anchors)) {
        if (!vals || vals.length < 2) continue;
        const ax = vals[0], ay = vals[1];
        if (ax < cx0 || ax > cx1 || ay < cy0 || ay > cy1) continue;
        const px = ox + (ax - cx0) * scale + (scale >> 1);
        const py = oy + (ay - cy0) * scale + (scale >> 1);
        fillRect(img, px - 5, py, 11, 1, 255, 92, 112);
        fillRect(img, px, py - 5, 1, 11, 255, 92, 112);
      }
    }

    curX += panelWidths[idx] + gap;
  }

  return img;
}

const PART_FALSE_COLOURS: readonly [number, number, number][] = [
  [90, 102, 124],
  [235, 96, 110],
  [78, 206, 245],
  [120, 224, 134],
  [244, 196, 88],
  [184, 126, 246],
  [250, 140, 84],
  [92, 152, 248],
  [238, 118, 196],
  [114, 232, 200],
];

/**
 * Renders a `2x2` `4-Channel Pass Quad` (`DIFFUSE | EMISSION | NORMAL | PART+KIND`) at `8x-12x`.
 */
export function renderPassQuad(opts: {
  cell: CellResult;
  palette: readonly (readonly [number, number, number])[];
  scale?: number;
}): DiagnosticImage {
  const { cell, palette } = opts;
  const scale = Math.max(4, Math.min(14, opts.scale ?? 8));
  const [cx0, cy0, cx1, cy1] = (() => {
    let minX = cell.w, minY = cell.h, maxX = -1, maxY = -1;
    for (let y = 0; y < cell.h; y++) {
      for (let x = 0; x < cell.w; x++) {
        const k = y * cell.w + x;
        if (cell.index[k] !== TRANSPARENT || cell.emission[k] !== TRANSPARENT) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX) return [0, 0, cell.w - 1, cell.h - 1] as const;
    return [
      Math.max(0, minX - 3),
      Math.max(0, minY - 3),
      Math.min(cell.w - 1, maxX + 3),
      Math.min(cell.h - 1, maxY + 3),
    ] as const;
  })();

  const cw = cx1 - cx0 + 1;
  const ch = cy1 - cy0 + 1;
  const header = 18;
  const pad = 10;
  const quadW = cw * scale;
  const quadH = ch * scale;
  const totalW = pad * 3 + quadW * 2;
  const totalH = pad * 3 + (quadH + header) * 2;

  const img: DiagnosticImage = { width: totalW, height: totalH, rgba: new Uint8Array(totalW * totalH * 4) };
  fillRect(img, 0, 0, totalW, totalH, 14, 18, 26);

  const titles = ['DIFFUSE', 'EMISSION', 'NORMAL', 'PART+KIND'];
  for (let q = 0; q < 4; q++) {
    const qx = pad + (q % 2) * (quadW + pad);
    const qy = pad + Math.floor(q / 2) * (quadH + header + pad);
    drawText(img, `${titles[q]} ${cx0}:${cy0}`, qx, qy + 2, [205, 220, 244], 2);
    const py0 = qy + header;

    for (let ty = cy0; ty <= cy1; ty++) {
      for (let tx = cx0; tx <= cx1; tx++) {
        const k = ty * cell.w + tx;
        const checker = ((tx + ty) & 1) === 0 ? 26 : 34;
        let r = checker, g = checker + 2, b = checker + 6;

        if (q === 0) {
          const idx = cell.index[k];
          if (idx !== TRANSPARENT && palette[idx]) {
            [r, g, b] = palette[idx];
          }
        } else if (q === 1) {
          const eIdx = cell.emission[k];
          if (eIdx !== TRANSPARENT && palette[eIdx]) {
            [r, g, b] = palette[eIdx];
          } else if (cell.index[k] !== TRANSPARENT) {
            r = 40; g = 46; b = 58;
          }
        } else if (q === 2) {
          if (cell.index[k] !== TRANSPARENT) {
            r = cell.normal[k * 3];
            g = cell.normal[k * 3 + 1];
            b = cell.normal[k * 3 + 2];
          }
        } else {
          if (cell.index[k] !== TRANSPARENT) {
            const pCol = PART_FALSE_COLOURS[Math.abs(cell.part[k]) % PART_FALSE_COLOURS.length];
            const kind = cell.kind[k];
            if (kind === KIND.outline) {
              r = 18; g = 20; b = 26;
            } else if (kind === KIND.ink) {
              r = Math.round(pCol[0] * 0.45);
              g = Math.round(pCol[1] * 0.45);
              b = Math.round(pCol[2] * 0.45);
            } else if (kind === KIND.stroke) {
              r = Math.min(255, pCol[0] + 55);
              g = Math.min(255, pCol[1] + 55);
              b = Math.min(255, pCol[2] + 55);
            } else {
              [r, g, b] = pCol;
            }
          }
        }

        fillRect(img, qx + (tx - cx0) * scale, py0 + (ty - cy0) * scale, scale, scale, r, g, b);
      }
    }
  }

  return img;
}

/**
 * Renders a beat/transient-aligned cutscene storyboard contact strip with waveform sparkline.
 */
export function renderStoryboardStrip(opts: {
  frames: readonly { tSec: number; cameraId: string; rgba: Uint8Array; width: number; height: number }[];
  durationSec: number;
  audio?: AudioAnalysisSpec | null;
  columns?: number;
}): DiagnosticImage {
  const frames = opts.frames;
  if (frames.length === 0) {
    return { width: 64, height: 64, rgba: new Uint8Array(64 * 64 * 4) };
  }
  const cols = Math.max(1, Math.min(frames.length, opts.columns ?? Math.min(4, frames.length)));
  const rows = Math.ceil(frames.length / cols);
  const fw = frames[0].width;
  const fh = frames[0].height;
  const pad = 8;
  const labelH = 16;
  const sparkH = 36;
  const totalW = pad + cols * (fw + pad);
  const totalH = pad + sparkH + pad + rows * (fh + labelH + pad);

  const img: DiagnosticImage = { width: totalW, height: totalH, rgba: new Uint8Array(totalW * totalH * 4) };
  fillRect(img, 0, 0, totalW, totalH, 12, 16, 24);

  // Sparkline waveform + transient markers + frame callouts
  const sx0 = pad;
  const sw = totalW - pad * 2;
  fillRect(img, sx0, pad, sw, sparkH, 20, 26, 38);
  const dur = Math.max(0.1, opts.durationSec);
  if (opts.audio && opts.audio.waveform.length > 0) {
    const wf = opts.audio.waveform;
    for (let x = 0; x < sw; x++) {
      const idx = Math.min(wf.length - 1, Math.floor((x / sw) * wf.length));
      const amp = Math.max(1, Math.round(wf[idx] * (sparkH * 0.44)));
      fillRect(img, sx0 + x, pad + (sparkH >> 1) - amp, 1, amp * 2, 60, 224, 255);
    }
    for (const tr of opts.audio.transients) {
      const tx = sx0 + Math.min(sw - 1, Math.max(0, Math.round((tr.t / dur) * sw)));
      fillRect(img, tx, pad + 2, 1, sparkH - 4, 255, 78, 96);
    }
  }

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const tx = sx0 + Math.min(sw - 1, Math.max(0, Math.round((f.tSec / dur) * sw)));
    fillRect(img, tx, pad, 2, sparkH, 255, 255, 255);

    const col = i % cols;
    const row = Math.floor(i / cols);
    const fx = pad + col * (fw + pad);
    const fy = pad + sparkH + pad + row * (fh + labelH + pad);
    drawText(img, `${f.tSec.toFixed(2)}S ${f.cameraId}`, fx, fy + 2, [214, 226, 246], 2);

    const iy0 = fy + labelH;
    for (let y = 0; y < fh; y++) {
      for (let x = 0; x < fw; x++) {
        const sOff = (y * f.width + x) * 4;
        const dOff = ((iy0 + y) * totalW + (fx + x)) * 4;
        img.rgba[dOff] = f.rgba[sOff];
        img.rgba[dOff + 1] = f.rgba[sOff + 1];
        img.rgba[dOff + 2] = f.rgba[sOff + 2];
        img.rgba[dOff + 3] = 255;
      }
    }
  }

  return img;
}

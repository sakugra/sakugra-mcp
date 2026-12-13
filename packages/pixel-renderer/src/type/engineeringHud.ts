import { clamp01, cos, PI, sin } from '@sakugra/contracts';
import { measureDeterministicText, renderDeterministicText } from './msdfFont.ts';
import { fillRect, rgbFromHex, strokeLine, strokeRing, type Rgb, type RgbaSurface } from './raster.ts';

/** Structural mirror of asset-vault's EngineeringHudFrameState (no circular dependency). */
export interface EngineeringHudFrameState {
  readonly transportLabel: string;
  readonly transportAccentHex: string;
  readonly titleLines: readonly string[];
  readonly subtitleBar: string;
  readonly bottomCaption?: string;
  readonly gaugeValue: number;
  readonly gaugeMax: number;
  readonly gaugeValueLabel: string;
  readonly gaugeUnitLabel: string;
  readonly stepCount: number;
  readonly activeStep: number;
  readonly litSteps?: readonly boolean[];
  readonly stepPulse01: number;
  readonly locked?: boolean;
}

const PANEL: Rgb = [17, 22, 34];
const TITLE_BOX: Rgb = [16, 20, 30];
const AMBER: Rgb = [244, 98, 35];
const CYAN: Rgb = [63, 215, 232];
const COBALT_RULE: Rgb = [69, 104, 155];
const RAG_TEXT: Rgb = [247, 243, 234];
const DIM: Rgb = [58, 68, 88];
const REDLINE: Rgb = [214, 54, 31];

const hex = (c: Rgb): string => c.map((v) => v.toString(16).padStart(2, '0')).join('');

function box(s: RgbaSurface, l: number, t: number, r: number, b: number, fill: Rgb, fillA: number, border: Rgb, bw = 2): void {
  fillRect(s, l, t, r, b, fill, fillA);
  fillRect(s, l, t, r, t + bw, border);
  fillRect(s, l, b - bw, r, b, border);
  fillRect(s, l, t, l + bw, b, border);
  fillRect(s, r - bw, t, r, b, border);
}

/** Shrink text so it fits maxW, then draw it. */
function fitText(
  s: RgbaSurface, text: string, cx: number, y: number, sizePx: number, maxW: number, color: Rgb,
  weight: 'regular' | 'bold' = 'bold', align: 'center' | 'left' = 'center',
): void {
  const style = { face: 'editorial_mono' as const, weight, sizePx };
  const w = measureDeterministicText(text, style).width;
  const size = w > maxW ? sizePx * maxW / w : sizePx;
  renderDeterministicText(s.rgba, s.width, s.height, text, {
    ...style, sizePx: size, x: cx, y, align, colorHex: hex(color),
  });
}

function sequencer(s: RgbaSurface, st: EngineeringHudFrameState, accent: Rgb): void {
  const { width: W, height: H } = s;
  const n = Math.max(1, Math.min(32, Math.floor(Number.isFinite(st.stepCount) ? st.stepCount : 8)));
  // Negative activeStep is the "unlit" sentinel (vacuum / lock): no highlight, no playhead.
  const rawActive = Number.isFinite(st.activeStep) ? Math.floor(st.activeStep) : 0;
  const active = rawActive < 0 ? -1 : Math.min(rawActive, n - 1);
  const pulse = clamp01(Number.isFinite(st.stepPulse01) ? st.stepPulse01 : 0);
  const left = Math.round(W * 0.06);
  const right = Math.round(W * 0.6);
  const top = Math.round(H * 0.8);
  const bottom = Math.round(H * 0.91);
  const lit = st.locked ? CYAN : AMBER;
  const gap = Math.max(2, Math.round(W * 0.006));
  const cellW = Math.max(3, Math.floor((right - left - gap * (n - 1)) / n));
  const labelSize = Math.max(6, Math.min(cellW * 0.7, H * 0.016));
  const cellTop = top + Math.round(labelSize * 1.8);
  const cellBottom = bottom - Math.max(4, Math.round(H * 0.008));
  box(s, left - gap * 2, top - gap, left + n * (cellW + gap) + gap, bottom + gap, PANEL, 0.88, accent);
  for (let i = 0; i < n; i++) {
    const x0 = left + i * (cellW + gap);
    const x1 = x0 + cellW;
    const on = i === active;
    const stepLit = st.litSteps?.[i] === true;
    fillRect(s, x0, cellTop, x1, cellBottom, DIM, 0.55);
    if (stepLit) fillRect(s, x0, cellTop, x1, cellBottom, lit, 0.35);
    if (on) fillRect(s, x0, cellTop, x1, cellBottom, lit, 0.55 + 0.45 * pulse);
    const border = on ? RAG_TEXT : COBALT_RULE;
    fillRect(s, x0, cellTop, x1, cellTop + 1, border);
    fillRect(s, x0, cellBottom - 1, x1, cellBottom, border);
    fillRect(s, x0, cellTop, x0 + 1, cellBottom, border);
    fillRect(s, x1 - 1, cellTop, x1, cellBottom, border);
    fitText(s, String(i + 1), (x0 + x1) / 2, top + labelSize * 0.4, labelSize, cellW + gap - 1, on ? lit : RAG_TEXT, on ? 'bold' : 'regular');
  }
  if (active >= 0) {
    const px0 = left + active * (cellW + gap);
    fillRect(s, px0, cellBottom + 1, px0 + cellW, cellBottom + 3, lit);
  }
}

function tachometer(s: RgbaSurface, st: EngineeringHudFrameState): void {
  const { width: W, height: H } = s;
  const cx = W * 0.8;
  const cy = H * 0.855;
  const radius = Math.min(W * 0.14, H * 0.07) * 0.92;
  const startA = -210 * PI / 180;
  const sweep = 240 * PI / 180;
  const frame = (a: number, r: number): [number, number] => [cx + r * cos(a), cy + r * sin(a)];
  fillRect(s, W * 0.66, H * 0.79, W * 0.94, H * 0.93, PANEL, 0.88);
  strokeRing(s, cx, cy, radius, 2, COBALT_RULE);
  // Redline arc over the last 18% of the sweep.
  const redStart = 0.82;
  const arcSteps = 12;
  for (let i = 0; i < arcSteps; i++) {
    const a0 = startA + sweep * (redStart + (1 - redStart) * i / arcSteps);
    const a1 = startA + sweep * (redStart + (1 - redStart) * (i + 1) / arcSteps);
    const [x0, y0] = frame(a0, radius * 0.84);
    const [x1, y1] = frame(a1, radius * 0.84);
    strokeLine(s, x0, y0, x1, y1, 3, REDLINE);
  }
  for (let i = 0; i < 12; i++) {
    const t = i / 11;
    const a = startA + sweep * t;
    const [x0, y0] = frame(a, radius * (i % 3 === 0 ? 0.68 : 0.76));
    const [x1, y1] = frame(a, radius * 0.92);
    strokeLine(s, x0, y0, x1, y1, i % 3 === 0 ? 2 : 1.25, t >= redStart ? REDLINE : RAG_TEXT);
  }
  const max = Number.isFinite(st.gaugeMax) && st.gaugeMax > 0 ? st.gaugeMax : 1;
  const v = clamp01((Number.isFinite(st.gaugeValue) ? st.gaugeValue : 0) / max);
  const needleA = startA + sweep * v;
  const [nx, ny] = frame(needleA, radius * 0.8);
  const needleColor = st.locked ? CYAN : AMBER;
  strokeLine(s, cx, cy, nx, ny, 2.5, needleColor);
  fillRect(s, cx - 3, cy - 3, cx + 4, cy + 4, RAG_TEXT);
  // Readout below the hub, inside the dial's lower gap.
  const readSize = Math.max(8, radius * 0.3);
  fitText(s, st.gaugeValueLabel, cx, cy + radius * 0.3, readSize, radius * 1.3, RAG_TEXT);
  fitText(s, st.gaugeUnitLabel, cx, cy + radius * 0.3 + readSize * 1.5, readSize * 0.7, radius * 1.3, needleColor, 'regular');
}

/** Transparent RGBA8 retro engineering dashboard. The 26%..76% band is left for the hero mechanism. */
export function renderEngineeringHudFrame(
  state: EngineeringHudFrameState, width: number, height: number,
): RgbaSurface {
  const surface: RgbaSurface = { rgba: new Uint8Array(Math.max(0, width * height * 4)), width, height };
  if (width <= 0 || height <= 0) return surface;
  const accent = rgbFromHex(state.transportAccentHex, AMBER);
  const L = Math.round(width * 0.06);

  // a) transport pill
  const pillT = Math.round(height * 0.05);
  const pillB = Math.round(height * 0.085);
  const pillR = Math.round(width * 0.5);
  box(surface, L, pillT, pillR, pillB, PANEL, 0.88, accent);
  fitText(surface, state.transportLabel, L + (pillR - L) / 2, pillT + (pillB - pillT) * 0.24,
    (pillB - pillT) * 0.5, pillR - L - 14, accent);

  // b) title card + subtitle bar
  const tT = Math.round(height * 0.095);
  const tB = Math.round(height * 0.215);
  const tL = L;
  const tR = width - L;
  box(surface, tL, tT, tR, tB, TITLE_BOX, 0.9, COBALT_RULE);
  const lines = state.titleLines.slice(0, 3);
  const lineH = (tB - tT) / Math.max(2, lines.length) * 0.82;
  const size = Math.min(lineH * 0.62, width * 0.085);
  lines.forEach((line, i) => {
    fitText(surface, line, width / 2, tT + (tB - tT) * 0.1 + i * lineH, size, tR - tL - 24,
      i === 1 ? (state.locked ? CYAN : AMBER) : RAG_TEXT);
  });
  const sT = Math.round(height * 0.22);
  const sB = Math.round(height * 0.25);
  box(surface, tL, sT, tR, sB, PANEL, 0.9, COBALT_RULE, 1);
  fitText(surface, state.subtitleBar, width / 2, sT + (sB - sT) * 0.22, (sB - sT) * 0.5, tR - tL - 16, RAG_TEXT, 'regular');

  // c) sequencer, d) tachometer
  sequencer(surface, state, accent);
  tachometer(surface, state);

  // e) bottom caption
  if (state.bottomCaption) {
    const cT = Math.round(height * 0.74);
    const cB = Math.round(height * 0.775);
    const cap = (cB - cT) * 0.5;
    const w = Math.min(width * 0.88, measureDeterministicText(state.bottomCaption, { face: 'editorial_mono', sizePx: cap }).width + 28);
    const l = Math.round((width - w) / 2);
    fillRect(surface, l, cT, l + w, cB, PANEL, 0.8);
    fitText(surface, state.bottomCaption, width / 2, cT + (cB - cT) * 0.24, cap, w - 20, RAG_TEXT, 'regular');
  }
  return surface;
}

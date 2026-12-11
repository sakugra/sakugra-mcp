import { clamp, clamp01, sin, TAU, type DiegeticHudSpec } from '@sakugra/contracts';
import { measureDeterministicText, renderDeterministicText } from './msdfFont.ts';
import { COBALT, fillRect, RAG, rgbFromHex, strokeLine, VERMILION, type Rgb, type RgbaSurface } from './raster.ts';

export interface DiegeticHudOptions {
  /** Short code supplied by the active cartridge, for example F33. */
  cartridgeCode?: string;
  /** Signed samples in [-1, 1], spanning the cut. Omit for a procedural trace. */
  waveform?: ArrayLike<number>;
}

function sampleWave(position: number, frame: number, maxFrame: number, samples: ArrayLike<number> | undefined): number {
  if (samples?.length) {
    const index = clamp(frame + (position - 0.5) * Math.min(48, maxFrame), 0, maxFrame)
      * (samples.length - 1) / Math.max(1, maxFrame);
    const low = Math.floor(index);
    const high = Math.min(low + 1, samples.length - 1);
    const a = samples[low];
    const b = samples[high];
    return clamp((Number.isFinite(a) ? a : 0) * (1 - index + low)
      + (Number.isFinite(b) ? b : 0) * (index - low), -1, 1);
  }
  const phase = frame / 60;
  const envelope = 0.64 + 0.3 * sin(TAU * (position * 1.6 + phase * 0.7));
  return envelope * (0.74 * sin(TAU * (position * 5 - phase * 1.2))
    + 0.24 * sin(TAU * (position * 13 + phase * 0.8)));
}

function waveTrace(
  surface: RgbaSurface, left: number, right: number, center: number, amplitude: number,
  frame: number, maxFrame: number, accent: Rgb, glow: number, samples: ArrayLike<number> | undefined,
): void {
  fillRect(surface, left, center, right + 1, center + 1, COBALT, 0.62);
  const count = Math.max(1, Math.ceil((right - left) / 3));
  let ax = left;
  let ay = center - amplitude * sampleWave(0, frame, maxFrame, samples);
  for (let i = 1; i <= count; i++) {
    const t = i / count;
    const bx = left + t * (right - left);
    const by = center - amplitude * sampleWave(t, frame, maxFrame, samples);
    if (glow > 0) strokeLine(surface, ax, ay, bx, by, 2, accent, glow * 0.24, 4);
    strokeLine(surface, ax, ay, bx, by, 1.25, accent, 0.89);
    ax = bx;
    ay = by;
  }
}

function timeline(
  surface: RgbaSurface, left: number, right: number, y: number, progress: number, accent: Rgb, glow: number,
): void {
  const x = Math.round(left + progress * (right - left));
  fillRect(surface, left, y, right + 1, y + 1, COBALT, 0.87);
  fillRect(surface, left, y, x + 1, y + 1, accent);
  const tickLength = Math.max(2, Math.round(surface.height * 0.006));
  for (let i = 0; i <= 8; i++) {
    const tick = Math.round(left + (right - left) * i / 8);
    fillRect(surface, tick, y + 2, tick + 1, y + 2 + tickLength, COBALT, 0.81);
  }
  const head = Math.max(3, tickLength * 1.45);
  if (glow > 0) strokeLine(surface, x + 0.5, y - head, x + 0.5, y + head, 2, accent, glow * 0.65, 6);
  fillRect(surface, x, y - head, x + 1, y + head + 1, RAG);
}

/** Produce a transparent straight-alpha HUD source for the stage or compositor. */
export function renderDiegeticHudLayer(
  hud: DiegeticHudSpec, width: number, height: number, frame: number, durationFrames: number,
  options: DiegeticHudOptions = {},
): RgbaSurface {
  const rgba = new Uint8Array(width * height * 4);
  const surface = { rgba, width, height };
  if (width <= 0 || height <= 0) return surface;
  const {
    showTimeline = true, showWaveform = true, showCartridgeCode = true, showFrameCounter = true,
  } = hud;
  const duration = Math.max(1, Math.floor(durationFrames));
  const last = duration - 1;
  const current = clamp(Math.floor(frame), 0, last);
  const accent = rgbFromHex(hud.accentHex, VERMILION);
  const glow = clamp01(hud.glowIntensity ?? 0.65);
  const left = Math.round(width * 0.073);
  const right = Math.max(left, width - left - 1);
  const availableWidth = right - left + 1;
  const y = Math.round((height - 1) * 0.931);
  if (showTimeline) timeline(surface, left, right, y, last ? current / last : 0, accent, glow);

  const code = (options.cartridgeCode ?? '--').replace(/[\r\n]+/g, ' ');
  const digits = Math.max(4, String(duration).length);
  const counter = String(current).padStart(digits, '0') + ' / ' + String(duration).padStart(digits, '0');
  const labelStyle = { face: 'editorial_mono' as const, sizePx: Math.min(28, height * 0.042, width * 0.048) };
  const labelWidth = (showCartridgeCode ? measureDeterministicText(code, labelStyle).width : 0)
    + (showFrameCounter ? measureDeterministicText(counter, labelStyle).width : 0);
  const sizePx = labelStyle.sizePx * (labelWidth > 0 ? Math.min(1, availableWidth * 0.92 / labelWidth) : 1);
  const labelY = y - Math.max(4, height * 0.018) - sizePx * 1.42;
  const textStyle = { ...labelStyle, sizePx, y: labelY, colorHex: 'F7F3EA' };
  if (showCartridgeCode) renderDeterministicText(rgba, width, height, code, { ...textStyle, x: left });
  if (showFrameCounter) {
    renderDeterministicText(rgba, width, height, counter, { ...textStyle, x: right + 1, align: 'right' });
  }
  if (showWaveform) {
    const amplitude = Math.max(1, height * 0.029);
    const waveBase = (showCartridgeCode || showFrameCounter ? labelY : y) - height * 0.024;
    waveTrace(surface, left, right, waveBase - amplitude, amplitude, current, last, accent, glow, options.waveform);
  }
  return surface;
}

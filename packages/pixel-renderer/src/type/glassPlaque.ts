import { clamp01 } from '@sakugra/contracts';
import {
  measureDeterministicText,
  renderDeterministicText,
  type DeterministicFontFace,
  type DeterministicFontWeight,
} from './msdfFont.ts';
import type { Rgb, RgbaSurface } from './raster.ts';

function blendOverlayPx(s: RgbaSurface, x: number, y: number, c: Rgb, a = 1): void {
  const xi = Math.round(x);
  const yi = Math.round(y);
  if (xi < 0 || yi < 0 || xi >= s.width || yi >= s.height || a <= 0) return;
  const o = (yi * s.width + xi) * 4;
  const alpha = clamp01(a);
  s.rgba[o] = Math.round(s.rgba[o] * (1 - alpha) + c[0] * alpha);
  s.rgba[o + 1] = Math.round(s.rgba[o + 1] * (1 - alpha) + c[1] * alpha);
  s.rgba[o + 2] = Math.round(s.rgba[o + 2] * (1 - alpha) + c[2] * alpha);
  s.rgba[o + 3] = Math.max(s.rgba[o + 3], Math.round(255 * alpha));
}

function fillRectInclusive(s: RgbaSurface, x0: number, y0: number, x1: number, y1: number, c: Rgb, a = 1): void {
  const l = Math.max(0, Math.floor(Math.min(x0, x1)));
  const r = Math.min(s.width - 1, Math.ceil(Math.max(x0, x1)));
  const t = Math.max(0, Math.floor(Math.min(y0, y1)));
  const b = Math.min(s.height - 1, Math.ceil(Math.max(y0, y1)));
  for (let y = t; y <= b; y++) {
    for (let x = l; x <= r; x++) blendOverlayPx(s, x, y, c, a);
  }
}

function strokeLineStamp(
  s: RgbaSurface, x0: number, y0: number, x1: number, y1: number, widthPx: number, c: Rgb, a = 1,
): void {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 1.5));
  const r = Math.max(0, Math.floor((widthPx - 1) * 0.5));
  for (let i = 0; i <= steps; i++) {
    const px = x0 + (dx * i) / steps;
    const py = y0 + (dy * i) / steps;
    for (let oy = -r; oy <= r; oy++) {
      for (let ox = -r; ox <= r; ox++) blendOverlayPx(s, px + ox, py + oy, c, a);
    }
  }
}

function strokeRingAlpha(
  s: RgbaSurface, cx: number, cy: number, radius: number, widthPx: number, c: Rgb, a = 1,
): void {
  const hw = Math.max(0.65, widthPx * 0.5);
  const rOut = radius + hw;
  const rIn = Math.max(0, radius - hw);
  const l = Math.max(0, Math.floor(cx - rOut - 1));
  const r = Math.min(s.width - 1, Math.ceil(cx + rOut + 1));
  const t = Math.max(0, Math.floor(cy - rOut - 1));
  const b = Math.min(s.height - 1, Math.ceil(cy + rOut + 1));
  for (let y = t; y <= b; y++) {
    const dy = y - cy;
    for (let x = l; x <= r; x++) {
      const d = Math.hypot(x - cx, dy);
      if (d >= rIn && d <= rOut) blendOverlayPx(s, x, y, c, a);
    }
  }
}

const rgbHex = (c: Rgb): string => c.map((v) => v.toString(16).padStart(2, '0')).join('');

export interface FrostedPlaqueEdge {
  readonly color: Rgb;
  readonly widthPx?: number;
  readonly opacity?: number;
  readonly halfSpanPx?: number;
  readonly centerX?: number;
}

export interface FrostedPlaqueShadow {
  readonly dx?: number;
  readonly dy?: number;
  readonly color?: Rgb;
  readonly opacity?: number;
}

export interface FrostedPlaqueOptions {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly fillRgb: Rgb;
  readonly fillOpacity?: number;
  readonly opacity?: number;
  readonly shadow?: FrostedPlaqueShadow | false;
  readonly topEdge?: FrostedPlaqueEdge;
  readonly bottomEdge?: FrostedPlaqueEdge;
  readonly accentBar?: {
    readonly side: 'left' | 'right';
    readonly widthPx: number;
    readonly color: Rgb;
    readonly opacity?: number;
  };
  readonly progressBar?: {
    readonly progress01: number;
    readonly side?: 'left' | 'right';
    readonly heightPx?: number;
    readonly color: Rgb;
    readonly opacity?: number;
  };
}

/** Draw an editorial frosted-glass plaque with optional drop shadow, specular rules, accent bar, and progress meter. */
export function drawFrostedPlaque(s: RgbaSurface, opts: FrostedPlaqueOptions): void {
  const a = clamp01(opts.opacity ?? 1);
  if (a <= 0 || opts.width <= 0 || opts.height <= 0) return;
  const { x, y, width: w, height: h } = opts;

  if (opts.shadow) {
    const dx = opts.shadow.dx ?? 4;
    const dy = opts.shadow.dy ?? 6;
    fillRectInclusive(s, x + dx, y + dy, x + w + dx, y + h + dy, opts.shadow.color ?? [6, 5, 4], (opts.shadow.opacity ?? 0.42) * a);
  }
  fillRectInclusive(s, x, y, x + w, y + h, opts.fillRgb, (opts.fillOpacity ?? 0.86) * a);

  if (opts.topEdge) {
    const te = opts.topEdge;
    const cx = te.centerX ?? x + w * 0.5;
    const tx0 = te.halfSpanPx !== undefined ? cx - te.halfSpanPx : x;
    const tx1 = te.halfSpanPx !== undefined ? cx + te.halfSpanPx : x + w;
    strokeLineStamp(s, tx0, y, tx1, y, te.widthPx ?? 1.2, te.color, (te.opacity ?? 1) * a);
  }
  if (opts.bottomEdge) {
    const be = opts.bottomEdge;
    const cx = be.centerX ?? x + w * 0.5;
    const bx0 = be.halfSpanPx !== undefined ? cx - be.halfSpanPx : x;
    const bx1 = be.halfSpanPx !== undefined ? cx + be.halfSpanPx : x + w;
    strokeLineStamp(s, bx0, y + h, bx1, y + h, be.widthPx ?? 1.0, be.color, (be.opacity ?? 1) * a);
  }
  if (opts.accentBar) {
    const bar = opts.accentBar;
    const barX = bar.side === 'left' ? x : x + w - bar.widthPx;
    fillRectInclusive(s, barX, y, barX + bar.widthPx, y + h, bar.color, (bar.opacity ?? 0.96) * a);
  }
  if (opts.progressBar) {
    const pb = opts.progressBar;
    const pH = pb.heightPx ?? 3;
    const pY = y + h - pH;
    const pLen = Math.round(w * clamp01(pb.progress01));
    if ((pb.side ?? 'left') === 'left') {
      fillRectInclusive(s, x, pY, x + pLen, y + h, pb.color, (pb.opacity ?? 0.9) * a);
    } else {
      fillRectInclusive(s, x + w - pLen, pY, x + w, y + h, pb.color, (pb.opacity ?? 0.9) * a);
    }
  }
}

export interface KineticCalloutOptions {
  readonly targetX: number;
  readonly targetY: number;
  readonly elbowX: number;
  readonly marginX: number;
  readonly labelY: number;
  readonly side: 'left' | 'right';
  readonly plaqueWidth: number;
  readonly plaqueHeight: number;
  readonly slidePx?: number;
  readonly opacity?: number;
  readonly segment1Progress?: number;
  readonly segment2Progress?: number;
  readonly ringRadiusPx: number;
  readonly ringWidthPx?: number;
  readonly ringColor: Rgb;
  readonly lineColor: Rgb;
  readonly lineWidthPx?: number;
  readonly lineOpacity?: number;
  readonly plaque: Omit<FrostedPlaqueOptions, 'x' | 'y' | 'width' | 'height' | 'opacity'>;
  readonly label?: {
    readonly text: string;
    readonly sizePx: number;
    readonly color: Rgb;
    readonly padX?: number;
    readonly maxWidthPx?: number;
    readonly yOffsetPx?: number;
    readonly trackingPx?: number;
    readonly shadow?: boolean;
    readonly face?: DeterministicFontFace;
    readonly weight?: DeterministicFontWeight;
  };
}

/** Draw a kinetic drafting callout: target anchor ring, two-segment leader line, frosted glass plaque, and fitted label. */
export function drawKineticCallout(s: RgbaSurface, opts: KineticCalloutOptions): void {
  const a = clamp01(opts.opacity ?? 1);
  if (a <= 0.01) return;

  strokeRingAlpha(s, opts.targetX, opts.targetY, opts.ringRadiusPx, opts.ringWidthPx ?? 1.8, opts.ringColor, a);

  const seg1 = clamp01(opts.segment1Progress ?? 1);
  const seg2 = clamp01(opts.segment2Progress ?? 1);
  const lw = opts.lineWidthPx ?? 1.4;
  const la = (opts.lineOpacity ?? 0.92) * a;
  if (seg1 > 0.01) {
    strokeLineStamp(
      s,
      opts.targetX,
      opts.targetY,
      opts.targetX + (opts.elbowX - opts.targetX) * seg1,
      opts.targetY + (opts.labelY - opts.targetY) * seg1,
      lw,
      opts.lineColor,
      la,
    );
  }
  if (seg2 > 0.01) {
    strokeLineStamp(
      s,
      opts.elbowX,
      opts.labelY,
      opts.elbowX + (opts.marginX - opts.elbowX) * seg2,
      opts.labelY,
      lw,
      opts.lineColor,
      la,
    );
  }

  const px0 = (opts.side === 'left' ? opts.marginX : opts.marginX - opts.plaqueWidth) + (opts.slidePx ?? 0);
  const py0 = opts.labelY - opts.plaqueHeight - 4;
  drawFrostedPlaque(s, {
    ...opts.plaque,
    x: px0,
    y: py0,
    width: opts.plaqueWidth,
    height: opts.plaqueHeight,
    opacity: a,
  });

  if (opts.label) {
    const lbl = opts.label;
    const padX = lbl.padX ?? 12;
    const textX = opts.side === 'left' ? px0 + padX : px0 + opts.plaqueWidth - padX;
    const textY = py0 + (lbl.yOffsetPx ?? Math.round(opts.plaqueHeight * 0.26));
    const maxW = lbl.maxWidthPx ?? (opts.plaqueWidth - 22);
    const style = {
      face: lbl.face ?? ('editorial_mono' as const),
      weight: lbl.weight ?? ('bold' as const),
      sizePx: lbl.sizePx,
      trackingPx: lbl.trackingPx ?? 0,
      kerning: true,
    };
    const measured = measureDeterministicText(lbl.text, style).width;
    const sz = measured > maxW && measured > 0 ? (lbl.sizePx * maxW) / measured : lbl.sizePx;
    if (lbl.shadow) {
      const shOff = Math.max(1.5, sz * 0.065);
      renderDeterministicText(s.rgba, s.width, s.height, lbl.text, {
        ...style,
        sizePx: sz,
        x: textX + shOff,
        y: textY + shOff * 1.15,
        align: opts.side,
        colorHex: '080604',
        opacity: a * 0.62,
      });
    }
    renderDeterministicText(s.rgba, s.width, s.height, lbl.text, {
      ...style,
      sizePx: sz,
      x: textX,
      y: textY,
      align: opts.side,
      colorHex: rgbHex(lbl.color),
      opacity: a,
    });
  }
}

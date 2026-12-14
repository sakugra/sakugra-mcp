/**
 * T4 Monumental Display Grotesk — analytical SDF alphabet (`posterKitGrotesk.ts`).
 *
 * `A-Z`, `0-9`, space and `. - / : + × # _ , ' " ! ? ( ) & % @ ; $` in a unit cap-height em (y down, cap 0..1) built from
 * exact rect / rounded-rect-ring / flat-stroke SDFs, with a variable stem `weight` (`0.12..0.32` of
 * the cap height), four `variant`s (`solid`, `inline` hairline groove, `cutout` knock-out contour,
 * `spiked` rave razor terminals) and `0°` / `90°` architectural lockups (`orientation`).
 */
import {
  blendRgbaPixel,
  posterRunBox,
  posterRunLocal,
  sdFlatStroke,
  sdPolyFlat,
  sdRect,
  sdRoundRect,
  sdRoundRectRing,
  sdfCoverage,
  type PosterOrientation,
  type PosterRgb,
} from './posterKit.ts';

export type GroteskVariant = 'solid' | 'inline' | 'cutout' | 'spiked';

export interface GroteskTextOptions {
  /** Cap height in px. */
  readonly capHeightPx: number;
  /** Stem thickness as a fraction of the cap height (clamped `0.12..0.32`, default `0.2`). */
  readonly weight?: number;
  /** Extra gap between glyphs as a fraction of the cap height (default `0.07`). */
  readonly trackingFrac?: number;
  /** Optional legacy alias for tracking in em units. */
  readonly trackingEm?: number;
  readonly orientation?: PosterOrientation;
  readonly variant?: GroteskVariant;
  /** Opt-in lowercase `a-z` (default `false`: uppercases `a-z`; display punctuation is always enabled). */
  readonly mixedCase?: boolean;
}

export interface GroteskTextMetrics {
  /** Run length along the reading direction (px). */
  readonly advancePx: number;
  /** Rotated cap-band bounding box (px), excluding spikes / descending `_` / `Q` tail. */
  readonly widthPx: number;
  readonly heightPx: number;
}

export const GROTESK_CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .-/:+×#_,'\"!?()&%@;$";
export const GROTESK_MIXED_CHARSET = `${GROTESK_CHARSET}abcdefghijklmnopqrstuvwxyz`;

const XH = 0.28;
const DESC = 1.24;

const R = sdRect;
const RR = sdRoundRectRing;
const min = Math.min;
const max = Math.max;

/** Diagonal stroke extended `0.4` em past both ends, then clipped to the `[y0, y1]` band (flat terminals). */
function dg(x: number, y: number, ax: number, ay: number, bx: number, by: number, t: number, y0 = 0, y1 = 1): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l = Math.sqrt(dx * dx + dy * dy) || 1;
  const ex = (dx / l) * 0.4;
  const ey = (dy / l) * 0.4;
  return max(sdFlatStroke(x, y, ax - ex, ay - ey, bx + ex, by + ey, t * 1.06), y0 - y, y - y1);
}

function clipX(d: number, x: number, w: number): number {
  return max(d, -x, x - w);
}

type GlyphFn = (x: number, y: number, t: number) => number;
interface GlyphDef {
  readonly w: number | ((t: number) => number);
  readonly d: GlyphFn;
}

const six: GlyphFn = (x, y, t) =>
  min(RR(x, y, 0, 0.38, 0.72, 1, 0.3, t), max(RR(x, y, 0, 0, 0.72, 1, 0.36, t), -R(x, y, 0.36, t + 0.06, 2, 2), y - 0.6));
const pBowl = (x: number, y: number, t: number, w: number): number =>
  min(R(x, y, 0, 0, t, 1), RR(x, y, 0, 0, w, 0.58 + t * 0.5, 0.25, t), R(x, y, 0, 0, 0.3, t), R(x, y, 0, 0.58 - t * 0.5, 0.3, 0.58 + t * 0.5));
const ring = (x: number, y: number, t: number): number => RR(x, y, 0, 0, 0.9, 1, 0.45, t);
const sGlyph: GlyphFn = (x, y, t) => {
  const ts = min(t, 0.22);
  return min(
    max(RR(x, y, 0, 0, 0.72, 0.5 + ts * 0.5, 0.24, ts), -R(x, y, 0.36, ts, 1, 0.5 - ts * 0.5 + 0.01)),
    max(RR(x, y, 0, 0.5 - ts * 0.5, 0.72, 1, 0.26, ts), -R(x, y, -1, 0.5 + ts * 0.5 - 0.01, 0.36, 1 - ts)),
  );
};

const GLYPHS: Readonly<Record<string, GlyphDef>> = {
  A: { w: 0.86, d: (x, y, t) => clipX(min(dg(x, y, t * 0.55, 1, 0.43, 0, t), dg(x, y, 0.86 - t * 0.55, 1, 0.43, 0, t), R(x, y, 0.2, 0.64, 0.66, 0.64 + t * 0.85)), x, 0.86) },
  B: { w: 0.74, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), RR(x, y, 0, 0, 0.68, 0.5 + t * 0.5, 0.22, t), RR(x, y, 0, 0.5 - t * 0.5, 0.74, 1, 0.25, t), R(x, y, 0, 0, 0.3, t), R(x, y, 0, 1 - t, 0.3, 1)) },
  C: { w: 0.82, d: (x, y, t) => max(RR(x, y, 0, 0, 0.82, 1, 0.41, t), -R(x, y, 0.46, t + 0.07, 1.2, 1 - t - 0.07)) },
  D: { w: 0.8, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), RR(x, y, 0, 0, 0.8, 1, 0.36, t), R(x, y, 0, 0, 0.4, t), R(x, y, 0, 1 - t, 0.4, 1)) },
  E: { w: 0.64, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), R(x, y, 0, 0, 0.64, t), R(x, y, 0, 0.5 - t * 0.5, 0.58, 0.5 + t * 0.5), R(x, y, 0, 1 - t, 0.64, 1)) },
  F: { w: 0.6, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), R(x, y, 0, 0, 0.6, t), R(x, y, 0, 0.52 - t * 0.5, 0.54, 0.52 + t * 0.5)) },
  G: { w: 0.84, d: (x, y, t) => min(max(RR(x, y, 0, 0, 0.84, 1, 0.42, t), -R(x, y, 0.46, t + 0.07, 1.2, 0.5)), R(x, y, 0.46, 0.5, 0.84, 0.5 + t)) },
  H: { w: 0.78, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), R(x, y, 0.78 - t, 0, 0.78, 1), R(x, y, 0, 0.5 - t * 0.5, 0.78, 0.5 + t * 0.5)) },
  I: { w: (t) => t, d: (x, y, t) => R(x, y, 0, 0, t, 1) },
  J: { w: 0.66, d: (x, y, t) => min(R(x, y, 0.66 - t, 0, 0.66, 0.62), max(RR(x, y, 0, 0.2, 0.66, 1, 0.33, t), 0.62 - y)) },
  K: { w: 0.78, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), max(min(dg(x, y, t * 0.6, 0.66, 0.78 - t * 0.6, 0, t), dg(x, y, 0.3, 0.46, 0.78 - t * 0.6, 1, t)), t * 0.5 - x, x - 0.78)) },
  L: { w: 0.6, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), R(x, y, 0, 1 - t, 0.6, 1)) },
  M: { w: 0.98, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), R(x, y, 0.98 - t, 0, 0.98, 1), clipX(min(dg(x, y, t * 0.5, 0, 0.49, 0.74, t, 0, 0.76), dg(x, y, 0.98 - t * 0.5, 0, 0.49, 0.74, t, 0, 0.76)), x, 0.98)) },
  N: { w: 0.8, d: (x, y, t) => min(R(x, y, 0, 0, t, 1), R(x, y, 0.8 - t, 0, 0.8, 1), clipX(dg(x, y, t * 0.5, 0, 0.8 - t * 0.5, 1, t), x, 0.8)) },
  O: { w: 0.9, d: ring },
  P: { w: 0.72, d: (x, y, t) => pBowl(x, y, t, 0.72) },
  Q: { w: 0.9, d: (x, y, t) => min(ring(x, y, t), dg(x, y, 0.56, 0.72, 0.9, 1.08, t, 0.6, 1.08)) },
  R: { w: 0.76, d: (x, y, t) => min(pBowl(x, y, t, 0.72), clipX(dg(x, y, 0.34, 0.58, 0.76 - t * 0.55, 1, t, 0.58, 1), x, 0.76)) },
  S: { w: 0.72, d: sGlyph },
  T: { w: 0.74, d: (x, y, t) => min(R(x, y, 0, 0, 0.74, t), R(x, y, 0.37 - t * 0.5, 0, 0.37 + t * 0.5, 1)) },
  U: { w: 0.78, d: (x, y, t) => max(RR(x, y, 0, -0.6, 0.78, 1, 0.36, t), -y) },
  V: { w: 0.84, d: (x, y, t) => clipX(min(dg(x, y, t * 0.55, 0, 0.42, 1, t), dg(x, y, 0.84 - t * 0.55, 0, 0.42, 1, t)), x, 0.84) },
  W: {
    w: 1.14,
    d: (x, y, t) =>
      clipX(min(dg(x, y, t * 0.55, 0, 0.285, 1, t), dg(x, y, 0.57, 0, 0.285, 1, t), dg(x, y, 0.57, 0, 0.855, 1, t), dg(x, y, 1.14 - t * 0.55, 0, 0.855, 1, t)), x, 1.14),
  },
  X: { w: 0.8, d: (x, y, t) => clipX(min(dg(x, y, t * 0.55, 0, 0.8 - t * 0.55, 1, t), dg(x, y, 0.8 - t * 0.55, 0, t * 0.55, 1, t)), x, 0.8) },
  Y: { w: 0.8, d: (x, y, t) => min(clipX(min(dg(x, y, t * 0.55, 0, 0.4, 0.54, t, 0, 0.56), dg(x, y, 0.8 - t * 0.55, 0, 0.4, 0.54, t, 0, 0.56)), x, 0.8), R(x, y, 0.4 - t * 0.5, 0.5, 0.4 + t * 0.5, 1)) },
  Z: { w: 0.72, d: (x, y, t) => min(R(x, y, 0, 0, 0.72, t), R(x, y, 0, 1 - t, 0.72, 1), clipX(dg(x, y, 0.72 - t * 0.6, t * 0.5, t * 0.6, 1 - t * 0.5, t), x, 0.72)) },
  '0': { w: 0.72, d: (x, y, t) => RR(x, y, 0, 0, 0.72, 1, 0.36, t) },
  '1': { w: 0.56, d: (x, y, t) => min(R(x, y, 0.56 - t, 0, 0.56, 1), max(sdFlatStroke(x, y, 0.04, 0.34, 0.56 - t * 0.5, -0.02, t), -y)) },
  '2': {
    w: 0.7,
    d: (x, y, t) =>
      min(max(RR(x, y, 0, 0, 0.7, 0.6, 0.28, t), -R(x, y, -1, t + 0.06, 0.35, 2), y - 0.42), clipX(dg(x, y, 0.7 - t * 0.55, 0.36, t * 0.55, 1 - t * 0.5, t, 0.3, 1), x, 0.7), R(x, y, 0, 1 - t, 0.7, 1)),
  },
  '3': {
    w: 0.68,
    d: (x, y, t) =>
      max(
        min(
          max(RR(x, y, 0, 0, 0.66, 0.5 + t * 0.5, 0.24, t), -R(x, y, -1, t + 0.06, 0.33, 0.5 - t * 0.5)),
          max(RR(x, y, 0, 0.5 - t * 0.5, 0.68, 1, 0.26, t), -R(x, y, -1, 0.5 + t * 0.5, 0.33, 1 - t - 0.06)),
        ),
        -R(x, y, -1, 0.5 - t * 0.5 - 0.01, 0.2, 0.5 + t * 0.5 + 0.01),
      ),
  },
  '4': { w: 0.76, d: (x, y, t) => min(R(x, y, 0.52, 0, 0.52 + t, 1), R(x, y, 0, 0.66, 0.76, 0.66 + t), max(dg(x, y, 0.52 + t * 0.5, 0, t * 0.5, 0.7, t, 0, 0.66 + t), -x)) },
  '5': { w: 0.7, d: (x, y, t) => min(R(x, y, 0, 0, 0.7, t), R(x, y, 0, 0, t, 0.48), max(RR(x, y, 0, 0.4, 0.7, 1, 0.28, t), -R(x, y, -1, 0.4 + t, 0.35, 1 - t - 0.06))) },
  '6': { w: 0.72, d: six },
  '7': { w: 0.68, d: (x, y, t) => min(R(x, y, 0, 0, 0.68, t), clipX(dg(x, y, 0.68 - t * 0.55, t * 0.5, 0.18, 1, t), x, 0.68)) },
  '8': { w: 0.72, d: (x, y, t) => min(RR(x, y, 0.03, 0, 0.69, 0.5 + t * 0.5, 0.24, t), RR(x, y, 0, 0.5 - t * 0.5, 0.72, 1, 0.27, t)) },
  '9': { w: 0.72, d: (x, y, t) => six(0.72 - x, 1 - y, t) },
  ' ': { w: 0.3, d: () => 1e3 },
  '.': { w: (t) => t * 1.15, d: (x, y, t) => R(x, y, 0, 1 - t * 1.15, t * 1.15, 1) },
  '-': { w: 0.46, d: (x, y, t) => R(x, y, 0, 0.5 - t * 0.5, 0.46, 0.5 + t * 0.5) },
  '/': { w: 0.52, d: (x, y, t) => clipX(dg(x, y, t * 0.5, 1, 0.52 - t * 0.5, 0, t), x, 0.52) },
  ':': { w: (t) => t * 1.15, d: (x, y, t) => min(R(x, y, 0, 0.28, t * 1.15, 0.28 + t * 1.15), R(x, y, 0, 1 - t * 1.15, t * 1.15, 1)) },
  '+': { w: 0.64, d: (x, y, t) => min(R(x, y, 0, 0.5 - t * 0.5, 0.64, 0.5 + t * 0.5), R(x, y, 0.32 - t * 0.5, 0.18, 0.32 + t * 0.5, 0.82)) },
  '×': { w: 0.62, d: (x, y, t) => min(sdFlatStroke(x, y, 0.06, 0.24, 0.56, 0.76, t), sdFlatStroke(x, y, 0.56, 0.24, 0.06, 0.76, t)) },
  '#': {
    w: 0.7,
    d: (x, y, t) => min(R(x, y, 0.16, 0.06, 0.16 + t, 0.94), R(x, y, 0.54 - t, 0.06, 0.54, 0.94), R(x, y, 0, 0.3 - t * 0.5, 0.7, 0.3 + t * 0.5), R(x, y, 0, 0.7 - t * 0.5, 0.7, 0.7 + t * 0.5)),
  },
  _: { w: 0.7, d: (x, y, t) => R(x, y, 0, 1.06, 0.7, 1.06 + t * 0.8) },
  // Opt-in mixed-case lowercase a-z (x-height top at XH = 0.28, descender at DESC = 1.24)
  a: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      const ts = min(t * 0.78, 0.18);
      return min(
        max(RR(x, y, 0.04, XH, 0.64, 0.64, 0.24, ts), -R(x, y, -1, XH + ts, 0.34, 0.58), y - 0.52),
        R(x, y, 0.64 - tl, 0.42, 0.64, 1),
        RR(x, y, 0, 0.56, 0.64, 1, 0.21, ts),
      );
    },
  },
  b: { w: 0.66, d: (x, y, t) => { const tl = t * 0.85; return min(R(x, y, 0, 0, tl, 1), RR(x, y, 0, XH, 0.66, 1, 0.3, tl)); } },
  c: { w: 0.6, d: (x, y, t) => { const tl = t * 0.85; return max(RR(x, y, 0, XH, 0.6, 1, 0.3, tl), -R(x, y, 0.34, XH + tl + 0.03, 1, 1 - tl - 0.03)); } },
  d: { w: 0.66, d: (x, y, t) => { const tl = t * 0.85; return min(R(x, y, 0.66 - tl, 0, 0.66, 1), RR(x, y, 0, XH, 0.66, 1, 0.3, tl)); } },
  e: {
    w: 0.62,
    d: (x, y, t) => {
      const ts = min(t * 0.78, 0.18);
      return min(
        max(RR(x, y, 0, XH, 0.62, 1, 0.3, ts), -R(x, y, 0.34, 0.64, 1, 1 - ts - 0.03)),
        max(R(x, y, 0, 0.64 - ts * 0.5, 0.62, 0.64 + ts * 0.5), sdRoundRect(x, y, 0, XH, 0.62, 1, 0.3)),
      );
    },
  },
  f: {
    w: 0.44,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        max(RR(x, y, 0.14, 0, 0.68, 0.55, 0.22, tl), y - 0.28, x - 0.44),
        R(x, y, 0.14, 0.18, 0.14 + tl, 1),
        R(x, y, 0, XH, 0.42, XH + tl),
      );
    },
  },
  g: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        RR(x, y, 0, XH, 0.64, 0.96, 0.28, tl),
        R(x, y, 0.64 - tl, XH, 0.64, 1.06),
        max(RR(x, y, 0.02, 0.72, 0.64, DESC, 0.26, tl), 0.98 - y),
      );
    },
  },
  h: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(R(x, y, 0, 0, tl, 1), max(RR(x, y, 0, XH, 0.64, 1.2, 0.28, tl), y - 0.65), R(x, y, 0.64 - tl, 0.54, 0.64, 1));
    },
  },
  i: { w: (t) => t, d: (x, y, t) => min(R(x, y, 0, 0.04, t, 0.04 + t), R(x, y, 0, XH, t, 1)) },
  j: {
    w: (t) => max(0.34, t * 1.6),
    d: (x, y, t) => {
      const w = max(0.34, t * 1.6);
      return min(R(x, y, w - t, 0.04, w, 0.04 + t), R(x, y, w - t, XH, w, 1), max(RR(x, y, w - 0.56, 0.72, w, DESC, 0.22, t), 0.96 - y, -x));
    },
  },
  k: {
    w: 0.6,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        R(x, y, 0, 0, tl, 1),
        max(min(dg(x, y, tl * 0.5, 0.72, 0.58 - tl * 0.5, XH, tl, XH, 0.76), dg(x, y, 0.2, 0.58, 0.6 - tl * 0.5, 1, tl, 0.56, 1)), tl * 0.4 - x, x - 0.6),
      );
    },
  },
  l: { w: (t) => t, d: (x, y, t) => R(x, y, 0, 0, t, 1) },
  m: {
    w: 0.94,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        R(x, y, 0, XH, tl, 1),
        R(x, y, 0.47 - tl * 0.5, 0.48, 0.47 + tl * 0.5, 1),
        R(x, y, 0.94 - tl, 0.48, 0.94, 1),
        max(RR(x, y, 0, XH, 0.47 + tl * 0.5, 1.1, 0.22, tl), y - 0.6),
        max(RR(x, y, 0.47 - tl * 0.5, XH, 0.94, 1.1, 0.22, tl), y - 0.6),
      );
    },
  },
  n: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(R(x, y, 0, XH, tl, 1), max(RR(x, y, 0, XH, 0.64, 1.2, 0.28, tl), y - 0.65), R(x, y, 0.64 - tl, 0.54, 0.64, 1));
    },
  },
  o: { w: 0.66, d: (x, y, t) => RR(x, y, 0, XH, 0.66, 1, 0.31, t * 0.85) },
  p: { w: 0.66, d: (x, y, t) => { const tl = t * 0.85; return min(R(x, y, 0, XH, tl, DESC), RR(x, y, 0, XH, 0.66, 1, 0.3, tl)); } },
  q: { w: 0.66, d: (x, y, t) => { const tl = t * 0.85; return min(R(x, y, 0.66 - tl, XH, 0.66, DESC), RR(x, y, 0, XH, 0.66, 1, 0.3, tl)); } },
  r: {
    w: 0.44,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(R(x, y, 0, XH, tl, 1), max(RR(x, y, 0, XH, 0.56, 0.88, 0.22, tl), y - 0.55, x - 0.44));
    },
  },
  s: {
    w: 0.58,
    d: (x, y, t) => {
      const ts = min(t * 0.78, 0.18);
      const my = (XH + 1) * 0.5;
      return min(
        max(RR(x, y, 0, XH, 0.58, my + ts * 0.5, 0.18, ts), -R(x, y, 0.29, XH + ts, 1, my - ts * 0.5 + 0.01)),
        max(RR(x, y, 0, my - ts * 0.5, 0.58, 1, 0.18, ts), -R(x, y, -1, my + ts * 0.5 - 0.01, 0.29, 1 - ts)),
      );
    },
  },
  t: {
    w: 0.44,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        R(x, y, 0.14, 0.08, 0.14 + tl, 0.84),
        R(x, y, 0, XH, 0.44, XH + tl),
        max(RR(x, y, 0.14, 0.55, 0.64, 1, 0.2, tl), 0.78 - y, x - 0.44),
      );
    },
  },
  u: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(R(x, y, 0, XH, tl, 0.72), max(RR(x, y, 0, 0.1, 0.64, 1, 0.28, tl), 0.64 - y), R(x, y, 0.64 - tl, XH, 0.64, 1));
    },
  },
  v: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return clipX(min(dg(x, y, tl * 0.55, XH, 0.32, 1, tl, XH, 1), dg(x, y, 0.64 - tl * 0.55, XH, 0.32, 1, tl, XH, 1)), x, 0.64);
    },
  },
  w: {
    w: 0.92,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return clipX(
        min(
          dg(x, y, tl * 0.55, XH, 0.23, 1, tl, XH, 1),
          dg(x, y, 0.46, XH, 0.23, 1, tl, XH, 1),
          dg(x, y, 0.46, XH, 0.69, 1, tl, XH, 1),
          dg(x, y, 0.92 - tl * 0.55, XH, 0.69, 1, tl, XH, 1),
        ),
        x,
        0.92,
      );
    },
  },
  x: {
    w: 0.62,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return clipX(min(dg(x, y, tl * 0.55, XH, 0.62 - tl * 0.55, 1, tl, XH, 1), dg(x, y, 0.62 - tl * 0.55, XH, tl * 0.55, 1, tl, XH, 1)), x, 0.62);
    },
  },
  y: {
    w: 0.64,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return clipX(
        min(
          dg(x, y, tl * 0.55, XH, 0.32, 1, tl, XH, 1),
          dg(x, y, 0.64 - tl * 0.55, XH, 0.32, 1, tl, XH, 1),
          dg(x, y, 0.32, 0.92, 0.12, DESC, tl, 0.92, DESC),
        ),
        x,
        0.64,
      );
    },
  },
  z: {
    w: 0.56,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        R(x, y, 0, XH, 0.56, XH + tl),
        R(x, y, 0, 1 - tl, 0.56, 1),
        clipX(dg(x, y, 0.56 - tl * 0.55, XH + tl * 0.4, tl * 0.55, 1 - tl * 0.4, tl, XH, 1), x, 0.56),
      );
    },
  },
  // Display punctuation & symbols (always enabled, even when mixedCase=false): , ' " ! ? ( ) & % @ ; $
  ',': {
    w: (t) => t * 1.2,
    d: (x, y, t) => min(R(x, y, 0, 1 - t * 1.1, t * 1.1, 1), dg(x, y, t * 0.75, 0.95, 0, DESC, t * 0.72, 0.9, DESC)),
  },
  "'": { w: (t) => t * 1.15, d: (x, y, t) => R(x, y, 0, 0, t * 1.1, 0.34) },
  '"': { w: (t) => t * 2.75, d: (x, y, t) => min(R(x, y, 0, 0, t * 1.05, 0.34), R(x, y, t * 1.7, 0, t * 2.75, 0.34)) },
  '!': { w: (t) => t * 1.15, d: (x, y, t) => min(R(x, y, 0, 0, t * 1.15, 0.72), R(x, y, 0, 1 - t * 1.15, t * 1.15, 1)) },
  '?': {
    w: 0.62,
    d: (x, y, t) => {
      const tl = t * 0.85;
      return min(
        max(RR(x, y, 0, 0, 0.62, 0.54, 0.27, tl), -R(x, y, -1, tl + 0.05, 0.31, 0.54)),
        R(x, y, 0.31 - tl * 0.5, 0.48, 0.31 + tl * 0.5, 0.72),
        R(x, y, 0.31 - tl * 0.55, 1 - tl * 1.1, 0.31 + tl * 0.55, 1),
      );
    },
  },
  '(': { w: 0.38, d: (x, y, t) => max(RR(x, y, 0.04, -0.04, 0.84, 1.14, 0.4, t * 0.85), x - 0.36, -y - 0.02, y - 1.12) },
  ')': { w: 0.38, d: (x, y, t) => max(RR(x, y, -0.46, -0.04, 0.34, 1.14, 0.4, t * 0.85), 0.02 - x, -y - 0.02, y - 1.12) },
  '&': {
    w: 0.78,
    d: (x, y, t) => {
      const ts = min(t * 0.78, 0.18);
      return min(
        RR(x, y, 0.08, 0, 0.56, 0.48, 0.22, ts),
        max(RR(x, y, 0, 0.42, 0.64, 1, 0.28, ts), -R(x, y, 0.44, 0.48, 1, 0.74)),
        clipX(dg(x, y, 0.14, 0.28, 0.74, 1, ts, 0.22, 1), x, 0.78),
      );
    },
  },
  '%': {
    w: 0.84,
    d: (x, y, t) => {
      const ts = min(t * 0.78, 0.18);
      return min(RR(x, y, 0, 0, 0.38, 0.42, 0.19, ts), RR(x, y, 0.46, 0.58, 0.84, 1, 0.19, ts), clipX(dg(x, y, 0.14, 1, 0.7, 0, ts), x, 0.84));
    },
  },
  '@': {
    w: 0.92,
    d: (x, y, t) => {
      const ts = min(t * 0.78, 0.18);
      return min(
        max(RR(x, y, 0, 0, 0.92, 1.04, 0.44, ts), -R(x, y, 0.62, 0.66, 1.1, 0.92)),
        RR(x, y, 0.24, 0.26, 0.68, 0.74, 0.21, ts),
        R(x, y, 0.68 - ts, 0.28, 0.68, 0.76),
        R(x, y, 0.68 - ts, 0.66, 0.92, 0.66 + ts),
      );
    },
  },
  ';': {
    w: (t) => t * 1.2,
    d: (x, y, t) =>
      min(
        R(x, y, 0, 0.28, t * 1.15, 0.28 + t * 1.15),
        R(x, y, 0, 1 - t * 1.1, t * 1.1, 1),
        dg(x, y, t * 0.75, 0.95, 0, DESC, t * 0.72, 0.9, DESC),
      ),
  },
  $: {
    w: 0.72,
    d: (x, y, t) => {
      const bv = min(t * 0.65, 0.15);
      return min(sGlyph(x, y, t), R(x, y, 0.36 - bv * 0.5, -0.08, 0.36 + bv * 0.5, 1.08));
    },
  },
};

function clampWeight(w: number | undefined): number {
  const v = w ?? 0.2;
  return v < 0.12 ? 0.12 : v > 0.32 ? 0.32 : v;
}

function glyphDef(ch: string, mixedCase = false): GlyphDef {
  if (mixedCase) return GLYPHS[ch] ?? GLYPHS[ch.toUpperCase()] ?? GLYPHS[' '];
  const key = GROTESK_CHARSET.includes(ch) ? ch : ch.toUpperCase();
  return (GROTESK_CHARSET.includes(key) ? GLYPHS[key] : undefined) ?? GLYPHS[' '];
}

function glyphAdvance(def: GlyphDef, t: number): number {
  return typeof def.w === 'number' ? def.w : def.w(t);
}

/** Razor spike triangles (flat `[x,y]*3` lists) grown from the cap/base terminals of a glyph. */
const SPIKE_CACHE = new Map<string, readonly (readonly number[])[]>();

function glyphSpikes(ch: string, def: GlyphDef, t: number, mixedCase: boolean): readonly (readonly number[])[] {
  const key = `${ch}|${t}|${mixedCase ? 1 : 0}`;
  const hit = SPIKE_CACHE.get(key);
  if (hit) return hit;
  const w = glyphAdvance(def, t);
  const len = 0.3 + t * 0.5;
  const out: number[][] = [];
  for (const top of [true, false]) {
    const row = top ? t * 0.5 : 1 - t * 0.5;
    const base = top ? t * 0.3 : 1 - t * 0.3;
    const tipY = top ? -len : 1 + len;
    let a = -1;
    for (let i = 0; i <= Math.ceil(w / 0.01) + 1; i++) {
      const u = i * 0.01;
      const inside = u <= w && def.d(u, row, t) < -t * 0.2;
      if (inside && a < 0) a = u;
      if (!inside && a >= 0) {
        const b = u - 0.01;
        if (b - a <= t * 2.2) out.push([a, base, b, base, (a + b) * 0.5, tipY]);
        else out.push([a, base, a + t, base, a - len * 0.25, tipY], [b - t, base, b, base, b + len * 0.25, tipY]);
        a = -1;
      }
    }
  }
  SPIKE_CACHE.set(key, out);
  return out;
}

/**
 * Glyph SDF in em units (cap height `1`, y down, origin at the glyph's top-left) for `weight` and
 * `variant`. Unknown characters are blank (large positive distance).
 */
export function evalGroteskGlyphSdf(
  ch: string, u: number, v: number, weight = 0.2, variant: GroteskVariant = 'solid', mixedCase = false,
): number {
  const t = clampWeight(weight);
  const def = glyphDef(ch, mixedCase);
  const d = def.d(u, v, t);
  if (variant === 'inline') return max(d, -(Math.abs(d + t * 0.5) - t * 0.09));
  if (variant === 'cutout') return Math.abs(d + t * 0.11) - t * 0.11;
  if (variant === 'spiked' && d < 1e2) {
    let s = d;
    for (const tri of glyphSpikes(ch, def, t, mixedCase)) s = min(s, sdPolyFlat(u, v, tri));
    return s;
  }
  return d;
}

interface GroteskLayout {
  readonly chars: readonly string[];
  readonly offs: readonly number[];
  readonly ws: readonly number[];
  readonly runEm: number;
  readonly t: number;
}

function layoutGrotesk(text: string, opts: GroteskTextOptions): GroteskLayout {
  const t = clampWeight(opts.weight);
  const tr = opts.trackingFrac ?? 0.07;
  const mixedCase = Boolean(opts.mixedCase);
  const chars = [...text];
  const offs: number[] = [];
  const ws: number[] = [];
  let pen = 0;
  for (let i = 0; i < chars.length; i++) {
    const w = glyphAdvance(glyphDef(chars[i], mixedCase), t);
    offs.push(pen);
    ws.push(w);
    pen += w + (i + 1 < chars.length ? tr : 0);
  }
  return { chars, offs, ws, runEm: pen, t };
}

export function measureGroteskText(text: string, opts: GroteskTextOptions): GroteskTextMetrics {
  const advancePx = layoutGrotesk(text, opts).runEm * opts.capHeightPx;
  const [widthPx, heightPx] = posterRunBox(advancePx, opts.capHeightPx, opts.orientation ?? 'horizontal');
  return { advancePx, widthPx, heightPx };
}

function evalLayoutSdf(px: number, py: number, x0: number, y0: number, lay: GroteskLayout, opts: GroteskTextOptions): number {
  const cap = opts.capHeightPx;
  const [lu, lv] = posterRunLocal(px, py, x0, y0, lay.runEm * cap, cap, opts.orientation ?? 'horizontal');
  const u = lu / cap;
  const v = lv / cap;
  const reach = 0.65;
  const out = max(-v - reach, v - 1 - reach, -u - reach, u - lay.runEm - reach);
  if (out > 0) return out * cap;
  const variant = opts.variant ?? 'solid';
  const mixedCase = Boolean(opts.mixedCase);
  let best = 1e3;
  for (let i = 0; i < lay.chars.length; i++) {
    const o = lay.offs[i];
    if (u < o - reach || u > o + lay.ws[i] + reach) continue;
    const d = evalGroteskGlyphSdf(lay.chars[i], u - o, v, lay.t, variant, mixedCase);
    if (d < best) best = d;
  }
  return best * cap;
}

/** Signed distance (px, `< 0` inside ink) to a text run whose rotated bounding box starts at `(x0, y0)`. */
export function evalGroteskTextSdf(px: number, py: number, x0: number, y0: number, text: string, opts: GroteskTextOptions): number {
  return evalLayoutSdf(px, py, x0, y0, layoutGrotesk(text, opts), opts);
}

/** Composite the run into an RGBA8 plate with 1px analytic AA. Returns run metrics. */
export function drawGroteskTextRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  text: string,
  rgb: PosterRgb,
  opts: GroteskTextOptions & { readonly opacity?: number },
): GroteskTextMetrics {
  const lay = layoutGrotesk(text, opts);
  const m = measureGroteskText(text, opts);
  const pad = Math.ceil(opts.capHeightPx * (opts.variant === 'spiked' ? 0.5 : 0.36)) + 2;
  const ax = Math.max(0, Math.floor(x0 - pad));
  const ay = Math.max(0, Math.floor(y0 - pad));
  const bx = Math.min(canvasW, Math.ceil(x0 + m.widthPx + pad));
  const by = Math.min(canvasH, Math.ceil(y0 + m.heightPx + pad));
  const op = opts.opacity ?? 1;
  for (let y = ay; y < by; y++) {
    for (let x = ax; x < bx; x++) {
      const c = sdfCoverage(evalLayoutSdf(x + 0.5, y + 0.5, x0, y0, lay, opts)) * op;
      if (c > 0) blendRgbaPixel(rgba, (y * canvasW + x) * 4, rgb, c);
    }
  }
  return m;
}

/**
 * T4 Modular Geometric Hangul (`posterKitHangul.ts`).
 *
 * Every precomposed syllable (`U+AC00..U+D7A3`) is decomposed into choseong / jungseong /
 * jongseong and assembled from exact rect / flat-stroke / ring SDFs inside a unit em block
 * (y down). Double and cluster consonants (`ㄲ ㄳ ㄺ ...`) split their slot in two. `ㅇ` may be
 * drawn as a ring or as a bead ring ornament (`evalBeadRingSdf`). Strings like `'서울'`,
 * `'조형'`, `'사쿠그라'`, `'빛'` lock up horizontally or stack vertically.
 */
import { PI, TAU, atan2, sin } from './detMath.ts';
import { paintSdfRgba, sdFlatStroke, sdRect, type PosterRgb } from './posterKit.ts';

export type HangulIeungStyle = 'ring' | 'beads';
/** Slot rectangle `[x0, y0, x1, y1]` in em units. */
export type HangulRect = readonly [number, number, number, number];

export interface HangulLockupOptions {
  /** Syllable block size in px (square). */
  readonly sizePx: number;
  /** Stroke as a fraction of the block (clamped `0.05..0.16`, default `0.09`). */
  readonly weight?: number;
  /** Gap between blocks as a fraction of `sizePx` (default `0.08`). */
  readonly trackingFrac?: number;
  /** `vertical` stacks upright blocks top -> bottom (traditional sero-sseugi). */
  readonly orientation?: 'horizontal' | 'vertical';
  readonly ieung?: HangulIeungStyle;
  readonly opacity?: number;
}

export const HANGUL_PRESET_STRINGS = ['서울', '조형', '사쿠그라', '빛', '서울 조형'] as const;

export const HANGUL_CHOSEONG = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ';
export const HANGUL_JUNGSEONG = 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ';
/** Index 0 (no final) is the placeholder space. */
export const HANGUL_JONGSEONG = ' ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ';

const PAIRS: Readonly<Record<string, string>> = {
  ㄲ: 'ㄱㄱ', ㄸ: 'ㄷㄷ', ㅃ: 'ㅂㅂ', ㅆ: 'ㅅㅅ', ㅉ: 'ㅈㅈ', ㄳ: 'ㄱㅅ', ㄵ: 'ㄴㅈ', ㄶ: 'ㄴㅎ',
  ㄺ: 'ㄹㄱ', ㄻ: 'ㄹㅁ', ㄼ: 'ㄹㅂ', ㄽ: 'ㄹㅅ', ㄾ: 'ㄹㅌ', ㄿ: 'ㄹㅍ', ㅀ: 'ㄹㅎ', ㅄ: 'ㅂㅅ',
};
const COMPOUND_VOWELS: Readonly<Record<string, readonly [string, string]>> = {
  ㅘ: ['ㅗ', 'ㅏ'], ㅙ: ['ㅗ', 'ㅐ'], ㅚ: ['ㅗ', 'ㅣ'], ㅝ: ['ㅜ', 'ㅓ'], ㅞ: ['ㅜ', 'ㅔ'], ㅟ: ['ㅜ', 'ㅣ'], ㅢ: ['ㅡ', 'ㅣ'],
};
const VERTICAL_VOWELS = 'ㅏㅐㅑㅒㅓㅔㅕㅖㅣ';
const HORIZONTAL_VOWELS = 'ㅗㅛㅜㅠㅡ';

const R = sdRect;
const min = Math.min;
const max = Math.max;

function clampWeight(w: number | undefined): number {
  const v = w ?? 0.09;
  return v < 0.05 ? 0.05 : v > 0.16 ? 0.16 : v;
}

/** Ring of `count` round beads (radius `beadR`) on a circle of radius `ringR`; nearest-3 analytic min. */
export function evalBeadRingSdf(px: number, py: number, cx: number, cy: number, ringR: number, count: number, beadR: number, rot = -PI * 0.5): number {
  const n = Math.max(1, Math.floor(count));
  const step = TAU / n;
  const k = Math.round((atan2(py - cy, px - cx) - rot) / step);
  let best = Infinity;
  for (let j = k - 1; j <= k + 1; j++) {
    const a = rot + j * step;
    const dx = px - (cx + sin(a + PI * 0.5) * ringR);
    const dy = py - (cy + sin(a) * ringR);
    const d = Math.sqrt(dx * dx + dy * dy) - beadR;
    if (d < best) best = d;
  }
  return best;
}

export function drawBeadRingRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  cx: number,
  cy: number,
  ringR: number,
  count: number,
  beadR: number,
  rgb: PosterRgb,
  opts: { readonly rot?: number; readonly opacity?: number } = {},
): number {
  const e = ringR + beadR + 1;
  return paintSdfRgba(rgba, canvasW, canvasH, cx - e, cy - e, cx + e, cy + e, (x, y) => evalBeadRingSdf(x, y, cx, cy, ringR, count, beadR, opts.rot), rgb, opts.opacity ?? 1);
}

/** Flat stroke extended past both ends and clipped to the slot rect (crisp horizontal terminals). */
function diag(x: number, y: number, ax: number, ay: number, bx: number, by: number, t: number, r: HangulRect): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l = Math.sqrt(dx * dx + dy * dy) || 1;
  const e = 0.3 / l;
  return max(sdFlatStroke(x, y, ax - dx * e, ay - dy * e, bx + dx * e, by + dy * e, t * 1.05), R(x, y, r[0], r[1], r[2], r[3]));
}

function siot(x: number, y: number, r: HangulRect, t: number): number {
  const xc = (r[0] + r[2]) * 0.5;
  return min(diag(x, y, xc, r[1], r[0] + t * 0.5, r[3], t, r), diag(x, y, xc, r[1], r[2] - t * 0.5, r[3], t, r));
}

function ieung(x: number, y: number, r: HangulRect, t: number, style: HangulIeungStyle): number {
  const cx = (r[0] + r[2]) * 0.5;
  const cy = (r[1] + r[3]) * 0.5;
  const rad = Math.max(t, min(r[2] - r[0], r[3] - r[1]) * 0.5 - t * 0.5);
  if (style === 'beads') {
    const bead = t * 0.62;
    return evalBeadRingSdf(x, y, cx, cy, rad, Math.max(8, Math.round((TAU * rad) / (bead * 2.6))), bead);
  }
  const dx = x - cx;
  const dy = y - cy;
  return Math.abs(Math.sqrt(dx * dx + dy * dy) - rad) - t * 0.5;
}

function consonant(j: string, x: number, y: number, r: HangulRect, t0: number, style: HangulIeungStyle): number {
  const pair = PAIRS[j];
  if (pair) {
    const g = t0 * 0.7;
    const xm = (r[0] + r[2]) * 0.5;
    return min(consonant(pair[0], x, y, [r[0], r[1], xm - g * 0.5, r[3]], t0, style), consonant(pair[1], x, y, [xm + g * 0.5, r[1], r[2], r[3]], t0, style));
  }
  const [x0, y0, x1, y1] = r;
  const w = x1 - x0;
  const h = y1 - y0;
  const t = min(t0, h / 5, w / 3.2);
  const xc = (x0 + x1) * 0.5;
  const ym = (y0 + y1) * 0.5;
  const top = R(x, y, x0, y0, x1, y0 + t);
  const bot = R(x, y, x0, y1 - t, x1, y1);
  const left = R(x, y, x0, y0, x0 + t, y1);
  const mid = R(x, y, x0, ym - t * 0.5, x1, ym + t * 0.5);
  switch (j) {
    case 'ㄱ': return min(top, R(x, y, x1 - t, y0, x1, y1));
    case 'ㄴ': return min(left, bot);
    case 'ㄷ': return min(top, left, bot);
    case 'ㄹ': return min(top, R(x, y, x1 - t, y0, x1, ym + t * 0.5), mid, R(x, y, x0, ym - t * 0.5, x0 + t, y1), bot);
    case 'ㅁ': return max(R(x, y, x0, y0, x1, y1), -R(x, y, x0 + t, y0 + t, x1 - t, y1 - t));
    case 'ㅂ': {
      const yb = y0 + h * 0.45;
      return min(left, R(x, y, x1 - t, y0, x1, y1), R(x, y, x0, yb - t * 0.5, x1, yb + t * 0.5), bot);
    }
    case 'ㅅ': return siot(x, y, r, t);
    case 'ㅇ': return ieung(x, y, r, t, style);
    case 'ㅈ': return min(top, siot(x, y, [x0, y0 + t * 0.5, x1, y1], t));
    case 'ㅊ': {
      const yt = y0 + h * 0.22;
      return min(R(x, y, xc - t * 0.5, y0, xc + t * 0.5, yt), R(x, y, x0, yt, x1, yt + t), siot(x, y, [x0, yt + t * 0.5, x1, y1], t));
    }
    case 'ㅋ': return min(top, R(x, y, x1 - t, y0, x1, y1), R(x, y, x0, ym - t * 0.5, x1 - t, ym + t * 0.5));
    case 'ㅌ': return min(top, left, mid, bot);
    case 'ㅍ': return min(top, bot, R(x, y, x0 + w * 0.22, y0, x0 + w * 0.22 + t, y1), R(x, y, x1 - w * 0.22 - t, y0, x1 - w * 0.22, y1));
    case 'ㅎ': {
      const yb = y0 + h * 0.2;
      return min(R(x, y, xc - w * 0.2, y0, xc + w * 0.2, y0 + t), R(x, y, x0, yb, x1, yb + t), ieung(x, y, [x0 + w * 0.08, yb + t * 1.6, x1 - w * 0.08, y1], t, style));
    }
  }
  return 1e3;
}

function vowel(j: string, x: number, y: number, r: HangulRect, t: number): number {
  const [x0, y0, x1, y1] = r;
  const w = x1 - x0;
  const h = y1 - y0;
  const xc = (x0 + x1) * 0.5;
  const ym = (y0 + y1) * 0.5;
  const stem = (sx: number): number => R(x, y, sx, y0, sx + t, y1);
  const tickR = (sx: number, yy: number): number => R(x, y, sx, yy - t * 0.5, x1, yy + t * 0.5);
  const tickL = (ex: number, yy: number): number => R(x, y, x0, yy - t * 0.5, ex, yy + t * 0.5);
  const tickW = (a: number, b: number, yy: number): number => R(x, y, a, yy - t * 0.5, b, yy + t * 0.5);
  const dy = h * 0.13;
  switch (j) {
    case 'ㅣ': return stem(xc - t * 0.5);
    case 'ㅏ': { const s = x0 + w * 0.2; return min(stem(s), tickR(s + t, ym)); }
    case 'ㅑ': { const s = x0 + w * 0.2; return min(stem(s), tickR(s + t, ym - dy), tickR(s + t, ym + dy)); }
    case 'ㅓ': { const s = x1 - w * 0.2 - t; return min(stem(s), tickL(s, ym)); }
    case 'ㅕ': { const s = x1 - w * 0.2 - t; return min(stem(s), tickL(s, ym - dy), tickL(s, ym + dy)); }
    case 'ㅐ': { const s = x0 + w * 0.06; return min(stem(s), stem(x1 - t), tickW(s + t, x1 - t, ym)); }
    case 'ㅒ': { const s = x0 + w * 0.06; return min(stem(s), stem(x1 - t), tickW(s + t, x1 - t, ym - dy), tickW(s + t, x1 - t, ym + dy)); }
    case 'ㅔ': { const s = x0 + w * 0.42; return min(stem(s), stem(x1 - t), tickL(s, ym)); }
    case 'ㅖ': { const s = x0 + w * 0.42; return min(stem(s), stem(x1 - t), tickL(s, ym - dy), tickL(s, ym + dy)); }
    case 'ㅡ': return R(x, y, x0, ym - t * 0.5, x1, ym + t * 0.5);
    case 'ㅗ': return min(R(x, y, x0, y1 - t, x1, y1), R(x, y, xc - t * 0.5, y0, xc + t * 0.5, y1));
    case 'ㅛ': return min(R(x, y, x0, y1 - t, x1, y1), R(x, y, x0 + w * 0.32, y0, x0 + w * 0.32 + t, y1), R(x, y, x1 - w * 0.32 - t, y0, x1 - w * 0.32, y1));
    case 'ㅜ': return min(R(x, y, x0, y0, x1, y0 + t), R(x, y, xc - t * 0.5, y0, xc + t * 0.5, y1));
    case 'ㅠ': return min(R(x, y, x0, y0, x1, y0 + t), R(x, y, x0 + w * 0.32, y0, x0 + w * 0.32 + t, y1), R(x, y, x1 - w * 0.32 - t, y0, x1 - w * 0.32, y1));
  }
  return 1e3;
}

/**
 * Single jamo (compatibility block `ㄱ..ㅣ`) SDF in em units inside `rect` (default the unit block).
 * Compound vowels split the rect into their horizontal (lower-left) and vertical (right) parts.
 */
export function evalHangulJamoSdf(jamo: string, u: number, v: number, rect: HangulRect = [0.08, 0.08, 0.92, 0.92], weight = 0.09, ieungStyle: HangulIeungStyle = 'ring'): number {
  const t = clampWeight(weight);
  const comp = COMPOUND_VOWELS[jamo];
  if (comp) {
    const [x0, y0, x1, y1] = rect;
    const xs = x0 + (x1 - x0) * 0.62;
    return min(vowel(comp[0], u, v, [x0, y0 + (y1 - y0) * 0.45, xs - t * 0.6, y1], t), vowel(comp[1], u, v, [xs, y0, x1, y1], t));
  }
  if (HANGUL_JUNGSEONG.includes(jamo)) return vowel(jamo, u, v, rect, t);
  return consonant(jamo, u, v, rect, t, ieungStyle);
}

interface SyllableParts {
  readonly l: string;
  readonly v: string;
  readonly f: string;
}

function decompose(syl: string): SyllableParts | undefined {
  const c = syl.codePointAt(0) ?? 0;
  if (c < 0xac00 || c > 0xd7a3) return undefined;
  const k = c - 0xac00;
  const fi = k % 28;
  return { l: HANGUL_CHOSEONG[Math.floor(k / 588)], v: HANGUL_JUNGSEONG[Math.floor((k % 588) / 28)], f: fi ? HANGUL_JONGSEONG[fi] : '' };
}

/** Map a unit-layout rect into the padded block. */
function pad(r: HangulRect): HangulRect {
  const p = 0.06;
  const s = 1 - 2 * p;
  return [p + r[0] * s, p + r[1] * s, p + r[2] * s, p + r[3] * s];
}

/** Precomposed syllable SDF in em units inside the unit block (y down); bare jamo fill the block. */
export function evalHangulSyllableSdf(syl: string, u: number, v: number, weight = 0.09, ieungStyle: HangulIeungStyle = 'ring'): number {
  const parts = decompose(syl);
  const t = clampWeight(weight);
  if (!parts) return syl.trim() ? evalHangulJamoSdf(syl, u, v, pad([0, 0, 1, 1]), t, ieungStyle) : 1e3;
  const fin = parts.f !== '';
  const ff = fin ? consonant(parts.f, u, v, pad([0.1, 0.62, 0.9, 1]), t, ieungStyle) : 1e3;
  const comp = COMPOUND_VOWELS[parts.v];
  if (VERTICAL_VOWELS.includes(parts.v)) {
    const yb = fin ? 0.54 : 1;
    const ini = consonant(parts.l, u, v, pad([0, fin ? 0 : 0.06, 0.58, fin ? 0.5 : 0.94]), t, ieungStyle);
    return min(ini, vowel(parts.v, u, v, pad([0.62, 0, 1, yb]), t), ff);
  }
  if (HORIZONTAL_VOWELS.includes(parts.v)) {
    const [iy, vy0, vy1] = fin ? [0.28, 0.32, 0.54] : [0.48, 0.54, 1];
    return min(consonant(parts.l, u, v, pad([0.14, 0, 0.86, iy]), t, ieungStyle), vowel(parts.v, u, v, pad([0, vy0, 1, vy1]), t), ff);
  }
  if (comp) {
    const [iy, hy0, hy1, vy1] = fin ? [0.26, 0.3, 0.52, 0.56] : [0.46, 0.52, 1, 1];
    return min(
      consonant(parts.l, u, v, pad([0.04, 0, 0.58, iy]), t, ieungStyle),
      vowel(comp[0], u, v, pad([0, hy0, 0.66, hy1]), t),
      vowel(comp[1], u, v, pad([0.7, 0, 1, vy1]), t),
      ff,
    );
  }
  return 1e3;
}

export function measureHangulText(text: string, opts: HangulLockupOptions): { readonly widthPx: number; readonly heightPx: number } {
  const chars = [...text];
  const s = opts.sizePx;
  let run = 0;
  for (let i = 0; i < chars.length; i++) run += (chars[i] === ' ' ? 0.42 : 1) + (i + 1 < chars.length ? opts.trackingFrac ?? 0.08 : 0);
  return opts.orientation === 'vertical' ? { widthPx: s, heightPx: run * s } : { widthPx: run * s, heightPx: s };
}

/** Composite a Hangul lockup with top-left at `(x0, y0)`; returns its box. */
export function drawHangulLockupRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  text: string,
  rgb: PosterRgb,
  opts: HangulLockupOptions,
): { readonly widthPx: number; readonly heightPx: number } {
  const s = opts.sizePx;
  const vert = opts.orientation === 'vertical';
  let pen = 0;
  for (const ch of text) {
    if (ch !== ' ') {
      const bx = vert ? x0 : x0 + pen * s;
      const by = vert ? y0 + pen * s : y0;
      paintSdfRgba(rgba, canvasW, canvasH, bx - 1, by - 1, bx + s + 1, by + s + 1, (x, y) => evalHangulSyllableSdf(ch, (x - bx) / s, (y - by) / s, opts.weight, opts.ieung) * s, rgb, opts.opacity ?? 1);
    }
    pen += (ch === ' ' ? 0.42 : 1) + (opts.trackingFrac ?? 0.08);
  }
  return measureHangulText(text, opts);
}

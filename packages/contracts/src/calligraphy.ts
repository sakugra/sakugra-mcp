/**
 * Freeflowing Tapered Calligraphy Brush, Genga Pencil, Warm Rag-Paper & Bouncy Brush-Serif
 * Typography Engine (`calligraphy.ts`).
 *
 * Pure TypeScript, zero external dependencies, 100% deterministic (`detMath` + integer value noise).
 * Powers SAKUGRA's "Living Animation Desk & Genga Zine" visual language (inspired by Refero Pro
 * references: SuperrBook, Yellowbird / Gooper, MANA, and Japanese sakuga genga keyframe sheets).
 */
import { PI, TAU, cos, exp, sin } from './detMath.ts';
import { smoothstep } from './vectorSdf.ts';

const sqrt = Math.sqrt;

export interface TaperedBezierStroke {
  /** Cubic Bezier control points `[x0, y0, x1, y1, x2, y2, x3, y3]`. */
  readonly pts: readonly [number, number, number, number, number, number, number, number];
  /** Stroke half-widths `[rStart, rBelly, rEnd]` in local coordinate units. */
  readonly radii: readonly [number, number, number];
  /** Parameter `t in (0.1..0.9)` where `rBelly` peaks (default `0.45`). */
  readonly bellyT?: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Deterministic integer hash in `[0, 1]` for paper fibers, pencil graphite, and ink bristle tooth. */
export function detNoise2D(ix: number, iy: number, seed = 719): number {
  let h = (Math.imul(ix | 0, 374761393) + Math.imul(iy | 0, 668265263) + Math.imul(seed | 0, 1274126177)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1103515245);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

/** Smooth bilinear value noise in `[0, 1]`. */
export function detSmoothNoise2D(x: number, y: number, seed = 719): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const n00 = detNoise2D(ix, iy, seed);
  const n10 = detNoise2D(ix + 1, iy, seed);
  const n01 = detNoise2D(ix, iy + 1, seed);
  const n11 = detNoise2D(ix + 1, iy + 1, seed);
  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  return nx0 + (nx1 - nx0) * uy;
}

/** 3-octave Fractal Brownian Motion (`[0, 1]`) for organic sumi-ink edge tooth & watercolor washes. */
export function detFbm2D(x: number, y: number, seed = 719): number {
  return (
    0.58 * detSmoothNoise2D(x, y, seed) +
    0.29 * detSmoothNoise2D(x * 2.07 + 13.1, y * 2.07 - 7.4, seed + 31) +
    0.13 * detSmoothNoise2D(x * 4.23 - 5.7, y * 4.23 + 19.3, seed + 97)
  );
}

function evalBezierXY(
  pts: readonly [number, number, number, number, number, number, number, number],
  t: number,
): [number, number] {
  const u = 1 - t;
  const b0 = u * u * u;
  const b1 = 3 * u * u * t;
  const b2 = 3 * u * t * t;
  const b3 = t * t * t;
  return [
    b0 * pts[0] + b1 * pts[2] + b2 * pts[4] + b3 * pts[6],
    b0 * pts[1] + b1 * pts[3] + b2 * pts[5] + b3 * pts[7],
  ];
}

function evalRadiusProfile(radii: readonly [number, number, number], bellyT: number, t: number): number {
  const [r0, rMid, r1] = radii;
  if (t <= bellyT) {
    const u = smoothstep(0, Math.max(0.05, bellyT), t);
    return r0 + (rMid - r0) * u;
  }
  const u = smoothstep(bellyT, 1, t);
  return rMid + (r1 - rMid) * u;
}

export interface BakedBrushSamples {
  readonly xs: Float64Array;
  readonly ys: Float64Array;
  readonly rs: Float64Array;
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

/** Pre-bake dense samples along a `TaperedBezierStroke` for fast per-pixel SDF evaluation. */
export function bakeTaperedStroke(stroke: TaperedBezierStroke, steps = 36): BakedBrushSamples {
  const n = steps + 1;
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  const rs = new Float64Array(n);
  const belly = stroke.bellyT ?? 0.45;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const t = i / steps;
    const [x, y] = evalBezierXY(stroke.pts, t);
    const r = evalRadiusProfile(stroke.radii, belly, t);
    xs[i] = x;
    ys[i] = y;
    rs[i] = r;
    if (x - r < minX) minX = x - r;
    if (y - r < minY) minY = y - r;
    if (x + r > maxX) maxX = x + r;
    if (y + r > maxY) maxY = y + r;
  }
  return { xs, ys, rs, minX, minY, maxX, maxY };
}

/** Signed distance (`< 0` inside stroke) from `(px, py)` to a pre-baked tapered calligraphy stroke. */
export function sdBakedStroke(px: number, py: number, b: BakedBrushSamples): number {
  let best = 1e6;
  const last = b.xs.length - 1;
  for (let i = 0; i < last; i++) {
    const ax = b.xs[i];
    const ay = b.ys[i];
    const bx = b.xs[i + 1];
    const by = b.ys[i + 1];
    const dx = bx - ax;
    const dy = by - ay;
    const denom = dx * dx + dy * dy;
    const h = denom > 1e-12 ? clamp(((px - ax) * dx + (py - ay) * dy) / denom, 0, 1) : 0;
    const cx = ax + dx * h;
    const cy = ay + dy * h;
    const r = b.rs[i] + (b.rs[i + 1] - b.rs[i]) * h;
    const d = sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy)) - r;
    if (d < best) best = d;
  }
  return best;
}

export function sdBakedStrokeSet(px: number, py: number, strokes: readonly BakedBrushSamples[], smoothK = 0): number {
  let d = 1e6;
  for (let i = 0; i < strokes.length; i++) {
    const s = strokes[i];
    if (
      px < s.minX - Math.abs(d) - 0.15 ||
      px > s.maxX + Math.abs(d) + 0.15 ||
      py < s.minY - Math.abs(d) - 0.15 ||
      py > s.maxY + Math.abs(d) + 0.15
    ) {
      continue;
    }
    const cur = sdBakedStroke(px, py, s);
    if (smoothK > 1e-6 && d < 1e5) {
      const h = clamp(0.5 + (0.5 * (cur - d)) / smoothK, 0, 1);
      d = cur * (1 - h) + d * h - smoothK * h * (1 - h);
    } else if (cur < d) {
      d = cur;
    }
  }
  return d;
}

// ------------------------- Bespoke Bouncy Brush-Marker `Sakugra` Wordmark

/**
 * Hand-sculpted Gooper / Gelica-inspired bouncy calligraphy strokes for `"Sakugra"`!
 * Coordinates live in glyph-height-normalized units (`y=0` cap top, `y=1.0` baseline, `y=1.32` descender).
 */
const SAKUGRA_BRUSH_WORDMARK_LETTERS: readonly {
  readonly ch: string;
  readonly advance: number;
  readonly strokes: readonly TaperedBezierStroke[];
}[] = [
  {
    // Expressive bouncy Title-case `S` with plump bulb terminals
    ch: 'S',
    advance: 0.74,
    strokes: [
      {
        pts: [0.60, 0.22, 0.56, -0.04, 0.08, -0.02, 0.10, 0.28],
        radii: [0.115, 0.095, 0.105],
      },
      {
        pts: [0.10, 0.28, 0.12, 0.54, 0.66, 0.44, 0.64, 0.76],
        radii: [0.105, 0.118, 0.108],
      },
      {
        pts: [0.64, 0.76, 0.62, 1.04, 0.12, 1.06, 0.06, 0.80],
        radii: [0.108, 0.098, 0.122],
      },
    ],
  },
  {
    // Lowercase `a` — round warm storybook bowl + soft kicked tail
    ch: 'a',
    advance: 0.66,
    strokes: [
      {
        pts: [0.50, 0.44, 0.20, 0.24, 0.04, 0.52, 0.08, 0.78],
        radii: [0.085, 0.102, 0.105],
      },
      {
        pts: [0.08, 0.78, 0.12, 1.04, 0.44, 1.02, 0.50, 0.76],
        radii: [0.105, 0.098, 0.088],
      },
      {
        pts: [0.50, 0.34, 0.50, 0.58, 0.49, 0.84, 0.58, 0.98],
        radii: [0.104, 0.098, 0.106],
      },
    ],
  },
  {
    // Lowercase `k` — tall slightly tilted ascender + playful looped kick
    ch: 'k',
    advance: 0.64,
    strokes: [
      {
        pts: [0.12, 0.02, 0.14, 0.34, 0.13, 0.68, 0.12, 0.98],
        radii: [0.112, 0.098, 0.108],
      },
      {
        pts: [0.54, 0.34, 0.38, 0.46, 0.24, 0.58, 0.16, 0.64],
        radii: [0.108, 0.088, 0.075],
      },
      {
        pts: [0.24, 0.58, 0.36, 0.70, 0.46, 0.86, 0.58, 0.98],
        radii: [0.082, 0.102, 0.112],
      },
    ],
  },
  {
    // Lowercase `u` — soft cup bowl + bouncy right stem
    ch: 'u',
    advance: 0.66,
    strokes: [
      {
        pts: [0.10, 0.36, 0.08, 0.74, 0.12, 0.98, 0.32, 0.98],
        radii: [0.106, 0.098, 0.096],
      },
      {
        pts: [0.32, 0.98, 0.46, 0.98, 0.52, 0.82, 0.52, 0.36],
        radii: [0.096, 0.094, 0.106],
      },
      {
        pts: [0.52, 0.36, 0.52, 0.66, 0.52, 0.86, 0.58, 0.98],
        radii: [0.102, 0.096, 0.104],
      },
    ],
  },
  {
    // Lowercase `g` — iconic storybook double-story / looping brush descender!
    ch: 'g',
    advance: 0.66,
    strokes: [
      {
        pts: [0.50, 0.44, 0.22, 0.24, 0.06, 0.50, 0.08, 0.74],
        radii: [0.085, 0.102, 0.102],
      },
      {
        pts: [0.08, 0.74, 0.12, 0.98, 0.44, 0.96, 0.50, 0.72],
        radii: [0.102, 0.095, 0.088],
      },
      {
        pts: [0.52, 0.36, 0.52, 0.78, 0.54, 1.18, 0.32, 1.30],
        radii: [0.102, 0.098, 0.096],
      },
      {
        pts: [0.32, 1.30, 0.14, 1.36, 0.04, 1.24, 0.12, 1.12],
        radii: [0.096, 0.090, 0.108],
      },
    ],
  },
  {
    // Lowercase `r` — bouncy stem + generous bulb shoulder
    ch: 'r',
    advance: 0.50,
    strokes: [
      {
        pts: [0.12, 0.36, 0.13, 0.58, 0.12, 0.80, 0.12, 0.98],
        radii: [0.106, 0.098, 0.108],
      },
      {
        pts: [0.14, 0.54, 0.20, 0.34, 0.38, 0.30, 0.46, 0.42],
        radii: [0.082, 0.098, 0.114],
      },
    ],
  },
  {
    // Closing lowercase `a` with cheerful upward flick tail!
    ch: 'a',
    advance: 0.68,
    strokes: [
      {
        pts: [0.50, 0.44, 0.20, 0.24, 0.04, 0.52, 0.08, 0.78],
        radii: [0.085, 0.102, 0.105],
      },
      {
        pts: [0.08, 0.78, 0.12, 1.04, 0.44, 1.02, 0.50, 0.76],
        radii: [0.105, 0.098, 0.088],
      },
      {
        pts: [0.50, 0.34, 0.50, 0.62, 0.48, 0.90, 0.64, 0.94],
        radii: [0.104, 0.098, 0.108],
      },
    ],
  },
];

export interface BrushWordmarkOptions {
  readonly capHeightPx: number;
  readonly fillRgb: readonly [number, number, number];
  /** Optional hand-inked outline width in px (`e.g. 3.0`) and color (`#2B1A07`). */
  readonly outlinePx?: number;
  readonly outlineRgb?: readonly [number, number, number];
  /** Optional zine sticker hard offset shadow `[dxPx, dyPx]`. */
  readonly stickerShadowOffset?: readonly [number, number];
  readonly stickerShadowRgb?: readonly [number, number, number];
  /** Subtle playful baseline bounce amplitude in px (default `0.025 * capHeightPx`). */
  readonly bounceAmpPx?: number;
  /** Organic sumi ink tooth amplitude in px (default `0.35`). */
  readonly inkToothPx?: number;
}

/**
 * Render the custom bouncy Gooper/Gelica-inspired `"Sakugra"` brush wordmark onto an RGBA8 canvas!
 * Returns the rendered width in pixels.
 */
export function drawSakugraBrushWordmark(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  opts: BrushWordmarkOptions,
): number {
  const h = opts.capHeightPx;
  const bounce = opts.bounceAmpPx ?? h * 0.024;
  const allStrokes: BakedBrushSamples[] = [];
  let cursorX = x0;

  for (let i = 0; i < SAKUGRA_BRUSH_WORDMARK_LETTERS.length; i++) {
    const letter = SAKUGRA_BRUSH_WORDMARK_LETTERS[i];
    const dyBounce = sin(i * 1.35 - 0.4) * bounce;
    for (const st of letter.strokes) {
      const scaled: TaperedBezierStroke = {
        pts: [
          cursorX + st.pts[0] * h,
          y0 + st.pts[1] * h + dyBounce,
          cursorX + st.pts[2] * h,
          y0 + st.pts[3] * h + dyBounce,
          cursorX + st.pts[4] * h,
          y0 + st.pts[5] * h + dyBounce,
          cursorX + st.pts[6] * h,
          y0 + st.pts[7] * h + dyBounce,
        ],
        radii: [st.radii[0] * h, st.radii[1] * h, st.radii[2] * h],
        bellyT: st.bellyT,
      };
      allStrokes.push(bakeTaperedStroke(scaled, 34));
    }
    cursorX += letter.advance * h;
  }

  const totalW = cursorX - x0;
  const outPx = opts.outlinePx ?? 0;
  const outCol = opts.outlineRgb ?? [43, 26, 7];
  const shOff = opts.stickerShadowOffset ?? [0, 0];
  const shCol = opts.stickerShadowRgb ?? [43, 26, 7];
  const hasShadow = shOff[0] !== 0 || shOff[1] !== 0;
  const toothAmp = opts.inkToothPx ?? 0.35;

  const pad = Math.ceil(h * 0.22 + outPx + Math.abs(shOff[0]) + Math.abs(shOff[1]) + 6);
  const bx0 = Math.max(0, Math.floor(x0 - pad));
  const by0 = Math.max(0, Math.floor(y0 - pad));
  const bx1 = Math.min(canvasW - 1, Math.ceil(x0 + totalW + pad));
  const by1 = Math.min(canvasH - 1, Math.ceil(y0 + h * 1.42 + pad));
  const smoothJoin = h * 0.032;

  for (let y = by0; y <= by1; y++) {
    for (let x = bx0; x <= bx1; x++) {
      const tooth = toothAmp > 0 ? (detFbm2D(x * 0.22, y * 0.22, 409) - 0.5) * toothAmp : 0;

      // 1. Optional hard zine-sticker shadow pass
      if (hasShadow) {
        const ds = sdBakedStrokeSet(x + 0.5 - shOff[0], y + 0.5 - shOff[1], allStrokes, smoothJoin) + tooth;
        const shCov = 1 - smoothstep(outPx - 0.65, outPx + 0.65, ds);
        if (shCov > 0.01) {
          const o = (y * canvasW + x) * 4;
          rgba[o] = Math.round(rgba[o] * (1 - shCov) + shCol[0] * shCov);
          rgba[o + 1] = Math.round(rgba[o + 1] * (1 - shCov) + shCol[1] * shCov);
          rgba[o + 2] = Math.round(rgba[o + 2] * (1 - shCov) + shCol[2] * shCov);
          rgba[o + 3] = 255;
        }
      }

      // 2. Main outline + fill pass
      const d = sdBakedStrokeSet(x + 0.5, y + 0.5, allStrokes, smoothJoin) + tooth;
      if (d > outPx + 1.2) continue;

      const fillCov = 1 - smoothstep(-0.65, 0.65, d);
      let r = opts.fillRgb[0];
      let g = opts.fillRgb[1];
      let b = opts.fillRgb[2];
      let cov = fillCov;

      if (outPx > 0) {
        const outCov = 1 - smoothstep(outPx - 0.65, outPx + 0.65, d);
        r = Math.round(outCol[0] * (1 - fillCov) + opts.fillRgb[0] * fillCov);
        g = Math.round(outCol[1] * (1 - fillCov) + opts.fillRgb[1] * fillCov);
        b = Math.round(outCol[2] * (1 - fillCov) + opts.fillRgb[2] * fillCov);
        cov = Math.max(outCov, fillCov);
      }

      if (cov > 0.005) {
        const o = (y * canvasW + x) * 4;
        rgba[o] = Math.round(rgba[o] * (1 - cov) + r * cov);
        rgba[o + 1] = Math.round(rgba[o + 1] * (1 - cov) + g * cov);
        rgba[o + 2] = Math.round(rgba[o + 2] * (1 - cov) + b * cov);
        rgba[o + 3] = 255;
      }
    }
  }

  return totalW;
}

/**
 * Fill a warm unbleached animation-paper / zine-stock background (`baseRgb`) with organic
 * cotton fiber texture, optional faint horizontal sketchbook ruling, and optional Japanese
 * 3-hole ACM animation peg-bar registration punches along the top edge!
 */
export function fillGengaPaperCanvas(
  rgba: Uint8Array,
  w: number,
  h: number,
  opts: {
    baseRgb?: readonly [number, number, number];
    fiberStrength?: number;
    sketchbookRuled?: boolean;
    pegBarTop?: boolean;
    deskUnderlayRgb?: readonly [number, number, number];
  } = {},
): void {
  const base = opts.baseRgb ?? [253, 251, 247]; // #FDFBF7 warm rag paper
  const fiber = opts.fiberStrength ?? 5.5;
  const desk = opts.deskUnderlayRgb ?? [43, 26, 7];

  for (let y = 0; y < h; y++) {
    const ruledHit = opts.sketchbookRuled && y > 96 && y % 38 === 0;
    for (let x = 0; x < w; x++) {
      const grain = (detFbm2D(x * 0.08, y * 0.08, 101) - 0.5) * fiber + (detNoise2D(x, y, 303) - 0.5) * 2.2;
      let r = clamp(Math.round(base[0] + grain), 0, 255);
      let g = clamp(Math.round(base[1] + grain * 0.95), 0, 255);
      let b = clamp(Math.round(base[2] + grain * 0.85), 0, 255);

      if (ruledHit) {
        // Faint 9% warm taupe sketchbook ruling (#F2EDE9 over #FDFBF9, per SuperrBook!)
        r = Math.round(r * 0.92 + 190 * 0.08);
        g = Math.round(g * 0.92 + 178 * 0.08);
        b = Math.round(b * 0.92 + 162 * 0.08);
      }

      const o = (y * w + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = 255;
    }
  }

  // Authentic Japanese ACM animation genga sheet peg-bar holes (center round hole + 2 elongated stadium slots!)
  if (opts.pegBarTop) {
    const cy = Math.round(Math.min(34, h * 0.048));
    const cx = w * 0.5;
    const roundR = Math.max(7, Math.round(w * 0.011));
    const slotOffset = Math.round(w * 0.14);
    const slotHalfW = Math.max(14, Math.round(w * 0.022));
    const slotHalfH = Math.max(5, Math.round(roundR * 0.68));

    const by0 = Math.max(0, cy - roundR - 6);
    const by1 = Math.min(h - 1, cy + roundR + 6);
    for (let y = by0; y <= by1; y++) {
      for (let x = Math.max(0, Math.floor(cx - slotOffset - slotHalfW - 8)); x <= Math.min(w - 1, Math.ceil(cx + slotOffset + slotHalfW + 8)); x++) {
        const dCenter = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)) - roundR;
        const dLeft =
          sqrt(
            Math.max(Math.abs(x - (cx - slotOffset)) - slotHalfW, 0) ** 2 +
              Math.max(Math.abs(y - cy) - slotHalfH, 0) ** 2,
          ) +
          Math.min(Math.max(Math.abs(x - (cx - slotOffset)) - slotHalfW, Math.abs(y - cy) - slotHalfH), 0) -
          slotHalfH * 0.35;
        const dRight =
          sqrt(
            Math.max(Math.abs(x - (cx + slotOffset)) - slotHalfW, 0) ** 2 +
              Math.max(Math.abs(y - cy) - slotHalfH, 0) ** 2,
          ) +
          Math.min(Math.max(Math.abs(x - (cx + slotOffset)) - slotHalfW, Math.abs(y - cy) - slotHalfH), 0) -
          slotHalfH * 0.35;
        const d = Math.min(dCenter, dLeft, dRight);
        if (d < 1.5) {
          const holeCov = 1 - smoothstep(-0.6, 0.6, d);
          const rimCov = 1 - smoothstep(0.6, 1.5, Math.abs(d - 0.6));
          const o = (y * w + x) * 4;
          if (holeCov > 0.01) {
            rgba[o] = Math.round(rgba[o] * (1 - holeCov) + desk[0] * holeCov);
            rgba[o + 1] = Math.round(rgba[o + 1] * (1 - holeCov) + desk[1] * holeCov);
            rgba[o + 2] = Math.round(rgba[o + 2] * (1 - holeCov) + desk[2] * holeCov);
          } else if (rimCov > 0.01) {
            rgba[o] = Math.round(rgba[o] * (1 - rimCov * 0.35) + desk[0] * (rimCov * 0.35));
            rgba[o + 1] = Math.round(rgba[o + 1] * (1 - rimCov * 0.35) + desk[1] * (rimCov * 0.35));
            rgba[o + 2] = Math.round(rgba[o + 2] * (1 - rimCov * 0.35) + desk[2] * (rimCov * 0.35));
          }
        }
      }
    }
  }

  void PI;
  void TAU;
  void cos;
}

// ============================================================================
// OFFICIAL SAKUGRA HERO MARK: "KITSUNE-FUDE" (Sumi Brush-Spirit) + SVG Export
// ============================================================================

export const KITSUNE_FUDE_MAIN_STROKES: readonly TaperedBezierStroke[] = [
  { pts: [-0.46, 0.58, -0.78, 0.24, -0.52, -0.18, 0.04, -0.02], radii: [0.055, 0.235, 0.185], bellyT: 0.52 },
  { pts: [0.04, -0.02, 0.58, 0.14, 0.68, -0.44, 0.22, -0.78], radii: [0.185, 0.195, 0.018], bellyT: 0.35 },
  { pts: [-0.08, -0.04, -0.26, -0.34, -0.08, -0.66, 0.08, -0.84], radii: [0.11, 0.085, 0.012], bellyT: 0.3 },
  { pts: [-0.42, 0.54, -0.12, 0.78, 0.38, 0.68, 0.56, 0.32], radii: [0.095, 0.135, 0.016], bellyT: 0.42 },
];

export const KITSUNE_FUDE_CORE_STROKES: readonly TaperedBezierStroke[] = [
  { pts: [-0.26, 0.38, -0.48, 0.14, -0.26, -0.08, 0.10, 0.02], radii: [0.02, 0.105, 0.085], bellyT: 0.5 },
  { pts: [0.10, 0.02, 0.40, 0.10, 0.44, -0.28, 0.20, -0.54], radii: [0.085, 0.09, 0.01], bellyT: 0.35 },
];

export const KITSUNE_FUDE_PENCIL_STROKES: readonly TaperedBezierStroke[] = [
  { pts: [-0.68, 0.42, -0.62, -0.48, 0.28, -0.88, 0.68, -0.42], radii: [0.012, 0.016, 0.012] },
  { pts: [-0.58, 0.72, 0.18, 0.92, 0.78, 0.46, 0.64, -0.18], radii: [0.012, 0.015, 0.012] },
];

const BAKED_KITSUNE_MAIN = KITSUNE_FUDE_MAIN_STROKES.map((s) => bakeTaperedStroke(s, 36));
const BAKED_KITSUNE_CORE = KITSUNE_FUDE_CORE_STROKES.map((s) => bakeTaperedStroke(s, 28));
const BAKED_KITSUNE_PENCIL = KITSUNE_FUDE_PENCIL_STROKES.map((s) => bakeTaperedStroke(s, 28));

function kitsuneRawSdf(nx: number, ny: number): { mainD: number; coreD: number; penD: number } {
  const drop1 = sqrt((nx - 0.42) ** 2 + (ny + 0.78) ** 2) - 0.052;
  const drop2 = sqrt((nx - 0.56) ** 2 + (ny + 0.62) ** 2) - 0.032;
  const mainD = Math.min(sdBakedStrokeSet(nx, ny, BAKED_KITSUNE_MAIN, 0.055), drop1, drop2);
  const coreD = sdBakedStrokeSet(nx, ny, BAKED_KITSUNE_CORE, 0.04);
  const penD = sdBakedStrokeSet(nx, ny, BAKED_KITSUNE_PENCIL, 0);
  return { mainD, coreD, penD };
}

export interface KitsuneFudeSample {
  readonly sdf: number;
  readonly coreSdf: number;
  readonly pencilSdf: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  /** 0=bg, 1=sumi_body, 2=vermilion_tongue, 4=cel_spark_center */
  readonly partId: number;
  readonly rimMask: number;
  readonly gengaPencilMask: number;
  readonly sparkMask: number;
}

/**
 * Evaluate the continuous Kitsune-Fude Brush-Spirit field (`nx, ny` in `[-1.05, 1.05]`, `+y` DOWN
 * in screen/canvas coordinates) so any of the 20 deterministic Style Cartridges can shade it!
 */
export function evalKitsuneFudeField(nx: number, ny: number, pixelWorldSize = 0.005): KitsuneFudeSample {
  const c = kitsuneRawSdf(nx, ny);
  const eps = 0.004;
  const dx = kitsuneRawSdf(nx + eps, ny).mainD - kitsuneRawSdf(nx - eps, ny).mainD;
  const dy = kitsuneRawSdf(nx, ny + eps).mainD - kitsuneRawSdf(nx, ny - eps).mainD;
  const glen = sqrt(dx * dx + dy * dy);
  const pillow = clamp(-c.mainD / 0.14, 0, 1);
  let snx = glen > 1e-8 ? (dx / glen) * (1 - pillow * 0.55) : 0;
  let sny = glen > 1e-8 ? -(dy / glen) * (1 - pillow * 0.55) : 0;
  const snzRaw = sqrt(Math.max(0.08, 1 - Math.min(0.92, snx * snx + sny * sny)));
  const inv = 1 / sqrt(snx * snx + sny * sny + snzRaw * snzRaw);
  snx *= inv;
  sny *= inv;
  const snz = snzRaw * inv;

  // 4-point cel spark near `(-0.06, 0.08)`
  const sx = Math.abs(nx + 0.06);
  const sy = Math.abs(ny - 0.08);
  const sparkInside = sx * 0.25 + sy < 0.042 || sy * 0.25 + sx < 0.042;

  let partId = 0;
  if (c.mainD <= 0) {
    partId = sparkInside ? 4 : c.coreD <= 0 ? 4 : 1;
  }
  const rimMask = c.mainD <= 0 ? 1 - smoothstep(0, 0.048, -c.mainD) : 0;
  const gengaPencilMask = 1 - smoothstep(0, Math.max(0.008, pixelWorldSize * 1.8), c.penD);
  const rSpark = sqrt((nx + 0.06) ** 2 + (ny - 0.08) ** 2);
  const sparkMask = clamp(exp(-rSpark * rSpark * 14), 0, 1);

  return {
    sdf: c.mainD,
    coreSdf: c.coreD,
    pencilSdf: c.penD,
    nx: snx,
    ny: sny,
    nz: snz,
    partId,
    rimMask,
    gengaPencilMask,
    sparkMask,
  };
}

/** Convert a `TaperedBezierStroke` into a closed analytical SVG `<path d="...">` polygon! */
export function taperedStrokeToSvgPath(
  stroke: TaperedBezierStroke,
  ox: number,
  oy: number,
  scale: number,
  inflate = 0,
  steps = 28,
): string {
  const b = bakeTaperedStroke(stroke, steps);
  const n = b.xs.length;
  const leftPts: string[] = [];
  const rightPts: string[] = [];

  for (let i = 0; i < n; i++) {
    const iPrev = Math.max(0, i - 1);
    const iNext = Math.min(n - 1, i + 1);
    const tx = b.xs[iNext] - b.xs[iPrev];
    const ty = b.ys[iNext] - b.ys[iPrev];
    const tlen = sqrt(tx * tx + ty * ty) || 1;
    const nx = -ty / tlen;
    const ny = tx / tlen;
    const r = Math.max(0.001, b.rs[i] + inflate);
    const lx = ox + (b.xs[i] + nx * r) * scale;
    const ly = oy + (b.ys[i] + ny * r) * scale;
    const rx = ox + (b.xs[i] - nx * r) * scale;
    const ry = oy + (b.ys[i] - ny * r) * scale;
    leftPts.push(`${lx.toFixed(2)} ${ly.toFixed(2)}`);
    rightPts.push(`${rx.toFixed(2)} ${ry.toFixed(2)}`);
  }
  rightPts.reverse();
  return `M ${leftPts[0]} L ${leftPts.slice(1).join(' L ')} L ${rightPts.join(' L ')} Z`;
}

/** Emit an inner `<g>...</g>` SVG group for the Kitsune-Fude Brush-Spirit emblem at `(cx, cy, radius)`. */
export function renderKitsuneFudeSvgGroup(
  cx: number,
  cy: number,
  radius: number,
  opts: { creamStickerHalo?: boolean } = {},
): string {
  const lines: string[] = ['<g>'];
  if (opts.creamStickerHalo) {
    // Crisp white/cream sticker halo + hard offset shadow so it pops off Sunshine Yellow (#FFE845)!
    for (const s of KITSUNE_FUDE_MAIN_STROKES) {
      lines.push(`  <path d="${taperedStrokeToSvgPath(s, cx + radius * 0.04, cy + radius * 0.05, radius, 0.065)}" fill="#26170a"/>`);
    }
    for (const s of KITSUNE_FUDE_MAIN_STROKES) {
      lines.push(`  <path d="${taperedStrokeToSvgPath(s, cx, cy, radius, 0.058)}" fill="#fffdf9" stroke="#26170a" stroke-width="${(radius * 0.022).toFixed(2)}" stroke-linejoin="round"/>`);
    }
  } else {
    // Sunshine Cel-Yellow halo splash behind the spirit on cream paper
    lines.push(`  <circle cx="${(cx + radius * 0.02).toFixed(2)}" cy="${(cy + radius * 0.04).toFixed(2)}" r="${(radius * 0.65).toFixed(2)}" fill="#ffe845"/>`);
  }

  // Red & Blue Genga Construction Pencil Arcs
  lines.push(`  <path d="${taperedStrokeToSvgPath(KITSUNE_FUDE_PENCIL_STROKES[0], cx, cy, radius)}" fill="#2558ff" fill-opacity="0.72"/>`);
  lines.push(`  <path d="${taperedStrokeToSvgPath(KITSUNE_FUDE_PENCIL_STROKES[1], cx, cy, radius)}" fill="#f14e38" fill-opacity="0.72"/>`);

  // Main Sumi-Chocolate Calligraphy Body + Flying Ink Drops
  for (const s of KITSUNE_FUDE_MAIN_STROKES) {
    lines.push(`  <path d="${taperedStrokeToSvgPath(s, cx, cy, radius)}" fill="#26170a"/>`);
  }
  lines.push(`  <circle cx="${(cx + radius * 0.42).toFixed(2)}" cy="${(cy - radius * 0.78).toFixed(2)}" r="${(radius * 0.052).toFixed(2)}" fill="#26170a"/>`);
  lines.push(`  <circle cx="${(cx + radius * 0.56).toFixed(2)}" cy="${(cy - radius * 0.62).toFixed(2)}" r="${(radius * 0.032).toFixed(2)}" fill="#26170a"/>`);

  // Vermilion + Cel-Yellow Inner Flame Tongue
  for (const s of KITSUNE_FUDE_CORE_STROKES) {
    lines.push(`  <path d="${taperedStrokeToSvgPath(s, cx, cy, radius)}" fill="#f14e38"/>`);
  }
  for (const s of KITSUNE_FUDE_CORE_STROKES) {
    lines.push(`  <path d="${taperedStrokeToSvgPath(s, cx, cy, radius, -0.035)}" fill="#ffe845"/>`);
  }

  // 4-Point White Cel Sparkle (`✦`) at `(-0.06, 0.08)`
  const sx = cx - radius * 0.06;
  const sy = cy + radius * 0.08;
  const sr = radius * 0.135;
  const sw = sr * 0.24;
  lines.push(
    `  <polygon points="${sx.toFixed(2)},${(sy - sr).toFixed(2)} ${(sx + sw).toFixed(2)},${(sy - sw).toFixed(2)} ${(sx + sr).toFixed(2)},${sy.toFixed(2)} ${(sx + sw).toFixed(2)},${(sy + sw).toFixed(2)} ${sx.toFixed(2)},${(sy + sr).toFixed(2)} ${(sx - sw).toFixed(2)},${(sy + sw).toFixed(2)} ${(sx - sr).toFixed(2)},${sy.toFixed(2)} ${(sx - sw).toFixed(2)},${(sy - sw).toFixed(2)}" fill="#fffdf9"/>`,
  );
  lines.push('</g>');
  return lines.join('\n');
}

/** Standalone 512x512 SVG of the official Sakugra Kitsune-Fude Emblem (`theme = 'paper' | 'yellow'`). */
export function renderSakugraOfficialMarkSvg(theme: 'paper' | 'yellow' = 'yellow'): string {
  const size = 512;
  const bg = theme === 'yellow' ? '#ffe845' : '#fffdf9';
  const inner = renderKitsuneFudeSvgGroup(256, 262, 198, { creamStickerHalo: theme === 'yellow' });
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" fill="none">`,
    `  <rect x="14" y="14" width="${size - 28}" height="${size - 28}" rx="88" fill="#26170a" transform="translate(8, 10)"/>`,
    `  <rect x="14" y="14" width="${size - 28}" height="${size - 28}" rx="88" fill="${bg}" stroke="#26170a" stroke-width="10"/>`,
    `  ${inner}`,
    `</svg>\n`,
  ].join('\n');
}

/** Analytical SVG Horizontal Lockup combining Concept B's Sunshine Zine Sticker Wordmark + Concept A's Brush-Spirit! */
export function renderSakugraOfficialLockupSvg(theme: 'yellow' | 'paper' = 'yellow'): string {
  const w = 1200;
  const h = 360;
  const cardBg = theme === 'yellow' ? '#ffe845' : '#fffdf9';
  const wordFill = theme === 'yellow' ? '#fffdf9' : '#26170a';
  const shadowFill = theme === 'yellow' ? '#26170a' : '#ffe845';
  const capH = 126;
  const xStart = 352;
  const yStart = 82;

  const shadowPaths: string[] = [];
  const outlinePaths: string[] = [];
  const fillPaths: string[] = [];
  let cursorX = xStart;
  for (let i = 0; i < SAKUGRA_BRUSH_WORDMARK_LETTERS.length; i++) {
    const letter = SAKUGRA_BRUSH_WORDMARK_LETTERS[i];
    const dy = sin(i * 1.35 - 0.4) * (capH * 0.032);
    for (const st of letter.strokes) {
      shadowPaths.push(taperedStrokeToSvgPath(st, cursorX + 8, yStart + dy + 9, capH, 0.036, 20));
      outlinePaths.push(taperedStrokeToSvgPath(st, cursorX, yStart + dy, capH, 0.036, 20));
      fillPaths.push(taperedStrokeToSvgPath(st, cursorX, yStart + dy, capH, 0, 20));
    }
    cursorX += letter.advance * capH;
  }

  const markGroup = renderKitsuneFudeSvgGroup(182, 184, 126, { creamStickerHalo: theme === 'yellow' });

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" fill="none">`,
    `  <rect x="18" y="18" width="${w - 36}" height="${h - 36}" rx="28" fill="#26170a" transform="translate(10, 12)"/>`,
    `  <rect x="18" y="18" width="${w - 36}" height="${h - 36}" rx="28" fill="${cardBg}" stroke="#26170a" stroke-width="7"/>`,
    `  ${markGroup}`,
    `  <g fill="${shadowFill}">${shadowPaths.map((d) => `<path d="${d}"/>`).join('')}</g>`,
    theme === 'yellow' ? `  <g fill="#26170a">${outlinePaths.map((d) => `<path d="${d}"/>`).join('')}</g>` : '',
    `  <g fill="${wordFill}">${fillPaths.map((d) => `<path d="${d}"/>`).join('')}</g>`,
    `</svg>\n`,
  ]
    .filter(Boolean)
    .join('\n');
}

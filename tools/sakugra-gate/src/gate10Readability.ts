/**
 * Gate 10: Automated Visual Readability & Temporal Ouroboros Falsifier Audit.
 *
 * Pure TypeScript over decoded RGBA / mask / normal buffers (MIT open-core safe:
 * zero Node-only APIs, zero Pro cartridge IDs, zero game IP).
 *
 * Catches five failure modes that single-metric pixel checks miss:
 *  1. `subjectMaskedNegativeSpacePct`: bare-background negative space strictly outside
 *     `subjectMask` (defeating dark-ink-on-dark-bg false negative-space inflation).
 *  2. `foregroundBackgroundSeparation`: boundary contrast + luma/chroma separation
 *     between foreground silhouette and background (flags mud / lost subjects).
 *  3. `backfaceOrSaltPepperBleedScore`: isolated high-frequency interior dot soup /
 *     unoccluded backface speckle inside solid silhouettes.
 *  4. `celPolygonBandingScore`: harsh flat quantized polygon facet steps across
 *     smoothly-curving interior normal regions.
 *  5. `temporalOuroborosCheck`: `detcheck` (`frame0Sha256 === frameTSha256` loop-seam
 *     parity) and `popcheck` (frame-to-frame luminance ratio <= 1.45 outside intentional
 *     `impactFrames`, plus 0 single-frame connected-component blinks).
 */
import { clamp, sha256Hex, type Image } from '@sakugra/contracts';

export const GATE10_MIN_NEGATIVE_SPACE_PCT = 22;
export const GATE10_MIN_FG_BG_SEPARATION = 0.14;
export const GATE10_MAX_BACKFACE_BLEED = 0.045;
export const GATE10_MAX_CEL_BANDING = 0.085;
export const GATE10_MAX_LUMA_POP_RATIO = 1.45;

export const GATE10_VIBE_PROFILE_IDS = [
  'clean_technical',
  'print_grain',
  'analog_grit',
  'tenebrist_noir',
  'raw_stipple',
] as const;
export type Gate10VibeProfile = (typeof GATE10_VIBE_PROFILE_IDS)[number];

export interface Gate10VibeProfileSpec {
  readonly id: Gate10VibeProfile;
  readonly label: string;
  readonly thresholds: Gate10Thresholds;
  readonly allowLostEdge: boolean;
  readonly allowIntentionalCelRamp: boolean;
}

/**
 * MIT-safe visual atmosphere budgets so hard technical checks (flicker, loop drift,
 * zero silhouette separation) stay strict while intentional grain, burnt print bite,
 * and tenebrist shadows are never over-sanitized.
 */
export const GATE10_VIBE_PROFILES: Readonly<Record<Gate10VibeProfile, Gate10VibeProfileSpec>> = {
  clean_technical: {
    id: 'clean_technical',
    label: 'Clean Technical',
    thresholds: { minNegativeSpacePct: 24, minFgBgSeparation: 0.15, maxBackfaceBleedScore: 0.035, maxCelBandingScore: 0.085 },
    allowLostEdge: false,
    allowIntentionalCelRamp: false,
  },
  print_grain: {
    id: 'print_grain',
    label: 'Print & Burnt Grain',
    thresholds: { minNegativeSpacePct: 20, minFgBgSeparation: 0.13, maxBackfaceBleedScore: 0.085, maxCelBandingScore: 0.12 },
    allowLostEdge: false,
    allowIntentionalCelRamp: true,
  },
  analog_grit: {
    id: 'analog_grit',
    label: 'Analog Grit & Grain',
    thresholds: { minNegativeSpacePct: 18, minFgBgSeparation: 0.11, maxBackfaceBleedScore: 0.125, maxCelBandingScore: 0.14 },
    allowLostEdge: true,
    allowIntentionalCelRamp: true,
  },
  tenebrist_noir: {
    id: 'tenebrist_noir',
    label: 'Tenebrist Noir',
    thresholds: { minNegativeSpacePct: 22, minFgBgSeparation: 0.13, maxBackfaceBleedScore: 0.055, maxCelBandingScore: 0.095 },
    allowLostEdge: true,
    allowIntentionalCelRamp: false,
  },
  raw_stipple: {
    id: 'raw_stipple',
    label: 'Raw Stipple & Glyph',
    thresholds: { minNegativeSpacePct: 20, minFgBgSeparation: 0.13, maxBackfaceBleedScore: 0.16, maxCelBandingScore: 0.15 },
    allowLostEdge: false,
    allowIntentionalCelRamp: true,
  },
};

export function resolveGate10VibeProfile(profile?: Gate10VibeProfile): Gate10VibeProfileSpec | null {
  return profile && profile in GATE10_VIBE_PROFILES ? GATE10_VIBE_PROFILES[profile] : null;
}

export interface Gate10Thresholds {
  readonly minNegativeSpacePct?: number;
  readonly minFgBgSeparation?: number;
  readonly maxBackfaceBleedScore?: number;
  readonly maxCelBandingScore?: number;
  readonly maxLumaPopRatio?: number;
  readonly bgToleranceRgb?: number;
  readonly minBlinkComponentAreaPx?: number;
}

export interface ForegroundBackgroundSeparationMetrics {
  readonly score: number;
  readonly boundaryContrastMean: number;
  readonly boundaryContrastP90: number;
  readonly lumaSeparation: number;
  readonly chromaSeparation: number;
  readonly pass: boolean;
}

export interface TemporalBlinkFinding {
  readonly frameIndex: number;
  readonly kind: 'appear' | 'vanish';
  readonly areaPx: number;
  readonly cx: number;
  readonly cy: number;
}

export interface TemporalLumaPopFinding {
  readonly fromFrame: number;
  readonly toFrame: number;
  readonly lumaRatio: number;
}

export interface TemporalOuroborosReport {
  readonly pass: boolean;
  readonly detcheckPass: boolean;
  readonly popcheckPass: boolean;
  readonly frame0Sha256: string;
  readonly frameTSha256: string;
  readonly maxLumaRatio: number;
  readonly singleFrameBlinkCount: number;
  readonly lumaPops: readonly TemporalLumaPopFinding[];
  readonly blinks: readonly TemporalBlinkFinding[];
}

export interface Gate10ReadabilityInput {
  readonly width: number;
  readonly height: number;
  /** Primary RGBA frame (`width * height * 4`). Defaults to `frames[0]` when omitted. */
  readonly rgba?: Uint8Array;
  /** Per-pixel foreground silhouette mask (`width * height`; `> 0` = foreground subject). */
  readonly subjectMask?: Uint8Array | Uint8ClampedArray | readonly number[];
  /** Optional G-buffer normal pass (`width * height * 4`, RGB = `(n * 0.5 + 0.5) * 255`). */
  readonly normalRgba?: Uint8Array;
  /** Expected bare background hex (e.g. `#141311` or `#F7F3EA`). Auto-inferred from background pixels if omitted. */
  readonly bgHex?: string;
  /** Sequence of frames for temporal `detcheck` + `popcheck` audit. */
  readonly frames?: readonly (Uint8Array | Image)[];
  /** Optional explicit re-rendered frame at `t = +T` for loop-seam `detcheck`. */
  readonly loopFrameT?: Uint8Array | Image;
  /** Enforce `frame0Sha256 === frameTSha256` in overall Gate 10 status (defaults to `true` when `loopFrameT` is provided). */
  readonly expectLoop?: boolean;
  /** Intentional sakuga/flash impact frame indices exempt from `popcheck` spikes and 1-frame blinks. */
  readonly impactFrames?: readonly number[];
  /** Allow tenebrist lost-edge silhouettes as long as P90 rim contrast stays crisp. */
  readonly allowLostEdge?: boolean;
  /** Allow intentional flat cel shading on rigid geometric props. */
  readonly allowIntentionalCelRamp?: boolean;
  /** Optional style-appropriate atmosphere budget (`analog_grit`, `print_grain`, `tenebrist_noir`, `raw_stipple`, `clean_technical`). */
  readonly vibeProfile?: Gate10VibeProfile;
  readonly thresholds?: Gate10Thresholds;
}

export interface Gate10CheckItem {
  readonly id: string;
  readonly ok: boolean;
  readonly value: number | string | boolean;
  readonly want: string;
}

export interface Gate10ReadabilityReport {
  readonly status: 'pass' | 'fail';
  readonly subjectMaskedNegativeSpacePct: number;
  readonly naiveColorNegativeSpacePct: number;
  readonly darkInkInflationPct: number;
  readonly foregroundBackgroundSeparation: ForegroundBackgroundSeparationMetrics;
  readonly backfaceOrSaltPepperBleedScore: number;
  readonly celPolygonBandingScore: number;
  readonly temporalOuroborosCheck: TemporalOuroborosReport;
  readonly checks: readonly Gate10CheckItem[];
  readonly failures: readonly string[];
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function parseHexRgb(hex: string): [number, number, number] | null {
  const clean = hex.trim().replace(/^#/, '');
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return null;
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function luma01(r: number, g: number, b: number): number {
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
}

function rgbDist(r0: number, g0: number, b0: number, r1: number, g1: number, b1: number): number {
  const dr = r0 - r1;
  const dg = g0 - g1;
  const db = b0 - b1;
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

function unwrapRgba(frame: Uint8Array | Image, expectedLen: number): Uint8Array {
  const arr = frame instanceof Uint8Array ? frame : frame.rgba;
  if (arr.length !== expectedLen) {
    throw new Error(`Gate 10 frame byte length ${arr.length} does not match expected ${expectedLen}`);
  }
  return arr;
}

function inferBgRgb(
  rgba: Uint8Array,
  width: number,
  height: number,
  fgMask: Uint8Array | null,
  bgHex?: string,
): [number, number, number] {
  if (bgHex) {
    const parsed = parseHexRgb(bgHex);
    if (parsed) return parsed;
  }
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  const total = width * height;
  const step = Math.max(1, Math.floor(total / 2048));
  for (let i = 0; i < total; i += step) {
    if (fgMask && fgMask[i] > 0) continue;
    const o = i * 4;
    if (rgba[o + 3] === 0) continue;
    rs.push(rgba[o]);
    gs.push(rgba[o + 1]);
    bs.push(rgba[o + 2]);
  }
  if (rs.length === 0) {
    // Fallback to frame corners when mask covers everything or canvas is transparent
    const corners = [0, width - 1, (height - 1) * width, total - 1];
    for (const c of corners) {
      const o = clamp(c, 0, Math.max(0, total - 1)) * 4;
      rs.push(rgba[o]);
      gs.push(rgba[o + 1]);
      bs.push(rgba[o + 2]);
    }
  }
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  return [rs[mid] ?? 20, gs[mid] ?? 19, bs[mid] ?? 17];
}

function normalizeMask(
  rgba: Uint8Array,
  width: number,
  height: number,
  subjectMask?: Uint8Array | Uint8ClampedArray | readonly number[],
  bgHex?: string,
  bgToleranceRgb = 24,
): { mask: Uint8Array; bgRgb: [number, number, number] } {
  const total = width * height;
  if (subjectMask) {
    if (subjectMask.length !== total) {
      throw new Error(`Gate 10 subjectMask length ${subjectMask.length} !== ${total}`);
    }
    const mask = new Uint8Array(total);
    for (let i = 0; i < total; i++) mask[i] = subjectMask[i] > 0 ? 1 : 0;
    const bgRgb = inferBgRgb(rgba, width, height, mask, bgHex);
    return { mask, bgRgb };
  }

  let hasTransparency = false;
  for (let i = 0; i < total; i++) {
    if (rgba[i * 4 + 3] < 250) {
      hasTransparency = true;
      break;
    }
  }
  if (hasTransparency) {
    const mask = new Uint8Array(total);
    for (let i = 0; i < total; i++) mask[i] = rgba[i * 4 + 3] >= 16 ? 1 : 0;
    const bgRgb = inferBgRgb(rgba, width, height, mask, bgHex);
    return { mask, bgRgb };
  }

  const bgRgb = inferBgRgb(rgba, width, height, null, bgHex);
  const mask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    mask[i] = rgbDist(rgba[o], rgba[o + 1], rgba[o + 2], bgRgb[0], bgRgb[1], bgRgb[2]) > bgToleranceRgb ? 1 : 0;
  }
  return { mask, bgRgb };
}

function erodeMask(mask: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  let curr = mask;
  for (let step = 0; step < radius; step++) {
    const next = new Uint8Array(width * height);
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const i = y * width + x;
        if (
          curr[i] &&
          curr[i - 1] &&
          curr[i + 1] &&
          curr[i - width] &&
          curr[i + width]
        ) {
          next[i] = 1;
        }
      }
    }
    curr = next;
  }
  return curr;
}

function dilateMask(mask: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  let curr = mask;
  for (let step = 0; step < radius; step++) {
    const next = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        if (!curr[i]) continue;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= width) continue;
            next[ny * width + nx] = 1;
          }
        }
      }
    }
    curr = next;
  }
  return curr;
}

function percentile(sortedOrUnsorted: number[], p01: number): number {
  if (sortedOrUnsorted.length === 0) return 0;
  const copy = [...sortedOrUnsorted].sort((a, b) => a - b);
  const idx = clamp(Math.floor(p01 * (copy.length - 1)), 0, copy.length - 1);
  return copy[idx];
}

/**
 * Compute true bare-background negative space excluding any pixel inside `subjectMask`,
 * alongside the naive color-matched percentage to expose dark-ink-as-background inflation.
 */
export function computeSubjectMaskedNegativeSpacePct(opts: {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly subjectMask?: Uint8Array | Uint8ClampedArray | readonly number[];
  readonly bgHex?: string;
  readonly bgToleranceRgb?: number;
}): {
  readonly subjectMaskedNegativeSpacePct: number;
  readonly naiveColorNegativeSpacePct: number;
  readonly darkInkInflationPct: number;
} {
  const { width, height, rgba, bgToleranceRgb = 24 } = opts;
  const total = width * height;
  if (total <= 0) {
    return { subjectMaskedNegativeSpacePct: 0, naiveColorNegativeSpacePct: 0, darkInkInflationPct: 0 };
  }
  const { mask, bgRgb } = normalizeMask(rgba, width, height, opts.subjectMask, opts.bgHex, bgToleranceRgb);

  let trueBareBg = 0;
  let naiveBg = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const o = i * 4;
      const isTransparent = rgba[o + 3] < 16;
      const distToBg = isTransparent
        ? 0
        : rgbDist(rgba[o], rgba[o + 1], rgba[o + 2], bgRgb[0], bgRgb[1], bgRgb[2]);
      const matchesBgColor = isTransparent || distToBg <= bgToleranceRgb;

      if (matchesBgColor) naiveBg++;
      if (mask[i] > 0 || !matchesBgColor) continue;

      // Reject busy background texture/FX noise so only calm open breathing room counts
      let quiet = true;
      if (!isTransparent) {
        const neighbors = [
          x > 0 ? i - 1 : -1,
          x + 1 < width ? i + 1 : -1,
          y > 0 ? i - width : -1,
          y + 1 < height ? i + width : -1,
        ];
        for (const n of neighbors) {
          if (n < 0 || mask[n] > 0) continue;
          const no = n * 4;
          if (rgbDist(rgba[o], rgba[o + 1], rgba[o + 2], rgba[no], rgba[no + 1], rgba[no + 2]) > bgToleranceRgb * 1.5) {
            quiet = false;
            break;
          }
        }
      }
      if (quiet) trueBareBg++;
    }
  }

  const subjectMaskedNegativeSpacePct = round2((trueBareBg / total) * 100);
  const naiveColorNegativeSpacePct = round2((naiveBg / total) * 100);
  const darkInkInflationPct = round2(Math.max(0, naiveColorNegativeSpacePct - subjectMaskedNegativeSpacePct));

  return { subjectMaskedNegativeSpacePct, naiveColorNegativeSpacePct, darkInkInflationPct };
}

/**
 * Measure silhouette boundary contrast plus luminance/chroma separation between foreground and background.
 */
export function measureForegroundBackgroundSeparation(opts: {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly subjectMask: Uint8Array;
  readonly allowLostEdge?: boolean;
  readonly minSeparation?: number;
}): ForegroundBackgroundSeparationMetrics {
  const { width, height, rgba, subjectMask, allowLostEdge = false, minSeparation = GATE10_MIN_FG_BG_SEPARATION } = opts;
  const total = width * height;
  let fgCnt = 0;
  let bgCnt = 0;
  let fgLumaSum = 0;
  let bgLumaSum = 0;
  let fgR = 0, fgG = 0, fgB = 0;
  let bgR = 0, bgG = 0, bgB = 0;

  const boundaryContrasts: number[] = [];

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const o = i * 4;
      const a = rgba[o + 3] / 255;
      const r = rgba[o] * a;
      const g = rgba[o + 1] * a;
      const b = rgba[o + 2] * a;
      const yVal = luma01(r, g, b);

      if (subjectMask[i] > 0) {
        fgCnt++;
        fgLumaSum += yVal;
        fgR += r;
        fgG += g;
        fgB += b;

        const nIdx = [
          x > 0 ? i - 1 : -1,
          x + 1 < width ? i + 1 : -1,
          y > 0 ? i - width : -1,
          y + 1 < height ? i + width : -1,
        ];
        let bestEdgeDiff = -1;
        for (const n of nIdx) {
          if (n < 0 || subjectMask[n] > 0) continue;
          const no = n * 4;
          const na = rgba[no + 3] / 255;
          const nr = rgba[no] * na;
          const ng = rgba[no + 1] * na;
          const nb = rgba[no + 2] * na;
          const dY = Math.abs(yVal - luma01(nr, ng, nb));
          const dC = rgbDist(r, g, b, nr, ng, nb) / 441.67295593;
          const diff = Math.max(dY, dC);
          if (diff > bestEdgeDiff) bestEdgeDiff = diff;
        }
        if (bestEdgeDiff >= 0) boundaryContrasts.push(bestEdgeDiff);
      } else {
        bgCnt++;
        bgLumaSum += yVal;
        bgR += r;
        bgG += g;
        bgB += b;
      }
    }
  }

  if (fgCnt === 0 || bgCnt === 0) {
    return {
      score: 0,
      boundaryContrastMean: 0,
      boundaryContrastP90: 0,
      lumaSeparation: 0,
      chromaSeparation: 0,
      pass: false,
    };
  }

  const meanFgY = fgLumaSum / fgCnt;
  const meanBgY = bgLumaSum / bgCnt;
  const lumaSeparation = round4(Math.abs(meanFgY - meanBgY));

  const mFgR = fgR / fgCnt, mFgG = fgG / fgCnt, mFgB = fgB / fgCnt;
  const mBgR = bgR / bgCnt, mBgG = bgG / bgCnt, mBgB = bgB / bgCnt;
  // Opponent-chroma separation independent of luminance
  const fgC1 = (mFgR - mFgG) / 255, fgC2 = (0.5 * (mFgR + mFgG) - mFgB) / 255;
  const bgC1 = (mBgR - mBgG) / 255, bgC2 = (0.5 * (mBgR + mBgG) - mBgB) / 255;
  const chromaSeparation = round4(clamp(Math.sqrt((fgC1 - bgC1) ** 2 + (fgC2 - bgC2) ** 2), 0, 1));

  const boundaryContrastMean =
    boundaryContrasts.length > 0
      ? round4(boundaryContrasts.reduce((acc, v) => acc + v, 0) / boundaryContrasts.length)
      : 0;
  const boundaryContrastP90 = round4(percentile(boundaryContrasts, 0.9));

  const score = round4(
    clamp(
      0.5 * boundaryContrastMean +
        0.25 * boundaryContrastP90 +
        0.15 * lumaSeparation +
        0.1 * chromaSeparation,
      0,
      1,
    ),
  );

  const pass = allowLostEdge
    ? boundaryContrastP90 >= 0.2 && score >= minSeparation * 0.65
    : score >= minSeparation && boundaryContrastMean >= 0.08;

  void total;
  return {
    score,
    boundaryContrastMean,
    boundaryContrastP90,
    lumaSeparation,
    chromaSeparation,
    pass,
  };
}

/**
 * Detect unoccluded sparse high-frequency interior dot soup / backface speckle inside solid silhouettes.
 * Coherent continuous 1px hatching lines have >= 2 connected neighbors of matching tone and are not penalized.
 */
export function measureBackfaceOrSaltPepperBleed(opts: {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly subjectMask: Uint8Array;
}): number {
  const { width, height, rgba, subjectMask } = opts;
  const interior = erodeMask(subjectMask, width, height, 2);
  const total = width * height;
  const lumas = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    lumas[i] = rgba[o + 3] < 16 ? -1 : luma01(rgba[o], rgba[o + 1], rgba[o + 2]);
  }

  let interiorCount = 0;
  let bleedPixels = 0;
  const neighVals = new Float32Array(8);

  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const i = y * width + x;
      if (!interior[i]) continue;
      interiorCount++;

      const centerY = lumas[i];
      // Transparent punch-through hole inside an eroded solid silhouette mask
      if (centerY < 0) {
        bleedPixels++;
        continue;
      }

      let nCnt = 0;
      let sameTonePeers = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const ny = lumas[(y + dy) * width + (x + dx)];
          if (ny < 0) continue;
          neighVals[nCnt++] = ny;
          if (Math.abs(ny - centerY) <= 0.075) sameTonePeers++;
        }
      }
      if (nCnt < 5) {
        bleedPixels++;
        continue;
      }

      // Compute median of valid neighbors
      const slice = Array.from(neighVals.subarray(0, nCnt)).sort((a, b) => a - b);
      const med = slice[slice.length >> 1];
      const contrastFromLocalMed = Math.abs(centerY - med);

      // Isolated 1-2px salt/pepper dot or unoccluded point-cloud speckle: sharp local impulse with <= 1 same-tone peer
      if (contrastFromLocalMed >= 0.14 && sameTonePeers <= 1) {
        bleedPixels++;
      }
    }
  }

  if (interiorCount === 0) return 0;
  return round4(clamp(bleedPixels / interiorCount, 0, 1));
}

/**
 * Detect harsh flat quantized polygon facet steps inside organic smooth-normal regions.
 */
export function measureCelPolygonBanding(opts: {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly subjectMask: Uint8Array;
  readonly normalRgba?: Uint8Array;
}): number {
  const { width, height, rgba, subjectMask, normalRgba } = opts;
  const interior = erodeMask(subjectMask, width, height, 2);
  const total = width * height;
  const lumas = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    lumas[i] = luma01(rgba[o], rgba[o + 1], rgba[o + 2]);
  }

  const normalVec = (idx: number): [number, number, number] => {
    const o = idx * 4;
    return [
      normalRgba![o] / 127.5 - 1,
      normalRgba![o + 1] / 127.5 - 1,
      normalRgba![o + 2] / 127.5 - 1,
    ];
  };

  const isSmoothNormalPair = (a: number, b: number): boolean => {
    if (!normalRgba) return true;
    const [ax, ay, az] = normalVec(a);
    const [bx, by, bz] = normalVec(b);
    const dn = Math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2);
    // Smoothly curving organic surface (not a sharp geometric crease)
    return dn <= 0.14;
  };

  let eligibleTransitions = 0;
  let harshFacetSteps = 0;

  // Scan horizontal & vertical 6-pixel spans `[p-2, p-1, p, q, q+1, q+2]` inside eroded interior:
  // two flat constant-shade plateaus (`<= 0.008` internal variance) separated by a sharp step (`>= 0.07` luma)
  // despite smooth underlying surface normals.
  for (let y = 3; y < height - 3; y++) {
    for (let x = 3; x < width - 3; x++) {
      const p = y * width + x;
      if (!interior[p]) continue;

      // Horizontal check: (x-2, x-1, x) vs (x+1, x+2, x+3)
      if (x + 3 < width - 1 && interior[p - 2] && interior[p + 3] && isSmoothNormalPair(p, p + 1)) {
        eligibleTransitions++;
        const yL0 = lumas[p - 2], yL1 = lumas[p - 1], yL2 = lumas[p];
        const yR0 = lumas[p + 1], yR1 = lumas[p + 2], yR2 = lumas[p + 3];
        const flatLeft = Math.abs(yL2 - yL1) <= 0.008 && Math.abs(yL1 - yL0) <= 0.008;
        const flatRight = Math.abs(yR0 - yR1) <= 0.008 && Math.abs(yR1 - yR2) <= 0.008;
        const step = Math.abs(yR0 - yL2);
        if (flatLeft && flatRight && step >= 0.065 && step <= 0.45) {
          harshFacetSteps++;
        }
      }

      // Vertical check: (y-2, y-1, y) vs (y+1, y+2, y+3)
      if (y + 3 < height - 1 && interior[p - 2 * width] && interior[p + 3 * width] && isSmoothNormalPair(p, p + width)) {
        eligibleTransitions++;
        const yU0 = lumas[p - 2 * width], yU1 = lumas[p - width], yU2 = lumas[p];
        const yD0 = lumas[p + width], yD1 = lumas[p + 2 * width], yD2 = lumas[p + 3 * width];
        const flatUp = Math.abs(yU2 - yU1) <= 0.008 && Math.abs(yU1 - yU0) <= 0.008;
        const flatDown = Math.abs(yD0 - yD1) <= 0.008 && Math.abs(yD1 - yD2) <= 0.008;
        const step = Math.abs(yD0 - yU2);
        if (flatUp && flatDown && step >= 0.065 && step <= 0.45) {
          harshFacetSteps++;
        }
      }
    }
  }

  if (eligibleTransitions === 0) return 0;
  // Scale step boundary density into a normalized [0..1] severity index
  return round4(clamp((harshFacetSteps / eligibleTransitions) * 6.0, 0, 1));
}

function buildActiveBinaryMask(
  rgba: Uint8Array,
  width: number,
  height: number,
  bgRgb: [number, number, number],
  bgToleranceRgb: number,
): Uint8Array {
  const total = width * height;
  const mask = new Uint8Array(total);
  let hasAlpha = false;
  for (let i = 0; i < total; i++) {
    if (rgba[i * 4 + 3] < 250) {
      hasAlpha = true;
      break;
    }
  }
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    if (hasAlpha) {
      mask[i] = rgba[o + 3] >= 32 ? 1 : 0;
    } else {
      mask[i] = rgbDist(rgba[o], rgba[o + 1], rgba[o + 2], bgRgb[0], bgRgb[1], bgRgb[2]) > bgToleranceRgb ? 1 : 0;
    }
  }
  return mask;
}

function extractConnectedBlinkComponents(
  blinkMask: Uint8Array,
  width: number,
  height: number,
  frameIndex: number,
  kind: 'appear' | 'vanish',
  minAreaPx: number,
): TemporalBlinkFinding[] {
  const total = width * height;
  const seen = new Uint8Array(total);
  const stack: number[] = [];
  const findings: TemporalBlinkFinding[] = [];

  for (let i = 0; i < total; i++) {
    if (!blinkMask[i] || seen[i]) continue;
    seen[i] = 1;
    stack.push(i);
    let area = 0;
    let sumX = 0;
    let sumY = 0;
    while (stack.length > 0) {
      const cur = stack.pop()!;
      const cx = cur % width;
      const cy = (cur - cx) / width;
      area++;
      sumX += cx;
      sumY += cy;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (!seen[ni] && blinkMask[ni]) {
            seen[ni] = 1;
            stack.push(ni);
          }
        }
      }
    }
    if (area >= minAreaPx) {
      findings.push({
        frameIndex,
        kind,
        areaPx: area,
        cx: round2(sumX / area),
        cy: round2(sumY / area),
      });
    }
  }
  return findings;
}

/**
 * Run Gate 10 Temporal Ouroboros `detcheck` (loop-seam SHA-256 parity) and `popcheck`
 * (max frame-to-frame luminance ratio <= 1.45 outside `impactFrames` + 0 single-frame blinks).
 */
export function runTemporalOuroborosCheck(opts: {
  readonly width: number;
  readonly height: number;
  readonly frames: readonly (Uint8Array | Image)[];
  readonly loopFrameT?: Uint8Array | Image;
  readonly expectLoop?: boolean;
  readonly impactFrames?: readonly number[];
  readonly bgHex?: string;
  readonly bgToleranceRgb?: number;
  readonly maxLumaPopRatio?: number;
  readonly minBlinkComponentAreaPx?: number;
}): TemporalOuroborosReport {
  const {
    width,
    height,
    frames,
    loopFrameT,
    expectLoop = true,
    impactFrames = [],
    bgToleranceRgb = 28,
    maxLumaPopRatio = GATE10_MAX_LUMA_POP_RATIO,
    minBlinkComponentAreaPx = 4,
  } = opts;
  const expectedBytes = width * height * 4;
  if (frames.length === 0) {
    throw new Error('runTemporalOuroborosCheck requires at least 1 frame');
  }

  const rawFrames = frames.map((f) => unwrapRgba(f, expectedBytes));
  const frame0 = rawFrames[0];
  const frameT = loopFrameT ? unwrapRgba(loopFrameT, expectedBytes) : rawFrames[rawFrames.length - 1];

  const frame0Sha256 = sha256Hex(frame0);
  const frameTSha256 = sha256Hex(frameT);
  const detcheckPass = frame0Sha256 === frameTSha256;

  const impactSet = new Set<number>(impactFrames);
  const totalPx = width * height;
  const frameLumas = rawFrames.map((rgba) => {
    let sum = 0;
    for (let i = 0; i < totalPx; i++) {
      const o = i * 4;
      const a = rgba[o + 3] / 255;
      sum += luma01(rgba[o] * a, rgba[o + 1] * a, rgba[o + 2] * a);
    }
    return sum / Math.max(1, totalPx);
  });

  const eps = 0.01;
  let maxLumaRatio = 1;
  const lumaPops: TemporalLumaPopFinding[] = [];

  for (let t = 1; t < rawFrames.length; t++) {
    if (impactSet.has(t) || impactSet.has(t - 1)) continue;
    const a = frameLumas[t - 1] + eps;
    const b = frameLumas[t] + eps;
    const ratio = round4(Math.max(a, b) / Math.min(a, b));
    if (ratio > maxLumaRatio) maxLumaRatio = ratio;
    if (ratio > maxLumaPopRatio) {
      lumaPops.push({ fromFrame: t - 1, toFrame: t, lumaRatio: ratio });
    }
  }

  const bgRgb = inferBgRgb(frame0, width, height, null, opts.bgHex);
  const activeMasks = rawFrames.map((rgba) => buildActiveBinaryMask(rgba, width, height, bgRgb, bgToleranceRgb));
  const dilatedMasks = activeMasks.map((m) => dilateMask(m, width, height, 2));

  const blinks: TemporalBlinkFinding[] = [];
  for (let t = 1; t + 1 < rawFrames.length; t++) {
    if (impactSet.has(t) || impactSet.has(t - 1) || impactSet.has(t + 1)) continue;
    const appear = new Uint8Array(totalPx);
    const vanish = new Uint8Array(totalPx);
    const curr = activeMasks[t];
    const prev = activeMasks[t - 1];
    const next = activeMasks[t + 1];
    const prevDil = dilatedMasks[t - 1];
    const currDil = dilatedMasks[t];
    const nextDil = dilatedMasks[t + 1];

    for (let i = 0; i < totalPx; i++) {
      if (curr[i] && !prevDil[i] && !nextDil[i]) appear[i] = 1;
      if (!currDil[i] && prev[i] && next[i]) vanish[i] = 1;
    }

    blinks.push(
      ...extractConnectedBlinkComponents(appear, width, height, t, 'appear', minBlinkComponentAreaPx),
      ...extractConnectedBlinkComponents(vanish, width, height, t, 'vanish', minBlinkComponentAreaPx),
    );
  }

  const singleFrameBlinkCount = blinks.length;
  const popcheckPass = lumaPops.length === 0 && singleFrameBlinkCount === 0;
  const pass = (expectLoop ? detcheckPass : true) && popcheckPass;

  return {
    pass,
    detcheckPass,
    popcheckPass,
    frame0Sha256,
    frameTSha256,
    maxLumaRatio,
    singleFrameBlinkCount,
    lumaPops,
    blinks,
  };
}

/**
 * Gate 10 Automated Visual Readability & Temporal Falsifier Audit (`auditVisualReadabilityGate10`).
 */
export function auditVisualReadabilityGate10(input: Gate10ReadabilityInput): Gate10ReadabilityReport {
  const { width, height } = input;
  const expectedBytes = width * height * 4;
  const primaryRgba = input.rgba
    ? unwrapRgba(input.rgba, expectedBytes)
    : input.frames && input.frames.length > 0
      ? unwrapRgba(input.frames[0], expectedBytes)
      : null;

  if (!primaryRgba) {
    throw new Error('auditVisualReadabilityGate10 requires `rgba` or non-empty `frames`');
  }

  const vibe = resolveGate10VibeProfile(input.vibeProfile);
  const minNegPct = input.thresholds?.minNegativeSpacePct ?? vibe?.thresholds.minNegativeSpacePct ?? GATE10_MIN_NEGATIVE_SPACE_PCT;
  const minSep = input.thresholds?.minFgBgSeparation ?? vibe?.thresholds.minFgBgSeparation ?? GATE10_MIN_FG_BG_SEPARATION;
  const maxBleed = input.thresholds?.maxBackfaceBleedScore ?? vibe?.thresholds.maxBackfaceBleedScore ?? GATE10_MAX_BACKFACE_BLEED;
  const maxBanding = input.thresholds?.maxCelBandingScore ?? vibe?.thresholds.maxCelBandingScore ?? GATE10_MAX_CEL_BANDING;
  const maxPop = input.thresholds?.maxLumaPopRatio ?? vibe?.thresholds.maxLumaPopRatio ?? GATE10_MAX_LUMA_POP_RATIO;
  const bgTol = input.thresholds?.bgToleranceRgb ?? 24;
  const effectiveAllowLostEdge = input.allowLostEdge ?? vibe?.allowLostEdge ?? false;
  const effectiveAllowCelRamp = input.allowIntentionalCelRamp ?? vibe?.allowIntentionalCelRamp ?? false;

  const { mask } = normalizeMask(primaryRgba, width, height, input.subjectMask, input.bgHex, bgTol);

  const negSpace = computeSubjectMaskedNegativeSpacePct({
    width,
    height,
    rgba: primaryRgba,
    subjectMask: mask,
    bgHex: input.bgHex,
    bgToleranceRgb: bgTol,
  });

  const fgBgSep = measureForegroundBackgroundSeparation({
    width,
    height,
    rgba: primaryRgba,
    subjectMask: mask,
    allowLostEdge: effectiveAllowLostEdge,
    minSeparation: minSep,
  });

  const bleedScore = measureBackfaceOrSaltPepperBleed({
    width,
    height,
    rgba: primaryRgba,
    subjectMask: mask,
  });

  const bandingScore = effectiveAllowCelRamp
    ? 0
    : measureCelPolygonBanding({
        width,
        height,
        rgba: primaryRgba,
        subjectMask: mask,
        normalRgba: input.normalRgba,
      });

  const enforceLoop = input.expectLoop ?? Boolean(input.loopFrameT);
  const temporalFrames = input.frames && input.frames.length > 0 ? input.frames : [primaryRgba];
  const temporal = runTemporalOuroborosCheck({
    width,
    height,
    frames: temporalFrames,
    loopFrameT: input.loopFrameT,
    expectLoop: enforceLoop,
    impactFrames: input.impactFrames,
    bgHex: input.bgHex,
    bgToleranceRgb: bgTol,
    maxLumaPopRatio: maxPop,
    minBlinkComponentAreaPx: input.thresholds?.minBlinkComponentAreaPx ?? 4,
  });

  const checks: Gate10CheckItem[] = [];
  const failures: string[] = [];

  const negOk = negSpace.subjectMaskedNegativeSpacePct >= minNegPct;
  checks.push({
    id: 'subject_masked_negative_space',
    ok: negOk,
    value: negSpace.subjectMaskedNegativeSpacePct,
    want: `>= ${minNegPct}%`,
  });
  if (!negOk) {
    failures.push(
      `NEGATIVE_SPACE_STARVED: subject-masked negative space is ${negSpace.subjectMaskedNegativeSpacePct}% (needs >= ${minNegPct}%; naive color match reported ${negSpace.naiveColorNegativeSpacePct}%, inflating by +${negSpace.darkInkInflationPct}% dark foreground ink).`,
    );
  }

  checks.push({
    id: 'foreground_background_separation',
    ok: fgBgSep.pass,
    value: fgBgSep.score,
    want: `>= ${minSep}`,
  });
  if (!fgBgSep.pass) {
    failures.push(
      `LOW_FG_BG_SEPARATION: silhouette separation ${fgBgSep.score} (boundary mean ${fgBgSep.boundaryContrastMean}) fell below ${minSep}; foreground merges into muddy background.`,
    );
  }

  const bleedOk = bleedScore <= maxBleed;
  checks.push({
    id: 'backface_or_salt_pepper_bleed',
    ok: bleedOk,
    value: bleedScore,
    want: `<= ${maxBleed}`,
  });
  if (!bleedOk) {
    failures.push(
      `BACKFACE_OR_DOT_SOUP_BLEED: interior speckle/backface bleed score ${bleedScore} exceeds ${maxBleed}.`,
    );
  }

  const bandOk = bandingScore <= maxBanding;
  checks.push({
    id: 'cel_polygon_banding',
    ok: bandOk,
    value: bandingScore,
    want: `<= ${maxBanding}`,
  });
  if (!bandOk) {
    failures.push(
      `CEL_POLYGON_BANDING: harsh quantized facet step score ${bandingScore} exceeds ${maxBanding} across smooth interior normals.`,
    );
  }

  if (enforceLoop) {
    checks.push({
      id: 'temporal_ouroboros_detcheck',
      ok: temporal.detcheckPass,
      value: temporal.detcheckPass,
      want: 'frame0Sha256 === frameTSha256',
    });
    if (!temporal.detcheckPass) {
      failures.push(
        `OUROBOROS_LOOP_SEAM_DRIFT: frame 0 (${temporal.frame0Sha256.slice(0, 12)}) !== frame T (${temporal.frameTSha256.slice(0, 12)}).`,
      );
    }
  }

  const lumaPopOk = temporal.lumaPops.length === 0;
  checks.push({
    id: 'temporal_popcheck_luma_ratio',
    ok: lumaPopOk,
    value: temporal.maxLumaRatio,
    want: `<= ${maxPop}`,
  });
  if (!lumaPopOk) {
    const worst = temporal.lumaPops[0];
    failures.push(
      `TEMPORAL_LUMA_POP: frame ${worst.fromFrame} -> ${worst.toFrame} luminance ratio ${worst.lumaRatio} exceeds ${maxPop} outside impactFrames.`,
    );
  }

  const blinkOk = temporal.singleFrameBlinkCount === 0;
  checks.push({
    id: 'temporal_popcheck_single_frame_blinks',
    ok: blinkOk,
    value: temporal.singleFrameBlinkCount,
    want: '0',
  });
  if (!blinkOk) {
    const first = temporal.blinks[0];
    failures.push(
      `TEMPORAL_SINGLE_FRAME_BLINK: ${temporal.singleFrameBlinkCount} single-frame ${first.kind} component blink(s) detected (frame ${first.frameIndex}, ${first.areaPx}px at ${first.cx},${first.cy}).`,
    );
  }

  return {
    status: failures.length === 0 ? 'pass' : 'fail',
    subjectMaskedNegativeSpacePct: negSpace.subjectMaskedNegativeSpacePct,
    naiveColorNegativeSpacePct: negSpace.naiveColorNegativeSpacePct,
    darkInkInflationPct: negSpace.darkInkInflationPct,
    foregroundBackgroundSeparation: fgBgSep,
    backfaceOrSaltPepperBleedScore: bleedScore,
    celPolygonBandingScore: bandingScore,
    temporalOuroborosCheck: temporal,
    checks,
    failures,
  };
}

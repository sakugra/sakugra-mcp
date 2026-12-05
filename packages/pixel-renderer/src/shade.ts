/**
 * Pass 3 of the kernel: index-space shading. A look turns each mesh texel's camera-space
 * normal into a step of its material ramp (N.L, rim), the 3x3 intra-part mode filter
 * removes single-texel shade speckle, and the step becomes a palette index.
 *
 * Every style writes `shade[k]` = ramp step and `index[k]` = that step's palette index, so
 * the output is on the palette by construction. Nothing here reads a colour.
 *
 *   sakugra_pixel       N.L steps over the whole ramp (the Stage 1 path when rim = 0)
 *   carved_woodcut        shadow / hatched mid / light bands, 1 px diagonal hatch lines
 *   cel_ink               two flat bands and a rim highlight
 *   portrait_chiaroscuro  tone field -> difference of Gaussians -> Bayer steps, Sobel ink
 *   shading_mode relit_flat (any style): one flat albedo step per material, for Godot to light
 */
import { TAU, sin, vNormalize, type LookSpec, type RampSpec } from '@sakugra/contracts';
import { KIND, RULE, type CellTrace, type TexelEdit } from './kinds.ts';
import type { Scratch } from './raster.ts';

/**
 * Per-style numbers that the frozen LookSpec has no field for (see PROPOSED_CONTRACT_DELTA.md).
 * Integers unless stated; tone is 0..1.
 */
export interface StyleParams {
  /** carved_woodcut and cel_ink: tone at which shadow ends, and tone at which the light band starts. */
  tone_cuts: [number, number];
  /** carved_woodcut: spacing of the hatch lines in the mid band, texels (>= 2; 0 = no hatch). */
  hatch_period: number;
  /** carved_woodcut: a hatch line is drawn only where it runs at least this many texels inside one part's mid band. */
  hatch_min_run: number;
  /** cel_ink: look.rim * rimTerm at or above this draws the highlight step (only when look.rim > 0). */
  rim_cut: number;
  /** relit_flat: albedo step counted down from the lightest step of the ramp. */
  flat_from_top: number;
  /** portrait_chiaroscuro: gain of the difference-of-Gaussians sharpening, in 1/256. */
  dog_gain_q8: number;
  /** portrait_chiaroscuro: contrast about mid grey, in 1/256 (256 = unchanged). */
  contrast_q8: number;
  /** portrait_chiaroscuro: width of the Bayer-dithered zone around each step edge, in 1/256 of a step. */
  dither_q8: number;
  /** portrait_chiaroscuro: Sobel magnitude (|gx| + |gy| on the 0..255 tone field) that draws ink; 0 = no Sobel ink. */
  sobel_ink: number;
}

export const STYLE_DEFAULTS: Record<LookSpec['style'], StyleParams> = {
  sakugra_pixel: { tone_cuts: [0.45, 0.75], hatch_period: 0, hatch_min_run: 0, rim_cut: 0.2, flat_from_top: 1, dog_gain_q8: 0, contrast_q8: 256, dither_q8: 0, sobel_ink: 0 },
  carved_woodcut: { tone_cuts: [0.42, 0.72], hatch_period: 3, hatch_min_run: 4, rim_cut: 0.2, flat_from_top: 1, dog_gain_q8: 0, contrast_q8: 256, dither_q8: 0, sobel_ink: 0 },
  cel_ink: { tone_cuts: [0.5, 0.97], hatch_period: 0, hatch_min_run: 0, rim_cut: 0.2, flat_from_top: 1, dog_gain_q8: 0, contrast_q8: 256, dither_q8: 0, sobel_ink: 0 },
  portrait_chiaroscuro: { tone_cuts: [0.4, 0.75], hatch_period: 0, hatch_min_run: 0, rim_cut: 0.2, flat_from_top: 1, dog_gain_q8: 166, contrast_q8: 352, dither_q8: 112, sobel_ink: 300 },
  dore_woodcut: { tone_cuts: [0.34, 0.70], hatch_period: 4, hatch_min_run: 3, rim_cut: 0.22, flat_from_top: 1, dog_gain_q8: 148, contrast_q8: 340, dither_q8: 64, sobel_ink: 260 },
  obra_dinn: { tone_cuts: [0.36, 0.74], hatch_period: 0, hatch_min_run: 0, rim_cut: 0.24, flat_from_top: 1, dog_gain_q8: 180, contrast_q8: 384, dither_q8: 192, sobel_ink: 280 },
};

/**
 * Options that are not part of the frozen LookSpec. Every default reproduces the Stage 1
 * kernel byte for byte; see STATE.md for the ones Stage 3 should switch on.
 */
export interface RenderOptions {
  /**
   * Remove the corner texel where two 1 px stroke segments of one part meet in an L (cloth
   * centre-lines, chains). Default false = Stage 1 pixels.
   */
  strokeCornerClean?: boolean;
  /** Overrides for the look's style numbers; missing fields come from STYLE_DEFAULTS[look.style]. */
  style?: Partial<StyleParams>;
  /**
   * Hand edits painted into the diffuse layer after the orphan pass and before normals: the
   * texel becomes KIND.patch (or empty for index -1) with a neutral normal. Callers pass only
   * edits that checkPixelPatch accepted; see patch.ts.
   */
  edits?: readonly TexelEdit[];
  /** Filled by the kernel with per-pass snapshots (explainTexel). Costs nothing when absent. */
  trace?: CellTrace;
  /** Optional per-texel Q8 tone multiplier (256 = 1.0) for brow veil and stubble grain. */
  toneMulQ8?: Uint16Array;
  /** Optional per-texel 0..255 captured photo luminance for Hybrid Mocap <-> Statue blending. */
  photoLuma?: Uint8Array;
  /** 0..256 blend between photoLuma (0) and 3D sculpt shading (256). Default 256. */
  mocapBlendQ8?: number;
}

export const DEFAULT_OPTIONS: RenderOptions = Object.freeze({});

/** The style numbers a look renders with under the given options. */
export function styleParams(look: LookSpec, opts: RenderOptions = DEFAULT_OPTIONS): StyleParams {
  const base = STYLE_DEFAULTS[look.style];
  return opts.style ? { ...base, ...opts.style } : base;
}

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
/** 4x4 clustered woodblock halftone dot so >= 2/16 density forms connected islands. */
const CLUSTER4 = [12, 5, 6, 13, 4, 0, 1, 7, 11, 3, 2, 8, 15, 10, 9, 14];

function modulatedTone255(rawTone: number, k: number, opts: RenderOptions): number {
  let t = Math.floor(rawTone * 255 + 0.5);
  if (opts.photoLuma && opts.mocapBlendQ8 !== undefined && opts.mocapBlendQ8 < 256) {
    const b = opts.mocapBlendQ8 < 0 ? 0 : opts.mocapBlendQ8;
    const p = opts.photoLuma[k];
    const litPhoto = Math.min(255, (p * (t + 64)) >> 8);
    const photoTerm = (p * 90 + litPhoto * 166) >> 8;
    t = (photoTerm * (256 - b) + t * b) >> 8;
  }
  if (opts.toneMulQ8) {
    t = (t * opts.toneMulQ8[k]) >> 8;
  }
  return t < 0 ? 0 : t > 255 ? 255 : t;
}

/**
 * Rim term in 0..1 for a camera-space unit normal: grazing surfaces (small n_z) that face a
 * level back light placed opposite the key light, behind the figure. Tops and the key side
 * get none; the far vertical edge gets the most. Zero when the key light is straight overhead.
 */
export function rimTerm(nx: number, _ny: number, nz: number, l0: number, _l1: number, l2: number): number {
  const h = Math.sqrt(l0 * l0 + l2 * l2);
  if (h < 1e-9) return 0;
  let f = 1 - nz;
  if (f < 0) f = 0;
  else if (f > 1) f = 1;
  const back = (-nx * l0 - nz * l2) / h;
  return back > 0 ? f * f * back : 0;
}

/**
 * Tone in 0..1 of a camera-space unit normal under a look: ambient + (1 - ambient) max(N.L, 0)
 * + rim * rimTerm, clamped. The one formula all styles share; explainTexel reports it.
 * cel_ink passes rim = 0 here and draws its rim as a band of its own.
 */
export function toneOf(look: LookSpec, light: ArrayLike<number>, nx: number, ny: number, nz: number, rim: number = look.rim): number {
  const ndl = nx * light[0] + ny * light[1] + nz * light[2];
  let v = look.ambient + (1 - look.ambient) * (ndl > 0 ? ndl : 0);
  if (rim > 0) v += rim * rimTerm(nx, ny, nz, light[0], light[1], light[2]);
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** The flat albedo step of a ramp for `relit_flat`: emissive ramps keep their lightest step. */
export function flatStep(steps: number, emissive: boolean, fromTop: number): number {
  if (emissive) return steps - 1;
  const s = steps - 1 - fromTop;
  return s < 0 ? 0 : s;
}

/** cel_ink steps of a ramp: [shadow, lit, highlight]. */
export function celSteps(steps: number): [number, number, number] {
  const lit = steps - 2 > 1 ? steps - 2 : 1;
  return [lit >> 1, lit, steps - 1];
}

/** carved_woodcut steps of a ramp: [shadow and hatch line, mid ground, light]. */
export function woodcutSteps(steps: number): [number, number, number] {
  return [0, steps - 2 > 1 ? steps - 2 : 1, steps - 1];
}

export function shadeCell(
  look: LookSpec,
  ramps: RampSpec,
  opts: RenderOptions,
  W: number,
  H: number,
  bx0: number,
  by0: number,
  bx1: number,
  by1: number,
  kind: Uint8Array,
  part: Int32Array,
  material: Uint8Array,
  rawNormal: Float64Array,
  shade: Uint8Array,
  index: Uint8Array,
  rule: Uint8Array,
  votes: Int32Array,
  S: Scratch,
): void {
  const light = vNormalize([look.light_dir[0], look.light_dir[1], look.light_dir[2]]);
  const l0 = light[0], l1 = light[1], l2 = light[2];
  const ambient = look.ambient;
  const rampOf = ramps.ramps;

  if (look.shading_mode === 'relit_flat') {
    const fromTop = styleParams(look, opts).flat_from_top;
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
        if (kind[k] !== KIND.mesh) continue;
        const r = rampOf[material[k]];
        shade[k] = flatStep(r.indices.length, r.emissive, fromTop);
        index[k] = r.indices[shade[k]];
      }
    }
    return;
  }

  if (look.style === 'sakugra_pixel') {
    if (look.rim > 0) {
      for (let y = by0; y <= by1; y++) {
        for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
          if (kind[k] !== KIND.mesh) continue;
          const steps = rampOf[material[k]].indices.length;
          const o = k * 3;
          const s = Math.floor(toneOf(look, light, rawNormal[o], rawNormal[o + 1], rawNormal[o + 2]) * steps);
          shade[k] = s >= steps ? steps - 1 : s;
        }
      }
    } else {
      // the Stage 1 path, operation for operation
      for (let y = by0; y <= by1; y++) {
        for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
          if (kind[k] !== KIND.mesh) continue;
          const steps = rampOf[material[k]].indices.length;
          const o = k * 3;
          const ndl = rawNormal[o] * l0 + rawNormal[o + 1] * l1 + rawNormal[o + 2] * l2;
          const v = ambient + (1 - ambient) * (ndl > 0 ? ndl : 0);
          const s = Math.floor(v * steps);
          shade[k] = s < 0 ? 0 : s >= steps ? steps - 1 : s;
        }
      }
    }
    if (look.cluster_filter) clusterFilter(W, H, bx0, by0, bx1, by1, kind, part, material, shade, rule, votes);
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) if (kind[k] === KIND.mesh) index[k] = rampOf[material[k]].indices[shade[k]];
    }
    return;
  }

  const sp = styleParams(look, opts);

  if (look.style === 'portrait_chiaroscuro' || look.style === 'dore_woodcut' || look.style === 'obra_dinn') {
    shadeChiaroscuro(look, ramps, sp, opts, light, W, H, bx0, by0, bx1, by1, kind, part, material, rawNormal, shade, index, rule, S);
    return;
  }

  // carved_woodcut and cel_ink: tone bands 0 (shadow), 1 (mid), 2 (light), cleaned as bands
  const cut0 = sp.tone_cuts[0], cut1 = sp.tone_cuts[1];
  const cel = look.style === 'cel_ink';
  const rimCut = cel && look.rim > 0 ? sp.rim_cut : Infinity;
  for (let y = by0; y <= by1; y++) {
    for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
      if (kind[k] !== KIND.mesh) continue;
      const o = k * 3;
      const v = toneOf(look, light, rawNormal[o], rawNormal[o + 1], rawNormal[o + 2], cel ? 0 : look.rim);
      let bnd = v < cut0 ? 0 : v < cut1 ? 1 : 2;
      // cel rim: a highlight wherever the back light alone is strong enough, lit side or not
      if (bnd < 2 && look.rim * rimTerm(rawNormal[o], rawNormal[o + 1], rawNormal[o + 2], l0, l1, l2) >= rimCut) bnd = 2;
      shade[k] = bnd;
    }
  }
  if (look.cluster_filter) clusterFilter(W, H, bx0, by0, bx1, by1, kind, part, material, shade, rule, votes);

  if (cel) {
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
        if (kind[k] !== KIND.mesh) continue;
        const r = rampOf[material[k]].indices;
        shade[k] = celSteps(r.length)[shade[k]];
        index[k] = r[shade[k]];
      }
    }
    return;
  }

  // carved_woodcut: the mid band is the mid ground cut by 1 px diagonal lines of the shadow step.
  // The lines are locked to the cell, lean toward the key light and never change with the frame.
  const period = sp.hatch_period;
  const lean = l0 <= 0 ? 1 : -1; // light from the left: lines run "/" (x + y constant)
  const minRun = sp.hatch_min_run;
  const band = S.flag; // the cleaned bands, kept while shade[] turns into ramp steps
  for (let y = by0; y <= by1; y++) for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) band[k] = kind[k] === KIND.mesh ? shade[k] : 255;
  for (let y = by0; y <= by1; y++) {
    for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
      if (kind[k] !== KIND.mesh) continue;
      const r = rampOf[material[k]].indices;
      const st = woodcutSteps(r.length);
      let s = st[band[k]];
      if (band[k] === 1 && period >= 2 && (((x + lean * y) % period) + period) % period === 0) {
        // length of this line inside the part's mid band: up-right and down-left for "/", mirrored for "\"
        let run = 1;
        for (let sgn = -1; sgn <= 1 && run < minRun; sgn += 2) {
          for (let t = 1; run < minRun; t++) {
            const xx = x + sgn * lean * t, yy = y - sgn * t;
            if (xx < bx0 || xx > bx1 || yy < by0 || yy > by1) break;
            const q = yy * W + xx;
            if (band[q] !== 1 || part[q] !== part[k]) break;
            run++;
          }
        }
        if (run >= minRun) s = st[0];
      }
      shade[k] = s;
      index[k] = r[s];
    }
  }
}

/**
 * portrait_chiaroscuro. All integer after the tone field is quantised to 0..255:
 *   1. T = round(255 * tone)
 *   2. B = 5x5 binomial blur of T over mesh texels only (weights renormalised at the silhouette)
 *   3. difference of Gaussians as a sharpening: D = T + (T - B) * dog_gain
 *   4. contrast about mid grey, clamp to 0..255
 *   5. ramp step = floor((D * steps + (bayer - 7.5) * dither) / 256), 4x4 Bayer locked to the cell
 *   6. Sobel on T: where |gx| + |gy| reaches sobel_ink and the texel is on the dark side of the
 *      edge, the texel is drawn in the ink colour (kind ink, RULE.style_ink), unless no other
 *      such texel touches it.
 */
function shadeChiaroscuro(
  look: LookSpec,
  ramps: RampSpec,
  sp: StyleParams,
  opts: RenderOptions,
  light: ArrayLike<number>,
  W: number,
  H: number,
  bx0: number,
  by0: number,
  bx1: number,
  by1: number,
  kind: Uint8Array,
  part: Int32Array,
  material: Uint8Array,
  rawNormal: Float64Array,
  shade: Uint8Array,
  index: Uint8Array,
  rule: Uint8Array,
  S: Scratch,
): void {
  const T = S.list; // tone 0..255, -1 off the mesh
  const acc = S.list2; // horizontal blur sums
  const wgt = S.i32; // horizontal blur weights
  const inkAt = S.flag;
  const rampOf = ramps.ramps;
  const hasToneMod = Boolean(opts.toneMulQ8 || (opts.photoLuma && opts.mocapBlendQ8 !== undefined && opts.mocapBlendQ8 < 256));
  const isDore = look.style === 'dore_woodcut';
  const isObra = look.style === 'obra_dinn';
  const l0 = light[0], l1 = light[1], l2 = light[2];
  // the blur reads two texels beyond the box
  const cx0 = bx0 - 2 < 0 ? 0 : bx0 - 2, cy0 = by0 - 2 < 0 ? 0 : by0 - 2;
  const cx1 = bx1 + 2 >= W ? W - 1 : bx1 + 2, cy1 = by1 + 2 >= H ? H - 1 : by1 + 2;
  for (let y = cy0; y <= cy1; y++) {
    for (let x = cx0, k = y * W + cx0; x <= cx1; x++, k++) {
      inkAt[k] = 0;
      if (kind[k] !== KIND.mesh) {
        T[k] = -1;
        continue;
      }
      const o = k * 3;
      const raw = toneOf(look, light, rawNormal[o], rawNormal[o + 1], rawNormal[o + 2]);
      T[k] = hasToneMod ? modulatedTone255(raw, k, opts) : Math.floor(raw * 255 + 0.5);
    }
  }
  // separable binomial [1 4 6 4 1], masked
  const B5 = [1, 4, 6, 4, 1];
  for (let y = cy0; y <= cy1; y++) {
    for (let x = bx0; x <= bx1; x++) {
      let a = 0, w = 0;
      for (let d = -2; d <= 2; d++) {
        const xx = x + d;
        if (xx < cx0 || xx > cx1) continue;
        const t = T[y * W + xx];
        if (t < 0) continue;
        a += B5[d + 2] * t;
        w += B5[d + 2];
      }
      acc[y * W + x] = a;
      wgt[y * W + x] = w;
    }
  }
  const cut0_255 = sp.tone_cuts[0] * 255;
  const cut1_255 = sp.tone_cuts[1] * 255;
  const dorePeriod = sp.hatch_period >= 2 ? sp.hatch_period : 4;
  const fallbackGx = l0 <= 0 ? 0.7071067811865476 : -0.7071067811865476;
  const fallbackGy = 0.7071067811865476;

  for (let y = by0; y <= by1; y++) {
    for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
      const t = T[k];
      if (t < 0) continue;
      let a = 0, w = 0;
      for (let d = -2; d <= 2; d++) {
        const yy = y + d;
        if (yy < cy0 || yy > cy1) continue;
        a += B5[d + 2] * acc[yy * W + x];
        w += B5[d + 2] * wgt[yy * W + x];
      }
      const blur = Math.floor(a / w); // w >= 36: the texel itself is on the mesh
      let d = t + Math.floor(((t - blur) * sp.dog_gain_q8) / 256);
      d = 128 + Math.floor(((d - 128) * sp.contrast_q8) / 256);
      if (d < 0) d = 0;
      else if (d > 255) d = 255;
      const r = rampOf[material[k]].indices;
      const steps = r.length;
      let s: number;

      if (isDore) {
        const st = woodcutSteps(steps);
        if (d < cut0_255) {
          s = st[0];
        } else if (d >= cut1_255) {
          s = d < cut1_255 + 32 && steps >= 4 ? st[1] : st[2];
        } else {
          // Normal-tangent flow engraving: contour grooves follow (-ny, nx), so wave phase varies along (nx, -ny) in texel space.
          s = st[1];
          if (sp.hatch_period !== 0) {
            let samePart = 0;
            const pk = part[k];
            for (let dy = -1; dy <= 1; dy++) {
              const yy = y + dy;
              if (yy < 0 || yy >= H) continue;
              for (let dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                const xx = x + dx;
                if (xx >= 0 && xx < W && kind[yy * W + xx] === KIND.mesh && part[yy * W + xx] === pk) samePart++;
              }
            }
            if (samePart >= 4) {
              const o = k * 3;
              const nx = rawNormal[o], ny = rawNormal[o + 1];
              const len2 = nx * nx + ny * ny;
              let gx = fallbackGx, gy = fallbackGy;
              if (len2 > 0.0064) {
                const inv = 1 / Math.sqrt(len2);
                gx = nx * inv;
                gy = -ny * inv;
              }
              const midFrac = (d - cut0_255) / Math.max(1, cut1_255 - cut0_255);
              const wave = sin(((x * gx + y * gy) * TAU) / dorePeriod);
              // Darker midtones carve wider shadow grooves; brighter midtones carve thin grooves.
              const threshold = 1 - 1.75 * (1 - midFrac);
              if (wave >= threshold) s = st[0];
            }
          }
        }
      } else if (isObra) {
        // 2-tone woodblock halftone stipple between darkest (0) and brightest (steps - 1), plus grazing rim.
        const o = k * 3;
        const rimBoost = look.rim > 0 && look.rim * rimTerm(rawNormal[o], rawNormal[o + 1], rawNormal[o + 2], l0, l1, l2) >= sp.rim_cut;
        if (rimBoost) {
          s = steps - 1;
        } else {
          const lo = cut0_255 * 0.55;
          const hi = cut1_255 + (255 - cut1_255) * 0.55;
          if (d <= lo) s = 0;
          else if (d >= hi) s = steps - 1;
          else {
            const frac16 = ((d - lo) * 16) / Math.max(1, hi - lo);
            const th = CLUSTER4[(y & 3) * 4 + (x & 3)];
            s = frac16 > th + 0.5 ? steps - 1 : 0;
          }
        }
      } else {
        // (2 * bayer - 15) / 2 is the centred threshold -7.5 .. 7.5; dither_q8 / 256 of a step wide in all
        s = Math.floor((d * steps * 32 + (2 * BAYER4[(y & 3) * 4 + (x & 3)] - 15) * sp.dither_q8) / (256 * 32));
        if (s < 0) s = 0;
        else if (s >= steps) s = steps - 1;
      }
      shade[k] = s;
      index[k] = r[s];
      if (sp.sobel_ink > 0) {
        // neighbours off the mesh count as the texel itself: the silhouette draws no Sobel ink
        const at = (xx: number, yy: number): number => {
          if (xx < cx0 || xx > cx1 || yy < cy0 || yy > cy1) return t;
          const q = T[yy * W + xx];
          return q < 0 ? t : q;
        };
        const tl = at(x - 1, y - 1), tc = at(x, y - 1), tr = at(x + 1, y - 1);
        const ml = at(x - 1, y), mr = at(x + 1, y);
        const bl = at(x - 1, y + 1), bc = at(x, y + 1), br = at(x + 1, y + 1);
        const gx = tr + 2 * mr + br - (tl + 2 * ml + bl);
        const gy = bl + 2 * bc + br - (tl + 2 * tc + tr);
        const mag = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
        if (mag >= sp.sobel_ink && 4 * t < tc + ml + mr + bc) inkAt[k] = 1;
      }
    }
  }
  if (sp.sobel_ink > 0) {
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0, k = y * W + bx0; x <= bx1; x++, k++) {
        if (!inkAt[k]) continue;
        // a Sobel mark with no other mark around it is noise, not a line
        let joined = false;
        for (let dy = -1; dy <= 1 && !joined; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const xx = x + dx, yy = y + dy;
            if (xx < cx0 || xx > cx1 || yy < cy0 || yy > cy1) continue;
            if (inkAt[yy * W + xx]) {
              joined = true;
              break;
            }
          }
        }
        if (!joined) continue;
        kind[k] = KIND.ink;
        index[k] = ramps.ink;
        rule[k] |= RULE.style_ink;
      }
    }
  }
}

/**
 * 3x3 intra-part mode filter: a mesh texel whose shade step matches none of its neighbours
 * of the same part and material takes the most common step among them. Up to 3 sweeps.
 */
export function clusterFilter(W: number, H: number, bx0: number, by0: number, bx1: number, by1: number, kind: Uint8Array, part: Int32Array, material: Uint8Array, shade: Uint8Array, rule: Uint8Array, votes: Int32Array): void {
  for (let pass = 0; pass < 3; pass++) {
    let changed = 0;
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0; x <= bx1; x++) {
        const k = y * W + x;
        if (kind[k] !== KIND.mesh) continue;
        let same = false;
        let any = 0;
        const pk = part[k], mk = material[k], sk = shade[k];
        // most texels agree with a neighbour: find that out before counting votes
        for (let dy = -1; dy <= 1 && !same; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            const q = yy * W + xx;
            if (kind[q] !== KIND.mesh || part[q] !== pk || material[q] !== mk) continue;
            if (shade[q] === sk) {
              same = true;
              break;
            }
            any++;
          }
        }
        if (same || any === 0) continue;
        votes.fill(0);
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            const q = yy * W + xx;
            if (kind[q] !== KIND.mesh || part[q] !== pk || material[q] !== mk) continue;
            votes[shade[q]]++;
          }
        }
        let bestShade = 0;
        for (let v = 1; v < 16; v++) if (votes[v] > votes[bestShade]) bestShade = v;
        shade[k] = bestShade;
        rule[k] |= RULE.cluster_filtered;
        changed++;
      }
    }
    if (!changed) break;
  }
}

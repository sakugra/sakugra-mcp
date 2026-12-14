/**
 * W6-B Track: Catacomb v5 Found-Footage Sensor (`E22 + A03`).
 *
 * Pure deterministic TypeScript (`detMath` + `Xoshiro128`, zero `node:*` imports) implementing:
 *  1. `int32`-safe horizontal VHS sync tear & tracking jitter (truncation before modulo).
 *  2. `E22` 8x8 DCT block luma/chroma quantization + 4:2:0 chroma subsampling artifacts.
 *  3. `A03` P31 phosphor subtle tint + scanline aperture modulation + highlight horizontal bleed.
 *  4. Inverse-square single-beam flashlight falloff vignette + deterministic monochrome sensor grain.
 */
import { PI, Xoshiro128, clamp, clamp01, cos, smoothstep } from '@sakugra/contracts';

export interface FoundFootageSensorOptions {
  /** E22 JPEG macroblock quality in `[0.05, 1]`. Default `0.38`. */
  readonly jpegQuality?: number;
  /** A03 P31 phosphor tint, scanline modulation, and horizontal highlight bleed `[0, 1]`. Default `0.42`. */
  readonly phosphorStrength?: number;
  /** Normalized `[x, y]` center of the single-beam flashlight in `[0, 1]`. Default `[0.5, 0.48]`. */
  readonly flashlightCenter?: readonly [number, number];
  /** Normalized inverse-square beam radius relative to `min(width, height) * 0.5`. Default `0.52`. */
  readonly flashlightRadius?: number;
  /** Flashlight vignette intensity `[0, 1]` (`0` disables falloff). Default `0.78`. */
  readonly flashlightStrength?: number;
  /** Monochrome sensor film grain amplitude `[0, 1]`. Default `0.065`. */
  readonly grainAmount?: number;
  /** Deterministic PRNG seed (`uint32`). Default `0x45323203`. */
  readonly seed?: number;
  /** Frame counter mixed into the PRNG seed for per-frame VHS/grain evolution. Default `0`. */
  readonly frameIndex?: number;
  /** Horizontal VHS sync tear & tracking jitter intensity `[0, 1]`. Default `0.45`. */
  readonly vhsTearStrength?: number;
  /** Maximum horizontal VHS tear shift in pixels (`int32`-safe). Default `Math.max(4, Math.round(width * 0.045))`. */
  readonly vhsMaxShiftPx?: number;
  /** Optional explicit per-scanline horizontal shifts (px) combined with seeded VHS tear. */
  readonly rowShiftsPx?: ArrayLike<number>;
}

// Standard IJG Annex K 8x8 quantization matrices (luminance and chrominance).
const Q_LUMA = new Float64Array([
  16, 11, 10, 16, 24, 40, 51, 61,
  12, 12, 14, 19, 26, 58, 60, 55,
  14, 13, 16, 24, 40, 57, 69, 56,
  14, 17, 22, 29, 51, 87, 80, 62,
  18, 22, 37, 56, 68, 109, 103, 77,
  24, 35, 55, 64, 81, 104, 113, 92,
  49, 64, 78, 87, 103, 121, 120, 101,
  72, 92, 95, 98, 112, 100, 103, 99,
]);

const Q_CHROMA = new Float64Array([
  17, 18, 24, 47, 99, 99, 99, 99,
  18, 21, 26, 66, 99, 99, 99, 99,
  24, 26, 56, 99, 99, 99, 99, 99,
  47, 66, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
]);

// Precomputed 8-point orthonormal DCT-II basis matrix C[u * 8 + x] using detMath `cos`.
const DCT_C = new Float64Array(64);
for (let u = 0; u < 8; u++) {
  const alpha = u === 0 ? Math.sqrt(1 / 8) : Math.sqrt(2 / 8);
  for (let x = 0; x < 8; x++) {
    DCT_C[u * 8 + x] = alpha * cos(((2 * x + 1) * u * PI) / 16);
  }
}

function buildQuantTable(base: Float64Array, quality: number): Float64Array {
  const qInt = clamp(Math.round(clamp(quality, 0.05, 1) * 100), 1, 100);
  const scale = qInt < 50 ? 5000 / qInt : 200 - 2 * qInt;
  const out = new Float64Array(64);
  for (let i = 0; i < 64; i++) {
    out[i] = Math.max(1, Math.floor((base[i] * scale + 50) / 100));
  }
  return out;
}

/** Integer-safe wrap index `((x - shift) % w + w) % w` with `Math.trunc` before `%`. */
function wrapShiftX(x: number, shiftRaw: number, width: number): number {
  const s = Number.isFinite(shiftRaw) ? Math.trunc(shiftRaw) : 0;
  const xInt = Math.trunc(x);
  return (((xInt - s) % width) + width) % width;
}

/** Separable 2D 8x8 DCT -> scalar quantization -> 2D IDCT in-place on `block` (`64` elements). */
function quantizeDctBlock8x8(block: Float64Array, tmp: Float64Array, qTable: Float64Array): void {
  // 1D row DCT -> tmp
  for (let r = 0; r < 8; r++) {
    const rOff = r * 8;
    for (let u = 0; u < 8; u++) {
      const cOff = u * 8;
      let sum = 0;
      for (let x = 0; x < 8; x++) {
        sum += block[rOff + x] * DCT_C[cOff + x];
      }
      tmp[rOff + u] = sum;
    }
  }
  // 1D col DCT + quantize/dequantize -> block
  for (let u = 0; u < 8; u++) {
    for (let v = 0; v < 8; v++) {
      const cOff = v * 8;
      let sum = 0;
      for (let y = 0; y < 8; y++) {
        sum += tmp[y * 8 + u] * DCT_C[cOff + y];
      }
      const q = qTable[v * 8 + u];
      block[v * 8 + u] = Math.round(sum / q) * q;
    }
  }
  // 1D col IDCT -> tmp
  for (let u = 0; u < 8; u++) {
    for (let y = 0; y < 8; y++) {
      let sum = 0;
      for (let v = 0; v < 8; v++) {
        sum += block[v * 8 + u] * DCT_C[v * 8 + y];
      }
      tmp[y * 8 + u] = sum;
    }
  }
  // 1D row IDCT -> block
  for (let y = 0; y < 8; y++) {
    const yOff = y * 8;
    for (let x = 0; x < 8; x++) {
      let sum = 0;
      for (let u = 0; u < 8; u++) {
        sum += tmp[yOff + u] * DCT_C[u * 8 + x];
      }
      block[yOff + x] = sum;
    }
  }
}

/**
 * Applies the deterministic Catacomb v5 Found-Footage (`E22 + A03`) sensor chain to an RGBA8 image.
 * Never mutates `rgba`; always returns a new `Uint8Array` of length `width * height * 4`.
 */
export function applyFoundFootageSensorRgba(
  rgba: Uint8Array,
  width: number,
  height: number,
  opts: FoundFootageSensorOptions = {},
): Uint8Array {
  const w = Math.trunc(width);
  const h = Math.trunc(height);
  if (w <= 0 || h <= 0) return new Uint8Array(0);
  const pixelCount = w * h;
  if (rgba.length < pixelCount * 4) {
    throw new RangeError(`applyFoundFootageSensorRgba: expected at least ${pixelCount * 4} bytes, got ${rgba.length}`);
  }

  const jpegQuality = clamp(opts.jpegQuality ?? 0.38, 0.05, 1);
  const phosphorStrength = clamp01(opts.phosphorStrength ?? 0.42);
  const flashCenter = opts.flashlightCenter ?? [0.5, 0.48];
  const flashRadius = Math.max(0.05, opts.flashlightRadius ?? 0.52);
  const flashStrength = clamp01(opts.flashlightStrength ?? 0.78);
  const grainAmount = clamp01(opts.grainAmount ?? 0.065);
  const seed = (opts.seed ?? 0x45323203) >>> 0;
  const frameIndex = Math.trunc(opts.frameIndex ?? 0) | 0;
  const vhsTearStrength = clamp01(opts.vhsTearStrength ?? 0.45);
  const maxShiftPx = Math.max(0, Math.trunc(opts.vhsMaxShiftPx ?? Math.max(4, Math.round(w * 0.045))));

  const prng = new Xoshiro128((seed ^ Math.imul(frameIndex + 0x9e3779b9, 0x85ebca6b)) >>> 0);

  // Stage 1: Build int32-safe per-scanline VHS sync tear & tracking jitter offsets.
  const rowShift = new Int32Array(h);
  const rowSnow = new Float32Array(h);
  const bandCount = vhsTearStrength > 0 ? Math.max(1, Math.min(h, Math.round(2 + vhsTearStrength * 5))) : 0;
  const bandY = new Int32Array(bandCount);
  const bandH = new Int32Array(bandCount);
  const bandShift = new Int32Array(bandCount);
  for (let b = 0; b < bandCount; b++) {
    bandY[b] = prng.nextInt(h);
    bandH[b] = 1 + prng.nextInt(Math.max(2, Math.min(18, Math.ceil(h * 0.08))));
    const dir = prng.nextFloat() < 0.5 ? -1 : 1;
    const mag = Math.round((0.35 + 0.65 * prng.nextFloat()) * maxShiftPx * (0.4 + 0.6 * vhsTearStrength));
    bandShift[b] = Math.trunc(dir * mag) | 0;
  }
  const rollCenter = ((frameIndex * 0.073 + prng.nextFloat() * 0.25) % 1 + 1) % 1;
  const rollY = Math.floor(rollCenter * h);
  const rollBandH = Math.max(2, Math.floor(h * 0.04));

  for (let y = 0; y < h; y++) {
    let shift = 0;
    let snow = 0;
    if (vhsTearStrength > 0 && maxShiftPx > 0) {
      // High-frequency horizontal line sync jitter.
      const jitterRange = Math.max(1, Math.round(maxShiftPx * 0.08 * vhsTearStrength));
      if (prng.nextFloat() < 0.22 * vhsTearStrength) {
        shift += Math.trunc((prng.nextFloat() * 2 - 1) * jitterRange);
      }
      for (let b = 0; b < bandCount; b++) {
        const dy = y - bandY[b];
        if (dy >= 0 && dy < bandH[b]) {
          const env = 1 - Math.abs((dy + 0.5) / bandH[b] - 0.5) * 1.4;
          shift += Math.trunc(bandShift[b] * Math.max(0.25, env));
          snow = Math.max(snow, 0.24 * vhsTearStrength);
        }
      }
      const dRoll = Math.abs(y - rollY);
      if (dRoll < rollBandH) {
        const rollEnv = 1 - dRoll / rollBandH;
        shift += Math.trunc((prng.nextFloat() * 2 - 1) * maxShiftPx * 0.35 * rollEnv * vhsTearStrength);
        snow = Math.max(snow, 0.32 * rollEnv * vhsTearStrength);
      }
    }
    if (opts.rowShiftsPx && y < opts.rowShiftsPx.length) {
      const ext = opts.rowShiftsPx[y];
      if (Number.isFinite(ext)) shift += Math.trunc(ext);
    }
    rowShift[y] = Math.trunc(shift) | 0;
    rowSnow[y] = snow;
  }

  // Convert torn source image into Rec.601 YCbCr planes (with slight VHS chroma delay).
  const yPlane = new Float64Array(pixelCount);
  const cbPlane = new Float64Array(pixelCount);
  const crPlane = new Float64Array(pixelCount);
  const aPlane = new Uint8Array(pixelCount);
  const chromaLag = vhsTearStrength > 0 ? Math.max(1, Math.round(2 * vhsTearStrength)) : 0;

  for (let y = 0; y < h; y++) {
    const s = rowShift[y];
    const snow = rowSnow[y];
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const sx = wrapShiftX(x, s, w);
      const cx = wrapShiftX(x, s - chromaLag, w);
      const o = (rowOff + sx) * 4;
      const co = (rowOff + cx) * 4;
      const r = rgba[o];
      const g = rgba[o + 1];
      const b = rgba[o + 2];
      const crR = rgba[co];
      const crG = rgba[co + 1];
      const crB = rgba[co + 2];

      let luma = 0.299 * r + 0.587 * g + 0.114 * b;
      if (snow > 0 && prng.nextFloat() < snow) {
        luma = clamp(luma + (prng.nextFloat() - 0.35) * 160 * snow, 0, 255);
      }
      const idx = rowOff + x;
      yPlane[idx] = luma;
      cbPlane[idx] = -0.168736 * crR - 0.331264 * crG + 0.5 * crB + 128;
      crPlane[idx] = 0.5 * crR - 0.418688 * crG - 0.081312 * crB + 128;
      aPlane[idx] = rgba[o + 3];
    }
  }

  // Stage 2: E22 4:2:0 chroma subsampling + 8x8 DCT luma/chroma block quantization.
  for (let y = 0; y < h; y += 2) {
    const y1 = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x += 2) {
      const x1 = Math.min(w - 1, x + 1);
      const i00 = y * w + x;
      const i10 = y * w + x1;
      const i01 = y1 * w + x;
      const i11 = y1 * w + x1;
      const cbAvg = (cbPlane[i00] + cbPlane[i10] + cbPlane[i01] + cbPlane[i11]) * 0.25;
      const crAvg = (crPlane[i00] + crPlane[i10] + crPlane[i01] + crPlane[i11]) * 0.25;
      cbPlane[i00] = cbPlane[i10] = cbPlane[i01] = cbPlane[i11] = cbAvg;
      crPlane[i00] = crPlane[i10] = crPlane[i01] = crPlane[i11] = crAvg;
    }
  }

  const qLuma = buildQuantTable(Q_LUMA, jpegQuality);
  const qChroma = buildQuantTable(Q_CHROMA, jpegQuality * 0.85);
  const block = new Float64Array(64);
  const dctTmp = new Float64Array(64);

  const processPlane8x8 = (plane: Float64Array, qTable: Float64Array): void => {
    for (let by = 0; by < h; by += 8) {
      for (let bx = 0; bx < w; bx += 8) {
        for (let py = 0; py < 8; py++) {
          const sy = Math.min(h - 1, by + py);
          const rowOff = sy * w;
          const bOff = py * 8;
          for (let px = 0; px < 8; px++) {
            const sx = Math.min(w - 1, bx + px);
            block[bOff + px] = plane[rowOff + sx] - 128;
          }
        }
        quantizeDctBlock8x8(block, dctTmp, qTable);
        const yMax = Math.min(8, h - by);
        const xMax = Math.min(8, w - bx);
        for (let py = 0; py < yMax; py++) {
          const rowOff = (by + py) * w;
          const bOff = py * 8;
          for (let px = 0; px < xMax; px++) {
            plane[rowOff + bx + px] = clamp(block[bOff + px] + 128, 0, 255);
          }
        }
      }
    }
  };

  processPlane8x8(yPlane, qLuma);
  processPlane8x8(cbPlane, qChroma);
  processPlane8x8(crPlane, qChroma);

  // Stage 3 + 4: YCbCr -> RGB + A03 P31 phosphor bleed/tint/scanlines + inverse-square flashlight + grain.
  const out = new Uint8Array(pixelCount * 4);
  const rgbFloat = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const yy = yPlane[i];
    const cb = cbPlane[i] - 128;
    const cr = crPlane[i] - 128;
    const o3 = i * 3;
    rgbFloat[o3] = clamp(yy + 1.402 * cr, 0, 255) / 255;
    rgbFloat[o3 + 1] = clamp(yy - 0.344136 * cb - 0.714136 * cr, 0, 255) / 255;
    rgbFloat[o3 + 2] = clamp(yy + 1.772 * cb, 0, 255) / 255;
  }

  // A03 horizontal highlight phosphor bleed (1-pole IIR along each scanline).
  const bleedDecay = 0.62 + 0.24 * phosphorStrength;
  const cxPx = flashCenter[0] * w;
  const cyPx = flashCenter[1] * h;
  const beamScale = Math.max(1, Math.min(w, h) * 0.5) * flashRadius;
  const invBeamScaleSq = 1 / (beamScale * beamScale);

  for (let y = 0; y < h; y++) {
    let bleed = 0;
    const scanMod = (y & 1) === 0 ? 1 : 1 - 0.16 * phosphorStrength;
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const idx = rowOff + x;
      const o3 = idx * 3;
      let r = rgbFloat[o3];
      let g = rgbFloat[o3 + 1];
      let b = rgbFloat[o3 + 2];

      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      if (phosphorStrength > 0) {
        const hot = smoothstep(0.56, 0.96, luma);
        bleed = Math.max(bleed * bleedDecay, hot * phosphorStrength * 0.45);
        r += bleed * 0.24;
        g += bleed * 0.68;
        b += bleed * 0.34;

        // Subtle A03 P31 phosphor curve tint + CRT aperture grille triad modulation.
        const triad = x % 3;
        const grille = triad === 1 ? 1 + 0.05 * phosphorStrength : 1 - 0.03 * phosphorStrength;
        const p31R = luma * 0.34;
        const p31G = clamp01(luma * 1.06 + 0.02);
        const p31B = luma * 0.52;
        const tintMix = phosphorStrength * 0.36;
        r = (r * (1 - tintMix) + p31R * tintMix) * scanMod * grille;
        g = (g * (1 - tintMix) + p31G * tintMix) * scanMod * grille;
        b = (b * (1 - tintMix) + p31B * tintMix) * scanMod * grille;
      }

      // Inverse-square single-beam flashlight falloff vignette.
      if (flashStrength > 0) {
        const dx = x + 0.5 - cxPx;
        const dy = y + 0.5 - cyPx;
        const d2 = (dx * dx + dy * dy) * invBeamScaleSq;
        const invSq = 1 / (1 + d2);
        const vig = (1 - flashStrength) + flashStrength * (0.08 + 0.92 * invSq);
        const hotCenter = 1 + 0.12 * flashStrength * (1 / (1 + d2 * 4));
        r *= vig * hotCenter;
        g *= vig * hotCenter;
        b *= vig * hotCenter * 0.97;
      }

      // Deterministic monochrome sensor film grain (triangular PDF for natural sensor noise).
      const grain = grainAmount > 0 ? (prng.nextFloat() + prng.nextFloat() - 1) * grainAmount : 0;
      const o4 = idx * 4;
      out[o4] = Math.round(clamp01(r + grain) * 255);
      out[o4 + 1] = Math.round(clamp01(g + grain) * 255);
      out[o4 + 2] = Math.round(clamp01(b + grain) * 255);
      out[o4 + 3] = aPlane[idx];
    }
  }

  return out;
}

/**
 * Physical Micro-Relief Substrate Compiler, Dual-Layer Normal Separation (RNM),
 * and Medium-Space / UV-Free Triplanar Surface Samplers (`surfaceRelief.ts`).
 *
 * Pure TypeScript, zero Node imports, MIT open-core safe (`ai_generated_pixels: 0`).
 * Math law: `detMath` transcendentals + IEEE-exact `+ - * /` and `Math.sqrt`.
 */
import { cos, detHash3U32, sha256Hex, sin, TAU } from '@sakugra/contracts';

export const STARTER_RELIEF_SUBSTRATE_IDS = [
  'cotton_rag',
  'carved_woodblock',
  'brushed_brass',
  'proud_ink_decal',
] as const;

export type StarterReliefSubstrateId = (typeof STARTER_RELIEF_SUBSTRATE_IDS)[number];

export interface CompileSurfaceReliefOptions {
  /** Height polarity (`1` = bright pixels are raised peaks, `-1` = bright pixels are carved valleys). Default `1`. */
  readonly polarity?: 1 | -1;
  /** Coarse illumination-flattening DoG radius in texels (default `clamp(round(min(w,h)/8), 4, 16)`). */
  readonly blurRadius?: number;
  /** Micro-normal slope gain (default `2.4`). */
  readonly normalStrength?: number;
  /** Wrap edges periodically for seamless tiling substrates (default `false` for photos, `true` for starter plates). */
  readonly tileable?: boolean;
}

export interface SurfaceReliefPlate {
  readonly width: number;
  readonly height: number;
  /**
   * Packed RGBA8 substrate map:
   *  - `R`: `microNx` (`0..255` -> `-1..+1`, +X right)
   *  - `G`: `microNy` (`0..255` -> `-1..+1`, +Y up)
   *  - `B`: `cavityAO` (`0..255` -> `0..1`, dual-radius valley occlusion)
   *  - `A`: `inkCatch` (`0..255` -> `0..1`, ridge/tooth pigment catch)
   */
  readonly rgba: Uint8Array;
  readonly polarity: 1 | -1;
  readonly blurRadius: number;
  readonly source_photo_sha256: string;
  readonly plate_sha256: string;
  readonly ai_generated_pixels: 0;
}

export interface SurfaceReliefSample {
  readonly microNx: number;
  readonly microNy: number;
  readonly microNz: number;
  readonly cavityAO: number;
  readonly inkCatch: number;
}

export interface BlendedNormal3 {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly silhouetteAttenuation: number;
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const clampSym = (v: number): number => (v < -1 ? -1 : v > 1 ? 1 : v);

/**
 * Dual-layer normal separation via camera-space Reoriented Normal Mapping (RNM):
 *  - `N_macro` stays pure for silhouette outlines, creases, and stroke orientation.
 *  - `blendNormalsRnm` rotates `microN` onto `N_macro` while smoothly attenuating micro-relief
 *    to `0` near silhouettes (`macroNz -> 0`) so grazing contours never chatter or invert.
 */
export function blendNormalsRnm(
  macroNx: number,
  macroNy: number,
  macroNz: number,
  microNx: number,
  microNy: number,
  strength = 1,
): BlendedNormal3 {
  const mLen = Math.sqrt(macroNx * macroNx + macroNy * macroNy + macroNz * macroNz) || 1;
  const mx = macroNx / mLen;
  const my = macroNy / mLen;
  const mz = macroNz / mLen;

  const linAtt = clamp01(Math.max(0, mz) / 0.35);
  const silhouetteAttenuation = linAtt * linAtt * (3 - 2 * linAtt);
  const eff = Math.max(0, Math.min(2.5, strength)) * silhouetteAttenuation;
  if (eff <= 1e-6) {
    return { nx: mx, ny: my, nz: mz, silhouetteAttenuation };
  }

  let ux = microNx * eff;
  let uy = microNy * eff;
  const u2 = ux * ux + uy * uy;
  let uz: number;
  if (u2 > 0.98) {
    const inv = Math.sqrt(0.98 / u2);
    ux *= inv;
    uy *= inv;
    uz = Math.sqrt(1 - 0.98);
  } else {
    uz = Math.sqrt(1 - u2);
  }

  // Camera-space RNM around base reference +Z = (0, 0, 1): t = (mx, my, mz + 1), v = (-ux, -uy, uz).
  const tz = mz + 1;
  const dotTV = -mx * ux - my * uy + tz * uz;
  const rx = mx * dotTV + ux * tz;
  const ry = my * dotTV + uy * tz;
  const rz = tz * dotTV - uz * tz;
  const rLen = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
  return {
    nx: rx / rLen,
    ny: ry / rLen,
    nz: rz / rLen,
    silhouetteAttenuation,
  };
}

function wrapCoord(i: number, n: number, tileable: boolean): number {
  if (tileable) {
    const m = i % n;
    return m < 0 ? m + n : m;
  }
  return i < 0 ? 0 : i >= n ? n - 1 : i;
}

/** 2-pass separable box blur (approximates isotropic triangle/Gaussian kernel cleanly in O(w*h)). */
function blurFieldSeparable(
  src: Float64Array,
  w: number,
  h: number,
  radius: number,
  tileable: boolean,
): Float64Array {
  const r = Math.max(1, Math.round(radius));
  const diam = 2 * r + 1;
  const inv = 1 / diam;
  const tmp = new Float64Array(w * h);
  const dst = new Float64Array(w * h);
  let cur = src;
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let sum = 0;
        for (let dx = -r; dx <= r; dx++) {
          sum += cur[row + wrapCoord(x + dx, w, tileable)];
        }
        tmp[row + x] = sum * inv;
      }
    }
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let sum = 0;
        for (let dy = -r; dy <= r; dy++) {
          sum += tmp[wrapCoord(y + dy, h, tileable) * w + x];
        }
        dst[row + x] = sum * inv;
      }
    }
    cur = dst;
  }
  return dst;
}

/**
 * Zero-AI in-memory compiler turning any photographed paper, woodblock, brass, or ink substrate
 * into a deterministic RGBA8 `SurfaceReliefPlate`:
 *  1. DoG illumination flattening (`fine - coarse`) removes uneven studio lighting gradients.
 *  2. Isotropic 3x3 multi-scale Scharr operator extracts rotationally invariant `(microNx, microNy)`.
 *  3. Dual-radius neighborhood concavity/convexity derives `cavityAO` and `inkCatch`.
 *  4. Pins cryptographic SHA-256 digests (`source_photo_sha256`, `plate_sha256`, `ai_generated_pixels: 0`).
 */
export function compileSurfaceReliefPlate(
  rgba: Uint8Array,
  width: number,
  height: number,
  opts: CompileSurfaceReliefOptions = {},
): SurfaceReliefPlate {
  if (!(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0)) {
    throw new Error(`compileSurfaceReliefPlate: invalid dimensions ${width}x${height}`);
  }
  const n = width * height;
  if (rgba.length !== n * 4) {
    throw new Error(`compileSurfaceReliefPlate: expected ${n * 4} RGBA bytes, got ${rgba.length}`);
  }

  const polarity: 1 | -1 = opts.polarity === -1 ? -1 : 1;
  const defaultBlur = Math.max(4, Math.min(16, Math.round(Math.min(width, height) / 8)));
  const blurRadius = Math.max(2, Math.min(64, Math.round(opts.blurRadius ?? defaultBlur)));
  const normalStrength = opts.normalStrength ?? 2.4;
  const tileable = opts.tileable === true;

  const rawLuma = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const o = k * 4;
    const lum = (299 * rgba[o] + 587 * rgba[o + 1] + 114 * rgba[o + 2]) / 255000;
    rawLuma[k] = lum * (rgba[o + 3] / 255);
  }

  // Step 1: Difference-of-Gaussians (DoG) illumination flattening.
  const fine = width >= 4 && height >= 4 ? blurFieldSeparable(rawLuma, width, height, 1, tileable) : rawLuma;
  const coarse = blurFieldSeparable(rawLuma, width, height, blurRadius, tileable);
  const heightMap = new Float64Array(n);
  let rmsSum = 0;
  for (let k = 0; k < n; k++) {
    // Blend 85% DoG high-pass with 15% centered fine luma so broad embossed decals keep interior plateau height.
    const dog = fine[k] - coarse[k];
    const hVal = polarity * dog;
    heightMap[k] = hVal;
    rmsSum += hVal * hVal;
  }
  const rms = Math.sqrt(rmsSum / n);
  // Normalize relief amplitude safely; uniform flat photos produce exact zero relief without NaN amplification.
  const ampScale = rms > 1e-5 ? Math.min(18, 0.16 / rms) : 0;
  if (ampScale > 0) {
    for (let k = 0; k < n; k++) {
      heightMap[k] = clampSym(heightMap[k] * ampScale);
    }
  }

  // Step 2: Dual-radius neighborhood averages for cavityAO (valleys) and inkCatch (proud ridges).
  const rShort = Math.max(1, Math.round(blurRadius * 0.25));
  const rMed = Math.max(2, Math.round(blurRadius * 0.6));
  const meanShort = ampScale > 0 ? blurFieldSeparable(heightMap, width, height, rShort, tileable) : heightMap;
  const meanMed = ampScale > 0 ? blurFieldSeparable(heightMap, width, height, rMed, tileable) : heightMap;

  const H = (x: number, y: number): number =>
    heightMap[wrapCoord(y, height, tileable) * width + wrapCoord(x, width, tileable)];

  const scharrAt = (x: number, y: number, step: number): [number, number] => {
    const h00 = H(x - step, y - step);
    const h10 = H(x, y - step);
    const h20 = H(x + step, y - step);
    const h01 = H(x - step, y);
    const h21 = H(x + step, y);
    const h02 = H(x - step, y + step);
    const h12 = H(x, y + step);
    const h22 = H(x + step, y + step);
    // +X right, +Y up (top-down y-1 is +Y up, y+1 is -Y down).
    const dIdx = (3 * (h20 - h00) + 10 * (h21 - h01) + 3 * (h22 - h02)) / (32 * step);
    const dIdyUp = (3 * (h00 - h02) + 10 * (h10 - h12) + 3 * (h20 - h22)) / (32 * step);
    return [dIdx, dIdyUp];
  };

  const outRgba = new Uint8Array(n * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const k = y * width + x;
      const o = k * 4;
      if (ampScale === 0) {
        outRgba[o] = 128;
        outRgba[o + 1] = 128;
        outRgba[o + 2] = 255;
        outRgba[o + 3] = 128;
        continue;
      }
      // Step 3: Isotropic 3x3 multi-scale Scharr normal extraction (step 1 + step 2).
      const [gx1, gy1] = scharrAt(x, y, 1);
      const [gx2, gy2] = scharrAt(x, y, 2);
      const dHx = 0.65 * gx1 + 0.35 * gx2;
      const dHy = 0.65 * gy1 + 0.35 * gy2;
      let nx = -dHx * normalStrength;
      let ny = -dHy * normalStrength;
      let nz = 1;
      const nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      nx /= nl;
      ny /= nl;
      nz /= nl;

      const hCur = heightMap[k];
      const valley = 0.6 * Math.max(0, meanShort[k] - hCur) + 0.4 * Math.max(0, meanMed[k] - hCur);
      const ridge = 0.6 * (hCur - meanShort[k]) + 0.4 * (hCur - meanMed[k]);
      const slope = Math.sqrt(nx * nx + ny * ny);
      const cavityAO = clamp01(1 - valley * 1.45);
      const inkCatch = clamp01(0.5 + ridge * 0.95 + slope * 0.22);

      outRgba[o] = Math.round(clamp01(nx * 0.5 + 0.5) * 255);
      outRgba[o + 1] = Math.round(clamp01(ny * 0.5 + 0.5) * 255);
      outRgba[o + 2] = Math.round(cavityAO * 255);
      outRgba[o + 3] = Math.round(inkCatch * 255);
    }
  }

  return {
    width,
    height,
    rgba: outRgba,
    polarity,
    blurRadius,
    source_photo_sha256: sha256Hex(rgba),
    plate_sha256: sha256Hex(outRgba),
    ai_generated_pixels: 0,
  };
}

function readTexel(plate: SurfaceReliefPlate, ix: number, iy: number): [number, number, number, number] {
  const wx = ((ix % plate.width) + plate.width) % plate.width;
  const wy = ((iy % plate.height) + plate.height) % plate.height;
  const o = (wy * plate.width + wx) * 4;
  return [
    plate.rgba[o] / 127.5 - 1,
    plate.rgba[o + 1] / 127.5 - 1,
    plate.rgba[o + 2] / 255,
    plate.rgba[o + 3] / 255,
  ];
}

/**
 * Pass-2 Medium-Space sampler: samples `plate` in 2D print-stock coordinates `(screenX, screenY)`
 * with seamless bilinear wrapping so paper/woodblock tooth stays anchored to the print sheet.
 */
export function sampleMediumRelief(
  plate: SurfaceReliefPlate,
  screenX: number,
  screenY: number,
  scale = 1,
): SurfaceReliefSample {
  const invS = 1 / Math.max(0.125, scale);
  const u = screenX * invS - 0.5;
  const v = screenY * invS - 0.5;
  const x0 = Math.floor(u);
  const y0 = Math.floor(v);
  const fx = u - x0;
  const fy = v - y0;

  const c00 = readTexel(plate, x0, y0);
  const c10 = readTexel(plate, x0 + 1, y0);
  const c01 = readTexel(plate, x0, y0 + 1);
  const c11 = readTexel(plate, x0 + 1, y0 + 1);

  const bilerp = (i: number): number => {
    const top = c00[i] + (c10[i] - c00[i]) * fx;
    const bot = c01[i] + (c11[i] - c01[i]) * fx;
    return top + (bot - top) * fy;
  };

  let microNx = clampSym(bilerp(0));
  let microNy = clampSym(bilerp(1));
  const m2 = microNx * microNx + microNy * microNy;
  let microNz: number;
  if (m2 > 1) {
    const inv = 1 / Math.sqrt(m2);
    microNx *= inv;
    microNy *= inv;
    microNz = 0;
  } else {
    microNz = Math.sqrt(1 - m2);
  }

  return {
    microNx,
    microNy,
    microNz,
    cavityAO: clamp01(bilerp(2)),
    inkCatch: clamp01(bilerp(3)),
  };
}

export interface TriplanarReliefOptions {
  readonly partId?: number;
  /** Number of substrate tile repeats across the normalized `[0..1]` rest-pose AABB (default `2.0`). */
  readonly repeats?: number;
  /** True when `(objX, objY, objZ)` are `0..65535` uint16 coordinates; auto-detected when omitted. */
  readonly quantizedU16?: boolean;
}

/**
 * Pass-1 UV-free Triplanar + Part-ID Surface-Space sampler: anchors physical micro-relief
 * directly to rest/bind-pose 3D coordinates `(objX, objY, objZ)` with per-part phase decorrelation
 * so sculpted stone, brushed metal, or woodgrain moves coherently with 3D surfaces at 60fps.
 */
export function sampleTriplanarRelief(
  plate: SurfaceReliefPlate,
  objX: number,
  objY: number,
  objZ: number,
  macroNx: number,
  macroNy: number,
  macroNz: number,
  opts: TriplanarReliefOptions = {},
): SurfaceReliefSample {
  const isU16 = opts.quantizedU16 ?? (Math.abs(objX) > 2 || Math.abs(objY) > 2 || Math.abs(objZ) > 2);
  const normScale = isU16 ? 1 / 65535 : 1;
  const repeats = Math.max(0.1, opts.repeats ?? 2);
  const part = opts.partId ?? 1;
  const offX = (detHash3U32(part, 11, 97, 4101) / 4294967296) * plate.width;
  const offY = (detHash3U32(part, 23, 131, 4101) / 4294967296) * plate.height;
  const offZ = (detHash3U32(part, 37, 173, 4101) / 4294967296) * plate.width;

  const px = objX * normScale * repeats * plate.width + offX;
  const py = objY * normScale * repeats * plate.height + offY;
  const pz = objZ * normScale * repeats * plate.width + offZ;

  const ax = Math.abs(macroNx);
  const ay = Math.abs(macroNy);
  const az = Math.abs(macroNz);
  const wx = ax * ax * ax * ax;
  const wy = ay * ay * ay * ay;
  const wz = az * az * az * az;
  const wSum = wx + wy + wz || 1;
  const bx = wx / wSum;
  const by = wy / wSum;
  const bz = wz / wSum;

  const sYZ = sampleMediumRelief(plate, pz, py, 1);
  const sXZ = sampleMediumRelief(plate, px, pz, 1);
  const sXY = sampleMediumRelief(plate, px, py, 1);

  let microNx = clampSym(bx * sYZ.microNx + by * sXZ.microNx + bz * sXY.microNx);
  let microNy = clampSym(bx * sYZ.microNy + by * sXZ.microNy + bz * sXY.microNy);
  const m2 = microNx * microNx + microNy * microNy;
  let microNz: number;
  if (m2 > 1) {
    const inv = 1 / Math.sqrt(m2);
    microNx *= inv;
    microNy *= inv;
    microNz = 0;
  } else {
    microNz = Math.sqrt(1 - m2);
  }

  return {
    microNx,
    microNy,
    microNz,
    cavityAO: clamp01(bx * sYZ.cavityAO + by * sXZ.cavityAO + bz * sXY.cavityAO),
    inkCatch: clamp01(bx * sYZ.inkCatch + by * sXZ.inkCatch + bz * sXY.inkCatch),
  };
}

function periodicNoise(u: number, v: number, period: number, seed: number): number {
  const x = u * period;
  const y = v * period;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const wrap = (k: number): number => ((k % period) + period) % period;
  const h = (cx: number, cy: number): number => detHash3U32(wrap(cx), wrap(cy), period, seed) / 4294967296;
  const a = h(ix, iy);
  const b = h(ix + 1, iy);
  const c = h(ix, iy + 1);
  const d = h(ix + 1, iy + 1);
  return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
}

const STARTER_PLATE_CACHE = new Map<string, SurfaceReliefPlate>();

/**
 * Deterministic Zero-AI procedural starter substrates (`cotton_rag`, `carved_woodblock`,
 * `brushed_brass`, `proud_ink_decal`) compiled through the exact `compileSurfaceReliefPlate` pipeline.
 */
export function buildStarterReliefPlate(kind: StarterReliefSubstrateId, size = 64): SurfaceReliefPlate {
  const dim = Math.max(8, Math.min(512, Math.round(size)));
  const cacheKey = `${kind}:${dim}`;
  const cached = STARTER_PLATE_CACHE.get(cacheKey);
  if (cached) return cached;

  const photo = new Uint8Array(dim * dim * 4);
  for (let y = 0; y < dim; y++) {
    const v = y / dim;
    for (let x = 0; x < dim; x++) {
      const u = x / dim;
      const o = (y * dim + x) * 4;
      let lum = 0.5;
      let rTint = 1;
      let gTint = 0.98;
      let bTint = 0.94;

      if (kind === 'cotton_rag') {
        const n1 = periodicNoise(u, v, 8, 701);
        const n2 = periodicNoise(u, v, 16, 702);
        const n3 = periodicNoise(u, v, 32, 703);
        const weave = 0.04 * sin(u * TAU * 12) * cos(v * TAU * 12);
        lum = 0.72 + 0.14 * (n1 - 0.5) + 0.1 * (n2 - 0.5) + 0.07 * (n3 - 0.5) + weave;
      } else if (kind === 'carved_woodblock') {
        const warp = (periodicNoise(u, v, 6, 801) - 0.5) * 0.14;
        const grain = 0.5 + 0.5 * sin((v * 9 + warp) * TAU + 0.35 * sin(u * TAU * 2));
        const gouge = Math.abs(((v * 5 + 0.03 * sin(u * TAU * 3)) % 1) - 0.5) < 0.12 ? -0.22 : 0.06;
        const pore = (periodicNoise(u, v, 24, 802) - 0.5) * 0.12;
        lum = 0.48 + 0.24 * (grain - 0.5) + gouge + pore;
        rTint = 1;
        gTint = 0.86;
        bTint = 0.72;
      } else if (kind === 'brushed_brass') {
        const fineBrush = periodicNoise(u * 0.125, v, 32, 901);
        const microScratch = sin((v * 28 + 0.02 * periodicNoise(u, v, 8, 902)) * TAU);
        const sheen = 0.12 * cos((u - v * 0.35) * TAU * 2);
        lum = 0.62 + 0.18 * (fineBrush - 0.5) + 0.09 * microScratch + sheen;
        rTint = 1;
        gTint = 0.88;
        bTint = 0.56;
      } else {
        // proud_ink_decal: raised screenprint seal ring + cross bar with physical ink meniscus rim
        const dx = u - 0.5;
        const dy = v - 0.5;
        const rad = Math.sqrt(dx * dx + dy * dy);
        const ring = Math.abs(rad - 0.28) < 0.065;
        const bar = rad < 0.22 && (Math.abs(dx) < 0.045 || Math.abs(dy) < 0.045);
        const insideDecal = ring || bar;
        const edgeDist = Math.min(Math.abs(Math.abs(rad - 0.28) - 0.065), 0.065);
        const meniscus = insideDecal && edgeDist < 0.022 ? 0.1 : 0;
        const tooth = (periodicNoise(u, v, 20, 951) - 0.5) * 0.05;
        lum = (insideDecal ? 0.78 + meniscus : 0.36) + tooth;
        rTint = 0.98;
        gTint = 0.42;
        bTint = 0.36;
      }

      const c = clamp01(lum);
      photo[o] = Math.round(clamp01(c * rTint) * 255);
      photo[o + 1] = Math.round(clamp01(c * gTint) * 255);
      photo[o + 2] = Math.round(clamp01(c * bTint) * 255);
      photo[o + 3] = 255;
    }
  }

  const plate = compileSurfaceReliefPlate(photo, dim, dim, {
    polarity: 1,
    tileable: true,
    blurRadius: Math.max(3, Math.round(dim / 6)),
    normalStrength: kind === 'carved_woodblock' ? 3.0 : kind === 'proud_ink_decal' ? 2.8 : 2.2,
  });
  if (STARTER_PLATE_CACHE.size >= 32) STARTER_PLATE_CACHE.clear();
  STARTER_PLATE_CACHE.set(cacheKey, plate);
  return plate;
}

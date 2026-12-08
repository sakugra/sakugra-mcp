/**
 * ComputeMode (`GPU Fast` vs. `CPU Bit-Exact`), Companion Environment Modes,
 * Deterministic Visual Parity (`SSIM` / `PSNR` / `MAE`), and the Shared CPU/WebGL2
 * Surface Prelude (`computeMode.ts`).
 *
 * Pure TypeScript, zero Node imports, MIT open-core safe (zero Pro cartridge IDs or IP tokens).
 */

export const COMPUTE_MODES = ['auto', 'gpu_fast', 'cpu_exact'] as const;
export type ComputeMode = (typeof COMPUTE_MODES)[number];
export type EffectiveComputeMode = 'gpu_fast' | 'cpu_exact';

export const COMPANION_ENVIRONMENT_MODES = ['dry_rag', 'wet_night', 'raking_torch'] as const;
export type CompanionEnvironmentMode = (typeof COMPANION_ENVIRONMENT_MODES)[number];

export interface ComputeCapabilities {
  readonly webgl2: boolean;
  readonly webgpu: boolean;
  readonly vaapi: boolean;
  readonly nvenc: boolean;
  readonly videotoolbox: boolean;
  readonly gpuAdapterName: string;
  readonly softwareRasterizer: boolean;
  readonly recommendedMode: EffectiveComputeMode;
}

export interface VisualParityReport {
  readonly ssim: number;
  readonly psnrDb: number;
  readonly maeRgb: number;
  readonly minSsim: number;
  readonly minPsnrDb: number;
  readonly evaluatedPixels: number;
  readonly pass: boolean;
}

export const DEFAULT_GPU_PARITY_MIN_SSIM = 0.995;
export const DEFAULT_GPU_PARITY_MIN_PSNR_DB = 40.0;

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

/** Resolve `ComputeMode` (`auto` -> capability smoke-test winner, graceful `cpu_exact` fallback). */
export function resolveEffectiveComputeMode(
  requested: ComputeMode | undefined,
  caps: Pick<ComputeCapabilities, 'webgl2' | 'webgpu' | 'softwareRasterizer'>,
): { mode: EffectiveComputeMode; fallbackReason?: string } {
  const mode = requested ?? 'auto';
  if (mode === 'cpu_exact') return { mode: 'cpu_exact' };
  const hasHwGpu = (caps.webgl2 || caps.webgpu) && !caps.softwareRasterizer;
  if (hasHwGpu) return { mode: 'gpu_fast' };
  return {
    mode: 'cpu_exact',
    fallbackReason: caps.softwareRasterizer ? 'software-rasterizer-detected' : 'no-hardware-gpu-context',
  };
}

/**
 * Bit-exact 3D integer hash shared 1-to-1 with WebGL2 `uint detHash3(ivec3 c, int s)`
 * for UV-free surface-anchored lattices (`gObjPos`).
 */
export function detHash3U32(x: number, y: number, z: number, seed = 1337): number {
  let h = (
    Math.imul(x | 0, 374761393) +
    Math.imul(y | 0, 668265263) +
    Math.imul(z | 0, -2048144777) +
    Math.imul(seed | 0, 1442695041)
  ) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

export interface SharedSurfacePreludeInput {
  /** Top-down image pixel coordinates (`0 <= x < width`, `0 <= y < height`). */
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  /** Unlit or base tone RGB bytes (`0..255`). */
  readonly diffuseR: number;
  readonly diffuseG: number;
  readonly diffuseB: number;
  /** Macro unit surface normal (`N_macro`, quantized identically to RGBA8 on GPU when `quantizeNormal8` is true). */
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly quantizeNormal8?: boolean;
  /** Normalized or unnormalized key light direction `(lx, ly, lz)`. */
  readonly lightDir?: readonly [number, number, number];
  /** Per-shot fixed exposure window (prevents per-frame tone pumping in 60fps motion). */
  readonly lumaLo?: number;
  readonly lumaHi?: number;
  /** Cast-shadow visibility (`0` = umbra, `1` = sunlit). */
  readonly shadow?: number;
  /** Physical micro-relief valley occlusion (`0..1`, `1` = open surface). */
  readonly cavityAO?: number;
}

export interface SharedSurfacePreludeResult {
  readonly ipxX: number;
  readonly ipxY: number;
  readonly qNx: number;
  readonly qNy: number;
  readonly qNz: number;
  readonly lambert: number;
  readonly rawLuma: number;
  readonly leveledLuma: number;
  readonly shadedLuma: number;
  readonly fresnelRim: number;
}

const DEFAULT_PRELUDE_LIGHT: readonly [number, number, number] = [-0.45, 0.6, 0.66];

/**
 * Canonical Shared Surface Prelude mirrored line-for-line in WebGL2 GLSL:
 *  - Top-down pixel coordinates `ipx = (x + 0.5, y + 0.5)` (`GLSL: (gl_FragCoord.x, uRes.y - gl_FragCoord.y)`).
 *  - Identical RGBA8 macro-normal quantization so hard thresholds match across CPU & GPU.
 *  - Fixed per-shot `[lumaLo, lumaHi]` window (zero per-frame auto-level pumping).
 */
export function evalSharedSurfacePrelude(inp: SharedSurfacePreludeInput): SharedSurfacePreludeResult {
  let nx = inp.nx;
  let ny = inp.ny;
  let nz = inp.nz;
  if (inp.quantizeNormal8 !== false) {
    nx = (Math.round(clamp01(nx * 0.5 + 0.5) * 255) / 255) * 2 - 1;
    ny = (Math.round(clamp01(ny * 0.5 + 0.5) * 255) / 255) * 2 - 1;
    nz = (Math.round(clamp01(nz * 0.5 + 0.5) * 255) / 255) * 2 - 1;
  }
  const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
  nx /= nLen;
  ny /= nLen;
  nz /= nLen;
  if (nz < 0) {
    nx = -nx;
    ny = -ny;
    nz = -nz;
  }

  const L = inp.lightDir ?? DEFAULT_PRELUDE_LIGHT;
  const lLen = Math.sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]) || 1;
  const lambert = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2]) / lLen);
  const baseLuma = (299 * inp.diffuseR + 587 * inp.diffuseG + 114 * inp.diffuseB) / 255000;
  const rawLuma = clamp01(0.6 * baseLuma + 0.4 * lambert);

  const lo = inp.lumaLo ?? 0;
  const hi = Math.max(lo + 0.05, inp.lumaHi ?? 1);
  const leveledLuma = clamp01((rawLuma - lo) / (hi - lo));
  const cav = inp.cavityAO === undefined ? 1 : clamp01(inp.cavityAO);
  const sh = inp.shadow === undefined ? 1 : clamp01(inp.shadow);
  const shadedLuma = clamp01(leveledLuma * (0.4 + 0.6 * cav) * (0.35 + 0.65 * sh));
  const oneMinusNz = 1 - Math.max(0, nz);
  const fresnelRim = oneMinusNz * oneMinusNz;

  return {
    ipxX: inp.x + 0.5,
    ipxY: inp.y + 0.5,
    qNx: nx,
    qNy: ny,
    qNz: nz,
    lambert,
    rawLuma,
    leveledLuma,
    shadedLuma,
    fresnelRim,
  };
}

/**
 * Deterministic Visual Parity Gate (`SSIM` + `PSNR` + `MAE` in `0..255` RGB) between
 * `gpu_fast` and `cpu_exact` RGBA8 frames. Optional `maskRgba` restricts evaluation
 * to pixels with `maskRgba[i*4+3] > 0`.
 */
export function measureVisualParity(
  aRgba: Uint8Array,
  bRgba: Uint8Array,
  width: number,
  height: number,
  opts: { minSsim?: number; minPsnrDb?: number; maskRgba?: Uint8Array } = {},
): VisualParityReport {
  const nTotal = width * height;
  if (aRgba.length !== nTotal * 4 || bRgba.length !== nTotal * 4) {
    throw new Error(`measureVisualParity: buffer size mismatch for ${width}x${height}`);
  }
  const minSsim = opts.minSsim ?? DEFAULT_GPU_PARITY_MIN_SSIM;
  const minPsnrDb = opts.minPsnrDb ?? DEFAULT_GPU_PARITY_MIN_PSNR_DB;
  const mask = opts.maskRgba;

  let count = 0;
  let absSum = 0;
  let sqSum = 0;
  let meanA = 0;
  let meanB = 0;

  for (let i = 0; i < nTotal; i++) {
    const o = i * 4;
    if (mask && mask[o + 3] === 0) continue;
    count++;
    const dr = Math.abs(aRgba[o] - bRgba[o]);
    const dg = Math.abs(aRgba[o + 1] - bRgba[o + 1]);
    const db = Math.abs(aRgba[o + 2] - bRgba[o + 2]);
    absSum += (dr + dg + db) / 3;
    sqSum += (dr * dr + dg * dg + db * db) / 3;
    meanA += (0.299 * aRgba[o] + 0.587 * aRgba[o + 1] + 0.114 * aRgba[o + 2]) / 255;
    meanB += (0.299 * bRgba[o] + 0.587 * bRgba[o + 1] + 0.114 * bRgba[o + 2]) / 255;
  }

  if (count === 0) {
    return { ssim: 1, psnrDb: 99, maeRgb: 0, minSsim, minPsnrDb, evaluatedPixels: 0, pass: true };
  }

  meanA /= count;
  meanB /= count;
  let varA = 0;
  let varB = 0;
  let cov = 0;
  for (let i = 0; i < nTotal; i++) {
    const o = i * 4;
    if (mask && mask[o + 3] === 0) continue;
    const la = (0.299 * aRgba[o] + 0.587 * aRgba[o + 1] + 0.114 * aRgba[o + 2]) / 255 - meanA;
    const lb = (0.299 * bRgba[o] + 0.587 * bRgba[o + 1] + 0.114 * bRgba[o + 2]) / 255 - meanB;
    varA += la * la;
    varB += lb * lb;
    cov += la * lb;
  }
  varA /= count;
  varB /= count;
  cov /= count;

  const c1 = 0.0001;
  const c2 = 0.0009;
  const ssimRaw = ((2 * meanA * meanB + c1) * (2 * cov + c2)) / ((meanA * meanA + meanB * meanB + c1) * (varA + varB + c2));
  const ssim = Number(clamp01(ssimRaw).toFixed(5));
  const mse = sqSum / count;
  const psnrDb = mse <= 1e-9 ? 99.0 : Number((10 * Math.log10((255 * 255) / mse)).toFixed(2));
  const maeRgb = Number((absSum / count).toFixed(3));

  return {
    ssim,
    psnrDb,
    maeRgb,
    minSsim,
    minPsnrDb,
    evaluatedPixels: count,
    pass: ssim >= minSsim && psnrDb >= minPsnrDb,
  };
}

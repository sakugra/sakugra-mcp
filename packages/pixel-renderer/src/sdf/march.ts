/**
 * Zero-allocation CPU 54-step SDF raymarcher producing CartridgeGbuffer-compatible outputs.
 *
 * Optimizations:
 *  - Zero JS array allocations inside the 54-step march loop, normal evaluation, and env map
 *  - All frame-constant rotation cosines/sines hoisted in SdfFrameUniforms
 *  - Exact ray-sphere early-out against `(0, 0.26, 5.6)` (radius `3.6`) skipping sky rays completely
 *    and skipping monument/blade/core SDF evaluation whenever outside the bounding sphere
 *  - Quantized beat/morph LRU cache for repeated/multi-pass frame reads
 */
import { clamp01, exp, pow, sin, cos } from '@sakugra/contracts';
import type { CartridgeGbuffer } from '../cartridgeBridge.ts';
import {
  HERO_BOUND_RADIUS_SQ, HERO_CENTER_X, HERO_CENTER_Y, HERO_CENTER_Z,
  buildCrownOfAshUniforms, createSdfScratch, evalCrownOfAshDist, evalCrownOfAshScene,
  sdfQuantizedCacheKey, type SdfFrameUniforms, type SdfHitScratch, type SdfSceneParams,
} from './scene.ts';

export interface SdfMarchOptions extends SdfSceneParams {
  readonly scene?: string;
  readonly width: number;
  readonly height: number;
  readonly marchWidth?: number;
  readonly marchHeight?: number;
  readonly enableXrayScan?: boolean;
  /** Bypass the quantized beat/morph LRU cache (useful for uncached benchmarks and cold determinism checks). */
  readonly bypassCache?: boolean;
}

export interface SdfMarchGbuffer extends CartridgeGbuffer {
  readonly width: number;
  readonly height: number;
  readonly diffuseRgba: Uint8Array;
  readonly normalRgba: Uint8Array;
  readonly partIds: Uint8Array;
  readonly depth: Float32Array;
  readonly cacheKey: string;
}

interface MarchScratchBuffers {
  cap: number;
  rRgb: Uint8Array;
  rNrmBytes: Uint8Array;
  rDepth: Float32Array;
  rNrm: Float32Array;
  rMat: Uint8Array;
  hit: SdfHitScratch;
}

let sharedScratch: MarchScratchBuffers | undefined;
function getScratchBuffers(count: number): MarchScratchBuffers {
  if (!sharedScratch || sharedScratch.cap < count) {
    sharedScratch = {
      cap: count,
      rRgb: new Uint8Array(count * 3),
      rNrmBytes: new Uint8Array(count * 3),
      rDepth: new Float32Array(count),
      rNrm: new Float32Array(count * 3),
      rMat: new Uint8Array(count),
      hit: createSdfScratch(),
    };
  }
  return sharedScratch;
}

const MAX_SDF_CACHE_ENTRIES = 16;
const sdfCache = new Map<string, SdfMarchGbuffer>();

export function clearSdfMarchCache(): void {
  sdfCache.clear();
}

function clampByte(v: number): number {
  const r = Math.round(v);
  return r < 0 ? 0 : r > 255 ? 255 : r;
}

function evalEnvMapScalar(rdX: number, rdY: number, rdZ: number, u: SdfFrameUniforms, out: SdfHitScratch): void {
  const s1 = sin(rdY * 15 + rdX * 6 + u.envTimeA);
  const c1 = s1 > 0 ? s1 : 0;
  const c1_2 = c1 * c1;
  const c1_4 = c1_2 * c1_2;
  const b1 = c1_4 * c1_4 * c1_4; // c1^12

  const s2 = cos(rdX * 11 - rdZ * 5 - u.envTimeB);
  const c2 = s2 > 0 ? s2 : 0;
  const c2_2 = c2 * c2;
  const c2_4 = c2_2 * c2_2;
  const c2_8 = c2_4 * c2_4;
  const b2 = c2_8 * c2_4 * c2_2; // c2^14

  const horizon = exp(-Math.abs(rdY + 0.04) * 18);
  const cm = u.cyanMix;
  const r = 6 + b1 * 245 + b2 * (155 + (60 - 155) * cm) + horizon * 22;
  const g = 8 + b1 * 252 + b2 * 255 + horizon * 44;
  const b = 16 + b1 * 255 + b2 * (64 + (255 - 64) * cm) + horizon * 30;
  out.envR = r < 255 ? r : 255;
  out.envG = g < 255 ? g : 255;
  out.envB = b < 255 ? b : 255;
}

function evalNormalScalar(px: number, py: number, pz: number, d0: number, mat: number, u: SdfFrameUniforms, out: SdfHitScratch): void {
  const e = 0.005;
  if (mat === 3) {
    const dx = px - HERO_CENTER_X;
    const dy = py - HERO_CENTER_Y;
    const dz = pz - HERO_CENTER_Z;
    if (dx * dx + dy * dy + dz * dz > HERO_BOUND_RADIUS_SQ) {
      const ripple0 = d0 - (py + 2.25);
      const rX = Math.sqrt((dx + e) * (dx + e) + dz * dz);
      const rZ = Math.sqrt(dx * dx + (dz + e) * (dz + e));
      const gx = sin(rX * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rX * 0.13) - ripple0;
      const gz = sin(rZ * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rZ * 0.13) - ripple0;
      const len = Math.sqrt(gx * gx + e * e + gz * gz) || 1;
      out.nx = gx / len;
      out.ny = e / len;
      out.nz = gz / len;
      return;
    }
  }
  const gx = evalCrownOfAshDist(px + e, py, pz, u) - d0;
  const gy = evalCrownOfAshDist(px, py + e, pz, u) - d0;
  const gz = evalCrownOfAshDist(px, py, pz + e, u) - d0;
  const len = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1;
  out.nx = gx / len;
  out.ny = gy / len;
  out.nz = gz / len;
}

function drawLineSpan(
  rgba: Uint8Array,
  w: number,
  h: number,
  yCenter: number,
  xStart: number,
  xEnd: number,
  rCol: number,
  gCol: number,
  bCol: number,
  alpha: number,
  thickness: number,
): void {
  const half = Math.max(0.5, thickness * 0.5);
  const y0 = Math.max(0, Math.floor(yCenter - half - 1));
  const y1 = Math.min(h - 1, Math.ceil(yCenter + half + 1));
  const x0 = Math.max(0, Math.floor(xStart));
  const x1 = Math.min(w - 1, Math.ceil(xEnd));
  for (let y = y0; y <= y1; y++) {
    const dy = Math.abs(y - yCenter);
    const cov = clamp01((half + 0.5 - dy)) * alpha;
    if (cov <= 0) continue;
    const inv = 1 - cov;
    for (let x = x0; x <= x1; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = clampByte(rgba[o] * inv + rCol * cov);
      rgba[o + 1] = clampByte(rgba[o + 1] * inv + gCol * cov);
      rgba[o + 2] = clampByte(rgba[o + 2] * inv + bCol * cov);
    }
  }
}

/**
 * Raymarch the beat-morphing Crown of Ash SDF scene into a `CartridgeGbuffer`-compatible result.
 * Cached by quantized beat/morph key unless `bypassCache` is true.
 */
export function renderCrownOfAshSdfGbuffer(opts: SdfMarchOptions): SdfMarchGbuffer {
  const sceneId = opts.scene ?? 'crown_of_ash_monolith';
  const width = opts.width;
  const height = opts.height;
  const rw = Math.max(1, Math.min(width, opts.marchWidth ?? 540));
  const rh = Math.max(1, Math.min(height, opts.marchHeight ?? 960));
  const enableXrayScan = opts.enableXrayScan ?? true;
  const cacheKey = sdfQuantizedCacheKey(sceneId, opts, width, height, rw, rh, enableXrayScan);

  if (!opts.bypassCache) {
    const cached = sdfCache.get(cacheKey);
    if (cached) return cached;
  }

  const u = buildCrownOfAshUniforms(opts);
  const totalOut = width * height;
  const diffuseRgba = new Uint8Array(totalOut * 4);
  const normalRgba = new Uint8Array(totalOut * 4);
  const depth = new Float32Array(totalOut);
  const partIds = new Uint8Array(totalOut);

  // Vacuum blackout collapse
  if (u.isVac2) {
    const vt = (u.localFrame - u.vac2Start) / u.vac2Len;
    for (let i = 0; i < totalOut; i++) {
      const o = i * 4;
      diffuseRgba[o] = 6; diffuseRgba[o + 1] = 5; diffuseRgba[o + 2] = 9; diffuseRgba[o + 3] = 255;
      normalRgba[o] = 128; normalRgba[o + 1] = 128; normalRgba[o + 2] = 255; normalRgba[o + 3] = 255;
      depth[i] = 20;
    }
    if (vt < 0.68) {
      const sc = width / 540;
      const th = (3.8 - vt * 3.8) * sc;
      drawLineSpan(diffuseRgba, width, height, height * 0.5, 0, width - 1, 255, 58, 48, 1, th * 2.2);
      drawLineSpan(diffuseRgba, width, height, height * 0.5, width * 0.14, width * 0.86, 244, 248, 255, 0.95, th * 0.85);
    }
    const res: SdfMarchGbuffer = { width, height, diffuseRgba, normalRgba, partIds, depth, cacheKey };
    if (!opts.bypassCache) {
      if (sdfCache.size >= MAX_SDF_CACHE_ENTRIES) sdfCache.clear();
      sdfCache.set(cacheKey, res);
    }
    return res;
  }

  // Beat-drop 1..2 frame flashes
  if (u.isFlash) {
    const r = u.flashKind === 1 ? 244 : u.flashKind === 3 ? 80 : 184;
    const g = u.flashKind === 1 ? 248 : u.flashKind === 3 ? 235 : 255;
    const b = u.flashKind === 1 ? 255 : u.flashKind === 3 ? 255 : 44;
    for (let i = 0; i < totalOut; i++) {
      const o = i * 4;
      diffuseRgba[o] = r; diffuseRgba[o + 1] = g; diffuseRgba[o + 2] = b; diffuseRgba[o + 3] = 255;
      normalRgba[o] = 128; normalRgba[o + 1] = 128; normalRgba[o + 2] = 255; normalRgba[o + 3] = 255;
      depth[i] = 20;
    }
    const res: SdfMarchGbuffer = { width, height, diffuseRgba, normalRgba, partIds, depth, cacheKey };
    if (!opts.bypassCache) {
      if (sdfCache.size >= MAX_SDF_CACHE_ENTRIES) sdfCache.clear();
      sdfCache.set(cacheKey, res);
    }
    return res;
  }

  const scratch = getScratchBuffers(rw * rh);
  const { rRgb, rNrmBytes, rDepth, rNrm, rMat, hit } = scratch;

  const roX = u.roX;
  const roY = u.roY;
  const roZ = u.roZ;
  const ocX = roX - HERO_CENTER_X;
  const ocY = roY - HERO_CENTER_Y;
  const ocZ = roZ - HERO_CENTER_Z;
  const ocLenSqMinR = ocX * ocX + ocY * ocY + ocZ * ocZ - HERO_BOUND_RADIUS_SQ;
  const seaSafeAbove = roY > -2.0;

  const aspect = rw / rh;
  const invRh = 1 / rh;
  const invRw = 1 / rw;
  const pCos = u.pitchCamCos;
  const pSin = u.pitchCamSin;
  const fovZ = u.fovZ;
  const cm = u.cyanMix;
  const glowGain = 0.26 + 0.16 * u.rms + 0.28 * u.overload01;

  for (let y = 0; y < rh; y++) {
    const ny = (0.5 - y * invRh) * 2.0;
    const ryC = ny * pCos - fovZ * pSin;
    const rzC = ny * pSin + fovZ * pCos;
    const ryzSq = ryC * ryC + rzC * rzC;
    const rowOff = y * rw;

    for (let x = 0; x < rw; x++) {
      const nx = (x * invRw - 0.5) * 2.0 * aspect;
      const invLen = 1 / Math.sqrt(nx * nx + ryzSq);
      const rdX = nx * invLen;
      const rdY = ryC * invLen;
      const rdZ = rzC * invLen;

      // Exact ray-sphere intersection test against hero bounding sphere (0, 0.26, 5.6), R = 3.6
      const bSphere = ocX * rdX + ocY * rdY + ocZ * rdZ;
      const disc = bSphere * bSphere - ocLenSqMinR;

      const idx = rowOff + x;
      const o3 = idx * 3;

      let t = 0.08;
      let didHit = false;
      let hitD = 0;
      let mat = 0;
      let glow = 0;

      // Sky early-out: ray misses hero bounding sphere completely: skip sky rays or march sea plane from tSeaMin
      if (disc < 0) {
        if (seaSafeAbove && rdY >= 0) {
          rDepth[idx] = 20;
          rMat[idx] = 0;
          rNrm[o3] = 0; rNrm[o3 + 1] = 0; rNrm[o3 + 2] = -1;
          rNrmBytes[o3] = 128; rNrmBytes[o3 + 1] = 128; rNrmBytes[o3 + 2] = 255;
          const hGlow = exp(-Math.abs(ny + 0.14) * 11);
          const colGlow = exp(-Math.abs(nx) * 6.5) * 0.30;
          rRgb[o3] = clampByte(5 + hGlow * 14 + colGlow * 18);
          rRgb[o3 + 1] = clampByte(6 + hGlow * 32 + colGlow * 54);
          rRgb[o3 + 2] = clampByte(12 + hGlow * 30 + colGlow * (38 + (72 - 38) * cm));
          continue;
        }
        if (seaSafeAbove && rdY < 0) {
          const tSeaMin = (-2.25 + u.seaRippleAmp - roY) / rdY;
          if (tSeaMin > 20) {
            rDepth[idx] = 20;
            rMat[idx] = 0;
            rNrm[o3] = 0; rNrm[o3 + 1] = 0; rNrm[o3 + 2] = -1;
            rNrmBytes[o3] = 128; rNrmBytes[o3 + 1] = 128; rNrmBytes[o3 + 2] = 255;
            const hGlow = exp(-Math.abs(ny + 0.14) * 11);
            const colGlow = exp(-Math.abs(nx) * 6.5) * 0.30;
            rRgb[o3] = clampByte(5 + hGlow * 14 + colGlow * 18);
            rRgb[o3 + 1] = clampByte(6 + hGlow * 32 + colGlow * 54);
            rRgb[o3 + 2] = clampByte(12 + hGlow * 30 + colGlow * (38 + (72 - 38) * cm));
            continue;
          }
          if (tSeaMin > t) t = tSeaMin;
        }
        for (let i = 0; i < 54; i++) {
          const px = roX + rdX * t;
          const py = roY + rdY * t;
          const pz = roZ + rdZ * t;
          const dxH = px - HERO_CENTER_X;
          const dzH = pz - HERO_CENTER_Z;
          const rSea = Math.sqrt(dxH * dxH + dzH * dzH);
          const d = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
          if (d < 0.005) {
            didHit = true;
            hitD = d;
            mat = 3;
            break;
          }
          t += d * 0.88 > 0.013 ? d * 0.88 : 0.013;
          if (t > 20) break;
        }
      } else {
        const sqrtDisc = Math.sqrt(disc);
        const tEnter = -bSphere - sqrtDisc;
        const tExit = -bSphere + sqrtDisc;
        const tMax = tExit < 20 ? tExit : 20;

        if (tExit < 0.08) {
          // Hero bounding sphere is entirely behind ray origin
          if (seaSafeAbove && rdY < 0) {
            const tSeaMin = (-2.25 + u.seaRippleAmp - roY) / rdY;
            if (tSeaMin > t) t = tSeaMin;
            for (let i = 0; i < 54 && t <= 20; i++) {
              const px = roX + rdX * t;
              const py = roY + rdY * t;
              const pz = roZ + rdZ * t;
              const dxH = px - HERO_CENTER_X;
              const dzH = pz - HERO_CENTER_Z;
              const rSea = Math.sqrt(dxH * dxH + dzH * dzH);
              const d = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
              if (d < 0.005) {
                didHit = true;
                hitD = d;
                mat = 3;
                break;
              }
              t += d * 0.88 > 0.013 ? d * 0.88 : 0.013;
            }
          }
        } else if (seaSafeAbove && rdY >= 0) {
          // Upward ray intersecting hero sphere: jump straight to tEnter and stop at tExit
          if (tEnter > t) t = tEnter;
          for (let i = 0; i < 54 && t <= tMax; i++) {
            const px = roX + rdX * t;
            const py = roY + rdY * t;
            const pz = roZ + rdZ * t;
            evalCrownOfAshScene(px, py, pz, u, hit);
            const d = hit.d;
            const m = hit.mat;
            if (m === 2) glow += 0.015 / (0.075 + Math.abs(d));
            if (d < 0.005) {
              didHit = true;
              hitD = d;
              mat = m;
              break;
            }
            const step = d * 0.88;
            t += step > 0.013 ? step : 0.013;
          }
        } else {
          // Downward ray intersecting hero sphere: jump to min(tEnter, tSeaMin) and fast-forward past tExit to sea
          const tSeaMin = seaSafeAbove && rdY < 0 ? (-2.25 + u.seaRippleAmp - roY) / rdY : 0.08;
          const tFirst = tEnter < tSeaMin ? tEnter : tSeaMin;
          if (tFirst > t) t = tFirst;
          for (let i = 0; i < 54 && t <= 20; i++) {
            if (t > tExit) {
              if (t < tSeaMin) t = tSeaMin;
              if (t > 20) break;
              const px = roX + rdX * t;
              const py = roY + rdY * t;
              const pz = roZ + rdZ * t;
              const dxH = px - HERO_CENTER_X;
              const dzH = pz - HERO_CENTER_Z;
              const rSea = Math.sqrt(dxH * dxH + dzH * dzH);
              const d = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
              if (d < 0.005) {
                didHit = true;
                hitD = d;
                mat = 3;
                break;
              }
              t += d * 0.88 > 0.013 ? d * 0.88 : 0.013;
              continue;
            }
            const px = roX + rdX * t;
            const py = roY + rdY * t;
            const pz = roZ + rdZ * t;
            evalCrownOfAshScene(px, py, pz, u, hit);
            const d = hit.d;
            const m = hit.mat;
            if (m === 2) glow += 0.015 / (0.075 + Math.abs(d));
            if (d < 0.005) {
              didHit = true;
              hitD = d;
              mat = m;
              break;
            }
            const step = d * 0.88;
            t += step > 0.013 ? step : 0.013;
          }
        }
      }

      rDepth[idx] = didHit ? t : 20;
      rMat[idx] = didHit ? mat : 0;

      let r: number;
      let g: number;
      let b: number;
      if (didHit) {
        const px = roX + rdX * t;
        const py = roY + rdY * t;
        const pz = roZ + rdZ * t;
        evalNormalScalar(px, py, pz, hitD, mat, u, hit);
        const nX = hit.nx;
        const nY = hit.ny;
        const nZ = hit.nz;
        rNrm[o3] = nX; rNrm[o3 + 1] = nY; rNrm[o3 + 2] = nZ;
        rNrmBytes[o3] = clampByte((0.5 + 0.5 * nX) * 255);
        rNrmBytes[o3 + 1] = clampByte((0.5 + 0.5 * nY) * 255);
        rNrmBytes[o3 + 2] = clampByte((0.5 - 0.5 * nZ) * 255);

        const rdn = rdX * nX + rdY * nY + rdZ * nZ;
        const reflX = rdX - 2 * rdn * nX;
        const reflY = rdY - 2 * rdn * nY;
        const reflZ = rdZ - 2 * rdn * nZ;
        const oneMinus = 1 - (-rdn > 0 ? -rdn : 0);
        const fres = oneMinus * oneMinus * oneMinus; // ^3

        evalEnvMapScalar(reflX, reflY, reflZ, u, hit);
        const envR = hit.envR;
        const envG = hit.envG;
        const envB = hit.envB;

        if (mat === 1 || mat === 4) {
          const fog = exp(-t * 0.075);
          const aoD = evalCrownOfAshDist(px + nX * 0.14, py + nY * 0.14, pz + nZ * 0.14, u);
          const ao = 0.30 + 0.70 * clamp01(aoD / 0.14);

          const rk = reflX * u.lKeyX + reflY * u.lKeyY + reflZ * u.lKeyZ;
          let spec = 0;
          if (rk > 0) {
            const s2 = rk * rk;
            const s4 = s2 * s2;
            const s8 = s4 * s4;
            const s16 = s8 * s8;
            spec = s16 * s8 * s2; // ^26
          }

          const nRim = nX * u.lRimX + nY * u.lRimY + nZ * u.lRimZ;
          const rimHit = nRim > 0 ? pow(nRim, 2.2) * fres : 0;

          const cDx = px - HERO_CENTER_X;
          const cDy = py - HERO_CENTER_Y;
          const cDz = pz - HERO_CENTER_Z;
          const rawDist = Math.sqrt(cDx * cDx + cDy * cDy + cDz * cDz) || 1e-9;
          const distToCore = rawDist > 0.5 ? rawDist : 0.5;
          const cDot = (nX * cDx + nY * cDy + nZ * cDz) / rawDist;
          const coreBounce = exp(-distToCore * 1.15) * (0.45 + 0.55 * (-cDot > 0 ? -cDot : 0));

          r = (12 * ao + spec * 240 + fres * envR * 1.02 + rimHit * 120 + coreBounce * (130 + (65 - 130) * cm)) * fog;
          g = (14 * ao + spec * 250 + fres * envG * 1.06 + rimHit * 240 + coreBounce * 255) * fog;
          b = (20 * ao + spec * 255 + fres * envB * 1.12 + rimHit * 255 + coreBounce * (65 + (255 - 65) * cm)) * fog;
        } else if (mat === 2) {
          const w1 = 0.35 + 0.45 * fres;
          const w2 = 0.48 + 0.42 * fres;
          const w3 = 0.30 + 0.35 * cm;
          const tR = 250 + (210 - 250) * cm;
          const tB = 145 + (255 - 145) * cm;
          r = envR + (tR - envR) * w1;
          g = envG + (255 - envG) * w2;
          b = envB + (tB - envB) * w3;
        } else {
          const distFade = exp(-t * 0.13);
          const gx = Math.abs(sin(px * 2.2));
          const gz = Math.abs(sin(pz * 2.2 - u.seaGridPhase));
          const grid = gx > 0.988 || gz > 0.988 ? 1 : 0;
          const coreRefl = exp(-Math.sqrt(px * px + (pz - HERO_CENTER_Z) * (pz - HERO_CENTER_Z)) * 0.46);
          r = (5 + envR * 0.20 + grid * (55 + (35 - 55) * cm) + coreRefl * (55 + (30 - 55) * cm)) * distFade;
          g = (7 + envG * 0.26 + grid * 165 + coreRefl * 145) * distFade;
          b = (12 + envB * 0.26 + grid * (65 + (235 - 65) * cm) + coreRefl * (40 + (210 - 40) * cm)) * distFade;
        }
      } else {
        rNrm[o3] = 0; rNrm[o3 + 1] = 0; rNrm[o3 + 2] = -1;
        rNrmBytes[o3] = 128; rNrmBytes[o3 + 1] = 128; rNrmBytes[o3 + 2] = 255;
        const hGlow = exp(-Math.abs(ny + 0.14) * 11);
        const colGlow = exp(-Math.abs(nx) * 6.5) * 0.30;
        r = 5 + hGlow * 14 + colGlow * 18;
        g = 6 + hGlow * 32 + colGlow * 54;
        b = 12 + hGlow * 30 + colGlow * (38 + (72 - 38) * cm);
      }

      const gl = glow * glowGain;
      const glClamped = gl < 1.45 ? gl : 1.45;
      rRgb[o3] = clampByte(r + glClamped * (140 + (65 - 140) * cm));
      rRgb[o3 + 1] = clampByte(g + glClamped * 255);
      rRgb[o3 + 2] = clampByte(b + glClamped * (72 + (255 - 72) * cm));
    }
  }

  // Stage 4 Neon X-Ray Contour Scan Wave + Bilinear Upscale + G-buffer export
  const sc = width / 540;
  const scanProg = enableXrayScan ? u.scanProg : 0;
  const scanY = scanProg > 0 ? Math.round(height * (0.05 + (0.96 - 0.05) * scanProg)) : -20;
  const hDenom = height > 1 ? height - 1 : 1;
  const wDenom = width > 1 ? width - 1 : 1;
  const rwMax = rw - 1;
  const rhMax = rh - 1;

  for (let y = 0; y < height; y++) {
    const fy = (y * rhMax) / hDenom;
    const y0 = Math.floor(fy);
    const y1 = y0 < rhMax ? y0 + 1 : rhMax;
    const wy = fy - y0;
    const inXray = scanProg > 0 && y < scanY;
    const nearScan = scanProg > 0 && Math.abs(y - scanY) < 28 * sc;
    const scanGlow = nearScan ? exp(-Math.abs(y - scanY) / (9 * sc)) : 0;

    for (let x = 0; x < width; x++) {
      const fx = (x * rwMax) / wDenom;
      const x0 = Math.floor(fx);
      const x1 = x0 < rwMax ? x0 + 1 : rwMax;
      const wx = fx - x0;
      const pOut = y * width + x;
      const o4 = pOut * 4;
      const i00 = y0 * rw + x0;

      depth[pOut] = rDepth[i00];
      partIds[pOut] = rMat[i00];

      // Godot-convention camera-space normal (R = +X, G = +Y, B toward viewer = -nz)
      const n3 = i00 * 3;
      normalRgba[o4] = rNrmBytes[n3];
      normalRgba[o4 + 1] = rNrmBytes[n3 + 1];
      normalRgba[o4 + 2] = rNrmBytes[n3 + 2];
      normalRgba[o4 + 3] = 255;

      if (inXray) {
        const d = rDepth[i00];
        const didHit = d < 19.5;
        const iso = sin(d * 11.0 - u.localSec * 6.0) > 0.86;
        const iR = y0 * rw + x1;
        const iD = y1 * rw + x0;
        const nEdge = Math.abs(rNrm[n3] - rNrm[iR * 3])
          + Math.abs(rNrm[n3 + 1] - rNrm[iD * 3 + 1])
          + Math.abs(rNrm[n3 + 2] - rNrm[iR * 3 + 2]);
        const wire = nEdge > 0.32 ? 1 : 0;
        if (!didHit) {
          diffuseRgba[o4] = clampByte(5 + scanGlow * 120);
          diffuseRgba[o4 + 1] = clampByte(10 + scanGlow * 235);
          diffuseRgba[o4 + 2] = clampByte(20 + scanGlow * 140);
        } else {
          const baseB = rRgb[n3 + 2] * 0.25;
          diffuseRgba[o4] = clampByte(8 + wire * 180 + (iso ? 60 : 0) + scanGlow * 140);
          diffuseRgba[o4 + 1] = clampByte(18 + baseB * 0.5 + wire * 255 + (iso ? 210 : 0) + scanGlow * 220);
          diffuseRgba[o4 + 2] = clampByte(32 + baseB + wire * 110 + (iso ? 255 : 0) + scanGlow * 120);
        }
        diffuseRgba[o4 + 3] = 255;
        continue;
      }

      const i10 = (y0 * rw + x1) * 3;
      const i01 = (y1 * rw + x0) * 3;
      const i11 = (y1 * rw + x1) * 3;
      const omx = 1 - wx;
      const omy = 1 - wy;

      const r0 = rRgb[n3] * omx + rRgb[i10] * wx;
      const r1 = rRgb[i01] * omx + rRgb[i11] * wx;
      diffuseRgba[o4] = clampByte(r0 * omy + r1 * wy);

      const g0 = rRgb[n3 + 1] * omx + rRgb[i10 + 1] * wx;
      const g1 = rRgb[i01 + 1] * omx + rRgb[i11 + 1] * wx;
      diffuseRgba[o4 + 1] = clampByte(g0 * omy + g1 * wy);

      const b0 = rRgb[n3 + 2] * omx + rRgb[i10 + 2] * wx;
      const b1 = rRgb[i01 + 2] * omx + rRgb[i11 + 2] * wx;
      diffuseRgba[o4 + 2] = clampByte(b0 * omy + b1 * wy);
      diffuseRgba[o4 + 3] = 255;
    }
  }

  if (scanProg > 0 && scanY > 0 && scanY < height) {
    drawLineSpan(diffuseRgba, width, height, scanY, 0, width - 1, 184, 255, 44, 0.95, 2.2 * sc);
    drawLineSpan(diffuseRgba, width, height, scanY, 0, width - 1, 244, 248, 255, 0.75, 0.9 * sc);
  }

  const result: SdfMarchGbuffer = { width, height, diffuseRgba, normalRgba, partIds, depth, cacheKey };
  if (!opts.bypassCache) {
    if (sdfCache.size >= MAX_SDF_CACHE_ENTRIES) sdfCache.clear();
    sdfCache.set(cacheKey, result);
  }
  return result;
}

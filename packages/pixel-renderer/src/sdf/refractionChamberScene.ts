/**
 * Pure-TS deterministic cpu_exact raymarcher for the "Refraction Chamber" scene.
 *
 * Features:
 *  - Dark obsidian/marble chamber with beat-rippled reflective black water floor (y = -2.25)
 *  - Suspended crystalline prism / torus-octahedron hero with 3-channel RGB chromatic Snell refraction
 *  - Pulsating inner luminous core with Beer-Lambert volumetric absorption
 *  - Volumetric light shafts and beat/stage-driven hyperbolic mirror folding + Escher camera roll
 *  - Quantized LRU cache + bilinear upscale from marchWidth x marchHeight
 */
import { atan2, clamp, clamp01, cos, exp, pow, sin, smoothstep } from '@sakugra/contracts';
import type { SdfMarchGbuffer, SdfMarchOptions } from './march.ts';
import {
  acesFilmic, beerLambertAtten, createChromaticRefractScratch, createFoldScratch, createRefractScratch,
  evalChromaticDispersion, foldBoxScalar, foldPolarAngle, foldSphereInversion, fresnelSchlick, sminPoly,
  type ChromaticRefractScratch, type FoldVec3Scratch, type RefractVecScratch,
} from './opticsKernel.ts';
import { createSdfScratch, sdOcta, sdRoundBox, sdTorus, type SdfHitScratch } from './scene.ts';

export interface RefractionChamberOptions extends SdfMarchOptions {
  readonly sceneParams?: Readonly<Record<string, number>>;
}

interface ChamberUniforms {
  readonly localFrame: number; readonly localSec: number;
  readonly kick: number; readonly bass: number; readonly rms: number;
  readonly foldAmount: number; readonly dispersion: number;
  readonly portalTwist: number; readonly scanProg: number;
  readonly heroRotYCos: number; readonly heroRotYSin: number;
  readonly heroTiltXCos: number; readonly heroTiltXSin: number;
  readonly ringCos: number; readonly ringSin: number;
  readonly camRollCos: number; readonly camRollSin: number;
  readonly pitchCamCos: number; readonly pitchCamSin: number;
  readonly roX: number; readonly roY: number; readonly roZ: number; readonly fovZ: number;
  readonly coreRadius: number; readonly corePulse: number;
  readonly seaPhase: number; readonly seaRippleAmp: number;
  readonly envPhaseA: number; readonly envPhaseB: number;
  readonly lKeyX: number; readonly lKeyY: number; readonly lKeyZ: number;
  readonly lRimX: number; readonly lRimY: number; readonly lRimZ: number;
  readonly stageGlowMix: number; readonly prismScale: number; readonly foldSectors: number;
}

interface ChamberScratch {
  cap: number;
  rRgb: Uint8Array;
  rNrmBytes: Uint8Array;
  rDepth: Float32Array;
  rNrm: Float32Array;
  rMat: Uint8Array;
  hit: SdfHitScratch;
  fold: FoldVec3Scratch;
  refract: RefractVecScratch;
  chrom: ChromaticRefractScratch;
  rgbOut: Float64Array;
}

const HERO_X = 0;
const HERO_Y = 0.28;
const HERO_Z = 5.4;
const HERO_BOUND_R = 3.25;
const HERO_BOUND_R_SQ = HERO_BOUND_R * HERO_BOUND_R;
const FLOOR_Y = -2.25;
const MAX_DIST = 22.0;

const MAX_CACHE_ENTRIES = 16;
const chamberCache = new Map<string, SdfMarchGbuffer>();

export function clearRefractionChamberCache(): void {
  chamberCache.clear();
}

let sharedScratch: ChamberScratch | undefined;
function getScratch(count: number): ChamberScratch {
  if (!sharedScratch || sharedScratch.cap < count) {
    sharedScratch = {
      cap: count,
      rRgb: new Uint8Array(count * 3),
      rNrmBytes: new Uint8Array(count * 3),
      rDepth: new Float32Array(count),
      rNrm: new Float32Array(count * 3),
      rMat: new Uint8Array(count),
      hit: createSdfScratch(),
      fold: createFoldScratch(),
      refract: createRefractScratch(),
      chrom: createChromaticRefractScratch(),
      rgbOut: new Float64Array(3),
    };
  }
  return sharedScratch;
}

function clampByte(v: number): number {
  const r = Math.round(v);
  return r < 0 ? 0 : r > 255 ? 255 : r;
}

function quantizeParam(v: number | undefined): string {
  return v !== undefined && Number.isFinite(v) ? String(Math.round(v * 100)) : 'a';
}

export function refractionChamberCacheKey(
  opts: RefractionChamberOptions, width: number, height: number, marchWidth: number, marchHeight: number,
): string {
  const sceneId = opts.scene ?? 'refraction_chamber';
  const localFrame = opts.frame - (opts.startFrame ?? 0);
  const fps = opts.fps ?? 60;
  const bpm = opts.bpm ?? 128;
  const qKick = Math.round(clamp01(opts.kick) * 64);
  const qBass = Math.round(clamp01(opts.bass) * 64);
  const qRms = Math.round(clamp01(opts.rms) * 64);
  const ex = opts.enableXrayScan ?? true ? 1 : 0;
  const sp = opts.sceneParams;
  return `${sceneId}:${width}x${height}:${marchWidth}x${marchHeight}:f${localFrame}:fps${fps}:bpm${bpm}:k${qKick}:b${qBass}:r${qRms}:x${ex}:fa${quantizeParam(sp?.foldAmount)}:dp${quantizeParam(sp?.dispersion)}:pt${quantizeParam(sp?.portalTwist)}:xs${quantizeParam(sp?.xrayScan)}`;
}

function buildUniforms(opts: RefractionChamberOptions): ChamberUniforms {
  const fps = opts.fps ?? 60;
  const bpm = opts.bpm ?? 128;
  const localFrame = opts.frame - (opts.startFrame ?? 0);
  const localSec = localFrame / fps;
  const kick = clamp01(opts.kick);
  const bass = clamp01(opts.bass);
  const rms = clamp01(opts.rms);

  const bar2Frames = Math.max(1, Math.round((480 / bpm) * fps));
  const stageRamp = smoothstep(0, bar2Frames * 3, localFrame);
  const sp = opts.sceneParams;

  const foldAmount = sp?.foldAmount !== undefined && Number.isFinite(sp.foldAmount)
    ? clamp(sp.foldAmount, 0, 2.5) : 0.28 + 0.52 * stageRamp + 0.18 * kick;
  const dispersion = sp?.dispersion !== undefined && Number.isFinite(sp.dispersion)
    ? clamp(sp.dispersion, 0, 4.0) : 1.0 + 0.45 * bass;
  const portalTwist = sp?.portalTwist !== undefined && Number.isFinite(sp.portalTwist)
    ? clamp(sp.portalTwist, -2.5, 2.5) : sin(localSec * 0.65) * 0.16 + 0.24 * stageRamp;

  const enableXray = opts.enableXrayScan ?? true;
  let scanProg = 0;
  if (sp?.xrayScan !== undefined && Number.isFinite(sp.xrayScan)) {
    scanProg = clamp01(sp.xrayScan);
  } else if (enableXray && localFrame >= bar2Frames * 2.5) {
    scanProg = smoothstep(bar2Frames * 2.5, bar2Frames * 3.8, localFrame);
  }

  const heroRotY = localSec * 0.58 + kick * 0.18 + portalTwist * 0.45;
  const heroTiltX = sin(localSec * 0.78) * 0.26 + portalTwist * 0.22;
  const ringAng = -localSec * 1.12 + bass * 0.35;
  const camRoll = portalTwist * 0.38 + sin(localSec * 0.42) * 0.05 * (1 + kick * 0.5);
  const pitchCam = -0.05 + sin(localSec * 0.52) * 0.04;
  const lKeyLen = Math.sqrt(0.48 * 0.48 + 0.84 * 0.84 + 0.38 * 0.38);
  const lRimLen = Math.sqrt(0.72 * 0.72 + 0.36 * 0.36 + 0.58 * 0.58);

  return {
    localFrame, localSec, kick, bass, rms, foldAmount, dispersion, portalTwist, scanProg,
    heroRotYCos: cos(heroRotY), heroRotYSin: sin(heroRotY),
    heroTiltXCos: cos(heroTiltX), heroTiltXSin: sin(heroTiltX),
    ringCos: cos(ringAng), ringSin: sin(ringAng),
    camRollCos: cos(camRoll), camRollSin: sin(camRoll),
    pitchCamCos: cos(pitchCam), pitchCamSin: sin(pitchCam),
    roX: sin(localSec * 0.46) * 0.32, roY: -0.18 + sin(localSec * 0.68) * 0.16, roZ: 0.25 + kick * 0.24, fovZ: 1.38,
    coreRadius: 0.46 + 0.14 * bass + 0.08 * kick, corePulse: localSec * 5.2,
    seaPhase: localSec * 6.2, seaRippleAmp: 0.025 + 0.035 * kick + 0.015 * bass,
    envPhaseA: localSec * 1.9, envPhaseB: localSec * 1.3,
    lKeyX: 0.48 / lKeyLen, lKeyY: 0.84 / lKeyLen, lKeyZ: -0.38 / lKeyLen,
    lRimX: -0.72 / lRimLen, lRimY: 0.36 / lRimLen, lRimZ: 0.58 / lRimLen,
    stageGlowMix: stageRamp, prismScale: 1.24 + 0.12 * kick, foldSectors: 6,
  };
}

/**
 * Evaluate the Refraction Chamber SDF at world `(px, py, pz)`.
 * Materials: 1 = refractive crystal hero, 2 = inner luminous core,
 * 3 = rippled black water floor, 4 = obsidian/marble hyperbolic chamber ribs.
 */
function evalChamberScene(
  px: number, py: number, pz: number, u: ChamberUniforms,
  foldScratch: FoldVec3Scratch, out: SdfHitScratch, withMat: boolean,
): number {
  const dx = px - HERO_X;
  const dy = py - HERO_Y;
  const dz = pz - HERO_Z;
  const distSq = dx * dx + dy * dy + dz * dz;

  const rXZ = Math.sqrt(dx * dx + dz * dz);
  let d = py - FLOOR_Y + sin(rXZ * 5.4 - u.seaPhase) * u.seaRippleAmp * exp(-rXZ * 0.14);
  let mat = 3;

  // Dark obsidian/marble chamber colonnade & hyperbolic mirror ribs
  if (rXZ > 3.4 || py > 2.9) {
    foldPolarAngle(dx, dz, u.foldSectors, foldScratch);
    let fx = foldScratch.x - 5.95;
    let fy = py - 0.3;
    const fz = foldScratch.z;
    if (u.foldAmount > 0.01) {
      const fa = u.foldAmount * 0.55;
      fx += (foldBoxScalar(fx * 1.25, 0.72) - fx) * clamp01(fa);
      fy += (foldBoxScalar(fy * 0.85, 1.35) - fy) * clamp01(fa * 0.7);
    }
    const pillar = sdRoundBox(fx, fy, fz, 0.42, 3.25, 0.44, 0.05);
    const ceilingArch = -(Math.sqrt(dx * dx + (py - 0.6) * (py - 0.6) + dz * dz) - 7.85);
    const dWall = pillar < ceilingArch ? pillar : ceilingArch;
    if (dWall < d) { d = dWall; mat = 4; }
  }

  // Hero crystal & inner luminous core bounded by HERO_BOUND_R
  if (distSq <= HERO_BOUND_R_SQ * 1.35) {
    const rx = dx * u.heroRotYCos - dz * u.heroRotYSin;
    const rz = dx * u.heroRotYSin + dz * u.heroRotYCos;
    const ry = dy * u.heroTiltXCos - rz * u.heroTiltXSin;
    const rz2 = dy * u.heroTiltXSin + rz * u.heroTiltXCos;

    let hx = rx; let hy = ry; let hz = rz2; let foldScale = 1;
    if (u.foldAmount > 0.001) {
      const f = clamp01(u.foldAmount * 0.65);
      foldPolarAngle(rx, rz2, 6, foldScratch);
      const kx = rx + (foldScratch.x - rx) * f;
      const kz = rz2 + (foldScratch.z - rz2) * f;
      const bx = foldBoxScalar(kx, 0.82);
      const by = foldBoxScalar(ry, 0.82);
      const bz = foldBoxScalar(kz, 0.82);
      foldScratch.scale = 1;
      foldSphereInversion(bx, by, bz, 0.36, 1.35, foldScratch);
      hx = rx + (foldScratch.x * 0.62 - rx) * f;
      hy = ry + (foldScratch.y * 0.62 - ry) * f;
      hz = rz2 + (foldScratch.z * 0.62 - rz2) * f;
      foldScale = 1 + (foldScratch.scale * 0.62 - 1) * f;
      if (foldScale < 0.65) foldScale = 0.65;
    }

    const dOcta = sdOcta(hx * 0.94, hy * 0.78, hz * 0.94, u.prismScale);
    const ty = hy * u.ringCos - hz * u.ringSin;
    const tz = hy * u.ringSin + hz * u.ringCos;
    const dTorus = sdTorus(hx, ty, tz, 1.06 + 0.16 * u.foldAmount, 0.16);
    let dCrystal = sminPoly(dOcta, dTorus, 0.20) / foldScale;

    const rCenter = Math.sqrt(distSq);
    const innerHollow = -(rCenter - (u.coreRadius + 0.24));
    if (innerHollow > dCrystal) dCrystal = innerHollow;
    if (dCrystal < d) { d = dCrystal; mat = 1; }

    if (rCenter - u.coreRadius - 0.12 < d) {
      const ripple = 0.045 * sin(dx * 9.5 + u.corePulse) * sin(dy * 9.5 - u.corePulse * 0.8) * sin(dz * 9.5);
      const dCore = rCenter - u.coreRadius + ripple;
      if (dCore < d) { d = dCore; mat = 2; }
    }
  } else {
    const dBound = Math.sqrt(distSq) - HERO_BOUND_R;
    if (dBound < d) { d = dBound; mat = 0; }
  }

  if (withMat) { out.d = d; out.mat = mat; }
  return d;
}

function evalNormal(
  px: number, py: number, pz: number, d0: number, u: ChamberUniforms,
  foldScratch: FoldVec3Scratch, hitScratch: SdfHitScratch,
): void {
  const e = 0.0045;
  const gx = evalChamberScene(px + e, py, pz, u, foldScratch, hitScratch, false) - d0;
  const gy = evalChamberScene(px, py + e, pz, u, foldScratch, hitScratch, false) - d0;
  const gz = evalChamberScene(px, py, pz + e, u, foldScratch, hitScratch, false) - d0;
  const invLen = 1 / (Math.sqrt(gx * gx + gy * gy + gz * gz) || 1);
  hitScratch.nx = gx * invLen;
  hitScratch.ny = gy * invLen;
  hitScratch.nz = gz * invLen;
}

function sampleChamberEnv(dx: number, dy: number, dz: number, u: ChamberUniforms, out: Float64Array): void {
  const s1 = sin(dy * 12 + dx * 5 + u.envPhaseA);
  const b1 = pow(s1 > 0 ? s1 : 0, 8);
  const s2 = cos(dx * 9 - dz * 6 - u.envPhaseB);
  const b2 = pow(s2 > 0 ? s2 : 0, 10);
  const horiz = exp(-Math.abs(dy + 0.05) * 9.5);
  const cm = u.stageGlowMix;
  out[0] = 0.03 + b1 * 1.45 + b2 * (0.95 - 0.55 * cm) + horiz * 0.14;
  out[1] = 0.04 + b1 * 0.92 + b2 * 1.35 + horiz * 0.24;
  out[2] = 0.09 + b1 * (0.42 + 1.15 * cm) + b2 * (0.48 + 1.10 * cm) + horiz * 0.36;
}

function sampleCoreGlow(rx: number, ry: number, rz: number, u: ChamberUniforms, out: Float64Array): void {
  const band = 0.5 + 0.5 * sin(atan2(rz, rx) * 4.0 + ry * 7.0 + u.corePulse);
  const cm = u.stageGlowMix;
  const boost = 1.65 + 1.15 * u.kick + 0.65 * u.rms;
  out[0] = boost * (1.25 - 0.45 * cm + 0.55 * band);
  out[1] = boost * (0.58 + 0.72 * band);
  out[2] = boost * (0.35 + 1.15 * cm + 0.45 * (1 - band));
}

function traceRefractedChannel(
  px: number, py: number, pz: number, rdX: number, rdY: number, rdZ: number,
  sigma: number, u: ChamberUniforms, scratch: ChamberScratch,
): number {
  let t = 0.08;
  let internalDist = 0;
  let coreContrib = 0;
  let minCoreDist = 10;

  for (let i = 0; i < 12; i++) {
    const sx = px + rdX * t;
    const sy = py + rdY * t;
    const sz = pz + rdZ * t;
    const cx = sx - HERO_X;
    const cy = sy - HERO_Y;
    const cz = sz - HERO_Z;
    const rCore = Math.sqrt(cx * cx + cy * cy + cz * cz) - u.coreRadius;
    if (rCore < minCoreDist) minCoreDist = rCore;
    if (rCore < 0.05) {
      sampleCoreGlow(cx, cy, cz, u, scratch.rgbOut);
      coreContrib = 1;
      break;
    }
    if (evalChamberScene(sx, sy, sz, u, scratch.fold, scratch.hit, false) < 0) internalDist += 0.22;
    t += 0.22;
  }

  const atten = beerLambertAtten(internalDist, sigma);
  if (coreContrib > 0) {
    return (scratch.rgbOut[0] * 0.34 + scratch.rgbOut[1] * 0.33 + scratch.rgbOut[2] * 0.33) * atten;
  }
  sampleChamberEnv(rdX, rdY, rdZ, u, scratch.rgbOut);
  const nearHalo = exp(-Math.max(0, minCoreDist) * 3.8) * (0.85 + 0.8 * u.kick);
  const envLum = scratch.rgbOut[0] * 0.3 + scratch.rgbOut[1] * 0.4 + scratch.rgbOut[2] * 0.3;
  return (envLum + nearHalo) * atten;
}

function evalVolumetricShafts(
  roX: number, roY: number, roZ: number, rdX: number, rdY: number, rdZ: number,
  tMax: number, u: ChamberUniforms, out: Float64Array,
): void {
  let accR = 0; let accG = 0; let accB = 0;
  const maxS = tMax < 11.5 ? tMax : 11.5;
  const dt = maxS / 5;
  const gain = (0.045 + 0.075 * u.rms + 0.055 * u.kick) * dt;

  for (let i = 0; i < 5; i++) {
    const ts = dt * (i + 0.5);
    const sx = roX + rdX * ts;
    const sy = roY + rdY * ts;
    const sz = roZ + rdZ * ts;
    const dx = sx - HERO_X;
    const dz = sz - HERO_Z;
    const beamA = exp(-Math.abs(dx - (sy - 2.6) * 0.42 + u.portalTwist * 0.35) * 2.8);
    const beamB = exp(-Math.abs(dx + (sy - 2.6) * 0.38 - u.portalTwist * 0.25) * 3.2);
    const zMask = exp(-dz * dz * 0.28);
    const w = (beamA * 0.8 + beamB * 0.65) * zMask * smoothstep(-2.3, 2.8, sy) * beerLambertAtten(ts, 0.085) * gain;
    accR += w * (0.95 - 0.35 * u.stageGlowMix);
    accG += w * 0.85;
    accB += w * (0.65 + 0.65 * u.stageGlowMix);
  }
  out[0] = accR; out[1] = accG; out[2] = accB;
}

/** Raymarch the Refraction Chamber scene into a `CartridgeGbuffer`-compatible result. */
export function renderRefractionChamberGbuffer(opts: RefractionChamberOptions): SdfMarchGbuffer {
  const width = opts.width;
  const height = opts.height;
  const rw = Math.max(1, Math.min(width, opts.marchWidth ?? 540));
  const rh = Math.max(1, Math.min(height, opts.marchHeight ?? 960));
  const cacheKey = refractionChamberCacheKey(opts, width, height, rw, rh);

  if (!opts.bypassCache) {
    const cached = chamberCache.get(cacheKey);
    if (cached) return cached;
  }

  const u = buildUniforms(opts);
  const scratch = getScratch(rw * rh);
  const { rRgb, rNrmBytes, rDepth, rNrm, rMat, hit, fold, refract, chrom, rgbOut } = scratch;
  const aspect = rw / rh;
  const invRw = 1 / rw;
  const invRh = 1 / rh;

  for (let y = 0; y < rh; y++) {
    const ny0 = (0.5 - y * invRh) * 2.0;
    const rowOff = y * rw;

    for (let x = 0; x < rw; x++) {
      const nx0 = (x * invRw - 0.5) * 2.0 * aspect;
      const nx = nx0 * u.camRollCos - ny0 * u.camRollSin;
      const ny = nx0 * u.camRollSin + ny0 * u.camRollCos;
      const ryC = ny * u.pitchCamCos - u.fovZ * u.pitchCamSin;
      const rzC = ny * u.pitchCamSin + u.fovZ * u.pitchCamCos;
      const invLen = 1 / Math.sqrt(nx * nx + ryC * ryC + rzC * rzC);
      const rdX = nx * invLen; const rdY = ryC * invLen; const rdZ = rzC * invLen;

      let t = 0.08; let didHit = false; let hitD = 0; let mat = 0;
      for (let i = 0; i < 48; i++) {
        const d = evalChamberScene(u.roX + rdX * t, u.roY + rdY * t, u.roZ + rdZ * t, u, fold, hit, true);
        if (d < 0.005) { didHit = true; hitD = d; mat = hit.mat; break; }
        const step = d * 0.86;
        t += step > 0.015 ? step : 0.015;
        if (t > MAX_DIST) break;
      }

      const idx = rowOff + x;
      const o3 = idx * 3;
      rDepth[idx] = didHit ? t : MAX_DIST;
      rMat[idx] = didHit ? mat : 0;
      let colR = 0; let colG = 0; let colB = 0;

      if (didHit) {
        const px = u.roX + rdX * t; const py = u.roY + rdY * t; const pz = u.roZ + rdZ * t;
        evalNormal(px, py, pz, hitD, u, fold, hit);
        const nX = hit.nx; const nY = hit.ny; const nZ = hit.nz;
        rNrm[o3] = nX; rNrm[o3 + 1] = nY; rNrm[o3 + 2] = nZ;
        rNrmBytes[o3] = clampByte((0.5 + 0.5 * nX) * 255);
        rNrmBytes[o3 + 1] = clampByte((0.5 + 0.5 * nY) * 255);
        rNrmBytes[o3 + 2] = clampByte((0.5 - 0.5 * nZ) * 255);

        const rdn = rdX * nX + rdY * nY + rdZ * nZ;
        const reflX = rdX - 2 * rdn * nX; const reflY = rdY - 2 * rdn * nY; const reflZ = rdZ - 2 * rdn * nZ;
        const fres = fresnelSchlick(-rdn > 0 ? -rdn : 0, mat === 1 ? 0.05 : 0.04);
        sampleChamberEnv(reflX, reflY, reflZ, u, rgbOut);
        const envR = rgbOut[0]; const envG = rgbOut[1]; const envB = rgbOut[2];
        const rk = reflX * u.lKeyX + reflY * u.lKeyY + reflZ * u.lKeyZ;
        const spec = rk > 0 ? pow(rk, 24) : 0;

        if (mat === 1) {
          evalChromaticDispersion(rdX, rdY, rdZ, nX, nY, nZ, u.dispersion, false, refract, chrom);
          const trR = traceRefractedChannel(px, py, pz, chrom.rx, chrom.ry, chrom.rz, 0.34, u, scratch);
          const trG = traceRefractedChannel(px, py, pz, chrom.gx, chrom.gy, chrom.gz, 0.24, u, scratch);
          const trB = traceRefractedChannel(px, py, pz, chrom.bx, chrom.by, chrom.bz, 0.16, u, scratch);
          const bendRG = Math.abs(chrom.rx - chrom.gx) + Math.abs(chrom.ry - chrom.gy) + Math.abs(chrom.rz - chrom.gz);
          const bendGB = Math.abs(chrom.gx - chrom.bx) + Math.abs(chrom.gy - chrom.by) + Math.abs(chrom.gz - chrom.bz);
          const prismR = trR * (1.18 + bendRG * 6.5) + 0.04;
          const prismG = trG * 1.02 + 0.05;
          const prismB = trB * (1.22 + bendGB * 7.2) + 0.08;
          colR = prismR * (1 - fres) + (envR * 0.9 + spec * 1.65) * fres;
          colG = prismG * (1 - fres) + (envG * 0.95 + spec * 1.72) * fres;
          colB = prismB * (1 - fres) + (envB * 1.05 + spec * 1.85) * fres;
        } else if (mat === 2) {
          sampleCoreGlow(px - HERO_X, py - HERO_Y, pz - HERO_Z, u, rgbOut);
          colR = rgbOut[0] + fres * envR * 0.4;
          colG = rgbOut[1] + fres * envG * 0.4;
          colB = rgbOut[2] + fres * envB * 0.4;
        } else if (mat === 3) {
          const att = beerLambertAtten(t, 0.11);
          const coreRefl = exp(-Math.sqrt((px - HERO_X) * (px - HERO_X) + (pz - HERO_Z) * (pz - HERO_Z)) * 0.42);
          colR = (0.02 + envR * (0.28 + 0.72 * fres) + coreRefl * 0.35 + spec * 0.85) * att;
          colG = (0.025 + envG * (0.32 + 0.72 * fres) + coreRefl * 0.42 + spec * 0.92) * att;
          colB = (0.045 + envB * (0.38 + 0.75 * fres) + coreRefl * (0.48 + 0.45 * u.stageGlowMix) + spec) * att;
        } else {
          const att = beerLambertAtten(t, 0.08);
          const vein = 0.5 + 0.5 * sin(px * 3.8 + py * 5.2 + pz * 2.4);
          const nRim = nX * u.lRimX + nY * u.lRimY + nZ * u.lRimZ;
          const rim = nRim > 0 ? pow(nRim, 2.4) * fres : 0;
          colR = (0.03 + vein * 0.035 + envR * fres * 0.48 + rim * 0.55 + spec * 0.45) * att;
          colG = (0.032 + vein * 0.03 + envG * fres * 0.52 + rim * 0.68 + spec * 0.5) * att;
          colB = (0.05 + vein * 0.045 + envB * fres * 0.62 + rim * 0.85 + spec * 0.6) * att;
        }
      } else {
        rNrm[o3] = 0; rNrm[o3 + 1] = 0; rNrm[o3 + 2] = -1;
        rNrmBytes[o3] = 128; rNrmBytes[o3 + 1] = 128; rNrmBytes[o3 + 2] = 255;
        sampleChamberEnv(rdX, rdY, rdZ, u, rgbOut);
        colR = rgbOut[0] * 0.25; colG = rgbOut[1] * 0.25; colB = rgbOut[2] * 0.32;
      }

      evalVolumetricShafts(u.roX, u.roY, u.roZ, rdX, rdY, rdZ, didHit ? t : MAX_DIST, u, rgbOut);
      rRgb[o3] = clampByte(acesFilmic(colR + rgbOut[0]) * 255);
      rRgb[o3 + 1] = clampByte(acesFilmic(colG + rgbOut[1]) * 255);
      rRgb[o3 + 2] = clampByte(acesFilmic(colB + rgbOut[2]) * 255);
    }
  }

  const totalOut = width * height;
  const diffuseRgba = new Uint8Array(totalOut * 4);
  const normalRgba = new Uint8Array(totalOut * 4);
  const depth = new Float32Array(totalOut);
  const partIds = new Uint8Array(totalOut);
  const hDenom = height > 1 ? height - 1 : 1;
  const wDenom = width > 1 ? width - 1 : 1;
  const rwMax = rw - 1;
  const rhMax = rh - 1;
  const scanProg = u.scanProg;
  const scanY = scanProg > 0 ? Math.round(height * (0.05 + 0.91 * scanProg)) : -20;

  for (let y = 0; y < height; y++) {
    const fy = (y * rhMax) / hDenom;
    const y0 = Math.floor(fy);
    const y1 = y0 < rhMax ? y0 + 1 : rhMax;
    const wy = fy - y0;
    const inXray = scanProg > 0 && y < scanY;
    const scanGlow = scanProg > 0 && Math.abs(y - scanY) < 22 ? exp(-Math.abs(y - scanY) / 7) : 0;

    for (let x = 0; x < width; x++) {
      const fx = (x * rwMax) / wDenom;
      const x0 = Math.floor(fx);
      const x1 = x0 < rwMax ? x0 + 1 : rwMax;
      const wx = fx - x0;
      const pOut = y * width + x;
      const o4 = pOut * 4;
      const i00 = y0 * rw + x0;
      const n3 = i00 * 3;

      depth[pOut] = rDepth[i00];
      partIds[pOut] = rMat[i00];
      normalRgba[o4] = rNrmBytes[n3];
      normalRgba[o4 + 1] = rNrmBytes[n3 + 1];
      normalRgba[o4 + 2] = rNrmBytes[n3 + 2];
      normalRgba[o4 + 3] = 255;

      if (inXray) {
        const iso = sin(rDepth[i00] * 10.5 - u.localSec * 5.5) > 0.85 ? 1 : 0;
        const iR = y0 * rw + x1;
        const iD = y1 * rw + x0;
        const nEdge = Math.abs(rNrm[n3] - rNrm[iR * 3])
          + Math.abs(rNrm[n3 + 1] - rNrm[iD * 3 + 1])
          + Math.abs(rNrm[n3 + 2] - rNrm[iR * 3 + 2]);
        const wire = nEdge > 0.3 ? 1 : 0;
        diffuseRgba[o4] = clampByte(10 + wire * 165 + iso * 55 + scanGlow * 140);
        diffuseRgba[o4 + 1] = clampByte(18 + wire * 240 + iso * 195 + scanGlow * 220);
        diffuseRgba[o4 + 2] = clampByte(34 + wire * 130 + iso * 245 + scanGlow * 140);
        diffuseRgba[o4 + 3] = 255;
        continue;
      }

      const i10 = (y0 * rw + x1) * 3;
      const i01 = (y1 * rw + x0) * 3;
      const i11 = (y1 * rw + x1) * 3;
      const omx = 1 - wx;
      const omy = 1 - wy;
      diffuseRgba[o4] = clampByte((rRgb[n3] * omx + rRgb[i10] * wx) * omy + (rRgb[i01] * omx + rRgb[i11] * wx) * wy);
      diffuseRgba[o4 + 1] = clampByte((rRgb[n3 + 1] * omx + rRgb[i10 + 1] * wx) * omy + (rRgb[i01 + 1] * omx + rRgb[i11 + 1] * wx) * wy);
      diffuseRgba[o4 + 2] = clampByte((rRgb[n3 + 2] * omx + rRgb[i10 + 2] * wx) * omy + (rRgb[i01 + 2] * omx + rRgb[i11 + 2] * wx) * wy);
      diffuseRgba[o4 + 3] = 255;
    }
  }

  const result: SdfMarchGbuffer = { width, height, diffuseRgba, normalRgba, partIds, depth, cacheKey };
  if (!opts.bypassCache) {
    if (chamberCache.size >= MAX_CACHE_ENTRIES) chamberCache.clear();
    chamberCache.set(cacheKey, result);
  }
  return result;
}

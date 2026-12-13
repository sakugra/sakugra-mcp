/**
 * Deterministic Float64 zero-allocation scalar SDF primitives and beat-morphing
 * architectural monument scene centered at `(0, 0.26, 5.6)`.
 *
 * Pure TS, zero array allocations in SDF/normal paths, detMath trig only.
 */
import { atan2, clamp01, cos, exp, PI, sin, smoothstep, TAU } from '@sakugra/contracts';

export const HERO_CENTER_X = 0;
export const HERO_CENTER_Y = 0.26;
export const HERO_CENTER_Z = 5.6;
export const HERO_BOUND_RADIUS = 3.6;
export const HERO_BOUND_RADIUS_SQ = HERO_BOUND_RADIUS * HERO_BOUND_RADIUS;
/** Strictly outside the max deformed blade/monument extent (~3.48) so bound stepping never hits empty air (< 0.005). */
export const HERO_BOUND_SAFE_RADIUS = 3.55;

export interface SdfSceneParams {
  readonly frame: number;
  readonly startFrame?: number;
  readonly fps?: number;
  readonly bpm?: number;
  readonly kick: number;
  readonly bass: number;
  readonly rms: number;
}

export interface SdfFrameUniforms {
  readonly localFrame: number;
  readonly localSec: number;
  readonly kick: number;
  readonly bass: number;
  readonly rms: number;
  readonly isStage2: boolean;
  readonly isStage3: boolean;
  readonly isStage4: boolean;
  readonly isVac2: boolean;
  readonly vac2Start: number;
  readonly vac2Len: number;
  readonly isFlash: boolean;
  readonly flashKind: 0 | 1 | 2 | 3;
  readonly overload01: number;
  readonly slamExpand: number;
  readonly yaw: number;
  readonly splitGap: number;
  readonly coreRadius: number;
  readonly seaPhase: number;
  readonly cyanMix: number;
  readonly currShape: number;
  readonly prevShape: number;
  readonly snapT: number;
  readonly doMorph: boolean;
  // Hoisted frame-constant rotation cosines and sines
  readonly shapeRotYCos: number;
  readonly shapeRotYSin: number;
  readonly shapeTiltXCos: number;
  readonly shapeTiltXSin: number;
  readonly s0CosY: number;
  readonly s0SinY: number;
  readonly s0CosX: number;
  readonly s0SinX: number;
  readonly s0OuterB: number;
  readonly diag45Cos: number;
  readonly diag45Sin: number;
  readonly s1SpireOff: number;
  readonly s2RingACos: number;
  readonly s2RingASin: number;
  readonly s2RingBCos: number;
  readonly s2RingBSin: number;
  readonly s2RingAR: number;
  readonly s2RingBR: number;
  readonly s2CornerOff: number;
  readonly s3BeamLong: number;
  readonly s3BeamTall: number;
  readonly s3CoreHole: number;
  readonly stage2SliceHalf: number;
  readonly bladeSpinCos: number;
  readonly bladeSpinSin: number;
  readonly bladeSeg: number;
  readonly bladeR: number;
  readonly bladeWavePhase: number;
  readonly coreDispAmp: number;
  readonly coreDispPhaseA: number;
  readonly coreDispPhaseB: number;
  readonly seaRippleAmp: number;
  readonly seaGridPhase: number;
  readonly roX: number;
  readonly roY: number;
  readonly roZ: number;
  readonly pitchCamCos: number;
  readonly pitchCamSin: number;
  readonly fovZ: number;
  readonly lKeyX: number;
  readonly lKeyY: number;
  readonly lKeyZ: number;
  readonly lRimX: number;
  readonly lRimY: number;
  readonly lRimZ: number;
  readonly envTimeA: number;
  readonly envTimeB: number;
  readonly scanProg: number;
}

export interface SdfHitScratch {
  d: number;
  mat: number;
  nx: number;
  ny: number;
  nz: number;
  envR: number;
  envG: number;
  envB: number;
}

export function createSdfScratch(): SdfHitScratch {
  return { d: 0, mat: 0, nx: 0, ny: 0, nz: 0, envR: 0, envG: 0, envB: 0 };
}

function easeOutCubic(t: number): number {
  const x = 1 - clamp01(t);
  return 1 - x * x * x;
}

/** Zero-allocation scalar rounded box SDF. */
export function sdRoundBox(px: number, py: number, pz: number, bx: number, by: number, bz: number, r: number): number {
  const qx = Math.abs(px) - bx;
  const qy = Math.abs(py) - by;
  const qz = Math.abs(pz) - bz;
  const mx = qx > 0 ? qx : 0;
  const my = qy > 0 ? qy : 0;
  const mz = qz > 0 ? qz : 0;
  const inner = qx > qy ? (qx > qz ? qx : qz) : (qy > qz ? qy : qz);
  return Math.sqrt(mx * mx + my * my + mz * mz) + (inner < 0 ? inner : 0) - r;
}

/** Zero-allocation scalar regular octahedron SDF approximation. */
export function sdOcta(px: number, py: number, pz: number, s: number): number {
  return (Math.abs(px) + Math.abs(py) + Math.abs(pz) - s) * 0.57735027;
}

/** Zero-allocation scalar hollow architectural box-frame SDF. */
export function sdBoxFrame(px: number, py: number, pz: number, bx: number, by: number, bz: number, e: number): number {
  const apx = Math.abs(px) - bx;
  const apy = Math.abs(py) - by;
  const apz = Math.abs(pz) - bz;
  const qx = Math.abs(apx + e) - e;
  const qy = Math.abs(apy + e) - e;
  const qz = Math.abs(apz + e) - e;

  const p0x = apx > 0 ? apx : 0;
  const q0y = qy > 0 ? qy : 0;
  const q0z = qz > 0 ? qz : 0;
  const i1 = apx > qy ? (apx > qz ? apx : qz) : (qy > qz ? qy : qz);
  const d1 = Math.sqrt(p0x * p0x + q0y * q0y + q0z * q0z) + (i1 < 0 ? i1 : 0);

  const q0x = qx > 0 ? qx : 0;
  const p0y = apy > 0 ? apy : 0;
  const i2 = qx > apy ? (qx > qz ? qx : qz) : (apy > qz ? apy : qz);
  const d2 = Math.sqrt(q0x * q0x + p0y * p0y + q0z * q0z) + (i2 < 0 ? i2 : 0);

  const p0z = apz > 0 ? apz : 0;
  const i3 = qx > qy ? (qx > apz ? qx : apz) : (qy > apz ? qy : apz);
  const d3 = Math.sqrt(q0x * q0x + q0y * q0y + p0z * p0z) + (i3 < 0 ? i3 : 0);

  return d1 < d2 ? (d1 < d3 ? d1 : d3) : (d2 < d3 ? d2 : d3);
}

/** Zero-allocation scalar torus SDF in the XZ plane. */
export function sdTorus(px: number, py: number, pz: number, majorR: number, minorR: number): number {
  const xz = Math.sqrt(px * px + pz * pz) - majorR;
  return Math.sqrt(xz * xz + py * py) - minorR;
}

/** Quantized cache key for beat/morph SDF G-buffers. */
export function sdfQuantizedCacheKey(
  sceneId: string,
  params: SdfSceneParams,
  width: number,
  height: number,
  marchWidth: number,
  marchHeight: number,
  enableXrayScan: boolean,
): string {
  const qKick = Math.round(clamp01(params.kick) * 64);
  const qBass = Math.round(clamp01(params.bass) * 64);
  const qRms = Math.round(clamp01(params.rms) * 64);
  const start = params.startFrame ?? 0;
  const localFrame = params.frame - start;
  const fps = params.fps ?? 60;
  const bpm = params.bpm ?? 128;
  return `${sceneId}:${width}x${height}:${marchWidth}x${marchHeight}:f${localFrame}:fps${fps}:bpm${bpm}:k${qKick}:b${qBass}:r${qRms}:x${enableXrayScan ? 1 : 0}`;
}

/** Hoist all frame-constant scalars and rotation cos/sin values out of the per-pixel raymarch loop. */
export function buildCrownOfAshUniforms(params: SdfSceneParams): SdfFrameUniforms {
  const fps = params.fps ?? 60;
  const bpm = params.bpm ?? 128;
  const startFrame = params.startFrame ?? 0;
  const localFrame = params.frame - startFrame;
  const localSec = localFrame / fps;
  const kick = clamp01(params.kick);
  const bass = clamp01(params.bass);
  const rms = clamp01(params.rms);

  // 2 bars = 8 beats @ bpm/fps (225 frames at 128 BPM / 60 fps)
  const bar2Frames = Math.round((480 / bpm) * fps);
  const bar10 = bar2Frames;
  const bar12 = bar2Frames * 2;
  const bar14 = bar2Frames * 3;
  const vac2Len = Math.max(1, Math.round(0.15 * fps));
  const vac2Start = bar2Frames * 4 - vac2Len; // 891 at 60 fps

  const isVac2 = localFrame >= vac2Start;
  let flashKind: 0 | 1 | 2 | 3 = 0;
  if (localFrame === 0 || localFrame === 1) flashKind = 1;
  else if (localFrame === bar10) flashKind = 2;
  else if (localFrame === bar12) flashKind = 3;
  const isFlash = !isVac2 && flashKind !== 0;

  const isStage2 = localFrame >= bar10 && localFrame < bar12;
  const isStage3 = localFrame >= bar12 && localFrame < bar14;
  const isStage4 = localFrame >= bar14;
  const overload01 = smoothstep(bar14, vac2Start - 1, localFrame);
  const slamExpand = localFrame >= 0 && localFrame < 42 ? (1 - easeOutCubic(localFrame / 36)) * 1.35 : 0;

  const yaw = localSec * (isStage3 ? 1.15 : 0.55) + kick * 0.12;
  const splitGap = 0.28 + 0.16 * kick + slamExpand * 0.72 + (isStage2 ? 0.14 : 0) + 0.42 * overload01;
  const coreRadius = 0.64 + 0.14 * bass + (isStage3 ? 0.14 : 0) + 0.18 * overload01;
  const seaPhase = localSec * 6.8;
  const cyanMix = isStage3 ? 0.80 : 0.0;

  // Beat-synced shape morphing every 2 beats (56.25 frames @ 128 BPM / 60 fps)
  const beatUnit = (120 / bpm) * fps;
  const morphPhase = localFrame / beatUnit;
  const currShape = ((Math.floor(morphPhase) % 4) + 4) % 4;
  const prevShape = (currShape + 3) % 4;
  const morphFrac = morphPhase - Math.floor(morphPhase);
  const snapT = easeOutCubic(clamp01(morphFrac * 4.2));
  const shapeRotY = yaw + currShape * (PI * 0.25) * snapT + prevShape * (PI * 0.25) * (1 - snapT);
  const shapeTiltX = sin(localSec * 0.85) * 0.22 + (currShape === 1 ? 0.18 * snapT : 0);

  let roX: number;
  let roY: number;
  let roZ: number;
  let pitchCam: number;
  let fovZ: number;
  if (isStage2) {
    roX = sin(localSec * 0.9) * 0.68;
    roY = -1.48 + kick * 0.08;
    roZ = 0.72 + kick * 0.28;
    pitchCam = -0.24;
    fovZ = 1.20;
  } else if (isStage3) {
    roX = sin(localSec * 1.3) * 0.48;
    roY = 0.32 + cos(localSec * 1.1) * 0.28;
    roZ = 2.25 + kick * 0.25;
    pitchCam = -0.02;
    fovZ = 1.48;
  } else {
    roX = sin(localSec * 0.55) * 0.24 * (1 - overload01);
    roY = -0.28 + sin(localSec * 0.72) * 0.2 + overload01 * 0.52;
    roZ = 0.15 + kick * 0.34 + overload01 * 2.95;
    pitchCam = 0;
    fovZ = 1.35;
  }

  const lKeyLen = Math.sqrt(0.55 * 0.55 + 0.85 * 0.85 + 0.45 * 0.45);
  const lRimLen = Math.sqrt(0.75 * 0.75 + 0.35 * 0.35 + 0.55 * 0.55);

  const s0AngY = 0.785 + localSec * 0.8;
  const s2AngA = 0.68 + localSec * 1.5;
  const s2AngB = -0.82 - localSec * 1.9;
  const bladeSpin = isStage3 ? -localSec * 3.8 : -localSec * 1.15;

  return {
    localFrame,
    localSec,
    kick,
    bass,
    rms,
    isStage2,
    isStage3,
    isStage4,
    isVac2,
    vac2Start,
    vac2Len,
    isFlash,
    flashKind,
    overload01,
    slamExpand,
    yaw,
    splitGap,
    coreRadius,
    seaPhase,
    cyanMix,
    currShape,
    prevShape,
    snapT,
    doMorph: snapT < 0.999 && localFrame > 10,
    shapeRotYCos: cos(shapeRotY),
    shapeRotYSin: sin(shapeRotY),
    shapeTiltXCos: cos(shapeTiltX),
    shapeTiltXSin: sin(shapeTiltX),
    s0CosY: cos(s0AngY),
    s0SinY: sin(s0AngY),
    s0CosX: cos(0.52),
    s0SinX: sin(0.52),
    s0OuterB: 1.34 + 0.12 * kick,
    diag45Cos: cos(0.785),
    diag45Sin: sin(0.785),
    s1SpireOff: 0.34 + 0.14 * kick,
    s2RingACos: cos(s2AngA),
    s2RingASin: sin(s2AngA),
    s2RingBCos: cos(s2AngB),
    s2RingBSin: sin(s2AngB),
    s2RingAR: 1.46 + 0.10 * kick,
    s2RingBR: 1.18 + 0.08 * kick,
    s2CornerOff: 1.02 + 0.16 * kick + slamExpand * 0.45,
    s3BeamLong: 1.72 + 0.14 * kick,
    s3BeamTall: 1.88 + 0.16 * kick,
    s3CoreHole: coreRadius + 0.28,
    stage2SliceHalf: 0.09 + 0.05 * kick,
    bladeSpinCos: cos(bladeSpin),
    bladeSpinSin: sin(bladeSpin),
    bladeSeg: TAU / (isStage3 ? 8 : 4),
    bladeR: (isStage3 ? 1.56 : 2.02) + 0.16 * kick + slamExpand * 0.85 + 0.36 * overload01,
    bladeWavePhase: localSec * 2,
    coreDispAmp: 0.065 + 0.03 * kick,
    coreDispPhaseA: localSec * 5.5,
    coreDispPhaseB: localSec * 4.6,
    seaRippleAmp: 0.028 + 0.032 * kick + slamExpand * 0.06,
    seaGridPhase: localSec * 3.0,
    roX,
    roY,
    roZ,
    pitchCamCos: cos(pitchCam),
    pitchCamSin: sin(pitchCam),
    fovZ,
    lKeyX: 0.55 / lKeyLen,
    lKeyY: 0.85 / lKeyLen,
    lKeyZ: -0.45 / lKeyLen,
    lRimX: -0.75 / lRimLen,
    lRimY: 0.35 / lRimLen,
    lRimZ: 0.55 / lRimLen,
    envTimeA: localSec * 2.2,
    envTimeB: localSec * 1.6,
    scanProg: isStage4 ? smoothstep(bar14, vac2Start - 8, localFrame) : 0,
  };
}

/** Zero-allocation scalar evaluation of one of the 4 beat-morphing monument silhouettes. */
export function evalShapeScalar(
  shapeId: number,
  qx: number,
  qy: number,
  qz: number,
  rawPy: number,
  u: SdfFrameUniforms,
): number {
  if (shapeId === 0) {
    const ix = qx * u.s0CosY - qz * u.s0SinY;
    const iz = qx * u.s0SinY + qz * u.s0CosY;
    const iy = qy * u.s0CosX - iz * u.s0SinX;
    const iz2 = qy * u.s0SinX + iz * u.s0CosX;
    const outer = sdBoxFrame(qx, qy, qz, u.s0OuterB, u.s0OuterB, u.s0OuterB, 0.11);
    const inner = sdBoxFrame(ix, iy, iz2, 0.96, 0.96, 0.96, 0.065);
    return outer < inner ? outer : inner;
  }
  if (shapeId === 1) {
    const spireY = Math.abs(rawPy) - u.s1SpireOff;
    const sx = qx * u.diag45Cos - qz * u.diag45Sin;
    const sz = qx * u.diag45Sin + qz * u.diag45Cos;
    const octa = sdOcta(sx * 1.12, spireY * 0.68, sz * 1.12, 1.48);
    const cutY = -(Math.abs(rawPy) - u.splitGap);
    const sliced = octa > cutY ? octa : cutY;
    const collar = sdBoxFrame(sx, rawPy, sz, 1.22, 0.42, 1.22, 0.06);
    return sliced < collar ? sliced : collar;
  }
  if (shapeId === 2) {
    const r1y = qy * u.s2RingACos - qz * u.s2RingASin;
    const r1z = qy * u.s2RingASin + qz * u.s2RingACos;
    const ringA = sdTorus(qx, r1y, r1z, u.s2RingAR, 0.10);
    const r2x = qx * u.s2RingBCos - qy * u.s2RingBSin;
    const r2y = qx * u.s2RingBSin + qy * u.s2RingBCos;
    const ringB = sdTorus(r2x, r2y, qz, u.s2RingBR, 0.085);
    const cOff = u.s2CornerOff;
    const corners = sdRoundBox(Math.abs(qx) - cOff, Math.abs(qy) - cOff, Math.abs(qz) - cOff, 0.22, 0.22, 0.22, 0.025);
    const minRings = ringA < ringB ? ringA : ringB;
    return minRings < corners ? minRings : corners;
  }
  const beamX = sdRoundBox(qx, qy, qz, u.s3BeamLong, 0.26, 0.26, 0.03);
  const beamY = sdRoundBox(qx, qy, qz, 0.26, u.s3BeamTall, 0.26, 0.03);
  const beamZ = sdRoundBox(qx, qy, qz, 0.26, 0.26, u.s3BeamLong, 0.03);
  const cross = beamX < beamY ? (beamX < beamZ ? beamX : beamZ) : (beamY < beamZ ? beamY : beamZ);
  const qLen = Math.sqrt(qx * qx + qy * qy + qz * qz);
  const hole = -(qLen - u.s3CoreHole);
  const hollow = cross > hole ? cross : hole;
  const dx = qx * u.diag45Cos - qz * u.diag45Sin;
  const dz = qx * u.diag45Sin + qz * u.diag45Cos;
  const frame = sdBoxFrame(dx, qy, dz, 1.18, 1.18, 1.18, 0.07);
  return hollow < frame ? hollow : frame;
}

/**
 * Zero-allocation scalar scene SDF + material evaluation with bounding-sphere early-out
 * around `(0, 0.26, 5.6)` (radius `3.6`) so rays outside skip monument, blades, and core,
 * and lazy sea-ripple evaluation so air/hero samples skip `sin`/`exp`.
 */
export function evalCrownOfAshScene(px: number, py: number, pz: number, u: SdfFrameUniforms, out: SdfHitScratch): void {
  const dxH = px;
  const dyH = py - HERO_CENTER_Y;
  const dzH = pz - HERO_CENTER_Z;
  const distSq = dxH * dxH + dyH * dyH + dzH * dzH;
  const seaMin = py + 2.25 - u.seaRippleAmp;

  if (distSq > HERO_BOUND_RADIUS_SQ) {
    let d = Math.sqrt(distSq) - HERO_BOUND_SAFE_RADIUS;
    let mat = 0;
    if (seaMin < d) {
      const rSea = Math.sqrt(dxH * dxH + dzH * dzH);
      const dSea = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
      if (dSea < d) {
        d = dSea;
        mat = 3;
      }
    }
    out.d = d;
    out.mat = mat;
    return;
  }

  // Hero monument centered at (0, 0.26, 5.6)
  const slamPushY = (dyH > 0 ? u.slamExpand * 0.45 : dyH < 0 ? -u.slamExpand * 0.45 : 0);
  const qy0 = dyH - slamPushY;
  const qx = dxH * u.shapeRotYCos - dzH * u.shapeRotYSin;
  const qz = dxH * u.shapeRotYSin + dzH * u.shapeRotYCos;
  const qy = qy0 * u.shapeTiltXCos - qz * u.shapeTiltXSin;
  const qz2 = qy0 * u.shapeTiltXSin + qz * u.shapeTiltXCos;

  let d: number;
  if (u.doMorph) {
    const dPrev = evalShapeScalar(u.prevShape, qx, qy, qz2, dyH, u);
    const dCurr = evalShapeScalar(u.currShape, qx, qy, qz2, dyH, u);
    d = dPrev + (dCurr - dPrev) * u.snapT;
  } else {
    d = evalShapeScalar(u.currShape, qx, qy, qz2, dyH, u);
  }
  if (u.isStage2) {
    const sliceCut = -(Math.abs(Math.abs(dyH) - 0.92) - u.stage2SliceHalf);
    if (sliceCut > d) d = sliceCut;
  }
  let mat = 1;

  // Orbiting turbine / sentinel blades (skip trig & sqrt when outside vertical/radial bounds)
  let rXZ = -1;
  if (Math.abs(dyH) - 0.64 < d) {
    rXZ = Math.sqrt(dxH * dxH + dzH * dzH);
    if (Math.abs(rXZ - u.bladeR) - 0.44 < d) {
      const hx = dxH * u.bladeSpinCos - dzH * u.bladeSpinSin;
      const hz = dxH * u.bladeSpinSin + dzH * u.bladeSpinCos;
      const ang = atan2(hz, hx);
      const seg = u.bladeSeg;
      const aMod = ((ang % seg) + seg) % seg - seg * 0.5;
      const shardPx = rXZ * cos(aMod) - u.bladeR;
      const shardPy = dyH + (u.isStage3 ? 0 : sin(ang * 2 + u.bladeWavePhase) * 0.16);
      const shardPz = rXZ * sin(aMod);
      const shard = u.isStage3
        ? sdRoundBox(shardPx, shardPy, shardPz, 0.40, 0.05, 0.11, 0.012)
        : sdRoundBox(shardPx, shardPy, shardPz, 0.08, 0.44, 0.06, 0.015);
      if (shard < d) {
        d = shard;
        mat = 4;
      }
    }
  }

  // Pulsating liquid-chrome singularity core (skip displacement trigs when outside core bound)
  const rCore = Math.sqrt(distSq);
  if (rCore - u.coreRadius - u.coreDispAmp < d) {
    const disp = u.coreDispAmp * sin(dxH * 11 + u.coreDispPhaseA) * sin(dyH * 11 - u.coreDispPhaseB) * sin(dzH * 11);
    const core = rCore - u.coreRadius + disp;
    if (core < d) {
      d = core;
      mat = 2;
    }
  }

  // Rippled mirror sea floor (skipped completely when py + 2.25 - amp >= d)
  if (seaMin < d) {
    const rSea = rXZ >= 0 ? rXZ : Math.sqrt(dxH * dxH + dzH * dzH);
    const dSea = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
    if (dSea < d) {
      d = dSea;
      mat = 3;
    }
  }

  out.d = d;
  out.mat = mat;
}

/** Scalar-only scene distance for zero-allocation finite-difference normals and AO. */
export function evalCrownOfAshDist(px: number, py: number, pz: number, u: SdfFrameUniforms): number {
  const dxH = px;
  const dyH = py - HERO_CENTER_Y;
  const dzH = pz - HERO_CENTER_Z;
  const distSq = dxH * dxH + dyH * dyH + dzH * dzH;
  const seaMin = py + 2.25 - u.seaRippleAmp;

  if (distSq > HERO_BOUND_RADIUS_SQ) {
    const dBound = Math.sqrt(distSq) - HERO_BOUND_SAFE_RADIUS;
    if (seaMin < dBound) {
      const rSea = Math.sqrt(dxH * dxH + dzH * dzH);
      const dSea = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
      return dSea < dBound ? dSea : dBound;
    }
    return dBound;
  }

  const slamPushY = (dyH > 0 ? u.slamExpand * 0.45 : dyH < 0 ? -u.slamExpand * 0.45 : 0);
  const qy0 = dyH - slamPushY;
  const qx = dxH * u.shapeRotYCos - dzH * u.shapeRotYSin;
  const qz = dxH * u.shapeRotYSin + dzH * u.shapeRotYCos;
  const qy = qy0 * u.shapeTiltXCos - qz * u.shapeTiltXSin;
  const qz2 = qy0 * u.shapeTiltXSin + qz * u.shapeTiltXCos;

  let d: number;
  if (u.doMorph) {
    const dPrev = evalShapeScalar(u.prevShape, qx, qy, qz2, dyH, u);
    const dCurr = evalShapeScalar(u.currShape, qx, qy, qz2, dyH, u);
    d = dPrev + (dCurr - dPrev) * u.snapT;
  } else {
    d = evalShapeScalar(u.currShape, qx, qy, qz2, dyH, u);
  }
  if (u.isStage2) {
    const sliceCut = -(Math.abs(Math.abs(dyH) - 0.92) - u.stage2SliceHalf);
    if (sliceCut > d) d = sliceCut;
  }

  let rXZ = -1;
  if (Math.abs(dyH) - 0.64 < d) {
    rXZ = Math.sqrt(dxH * dxH + dzH * dzH);
    if (Math.abs(rXZ - u.bladeR) - 0.44 < d) {
      const hx = dxH * u.bladeSpinCos - dzH * u.bladeSpinSin;
      const hz = dxH * u.bladeSpinSin + dzH * u.bladeSpinCos;
      const ang = atan2(hz, hx);
      const seg = u.bladeSeg;
      const aMod = ((ang % seg) + seg) % seg - seg * 0.5;
      const shardPx = rXZ * cos(aMod) - u.bladeR;
      const shardPy = dyH + (u.isStage3 ? 0 : sin(ang * 2 + u.bladeWavePhase) * 0.16);
      const shardPz = rXZ * sin(aMod);
      const shard = u.isStage3
        ? sdRoundBox(shardPx, shardPy, shardPz, 0.40, 0.05, 0.11, 0.012)
        : sdRoundBox(shardPx, shardPy, shardPz, 0.08, 0.44, 0.06, 0.015);
      if (shard < d) d = shard;
    }
  }

  const rCore = Math.sqrt(distSq);
  if (rCore - u.coreRadius - u.coreDispAmp < d) {
    const disp = u.coreDispAmp * sin(dxH * 11 + u.coreDispPhaseA) * sin(dyH * 11 - u.coreDispPhaseB) * sin(dzH * 11);
    const core = rCore - u.coreRadius + disp;
    if (core < d) d = core;
  }

  if (seaMin < d) {
    const rSea = rXZ >= 0 ? rXZ : Math.sqrt(dxH * dxH + dzH * dzH);
    const dSea = py + 2.25 + sin(rSea * 5.2 - u.seaPhase) * u.seaRippleAmp * exp(-rSea * 0.13);
    if (dSea < d) d = dSea;
  }

  return d;
}

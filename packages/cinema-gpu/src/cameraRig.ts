/**
 * Deterministic 60 Hz 3D Cinema Camera Rig & `simTime(t)` Time-Warp Evaluator (`cameraRig.ts`).
 *
 * Implements:
 *  - `evaluateSimTime`: piecewise-smooth time-warp supporting `1.0x` realtime, `0.03x` bullet-time freeze,
 *    and negative `rate < 0` reverse-shatter rewinds.
 *  - `SPLINE_DOLLY`: Catmull-Rom 3D spline over control points with lateral banking.
 *  - `BULLET_TIME_ORBIT`: smooth spherical orbit (`orbitStartDeg -> orbitEndDeg`) decoupled from `simTime(t)`.
 *  - `VERTIGO_DOLLY_ZOOM`: exact constant-subject-width FOV compensation (`fov = 2 * atan(W / (2 * d(u)))`).
 *  - `WHIP_PAN`: minimum-jerk quintic pan with angular velocity (`deg/s`) telemetry.
 *  - Built-in asymmetric attack/release (`0.45 / 0.15`) envelope spring modulation (zero 1-frame jitter).
 */
import {
  DEG2RAD,
  RAD2DEG,
  acos,
  atan2,
  clamp,
  cos,
  sin,
  type AudioAnalysisSpec,
  type CinemaCameraCut,
  type CinemaCameraRigSpec,
  type CinemaSceneDoc,
  type TimeWarpPoint,
  type Vec3,
} from '@sakugra/contracts';

export interface SimTimeEval {
  simTime: number;
  rate: number;
}

export interface EvaluatedCinemaCamera {
  frameIndex: number;
  t: number;
  simTime: number;
  simRate: number;
  cutId: string;
  rigId: string;
  mode: CinemaCameraRigSpec['mode'];
  transition: CinemaCameraCut['transition'];
  position: Vec3;
  target: Vec3;
  fovDeg: number;
  rollDeg: number;
  focalDistM: number;
  apertureFStop: number;
  angularSpeedDegPerSec: number;
  whipBlurAmount: number;
  flashCutAmount: number;
  asciiLockAmount: number;
  beatEnergy: number;
}

export function smoothCinemaEnvelope(
  arr: readonly number[],
  attack = 0.45,
  release = 0.15,
): Float64Array {
  const out = new Float64Array(arr.length);
  let cur = arr[0] ?? 0;
  for (let i = 0; i < arr.length; i++) {
    const x = arr[i];
    cur += (x - cur) * (x > cur ? attack : release);
    out[i] = cur;
  }
  return out;
}

const envCache = new WeakMap<AudioAnalysisSpec, { sub: Float64Array; snare: Float64Array; pad: Float64Array }>();

function sampleSmoothedEnv(
  audio: AudioAnalysisSpec | null | undefined,
  source: 'none' | 'sub' | 'snare' | 'pad',
  t: number,
): number {
  if (!audio || source === 'none') return 0;
  let cached = envCache.get(audio);
  if (!cached) {
    cached = {
      sub: smoothCinemaEnvelope(audio.envelopes.sub, 0.45, 0.15),
      snare: smoothCinemaEnvelope(audio.envelopes.snare, 0.52, 0.18),
      pad: smoothCinemaEnvelope(audio.envelopes.pad, 0.30, 0.12),
    };
    envCache.set(audio, cached);
  }
  const arr = cached[source];
  if (!arr.length) return 0;
  const fps = audio.envelopes.fps || 60;
  const exact = Math.max(0, t * fps);
  const i0 = Math.min(arr.length - 1, Math.floor(exact));
  const i1 = Math.min(arr.length - 1, i0 + 1);
  const f = exact - i0;
  return arr[i0] * (1 - f) + arr[i1] * f;
}

export function evaluateSimTime(timeWarp: readonly TimeWarpPoint[], t: number): SimTimeEval {
  if (!timeWarp || timeWarp.length === 0) return { simTime: Math.max(0, t), rate: 1 };
  if (t <= timeWarp[0].t) return { simTime: timeWarp[0].simTime, rate: 1 };
  const last = timeWarp[timeWarp.length - 1];
  if (t >= last.t) {
    if (timeWarp.length >= 2) {
      const prev = timeWarp[timeWarp.length - 2];
      const dt = Math.max(1e-5, last.t - prev.t);
      const rate = (last.simTime - prev.simTime) / dt;
      return { simTime: Math.max(0, last.simTime + (t - last.t) * rate), rate };
    }
    return { simTime: last.simTime, rate: 1 };
  }
  for (let i = 0; i + 1 < timeWarp.length; i++) {
    const a = timeWarp[i];
    const b = timeWarp[i + 1];
    if (t >= a.t && t <= b.t) {
      const span = Math.max(1e-5, b.t - a.t);
      const u = (t - a.t) / span;
      // Smooth C1 Hermite ease between time-warp anchors while keeping exact endpoint values
      const s = u * u * (3 - 2 * u);
      const dsDu = 6 * u * (1 - u);
      const simTime = Math.max(0, a.simTime + (b.simTime - a.simTime) * s);
      const rate = ((b.simTime - a.simTime) / span) * (span > 0.08 ? dsDu : 1);
      return { simTime, rate };
    }
  }
  return { simTime: last.simTime, rate: 1 };
}

function catmullRom1D(p0: number, p1: number, p2: number, p3: number, u: number): number {
  const u2 = u * u;
  const u3 = u2 * u;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
  );
}

function catmullRomVec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: number): Vec3 {
  return [
    catmullRom1D(p0[0], p1[0], p2[0], p3[0], u),
    catmullRom1D(p0[1], p1[1], p2[1], p3[1], u),
    catmullRom1D(p0[2], p1[2], p2[2], p3[2], u),
  ];
}

function smoothstep01(x: number): number {
  const u = clamp(x, 0, 1);
  return u * u * (3 - 2 * u);
}

function quinticWhip01(x: number): number {
  const u = clamp(x, 0, 1);
  return u * u * u * (u * (u * 6 - 15) + 10);
}

export function findActiveCinemaCut(doc: CinemaSceneDoc, t: number): CinemaCameraCut {
  for (const cut of doc.cameraCuts) {
    if (t >= cut.start && t < cut.end) return cut;
  }
  return doc.cameraCuts[doc.cameraCuts.length - 1];
}

/** Exact constant-subject-width Vertigo FOV (degrees) at distance `distM` for subject width `subjectWidthM`. */
export function computeVertigoFovDeg(subjectWidthM: number, distM: number): number {
  const safeDist = Math.max(0.05, distM);
  const halfAngleRad = atan2(subjectWidthM * 0.5, safeDist);
  return clamp(2 * halfAngleRad * RAD2DEG, 6, 145);
}

function evalRawPoseAt(
  doc: CinemaSceneDoc,
  cut: CinemaCameraCut,
  rig: CinemaCameraRigSpec,
  t: number,
  audio?: AudioAnalysisSpec | null,
): { position: Vec3; target: Vec3; fovDeg: number; rollDeg: number } {
  const span = Math.max(1e-4, cut.end - cut.start);
  const cutU = clamp((t - cut.start) / span, 0, 1);

  let position: Vec3 = [rig.position[0], rig.position[1], rig.position[2]];
  let target: Vec3 = [rig.target[0], rig.target[1], rig.target[2]];
  let fovDeg = rig.fov;
  let rollDeg = rig.rollDeg;

  if (rig.mode === 'SPLINE_DOLLY' && rig.spline && rig.spline.length >= 2) {
    const pts = rig.spline;
    if (t <= pts[0].t) {
      position = [...pts[0].position];
      target = [...pts[0].target];
      fovDeg = pts[0].fov ?? rig.fov;
      rollDeg = pts[0].rollDeg ?? rig.rollDeg;
    } else if (t >= pts[pts.length - 1].t) {
      const last = pts[pts.length - 1];
      position = [...last.position];
      target = [...last.target];
      fovDeg = last.fov ?? rig.fov;
      rollDeg = last.rollDeg ?? rig.rollDeg;
    } else {
      for (let i = 0; i + 1 < pts.length; i++) {
        if (t >= pts[i].t && t <= pts[i + 1].t) {
          const p0 = pts[Math.max(0, i - 1)];
          const p1 = pts[i];
          const p2 = pts[i + 1];
          const p3 = pts[Math.min(pts.length - 1, i + 2)];
          const segU = clamp((t - p1.t) / Math.max(1e-4, p2.t - p1.t), 0, 1);
          position = catmullRomVec3(p0.position, p1.position, p2.position, p3.position, segU);
          target = catmullRomVec3(p0.target, p1.target, p2.target, p3.target, segU);
          const f1 = p1.fov ?? rig.fov;
          const f2 = p2.fov ?? rig.fov;
          fovDeg = f1 + (f2 - f1) * smoothstep01(segU);
          const r1 = p1.rollDeg ?? rig.rollDeg;
          const r2 = p2.rollDeg ?? rig.rollDeg;
          // Subtle lateral curvature banking
          const bank = clamp((p2.position[0] - p1.position[0]) * -1.8, -10, 10) * sin(segU * Math.PI);
          rollDeg = r1 + (r2 - r1) * smoothstep01(segU) + bank;
          break;
        }
      }
    }
  } else if (rig.mode === 'BULLET_TIME_ORBIT') {
    const s = smoothstep01(cutU);
    const a0 = rig.orbitStartDeg ?? -90;
    const a1 = rig.orbitEndDeg ?? 90;
    const angRad = (a0 + (a1 - a0) * s) * DEG2RAD;
    const rad = rig.orbitRadius ?? Math.hypot(rig.position[0] - rig.target[0], rig.position[2] - rig.target[2]) ?? 3.2;
    const h = rig.orbitHeight ?? rig.position[1];
    position = [
      rig.target[0] + rad * sin(angRad),
      h + 0.12 * sin(s * Math.PI),
      rig.target[2] + rad * cos(angRad),
    ];
  } else if (rig.mode === 'VERTIGO_DOLLY_ZOOM') {
    const s = smoothstep01(cutU);
    const d0 = rig.vertigoStartDistM ?? 1.8;
    const d1 = rig.vertigoEndDistM ?? 6.4;
    const dist = d0 + (d1 - d0) * s;
    const dx = rig.position[0] - rig.target[0];
    const dy = rig.position[1] - rig.target[1];
    const dz = rig.position[2] - rig.target[2];
    const baseLen = Math.hypot(dx, dy, dz) || 1;
    position = [
      rig.target[0] + (dx / baseLen) * dist,
      rig.target[1] + (dy / baseLen) * dist,
      rig.target[2] + (dz / baseLen) * dist,
    ];
    fovDeg = computeVertigoFovDeg(rig.vertigoSubjectWidthM ?? 1.8, dist);
  } else if (rig.mode === 'WHIP_PAN') {
    const w = quinticWhip01(cutU);
    const fromT = rig.whipFromTarget ?? rig.target;
    const toT = rig.whipToTarget ?? [rig.target[0] + 3, rig.target[1], rig.target[2]];
    target = [
      fromT[0] + (toT[0] - fromT[0]) * w,
      fromT[1] + (toT[1] - fromT[1]) * w,
      fromT[2] + (toT[2] - fromT[2]) * w,
    ];
  }

  // Smoothed envelope spring modulation (zero single-frame micro-jitter)
  if (rig.envelopeMod && rig.envelopeMod.source !== 'none') {
    const envVal = sampleSmoothedEnv(audio, rig.envelopeMod.source, t);
    fovDeg = clamp(fovDeg + envVal * rig.envelopeMod.fovBoostDeg, 6, 145);
    const shk = envVal * rig.envelopeMod.shakeAmp;
    if (shk > 0) {
      position = [
        position[0] + shk * sin(t * 19.0),
        position[1] + shk * cos(t * 23.0) * 0.7,
        position[2],
      ];
    }
  }

  return { position, target, fovDeg, rollDeg };
}

function forwardDir(pos: Vec3, tgt: Vec3): Vec3 {
  const dx = tgt[0] - pos[0];
  const dy = tgt[1] - pos[1];
  const dz = tgt[2] - pos[2];
  const l = Math.hypot(dx, dy, dz) || 1;
  return [dx / l, dy / l, dz / l];
}

export function evaluateCameraRigAt(
  doc: CinemaSceneDoc,
  t: number,
  audio?: AudioAnalysisSpec | null,
): EvaluatedCinemaCamera {
  const fps = doc.fps || 60;
  const dt = 1 / fps;
  const cut = findActiveCinemaCut(doc, t);
  const rig = doc.cameraRigs.find((r) => r.id === cut.rigId) ?? doc.cameraRigs[0];
  const cur = evalRawPoseAt(doc, cut, rig, t, audio);
  const prevT = Math.max(cut.start, t - dt);
  const prev = evalRawPoseAt(doc, cut, rig, prevT, audio);

  const fCur = forwardDir(cur.position, cur.target);
  const fPrev = forwardDir(prev.position, prev.target);
  const dot = clamp(fCur[0] * fPrev[0] + fCur[1] * fPrev[1] + fCur[2] * fPrev[2], -1, 1);
  const angDeg = acos(dot) * RAD2DEG;
  const angularSpeedDegPerSec = t - prevT > 1e-5 ? angDeg / (t - prevT) : 0;

  const sim = evaluateSimTime(doc.timeWarp, t);
  const dtSinceCut = t - cut.start;
  const inTransition = cut.start > 0.02 && dtSinceCut >= 0 && dtSinceCut < 0.16;
  const trDecay = inTransition ? Math.exp(-dtSinceCut * 18) : 0;

  const snareEnv = sampleSmoothedEnv(audio, 'snare', t);
  const subEnv = sampleSmoothedEnv(audio, 'sub', t);
  const beatEnergy = clamp(Math.max(snareEnv, subEnv * 0.85), 0, 1);

  const focalDistM =
    rig.focalDistM ?? Math.max(0.25, Math.hypot(cur.target[0] - cur.position[0], cur.target[1] - cur.position[1], cur.target[2] - cur.position[2]));

  return {
    frameIndex: Math.round(t * fps),
    t,
    simTime: sim.simTime,
    simRate: sim.rate,
    cutId: cut.id,
    rigId: rig.id,
    mode: rig.mode,
    transition: cut.transition,
    position: cur.position,
    target: cur.target,
    fovDeg: cur.fovDeg,
    rollDeg: cur.rollDeg,
    focalDistM,
    apertureFStop: rig.apertureFStop ?? 2.8,
    angularSpeedDegPerSec: Math.round(angularSpeedDegPerSec * 100) / 100,
    whipBlurAmount: clamp((cut.transition === 'WHIP_BLUR' ? trDecay * 0.9 : 0) + angularSpeedDegPerSec / 420, 0, 1),
    flashCutAmount: cut.transition === 'FLASH_CUT' ? trDecay : 0,
    asciiLockAmount: cut.transition === 'ASCII_LOCK' ? trDecay : beatEnergy > 0.58 ? (beatEnergy - 0.58) * 1.6 : 0,
    beatEnergy,
  };
}

export function bakeCameraTrackFrames(
  doc: CinemaSceneDoc,
  audio?: AudioAnalysisSpec | null,
  maxFrames?: number,
): EvaluatedCinemaCamera[] {
  const fps = doc.fps || 60;
  const total = Math.max(1, Math.min(maxFrames ?? Math.round(doc.duration * fps), Math.round(doc.duration * fps)));
  const frames: EvaluatedCinemaCamera[] = [];
  for (let i = 0; i < total; i++) {
    frames.push(evaluateCameraRigAt(doc, i / fps, audio));
  }
  return frames;
}

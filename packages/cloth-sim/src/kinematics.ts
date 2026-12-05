/**
 * Bone frames for the solver. A PosedRigTrack holds world joint frames on the base tick; the
 * solver runs `substeps` steps per tick, so frames between ticks are interpolated (position
 * linear, rotation normalised-linear on the shorter arc). The table covers one period and is
 * indexed modulo the period for cyclic clips, which makes every cycle see the very same numbers.
 */
import type { PosedRigTrack } from '@sakugra/contracts';

/** Largest step the explicit integrator is allowed, as a fraction of 1 / omega_max. */
export const STABILITY_H_OMEGA = 0.6;
/** Explicit drag: substep times the fastest aerodynamic decay rate stays at or below this (2 is the stability edge). */
export const STABILITY_H_RATE = 1;
/** Bone travel per substep stays strictly under this fraction of the smallest capsule radius. */
export const TRAVEL_RADIUS_RATIO = 0.5;
export const MAX_SUBSTEPS = 64;

export interface SubstepPlan {
  substeps: number;
  for_travel: number;
  for_stability: number;
  /** Largest distance any capsule endpoint moves over one base tick, metres. */
  max_travel_per_tick_m: number;
  min_capsule_radius_m: number;
}

function rotPoint(r: ArrayLike<number>, q: number, x: number, y: number, z: number, out: Float64Array, o: number): void {
  const qx = r[q], qy = r[q + 1], qz = r[q + 2], qw = r[q + 3];
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  out[o] = x + qw * tx + (qy * tz - qz * ty);
  out[o + 1] = y + qw * ty + (qz * tx - qx * tz);
  out[o + 2] = z + qw * tz + (qx * ty - qy * tx);
}

/** Largest travel of any capsule endpoint between consecutive base ticks (wrapping when periodic). */
export function maxCapsuleTravelPerTick(track: PosedRigTrack): number {
  const nb = track.bones.length;
  const a = new Float64Array(3);
  const b = new Float64Array(3);
  let worst = 0;
  const last = track.periodic ? track.n_ticks : track.n_ticks - 1;
  for (const cap of track.capsules) {
    const bone = track.bones.indexOf(cap.bone);
    if (bone < 0) throw new Error(`capsule ${cap.id}: unknown bone ${cap.bone}`);
    for (const local of [cap.a, cap.b]) {
      for (let t = 0; t < last; t++) {
        const t1 = (t + 1) % track.n_ticks;
        rotPoint(track.rot, (t * nb + bone) * 4, local[0], local[1], local[2], a, 0);
        rotPoint(track.rot, (t1 * nb + bone) * 4, local[0], local[1], local[2], b, 0);
        const dx = track.pos[(t1 * nb + bone) * 3] + b[0] - track.pos[(t * nb + bone) * 3] - a[0];
        const dy = track.pos[(t1 * nb + bone) * 3 + 1] + b[1] - track.pos[(t * nb + bone) * 3 + 1] - a[1];
        const dz = track.pos[(t1 * nb + bone) * 3 + 2] + b[2] - track.pos[(t * nb + bone) * 3 + 2] - a[2];
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d > worst) worst = d;
      }
    }
  }
  return worst;
}

/**
 * Substeps per base tick, derived, never tuned by hand:
 *  - travel: the largest capsule endpoint travel per substep is strictly below half the
 *    smallest capsule radius, so a body part can never step across a particle;
 *  - stability: h * omega_max <= STABILITY_H_OMEGA for the stiffest spring cluster, and
 *    h * rate_max <= STABILITY_H_RATE for the fastest explicit drag (light cloth in thick air).
 * The count is an integer per base tick, so the substep divides every period exactly.
 */
export function planSubsteps(track: PosedRigTrack, omegaMax: number, rateMax = 0): SubstepPlan {
  let minR = Infinity;
  for (const c of track.capsules) if (c.radius < minR) minR = c.radius;
  const travel = track.capsules.length ? maxCapsuleTravelPerTick(track) : 0;
  const forTravel = track.capsules.length ? Math.floor(travel / (TRAVEL_RADIUS_RATIO * minR)) + 1 : 1;
  const forStability = Math.max(1, Math.ceil(((track.tick_ms / 1000) * omegaMax) / STABILITY_H_OMEGA), Math.ceil(((track.tick_ms / 1000) * rateMax) / STABILITY_H_RATE));
  const substeps = Math.max(forTravel, forStability);
  if (substeps > MAX_SUBSTEPS) throw new Error(`cloth: ${substeps} substeps per tick needed (travel ${forTravel}, stability ${forStability}); the limit is ${MAX_SUBSTEPS}`);
  return { substeps, for_travel: forTravel, for_stability: forStability, max_travel_per_tick_m: travel, min_capsule_radius_m: track.capsules.length ? minR : 0 };
}

export interface FrameTable {
  /** Substeps in the run: n_ticks * S for a cyclic clip, (n_ticks - 1) * S for a one-shot. */
  n_steps: number;
  substeps: number;
  periodic: boolean;
  /** Track bone index per slot. */
  bones: number[];
  /** World position (3) and rotation (4) per frame and slot. */
  pos: Float64Array;
  rot: Float64Array;
  /** Table row for substep index k (wraps when periodic, clamps otherwise). */
  row(k: number): number;
  /** Slot of a bone name (throws when the track does not have it). */
  slot(bone: string): number;
}

export function buildFrameTable(track: PosedRigTrack, boneNames: string[], substeps: number): FrameTable {
  const nb = track.bones.length;
  const names: string[] = [];
  for (const n of boneNames) if (!names.includes(n)) names.push(n);
  const bones = names.map((n) => {
    const i = track.bones.indexOf(n);
    if (i < 0) throw new Error(`cloth: track ${track.clip_id} has no bone ${n}`);
    return i;
  });
  const S = substeps;
  const nSteps = (track.periodic ? track.n_ticks : track.n_ticks - 1) * S;
  const nFrames = track.periodic ? Math.max(nSteps, 1) : nSteps + 1;
  const ns = bones.length;
  const pos = new Float64Array(nFrames * ns * 3);
  const rot = new Float64Array(nFrames * ns * 4);
  for (let k = 0; k < nFrames; k++) {
    const t0 = Math.floor(k / S);
    const f = (k - t0 * S) / S;
    const t1 = track.periodic ? (t0 + 1) % track.n_ticks : Math.min(t0 + 1, track.n_ticks - 1);
    for (let s = 0; s < ns; s++) {
      const p0 = (t0 * nb + bones[s]) * 3;
      const p1 = (t1 * nb + bones[s]) * 3;
      const q0 = (t0 * nb + bones[s]) * 4;
      const q1 = (t1 * nb + bones[s]) * 4;
      const po = (k * ns + s) * 3;
      const qo = (k * ns + s) * 4;
      if (f === 0) {
        for (let d = 0; d < 3; d++) pos[po + d] = track.pos[p0 + d];
        for (let d = 0; d < 4; d++) rot[qo + d] = track.rot[q0 + d];
        continue;
      }
      for (let d = 0; d < 3; d++) pos[po + d] = track.pos[p0 + d] + (track.pos[p1 + d] - track.pos[p0 + d]) * f;
      const dot = track.rot[q0] * track.rot[q1] + track.rot[q0 + 1] * track.rot[q1 + 1] + track.rot[q0 + 2] * track.rot[q1 + 2] + track.rot[q0 + 3] * track.rot[q1 + 3];
      const sg = dot < 0 ? -1 : 1;
      let l = 0;
      for (let d = 0; d < 4; d++) {
        const v = track.rot[q0 + d] + (sg * track.rot[q1 + d] - track.rot[q0 + d]) * f;
        rot[qo + d] = v;
        l += v * v;
      }
      l = Math.sqrt(l);
      for (let d = 0; d < 4; d++) rot[qo + d] /= l;
    }
  }
  return {
    n_steps: nSteps,
    substeps: S,
    periodic: track.periodic,
    bones,
    pos,
    rot,
    row: (k) => (track.periodic ? (nSteps > 0 ? k % nSteps : 0) : k < 0 ? 0 : k > nSteps ? nSteps : k),
    slot: (bone) => {
      const i = names.indexOf(bone);
      if (i < 0) throw new Error(`cloth: bone ${bone} is not in the frame table`);
      return i;
    },
  };
}

/** World position of a bone-local point for a table row and slot. */
export function frameToWorld(ft: FrameTable, row: number, slot: number, lx: number, ly: number, lz: number, out: Float64Array, o: number): void {
  const ns = ft.bones.length;
  rotPoint(ft.rot, (row * ns + slot) * 4, lx, ly, lz, out, o);
  const p = (row * ns + slot) * 3;
  out[o] += ft.pos[p];
  out[o + 1] += ft.pos[p + 1];
  out[o + 2] += ft.pos[p + 2];
}

/** Bone-local coordinates of a world point for a table row and slot. */
export function frameToLocal(ft: FrameTable, row: number, slot: number, wx: number, wy: number, wz: number, out: Float64Array, o: number): void {
  const ns = ft.bones.length;
  const q = (row * ns + slot) * 4;
  const p = (row * ns + slot) * 3;
  const x = wx - ft.pos[p], y = wy - ft.pos[p + 1], z = wz - ft.pos[p + 2];
  // rotate by the conjugate
  const qx = -ft.rot[q], qy = -ft.rot[q + 1], qz = -ft.rot[q + 2], qw = ft.rot[q + 3];
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  out[o] = x + qw * tx + (qy * tz - qz * ty);
  out[o + 1] = y + qw * ty + (qz * tx - qx * tz);
  out[o + 2] = z + qw * tz + (qx * ty - qy * tx);
}

/** Rotate a bone-local direction to world for a table row and slot. */
export function frameRotate(ft: FrameTable, row: number, slot: number, lx: number, ly: number, lz: number, out: Float64Array, o: number): void {
  rotPoint(ft.rot, (row * ft.bones.length + slot) * 4, lx, ly, lz, out, o);
}

/**
 * The same track with extra collision capsules (bone-local, on bones the track already has).
 * The rig preset decides the body's capsules; a garment that reaches past them (a cloak over
 * the thighs) brings its own without touching the rig.
 */
export function withCapsules(track: PosedRigTrack, extra: PosedRigTrack['capsules']): PosedRigTrack {
  for (const c of extra) if (!track.bones.includes(c.bone)) throw new Error(`cloth: capsule ${c.id} names bone ${c.bone}, which the track does not have`);
  return { ...track, capsules: [...track.capsules, ...extra] };
}

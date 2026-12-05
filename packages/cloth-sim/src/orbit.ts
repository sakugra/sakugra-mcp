/**
 * Periodic-orbit solver. A cyclic clip drives the cloth with an exactly T-periodic forcing
 * (C1 bone drivers on the base tick, the circular curl-noise wind, a substep that divides T),
 * so one period of simulation is a map z -> Phi(z) on the particle state, and the loop the
 * sprite sheet needs is its fixed point. The map is iterated from the rest hang until two
 * consecutive iterates agree below the tolerance; the state is never corrected, blended or
 * ramped toward closure. If the map locks into a 2T subharmonic (every second iterate repeats
 * while consecutive ones do not), or simply fails to contract inside the cycle budget, the
 * damping of the pieces that have not closed is raised by 10% and the iteration goes on.
 *
 * One-shot clips have no orbit: the cloth settles from the rest hang on the first pose and is
 * then simulated forward once.
 */
import { ClothBake, ClothSpec, assertValid, type PosedRigTrack } from '@sakugra/contracts';
import { nyquistRatio } from './flutter.ts';
import { asPiece, buildWorld, type ClothWorld } from './solver.ts';
import type { ClothPiece, ClothPieceResult, ClothSetOptions, ClothSetResult, ClothTelemetryExt } from './types.ts';

export const ORBIT_TOL_TEXELS = 1e-5;
export const ORBIT_MIN_CYCLES = 12;
export const ORBIT_MAX_CYCLES = 16;
export const DAMPING_RAISE = 1.1;
/** A 2T lock: the two-period difference is this much smaller than the one-period difference. */
export const DOUBLING_RATIO = 0.1;
/** Cycles of strictly falling residual that mark a slow piece as creeping (over-damped) rather than erratic. */
export const CREEP_WINDOW = 6;

/** Largest particle displacement between two states of one piece, texels. */
function pieceDiff(a: Float64Array, b: Float64Array, offset: number, n: number, mpt: number): number {
  let m = 0;
  for (let i = offset; i < offset + n; i++) {
    const dx = a[i * 3] - b[i * 3], dy = a[i * 3 + 1] - b[i * 3 + 1], dz = a[i * 3 + 2] - b[i * 3 + 2];
    const d = dx * dx + dy * dy + dz * dz;
    if (d > m) m = d;
  }
  return Math.sqrt(m) / mpt;
}

interface Recording {
  dense: Float64Array<ArrayBuffer>[];
  keys: Float64Array<ArrayBuffer>[];
  maxStretch: number[];
  minSep: number;
}

function newRecording(world: ClothWorld, track: PosedRigTrack): Recording {
  return {
    dense: world.pieces.map((p) => new Float64Array(track.n_ticks * p.n * 3)),
    keys: world.pieces.map((p) => new Float64Array(track.key_ticks.length * p.n * 3)),
    maxStretch: world.pieces.map(() => 0),
    minSep: Infinity,
  };
}

function record(world: ClothWorld, track: PosedRigTrack, rec: Recording, tick: number, keyOf: Map<number, number>): void {
  const k = keyOf.get(tick);
  world.pieces.forEach((p, pi) => {
    const src = world.x.subarray(p.offset * 3, (p.offset + p.n) * 3);
    rec.dense[pi].set(src, tick * p.n * 3);
    if (k !== undefined) rec.keys[pi].set(src, k * p.n * 3);
  });
  const a = world.audit(tick * world.plan.substeps);
  if (a.min_separation_m < rec.minSep) rec.minSep = a.min_separation_m;
  // The audit's stretch is a world maximum; attribute it per piece by measuring each alone.
  world.pieces.forEach((p, pi) => {
    let worst = 0;
    for (let r = 0; r + 1 < p.rows; r++) {
      for (let c = 0; c < p.cols; c++) {
        const i = (p.offset + r * p.cols + c) * 3, j = (p.offset + (r + 1) * p.cols + c) * 3;
        const dx = world.x[j] - world.x[i], dy = world.x[j + 1] - world.x[i + 1], dz = world.x[j + 2] - world.x[i + 2];
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len / p.spec.seg_len_m > worst) worst = len / p.spec.seg_len_m;
      }
    }
    if (worst > rec.maxStretch[pi]) rec.maxStretch[pi] = worst;
  });
}

function tipRatios(world: ClothWorld, track: PosedRigTrack, dense: Float64Array, pi: number, meanKeyMs: number): { per: number[]; worst: number } {
  const p = world.pieces[pi];
  const nT = track.n_ticks;
  const per: number[] = [];
  const tip = new Float64Array(nT * 3);
  const mean = new Float64Array(nT * 3);
  for (let c = 0; c < p.cols; c++) {
    const i = (p.rows - 1) * p.cols + c;
    for (let t = 0; t < nT; t++) {
      for (let d = 0; d < 3; d++) {
        tip[t * 3 + d] = dense[(t * p.n + i) * 3 + d];
        mean[t * 3 + d] += tip[t * 3 + d] / p.cols;
      }
    }
    per.push(nyquistRatio(tip, nT, 3, track.tick_ms, meanKeyMs, track.periodic));
  }
  let worst = nyquistRatio(mean, nT, 3, track.tick_ms, meanKeyMs, track.periodic);
  for (const r of per) if (r > worst) worst = r;
  return { per, worst };
}

/**
 * Simulate every cloth piece of one character against one PosedRigTrack and bake its keys.
 * Cyclic clips are converged to their periodic orbit; one-shot clips settle and run forward.
 * The result carries, per piece, the contract ClothBake, the +T / +2T loop proof for gate 6,
 * the extended telemetry and the per-tick particle track.
 */
export function simulateClothSet(input: (ClothPiece | ClothSpec)[], track: PosedRigTrack, metres_per_texel: number, opts: ClothSetOptions = {}): ClothSetResult {
  const defs = input.map(asPiece);
  for (const d of defs) assertValid(ClothSpec, d.spec, `cloth ${d.spec.id}`);
  const world = buildWorld(defs, track, metres_per_texel, { substeps: opts.substeps, ccd: opts.ccd });
  const mpt = metres_per_texel;
  const S = world.plan.substeps;
  const nT = track.n_ticks;
  const tol = opts.tol_texels ?? ORBIT_TOL_TEXELS;
  const minCycles = opts.min_cycles ?? ORBIT_MIN_CYCLES;
  const maxCycles = Math.max(minCycles, opts.max_cycles ?? ORBIT_MAX_CYCLES);
  const maxRaises = opts.max_damping_raises ?? 40;
  const np = world.pieces.length;
  const keyOf = new Map(track.key_ticks.map((t, k) => [t, k]));

  world.reset();
  if (opts.initial) {
    if (opts.initial.x.length !== world.x.length || opts.initial.prev.length !== world.prev.length) throw new Error('cloth: initial state has the wrong size');
    world.x.set(opts.initial.x);
    world.prev.set(opts.initial.prev);
  }

  const scale = new Array<number>(np).fill(1);
  const doubling = new Array<boolean>(np).fill(false);
  const slow = new Array<boolean>(np).fill(false);
  const raises = new Array<number>(np).fill(0);
  /** Residual ratio over the last four cycles of the previous slow attempt, per piece. */
  const gain = new Array<number>(np).fill(Infinity);
  const stalled = new Array<boolean>(np).fill(false);
  const residual = new Array<number>(np).fill(0);
  const velResidual = new Array<number>(np).fill(0);
  const history: number[][] = world.pieces.map(() => []);
  let cycles = 0;
  let totalCycles = 0;
  let converged = true;
  let settleResidual = 0;
  const rec = newRecording(world, track);
  let afterT: Float64Array | null = null;
  let after2T: Float64Array | null = null;
  let start: Float64Array | null = null;

  if (track.periodic) {
    const period = (onTick?: (t: number) => void): void => {
      for (let t = 0; t < nT; t++) {
        if (onTick) onTick(t);
        world.sampleWind(t);
        for (let s = 0; s < S; s++) world.step(t * S + s);
      }
    };
    converged = false;
    for (let attempt = 0; ; attempt++) {
      let zx = world.x.slice();
      let zp = world.prev.slice();
      let zx2: Float64Array | null = null;
      const r2 = new Array<number>(np).fill(Infinity);
      for (const hst of history) hst.length = 0;
      for (cycles = 1; cycles <= maxCycles; cycles++) {
        period();
        totalCycles++;
        let open = false;
        world.pieces.forEach((p, pi) => {
          residual[pi] = pieceDiff(world.x, zx, p.offset, p.n, mpt);
          velResidual[pi] = pieceDiff(world.prev, zp, p.offset, p.n, mpt);
          r2[pi] = zx2 ? pieceDiff(world.x, zx2, p.offset, p.n, mpt) : Infinity;
          history[pi].push(residual[pi]);
          if (!(residual[pi] < tol) || !(velResidual[pi] < tol)) open = true;
        });
        if (cycles >= minCycles && !open) {
          converged = true;
          break;
        }
        zx2 = zx;
        zx = world.x.slice();
        zp = world.prev.slice();
      }
      if (converged) break;
      cycles = maxCycles;
      if (attempt >= maxRaises) break;
      // The 2T period-doubling guard, and the same remedy for a map that contracts too slowly.
      // More damping only helps an under-damped piece: when a raise did not improve the
      // contraction of a piece that decays smoothly without a 2T signature, that piece is
      // over-damped (it creeps), raising further would make it worse, and the solver stops
      // and reports it as not closed.
      let raised = false;
      world.pieces.forEach((_, pi) => {
        if (residual[pi] < tol && velResidual[pi] < tol) return;
        const hst = history[pi];
        const g = hst.length > 4 && hst[hst.length - 5] > 0 ? hst[hst.length - 1] / hst[hst.length - 5] : 1;
        // A creep is a smooth, monotone decay; an erratic history is under-damped whatever its trend.
        let creeping = hst.length >= CREEP_WINDOW;
        for (let i = hst.length - CREEP_WINDOW + 1; creeping && i < hst.length; i++) if (!(hst[i] < hst[i - 1])) creeping = false;
        if (r2[pi] < DOUBLING_RATIO * residual[pi]) {
          doubling[pi] = true;
          gain[pi] = Infinity;
        } else {
          slow[pi] = true;
          if (creeping && g >= gain[pi]) {
            stalled[pi] = true;
            return;
          }
          gain[pi] = creeping ? g : Infinity;
        }
        scale[pi] *= DAMPING_RAISE;
        raises[pi]++;
        world.setDampingScale(pi, scale[pi]);
        raised = true;
      });
      if (!raised) break;
    }
    // Bake one period from the converged state, then run +T and +2T for the loop proof.
    start = world.x.slice();
    world.clearCounters();
    period((t) => record(world, track, rec, t, keyOf));
    afterT = world.x.slice();
    period();
    after2T = world.x.slice();
    world.pieces.forEach((p, pi) => {
      // The contract residual is the worse of the last Poincare step and the baked period's own closure.
      residual[pi] = Math.max(residual[pi], pieceDiff(afterT!, start!, p.offset, p.n, mpt));
    });
  } else {
    // One-shot: hold the first pose until the rest hang has settled, then simulate forward once.
    const settleTicks = Math.max(1, Math.floor((opts.settle_ms ?? 1500) / track.tick_ms));
    let before = world.x.slice();
    for (let t = 0; t < settleTicks; t++) {
      if (t === settleTicks - 1) before = world.x.slice();
      world.sampleWind(0);
      for (let s = 0; s < S; s++) world.step(0, true);
    }
    world.pieces.forEach((p, pi) => {
      residual[pi] = pieceDiff(world.x, before, p.offset, p.n, mpt);
      settleResidual = Math.max(settleResidual, residual[pi]);
    });
    cycles = 0;
    world.clearCounters();
    for (let t = 0; t < nT; t++) {
      record(world, track, rec, t, keyOf);
      if (t === nT - 1) break;
      world.sampleWind(t);
      for (let s = 0; s < S; s++) world.step(t * S + s);
    }
  }

  // Mean key interval: T / K on a cycle, the mean gap between keys on a one-shot.
  const K = track.key_ticks.length;
  const meanKeyMs = track.periodic ? track.period_ms / K : K > 1 ? ((track.key_ticks[K - 1] - track.key_ticks[0]) * track.tick_ms) / (K - 1) : track.period_ms;

  const pieces: ClothPieceResult[] = world.pieces.map((p, pi) => {
    const tips = tipRatios(world, track, rec.dense[pi], pi, meanKeyMs);
    const bake: ClothBake = {
      spec_id: p.spec.id,
      clip_id: track.clip_id,
      rows: p.rows,
      cols: p.cols,
      n_keys: K,
      key_ticks: [...track.key_ticks],
      positions: rec.keys[pi],
      telemetry: {
        cycles,
        residual_texels: residual[pi],
        damping_scale: scale[pi],
        period_doubling_detected: doubling[pi],
        substeps_per_tick: S,
        tip_nyquist_ratio: tips.worst,
      },
    };
    assertValid(ClothBake, bake, p.spec.id);
    const slice = (z: Float64Array): Float64Array => z.slice(p.offset * 3, (p.offset + p.n) * 3);
    const telemetry: ClothTelemetryExt = {
      periodic: track.periodic,
      converged: track.periodic ? residual[pi] < tol && velResidual[pi] < tol : true,
      total_cycles: totalCycles,
      damping_raises: raises[pi],
      slow_contraction_detected: slow[pi],
      overdamped_stall: stalled[pi],
      residual_history_texels: [...history[pi]],
      velocity_residual_texels: velResidual[pi],
      settle_residual_texels: track.periodic ? 0 : settleResidual,
      tip_nyquist_ratio_per_particle: tips.per,
      substeps_per_tick: S,
      substeps_for_travel: world.plan.for_travel,
      substeps_for_stability: world.plan.for_stability,
      max_bone_travel_per_substep_m: world.plan.max_travel_per_tick_m / S,
      min_capsule_radius_m: world.plan.min_capsule_radius_m,
      contacts: world.counters[pi].contacts,
      swept_contacts: world.counters[pi].swept,
      twist_clamps: world.counters[pi].twist,
      tether_clamps: world.counters[pi].tether,
      unsettled_substeps: world.counters[pi].unsettled,
      max_stretch_ratio: rec.maxStretch[pi],
      min_separation_m: rec.minSep,
    };
    return {
      spec: p.spec,
      ext: p.ext,
      bake,
      loop: start && afterT && after2T ? { start: slice(start), afterT: slice(afterT), after2T: slice(after2T), residual_2T_texels: pieceDiff(after2T, start, p.offset, p.n, mpt) } : null,
      telemetry,
      dense: rec.dense[pi],
      n_dense_ticks: nT,
    };
  });
  return { pieces, substeps_per_tick: S, cycles, converged: pieces.every((p) => p.telemetry.converged) };
}

/** One piece through the Phase 1 solver (same as a one-element set). */
export function simulateClothPiece(piece: ClothPiece | ClothSpec, track: PosedRigTrack, metres_per_texel: number, opts: ClothSetOptions = {}): ClothPieceResult {
  return simulateClothSet([piece], track, metres_per_texel, opts).pieces[0];
}

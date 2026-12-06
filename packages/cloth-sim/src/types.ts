/**
 * cloth-sim Phase 1 types. `ClothSpec` and `ClothBake` are the frozen contract shapes; what
 * the contract does not carry yet travels in `ClothExt` beside the spec (the exact change
 * asked of the contract is in PROPOSED_CONTRACT_DELTA.md).
 */
import type { ClothBake, ClothSpec, Vec3 } from '@sakugra/contracts';

/**
 * Where one pinned column is held, instead of `spec.anchor.bone` + `anchor.points[c]`:
 *  - `socket`: a rig socket by name (`WorldOptions.sockets`), moving with the socket's bone; `offset` is bone-local, added to the socket point;
 *  - `world`: a fixed world-space point; needs no rig bone at all.
 * `spec.anchor.points` still sets the rest spacing of the columns either way.
 */
export type ClothPin = { socket: string; offset?: Vec3 } | { world: Vec3 };

/** Phase 1 fields the frozen ClothSpec has no room for. Every field is optional. */
export interface ClothExt {
  /** One entry per column (`null` or missing = the spec's own anchor). Length must equal `cols`. */
  pins?: (ClothPin | null)[];
  /** Damping ratio of the dashpot inside every spring (0 = undamped Hookean). Default 0.12. */
  spring_zeta?: number;
  /** Grid and ladder width at the last row as a ratio of the anchor width minus 1 (0.3 = 30% wider hem). */
  hem_flare?: number;
  /** Pieces sharing a group id repel each other (particle against lattice edge) inside `distance_m` with a Hookean penalty of stiffness `k` (N/m). */
  separation?: { group: string; distance_m: number; k: number };
  /** Stiffness (N/m) of the skip-1 bend springs across the rows of a grid. Default: `bend_k`. */
  cross_bend_k?: number;
  /**
   * How much of the anchor row's own curve every row of a grid keeps at rest: 0 (default) is a
   * flat sheet, 1 rests each row in the arc the cloth is pinned in (a cloak wrapping the
   * shoulders stays a shallow trough down to the hem), more deepens it.
   */
  row_curve?: number;
}

/** A cloth piece as the builders return it and the solver takes it. */
export interface ClothPiece {
  spec: ClothSpec;
  ext: ClothExt;
}

export interface ClothLoopProof {
  /** Particle positions (rows*cols*3) at tick 0 of the bake, and after one and two more periods. */
  start: Float64Array;
  afterT: Float64Array;
  after2T: Float64Array;
  residual_2T_texels: number;
}

/** What the solver knows beyond the six contract telemetry numbers. */
export interface ClothTelemetryExt {
  periodic: boolean;
  /** True when the orbit closed below the tolerance inside the cycle budget. */
  converged: boolean;
  /** Poincare cycles run in every attempt, including the ones before a damping raise. */
  total_cycles: number;
  /** Times the damping was raised by 10%. */
  damping_raises: number;
  /** Raised because the map did not contract inside the cycle budget without a 2T signature. */
  slow_contraction_detected: boolean;
  /** A damping raise made the contraction worse: the piece is over-damped and the solver stopped raising. */
  overdamped_stall: boolean;
  /** max_i |x_i(0) after cycle j+1 - x_i(0) after cycle j| per cycle of the final attempt, texels. */
  residual_history_texels: number[];
  /** Same measure on the particle state one substep earlier (the velocity half of the state). */
  velocity_residual_texels: number;
  /** One-shot clips: movement over the last settle tick, texels. */
  settle_residual_texels: number;
  /** Largest tip_nyquist_ratio over the tip particles taken one at a time. */
  tip_nyquist_ratio_per_particle: number[];
  substeps_per_tick: number;
  /** Why that substep count: bone travel against the capsule radius, and spring stability. */
  substeps_for_travel: number;
  substeps_for_stability: number;
  max_bone_travel_per_substep_m: number;
  min_capsule_radius_m: number;
  /** Counters over the baked period (or the one-shot run). */
  contacts: number;
  swept_contacts: number;
  twist_clamps: number;
  tether_clamps: number;
  /** Substeps of the final cycle in which the hard clamps did not come to rest together (precedence decided: tether, capsule, twist). */
  unsettled_substeps: number;
  /** Worst case over the baked period. */
  max_stretch_ratio: number;
  min_separation_m: number;
}

export interface ClothPieceResult {
  spec: ClothSpec;
  ext: ClothExt;
  bake: ClothBake;
  /** Null for one-shot clips. */
  loop: ClothLoopProof | null;
  telemetry: ClothTelemetryExt;
  /** Particle positions at every tick of the baked run: n_dense_ticks * rows * cols * 3. */
  dense: Float64Array;
  n_dense_ticks: number;
}

export interface ClothSetResult {
  pieces: ClothPieceResult[];
  substeps_per_tick: number;
  cycles: number;
  converged: boolean;
}

export interface ClothSetOptions {
  /** Force a substep count instead of deriving it (tests only: the derived count is the contract). */
  substeps?: number;
  /** Swept capsule test. Default true; false exists only so a test can show the tunnel it prevents. */
  ccd?: boolean;
  /** Orbit tolerance in texels. Default 1e-5. */
  tol_texels?: number;
  /** Cycle budget of one convergence attempt. Defaults 12 and 16. */
  min_cycles?: number;
  max_cycles?: number;
  /** Damping raises allowed before the solver gives up and reports `converged: false`. Default 40. */
  max_damping_raises?: number;
  /** One-shot clips: how long the first pose is held to settle from the rest hang. Default 1500 ms. */
  settle_ms?: number;
  /** Starting particle state (positions, then previous positions) instead of the rest hang. */
  initial?: { x: Float64Array; prev: Float64Array };
}

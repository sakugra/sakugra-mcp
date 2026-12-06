/**
 * The cloth world: every piece of one character in one particle system.
 *
 * PATENT POINT (hard rule, checked by test/patent.test.ts): this is a classical force-based
 * solver. Particles are advanced by position-Verlet integration of accelerations that come
 * from Hookean springs with a linear dashpot, gravity, a weak rest-hang spring, a linear
 * panel aerodynamic model and a Hookean penalty between pieces. The only things that move a
 * position directly are four hard geometric clamps, each applied in closed form: the pinned
 * anchor row, the rung-twist limit, the capsule surface and the tether length. There is no
 * position-based-dynamics constraint projection with compliance, no compliance-scaled
 * multiplier of any kind, and no multiplier accumulated between iterations or steps.
 */
import { DEG2RAD, atan2, cos, exp, sin, type ClothSpec, type PosedRigTrack, type SocketSpec, type Vec3 } from '@sakugra/contracts';
import { CONTACT_SWEPT, resolveCapsule, segmentDistance, segmentParam } from './collide.ts';
import { buildFrameTable, frameRotate, frameToLocal, frameToWorld, planSubsteps, type FrameTable, type SubstepPlan } from './kinematics.ts';
import type { ClothExt, ClothPiece } from './types.ts';
import { makeWind, type WindField } from './wind.ts';

const TINY = 1e-12;
export const DEFAULT_SPRING_ZETA = 0.12;
/** Most passes of tether / twist / capsule per substep when the hard clamps disturb each other. */
export const CLAMP_PASSES = 6;
/** Most rounds over the capsules in one capsule pass (a push out of one capsule can end inside another). */
export const CAPSULE_ROUNDS = 16;
/**
 * A clamp correction shorter than this (a tenth of a nanometre) does not send the other clamps
 * round again. Every correction is still applied in full, and the tether still has the last word.
 */
export const SETTLE_EPS = 1e-10;
/** Shortest rest chord of a row's skip-1 spring, as a ratio of its flat length (a fold of about 105 degrees). */
export const MIN_ROW_CHORD = 0.8;

export interface WorldPiece {
  spec: ClothSpec;
  ext: ClothExt;
  /** First particle of the piece in the world arrays. */
  offset: number;
  n: number;
  rows: number;
  cols: number;
  /** Frame slot of `spec.anchor.bone`, or -1 when every column is pinned elsewhere (`ext.pins`). */
  anchorSlot: number;
  /** Per column: frame slot of the bone the pin follows (-1 = fixed in the world), the pin point (bone-local, or world when -1), and the bone's name (null = world). */
  pinSlot: Int32Array;
  pinPoint: Float64Array;
  pinBone: (string | null)[];
  /** Velocity kept per substep: exp(-damping * scale * h). */
  keep: number;
  dampingScale: number;
  hang: [number, number, number];
  /** Hard tether length per particle (ratio * rest path length from its column's anchor). */
  tether: Float64Array;
  /** Quad corners (4 per quad: r c, r c+1, r+1 c+1, r+1 c) and rest area; empty for chains. */
  quads: Int32Array;
  quadRest: Float64Array;
  wind: WindField;
  /** Held wind sample per quad (or per chain segment), refreshed once per base tick. */
  windHeld: Float64Array;
  /** Capsule radius plus this piece's margin, per capsule. */
  capR: Float64Array;
  /** Range of this piece's stretch springs in the world spring arrays (for the stretch audit). */
  stretchFrom: number;
  stretchTo: number;
  /** Rest width between the two rails per row (ladders), metres. */
  rowWidth: Float64Array;
  /** Lattice edges as pairs of world particle indices: every link down a column and every rung across a row. */
  edges: Int32Array;
}

export interface WorldCounters {
  contacts: number;
  swept: number;
  twist: number;
  tether: number;
  /** Substeps in which the hard clamps were still disturbing each other after CLAMP_PASSES passes. */
  unsettled: number;
}

export interface WorldAudit {
  nonfinite: number;
  /** Deepest a free particle sits inside any capsule (radius + margin), metres. */
  max_penetration_m: number;
  /** Largest distance past the tether length, metres. */
  max_tether_excess_m: number;
  max_stretch_ratio: number;
  /** Largest rung twist about the rail axis, radians. */
  max_twist_rad: number;
  /** Smallest particle-to-edge distance between two pieces of one separation group (Infinity without one). */
  min_separation_m: number;
}

export interface ClothWorld {
  pieces: WorldPiece[];
  n: number;
  x: Float64Array;
  prev: Float64Array;
  plan: SubstepPlan;
  frames: FrameTable;
  /** Seconds per substep. */
  h: number;
  counters: WorldCounters[];
  /** 1 for every particle the tether clamp moved in the last substep (the tether had the last word there). */
  pulled: Uint8Array;
  /**
   * 1 per piece whose hard clamps did not come to rest together in the last substep. There the
   * order of precedence decided: tether, then capsule surface, then rung twist.
   */
  unsettled: Uint8Array;
  metres_per_texel: number;
  /** Rest hang from the anchors at substep 0, at rest. */
  reset(): void;
  /** Refresh the held wind samples for base tick `tick` (call once per tick, before its substeps). */
  sampleWind(tick: number): void;
  /** Advance from substep index k to k + 1. With `hold` the bones stay at substep k (used to settle). */
  step(k: number, hold?: boolean): void;
  setDampingScale(piece: number, scale: number): void;
  clearCounters(): void;
  /** Invariant check of the current state (frame row of substep index k). */
  audit(k: number): WorldAudit;
  /** Pins found inside a capsule when the world was built (tick 0, or the worst tick with `checkAllTicks`). */
  pinPenetrations: PinPenetration[];
  /**
   * Replace the wind of every piece, from the next substep on. A vector replaces `wind.base` and
   * keeps each piece's own curl field; a spec replaces the whole field. Nothing else is touched
   * (positions and velocities stay as they are), so the cloth sees a step in force, not in speed.
   */
  setWind(wind: Vec3 | ClothSpec['wind']): void;
  /** `setWind` with every piece's current `base` plus `delta`. */
  addWind(delta: Vec3): void;
}

/** A pinned particle that sits inside a collision capsule (radius plus the piece's margin). Pins are never pushed out, so it stays there. */
export interface PinPenetration {
  piece: string;
  /** Index in the world arrays. */
  particle: number;
  column: number;
  /** Bone the pin follows; null for a fixed world pin. */
  pinBone: string | null;
  capsule: string;
  capsuleBone: string;
  /** Signed distance from the capsule surface in cm; negative = inside. The most negative over the checked ticks. */
  clearance_cm: number;
  /** Base tick of that worst clearance. */
  tick: number;
}

export interface WorldOptions {
  substeps?: number;
  ccd?: boolean;
  /** Rig sockets that `ext.pins` entries may name. */
  sockets?: Pick<SocketSpec, 'name' | 'bone' | 'pos'>[];
  /** Check the pins against the capsules at every base tick, not only tick 0. */
  checkAllTicks?: boolean;
  /** Called once per pin penetration, before `strictPins` throws. */
  onPinPenetration?: (w: PinPenetration) => void;
  /** Throw when any pin sits inside a capsule. */
  strictPins?: boolean;
}

export function asPiece(p: ClothPiece | ClothSpec): ClothPiece {
  return 'spec' in p ? p : { spec: p, ext: {} };
}

export function buildWorld(input: (ClothPiece | ClothSpec)[], track: PosedRigTrack, metres_per_texel: number, opts: WorldOptions = {}): ClothWorld {
  if (input.length === 0) throw new Error('cloth: no pieces');
  const defs = input.map(asPiece);
  const ids = new Set<string>();
  for (const d of defs) {
    if (ids.has(d.spec.id)) throw new Error(`cloth: duplicate piece id ${d.spec.id}`);
    ids.add(d.spec.id);
  }
  const ccd = opts.ccd !== false;
  const nominal = track.nominal_velocity;

  // ---- topology
  let total = 0;
  for (const d of defs) total += d.spec.rows * d.spec.cols;
  const invMass = new Float64Array(total);
  const sI: number[] = [];
  const sJ: number[] = [];
  const sRest: number[] = [];
  const sK: number[] = [];
  const sC: number[] = [];
  const kSum = new Float64Array(total);
  const layout: { offset: number; quads: number[]; quadRest: number[]; tether: Float64Array; stretchFrom: number; stretchTo: number; rowWidth: Float64Array; edges: number[] }[] = [];
  let offset = 0;
  for (const { spec, ext } of defs) {
    const rows = spec.rows;
    const cols = spec.cols;
    const zeta = ext.spring_zeta ?? DEFAULT_SPRING_ZETA;
    const flare = ext.hem_flare ?? 0;
    const id = (r: number, c: number): number => offset + r * cols + c;
    // Flat rest layout: u across (cumulative anchor spacing, widened toward the hem), v down.
    const u0 = new Float64Array(cols);
    for (let c = 1; c < cols; c++) {
      const a = spec.anchor.points[c - 1];
      const b = spec.anchor.points[c];
      u0[c] = u0[c - 1] + Math.sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
    }
    const mid = u0[cols - 1] / 2;
    const widthScale = (r: number): number => 1 + (flare * r) / (rows - 1);
    const U = (r: number, c: number): number => (u0[c] - mid) * widthScale(r);
    const rowWidth = new Float64Array(rows);
    for (let r = 0; r < rows; r++) rowWidth[r] = cols > 1 ? U(r, cols - 1) - U(r, 0) : 0;
    // Rest length of the skip-1 spring across a row, as a ratio of the flat length. With
    // `row_curve` 1 it is the chord of the anchor row's own curve, so every row rests in the
    // arc the cloth is pinned in; 0 (the default) is a flat sheet.
    const curve = ext.row_curve ?? 0;
    const rowChord = (c: number): number => {
      if (curve === 0) return 1;
      const a = spec.anchor.points[c];
      const b = spec.anchor.points[c + 2];
      const flat = u0[c + 2] - u0[c];
      if (!(flat > 0)) return 1;
      const chord = Math.sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
      const ratio = 1 - curve * (1 - chord / flat);
      return ratio < MIN_ROW_CHORD ? MIN_ROW_CHORD : ratio;
    };
    const add = (i: number, j: number, rest: number, k: number): void => {
      if (!(k > 0) || !(rest > 0)) return;
      sI.push(i);
      sJ.push(j);
      sRest.push(rest);
      sK.push(k);
      sC.push(2 * zeta * Math.sqrt(k * spec.particle_mass));
      kSum[i] += k;
      kSum[j] += k;
    };
    const stretchFrom = sI.length;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (r + 1 < rows) add(id(r, c), id(r + 1, c), spec.seg_len_m, spec.stretch_k);
        if (c + 1 < cols && r > 0) add(id(r, c), id(r, c + 1), U(r, c + 1) - U(r, c), spec.stretch_k);
      }
    }
    const stretchTo = sI.length;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (r + 1 < rows && c + 1 < cols) {
          // shear diagonals at half stiffness
          const du1 = U(r + 1, c + 1) - U(r, c);
          const du2 = U(r + 1, c) - U(r, c + 1);
          add(id(r, c), id(r + 1, c + 1), Math.sqrt(spec.seg_len_m * spec.seg_len_m + du1 * du1), spec.stretch_k * 0.5);
          add(id(r, c + 1), id(r + 1, c), Math.sqrt(spec.seg_len_m * spec.seg_len_m + du2 * du2), spec.stretch_k * 0.5);
        }
        // skip-1 bend springs: down every column, and across the rows of a grid
        if (r + 2 < rows) add(id(r, c), id(r + 2, c), 2 * spec.seg_len_m, spec.bend_k);
        if (c + 2 < cols && r > 0) add(id(r, c), id(r, c + 2), (U(r, c + 2) - U(r, c)) * rowChord(c), ext.cross_bend_k ?? spec.bend_k);
      }
    }
    const quads: number[] = [];
    const quadRest: number[] = [];
    for (let r = 0; r + 1 < rows; r++) {
      for (let c = 0; c + 1 < cols; c++) {
        quads.push(id(r, c), id(r, c + 1), id(r + 1, c + 1), id(r + 1, c));
        quadRest.push(spec.seg_len_m * 0.5 * (U(r, c + 1) - U(r, c) + U(r + 1, c + 1) - U(r + 1, c)));
      }
    }
    const tether = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) tether[r * cols + c] = spec.tether_ratio * spec.seg_len_m * r;
    for (let i = cols; i < rows * cols; i++) invMass[offset + i] = 1 / spec.particle_mass;
    const edges: number[] = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (r + 1 < rows) edges.push(id(r, c), id(r + 1, c));
        if (c + 1 < cols) edges.push(id(r, c), id(r, c + 1));
      }
    }
    layout.push({ offset, quads, quadRest, tether, stretchFrom, stretchTo, rowWidth, edges });
    offset += rows * cols;
  }
  const nSprings = sI.length;
  const springI = Int32Array.from(sI);
  const springJ = Int32Array.from(sJ);
  const springRest = Float64Array.from(sRest);
  const springK = Float64Array.from(sK);
  const springC = Float64Array.from(sC);

  // Gershgorin bound on the stiffest mode: omega^2 <= 2 * sum(k) / m at the worst particle.
  let omegaMax = 0;
  for (let i = 0; i < total; i++) if (invMass[i] > 0) omegaMax = Math.max(omegaMax, Math.sqrt(2 * kSum[i] * invMass[i]));

  // ---- time base and bone frames
  // Fastest explicit aerodynamic decay: a particle shares up to four quads (a quarter of each),
  // the area ratio is capped at 2, and drag and the normal term can act along one line. The
  // spring dashpots need no term of their own: 2 zeta h omega stays under the edge with h omega <= 0.6.
  let rateMax = 0;
  for (const d of defs) rateMax = Math.max(rateMax, (2 * (d.spec.aero.drag + d.spec.aero.lift)) / d.spec.particle_mass);
  const derived = planSubsteps(track, omegaMax, rateMax);
  const plan: SubstepPlan = opts.substeps ? { ...derived, substeps: opts.substeps } : derived;
  const S = plan.substeps;
  const h = track.tick_ms / 1000 / S;
  // Where each column is pinned: the spec's anchor bone, a rig socket's bone, or the world.
  const sockets = new Map((opts.sockets ?? []).map((s) => [s.name, s]));
  const pinDefs = defs.map(({ spec, ext }) => {
    if (ext.pins && ext.pins.length !== spec.cols) throw new Error(`cloth ${spec.id}: ext.pins needs one entry per column (${spec.cols})`);
    return spec.anchor.points.map((a, c): { bone: string | null; at: Vec3 } => {
      const pin = ext.pins?.[c];
      if (!pin) return { bone: spec.anchor.bone, at: a };
      if ('world' in pin) return { bone: null, at: pin.world };
      const s = sockets.get(pin.socket);
      if (!s) throw new Error(`cloth ${spec.id}: unknown socket ${pin.socket}`);
      const o = pin.offset ?? [0, 0, 0];
      return { bone: s.bone, at: [s.pos[0] + o[0], s.pos[1] + o[1], s.pos[2] + o[2]] };
    });
  });
  const pinBones: string[] = [];
  for (const cols of pinDefs) for (const d of cols) if (d.bone !== null) pinBones.push(d.bone);
  const frames = buildFrameTable(track, [...pinBones, ...track.capsules.map((c) => c.bone)], S);
  const caps = track.capsules.map((c) => ({ slot: frames.slot(c.bone), ax: c.a[0], ay: c.a[1], az: c.a[2], ex: c.b[0] - c.a[0], ey: c.b[1] - c.a[1], ez: c.b[2] - c.a[2], radius: c.radius }));
  const nCaps = caps.length;

  const pieces: WorldPiece[] = defs.map(({ spec, ext }, pi) => {
    const hl = Math.sqrt(spec.rest_hang.dir[0] * spec.rest_hang.dir[0] + spec.rest_hang.dir[1] * spec.rest_hang.dir[1] + spec.rest_hang.dir[2] * spec.rest_hang.dir[2]);
    const hang: [number, number, number] = hl > TINY ? [spec.rest_hang.dir[0] / hl, spec.rest_hang.dir[1] / hl, spec.rest_hang.dir[2] / hl] : [0, -1, 0];
    const L = layout[pi];
    const nSamples = spec.cols > 1 ? L.quadRest.length : spec.rows - 1;
    return {
      spec,
      ext,
      offset: L.offset,
      n: spec.rows * spec.cols,
      rows: spec.rows,
      cols: spec.cols,
      anchorSlot: pinDefs[pi].some((d) => d.bone === spec.anchor.bone) ? frames.slot(spec.anchor.bone) : -1,
      pinSlot: Int32Array.from(pinDefs[pi].map((d) => (d.bone === null ? -1 : frames.slot(d.bone)))),
      pinPoint: Float64Array.from(pinDefs[pi].flatMap((d) => d.at)),
      pinBone: pinDefs[pi].map((d) => d.bone),
      keep: exp(-spec.damping * h),
      dampingScale: 1,
      hang,
      tether: L.tether,
      quads: Int32Array.from(L.quads),
      quadRest: Float64Array.from(L.quadRest),
      wind: makeWind(spec.wind),
      windHeld: new Float64Array(nSamples * 3),
      capR: Float64Array.from(caps.map((c) => c.radius + spec.collision.margin_texels * metres_per_texel)),
      stretchFrom: L.stretchFrom,
      stretchTo: L.stretchTo,
      rowWidth: L.rowWidth,
      edges: Int32Array.from(L.edges),
    };
  });

  // Pairs of pieces that repel (same separation group).
  const sepPairs: { a: number; b: number; dist: number; k: number }[] = [];
  for (let a = 0; a < pieces.length; a++) {
    for (let b = a + 1; b < pieces.length; b++) {
      const sa = pieces[a].ext.separation;
      const sb = pieces[b].ext.separation;
      if (sa && sb && sa.group === sb.group) sepPairs.push({ a, b, dist: Math.max(sa.distance_m, sb.distance_m), k: Math.max(sa.k, sb.k) });
    }
  }

  const x = new Float64Array(total * 3);
  const prev = new Float64Array(total * 3);
  const pulledBy = new Uint8Array(total);
  const x0 = new Float64Array(total * 3);
  const acc = new Float64Array(total * 3);
  const tmp = new Float64Array(12);
  const hit = new Float64Array(6);
  const counters: WorldCounters[] = pieces.map(() => ({ contacts: 0, swept: 0, twist: 0, tether: 0, unsettled: 0 }));
  const unsettled = new Uint8Array(pieces.length);
  const invH = 1 / h;
  const hh = h * h;

  /** World position of column c's pin at frame row `row`, written to tmp[0..2]. */
  const pinWorld = (p: WorldPiece, c: number, row: number): void => {
    const a = c * 3;
    if (p.pinSlot[c] < 0) {
      tmp[0] = p.pinPoint[a];
      tmp[1] = p.pinPoint[a + 1];
      tmp[2] = p.pinPoint[a + 2];
    } else frameToWorld(frames, row, p.pinSlot[c], p.pinPoint[a], p.pinPoint[a + 1], p.pinPoint[a + 2], tmp, 0);
  };

  const pinAnchors = (row: number, movePrev: boolean): void => {
    for (const p of pieces) {
      for (let c = 0; c < p.cols; c++) {
        const o = (p.offset + c) * 3;
        pinWorld(p, c, row);
        for (let d = 0; d < 3; d++) {
          prev[o + d] = movePrev ? x[o + d] : tmp[d];
          x[o + d] = tmp[d];
        }
      }
    }
  };

  const reset = (): void => {
    pinAnchors(frames.row(0), false);
    for (const p of pieces) {
      for (let r = 1; r < p.rows; r++) {
        for (let c = 0; c < p.cols; c++) {
          const o = (p.offset + r * p.cols + c) * 3;
          const a = (p.offset + c) * 3;
          for (let d = 0; d < 3; d++) x[o + d] = x[a + d] + p.hang[d] * p.spec.seg_len_m * r;
        }
      }
    }
    prev.set(x);
  };

  let lastTick = 0;
  const sampleWind = (tick: number): void => {
    lastTick = tick;
    for (const p of pieces) {
      const [u, v] = p.wind.circle(track.periodic ? (tick % track.n_ticks) / track.n_ticks : (tick * track.tick_ms) / track.period_ms);
      if (p.cols > 1) {
        for (let q = 0; q < p.quadRest.length; q++) {
          const a = p.quads[q * 4] * 3, b = p.quads[q * 4 + 1] * 3, c = p.quads[q * 4 + 2] * 3, d = p.quads[q * 4 + 3] * 3;
          p.wind.sample((x[a] + x[b] + x[c] + x[d]) / 4, (x[a + 1] + x[b + 1] + x[c + 1] + x[d + 1]) / 4, (x[a + 2] + x[b + 2] + x[c + 2] + x[d + 2]) / 4, u, v, p.windHeld, q * 3);
        }
      } else {
        for (let r = 0; r + 1 < p.rows; r++) {
          const a = (p.offset + r) * 3, b = (p.offset + r + 1) * 3;
          p.wind.sample((x[a] + x[b]) / 2, (x[a + 1] + x[b + 1]) / 2, (x[a + 2] + x[b + 2]) / 2, u, v, p.windHeld, r * 3);
        }
      }
    }
  };

  /**
   * Moves a particle to a clamped position without handing it speed. (rx, ry, rz) is how far
   * the thing the clamp belongs to moved this substep: the anchor for a tether, the rung's own
   * midpoint for a twist, the capsule surface for a contact. Measured against that, the Verlet
   * state keeps along the correction at most what stops the particle: motion into the
   * violation is removed, which is what plain Verlet does by leaving `prev` alone, but a
   * correction longer than the particle's own approach this substep does not become a velocity
   * out of it. Where a particle went over the limit by its own motion the two are the same
   * thing. Where another clamp put it there (a capsule shoved a rung half a turn, a tether
   * drew a particle into a capsule) plain Verlet would turn the whole correction into speed,
   * every substep, and feed the cloth energy without end.
   */
  const place = (o: number, nx: number, ny: number, nz: number, rx: number, ry: number, rz: number): void => {
    const dx = nx - x[o], dy = ny - x[o + 1], dz = nz - x[o + 2];
    const L = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (L > TINY) {
      const ux = x[o] - prev[o], uy = x[o + 1] - prev[o + 1], uz = x[o + 2] - prev[o + 2];
      const along = ((ux - rx) * dx + (uy - ry) * dy + (uz - rz) * dz) / L;
      const kept = along >= 0 ? along : along + L < 0 ? along + L : 0;
      const g = (kept - along) / L;
      prev[o] = nx - ux - g * dx;
      prev[o + 1] = ny - uy - g * dy;
      prev[o + 2] = nz - uz - g * dz;
    }
    x[o] = nx;
    x[o + 1] = ny;
    x[o + 2] = nz;
  };

  /**
   * Hard clamp: rung twist about the rail axis (ladders). A rung turned past the limit against
   * the rung above is rotated back onto the limit about the axis through the two rung midpoints.
   */
  const clampTwist = (p: WorldPiece, cnt: WorldCounters, count: boolean): boolean => {
    let moved = false;
    const limit = p.spec.twist_limit_deg * DEG2RAD;
    const cosLimit = cos(limit);
    for (let r = 1; r < p.rows; r++) {
      const a0 = (p.offset + (r - 1) * 2) * 3, a1 = a0 + 3, b0 = (p.offset + r * 2) * 3, b1 = b0 + 3;
      const mx = (x[b0] + x[b1]) / 2, my = (x[b0 + 1] + x[b1 + 1]) / 2, mz = (x[b0 + 2] + x[b1 + 2]) / 2;
      let ax = mx - (x[a0] + x[a1]) / 2, ay = my - (x[a0 + 1] + x[a1 + 1]) / 2, az = mz - (x[a0 + 2] + x[a1 + 2]) / 2;
      const al = Math.sqrt(ax * ax + ay * ay + az * az);
      if (al < TINY) continue;
      ax /= al;
      ay /= al;
      az /= al;
      const rax = x[a1] - x[a0], ray = x[a1 + 1] - x[a0 + 1], raz = x[a1 + 2] - x[a0 + 2];
      const rbx = x[b1] - x[b0], rby = x[b1 + 1] - x[b0 + 1], rbz = x[b1 + 2] - x[b0 + 2];
      const pa = rax * ax + ray * ay + raz * az;
      const pb = rbx * ax + rby * ay + rbz * az;
      const uax = rax - pa * ax, uay = ray - pa * ay, uaz = raz - pa * az;
      const ubx = rbx - pb * ax, uby = rby - pb * ay, ubz = rbz - pb * az;
      const la = Math.sqrt(uax * uax + uay * uay + uaz * uaz);
      const lb = Math.sqrt(ubx * ubx + uby * uby + ubz * ubz);
      if (la < TINY || lb < TINY) continue;
      const cosT = (uax * ubx + uay * uby + uaz * ubz) / (la * lb);
      if (cosT >= cosLimit) continue;
      const sinT = (ax * (uay * ubz - uaz * uby) + ay * (uaz * ubx - uax * ubz) + az * (uax * uby - uay * ubx)) / (la * lb);
      const th = atan2(sinT, cosT);
      const delta = th > 0 ? limit - th : -limit - th;
      const cd = cos(delta), sd = sin(delta);
      // Rodrigues rotation of the lower rung about the rail axis through its midpoint.
      const cx = ay * rbz - az * rby, cy = az * rbx - ax * rbz, cz = ax * rby - ay * rbx;
      const nxr = rbx * cd + cx * sd + ax * pb * (1 - cd);
      const nyr = rby * cd + cy * sd + ay * pb * (1 - cd);
      const nzr = rbz * cd + cz * sd + az * pb * (1 - cd);
      const gx = (x[b0] - prev[b0] + x[b1] - prev[b1]) / 2, gy = (x[b0 + 1] - prev[b0 + 1] + x[b1 + 1] - prev[b1 + 1]) / 2, gz = (x[b0 + 2] - prev[b0 + 2] + x[b1 + 2] - prev[b1 + 2]) / 2;
      place(b0, mx - nxr / 2, my - nyr / 2, mz - nzr / 2, gx, gy, gz);
      place(b1, mx + nxr / 2, my + nyr / 2, mz + nzr / 2, gx, gy, gz);
      if (count) cnt.twist++;
      if ((delta < 0 ? -delta : delta) * lb > 2 * SETTLE_EPS) moved = true;
    }
    return moved;
  };

  /**
   * Hard clamp: capsule surface. Every free particle of the piece is swept, in each capsule's
   * own frame, from where it was at the start of the substep to where it is now. The first
   * contact of a substep also applies Coulomb friction to the velocity the Verlet state
   * carries. Every later correction (another round over the capsules, or a call after a tether
   * pull or a twist correction) only moves the particle, and hands it no speed.
   */
  const collidePiece = (p: WorldPiece, cnt: WorldCounters, row0: number, row1: number, first: boolean): boolean => {
    let moved = false;
    const mu = p.spec.collision.friction;
    const rounds = nCaps > 1 ? CAPSULE_ROUNDS : 1;
    for (let round = 0; round < rounds; round++) {
      let again = false;
      const physical = first && round === 0;
      for (let ci = 0; ci < nCaps; ci++) {
        const cap = caps[ci];
        const R = p.capR[ci];
        for (let i = p.offset + p.cols; i < p.offset + p.n; i++) {
          const o = i * 3;
          frameToLocal(frames, row0, cap.slot, x0[o], x0[o + 1], x0[o + 2], tmp, 0);
          frameToLocal(frames, row1, cap.slot, x[o], x[o + 1], x[o + 2], tmp, 3);
          const mode = resolveCapsule(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], cap.ax, cap.ay, cap.az, cap.ex, cap.ey, cap.ez, R, ccd, hit, !physical);
          if (!mode) continue;
          // Resolved point in the world now, and where that same body point was a substep ago.
          frameToWorld(frames, row1, cap.slot, hit[0], hit[1], hit[2], tmp, 0);
          const shift = (tmp[0] > x[o] ? tmp[0] - x[o] : x[o] - tmp[0]) + (tmp[1] > x[o + 1] ? tmp[1] - x[o + 1] : x[o + 1] - tmp[1]) + (tmp[2] > x[o + 2] ? tmp[2] - x[o + 2] : x[o + 2] - tmp[2]);
          if (shift > SETTLE_EPS) {
            moved = true;
            again = true;
          }
          frameToWorld(frames, row0, cap.slot, hit[0], hit[1], hit[2], tmp, 3);
          if (!physical) {
            place(o, tmp[0], tmp[1], tmp[2], tmp[0] - tmp[3], tmp[1] - tmp[4], tmp[2] - tmp[5]);
            continue;
          }
          cnt.contacts++;
          if (mode === CONTACT_SWEPT) cnt.swept++;
          frameRotate(frames, row1, cap.slot, hit[3], hit[4], hit[5], tmp, 6);
          const nx = tmp[6], ny = tmp[7], nz = tmp[8];
          const sx = (tmp[0] - tmp[3]) * invH, sy = (tmp[1] - tmp[4]) * invH, sz = (tmp[2] - tmp[5]) * invH;
          // Particle velocity relative to the surface, split along the contact normal.
          const rx = (x[o] - prev[o]) * invH - sx, ry = (x[o + 1] - prev[o + 1]) * invH - sy, rz = (x[o + 2] - prev[o + 2]) * invH - sz;
          const vn = rx * nx + ry * ny + rz * nz;
          const tx = rx - vn * nx, ty = ry - vn * ny, tz = rz - vn * nz;
          const tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
          // Coulomb: the tangential speed drops by mu times the normal speed the surface removed.
          const jn = vn < 0 ? -vn : 0;
          const slide = tl > TINY ? Math.max(0, 1 - (mu * jn) / tl) : 0;
          const out = vn > 0 ? vn : 0;
          x[o] = tmp[0];
          x[o + 1] = tmp[1];
          x[o + 2] = tmp[2];
          prev[o] = x[o] - (sx + tx * slide + out * nx) * h;
          prev[o + 1] = x[o + 1] - (sy + ty * slide + out * ny) * h;
          prev[o + 2] = x[o + 2] - (sz + tz * slide + out * nz) * h;
        }
      }
      if (!again) break;
    }
    return moved;
  };

  const step = (k: number, hold = false): void => {
    const row0 = frames.row(k);
    const row1 = hold ? row0 : frames.row(k + 1);

    // ---- 1. accelerations at the current state
    acc.fill(0);
    pulledBy.fill(0);
    for (const p of pieces) {
      const spec = p.spec;
      const im = 1 / spec.particle_mass;
      const kh = spec.rest_hang.k * im;
      const seg = spec.seg_len_m;
      for (let r = 1; r < p.rows; r++) {
        for (let c = 0; c < p.cols; c++) {
          const o = (p.offset + r * p.cols + c) * 3;
          const a = (p.offset + c) * 3;
          acc[o] = spec.gravity[0] + kh * (x[a] + p.hang[0] * seg * r - x[o]);
          acc[o + 1] = spec.gravity[1] + kh * (x[a + 1] + p.hang[1] * seg * r - x[o + 1]);
          acc[o + 2] = spec.gravity[2] + kh * (x[a + 2] + p.hang[2] * seg * r - x[o + 2]);
        }
      }
      // Aerodynamics. Apparent wind = wind - nominal_velocity - panel velocity, so a clip that
      // travels forward in place streams its cloth backward.
      const drag = spec.aero.drag;
      const lift = spec.aero.lift;
      if (p.cols > 1) {
        for (let q = 0; q < p.quadRest.length; q++) {
          const a = p.quads[q * 4] * 3, b = p.quads[q * 4 + 1] * 3, c = p.quads[q * 4 + 2] * 3, d = p.quads[q * 4 + 3] * 3;
          const d1x = x[c] - x[a], d1y = x[c + 1] - x[a + 1], d1z = x[c + 2] - x[a + 2];
          const d2x = x[d] - x[b], d2y = x[d + 1] - x[b + 1], d2z = x[d + 2] - x[b + 2];
          let nx = d1y * d2z - d1z * d2y, ny = d1z * d2x - d1x * d2z, nz = d1x * d2y - d1y * d2x;
          const a2 = Math.sqrt(nx * nx + ny * ny + nz * nz);
          // a quad with no rest area (rails pinned on one point) catches no wind
          let ratio = p.quadRest[q] > TINY ? (0.5 * a2) / p.quadRest[q] : 0;
          if (ratio > 2) ratio = 2;
          const lifting = a2 > TINY && lift > 0;
          if (lifting) {
            nx /= a2;
            ny /= a2;
            nz /= a2;
          }
          const wx = p.windHeld[q * 3] - nominal[0], wy = p.windHeld[q * 3 + 1] - nominal[1], wz = p.windHeld[q * 3 + 2] - nominal[2];
          const s = ratio * 0.25 * im;
          // Each corner carries a quarter of the panel and sees the air at its own velocity, so
          // a panel that only twists or flaps about its centre is damped as well.
          for (let e = 0; e < 4; e++) {
            const v = p.quads[q * 4 + e];
            if (invMass[v] === 0) continue;
            const o = v * 3;
            const vx = wx - (x[o] - prev[o]) * invH, vy = wy - (x[o + 1] - prev[o + 1]) * invH, vz = wz - (x[o + 2] - prev[o + 2]) * invH;
            let fx = drag * vx, fy = drag * vy, fz = drag * vz;
            if (lifting) {
              // quad-normal term: the panel catches the wind component along its normal
              const vn = lift * (vx * nx + vy * ny + vz * nz);
              fx += vn * nx;
              fy += vn * ny;
              fz += vn * nz;
            }
            acc[o] += fx * s;
            acc[o + 1] += fy * s;
            acc[o + 2] += fz * s;
          }
        }
      } else {
        for (let r = 0; r + 1 < p.rows; r++) {
          const a = (p.offset + r) * 3, b = (p.offset + r + 1) * 3;
          let tx = x[b] - x[a], ty = x[b + 1] - x[a + 1], tz = x[b + 2] - x[a + 2];
          const tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
          let ratio = tl / seg;
          if (ratio > 2) ratio = 2;
          const vx = p.windHeld[r * 3] - nominal[0] - (x[a] - prev[a] + x[b] - prev[b]) * 0.5 * invH;
          const vy = p.windHeld[r * 3 + 1] - nominal[1] - (x[a + 1] - prev[a + 1] + x[b + 1] - prev[b + 1]) * 0.5 * invH;
          const vz = p.windHeld[r * 3 + 2] - nominal[2] - (x[a + 2] - prev[a + 2] + x[b + 2] - prev[b + 2]) * 0.5 * invH;
          let fx = drag * vx, fy = drag * vy, fz = drag * vz;
          if (tl > TINY && lift > 0) {
            // strand-normal term: the cross-flow part of the wind
            tx /= tl;
            ty /= tl;
            tz /= tl;
            const vt = vx * tx + vy * ty + vz * tz;
            fx += lift * (vx - vt * tx);
            fy += lift * (vy - vt * ty);
            fz += lift * (vz - vt * tz);
          }
          const s = ratio * 0.5 * im;
          if (r > 0) { acc[a] += fx * s; acc[a + 1] += fy * s; acc[a + 2] += fz * s; }
          acc[b] += fx * s; acc[b + 1] += fy * s; acc[b + 2] += fz * s;
        }
      }
    }
    // Hookean springs with a dashpot along the spring axis.
    for (let s = 0; s < nSprings; s++) {
      const i = springI[s] * 3, j = springJ[s] * 3;
      const dx = x[j] - x[i], dy = x[j + 1] - x[i + 1], dz = x[j + 2] - x[i + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (len < TINY) continue;
      const rate = ((dx - (prev[j] - prev[i])) * dx + (dy - (prev[j + 1] - prev[i + 1])) * dy + (dz - (prev[j + 2] - prev[i + 2])) * dz) * invH / len;
      const f = (springK[s] * (len - springRest[s]) + springC[s] * rate) / len;
      const wi = invMass[springI[s]], wj = invMass[springJ[s]];
      acc[i] += f * dx * wi;
      acc[i + 1] += f * dy * wi;
      acc[i + 2] += f * dz * wi;
      acc[j] -= f * dx * wj;
      acc[j + 1] -= f * dy * wj;
      acc[j + 2] -= f * dz * wj;
    }
    // Hookean penalty between pieces of one separation group: every particle of one piece
    // against every edge (rail link or rung) of the other, both ways, so that a particle cannot
    // slip through the open middle of the other ribbon's lattice without being pushed.
    for (const sp of sepPairs) {
      for (let side = 0; side < 2; side++) {
        const A = pieces[side === 0 ? sp.a : sp.b], B = pieces[side === 0 ? sp.b : sp.a];
        const edges = B.edges;
        for (let i = A.offset; i < A.offset + A.n; i++) {
          const o = i * 3;
          for (let e = 0; e < edges.length; e += 2) {
            const p = edges[e] * 3, q = edges[e + 1] * 3;
            const ex = x[q] - x[p], ey = x[q + 1] - x[p + 1], ez = x[q + 2] - x[p + 2];
            const t = segmentParam(x[o], x[o + 1], x[o + 2], x[p], x[p + 1], x[p + 2], ex, ey, ez);
            const dx = x[o] - x[p] - ex * t, dy = x[o + 1] - x[p + 1] - ey * t, dz = x[o + 2] - x[p + 2] - ez * t;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= sp.dist * sp.dist || d2 < TINY * TINY) continue;
            const dist = Math.sqrt(d2);
            const f = (sp.k * (sp.dist - dist)) / dist;
            const wi = f * invMass[i], wp = f * (1 - t) * invMass[edges[e]], wq = f * t * invMass[edges[e + 1]];
            acc[o] += dx * wi;
            acc[o + 1] += dy * wi;
            acc[o + 2] += dz * wi;
            acc[p] -= dx * wp;
            acc[p + 1] -= dy * wp;
            acc[p + 2] -= dz * wp;
            acc[q] -= dx * wq;
            acc[q + 1] -= dy * wq;
            acc[q + 2] -= dz * wq;
          }
        }
      }
    }

    // ---- 2. position-Verlet integration of the free particles
    x0.set(x);
    for (const p of pieces) {
      const keep = p.keep;
      for (let i = (p.offset + p.cols) * 3; i < (p.offset + p.n) * 3; i++) {
        const nx = x[i] + (x[i] - prev[i]) * keep + acc[i] * hh;
        prev[i] = x[i];
        x[i] = nx;
      }
    }
    // ---- 3. hard clamp: the pinned row follows its bone
    pinAnchors(row1, true);

    for (let pi = 0; pi < pieces.length; pi++) {
      const p = pieces[pi];
      const cnt = counters[pi];
      // ---- 4. hard clamp: rung twist about the rail axis (ladders)
      if (p.cols === 2) clampTwist(p, cnt, true);

      // ---- 5. hard clamp: capsule surface, swept in the capsule frame, with Coulomb friction
      unsettled[pi] = 0;
      let dirty = nCaps > 0 && collidePiece(p, cnt, row0, row1, true);

      // ---- 6. hard clamp: tether, and the settling of the three clamps against each other.
      // A capsule push can turn a rung past its limit, a twist correction or a tether pull can
      // sink a particle into a capsule, and either can stretch a tether. Each pass applies
      // tether, twist, capsule (the same sweep from the start of the substep, so nothing is
      // carried through a capsule on the way) and stops when nothing moved. The last pass is
      // the tether alone: it is never exceeded.
      for (let pass = 0; pass < CLAMP_PASSES; pass++) {
        for (let r = 1; r < p.rows; r++) {
          for (let c = 0; c < p.cols; c++) {
            const i = p.offset + r * p.cols + c;
            const o = i * 3;
            const a = (p.offset + c) * 3;
            const dx = x[o] - x[a], dy = x[o + 1] - x[a + 1], dz = x[o + 2] - x[a + 2];
            const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
            const max = p.tether[r * p.cols + c];
            if (d > max) {
              const s = max / d;
              place(o, x[a] + dx * s, x[a + 1] + dy * s, x[a + 2] + dz * s, x[a] - x0[a], x[a + 1] - x0[a + 1], x[a + 2] - x0[a + 2]);
              if (pass === 0) cnt.tether++;
              pulledBy[i] = 1;
              if (d - max > SETTLE_EPS) dirty = true;
            }
          }
        }
        if (!dirty) break;
        if (pass === CLAMP_PASSES - 1) {
          unsettled[pi] = 1;
          cnt.unsettled++;
          break;
        }
        dirty = false;
        if (p.cols === 2 && clampTwist(p, cnt, false)) dirty = true;
        if (nCaps > 0 && collidePiece(p, cnt, row0, row1, false)) dirty = true;
      }
    }
  };

  const audit = (k: number): WorldAudit => {
    const row = frames.row(k);
    const out: WorldAudit = { nonfinite: 0, max_penetration_m: 0, max_tether_excess_m: 0, max_stretch_ratio: 0, max_twist_rad: 0, min_separation_m: Infinity };
    for (let i = 0; i < total * 3; i++) if (x[i] !== x[i] || x[i] === Infinity || x[i] === -Infinity || prev[i] !== prev[i] || prev[i] === Infinity || prev[i] === -Infinity) out.nonfinite++;
    for (const p of pieces) {
      for (let r = 1; r < p.rows; r++) {
        for (let c = 0; c < p.cols; c++) {
          const o = (p.offset + r * p.cols + c) * 3;
          const a = (p.offset + c) * 3;
          const d = Math.sqrt((x[o] - x[a]) * (x[o] - x[a]) + (x[o + 1] - x[a + 1]) * (x[o + 1] - x[a + 1]) + (x[o + 2] - x[a + 2]) * (x[o + 2] - x[a + 2]));
          out.max_tether_excess_m = Math.max(out.max_tether_excess_m, d - p.tether[r * p.cols + c]);
          for (let ci = 0; ci < nCaps; ci++) {
            const cap = caps[ci];
            frameToLocal(frames, row, cap.slot, x[o], x[o + 1], x[o + 2], tmp, 0);
            out.max_penetration_m = Math.max(out.max_penetration_m, p.capR[ci] - segmentDistance(tmp[0], tmp[1], tmp[2], cap.ax, cap.ay, cap.az, cap.ex, cap.ey, cap.ez));
          }
        }
      }
      for (let s = p.stretchFrom; s < p.stretchTo; s++) {
        const i = springI[s] * 3, j = springJ[s] * 3;
        const len = Math.sqrt((x[j] - x[i]) * (x[j] - x[i]) + (x[j + 1] - x[i + 1]) * (x[j + 1] - x[i + 1]) + (x[j + 2] - x[i + 2]) * (x[j + 2] - x[i + 2]));
        out.max_stretch_ratio = Math.max(out.max_stretch_ratio, len / springRest[s]);
      }
      if (p.cols === 2) {
        for (let r = 1; r < p.rows; r++) {
          const a0 = (p.offset + (r - 1) * 2) * 3, a1 = a0 + 3, b0 = (p.offset + r * 2) * 3, b1 = b0 + 3;
          let ax = (x[b0] + x[b1] - x[a0] - x[a1]) / 2, ay = (x[b0 + 1] + x[b1 + 1] - x[a0 + 1] - x[a1 + 1]) / 2, az = (x[b0 + 2] + x[b1 + 2] - x[a0 + 2] - x[a1 + 2]) / 2;
          const al = Math.sqrt(ax * ax + ay * ay + az * az);
          if (al < TINY) continue;
          ax /= al;
          ay /= al;
          az /= al;
          const rax = x[a1] - x[a0], ray = x[a1 + 1] - x[a0 + 1], raz = x[a1 + 2] - x[a0 + 2];
          const rbx = x[b1] - x[b0], rby = x[b1 + 1] - x[b0 + 1], rbz = x[b1 + 2] - x[b0 + 2];
          const pa = rax * ax + ray * ay + raz * az;
          const pb = rbx * ax + rby * ay + rbz * az;
          const uax = rax - pa * ax, uay = ray - pa * ay, uaz = raz - pa * az;
          const ubx = rbx - pb * ax, uby = rby - pb * ay, ubz = rbz - pb * az;
          const la = Math.sqrt(uax * uax + uay * uay + uaz * uaz);
          const lb = Math.sqrt(ubx * ubx + uby * uby + ubz * ubz);
          if (la < TINY || lb < TINY) continue;
          const th = atan2((ax * (uay * ubz - uaz * uby) + ay * (uaz * ubx - uax * ubz) + az * (uax * uby - uay * ubx)) / (la * lb), (uax * ubx + uay * uby + uaz * ubz) / (la * lb));
          out.max_twist_rad = Math.max(out.max_twist_rad, th < 0 ? -th : th);
        }
      }
    }
    for (const sp of sepPairs) {
      for (let side = 0; side < 2; side++) {
        const A = pieces[side === 0 ? sp.a : sp.b], B = pieces[side === 0 ? sp.b : sp.a];
        for (let i = A.offset; i < A.offset + A.n; i++) {
          for (let e = 0; e < B.edges.length; e += 2) {
            const p = B.edges[e] * 3, q = B.edges[e + 1] * 3;
            const d = segmentDistance(x[i * 3], x[i * 3 + 1], x[i * 3 + 2], x[p], x[p + 1], x[p + 2], x[q] - x[p], x[q + 1] - x[p + 1], x[q + 2] - x[p + 2]);
            if (d < out.min_separation_m) out.min_separation_m = d;
          }
        }
      }
    }
    return out;
  };

  // Wind is sampled once per base tick and held; a change re-samples at once, so it acts from
  // the very next substep (a step in force, which Verlet turns into speed smoothly) instead of
  // waiting for the next tick. Positions and prev are never touched.
  const windNow = pieces.map((p) => p.spec.wind);
  const setPieceWinds = (next: ClothSpec['wind'][]): void => {
    pieces.forEach((p, i) => {
      windNow[i] = next[i];
      p.wind = makeWind(next[i]);
    });
    sampleWind(lastTick);
  };

  // Pins are hard clamps that nothing pushes out of a capsule, so say so when one starts inside.
  const pinPenetrations: PinPenetration[] = [];
  if (nCaps > 0) {
    const worst = new Map<string, PinPenetration>();
    const nRows = frames.periodic ? frames.n_steps : frames.n_steps + 1;
    for (let k = 0; k < (opts.checkAllTicks ? nRows : 1); k += S) {
      const row = frames.row(k);
      for (const p of pieces) {
        for (let c = 0; c < p.cols; c++) {
          pinWorld(p, c, row);
          for (let ci = 0; ci < nCaps; ci++) {
            const cap = caps[ci];
            frameToLocal(frames, row, cap.slot, tmp[0], tmp[1], tmp[2], tmp, 3);
            const clearance = (segmentDistance(tmp[3], tmp[4], tmp[5], cap.ax, cap.ay, cap.az, cap.ex, cap.ey, cap.ez) - p.capR[ci]) * 100;
            if (!(clearance < 0)) continue;
            const key = `${p.offset + c}:${ci}`;
            const seen = worst.get(key);
            if (seen && seen.clearance_cm <= clearance) continue;
            worst.set(key, { piece: p.spec.id, particle: p.offset + c, column: c, pinBone: p.pinBone[c], capsule: track.capsules[ci].id, capsuleBone: track.capsules[ci].bone, clearance_cm: clearance, tick: k / S });
          }
        }
      }
    }
    for (const w of worst.values()) {
      pinPenetrations.push(w);
      opts.onPinPenetration?.(w);
    }
    if (opts.strictPins && pinPenetrations.length > 0) {
      const w = pinPenetrations[0];
      throw new Error(`cloth: ${pinPenetrations.length} pin(s) inside a capsule, first: ${w.piece} column ${w.column} in ${w.capsule} by ${(-w.clearance_cm).toFixed(3)} cm`);
    }
  }

  return {
    pieces,
    n: total,
    x,
    prev,
    plan,
    frames,
    h,
    counters,
    pulled: pulledBy,
    unsettled,
    metres_per_texel,
    reset,
    sampleWind,
    step,
    setDampingScale(piece, scale): void {
      pieces[piece].dampingScale = scale;
      pieces[piece].keep = exp(-pieces[piece].spec.damping * scale * h);
    },
    clearCounters(): void {
      for (const c of counters) {
        c.contacts = 0;
        c.swept = 0;
        c.twist = 0;
        c.tether = 0;
        c.unsettled = 0;
      }
    },
    audit,
    pinPenetrations,
    setWind(w): void {
      setPieceWinds(windNow.map((cur) => (Array.isArray(w) ? { ...cur, base: [w[0], w[1], w[2]] as Vec3 } : w)));
    },
    addWind(d): void {
      setPieceWinds(windNow.map((cur) => ({ ...cur, base: [cur.base[0] + d[0], cur.base[1] + d[1], cur.base[2] + d[2]] as Vec3 })));
    },
  };
}

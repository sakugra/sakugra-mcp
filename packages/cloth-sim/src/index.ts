/**
 * cloth-sim: patent-clean cloth for Sakugra.
 *
 * PATENT POINT (hard rule): everything in this package is classical Verlet integration with
 * Hookean damped springs and hard geometric clamps (pinned anchors, rung-twist limit, capsule
 * surface, tether length). No position-based-dynamics constraint projection with compliance,
 * no XPBD multipliers, no multiplier accumulation. test/patent.test.ts scans every source
 * file of the package for those constructs.
 *
 * Two solvers live here:
 *  - `simulateCloth` + `appendCloth` (this file): the Phase 0.5 tracer ladder, frozen. The
 *    tracer export is pinned byte for byte, so this code path does not change.
 *  - `simulateClothSet` (orbit.ts, solver.ts): the Phase 1 solver. Several pieces at once,
 *    spring dashpots, quad-normal aerodynamics, circular curl-noise wind, swept capsule
 *    collision with Coulomb friction, derived substeps, the 12 to 16 cycle Poincare orbit
 *    with the 2T guard, and one-shot clips.
 */
import {
  ClothBake,
  STROKE_FLAG,
  TAU,
  TRI_FLAG,
  DEG2RAD,
  acos,
  assertValid,
  cos,
  qRotate,
  sin,
  vCross,
  vNormalize,
  vSub,
  type ClothSpec,
  type FrameSceneBuilder,
  type PosedRigTrack,
  type Quat,
  type Vec3,
} from '@sakugra/contracts';

export interface ClothLoop {
  /** Particle positions (rows*cols*3) at tick 0 of the bake, and after one and two more periods. */
  start: Float64Array;
  afterT: Float64Array;
  after2T: Float64Array;
  residual_2T_texels: number;
}

export interface ClothResult {
  bake: ClothBake;
  loop: ClothLoop;
}

const SUBSTEPS = 2;
const MAX_CYCLES = 96;
const TOL_TEXELS = 1e-5;

function bonePoint(track: PosedRigTrack, tickF: number, bone: number, local: ArrayLike<number>, out: Float64Array, o: number): void {
  const nb = track.bones.length;
  const t0 = Math.floor(tickF) % track.n_ticks;
  const t1 = (t0 + 1) % track.n_ticks;
  const f = tickF - Math.floor(tickF);
  const res: Vec3[] = [];
  for (const t of [t0, t1]) {
    const p = (t * nb + bone) * 3;
    const q = (t * nb + bone) * 4;
    const r = qRotate([track.rot[q], track.rot[q + 1], track.rot[q + 2], track.rot[q + 3]] as Quat, [local[0], local[1], local[2]]);
    res.push([track.pos[p] + r[0], track.pos[p + 1] + r[1], track.pos[p + 2] + r[2]]);
  }
  out[o] = res[0][0] + (res[1][0] - res[0][0]) * f;
  out[o + 1] = res[0][1] + (res[1][1] - res[0][1]) * f;
  out[o + 2] = res[0][2] + (res[1][2] - res[0][2]) * f;
}

/** Simulate `spec` against a periodic PosedRigTrack until the orbit closes, then bake the key frames. */
export function simulateCloth(spec: ClothSpec, track: PosedRigTrack, metres_per_texel: number): ClothResult {
  if (!track.periodic) throw new Error('simulateCloth: Phase 0.5 handles periodic clips only');
  const rows = spec.rows;
  const cols = spec.cols;
  const n = rows * cols;
  const h = track.tick_ms / 1000 / SUBSTEPS;
  const bone = track.bones.indexOf(spec.anchor.bone);
  if (bone < 0) throw new Error(`cloth ${spec.id}: unknown anchor bone ${spec.anchor.bone}`);
  const capBones = track.capsules.map((c) => track.bones.indexOf(c.bone));
  const hang = vNormalize([spec.rest_hang.dir[0], spec.rest_hang.dir[1], spec.rest_hang.dir[2]]);
  const width = cols > 1 ? Math.sqrt((spec.anchor.points[1][0] - spec.anchor.points[0][0]) ** 2 + (spec.anchor.points[1][1] - spec.anchor.points[0][1]) ** 2 + (spec.anchor.points[1][2] - spec.anchor.points[0][2]) ** 2) : 0;
  const wind: Vec3 = [spec.wind.base[0] - track.nominal_velocity[0], spec.wind.base[1] - track.nominal_velocity[1], spec.wind.base[2] - track.nominal_velocity[2]];
  const margin = spec.collision.margin_texels * metres_per_texel;
  const twistLimit = spec.twist_limit_deg * DEG2RAD;

  // Springs: [i, j, rest, k]
  const springs: [number, number, number, number][] = [];
  const id = (r: number, c: number): number => r * cols + c;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (r + 1 < rows) springs.push([id(r, c), id(r + 1, c), spec.seg_len_m, spec.stretch_k]);
      if (c + 1 < cols) springs.push([id(r, c), id(r, c + 1), width / (cols - 1), spec.stretch_k]);
      if (r + 1 < rows && c + 1 < cols) {
        const diag = Math.sqrt(spec.seg_len_m ** 2 + (width / (cols - 1)) ** 2);
        springs.push([id(r, c), id(r + 1, c + 1), diag, spec.stretch_k * 0.5]);
        springs.push([id(r, c + 1), id(r + 1, c), diag, spec.stretch_k * 0.5]);
      }
      if (r + 2 < rows && spec.bend_k > 0) springs.push([id(r, c), id(r + 2, c), 2 * spec.seg_len_m, spec.bend_k]);
    }
  }

  const x = new Float64Array(n * 3);
  const prev = new Float64Array(n * 3);
  const acc = new Float64Array(n * 3);
  const anchors = new Float64Array(cols * 3);
  const capA = new Float64Array(3);
  const capB = new Float64Array(3);

  const reset = (): void => {
    for (let c = 0; c < cols; c++) bonePoint(track, 0, bone, spec.anchor.points[c], anchors, c * 3);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        for (let d = 0; d < 3; d++) x[id(r, c) * 3 + d] = anchors[c * 3 + d] + hang[d] * spec.seg_len_m * r;
      }
    }
    prev.set(x);
  };

  const step = (tickF: number, damping: number): void => {
    acc.fill(0);
    for (let i = cols; i < n; i++) {
      const o = i * 3;
      for (let d = 0; d < 3; d++) {
        const v = (x[o + d] - prev[o + d]) / h;
        acc[o + d] = spec.gravity[d] + (spec.aero.drag * (wind[d] - v)) / spec.particle_mass;
      }
      const r = Math.floor(i / cols);
      const c = i % cols;
      for (let d = 0; d < 3; d++) acc[o + d] += (spec.rest_hang.k * (anchors[c * 3 + d] + hang[d] * spec.seg_len_m * r - x[o + d])) / spec.particle_mass;
    }
    for (const [i, j, rest, k] of springs) {
      const dx = x[j * 3] - x[i * 3], dy = x[j * 3 + 1] - x[i * 3 + 1], dz = x[j * 3 + 2] - x[i * 3 + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (len < 1e-12) continue;
      const f = (k * (len - rest)) / len / spec.particle_mass;
      acc[i * 3] += f * dx;
      acc[i * 3 + 1] += f * dy;
      acc[i * 3 + 2] += f * dz;
      acc[j * 3] -= f * dx;
      acc[j * 3 + 1] -= f * dy;
      acc[j * 3 + 2] -= f * dz;
    }
    const keep = 1 - damping * h;
    for (let i = cols * 3; i < n * 3; i++) {
      const nx = x[i] + (x[i] - prev[i]) * keep + acc[i] * h * h;
      prev[i] = x[i];
      x[i] = nx;
    }
    // Pinned row follows the bone anchors (linear between ticks).
    for (let c = 0; c < cols; c++) bonePoint(track, tickF, bone, spec.anchor.points[c], anchors, c * 3);
    for (let i = 0; i < cols * 3; i++) {
      prev[i] = x[i];
      x[i] = anchors[i];
    }
    // Rung-twist clamp between consecutive rungs (ladders).
    if (cols === 2) {
      for (let r = 0; r + 1 < rows; r++) {
        const a0 = id(r, 0) * 3, a1 = id(r, 1) * 3, b0 = id(r + 1, 0) * 3, b1 = id(r + 1, 1) * 3;
        const ra = vNormalize([x[a1] - x[a0], x[a1 + 1] - x[a0 + 1], x[a1 + 2] - x[a0 + 2]], [1, 0, 0]);
        const rbv: Vec3 = [x[b1] - x[b0], x[b1 + 1] - x[b0 + 1], x[b1 + 2] - x[b0 + 2]];
        const lb = Math.sqrt(rbv[0] * rbv[0] + rbv[1] * rbv[1] + rbv[2] * rbv[2]);
        if (lb < 1e-12) continue;
        const rb: Vec3 = [rbv[0] / lb, rbv[1] / lb, rbv[2] / lb];
        const th = acos(ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2]);
        if (th <= twistLimit) continue;
        const sn = sin(th);
        const wa = sin(th - twistLimit) / sn;
        const wb = sin(twistLimit) / sn;
        for (let d = 0; d < 3; d++) {
          const mid = (x[b0 + d] + x[b1 + d]) / 2;
          const dir = wa * ra[d] + wb * rb[d];
          x[b0 + d] = mid - (dir * lb) / 2;
          x[b1 + d] = mid + (dir * lb) / 2;
        }
      }
    }
    // Capsule push-out, then the hard tether clamp (classical position clamps, no compliance).
    for (let ci = 0; ci < track.capsules.length; ci++) {
      const cap = track.capsules[ci];
      bonePoint(track, tickF, capBones[ci], cap.a, capA, 0);
      bonePoint(track, tickF, capBones[ci], cap.b, capB, 0);
      const ex = capB[0] - capA[0], ey = capB[1] - capA[1], ez = capB[2] - capA[2];
      const e2 = ex * ex + ey * ey + ez * ez;
      const R = cap.radius + margin;
      for (let i = cols; i < n; i++) {
        const o = i * 3;
        let t = e2 > 0 ? ((x[o] - capA[0]) * ex + (x[o + 1] - capA[1]) * ey + (x[o + 2] - capA[2]) * ez) / e2 : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const px = x[o] - (capA[0] + ex * t), py = x[o + 1] - (capA[1] + ey * t), pz = x[o + 2] - (capA[2] + ez * t);
        const d = Math.sqrt(px * px + py * py + pz * pz);
        if (d >= R || d < 1e-12) continue;
        const s = R / d;
        x[o] = capA[0] + ex * t + px * s;
        x[o + 1] = capA[1] + ey * t + py * s;
        x[o + 2] = capA[2] + ez * t + pz * s;
        for (let dd = 0; dd < 3; dd++) prev[o + dd] = x[o + dd] - (x[o + dd] - prev[o + dd]) * (1 - spec.collision.friction);
      }
    }
    for (let i = cols; i < n; i++) {
      const o = i * 3;
      const r = Math.floor(i / cols);
      const c = (i % cols) * 3;
      const dx = x[o] - anchors[c], dy = x[o + 1] - anchors[c + 1], dz = x[o + 2] - anchors[c + 2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const max = spec.tether_ratio * spec.seg_len_m * r;
      if (d > max) {
        const s = max / d;
        x[o] = anchors[c] + dx * s;
        x[o + 1] = anchors[c + 1] + dy * s;
        x[o + 2] = anchors[c + 2] + dz * s;
      }
    }
  };

  const period = (damping: number, onTick?: (tick: number) => void): void => {
    for (let t = 0; t < track.n_ticks; t++) {
      if (onTick) onTick(t);
      for (let sub = 1; sub <= SUBSTEPS; sub++) step(t + sub / SUBSTEPS, damping);
    }
  };
  const maxDiff = (a: Float64Array, b: Float64Array): number => {
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
    return m / metres_per_texel;
  };

  // Poincare iteration z_{j+1} = Phi(z_j) with the 2T period-doubling guard.
  let dampingScale = 1;
  let cycles = 0;
  let residual = Infinity;
  let doubling = false;
  for (let attempt = 0; attempt < 12; attempt++) {
    reset();
    let zPrev = x.slice();
    let zPrev2: Float64Array | null = null;
    let closed = false;
    let lastResidual = Infinity;
    for (cycles = 1; cycles <= MAX_CYCLES; cycles++) {
      period(spec.damping * dampingScale);
      residual = maxDiff(x, zPrev);
      if (residual < TOL_TEXELS) {
        closed = true;
        break;
      }
      // A true 2T lock: the map stops contracting while every second iterate repeats.
      if (zPrev2 && cycles >= 8 && residual > 0.5 * lastResidual && maxDiff(x, zPrev2) < 0.1 * residual) {
        doubling = true;
        break;
      }
      lastResidual = residual;
      zPrev2 = zPrev;
      zPrev = x.slice();
    }
    if (closed) break;
    dampingScale *= 1.1;
  }

  // Bake one period from the converged state, then run +T and +2T for the loop gate.
  const keyOf = new Map(track.key_ticks.map((t, k) => [t, k]));
  const positions = new Float64Array(track.key_ticks.length * n * 3);
  const tip = new Float64Array(track.n_ticks * 3);
  const start = x.slice();
  period(spec.damping * dampingScale, (t) => {
    const k = keyOf.get(t);
    if (k !== undefined) positions.set(x, k * n * 3);
    for (let c = 0; c < cols; c++) for (let d = 0; d < 3; d++) tip[t * 3 + d] += x[id(rows - 1, c) * 3 + d] / cols;
  });
  const afterT = x.slice();
  period(spec.damping * dampingScale);
  const after2T = x.slice();

  // Nyquist flutter: share of tip energy above half the key rate.
  const nT = track.n_ticks;
  const K = track.key_ticks.length;
  let total = 0;
  let high = 0;
  for (let hk = 1; hk <= nT >> 1; hk++) {
    let e = 0;
    for (let d = 0; d < 3; d++) {
      let re = 0, im = 0;
      for (let t = 0; t < nT; t++) {
        const ang = (TAU * hk * t) / nT;
        re += tip[t * 3 + d] * cos(ang);
        im -= tip[t * 3 + d] * sin(ang);
      }
      e += re * re + im * im;
    }
    total += e;
    if (hk > K / 2) high += e;
  }
  const bake: ClothBake = {
    spec_id: spec.id,
    clip_id: track.clip_id,
    rows,
    cols,
    n_keys: K,
    key_ticks: [...track.key_ticks],
    positions,
    telemetry: {
      cycles,
      residual_texels: residual,
      damping_scale: dampingScale,
      period_doubling_detected: doubling,
      substeps_per_tick: SUBSTEPS,
      tip_nyquist_ratio: total > 1e-24 ? high / total : 0,
    },
  };
  assertValid(ClothBake, bake, spec.id);
  return { bake, loop: { start, afterT, after2T, residual_2T_texels: maxDiff(after2T, start) } };
}

/** Append one baked key (or any rows*cols*3 particle state) as a ribbon mesh plus its centre-line stroke twin. */
export function appendCloth(b: FrameSceneBuilder, spec: ClothSpec, particles: ArrayLike<number>, partId: number): void {
  const rows = spec.rows;
  const cols = spec.cols;
  const P = (r: number, c: number): Vec3 => {
    const o = (r * cols + c) * 3;
    return [particles[o], particles[o + 1], particles[o + 2]];
  };
  const rd = spec.render;
  const attrs = { partId, occlusionGroup: rd.occlusion_group, materialId: rd.material_front, layerPriority: rd.layer_priority, partClass: rd.part_class, switchGroup: rd.switch_group };
  if (cols > 1) {
    const normals: Vec3[] = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const down = r + 1 < rows ? vSub(P(r + 1, c), P(r, c)) : vSub(P(r, c), P(r - 1, c));
        const across = c + 1 < cols ? vSub(P(r, c + 1), P(r, c)) : vSub(P(r, c), P(r, c - 1));
        normals.push(vNormalize(vCross(across, down), [0, 0, 1]));
      }
    }
    const base = b.vertexCount;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) b.vertex(P(r, c), normals[r * cols + c]);
    for (let r = 0; r + 1 < rows; r++) {
      for (let c = 0; c + 1 < cols; c++) {
        const i = base + r * cols + c;
        b.quad(i, i + 1, i + cols + 1, i + cols, { ...attrs, flags: TRI_FLAG.double_sided });
      }
    }
  }
  for (let r = 0; r + 1 < rows; r++) {
    const mid = (row: number): Vec3 => {
      const m: Vec3 = [0, 0, 0];
      for (let c = 0; c < cols; c++) {
        const p = P(row, c);
        m[0] += p[0] / cols;
        m[1] += p[1] / cols;
        m[2] += p[2] / cols;
      }
      return m;
    };
    b.stroke(mid(r), mid(r + 1), { ...attrs, widthPx: rd.stroke_width_px, flags: STROKE_FLAG.depth_test });
  }
}

export * from './types.ts';
export * from './wind.ts';
export * from './kinematics.ts';
export * from './collide.ts';
export * from './solver.ts';
export * from './flutter.ts';
export * from './orbit.ts';
export * from './builders.ts';
export * from './geometry.ts';
export * from './handoff.ts';

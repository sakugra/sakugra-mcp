/**
 * Stage 5: the hybrid Cartoon Filter, run on the DENSE track before any key is picked.
 *
 * The filter is the classic "subtract the smoothed second derivative" exaggeration: a peak
 * of the motion is pushed further out, and the motion dips the other way just before and
 * just after it (anticipation and follow-through), without changing where the motion rests.
 *
 *  - Trunk, neck and head rotations are filtered in the SO(3) tangent space:
 *      v(i,k) = log(q_i^-1 q_(i+k)),   q*_i = q_i exp(-A sum_k L_k v(i,k))
 *    over a 3 sigma window, with a guard that stops the window before a relative rotation
 *    reaches pi (where the log turns over).
 *  - Hands, feet and the weapon tip are filtered as positions relative to the root
 *    (the weapon tip's filtered direction then turns its arm about the shoulder):
 *      x* = x - A (L * x)
 *    with the correction forced to zero inside foot contacts, and then put back on the
 *    limbs by analytical 2-bone IK (98 % reach clamp, 5..150 degree hinge). Filtering the
 *    end of the chain and solving the limb, instead of exaggerating every joint down the
 *    chain, is what keeps a parent's overshoot from multiplying into its children.
 *
 * `L` is a discrete Laplacian-of-Gaussian, made exactly zero-sum (a pose held still is left
 * alone) and scaled so the motion it responds to most (period about 4.4 sigma) is amplified
 * by exactly 1 + A.
 */
import { SQRT2, clamp, cos, exp, qConj, qExp, qFromTo, qLog, qMul, qNormalize, qRotate, vLen, vNormalize, type Quat, type Vec3 } from '@sakugra/contracts';
import { reachShift } from './contacts.ts';
import { IK_LIMITS, reachInterval, solveTwoBone, type IkLimits, type Limb } from './ik.ts';
import { hyp, imod, smoothstep } from './math3.ts';
import { boneTail, cloneRigTrack, fkTrack, getPose, newRigTrack, poseFromWorld, setPose, trackColumns, type Posed, type RigTrack, type SkelInfo } from './skeleton.ts';

export interface CartoonOptions {
  /** Exaggeration A: 0 switches the stage off, 0.35 is a readable default, above 1 is extreme. */
  amplitude: number;
  /** Kernel sigma, ms. The filter is most sensitive to motion with a period of about 4.4 sigma. */
  sigma_ms: number;
  /** Bones filtered in SO(3). Missing bones are skipped. */
  rotation_bones: string[];
  hands: boolean;
  feet: boolean;
  /** Weapon tip in the local frame of `bone` (an arm's hand or lower-arm bone). */
  weapon: { bone: string; tip: Vec3 } | null;
  /** Width of the ramp from "no correction" inside a contact back to the full correction. */
  contact_ramp_ms: number;
  /** Open clips only: the correction eases in from zero over this long at both ends. */
  edge_ms: number;
  /** Largest SO(3) correction per bone and tick, radians. */
  max_rotation_rad: number;
  ik: IkLimits;
}

export const CARTOON_DEFAULTS: CartoonOptions = {
  amplitude: 0.35,
  sigma_ms: 80,
  rotation_bones: ['Spine', 'Chest', 'UpperChest', 'Neck', 'Head'],
  hands: true,
  feet: true,
  weapon: null,
  contact_ramp_ms: 60,
  edge_ms: 120,
  max_rotation_rad: 1.0471975511965976,
  ik: IK_LIMITS,
};

/**
 * Discrete Laplacian-of-Gaussian over [-R, R], R = ceil(3 sigma): exactly zero-sum, scaled to
 * a response of exactly -1 at its peak frequency sqrt(2) / sigma.
 */
export function logKernel(sigmaTicks: number): Float64Array {
  if (!(sigmaTicks > 0)) throw new Error('logKernel: sigma must be positive');
  const R = Math.max(1, Math.ceil(3 * sigmaTicks));
  const L = new Float64Array(2 * R + 1);
  const g = new Float64Array(2 * R + 1);
  let sumL = 0, sumG = 0;
  for (let k = -R; k <= R; k++) {
    const u = k / sigmaTicks;
    g[k + R] = exp(-0.5 * u * u);
    L[k + R] = (u * u - 1) * g[k + R];
    sumL += L[k + R];
    sumG += g[k + R];
  }
  const leak = sumL / sumG;
  const w = SQRT2 / sigmaTicks;
  let H = 0;
  for (let k = -R; k <= R; k++) {
    L[k + R] -= leak * g[k + R];
    H += L[k + R] * cos(w * k);
  }
  const s = H < 0 ? -1 / H : 1;
  let sum = 0;
  for (let i = 0; i < L.length; i++) {
    L[i] *= s;
    if (i !== R) sum += L[i];
  }
  L[R] = -sum; // exact zero sum in floating point
  return L;
}

function tap(i: number, k: number, n: number, periodic: boolean): number {
  return periodic ? imod(i + k, n) : clamp(i + k, 0, n - 1);
}

export interface RotationFilterStats {
  /** Windows that were cut short by the angle guard. */
  guarded: number;
  /** Largest correction applied, radians. */
  max_rad: number;
}

/** SO(3) tangent-space LoG filter of one bone's rotation curve. */
export function cartoonFilterRotations(q: Quat[], kernel: Float64Array, amplitude: number, periodic: boolean, maxRad = CARTOON_DEFAULTS.max_rotation_rad, mask?: Float64Array): { out: Quat[]; stats: RotationFilterStats } {
  const n = q.length;
  const R = (kernel.length - 1) >> 1;
  const out: Quat[] = new Array(n);
  const stats: RotationFilterStats = { guarded: 0, max_rad: 0 };
  const GUARD = 3.141592653589793 - 0.35;
  for (let i = 0; i < n; i++) {
    const inv = qConj(q[i]);
    const acc: Vec3 = [0, 0, 0];
    for (const dir of [-1, 1]) {
      let held: Vec3 = [0, 0, 0];
      let cut = false;
      for (let k = 1; k <= R; k++) {
        if (!cut) {
          const v = qLog(qMul(inv, q[tap(i, dir * k, n, periodic)]));
          if (vLen(v) >= GUARD) {
            cut = true;
            stats.guarded++;
          } else held = v;
        }
        const w = kernel[R + dir * k];
        acc[0] += w * held[0];
        acc[1] += w * held[1];
        acc[2] += w * held[2];
      }
    }
    const a = amplitude * (mask ? mask[i] : 1);
    let c: Vec3 = [-a * acc[0], -a * acc[1], -a * acc[2]];
    const m = vLen(c);
    if (m > maxRad) c = [(c[0] * maxRad) / m, (c[1] * maxRad) / m, (c[2] * maxRad) / m];
    stats.max_rad = Math.max(stats.max_rad, Math.min(m, maxRad));
    out[i] = qNormalize(qMul(q[i], qExp(c)));
  }
  for (let i = 1; i < n; i++) {
    const a = out[i - 1], b = out[i];
    if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0) out[i] = [-b[0], -b[1], -b[2], -b[3]];
  }
  return { out, stats };
}

/** Euclidean LoG filter of an n*3 position curve: x* = x - A m (L * x), `mask` m in 0..1 per tick. */
export function cartoonFilterPositions(x: Float64Array, kernel: Float64Array, amplitude: number, periodic: boolean, mask?: Float64Array): Float64Array {
  const n = x.length / 3;
  const R = (kernel.length - 1) >> 1;
  const out = new Float64Array(x.length);
  for (let i = 0; i < n; i++) {
    const m = mask ? mask[i] : 1;
    for (let c = 0; c < 3; c++) {
      let acc = 0;
      if (m > 0) for (let k = -R; k <= R; k++) acc += kernel[k + R] * (x[tap(i, k, n, periodic) * 3 + c] - x[i * 3 + c]);
      out[i * 3 + c] = x[i * 3 + c] - amplitude * m * acc;
    }
  }
  return out;
}

/** 0 inside a contact, easing to 1 over `ramp` ticks outside it. */
export function contactMask(contact: Uint8Array, ramp: number, periodic: boolean): Float64Array {
  const n = contact.length;
  const m = new Float64Array(n).fill(1);
  for (let i = 0; i < n; i++) {
    if (contact[i]) {
      m[i] = 0;
      continue;
    }
    for (let j = 1; j <= ramp; j++) {
      const a = periodic ? imod(i - j, n) : i - j, b = periodic ? imod(i + j, n) : i + j;
      if ((a >= 0 && a < n && contact[a]) || (b >= 0 && b < n && contact[b])) {
        m[i] = smoothstep(j / (ramp + 1));
        break;
      }
    }
  }
  return m;
}

/**
 * 0 at both ends of an open clip, easing to 1 over `ramp` ticks: a one-shot starts and ends
 * on the poses it was given (the game blends into and out of them). All 1 for a loop.
 */
export function edgeMask(n: number, ramp: number, periodic: boolean): Float64Array {
  const m = new Float64Array(n).fill(1);
  if (periodic) return m;
  for (let i = 0; i < n; i++) m[i] = smoothstep(Math.min(i, n - 1 - i) / Math.max(1, ramp));
  return m;
}

/** World path of a point fixed in a bone's local frame (`local` null = the bone's tail). */
export function pointPath(info: SkelInfo, track: RigTrack, bone: number, local: Vec3 | null): Float64Array {
  const cols = trackColumns(info, track);
  const out = new Float64Array(track.n * 3);
  for (let i = 0; i < track.n; i++) {
    const p = fkTrack(info, track, cols, i);
    out.set(local ? addRot(p, bone, local) : boneTail(info, p, bone), i * 3);
  }
  return out;
}

function addRot(p: Posed, bone: number, local: Vec3): Vec3 {
  const r = qRotate(p.rot[bone], local);
  return [p.pos[bone][0] + r[0], p.pos[bone][1] + r[1], p.pos[bone][2] + r[2]];
}

export interface EffectorCurve {
  id: string;
  /** n*3 world positions before and after the filter (what the Curve Lab overlays). */
  raw: Float64Array;
  filtered: Float64Array;
}

export interface CartoonDiagnostics {
  amplitude: number;
  sigma_ticks: number;
  rotation_bones: string[];
  guarded_windows: number;
  max_rotation_rad: number;
  /** Largest end-effector displacement asked for, metres. */
  max_effector_shift_m: number;
  /** Limb solves that hit the reach or hinge clamp. */
  ik_clamped: number;
  /** Largest flexion and smallest flexion over all solved limbs, degrees. */
  flex_deg: [number, number];
  max_root_shift_m: number;
}

/**
 * Stage 5 on a dense rig track. `contact` (per foot, per tick) zeroes the foot correction
 * inside stance so a locked foot stays locked.
 */
export function cartoonFilter(
  info: SkelInfo,
  limbs: Limb[],
  track: RigTrack,
  contact: [Uint8Array, Uint8Array] | null,
  o: Partial<CartoonOptions> = {},
): { track: RigTrack; effectors: EffectorCurve[]; diagnostics: CartoonDiagnostics } {
  const opt = { ...CARTOON_DEFAULTS, ...o };
  const n = track.n;
  const per = track.periodic;
  const sigmaTicks = opt.sigma_ms / track.tick_ms;
  const kernel = logKernel(sigmaTicks);
  const A = opt.amplitude;
  const out = cloneRigTrack(track);
  const cols = trackColumns(info, track);
  const diag: CartoonDiagnostics = { amplitude: A, sigma_ticks: sigmaTicks, rotation_bones: [], guarded_windows: 0, max_rotation_rad: 0, max_effector_shift_m: 0, ik_clamped: 0, flex_deg: [0, 180], max_root_shift_m: 0 };
  if (!(A > 0) || n < 3) return { track: out, effectors: [], diagnostics: diag };

  const edge = edgeMask(n, Math.round(opt.edge_ms / track.tick_ms), per);

  // ---- rotations in SO(3)
  for (const name of opt.rotation_bones) {
    const b = info.index[name];
    if (b === undefined || cols[b] < 0) continue;
    const q: Quat[] = [];
    for (let i = 0; i < n; i++) q.push(getPose(track, i, cols[b]));
    const r = cartoonFilterRotations(q, kernel, A, per, opt.max_rotation_rad, edge);
    for (let i = 0; i < n; i++) setPose(out, i, cols[b], r.out[i]);
    diag.rotation_bones.push(name);
    diag.guarded_windows += r.stats.guarded;
    diag.max_rotation_rad = Math.max(diag.max_rotation_rad, r.stats.max_rad);
  }

  // ---- end effectors relative to the root
  const end = (p: Posed, l: Limb): Vec3 => (l.end >= 0 ? p.pos[l.end] : boneTail(info, p, l.lower));
  const posed0: Posed[] = new Array(n);
  for (let i = 0; i < n; i++) posed0[i] = fkTrack(info, track, cols, i);
  const rootPos = (i: number): Vec3 => posed0[i].pos[0];
  const rest = fkTrack(info, newRigTrack(track.bones, 1, track.tick_ms, false), cols, 0);
  const ramp = Math.max(1, Math.round(opt.contact_ramp_ms / track.tick_ms));
  const weaponBone = opt.weapon ? info.index[opt.weapon.bone] : undefined;
  const effectors: EffectorCurve[] = [];
  /** World target per limb, n*3 (null = limb left as it is). */
  const aim: (Quat[] | null)[] = limbs.map(() => null);
  const targets: (Float64Array | null)[] = limbs.map((l, li) => {
    const on = l.kind === 'arm' ? opt.hands : opt.feet;
    if (!on) return null;
    const rel = new Float64Array(n * 3);
    const raw = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const e = end(posed0[i], l), r = rootPos(i);
      raw.set(e, i * 3);
      for (let c = 0; c < 3; c++) rel[i * 3 + c] = e[c] - r[c];
    }
    const foot = l.kind === 'leg' ? (l.side === 'Left' ? 0 : 1) : -1;
    const mask = Float64Array.from(edge);
    if (foot >= 0 && contact) {
      const cm = contactMask(foot === 0 ? contact[0] : contact[1], ramp, per);
      for (let i = 0; i < n; i++) mask[i] *= cm[i];
    }
    const tg = new Float64Array(n * 3);
    const armed = l.kind === 'arm' && weaponBone !== undefined && (weaponBone === l.end || weaponBone === l.lower);
    if (armed) {
      // The weapon tip is what the eye follows. Its filtered position is reached by turning
      // the whole arm about the shoulder: a rigid blade cannot grow, so only the direction
      // of the filtered tip is taken and the arm keeps its shape.
      const tip = new Float64Array(n * 3);
      const tipRaw = new Float64Array(n * 3), tipNew = new Float64Array(n * 3);
      for (let i = 0; i < n; i++) {
        const t = addRot(posed0[i], weaponBone!, opt.weapon!.tip), r = rootPos(i);
        tipRaw.set(t, i * 3);
        for (let c = 0; c < 3; c++) tip[i * 3 + c] = t[c] - r[c];
      }
      const ft = cartoonFilterPositions(tip, kernel, A, per, mask);
      const turn: Quat[] = new Array(n);
      for (let i = 0; i < n; i++) {
        const sh = posed0[i].pos[l.upper], r = rootPos(i);
        const from: Vec3 = [tipRaw[i * 3] - sh[0], tipRaw[i * 3 + 1] - sh[1], tipRaw[i * 3 + 2] - sh[2]];
        const to: Vec3 = [ft[i * 3] + r[0] - sh[0], ft[i * 3 + 1] + r[1] - sh[1], ft[i * 3 + 2] + r[2] - sh[2]];
        let v = qLog(qFromTo(vNormalize(from), vNormalize(to, vNormalize(from))));
        const m = vLen(v);
        if (m > opt.max_rotation_rad) v = [(v[0] * opt.max_rotation_rad) / m, (v[1] * opt.max_rotation_rad) / m, (v[2] * opt.max_rotation_rad) / m];
        const q = qExp(v);
        turn[i] = q;
        const w = qRotate(q, [raw[i * 3] - sh[0], raw[i * 3 + 1] - sh[1], raw[i * 3 + 2] - sh[2]]);
        const t2 = qRotate(q, from);
        for (let c = 0; c < 3; c++) {
          tg[i * 3 + c] = sh[c] + w[c];
          tipNew[i * 3 + c] = sh[c] + t2[c];
        }
        diag.max_effector_shift_m = Math.max(diag.max_effector_shift_m, hyp(tipNew[i * 3] - tipRaw[i * 3], tipNew[i * 3 + 1] - tipRaw[i * 3 + 1], tipNew[i * 3 + 2] - tipRaw[i * 3 + 2]));
      }
      aim[li] = turn;
      effectors.push({ id: 'weapon_tip', raw: tipRaw, filtered: tipNew });
      effectors.push({ id: l.id, raw, filtered: tg });
      return tg;
    }
    const f = cartoonFilterPositions(rel, kernel, A, per, mask);
    const floor = foot >= 0 && contact ? end(rest, l)[1] : -Infinity;
    for (let i = 0; i < n; i++) {
      let sq = 0;
      for (let c = 0; c < 3; c++) {
        const corr = f[i * 3 + c] - rel[i * 3 + c];
        tg[i * 3 + c] = raw[i * 3 + c] + corr;
        sq += corr * corr;
      }
      // an exaggerated swing foot must not dig below the ground it stands on
      if (tg[i * 3 + 1] < floor) tg[i * 3 + 1] = Math.min(raw[i * 3 + 1], floor);
      diag.max_effector_shift_m = Math.max(diag.max_effector_shift_m, Math.sqrt(sq));
    }
    effectors.push({ id: l.id, raw, filtered: tg });
    return tg;
  });

  // ---- put the limbs back on their targets
  const legs = limbs.map((l, li) => ({ l, li })).filter((x) => x.l.kind === 'leg' && targets[x.li]);
  const dmax = legs.map((x) => reachInterval(x.l.l1, x.l.l2, opt.ik)[1]);
  let flexMax = 0, flexMin = 180;
  for (let i = 0; i < n; i++) {
    const p1 = fkTrack(info, out, cols, i);
    // the root gives way first when a pinned foot would otherwise leave the reach clamp
    let shift: Vec3 = [0, 0, 0];
    if (legs.length) {
      const rs = reachShift(legs.map((x) => p1.pos[x.l.upper]), legs.map((x) => [targets[x.li]![i * 3], targets[x.li]![i * 3 + 1], targets[x.li]![i * 3 + 2]] as Vec3), dmax);
      shift = rs.shift;
      diag.max_root_shift_m = Math.max(diag.max_root_shift_m, vLen(shift));
      for (let c = 0; c < 3; c++) out.root[i * 3 + c] += shift[c];
    }
    limbs.forEach((l, li) => {
      const tg = targets[li];
      if (!tg) return;
      const origin: Vec3 = [p1.pos[l.upper][0] + shift[0], p1.pos[l.upper][1] + shift[1], p1.pos[l.upper][2] + shift[2]];
      // arms ride with the root; feet are world points
      const target: Vec3 = l.kind === 'arm' ? [tg[i * 3] + shift[0], tg[i * 3 + 1] + shift[1], tg[i * 3 + 2] + shift[2]] : [tg[i * 3], tg[i * 3 + 1], tg[i * 3 + 2]];
      const turn = aim[li] ? aim[li]![i] : null;
      const hinge0 = qRotate(posed0[i].rot[l.upper], l.hingeUpper);
      const hinge = turn ? qRotate(turn, hinge0) : hinge0;
      const r = solveTwoBone(l, origin, target, hinge, opt.ik);
      if (r.clamped) diag.ik_clamped++;
      const deg = (r.flex * 180) / 3.141592653589793;
      flexMax = Math.max(flexMax, deg);
      flexMin = Math.min(flexMin, deg);
      const pa = info.parent[l.upper];
      setPose(out, i, cols[l.upper], qNormalize(poseFromWorld(info, l.upper, pa >= 0 ? p1.rot[pa] : null, r.upper)));
      setPose(out, i, cols[l.lower], qNormalize(poseFromWorld(info, l.lower, r.upper, r.lower)));
      // hands and feet keep the world orientation they had before the filter
      if (l.end >= 0 && cols[l.end] >= 0) setPose(out, i, cols[l.end], qNormalize(poseFromWorld(info, l.end, r.lower, turn ? qMul(turn, posed0[i].rot[l.end]) : posed0[i].rot[l.end])));
    });
  }
  diag.flex_deg = [flexMax, flexMin];
  // hemisphere continuity for everything that was re-solved
  const nb = out.bones.length;
  for (let k = 0; k < nb; k++) {
    for (let i = 1; i < n; i++) {
      const a = ((i - 1) * nb + k) * 4, b = (i * nb + k) * 4;
      if (out.pose[a] * out.pose[b] + out.pose[a + 1] * out.pose[b + 1] + out.pose[a + 2] * out.pose[b + 2] + out.pose[a + 3] * out.pose[b + 3] < 0) for (let c = 0; c < 4; c++) out.pose[b + c] = -out.pose[b + c];
    }
  }
  return { track: out, effectors, diagnostics: diag };
}

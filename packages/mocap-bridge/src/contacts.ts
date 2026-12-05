/**
 * Stage 4: foot-contact detection and the planted-foot lock.
 *
 * Detection is an ensemble of three independent detectors, two of three decide:
 *   A. height hysteresis        (Schmitt trigger on ankle height above the ground)
 *   B. velocity hysteresis      (Schmitt trigger on ankle speed in the travelling frame)
 *   C. multi-condition kinematic event check: a strike is the forward-most point of the
 *      foot relative to the pelvis along the direction of travel, accepted only when the
 *      foot is also low and no longer descending fast; a lift-off is the rear-most point,
 *      accepted only when the foot is still low. (This follows the description of the
 *      Vancanneyt multi-condition check in ARCHITECTURE Section 4; the paper itself was
 *      not available offline, see STATE.md.)
 * When the clip has no direction of travel detector C abstains and A and B must agree.
 * Short blips are removed, and gaits get the cyclic alternation constraint: one stance per
 * foot per cycle.
 *
 * Lock: inside a contact the ankle is pinned to one point of the travelling frame (so an
 * in-place clip slides the planted foot at exactly minus the travel velocity, and a clip
 * without travel keeps it on exactly one point), the root is moved just enough to keep both
 * pinned feet inside the reach clamp, and both legs are re-solved by 2-bone IK. Slide of a
 * planted foot after the lock is zero to floating-point precision.
 */
import { clamp, exp, qFromTo, qMul, qNormalize, qRotate, qSlerp, vLen, vNormalize, type Quat, type Vec3 } from '@sakugra/contracts';
import { IK_LIMITS, reachInterval, solveTwoBone, type IkLimits, type Limb } from './ik.ts';
import { imod, median, smoothstep } from './math3.ts';
import { boneTail, cloneRigTrack, fkTrack, newRigTrack, poseFromWorld, setPose, trackColumns, type Posed, type RigTrack, type SkelInfo } from './skeleton.ts';

export interface ContactOptions {
  /** Height thresholds for a 0.86 m leg; they scale with the rig's leg length. */
  height_on_m: number;
  height_off_m: number;
  /** Speed thresholds in the travelling frame, m/s for a 0.86 m leg. */
  speed_on: number;
  speed_off: number;
  /**
   * Half-width of the second speed measure: net displacement over this long before and
   * after the tick. Tracker jitter gives a planted foot a large instantaneous speed and a
   * small net displacement, so the detector takes the smaller of the two. 0 = instantaneous
   * speed only.
   */
  speed_window_ms: number;
  min_contact_ms: number;
  min_gap_ms: number;
  /**
   * Two stances of one foot are one stance when the foot stayed low between them and came
   * down where it was (within this distance in the travelling frame, metres for a 0.86 m
   * leg): it never left, the tracker shook. 0 switches the rule off.
   */
  replant_m: number;
  /** Width of the blend from a locked foot back to the captured swing path. */
  blend_ms: number;
  /** Travel velocity of the in-place clip, m/s, or 'estimate' to take it from the stance feet. */
  travel: Vec3 | 'estimate';
  /** One stance per foot per cycle (gaits). 'auto' = on for periodic clips that travel. */
  gait: boolean | 'auto';
  /** Flatten a planted foot (Foot bone) to the ground. */
  flatten_feet: boolean;
  ik: IkLimits;
  stance_width?: { target_m: number; weight: number };
  /**
   * Direction along which the root's translation was never observed (the camera axis of a
   * monocular capture, `SolverDiagnostics.depth_axis`). Along it the planted feet, not the
   * capture, say where the root is. Null or absent = the root is trusted as solved.
   */
  root_depth_axis?: Vec3 | null;
}

export const CONTACT_DEFAULTS: ContactOptions = {
  height_on_m: 0.025,
  height_off_m: 0.05,
  speed_on: 0.35,
  speed_off: 0.7,
  speed_window_ms: 40,
  min_contact_ms: 40,
  min_gap_ms: 40,
  replant_m: 0.05,
  blend_ms: 60,
  travel: 'estimate',
  gait: 'auto',
  flatten_feet: true,
  ik: IK_LIMITS,
};

export interface ContactRun {
  /** 0 = left, 1 = right. */
  foot: number;
  start: number;
  len: number;
}

export interface ContactResult {
  /** contact[foot][tick], foot 0 = left, 1 = right. */
  contact: [Uint8Array, Uint8Array];
  detectors: { height: [Uint8Array, Uint8Array]; speed: [Uint8Array, Uint8Array]; events: [Uint8Array, Uint8Array] | null };
  runs: ContactRun[];
  /** Tick of every strike (start of a stance) per foot. */
  strikes: [number[], number[]];
  lifts: [number[], number[]];
  travel: Vec3;
  gait: boolean;
  alternation_merges: number;
  /** Gaps closed because the foot stayed low and came down where it was. */
  replant_merges: number;
}

interface FootSignals {
  pos: Float64Array[]; // per foot: n * 3 (world, in place)
  restAnkleY: number;
  legScale: number;
}

function legPair(limbs: Limb[]): [Limb, Limb] | null {
  const l = limbs.find((x) => x.id === 'leg_l');
  const r = limbs.find((x) => x.id === 'leg_r');
  return l && r ? [l, r] : null;
}

function anklePos(info: SkelInfo, posed: Posed, l: Limb): Vec3 {
  return l.end >= 0 ? posed.pos[l.end] : boneTail(info, posed, l.lower);
}

function footSignals(info: SkelInfo, legs: [Limb, Limb], track: RigTrack): FootSignals {
  const cols = trackColumns(info, track);
  const pos = [new Float64Array(track.n * 3), new Float64Array(track.n * 3)];
  for (let i = 0; i < track.n; i++) {
    const posed = fkTrack(info, track, cols, i);
    for (let f = 0; f < 2; f++) pos[f].set(anklePos(info, posed, legs[f]), i * 3);
  }
  const rest = fkTrack(info, newRigTrack(track.bones, 1, track.tick_ms, false), cols, 0);
  return { pos, restAnkleY: Math.min(anklePos(info, rest, legs[0])[1], anklePos(info, rest, legs[1])[1]), legScale: (legs[0].l1 + legs[0].l2) / 0.86 };
}

function schmitt(x: Float64Array, on: number, off: number, periodic: boolean): Uint8Array {
  const n = x.length;
  const out = new Uint8Array(n);
  let state = x[0] < 0.5 * (on + off) ? 1 : 0;
  for (let pass = 0; pass < (periodic ? 2 : 1); pass++) {
    for (let i = 0; i < n; i++) {
      if (state === 0 && x[i] < on) state = 1;
      else if (state === 1 && x[i] > off) state = 0;
      out[i] = state;
    }
  }
  return out;
}

/** Runs of 1s; in a periodic signal a run may wrap around the end. */
export function findRuns(c: Uint8Array, periodic: boolean): { start: number; len: number }[] {
  const n = c.length;
  const out: { start: number; len: number }[] = [];
  let all = true;
  for (let i = 0; i < n; i++) if (!c[i]) all = false;
  if (all) return n ? [{ start: 0, len: n }] : [];
  let begin = 0;
  if (periodic) while (c[begin]) begin++; // start scanning on a 0 so no run is split
  let i = 0;
  while (i < n) {
    const k = periodic ? (begin + i) % n : i;
    if (!c[k]) {
      i++;
      continue;
    }
    let len = 0;
    while (i + len < n && c[periodic ? (begin + i + len) % n : i + len]) len++;
    out.push({ start: k, len });
    i += len;
  }
  return out.sort((a, b) => a.start - b.start);
}

function cleanRuns(c: Uint8Array, periodic: boolean, minOn: number, minOff: number): void {
  const n = c.length;
  const inv = new Uint8Array(n);
  // fill short gaps first, then drop short contacts
  for (let i = 0; i < n; i++) inv[i] = c[i] ? 0 : 1;
  for (const r of findRuns(inv, periodic)) if (r.len < minOff && r.len < n) for (let k = 0; k < r.len; k++) c[(r.start + k) % n] = 1;
  for (const r of findRuns(c, periodic)) if (r.len < minOn && r.len < n) for (let k = 0; k < r.len; k++) c[(r.start + k) % n] = 0;
}

/** Stage 4a: the contact ensemble on a dense rig track. */
export function detectContacts(info: SkelInfo, limbs: Limb[], track: RigTrack, o: Partial<ContactOptions> = {}): ContactResult {
  const opt = { ...CONTACT_DEFAULTS, ...o };
  const n = track.n;
  const legs = legPair(limbs);
  const empty = (): Uint8Array => new Uint8Array(n);
  if (!legs) return { contact: [empty(), empty()], detectors: { height: [empty(), empty()], speed: [empty(), empty()], events: null }, runs: [], strikes: [[], []], lifts: [[], []], travel: [0, 0, 0], gait: false, alternation_merges: 0, replant_merges: 0 };
  const sig = footSignals(info, legs, track);
  const dt = track.tick_ms / 1000;
  const per = track.periodic;
  const at = (i: number): number => (per ? imod(i, n) : clamp(i, 0, n - 1));
  const vel = sig.pos.map((p) => {
    const v = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const a = at(i - 1), b = at(i + 1);
      const span = per ? 2 : b - a;
      for (let c = 0; c < 3; c++) v[i * 3 + c] = span > 0 ? (p[b * 3 + c] - p[a * 3 + c]) / (span * dt) : 0;
    }
    return v;
  });
  const height = sig.pos.map((p) => Float64Array.from({ length: n }, (_, i) => p[i * 3 + 1] - sig.restAnkleY));
  const hOn = opt.height_on_m * sig.legScale, hOff = opt.height_off_m * sig.legScale;
  const A: [Uint8Array, Uint8Array] = [schmitt(height[0], hOn, hOff, per), schmitt(height[1], hOn, hOff, per)];

  // travel velocity: the planted foot of an in-place clip moves at minus the travel
  let travel: Vec3;
  if (opt.travel === 'estimate') {
    const vx: number[] = [], vz: number[] = [];
    for (let f = 0; f < 2; f++) {
      for (let i = 0; i < n; i++) {
        if (height[f][i] < hOn && Math.abs(vel[f][i * 3 + 1]) < opt.speed_on * sig.legScale) {
          vx.push(vel[f][i * 3]);
          vz.push(vel[f][i * 3 + 2]);
        }
      }
    }
    travel = vx.length ? [-median(vx), 0, -median(vz)] : [0, 0, 0];
    if (vLen(travel) < 0.05) travel = [0, 0, 0];
  } else travel = [opt.travel[0], opt.travel[1], opt.travel[2]];

  // Speed in the travelling frame. Two low feet that move as one are not two sliding feet,
  // they are root motion the capture did not see, so with the other foot down a foot is
  // also allowed to be still relative to that foot.
  // A second measure of the same speeds: net displacement over a longer baseline. Jitter
  // that survives the low-pass moves a planted foot fast but nowhere, so the smaller of the
  // two is taken. The window looks both ways, so a real strike or lift-off still shows at
  // its own tick in the instantaneous speed.
  const half = Math.round(opt.speed_window_ms / track.tick_ms);
  const wide = sig.pos.map((p) => {
    if (half < 2) return null;
    const v = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const a = at(i - half), b = at(i + half);
      const span = per ? 2 * half : b - a;
      for (let c = 0; c < 3; c++) v[i * 3 + c] = span > 0 ? (p[b * 3 + c] - p[a * 3 + c]) / (span * dt) : 0;
    }
    return v;
  });
  const speed = vel.map((v0, f) =>
    Float64Array.from({ length: n }, (_, i) => {
      let best = Infinity;
      for (const [v, w] of [[v0, vel[1 - f]], [wide[f], wide[1 - f]]] as const) {
        if (!v || !w) continue;
        const own = Math.sqrt((v[i * 3] + travel[0]) ** 2 + v[i * 3 + 1] ** 2 + (v[i * 3 + 2] + travel[2]) ** 2);
        best = Math.min(best, own);
        if (A[1 - f][i] && A[f][i]) best = Math.min(best, Math.sqrt((v[i * 3] - w[i * 3]) ** 2 + (v[i * 3 + 1] - w[i * 3 + 1]) ** 2 + (v[i * 3 + 2] - w[i * 3 + 2]) ** 2));
      }
      return best;
    }),
  );
  const sOn = opt.speed_on * sig.legScale, sOff = opt.speed_off * sig.legScale;
  const Bd: [Uint8Array, Uint8Array] = [schmitt(speed[0], sOn, sOff, per), schmitt(speed[1], sOn, sOff, per)];

  // detector C: multi-condition kinematic events along the direction of travel
  let C: [Uint8Array, Uint8Array] | null = null;
  const tv = vLen(travel);
  if (tv > 0.1) {
    const ax = vNormalize(travel);
    const hips = info.index.Hips ?? 0;
    const cols = trackColumns(info, track);
    const pelvis = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) pelvis.set(fkTrack(info, track, cols, i).pos[hips], i * 3);
    const win = Math.max(2, Math.round(60 / track.tick_ms));
    C = [empty(), empty()];
    for (let f = 0; f < 2; f++) {
      const s = Float64Array.from({ length: n }, (_, i) => (sig.pos[f][i * 3] - pelvis[i * 3]) * ax[0] + (sig.pos[f][i * 3 + 2] - pelvis[i * 3 + 2]) * ax[2]);
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < n; i++) {
        lo = Math.min(lo, s[i]);
        hi = Math.max(hi, s[i]);
      }
      if (hi - lo < 0.1 * (legs[f].l1 + legs[f].l2)) {
        C = null;
        break;
      }
      const events: { tick: number; on: boolean }[] = [];
      for (let i = 0; i < n; i++) {
        if (!per && (i < 1 || i > n - 2)) continue;
        let isMax = true, isMin = true;
        for (let k = 1; k <= win; k++) {
          const a = s[at(i - k)], b = s[at(i + k)];
          if (!(s[i] >= a && s[i] > b)) isMax = false;
          if (!(s[i] <= a && s[i] < b)) isMin = false;
        }
        const low = height[f][i] < 2 * hOff;
        if (isMax && low && vel[f][i * 3 + 1] > -2 * sOff) events.push({ tick: i, on: true });
        else if (isMin && low) events.push({ tick: i, on: false });
      }
      if (events.length === 0) {
        C = null;
        break;
      }
      let state = per ? (events[events.length - 1].on ? 1 : 0) : events[0].on ? 0 : 1;
      let e = 0;
      for (let i = 0; i < n; i++) {
        while (e < events.length && events[e].tick === i) {
          state = events[e].on ? 1 : 0;
          e++;
        }
        C[f][i] = state;
      }
    }
  }

  const contact: [Uint8Array, Uint8Array] = [empty(), empty()];
  for (let f = 0; f < 2; f++) {
    for (let i = 0; i < n; i++) contact[f][i] = C ? (A[f][i] + Bd[f][i] + C[f][i] >= 2 ? 1 : 0) : A[f][i] & Bd[f][i];
    cleanRuns(contact[f], per, Math.max(1, Math.round(opt.min_contact_ms / track.tick_ms)), Math.max(1, Math.round(opt.min_gap_ms / track.tick_ms)));
  }

  // a foot that stayed low and is where it was has not stepped
  let replants = 0;
  if (opt.replant_m > 0) {
    const reach = opt.replant_m * sig.legScale;
    const blind = opt.root_depth_axis ? vNormalize(opt.root_depth_axis) : null;
    /** Did foot f stay low from tick i0 to i1 (walking forward through the track) and end where it began? */
    const stayed = (f: number, i0: number, steps: number): boolean => {
      for (let g = 1; g < steps; g++) if (!A[f][at(i0 + g)]) return false;
      const t = steps * dt;
      const i1 = at(i0 + steps);
      let dx = sig.pos[f][i1 * 3] + travel[0] * t - sig.pos[f][i0 * 3], dz = sig.pos[f][i1 * 3 + 2] + travel[2] * t - sig.pos[f][i0 * 3 + 2];
      if (blind) {
        // along the camera axis a monocular capture did not measure where the foot is
        const along = dx * blind[0] + dz * blind[2];
        dx -= along * blind[0];
        dz -= along * blind[2];
      }
      return Math.sqrt(dx * dx + dz * dz) <= reach;
    };
    for (let f = 0; f < 2; f++) {
      const rs = findRuns(contact[f], per);
      if (rs.length === 0) continue;
      const pairs = per ? (rs.length > 1 ? rs.length : 0) : rs.length - 1;
      for (let k = 0; k < pairs; k++) {
        const a = rs[k], b = rs[(k + 1) % rs.length];
        const last = at(a.start + a.len - 1);
        const steps = per ? imod(b.start - last, n) : b.start - last;
        if (steps < 2 || !stayed(f, last, steps)) continue;
        for (let g = 1; g < steps; g++) contact[f][at(last + g)] = 1;
        replants++;
      }
      if (!per) {
        // the ends of an open capture: low and unmoved since the first tick, or until the last
        const first = rs[0], final = rs[rs.length - 1];
        if (first.start > 0 && A[f][0] && stayed(f, 0, first.start)) {
          for (let i = 0; i < first.start; i++) contact[f][i] = 1;
          replants++;
        }
        const tail = final.start + final.len - 1;
        if (tail < n - 1 && A[f][n - 1] && stayed(f, tail, n - 1 - tail)) {
          for (let i = tail + 1; i < n; i++) contact[f][i] = 1;
          replants++;
        }
      }
    }
  }

  // cyclic alternation: one stance per foot per gait cycle
  const gait = opt.gait === 'auto' ? per && tv > 0.1 : opt.gait;
  let merges = 0;
  if (gait && per) {
    for (let f = 0; f < 2; f++) {
      const rs = findRuns(contact[f], true);
      if (rs.length > 1) {
        // keep the longest stance, bridge everything that is only a short hop away from it
        const keep = rs.reduce((a, b) => (b.len > a.len ? b : a));
        for (const r of rs) {
          if (r === keep) continue;
          for (let k = 0; k < r.len; k++) contact[f][(r.start + k) % n] = 0;
          merges++;
        }
      }
    }
  } else if (gait) {
    // open capture: two strikes of the same foot with no strike of the other in between are one stance
    for (let f = 0; f < 2; f++) {
      const mine = findRuns(contact[f], false);
      const other = findRuns(contact[1 - f], false).map((r) => r.start);
      for (let k = 0; k + 1 < mine.length; k++) {
        const a = mine[k].start, b = mine[k + 1].start;
        if (!other.some((t) => t > a && t <= b)) {
          for (let i = mine[k].start + mine[k].len; i < b; i++) contact[f][i] = 1;
          merges++;
        }
      }
    }
  }

  const runs: ContactRun[] = [];
  const strikes: [number[], number[]] = [[], []];
  const lifts: [number[], number[]] = [[], []];
  for (let f = 0; f < 2; f++) {
    for (const r of findRuns(contact[f], per)) {
      runs.push({ foot: f, start: r.start, len: r.len });
      if (r.len < n) {
        if (per || r.start > 0) strikes[f].push(r.start);
        if (per || r.start + r.len < n) lifts[f].push((r.start + r.len) % n);
      }
    }
  }
  return { contact, detectors: { height: A, speed: Bd, events: C }, runs, strikes, lifts, travel, gait, alternation_merges: merges, replant_merges: replants };
}

export interface FootLock {
  foot: number;
  start: number;
  len: number;
  /** Pinned ankle position in the travelling frame at the run's first tick, metres. */
  anchor: Vec3;
}

export interface LockDiagnostics {
  runs: number;
  /** Largest planted-foot slide in the travelling frame, metres, before and after the lock. */
  slide_before_m: number;
  slide_after_m: number;
  /** Ticks where a pinned foot could not be reached even after moving the root. */
  unreachable_ticks: number;
  max_root_shift_m: number;
  /** Largest root translation taken from the planted feet along `root_depth_axis`, metres. */
  root_from_contacts_m: number;
}

/** In-place target of a locked ankle `tau` ticks into its run. */
export function lockTarget(lock: FootLock, tau: number, travel: Vec3, tick_ms: number): Vec3 {
  const t = (tau * tick_ms) / 1000;
  return [lock.anchor[0] - travel[0] * t, lock.anchor[1], lock.anchor[2] - travel[2] * t];
}

/** Largest slide of any planted foot in the travelling frame, metres. */
export function measureFootSlide(info: SkelInfo, limbs: Limb[], track: RigTrack, contacts: ContactResult): number {
  const legs = legPair(limbs);
  if (!legs) return 0;
  const sig = footSignals(info, legs, track);
  const dt = track.tick_ms / 1000;
  let worst = 0;
  for (const r of contacts.runs) {
    const p = sig.pos[r.foot];
    const a = r.start;
    for (let k = 1; k < r.len; k++) {
      const i = (a + k) % track.n;
      const dx = p[i * 3] + contacts.travel[0] * k * dt - p[a * 3];
      const dy = p[i * 3 + 1] - p[a * 3 + 1];
      const dz = p[i * 3 + 2] + contacts.travel[2] * k * dt - p[a * 3 + 2];
      worst = Math.max(worst, Math.sqrt(dx * dx + dy * dy + dz * dz));
    }
  }
  return worst;
}

/** Move `root` by the least shift that brings both hip joints within `dmax` of their targets. */
export function reachShift(hip: Vec3[], target: Vec3[], dmax: number[]): { shift: Vec3; ok: boolean } {
  const s: Vec3 = [0, 0, 0];
  let ok = false;
  for (let it = 0; it < 24 && !ok; it++) {
    ok = true;
    for (let f = 0; f < hip.length; f++) {
      const v: Vec3 = [hip[f][0] + s[0] - target[f][0], hip[f][1] + s[1] - target[f][1], hip[f][2] + s[2] - target[f][2]];
      const d = vLen(v);
      if (d > dmax[f] + 1e-12) {
        const k = 1 - dmax[f] / d;
        s[0] -= v[0] * k;
        s[1] -= v[1] * k;
        s[2] -= v[2] * k;
        ok = false;
      }
    }
  }
  return { shift: s, ok };
}

/**
 * Stage 4b: pin planted ankles, keep them reachable, re-solve both legs by IK on every tick.
 * `targetsOverride` lets stage 5 hand in already filtered ankle paths.
 */
export function lockFeet(info: SkelInfo, limbs: Limb[], track: RigTrack, contacts: ContactResult, o: Partial<ContactOptions> = {}): { track: RigTrack; locks: FootLock[]; targets: [Float64Array, Float64Array]; diagnostics: LockDiagnostics } {
  const opt = { ...CONTACT_DEFAULTS, ...o };
  const legs = legPair(limbs);
  const out = cloneRigTrack(track);
  const n = track.n;
  if (!legs) return { track: out, locks: [], targets: [new Float64Array(0), new Float64Array(0)], diagnostics: { runs: 0, slide_before_m: 0, slide_after_m: 0, unreachable_ticks: 0, max_root_shift_m: 0, root_from_contacts_m: 0 } };
  const sig = footSignals(info, legs, track);
  const dt = track.tick_ms / 1000;
  const travel = contacts.travel;
  const per = track.periodic;
  const targets: [Float64Array, Float64Array] = [sig.pos[0].slice(), sig.pos[1].slice()];
  // authored stance width: one affine map of world x, so a planted foot stays planted
  const sw = opt.stance_width;
  if (sw && sw.weight > 0) {
    let mx = 0;
    for (let i = 0; i < n; i++) mx += track.root[i * 3];
    mx /= n;
    const w = clamp(sw.weight, 0, 1);
    for (let f = 0; f < 2; f++) for (let i = 0; i < n; i++) targets[f][i * 3] = (1 - w) * targets[f][i * 3] + w * (mx + (f === 0 ? 0.5 : -0.5) * sw.target_m);
  }
  const blendN = Math.max(1, Math.round(opt.blend_ms / track.tick_ms));
  const locks: FootLock[] = [];
  const locked: [Uint8Array, Uint8Array] = [new Uint8Array(n), new Uint8Array(n)];
  for (const r of contacts.runs) {
    const src = targets[r.foot];
    const a = r.start;
    let ax = 0, az = 0;
    for (let k = 0; k < r.len; k++) {
      const i = (a + k) % n;
      ax += src[i * 3] + travel[0] * k * dt;
      az += src[i * 3 + 2] + travel[2] * k * dt;
    }
    locks.push({ foot: r.foot, start: a, len: r.len, anchor: [ax / r.len, sig.restAnkleY, az / r.len] });
  }
  // offsets: exact inside a run, eased out over the blend window on both sides
  const buildOffsets = (): { offset: [Float64Array, Float64Array]; weight: [Float64Array, Float64Array] } => {
    const offset: [Float64Array, Float64Array] = [new Float64Array(n * 3), new Float64Array(n * 3)];
    const weight: [Float64Array, Float64Array] = [new Float64Array(n), new Float64Array(n)];
    for (const lock of locks) {
      const src = targets[lock.foot];
      const off = offset[lock.foot];
      const e = (tau: number): Vec3 => {
        const i = (lock.start + tau) % n;
        const t = lockTarget(lock, tau, travel, track.tick_ms);
        return [t[0] - src[i * 3], t[1] - src[i * 3 + 1], t[2] - src[i * 3 + 2]];
      };
      if (lock.len >= n) continue;
      const eIn = e(0), eOut = e(lock.len - 1);
      for (let j = 1; j <= blendN; j++) {
        const w = 1 - smoothstep(j / (blendN + 1));
        for (const [idx, ev] of [[lock.start - j, eIn], [lock.start + lock.len - 1 + j, eOut]] as const) {
          if (!per && (idx < 0 || idx >= n)) continue;
          const i = imod(idx, n);
          if (locked[lock.foot][i]) continue;
          for (let c = 0; c < 3; c++) off[i * 3 + c] += ev[c] * w;
          weight[lock.foot][i] += w;
        }
      }
    }
    // inside a run the offset is exact, whatever blend tails of other runs reach into it
    for (const lock of locks) {
      const src = targets[lock.foot];
      for (let k = 0; k < lock.len; k++) {
        const i = (lock.start + k) % n;
        const t = lockTarget(lock, k, travel, track.tick_ms);
        offset[lock.foot][i * 3] = t[0] - src[i * 3];
        offset[lock.foot][i * 3 + 1] = t[1] - src[i * 3 + 1];
        offset[lock.foot][i * 3 + 2] = t[2] - src[i * 3 + 2];
        weight[lock.foot][i] = 1;
      }
    }
    return { offset, weight };
  };
  for (const lock of locks) for (let k = 0; k < lock.len; k++) locked[lock.foot][(lock.start + k) % n] = 1;

  // Root from contacts: along the axis the capture could not see, the body follows its
  // planted feet (both feet drifting together is the root moving, not the floor).
  let rootFromContacts = 0;
  const axis = opt.root_depth_axis ? vNormalize([opt.root_depth_axis[0], 0, opt.root_depth_axis[2]], [0, 0, 0]) : null;
  if (axis && vLen(axis) > 0.5 && locks.length) {
    const pre = buildOffsets();
    const s = new Float64Array(n);
    const have = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      let num = 0, den = 0;
      for (let f = 0; f < 2; f++) {
        num += pre.offset[f][i * 3] * axis[0] + pre.offset[f][i * 3 + 2] * axis[2];
        den += pre.weight[f][i];
      }
      if (den > 1e-6) {
        s[i] = num / den;
        have[i] = 1;
      }
    }
    // ticks with no foot down take the shift of their neighbours
    const idx: number[] = [];
    for (let i = 0; i < n; i++) if (have[i]) idx.push(i);
    for (let i = 0; i < n && idx.length; i++) {
      if (have[i]) continue;
      let a = -1, b = -1;
      for (const k of idx) {
        if (k < i) a = k;
        else if (b < 0) b = k;
      }
      if (per) {
        if (a < 0) a = idx[idx.length - 1] - n;
        if (b < 0) b = idx[0] + n;
      }
      if (a === -1 && !per) s[i] = s[b];
      else if (b < 0) s[i] = s[a];
      else s[i] = s[imod(a, n)] + ((s[imod(b, n)] - s[imod(a, n)]) * (i - a)) / (b - a);
    }
    // smoothed, so the root takes the drift and not the foot's tick-to-tick solver noise
    const sg = Math.max(1, Math.round(50 / track.tick_ms));
    const sm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0, wsum = 0;
      for (let k = -3 * sg; k <= 3 * sg; k++) {
        const j = per ? imod(i + k, n) : i + k;
        if (j < 0 || j >= n) continue;
        const w = exp(-0.5 * (k / sg) ** 2);
        acc += w * s[j];
        wsum += w;
      }
      sm[i] = acc / wsum;
    }
    for (let i = 0; i < n; i++) {
      rootFromContacts = Math.max(rootFromContacts, Math.abs(sm[i]));
      for (const c of [0, 2]) {
        out.root[i * 3 + c] += sm[i] * axis[c];
        for (let f = 0; f < 2; f++) targets[f][i * 3 + c] += sm[i] * axis[c];
      }
    }
  }
  const { offset } = buildOffsets();
  for (let f = 0; f < 2; f++) for (let k = 0; k < n * 3; k++) targets[f][k] += offset[f][k];

  const res = solveLegs(info, legs, out, targets, opt.ik, opt.flatten_feet ? { locks, per } : null);
  const before = measureFootSlide(info, limbs, track, contacts);
  const after = measureFootSlide(info, limbs, out, contacts);
  return { track: out, locks, targets, diagnostics: { runs: locks.length, slide_before_m: before, slide_after_m: after, unreachable_ticks: res.unreachable, max_root_shift_m: res.maxShift, root_from_contacts_m: rootFromContacts } };
}

/**
 * Re-pose both legs of `track` (in place) so the ankles sit on `targets`, moving the root
 * by the least shift that keeps both targets inside the reach clamp.
 */
export function solveLegs(
  info: SkelInfo,
  legs: [Limb, Limb],
  track: RigTrack,
  targets: [Float64Array, Float64Array],
  ik: IkLimits,
  flatten: { locks: FootLock[]; per: boolean } | null,
  rootFree = true,
): { unreachable: number; maxShift: number } {
  const cols = trackColumns(info, track);
  const n = track.n;
  const dmax = legs.map((l) => reachInterval(l.l1, l.l2, ik)[1]);
  let unreachable = 0, maxShift = 0;
  // flat-foot orientation per lock: rest orientation turned to the foot's heading mid-stance
  const flat: (Quat | null)[][] = [new Array(n).fill(null), new Array(n).fill(null)];
  if (flatten) {
    for (const lock of flatten.locks) {
      const l = legs[lock.foot];
      if (l.end < 0) continue;
      const mid = (lock.start + (lock.len >> 1)) % n;
      const posed = fkTrack(info, track, cols, mid);
      const fNow = qRotate(posed.rot[l.end], [0, 1, 0]);
      const fRest = qRotate(info.restWorldRot[l.end], [0, 1, 0]);
      const hNow = vNormalize([fNow[0], 0, fNow[2]], [0, 0, 1]);
      const hRest = vNormalize([fRest[0], 0, fRest[2]], [0, 0, 1]);
      const q = qNormalize(qMul(qFromTo(hRest, hNow), info.restWorldRot[l.end]));
      for (let k = 0; k < lock.len; k++) flat[lock.foot][(lock.start + k) % n] = q;
    }
  }
  const blendN = 12;
  for (let i = 0; i < n; i++) {
    const posed = fkTrack(info, track, cols, i);
    const hip = legs.map((l) => posed.pos[l.upper]);
    const tg = legs.map((_, f) => [targets[f][i * 3], targets[f][i * 3 + 1], targets[f][i * 3 + 2]] as Vec3);
    if (rootFree) {
      const rs = reachShift(hip, tg, dmax);
      if (!rs.ok) unreachable++;
      maxShift = Math.max(maxShift, vLen(rs.shift));
      for (let c = 0; c < 3; c++) track.root[i * 3 + c] += rs.shift[c];
      for (let f = 0; f < 2; f++) hip[f] = [hip[f][0] + rs.shift[0], hip[f][1] + rs.shift[1], hip[f][2] + rs.shift[2]];
    }
    for (let f = 0; f < 2; f++) {
      const l = legs[f];
      const hingeNow = qRotate(posed.rot[l.upper], l.hingeUpper);
      const r = solveTwoBone(l, hip[f], tg[f], hingeNow, ik);
      if (!rootFree && r.clamped) unreachable++;
      const pa = info.parent[l.upper];
      setPose(track, i, cols[l.upper], qNormalize(poseFromWorld(info, l.upper, pa >= 0 ? posed.rot[pa] : null, r.upper)));
      setPose(track, i, cols[l.lower], qNormalize(poseFromWorld(info, l.lower, r.upper, r.lower)));
      if (l.end >= 0 && cols[l.end] >= 0) {
        // keep the foot's world orientation; a planted foot is flat, eased in and out
        let want = posed.rot[l.end];
        if (flatten) {
          const fl = flat[f];
          if (fl[i]) want = fl[i]!;
          else {
            for (let j = 1; j <= blendN; j++) {
              const a = flatten.per ? imod(i - j, n) : i - j, b = flatten.per ? imod(i + j, n) : i + j;
              const q = (a >= 0 && a < n && fl[a]) || (b >= 0 && b < n && fl[b]) || null;
              if (q) {
                want = qSlerp(q, want, smoothstep(j / (blendN + 1)));
                break;
              }
            }
          }
        }
        setPose(track, i, cols[l.end], qNormalize(poseFromWorld(info, l.end, r.lower, want)));
      }
    }
  }
  return { unreachable, maxShift };
}

/**
 * Cut one gait cycle out of an open capture and close it into a loop: ticks
 * [start, start + n) with the end-to-start mismatch spread evenly over the cycle.
 */
export function extractCycle(track: RigTrack, start: number, n: number): RigTrack {
  if (start < 0 || n < 2 || start + n > track.n) throw new Error(`extractCycle: [${start}, ${start + n}) does not fit ${track.n} ticks`);
  const nb = track.bones.length;
  const out = newRigTrack(track.bones, n, track.tick_ms, true);
  const end = Math.min(track.n - 1, start + n);
  const q = (i: number, k: number): Quat => {
    const o = (i * nb + k) * 4;
    return [track.pose[o], track.pose[o + 1], track.pose[o + 2], track.pose[o + 3]];
  };
  for (let k = 0; k < nb; k++) {
    const q0 = q(start, k);
    let q1 = q(end, k);
    if (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < 0) q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
    // q0^-1 q1 is the mismatch; half of it is taken off each end
    const mis = qMul([-q0[0], -q0[1], -q0[2], q0[3]], q1);
    for (let i = 0; i < n; i++) {
      const u = i / n - 0.5;
      const corr = qSlerp([0, 0, 0, 1], [-mis[0], -mis[1], -mis[2], mis[3]], u >= 0 ? u : 0);
      const corrNeg = qSlerp([0, 0, 0, 1], mis, u < 0 ? -u : 0);
      setPose(out, i, k, qNormalize(qMul(q(start + i, k), u >= 0 ? corr : corrNeg)));
    }
  }
  for (let c = 0; c < 3; c++) {
    const mis = track.root[end * 3 + c] - track.root[start * 3 + c];
    for (let i = 0; i < n; i++) out.root[i * 3 + c] = track.root[(start + i) * 3 + c] - (i / n - 0.5) * mis;
  }
  return out;
}

/** Pick the gait cycle nearest the middle of an open capture: [strike, next strike of the same foot). */
export function chooseCycle(contacts: ContactResult, nTicks: number): { start: number; n: number; foot: number } | null {
  let best: { start: number; n: number; foot: number } | null = null;
  let bestD = Infinity;
  for (let f = 0; f < 2; f++) {
    const s = contacts.strikes[f];
    for (let k = 0; k + 1 < s.length; k++) {
      let len = s[k + 1] - s[k];
      if (len % 2 === 1) len -= 1; // an even tick count keeps T/2 on the tick grid
      if (len < 8 || s[k] + len >= nTicks) continue;
      const dMid = Math.abs(s[k] + len / 2 - nTicks / 2);
      if (dMid < bestD) {
        bestD = dMid;
        best = { start: s[k], n: len, foot: f };
      }
    }
  }
  return best;
}

export interface GaitCycleOptions {
  /** Below this travel speed (m/s) a capture is not treated as a gait. */
  min_speed: number;
  min_period_ms: number;
  max_period_ms: number;
  /** How far the period may be refined away from the strike-to-strike estimate (share of it). */
  search: number;
}

export const GAIT_CYCLE_DEFAULTS: GaitCycleOptions = { min_speed: 0.25, min_period_ms: 300, max_period_ms: 2500, search: 0.15 };

/**
 * Pick one gait cycle out of an open capture, or null when the capture is not a gait
 * (too slow, no repeated strikes, feet that do not alternate).
 *
 * The period is first taken from the strikes (median same-foot interval), then refined on
 * the whole capture: the lag at which both ankles, seen from the pelvis, repeat best. One
 * jittery strike therefore cannot make the loop a few ticks short or long. The cycle starts
 * at the strike that puts it nearest the middle of the capture and has an even tick count,
 * so T/2 is on the tick grid.
 */
export function chooseGaitCycle(info: SkelInfo, limbs: Limb[], track: RigTrack, contacts: ContactResult, o: Partial<GaitCycleOptions> = {}): { start: number; n: number; foot: number; strike_period_ticks: number } | null {
  const opt = { ...GAIT_CYCLE_DEFAULTS, ...o };
  const legs = legPair(limbs);
  if (!legs || vLen(contacts.travel) < opt.min_speed) return null;
  const lo = opt.min_period_ms / track.tick_ms, hi = opt.max_period_ms / track.tick_ms;
  const intervals: number[] = [];
  for (let f = 0; f < 2; f++) {
    const s = contacts.strikes[f];
    for (let k = 0; k + 1 < s.length; k++) {
      const len = s[k + 1] - s[k];
      // a real cycle has a strike of the other foot inside it
      if (len >= lo && len <= hi && contacts.strikes[1 - f].some((t) => t > s[k] && t < s[k + 1])) intervals.push(len);
    }
  }
  if (intervals.length === 0) return null;
  const guess = median(intervals);
  // ankles relative to the pelvis: free of travel, periodic in a gait
  const n = track.n;
  const cols = trackColumns(info, track);
  const hips = info.index.Hips ?? 0;
  const rel = new Float64Array(n * 6);
  for (let i = 0; i < n; i++) {
    const posed = fkTrack(info, track, cols, i);
    for (let f = 0; f < 2; f++) {
      const a = anklePos(info, posed, legs[f]);
      for (let c = 0; c < 3; c++) rel[i * 6 + f * 3 + c] = a[c] - posed.pos[hips][c];
    }
  }
  let best = -1, bestD = Infinity;
  const from = Math.max(8, Math.ceil(guess * (1 - opt.search))), to = Math.min(n - 2, Math.floor(guess * (1 + opt.search)));
  for (let L = from + (from % 2); L <= to; L += 2) {
    let d = 0;
    for (let i = 0; i + L < n; i++) for (let c = 0; c < 6; c++) d += (rel[(i + L) * 6 + c] - rel[i * 6 + c]) ** 2;
    d /= n - L;
    if (d < bestD - 1e-15 || (Math.abs(d - bestD) <= 1e-15 && Math.abs(L - guess) < Math.abs(best - guess))) {
      bestD = d;
      best = L;
    }
  }
  if (best < 0) return null;
  let pick: { start: number; n: number; foot: number; strike_period_ticks: number } | null = null;
  let pickD = Infinity;
  for (let f = 0; f < 2; f++) {
    for (const s of contacts.strikes[f]) {
      if (s + best >= n) continue;
      const dMid = Math.abs(s + best / 2 - n / 2);
      if (dMid < pickD) {
        pickD = dMid;
        pick = { start: s, n: best, foot: f, strike_period_ticks: guess };
      }
    }
  }
  return pick;
}

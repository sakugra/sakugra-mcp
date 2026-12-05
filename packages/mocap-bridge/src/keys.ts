/**
 * Stage 6: dynamic-programming key-pose selection.
 *
 * A sprite animation is 4 to 8 held poses, so the poses must read as different pictures from
 * every one of the 8 game directions. The picker measures that directly: every candidate
 * tick is drawn as a coarse silhouette (bones as thick lines on the sprite's own texel grid,
 * through the contracts camera) in all 8 directions, and the distance between two ticks is
 * the number of texels that differ in the direction where they differ LEAST. The keys are
 * then the K ticks that maximise the smallest distance between consecutive keys (a maximin
 * path, solved exactly by dynamic programming), among which the most evenly spread set is
 * taken (largest sum of square roots of the distances, a second exact DP).
 *
 * Hard pins are always keys: contact strikes, the first and last tick of a one-shot, the
 * anticipation and follow-through extrema, and the tick of peak weapon speed, which is also
 * flagged `smear`. Gaits are solved on the half cycle and mirrored, so key k and key
 * k + K/2 are exactly T/2 apart.
 */
import { cameraBasis, projectPoint, standardCamera, type Vec3 } from '@sakugra/contracts';
import type { ContactResult } from './contacts.ts';
import { hyp, imod } from './math3.ts';
import { boneTail, fkTrack, trackColumns, type Posed, type RigTrack, type SkelInfo } from './skeleton.ts';

export interface SilhouetteOptions {
  cell: [number, number];
  metres_per_texel: number;
  /** Line radius per bone, metres (`default` for bones not listed). */
  radius_m: Record<string, number>;
  /** Extra rigid segments, e.g. a weapon: end points in the local frame of `bone`. */
  segments: { bone: string; a: Vec3; b: Vec3; radius_m: number }[];
}

export const SILHOUETTE_RADII: Record<string, number> = { default: 0.045, Head: 0.1, Hips: 0.09, Spine: 0.09, Chest: 0.1, UpperChest: 0.1, Neck: 0.04 };

/** Bit masks of the coarse silhouette: one Uint32Array of 8 * words per tick (direction-major). */
export interface Silhouettes {
  words: number;
  ticks: number[];
  masks: Uint32Array[];
}

function stampDisc(mask: Uint32Array, off: number, W: number, H: number, cx: number, cy: number, r: number): void {
  const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(W - 1, Math.ceil(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(H - 1, Math.ceil(cy + r));
  const r2 = r * r;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
      if (dx * dx + dy * dy <= r2) {
        const bit = y * W + x;
        mask[off + (bit >>> 5)] |= 1 << (bit & 31);
      }
    }
  }
}

/** Draw the silhouettes of the given ticks in all 8 directions. */
export function silhouettes(info: SkelInfo, track: RigTrack, ticks: number[], o: SilhouetteOptions): Silhouettes {
  const [W, H] = o.cell;
  const cam = standardCamera(W, H, o.metres_per_texel);
  const bases = Array.from({ length: 8 }, (_, d) => cameraBasis(cam, d));
  const words = Math.ceil((W * H) / 32);
  const cols = trackColumns(info, track);
  const rad = (name: string): number => (o.radius_m[name] ?? o.radius_m.default ?? 0.045) / o.metres_per_texel;
  const a2 = [0, 0, 0], b2 = [0, 0, 0];
  const masks = ticks.map((t) => {
    const m = new Uint32Array(8 * words);
    const p = fkTrack(info, track, cols, t);
    const segs: { a: Vec3; b: Vec3; r: number }[] = [];
    for (let b = 0; b < info.n; b++) if (info.length[b] > 1e-9) segs.push({ a: p.pos[b], b: boneTail(info, p, b), r: Math.max(0.6, rad(info.names[b])) });
    for (const s of o.segments) {
      const b = info.index[s.bone];
      if (b === undefined) continue;
      segs.push({ a: localPoint(p, b, s.a), b: localPoint(p, b, s.b), r: Math.max(0.6, s.radius_m / o.metres_per_texel) });
    }
    for (let d = 0; d < 8; d++) {
      for (const s of segs) {
        projectPoint(cam, bases[d], s.a, a2);
        projectPoint(cam, bases[d], s.b, b2);
        const len = hyp(b2[0] - a2[0], b2[1] - a2[1]);
        const steps = Math.max(1, Math.ceil(len * 2));
        for (let k = 0; k <= steps; k++) stampDisc(m, d * words, W, H, a2[0] + ((b2[0] - a2[0]) * k) / steps, a2[1] + ((b2[1] - a2[1]) * k) / steps, s.r);
      }
    }
    return m;
  });
  return { words, ticks: ticks.slice(), masks };
}

function localPoint(p: Posed, bone: number, local: Vec3): Vec3 {
  const q = p.rot[bone];
  // qRotate inline (no import cycle with detMath needed here)
  const [x, y, z, w] = q;
  const [vx, vy, vz] = local;
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  return [p.pos[bone][0] + vx + w * tx + (y * tz - z * ty), p.pos[bone][1] + vy + w * ty + (z * tx - x * tz), p.pos[bone][2] + vz + w * tz + (x * ty - y * tx)];
}

function popcount(v: number): number {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** Texels that differ between two silhouettes, per direction. */
export function texelChange(s: Silhouettes, i: number, j: number): number[] {
  const out: number[] = [];
  const a = s.masks[i], b = s.masks[j];
  for (let d = 0; d < 8; d++) {
    let c = 0;
    for (let w = d * s.words; w < (d + 1) * s.words; w++) c += popcount(a[w] ^ b[w]);
    out.push(c);
  }
  return out;
}

/** Symmetric matrix of the distance used by the picker: the smallest change over the 8 directions. */
export function distinctnessMatrix(s: Silhouettes): Float64Array {
  const n = s.masks.length;
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let best = Infinity;
      for (let d = 0; d < 8 && best > 0; d++) {
        let c = 0;
        const a = s.masks[i], b = s.masks[j];
        for (let w = d * s.words; w < (d + 1) * s.words; w++) c += popcount(a[w] ^ b[w]);
        if (c < best) best = c;
      }
      D[i * n + j] = best;
      D[j * n + i] = best;
    }
  }
  return D;
}

export interface MaximinProblem {
  /** Number of candidates; candidate c stands for position `pos[c]` (strictly increasing). */
  pos: number[];
  /**
   * Distance between candidates a and b. `cross` is true when exactly one of the two lies
   * past the wrap of a closed loop (a mirrored gait then compares against the partner pose).
   */
  dist: (a: number, b: number, cross: boolean) => number;
  /** Candidates that must be chosen. */
  pins: number[];
  keys: number;
  /** Smallest allowed position gap between consecutive keys. */
  min_gap: number;
  /** Positions wrap with this period (closed loop) or null (open path: first and last candidate are pinned). */
  period: number | null;
}

export interface MaximinResult {
  chosen: number[];
  /** The smallest distance between consecutive chosen keys. */
  min: number;
  /** Sum of square roots of the consecutive distances (the evenness tie-break). */
  spread: number;
}

/**
 * Exact maximin key selection. Phase 1 finds the largest achievable smallest distance M;
 * phase 2 finds, among all selections whose every distance is at least M, the one with the
 * largest sum of sqrt(distance). Returns null when no selection satisfies pins and gaps.
 */
export function solveMaximin(p: MaximinProblem): MaximinResult | null {
  const n = p.pos.length;
  const K = p.keys;
  if (K < 2 || K > n) return null;
  const isPin = new Uint8Array(n);
  for (const c of p.pins) isPin[c] = 1;
  const starts: number[] = [];
  if (p.period === null) starts.push(0);
  else {
    const first = p.pins.length ? Math.min(...p.pins) : -1;
    if (first >= 0) starts.push(first);
    else for (let c = 0; c < n; c++) starts.push(c);
  }
  let best: MaximinResult | null = null;
  for (const s of starts) {
    // candidates in path order from s; for a loop the path returns to s after one period
    const order: number[] = [];
    for (let k = 0; k < n; k++) {
      const c = p.period === null ? k : (s + k) % n;
      order.push(c);
    }
    const P = (k: number): number => (p.period !== null && order[k] < s ? p.pos[order[k]] + p.period : p.pos[order[k]]);
    const m = order.length;
    const pin = order.map((c) => isPin[c]);
    const pre = new Int32Array(m + 1);
    for (let k = 0; k < m; k++) pre[k + 1] = pre[k] + pin[k];
    const between = (a: number, b: number): number => (b > a + 1 ? pre[b] - pre[a + 1] : 0);
    const wrapped = (k: number): boolean => k >= m || (p.period !== null && order[k] < s);
    const dd = (a: number, b: number): number => p.dist(order[a], order[b >= m ? 0 : b], wrapped(a) !== wrapped(b));
    const endGap = p.period !== null ? (a: number): number => p.pos[s] + p.period! - P(a) : null;
    const lastIdx = m - 1;
    const run = (floor: number, additive: boolean): { value: number; chosen: number[] } | null => {
      // f[k][j]: best value with k + 1 keys, the last at order index j
      const NEG = -Infinity;
      let prev = new Float64Array(m).fill(NEG);
      prev[0] = additive ? 0 : Infinity;
      const back: Int32Array[] = [];
      for (let k = 1; k < K; k++) {
        const cur = new Float64Array(m).fill(NEG);
        const bk = new Int32Array(m).fill(-1);
        for (let j = k; j < m; j++) {
          for (let i = k - 1; i < j; i++) {
            if (prev[i] === NEG) continue;
            if (between(i, j) > 0) continue;
            if (P(j) - P(i) < p.min_gap) continue;
            const d = dd(i, j);
            if (d < floor) continue;
            const v = additive ? prev[i] + Math.sqrt(d) : Math.min(prev[i], d);
            if (v > cur[j]) {
              cur[j] = v;
              bk[j] = i;
            }
          }
        }
        back.push(bk);
        prev = cur;
      }
      let bestV = NEG, bestJ = -1;
      for (let j = K - 1; j < m; j++) {
        if (prev[j] === NEG) continue;
        if (pre[m] - pre[j + 1] > 0) continue; // a pin after the last key
        let v = prev[j];
        if (p.period === null) {
          if (j !== lastIdx) continue;
        } else {
          if (endGap!(j) < p.min_gap) continue;
          const d = dd(j, m);
          if (d < floor) continue;
          v = additive ? v + Math.sqrt(d) : Math.min(v, d);
        }
        if (v > bestV) {
          bestV = v;
          bestJ = j;
        }
      }
      if (bestJ < 0) return null;
      const chosen: number[] = [];
      let j = bestJ;
      for (let k = K - 1; k >= 1; k--) {
        chosen.push(order[j]);
        j = back[k - 1][j];
      }
      chosen.push(order[0]);
      chosen.reverse();
      return { value: bestV, chosen };
    };
    const a = run(-Infinity, false);
    if (!a) continue;
    const b = run(a.value, true) ?? { value: 0, chosen: a.chosen };
    if (!best || a.value > best.min || (a.value === best.min && b.value > best.spread)) best = { chosen: b.chosen, min: a.value, spread: b.value };
  }
  if (best) best.chosen = best.chosen.slice().sort((x, y) => x - y);
  return best;
}

export interface KeyPickOptions {
  /** Number of keys, or 'auto': the most keys in 4..8 whose smallest change is still >= `n_min`. */
  keys: number | 'auto';
  n_min: number;
  /** Gaits only: solve the half cycle and mirror it (exact T/2 symmetry). 'auto' = on for gaits. */
  symmetry: boolean | 'auto';
  min_gap_ms: number;
  /** Candidate spacing, ms (pins are always candidates). */
  candidate_ms: number;
  silhouette: SilhouetteOptions;
  /** Point whose speed marks the action: bone-local point, or null = fastest wrist or ankle. */
  action_point: { bone: string; local: Vec3 } | null;
  /** A peak slower than this is not flagged `smear`, m/s. */
  smear_speed: number;
  /**
   * May a mirrored gait cycle carry a smear? Off by default: a walk has no strike to smear,
   * and tracker noise on a long weapon easily reaches `smear_speed` at the tip.
   */
  smear_in_gait: boolean;
  /** Extra ticks that must be keys (Curve Lab pins). */
  extra_pins: number[];
  /**
   * Ticks that must not be picked freely (a pin still wins). The renderer is the judge of
   * things the coarse silhouette cannot see, e.g. a key where the body hides the whole
   * weapon from one direction; the caller lists such ticks here and derives again.
   */
  exclude_ticks: number[];
}

export const KEY_PICK_DEFAULTS: KeyPickOptions = {
  keys: 'auto',
  n_min: 12,
  symmetry: 'auto',
  min_gap_ms: 20,
  candidate_ms: 10,
  silhouette: { cell: [96, 96], metres_per_texel: 0.026, radius_m: SILHOUETTE_RADII, segments: [] },
  action_point: null,
  smear_speed: 6,
  smear_in_gait: false,
  extra_pins: [],
  exclude_ticks: [],
};

export interface PickedKey {
  tick: number;
  pinned: boolean;
  /** Why the tick is pinned ('' when it was chosen freely). */
  reason: string;
  flags: { contact_l: boolean; contact_r: boolean; hit: boolean; smear: boolean };
  /** Set on a key the Curve Lab moved by hand. */
  moved?: true;
}

export interface KeyPickResult {
  keys: PickedKey[];
  /** Smallest silhouette change between consecutive keys over the 8 directions, texels. */
  min_change: number;
  /** Silhouette change per consecutive key pair and direction: change[pair][dir]. */
  change: number[][];
  symmetric: boolean;
  /** Peak speed of the action point, m/s, and its tick. */
  peak_speed: number;
  peak_tick: number;
  pins: { tick: number; reason: string }[];
  /** Pins that lay closer than the minimum gap to a pin of higher priority. */
  dropped_pins: { tick: number; reason: string }[];
  /** Maximin value reached for every K that was tried. */
  tried: { keys: number; min_change: number }[];
}

/** Speed of an n*3 path, m/s per tick (central differences). */
export function pathSpeed(path: Float64Array, tick_ms: number, periodic: boolean): Float64Array {
  const n = path.length / 3;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const a = periodic ? imod(i - 1, n) : Math.max(0, i - 1), b = periodic ? imod(i + 1, n) : Math.min(n - 1, i + 1);
    const span = periodic ? 2 : b - a;
    if (span <= 0) continue;
    out[i] = hyp(path[b * 3] - path[a * 3], path[b * 3 + 1] - path[a * 3 + 1], path[b * 3 + 2] - path[a * 3 + 2]) / ((span * tick_ms) / 1000);
  }
  return out;
}

function actionPath(info: SkelInfo, track: RigTrack, point: { bone: string; local: Vec3 } | null): Float64Array {
  const cols = trackColumns(info, track);
  const n = track.n;
  const named = point && info.index[point.bone] !== undefined ? point : null;
  const ends = ['LeftLowerArm', 'RightLowerArm', 'LeftLowerLeg', 'RightLowerLeg'].filter((b) => info.index[b] !== undefined);
  const paths: Float64Array[] = named ? [new Float64Array(n * 3)] : ends.map(() => new Float64Array(n * 3));
  for (let i = 0; i < n; i++) {
    const p = fkTrack(info, track, cols, i);
    if (named) paths[0].set(localPoint(p, info.index[named.bone], named.local), i * 3);
    else ends.forEach((b, k) => paths[k].set(boneTail(info, p, info.index[b]), i * 3));
  }
  if (paths.length === 0) return new Float64Array(n * 3);
  let best = 0, bestV = -1;
  paths.forEach((path, k) => {
    const sp = pathSpeed(path, track.tick_ms, track.periodic);
    let m = 0;
    for (let i = 0; i < n; i++) m = Math.max(m, sp[i]);
    if (m > bestV) {
      bestV = m;
      best = k;
    }
  });
  return paths[best];
}

/** Stage 6: pick the key ticks of a dense track. */
export function pickKeys(info: SkelInfo, track: RigTrack, contacts: ContactResult | null, o: Partial<KeyPickOptions> = {}): KeyPickResult {
  const opt: KeyPickOptions = { ...KEY_PICK_DEFAULTS, ...o, silhouette: { ...KEY_PICK_DEFAULTS.silhouette, ...(o.silhouette ?? {}) } };
  const n = track.n;
  const per = track.periodic;
  const gait = per && contacts !== null && contacts.gait && n % 2 === 0;
  const symmetric = opt.symmetry === 'auto' ? gait : opt.symmetry && per && n % 2 === 0;
  const H = symmetric ? n / 2 : n;

  // ---- action point: peak speed, anticipation and follow-through extrema
  const speed = pathSpeed(actionPath(info, track, opt.action_point), track.tick_ms, per);
  let peakTick = 0;
  for (let i = 1; i < n; i++) if (speed[i] > speed[peakTick]) peakTick = i;
  const peak = speed[peakTick];
  const smear = peak >= opt.smear_speed && (!symmetric || opt.smear_in_gait);

  // ---- pins
  const pinReason = new Map<number, string>();
  const dropped: { tick: number; reason: string }[] = [];
  const minGap = Math.max(1, Math.round(opt.min_gap_ms / track.tick_ms));
  /** Pins are added in priority order; a later pin closer than the minimum gap to an earlier one is dropped. */
  const pin = (tick: number, reason: string): void => {
    const t = symmetric ? imod(tick, H) : per ? imod(tick, n) : Math.min(n - 1, Math.max(0, tick));
    if (pinReason.has(t)) return;
    for (const u of pinReason.keys()) {
      const d = Math.abs(u - t);
      if (Math.min(d, per ? H - d : d) < minGap) {
        dropped.push({ tick: t, reason });
        return;
      }
    }
    pinReason.set(t, reason);
  };
  for (const t of opt.extra_pins) pin(t, 'override');
  if (!per) {
    pin(0, 'first');
    pin(n - 1, 'last');
  }
  if (contacts) {
    if (symmetric) {
      // a left strike and the right strike half a cycle later are one pin of the half cycle
      const l = contacts.strikes[0][0], r = contacts.strikes[1][0];
      if (l !== undefined && r !== undefined) {
        let dr = imod(r - l, n) - H; // how far the right strike is from exactly T/2 after the left
        if (dr > H / 2) dr -= H;
        if (dr < -H / 2) dr += H;
        pin(l + Math.round(dr / 2), 'strike');
      } else if (l !== undefined) pin(l, 'strike');
      else if (r !== undefined) pin(r, 'strike');
    } else {
      for (let f = 0; f < 2; f++) for (const s of contacts.strikes[f]) pin(s, f === 0 ? 'strike_l' : 'strike_r');
    }
  }
  if (smear && !per) {
    // anticipation: the last near-stop before the swing; follow-through: the first after it
    const slow = 0.15 * peak;
    let a = peakTick;
    while (a > 0 && !(speed[a] <= slow && speed[a] <= speed[a - 1])) a--;
    let f = peakTick;
    while (f < n - 1 && !(speed[f] <= slow && speed[f] <= speed[f + 1])) f++;
    pin(peakTick, 'smear');
    pin(a, 'anticipation');
    pin(f, 'follow_through');
  } else if (smear) pin(peakTick, 'smear');

  // 'auto' never asks for more than 8 keys: pins beyond that are dropped, lowest priority first
  if (opt.keys === 'auto') {
    const limit = symmetric ? 4 : 8;
    const all = Array.from(pinReason.entries());
    for (const [tick, reason] of all.slice(limit)) {
      pinReason.delete(tick);
      dropped.push({ tick, reason });
    }
  }

  // ---- candidates (positions inside one solve span) and their silhouettes
  const step = Math.max(1, Math.round(opt.candidate_ms / track.tick_ms));
  const candSet = new Set<number>(pinReason.keys());
  const excluded = new Set(opt.exclude_ticks.map((t) => (symmetric ? imod(t, H) : t)));
  for (let t = 0; t < H; t += step) if (!excluded.has(t)) candSet.add(t);
  const cand = Array.from(candSet).sort((a, b) => a - b);
  const nc = cand.length;
  // silhouettes of the candidates and, for a mirrored gait, of their partners half a cycle on
  const sil = silhouettes(info, track, symmetric ? [...cand, ...cand.map((t) => t + H)] : cand, opt.silhouette);
  const D = distinctnessMatrix(sil);
  const ns = sil.masks.length;
  // rows and columns of D: [candidates | their partners half a cycle on] for a mirrored gait
  const dist = (a: number, b: number, cross: boolean): number => {
    if (!symmetric) return D[a * ns + b];
    return cross ? Math.min(D[a * ns + b + nc], D[(a + nc) * ns + b]) : Math.min(D[a * ns + b], D[(a + nc) * ns + b + nc]);
  };
  const pins = Array.from(pinReason.keys()).map((t) => cand.indexOf(t));
  const solve = (K: number): MaximinResult | null => {
    const k = symmetric ? K / 2 : K;
    if (symmetric && K % 2 !== 0) return null;
    if (k === 1 && symmetric) {
      // one key per half cycle: the pin if there is one, else the tick that differs most from its mirror
      let bestC = pins.length ? pins[0] : 0, bestV = -1;
      if (!pins.length) {
        for (let c = 0; c < nc; c++) if (D[c * ns + c + nc] > bestV) {
          bestV = D[c * ns + c + nc];
          bestC = c;
        }
      } else bestV = D[bestC * ns + bestC + nc];
      return pins.length > 1 ? null : { chosen: [bestC], min: bestV, spread: Math.sqrt(bestV) };
    }
    return solveMaximin({ pos: cand, dist, pins, keys: k, min_gap: minGap, period: per ? H : null });
  };
  const tried: { keys: number; min_change: number }[] = [];
  let result: MaximinResult | null = null;
  const range = opt.keys === 'auto' ? [8, 7, 6, 5, 4] : [opt.keys];
  for (const K of range) {
    const r = solve(K);
    if (!r) continue;
    tried.push({ keys: K, min_change: r.min });
    if (opt.keys !== 'auto' || r.min >= opt.n_min) {
      result = r;
      break;
    }
    if (!result || r.min > result.min) result = r;
  }
  if (!result) throw new Error(`pickKeys: no selection of ${String(opt.keys)} keys satisfies ${pins.length} pins on ${n} ticks`);

  let ticks = result.chosen.map((c) => cand[c]);
  if (symmetric) ticks = [...ticks, ...ticks.map((t) => t + H)];
  ticks.sort((a, b) => a - b);
  const reasonOf = (t: number): string => pinReason.get(symmetric ? imod(t, H) : t) ?? '';
  const keys: PickedKey[] = ticks.map((t) => ({
    tick: t,
    pinned: reasonOf(t) !== '',
    reason: reasonOf(t),
    flags: { contact_l: contacts ? contacts.contact[0][t] === 1 : false, contact_r: contacts ? contacts.contact[1][t] === 1 : false, hit: false, smear: false },
  }));
  if (smear) {
    const k = keys.findIndex((x) => x.tick === peakTick || (symmetric && imod(x.tick, H) === imod(peakTick, H)));
    if (k >= 0) {
      keys[k].flags.smear = true;
      // the frame after the smear is the one that lands the blow
      const nx = per ? (k + 1) % keys.length : k + 1;
      if (nx < keys.length && nx !== k) keys[nx].flags.hit = true;
    }
  }
  // ---- report the change of every consecutive pair in every direction
  const keySil = silhouettes(info, track, ticks, opt.silhouette);
  const change: number[][] = [];
  const pairs = per ? ticks.length : ticks.length - 1;
  let minChange = Infinity;
  for (let k = 0; k < pairs; k++) {
    const c = texelChange(keySil, k, (k + 1) % ticks.length);
    change.push(c);
    for (const v of c) minChange = Math.min(minChange, v);
  }
  return {
    keys,
    min_change: pairs > 0 ? minChange : 0,
    change,
    symmetric,
    peak_speed: peak,
    peak_tick: peakTick,
    pins: Array.from(pinReason.entries()).map(([tick, reason]) => ({ tick, reason })).sort((a, b) => a.tick - b.tick),
    dropped_pins: dropped,
    tried,
  };
}

/**
 * Re-key a pick onto explicit ticks (Curve Lab "move"): contact flags and the change report
 * are recomputed for the new ticks; pins, smear and hit flags stay with their key index.
 */
export function withKeyTicks(info: SkelInfo, track: RigTrack, contacts: ContactResult | null, picked: KeyPickResult, ticks: number[], silhouette: SilhouetteOptions, moved: number[] = []): KeyPickResult {
  if (ticks.length !== picked.keys.length) throw new Error('withKeyTicks: one tick per key is needed');
  for (let k = 0; k < ticks.length; k++) {
    if (!Number.isInteger(ticks[k]) || ticks[k] < 0 || ticks[k] >= track.n) throw new Error(`withKeyTicks: tick ${ticks[k]} of key ${k} is outside the clip`);
    if (k > 0 && ticks[k] <= ticks[k - 1]) throw new Error(`withKeyTicks: key ${k} at tick ${ticks[k]} does not come after key ${k - 1} at tick ${ticks[k - 1]}`);
  }
  // a moved key keeps what it is (an anticipation stays an anticipation, with its hold); a
  // key that was chosen freely becomes an override
  const keys: PickedKey[] = picked.keys.map((k, i) => ({
    ...(moved.includes(i) || k.moved ? { moved: true as const } : {}),
    tick: ticks[i],
    pinned: k.pinned || moved.includes(i),
    reason: moved.includes(i) && k.reason === '' ? 'override' : k.reason,
    flags: { contact_l: contacts ? contacts.contact[0][ticks[i]] === 1 : false, contact_r: contacts ? contacts.contact[1][ticks[i]] === 1 : false, hit: k.flags.hit, smear: k.flags.smear },
  }));
  const sil = silhouettes(info, track, ticks, silhouette);
  const pairs = track.periodic ? ticks.length : ticks.length - 1;
  const change: number[][] = [];
  let minChange = Infinity;
  for (let k = 0; k < pairs; k++) {
    const c = texelChange(sil, k, (k + 1) % ticks.length);
    change.push(c);
    for (const v of c) minChange = Math.min(minChange, v);
  }
  return { ...picked, keys, change, min_change: pairs > 0 ? minChange : 0 };
}

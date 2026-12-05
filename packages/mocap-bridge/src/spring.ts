/**
 * Stage 8: spring metadata. After the blow a limb settles like a damped spring; the fit
 * extracts (omega_n, zeta) of that settle so the game can reuse it for procedural motion.
 *
 * The settle of a second-order system obeys x_i = a1 x_(i-m) + a2 x_(i-2m) + c for any lag
 * m, so a1, a2 (and the rest value hidden in c) come from one linear least-squares solve.
 * The lag is chosen so the samples are far enough apart for the poles to be well
 * conditioned; the fit is then judged by free-running it from its first samples and
 * comparing with the data.
 */
import { acos, clamp, log, qConj, qLog, qMul, vLen, type Quat } from '@sakugra/contracts';
import { getPose, trackColumns, type RigTrack, type SkelInfo } from './skeleton.ts';

export interface SpringSeriesFit {
  wn: number;
  zeta: number;
  /** RMS error of the free-running fit relative to the RMS of the signal's movement. */
  error: number;
  lag_ticks: number;
}

/** Solve A x = b (n small) by Gaussian elimination with partial pivoting; null when singular. */
function solveLinear(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (Math.abs(M[piv][c]) < 1e-14) return null;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

/**
 * Fit a damped spring to the settle `x` (n * dim samples, `dt_s` apart). Returns null when
 * the signal is not a stable second-order settle.
 */
export function fitSpringSeries(x: Float64Array, dim: number, dt_s: number, lags: number[] = [4, 6, 8, 12]): SpringSeriesFit | null {
  const n = x.length / dim;
  let best: SpringSeriesFit | null = null;
  for (const m of lags) {
    if (n < 4 * m + 4) continue;
    // unknowns: a1, a2, c_0 .. c_(dim-1)
    const U = 2 + dim;
    const A: number[][] = Array.from({ length: U }, () => new Array<number>(U).fill(0));
    const b = new Array<number>(U).fill(0);
    for (let i = 2 * m; i < n; i++) {
      for (let d = 0; d < dim; d++) {
        const row = new Array<number>(U).fill(0);
        row[0] = x[(i - m) * dim + d];
        row[1] = x[(i - 2 * m) * dim + d];
        row[2 + d] = 1;
        const y = x[i * dim + d];
        for (let p = 0; p < U; p++) {
          if (row[p] === 0) continue;
          b[p] += row[p] * y;
          for (let q = 0; q < U; q++) A[p][q] += row[p] * row[q];
        }
      }
    }
    const sol = solveLinear(A, b);
    if (!sol) continue;
    const a1 = sol[0], a2 = sol[1];
    const T = m * dt_s;
    let wn: number, zeta: number;
    const disc = a1 * a1 + 4 * a2;
    if (disc < 0) {
      const r = Math.sqrt(-a2);
      if (!(r > 0 && r < 1)) continue;
      const th = acos(clamp(a1 / (2 * r), -1, 1));
      const sigma = -log(r) / T, wd = th / T;
      wn = Math.sqrt(sigma * sigma + wd * wd);
      zeta = sigma / wn;
    } else {
      const z1 = (a1 + Math.sqrt(disc)) / 2, z2 = (a1 - Math.sqrt(disc)) / 2;
      if (!(z1 > 0 && z1 < 1 && z2 > 0 && z2 < 1)) continue;
      const s1 = -log(z1) / T, s2 = -log(z2) / T;
      wn = Math.sqrt(s1 * s2);
      zeta = (s1 + s2) / (2 * wn);
    }
    // free-run the recurrence from its first 2m samples
    const sim = Float64Array.from(x);
    let se = 0, sy = 0;
    for (let i = 2 * m; i < n; i++) {
      for (let d = 0; d < dim; d++) {
        sim[i * dim + d] = a1 * sim[(i - m) * dim + d] + a2 * sim[(i - 2 * m) * dim + d] + sol[2 + d];
        se += (sim[i * dim + d] - x[i * dim + d]) ** 2;
        sy += (x[i * dim + d] - x[(n - 1) * dim + d]) ** 2;
      }
    }
    const error = sy > 0 ? Math.sqrt(se / sy) : Infinity;
    if (!best || error < best.error) best = { wn, zeta, error, lag_ticks: m };
  }
  return best;
}

export interface SpringFit extends SpringSeriesFit {
  bone: string;
  /** First tick of the settle that was fitted (the wind-up extreme). */
  start_tick: number;
}

/**
 * Fit the settle of one bone's rotation: the rotation vector from the bone's last pose,
 * from the tick where it is farthest from that pose (the wind-up extreme) to the end.
 * With no bone named, the limb bone that swings furthest is taken.
 */
export function fitSpring(info: SkelInfo, track: RigTrack, bone?: string): SpringFit | null {
  if (track.periodic || track.n < 24) return null;
  const cols = trackColumns(info, track);
  const names = bone ? [bone] : ['LeftUpperArm', 'RightUpperArm', 'LeftUpperLeg', 'RightUpperLeg'];
  let pick: { name: string; v: Float64Array; start: number; ext: number } | null = null;
  for (const name of names) {
    const b = info.index[name];
    if (b === undefined || cols[b] < 0) continue;
    const end = qConj(getPose(track, track.n - 1, cols[b]));
    const v = new Float64Array(track.n * 3);
    let ext = 0, start = 0;
    for (let i = 0; i < track.n; i++) {
      const r = qLog(qMul(end, getPose(track, i, cols[b]) as Quat));
      v.set(r, i * 3);
      const m = vLen(r);
      if (m > ext) {
        ext = m;
        start = i;
      }
    }
    if (!pick || ext > pick.ext) pick = { name, v, start, ext };
  }
  if (!pick || pick.ext < 0.2) return null;
  const fit = fitSpringSeries(pick.v.subarray(pick.start * 3), 3, track.tick_ms / 1000);
  return fit ? { ...fit, bone: pick.name, start_tick: pick.start } : null;
}

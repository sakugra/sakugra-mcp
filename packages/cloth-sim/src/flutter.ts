/**
 * Nyquist flutter measure. A sprite sheet shows the cloth only at its key frames, so any tip
 * motion faster than half the key rate cannot be drawn: it aliases into frame-to-frame
 * jitter. The measure is the share of a tip's motion energy (DC removed) that sits above
 * f_N = 1 / (2 * mean key interval). The gate rejects a clip at 5% or more.
 */
import { TAU, cos, sin } from '@sakugra/contracts';

export const NYQUIST_MAX_RATIO = 0.05;

/**
 * Share of spectral energy above the key-rate Nyquist frequency.
 * `samples` holds `n` evenly spaced points of `dim` components (one per base tick).
 * Cyclic tracks are transformed as they are (the samples are one exact period). One-shot
 * tracks are detrended end to end and Hann-windowed first so the cut ends do not leak.
 */
export function nyquistRatio(samples: ArrayLike<number>, n: number, dim: number, tick_ms: number, mean_key_interval_ms: number, periodic: boolean): number {
  if (n < 4) return 0;
  const cs = new Float64Array(n);
  const sn = new Float64Array(n);
  for (let m = 0; m < n; m++) {
    cs[m] = cos((TAU * m) / n);
    sn[m] = sin((TAU * m) / n);
  }
  const cutoff = (n * tick_ms) / (2 * mean_key_interval_ms);
  const sig = new Float64Array(n);
  let total = 0;
  let high = 0;
  for (let d = 0; d < dim; d++) {
    for (let t = 0; t < n; t++) sig[t] = samples[t * dim + d];
    if (!periodic) {
      const a = sig[0];
      const slope = (sig[n - 1] - sig[0]) / (n - 1);
      for (let t = 0; t < n; t++) sig[t] = (sig[t] - a - slope * t) * (0.5 - 0.5 * cos((TAU * t) / (n - 1)));
    }
    for (let hk = 1; hk <= n >> 1; hk++) {
      let re = 0;
      let im = 0;
      for (let t = 0; t < n; t++) {
        const m = (hk * t) % n;
        re += sig[t] * cs[m];
        im -= sig[t] * sn[m];
      }
      // the Nyquist bin of an even-length transform has no mirror twin
      const e = (re * re + im * im) * (hk * 2 === n ? 0.5 : 1);
      total += e;
      if (hk > cutoff) high += e;
    }
  }
  return total > 1e-24 ? high / total : 0;
}

export interface FlutterVerdict {
  pass: boolean;
  worst_ratio: number;
  failures: string[];
}

/** The Nyquist flutter gate over a set of (piece id, ratio) pairs: reject at 5% or more. */
export function flutterGate(pieces: { id: string; ratio: number }[]): FlutterVerdict {
  const failures: string[] = [];
  let worst = 0;
  for (const p of pieces) {
    if (p.ratio > worst) worst = p.ratio;
    if (!(p.ratio < NYQUIST_MAX_RATIO)) failures.push(`${p.id}: tip energy above the key-rate Nyquist frequency is ${(p.ratio * 100).toFixed(1)}% (needs < ${NYQUIST_MAX_RATIO * 100}%)`);
  }
  return { pass: failures.length === 0, worst_ratio: worst, failures };
}

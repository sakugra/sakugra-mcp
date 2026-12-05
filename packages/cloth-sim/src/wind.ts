/**
 * Periodic 4D circular curl-noise wind.
 *
 *   W(x, t) = base + curl_amp * curl psi(x / curl_scale, rho cos(2 pi t / T), rho sin(2 pi t / T))
 *
 * psi is a seeded spectral vector potential (a fixed sum of sine modes over the three space
 * axes and the two circle axes). Time enters only through the point (rho cos, rho sin) on a
 * circle, so the field at t and at t + T is the same number bit for bit and the cloth sees an
 * exactly periodic forcing. The wind is the analytic curl of psi, so it is divergence-free
 * (no sources or sinks that would pump or drain a ribbon) and needs no finite differences.
 * Everything runs on detMath and the contracts PRNG.
 */
import { TAU, Xoshiro128, cos, sin, type ClothSpec } from '@sakugra/contracts';

const MODES = 5;

export interface WindField {
  /** False when the field is the constant `base` (curl_amp = 0). */
  readonly varies: boolean;
  /** Point on the time circle for a phase in turns (0..1). */
  circle(turns: number): [number, number];
  /** Wind at world point (x, y, z) for circle point (u, v), written to out[o..o+2]. */
  sample(x: number, y: number, z: number, u: number, v: number, out: Float64Array | number[], o: number): void;
}

export function makeWind(w: ClothSpec['wind']): WindField {
  const rng = new Xoshiro128(w.seed);
  // Per potential component c and mode m: wave vector k (1/m), circle weights (al, be), phase, amplitude.
  const kx = new Float64Array(3 * MODES);
  const ky = new Float64Array(3 * MODES);
  const kz = new Float64Array(3 * MODES);
  const al = new Float64Array(3 * MODES);
  const be = new Float64Array(3 * MODES);
  const ph = new Float64Array(3 * MODES);
  const am = new Float64Array(3 * MODES);
  for (let i = 0; i < 3 * MODES; i++) {
    // Uniform direction on the sphere from two uniforms (z and azimuth).
    const zc = rng.range(-1, 1);
    const az = rng.range(0, TAU);
    const rr = Math.sqrt(1 - zc * zc);
    const f = (TAU / w.curl_scale) * rng.range(0.6, 1.4);
    kx[i] = rr * cos(az) * f;
    ky[i] = rr * sin(az) * f;
    kz[i] = zc * f;
    // Integer-free circle weights: any real weight keeps the field periodic in t.
    al[i] = rng.range(-1, 1);
    be[i] = rng.range(-1, 1);
    ph[i] = rng.range(0, TAU);
    // d/dx of a sin(k.x) is a k cos: 1 / (|k| sqrt(MODES)) makes the curl about unit RMS.
    am[i] = 1 / (f * Math.sqrt(MODES));
  }
  const amp = w.curl_amp;
  const rho = w.rho;
  const bx = w.base[0];
  const by = w.base[1];
  const bz = w.base[2];
  return {
    varies: amp > 0,
    circle(turns: number): [number, number] {
      const a = TAU * (turns - Math.floor(turns));
      return [rho * cos(a), rho * sin(a)];
    },
    sample(x, y, z, u, v, out, o): void {
      if (amp <= 0) {
        out[o] = bx;
        out[o + 1] = by;
        out[o + 2] = bz;
        return;
      }
      // Gradient g[c][j] = d psi_c / d x_j.
      let gxy = 0, gxz = 0, gyx = 0, gyz = 0, gzx = 0, gzy = 0;
      for (let m = 0; m < MODES; m++) {
        let i = m;
        let c = am[i] * cos(kx[i] * x + ky[i] * y + kz[i] * z + al[i] * u + be[i] * v + ph[i]);
        gxy += c * ky[i];
        gxz += c * kz[i];
        i = MODES + m;
        c = am[i] * cos(kx[i] * x + ky[i] * y + kz[i] * z + al[i] * u + be[i] * v + ph[i]);
        gyx += c * kx[i];
        gyz += c * kz[i];
        i = 2 * MODES + m;
        c = am[i] * cos(kx[i] * x + ky[i] * y + kz[i] * z + al[i] * u + be[i] * v + ph[i]);
        gzx += c * kx[i];
        gzy += c * ky[i];
      }
      out[o] = bx + amp * (gzy - gyz);
      out[o + 1] = by + amp * (gxz - gzx);
      out[o + 2] = bz + amp * (gyx - gxy);
    },
  };
}

/** Grazing term `(1 - N.V)^4` shared by every channel of the Schlick metal Fresnel. */
export function schlickGrazing(ndv: number): number {
  return (1 - ndv) ** 4;
}

/** Schlick Fresnel for one channel: `F0 + (1 - F0) * fres`. */
export function schlickF(f0: number, fres: number): number {
  return f0 + (1 - f0) * fres;
}

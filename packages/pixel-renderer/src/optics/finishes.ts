import { cos, PI, sin } from '@sakugra/contracts';

/** Scratch output of the finish functions: additive micro-normal deltas and a multiplicative finish modulation. */
export interface FinishResult {
  dnx: number;
  dny: number;
  finishMod: number;
}

export const newFinishResult = (): FinishResult => ({ dnx: 0, dny: 0, finishMod: 1 });

/** Côtes de Genève waves + circular perlage micro-texture (plates and bridges). */
export function plateFinish(out: FinishResult, wx: number, wy: number): void {
  const stripePhase = (wx * 14.5 + wy * 2.2) * PI;
  const wave = sin(stripePhase);
  const px = ((wx * 10) % 1 + 1) % 1 - 0.5;
  const py = ((wy * 10) % 1 + 1) % 1 - 0.5;
  const perlage = sin(Math.sqrt(px * px + py * py) * 34);
  out.dnx = wave * 0.11 + perlage * 0.025;
  out.dny = cos(stripePhase) * 0.05;
  out.finishMod = 0.86 + 0.14 * wave + 0.04 * perlage;
}

/** Circular satin graining on brass wheels & barrel. */
export function satinFinish(out: FinishResult, wx: number, wy: number, grain: number): void {
  const rad = Math.sqrt(wx * wx + wy * wy);
  const sat = sin(rad * 150 + grain * 1.4);
  out.dnx = sat * 0.05;
  out.dny = cos(rad * 150) * 0.035;
  out.finishMod = 0.93 + 0.07 * sat;
}

/** Ultra-crisp brushed satin on steel flanks. */
export function brushedSteelFinish(out: FinishResult, wx: number, wy: number, grain: number): void {
  const brush = sin((wx * 95 - wy * 35) + grain * 2);
  out.dnx = brush * 0.03;
  out.dny = 0;
  out.finishMod = 0.95 + 0.05 * brush;
}

/**
 * 5-stop Detail dial (`0..100`) compiler (`detailSpec.ts`).
 *
 * One integer slider maps deterministically to a stop (gesture -> master_2x) plus continuous knobs that
 * interpolate linearly between the stop anchors. Every knob is rounded to 4 decimals so compiled profiles
 * serialise identically on every host. Pure data, no imports.
 */

export type DetailStopId = 'gesture' | 'block' | 'balanced' | 'fine_burin' | 'master_2x';

export interface DetailStop {
  readonly id: DetailStopId;
  readonly label: string;
  /** First Detail value (inclusive) that selects this stop. */
  readonly from: number;
  /** Detail value where this stop's knobs are exact (interpolation anchor). */
  readonly at: number;
  readonly hatchDensityScale: number;
  /** Added to the cartridge white deadzone: positive keeps more bare paper. */
  readonly whiteDeadzoneDelta: number;
  readonly reliefGain: number;
  readonly secondaryAccentWeight: number;
  readonly promptDirective: string;
}

export const DETAIL_DEFAULT = 55;

export const DETAIL_STOPS: readonly DetailStop[] = [
  { id: 'gesture', label: 'Gesture', from: 0, at: 0, hatchDensityScale: 0.5, whiteDeadzoneDelta: 0.08, reliefGain: 0.6, secondaryAccentWeight: 0,
    promptDirective: 'Gesture: a few confident silhouette strokes, broad bare paper, no secondary accent.' },
  { id: 'block', label: 'Block-In', from: 20, at: 25, hatchDensityScale: 0.75, whiteDeadzoneDelta: 0.04, reliefGain: 0.8, secondaryAccentWeight: 0.25,
    promptDirective: 'Block-In: big light/shadow masses, sparse hatching, accent only on the hero part.' },
  { id: 'balanced', label: 'Balanced', from: 40, at: 55, hatchDensityScale: 1, whiteDeadzoneDelta: 0, reliefGain: 1, secondaryAccentWeight: 0.5,
    promptDirective: 'Balanced: cartridge defaults, hatching follows form, keep >= 22% negative space.' },
  { id: 'fine_burin', label: 'Fine Burin', from: 70, at: 80, hatchDensityScale: 1.3, whiteDeadzoneDelta: -0.03, reliefGain: 1.2, secondaryAccentWeight: 0.75,
    promptDirective: 'Fine Burin: dense engraved hatching, crisp creases, render at 2x and fold down.' },
  { id: 'master_2x', label: 'Master 2x', from: 90, at: 100, hatchDensityScale: 1.6, whiteDeadzoneDelta: -0.05, reliefGain: 1.35, secondaryAccentWeight: 1,
    promptDirective: 'Master 2x: full burin density and relief at 2x plate resolution, one hero accent plus at most one secondary.' },
];

export interface DetailProfile {
  readonly detail: number;
  readonly stop: DetailStopId;
  readonly label: string;
  readonly hatchDensityScale: number;
  readonly whiteDeadzoneDelta: number;
  readonly reliefGain: number;
  readonly secondaryAccentWeight: number;
  /** Restraint Law floor: 0.35 at Detail 0 easing linearly to 0.22 at Detail >= 55. */
  readonly minNegativeSpaceRatio: number;
  /** Detail >= 70: render the plate through the halo-free 2x ink upscaler. */
  readonly autoUpscale2x: boolean;
  readonly promptDirective: string;
}

const r4 = (v: number): number => Math.round(v * 1e4) / 1e4;

/** Integer Detail in `0..100`; missing / non-finite input falls back to `55`. */
export function clampDetail(detail?: number): number {
  if (detail === undefined || !Number.isFinite(detail)) return DETAIL_DEFAULT;
  return Math.min(100, Math.max(0, Math.round(detail)));
}

export function compileDetailProfile(detail: number = DETAIL_DEFAULT): DetailProfile {
  const d = clampDetail(detail);
  let si = 0;
  while (si + 1 < DETAIL_STOPS.length && DETAIL_STOPS[si + 1].from <= d) si++;
  let ai = 0;
  while (ai + 2 < DETAIL_STOPS.length && DETAIL_STOPS[ai + 1].at <= d) ai++;
  const a = DETAIL_STOPS[ai], b = DETAIL_STOPS[ai + 1];
  const t = Math.min(1, Math.max(0, (d - a.at) / (b.at - a.at)));
  const lerp = (k: 'hatchDensityScale' | 'whiteDeadzoneDelta' | 'reliefGain' | 'secondaryAccentWeight'): number => r4(a[k] + (b[k] - a[k]) * t);
  const stop = DETAIL_STOPS[si];
  return {
    detail: d,
    stop: stop.id,
    label: stop.label,
    hatchDensityScale: lerp('hatchDensityScale'),
    whiteDeadzoneDelta: lerp('whiteDeadzoneDelta'),
    reliefGain: lerp('reliefGain'),
    secondaryAccentWeight: lerp('secondaryAccentWeight'),
    minNegativeSpaceRatio: r4(0.35 - 0.13 * Math.min(d, 55) / 55),
    autoUpscale2x: d >= 70,
    promptDirective: stop.promptDirective,
  };
}

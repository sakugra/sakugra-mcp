/**
 * Shin-hanga attire presets: `sandogasa` woven conical straw hat (with the upper-face blackout
 * shadow it casts), draped `haori` coat over a dark kosode, flat-cut pleated `hakama`, and
 * `tabi_geta` split-toe socks on wooden clogs. Pure proportions + calculators; `dressShinHanga`
 * in attire.ts turns them into paint / shell / attachment layers and surface strokes.
 * MIT open-core safe; all trigonometry is contracts detMath.
 */
import { TAU, cos, sin, smoothstep } from '@sakugra/contracts';

export const SHIN_HANGA_PIECES = ['sandogasa', 'haori', 'hakama', 'tabi_geta'] as const;
export type ShinHangaPiece = (typeof SHIN_HANGA_PIECES)[number];

/** Ramp material ids each piece paints with. */
export interface ShinHangaMaterials {
  readonly straw: number;
  readonly coat: number;
  readonly kosode: number;
  readonly hakama: number;
  /** Ink for pleats, toe split and seams. */
  readonly crease: number;
  readonly tabi: number;
  readonly geta: number;
}

type Station = readonly [bone: string, s: number];

/** Wide shallow cone seated low over the brow; sizes are multiples of the widest head ring radius. */
export const SANDOGASA = { seatAt: 0.7, brimOfHeadR: 2.4, crownOfHeadR: 0.95, weaveRings: 7, weaveSpokes: 24 } as const;

/** Haori: shell from the shoulders, hem at mid-thigh, open down the front (theta 90 is the chest). */
export const HAORI = {
  top: ['UpperChest', 0.86] as Station,
  skirtOfUpperLeg: 0.45,
  flare: 1.22,
  offsetTexels: 0.9,
  openFrontDeg: [55, 125] as const,
  sleeveTo: ['LowerArm', 0.55] as Station,
};

/** Hakama: dark trousers cut flat above the ankle, five front pleats (theta 90 is the shin front). */
export const HAKAMA = {
  waist: ['Spine', 0.55] as Station,
  hem: ['LowerLeg', 0.88] as Station,
  pleatThetasDeg: [54, 72, 90, 108, 126] as const,
};

/** Tabi from the hakama hem to the toes; the toe split sits toward the big toe; geta rides under the sole. */
export const TABI_GETA = { toeSplitFrom: 0.15, toeSplitInsetDeg: 30, getaThicknessM: 0.018, getaWidthOfFoot: 1.08, getaLengthOfFoot: 0.62 } as const;

/**
 * Woven straw ink weight in [0, 1] at a point on the hat: concentric rings crossed by radial
 * spokes, with the over-under offset every other ring. `radial01` is 0 at the crown, 1 at the brim.
 */
export function sandogasaWeaveMask(radial01: number, thetaRad: number): number {
  const ringF = radial01 * SANDOGASA.weaveRings;
  const ring = Math.floor(ringF);
  const ringLine = 1 - smoothstep(0.0, 0.12, Math.abs(ringF - ring - 0.5) - 0.38);
  const spoke = cos((thetaRad + (ring % 2 === 0 ? 0 : TAU / (2 * SANDOGASA.weaveSpokes))) * SANDOGASA.weaveSpokes);
  const spokeLine = smoothstep(0.82, 0.98, spoke);
  return Math.max(ringLine, spokeLine * smoothstep(0.08, 0.2, radial01));
}

export interface SandogasaShadowPlane {
  /** Head-local height of the horizontal shadow plane: the face between it and the brim is blacked out. */
  readonly y: number;
  /** Height of the blacked-out band, metres (0 when the light comes from below the brim). */
  readonly blackoutM: number;
}

/**
 * Where the brim's cast shadow lands on the face. The brim (height `brimY`, radius `brimRadius`)
 * overhangs a face surface `faceForwardM` in front of the head axis; a key light at elevation
 * `lightElevationRad` above horizontal drops that overhang by overhang * tan(elevation). The band
 * stops at `chinY` (a steep noon key blacks out the whole face, a low lantern key blacks out nothing).
 */
export function sandogasaShadowPlane(brimY: number, brimRadius: number, faceForwardM: number, lightElevationRad: number, chinY = -Infinity): SandogasaShadowPlane {
  const overhang = Math.max(0, brimRadius - faceForwardM);
  if (!(lightElevationRad > 0) || overhang === 0) return { y: brimY, blackoutM: 0 };
  const c = cos(lightElevationRad);
  const drop = c <= 1e-9 ? Infinity : (overhang * sin(lightElevationRad)) / c;
  const y = Math.max(chinY, brimY - drop);
  return { y, blackoutM: brimY - y };
}

import { clamp01, hexToRgb, smoothstep, vDot, vLerp, vNormalize, vScale, vSub, type FilmDoc, type Vec3 } from '@sakugra/contracts';

type LightLane = NonNullable<FilmDoc['lanes']['light']>;
type LightKeyframe = NonNullable<LightLane['key']>[number];

interface ResolvedLight {
  /** Unit vector toward the source, in camera space (+X right, +Y up, +Z toward the viewer). */
  readonly direction: Vec3;
  /** RGB channels in [0, 1], before applying intensity. */
  readonly color: Vec3;
  readonly intensity: number;
}

/** An omitted source contributes no light. */
export interface ResolvedLightRig {
  readonly key?: ResolvedLight;
  readonly fill?: ResolvedLight;
  readonly rim?: ResolvedLight;
}

const ORIGIN: Vec3 = [0, 0, 0];
const FRONT: Vec3 = [0, 0, 1];

function resolveTrack(track: readonly LightKeyframe[] | undefined, frame: number): ResolvedLight | undefined {
  if (!track) return undefined;
  let before: LightKeyframe | undefined;
  let after: LightKeyframe | undefined;
  for (const key of track) {
    if (key.frame <= frame) {
      if (!before || key.frame >= before.frame) before = key;
    } else if (!after || key.frame <= after.frame) {
      after = key;
    }
  }
  const a = before ?? after;
  if (!a) return undefined;
  const b = after ?? a;
  const t = a === b ? 0 : smoothstep(a.frame, b.frame, frame);
  // Work in target-relative camera space. An unspecified target is the scene origin.
  const offset = vLerp(vSub(a.position, a.target ?? ORIGIN), vSub(b.position, b.target ?? ORIGIN), t);
  return {
    direction: vNormalize(offset, FRONT),
    color: vScale(vLerp(hexToRgb(a.colorHex), hexToRgb(b.colorHex), t), 1 / 255),
    intensity: a.intensity + (b.intensity - a.intensity) * t,
  };
}

/** Ease between keys, hold outside their range, and let the last authored key win ties. */
export function evaluateLightRigAtFrame(lightLane: LightLane, frame: number): ResolvedLightRig;
export function evaluateLightRigAtFrame(lightLane: FilmDoc['lanes']['light'], frame: number): ResolvedLightRig | undefined;
export function evaluateLightRigAtFrame(lightLane: FilmDoc['lanes']['light'], frame: number): ResolvedLightRig | undefined {
  if (!lightLane) return undefined;
  return {
    key: resolveTrack(lightLane.key, frame),
    fill: resolveTrack(lightLane.fill, frame),
    rim: resolveTrack(lightLane.rim, frame),
  };
}

/** Adapt a legacy direction to a white directional key, with no fill or rim. */
export function defaultLightRigFromDir(lightDir: Readonly<Vec3>): ResolvedLightRig {
  return { key: { direction: vNormalize([...lightDir], ORIGIN), color: [1, 1, 1], intensity: 1 } };
}

interface ThreePointShading {
  rgb: Vec3;
  luma: number;
  rim: number;
}

const luma = ([r, g, b]: Vec3): number => 0.299 * r + 0.587 * g + 0.114 * b;

/** Shade a unit camera-space normal. Cast-shadow visibility attenuates the key only. */
export function computeThreePointShading(
  normal: Vec3, shadowFactor: number, rig: ResolvedLightRig,
  out: ThreePointShading = { rgb: [0, 0, 0], luma: 0, rim: 0 },
): ThreePointShading {
  const { key, fill, rim } = rig;
  const keyGain = key ? clamp01(vDot(normal, key.direction)) * clamp01(shadowFactor) * key.intensity : 0;
  const fillGain = fill ? clamp01(0.5 + 0.5 * vDot(normal, fill.direction)) * fill.intensity : 0;
  const grazing = 1 - clamp01(normal[2]);
  const rimGain = rim ? grazing * grazing * clamp01(0.5 + 0.5 * vDot(normal, rim.direction)) * rim.intensity : 0;
  const { rgb } = out;
  for (let i = 0; i < 3; i++) {
    rgb[i] = (keyGain * (key?.color[i] ?? 0)) + (fillGain * (fill?.color[i] ?? 0)) + (rimGain * (rim?.color[i] ?? 0));
  }
  out.luma = clamp01(luma(rgb));
  out.rim = rim ? clamp01(rimGain * luma(rim.color)) : 0;
  for (let i = 0; i < 3; i++) rgb[i] = clamp01(rgb[i]);
  return out;
}

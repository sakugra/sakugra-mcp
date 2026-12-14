/**
 * Registry dispatching deterministic CPU SDF scenes to their raymarchers.
 */
import { renderCrownOfAshSdfGbuffer, type SdfMarchGbuffer, type SdfMarchOptions } from './march.ts';
import { renderRefractionChamberGbuffer } from './refractionChamberScene.ts';

export const REGISTERED_SDF_SCENES = [
  'crown_of_ash_monolith',
  'refraction_chamber',
] as const;

export type RegisteredSdfSceneId = (typeof REGISTERED_SDF_SCENES)[number];

export type RegisteredSdfMarchOptions = SdfMarchOptions & {
  readonly sceneParams?: Readonly<Record<string, number>>;
};

export function renderRegisteredSdfScene(opts: RegisteredSdfMarchOptions): SdfMarchGbuffer {
  const sceneId = opts.scene ?? 'crown_of_ash_monolith';
  if (sceneId === 'refraction_chamber') {
    return renderRefractionChamberGbuffer(opts);
  }
  if (sceneId === 'crown_of_ash_monolith') {
    return renderCrownOfAshSdfGbuffer(opts);
  }
  throw new Error(`Unknown SDF scene: ${sceneId}`);
}

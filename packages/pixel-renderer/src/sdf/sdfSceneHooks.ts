/**
 * Lightweight extensible SDF scene hook registry (avoids eagerly bundling extra
 * scenes into the desktop runtime while keeping full FilmDoc `sdf_march` dispatch).
 */
import { renderCrownOfAshSdfGbuffer, type SdfMarchGbuffer, type SdfMarchOptions } from './march.ts';

export type SdfSceneRendererFn = (
  opts: SdfMarchOptions & { readonly sceneParams?: Readonly<Record<string, number>> },
) => SdfMarchGbuffer;

const customSdfScenes = new Map<string, SdfSceneRendererFn>();

/** Register an additional deterministic SDF scene renderer (e.g. `refraction_chamber`). */
export function registerCustomSdfScene(id: string, renderer: SdfSceneRendererFn): void {
  customSdfScenes.set(id, renderer);
}

/** Render an `sdf_march` scene via registered custom hooks or default `crown_of_ash_monolith`. */
export function renderSdfSceneWithHooks(
  opts: SdfMarchOptions & { readonly sceneParams?: Readonly<Record<string, number>> },
): SdfMarchGbuffer {
  const sceneId = opts.scene ?? 'crown_of_ash_monolith';
  const custom = customSdfScenes.get(sceneId);
  if (custom) return custom(opts);
  return renderCrownOfAshSdfGbuffer(opts);
}

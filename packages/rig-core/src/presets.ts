/**
 * Sakugra open-core starter cast: Capsule-Man only. Add your own BodyShape + attire presets
 * here; `castExtras(id)` returns the shell, attachment and glow geometry a preset carries.
 */
import { type RigPreset, type Vec3 } from '@sakugra/contracts';
import { type RigExtras } from './attire.ts';
import { capsuleManPreset } from './capsuleMan.ts';
import { FRAME_B_PLUS, type BodyShape } from './humanoid.ts';

export const CAST_IDS = ['capsule_man'] as const;
export type CastId = (typeof CAST_IDS)[number];

/** A point light a body carries in its own right, exported to the `_e` sheet. */
export interface GlowSpec {
  id: string;
  bone: string;
  pos: Vec3;
  radius_px: number;
  intensity: number;
  material: number;
}

export interface CastExtras extends RigExtras {
  glows: GlowSpec[];
  shape: BodyShape;
}

export interface CastRig {
  preset: RigPreset;
  extras: CastExtras;
}

const EMPTY: CastExtras = { shells: [], attachments: [], glows: [], shape: FRAME_B_PLUS };

const BUILDERS: Record<CastId, () => CastRig> = {
  capsule_man: () => ({ preset: capsuleManPreset(), extras: EMPTY }),
};

const built = new Map<string, CastRig>();

export function castRig(id: CastId): CastRig {
  let r = built.get(id);
  if (!r) {
    const make = BUILDERS[id];
    if (!make) throw new Error(`unknown cast preset ${id}`);
    r = make();
    built.set(id, r);
  }
  return r;
}

export const CAST_PRESETS: Record<CastId, () => RigPreset> = Object.fromEntries(CAST_IDS.map((id) => [id, (): RigPreset => structuredClone(castRig(id).preset)])) as Record<CastId, () => RigPreset>;

export function castExtras(presetId: string): CastExtras {
  return (CAST_IDS as readonly string[]).includes(presetId) ? castRig(presetId as CastId).extras : EMPTY;
}

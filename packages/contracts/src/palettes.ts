/**
 * Sakugra open-core starter palettes (`sakugra_ink`, `sakugra_cel`). The `.hex` files in
 * packages/contracts/palettes/ are generated from these ramps (outline + ink first, then first-seen order).
 */
import { assertValid } from './schema.ts';
import { PaletteSpec, RampSpec, type Ramp } from './schemas.ts';
import { validateRampSpec } from './palette.ts';

type RampDef = [name: string, hexes: string[], emissive?: boolean];

const STARTER: Record<string, RampDef[]> = {
  sakugra_ink: [
    ['skin', ['5a4636', '8c6f58', 'bfa088', 'e8d2bc']],
    ['tunic_charcoal', ['0f0c0b', '1e1a17', '2d2824', '3d3631']],
    ['leather', ['33261c', '4d3a2a', '67503b', '82684e']],
    ['hair', ['0f0c0b', '221c18', '3a302a', '554840']],
    ['steel', ['3c3c40', '6a6a70', '9c9ca4', 'd4d4dc']],
    ['cloth_ash', ['4a4540', '77716a', 'a8a198', 'd8d2c8']],
    ['boot_dark', ['000000', '0f0c0b', '1e1a17', '2e2a27']],
    ['moon_silver', ['3a4560', '62708f', '95a6c8', 'c5d5f0', 'eef4ff'], true],
    ['heaven_gold', ['5c4a0a', '8f7410', 'c9a81a', 'ffe845', 'fff6b8'], true],
  ],
  sakugra_cel: [
    ['skin', ['6b4a3a', 'a0705a', 'd49e80', 'f7d2b8']],
    ['tunic_charcoal', ['0f0c0b', '14244f', '2558ff', '7d9bff']],
    ['leather', ['3a2410', '5e3c1c', '8a5a2c', 'b87e44']],
    ['hair', ['0f0c0b', '26170a', '4a2e16', '704a26']],
    ['steel', ['3c3c40', '6a6a70', '9c9ca4', 'd4d4dc']],
    ['cloth_ash', ['5a2f45', 'a04a78', 'ff7ab8', 'ffc2de']],
    ['boot_dark', ['000000', '0f0c0b', '1e1a17', '2e2a27']],
    ['moon_silver', ['0e4a2a', '1a7a45', '2cba66', '8ee8b0', 'e0fff0'], true],
    ['heaven_gold', ['5c4a0a', '8f7410', 'c9a81a', 'ffe845', 'fff6b8'], true],
  ],
};

function build(id: string, defs: RampDef[]): { palette: PaletteSpec; ramps: RampSpec } {
  const colors: string[] = [];
  for (const h of ['000000', '0f0c0b', ...defs.flatMap(([, hexes]) => hexes)]) if (!colors.includes(h)) colors.push(h);
  const palette: PaletteSpec = { id, colors };
  assertValid(PaletteSpec, palette, `palette ${id}`);
  const ramps: Ramp[] = defs.map(([name, hexes, emissive]) => ({ name, indices: hexes.map((h) => colors.indexOf(h)), emissive: emissive === true }));
  const spec: RampSpec = { id, palette: id, ramps, outline: colors.indexOf('000000'), ink: colors.indexOf('0f0c0b') };
  assertValid(RampSpec, spec, `ramps ${id}`);
  const errs = validateRampSpec(spec, palette);
  if (errs.length) throw new Error(`ramps ${id}: ${errs.join('; ')}`);
  return { palette, ramps: spec };
}

const BUILT = Object.entries(STARTER).map(([id, defs]) => [id, build(id, defs)] as const);

export const PALETTES: Record<string, PaletteSpec> = Object.fromEntries(BUILT.map(([id, b]) => [id, b.palette]));
export const RAMP_SPECS: Record<string, RampSpec> = Object.fromEntries(BUILT.map(([id, b]) => [id, b.ramps]));
export const PALETTE_IDS = Object.keys(PALETTES);

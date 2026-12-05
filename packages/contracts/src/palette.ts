/** `.hex` palette I/O and RampSpec validation. RGB lookup happens once, at PNG encode. */
import { assertValid } from './schema.ts';
import { PaletteSpec, RampSpec } from './schemas.ts';

/** Parse artkit-style `.hex` text (one RRGGBB per line, optional leading #). Order is the palette index order. */
export function parseHex(text: string): string[] {
  const out: string[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim().replace(/^#/, '').toLowerCase();
    if (line.length === 0) continue;
    if (!/^[0-9a-f]{6}$/.test(line)) throw new Error(`bad .hex line: "${raw}"`);
    out.push(line);
  }
  return out;
}

/** Canonical `.hex` text for a palette (lowercase, LF, trailing newline). */
export function formatHex(colors: readonly string[]): string {
  return colors.join('\n') + '\n';
}

export function paletteFromHex(id: string, text: string): PaletteSpec {
  const p = { id, colors: parseHex(text) };
  assertValid(PaletteSpec, p, `palette ${id}`);
  return p;
}

export function hexToRgb(hex: string): [number, number, number] {
  const v = parseInt(hex, 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

/** RGB triples for a palette, 3 bytes per index. */
export function paletteRgb(p: PaletteSpec): Uint8Array {
  const out = new Uint8Array(p.colors.length * 3);
  for (let i = 0; i < p.colors.length; i++) out.set(hexToRgb(p.colors[i]), i * 3);
  return out;
}

/** Integer Rec.601 luma * 1000 (exact, no floats). */
export function luma1000(hex: string): number {
  const [r, g, b] = hexToRgb(hex);
  return 299 * r + 587 * g + 114 * b;
}

/** Problems with a RampSpec against its palette (empty = valid). */
export function validateRampSpec(ramp: RampSpec, palette: PaletteSpec): string[] {
  const errs: string[] = [];
  const n = palette.colors.length;
  if (ramp.palette !== palette.id) errs.push(`ramp spec ${ramp.id} targets palette ${ramp.palette}, got ${palette.id}`);
  if (ramp.outline >= n) errs.push(`outline index ${ramp.outline} is off the palette`);
  if (ramp.ink >= n) errs.push(`ink index ${ramp.ink} is off the palette`);
  for (const r of ramp.ramps) {
    let prev = -1;
    for (const i of r.indices) {
      if (i >= n) {
        errs.push(`ramp ${r.name}: index ${i} is off the palette`);
        continue;
      }
      const l = luma1000(palette.colors[i]);
      if (l <= prev) errs.push(`ramp ${r.name}: luma must rise strictly from dark to light (index ${i})`);
      prev = l;
    }
  }
  return errs;
}

/** Material id for a ramp name (throws if missing). */
export function materialId(ramp: RampSpec, name: string): number {
  const i = ramp.ramps.findIndex((r) => r.name === name);
  if (i < 0) throw new Error(`ramp spec ${ramp.id} has no ramp "${name}"`);
  return i;
}

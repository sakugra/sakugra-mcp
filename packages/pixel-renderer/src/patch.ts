/**
 * PixelPatch: hand-painted texels keyed to the geometry they were painted on.
 *
 * A patch names one cell (clip, direction, frame) and the SHA-256 of the FrameScene that cell
 * was rendered from. It is applied only when all four match what is being rendered. A patch
 * whose geometry hash differs is stale: it is reported and nothing of it is drawn. A patch is
 * all or nothing: one bad edit rejects the whole patch.
 *
 * Painted texels become KIND.patch with a neutral normal. They are not added to the export's
 * flagged texels: a lone painted texel is a colour island and gate 3 will say so.
 */
import { DIRS_8, hashFrameScene, type CameraSpec, type Dir, type FrameScene, type LookSpec, type PaletteSpec, type PixelPatch, type RampSpec } from '@sakugra/contracts';
import { confettiIslands, orphanTexels } from './checks.ts';
import { KIND, TRANSPARENT, type TexelEdit } from './kinds.ts';
import { renderCellWith, type CellResult, type StrokeModes } from './render.ts';
import { DEFAULT_OPTIONS, type RenderOptions } from './shade.ts';

/** The cell a patch is checked against. */
export interface PatchTarget {
  clip_id: string;
  dir: Dir;
  frame: number;
  /** hashFrameScene of the scene the cell is rendered from. */
  geometry_hash: string;
  cell_w: number;
  cell_h: number;
  /** Number of colours on the palette: edit indices must be below it. */
  palette_size: number;
}

export type PatchStatus = 'applied' | 'stale' | 'other_cell' | 'invalid';

export interface PatchReport {
  status: PatchStatus;
  /** Edits drawn: all of them when applied, otherwise 0. */
  applied: number;
  /** One sentence saying why. */
  reason: string;
}

export function patchTarget(scene: FrameScene, cam: CameraSpec, clip_id: string, dir: number | Dir, frame: number, palette: PaletteSpec): PatchTarget {
  return { clip_id, dir: typeof dir === 'number' ? DIRS_8[dir] : dir, frame, geometry_hash: hashFrameScene(scene), cell_w: cam.cell_w, cell_h: cam.cell_h, palette_size: palette.colors.length };
}

/** Decide whether a patch applies to a cell. Reads only; `status: 'applied'` means it would be drawn. */
export function checkPixelPatch(patch: PixelPatch, t: PatchTarget): PatchReport {
  const no = (status: PatchStatus, reason: string): PatchReport => ({ status, applied: 0, reason });
  if (patch.clip_id !== t.clip_id || patch.dir !== t.dir || patch.frame !== t.frame) {
    return no('other_cell', `patch is for ${patch.clip_id} ${patch.dir} frame ${patch.frame}, this cell is ${t.clip_id} ${t.dir} frame ${t.frame}`);
  }
  if (patch.geometry_hash !== t.geometry_hash) {
    return no('stale', `stale: painted on geometry ${patch.geometry_hash.slice(0, 12)}, the cell is now ${t.geometry_hash.slice(0, 12)}; not applied`);
  }
  if (patch.edits.length === 0) return no('invalid', 'patch has no edits');
  for (const e of patch.edits) {
    if (!Number.isInteger(e.x) || !Number.isInteger(e.y) || !Number.isInteger(e.index)) return no('invalid', `edit (${e.x}, ${e.y}) -> ${e.index} is not integer`);
    if (e.x < 1 || e.y < 1 || e.x > t.cell_w - 2 || e.y > t.cell_h - 2) return no('invalid', `edit (${e.x}, ${e.y}) is outside the cell or in its 1 px border`);
    if (e.index < -1 || e.index >= t.palette_size || e.index === TRANSPARENT) return no('invalid', `edit (${e.x}, ${e.y}) index ${e.index} is not on the palette (${t.palette_size} colours)`);
  }
  return { status: 'applied', applied: patch.edits.length, reason: `geometry ${t.geometry_hash.slice(0, 12)} matches` };
}

/** The edits of every patch that applies to the cell, in patch order (a later edit of the same texel wins), and one report per patch. */
export function resolvePatches(patches: readonly PixelPatch[], t: PatchTarget): { edits: TexelEdit[]; reports: PatchReport[] } {
  const edits: TexelEdit[] = [];
  const reports = patches.map((p) => {
    const r = checkPixelPatch(p, t);
    if (r.status === 'applied') for (const e of p.edits) edits.push({ x: e.x, y: e.y, index: e.index });
    return r;
  });
  return { edits, reports };
}

/**
 * Render a cell with its patches painted inside the kernel (after the orphan pass, before
 * normals and the anti-confetti pass). This is the path exports use.
 */
export function renderCellPatched(
  scene: FrameScene,
  cam: CameraSpec,
  dir: number,
  look: LookSpec,
  ramps: RampSpec,
  modes: StrokeModes,
  patches: readonly PixelPatch[],
  target: PatchTarget,
  opts: RenderOptions = DEFAULT_OPTIONS,
): { cell: CellResult; reports: PatchReport[] } {
  const { edits, reports } = resolvePatches(patches, target);
  return { cell: renderCellWith(scene, cam, dir, look, ramps, modes, edits.length ? { ...opts, edits } : opts), reports };
}

export interface PatchResult {
  /** A new cell when the patch applied; the input cell itself, untouched, when it did not. */
  cell: CellResult;
  report: PatchReport;
  /** After an applied patch: what the gates would count on this cell. */
  checks: { orphans: number; border: number; confetti: number } | null;
}

/**
 * Paint a patch onto a finished cell (editor preview). The input is never modified. The result
 * equals renderCellPatched except where a painted texel's neighbours needed their normals
 * re-cleaned; `checks.confetti` says whether that is the case (0 = identical rules hold).
 */
export function applyPixelPatch(cell: CellResult, patch: PixelPatch, target: PatchTarget): PatchResult {
  const report = checkPixelPatch(patch, target);
  if (report.status !== 'applied') return { cell, report, checks: null };
  const out: CellResult = {
    ...cell,
    index: cell.index.slice(),
    normal: cell.normal.slice(),
    kind: cell.kind.slice(),
    part: cell.part.slice(),
    rule: cell.rule ? cell.rule.slice() : undefined,
  };
  for (const e of patch.edits) {
    const k = e.y * cell.w + e.x;
    if (e.index < 0) {
      out.index[k] = TRANSPARENT;
      out.kind[k] = KIND.none;
      out.part[k] = -1;
    } else {
      out.index[k] = e.index;
      out.kind[k] = KIND.patch;
    }
    out.normal[k * 3] = 128;
    out.normal[k * 3 + 1] = 128;
    out.normal[k * 3 + 2] = 255;
  }
  const [orphans, border] = orphanTexels(out);
  return { cell: out, report, checks: { orphans, border, confetti: confettiIslands(out) } };
}

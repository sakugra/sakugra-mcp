/**
 * Sheet assembly: 8 rows (DIRS_8) x N key columns of `<anim>.png`, `<anim>_n.png`,
 * `<anim>_e.png`, plus the ExportManifest and the pixel half of ExportTelemetry.
 */
import {
  DIRS_8,
  SCHEMA_VERSION,
  assertValid,
  encodePng,
  ExportManifest,
  formatHex,
  hashFrameScene,
  paletteRgb,
  sha256Hex,
  utf8,
  type CameraSpec,
  type FrameScene,
  type LookSpec,
  type PaletteSpec,
  type PixelPatch,
  type RampSpec,
} from '@sakugra/contracts';
import { checkPixelPatch, type PatchReport, type PatchTarget } from './patch.ts';
import type { TexelEdit } from './kinds.ts';
import { projectSceneInto, type Projected } from './raster.ts';
import { KIND, TRANSPARENT, decideStrokeModesProjected, renderCellWith, type CellResult } from './render.ts';
import { DEFAULT_OPTIONS, type RenderOptions } from './shade.ts';

export interface SheetJob {
  character: string;
  anim: string;
  weapon: string | null;
  /** Every WeaponSpec id drawn, when the weapon is a set (written to `manifest.weapons`). Its first entry must be `weapon`. */
  weapons?: string[];
  camera: CameraSpec;
  look: LookSpec;
  palette: PaletteSpec;
  ramps: RampSpec;
  /** One FrameScene per key column. */
  scenes: FrameScene[];
  fps: number;
  loop: boolean;
  base_tick_ms: number;
  rel_durations: number[];
  key_flags: { contact_l: boolean; contact_r: boolean; hit: boolean; smear: boolean }[];
  seed: number;
  /** Kernel options outside the frozen LookSpec. Omitted = the Stage 1 behaviour. */
  options?: RenderOptions;
  /**
   * Hand-painted texels. A patch is drawn only in the cell it names (clip = `anim`, direction,
   * frame = column) and only when its geometry hash equals that column's FrameScene hash.
   */
  patches?: PixelPatch[];
}

export interface SheetResult {
  columns: number;
  /** cells[row][column] */
  cells: CellResult[][];
  width: number;
  height: number;
  diffuseRgba: Uint8Array;
  normalRgba: Uint8Array;
  emissionRgba: Uint8Array;
  hasEmission: boolean;
  inkPairs: Record<string, number>;
  flaggedTexels: [number, number, number, number][];
  strokeModes: Record<string, ('mesh' | 'stroke')[]>;
  /** Cells [row, column] whose emission was drawn by the through-glow rule (every emitter hidden). */
  occludedEmitterCells: [number, number][];
  /** One report per `SheetJob.patches` entry, in order (present only when the job has patches). */
  patchReports?: PatchReport[];
}

/** RGBA of one cell's diffuse layer (used for per-cell hashes and plates). */
export function cellRgba(cell: CellResult, rgb: Uint8Array): Uint8Array {
  const out = new Uint8Array(cell.w * cell.h * 4);
  for (let k = 0; k < cell.w * cell.h; k++) {
    const i = cell.index[k];
    if (i === TRANSPARENT) continue;
    out[k * 4] = rgb[i * 3];
    out[k * 4 + 1] = rgb[i * 3 + 1];
    out[k * 4 + 2] = rgb[i * 3 + 2];
    out[k * 4 + 3] = 255;
  }
  return out;
}

/** Pooled projections, one per sheet column. */
const sheetProj: Projected[] = [];

export function renderSheet(job: SheetJob): SheetResult {
  const { camera: cam, scenes } = job;
  const columns = scenes.length;
  const W = cam.cell_w;
  const H = cam.cell_h;
  const width = W * columns;
  const height = H * 8;
  const rgb = paletteRgb(job.palette);
  const diffuseRgba = new Uint8Array(width * height * 4);
  const normalRgba = new Uint8Array(width * height * 4);
  const emissionRgba = new Uint8Array(width * height * 4);
  const cells: CellResult[][] = [];
  const inkPairs: Record<string, number> = {};
  const flaggedTexels: [number, number, number, number][] = [];
  const strokeModes: Record<string, ('mesh' | 'stroke')[]> = {};
  const occludedEmitterCells: [number, number][] = [];
  let hasEmission = false;
  const opts = job.options ?? DEFAULT_OPTIONS;
  const patches = job.patches && job.patches.length > 0 ? job.patches : null;
  const patchReports: PatchReport[] | undefined = patches?.map((p) => ({ status: 'other_cell' as const, applied: 0, reason: `no cell of this sheet is ${p.clip_id} ${p.dir} frame ${p.frame}` }));
  const colHash: string[] = [];
  for (let row = 0; row < 8; row++) {
    // One projection per column, shared by the mesh/stroke decision and the cell render.
    for (let col = 0; col < columns; col++) sheetProj[col] = projectSceneInto(scenes[col], cam, row, sheetProj[col]);
    const modes = decideStrokeModesProjected(scenes, sheetProj, cam);
    for (const [g, m] of modes) (strokeModes[String(g)] ??= []).push(m);
    const rowCells: CellResult[] = [];
    for (let col = 0; col < columns; col++) {
      let cellOpts = opts;
      if (patches && patchReports) {
        let edits: TexelEdit[] | null = null;
        let target: PatchTarget | null = null;
        for (let i = 0; i < patches.length; i++) {
          const pt = patches[i];
          if (pt.clip_id !== job.anim || pt.dir !== DIRS_8[row] || pt.frame !== col) continue;
          target ??= { clip_id: job.anim, dir: DIRS_8[row], frame: col, geometry_hash: (colHash[col] ??= hashFrameScene(scenes[col])), cell_w: W, cell_h: H, palette_size: job.palette.colors.length };
          patchReports[i] = checkPixelPatch(pt, target);
          if (patchReports[i].status === 'applied') for (const e of pt.edits) (edits ??= []).push({ x: e.x, y: e.y, index: e.index });
        }
        if (edits) cellOpts = { ...opts, edits };
      }
      const cell = renderCellWith(scenes[col], cam, row, job.look, job.ramps, modes, cellOpts, sheetProj[col]);
      rowCells.push(cell);
      if (cell.throughGlow) occludedEmitterCells.push([row, col]);
      for (const k of Object.keys(cell.inkPairs).sort()) inkPairs[k] = (inkPairs[k] ?? 0) + cell.inkPairs[k];
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const k = y * W + x;
          const o = ((row * H + y) * width + col * W + x) * 4;
          const i = cell.index[k];
          if (i !== TRANSPARENT) {
            diffuseRgba[o] = rgb[i * 3];
            diffuseRgba[o + 1] = rgb[i * 3 + 1];
            diffuseRgba[o + 2] = rgb[i * 3 + 2];
            diffuseRgba[o + 3] = 255;
            normalRgba[o] = cell.normal[k * 3];
            normalRgba[o + 1] = cell.normal[k * 3 + 1];
            normalRgba[o + 2] = cell.normal[k * 3 + 2];
            normalRgba[o + 3] = 255;
            if (cell.kind[k] === KIND.stroke || cell.kind[k] === KIND.glow_stroke) flaggedTexels.push([row, col, x, y]);
          }
          const e = cell.emission[k];
          if (e !== TRANSPARENT) {
            emissionRgba[o] = rgb[e * 3];
            emissionRgba[o + 1] = rgb[e * 3 + 1];
            emissionRgba[o + 2] = rgb[e * 3 + 2];
            emissionRgba[o + 3] = 255;
            hasEmission = true;
          }
        }
      }
    }
    cells.push(rowCells);
  }
  const result: SheetResult = { columns, cells, width, height, diffuseRgba, normalRgba, emissionRgba, hasEmission, inkPairs, flaggedTexels, strokeModes, occludedEmitterCells };
  if (patchReports) result.patchReports = patchReports;
  return result;
}

export interface SheetExport {
  files: Record<string, Uint8Array>;
  manifest: ExportManifest;
  sheet: SheetResult;
}

/** Canonical JSON bytes: 2-space indent, LF, trailing newline. */
export function jsonBytes(v: unknown): Uint8Array {
  return utf8(JSON.stringify(v, null, 2) + '\n');
}

/** Render a sheet and encode `<anim>.png`, `<anim>_n.png`, `<anim>_e.png` and `manifest.json`. */
export function exportSheet(job: SheetJob): SheetExport {
  const sheet = renderSheet(job);
  const files: Record<string, Uint8Array> = {};
  const diffuse = encodePng(sheet.width, sheet.height, sheet.diffuseRgba);
  const normal = encodePng(sheet.width, sheet.height, sheet.normalRgba);
  files[`${job.anim}.png`] = diffuse;
  files[`${job.anim}_n.png`] = normal;
  let emissionRef: { path: string; sha256: string } | null = null;
  if (sheet.hasEmission) {
    const emission = encodePng(sheet.width, sheet.height, sheet.emissionRgba);
    files[`${job.anim}_e.png`] = emission;
    emissionRef = { path: `${job.anim}_e.png`, sha256: sha256Hex(emission) };
  }
  const anchors: ExportManifest['anchors'] = {};
  const names = new Set<string>();
  for (const row of sheet.cells) for (const cell of row) for (const n of Object.keys(cell.anchors)) names.add(n);
  for (const n of [...names].sort()) {
    anchors[n] = sheet.cells.map((row) => row.map((cell) => (cell.anchors[n] ? (cell.anchors[n] as [number, number]) : null)));
  }
  const manifest: ExportManifest = {
    schema_version: SCHEMA_VERSION,
    generator: 'sakugra',
    character: job.character,
    anim: job.anim,
    weapon: job.weapon,
    ...(job.weapons ? { weapons: [...job.weapons] } : {}),
    cell: [job.camera.cell_w, job.camera.cell_h],
    columns: sheet.columns,
    rows: [...DIRS_8],
    origin_px: [job.camera.origin_px[0], job.camera.origin_px[1]],
    ground_y_px: job.camera.ground_y_px,
    metres_per_texel: job.camera.metres_per_texel,
    fps: job.fps,
    loop: job.loop,
    base_tick_ms: job.base_tick_ms,
    rel_durations: job.rel_durations,
    palette: job.palette.id,
    palette_sha256: sha256Hex(utf8(formatHex(job.palette.colors))),
    look: job.look.id,
    shading_mode: job.look.shading_mode,
    seed: job.seed,
    files: { diffuse: { path: `${job.anim}.png`, sha256: sha256Hex(diffuse) }, normal: { path: `${job.anim}_n.png`, sha256: sha256Hex(normal) }, emission: emissionRef },
    frame_scene_sha256: job.scenes.map((s) => hashFrameScene(s)),
    key_flags: job.key_flags,
    anchors,
  };
  assertValid(ExportManifest, manifest, 'manifest');
  files['manifest.json'] = jsonBytes(manifest);
  return { files, manifest, sheet };
}

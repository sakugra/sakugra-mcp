/**
 * sakugra-gate: the eight mechanical gates of ARCHITECTURE.md Section 5 as pure
 * functions over decoded export data. Anything that needs a process (stripcheck,
 * a second Node run, a browser worker, Godot) is passed in as plain results, so every
 * gate can be driven by a negative test that injects the violation it must catch.
 */
import { join } from 'node:path';
import { GATE_NAMES, LIGHT_SWEEP, sha256Hex, type ExportManifest, type ExportTelemetry, type GateResult, type Image } from '@sakugra/contracts';

export * from './acousticSight.ts';
export * from './gate9.ts';
export * from './gate10Readability.ts';

export interface ExportData {
  manifest: ExportManifest;
  telemetry: ExportTelemetry;
  diffuse: Image;
  normal: Image | null;
  emission: Image | null;
  /** SHA-256 of every file in the export directory, by file name. */
  fileHashes: Record<string, string>;
}

type Metrics = Record<string, number | string | boolean>;

function result(id: number, failures: string[], metrics: Metrics, skip?: string): GateResult {
  const capped = failures.length > 12 ? [...failures.slice(0, 12), `... and ${failures.length - 12} more`] : failures;
  if (skip && failures.length === 0) return { id, name: GATE_NAMES[id - 1], status: 'skip', metrics: { ...metrics, skipped: skip }, failures: [] };
  return { id, name: GATE_NAMES[id - 1], status: failures.length ? 'fail' : 'pass', metrics, failures: capped };
}

const cellOf = (m: ExportManifest): [number, number] => [m.cell[0], m.cell[1]];

function sheetSizeProblems(d: ExportData): string[] {
  const [W, H] = cellOf(d.manifest);
  const out: string[] = [];
  for (const [name, im] of [['diffuse', d.diffuse], ['normal', d.normal], ['emission', d.emission]] as const) {
    if (im && (im.width !== W * d.manifest.columns || im.height !== H * 8)) out.push(`${name} sheet is ${im.width}x${im.height}, expected ${W * d.manifest.columns}x${H * 8}`);
  }
  return out;
}

/** RGBA of one cell. */
export function cellPixels(im: Image, W: number, H: number, row: number, col: number): Uint8Array {
  const out = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    const o = ((row * H + y) * im.width + col * W) * 4;
    out.set(im.rgba.subarray(o, o + W * 4), y * W * 4);
  }
  return out;
}

/** One row of a grid sheet as a horizontal strip image (what stripcheck expects). */
export function sliceRow(im: Image, H: number, row: number): Image {
  return { width: im.width, height: H, rgba: im.rgba.slice(row * H * im.width * 4, (row + 1) * H * im.width * 4) };
}

// ------------------------------------------------------------------ gate 1

export interface StripcheckLine {
  /** `diffuse` or `emission`, and the DIRS_8 row index the strip was sliced from. */
  sheet: string;
  row: number;
  pass: boolean;
  detail: string;
}

/** Gate 1: every row strip of `<anim>.png` and `<anim>_e.png` passed the unmodified stripcheck. */
export function gate1Stripcheck(d: ExportData, lines: StripcheckLine[] | { error: string }, paletteFileSha: string | null): GateResult {
  const failures: string[] = [...sheetSizeProblems(d)];
  if (paletteFileSha === null) failures.push(`palette file for "${d.manifest.palette}" is missing`);
  else if (paletteFileSha !== d.manifest.palette_sha256) failures.push('palette .hex on disk does not match manifest.palette_sha256');
  if ('error' in lines) {
    failures.push(`stripcheck did not run: ${lines.error}`);
    return result(1, failures, { strips: 0 });
  }
  const want = 8 * (d.emission ? 2 : 1);
  if (lines.length !== want) failures.push(`stripcheck reported ${lines.length} strips, expected ${want}`);
  for (const l of lines) if (!l.pass) failures.push(`${l.sheet} row ${l.row}: ${l.detail}`);
  return result(1, failures, { strips: lines.length, emission_sheet: d.emission !== null });
}

/** Parse stripcheck stdout ("PASS path" / "FAIL path: reasons") against the strips we sent, in order. */
export function parseStripcheck(stdout: string, sent: { sheet: string; row: number }[]): StripcheckLine[] {
  const rows = stdout.split(/\r?\n/).filter((l) => l.startsWith('PASS ') || l.startsWith('FAIL '));
  return rows.map((l, i) => ({ sheet: sent[i]?.sheet ?? '?', row: sent[i]?.row ?? -1, pass: l.startsWith('PASS '), detail: l.startsWith('FAIL ') ? l.replace(/^FAIL .*?\.png: /, '') : '' }));
}

// ------------------------------------------------------------------ gate 2

export interface HashRun {
  label: string;
  hashes?: Record<string, string>;
  error?: string;
  /** True when the run was deliberately not attempted (reported as skip, never as pass). */
  skipped?: boolean;
}

/** Gate 2: the files on disk, two fresh Node CLI runs and one browser Web Worker run all hash the same. */
export function gate2Determinism(d: ExportData, runs: HashRun[]): GateResult {
  const failures: string[] = [];
  const names = Object.keys(d.fileHashes).filter((n) => n !== 'gate_report.json').sort();
  for (const [kind, ref] of Object.entries(d.manifest.files)) {
    if (ref && d.fileHashes[ref.path] !== ref.sha256) failures.push(`manifest.files.${kind} hash does not match ${ref.path} on disk`);
  }
  let compared = 0;
  let skipped = '';
  for (const run of runs) {
    if (run.skipped) {
      skipped = `${run.label} not run`;
      continue;
    }
    if (!run.hashes) {
      failures.push(`${run.label}: ${run.error ?? 'no result'}`);
      continue;
    }
    const got = Object.keys(run.hashes).sort();
    if (got.join() !== names.join()) failures.push(`${run.label}: file set differs (${got.join(', ')} vs ${names.join(', ')})`);
    for (const n of names) {
      if (run.hashes[n] !== undefined && run.hashes[n] !== d.fileHashes[n]) failures.push(`${run.label}: ${n} hashes ${run.hashes[n].slice(0, 12)}, disk has ${d.fileHashes[n].slice(0, 12)}`);
    }
    compared++;
  }
  const nodeRuns = runs.filter((r) => r.label.startsWith('node') && r.hashes).length;
  if (nodeRuns < 2) failures.push(`needs two Node CLI runs, got ${nodeRuns}`);
  return result(2, failures, { files: names.length, runs_compared: compared, node_runs: nodeRuns, browser_run: runs.some((r) => r.label.startsWith('browser') && !!r.hashes) }, skipped || undefined);
}

// ------------------------------------------------------------------ gate 3

/** Gate 3: zero unflagged 1-texel colour islands in the diffuse sheet; zero opaque texels in any cell's 1 px border. */
export function gate3OrphansClearance(d: ExportData): GateResult {
  const failures: string[] = [...sheetSizeProblems(d)];
  if (failures.length) return result(3, failures, {});
  const [W, H] = cellOf(d.manifest);
  const cols = d.manifest.columns;
  const flagged = new Set(d.telemetry.flagged_texels.map((f) => `${f[0]},${f[1]},${f[2]},${f[3]}`));
  let orphans = 0;
  let border = 0;
  const im = d.diffuse;
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < cols; col++) {
      const at = (x: number, y: number): number => ((row * H + y) * im.width + col * W + x) * 4;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const o = at(x, y);
          if (im.rgba[o + 3] === 0) continue;
          let same = false;
          for (let dy = -1; dy <= 1 && !same; dy++) {
            for (let dx = -1; dx <= 1 && !same; dx++) {
              if ((!dx && !dy) || x + dx < 0 || x + dx >= W || y + dy < 0 || y + dy >= H) continue;
              const q = at(x + dx, y + dy);
              same = im.rgba[q + 3] !== 0 && im.rgba[q] === im.rgba[o] && im.rgba[q + 1] === im.rgba[o + 1] && im.rgba[q + 2] === im.rgba[o + 2];
            }
          }
          if (!same && !flagged.has(`${row},${col},${x},${y}`)) {
            orphans++;
            failures.push(`orphan texel at row ${row} col ${col} (${x}, ${y})`);
          }
        }
      }
      for (const [name, sheet] of [['diffuse', d.diffuse], ['normal', d.normal], ['emission', d.emission]] as const) {
        if (!sheet) continue;
        const a = (x: number, y: number): number => sheet.rgba[((row * H + y) * sheet.width + col * W + x) * 4 + 3];
        let n = 0;
        for (let x = 0; x < W; x++) n += (a(x, 0) ? 1 : 0) + (a(x, H - 1) ? 1 : 0);
        for (let y = 1; y < H - 1; y++) n += (a(0, y) ? 1 : 0) + (a(W - 1, y) ? 1 : 0);
        if (n) {
          border += n;
          failures.push(`${name} row ${row} col ${col}: ${n} opaque texels in the 1 px cell border`);
        }
      }
    }
  }
  // Contract 2.1.0: a halo weapon carries its head clearance; the ball and the chain must keep the required gap.
  const halo = d.telemetry.halo;
  const metrics: Record<string, number | string | boolean> = { orphans, border_texels: border, flagged_texels: flagged.size, cell: `${W}x${H}` };
  if (halo) {
    metrics.halo_ball_gap_m = Math.round(halo.ball_gap_m * 1e4) / 1e4;
    metrics.halo_chain_gap_m = Math.round(halo.chain_gap_m * 1e4) / 1e4;
    metrics.halo_required_m = halo.required_m;
    if (halo.ball_gap_m < halo.required_m) failures.push(`halo ball passes ${halo.ball_gap_m.toFixed(3)} m from the head (needs >= ${halo.required_m} m)`);
    if (halo.chain_gap_m < halo.required_m) failures.push(`halo chain passes ${halo.chain_gap_m.toFixed(3)} m from the head (needs >= ${halo.required_m} m)`);
  }
  return result(3, failures, metrics);
}

// ------------------------------------------------------------------ gate 4

export const MIN_WIDTH_RATIO = 0.85;

/** Gate 4: every loft span keeps >= 85% of its rest width; no occlusion ink inside a single occlusion group. */
export function gate4LimbWidthSeams(d: ExportData): GateResult {
  const failures: string[] = [];
  let worst = Infinity;
  if (d.telemetry.limb_rings.length === 0) failures.push('telemetry has no limb_rings to check');
  for (const r of d.telemetry.limb_rings) {
    const ratio = r.min_width_m / r.rest_width_m;
    worst = Math.min(worst, ratio);
    if (ratio < MIN_WIDTH_RATIO) failures.push(`${r.tube} span ${r.ring}: ${(ratio * 100).toFixed(1)}% of rest width (needs >= 85%)`);
  }
  let seam = 0;
  for (const key of Object.keys(d.telemetry.ink_pairs)) {
    const [a, b] = key.split('-');
    if (a === b && d.telemetry.ink_pairs[key] > 0) {
      seam += d.telemetry.ink_pairs[key];
      failures.push(`${d.telemetry.ink_pairs[key]} occlusion-ink texels inside occlusion group ${a} (interior seam)`);
    }
  }
  return result(4, failures, { spans: d.telemetry.limb_rings.length, min_width_ratio: worst === Infinity ? 0 : Math.round(worst * 1e4) / 1e4, interior_seam_texels: seam });
}

// ------------------------------------------------------------------ gate 5

export const N_MIN_FLOOR = 8;

/** Gate 5: every consecutive key pair changes >= N_min texels in all 8 directions. */
export function gate5Motion(d: ExportData): GateResult {
  const failures: string[] = [...sheetSizeProblems(d)];
  if (failures.length) return result(5, failures, {});
  const [W, H] = cellOf(d.manifest);
  const cols = d.manifest.columns;
  const nMin = d.telemetry.motion_n_min;
  if (nMin < N_MIN_FLOOR) failures.push(`motion_n_min ${nMin} is below the gate floor ${N_MIN_FLOOR}`);
  if (cols < 2) return result(5, failures, { pairs: 0 }, 'single-frame sheet');
  let least = Infinity;
  let pairs = 0;
  for (let row = 0; row < 8; row++) {
    const last = d.manifest.loop ? cols : cols - 1;
    for (let c = 0; c < last; c++) {
      const a = cellPixels(d.diffuse, W, H, row, c);
      const b = cellPixels(d.diffuse, W, H, row, (c + 1) % cols);
      let changed = 0;
      for (let k = 0; k < W * H; k++) if (a[k * 4] !== b[k * 4] || a[k * 4 + 1] !== b[k * 4 + 1] || a[k * 4 + 2] !== b[k * 4 + 2] || a[k * 4 + 3] !== b[k * 4 + 3]) changed++;
      least = Math.min(least, changed);
      pairs++;
      if (changed < nMin) failures.push(`row ${row}: keys ${c} -> ${(c + 1) % cols} change ${changed} texels (needs >= ${nMin})`);
    }
  }
  return result(5, failures, { pairs, n_min: nMin, least_changed: least });
}

// ------------------------------------------------------------------ gate 6

export const NYQUIST_MAX = 0.05;
export const LOOP_RESIDUAL_MAX_TEXELS = 1e-5;

/** Gate 6: frame 0 re-rendered after +T and +2T is byte-identical in all 8 directions; no flutter. */
export function gate6LoopFixedPoint(d: ExportData): GateResult {
  if (!d.manifest.loop) return result(6, [], {}, 'clip does not loop');
  const failures: string[] = [...sheetSizeProblems(d)];
  const loop = d.telemetry.loop;
  if (!loop) {
    failures.push('looping clip has no telemetry.loop proof');
    return result(6, failures, {});
  }
  if (failures.length) return result(6, failures, {});
  const [W, H] = cellOf(d.manifest);
  let matched = 0;
  for (let row = 0; row < 8; row++) {
    const disk = sha256Hex(cellPixels(d.diffuse, W, H, row, 0));
    if (loop.frame0_after_T_sha256[row] !== disk) failures.push(`row ${row}: frame 0 after +T differs from the sheet`);
    else matched++;
    if (loop.frame0_after_2T_sha256[row] !== disk) failures.push(`row ${row}: frame 0 after +2T differs from the sheet (period-doubling residue)`);
  }
  if (loop.residual_2T_texels >= LOOP_RESIDUAL_MAX_TEXELS) failures.push(`2T residual ${loop.residual_2T_texels.toExponential(2)} texels (needs < ${LOOP_RESIDUAL_MAX_TEXELS})`);
  let nyq = 0;
  let res = 0;
  for (const c of d.telemetry.cloth) {
    nyq = Math.max(nyq, c.tip_nyquist_ratio);
    res = Math.max(res, c.residual_texels);
    if (c.tip_nyquist_ratio >= NYQUIST_MAX) failures.push(`${c.spec_id}: tip energy above Nyquist is ${(c.tip_nyquist_ratio * 100).toFixed(1)}% (needs < 5%)`);
    if (c.converged === false) failures.push(`${c.spec_id}: the cloth solver reports the orbit did not converge`);
    if (c.residual_texels >= LOOP_RESIDUAL_MAX_TEXELS) failures.push(`${c.spec_id}: orbit residual ${c.residual_texels.toExponential(2)} texels (needs < ${LOOP_RESIDUAL_MAX_TEXELS})`);
  }
  return result(6, failures, { rows_matched: matched, residual_2T_texels: loop.residual_2T_texels, max_orbit_residual_texels: res, max_tip_nyquist_ratio: Math.round(nyq * 1e5) / 1e5, cloth_pieces: d.telemetry.cloth.length });
}

// ------------------------------------------------------------------ gate 7

export const SWEEP_ANGLES = LIGHT_SWEEP.angles;
const LIGHT_Z = LIGHT_SWEEP.light_z;
const LIT_THRESHOLD = LIGHT_SWEEP.lit_threshold;
const C16 = LIGHT_SWEEP.cos;

/** Gate 7: `_n.png` mask equals the diffuse mask, normals are unit and in the +Z hemisphere, and a 16-angle light sweep leaves no 1-texel lit/shadow islands. */
export function gate7Normals(d: ExportData): GateResult {
  const failures: string[] = [...sheetSizeProblems(d)];
  if (!d.normal) {
    failures.push('export has no normal sheet');
    return result(7, failures, {});
  }
  if (failures.length) return result(7, failures, {});
  const [W, H] = cellOf(d.manifest);
  const cols = d.manifest.columns;
  const n = d.normal;
  let maskDiff = 0;
  let badUnit = 0;
  let badHemi = 0;
  let confetti = 0;
  let texels = 0;
  const total = n.width * n.height;
  for (let k = 0; k < total; k++) {
    const a = n.rgba[k * 4 + 3];
    if (a !== d.diffuse.rgba[k * 4 + 3]) maskDiff++;
    if (a === 0) continue;
    texels++;
    const x = n.rgba[k * 4] / 127.5 - 1, y = n.rgba[k * 4 + 1] / 127.5 - 1, z = n.rgba[k * 4 + 2] / 127.5 - 1;
    const len = Math.sqrt(x * x + y * y + z * z);
    if (Math.abs(len - 1) > 0.03) badUnit++;
    if (n.rgba[k * 4 + 2] < 128) badHemi++;
  }
  if (maskDiff) failures.push(`${maskDiff} texels where the normal alpha mask differs from the diffuse mask`);
  if (badUnit) failures.push(`${badUnit} normals are not unit length`);
  if (badHemi) failures.push(`${badHemi} normals point away from the viewer (B < 128)`);
  const lit = new Int8Array(W * H);
  const norm = 1 / Math.sqrt(1 + LIGHT_Z * LIGHT_Z);
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < cols; col++) {
      for (let ang = 0; ang < SWEEP_ANGLES; ang++) {
        const lx = C16[ang] * norm, ly = C16[(ang + 12) % 16] * norm, lz = LIGHT_Z * norm;
        // state: -1 = not part of the test (transparent or neutral ink/outline normal), 0 = shadow, 1 = lit
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const o = ((row * H + y) * n.width + col * W + x) * 4;
            const r = n.rgba[o], g = n.rgba[o + 1], b = n.rgba[o + 2];
            if (n.rgba[o + 3] === 0 || (r === 128 && g === 128 && b === 255)) lit[y * W + x] = -1;
            else lit[y * W + x] = (r / 127.5 - 1) * lx + (g / 127.5 - 1) * ly + (b / 127.5 - 1) * lz > LIT_THRESHOLD ? 1 : 0;
          }
        }
        for (let y = 1; y < H - 1; y++) {
          for (let x = 1; x < W - 1; x++) {
            const s = lit[y * W + x];
            if (s < 0) continue;
            let peers = 0;
            let same = 0;
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                const q = lit[(y + dy) * W + x + dx];
                if (q < 0) continue;
                peers++;
                if (q === s) same++;
              }
            }
            if (peers >= 3 && same === 0) {
              confetti++;
              if (confetti <= 6) failures.push(`light angle ${ang * 22.5} deg: 1-texel ${s ? 'lit' : 'shadow'} island at row ${row} col ${col} (${x}, ${y})`);
            }
          }
        }
      }
    }
  }
  if (confetti > 6) failures.push(`${confetti} confetti islands in total`);
  return result(7, failures, { texels, mask_mismatch: maskDiff, non_unit: badUnit, wrong_hemisphere: badHemi, confetti_islands: confetti, sweep_angles: SWEEP_ANGLES });
}

// ------------------------------------------------------------------ gate 8

export interface GodotRun {
  exitCode: number | null;
  output: string;
  error?: string;
  skipped?: string;
}

export const CALIB_CHECKS = ['canvas_texture_normal_x', 'canvas_texture_normal_y', 'canvas_texture_flip_h', 'atlas_texture_slice', 'emission_shader_bypass'] as const;

const normPath = (p: string): string => p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();

/**
 * Gate 8: the fail-safe Godot calibration script printed PASS for every engine check and
 * exited 0. With `target`, Godot must also have loaded that export's sheets and reproduced
 * every cell pixel-exactly through AtlasTexture over CanvasTexture.
 */
export function gate8Godot(run: GodotRun, target?: string): GateResult {
  if (run.skipped) return result(8, [], {}, run.skipped);
  const failures: string[] = [];
  if (run.error) failures.push(`Godot did not run: ${run.error}`);
  const lines = run.output.split(/\r?\n/).map((l) => l.trim());
  const metrics: Metrics = { exit_code: run.exitCode ?? -1 };
  for (const name of CALIB_CHECKS) {
    const line = lines.find((l) => l.startsWith(`CALIB ${name} `));
    if (!line) failures.push(`check ${name} did not report`);
    else if (!line.startsWith(`CALIB ${name} PASS`)) failures.push(line);
    metrics[name] = line ? line.slice(`CALIB ${name} `.length) : 'missing';
  }
  for (const l of lines) if (l.startsWith('CALIB_FAIL')) failures.push(l);
  if (target !== undefined) {
    const want = normPath(target);
    // "CALIB_EXPORT PASS|FAIL <dir> detail": match on the directory prefix so paths with spaces work.
    const line = lines.find((l) => /^CALIB_EXPORT (PASS|FAIL) /.test(l) && (normPath(l.slice(18)) + ' ').startsWith(want + ' '));
    if (!line) failures.push('Godot did not load this export (no CALIB_EXPORT line)');
    else if (!line.startsWith('CALIB_EXPORT PASS ')) failures.push(line);
    metrics.export_cells = line ? Number(/cells=(\d+)/.exec(line)?.[1] ?? 0) : 0;
    metrics.export_check = line ? line.slice(18 + want.length).trim() : 'missing';
  }
  if (!lines.includes('CALIB_DONE PASS')) failures.push('script did not reach CALIB_DONE PASS');
  if (run.exitCode !== 0) failures.push(`Godot exit code ${run.exitCode}`);
  const version = lines.find((l) => l.startsWith('CALIB_VERSION '));
  if (version) metrics.godot_version = version.slice('CALIB_VERSION '.length);
  const mode = lines.find((l) => l.startsWith('CALIB_RENDERER '));
  if (mode) metrics.renderer = mode.slice('CALIB_RENDERER '.length);
  return result(8, [...new Set(failures)], metrics);
}

// ------------------------------------------------------------------ sprite seam audit

export interface SeamAuditOptions {
  /** 8-connected opaque islands allowed per cell (default 1: the figure is one piece). */
  maxIslands?: number;
  /** Transparent rows allowed between a cell's first and last opaque row (default 0: no horizontal cut line). */
  maxEmptyRows?: number;
  /** Expected total cell count (e.g. 552); a mismatch fails. Default: derived from the grid, unchecked. */
  expectedCells?: number;
  /** An all-transparent cell is a vanished figure and fails unless this is true. */
  allowEmptyCells?: boolean;
}

export interface SeamAuditResult {
  status: 'pass' | 'fail';
  cells: number;
  clipped: number;
  split: number;
  seams: number;
  failures: string[];
}

/**
 * Sprite sheet seam audit over every cell of a decoded RGBA grid (cell count = (width / W) x (height / H)):
 * clipped cells (an opaque texel on the 1 px border), orphan islands (more than `maxIslands` 8-connected
 * opaque pieces) and seams (transparent rows cutting the figure).
 */
export function gateSpriteSeamAudit(sheet: Image, cell: readonly [number, number], o: SeamAuditOptions = {}): SeamAuditResult {
  const [W, H] = cell;
  const { maxIslands = 1, maxEmptyRows = 0 } = o;
  const failures: string[] = [];
  let clipped = 0, split = 0, seams = 0;
  if (W <= 0 || H <= 0 || sheet.width % W || sheet.height % H) {
    return { status: 'fail', cells: 0, clipped, split, seams, failures: [`sheet ${sheet.width}x${sheet.height} is not a whole grid of ${W}x${H} cells`] };
  }
  const cols = sheet.width / W, rows = sheet.height / H;
  if (o.expectedCells !== undefined && cols * rows !== o.expectedCells) failures.push(`sheet holds ${cols * rows} cells, expected ${o.expectedCells}`);
  const seen = new Uint8Array(W * H);
  const stack: number[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const name = `row ${r} col ${c}`;
      const opaque = (x: number, y: number): boolean => sheet.rgba[((r * H + y) * sheet.width + c * W + x) * 4 + 3] !== 0;
      seen.fill(0);
      let islands = 0, any = false, border = false, top = H, bottom = -1;
      const rowHas = new Uint8Array(H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (!opaque(x, y)) continue;
          any = true;
          rowHas[y] = 1;
          top = Math.min(top, y);
          bottom = Math.max(bottom, y);
          if (x === 0 || y === 0 || x === W - 1 || y === H - 1) border = true;
          if (seen[y * W + x]) continue;
          islands++;
          seen[y * W + x] = 1;
          stack.push(y * W + x);
          while (stack.length) {
            const k = stack.pop()!;
            const kx = k % W, ky = (k - kx) / W;
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const nx = kx + dx, ny = ky + dy;
                if (nx < 0 || ny < 0 || nx >= W || ny >= H || seen[ny * W + nx] || !opaque(nx, ny)) continue;
                seen[ny * W + nx] = 1;
                stack.push(ny * W + nx);
              }
            }
          }
        }
      }
      if (!any) {
        if (!o.allowEmptyCells) failures.push(`${name}: empty cell`);
        continue;
      }
      let empty = 0;
      for (let y = top; y <= bottom; y++) if (!rowHas[y]) empty++;
      if (border) {
        clipped++;
        failures.push(`${name}: opaque texels on the cell border (clipped)`);
      }
      if (islands > maxIslands) {
        split++;
        failures.push(`${name}: ${islands} separate islands (allowed ${maxIslands})`);
      }
      if (empty > maxEmptyRows) {
        seams++;
        failures.push(`${name}: ${empty} transparent rows cut the figure (allowed ${maxEmptyRows})`);
      }
    }
  }
  return { status: failures.length ? 'fail' : 'pass', cells: cols * rows, clipped, split, seams, failures: failures.length > 12 ? [...failures.slice(0, 12), `... and ${failures.length - 12} more`] : failures };
}

/**
 * Visual silhouette self-critique.
 *
 * `critiqueSheet` looks at a baked sheet the way a reviewer does: only at its pixels. It
 * measures every cell (silhouette area, bounding box, margin to the cell edge, negative space
 * inside the outline, how many separate runs the lower body shows, how much light the emission
 * sheet carries) and turns the measurements into findings a person can check by eye.
 *
 * `critiqueLoop` is the loop around it: bake a candidate, critique it, hand the findings to a
 * remedy that returns a changed candidate, and repeat until the sheet is clean, the remedy
 * gives up, or the iteration budget is spent. Every step is kept, so the caller can see what
 * was tried and that the loop ended.
 *
 * Nothing here reaches a pixel or a hash; it only reads sheets. It does not replace the gate:
 * the gate decides pass or fail, the critique says what reads badly.
 */

export interface SheetImage {
  width: number;
  height: number;
  /** RGBA8, row-major. */
  rgba: Uint8Array | Uint8ClampedArray;
}

export interface CritiqueSheet {
  /** Cell size in texels [w, h]. */
  cell: [number, number];
  columns: number;
  /** Direction rows in the sheet (8 for a Sakugra sheet). */
  rows: number;
  diffuse: SheetImage;
  emission?: SheetImage | null;
  /** The sheet is expected to carry light in every cell (a weapon or a glowing body). */
  lit?: boolean;
  /** The clip loops (locomotion and idles): frame-to-frame rules wrap around. */
  loop?: boolean;
  /** The body travels in place and takes steps: its legs should part in profile. */
  locomotion?: boolean;
}

export interface CellMeasure {
  row: number;
  col: number;
  /** Opaque texels. */
  area: number;
  /** Bounding box of the silhouette, inclusive; null for an empty cell. */
  bbox: [number, number, number, number] | null;
  /** Smallest distance from the silhouette to a cell edge, texels. */
  margin: number;
  /** Transparent texels between the first and last opaque texel of a scanline, over the texels of those spans. */
  negative: number;
  /** Most separate opaque runs on one scanline of the lowest 40% of the bounding box. */
  leg_runs: number;
  /** Distinct opaque colours. */
  colours: number;
  /** Emission texels (alpha > 0). */
  light: number;
  /** Centroid x of the silhouette, texels from the cell's left edge. */
  cx: number;
}

export type FindingLevel = 'error' | 'warn';

export interface Finding {
  rule: 'empty_cell' | 'near_border' | 'direction_twins' | 'dark_cell' | 'dim_light' | 'legs_never_part' | 'flat_colour' | 'drifts' | 'frozen';
  level: FindingLevel;
  row: number;
  /** Column, or -1 when the finding is about a whole row. */
  col: number;
  value: number;
  limit: number;
  message: string;
}

export interface CritiqueLimits {
  /** Art must stay this far inside the cell. */
  margin_px: number;
  /** Two directions of one frame must differ in at least this share of the larger silhouette. */
  direction_diff: number;
  /** A lit cell with fewer emission texels than this reads as unlit. */
  light_px: number;
  /** A silhouette with fewer colours than this is a flat blob. */
  colours: number;
  /** The silhouette's centroid may wander this many texels over an in-place clip. */
  drift_px: number;
  /** Two neighbouring frames must differ in at least this many texels. */
  motion_px: number;
}

export const CRITIQUE_LIMITS: CritiqueLimits = { margin_px: 2, direction_diff: 0.06, light_px: 4, colours: 3, drift_px: 6, motion_px: 12 };

export interface CritiqueReport {
  cells: CellMeasure[];
  findings: Finding[];
  errors: number;
  warnings: number;
  /** Summary numbers for a table. */
  summary: { min_margin: number; min_light: number; min_direction_diff: number; max_drift: number; mean_negative: number; profile_leg_runs: number };
}

const DIRS = ['s', 'se', 'e', 'ne', 'n', 'nw', 'w', 'sw'];
const dirName = (row: number): string => DIRS[row] ?? String(row);

function alphaAt(im: SheetImage, x: number, y: number): number {
  return im.rgba[(y * im.width + x) * 4 + 3];
}

/** Measure one cell of a sheet. */
export function measureCell(sheet: CritiqueSheet, row: number, col: number): CellMeasure {
  const [W, H] = sheet.cell;
  const x0 = col * W;
  const y0 = row * H;
  const d = sheet.diffuse;
  let area = 0;
  let minX = W;
  let minY = H;
  let maxX = -1;
  let maxY = -1;
  let gaps = 0;
  let span = 0;
  let sumX = 0;
  const seen = new Set<number>();
  for (let y = 0; y < H; y++) {
    let first = -1;
    let last = -1;
    let n = 0;
    for (let x = 0; x < W; x++) {
      const o = ((y0 + y) * d.width + x0 + x) * 4;
      if (!d.rgba[o + 3]) continue;
      if (first < 0) first = x;
      last = x;
      n++;
      sumX += x;
      seen.add((d.rgba[o] << 16) | (d.rgba[o + 1] << 8) | d.rgba[o + 2]);
    }
    if (!n) continue;
    area += n;
    span += last - first + 1;
    gaps += last - first + 1 - n;
    if (first < minX) minX = first;
    if (last > maxX) maxX = last;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  let legRuns = 0;
  if (area) {
    const from = maxY - Math.floor((maxY - minY + 1) * 0.4) + 1;
    for (let y = from; y <= maxY; y++) {
      let runs = 0;
      let inside = false;
      for (let x = 0; x < W; x++) {
        const on = alphaAt(d, x0 + x, y0 + y) > 0;
        if (on && !inside) runs++;
        inside = on;
      }
      if (runs > legRuns) legRuns = runs;
    }
  }
  let light = 0;
  const e = sheet.emission;
  if (e) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (alphaAt(e, x0 + x, y0 + y)) light++;
  return {
    row,
    col,
    area,
    bbox: area ? [minX, minY, maxX, maxY] : null,
    margin: area ? Math.min(minX, minY, W - 1 - maxX, H - 1 - maxY) : 0,
    negative: span ? gaps / span : 0,
    leg_runs: legRuns,
    colours: seen.size,
    light,
    cx: area ? sumX / area : 0,
  };
}

/** Texels that differ between two cells of the diffuse sheet (any channel). */
export function cellPixelDiff(sheet: CritiqueSheet, a: [number, number], b: [number, number]): number {
  const [W, H] = sheet.cell;
  const d = sheet.diffuse;
  let n = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = ((a[0] * H + y) * d.width + a[1] * W + x) * 4;
      const q = ((b[0] * H + y) * d.width + b[1] * W + x) * 4;
      if (d.rgba[p + 3] !== d.rgba[q + 3] || (d.rgba[p + 3] && (d.rgba[p] !== d.rgba[q] || d.rgba[p + 1] !== d.rgba[q + 1] || d.rgba[p + 2] !== d.rgba[q + 2]))) n++;
    }
  }
  return n;
}

/** Critique a baked sheet. Findings are ordered by row, then column. */
export function critiqueSheet(sheet: CritiqueSheet, limits: CritiqueLimits = CRITIQUE_LIMITS): CritiqueReport {
  const [W, H] = sheet.cell;
  if (sheet.diffuse.width !== W * sheet.columns || sheet.diffuse.height !== H * sheet.rows) throw new Error(`critique: sheet is ${sheet.diffuse.width}x${sheet.diffuse.height}, expected ${W * sheet.columns}x${H * sheet.rows}`);
  if (sheet.emission && (sheet.emission.width !== sheet.diffuse.width || sheet.emission.height !== sheet.diffuse.height)) throw new Error('critique: emission sheet size differs from the diffuse sheet');
  const cells: CellMeasure[] = [];
  const at = (row: number, col: number): CellMeasure => cells[row * sheet.columns + col];
  for (let row = 0; row < sheet.rows; row++) for (let col = 0; col < sheet.columns; col++) cells.push(measureCell(sheet, row, col));
  const findings: Finding[] = [];
  const add = (rule: Finding['rule'], level: FindingLevel, row: number, col: number, value: number, limit: number, message: string): void => {
    findings.push({ rule, level, row, col, value, limit, message });
  };
  let minDirDiff = 1;
  for (let row = 0; row < sheet.rows; row++) {
    let minCx = Infinity;
    let maxCx = -Infinity;
    let runs = 0;
    for (let col = 0; col < sheet.columns; col++) {
      const m = at(row, col);
      const where = `row ${dirName(row)} frame ${col}`;
      if (!m.area) {
        add('empty_cell', 'error', row, col, 0, 1, `${where}: nothing is drawn`);
        continue;
      }
      if (m.margin < limits.margin_px) add('near_border', 'error', row, col, m.margin, limits.margin_px, `${where}: the art comes within ${m.margin} px of the cell edge`);
      if (m.colours < limits.colours) add('flat_colour', 'warn', row, col, m.colours, limits.colours, `${where}: only ${m.colours} colours, the figure reads as a flat shape`);
      if (sheet.lit) {
        if (!m.light) add('dark_cell', 'error', row, col, 0, 1, `${where}: no light in the emission cell`);
        else if (m.light < limits.light_px) add('dim_light', 'warn', row, col, m.light, limits.light_px, `${where}: only ${m.light} lit texels, the light is easy to miss`);
      }
      minCx = Math.min(minCx, m.cx);
      maxCx = Math.max(maxCx, m.cx);
      runs = Math.max(runs, m.leg_runs);
      // The same frame seen from another direction must not look the same.
      for (let other = row + 1; other < sheet.rows; other++) {
        const o = at(other, col);
        if (!o.area) continue;
        const share = cellPixelDiff(sheet, [row, col], [other, col]) / Math.max(m.area, o.area);
        minDirDiff = Math.min(minDirDiff, share);
        if (share < limits.direction_diff) add('direction_twins', 'warn', row, col, share, limits.direction_diff, `${where}: looks the same as row ${dirName(other)} (${(share * 100).toFixed(1)}% of the silhouette differs)`);
      }
      // Neighbouring frames must move.
      if (sheet.columns > 1 && (sheet.loop || col + 1 < sheet.columns)) {
        const next = (col + 1) % sheet.columns;
        const moved = cellPixelDiff(sheet, [row, col], [row, next]);
        if (moved < limits.motion_px) add('frozen', 'warn', row, col, moved, limits.motion_px, `${where}: only ${moved} texels change to frame ${next}`);
      }
    }
    if (sheet.loop && maxCx - minCx > limits.drift_px) add('drifts', 'warn', row, -1, maxCx - minCx, limits.drift_px, `row ${dirName(row)}: the figure wanders ${(maxCx - minCx).toFixed(1)} px sideways inside an in-place loop`);
    // Profile rows (e and w on an 8-row sheet) of a stepping clip must show two legs at some frame.
    const profile = sheet.rows === 8 && (row === 2 || row === 6);
    if (sheet.locomotion && profile && runs < 2) add('legs_never_part', 'warn', row, -1, runs, 2, `row ${dirName(row)}: the legs never part in profile, the stride reads as a slide`);
  }
  const lit = cells.filter((c) => c.area > 0);
  const drift = (row: number): number => {
    const xs = cells.filter((c) => c.row === row && c.area > 0).map((c) => c.cx);
    return xs.length ? Math.max(...xs) - Math.min(...xs) : 0;
  };
  const profileRuns = sheet.rows === 8 ? Math.max(0, ...cells.filter((c) => c.row === 2 || c.row === 6).map((c) => c.leg_runs)) : 0;
  return {
    cells,
    findings,
    errors: findings.filter((f) => f.level === 'error').length,
    warnings: findings.filter((f) => f.level === 'warn').length,
    summary: {
      min_margin: lit.length ? Math.min(...lit.map((c) => c.margin)) : 0,
      min_light: lit.length ? Math.min(...lit.map((c) => c.light)) : 0,
      min_direction_diff: minDirDiff,
      max_drift: Math.max(0, ...Array.from({ length: sheet.rows }, (_, r) => drift(r))),
      mean_negative: lit.length ? lit.reduce((s, c) => s + c.negative, 0) / lit.length : 0,
      profile_leg_runs: profileRuns,
    },
  };
}

export interface CritiqueStep<T> {
  candidate: T;
  report: CritiqueReport;
}

export interface CritiqueLoopResult<T> {
  /** The last candidate tried. */
  final: T;
  steps: CritiqueStep<T>[];
  /** True when the last report has no finding the loop was asked to clear. */
  clean: boolean;
  /** Why the loop stopped. */
  stopped: 'clean' | 'no_remedy' | 'budget';
}

export interface CritiqueLoopOptions<T> {
  start: T;
  /** Bake a candidate into a sheet. */
  bake: (candidate: T) => CritiqueSheet;
  /** Return a changed candidate that answers the findings, or null when nothing more can be tried. */
  remedy: (candidate: T, findings: Finding[], step: number) => T | null;
  /** Which findings the loop has to clear (default: every error). */
  blocking?: (f: Finding) => boolean;
  /** Most bakes the loop may spend (default 6). */
  budget?: number;
  limits?: CritiqueLimits;
}

/**
 * The self-critique loop: bake, critique, remedy, bake again. Ends when no blocking finding is
 * left, when the remedy returns null, or when the budget is spent; it never loops forever and
 * never reports a candidate as clean that it did not bake and critique.
 */
export function critiqueLoop<T>(o: CritiqueLoopOptions<T>): CritiqueLoopResult<T> {
  const blocking = o.blocking ?? ((f: Finding) => f.level === 'error');
  const budget = Math.max(1, o.budget ?? 6);
  const steps: CritiqueStep<T>[] = [];
  let candidate = o.start;
  for (let i = 0; i < budget; i++) {
    const report = critiqueSheet(o.bake(candidate), o.limits ?? CRITIQUE_LIMITS);
    steps.push({ candidate, report });
    const open = report.findings.filter(blocking);
    if (!open.length) return { final: candidate, steps, clean: true, stopped: 'clean' };
    if (i === budget - 1) break;
    const next = o.remedy(candidate, open, i);
    if (next === null) return { final: candidate, steps, clean: false, stopped: 'no_remedy' };
    candidate = next;
  }
  return { final: candidate, steps, clean: false, stopped: 'budget' };
}

/**
 * Compute 2.2.0 quantitative craft readability telemetry (`vtaper_lat_to_waist_ratio`,
 * `weapon_width_8dir_min_px`, `silhouette_negative_space_px`) for `ExportTelemetry.critique`
 * and agentic self-critique loops.
 */
export function craftReadabilityTelemetry(opts: {
  preset: { tubes: readonly { id: string; rings: readonly { bone: string; rx: number }[] }[] };
  cells: readonly (readonly { w: number; h: number; part: Int32Array; index: Uint8Array }[])[];
  weaponPartIds?: readonly number[];
}): {
  vtaper_lat_to_waist_ratio: number;
  weapon_width_8dir_min_px?: number;
  silhouette_negative_space_px: number;
} {
  const trunk = opts.preset.tubes.find((t) => t.id === 'trunk');
  let latRx = 0, waistRx = 0;
  if (trunk) {
    for (const r of trunk.rings) {
      if (r.bone === 'UpperChest' && r.rx > latRx) latRx = r.rx;
      if (r.bone === 'Spine' && (waistRx === 0 || r.rx < waistRx)) waistRx = r.rx;
    }
  }
  const vtaper = waistRx > 0 ? Math.round((latRx / waistRx) * 1000) / 1000 : 1;

  const wParts = opts.weaponPartIds && opts.weaponPartIds.length > 0 ? new Set(opts.weaponPartIds) : null;
  let minWeaponWidth = Infinity;
  let totalNegative = 0;
  let nCells = 0;

  for (let row = 0; row < opts.cells.length; row++) {
    let rowBestMedian = 0;
    for (let col = 0; col < opts.cells[row].length; col++) {
      const c = opts.cells[row][col];
      nCells++;
      let cellNeg = 0;
      const widths: number[] = [];
      for (let y = 0; y < c.h; y++) {
        let first = -1, last = -1, opaque = 0, wCount = 0;
        for (let x = 0; x < c.w; x++) {
          const k = y * c.w + x;
          if (c.index[k] === 255) continue;
          if (first < 0) first = x;
          last = x;
          opaque++;
          if (wParts && wParts.has(c.part[k])) wCount++;
        }
        if (opaque > 0) cellNeg += last - first + 1 - opaque;
        if (wCount > 0) widths.push(wCount);
      }
      totalNegative += cellNeg;
      if (widths.length > 0) {
        widths.sort((a, b) => a - b);
        const med = widths[widths.length >> 1];
        if (med > rowBestMedian) rowBestMedian = med;
      }
    }
    if (wParts) minWeaponWidth = Math.min(minWeaponWidth, rowBestMedian);
  }

  return {
    vtaper_lat_to_waist_ratio: vtaper,
    ...(wParts && Number.isFinite(minWeaponWidth) ? { weapon_width_8dir_min_px: minWeaponWidth } : {}),
    silhouette_negative_space_px: nCells > 0 ? Math.round(totalNegative / nCells) : 0,
  };
}

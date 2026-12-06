/**
 * P1-8: sprite-sheet seam / island / clip audit, generalised from the shinobi fighter's per-cell
 * `seamReport` to any RGBA sheet of equal cells. A cell fails when the sprite touches the cell
 * border (clipped), when a tiny detached island floats off the figure (orphan), or when a fully
 * transparent row cuts through the torso span (seam). Islands are 8-connected over every opaque
 * texel, so a blade crossing an arm does not count as a break. Pure TS, no Node imports.
 */

export interface SpriteSeamAuditOptions {
  /** A texel is opaque when its alpha is above this. Default 0. */
  readonly alphaThreshold?: number;
  /** A detached island smaller than this many texels is an orphan; the largest island never is. Default 8. */
  readonly minIslandPx?: number;
  /** Sheet-wide part id per texel (`width * height`); needed by `torsoParts`. */
  readonly partIds?: ArrayLike<number>;
  /** Parts whose rows define the cut-seam span. Without it the span is every opaque row of the cell. */
  readonly torsoParts?: readonly number[];
}

export interface SpriteCellSeamReport {
  readonly col: number;
  readonly row: number;
  readonly opaquePx: number;
  /** 8-connected opaque islands (1 = the figure is one piece). */
  readonly islands: number;
  readonly orphanIslands: number;
  readonly orphanPx: number;
  /** Opaque texels on each cell border: the sprite is cut off by the cell. */
  readonly clip: { readonly top: number; readonly bottom: number; readonly left: number; readonly right: number };
  /** Fully transparent rows inside the torso span (a horizontal cut line). */
  readonly cutRows: number;
  readonly ok: boolean;
}

export interface SpriteSheetSeamAudit {
  readonly cols: number;
  readonly rows: number;
  readonly cells: readonly SpriteCellSeamReport[];
  readonly failing: readonly SpriteCellSeamReport[];
  readonly ok: boolean;
}

export function auditSpriteSheetSeamAndClip(
  rgba: Uint8Array,
  width: number,
  height: number,
  cellW: number,
  cellH: number,
  opts: SpriteSeamAuditOptions = {},
): SpriteSheetSeamAudit {
  if (![width, height, cellW, cellH].every((v) => Number.isInteger(v) && v > 0) || width % cellW !== 0 || height % cellH !== 0) {
    throw new Error(`auditSpriteSheetSeamAndClip: ${width}x${height} sheet is not a whole grid of ${cellW}x${cellH} cells`);
  }
  if (rgba.length !== width * height * 4) throw new Error(`auditSpriteSheetSeamAndClip: rgba has ${rgba.length} bytes, need ${width * height * 4}`);
  const { partIds, torsoParts } = opts;
  if (partIds && partIds.length !== width * height) throw new Error('auditSpriteSheetSeamAndClip: partIds size mismatch');
  if (torsoParts && !partIds) throw new Error('auditSpriteSheetSeamAndClip: torsoParts needs partIds');
  const thr = opts.alphaThreshold ?? 0;
  const minIsland = opts.minIslandPx ?? 8;
  const torso = torsoParts ? new Set(torsoParts) : null;
  const cols = width / cellW;
  const rows = height / cellH;
  const n = cellW * cellH;
  // Reused across every cell: a 552-cell sheet allocates these once.
  const opaque = new Uint8Array(n);
  const label = new Int32Array(n);
  const stack = new Int32Array(n);
  const rowHas = new Uint8Array(cellH);
  const cells: SpriteCellSeamReport[] = [];

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      label.fill(-1);
      rowHas.fill(0);
      const clip = { top: 0, bottom: 0, left: 0, right: 0 };
      let opaquePx = 0;
      for (let ly = 0; ly < cellH; ly++) {
        for (let lx = 0; lx < cellW; lx++) {
          const k = ly * cellW + lx;
          opaque[k] = rgba[((row * cellH + ly) * width + col * cellW + lx) * 4 + 3] > thr ? 1 : 0;
          if (!opaque[k]) continue;
          opaquePx++;
          rowHas[ly] = 1;
          if (ly === 0) clip.top++;
          if (ly === cellH - 1) clip.bottom++;
          if (lx === 0) clip.left++;
          if (lx === cellW - 1) clip.right++;
        }
      }
      const sizes: number[] = [];
      for (let start = 0; start < n; start++) {
        if (!opaque[start] || label[start] >= 0) continue;
        const id = sizes.length;
        let size = 0;
        let sp = 0;
        label[start] = id;
        stack[sp++] = start;
        while (sp) {
          const k = stack[--sp];
          size++;
          const x = k % cellW;
          const y = (k - x) / cellW;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx, ny = y + dy;
              if (nx < 0 || ny < 0 || nx >= cellW || ny >= cellH) continue;
              const q = ny * cellW + nx;
              if (!opaque[q] || label[q] >= 0) continue;
              label[q] = id;
              stack[sp++] = q;
            }
          }
        }
        sizes.push(size);
      }
      let largest = 0;
      for (let i = 1; i < sizes.length; i++) if (sizes[i] > sizes[largest]) largest = i;
      const isOrphan = (i: number): boolean => i !== largest && sizes[i] < minIsland;
      const orphans = sizes.filter((_, i) => isOrphan(i));
      // Seam span: rows of non-orphan (torso) texels, so a stray speck is not double-counted as a cut.
      let top = cellH;
      let bottom = -1;
      for (let k = 0; k < n; k++) {
        if (!opaque[k] || isOrphan(label[k])) continue;
        const ly = (k - (k % cellW)) / cellW;
        if (torso && !torso.has(partIds![(row * cellH + ly) * width + col * cellW + (k % cellW)])) continue;
        if (ly < top) top = ly;
        if (ly > bottom) bottom = ly;
      }
      let cutRows = 0;
      for (let y = top; y <= bottom; y++) if (!rowHas[y]) cutRows++;
      const clipped = clip.top + clip.bottom + clip.left + clip.right;
      cells.push({
        col, row, opaquePx,
        islands: sizes.length,
        orphanIslands: orphans.length,
        orphanPx: orphans.reduce((a, s) => a + s, 0),
        clip, cutRows,
        ok: clipped === 0 && orphans.length === 0 && cutRows === 0,
      });
    }
  }
  const failing = cells.filter((c) => !c.ok);
  return { cols, rows, cells, failing, ok: failing.length === 0 };
}

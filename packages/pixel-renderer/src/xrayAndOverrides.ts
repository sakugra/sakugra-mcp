/**
 * Two-sided volumetric X-ray rasterizer + per-layer style override shader. Every triangle hit (front AND back)
 * feeds the x-ray accumulators while a nearest-surface z-buffer fills the `CartridgeGbuffer` channels;
 * `shadeGbufferWithOverride` shades any G-buffer through one of the five `PortalPassMode`s. Pure TS, detMath only.
 */
import {
  STYLE_CARTRIDGES,
  cos,
  detHash01,
  exp,
  hexToRgbTuple,
  normalizeHex6,
  resolveStyleCartridge,
  sin,
  type Image,
  type LayerStyleOverride,
  type StyleCartridgeSpec,
} from '@sakugra/contracts';
import { PART_ACCENT, buildCartridgeSurfaceField, renderStyleCartridgeScanlines, type CartridgeGbuffer, type CartridgeSurfaceField } from './cartridgeBridge.ts';

export interface MeshGeometryBuffers {
  readonly positions: Float32Array | Float64Array;
  readonly normals: Float32Array | Float64Array;
  readonly indices: Uint32Array | Int32Array;
  /** Per-triangle (length = triangle count) or per-vertex (first vertex wins) semantic part id. */
  readonly partIds?: Uint8Array;
  /** Per-vertex albedo multiplier `0..1`. */
  readonly tones?: Float32Array;
}

export interface TwoSidedMeshGbuffer extends CartridgeGbuffer {
  readonly depth: Float32Array;
  readonly crease: Float32Array;
  /** Number of front + back triangle intersections along this pixel ray (`0` = empty, `2` = simple closed shell, `4+` = overlapping wings/ribs/drapery). */
  readonly hitCount: Uint16Array;
  /** Accumulated two-sided grazing density: `sum(0.14 + 0.92 * (1 - |N.V|)^2 (+0.18 near a triangle edge))` across ALL hits. */
  readonly xrayDensity: Float32Array;
  /** Ray chord thickness `maxZ - minZ` over every hit, normalised by the framed vertical span `[0..1]`. */
  readonly opticalThickness: Float32Array;
  /** Sub-pixel wireframe + crease + silhouette mask `[0..1]`. */
  readonly wireMask: Float32Array;
}

export interface TwoSidedRasterOptions {
  /** Turntable yaw around +Y (radians). */
  readonly yawRad?: number;
  /** Camera pitch around the right axis (radians, positive looks down onto the top). */
  readonly pitchRad?: number;
  /** Orthographic framing: the canvas height spans `2.2 / zoom` world units centred on the origin. */
  readonly zoom?: number;
  /** Key light (x right, y up, z toward viewer). */
  readonly lightDir?: readonly [number, number, number];
}

type Rgb = [number, number, number];

const DEFAULT_LIGHT: readonly [number, number, number] = [-0.45, 0.6, 0.66];
/** Camera distance in world units: depth = CAM_DIST - viewZ stays positive for meshes inside the framed volume. */
const CAM_DIST = 4;
const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

function unitLight(l: readonly [number, number, number] | undefined): Rgb {
  const d = l ?? DEFAULT_LIGHT;
  const n = Math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) || 1;
  return [d[0] / n, d[1] / n, d[2] / n];
}

export function rasterizeMeshTwoSidedGbuffer(mesh: MeshGeometryBuffers, w: number, h: number, opts: TwoSidedRasterOptions = {}): TwoSidedMeshGbuffer {
  if (!(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0)) throw new Error(`rasterizeMeshTwoSidedGbuffer: bad size ${w}x${h}`);
  const pos = mesh.positions;
  const nrm = mesh.normals;
  const idx = mesh.indices;
  const nv = Math.floor(pos.length / 3);
  if (nrm.length < nv * 3) throw new Error('rasterizeMeshTwoSidedGbuffer: normals shorter than positions');
  const zoom = opts.zoom ?? 1;
  const yaw = opts.yawRad ?? 0;
  const pitch = opts.pitchRad ?? 0;
  const [lx, ly, lz] = unitLight(opts.lightDir);
  const cyw = cos(yaw), syw = sin(yaw), cp = cos(pitch), sp = sin(pitch);
  const span = 2.2 / zoom;
  const scale = h / span;
  const n = w * h;

  // View-space transform once per vertex (x right, y up, z toward viewer; depth = CAM_DIST - z).
  const sx = new Float64Array(nv), sy = new Float64Array(nv), dz = new Float64Array(nv);
  const vnx = new Float64Array(nv), vny = new Float64Array(nv), vnz = new Float64Array(nv);
  for (let i = 0; i < nv; i++) {
    const o = i * 3;
    const x1 = cyw * pos[o] + syw * pos[o + 2];
    const z1 = -syw * pos[o] + cyw * pos[o + 2];
    const y2 = cp * pos[o + 1] - sp * z1;
    const z2 = sp * pos[o + 1] + cp * z1;
    sx[i] = w * 0.5 + x1 * scale;
    sy[i] = h * 0.5 - y2 * scale;
    dz[i] = CAM_DIST - z2;
    const m1 = cyw * nrm[o] + syw * nrm[o + 2];
    const k1 = -syw * nrm[o] + cyw * nrm[o + 2];
    vnx[i] = m1;
    vny[i] = cp * nrm[o + 1] - sp * k1;
    vnz[i] = sp * nrm[o + 1] + cp * k1;
  }

  const diffuseRgba = new Uint8Array(n * 4);
  const normalRgba = new Uint8Array(n * 4);
  const partIds = new Uint8Array(n);
  const depth = new Float32Array(n);
  const crease = new Float32Array(n);
  const hitCount = new Uint16Array(n);
  const xrayDensity = new Float32Array(n);
  const opticalThickness = new Float32Array(n);
  const wireMask = new Float32Array(n);
  const zb = new Float64Array(n).fill(Infinity);
  const minZ = new Float64Array(n).fill(Infinity);
  const maxZ = new Float64Array(n).fill(-Infinity);
  const wireEdge = new Float32Array(n);
  const fnx = new Float32Array(n), fny = new Float32Array(n), fnz = new Float32Array(n);

  const triCount = Math.floor(idx.length / 3);
  const perTriPart = mesh.partIds !== undefined && mesh.partIds.length === triCount;
  const tones = mesh.tones && mesh.tones.length >= nv ? mesh.tones : undefined;
  for (let t = 0; t < triCount; t++) {
    const a = idx[t * 3];
    let b = idx[t * 3 + 1];
    let c = idx[t * 3 + 2];
    if (a < 0 || b < 0 || c < 0 || a >= nv || b >= nv || c >= nv) continue;
    let area = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sx[c] - sx[a]) * (sy[b] - sy[a]);
    if (!(Math.abs(area) > 1e-9)) continue;
    if (area < 0) {
      const s = b; b = c; c = s;
      area = -area;
    }
    const x0 = sx[a], y0 = sy[a], x1 = sx[b], y1 = sy[b], x2 = sx[c], y2 = sy[c];
    const bx0 = Math.max(0, Math.ceil(Math.min(x0, x1, x2) - 0.5));
    const bx1 = Math.min(w - 1, Math.floor(Math.max(x0, x1, x2) - 0.5));
    const by0 = Math.max(0, Math.ceil(Math.min(y0, y1, y2) - 0.5));
    const by1 = Math.min(h - 1, Math.floor(Math.max(y0, y1, y2) - 0.5));
    if (bx0 > bx1 || by0 > by1) continue;
    // Edge i is opposite vertex i: E0 = v1->v2, E1 = v2->v0, E2 = v0->v1 (E_i(v_i) = area > 0).
    const ex0 = x2 - x1, ey0 = y2 - y1, ex1 = x0 - x2, ey1 = y0 - y2, ex2 = x1 - x0, ey2 = y1 - y0;
    // Top-left rule on exact-zero edges: a shared edge belongs to exactly one of its two triangles.
    const tl0 = ey0 > 0 || (ey0 === 0 && ex0 < 0);
    const tl1 = ey1 > 0 || (ey1 === 0 && ex1 < 0);
    const tl2 = ey2 > 0 || (ey2 === 0 && ex2 < 0);
    const il0 = 1 / Math.sqrt(ex0 * ex0 + ey0 * ey0), il1 = 1 / Math.sqrt(ex1 * ex1 + ey1 * ey1), il2 = 1 / Math.sqrt(ex2 * ex2 + ey2 * ey2);
    const invA = 1 / area;
    const part = mesh.partIds ? mesh.partIds[perTriPart ? t : a] ?? 1 : 1;
    const ta = tones ? tones[a] : 1, tb = tones ? tones[b] : 1, tc = tones ? tones[c] : 1;
    for (let y = by0; y <= by1; y++) {
      const py = y + 0.5;
      const px0 = bx0 + 0.5;
      let e0 = ex0 * (py - y1) - ey0 * (px0 - x1);
      let e1 = ex1 * (py - y2) - ey1 * (px0 - x2);
      let e2 = ex2 * (py - y0) - ey2 * (px0 - x0);
      for (let x = bx0; x <= bx1; x++, e0 -= ey0, e1 -= ey1, e2 -= ey2) {
        if (!(e0 > 0 || (e0 === 0 && tl0)) || !(e1 > 0 || (e1 === 0 && tl1)) || !(e2 > 0 || (e2 === 0 && tl2))) continue;
        const w0 = e0 * invA, w1 = e1 * invA, w2 = e2 * invA;
        let nx = w0 * vnx[a] + w1 * vnx[b] + w2 * vnx[c];
        let ny = w0 * vny[a] + w1 * vny[b] + w2 * vny[c];
        let nz = w0 * vnz[a] + w1 * vnz[b] + w2 * vnz[c];
        const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-12) {
          nx /= nl; ny /= nl; nz /= nl;
        } else {
          nx = 0; ny = 0; nz = 1;
        }
        const z = w0 * dz[a] + w1 * dz[b] + w2 * dz[c];
        const edgePx = Math.min(e0 * il0, e1 * il1, e2 * il2);
        const k = y * w + x;
        // Two-sided x-ray accumulation: every hit, regardless of the z-buffer.
        const grazing = 1 - Math.abs(nz);
        if (hitCount[k] < 65535) hitCount[k]++;
        xrayDensity[k] += 0.14 + 0.92 * grazing * grazing + (edgePx < 0.75 ? 0.18 : 0);
        if (z < minZ[k]) minZ[k] = z;
        if (z > maxZ[k]) maxZ[k] = z;
        if (z < zb[k]) {
          zb[k] = z;
          if (nz < 0) {
            nx = -nx; ny = -ny; nz = -nz;
          }
          const lambert = Math.max(0, nx * lx + ny * ly + nz * lz);
          const rim = (1 - nz) * (1 - nz);
          const tone = w0 * ta + w1 * tb + w2 * tc;
          const lum = Math.round(clamp01((0.2 + 0.64 * lambert + 0.2 * rim) * tone) * 255);
          const o = k * 4;
          diffuseRgba[o] = diffuseRgba[o + 1] = diffuseRgba[o + 2] = lum;
          diffuseRgba[o + 3] = 255;
          normalRgba[o] = Math.round((nx * 0.5 + 0.5) * 255);
          normalRgba[o + 1] = Math.round((ny * 0.5 + 0.5) * 255);
          normalRgba[o + 2] = Math.round((nz * 0.5 + 0.5) * 255);
          normalRgba[o + 3] = 255;
          partIds[k] = part;
          fnx[k] = nx; fny[k] = ny; fnz[k] = nz;
          wireEdge[k] = clamp01(1.15 - edgePx);
        }
      }
    }
  }

  // Post-pass: silhouette + depth-step + normal-break creases, wire mask, normalised chord thickness.
  const jump = 0.03 * span;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      if (hitCount[k] === 0) continue;
      const z = zb[k];
      depth[k] = z;
      let cr = 0;
      const nb = (q: number): void => {
        if (hitCount[q] === 0) { cr = 1; return; }
        if (Math.abs(zb[q] - z) > jump) { cr = 1; return; }
        const d = fnx[k] * fnx[q] + fny[k] * fny[q] + fnz[k] * fnz[q];
        const c = clamp01((1 - d - 0.08) * 4);
        if (c > cr) cr = c;
      };
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) cr = 1;
      else {
        nb(k - 1); nb(k + 1); nb(k - w); nb(k + w);
      }
      crease[k] = cr;
      wireMask[k] = Math.max(cr, wireEdge[k] * 0.65);
      opticalThickness[k] = clamp01((maxZ[k] - minZ[k]) / span);
    }
  }
  return { width: w, height: h, diffuseRgba, normalRgba, partIds, depth, crease, hitCount, xrayDensity, opticalThickness, wireMask };
}

// ---------------------------------------------------------------------------------------------------------
// Style overrides
// ---------------------------------------------------------------------------------------------------------

const SPEC_MEMO = new Map<string, StyleCartridgeSpec>();

function lerpRgb(a: readonly number[], b: readonly number[], t: number): Rgb {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
const toHex = (c: readonly number[]): string => c.map((v) => Math.round(v).toString(16).padStart(2, '0')).join('');
const luma = (c: readonly number[]): number => (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255;

/**
 * `base` with the override applied: custom colours build a 5-stop `bgHex -> inkHex` ramp (`rampHexes` wins).
 * Memoised per (cartridge, override) so the kernel hex cache (keyed by spec identity) stays warm.
 */
export function applyCartridgeStyleOverride(base: StyleCartridgeSpec, ov?: LayerStyleOverride): StyleCartridgeSpec {
  if (!ov) return base;
  const key = `${base.id}|${JSON.stringify(ov)}`;
  const hit = SPEC_MEMO.get(key);
  if (hit) return hit;
  const bgHex = normalizeHex6(ov.bgHex, base.bgHex);
  const accentHex = normalizeHex6(ov.accentHex, base.accentHex);
  let paletteRamp: readonly string[] = base.paletteRamp;
  if (ov.rampHexes && ov.rampHexes.length >= 2) paletteRamp = ov.rampHexes.map((x) => normalizeHex6(x, '000000'));
  else if (ov.inkHex || ov.bgHex) {
    const bg = hexToRgbTuple(bgHex);
    const ink = hexToRgbTuple(normalizeHex6(ov.inkHex, base.paletteRamp[base.paletteRamp.length - 1]));
    paletteRamp = [0, 0.25, 0.5, 0.75, 1].map((t) => toHex(lerpRgb(bg, ink, t)));
  }
  const recolored = paletteRamp !== base.paletteRamp;
  const spec: StyleCartridgeSpec = {
    ...base,
    bgHex,
    accentHex,
    paletteRamp,
    glslPreset: { ...base.glslPreset, cellPx: base.glslPreset.cellPx * (ov.cellScale ?? 1), contrast: base.glslPreset.contrast * (ov.contrast ?? 1) },
    ...(recolored ? { materialColorMode: 'single_ramp' as const, partRamps: undefined } : {}),
  };
  if (SPEC_MEMO.size >= 128) SPEC_MEMO.clear();
  SPEC_MEMO.set(key, spec);
  return spec;
}

export interface ShadeOverrideOptions {
  /** Prebuilt field for this same gbuf (built with `lightDir` when absent). */
  readonly field?: CartridgeSurfaceField;
  readonly lightDir?: readonly [number, number, number];
  /** RGBA8 target (`width * height * 4`). */
  readonly out?: Uint8Array;
}

/** Per-pass default palette `[bg, ink, accent]` when the override leaves a colour unset. */
const PASS_DEFAULTS: Record<string, readonly [string, string, string]> = {
  dense_ascii: ['0022ee', 'ffffff', '7aa2ff'],
  xray_translucent: ['05070d', 'eef6ff', '58a6ff'],
  wire_silhouette: ['f5f7ff', '0028ff', '0028ff'],
  smooth_shaded: ['0b28c8', 'f5f8ff', '0028ff'],
};

// 6x10 monospace bitmap glyphs: 10 rows of 5 columns (column 6 is spacing); `_` is a blank row.
const GLYPH_SRC: Record<string, string> = {
  ' ': '_ _ _ _ _ _ _ _ _ _',
  '.': '_ _ _ _ _ _ _ _ ..#.. _',
  "'": '_ ..#.. ..#.. _ _ _ _ _ _ _',
  ',': '_ _ _ _ _ _ _ ..#.. ..#.. .#...',
  ':': '_ _ _ ..#.. _ _ _ ..#.. _ _',
  ';': '_ _ _ ..#.. _ _ _ ..#.. ..#.. .#...',
  '!': '_ ..#.. ..#.. ..#.. ..#.. ..#.. _ _ ..#.. _',
  i: '_ ..#.. _ .##.. ..#.. ..#.. ..#.. ..#.. .###. _',
  '1': '_ ..#.. .##.. ..#.. ..#.. ..#.. ..#.. ..#.. .###. _',
  t: '_ .#... .#... ####. .#... .#... .#... .#..# ..##. _',
  f: '_ ..##. .#..# .#... ####. .#... .#... .#... .#... _',
  L: '_ #.... #.... #.... #.... #.... #.... #.... ##### _',
  C: '_ .###. #...# #.... #.... #.... #.... #...# .###. _',
  G: '_ .###. #...# #.... #.... #.### #...# #...# .#### _',
  '0': '_ .###. #...# #..## #.#.# #.#.# ##..# #...# .###. _',
  '8': '_ .###. #...# #...# .###. #...# #...# #...# .###. _',
  '@': '_ .###. #...# #.### #.#.# #.#.# #.### #.... .#### _',
  $: '..#.. .#### #.#.. #.#.. .###. ..#.# ..#.# ####. ..#.. _',
  '|': '..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#..',
  '-': '_ _ _ _ ##### _ _ _ _ _',
  '/': '_ ....# ....# ...#. ...#. ..#.. .#... .#... #.... #....',
  '\\': '_ #.... #.... .#... .#... ..#.. ...#. ...#. ....# ....#',
};
/** Dark -> bright density ramp. */
export const DENSE_ASCII_RAMP = " .',:;!i1tfLCG08@$";
const GLYPH_CHARS = Object.keys(GLYPH_SRC);
const GLYPH_INDEX = new Map(GLYPH_CHARS.map((ch, i) => [ch, i]));
const GLYPH_BITS = (() => {
  const bits = new Uint8Array(GLYPH_CHARS.length * 10);
  GLYPH_CHARS.forEach((ch, gi) => {
    GLYPH_SRC[ch].split(' ').forEach((row, r) => {
      const s = row === '_' ? '.....' : row;
      let v = 0;
      for (let c = 0; c < 5; c++) v = (v << 1) | (s[c] === '#' ? 1 : 0);
      bits[gi * 10 + r] = v;
    });
  });
  return bits;
})();
const RAMP_IDX = [...DENSE_ASCII_RAMP].map((ch) => GLYPH_INDEX.get(ch)!);
const TELEMETRY_IDX = [';', ',', '!', "'"].map((ch) => GLYPH_INDEX.get(ch)!);
const G_V = GLYPH_INDEX.get('|')!, G_H = GLYPH_INDEX.get('-')!, G_S = GLYPH_INDEX.get('/')!, G_B = GLYPH_INDEX.get('\\')!;

function glyphBit(gi: number, gx: number, gy: number): boolean {
  return gx < 5 && ((GLYPH_BITS[gi * 10 + gy] >> (4 - gx)) & 1) === 1;
}

function isTwoSided(g: CartridgeGbuffer | TwoSidedMeshGbuffer): g is TwoSidedMeshGbuffer {
  return (g as TwoSidedMeshGbuffer).hitCount !== undefined && (g as TwoSidedMeshGbuffer).xrayDensity !== undefined;
}

function put(rgba: Uint8Array, o: number, r: number, g: number, b: number): void {
  rgba[o] = Math.round(r < 0 ? 0 : r > 255 ? 255 : r);
  rgba[o + 1] = Math.round(g < 0 ? 0 : g > 255 ? 255 : g);
  rgba[o + 2] = Math.round(b < 0 ? 0 : b > 255 ? 255 : b);
  rgba[o + 3] = 255;
}

function shadeDenseAscii(f: CartridgeSurfaceField, rgba: Uint8Array, bg: Rgb, ink: Rgb, accent: Rgb, cs: number, contrast: number, gridOpacity: number): void {
  const { w, h } = f;
  const cw = Math.max(2, Math.round(6 * cs));
  const ch = Math.max(3, Math.round(10 * cs));
  const tele = lerpRgb(bg, ink, clamp01(gridOpacity * 0.45));
  const last = RAMP_IDX.length - 1;
  for (let cy0 = 0, row = 0; cy0 < h; cy0 += ch, row++) {
    for (let cx0 = 0, col = 0; cx0 < w; cx0 += cw, col++) {
      const kc = Math.min(h - 1, cy0 + (ch >> 1)) * w + Math.min(w - 1, cx0 + (cw >> 1));
      let gi = -1;
      let c: Rgb = ink;
      if (f.sdf[kc] <= 0) {
        const v = clamp01(f.luma[kc] * contrast + f.rim[kc] * 0.22);
        if (f.mag[kc] > 0.5 && v < 0.85) {
          const gx = f.gx[kc], gy = f.gy[kc];
          // Glyph runs along the contour, perpendicular to the gradient (image y is down).
          gi = Math.abs(gx) > Math.abs(gy) * 1.4 ? G_V : Math.abs(gy) > Math.abs(gx) * 1.4 ? G_H : gx * gy >= 0 ? G_S : G_B;
        } else gi = RAMP_IDX[1 + Math.min(last - 1, Math.floor(v * last))];
        if (f.part[kc] === PART_ACCENT) c = accent;
      } else if (gridOpacity > 0) {
        const hs = detHash01(col, row, 9173);
        if (hs < 0.09) {
          gi = TELEMETRY_IDX[Math.min(3, Math.floor((hs / 0.09) * 4))];
          c = tele;
        }
      }
      const yEnd = Math.min(h, cy0 + ch), xEnd = Math.min(w, cx0 + cw);
      for (let y = cy0; y < yEnd; y++) {
        const gy = Math.min(9, Math.floor(((y - cy0) * 10) / ch));
        for (let x = cx0; x < xEnd; x++) {
          const on = gi >= 0 && glyphBit(gi, Math.floor(((x - cx0) * 6) / cw), gy);
          const p = on ? c : bg;
          put(rgba, (y * w + x) * 4, p[0], p[1], p[2]);
        }
      }
    }
  }
}

function shadeXray(g: CartridgeGbuffer | TwoSidedMeshGbuffer, f: CartridgeSurfaceField, rgba: Uint8Array, bg: Rgb, ink: Rgb, accent: Rgb, cs: number, contrast: number, gridOpacity: number): void {
  const { w, h } = f;
  const tw = isTwoSided(g) ? g : null;
  const gs = Math.max(4, Math.round(32 * cs));
  const grid = lerpRgb(bg, accent, clamp01(gridOpacity * 0.3));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      const base = x % gs === 0 || y % gs === 0 ? grid : bg;
      let hits: number, dens: number, thick: number, cr: number;
      if (tw) {
        hits = tw.hitCount[k];
        dens = tw.xrayDensity[k];
        thick = tw.opticalThickness[k];
        cr = tw.crease[k];
      } else {
        const inside = f.sdf[k] <= 0;
        hits = inside ? 2 : 0;
        dens = inside ? 1 - f.nz[k] + f.rim[k] : 0;
        thick = 0;
        cr = f.mag[k];
      }
      if (hits === 0) {
        put(rgba, k * 4, base[0], base[1], base[2]);
        continue;
      }
      const T = 1 - exp(-(dens * 0.52 + thick * 0.65) * contrast);
      const multi = clamp01((hits - 2) * 0.5);
      const c = lerpRgb(lerpRgb(base, accent, T), ink, clamp01(multi * T * 0.9 + cr * 0.3));
      put(rgba, k * 4, c[0], c[1], c[2]);
    }
  }
}

function shadeWire(g: CartridgeGbuffer | TwoSidedMeshGbuffer, f: CartridgeSurfaceField, rgba: Uint8Array, bg: Rgb, ink: Rgb, contrast: number): void {
  const { w, h } = f;
  const tw = isTwoSided(g) ? g : null;
  const crease = g.crease ?? g.edge;
  const cScale = crease instanceof Uint8Array ? 1 / 255 : 1;
  const px = Math.max(w, h);
  for (let k = 0; k < w * h; k++) {
    const inside = tw ? tw.hitCount[k] > 0 : f.sdf[k] <= 0;
    if (!inside) {
      put(rgba, k * 4, bg[0], bg[1], bg[2]);
      continue;
    }
    const sil = f.sdf[k] * px > -1.5 ? 1 : 0;
    const line = tw ? tw.wireMask[k] : Math.max(f.mag[k], crease ? crease[k] * cScale : 0);
    const steep = 1 - Math.abs(f.nz[k]);
    const cov = clamp01(Math.max(sil, line * contrast, 0.08 + 0.24 * steep * steep));
    const c = lerpRgb(bg, ink, cov);
    put(rgba, k * 4, c[0], c[1], c[2]);
  }
}

function shadeSmooth(f: CartridgeSurfaceField, rgba: Uint8Array, bg: Rgb, ink: Rgb, contrast: number, light: Rgb): void {
  const { w, h } = f;
  const [lx, ly, lz] = light;
  for (let y = 0; y < h; y++) {
    const t = h > 1 ? y / (h - 1) : 0;
    const dim = 1 - 0.65 * t;
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      if (f.sdf[k] > 0) {
        put(rgba, k * 4, bg[0] * dim, bg[1] * dim, bg[2] * dim);
        continue;
      }
      const nx = f.nx[k], ny = f.ny[k], nz = f.nz[k];
      const key = clamp01(0.5 + (Math.max(0, nx * lx + ny * ly + nz * lz) - 0.5) * contrast);
      const sky = 0.5 + 0.5 * ny;
      const rim = (1 - nz) * (1 - nz) * 0.55;
      const a = 0.14 + 0.72 * key;
      put(
        rgba, k * 4,
        238 * a + 150 * 0.16 * sky + ink[0] * rim,
        232 * a + 175 * 0.16 * sky + ink[1] * rim,
        222 * a + 215 * 0.16 * sky + ink[2] * rim,
      );
    }
  }
}

/**
 * Custom-palette `'cartridge'` pass: many kernels hard-code RGBs, so render in base colours, then remap luminance
 * from the base `bg -> far stop` line onto the override ramp (and near-accent pixels onto the override accent).
 */
function remapCartridgePalette(rgba: Uint8Array, base: StyleCartridgeSpec, spec: StyleCartridgeSpec): void {
  const bg0 = hexToRgbTuple(base.bgHex);
  const lbg = luma(bg0);
  let lfar = lbg;
  for (const s of base.paletteRamp) {
    const l = luma(hexToRgbTuple(s));
    if (Math.abs(l - lbg) > Math.abs(lfar - lbg)) lfar = l;
  }
  const ramp = spec.paletteRamp.map(hexToRgbTuple);
  const bgNew = hexToRgbTuple(spec.bgHex);
  // Orient the target ramp so t = 0 is the stop nearest the override background.
  if (Math.abs(luma(ramp[ramp.length - 1]) - luma(bgNew)) < Math.abs(luma(ramp[0]) - luma(bgNew))) ramp.reverse();
  const acc0 = hexToRgbTuple(base.accentHex);
  const acc = hexToRgbTuple(spec.accentHex);
  const accentChromatic = Math.max(...acc0) - Math.min(...acc0) > 60;
  const span = lfar - lbg;
  const segs = ramp.length - 1;
  for (let o = 0; o < rgba.length; o += 4) {
    const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2];
    const l = luma([r, g, b]);
    const t = Math.abs(span) < 0.02 ? l : clamp01((l - lbg) / span);
    const p = t * segs;
    const i = Math.min(segs - 1, Math.floor(p));
    let c = lerpRgb(ramp[i], ramp[i + 1], p - i);
    if (accentChromatic) {
      const dr = r - acc0[0], dg = g - acc0[1], db = b - acc0[2];
      const near = clamp01(1 - (Math.sqrt(dr * dr + dg * dg + db * db) / 441.7) * 4);
      if (near > 0) c = lerpRgb(c, acc, near);
    }
    put(rgba, o, c[0], c[1], c[2]);
  }
}

/** Shade a G-buffer through one `PortalPassMode` with a per-layer palette / lattice / contrast override. */
export function shadeGbufferWithOverride(
  gbuf: CartridgeGbuffer | TwoSidedMeshGbuffer,
  cartridgeId: string,
  ov?: LayerStyleOverride,
  opts: ShadeOverrideOptions = {},
): Image {
  const w = gbuf.width, h = gbuf.height;
  const rgba = opts.out ?? new Uint8Array(w * h * 4);
  if (rgba.length !== w * h * 4) throw new Error(`shadeGbufferWithOverride: out has ${rgba.length} bytes, need ${w * h * 4}`);
  const f = opts.field && opts.field.w === w && opts.field.h === h ? opts.field : buildCartridgeSurfaceField(gbuf, { lightDir: opts.lightDir });
  const base = resolveStyleCartridge(cartridgeId) ?? STYLE_CARTRIDGES[0];
  const mode = ov?.passMode ?? 'cartridge';
  const cs = ov?.cellScale ?? 1;
  const contrast = ov?.contrast ?? 1;
  const gridOpacity = ov?.gridOpacity ?? 0.25;
  if (mode === 'cartridge') {
    const recolor = !!(ov && (ov.bgHex || ov.inkHex || ov.accentHex || ov.rampHexes));
    const lattice = applyCartridgeStyleOverride(base, ov && { cellScale: ov.cellScale, contrast: ov.contrast });
    // shortcut: cellScale rides on the field's texelScale (kernel `pxScale`) for this pass only; grid/pillow radii keep the build scale.
    const keep = f.texelScale;
    f.texelScale = keep * cs;
    try {
      renderStyleCartridgeScanlines(lattice, f, { ground: true, out: rgba });
    } finally {
      f.texelScale = keep;
    }
    if (recolor) remapCartridgePalette(rgba, base, applyCartridgeStyleOverride(base, ov));
  } else {
    const d = PASS_DEFAULTS[mode];
    const bg = hexToRgbTuple(normalizeHex6(ov?.bgHex, d[0]));
    const ink = hexToRgbTuple(normalizeHex6(ov?.inkHex ?? ov?.rampHexes?.[ov.rampHexes.length - 1], d[1]));
    const accent = hexToRgbTuple(normalizeHex6(ov?.accentHex, d[2]));
    if (mode === 'dense_ascii') shadeDenseAscii(f, rgba, bg, ink, accent, cs, contrast, gridOpacity);
    else if (mode === 'xray_translucent') shadeXray(gbuf, f, rgba, bg, ink, accent, cs, contrast, gridOpacity);
    else if (mode === 'wire_silhouette') shadeWire(gbuf, f, rgba, bg, ink, contrast);
    else shadeSmooth(f, rgba, bg, ink, contrast, unitLight(opts.lightDir));
  }
  if (ov?.invert) for (let o = 0; o < rgba.length; o += 4) {
    rgba[o] = 255 - rgba[o];
    rgba[o + 1] = 255 - rgba[o + 1];
    rgba[o + 2] = 255 - rgba[o + 2];
  }
  return { width: w, height: h, rgba };
}

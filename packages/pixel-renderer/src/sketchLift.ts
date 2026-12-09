/**
 * Deterministic sketch stabilization, 2D-to-3D normal lifting and redline hints (`sketchLift.ts`).
 * MIT open-core safe: pure TS, no generative pixels.
 */
import {
  sha256Hex,
  type RedlineHint,
  type RedlineHintReport,
  type SketchDocument,
  type SketchPoint,
  type SketchStroke,
} from '@sakugra/contracts';

export interface LiftedSketchGbuffer {
  readonly width: number;
  readonly height: number;
  /** `0|1` per pixel. */
  readonly subjectMask: Uint8Array;
  /** `0` outside, `1` silhouette, `2` crease ridge, `3` crease valley. */
  readonly partIds: Uint8Array;
  /** Camera-space unit normals (+X right, +Y up, +Z to camera), `(n * 0.5 + 0.5) * 255`. */
  readonly normalRgba: Uint8Array;
  readonly diffuseRgba: Uint8Array;
  /** Occlusion per pixel: `0` open, `255` fully occluded. */
  readonly shadowMask: Uint8Array;
  readonly sha256: string;
  readonly ai_generated_pixels: 0;
}

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/* ---------------------------------------------------------------- stabilization */

function oneEuro(pts: readonly SketchPoint[], k: number): SketchPoint[] {
  const minCutoff = 30 * Math.pow(0.8 / 30, k);
  const beta = lerp(20, 2, k);
  const alpha = (cutoff: number, dt: number): number => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
  let x = pts[0].x, y = pts[0].y, vx = 0, vy = 0;
  return pts.map((p, i) => {
    if (i > 0) {
      const dt = Math.max(1, p.tMs - pts[i - 1].tMs) / 1000;
      const ad = alpha(1, dt);
      vx = lerp(vx, (p.x - pts[i - 1].x) / dt, ad);
      vy = lerp(vy, (p.y - pts[i - 1].y) / dt, ad);
      const a = alpha(minCutoff + beta * Math.hypot(vx, vy), dt);
      x = lerp(x, p.x, a);
      y = lerp(y, p.y, a);
    }
    // The causal filter lags the pen; pin the lift-off point so strokes keep their reach.
    return i === pts.length - 1 ? p : { ...p, x, y };
  });
}

function smoothPressure(pts: SketchPoint[], k: number): SketchPoint[] {
  return pts.map((p, i) => {
    const prev = pts[i - 1] ?? p;
    const next = pts[i + 1] ?? p;
    return { ...p, pressure: lerp(p.pressure, (prev.pressure + p.pressure + next.pressure) / 3, k) };
  });
}

function segDist(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  const t = len2 > 0 ? clamp(((px - ax) * dx + (py - ay) * dy) / len2, 0, 1) : 0;
  return Math.hypot(px - ax - dx * t, py - ay - dy * t);
}

function simplify(pts: SketchPoint[], eps: number): SketchPoint[] {
  if (pts.length < 3) return pts;
  const keep = new Uint8Array(pts.length);
  keep[0] = keep[pts.length - 1] = 1;
  const stack: [number, number][] = [[0, pts.length - 1]];
  while (stack.length) {
    const [a, b] = stack.pop()!;
    let best = -1, bestD = eps;
    for (let i = a + 1; i < b; i++) {
      const d = segDist(pts[i].x, pts[i].y, pts[a].x, pts[a].y, pts[b].x, pts[b].y);
      if (d > bestD) { bestD = d; best = i; }
    }
    if (best >= 0) {
      keep[best] = 1;
      stack.push([a, best], [best, b]);
    }
  }
  return pts.filter((_, i) => keep[i]);
}

function catmullRom(pts: SketchPoint[], closed: boolean): SketchPoint[] {
  const n = pts.length;
  if (n < 3) return pts;
  const at = (i: number): SketchPoint => pts[closed ? (i + n) % n : clamp(i, 0, n - 1)];
  const out: SketchPoint[] = [];
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    const steps = clamp(Math.ceil(Math.hypot(p2.x - p1.x, p2.y - p1.y) / 0.01), 1, 64);
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      const f = (a: number, b: number, c: number, d: number): number =>
        clamp(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t), 0, 1);
      out.push({
        ...p1,
        x: f(p0.x, p1.x, p2.x, p3.x),
        y: f(p0.y, p1.y, p2.y, p3.y),
        pressure: lerp(p1.pressure, p2.pressure, t),
        // The closing segment wraps to t=0; hold time so it stays monotonic.
        tMs: lerp(p1.tMs, Math.max(p1.tMs, p2.tMs), t),
      });
    }
  }
  if (!closed) out.push(pts[n - 1]);
  return out;
}

export function stabilizeSketchStroke(stroke: SketchStroke, craftAssist: number, symmetryX?: boolean): SketchStroke[] {
  const k = Number.isFinite(craftAssist) ? clamp(craftAssist, 0, 100) / 100 : 0;
  let points: SketchPoint[] = stroke.points.slice();
  if (k > 0 && points.length > 1) {
    points = catmullRom(simplify(smoothPressure(oneEuro(points, k), k), 0.006 * k), stroke.closed);
  }
  const primary: SketchStroke = { ...stroke, points };
  if (!symmetryX) return [primary];
  const mirrored: SketchStroke = {
    ...primary,
    id: `${stroke.id}_sym`,
    points: points.map((p) => ({ ...p, x: 1 - p.x, ...(p.tiltX === undefined ? {} : { tiltX: -p.tiltX }) })),
  };
  return [primary, mirrored];
}

/* ---------------------------------------------------------------- lifting */

/** Visits pixels within `radius` of the stroke path (pixel space), with distance and local pressure. */
function forEachNearStroke(
  s: SketchStroke,
  w: number,
  h: number,
  radius: number,
  visit: (index: number, dist: number, pressure: number) => void,
): void {
  const n = s.points.length;
  const segments = n === 1 ? 1 : s.closed ? n : n - 1;
  for (let i = 0; i < segments; i++) {
    const a = s.points[i], b = s.points[(i + 1) % n];
    const ax = a.x * w, ay = a.y * h, dx = b.x * w - ax, dy = b.y * h - ay;
    // Short pieces keep each bounding box small on long diagonals.
    const pieces = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 16));
    for (let j = 0; j < pieces; j++) {
      const x0 = ax + (dx * j) / pieces, y0 = ay + (dy * j) / pieces;
      const x1 = ax + (dx * (j + 1)) / pieces, y1 = ay + (dy * (j + 1)) / pieces;
      const pressure = lerp(a.pressure, b.pressure, (j + 0.5) / pieces);
      const maxX = Math.min(w - 1, Math.ceil(Math.max(x0, x1) + radius));
      const maxY = Math.min(h - 1, Math.ceil(Math.max(y0, y1) + radius));
      for (let y = Math.max(0, Math.floor(Math.min(y0, y1) - radius)); y <= maxY; y++) {
        for (let x = Math.max(0, Math.floor(Math.min(x0, x1) - radius)); x <= maxX; x++) {
          const d = segDist(x + 0.5, y + 0.5, x0, y0, x1, y1);
          if (d <= radius) visit(y * w + x, d, pressure);
        }
      }
    }
  }
}

/** Even-odd scanline fill sampled at pixel centers. */
function fillPolygon(s: SketchStroke, w: number, h: number, mask: Uint8Array): void {
  const n = s.points.length;
  for (let y = 0; y < h; y++) {
    const cy = y + 0.5;
    const xs: number[] = [];
    for (let i = 0; i < n; i++) {
      const a = s.points[i], b = s.points[(i + 1) % n];
      const ay = a.y * h, by = b.y * h;
      if (ay <= cy === by <= cy) continue;
      xs.push((a.x + ((cy - ay) / (by - ay)) * (b.x - a.x)) * w);
    }
    xs.sort((p, q) => p - q);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const from = Math.max(0, Math.ceil(xs[i] - 0.5));
      const to = Math.min(w, Math.ceil(xs[i + 1] - 0.5));
      if (to > from) mask.fill(1, y * w + from, y * w + to);
    }
  }
}

/** Felzenszwalb-Huttenlocher 1D squared distance transform of `f` into `d`. */
function edt1d(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    v[++k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

/** Distance from each mask pixel to the nearest outside pixel; the canvas edge counts as outside. */
function distanceInside(mask: Uint8Array, w: number, h: number): Float64Array {
  const pw = w + 2, ph = h + 2;
  const grid = new Float64Array(pw * ph);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) if (mask[y * w + x]) grid[(y + 1) * pw + x + 1] = 1e20;
  }
  const n = Math.max(pw, ph);
  const f = new Float64Array(n), d = new Float64Array(n), z = new Float64Array(n + 1), v = new Int32Array(n);
  for (let x = 0; x < pw; x++) {
    for (let y = 0; y < ph; y++) f[y] = grid[y * pw + x];
    edt1d(f, ph, d, v, z);
    for (let y = 0; y < ph; y++) grid[y * pw + x] = d[y];
  }
  const out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < pw; x++) f[x] = grid[(y + 1) * pw + x];
    edt1d(f, pw, d, v, z);
    for (let x = 0; x < w; x++) out[y * w + x] = Math.sqrt(d[x + 1]);
  }
  return out;
}

export function liftSketchToGbuffer(
  doc: SketchDocument,
  opts: { baseRgb?: [number, number, number]; domeExponent?: number; depthScale?: number } = {},
): LiftedSketchGbuffer {
  const { width: w, height: h } = doc;
  const { baseRgb = [216, 208, 192], domeExponent = 2.0, depthScale = 1.0 } = opts;
  const size = w * h;
  const strokes = doc.strokes
    .filter((s) => s.layer === 'silhouette' || s.layer === 'crease')
    .flatMap((s) => stabilizeSketchStroke(s, doc.craftAssist, doc.symmetryX));

  const subjectMask = new Uint8Array(size);
  for (const s of strokes) {
    if (s.layer !== 'silhouette') continue;
    if (s.closed && s.points.length >= 3) fillPolygon(s, w, h, subjectMask);
    else forEachNearStroke(s, w, h, Math.max(0.75, s.widthPx / 2), (i) => { subjectMask[i] = 1; });
  }
  const partIds = subjectMask.slice();

  const dist = distanceInside(subjectMask, w, h);
  let dMax = 1;
  for (let i = 0; i < size; i++) if (dist[i] > dMax) dMax = dist[i];

  // Height is held in pixel units (dome profile * dMax) so a disc lifts to a true hemisphere at any resolution.
  const height = new Float64Array(size);
  const occlusion = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    if (!subjectMask[i]) continue;
    const dome = Math.sqrt(Math.max(0, 1 - Math.pow(1 - dist[i] / dMax, domeExponent)));
    height[i] = depthScale * dome * dMax;
    occlusion[i] = (1 - dome) * 0.35;
  }

  const stamp = new Float64Array(size);
  for (const s of strokes) {
    if (s.layer !== 'crease') continue;
    const valley = (s.polarity ?? 1) < 0;
    const sigma = Math.max(1, s.widthPx / 2);
    const touched: number[] = [];
    // Max (not sum) within one stroke, so overlapping segments do not pile up.
    forEachNearStroke(s, w, h, sigma * 3, (i, d, pressure) => {
      if (!subjectMask[i]) return;
      const g = pressure * Math.exp(-(d * d) / (2 * sigma * sigma));
      if (g > stamp[i]) {
        if (stamp[i] === 0) touched.push(i);
        stamp[i] = g;
      }
      if (d <= sigma && pressure > 0) partIds[i] = valley ? 3 : 2;
    });
    for (const i of touched) {
      height[i] += (valley ? -1 : 1) * stamp[i] * s.widthPx * depthScale;
      if (valley) occlusion[i] = Math.max(occlusion[i], stamp[i] * 0.65);
      stamp[i] = 0;
    }
  }

  const normalRgba = new Uint8Array(size * 4);
  const diffuseRgba = new Uint8Array(size * 4);
  const shadowMask = new Uint8Array(size);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!subjectMask[i]) continue;
      const dx = ((x < w - 1 ? height[i + 1] : 0) - (x > 0 ? height[i - 1] : 0)) / 2;
      const dRow = ((y < h - 1 ? height[i + w] : 0) - (y > 0 ? height[i - w] : 0)) / 2;
      const len = Math.hypot(dx, dRow, 1);
      // Camera Y is up and rows run down, so -dz/dy equals +dz/drow.
      normalRgba.set(
        [(-dx / len) * 127.5 + 127.5, (dRow / len) * 127.5 + 127.5, (1 / len) * 127.5 + 127.5].map(Math.round),
        i * 4,
      );
      normalRgba[i * 4 + 3] = 255;
      diffuseRgba.set([baseRgb[0], baseRgb[1], baseRgb[2], 255], i * 4);
      shadowMask[i] = Math.round(clamp(occlusion[i], 0, 1) * 255);
    }
  }

  const planes = [subjectMask, partIds, normalRgba, diffuseRgba, shadowMask];
  const bytes = new Uint8Array(8 + planes.reduce((sum, p) => sum + p.length, 0));
  const view = new DataView(bytes.buffer);
  view.setUint32(0, w);
  view.setUint32(4, h);
  let offset = 8;
  for (const p of planes) {
    bytes.set(p, offset);
    offset += p.length;
  }

  return {
    width: w, height: h, subjectMask, partIds, normalRgba, diffuseRgba, shadowMask,
    sha256: sha256Hex(bytes),
    ai_generated_pixels: 0,
  };
}

/* ---------------------------------------------------------------- redlines */

function regionLabel(x: number, y: number): string {
  const row = y < 1 / 3 ? 'upper' : y > 2 / 3 ? 'lower' : 'middle';
  const col = x < 1 / 3 ? 'left' : x > 2 / 3 ? 'right' : 'center';
  return row === 'middle' && col === 'center' ? 'center' : `${row}-${col}`;
}

function bounds(xs: readonly { x: number; y: number }[]): RedlineHint['bbox'] {
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const p of xs) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  return { minX, minY, maxX, maxY };
}

export function compileRedlineHints(doc: SketchDocument): RedlineHintReport {
  const hints: RedlineHint[] = doc.strokes
    .filter((s) => s.layer === 'redline_fix' && s.points.length > 0)
    .map((s) => {
      const first = s.points[0], last = s.points[s.points.length - 1];
      const bbox = bounds(s.points);
      const diagonal = Math.hypot(bbox.maxX - bbox.minX, bbox.maxY - bbox.minY);
      const centroid = { x: (bbox.minX + bbox.maxX) / 2, y: (bbox.minY + bbox.maxY) / 2 };
      const closedLoop =
        s.closed || (s.points.length > 3 && diagonal > 0.01 && Math.hypot(last.x - first.x, last.y - first.y) <= diagonal * 0.2);
      return {
        strokeId: s.id,
        bbox,
        centroid,
        areaFrac: (bbox.maxX - bbox.minX) * (bbox.maxY - bbox.minY),
        // Screen convention: 0 = right, 90 = down, in [0, 360).
        directionDeg: ((Math.atan2(last.y - first.y, last.x - first.x) * 180) / Math.PI + 360) % 360,
        closedLoop,
        regionLabel: regionLabel(centroid.x, centroid.y),
        ...(s.note ? { note: s.note } : {}),
      };
    });

  const combinedBbox = hints.length
    ? bounds(hints.flatMap(({ bbox: b }) => [{ x: b.minX, y: b.minY }, { x: b.maxX, y: b.maxY }]))
    : null;
  const summary = hints.length
    ? `${hints.length} redline mark${hints.length === 1 ? '' : 's'}: ${hints
        .map((r) => `${r.closedLoop ? 'circled' : 'stroke at'} ${r.regionLabel}${r.note ? ` ("${r.note}")` : ''}`)
        .join('; ')}.`
    : 'No redline marks.';

  return { count: hints.length, hints, combinedBbox, summary };
}

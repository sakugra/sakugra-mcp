/**
 * Deterministic 2D Signed Distance Field (SDF), Cubic-Bezier, Sakugra Nib-Prism Emblem,
 * and Bespoke Geometric Display Typography Engine (`vectorSdf.ts`).
 *
 * 100% pure TypeScript, zero external dependencies, zero Node imports (runs identically in
 * Node CLI/MCP, Browser Web Workers, and WebGL2 / Vulkan reference verification).
 */
import { PI, cos, exp, sin } from './detMath.ts';

const sqrt = Math.sqrt;
function hypot(x: number, y: number, z = 0): number {
  return Math.sqrt(x * x + y * y + z * z);
}

export interface Vec2 {
  readonly x: number;
  readonly y: number;
}

export interface CubicBezierSegment {
  readonly p0: Vec2;
  readonly p1: Vec2;
  readonly p2: Vec2;
  readonly p3: Vec2;
}

export interface EmblemFieldSample {
  /** Signed distance in normalized emblem coordinates (`[-1.2, 1.2]`), `< 0` inside mark. */
  readonly sdf: number;
  /** Analytical 3D bevel/pillow unit normal (`nx^2 + ny^2 + nz^2 = 1`). */
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  /** Semantic sub-part ID: 0=bg, 1=compass_ring, 2=upper_nib, 3=lower_nib, 4=impact_spark, 5=vernier_tick. */
  readonly partId: number;
  /** `[0..1]` ruler-and-compass construction guide intensity (circles, tangents, `[+]` reticles). */
  readonly constructionMask: number;
  /** `[0..1]` focal sakuga impact star-spark glow weight near `(0, 0)`. */
  readonly sparkMask: number;
  /** `[0..1]` grazing rim highlight weight. */
  readonly rimMask: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-9, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// --------------------------------------------------------- 2D SDF Primitives & CSG

export function sdCircle(px: number, py: number, cx: number, cy: number, r: number): number {
  return hypot(px - cx, py - cy) - r;
}

export function sdSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const pax = px - ax;
  const pay = py - ay;
  const bax = bx - ax;
  const bay = by - ay;
  const denom = bax * bax + bay * bay;
  const h = denom > 1e-12 ? clamp((pax * bax + pay * bay) / denom, 0, 1) : 0;
  return hypot(pax - bax * h, pay - bay * h);
}

export function sdOrientedBox(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  thickness: number,
): number {
  const lx = bx - ax;
  const ly = by - ay;
  const len = hypot(lx, ly);
  if (len < 1e-9) return hypot(px - ax, py - ay) - thickness * 0.5;
  const ux = lx / len;
  const uy = ly / len;
  const mx = px - (ax + bx) * 0.5;
  const my = py - (ay + by) * 0.5;
  const qx = Math.abs( ux * mx + uy * my) - len * 0.5;
  const qy = Math.abs(-uy * mx + ux * my) - thickness * 0.5;
  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  return hypot(ox, oy) + Math.min(Math.max(qx, qy), 0);
}

export function sdBox(px: number, py: number, cx: number, cy: number, hx: number, hy: number): number {
  const dx = Math.abs(px - cx) - hx;
  const dy = Math.abs(py - cy) - hy;
  return hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
}

/** Exact signed distance to a closed 2D polygon (`< 0` inside, `> 0` outside). */
export function sdPolygon(px: number, py: number, verts: readonly [number, number][]): number {
  const n = verts.length;
  if (n < 3) return 1e6;
  let d2 = Infinity;
  let s = 1;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const vx = verts[i][0];
    const vy = verts[i][1];
    const wx = verts[j][0];
    const wy = verts[j][1];
    const ex = wx - vx;
    const ey = wy - vy;
    const wxp = px - vx;
    const wyp = py - vy;
    const denom = ex * ex + ey * ey;
    const h = denom > 1e-12 ? clamp((wxp * ex + wyp * ey) / denom, 0, 1) : 0;
    const bx = wxp - ex * h;
    const by = wyp - ey * h;
    const curD2 = bx * bx + by * by;
    if (curD2 < d2) d2 = curD2;

    const c1 = py >= vy;
    const c2 = py < wy;
    const c3 = ex * wyp > ey * wxp;
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
  }
  return s * sqrt(d2);
}

/** Exact 4-point concave Sakuga Impact Star (`✦`) SDF centered at `(cx, cy)`. */
export function sdSakugaStar4(
  px: number,
  py: number,
  cx: number,
  cy: number,
  outerRadius: number,
  waistRatio = 0.22,
  rotRad = 0,
): number {
  const dx = px - cx;
  const dy = py - cy;
  const c = cos(-rotRad);
  const s = sin(-rotRad);
  const rx = Math.abs(dx * c - dy * s);
  const ry = Math.abs(dx * s + dy * c);
  const w = outerRadius * waistRatio;
  const verts: readonly [number, number][] = [
    [0, outerRadius],
    [w, w],
    [outerRadius, 0],
    [w, -w],
    [0, -outerRadius],
    [-w, -w],
    [-outerRadius, 0],
    [-w, w],
  ];
  return sdPolygon(rx, ry, verts);
}

/** Deterministic subdivided Cubic-Bezier distance & unit tangent evaluator. */
export function evalCubicBezierPoint(seg: CubicBezierSegment, t: number): Vec2 {
  const u = 1 - t;
  const b0 = u * u * u;
  const b1 = 3 * u * u * t;
  const b2 = 3 * u * t * t;
  const b3 = t * t * t;
  return {
    x: b0 * seg.p0.x + b1 * seg.p1.x + b2 * seg.p2.x + b3 * seg.p3.x,
    y: b0 * seg.p0.y + b1 * seg.p1.y + b2 * seg.p2.y + b3 * seg.p3.y,
  };
}

export function sdCubicBezier(px: number, py: number, seg: CubicBezierSegment, steps = 20): number {
  let best = Infinity;
  let prev = seg.p0;
  for (let i = 1; i <= steps; i++) {
    const cur = evalCubicBezierPoint(seg, i / steps);
    const d = sdSegment(px, py, prev.x, prev.y, cur.x, cur.y);
    if (d < best) best = d;
    prev = cur;
  }
  return best;
}

export function sdUnion(a: number, b: number): number {
  return a < b ? a : b;
}

export function sdSubtract(base: number, cut: number): number {
  return base > -cut ? base : -cut;
}

export function sdSmoothUnion(a: number, b: number, k: number): number {
  if (k <= 1e-6) return a < b ? a : b;
  const h = clamp(0.5 + (0.5 * (b - a)) / k, 0, 1);
  return b * (1 - h) + a * h - k * h * (1 - h);
}

// ----------------------------------------- SAKUGRA Iconic Emblem ("The Nib-Aperture Prism")

/**
 * Canonical polygon vertices for the upper interlocking `S`-Nib Prism blade in `[-1, 1]^2`
 * emblem space (`y` points UP in canonical math space; SVG/raster flips `y` cleanly).
 *
 * The lower blade is the exact `180-deg` rotational image `(-x, -y)`, creating `C_2` rotational
 * symmetry around the central Sakuga Impact Star (`✦`) at `(0, 0)`.
 */
export const SAKUGRA_UPPER_BLADE_POLY: readonly [number, number][] = [
  [-0.50, 0.08],
  [-0.18, 0.56],
  [0.58, 0.56],
  [0.28, 0.24],
  [-0.08, 0.24],
  [-0.22, 0.08],
];

export const SAKUGRA_LOWER_BLADE_POLY: readonly [number, number][] = SAKUGRA_UPPER_BLADE_POLY.map(
  ([x, y]) => [-x, -y] as [number, number],
);

function sdCompassSplitRing(px: number, py: number): number {
  const r = hypot(px, py);
  const ringD = Math.abs(r - 0.80) - 0.058;
  // Two opposing 45-deg Sakuga slash gaps at +45 deg and -135 deg
  const diag = (px + py) * 0.7071067811865476;
  const perp = (px - py) * 0.7071067811865476;
  const slashCut = Math.max(Math.abs(perp) - 0.135, -(Math.abs(diag) - 0.42));
  return sdSubtract(ringD, slashCut);
}

function sdVernierTicks(px: number, py: number): number {
  const ax = Math.abs(px);
  const ay = Math.abs(py);
  const vertTick = sdBox(ax, ay, 0, 0.915, 0.018, 0.048);
  const horzTick = sdBox(ax, ay, 0.915, 0, 0.048, 0.018);
  return sdUnion(vertTick, horzTick);
}

function rawEmblemParts(px: number, py: number): { sdf: number; partId: number } {
  const ring = sdCompassSplitRing(px, py);
  const ticks = sdVernierTicks(px, py);
  let upper = sdPolygon(px, py, SAKUGRA_UPPER_BLADE_POLY);
  let lower = sdPolygon(px, py, SAKUGRA_LOWER_BLADE_POLY);
  // Carve precision fountain-nib ink channels along the blade spines
  const upperSlit = sdSegment(px, py, -0.14, 0.40, 0.36, 0.40) - 0.016;
  const lowerSlit = sdSegment(px, py, 0.14, -0.40, -0.36, -0.40) - 0.016;
  upper = sdSubtract(upper, upperSlit);
  lower = sdSubtract(lower, lowerSlit);

  const star = sdSakugaStar4(px, py, 0, 0, 0.215, 0.23, 0);

  let sdf = ring;
  let partId = 1;
  if (upper < sdf) {
    sdf = upper;
    partId = 2;
  }
  if (lower < sdf) {
    sdf = lower;
    partId = 3;
  }
  if (star < sdf) {
    sdf = star;
    partId = 4;
  }
  if (ticks < sdf) {
    sdf = ticks;
    partId = 5;
  }
  return { sdf, partId };
}

function evalConstructionOverlay(px: number, py: number, pxScale: number): number {
  const lineW = Math.max(0.004, pxScale * 1.15);
  const cOuter = Math.abs(hypot(px, py) - 0.80);
  const cInner = Math.abs(hypot(px, py) - 0.56);
  const cCore = Math.abs(hypot(px, py) - 0.215);
  const diagA = Math.abs(px - py) * 0.7071067811865476;
  const diagB = Math.abs(px + py) * 0.7071067811865476;
  const axisX = Math.abs(py);
  const axisY = Math.abs(px);

  const minLine = Math.min(cOuter, cInner, cCore, diagA, diagB, axisX, axisY);
  let mask = 1 - smoothstep(lineW * 0.45, lineW * 1.55, minLine);

  // Precision `[+]` reticles at the 4 golden compass intersections `(±0.5657, ±0.5657)`
  const rx = Math.abs(Math.abs(px) - 0.5657);
  const ry = Math.abs(Math.abs(py) - 0.5657);
  const cross = Math.min(
    Math.max(rx - lineW * 0.85, ry - 0.042),
    Math.max(ry - lineW * 0.85, rx - 0.042),
  );
  if (cross < lineW) {
    mask = Math.max(mask, 1 - smoothstep(0, lineW, cross));
  }
  return clamp(mask, 0, 1);
}

/**
 * Evaluate the continuous Sakugra Nib-Aperture Emblem field at canonical math point `(px, py)`
 * (`px, py` in `[-1.15, 1.15]`, `+y` UP). Computes exact SDF, finite-difference 3D bevel normal,
 * semantic `partId`, ruler-and-compass `constructionMask`, and focal `sparkMask`.
 */
export function evalSakugraEmblemField(px: number, py: number, pixelWorldSize = 0.004): EmblemFieldSample {
  const center = rawEmblemParts(px, py);
  const eps = 0.0035;
  const dx = rawEmblemParts(px + eps, py).sdf - rawEmblemParts(px - eps, py).sdf;
  const dy = rawEmblemParts(px, py + eps).sdf - rawEmblemParts(px, py - eps).sdf;
  const gradLen = hypot(dx, dy);

  // Inside the mark (`sdf < 0`), sculpt a crisp prismatic bevel normal so 3D PBR/Doré/Chrome shaders gleam!
  const bevelDepth = clamp(-center.sdf / 0.11, 0, 1);
  let nx = gradLen > 1e-8 ? (dx / gradLen) * (1 - bevelDepth * 0.58) : 0;
  let ny = gradLen > 1e-8 ? (dy / gradLen) * (1 - bevelDepth * 0.58) : 0;
  // Faceted dihedral ridge boost on the two nib blades
  if (center.partId === 2) {
    nx -= 0.22 * bevelDepth;
    ny += 0.28 * bevelDepth;
  } else if (center.partId === 3) {
    nx += 0.22 * bevelDepth;
    ny -= 0.28 * bevelDepth;
  } else if (center.partId === 4) {
    nx *= 0.45;
    ny *= 0.45;
  }
  const nzRaw = sqrt(Math.max(0.08, 1 - Math.min(0.92, nx * nx + ny * ny)));
  const invN = 1 / hypot(nx, ny, nzRaw);
  nx *= invN;
  ny *= invN;
  const nz = nzRaw * invN;

  const rimMask = center.sdf < 0 ? 1 - smoothstep(0.0, 0.045, -center.sdf) : 0;
  const rOrigin = hypot(px, py);
  const sparkMask = clamp(exp(-rOrigin * rOrigin * 16) * (center.partId === 4 ? 1.0 : 0.65), 0, 1);
  const constructionMask = evalConstructionOverlay(px, py, pixelWorldSize);

  return {
    sdf: center.sdf,
    nx,
    ny,
    nz,
    partId: center.sdf <= 0 ? center.partId : 0,
    constructionMask,
    sparkMask,
    rimMask,
  };
}

/**
 * Emit a crisp, zero-dependency, pixel-exact `<svg>` of the Sakugra Nib-Aperture Emblem
 * (with optional drafting-compass construction layer).
 */
export function renderSakugraEmblemSvg(opts: {
  size?: number;
  bgHex?: string | null;
  primaryHex?: string;
  accentHex?: string;
  cyanHex?: string;
  showConstruction?: boolean;
  roundedBgRadius?: number;
} = {}): string {
  const size = opts.size ?? 512;
  const primary = `#${(opts.primaryHex ?? 'f4efe6').replace(/^#/, '')}`;
  const accent = `#${(opts.accentHex ?? 'ff3b2f').replace(/^#/, '')}`;
  const cyan = `#${(opts.cyanHex ?? '38f2ff').replace(/^#/, '')}`;
  const half = size / 2;
  const scale = size * 0.43;

  const mapPt = (x: number, y: number): string =>
    `${(half + x * scale).toFixed(2)},${(half - y * scale).toFixed(2)}`;

  const polyPath = (pts: readonly [number, number][]): string =>
    `M ${pts.map(([x, y]) => mapPt(x, y)).join(' L ')} Z`;

  // Compass ring arcs: two clean 146-deg annular sectors separated by the 45-deg Sakuga slash cuts
  const arcSector = (a0Deg: number, a1Deg: number, rOut: number, rIn: number): string => {
    const a0 = (a0Deg * PI) / 180;
    const a1 = (a1Deg * PI) / 180;
    const x0o = half + rOut * scale * cos(a0);
    const y0o = half - rOut * scale * sin(a0);
    const x1o = half + rOut * scale * cos(a1);
    const y1o = half - rOut * scale * sin(a1);
    const x1i = half + rIn * scale * cos(a1);
    const y1i = half - rIn * scale * sin(a1);
    const x0i = half + rIn * scale * cos(a0);
    const y0i = half - rIn * scale * sin(a0);
    const large = Math.abs(a1Deg - a0Deg) > 180 ? 1 : 0;
    const R = (rOut * scale).toFixed(2);
    const r = (rIn * scale).toFixed(2);
    return `M ${x0o.toFixed(2)} ${y0o.toFixed(2)} A ${R} ${R} 0 ${large} 0 ${x1o.toFixed(2)} ${y1o.toFixed(2)} L ${x1i.toFixed(2)} ${y1i.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${x0i.toFixed(2)} ${y0i.toFixed(2)} Z`;
  };

  const starPts: [number, number][] = [];
  const rOut = 0.215;
  const rWaist = rOut * 0.23;
  const rawStar: [number, number][] = [
    [0, rOut],
    [rWaist, rWaist],
    [rOut, 0],
    [rWaist, -rWaist],
    [0, -rOut],
    [-rWaist, -rWaist],
    [-rOut, 0],
    [-rWaist, rWaist],
  ];
  for (const p of rawStar) starPts.push(p);

  const lines: string[] = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" fill="none">`,
  ];
  if (opts.bgHex) {
    const bg = `#${opts.bgHex.replace(/^#/, '')}`;
    const rx = opts.roundedBgRadius ?? 0;
    lines.push(
      `  <rect width="${size}" height="${size}"${rx > 0 ? ` rx="${rx}"` : ''} fill="${bg}"/>`,
    );
  }
  if (opts.showConstruction) {
    lines.push(`  <g stroke="${cyan}" stroke-opacity="0.24" stroke-width="1.25">`);
    lines.push(`    <circle cx="${half}" cy="${half}" r="${(0.80 * scale).toFixed(2)}" stroke-dasharray="5 4"/>`);
    lines.push(`    <circle cx="${half}" cy="${half}" r="${(0.56 * scale).toFixed(2)}" stroke-dasharray="3 4"/>`);
    lines.push(`    <line x1="0" y1="${half}" x2="${size}" y2="${half}"/>`);
    lines.push(`    <line x1="${half}" y1="0" x2="${half}" y2="${size}"/>`);
    lines.push(`    <line x1="0" y1="${size}" x2="${size}" y2="0"/>`);
    lines.push(`  </g>`);
  }

  // Split compass ring
  lines.push(`  <path d="${arcSector(56, 214, 0.858, 0.742)}" fill="${primary}"/>`);
  lines.push(`  <path d="${arcSector(236, 394, 0.858, 0.742)}" fill="${primary}"/>`);

  // Cardinal Vernier ticks
  const tickLong = (0.096 * scale).toFixed(2);
  const tickShort = (0.036 * scale).toFixed(2);
  const tickCenter = 0.915 * scale;
  lines.push(
    `  <rect x="${(half - Number(tickShort) / 2).toFixed(2)}" y="${(half - tickCenter - Number(tickLong) / 2).toFixed(2)}" width="${tickShort}" height="${tickLong}" fill="${cyan}"/>`,
  );
  lines.push(
    `  <rect x="${(half - Number(tickShort) / 2).toFixed(2)}" y="${(half + tickCenter - Number(tickLong) / 2).toFixed(2)}" width="${tickShort}" height="${tickLong}" fill="${cyan}"/>`,
  );
  lines.push(
    `  <rect x="${(half - tickCenter - Number(tickLong) / 2).toFixed(2)}" y="${(half - Number(tickShort) / 2).toFixed(2)}" width="${tickLong}" height="${tickShort}" fill="${cyan}"/>`,
  );
  lines.push(
    `  <rect x="${(half + tickCenter - Number(tickLong) / 2).toFixed(2)}" y="${(half - Number(tickShort) / 2).toFixed(2)}" width="${tickLong}" height="${tickShort}" fill="${cyan}"/>`,
  );

  // Upper & Lower Interlocking Nib-Prism Blades with nib ink slits
  const slitStroke = opts.bgHex ? `#${opts.bgHex.replace(/^#/, '')}` : '#07080c';
  lines.push(`  <path d="${polyPath(SAKUGRA_UPPER_BLADE_POLY)}" fill="${primary}"/>`);
  lines.push(`  <path d="${polyPath(SAKUGRA_LOWER_BLADE_POLY)}" fill="${primary}"/>`);
  lines.push(
    `  <line x1="${(half - 0.14 * scale).toFixed(2)}" y1="${(half - 0.40 * scale).toFixed(2)}" x2="${(half + 0.36 * scale).toFixed(2)}" y2="${(half - 0.40 * scale).toFixed(2)}" stroke="${slitStroke}" stroke-width="${(0.032 * scale).toFixed(2)}" stroke-linecap="round"/>`,
  );
  lines.push(
    `  <line x1="${(half + 0.14 * scale).toFixed(2)}" y1="${(half + 0.40 * scale).toFixed(2)}" x2="${(half - 0.36 * scale).toFixed(2)}" y2="${(half + 0.40 * scale).toFixed(2)}" stroke="${slitStroke}" stroke-width="${(0.032 * scale).toFixed(2)}" stroke-linecap="round"/>`,
  );

  // Central Sakuga Impact Star (`✦`) in signature Vermilion
  lines.push(`  <path d="${polyPath(starPts)}" fill="${accent}"/>`);
  lines.push(`  <circle cx="${half}" cy="${half}" r="${(0.038 * scale).toFixed(2)}" fill="${primary}"/>`);
  lines.push(`</svg>\n`);
  return lines.join('\n');
}

// ------------------------- Bespoke Geometric Vector Display Font (`SAKUGRA Sans / Mono`)

/**
 * Stroke segment `[x0, y0, x1, y1]` in normalized glyph cell `[0..0.72] x [0..1.0]` (`y=0` top, `y=1` baseline).
 * Designed with sharp architectural proportions so headlines, wordmarks, and technical telemetry
 * evaluate via analytical 2D SDF at ANY resolution with razor-sharp 4x supersampled anti-aliasing!
 */
type GlyphSeg = readonly [number, number, number, number];

const VECTOR_GLYPHS: Record<string, readonly GlyphSeg[]> = {
  A: [
    [0.04, 1.0, 0.36, 0.0],
    [0.36, 0.0, 0.68, 1.0],
    [0.16, 0.64, 0.56, 0.64],
  ],
  B: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 0.0, 0.50, 0.0],
    [0.50, 0.0, 0.64, 0.14],
    [0.64, 0.14, 0.64, 0.36],
    [0.64, 0.36, 0.50, 0.48],
    [0.06, 0.48, 0.52, 0.48],
    [0.52, 0.48, 0.66, 0.62],
    [0.66, 0.62, 0.66, 0.86],
    [0.66, 0.86, 0.50, 1.0],
    [0.50, 1.0, 0.06, 1.0],
  ],
  C: [
    [0.66, 0.18, 0.50, 0.0],
    [0.50, 0.0, 0.20, 0.0],
    [0.20, 0.0, 0.06, 0.16],
    [0.06, 0.16, 0.06, 0.84],
    [0.06, 0.84, 0.20, 1.0],
    [0.20, 1.0, 0.50, 1.0],
    [0.50, 1.0, 0.66, 0.82],
  ],
  D: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 0.0, 0.46, 0.0],
    [0.46, 0.0, 0.66, 0.20],
    [0.66, 0.20, 0.66, 0.80],
    [0.66, 0.80, 0.46, 1.0],
    [0.46, 1.0, 0.06, 1.0],
  ],
  E: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 0.0, 0.64, 0.0],
    [0.06, 0.48, 0.52, 0.48],
    [0.06, 1.0, 0.64, 1.0],
  ],
  F: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 0.0, 0.64, 0.0],
    [0.06, 0.48, 0.50, 0.48],
  ],
  G: [
    [0.66, 0.16, 0.50, 0.0],
    [0.50, 0.0, 0.20, 0.0],
    [0.20, 0.0, 0.06, 0.16],
    [0.06, 0.16, 0.06, 0.84],
    [0.06, 0.84, 0.20, 1.0],
    [0.20, 1.0, 0.54, 1.0],
    [0.54, 1.0, 0.66, 0.86],
    [0.66, 0.86, 0.66, 0.52],
    [0.66, 0.52, 0.38, 0.52],
  ],
  H: [
    [0.06, 0.0, 0.06, 1.0],
    [0.66, 0.0, 0.66, 1.0],
    [0.06, 0.48, 0.66, 0.48],
  ],
  I: [
    [0.36, 0.0, 0.36, 1.0],
    [0.16, 0.0, 0.56, 0.0],
    [0.16, 1.0, 0.56, 1.0],
  ],
  J: [
    [0.58, 0.0, 0.58, 0.82],
    [0.58, 0.82, 0.42, 1.0],
    [0.42, 1.0, 0.20, 1.0],
    [0.20, 1.0, 0.06, 0.84],
  ],
  K: [
    [0.06, 0.0, 0.06, 1.0],
    [0.66, 0.0, 0.12, 0.52],
    [0.24, 0.40, 0.68, 1.0],
  ],
  L: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 1.0, 0.64, 1.0],
  ],
  M: [
    [0.04, 1.0, 0.04, 0.0],
    [0.04, 0.0, 0.36, 0.56],
    [0.36, 0.56, 0.68, 0.0],
    [0.68, 0.0, 0.68, 1.0],
  ],
  N: [
    [0.06, 1.0, 0.06, 0.0],
    [0.06, 0.0, 0.66, 1.0],
    [0.66, 1.0, 0.66, 0.0],
  ],
  O: [
    [0.20, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.66, 0.16],
    [0.66, 0.16, 0.66, 0.84],
    [0.66, 0.84, 0.52, 1.0],
    [0.52, 1.0, 0.20, 1.0],
    [0.20, 1.0, 0.06, 0.84],
    [0.06, 0.84, 0.06, 0.16],
    [0.06, 0.16, 0.20, 0.0],
  ],
  P: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 0.0, 0.50, 0.0],
    [0.50, 0.0, 0.66, 0.14],
    [0.66, 0.14, 0.66, 0.38],
    [0.66, 0.38, 0.50, 0.52],
    [0.50, 0.52, 0.06, 0.52],
  ],
  Q: [
    [0.20, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.66, 0.16],
    [0.66, 0.16, 0.66, 0.84],
    [0.66, 0.84, 0.52, 1.0],
    [0.52, 1.0, 0.20, 1.0],
    [0.20, 1.0, 0.06, 0.84],
    [0.06, 0.84, 0.06, 0.16],
    [0.06, 0.16, 0.20, 0.0],
    [0.42, 0.72, 0.70, 1.04],
  ],
  R: [
    [0.06, 0.0, 0.06, 1.0],
    [0.06, 0.0, 0.50, 0.0],
    [0.50, 0.0, 0.66, 0.14],
    [0.66, 0.14, 0.66, 0.36],
    [0.66, 0.36, 0.50, 0.50],
    [0.50, 0.50, 0.06, 0.50],
    [0.40, 0.50, 0.68, 1.0],
  ],
  S: [
    [0.64, 0.14, 0.50, 0.0],
    [0.50, 0.0, 0.18, 0.0],
    [0.18, 0.0, 0.06, 0.14],
    [0.06, 0.14, 0.06, 0.36],
    [0.06, 0.36, 0.18, 0.48],
    [0.18, 0.48, 0.54, 0.48],
    [0.54, 0.48, 0.66, 0.62],
    [0.66, 0.62, 0.66, 0.86],
    [0.66, 0.86, 0.52, 1.0],
    [0.52, 1.0, 0.18, 1.0],
    [0.18, 1.0, 0.04, 0.86],
  ],
  T: [
    [0.02, 0.0, 0.70, 0.0],
    [0.36, 0.0, 0.36, 1.0],
  ],
  U: [
    [0.06, 0.0, 0.06, 0.84],
    [0.06, 0.84, 0.20, 1.0],
    [0.20, 1.0, 0.52, 1.0],
    [0.52, 1.0, 0.66, 0.84],
    [0.66, 0.84, 0.66, 0.0],
  ],
  V: [
    [0.04, 0.0, 0.36, 1.0],
    [0.36, 1.0, 0.68, 0.0],
  ],
  W: [
    [0.02, 0.0, 0.18, 1.0],
    [0.18, 1.0, 0.36, 0.38],
    [0.36, 0.38, 0.54, 1.0],
    [0.54, 1.0, 0.70, 0.0],
  ],
  X: [
    [0.06, 0.0, 0.66, 1.0],
    [0.66, 0.0, 0.06, 1.0],
  ],
  Y: [
    [0.04, 0.0, 0.36, 0.50],
    [0.68, 0.0, 0.36, 0.50],
    [0.36, 0.50, 0.36, 1.0],
  ],
  Z: [
    [0.06, 0.0, 0.66, 0.0],
    [0.66, 0.0, 0.06, 1.0],
    [0.06, 1.0, 0.66, 1.0],
  ],
  '0': [
    [0.20, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.64, 0.16],
    [0.64, 0.16, 0.64, 0.84],
    [0.64, 0.84, 0.52, 1.0],
    [0.52, 1.0, 0.20, 1.0],
    [0.20, 1.0, 0.08, 0.84],
    [0.08, 0.84, 0.08, 0.16],
    [0.08, 0.16, 0.20, 0.0],
    [0.14, 0.82, 0.58, 0.18],
  ],
  '1': [
    [0.18, 0.18, 0.38, 0.0],
    [0.38, 0.0, 0.38, 1.0],
    [0.16, 1.0, 0.60, 1.0],
  ],
  '2': [
    [0.08, 0.18, 0.22, 0.0],
    [0.22, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.64, 0.16],
    [0.64, 0.16, 0.64, 0.38],
    [0.64, 0.38, 0.08, 1.0],
    [0.08, 1.0, 0.66, 1.0],
  ],
  '3': [
    [0.08, 0.14, 0.22, 0.0],
    [0.22, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.64, 0.14],
    [0.64, 0.14, 0.64, 0.36],
    [0.64, 0.36, 0.48, 0.48],
    [0.26, 0.48, 0.48, 0.48],
    [0.48, 0.48, 0.66, 0.62],
    [0.66, 0.62, 0.66, 0.86],
    [0.66, 0.86, 0.52, 1.0],
    [0.52, 1.0, 0.20, 1.0],
    [0.20, 1.0, 0.08, 0.86],
  ],
  '4': [
    [0.50, 1.0, 0.50, 0.0],
    [0.50, 0.0, 0.06, 0.66],
    [0.06, 0.66, 0.68, 0.66],
  ],
  '5': [
    [0.62, 0.0, 0.10, 0.0],
    [0.10, 0.0, 0.08, 0.46],
    [0.08, 0.46, 0.52, 0.46],
    [0.52, 0.46, 0.66, 0.60],
    [0.66, 0.60, 0.66, 0.86],
    [0.66, 0.86, 0.52, 1.0],
    [0.52, 1.0, 0.18, 1.0],
    [0.18, 1.0, 0.06, 0.86],
  ],
  '6': [
    [0.58, 0.08, 0.46, 0.0],
    [0.46, 0.0, 0.20, 0.0],
    [0.20, 0.0, 0.08, 0.18],
    [0.08, 0.18, 0.08, 0.84],
    [0.08, 0.84, 0.20, 1.0],
    [0.20, 1.0, 0.52, 1.0],
    [0.52, 1.0, 0.64, 0.84],
    [0.64, 0.84, 0.64, 0.60],
    [0.64, 0.60, 0.52, 0.48],
    [0.52, 0.48, 0.08, 0.48],
  ],
  '7': [
    [0.06, 0.0, 0.66, 0.0],
    [0.66, 0.0, 0.26, 1.0],
  ],
  '8': [
    [0.20, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.64, 0.14],
    [0.64, 0.14, 0.64, 0.36],
    [0.64, 0.36, 0.52, 0.48],
    [0.52, 0.48, 0.20, 0.48],
    [0.20, 0.48, 0.08, 0.36],
    [0.08, 0.36, 0.08, 0.14],
    [0.08, 0.14, 0.20, 0.0],
    [0.20, 0.48, 0.06, 0.62],
    [0.06, 0.62, 0.06, 0.86],
    [0.06, 0.86, 0.20, 1.0],
    [0.20, 1.0, 0.52, 1.0],
    [0.52, 1.0, 0.66, 0.86],
    [0.66, 0.86, 0.66, 0.62],
    [0.66, 0.62, 0.52, 0.48],
  ],
  '9': [
    [0.64, 0.52, 0.20, 0.52],
    [0.20, 0.52, 0.08, 0.38],
    [0.08, 0.38, 0.08, 0.16],
    [0.08, 0.16, 0.20, 0.0],
    [0.20, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.64, 0.16],
    [0.64, 0.16, 0.64, 0.84],
    [0.64, 0.84, 0.50, 1.0],
    [0.50, 1.0, 0.20, 1.0],
  ],
  '.': [[0.34, 0.90, 0.38, 1.0]],
  ',': [[0.38, 0.88, 0.28, 1.10]],
  ':': [
    [0.36, 0.26, 0.36, 0.34],
    [0.36, 0.74, 0.36, 0.82],
  ],
  '-': [[0.14, 0.50, 0.58, 0.50]],
  '_': [[0.04, 1.02, 0.68, 1.02]],
  '+': [
    [0.36, 0.24, 0.36, 0.76],
    [0.12, 0.50, 0.60, 0.50],
  ],
  '/': [[0.10, 1.0, 0.62, 0.0]],
  '|': [[0.36, 0.0, 0.36, 1.0]],
  '[': [
    [0.50, 0.0, 0.20, 0.0],
    [0.20, 0.0, 0.20, 1.0],
    [0.20, 1.0, 0.50, 1.0],
  ],
  ']': [
    [0.22, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.52, 1.0],
    [0.52, 1.0, 0.22, 1.0],
  ],
  '(': [
    [0.48, 0.0, 0.24, 0.28],
    [0.24, 0.28, 0.24, 0.72],
    [0.24, 0.72, 0.48, 1.0],
  ],
  ')': [
    [0.24, 0.0, 0.48, 0.28],
    [0.48, 0.28, 0.48, 0.72],
    [0.48, 0.72, 0.24, 1.0],
  ],
  '$': [
    [0.60, 0.18, 0.48, 0.06],
    [0.48, 0.06, 0.22, 0.06],
    [0.22, 0.06, 0.10, 0.20],
    [0.10, 0.20, 0.10, 0.36],
    [0.10, 0.36, 0.22, 0.48],
    [0.22, 0.48, 0.50, 0.48],
    [0.50, 0.48, 0.62, 0.62],
    [0.62, 0.62, 0.62, 0.80],
    [0.62, 0.80, 0.50, 0.94],
    [0.50, 0.94, 0.20, 0.94],
    [0.20, 0.94, 0.08, 0.82],
    [0.36, -0.08, 0.36, 1.08],
  ],
  '%': [
    [0.10, 0.96, 0.62, 0.04],
    [0.14, 0.10, 0.26, 0.10],
    [0.26, 0.10, 0.26, 0.24],
    [0.26, 0.24, 0.14, 0.24],
    [0.14, 0.24, 0.14, 0.10],
    [0.46, 0.76, 0.58, 0.76],
    [0.58, 0.76, 0.58, 0.90],
    [0.58, 0.90, 0.46, 0.90],
    [0.46, 0.90, 0.46, 0.76],
  ],
  '@': [
    [0.56, 0.66, 0.56, 0.34],
    [0.56, 0.34, 0.32, 0.34],
    [0.32, 0.34, 0.24, 0.48],
    [0.24, 0.48, 0.32, 0.66],
    [0.32, 0.66, 0.66, 0.66],
    [0.66, 0.66, 0.66, 0.18],
    [0.66, 0.18, 0.50, 0.0],
    [0.50, 0.0, 0.22, 0.0],
    [0.22, 0.0, 0.06, 0.18],
    [0.06, 0.18, 0.06, 0.82],
    [0.06, 0.82, 0.22, 1.0],
    [0.22, 1.0, 0.56, 1.0],
  ],
  '?': [
    [0.12, 0.18, 0.24, 0.0],
    [0.24, 0.0, 0.52, 0.0],
    [0.52, 0.0, 0.64, 0.16],
    [0.64, 0.16, 0.64, 0.34],
    [0.64, 0.34, 0.36, 0.56],
    [0.36, 0.56, 0.36, 0.70],
    [0.36, 0.90, 0.36, 1.0],
  ],
  '!': [
    [0.36, 0.0, 0.36, 0.70],
    [0.36, 0.90, 0.36, 1.0],
  ],
  '"': [
    [0.24, 0.0, 0.20, 0.26],
    [0.48, 0.0, 0.44, 0.26],
  ],
  "'": [[0.36, 0.0, 0.32, 0.26]],
  '#': [
    [0.24, 0.04, 0.18, 0.96],
    [0.54, 0.04, 0.48, 0.96],
    [0.06, 0.34, 0.66, 0.34],
    [0.06, 0.66, 0.66, 0.66],
  ],
  '&': [
    [0.52, 0.22, 0.40, 0.04],
    [0.40, 0.04, 0.20, 0.04],
    [0.20, 0.04, 0.10, 0.18],
    [0.10, 0.18, 0.12, 0.36],
    [0.12, 0.36, 0.66, 0.98],
    [0.52, 0.22, 0.10, 0.64],
    [0.10, 0.64, 0.10, 0.86],
    [0.10, 0.86, 0.24, 1.0],
    [0.24, 1.0, 0.48, 1.0],
    [0.48, 1.0, 0.66, 0.72],
  ],
  '=': [
    [0.12, 0.36, 0.60, 0.36],
    [0.12, 0.64, 0.60, 0.64],
  ],
  '>': [
    [0.14, 0.16, 0.58, 0.50],
    [0.58, 0.50, 0.14, 0.84],
  ],
  '<': [
    [0.58, 0.16, 0.14, 0.50],
    [0.14, 0.50, 0.58, 0.84],
  ],
};

export interface VectorTextOptions {
  /** Cap height in pixels. */
  readonly capHeightPx: number;
  /** Stroke thickness as a fraction of `capHeightPx` (default `0.155` bold display). */
  readonly weightFrac?: number;
  /** Extra tracking between glyphs as a fraction of `capHeightPx` (default `0.18`). */
  readonly trackingFrac?: number;
}

export function measureVectorTextWidth(text: string, opts: VectorTextOptions): number {
  if (!text) return 0;
  const h = opts.capHeightPx;
  const tracking = (opts.trackingFrac ?? 0.18) * h;
  const glyphAdvance = 0.72 * h;
  let total = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    total += ch === ' ' ? 0.42 * h : glyphAdvance;
    if (i + 1 < text.length) total += tracking;
  }
  return total;
}

/**
 * Evaluate exact 2D signed distance (`px`, `< 0` inside stroke) to `text` anchored at top-left `(x0, y0)`.
 */
export function evalVectorTextSdf(
  px: number,
  py: number,
  x0: number,
  y0: number,
  text: string,
  opts: VectorTextOptions,
): number {
  const h = opts.capHeightPx;
  const radius = Math.max(0.65, ((opts.weightFrac ?? 0.155) * h) * 0.5);
  const tracking = (opts.trackingFrac ?? 0.18) * h;
  const glyphW = 0.72 * h;

  if (py < y0 - radius - h * 0.15 || py > y0 + h * 1.18 + radius || px < x0 - radius * 2) {
    return 1e4;
  }

  let cursorX = x0;
  let best = 1e4;
  const upper = text.toUpperCase();
  for (let i = 0; i < upper.length; i++) {
    const ch = upper[i];
    const adv = ch === ' ' ? 0.42 * h : glyphW;
    if (ch !== ' ' && px >= cursorX - radius * 2.5 && px <= cursorX + glyphW + radius * 2.5) {
      const segs = VECTOR_GLYPHS[ch];
      if (segs) {
        for (let s = 0; s < segs.length; s++) {
          const seg = segs[s];
          const d =
            sdSegment(
              px,
              py,
              cursorX + seg[0] * h,
              y0 + seg[1] * h,
              cursorX + seg[2] * h,
              y0 + seg[3] * h,
            ) - radius;
          if (d < best) best = d;
        }
      }
    }
    cursorX += adv + tracking;
    if (cursorX - radius * 2.5 > px && best < 1e3) break;
  }
  return best;
}

/**
 * Draw crisp anti-aliased vector SDF typography onto an RGBA8 buffer (with optional dark outline!).
 */
export function drawVectorTextRgba(
  rgba: Uint8Array,
  canvasW: number,
  canvasH: number,
  x0: number,
  y0: number,
  text: string,
  fillRgb: readonly [number, number, number],
  opts: VectorTextOptions & {
    outlinePx?: number;
    outlineRgb?: readonly [number, number, number];
    opacity?: number;
  },
): number {
  const widthPx = measureVectorTextWidth(text, opts);
  const h = opts.capHeightPx;
  const pad = Math.ceil(((opts.weightFrac ?? 0.155) * h) * 0.6 + (opts.outlinePx ?? 0) + 3);
  const bx0 = Math.max(0, Math.floor(x0 - pad));
  const by0 = Math.max(0, Math.floor(y0 - pad - h * 0.1));
  const bx1 = Math.min(canvasW - 1, Math.ceil(x0 + widthPx + pad));
  const by1 = Math.min(canvasH - 1, Math.ceil(y0 + h * 1.15 + pad));
  const outPx = opts.outlinePx ?? 0;
  const outCol = opts.outlineRgb ?? [7, 8, 12];
  const alphaMul = clamp(opts.opacity ?? 1, 0, 1);

  for (let y = by0; y <= by1; y++) {
    for (let x = bx0; x <= bx1; x++) {
      const d = evalVectorTextSdf(x + 0.5, y + 0.5, x0, y0, text, opts);
      if (d > outPx + 1.2) continue;

      const fillCov = 1 - smoothstep(-0.65, 0.65, d);
      let r = fillRgb[0];
      let g = fillRgb[1];
      let b = fillRgb[2];
      let cov = fillCov;

      if (outPx > 0) {
        const outCov = 1 - smoothstep(outPx - 0.65, outPx + 0.65, d);
        r = outCol[0] * (1 - fillCov) + fillRgb[0] * fillCov;
        g = outCol[1] * (1 - fillCov) + fillRgb[1] * fillCov;
        b = outCol[2] * (1 - fillCov) + fillRgb[2] * fillCov;
        cov = Math.max(outCov, fillCov);
      }

      const a = cov * alphaMul;
      if (a <= 0.002) continue;
      const off = (y * canvasW + x) * 4;
      const dstA = rgba[off + 3] / 255;
      const outA = a + dstA * (1 - a);
      if (outA > 1e-5) {
        rgba[off] = Math.round((r * a + rgba[off] * dstA * (1 - a)) / outA);
        rgba[off + 1] = Math.round((g * a + rgba[off + 1] * dstA * (1 - a)) / outA);
        rgba[off + 2] = Math.round((b * a + rgba[off + 2] * dstA * (1 - a)) / outA);
        rgba[off + 3] = Math.round(outA * 255);
      }
    }
  }
  return widthPx;
}

/** Emit SVG `<path>` elements for vector text (for `wordmark_lockup.svg` and vector banners). */
export function renderVectorTextSvgGroup(
  x0: number,
  y0: number,
  text: string,
  strokeHex: string,
  opts: VectorTextOptions,
): string {
  const h = opts.capHeightPx;
  const strokeW = Math.max(1.2, (opts.weightFrac ?? 0.155) * h);
  const tracking = (opts.trackingFrac ?? 0.18) * h;
  const glyphW = 0.72 * h;
  const cmds: string[] = [];
  let cursorX = x0;
  const upper = text.toUpperCase();
  for (let i = 0; i < upper.length; i++) {
    const ch = upper[i];
    const adv = ch === ' ' ? 0.42 * h : glyphW;
    const segs = VECTOR_GLYPHS[ch];
    if (segs) {
      for (const s of segs) {
        cmds.push(
          `M ${(cursorX + s[0] * h).toFixed(2)} ${(y0 + s[1] * h).toFixed(2)} L ${(cursorX + s[2] * h).toFixed(2)} ${(y0 + s[3] * h).toFixed(2)}`,
        );
      }
    }
    cursorX += adv + tracking;
  }
  const col = `#${strokeHex.replace(/^#/, '')}`;
  return `<path d="${cmds.join(' ')}" stroke="${col}" stroke-width="${strokeW.toFixed(2)}" stroke-linecap="square" stroke-linejoin="miter" fill="none"/>`;
}

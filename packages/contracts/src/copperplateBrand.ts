/**
 * Copperplate & Riso brand primitives (`copperplateBrand.ts`).
 *
 * - F03 "The Geometer's Dividers" mark: per-pixel SDF raster + crisp standalone SVG.
 * - Engraved old-style serif "Sakugra" wordmark (RGBA + pure-vector SVG lockup, zero `<text>`).
 * - F06 crane-nib and W08 burin-sphere showcase plates.
 *
 * Three riso drums (key ink, vermilion, soy cobalt) overprint on vellum. Pure `detMath` trig/exp,
 * seeded `Xoshiro128` paper noise, zero fonts, zero images, zero AI pixels.
 */
import { PI, TAU, atan2, cos, exp, sin } from './detMath.ts';
import { Xoshiro128 } from './prng.ts';
// calligraphy.ts imports this module back: only call these inside functions, never at module top level.
import {
  bakeTaperedStroke,
  sdBakedStrokeSet,
  taperedStrokeToSvgPath,
  type BakedBrushSamples,
  type TaperedBezierStroke,
} from './calligraphy.ts';
import { measureVectorTextWidth, renderVectorTextSvgGroup } from './vectorSdf.ts';

export const SAKUGRA_COPPERPLATE_TOKENS = {
  vellumPaper: '#F2EAD9',
  ragPlate: '#FBF6EA',
  burinInk: '#12100E',
  risoVermilion: '#FF3F2E',
  soyCobalt: '#1D3B72',
  plateTone: '#C9B99A',
  darkGround: '#0E0D0C',
  darkPlate: '#171513',
} as const;

type Rgb = readonly [number, number, number];
const PAPER: Rgb = [0xf2, 0xea, 0xd9];
const INK: Rgb = [0x12, 0x10, 0x0e];
const RED: Rgb = [0xff, 0x3f, 0x2e];
const BLUE: Rgb = [0x1d, 0x3b, 0x72];

// ---- Shared raster helpers --------------------------------------------------------------------------------

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (e0: number, e1: number, v: number): number => {
  const t = clamp01((v - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};
/** Area coverage of an SDF edge at pixel size px (analytic box-filter AA). */
const aa = (d: number, px: number): number => clamp01(0.5 - d / px);
/** Coverage of a hairline of half-width h; sub-pixel lines fade by area instead of smearing to 50%. */
const hairline = (dc: number, h: number, px: number): number =>
  clamp01((h - Math.abs(dc)) / px + 0.5) * Math.min(1, (2 * h) / px);

/** Deterministic 128x128 value-noise lattice: paper tooth, bristles and drum mottle. */
function makeVnoise(seed: number): (x: number, y: number) => number {
  const NG = 128;
  const lat = new Float64Array(NG * NG);
  const rng = new Xoshiro128(seed);
  for (let i = 0; i < lat.length; i++) lat[i] = rng.nextFloat();
  return (x, y) => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    let fx = x - xi;
    let fy = y - yi;
    fx = fx * fx * (3 - 2 * fx);
    fy = fy * fy * (3 - 2 * fy);
    const x0 = xi & (NG - 1);
    const y0 = yi & (NG - 1);
    const x1 = (x0 + 1) & (NG - 1);
    const y1 = (y0 + 1) & (NG - 1);
    const a = lat[y0 * NG + x0];
    const b = lat[y0 * NG + x1];
    const c = lat[y1 * NG + x0];
    const d = lat[y1 * NG + x1];
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
  };
}

/** Vellum: soft laid fibres + tooth. */
const vellum = (vn: (x: number, y: number) => number, x: number, y: number, detail: number): number =>
  1 - detail * (0.026 * vn(x * 14 + 2.1, y * 220 + 0.3) + 0.022 * vn(x * 160 + 7.7, y * 160 + 1.9) - 0.024);

/** Overprint: all three drums multiply over vellum, exactly like ink on paper. */
function overprint(out: Uint8Array, o: number, shade: number, red: number, blue: number, ink: number): void {
  for (let c = 0; c < 3; c++) {
    const p = PAPER[c] * shade;
    const val = p * (1 + red * (RED[c] / PAPER[c] - 1)) * (1 + blue * (BLUE[c] / PAPER[c] - 1)) * (1 + ink * (INK[c] / PAPER[c] - 1));
    out[o + c] = Math.round(val < 0 ? 0 : val > 255 ? 255 : val);
  }
  out[o + 3] = 255;
}

function checkSize(fn: string, size: number): void {
  if (!Number.isInteger(size) || size < 1) throw new RangeError(`${fn}: bad size ${size}`);
}

const f1 = (n: number): string => (Math.round(n * 10) / 10).toString();

// ---- F03 The Geometer's Dividers: shared geometry (unit square centred on 0, y down) -------------------

const NX = -0.05; // needle point = centre of the swept circle
const NY = 0.04;
const R = 0.235; // divider span = stroke radius
const START = -PI / 2; // stroke enters at 12 o'clock and sweeps through 9 and 6 o'clock to the nib at 3
const SWEEP = 1.5 * PI;
const BX = NX + R * cos(START - SWEEP); // brush nib tip
const BY = NY + R * sin(START - SWEEP);
const HX = (NX + BX) / 2; // hinge centred over the span: an upright A
const HY = -0.25;
const KY = HY - 0.095; // finial knob above the hinge crown
const LEG = Math.sqrt((NX - HX) * (NX - HX) + (NY - HY) * (NY - HY));
const LUX = (NX - HX) / LEG; // left-leg unit axis (right leg mirrors it)
const LUY = (NY - HY) / LEG;
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const LKX = lerp(HX, NX, 0.8); // left collar: steel body above, needle below
const LKY = lerp(HY, NY, 0.8);
const RCX = lerp(HX, BX, 0.54); // right leg body -> ferrule -> brush
const RCY = lerp(HY, BY, 0.54);
const RFX = lerp(HX, BX, 0.66);
const RFY = lerp(HY, BY, 0.66);
const HW = 0.062; // stroke half-width at the belly
const SPX = 0.262; // 4-point spark just past the nib
const SPY = -0.035;
const MIS_U = 0.0035; // riso drum misregistration (vermilion vs key plate)
const MIS_V = 0.0025;
const GAP = 0.0105; // burin line pitch on the lit side of the steel
const HALO = 0.012; // paper gap between steel and cobalt construction

/** Stroke half-width at sweep fraction s in [0,1]: pointed entry, lush belly, still-wide dry exit at the nib. */
function strokeHw(s: number): number {
  const g = (s - 0.5) / 0.3;
  return HW * Math.min(1, Math.sqrt(s / 0.14)) * (0.66 + 0.34 * exp(-g * g));
}

/** Brush-nib teardrop half-width at t along ferrule -> tip. */
const nibHw = (t: number): number => 0.036 * Math.sqrt(1 - t) * (0.7 + 0.5 * sin(PI * t));

// rod() side effects: signed lateral offset (>0 = screen-left, the lit side) and axial parameter.
let side = 0;
let tAx = 0;
/** Tapered capsule from a to b with radius r0 -> r1. */
function rod(u: number, v: number, ax: number, ay: number, bx: number, by: number, r0: number, r1: number): number {
  const ex = bx - ax;
  const ey = by - ay;
  const wx = u - ax;
  const wy = v - ay;
  const ll = ex * ex + ey * ey;
  const t = clamp01((wx * ex + wy * ey) / ll);
  const dx = wx - ex * t;
  const dy = wy - ey * t;
  side = (ex * wy - ey * wx) / Math.sqrt(ll);
  tAx = t;
  return Math.sqrt(dx * dx + dy * dy) - (r0 + (r1 - r0) * t);
}

/** Burin steel: shadow half solid, lit half engraved with lines along the axis (solid at icon sizes). */
function steel(d: number, detail: number, px: number, edge: number): number {
  let body = aa(d, px);
  if (side > 0 && body > 0) {
    const dc = side - Math.round(side / GAP) * GAP;
    body *= detail * hairline(dc, GAP * 0.3, px) + 1 - detail;
  }
  return Math.max(body, hairline(d, edge, px));
}

/** Concave 4-point spark: union of two slim diamonds. */
function sparkSdf(qx: number, qy: number, thin: number, long: number): number {
  const dia = (a: number, c: number): number => (qx / a + qy / c - 1) / Math.sqrt(1 / (a * a) + 1 / (c * c));
  return Math.min(dia(thin, long), dia(long, thin));
}

const f03Noise = makeVnoise(0x0f03);

/**
 * F03 The Geometer's Dividers as an RGBA8 `size x size` raster (opaque vellum ground).
 * Adaptive LOD: <= 32px is a bold ink A + vermilion 270deg crescent; >= 128px adds the full burin work,
 * bezel ticks, cobalt construction rings, feibai bristles and drum mottle.
 */
export function renderSakugraDividersMarkRgba(size = 512): Uint8Array {
  checkSize('renderSakugraDividersMarkRgba', size);
  const out = new Uint8Array(size * size * 4);
  const px = 1 / size;
  const detail = clamp01((size - 32) / 96);
  const thin = (h: number): number => Math.max(h, 0.55 * px); // strokes that must survive at 16px
  const edge = thin(0.0032);
  const vnoise = f03Noise;

  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const x = (i + 0.5) * px;
      const y = (j + 0.5) * px;
      const u = x - 0.5;
      const v = y - 0.5;
      const r = Math.sqrt(u * u + v * v);
      const shade = vellum(vnoise, x, y, detail);

      // Seal bezel: double rule + 5deg ticks.
      let ink = Math.max(hairline(r - 0.43, thin(0.0042), px), hairline(r - 0.405, 0.0016, px));
      if (detail > 0) {
        const th = atan2(v, u);
        const tStep = TAU / 72;
        const tk = Math.round(th / tStep);
        const ticks = hairline(r * Math.abs(th - tk * tStep), 0.0011, px) * aa(0.409 - r, px) * aa(r - 0.426, px);
        ink = Math.max(ink, ticks * detail);
      }

      // Vermilion drum (misregistered): the 270deg pressure-tapered sweep around the needle.
      const sx = u - MIS_U - NX;
      const sy = v - MIS_V - NY;
      const rho = Math.sqrt(sx * sx + sy * sy);
      let psi = START - atan2(sy, sx);
      psi -= Math.floor(psi / TAU) * TAU;
      if (psi > SWEEP + (TAU - SWEEP) / 2) psi -= TAU; // gap pixels nearer the entry count as before it
      const s = clamp01(psi / SWEEP);
      const rc = R + 0.011 * sin(PI * s); // hand wobble, zero at both ends so the nib sits on the circle
      let hw = strokeHw(s);
      const lat = (rho - rc) / Math.max(hw, 1e-9);
      hw *= 1 + detail * 0.07 * (vnoise(psi * 30, lat > 0 ? 3.7 : 61.3) - 0.5); // ragged living edges
      let red = aa(Math.abs(rho - rc) - hw, px) * aa(-psi * rho, px) * aa((psi - SWEEP) * rho, px);
      const dry = smooth(0.68, 1, s) * detail;
      if (red > 0 && dry > 0) {
        // Feibai: the brush runs dry, bristle streaks split the last third.
        const bristle = 0.7 * vnoise(lat * 6 + 40, s * 5) + 0.3 * vnoise(lat * 19 + 9, s * 16 + 2);
        const th = dry * (0.6 + 0.25 * Math.abs(lat));
        red *= smooth(th - 0.05, th + 0.05, bristle);
      }

      // Spark just past the nib: vermilion star, burin outline.
      const dSp = sparkSdf(Math.abs(u - SPX), Math.abs(v - SPY), Math.max(0.016, 0.5 * px), 0.07);
      red = Math.max(red, aa(dSp, px));
      ink = Math.max(ink, hairline(dSp, thin(0.0025), px));

      // Steel dividers. Left leg: tapered body, collar, planted needle.
      const dL = rod(u, v, HX, HY, LKX, LKY, 0.03, 0.019);
      let st = steel(dL, detail, px, edge);
      let dMin = dL;
      const dC = rod(u, v, LKX + LUY * 0.03, LKY - LUX * 0.03, LKX - LUY * 0.03, LKY + LUX * 0.03, 0.009, 0.009);
      st = Math.max(st, steel(dC, detail, px, edge));
      const dN = rod(u, v, LKX, LKY, NX, NY, 0.008, 0.0012);
      st = Math.max(st, aa(dN, px), hairline(dN, thin(0.002), px));
      // Right leg: tapered body, banded ferrule, brush nib loaded with vermilion.
      const dR = rod(u, v, HX, HY, RCX, RCY, 0.03, 0.019);
      st = Math.max(st, steel(dR, detail, px, edge));
      const dF = rod(u, v, RCX, RCY, RFX, RFY, 0.024, 0.024);
      const band = detail * hairline((tAx - 0.5) * 0.12 * LEG, 0.003, px);
      st = Math.max(st, aa(dF, px) * (1 - band), hairline(dF, edge, px));
      const dBc = rod(u, v, RFX, RFY, BX, BY, 0, 0);
      const dB = dBc - nibHw(tAx); // teardrop brush belly
      const nib = aa(dB, px);
      const loaded = smooth(0.42, 0.62, tAx);
      const hairs = side > 0 ? detail * hairline(side - Math.round(side / GAP) * GAP, GAP * 0.3, px) + 1 - detail : 1;
      st = Math.max(st, nib * (1 - loaded) * hairs, hairline(dB, thin(0.0028), px));
      red = Math.max(red, nib * loaded);
      // Finial knob + stem.
      const dK = Math.min(rod(u, v, HX, HY, HX, KY, 0.011, 0.011), Math.sqrt((u - HX) * (u - HX) + (v - KY) * (v - KY)) - 0.024);
      st = Math.max(st, aa(dK, px), hairline(dK, edge, px));
      dMin = Math.min(dMin, dC, dN, dR, dF, dB, dK);
      // Hinge crown over everything: engraved steel ring, vellum gap, vermilion rivet, steel pin.
      const hx = u - HX;
      const hy = v - HY;
      const rH = Math.sqrt(hx * hx + hy * hy);
      const dH = rH - 0.062;
      const crown = aa(dH, px);
      if (crown > 0) {
        let ring = aa(0.03 - rH, px);
        if (hx + hy < 0) ring *= detail * hairline(rH - Math.round(rH / GAP) * GAP, GAP * 0.3, px) + 1 - detail;
        const pin = aa(rH - 0.0065, px) * detail;
        st = st * (1 - crown) + crown * Math.max(ring, pin);
        red = red * (1 - crown) + crown * aa(rH - 0.022, px) * (1 - pin);
      }
      st = Math.max(st, hairline(dH, edge, px));
      dMin = Math.min(dMin, dH);
      ink = Math.max(ink, st);

      // Cobalt drum: construction arcs the stroke was "taught" from (fine detail, gone at icon sizes).
      let blue = 0;
      if (detail > 0) {
        const cx = u - NX;
        const cy = v - NY;
        const rN = Math.sqrt(cx * cx + cy * cy);
        const lim = aa(rN - R * 1.35, px);
        let b = Math.max(
          hairline(rN - R, 0.0032, px),
          hairline(rN - R * 0.5, 0.0024, px),
          hairline(rN - R * 1.35, 0.0024, px),
          hairline(cx, 0.0018, px) * lim,
          hairline(cy, 0.0018, px) * lim,
        );
        const ph = atan2(cy, cx);
        const tS = PI / 12;
        b = Math.max(b, hairline(rN * Math.abs(ph - Math.round(ph / tS) * tS), 0.0016, px) * aa(Math.abs(rN - R) - 0.016, px));
        // Leg-length arc struck from the hinge: proves the two legs are equal.
        b = Math.max(b, hairline(rH - LEG, 0.0022, px) * aa(Math.abs(hx) - 0.6 * rH, px) * (hy > 0 ? 1 : 0));
        blue = b * detail * (1 - aa(dMin - HALO, px)) * (1 - red);
      }
      red *= 1 - detail * 0.12 * vnoise(x * 90 + 3.3, y * 90 + 5.1); // riso drum mottle

      overprint(out, (j * size + i) * 4, shade, red, blue, ink);
    }
  }
  return out;
}

// ---- F03 SVG ------------------------------------------------------------------------------------------------

type MarkTheme = 'light' | 'dark' | 'blueprint';
/** [ground, key ink, vermilion, cobalt] per theme. */
const MARK_THEMES: Readonly<Record<MarkTheme, readonly [string, string, string, string]>> = {
  light: ['#f2ead9', '#12100e', '#ff3f2e', '#1d3b72'],
  dark: ['#171513', '#f2ead9', '#ff3f2e', '#6f8fd0'],
  blueprint: ['#0f2342', '#f2ead9', '#ff3f2e', '#8fb0e8'],
};

const MS = 512;
const mx = (u: number): string => f1((u + 0.5) * MS);
const mr = (r: number): string => f1(r * MS);
const mp = (u: number, v: number): string => `${mx(u)} ${mx(v)}`;
const polyD = (pts: readonly number[]): string => {
  let d = '';
  for (let i = 0; i < pts.length; i += 2) d += `${i ? 'L' : 'M'}${mp(pts[i], pts[i + 1])}`;
  return `${d}Z`;
};
const circleD = (cx: number, cy: number, r: number): string =>
  `M${mp(cx - r, cy)}a${mr(r)} ${mr(r)} 0 1 0 ${mr(2 * r)} 0a${mr(r)} ${mr(r)} 0 1 0 -${mr(2 * r)} 0Z`;
/** Reverse a flat [x0, y0, x1, y1, ...] list point-wise. */
const revPts = (a: readonly number[]): number[] => {
  const o: number[] = [];
  for (let i = a.length - 2; i >= 0; i -= 2) o.push(a[i], a[i + 1]);
  return o;
};
const lineD = (ax: number, ay: number, bx: number, by: number): string => `M${mp(ax, ay)}L${mp(bx, by)}`;

/** Tapered capsule outline a -> b, radius r0 -> r1 (round caps, like rod()). */
function capsuleD(ax: number, ay: number, bx: number, by: number, r0: number, r1: number): string {
  const ex = bx - ax;
  const ey = by - ay;
  const l = Math.sqrt(ex * ex + ey * ey);
  const nx = -ey / l;
  const ny = ex / l;
  return (
    `M${mp(ax + nx * r0, ay + ny * r0)}L${mp(bx + nx * r1, by + ny * r1)}` +
    `A${mr(r1)} ${mr(r1)} 0 0 0 ${mp(bx - nx * r1, by - ny * r1)}L${mp(ax - nx * r0, ay - ny * r0)}` +
    `A${mr(r0)} ${mr(r0)} 0 0 0 ${mp(ax + nx * r0, ay + ny * r0)}Z`
  );
}

/** Brush-nib teardrop polygon over t in [t0, t1]. */
function nibD(t0: number, t1: number): string {
  const ex = BX - RFX;
  const ey = BY - RFY;
  const l = Math.sqrt(ex * ex + ey * ey);
  const nx = -ey / l;
  const ny = ex / l;
  const L: number[] = [];
  const Rr: number[] = [];
  for (let k = 0; k <= 12; k++) {
    const t = t0 + ((t1 - t0) * k) / 12;
    const w = nibHw(t);
    const cx = RFX + ex * t;
    const cy = RFY + ey * t;
    L.push(cx + nx * w, cy + ny * w);
    Rr.push(cx - nx * w, cy - ny * w);
  }
  return polyD([...L, ...revPts(Rr)]);
}

/** Burin cut lines on the lit (+normal) half of a tapered leg, stopped short of the collar/ferrule. */
function legCutsD(bx: number, by: number, r0: number, r1: number): string {
  const ex = bx - HX;
  const ey = by - HY;
  const l = Math.sqrt(ex * ex + ey * ey);
  const nx = -ey / l;
  const ny = ex / l;
  let d = '';
  for (const off of [GAP * 0.5, GAP * 1.5]) {
    const tMax = Math.min(0.85, clamp01((r0 - off - 0.0053) / (r0 - r1)));
    d += lineD(HX + nx * off, HY + ny * off, HX + ex * tMax + nx * off, HY + ey * tMax + ny * off);
  }
  return d;
}

/** Inner SVG markup of the F03 mark in a 512x512 user space. */
function dividersMarkBody(theme: MarkTheme, rounded: boolean): string {
  const [bg, ink, red, blue] = MARK_THEMES[theme];
  const ticks: string[] = [];
  for (let k = 0; k < 72; k++) {
    const c = cos((k * TAU) / 72);
    const s = sin((k * TAU) / 72);
    ticks.push(lineD(0.409 * c, 0.409 * s, 0.426 * c, 0.426 * s));
  }
  const cTicks: string[] = [];
  for (let k = 0; k < 24; k++) {
    const c = cos((k * PI) / 12);
    const s = sin((k * PI) / 12);
    cTicks.push(lineD(NX + (R - 0.016) * c, NY + (R - 0.016) * s, NX + (R + 0.016) * c, NY + (R + 0.016) * s));
  }
  const R3 = R * 1.35;

  // Vermilion crescent: 270deg pressure-tapered sweep (misregistered) + feibai dry-brush cuts in the last third.
  const outer: number[] = [];
  const inner: number[] = [];
  const at = (s: number, lat: number): [number, number] => {
    const th = START - s * SWEEP;
    const rr = R + 0.011 * sin(PI * s) + lat;
    return [NX + MIS_U + rr * cos(th), NY + MIS_V + rr * sin(th)];
  };
  for (let k = 0; k <= 48; k++) {
    const s = k / 48;
    const hw = strokeHw(s);
    outer.push(...at(s, hw));
    inner.push(...at(s, -hw));
  }
  const cuts: string[] = [];
  for (const [lat, s0, g] of [
    [-0.55, 0.74, 0.0065],
    [-0.12, 0.82, 0.005],
    [0.3, 0.7, 0.0075],
    [0.66, 0.86, 0.0045],
  ]) {
    const a: number[] = [];
    const b: number[] = [];
    for (let k = 0; k <= 10; k++) {
      const s = s0 + ((1 - s0) * k) / 10;
      const hw = strokeHw(s);
      const half = (g * k) / 10;
      a.push(...at(s, lat * hw + half));
      b.push(...at(s, lat * hw - half));
    }
    cuts.push(polyD([...a, ...revPts(b)]));
  }

  // 4-point spark: union of two diamonds (thin 0.016 x long 0.07).
  const tq = (0.016 * 0.07) / (0.016 + 0.07);
  const spark = polyD([0, -0.07, tq, -tq, 0.07, 0, tq, tq, 0, 0.07, -tq, tq, -0.07, 0, -tq, -tq].map((q, i) => q + (i & 1 ? SPY : SPX)));

  const crown = circleD(HX, HY, 0.062);
  const steelD =
    capsuleD(HX, HY, LKX, LKY, 0.03, 0.019) +
    capsuleD(HX, HY, RCX, RCY, 0.03, 0.019) +
    capsuleD(LKX + LUY * 0.03, LKY - LUX * 0.03, LKX - LUY * 0.03, LKY + LUX * 0.03, 0.009, 0.009) +
    capsuleD(LKX, LKY, NX, NY, 0.008, 0.0012) +
    capsuleD(RCX, RCY, RFX, RFY, 0.024, 0.024) +
    capsuleD(HX, HY, HX, KY, 0.011, 0.011) +
    circleD(HX, KY, 0.024);
  const nibAll = nibD(0, 1);
  // Ferrule band: a vellum ring across the ferrule middle (right leg axis mirrors the left: (-LUX, LUY)).
  const fmx = (RCX + RFX) / 2;
  const fmy = (RCY + RFY) / 2;
  const band = lineD(fmx - LUY * 0.0205, fmy - LUX * 0.0205, fmx + LUY * 0.0205, fmy + LUX * 0.0205);
  // Hinge ring engraving on the lit upper-left half.
  const ringCuts = [GAP * 3.5, GAP * 4.5]
    .map((r) => `M${mp(HX - r * Math.SQRT1_2, HY + r * Math.SQRT1_2)}A${mr(r)} ${mr(r)} 0 0 1 ${mp(HX + r * Math.SQRT1_2, HY - r * Math.SQRT1_2)}`)
    .join('');
  const legArc = `M${mp(HX + 0.6 * LEG, HY + 0.8 * LEG)}A${mr(LEG)} ${mr(LEG)} 0 0 1 ${mp(HX - 0.6 * LEG, HY + 0.8 * LEG)}`;

  return [
    rounded ? `<rect width="512" height="512" rx="112" fill="${bg}"/>` : `<rect width="512" height="512" fill="${bg}"/>`,
    `<g fill="none" stroke="${ink}"><circle class="skd-b" cx="256" cy="256" r="${mr(0.43)}" stroke-width="4.3"/><circle class="skd-f" cx="256" cy="256" r="${mr(0.405)}" stroke-width="1.6"/><path class="skd-f" d="${ticks.join('')}" stroke-width="1.1"/></g>`,
    `<g class="skd-f" fill="none" stroke="${blue}"><circle cx="${mx(NX)}" cy="${mx(NY)}" r="${mr(R)}" stroke-width="2.2"/>` +
      `<circle cx="${mx(NX)}" cy="${mx(NY)}" r="${mr(R * 0.5)}" stroke-width="1.3"/><circle cx="${mx(NX)}" cy="${mx(NY)}" r="${mr(R3)}" stroke-width="1.3"/>` +
      `<path d="${lineD(NX - R3, NY, NX + R3, NY)}${lineD(NX, NY - R3, NX, NY + R3)}${legArc}" stroke-width="1.1"/><path d="${cTicks.join('')}" stroke-width="1.1"/></g>`,
    `<path d="${steelD}${nibAll}${crown}" fill="${bg}" stroke="${bg}" stroke-width="${mr(2 * HALO)}" stroke-linejoin="round"/>`,
    `<path d="${polyD([...outer, ...revPts(inner)])}" fill="${red}"/><path class="skd-f" d="${cuts.join('')}" fill="${bg}"/>`,
    `<path d="${spark}" fill="${red}" stroke="${ink}" stroke-width="2.6"/>`,
    `<path class="skd-s" d="${steelD}" fill="${ink}"/>`,
    `<g class="skd-f"><path d="${legCutsD(LKX, LKY, 0.03, 0.019)}${legCutsD(RCX, RCY, 0.03, 0.019)}" stroke="${bg}" stroke-width="2.2" stroke-linecap="round"/>`,
    `<path d="${band}" stroke="${bg}" stroke-width="3.1"/></g>`,
    `<path d="${nibD(0.5, 1)}" fill="${red}"/><path d="${nibD(0, 0.52)}" fill="${ink}"/><path d="${nibAll}" fill="none" stroke="${ink}" stroke-width="2.9" stroke-linejoin="round"/>`,
    `<path d="${crown}" fill="${ink}"/><path class="skd-f" d="${ringCuts}" fill="none" stroke="${bg}" stroke-width="2.2"/>`,
    `<path d="${circleD(HX, HY, 0.03)}" fill="${bg}"/><path d="${circleD(HX, HY, 0.022)}" fill="${red}"/><path d="${circleD(HX, HY, 0.0065)}" fill="${ink}"/>`,
  ].join('');
}

/**
 * Crisp standalone SVG of F03 The Geometer's Dividers (`viewBox 0 0 512 512`, no external refs).
 * Used directly as favicon / navbar mark / MCP `assets/logo.svg`.
 */
export function renderSakugraDividersMarkSvg(
  opts: { size?: number; theme?: 'light' | 'dark' | 'blueprint'; rounded?: boolean } = {},
): string {
  const size = opts.size ?? 512;
  const theme = opts.theme ?? 'light';
  // Favicon LOD (mirrors the raster's): at <= 48px drop hairline detail and embolden the steel.
  const lod = `<style>@media (max-width:48px){.skd-f{display:none}.skd-b{stroke-width:14px}.skd-s{stroke:${MARK_THEMES[theme][1]};stroke-width:22px;stroke-linejoin:round}}</style>`;
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="${size}" height="${size}" role="img" aria-label="Sakugra: the geometer's dividers">` +
    `${lod}${dividersMarkBody(theme, opts.rounded ?? true)}</svg>\n`
  );
}

// ---- Engraved old-style serif "Sakugra" wordmark ---------------------------------------------------------
// Glyph units: y=0 cap top, y=1 baseline, x-height 0.42, descender to ~1.32.

const SR = 0.05; // stem half-width
const ln = (x0: number, y0: number, x1: number, y1: number, r0: number, rm = r0, r1 = r0): TaperedBezierStroke => ({
  pts: [x0, y0, x0 + (x1 - x0) / 3, y0 + (y1 - y0) / 3, x0 + ((x1 - x0) * 2) / 3, y0 + ((y1 - y0) * 2) / 3, x1, y1],
  radii: [r0, rm, r1],
  bellyT: 0.5,
});
const cu = (
  pts: readonly [number, number, number, number, number, number, number, number],
  r0: number,
  rm: number,
  r1: number,
  bellyT = 0.5,
): TaperedBezierStroke => ({ pts, radii: [r0, rm, r1], bellyT });
const stem = (x: number, top: number, bot: number): TaperedBezierStroke => ln(x, top + SR, x, bot - SR, SR);
const footSerif = (x0: number, x1: number): TaperedBezierStroke => ln(x0, 0.985, x1, 0.985, 0.006, 0.016, 0.006);
const wedge = (x: number, y: number): TaperedBezierStroke => ln(x - 0.11, y + 0.035, x, y + 0.01, 0.006, 0.012, 0.022);

interface EngravedGlyph {
  readonly advance: number;
  readonly strokes: readonly TaperedBezierStroke[];
  /** Ball terminals `[x, y, r]`. */
  readonly dots: readonly (readonly [number, number, number])[];
}

const GLYPH_A: EngravedGlyph = {
  advance: 0.6,
  strokes: [
    cu([0.47, 0.55, 0.47, 0.7, 0.47, 0.86, 0.48, 0.93], 0.05, 0.05, 0.046),
    cu([0.48, 0.93, 0.5, 1.0, 0.56, 1.0, 0.6, 0.95], 0.044, 0.02, 0.008),
    cu([0.11, 0.53, 0.14, 0.41, 0.44, 0.38, 0.47, 0.56], 0.02, 0.013, 0.05, 0.6),
    cu([0.47, 0.63, 0.3, 0.64, 0.07, 0.7, 0.07, 0.84], 0.012, 0.03, 0.05, 0.7),
    cu([0.07, 0.84, 0.07, 1.01, 0.34, 1.02, 0.47, 0.88], 0.05, 0.02, 0.012, 0.3),
  ],
  dots: [[0.115, 0.52, 0.042]],
};

const ENGRAVED_WORDMARK: readonly EngravedGlyph[] = [
  {
    // S: diagonal stress, hairline bowls, beak serifs
    advance: 0.62,
    strokes: [
      cu([0.52, 0.13, 0.47, -0.02, 0.12, -0.03, 0.11, 0.22], 0.011, 0.018, 0.04, 0.6),
      cu([0.11, 0.22, 0.1, 0.42, 0.52, 0.5, 0.52, 0.75], 0.04, 0.062, 0.04),
      cu([0.52, 0.75, 0.53, 1.02, 0.14, 1.03, 0.07, 0.86], 0.04, 0.018, 0.011, 0.4),
      ln(0.525, 0.04, 0.525, 0.2, 0.008, 0.014, 0.006),
      ln(0.065, 0.8, 0.065, 0.97, 0.006, 0.014, 0.008),
    ],
    dots: [],
  },
  GLYPH_A,
  {
    // k: ascender stem, hairline arm, thick leg
    advance: 0.6,
    strokes: [
      stem(0.11, -0.04, 1),
      ln(0.0, 0.0, 0.11, -0.03, 0.006, 0.012, 0.022),
      footSerif(-0.01, 0.23),
      ln(0.46, 0.43, 0.15, 0.72, 0.012),
      ln(0.36, 0.425, 0.56, 0.425, 0.006, 0.013, 0.006),
      ln(0.24, 0.63, 0.5, 0.955, 0.025, 0.05, 0.045),
      footSerif(0.4, 0.6),
    ],
    dots: [],
  },
  {
    // u
    advance: 0.64,
    strokes: [
      ln(0.1, 0.42 + SR, 0.1, 0.8, SR),
      cu([0.1, 0.8, 0.11, 1.02, 0.4, 1.02, 0.47, 0.84], 0.05, 0.016, 0.02, 0.45),
      stem(0.47, 0.42, 1),
      wedge(0.1, 0.42),
      wedge(0.47, 0.42),
      ln(0.47, 0.985, 0.59, 0.985, 0.016, 0.012, 0.006),
    ],
    dots: [],
  },
  {
    // g: single-story bowl, hooked descender, ear
    advance: 0.6,
    strokes: [
      cu([0.27, 0.42, 0.05, 0.42, 0.05, 0.82, 0.27, 0.82], 0.012, 0.05, 0.012),
      cu([0.27, 0.42, 0.47, 0.42, 0.47, 0.82, 0.27, 0.82], 0.012, 0.04, 0.012),
      cu([0.47, 0.45, 0.47, 0.8, 0.49, 1.16, 0.28, 1.27], 0.045, 0.05, 0.02, 0.45),
      cu([0.28, 1.27, 0.14, 1.32, 0.05, 1.24, 0.09, 1.16], 0.02, 0.013, 0.012),
      ln(0.47, 0.43, 0.59, 0.41, 0.02, 0.012, 0.007),
    ],
    dots: [[0.1, 1.17, 0.038]],
  },
  {
    // r: stem + hairline shoulder into a ball terminal
    advance: 0.48,
    strokes: [
      stem(0.11, 0.42, 1),
      wedge(0.11, 0.42),
      footSerif(-0.01, 0.25),
      cu([0.13, 0.58, 0.17, 0.44, 0.3, 0.39, 0.4, 0.42], 0.022, 0.014, 0.014),
    ],
    dots: [[0.4, 0.46, 0.04]],
  },
  GLYPH_A,
];

/** Visit every placed stroke / ball terminal of the wordmark at `(x0, y0)` with cap height `h`. */
function layoutWordmark(
  x0: number,
  y0: number,
  h: number,
  onStroke: (s: TaperedBezierStroke) => void,
  onDot: (x: number, y: number, r: number) => void,
): number {
  let cx = x0;
  for (const g of ENGRAVED_WORDMARK) {
    for (const st of g.strokes) {
      const p = st.pts;
      onStroke({
        pts: [cx + p[0] * h, y0 + p[1] * h, cx + p[2] * h, y0 + p[3] * h, cx + p[4] * h, y0 + p[5] * h, cx + p[6] * h, y0 + p[7] * h],
        radii: [st.radii[0] * h, st.radii[1] * h, st.radii[2] * h],
        bellyT: st.bellyT,
      });
    }
    for (const [dx, dy, r] of g.dots) onDot(cx + dx * h, y0 + dy * h, r * h);
    cx += g.advance * h;
  }
  return cx - x0;
}

/**
 * Draw the engraved old-style serif "Sakugra" onto an RGBA8 canvas: key-plate ink over a misregistered
 * riso shadow (multiply). `(x0, y0)` = left / cap top. Returns the advance width in px.
 */
export function drawSakugraEngravedWordmark(
  rgba: Uint8Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  opts: { capHeightPx?: number; inkRgb?: readonly [number, number, number]; risoShadowRgb?: readonly [number, number, number] } = {},
): number {
  const h = opts.capHeightPx ?? 48;
  const ink = opts.inkRgb ?? INK;
  const sh = opts.risoShadowRgb ?? RED;
  const baked: BakedBrushSamples[] = [];
  const dots: number[] = [];
  const totalW = layoutWordmark(
    x0,
    y0,
    h,
    (s) => baked.push(bakeTaperedStroke(s, 24)),
    (x, y, r) => dots.push(x, y, r),
  );
  const sdf = (x: number, y: number): number => {
    let d = sdBakedStrokeSet(x, y, baked);
    for (let i = 0; i < dots.length; i += 3) {
      const dx = x - dots[i];
      const dy = y - dots[i + 1];
      d = Math.min(d, Math.sqrt(dx * dx + dy * dy) - dots[i + 2]);
    }
    return d;
  };
  const ox = h * 0.035;
  const oy = h * 0.028;
  const bx0 = Math.max(0, Math.floor(x0 - 0.12 * h));
  const by0 = Math.max(0, Math.floor(y0 - 0.12 * h));
  const bx1 = Math.min(width - 1, Math.ceil(x0 + totalW + 0.12 * h + ox));
  const by1 = Math.min(height - 1, Math.ceil(y0 + 1.42 * h + oy));
  for (let y = by0; y <= by1; y++) {
    for (let x = bx0; x <= bx1; x++) {
      const k = clamp01(0.5 - sdf(x + 0.5, y + 0.5));
      const s = clamp01(0.5 - sdf(x + 0.5 - ox, y + 0.5 - oy));
      if (k <= 0 && s <= 0) continue;
      const o = (y * width + x) * 4;
      const a = rgba[o + 3];
      for (let c = 0; c < 3; c++) {
        let val = (a === 0 ? 255 : rgba[o + c]) * (1 + s * (sh[c] / 255 - 1)); // riso multiply
        val += (ink[c] - val) * k;
        rgba[o + c] = Math.round(val);
      }
      rgba[o + 3] = Math.max(a, Math.round(255 * Math.max(k, s)));
    }
  }
  return totalW;
}

/** SVG path data for the wordmark (tapered stroke polygons + round end caps + ball terminals). */
function wordmarkSvgD(x0: number, y0: number, h: number): string {
  let d = '';
  const disc = (x: number, y: number, r: number): string =>
    `M${(x - r).toFixed(2)} ${y.toFixed(2)}a${r.toFixed(2)} ${r.toFixed(2)} 0 1 0 ${(2 * r).toFixed(2)} 0a${r.toFixed(2)} ${r.toFixed(2)} 0 1 0 -${(2 * r).toFixed(2)} 0Z`;
  layoutWordmark(
    x0,
    y0,
    h,
    (s) => {
      d += taperedStrokeToSvgPath(s, 0, 0, 1, 0, 20);
      d += disc(s.pts[0], s.pts[1], s.radii[0]) + disc(s.pts[6], s.pts[7], s.radii[2]);
    },
    (x, y, r) => {
      d += disc(x, y, r);
    },
  );
  return d;
}

/**
 * Horizontal 1200x360 lockup: F03 Dividers mark + engraved serif "Sakugra" + tracked geometric
 * "COPPERPLATE & RISO" subtitle. Pure vector paths (no `<text>`), so it renders identically on every OS.
 * `yellow` is the legacy theme slot and prints on the rag plate (no cartoon yellow).
 */
export function renderSakugraCopperplateLockupSvg(theme: 'light' | 'dark' | 'yellow' = 'light'): string {
  const dark = theme === 'dark';
  const card = dark ? '#0e0d0c' : theme === 'yellow' ? '#fbf6ea' : '#f2ead9';
  const ink = dark ? '#f2ead9' : '#12100e';
  const cobalt = dark ? '#6f8fd0' : '#1d3b72';
  const capH = 140;
  const wx = 360;
  const wy = 64;
  const wd = wordmarkSvgD(wx, wy, capH);
  const sub = 'COPPERPLATE & RISO';
  const subOpts = { capHeightPx: 20, weightFrac: 0.11, trackingFrac: 0.55 };
  const subW = measureVectorTextWidth(sub, subOpts);
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 360" width="1200" height="360" role="img" aria-label="Sakugra: Copperplate &amp; Riso">`,
    `<rect x="8" y="8" width="1184" height="344" rx="24" fill="${card}" stroke="${ink}" stroke-width="2"/>`,
    `<rect x="17" y="17" width="1166" height="326" rx="17" fill="none" stroke="${ink}" stroke-width=".8"/>`,
    `<svg x="40" y="40" width="280" height="280" viewBox="0 0 512 512">${dividersMarkBody(dark ? 'dark' : 'light', true)}</svg>`,
    `<path d="${wd}" fill="#ff3f2e" transform="translate(5 4)"/>`,
    `<path d="${wd}" fill="${ink}"/>`,
    `<path d="M${wx} 270H${(wx + subW).toFixed(0)}M${wx} 274.5H${(wx + subW).toFixed(0)}" stroke="${ink}" stroke-width="1"/>`,
    renderVectorTextSvgGroup(wx, 290, sub, cobalt, subOpts),
    `</svg>\n`,
  ].join('\n');
}

// ---- Showcase plates: shared bits --------------------------------------------------------------------------

type Drums = { key?: boolean; vermilion?: boolean; cobalt?: boolean };
const PLATE_FRAME =
  '<rect x=".5" y=".5" width="265" height="189" fill="none" stroke="#12100E"/><rect x="3.5" y="3.5" width="259" height="183" fill="none" stroke="#12100E" stroke-width=".4"/>';
const plateSky = (): string => {
  let sky = '';
  for (let y = 5; y < 120; y += 3.4) sky += `<path d="M0 ${y.toFixed(1)}H266" stroke-width="${(0.25 + 0.75 * (1 - y / 120)).toFixed(2)}"/>`;
  return sky;
};
// Mono plate labels drawn at 2x then halved: renderVectorTextSvgGroup clamps strokes to >= 1.2 units.
const LABEL = { capHeightPx: 9.2, weightFrac: 0.1, trackingFrac: 0.3 };
const plateLabel = (x: number, y: number, text: string, hex: string, alignRight = false): string =>
  `<g transform="scale(.5)">${renderVectorTextSvgGroup(2 * x - (alignRight ? measureVectorTextWidth(text, LABEL) : 0), 2 * y, text, hex, LABEL)}</g>`;

// ---- F06 Copperplate Crane-Nib: geometry (logo units, centre 0, y down; z only lights the facets) ------

type P3 = readonly [number, number, number];
type Tri = readonly [number, number, number];

// Far wing + forked swallow tail: the pure 3D rig half.
const WING_V: readonly P3[] = [
  [0.09, -0.05, 0.02], // 0 shoulder (hidden under body)
  [0.0, 0.03, 0.0], // 1 wing root, rear
  [-0.13, -0.045, 0.05], // 2 wrist
  [-0.1, 0.075, -0.01], // 3 elbow, trailing
  [-0.25, 0.085, -0.02], // 4 hand, trailing
  [-0.425, 0.045, 0.0], // 5 wing tip
  [-0.27, -0.035, 0.04], // 6 hand, leading
  [-0.06, 0.09, 0.03], // 7 tail root, top
  [-0.035, 0.125, 0.0], // 8 tail root, bottom
  [-0.175, 0.15, 0.04], // 9 tail fan, upper
  [-0.165, 0.22, 0.0], // 10 fork notch
  [-0.09, 0.235, 0.03], // 11 tail fan, lower
  [-0.365, 0.305, -0.02], // 12 upper streamer tip
  [-0.205, 0.405, -0.02], // 13 lower streamer tip
];
const WING_T: readonly Tri[] = [
  [0, 2, 1], [1, 2, 3], [2, 6, 4], [2, 4, 3], [6, 5, 4],
  [7, 9, 10], [7, 10, 8], [8, 10, 11], [9, 12, 10], [10, 13, 11],
];
// Body, tail root -> beak: rig at the rear, burin at the head.
const BODY_V: readonly P3[] = [
  [0.34, -0.165, 0.0], // 0 beak tip
  [0.25, -0.148, 0.02], // 1 forehead
  [0.252, -0.12, 0.0], // 2 chin
  [0.205, -0.142, 0.04], // 3 nape
  [0.2, -0.085, 0.0], // 4 throat
  [0.12, -0.075, 0.06], // 5 shoulder
  [0.155, 0.0, 0.0], // 6 chest
  [0.03, 0.01, 0.06], // 7 mid back
  [0.065, 0.085, 0.0], // 8 belly
  [-0.06, 0.09, 0.03], // 9 tail root, top
  [-0.035, 0.125, 0.0], // 10 tail root, bottom
];
const BODY_T: readonly Tri[] = [[0, 1, 2], [1, 3, 2], [3, 4, 2], [3, 5, 4], [5, 6, 4], [5, 7, 6], [7, 8, 6], [7, 9, 8], [9, 10, 8]];

// Body axis: rig->burin parameter t runs along it; engraving lines run parallel to it.
const TAIL_U = -0.05;
const TAIL_V = 0.11;
const AXL = Math.sqrt(0.39 * 0.39 + 0.275 * 0.275);
const AX = 0.39 / AXL;
const AY = -0.275 / AXL;
const EYE_U = 0.232;
const EYE_V = -0.133;

// Near wing: six calligraphy feathers as quadratic spines [root, ctrl, tip, max half-width]; 0 = leading, on top.
const FEATHERS: readonly (readonly number[])[] = [
  [0.15, -0.085, 0.215, -0.27, 0.075, -0.425, 0.04],
  [0.125, -0.065, 0.15, -0.27, -0.03, -0.405, 0.04],
  [0.1, -0.05, 0.085, -0.24, -0.12, -0.355, 0.038],
  [0.075, -0.035, 0.03, -0.2, -0.19, -0.285, 0.036],
  [0.05, -0.02, -0.01, -0.14, -0.23, -0.2, 0.032],
  [0.025, -0.005, -0.03, -0.08, -0.23, -0.12, 0.028],
];
const FN = 14;
const FS = FEATHERS.map(([x0, y0, cx, cy, x1, y1, W]) => {
  const s = new Float64Array((FN + 1) * 5); // x, y, half-width, unit normal toward the leading edge
  for (let i = 0; i <= FN; i++) {
    const t = i / FN;
    const a = (1 - t) * (1 - t);
    const b = 2 * t * (1 - t);
    const c = t * t;
    const dx = 2 * (1 - t) * (cx - x0) + 2 * t * (x1 - cx);
    const dy = 2 * (1 - t) * (cy - y0) + 2 * t * (y1 - cy);
    const l = Math.sqrt(dx * dx + dy * dy);
    s.set([a * x0 + b * cx + c * x1, a * y0 + b * cy + c * y1, W * sin(PI * (0.12 + 0.88 * t)), -dy / l, dx / l], i * 5);
  }
  return s;
});

const SUN_U = 0.06;
const SUN_V = 0.0;
const SUN_R = 0.27;
const bodyT = (u: number, v: number): number => smooth(0.08, 0.3, (u - TAIL_U) * AX + (v - TAIL_V) * AY);

// Lambert-lit facet density from the vertex heights (light from upper-left, toward the viewer).
const tones = (V: readonly P3[], T: readonly Tri[]): number[] =>
  T.map(([a, b, c]) => {
    const ax = V[b][0] - V[a][0], ay = V[b][1] - V[a][1], az = V[b][2] - V[a][2];
    const bx = V[c][0] - V[a][0], by = V[c][1] - V[a][1], bz = V[c][2] - V[a][2];
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz) * (nz < 0 ? -1 : 1);
    const lam = (-0.45 * nx - 0.6 * ny + 0.66 * nz) / l;
    return Math.min(0.8, Math.max(0.08, 0.08 + 1.4 * (0.86 - lam)));
  });
const WING_TONE = tones(WING_V, WING_T);
const BODY_TONE = tones(BODY_V, BODY_T);

function segD2(x: number, y: number, ax: number, ay: number, bx: number, by: number): number {
  const ex = bx - ax;
  const ey = by - ay;
  const wx = x - ax;
  const wy = y - ay;
  const h = clamp01((wx * ex + wy * ey) / (ex * ex + ey * ey));
  const dx = wx - ex * h;
  const dy = wy - ey * h;
  return dx * dx + dy * dy;
}

function triSdf(x: number, y: number, a: P3, b: P3, c: P3): number {
  const d = Math.min(segD2(x, y, a[0], a[1], b[0], b[1]), segD2(x, y, b[0], b[1], c[0], c[1]), segD2(x, y, c[0], c[1], a[0], a[1]));
  const c1 = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
  const c2 = (c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0]);
  const c3 = (a[0] - c[0]) * (y - c[1]) - (a[1] - c[1]) * (x - c[0]);
  const inside = (c1 >= 0 && c2 >= 0 && c3 >= 0) || (c1 <= 0 && c2 <= 0 && c3 <= 0);
  return inside ? -Math.sqrt(d) : Math.sqrt(d);
}

// Mesh sample: coverage, union sdf, nearest-edge distance, facet density, nearest-vertex distance.
const M = new Float64Array(5);
function mesh(V: readonly P3[], T: readonly Tri[], TONE: readonly number[], x: number, y: number, px: number): void {
  let cov = 0;
  let dU = Infinity;
  let dE = Infinity;
  let tone = 0;
  let dV = Infinity;
  for (let k = 0; k < T.length; k++) {
    const t = T[k];
    const d = triSdf(x, y, V[t[0]], V[t[1]], V[t[2]]);
    cov += aa(d, px); // summed: shared interior edges stay fully covered
    if (d < dU) {
      dU = d;
      tone = TONE[k];
    }
    if (Math.abs(d) < dE) dE = Math.abs(d);
  }
  for (const p of V) {
    const dx = x - p[0];
    const dy = y - p[1];
    if (dx * dx + dy * dy < dV) dV = dx * dx + dy * dy;
  }
  M[0] = Math.min(1, cov);
  M[1] = dU;
  M[2] = dE;
  M[3] = tone;
  M[4] = Math.sqrt(dV);
}

const SQ = Math.SQRT1_2;
const DOT = 0.0105; // riso halftone pitch
const SC = cos(PI / 12); // cobalt screen at 15deg, vermilion at 45deg: no moire between drums
const SS = sin(PI / 12);
const VR = 0.0085; // vertex handle ring
const VR0 = 0.0042; // its paper eye
const C_GAP = 0.0115; // burin line pitch (~6px at 512)
const C_HALO = 0.011; // paper gap between overlapping layers
const FGAP = 0.0045; // paper gap between feathers

/** Cobalt plate of the last mesh(): halftone facets, wire edges, silhouette and vertex handles. */
function rigInk(x: number, y: number, px: number, detail: number): number {
  const hu = (x * SC + y * SS) / DOT;
  const hv = (y * SC - x * SS) / DOT;
  const fu = hu - Math.round(hu);
  const fv = hv - Math.round(hv);
  const fill = aa((Math.sqrt(fu * fu + fv * fv) - 0.56 * Math.sqrt(M[3])) * DOT, px);
  const wire = Math.max(hairline(M[2], 0.0014, px), fill);
  return Math.max(M[0] * (detail * wire + 1 - detail), detail * hairline(M[1], 0.0022, px), detail * aa(M[4] - VR, px));
}

// Feather sample: sdf, local half-width, signed lateral offset (+ = leading side).
const F = new Float64Array(3);
function feather(s: Float64Array, x: number, y: number): void {
  let best = Infinity;
  let bw = 1;
  let bs = 0;
  for (let i = 0; i < FN; i++) {
    const o = i * 5;
    const ax = s[o];
    const ay = s[o + 1];
    const ex = s[o + 5] - ax;
    const ey = s[o + 6] - ay;
    const wx = x - ax;
    const wy = y - ay;
    const ee = ex * ex + ey * ey;
    const h = clamp01((wx * ex + wy * ey) / ee);
    const dx = wx - ex * h;
    const dy = wy - ey * h;
    const w = s[o + 2] + (s[o + 7] - s[o + 2]) * h;
    const d = Math.sqrt(dx * dx + dy * dy) - w;
    if (d < best) {
      best = d;
      bw = w;
      bs = (ex * wy - ey * wx) / Math.sqrt(ee);
    }
  }
  F[0] = best;
  F[1] = bw;
  F[2] = bs;
}

const f06Noise = makeVnoise(0xf006);

/**
 * F06 Crane-Nib colophon raster: a cobalt CAD-mesh swallow-crane unfurling into six burin feathers across a
 * vermilion riso sun. `rigToBurinT` (default 0.5 = reference plate) slides the body from pure rig (0) to pure burin (1).
 */
export function renderCraneNibShowcaseRgba(size = 512, opts: { rigToBurinT?: number } = {}): Uint8Array {
  checkSize('renderCraneNibShowcaseRgba', size);
  const shift = 2 * (clamp01(opts.rigToBurinT ?? 0.5) - 0.5);
  const out = new Uint8Array(size * size * 4);
  const px = 1 / size;
  const detail = clamp01((size - 40) / 160); // 20px = solid bird over a red sun, 200px+ = full rig + burin work
  const vnoise = f06Noise;

  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const x = (i + 0.5) * px;
      const y = (j + 0.5) * px;
      const u = x - 0.5;
      const v = y - 0.5;
      const r = Math.sqrt(u * u + v * v);
      const shade = vellum(vnoise, x, y, detail);

      // Colophon seal: double rule.
      let ink = detail * Math.max(hairline(r - 0.462, 0.0022, px), hairline(r - 0.447, 0.0009, px));
      let cob = 0;

      // Vermilion drum (misregistered sun + halftone glow), registered key-plate limb rule.
      const su = u - SUN_U;
      const sv = v - SUN_V;
      const ru = su - MIS_U;
      const rv = sv - MIS_V;
      const rr = Math.sqrt(ru * ru + rv * rv);
      let red = aa(rr - SUN_R, px);
      if (detail > 0 && rr > SUN_R - px) {
        const g = 0.62 * exp(-(rr - SUN_R) / 0.028);
        const hu = ((ru + rv) * SQ) / DOT;
        const hv = ((rv - ru) * SQ) / DOT;
        const fu = hu - Math.round(hu);
        const fv = hv - Math.round(hv);
        red = Math.max(red, detail * aa(Math.sqrt(fu * fu + fv * fv) * DOT - DOT * 0.56 * Math.sqrt(g), px));
      }
      ink = Math.max(ink, detail * hairline(Math.sqrt(su * su + sv * sv) - SUN_R, 0.0016, px));

      // Layer 1: far wing + tail, pure cobalt rig.
      mesh(WING_V, WING_T, WING_TONE, u, v, px);
      const dWing = Math.min(M[1], M[4] - VR * detail);
      let kn = aa(dWing - C_HALO, px);
      ink *= 1 - kn;
      cob = Math.max(cob * (1 - kn), rigInk(u, v, px, detail));
      cob *= 1 - detail * aa(M[4] - VR0, px);

      // Layer 2: body, rig at the tail transmutes into burin lines that swell solid toward the head.
      mesh(BODY_V, BODY_T, BODY_TONE, u, v, px);
      const dBody = Math.min(M[1], M[4] - VR * detail);
      kn = aa(dBody - C_HALO, px);
      ink *= 1 - kn;
      cob *= 1 - kn;
      const t = clamp01(bodyT(u, v) + shift);
      const lat = (u - TAIL_U) * -AY + (v - TAIL_V) * AX;
      const dc = lat - Math.round(lat / C_GAP) * C_GAP;
      const burin = detail * hairline(dc, C_GAP * (0.06 + 0.58 * t), px) * smooth(0.02, 0.25, t) + (1 - detail) * t;
      ink = Math.max(ink, M[0] * burin);
      cob = Math.max(cob, rigInk(u, v, px, detail) * (1 - t));
      const eu = u - EYE_U;
      const ev = v - EYE_V;
      const hole = detail * Math.max(aa(M[4] - VR0, px) * (1 - t), aa(Math.sqrt(eu * eu + ev * ev) - 0.0075, px));
      ink *= 1 - hole;
      cob *= 1 - hole;

      // Layer 3: near wing, engraved calligraphy feathers back to front, each cut free by a paper gap.
      let dF = Infinity;
      for (let k = FS.length - 1; k >= 0; k--) {
        feather(FS[k], u, v);
        const d = F[0];
        if (d < dF) dF = d;
        if (d > FGAP + px) continue;
        kn = aa(d - FGAP, px);
        ink *= 1 - kn;
        cob *= 1 - kn;
        // Leading vane solid, trailing vane in burin lines parallel to the quill that thin toward the edge.
        const s = clamp01((-F[2] / F[1] + 0.1) / 1.1);
        const fc = F[2] - Math.round(F[2] / C_GAP) * C_GAP;
        const fill = detail * hairline(fc, C_GAP * (0.62 - 0.48 * s), px) + 1 - detail;
        ink = Math.max(ink, aa(d, px) * fill, detail * hairline(d, 0.0016, px));
      }

      // The whole bird knocks the sun out (paper halo keeps the silhouette crisp at icon sizes).
      red *= 1 - aa(Math.min(dWing, dBody, dF) - C_HALO, px);
      red *= 1 - detail * 0.12 * vnoise(x * 90 + 3.3, y * 90 + 5.1); // riso drum mottle
      cob *= 1 - detail * 0.1 * vnoise(x * 90 + 41.7, y * 90 + 17.2);

      overprint(out, (j * size + i) * 4, shade, red, cob, ink);
    }
  }
  return out;
}

/** F06 Proof I plate (266x190 user space): cobalt rig facets, staged body, white-line burin feathers, riso sun. */
export function renderCraneNibShowcaseSvg(opts: { width?: number; height?: number; drums?: Drums } = {}): string {
  const key = opts.drums?.key ?? true;
  const verm = opts.drums?.vermilion ?? true;
  const cobalt = opts.drums?.cobalt ?? true;
  const S = 200;
  const X = (u: number): string => f1(141 + u * S);
  const Y = (v: number): string => f1(97 + v * S);
  const tri = (V: readonly P3[], t: Tri): string => `M${t.map((k) => `${X(V[k][0])} ${Y(V[k][1])}`).join('L')}Z`;
  const halo = (ds: string[]): string =>
    `<path d="${ds.join('')}" fill="#F7F1E3" stroke="#F7F1E3" stroke-width="4" stroke-linejoin="round"/>`;
  const handle = (p: P3): string => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="1.9"/>`;
  const HANDLES = `fill="#F7F1E3" stroke="#1D3B72" stroke-width=".8"`;

  const wingD = WING_T.map((t) => tri(WING_V, t));
  const wing = wingD.map((d, k) => `<path d="${d}" fill-opacity="${WING_TONE[k].toFixed(2)}"/>`).join('');

  const bodyD = BODY_T.map((t) => tri(BODY_V, t));
  const body = bodyD
    .map((d, k) => {
      const [a, b, c] = BODY_T[k];
      const tt = bodyT((BODY_V[a][0] + BODY_V[b][0] + BODY_V[c][0]) / 3, (BODY_V[a][1] + BODY_V[b][1] + BODY_V[c][1]) / 3);
      const rig = tt < 0.3;
      const fill = rig ? (cobalt ? `#1D3B72" fill-opacity="${BODY_TONE[k].toFixed(2)}` : 'none') : !key ? 'none' : tt < 0.85 ? 'url(#f06-burin)' : '#12100E';
      const stroke = cobalt ? `#1D3B72" stroke-opacity="${(1 - tt).toFixed(2)}` : 'none';
      return `<path d="${d}" fill="${fill}" stroke="${stroke}"/>`;
    })
    .join('');
  const bodyHandles = BODY_V.filter((p) => bodyT(p[0], p[1]) < 0.5).map(handle).join('');

  let feathers = '';
  for (let k = FS.length - 1; k >= 0; k--) {
    const s = FS[k];
    const L: string[] = [];
    const Rr: string[] = [];
    const cuts = ['', '', ''];
    for (let i = 0; i <= FN; i++) {
      const [x, y, w, nx, ny] = s.subarray(i * 5, i * 5 + 5);
      L.push(`${X(x + nx * w)} ${Y(y + ny * w)}`);
      Rr.push(`${X(x - nx * w)} ${Y(y - ny * w)}`);
      for (let c = 0; c < 3; c++) cuts[c] += `${i ? 'L' : 'M'}${X(x - nx * w * (0.3 + 0.25 * c))} ${Y(y - ny * w * (0.3 + 0.25 * c))}`;
    }
    feathers += `<path d="M${L.join('L')}L${Rr.reverse().join('L')}Z" fill="#12100E" stroke="#F7F1E3" stroke-width="2.4" stroke-linejoin="round" paint-order="stroke"/><path d="${cuts.join('')}" fill="none" stroke="#F7F1E3" stroke-width=".7"/>`;
  }

  const sx = X(SUN_U);
  const sy = Y(SUN_V);
  const sr = f1(SUN_R * S);
  const axisDeg = ((atan2(AY, AX) * 180) / PI).toFixed(1);
  const verts = WING_V.length + BODY_V.length - 2; // tail root is shared
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${opts.width ?? 266}" height="${opts.height ?? 190}" viewBox="0 0 266 190" role="img" aria-label="Copperplate proof: a cobalt rig mesh crane unfurling into burin-engraved wings across a vermilion riso sun">`,
    `<defs><pattern id="f06-burin" width="2.6" height="2.6" patternUnits="userSpaceOnUse" patternTransform="rotate(${axisDeg})"><path d="M0 1.3H2.6" stroke="#12100E" stroke-width="1.1"/></pattern>`,
    `<mask id="f06-sunhole"><rect width="266" height="190" fill="#fff"/><circle cx="${sx}" cy="${sy}" r="${f1(SUN_R * S + 10)}" fill="#000"/></mask></defs>`,
    `<rect width="266" height="190" fill="#F7F1E3"/>`,
    key ? `<g stroke="#12100E" mask="url(#f06-sunhole)">${plateSky()}</g>` : '',
    verm ? `<circle cx="${f1(+sx + 1.5)}" cy="${f1(+sy + 1)}" r="${sr}" fill="#FF3F2E" style="mix-blend-mode:multiply"/>` : '',
    key ? `<circle cx="${sx}" cy="${sy}" r="${sr}" fill="none" stroke="#12100E" stroke-width=".6"/>` : '',
    halo(wingD),
    cobalt ? `<g fill="#1D3B72" stroke="#1D3B72" stroke-width=".6" stroke-linejoin="round">${wing}</g>` : '',
    cobalt ? `<g ${HANDLES}>${WING_V.slice(2).map(handle).join('')}</g>` : '',
    halo(bodyD),
    `<g stroke-width=".6" stroke-linejoin="round">${body}</g>`,
    cobalt ? `<g ${HANDLES}>${bodyHandles}</g>` : '',
    `<circle cx="${X(EYE_U)}" cy="${Y(EYE_V)}" r="1.5" fill="#F7F1E3"/>`,
    key ? feathers : '',
    cobalt ? plateLabel(12, 17, `RIG 03 / ${verts} VERTS`, '1D3B72') : '',
    key ? plateLabel(254, 173, 'BURIN / 6 FEATHERS', '12100E', true) : '',
    verm ? `<g fill="none" stroke="#FF3F2E" stroke-width=".9"><circle cx="246" cy="20" r="5"/><path d="M238 20H254M246 12V28"/></g>` : '',
    key ? PLATE_FRAME : '',
    `</svg>\n`,
  ]
    .filter(Boolean)
    .join('\n');
}

/** W08 Proof I plate (266x190 user space): burin-hatched 3D rig sphere under a vermilion riso sun. */
export function renderBurinSphereShowcaseSvg(opts: { width?: number; height?: number; drums?: Drums } = {}): string {
  const key = opts.drums?.key ?? true;
  const verm = opts.drums?.vermilion ?? true;
  const cobalt = opts.drums?.cobalt ?? true;
  let ball = '';
  for (let k = 1; k <= 22; k++) ball += `<circle cx="80" cy="86" r="${(4.5 * k).toFixed(1)}" stroke-width="${(0.25 + 0.075 * k).toFixed(2)}"/>`;
  let ground = '';
  for (let y = 152; y < 190; y += 2.6) ground += `<path d="M0 ${y.toFixed(1)}H266"/>`;
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${opts.width ?? 266}" height="${opts.height ?? 190}" viewBox="0 0 266 190" role="img" aria-label="Copperplate proof: burin-engraved sphere under a vermilion riso sun">`,
    `<defs>`,
    cobalt ? `<pattern id="w08-dots" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(15)"><circle cx="2.5" cy="2.5" r="1.25" fill="#1D3B72"/></pattern>` : '',
    key ? `<pattern id="w08-xh" width="3.2" height="3.2" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><path d="M0 0V3.2M0 0H3.2" stroke="#12100E" stroke-width=".7"/></pattern>` : '',
    `<mask id="w08-sunhole"><rect width="266" height="190" fill="#fff"/><circle cx="196" cy="60" r="40" fill="#000"/></mask>`,
    `<clipPath id="w08-ball"><circle cx="96" cy="104" r="46"/></clipPath></defs>`,
    `<rect width="266" height="190" fill="#F7F1E3"/>`,
    verm ? `<circle cx="196" cy="60" r="30" fill="#FF3F2E" style="mix-blend-mode:multiply"/>` : '',
    key ? `<circle cx="194" cy="58" r="30" fill="none" stroke="#12100E" stroke-width=".6"/>` : '',
    key ? `<g stroke="#12100E" mask="url(#w08-sunhole)">${plateSky()}</g>` : '',
    cobalt ? `<rect y="150" width="266" height="40" fill="url(#w08-dots)" opacity=".75" style="mix-blend-mode:multiply"/>` : '',
    key ? `<g stroke="#12100E" stroke-width=".45" opacity=".85">${ground}</g>` : '',
    key ? `<ellipse cx="122" cy="154" rx="52" ry="8" fill="url(#w08-xh)"/>` : '',
    `<circle cx="96" cy="104" r="46" fill="#F7F1E3"/>`,
    key ? `<g clip-path="url(#w08-ball)" fill="none" stroke="#12100E">${ball}</g>` : '',
    cobalt
      ? `<g fill="none" stroke="#1D3B72" stroke-width=".8" transform="rotate(-12 96 104)" style="mix-blend-mode:multiply"><ellipse cx="96" cy="104" rx="46" ry="13"/><ellipse cx="96" cy="104" rx="17" ry="46"/><ellipse cx="96" cy="104" rx="34" ry="46"/></g>`
      : '',
    key ? `<circle cx="96" cy="104" r="46" fill="none" stroke="#12100E" stroke-width="1.2"/>` : '',
    cobalt ? `<g fill="#F7F1E3" stroke="#1D3B72" stroke-width="1"><circle cx="62" cy="96" r="2.6"/><circle cx="122" cy="80" r="2.6"/><circle cx="108" cy="134" r="2.6"/></g>` : '',
    verm ? `<g fill="none" stroke="#FF3F2E" stroke-width="1.3"><path d="M40 58V48H50M146 48H156V58M156 150V160H146M50 160H40V150"/></g>` : '',
    verm ? plateLabel(40, 38, 'CAM A / 35MM / RIG 03', 'FF3F2E') : '',
    key ? PLATE_FRAME : '',
    `</svg>\n`,
  ]
    .filter(Boolean)
    .join('\n');
}

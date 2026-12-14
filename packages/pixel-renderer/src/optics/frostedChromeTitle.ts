/**
 * W6-B Track: 2005 Frosted Chrome / Proto-Frutiger Title Card (`frostedChromeTitle.ts`).
 *
 * Pure deterministic TypeScript (`detMath` + `Xoshiro128` + `drawGroteskTextRgba`, zero `node:*` imports):
 *  - Sunlit teal-to-emerald canopy backdrop with golden-cyan diagonal god rays & radial lens flares.
 *  - Crisp bright white sea-foam / water-spray parabolic droplet arcs behind the center plaque.
 *  - Dark brushed-pewter beveled plaque (`sdRoundRect`) with frosted specular top rim & soft shadow.
 *  - Wide-tracked `drawGroteskTextRgba` headline + subtitle with hard cyan/slate 3D extrusion,
 *    vertical silver-white chrome gradient, bright inner rim highlight, and soft dark drop shadow.
 *  - Crisp diagonal clear-plastic CD jewel-case reflection highlight & subtle corner bevel border.
 */
import {
  PI,
  Xoshiro128,
  atan2,
  clamp,
  clamp01,
  cos,
  drawGroteskTextRgba,
  exp,
  measureGroteskText,
  sdRoundRect,
  sdfCoverage,
  sin,
  smoothstep,
  type GroteskTextOptions,
} from '@sakugra/contracts';

export interface FrostedChromeTitleOptions {
  readonly width?: number;
  readonly height?: number;
  readonly title: string;
  readonly subtitle?: string;
  readonly seed?: number;
  readonly trackingFrac?: number;
  readonly subtitleTrackingFrac?: number;
  readonly mixedCase?: boolean;
  readonly phase?: number;
  readonly glossStrength?: number;
}

export interface FrostedChromeTitleResult {
  readonly rgba: Uint8Array;
  readonly width: number;
  readonly height: number;
  readonly negativeSpacePct: number;
}

const mix = (a: number, b: number, t: number): number => a + (b - a) * t;

function blendOver(rgba: Uint8Array, off: number, r: number, g: number, b: number, a: number): void {
  if (a <= 0) return;
  const al = a >= 1 ? 1 : a;
  const inv = 1 - al;
  rgba[off] = Math.round(clamp(rgba[off] * inv + r * al, 0, 255));
  rgba[off + 1] = Math.round(clamp(rgba[off + 1] * inv + g * al, 0, 255));
  rgba[off + 2] = Math.round(clamp(rgba[off + 2] * inv + b * al, 0, 255));
  rgba[off + 3] = 255;
}

function addScreen(rgba: Uint8Array, off: number, r: number, g: number, b: number, a: number): void {
  if (a <= 0) return;
  const al = clamp01(a);
  const sr = rgba[off] / 255, sg = rgba[off + 1] / 255, sb = rgba[off + 2] / 255;
  rgba[off] = Math.round((sr + (1 - sr) * clamp01(r / 255) * al) * 255);
  rgba[off + 1] = Math.round((sg + (1 - sg) * clamp01(g / 255) * al) * 255);
  rgba[off + 2] = Math.round((sb + (1 - sb) * clamp01(b / 255) * al) * 255);
}

function renderChromeTextPass(
  rgba: Uint8Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  text: string,
  opts: GroteskTextOptions,
  extrudeDepth: number,
  isSubtitle: boolean,
): void {
  if (!text) return;
  const metrics = measureGroteskText(text, opts);
  const cap = opts.capHeightPx;

  // 1. Soft dark drop shadow behind extrusion.
  const sh = Math.max(1.5, cap * 0.085);
  for (const [ox, oy, op] of [[0.7, 1.0, 0.2], [1.15, 1.35, 0.16], [0.35, 1.25, 0.14], [1.3, 0.85, 0.12]] as const) {
    drawGroteskTextRgba(rgba, width, height, x0 + sh * ox, y0 + sh * oy, text, [3, 14, 18], { ...opts, opacity: op });
  }

  // 2. Multi-layer hard cyan/slate 3D extrusion.
  const steps = Math.max(2, Math.round(extrudeDepth));
  for (let s = steps; s >= 1; s--) {
    const t = 1 - (s - 1) / Math.max(1, steps - 1);
    const rgb: readonly [number, number, number] = [
      Math.round(mix(12, 78, t)),
      Math.round(mix(54, 206, t)),
      Math.round(mix(68, 224, t)),
    ];
    drawGroteskTextRgba(rgba, width, height, x0 + s * 0.58, y0 + s * 0.92, text, rgb, { ...opts, opacity: 0.96 });
  }

  // 3. Render face coverage mask via drawGroteskTextRgba into a cropped buffer.
  const pad = Math.ceil(cap * 0.4) + 3;
  const bx0 = Math.max(0, Math.floor(x0 - pad));
  const by0 = Math.max(0, Math.floor(y0 - pad));
  const bw = Math.min(width, Math.ceil(x0 + metrics.widthPx + pad)) - bx0;
  const bh = Math.min(height, Math.ceil(y0 + metrics.heightPx + pad)) - by0;
  if (bw <= 0 || bh <= 0) return;

  const maskRgba = new Uint8Array(bw * bh * 4);
  drawGroteskTextRgba(maskRgba, bw, bh, x0 - bx0, y0 - by0, text, [255, 255, 255], { ...opts, opacity: 1 });

  // 4. Vertical silver-white chrome gradient + bright inner rim highlight.
  const localY0 = y0 - by0;
  const invCap = 1 / Math.max(1, cap);
  for (let my = 0; my < bh; my++) {
    const py = by0 + my;
    const v = clamp01((my - localY0) * invCap);
    let cr: number, cg: number, cb: number;
    if (v < 0.45) {
      const k = smoothstep(0, 0.45, v);
      cr = mix(255, 214, k); cg = mix(255, 238, k); cb = mix(255, 248, k);
    } else if (v < 0.55) {
      const dip = 1 - Math.abs(smoothstep(0.45, 0.55, v) - 0.5) * 2;
      cr = mix(172, 74, dip); cg = mix(212, 128, dip); cb = mix(226, 146, dip);
    } else {
      const k = smoothstep(0.55, 1, v);
      cr = mix(174, 242, k); cg = mix(210, 252, k); cb = mix(224, 255, k);
    }
    if (isSubtitle) {
      cr = mix(cr, 244, 0.25); cg = mix(cg, 252, 0.25); cb = mix(cb, 255, 0.25);
    }

    const rowBase = py * width;
    const mRow = my * bw;
    for (let mx = 0; mx < bw; mx++) {
      const aByte = maskRgba[(mRow + mx) * 4 + 3];
      if (aByte === 0) continue;
      const a = aByte / 255;
      const px = bx0 + mx;
      const aUp = my > 0 ? maskRgba[((my - 1) * bw + mx) * 4 + 3] / 255 : 0;
      const aLeft = mx > 0 ? maskRgba[(mRow + mx - 1) * 4 + 3] / 255 : 0;
      const aDown = my + 1 < bh ? maskRgba[((my + 1) * bw + mx) * 4 + 3] / 255 : 0;

      const topLeftRim = clamp01((1 - Math.min(aUp, aLeft * 0.85 + 0.15)) * 1.15) * smoothstep(0.25, 0.75, a);
      const bottomRim = clamp01((1 - aDown) * 0.9) * smoothstep(0.35, 0.85, a);
      const sheen = 0.04 * sin((px * 0.06 + py * 0.03) * PI) * 255;
      blendOver(
        rgba,
        (rowBase + px) * 4,
        clamp(mix(cr, 255, topLeftRim * 0.92) + bottomRim * 16 + sheen, 0, 255),
        clamp(mix(cg, 255, topLeftRim * 0.92) + bottomRim * 28 + sheen, 0, 255),
        clamp(mix(cb, 255, topLeftRim * 0.92) + bottomRim * 34 + sheen, 0, 255),
        a,
      );
    }
  }
}

/** Renders a deterministic 2005 Frosted Chrome / Proto-Frutiger title card (`Sierra Mist / 2005 Hawaii`). */
export function renderFrostedChromeTitleRgba(opts: FrostedChromeTitleOptions): FrostedChromeTitleResult {
  const width = Math.max(32, Math.trunc(opts.width ?? 960));
  const height = Math.max(32, Math.trunc(opts.height ?? 540));
  const total = width * height;
  const rgba = new Uint8Array(total * 4);
  const seed = (opts.seed ?? 0x2005f007) >>> 0;
  const phase = opts.phase ?? 0;
  const glossStrength = clamp01(opts.glossStrength ?? 0.2);
  const mixedCase = Boolean(opts.mixedCase);
  const trackingFrac = opts.trackingFrac ?? 0.22;
  const subTrackingFrac = opts.subtitleTrackingFrac ?? 0.32;
  const titleText = opts.title ?? '';
  const subtitleText = opts.subtitle ?? '';
  const minDim = Math.min(width, height);

  // Fit headline and subtitle cleanly inside the beveled plaque.
  let titleCap = Math.max(10, Math.round(Math.min(width * 0.088, height * 0.165)));
  const titleOpts = (cap: number): GroteskTextOptions => ({ capHeightPx: cap, weight: 0.24, trackingFrac, mixedCase });
  let titleM = titleText ? measureGroteskText(titleText, titleOpts(titleCap)) : { advancePx: 0, widthPx: 0, heightPx: 0 };
  if (titleM.widthPx > width * 0.72 && titleM.widthPx > 0) {
    titleCap = Math.max(8, Math.floor(titleCap * ((width * 0.72) / titleM.widthPx)));
    titleM = measureGroteskText(titleText, titleOpts(titleCap));
  }

  let subCap = Math.max(7, Math.round(titleCap * 0.38));
  const subOpts = (cap: number): GroteskTextOptions => ({ capHeightPx: cap, weight: 0.18, trackingFrac: subTrackingFrac, mixedCase });
  let subM = subtitleText ? measureGroteskText(subtitleText, subOpts(subCap)) : { advancePx: 0, widthPx: 0, heightPx: 0 };
  if (subM.widthPx > width * 0.68 && subM.widthPx > 0) {
    subCap = Math.max(6, Math.floor(subCap * ((width * 0.68) / subM.widthPx)));
    subM = measureGroteskText(subtitleText, subOpts(subCap));
  }

  const lineGap = subtitleText ? Math.round(titleCap * 0.42) : 0;
  const contentW = Math.max(titleM.widthPx, subM.widthPx, width * 0.28);
  const contentH = (titleText ? titleCap : 0) + lineGap + (subtitleText ? subCap : 0);

  const padX = Math.max(18, Math.round(minDim * 0.085));
  const padY = Math.max(12, Math.round(minDim * 0.065));
  const plaqueW = Math.min(width * 0.86, contentW + padX * 2);
  const plaqueH = Math.min(height * 0.56, Math.max(minDim * 0.22, contentH + padY * 2));
  const px0 = (width - plaqueW) * 0.5;
  const py0 = (height - plaqueH) * 0.5;
  const px1 = px0 + plaqueW;
  const py1 = py0 + plaqueH;
  const plaqueR = Math.max(6, Math.min(plaqueW, plaqueH) * 0.16);

  const prng = new Xoshiro128(seed);
  const sunX = -0.06 * width;
  const sunY = -0.08 * height;
  const invW = 1 / width;
  const invH = 1 / height;
  const invMin = 1 / minDim;

  // Pass 1: Sunlit teal-to-emerald canopy + golden-cyan diagonal god rays.
  for (let y = 0; y < height; y++) {
    const ny = (y + 0.5) * invH;
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const nx = (x + 0.5) * invW;
      const diag = clamp01(nx * 0.45 + ny * 0.55);
      let r = mix(52, 6, diag);
      let g = mix(204, 58, diag);
      let b = mix(198, 56, diag);

      const sunProx = exp(-((nx + 0.08) * (nx + 0.08) + (ny + 0.1) * (ny + 0.1)) * 2.1);
      r += sunProx * 125;
      g += sunProx * 92;
      b += sunProx * 56;

      const dx = x + 0.5 - sunX;
      const dy = y + 0.5 - sunY;
      const ang = atan2(dy, dx);
      const dist = Math.sqrt(dx * dx + dy * dy) * invMin;
      const wave = 0.5 + 0.3 * sin(ang * 15 + phase * 3.1 + 0.4) + 0.2 * cos(ang * 29 - phase * 1.7 + 1.1);
      const ray = smoothstep(0.32, 0.92, wave) * exp(-dist * 0.95);
      const fade = clamp01(dist * 0.7);
      r += ray * mix(135, 36, fade);
      g += ray * mix(142, 118, fade);
      b += ray * mix(78, 126, fade);

      const o = (rowOff + x) * 4;
      rgba[o] = Math.round(clamp(r, 0, 255));
      rgba[o + 1] = Math.round(clamp(g, 0, 255));
      rgba[o + 2] = Math.round(clamp(b, 0, 255));
      rgba[o + 3] = 255;
    }
  }

  // Pass 1b: Soft canopy bokeh foliage + radial lens flare discs.
  for (let i = 0; i < 22; i++) {
    const sunny = i < 10;
    const cx = prng.range(-0.08, 1.08) * width;
    const cy = prng.range(-0.08, 0.92) * height;
    const rad = prng.range(0.08, 0.24) * minDim;
    const br = sunny ? prng.range(95, 165) : prng.range(12, 48);
    const bg = sunny ? prng.range(205, 245) : prng.range(115, 178);
    const bb = sunny ? prng.range(115, 175) : prng.range(108, 156);
    const alpha = sunny ? prng.range(0.12, 0.24) : prng.range(0.14, 0.26);
    const invR2 = 1 / Math.max(1, rad * rad);
    for (let y = Math.max(0, Math.floor(cy - rad)); y < Math.min(height, Math.ceil(cy + rad)); y++) {
      const dy = y + 0.5 - cy;
      for (let x = Math.max(0, Math.floor(cx - rad)); x < Math.min(width, Math.ceil(cx + rad)); x++) {
        const dx = x + 0.5 - cx;
        const d2 = (dx * dx + dy * dy) * invR2;
        if (d2 < 1) blendOver(rgba, (y * width + x) * 4, br, bg, bb, (1 - d2) * (1 - d2) * alpha);
      }
    }
  }

  const flares = [
    [0.24, 0.22, 0.095, 185, 255, 240, 0.16],
    [0.38, 0.36, 0.055, 255, 248, 196, 0.14],
    [0.66, 0.62, 0.12, 120, 246, 244, 0.12],
    [0.79, 0.75, 0.065, 215, 255, 224, 0.14],
  ] as const;
  for (const [fu, fv, frFrac, fr, fg, fb, fa] of flares) {
    const cx = fu * width, cy = fv * height, rad = frFrac * minDim;
    for (let y = Math.max(0, Math.floor(cy - rad)); y < Math.min(height, Math.ceil(cy + rad)); y++) {
      const dy = y + 0.5 - cy;
      for (let x = Math.max(0, Math.floor(cx - rad)); x < Math.min(width, Math.ceil(cx + rad)); x++) {
        const dx = x + 0.5 - cx;
        const d = Math.sqrt(dx * dx + dy * dy) / Math.max(1, rad);
        if (d >= 1) continue;
        const ring = smoothstep(0.68, 0.94, d) * (1 - smoothstep(0.94, 1, d));
        addScreen(rgba, (y * width + x) * 4, fr, fg, fb, ((1 - d * d) * 0.55 + ring * 0.9) * fa);
      }
    }
  }

  const fgMask = new Uint8Array(total);
  const paintDroplet = (cx: number, cy: number, radius: number, alpha: number): void => {
    const rad = Math.max(0.75, radius);
    const padD = rad + 1.5;
    for (let y = Math.max(0, Math.floor(cy - padD)); y < Math.min(height, Math.ceil(cy + padD)); y++) {
      const dy = y + 0.5 - cy;
      for (let x = Math.max(0, Math.floor(cx - padD)); x < Math.min(width, Math.ceil(cx + padD)); x++) {
        const dx = x + 0.5 - cx;
        const cov = sdfCoverage(Math.sqrt(dx * dx + dy * dy) - rad) * alpha;
        if (cov <= 0) continue;
        const sx = dx + rad * 0.28, sy = dy + rad * 0.28;
        const spec = clamp01(1 - (sx * sx + sy * sy) / (rad * rad * 0.55));
        const idx = y * width + x;
        blendOver(rgba, idx * 4, mix(212, 255, spec), mix(248, 255, spec), 255, cov);
        if (cov > 0.35) fgMask[idx] = 1;
      }
    }
  };

  // Pass 2: Bright white sea-foam / water-spray parabolic droplet arcs behind plaque.
  for (const arc of [
    { x0: 0.12, y0: 0.78, vx: 0.42, vy: -1.18, g: 1.45, n: 38 },
    { x0: 0.88, y0: 0.8, vx: -0.44, vy: -1.24, g: 1.5, n: 38 },
  ]) {
    for (let i = 0; i < arc.n; i++) {
      const t = (i + 0.5) / arc.n + prng.range(-0.015, 0.015) + phase * 0.03;
      const nx = arc.x0 + arc.vx * t + prng.range(-0.035, 0.035) * (0.4 + t);
      const ny = arc.y0 + arc.vy * t + 0.5 * arc.g * t * t + prng.range(-0.025, 0.025);
      paintDroplet(nx * width, ny * height, prng.range(0.004, 0.015) * minDim, prng.range(0.55, 0.98));
    }
  }
  for (let i = 0; i < 44; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    paintDroplet(
      (0.5 + side * prng.range(0.18, 0.44)) * width,
      prng.range(0.22, 0.78) * height,
      prng.range(0.0022, 0.0065) * minDim,
      prng.range(0.4, 0.88),
    );
  }

  // Pass 3: Dark brushed-pewter beveled plaque (sdRoundRect) with frosted top rim & drop shadow.
  const shY = Math.max(3, minDim * 0.018);
  const shBlur = Math.max(4, minDim * 0.028);
  const pPad = Math.ceil(shBlur + shY + 4);
  const invPlaqueH = 1 / Math.max(1, plaqueH);
  for (let y = Math.max(0, Math.floor(py0 - pPad)); y < Math.min(height, Math.ceil(py1 + pPad)); y++) {
    const py = y + 0.5;
    const vPlaque = clamp01((py - py0) * invPlaqueH);
    const brush = 0.5 + 0.5 * sin(py * 1.75 + 0.3);
    for (let x = Math.max(0, Math.floor(px0 - pPad)); x < Math.min(width, Math.ceil(px1 + pPad)); x++) {
      const px = x + 0.5;
      const idx = y * width + x;
      const o = idx * 4;
      const sdSh = sdRoundRect(px, py - shY, px0, py0, px1, py1, plaqueR);
      if (sdSh < shBlur) blendOver(rgba, o, 3, 18, 22, (1 - smoothstep(-2, shBlur, sdSh)) * 0.44);

      const d = sdRoundRect(px, py, px0, py0, px1, py1, plaqueR);
      const cov = sdfCoverage(d);
      if (cov <= 0) continue;
      fgMask[idx] = 1;

      const topGloss = (1 - smoothstep(0.02, 0.34, vPlaque)) * 0.34;
      const rim = smoothstep(-4.5, -0.5, d) * (1 - smoothstep(-0.5, 0.5, d)) * (0.28 + 0.72 * clamp01(1.15 - vPlaque * 1.45));
      const pr = mix(mix(rgba[o], mix(38, 17, vPlaque) + brush * 5, 0.84), 220, topGloss) + rim * 175;
      const pg = mix(mix(rgba[o + 1], mix(52, 26, vPlaque) + brush * 6, 0.84), 248, topGloss) + rim * 195;
      const pb = mix(mix(rgba[o + 2], mix(62, 33, vPlaque) + brush * 7, 0.84), 255, topGloss) + rim * 205;
      blendOver(rgba, o, pr, pg, pb, cov);
    }
  }

  // Pass 4: Wide-tracked frosted chrome headline + subtitle via drawGroteskTextRgba.
  const blockTopY = py0 + (plaqueH - contentH) * 0.5;
  if (titleText) {
    renderChromeTextPass(rgba, width, height, (width - titleM.widthPx) * 0.5, blockTopY, titleText, titleOpts(titleCap), Math.max(3, Math.round(titleCap * 0.095)), false);
  }
  if (subtitleText) {
    const subY = blockTopY + (titleText ? titleCap + lineGap : 0);
    renderChromeTextPass(rgba, width, height, (width - subM.widthPx) * 0.5, subY, subtitleText, subOpts(subCap), Math.max(2, Math.round(subCap * 0.08)), true);
  }

  // Pass 5: Diagonal clear-plastic CD jewel-case reflection highlight + subtle corner bevel border.
  const borderW = Math.max(1.5, minDim * 0.0045);
  const hingeX = width * 0.045;
  for (let y = 0; y < height; y++) {
    const ny = (y + 0.5) * invH;
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const nx = (x + 0.5) * invW;
      const o = (rowOff + x) * 4;
      if (glossStrength > 0) {
        const diagVal = nx * 0.84 + ny * 1.08 + 0.045 * sin(nx * PI);
        const crease = 0.92 - diagVal;
        if (crease > -0.015) {
          const sheet = smoothstep(-0.012, 0.008, crease) * (0.45 + 0.55 * (1 - clamp01(diagVal / 0.92)));
          addScreen(rgba, o, 232, 250, 255, (sheet * 0.6 + exp(-Math.abs(crease) * 140) * 0.65) * glossStrength);
        }
      }
      const tlRim = Math.max(y < borderW ? 1 - y / borderW : 0, x < borderW ? 1 - x / borderW : 0);
      const brRim = Math.max(y >= height - borderW ? 1 - (height - 1 - y) / borderW : 0, x >= width - borderW ? 1 - (width - 1 - x) / borderW : 0);
      if (tlRim > 0) addScreen(rgba, o, 224, 252, 255, tlRim * 0.42);
      if (brRim > 0) blendOver(rgba, o, 8, 34, 38, brRim * 0.48);
      const dHinge = Math.abs(x + 0.5 - hingeX);
      if (dHinge < 1.6) addScreen(rgba, o, 215, 248, 252, (1 - dHinge / 1.6) * 0.22);
    }
  }

  let fgCount = 0;
  for (let i = 0; i < total; i++) fgCount += fgMask[i];
  const negativeSpacePct = Math.round(((total - fgCount) / total) * 10000) / 100;
  return { rgba, width, height, negativeSpacePct };
}

import {
  assertValid, AtomicOperatorSpec, clamp, clamp01, cos, DEG2RAD, hexToRgbTuple, PI, sin,
} from '@sakugra/contracts';
import { checkLength, gaussianBlur, lumaByte, pixelCount, requireLayer, toByte, type LayerChannelMap } from './rasterMath.ts';

type Operator<T extends AtomicOperatorSpec['op']> = Extract<AtomicOperatorSpec, { op: T }>;
type Rgb = readonly [number, number, number];

function blurRgba(rgba: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  if (radius === 0) return new Uint8Array(rgba);
  const premultiplied = Float64Array.from(rgba);
  for (let i = 0; i < rgba.length; i += 4) {
    const alpha = rgba[i + 3] / 255;
    for (let c = 0; c < 3; c++) premultiplied[i + c] *= alpha;
  }
  const blurred = gaussianBlur(premultiplied, width, height, 4, radius);
  const output = new Uint8Array(rgba.length);
  for (let i = 0; i < rgba.length; i += 4) {
    const alpha = blurred[i + 3];
    output[i + 3] = toByte(alpha);
    if (output[i + 3] > 0) {
      for (let c = 0; c < 3; c++) output[i + c] = toByte(blurred[i + c] * 255 / alpha);
    }
  }
  return output;
}

function writeMix(output: Uint8Array, i: number, ink: Rgb, paper: Rgb, t: number): void {
  for (let c = 0; c < 3; c++) output[i + c] = toByte(ink[c] + (paper[c] - ink[c]) * t);
}

function threshold(rgba: Uint8Array, op: Operator<'Threshold'>): Uint8Array {
  const output = new Uint8Array(rgba);
  const ink = hexToRgbTuple(op.inkHex ?? '000000');
  const paper = hexToRgbTuple(op.paperHex ?? 'ffffff');
  const softness = op.softness ?? 0;
  for (let i = 0; i < rgba.length; i += 4) {
    const luma = lumaByte(rgba, i) / 255;
    const mix = softness === 0 ? Number(luma >= op.cutoff) : clamp01(0.5 + (luma - op.cutoff) / softness);
    writeMix(output, i, ink, paper, mix);
  }
  return output;
}

function findEdges(rgba: Uint8Array, width: number, height: number, op: Operator<'FindEdges'>): Uint8Array {
  const output = new Uint8Array(rgba);
  const ink = hexToRgbTuple(op.inkHex ?? '000000');
  const paper: Rgb = [255, 255, 255];
  const luma = new Float64Array(width * height);
  for (let p = 0, i = 0; p < luma.length; p++, i += 4) {
    luma[p] = lumaByte(rgba, i) * rgba[i + 3] / (255 * 255);
  }
  for (let y = 0; y < height; y++) {
    const top = Math.max(y - 1, 0) * width;
    const mid = y * width;
    const bottom = Math.min(y + 1, height - 1) * width;
    for (let x = 0; x < width; x++) {
      const left = Math.max(x - 1, 0);
      const right = Math.min(x + 1, width - 1);
      const gx = luma[top + right] - luma[top + left] + 2 * (luma[mid + right] - luma[mid + left])
        + luma[bottom + right] - luma[bottom + left];
      const gy = luma[bottom + left] - luma[top + left] + 2 * (luma[bottom + x] - luma[top + x])
        + luma[bottom + right] - luma[top + right];
      const edge = clamp01((Math.sqrt(gx * gx + gy * gy) / 4) * op.strength);
      writeMix(output, (mid + x) * 4, ink, paper, op.invert ? edge : 1 - edge);
    }
  }
  return output;
}

function gradientMap(rgba: Uint8Array, op: Operator<'GradientMap'>): Uint8Array {
  const output = new Uint8Array(rgba);
  const stops = op.stops.map(({ pos, hex }) => ({ pos, rgb: hexToRgbTuple(hex) }));
  for (let i = 0; i < rgba.length; i += 4) {
    const luma = lumaByte(rgba, i) / 255;
    // Upper bound makes the last of any coincident stops the start of a new interval.
    let low = 0;
    let high = stops.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (stops[mid].pos <= luma) low = mid + 1;
      else high = mid;
    }
    const left = stops[Math.max(0, low - 1)];
    const right = stops[Math.min(low, stops.length - 1)];
    const t = left === right ? 0 : (luma - left.pos) / (right.pos - left.pos);
    writeMix(output, i, left.rgb, right.rgb, t);
  }
  return output;
}

/** Bilinear sampling in associated alpha keeps transparent texels from bleeding color. */
function sampleRgba(
  rgba: Uint8Array, width: number, height: number, x: number, y: number, output: Uint8Array, i: number,
): void {
  const left = Math.floor(x);
  const top = Math.floor(y);
  const right = Math.min(left + 1, width - 1);
  const bottom = Math.min(top + 1, height - 1);
  const tx = x - left;
  const ty = y - top;
  const tl = (top * width + left) * 4;
  const tr = (top * width + right) * 4;
  const bl = (bottom * width + left) * 4;
  const br = (bottom * width + right) * 4;
  const a = (1 - tx) * (1 - ty) * rgba[tl + 3];
  const b = tx * (1 - ty) * rgba[tr + 3];
  const c = (1 - tx) * ty * rgba[bl + 3];
  const d = tx * ty * rgba[br + 3];
  const alpha = a + b + c + d;
  output[i + 3] = toByte(alpha);
  if (output[i + 3] > 0) {
    for (let ch = 0; ch < 3; ch++) {
      output[i + ch] = toByte((rgba[tl + ch] * a + rgba[tr + ch] * b + rgba[bl + ch] * c + rgba[br + ch] * d) / alpha);
    }
  }
}

/** Middle gray is neutral, white samples forward, and black samples backward on each enabled axis. */
function displace(
  rgba: Uint8Array, width: number, height: number, op: Operator<'LuminanceDisplace'>, channels?: LayerChannelMap,
): Uint8Array {
  const driver = op.sourceLayerId === undefined ? undefined : requireLayer(channels, op.sourceLayerId);
  if (driver) {
    checkLength(driver.alpha, width * height, 'Displacement alpha');
    checkLength(driver.luma, width * height, 'Displacement luma');
  }
  if (op.maxOffsetPx === 0) return new Uint8Array(rgba);
  const output = new Uint8Array(rgba.length);
  const dx = op.axis !== 'y';
  const dy = op.axis !== 'x';
  for (let y = 0, p = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, p++, i += 4) {
      const luma = driver?.luma[p] ?? lumaByte(rgba, i);
      const alpha = (driver?.alpha[p] ?? rgba[i + 3]) / 255;
      const offset = ((2 * luma / 255 - 1) * alpha) * op.maxOffsetPx;
      const sx = clamp(x + (dx ? offset : 0), 0, width - 1);
      const sy = clamp(y + (dy ? offset : 0), 0, height - 1);
      sampleRgba(rgba, width, height, sx, sy, output, i);
    }
  }
  return output;
}

function highlight(rgba: Uint8Array, i: number, threshold: number): number {
  const luma = lumaByte(rgba, i) / 255;
  const energy = threshold === 1 ? Number(luma === 1) : Math.max(0, luma - threshold) / (1 - threshold);
  return energy * rgba[i + 3] / 255;
}

/** Add premultiplied light and expand coverage where the energy exceeds the current alpha. */
function addLight(output: Uint8Array, i: number, r: number, g: number, b: number): void {
  if (r === 0 && g === 0 && b === 0) return;
  const alpha = output[i + 3];
  const pr = output[i] * alpha / 255 + r;
  const pg = output[i + 1] * alpha / 255 + g;
  const pb = output[i + 2] * alpha / 255 + b;
  const coverage = toByte(Math.max(alpha, pr, pg, pb));
  if (coverage === 0) return;
  output[i] = toByte(pr * (255 / coverage));
  output[i + 1] = toByte(pg * (255 / coverage));
  output[i + 2] = toByte(pb * (255 / coverage));
  output[i + 3] = coverage;
}

function selectiveBloom(
  rgba: Uint8Array, width: number, height: number, op: Operator<'SelectiveBloom'>, channels?: LayerChannelMap,
): Uint8Array {
  const source = op.sourceLayerId === undefined ? rgba : requireLayer(channels, op.sourceLayerId).rgba;
  checkLength(source, rgba.length, 'Bloom source');
  const output = new Uint8Array(rgba);
  if (op.intensity === 0) return output;
  const light = new Float64Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    const energy = highlight(source, i, op.threshold);
    for (let c = 0; c < 3; c++) light[j + c] = source[i + c] * energy;
  }
  const blurred = gaussianBlur(light, width, height, 3, op.radiusPx);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    addLight(output, i, blurred[j] * op.intensity, blurred[j + 1] * op.intensity, blurred[j + 2] * op.intensity);
  }
  return output;
}

function verticalCrt(rgba: Uint8Array, width: number, height: number, op: Operator<'VerticalCRTColumns'>): Uint8Array {
  const output = new Uint8Array(rgba);
  const tint = hexToRgbTuple(op.phosphorTint ?? 'ffffff');
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i += 4) {
      const phosphor = Math.floor(x / op.pitchPx) % 3;
      for (let c = 0; c < 3; c++) {
        const fullStrength = c === phosphor ? tint[c] / 255 : 0;
        output[i + c] = toByte(rgba[i + c] * (1 - op.strength * (1 - fullStrength)));
      }
    }
  }
  return output;
}

function flare(
  rgba: Uint8Array, width: number, height: number, op: Operator<'AnamorphicFlare'>, channels?: LayerChannelMap,
): Uint8Array {
  const output = new Uint8Array(rgba);
  const { streakLengthPx: length, intensity } = op;
  const tint = hexToRgbTuple(op.tintHex ?? 'ffffff');
  const tracked = op.trackLayerId === undefined ? undefined : requireLayer(channels, op.trackLayerId).alpha;
  if (tracked) checkLength(tracked, width * height, 'Flare track alpha');
  if (length === 0 || intensity === 0) return output;

  if (tracked) {
    let mass = 0;
    let sumX = 0;
    let sumY = 0;
    for (let y = 0, p = 0; y < height; y++) {
      for (let x = 0; x < width; x++, p++) {
        mass += tracked[p];
        sumX += x * tracked[p];
        sumY += y * tracked[p];
      }
    }
    if (mass === 0) return output;
    const centerX = sumX / mass;
    const centerY = sumY / mass;
    const top = Math.floor(centerY);
    for (let y = top; y <= Math.min(top + 1, height - 1); y++) {
      const row = 1 - Math.abs(y - centerY);
      for (let x = 0; x < width; x++) {
        const energy = row * Math.max(0, 1 - Math.abs(x - centerX) / length);
        addLight(output, (y * width + x) * 4, energy * tint[0] * intensity,
          energy * tint[1] * intensity, energy * tint[2] * intensity);
      }
    }
    return output;
  }

  // The streak is a horizontal tent filter. Row prefix sums give its two slopes in O(1) per pixel.
  const sum = new Float64Array(width + 1);
  const moment = new Float64Array(width + 1);
  const reach = Math.min(Math.ceil(length) - 1, width - 1);
  for (let y = 0, row = 0; y < height; y++, row += width * 4) {
    for (let x = 0; x < width; x++) {
      const energy = highlight(rgba, row + x * 4, op.threshold);
      sum[x + 1] = sum[x] + energy;
      moment[x + 1] = moment[x] + x * energy;
    }
    for (let x = 0; x < width; x++) {
      const left = Math.max(0, x - reach);
      const right = Math.min(width, x + reach + 1);
      const before = sum[x + 1] - sum[left];
      const after = sum[right] - sum[x + 1];
      const distance = x * (before - after) - (moment[x + 1] - moment[left]) + (moment[right] - moment[x + 1]);
      const energy = reach === 0 ? before : Math.max(0, before + after - distance / length);
      addLight(output, row + x * 4, energy * tint[0] * intensity,
        energy * tint[1] * intensity, energy * tint[2] * intensity);
    }
  }
  return output;
}

function halftone(rgba: Uint8Array, width: number, height: number, op: Operator<'HalftoneDotGrid'>): Uint8Array {
  const output = new Uint8Array(rgba);
  const ink = hexToRgbTuple(op.inkHex ?? '000000');
  const paper = hexToRgbTuple(op.paperHex ?? 'ffffff');
  const angle = (op.angleDeg % 360) * DEG2RAD;
  const cosAngle = cos(angle);
  const sinAngle = sin(angle);
  const { cellPx } = op;
  const local = (value: number): number => {
    const cell = (value % cellPx) / cellPx;
    return (cell < 0 ? cell + 1 : cell) - 0.5;
  };
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i += 4) {
      const u = local((x + 0.5) * cosAngle + (y + 0.5) * sinAngle);
      const v = local((y + 0.5) * cosAngle - (x + 0.5) * sinAngle);
      const density = 1 - lumaByte(rgba, i) / 255;
      // Once dots touch, grow into the square's corners so full ink has complete coverage.
      const radiusSquared = density <= PI / 4 ? density / PI : 0.25 + 0.25 * (density - PI / 4) / (1 - PI / 4);
      const color = density > 0 && u * u + v * v <= radiusSquared ? ink : paper;
      for (let c = 0; c < 3; c++) output[i + c] = color[c];
    }
  }
  return output;
}

/** Apply one film operator and return an independent straight-alpha buffer. */
export function applyAtomicOperator(
  rgba: Uint8Array, width: number, height: number, op: AtomicOperatorSpec, layerChannels?: LayerChannelMap,
): Uint8Array {
  checkLength(rgba, pixelCount(width, height) * 4, 'Operator input');
  assertValid(AtomicOperatorSpec, op, 'Atomic operator');
  switch (op.op) {
    case 'GaussianBlur': return blurRgba(rgba, width, height, op.radiusPx);
    case 'Threshold': return threshold(rgba, op);
    case 'FindEdges': return findEdges(rgba, width, height, op);
    case 'GradientMap': return gradientMap(rgba, op);
    case 'LuminanceDisplace': return displace(rgba, width, height, op, layerChannels);
    case 'SelectiveBloom': return selectiveBloom(rgba, width, height, op, layerChannels);
    case 'VerticalCRTColumns': return verticalCrt(rgba, width, height, op);
    case 'AnamorphicFlare': return flare(rgba, width, height, op, layerChannels);
    case 'HalftoneDotGrid': return halftone(rgba, width, height, op);
  }
}

/** Run operators in authoring order, using each result as the next source. */
export function applyOperatorChain(
  rgba: Uint8Array, width: number, height: number, ops: readonly AtomicOperatorSpec[], layerChannels?: LayerChannelMap,
): Uint8Array {
  if (ops.length === 0) {
    checkLength(rgba, pixelCount(width, height) * 4, 'Operator input');
    return new Uint8Array(rgba);
  }
  return ops.reduce((input, op) => applyAtomicOperator(input, width, height, op, layerChannels), rgba);
}

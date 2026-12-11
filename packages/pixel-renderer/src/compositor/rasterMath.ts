import { clamp, exp } from '@sakugra/contracts';

/** Straight-alpha RGBA and its unassociated alpha and Rec. 709 luma planes, in bytes. */
export interface LayerChannels {
  readonly rgba: Uint8Array;
  readonly alpha: Uint8Array;
  readonly luma: Uint8Array;
}

export type LayerChannelMap = ReadonlyMap<string, LayerChannels>;

export function pixelCount(width: number, height: number): number {
  const count = width * height;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1
    || !Number.isSafeInteger(count * 4)) {
    throw new RangeError(`Invalid compositor dimensions ${width}x${height}`);
  }
  return count;
}

export function checkLength(buffer: ArrayLike<number>, expected: number, label: string): void {
  if (buffer.length !== expected) {
    throw new RangeError(`${label} has ${buffer.length} bytes, expected ${expected}`);
  }
}

export function requireLayer(channels: LayerChannelMap | undefined, id: string): LayerChannels {
  const layer = channels?.get(id);
  if (!layer) throw new Error(`Unknown compositor layer ${id}`);
  return layer;
}

export function toByte(value: number): number {
  return Math.round(clamp(value, 0, 255));
}

export function lumaByte(rgba: Uint8Array, offset: number): number {
  return (2126 * rgba[offset] + 7152 * rgba[offset + 1] + 722 * rgba[offset + 2]) / 10000;
}

/** Truncated Gaussian with sigma = radius / 2, renormalized over in-frame samples at edges. */
export function gaussianBlur(
  source: ArrayLike<number>, width: number, height: number, components: number, radius: number,
): ArrayLike<number> {
  if (radius === 0) return source;
  const extent = Math.min(Math.ceil(radius), Math.max(width, height) - 1);
  const weights = new Float64Array(extent + 1);
  weights[0] = 1;
  for (let d = 1; d <= extent; d++) {
    const z = (d / radius) * 2;
    weights[d] = exp(-0.5 * z * z);
  }

  const horizontal = new Float64Array(source.length);
  const output = new Float64Array(source.length);
  for (const axis of ['x', 'y'] as const) {
    const input = axis === 'x' ? source : horizontal;
    const pass = axis === 'x' ? horizontal : output;
    const stride = axis === 'x' ? components : width * components;
    const span = axis === 'x' ? width : height;
    const sums = new Float64Array(components);
    for (let y = 0, pixel = 0; y < height; y++) {
      for (let x = 0; x < width; x++, pixel += components) {
        const coordinate = axis === 'x' ? x : y;
        const first = Math.max(-extent, -coordinate);
        const last = Math.min(extent, span - 1 - coordinate);
        let totalWeight = 0;
        sums.fill(0);
        for (let d = first; d <= last; d++) {
          const weight = weights[Math.abs(d)];
          const sample = pixel + d * stride;
          totalWeight += weight;
          for (let c = 0; c < components; c++) sums[c] += input[sample + c] * weight;
        }
        for (let c = 0; c < components; c++) pass[pixel + c] = sums[c] / totalWeight;
      }
    }
  }
  return output;
}

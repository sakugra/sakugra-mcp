import { clamp01, type BlendMode } from '@sakugra/contracts';
import { checkLength, pixelCount, toByte } from './rasterMath.ts';

/** Blend of two unassociated channels in byte space, scaled by 255 to preserve exact quotients. */
function blendChannel(backdrop: number, source: number, mode: BlendMode): number {
  switch (mode) {
    case 'Normal': return source * 255;
    case 'Multiply': return backdrop * source;
    case 'Screen': return 255 * 255 - (255 - backdrop) * (255 - source);
    case 'Add': return Math.min(255, backdrop + source) * 255;
    case 'Overlay':
      return backdrop <= 127
        ? 2 * backdrop * source
        : 255 * 255 - 2 * (255 - backdrop) * (255 - source);
    case 'SoftLight': {
      const b = backdrop / 255;
      const s = source / 255;
      if (s <= 0.5) return (backdrop - (1 - 2 * s) * backdrop * (1 - b)) * 255;
      const curve = b <= 0.25 ? ((16 * b - 12) * b + 4) * b : Math.sqrt(b);
      return (backdrop + (2 * s - 1) * (curve * 255 - backdrop)) * 255;
    }
    case 'Difference': return Math.abs(backdrop - source) * 255;
    case 'Lighten': return Math.max(backdrop, source) * 255;
  }
}

/** Source-over blend of straight-alpha byte buffers. Updates and returns `dst`. */
export function blendRgbaLayer(
  dst: Uint8Array, src: Uint8Array, width: number, height: number,
  mode: BlendMode, opacity: number, maskAlpha?: Uint8Array,
): Uint8Array {
  const count = pixelCount(width, height);
  checkLength(dst, count * 4, 'Blend destination');
  checkLength(src, count * 4, 'Blend source');
  if (maskAlpha) checkLength(maskAlpha, count, 'Blend mask');
  if (!Number.isFinite(opacity)) throw new RangeError('Layer opacity must be finite');
  const strength = clamp01(opacity);
  if (strength === 0) return dst;

  // Keep the coverage denominator factored out until the final channel division.
  const fullCoverage = 255 * 255;
  for (let p = 0, i = 0; p < count; p++, i += 4) {
    const sourceCoverage = src[i + 3] * (maskAlpha?.[p] ?? 255) * strength;
    if (sourceCoverage === 0) continue;
    const backdropAlpha = dst[i + 3];
    const overlap = sourceCoverage * backdropAlpha;
    const uncoveredSource = sourceCoverage * (255 - backdropAlpha);
    const uncoveredBackdrop = (fullCoverage - sourceCoverage) * backdropAlpha;
    const coverage = sourceCoverage * 255 + uncoveredBackdrop;
    for (let c = 0; c < 3; c++) {
      const source = src[i + c];
      const backdrop = dst[i + c];
      const mixed = blendChannel(backdrop, source, mode);
      dst[i + c] = toByte(((backdrop * uncoveredBackdrop + source * uncoveredSource) * 255 + mixed * overlap) / (coverage * 255));
    }
    dst[i + 3] = toByte(coverage / fullCoverage);
  }
  return dst;
}

import { assertValid, atan2, clamp01, cos, LayerMaskSpec, PI, sin, smoothstep } from '@sakugra/contracts';
import { checkLength, gaussianBlur, pixelCount, requireLayer, toByte, type LayerChannelMap } from './rasterMath.ts';

interface Edge {
  readonly x: number;
  readonly y: number;
  readonly dx: number;
  readonly dy: number;
  readonly lengthSquared: number;
}

function makeEdge(x: number, y: number, endX: number, endY: number): Edge {
  const dx = endX - x;
  const dy = endY - y;
  return { x, y, dx, dy, lengthSquared: dx * dx + dy * dy };
}

function distanceSquared(edge: Edge, x: number, y: number): number {
  const dx = x - edge.x;
  const dy = y - edge.y;
  const t = edge.lengthSquared === 0 ? 0 : clamp01((dx * edge.dx + dy * edge.dy) / edge.lengthSquared);
  const offsetX = dx - t * edge.dx;
  const offsetY = dy - t * edge.dy;
  return offsetX * offsetX + offsetY * offsetY;
}

function edgeCoverage(inside: boolean, squaredDistance: number, feather: number): number {
  if (feather === 0) return inside ? 255 : 0;
  const distance = Math.sqrt(squaredDistance);
  const signedDistance = inside ? distance : -distance;
  return toByte(255 * smoothstep(-feather / 2, feather / 2, signedDistance));
}

function vectorCutout(points: readonly (readonly [number, number])[], width: number, height: number, feather: number) {
  const edges = points.map(([x, y], i) => {
    const [endX, endY] = points[(i + 1) % points.length];
    return makeEdge(x * width, y * height, endX * width, endY * height);
  });
  return (x: number, y: number): number => {
    let inside = false;
    let nearest = Infinity;
    for (const edge of edges) {
      const px = x - edge.x;
      const py = y - edge.y;
      const cross = edge.dx * py - edge.dy * px;
      const dot = px * edge.dx + py * edge.dy;
      if (edge.lengthSquared > 0 && cross === 0 && dot >= 0 && dot <= edge.lengthSquared) {
        return edgeCoverage(true, 0, feather);
      }
      if ((py < 0) !== (py < edge.dy) && (cross > 0) === (edge.dy > 0)) inside = !inside;
      if (feather > 0) nearest = Math.min(nearest, distanceSquared(edge, x, y));
    }
    return edgeCoverage(inside, nearest, feather);
  };
}

/** Centered star with a tip pointing up. Both radii are fractions of the short frame side. */
function starburstCutout(
  width: number, height: number, innerRadius: number, outerRadius: number, rays: number, feather: number,
) {
  const halfSector = PI / rays;
  const sector = 2 * halfSector;
  const scale = Math.min(width, height);
  const inner = innerRadius * scale;
  const outer = outerRadius * scale;
  const edge = makeEdge(outer, 0, inner * cos(halfSector), inner * sin(halfSector));
  const inscribedRadius = Math.sqrt(distanceSquared(edge, 0, 0));
  return (x: number, y: number): number => {
    const dx = x - width / 2;
    const dy = height / 2 - y;
    const radius = Math.sqrt(dx * dx + dy * dy);
    if (radius < inscribedRadius - feather / 2) return 255;
    if (radius > outer + feather / 2) return 0;
    // Fold the pixel into the sector bounded by the outer tip and the neighboring inner tip.
    const angle = Math.abs(atan2(dx, dy)) % sector;
    const folded = Math.min(angle, sector - angle);
    const px = radius * cos(folded);
    const py = radius * sin(folded);
    const inside = edge.dx * py >= edge.dy * (px - edge.x);
    return edgeCoverage(inside, feather === 0 ? 0 : distanceSquared(edge, px, py), feather);
  };
}

/** Track luma is alpha-weighted. Geometric cutouts sample pixel centers with a centered feather. */
export function computeLayerMask(
  spec: LayerMaskSpec, width: number, height: number, layerChannels: LayerChannelMap,
): Uint8Array {
  assertValid(LayerMaskSpec, spec, 'Layer mask');
  const count = pixelCount(width, height);
  const feather = spec.featherPx ?? 0;
  const output = new Uint8Array(count);
  const invert = Boolean(spec.invert) !== (spec.kind === 'alpha_inverted' || spec.kind === 'luma_inverted');

  if (spec.kind === 'vector_cutout' || spec.kind === 'starburst_cutout') {
    const sample = spec.kind === 'vector_cutout'
      ? vectorCutout(spec.points!, width, height, feather)
      : starburstCutout(width, height, spec.innerRadius!, spec.outerRadius!, spec.rays!, feather);
    for (let y = 0, p = 0; y < height; y++) {
      for (let x = 0; x < width; x++, p++) {
        const value = sample(x + 0.5, y + 0.5);
        output[p] = invert ? 255 - value : value;
      }
    }
    return output;
  }

  const { alpha, luma } = requireLayer(layerChannels, spec.sourceLayerId!);
  checkLength(alpha, count, 'Track alpha');
  let matte: ArrayLike<number> = alpha;
  if (spec.kind === 'luma' || spec.kind === 'luma_inverted') {
    checkLength(luma, count, 'Track luma');
    matte = Float64Array.from(luma, (value, p) => value * alpha[p] / 255);
  }
  const filtered = gaussianBlur(matte, width, height, 1, feather);
  for (let p = 0; p < count; p++) {
    const value = toByte(filtered[p]);
    output[p] = invert ? 255 - value : value;
  }
  return output;
}

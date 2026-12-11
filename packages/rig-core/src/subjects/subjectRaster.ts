import {
  PALETTES, RAMP_SPECS, clamp01, hexToRgb, vCross, vDot, vNormalize, type FrameScene, type Vec3,
} from '@sakugra/contracts';
import { PART } from '../humanoid.ts';

export interface BriefSubjectGbuffer {
  readonly width: number;
  readonly height: number;
  readonly baseToneRgba: Uint8Array;
  readonly normalRgba: Uint8Array;
  /** Directional light visibility. 0 is occluded, 255 is sunlit. */
  readonly shadowMask: Uint8Array;
  readonly partIds: Uint16Array;
  /** Linear view depth. Empty texels have infinite depth. */
  readonly depthBuffer: Float32Array;
  readonly ai_generated_pixels: 0;
}

interface View {
  right: Vec3;
  up: Vec3;
  toward: Vec3;
  centerY: number;
  pixelsPerUnit: number;
  depthOffset: number;
}

function project(positions: Float64Array, view: View, width: number, height: number): Vec3[] {
  const out: Vec3[] = [];
  for (let i = 0; i < positions.length; i += 3) {
    const p: Vec3 = [positions[i], positions[i + 1] - view.centerY, positions[i + 2]];
    out.push([
      width / 2 + view.pixelsPerUnit * vDot(p, view.right),
      height / 2 - view.pixelsPerUnit * vDot(p, view.up),
      view.depthOffset - vDot(p, view.toward),
    ]);
  }
  return out;
}

type DepthSample = (pixel: number, tri: number, a: number, b: number, c: number, u: number, v: number, w: number) => void;

/** A shared texel-center triangle scan for the camera and the directional light. */
function scanTriangles(
  indices: Uint32Array, vertices: readonly Vec3[], width: number, height: number,
  depth: Float32Array, sample?: DepthSample,
): void {
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    const [ax, ay, az] = vertices[a], [bx, by, bz] = vertices[b], [cx, cy, cz] = vertices[c];
    const det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (Math.abs(det) < 1e-10) continue;
    const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5));
    const x1 = Math.min(width - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
    const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5));
    const y1 = Math.min(height - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
    const inv = 1 / det;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dx = x + 0.5 - ax, dy = y + 0.5 - ay;
        const v = (dx * (cy - ay) - dy * (cx - ax)) * inv;
        const w = ((bx - ax) * dy - (by - ay) * dx) * inv;
        const u = 1 - v - w;
        // Include shared edges on either triangle to keep welded lofts closed at texel centers.
        if (Math.min(u, v, w) < -1e-9) continue;
        const p = y * width + x;
        const z = Math.fround(u * az + v * bz + w * cz);
        if (z >= depth[p]) continue;
        depth[p] = z;
        sample?.(p, i / 3, a, b, c, u, v, w);
      }
    }
  }
}

const SHADOW_SIZE = 192;
const normalByte = (n: number): number => Math.round(clamp01(n * 0.5 + 0.5) * 255);

export function rasterizeBriefSubject(
  scene: FrameScene, width: number, height: number, view: View, scale: number, rampId: string,
): BriefSubjectGbuffer {
  const size = width * height;
  const baseToneRgba = new Uint8Array(size * 4);
  const normalRgba = new Uint8Array(size * 4);
  const shadowMask = new Uint8Array(size);
  const partIds = new Uint16Array(size);
  const depthBuffer = new Float32Array(size).fill(Infinity);

  const light = vNormalize([
    -0.45 * view.right[0] + 0.7 * view.toward[0], 0.55,
    -0.45 * view.right[2] + 0.7 * view.toward[2],
  ]);
  const right = vNormalize(vCross([0, 1, 0], light));
  const shadowView = { ...view, right, up: vCross(light, right), toward: light, pixelsPerUnit: SHADOW_SIZE / (4 * scale) };
  const lightVertices = project(scene.positions, shadowView, SHADOW_SIZE, SHADOW_SIZE);
  const lightDepth = new Float32Array(SHADOW_SIZE * SHADOW_SIZE).fill(Infinity);
  scanTriangles(scene.indices, lightVertices, SHADOW_SIZE, SHADOW_SIZE, lightDepth);

  const ramps = RAMP_SPECS[rampId];
  const palette = PALETTES[ramps.palette];
  const colors = ramps.ramps.map(({ indices }) => hexToRgb(palette.colors[indices[Math.floor(indices.length / 2)]]));
  const vertices = project(scene.positions, view, width, height);
  const { normals } = scene;
  scanTriangles(scene.indices, vertices, width, height, depthBuffer, (p, tri, a, b, c, u, v, w) => {
    const al = lightVertices[a], bl = lightVertices[b], cl = lightVertices[c];
    const lx = Math.floor(u * al[0] + v * bl[0] + w * cl[0]);
    const ly = Math.floor(u * al[1] + v * bl[1] + w * cl[1]);
    const lz = u * al[2] + v * bl[2] + w * cl[2];
    const inLight = lx >= 0 && lx < SHADOW_SIZE && ly >= 0 && ly < SHADOW_SIZE;
    const visible = !inLight || lz < lightDepth[ly * SHADOW_SIZE + lx] + 0.035 * scale;
    shadowMask[p] = visible ? 255 : 0;

    const ai = a * 3, bi = b * 3, ci = c * 3;
    const n = vNormalize([
      u * normals[ai] + v * normals[bi] + w * normals[ci],
      u * normals[ai + 1] + v * normals[bi + 1] + w * normals[ci + 1],
      u * normals[ai + 2] + v * normals[bi + 2] + w * normals[ci + 2],
    ]);
    const part = scene.triPartId[tri];
    const nz = vDot(n, view.toward);
    const flip = part === PART.cloth && nz < 0 ? -1 : 1;
    const o = p * 4;
    normalRgba[o] = normalByte(flip * vDot(n, view.right));
    normalRgba[o + 1] = normalByte(flip * vDot(n, view.up));
    normalRgba[o + 2] = normalByte(flip * nz);
    normalRgba[o + 3] = 255;
    const rgb = colors[scene.triMaterialId[tri]];
    const tone = 0.78 + 0.22 * clamp01(flip * vDot(n, light));
    for (let ch = 0; ch < 3; ch++) baseToneRgba[o + ch] = Math.round(rgb[ch] * tone);
    baseToneRgba[o + 3] = 255;
    partIds[p] = part;
  });
  return { width, height, baseToneRgba, normalRgba, shadowMask, partIds, depthBuffer, ai_generated_pixels: 0 };
}

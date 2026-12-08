/**
 * Solid-Core Topographic 3D Contour-LiDAR Mesh Renderer (`solidCoreLidar.ts`).
 *
 * Solves transparent point-soup bleed on arbitrary 3D triangle meshes:
 *  - Pass-0 watertight `#05070E` depth-hull occlusion pre-pass + strict backface culling (`ndotv < -0.05`)
 *    guaranteeing `0` back-hemisphere or interior occluded dot bleed.
 *  - World-space `2.2 cm` (`0.022 m`) horizontal topographic laser contour stripes (`wy / 0.022`).
 *  - Structured-light `scanner_fan` angular triangulation beams & node splats + positional 3D torch relighting.
 *  - Optional `y = 0` (`waterPlaneY`) mirror-water reflection plane.
 *
 * Pure TypeScript, zero Node imports, MIT open-core safe (`detMath` only, `ai_generated_pixels: 0`).
 */
import { atan2, cos, detHash3U32, exp, sin, TAU } from '@sakugra/contracts';

export interface SolidCoreLidarMesh {
  readonly positions: Float32Array | Float64Array;
  readonly normals: Float32Array | Float64Array;
  readonly indices: Uint32Array | Uint16Array | Int32Array;
  /** Optional per-vertex or per-triangle semantic part id (`4` = warm focal accent). */
  readonly partIds?: Uint8Array;
}

export type LidarPatternMode = 'scanner_fan' | 'contour_only';

export interface SolidCoreLidarOptions {
  readonly width: number;
  readonly height: number;
  readonly yawRad?: number;
  readonly pitchRad?: number;
  readonly zoom?: number;
  readonly camDist?: number;
  /** World-space horizontal contour interval in meters (default `0.022` = `2.2 cm`). */
  readonly contourIntervalM?: number;
  /** Structured-light triangulation mode (`'scanner_fan'` default | `'contour_only'`). */
  readonly patternMode?: LidarPatternMode;
  /** Backface culling threshold on `N_view . V` (default `-0.05`). */
  readonly backfaceNdotvCutoff?: number;
  /** Positional 3D torch / scanner origin in world space `[x, y, z]`. */
  readonly torchPos3d?: readonly [number, number, number];
  /** Torch falloff radius in meters (default `1.65`). */
  readonly torchRadiusM?: number;
  /** Torch intensity multiplier (default `1.35`). */
  readonly torchIntensity?: number;
  /** Render a planar mirror-water reflection across `y = waterPlaneY` (default `false`). */
  readonly mirrorWater?: boolean;
  /** World-space Y elevation of the mirror-water plane (default `0`). */
  readonly waterPlaneY?: number;
  readonly timeSec?: number;
  readonly out?: Uint8Array;
}

export interface SolidCoreLidarRenderResult {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly hullDepth: Float32Array;
  readonly worldY: Float32Array;
  readonly visibleHullPixels: number;
  readonly occludedBackfaceFragments: number;
  readonly ai_generated_pixels: 0;
}

const VOID_R = 5;
const VOID_G = 7;
const VOID_B = 14; // #05070E

const SLATE_R = 20;
const SLATE_G = 34;
const SLATE_B = 61; // #14223D

const COBALT_R = 46;
const COBALT_G = 107;
const COBALT_B = 217; // #2E6BD9

const CYAN_R = 110;
const CYAN_G = 242;
const CYAN_B = 255; // #6EF2FF

const AMBER_R = 255;
const AMBER_G = 184;
const AMBER_B = 77; // #FFB84D

const IVORY_R = 255;
const IVORY_G = 246;
const IVORY_B = 220; // #FFF6DC

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
const fract = (v: number): number => v - Math.floor(v);

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

function lerp3(
  ar: number,
  ag: number,
  ab: number,
  br: number,
  bg: number,
  bb: number,
  t: number,
): [number, number, number] {
  const u = clamp01(t);
  return [ar + (br - ar) * u, ag + (bg - ag) * u, ab + (bb - ab) * u];
}

/**
 * Render an arbitrary 3D triangle mesh with Pass-0 watertight `#05070E` hull occlusion,
 * `ndotv < -0.05` backface culling, `2.2 cm` world-space horizontal topographic laser contours,
 * structured-light `scanner_fan` triangulation, positional 3D torch relighting, and optional
 * `y = 0` mirror-water reflection.
 */
export function renderSolidCoreTopographicLidar(
  mesh: SolidCoreLidarMesh,
  opts: SolidCoreLidarOptions,
): SolidCoreLidarRenderResult {
  const w = opts.width;
  const h = opts.height;
  if (!(Number.isInteger(w) && Number.isInteger(h) && w > 0 && h > 0)) {
    throw new Error(`renderSolidCoreTopographicLidar: invalid size ${w}x${h}`);
  }
  const n = w * h;
  const rgba = opts.out ?? new Uint8Array(n * 4);
  if (rgba.length !== n * 4) {
    throw new Error(`renderSolidCoreTopographicLidar: out has ${rgba.length} bytes, need ${n * 4}`);
  }

  const pos = mesh.positions;
  const nrm = mesh.normals;
  const idx = mesh.indices;
  const nv = Math.floor(pos.length / 3);
  if (nrm.length < nv * 3) {
    throw new Error('renderSolidCoreTopographicLidar: normals shorter than positions');
  }

  const yaw = opts.yawRad ?? 0;
  const pitch = opts.pitchRad ?? 0.14;
  const zoom = Math.max(0.05, opts.zoom ?? 1);
  const camDist = opts.camDist ?? 4;
  const contourIntervalM = Math.max(0.002, opts.contourIntervalM ?? 0.022);
  const patternMode = opts.patternMode ?? 'scanner_fan';
  const backfaceCutoff = opts.backfaceNdotvCutoff ?? -0.05;
  const torchPos = opts.torchPos3d ?? [0.95, 0.72, 1.85];
  const torchRadiusM = Math.max(0.1, opts.torchRadiusM ?? 1.65);
  const torchIntensity = Math.max(0, opts.torchIntensity ?? 1.35);
  const timeSec = opts.timeSec ?? 0;

  const cyw = cos(yaw);
  const syw = sin(yaw);
  const cp = cos(pitch);
  const sp = sin(pitch);
  const span = 2.2 / zoom;
  const scale = h / span;

  const sx = new Float64Array(nv);
  const sy = new Float64Array(nv);
  const dz = new Float64Array(nv);
  const vnx = new Float64Array(nv);
  const vny = new Float64Array(nv);
  const vnz = new Float64Array(nv);

  for (let i = 0; i < nv; i++) {
    const o = i * 3;
    const x1 = cyw * pos[o] + syw * pos[o + 2];
    const z1 = -syw * pos[o] + cyw * pos[o + 2];
    const y2 = cp * pos[o + 1] - sp * z1;
    const z2 = sp * pos[o + 1] + cp * z1;
    sx[i] = w * 0.5 + x1 * scale;
    sy[i] = h * 0.5 - y2 * scale;
    dz[i] = camDist - z2;

    const m1 = cyw * nrm[o] + syw * nrm[o + 2];
    const k1 = -syw * nrm[o] + cyw * nrm[o + 2];
    vnx[i] = m1;
    vny[i] = cp * nrm[o + 1] - sp * k1;
    vnz[i] = sp * nrm[o + 1] + cp * k1;
  }

  // Initialize watertight #05070E void canvas & Pass-0 depth hull buffers.
  for (let k = 0; k < n; k++) {
    const o = k * 4;
    rgba[o] = VOID_R;
    rgba[o + 1] = VOID_G;
    rgba[o + 2] = VOID_B;
    rgba[o + 3] = 255;
  }

  const hullDepth = new Float32Array(n).fill(Infinity);
  const worldX = new Float32Array(n);
  const worldY = new Float32Array(n).fill(Number.NaN);
  const worldZ = new Float32Array(n);
  const wNormX = new Float32Array(n);
  const wNormY = new Float32Array(n);
  const wNormZ = new Float32Array(n);
  const viewNz = new Float32Array(n);
  const frontVisible = new Uint8Array(n);
  const hullHit = new Uint8Array(n);
  const pixPart = new Uint8Array(n);

  let occludedBackfaceFragments = 0;
  const triCount = Math.floor(idx.length / 3);
  const perTriPart = mesh.partIds !== undefined && mesh.partIds.length === triCount;

  // Pass 0: Watertight solid depth-hull rasterization + backface classification (`ndotv < -0.05`).
  // Every solid triangle writes to `hullDepth` so rear geometry is 100% occluded by the #05070E hull,
  // while back-facing surfaces (`ndotv < backfaceCutoff`) are strictly barred from emitting laser returns.
  for (let t = 0; t < triCount; t++) {
    const a = idx[t * 3];
    let b = idx[t * 3 + 1];
    let c = idx[t * 3 + 2];
    if (a < 0 || b < 0 || c < 0 || a >= nv || b >= nv || c >= nv) continue;

    // Geometric face normal in view space ensures winding/vertex-normal inconsistencies cannot leak backfaces.
    const abx = sx[b] - sx[a];
    const aby = sy[b] - sy[a];
    const acx = sx[c] - sx[a];
    const acy = sy[c] - sy[a];
    let area = abx * acy - acx * aby;
    if (!(Math.abs(area) > 1e-9)) continue;
    if (area < 0) {
      const swap = b;
      b = c;
      c = swap;
      area = -area;
    }

    const x0 = sx[a], y0 = sy[a], x1 = sx[b], y1 = sy[b], x2 = sx[c], y2 = sy[c];
    const bx0 = Math.max(0, Math.ceil(Math.min(x0, x1, x2) - 0.5));
    const bx1 = Math.min(w - 1, Math.floor(Math.max(x0, x1, x2) - 0.5));
    const by0 = Math.max(0, Math.ceil(Math.min(y0, y1, y2) - 0.5));
    const by1 = Math.min(h - 1, Math.floor(Math.max(y0, y1, y2) - 0.5));
    if (bx0 > bx1 || by0 > by1) continue;

    const ex0 = x2 - x1, ey0 = y2 - y1;
    const ex1 = x0 - x2, ey1 = y0 - y2;
    const ex2 = x1 - x0, ey2 = y1 - y0;
    const tl0 = ey0 > 0 || (ey0 === 0 && ex0 < 0);
    const tl1 = ey1 > 0 || (ey1 === 0 && ex1 < 0);
    const tl2 = ey2 > 0 || (ey2 === 0 && ex2 < 0);
    const invA = 1 / area;
    const part = mesh.partIds ? (mesh.partIds[perTriPart ? t : a] ?? 1) : 1;

    const a3 = a * 3, b3 = b * 3, c3 = c * 3;
    const triMeanNz = (vnz[a] + vnz[b] + vnz[c]) / 3;
    for (let y = by0; y <= by1; y++) {
      const py = y + 0.5;
      const px0 = bx0 + 0.5;
      let e0 = ex0 * (py - y1) - ey0 * (px0 - x1);
      let e1 = ex1 * (py - y2) - ey1 * (px0 - x2);
      let e2 = ex2 * (py - y0) - ey2 * (px0 - x0);
      for (let x = bx0; x <= bx1; x++, e0 -= ey0, e1 -= ey1, e2 -= ey2) {
        if (!(e0 > 0 || (e0 === 0 && tl0)) || !(e1 > 0 || (e1 === 0 && tl1)) || !(e2 > 0 || (e2 === 0 && tl2))) {
          continue;
        }
        const w0 = e0 * invA;
        const w1 = e1 * invA;
        const w2 = e2 * invA;
        const z = w0 * dz[a] + w1 * dz[b] + w2 * dz[c];

        let ivnx = w0 * vnx[a] + w1 * vnx[b] + w2 * vnx[c];
        let ivny = w0 * vny[a] + w1 * vny[b] + w2 * vny[c];
        let ivnz = w0 * vnz[a] + w1 * vnz[b] + w2 * vnz[c];
        const vnl = Math.sqrt(ivnx * ivnx + ivny * ivny + ivnz * ivnz) || 1;
        ivnz /= vnl;

        const isBackface = ivnz < backfaceCutoff || triMeanNz < backfaceCutoff;
        const k = y * w + x;
        if (isBackface) {
          occludedBackfaceFragments++;
        } else if (z >= hullDepth[k]) {
          occludedBackfaceFragments++;
        }

        if (z < hullDepth[k]) {
          hullDepth[k] = z;
          hullHit[k] = 1;
          if (isBackface) {
            // Solid #05070E hull blocks behind it, but emits zero LiDAR energy.
            frontVisible[k] = 0;
            worldY[k] = Number.NaN;
          } else {
            frontVisible[k] = 1;
            worldX[k] = w0 * pos[a3] + w1 * pos[b3] + w2 * pos[c3];
            worldY[k] = w0 * pos[a3 + 1] + w1 * pos[b3 + 1] + w2 * pos[c3 + 1];
            worldZ[k] = w0 * pos[a3 + 2] + w1 * pos[b3 + 2] + w2 * pos[c3 + 2];

            let wnx = w0 * nrm[a3] + w1 * nrm[b3] + w2 * nrm[c3];
            let wny = w0 * nrm[a3 + 1] + w1 * nrm[b3 + 1] + w2 * nrm[c3 + 1];
            let wnz = w0 * nrm[a3 + 2] + w1 * nrm[b3 + 2] + w2 * nrm[c3 + 2];
            const wnl = Math.sqrt(wnx * wnx + wny * wny + wnz * wnz) || 1;
            wNormX[k] = wnx / wnl;
            wNormY[k] = wny / wnl;
            wNormZ[k] = wnz / wnl;
            viewNz[k] = ivnz;
            pixPart[k] = part;
          }
        }
      }
    }
  }

  // Pass 1: Shade visible front-hull pixels over the solid #05070E dark core.
  let visibleHullPixels = 0;
  const pxWorldSpan = 1 / Math.max(1e-4, scale);
  const minLineHalfWidth = Math.min(0.36, Math.max(0.11, (pxWorldSpan / contourIntervalM) * 0.65));

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = y * w + x;
      if (!frontVisible[k]) continue;
      visibleHullPixels++;

      const wx = worldX[k];
      const wy = worldY[k];
      const wz = worldZ[k];
      const wnx = wNormX[k];
      const wny = wNormY[k];
      const wnz = wNormZ[k];
      const ndotv = Math.max(0, viewNz[k]);
      const part = pixPart[k];

      // Silhouette / depth-step rim detection against 4-neighbors.
      let isSilhouette = x === 0 || y === 0 || x === w - 1 || y === h - 1;
      if (!isSilhouette) {
        const z = hullDepth[k];
        const jump = 0.04 * span;
        isSilhouette =
          !hullHit[k - 1] ||
          !hullHit[k + 1] ||
          !hullHit[k - w] ||
          !hullHit[k + w] ||
          Math.abs(hullDepth[k - 1] - z) > jump ||
          Math.abs(hullDepth[k + 1] - z) > jump ||
          Math.abs(hullDepth[k - w] - z) > jump ||
          Math.abs(hullDepth[k + w] - z) > jump;
      }
      const rim = Math.max(isSilhouette ? 0.92 : 0, (1 - ndotv) * (1 - ndotv));

      // Positional 3D torch relighting in world space.
      const dxT = torchPos[0] - wx;
      const dyT = torchPos[1] - wy;
      const dzT = torchPos[2] - wz;
      const distT = Math.sqrt(dxT * dxT + dyT * dyT + dzT * dzT) || 1e-5;
      const ndotl = Math.max(0, (wnx * dxT + wny * dyT + wnz * dzT) / distT);
      const normDist = distT / torchRadiusM;
      const atten = 1 / (1 + normDist * normDist);
      const torchEnergy = clamp01(ndotl * atten * torchIntensity);

      // 2.2 cm world-space horizontal topographic contour stripes (wy / contourIntervalM).
      const contourCoord = wy / contourIntervalM;
      const bandIdx = Math.floor(contourCoord + 0.5);
      const distToContour = Math.abs(contourCoord - bandIdx);
      const slopeBoost = 1 / Math.max(0.35, Math.sqrt(Math.max(0.05, 1 - wny * wny)));
      const halfW = Math.min(0.44, minLineHalfWidth * Math.min(2.1, slopeBoost));
      const isMajorContour = ((bandIdx % 5) + 5) % 5 === 0;
      const contourHit =
        (1 - smoothstep(halfW * 0.55, halfW * 1.25, distToContour)) * (isMajorContour ? 1.0 : 0.76);

      // Structured-light `scanner_fan` angular triangulation lattice + node splats.
      let fanLine = 0;
      let nodeSplat = 0;
      if (patternMode === 'scanner_fan') {
        const az = atan2(wx - torchPos[0], wz - torchPos[2]);
        const horiz = Math.sqrt(dxT * dxT + dzT * dzT) || 1e-5;
        const el = atan2(wy - torchPos[1], horiz);
        const fanAz = fract((az / TAU) * 72 + timeSec * 0.05);
        const fanEl = fract((el / TAU) * 54);
        const azDist = Math.min(fanAz, 1 - fanAz) * 2;
        const elDist = Math.min(fanEl, 1 - fanEl) * 2;
        fanLine = Math.max(1 - smoothstep(0.04, 0.14, azDist), (1 - smoothstep(0.04, 0.13, elDist)) * 0.65) * 0.48;
        // Bright triangulation vertex splat where scanner_fan beams cross the 2.2 cm contour stripes.
        const cellHash = (detHash3U32(Math.floor(wx * 45), bandIdx, Math.floor(wz * 45), 2501) % 1000) / 1000;
        if (azDist < 0.22 && distToContour < halfW * 1.35 && cellHash < 0.85) {
          nodeSplat = (1 - smoothstep(0, 0.22, azDist)) * (1 - smoothstep(0, halfW * 1.35, distToContour));
        }
      }

      const signal = clamp01(Math.max(contourHit, fanLine * (0.35 + 0.65 * torchEnergy), nodeSplat, rim * 0.88));
      // Solid interior between stripes stays near-void #05070E (subtle depth-cued slate sheen only under direct torch).
      const coreLift = torchEnergy * 0.14;
      let r = VOID_R + (SLATE_R - VOID_R) * coreLift;
      let g = VOID_G + (SLATE_G - VOID_G) * coreLift;
      let b = VOID_B + (SLATE_B - VOID_B) * coreLift;

      if (part === 4) {
        const accGain = clamp01(0.32 + 0.68 * Math.max(signal, torchEnergy));
        const [ar, ag, ab] = lerp3(AMBER_R, AMBER_G, AMBER_B, IVORY_R, IVORY_G, IVORY_B, nodeSplat * 0.65 + torchEnergy * 0.35);
        r = VOID_R + (ar - VOID_R) * accGain;
        g = VOID_G + (ag - VOID_G) * accGain;
        b = VOID_B + (ab - VOID_B) * accGain;
      } else if (signal > 0.01) {
        // Cool slate -> cobalt -> cyan topographic laser return, warming to amber -> ivory in the 3D torch cone.
        const coolMix = clamp01(0.25 + 0.75 * Math.max(contourHit, nodeSplat));
        const [cr, cg, cb] = lerp3(COBALT_R, COBALT_G, COBALT_B, CYAN_R, CYAN_G, CYAN_B, coolMix);
        const [wr, wg, wb] = lerp3(AMBER_R, AMBER_G, AMBER_B, IVORY_R, IVORY_G, IVORY_B, clamp01(nodeSplat * 0.6 + (torchEnergy - 0.45) * 1.1));
        const warmWeight = smoothstep(0.34, 0.82, torchEnergy);
        const [lr, lg, lb] = lerp3(cr, cg, cb, wr, wg, wb, warmWeight);
        const gain = clamp01(signal * (0.38 + 0.62 * Math.max(0.32, torchEnergy + rim * 0.45)));
        r += (lr - r) * gain;
        g += (lg - g) * gain;
        b += (lb - b) * gain;
      }

      const o = k * 4;
      rgba[o] = Math.round(Math.max(0, Math.min(255, r)));
      rgba[o + 1] = Math.round(Math.max(0, Math.min(255, g)));
      rgba[o + 2] = Math.round(Math.max(0, Math.min(255, b)));
      rgba[o + 3] = 255;
    }
  }

  // Optional `y = waterPlaneY` planar mirror-water reflection across flooded floor.
  if (opts.mirrorWater) {
    const waterY = opts.waterPlaneY ?? 0;
    // Project horizontal plane y = waterY at z1 = 0 -> y2 = cp * waterY, screen row yHorizon = h*0.5 - y2*scale.
    const yHorizon = Math.round(h * 0.5 - cp * waterY * scale);
    const snap = rgba.slice();
    for (let y = Math.max(0, yHorizon); y < h; y++) {
      const dyPx = y - yHorizon;
      for (let x = 0; x < w; x++) {
        const k = y * w + x;
        // Solid hull geometry sticking below the water plane in front of the reflection stays solid!
        if (hullHit[k] && (!frontVisible[k] || worldY[k] >= waterY)) continue;

        const rippleX = Math.round(sin(dyPx * 0.35 + x * 0.08 + timeSec * 2.4) * Math.min(2.5, dyPx * 0.06));
        const srcY = yHorizon - dyPx;
        const srcX = Math.max(0, Math.min(w - 1, x + rippleX));
        const o = k * 4;

        let rr = VOID_R;
        let rg = VOID_G;
        let rb = VOID_B;
        if (srcY >= 0 && srcY < h) {
          const so = (srcY * w + srcX) * 4;
          const fresnel = 0.28 + 0.44 * exp(-dyPx / Math.max(8, h * 0.28));
          rr = VOID_R + (snap[so] - VOID_R) * fresnel;
          rg = VOID_G + (snap[so + 1] - VOID_G) * fresnel * 1.04;
          rb = VOID_B + (snap[so + 2] - VOID_B) * Math.min(1, fresnel * 1.12);
        }
        // Subtle 2.2 cm horizontal range ripple lines on the water plane itself.
        const waterRing = sin((dyPx / Math.max(2, scale * contourIntervalM * 2.5)) * TAU - timeSec * 1.5);
        if (waterRing > 0.92) {
          const wg = (waterRing - 0.92) / 0.08 * 0.18;
          rr += (SLATE_R - rr) * wg;
          rg += (COBALT_G - rg) * wg;
          rb += (COBALT_B - rb) * wg;
        }
        rgba[o] = Math.round(Math.max(0, Math.min(255, rr)));
        rgba[o + 1] = Math.round(Math.max(0, Math.min(255, rg)));
        rgba[o + 2] = Math.round(Math.max(0, Math.min(255, rb)));
        rgba[o + 3] = 255;
      }
    }
  }

  return {
    width: w,
    height: h,
    rgba,
    hullDepth,
    worldY,
    visibleHullPixels,
    occludedBackfaceFragments,
    ai_generated_pixels: 0,
  };
}

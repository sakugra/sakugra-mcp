/**
 * Exact O(W * H) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012) in pure
 * TypeScript: turns a binary/soft foreground mask + optional luma detail into a smooth 2.5D
 * bas-relief dome heightmap (`0..255`) for `DEPTH_SCAN_MESH` (`92x120` micro-facets) and
 * `2.5D` reference ghosts. Zero Python, OpenCV, or SciPy dependencies.
 */

const INF = 1e12;

function edt1d(f: Float64Array, n: number, out: Float64Array, v: Int32Array, z: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    out[q] = dx * dx + f[v[k]];
  }
}

/**
 * Compute exact 2D Euclidean distance to the nearest background pixel (`mask[k] <= threshold`)
 * for every foreground pixel (`mask[k] > threshold`), then shape into a smooth dome (`sqrt(d / dMax)`)
 * plus optional luminance micro-relief (`luma[k]` in `0..255`).
 */
export function silhouetteDistanceDome(
  mask: Uint8Array,
  width: number,
  height: number,
  opts: { threshold?: number; luma?: Uint8Array; lumaRelief?: number } = {},
): Uint8Array {
  if (width < 1 || height < 1 || mask.length < width * height) {
    throw new Error(`invalid mask buffer for ${width}x${height}`);
  }
  const threshold = opts.threshold ?? 127;
  const luma = opts.luma;
  const lumaRelief = opts.lumaRelief ?? 0.22;
  const N = width * height;
  const grid = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    grid[i] = mask[i] > threshold ? INF : 0;
  }

  const maxDim = Math.max(width, height);
  const f = new Float64Array(maxDim);
  const d = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);

  // Columns
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) f[y] = grid[y * width + x];
    edt1d(f, height, d, v, z);
    for (let y = 0; y < height; y++) grid[y * width + x] = d[y];
  }
  // Rows
  let maxDist = 0;
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) f[x] = grid[rowOff + x];
    edt1d(f, width, d, v, z);
    for (let x = 0; x < width; x++) {
      const dist = Math.sqrt(d[x]);
      grid[rowOff + x] = dist;
      if (dist > maxDist) maxDist = dist;
    }
  }

  const out = new Uint8Array(N);
  if (maxDist <= 1e-6) return out;

  for (let i = 0; i < N; i++) {
    if (mask[i] <= threshold) {
      out[i] = 0;
      continue;
    }
    const dome = Math.sqrt(grid[i] / maxDist);
    const detail = luma ? (luma[i] / 255 - 0.5) * lumaRelief : 0;
    const h = Math.max(0.04, Math.min(1, dome * (1 - lumaRelief * 0.5) + detail));
    out[i] = Math.max(1, Math.min(255, Math.round(h * 255)));
  }
  return out;
}

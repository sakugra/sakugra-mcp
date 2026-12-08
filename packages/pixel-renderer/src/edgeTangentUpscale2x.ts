/**
 * Halo-free 2x ink upscaler (`edgeTangentUpscale2x.ts`).
 *
 * Each output texel blends the 2x2 source texels around its sample point with weights from a Float64 3x3 Sobel
 * structure tensor of ink luma: distance across the edge costs more than distance along its tangent, and luma /
 * base-tone steps, normal creases and part-id changes cut the blend. The result is clamped per channel to the 2x2
 * [min, max], so it can never ring or invent a value outside its neighbourhood. Flat 4x4 tiles (rag paper) are
 * copied without shading. Pure TS, only exact IEEE ops (+ - * / sqrt).
 */

export interface InkUpscaleGuides {
  /** RGBA8 base-tone (albedo) pass: its luma steps also cut the blend. */
  readonly baseToneRgba?: Uint8Array;
  /** RGBA8 camera-space normal map: creases (low normal agreement) cut the blend. */
  readonly normalRgba?: Uint8Array;
  /** Semantic part id per texel: texels never blend across a part boundary. */
  readonly partIds?: Uint8Array | Uint16Array | ArrayLike<number>;
}

const luma = (b: Uint8Array, o: number): number => 0.299 * b[o] + 0.587 * b[o + 1] + 0.114 * b[o + 2];

export function upscaleInkEdgeTangent2x(rgba: Uint8Array, width: number, height: number, gbuffer: InkUpscaleGuides = {}): Uint8Array {
  const w = width, h = height, n = w * h;
  if (!(w > 0 && h > 0) || rgba.length !== n * 4) throw new Error(`upscaleInkEdgeTangent2x: rgba has ${rgba.length} bytes, need ${n * 4}`);
  const { baseToneRgba: base, normalRgba: nrm, partIds: part } = gbuffer;
  if (base && base.length !== n * 4) throw new Error(`upscaleInkEdgeTangent2x: baseToneRgba has ${base.length} bytes, need ${n * 4}`);
  if (nrm && nrm.length !== n * 4) throw new Error(`upscaleInkEdgeTangent2x: normalRgba has ${nrm.length} bytes, need ${n * 4}`);
  if (part && part.length !== n) throw new Error(`upscaleInkEdgeTangent2x: partIds has ${part.length} entries, need ${n}`);

  const W = w * 2, out = new Uint8Array(W * h * 2 * 4);
  const cx = (x: number): number => (x < 0 ? 0 : x >= w ? w - 1 : x);
  const cy = (y: number): number => (y < 0 ? 0 : y >= h ? h - 1 : y);

  // 4x4 uniform-tile early exit: a tile whose texels and 1 px apron are all one RGBA copies straight to 8x8.
  const tw = (w + 3) >> 2, flat = new Uint8Array(tw * ((h + 3) >> 2));
  for (let ty = 0; ty * 4 < h; ty++) for (let tx = 0; tx * 4 < w; tx++) {
    const o0 = (ty * 4 * w + tx * 4) * 4;
    let same = 1;
    for (let y = ty * 4 - 1; same && y <= ty * 4 + 4; y++) for (let x = tx * 4 - 1; x <= tx * 4 + 4; x++) {
      const o = (cy(y) * w + cx(x)) * 4;
      if (rgba[o] !== rgba[o0] || rgba[o + 1] !== rgba[o0 + 1] || rgba[o + 2] !== rgba[o0 + 2] || rgba[o + 3] !== rgba[o0 + 3]) { same = 0; break; }
    }
    if (!same) continue;
    flat[ty * tw + tx] = 1;
    for (let Y = ty * 8; Y < Math.min(h * 2, ty * 8 + 8); Y++) for (let X = tx * 8; X < Math.min(W, tx * 8 + 8); X++) out.set(rgba.subarray(o0, o0 + 4), (Y * W + X) * 4);
  }

  // Ink luma (and base-tone luma) per texel.
  const L = new Float64Array(n), B = base ? new Float64Array(n) : null;
  for (let k = 0; k < n; k++) { L[k] = luma(rgba, k * 4); if (B) B[k] = luma(base!, k * 4); }
  // Sobel gradient -> per-texel tensor -> 3x3 box-summed structure tensor.
  const gxx = new Float64Array(n), gxy = new Float64Array(n), gyy = new Float64Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const a = cy(y - 1) * w, m = y * w, b = cy(y + 1) * w, l = cx(x - 1), r = cx(x + 1);
    const gx = (L[a + r] + 2 * L[m + r] + L[b + r] - L[a + l] - 2 * L[m + l] - L[b + l]) / 1020;
    const gy = (L[b + l] + 2 * L[b + x] + L[b + r] - L[a + l] - 2 * L[a + x] - L[a + r]) / 1020;
    const k = m + x;
    gxx[k] = gx * gx; gxy[k] = gx * gy; gyy[k] = gy * gy;
  }
  // Per texel: unit gradient direction (nx, ny) and coherence in [0, 1].
  const dirX = new Float64Array(n), dirY = new Float64Array(n), coh = new Float64Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let jxx = 0, jxy = 0, jyy = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const q = cy(y + j) * w + cx(x + i);
      jxx += gxx[q]; jxy += gxy[q]; jyy += gyy[q];
    }
    const tr = jxx + jyy, dd = jxx - jyy, diff = Math.sqrt(dd * dd + 4 * jxy * jxy), l1 = (tr + diff) / 2;
    let vx = jxx >= jyy ? l1 - jyy : jxy, vy = jxx >= jyy ? jxy : l1 - jxx;
    const vl = Math.sqrt(vx * vx + vy * vy), k = y * w + x;
    if (tr > 1e-12 && vl > 1e-12) { vx /= vl; vy /= vl; coh[k] = diff / tr; } else { vx = 1; vy = 0; }
    dirX[k] = vx; dirY[k] = vy;
  }

  const nb = [0, 0, 0, 0], wt = [0, 0, 0, 0];
  for (let Y = 0; Y < h * 2; Y++) {
    const y = Y >> 1, sy = (Y + 0.5) / 2 - 0.5, by = Y & 1 ? y : y - 1;
    for (let X = 0; X < W; X++) {
      const x = X >> 1;
      if (flat[(y >> 2) * tw + (x >> 2)]) continue;
      const sx = (X + 0.5) / 2 - 0.5, bx = X & 1 ? x : x - 1;
      const c = y * w + x, nx = dirX[c], ny = dirY[c], ch = coh[c];
      const pc = part ? part[c] : 0;
      const ncx = nrm ? nrm[c * 4] / 127.5 - 1 : 0, ncy = nrm ? nrm[c * 4 + 1] / 127.5 - 1 : 0, ncz = nrm ? nrm[c * 4 + 2] / 127.5 - 1 : 0;
      const ncl = nrm ? Math.sqrt(ncx * ncx + ncy * ncy + ncz * ncz) : 0;
      let ws = 0, wa = 0;
      for (let i = 0; i < 4; i++) {
        const px = bx + (i & 1), py = by + (i >> 1), k = cy(py) * w + cx(px);
        nb[i] = k;
        if (part && part[k] !== pc) { wt[i] = 0; continue; }
        const dx = px - sx, dy = py - sy, across = dx * nx + dy * ny, along2 = dx * dx + dy * dy - across * across;
        let wk = 1 / (0.0625 + along2 + (1 + 15 * ch) * across * across);
        let g = (L[k] - L[c]) / 255;
        if (B) { const gb = (B[k] - B[c]) / 255; if (gb * gb > g * g) g = gb; }
        wk /= 1 + 16 * ch * g * g;
        if (nrm && ncl > 1e-9) {
          const qx = nrm[k * 4] / 127.5 - 1, qy = nrm[k * 4 + 1] / 127.5 - 1, qz = nrm[k * 4 + 2] / 127.5 - 1;
          const ql = Math.sqrt(qx * qx + qy * qy + qz * qz);
          const dot = ql > 1e-9 ? (ncx * qx + ncy * qy + ncz * qz) / (ncl * ql) : 1;
          wk *= dot > 0 ? dot * dot : 0;
        }
        wt[i] = wk;
        ws += wk;
        wa += wk * rgba[k * 4 + 3];
      }
      if (!(ws > 0)) { for (let i = 0; i < 4; i++) wt[i] = nb[i] === c ? 1 : 0; ws = 1; wa = rgba[c * 4 + 3]; }
      const o = (Y * W + X) * 4;
      for (let ch4 = 0; ch4 < 4; ch4++) {
        // Colour is alpha-weighted so transparent texels never darken an ink edge; alpha itself is a plain blend.
        const useA = ch4 < 3 && wa > 0;
        let acc = 0, lo = 255, hi = 0;
        for (let i = 0; i < 4; i++) {
          const v = rgba[nb[i] * 4 + ch4];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
          acc += (useA ? wt[i] * rgba[nb[i] * 4 + 3] : wt[i]) * v;
        }
        const v = Math.round(acc / (useA ? wa : ws));
        out[o + ch4] = v < lo ? lo : v > hi ? hi : v;
      }
    }
  }
  return out;
}

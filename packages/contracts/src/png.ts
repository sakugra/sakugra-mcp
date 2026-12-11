/**
 * Canonical chunk-stripped PNG I/O. The encoder writes exactly IHDR + one IDAT + IEND
 * (8-bit RGBA, filter 0 on every row, deterministic zlib) with no ancillary chunks,
 * timestamps or gamma, so equal pixels always give equal bytes. Zero Canvas/WebGL.
 */
import { zlibDeflate, zlibInflate } from './zlib.ts';

const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TABLE[n] = c >>> 0;
}

export function crc32(data: Uint8Array, start = 0, end = data.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ data[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

const SIG = [137, 80, 78, 71, 13, 10, 26, 10];

function chunk(type: string, body: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + body.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, body.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(body, 8);
  dv.setUint32(8 + body.length, crc32(out, 4, 8 + body.length));
  return out;
}

export interface Image {
  width: number;
  height: number;
  /** RGBA8, row-major, top-left origin. */
  rgba: Uint8Array;
}

export function encodePng(width: number, height: number, rgba: Uint8Array): Uint8Array {
  if (width <= 0 || height <= 0 || rgba.length !== width * height * 4) throw new Error('encodePng: size mismatch');
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y++) raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const parts = [Uint8Array.from(SIG), chunk('IHDR', ihdr), chunk('IDAT', zlibDeflate(raw)), chunk('IEND', new Uint8Array(0))];
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/** Decode a non-interlaced 8-bit PNG (grey, grey+alpha, RGB, RGBA or indexed) to RGBA8. */
export function decodePng(data: Uint8Array, maxPixels = Infinity): Image {
  for (let i = 0; i < 8; i++) if (data[i] !== SIG[i]) throw new Error('decodePng: bad signature');
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let pos = 8;
  let width = 0;
  let height = 0;
  let depth = 0;
  let ctype = 0;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let seenEnd = false;
  while (pos + 12 <= data.length && !seenEnd) {
    const len = dv.getUint32(pos);
    const type = String.fromCharCode(data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]);
    const body = data.subarray(pos + 8, pos + 8 + len);
    if (pos + 12 + len > data.length) throw new Error('decodePng: truncated chunk');
    if (crc32(data, pos + 4, pos + 8 + len) !== dv.getUint32(pos + 8 + len)) throw new Error(`decodePng: bad CRC in ${type}`);
    if (type === 'IHDR') {
      if (pos !== 8 || len !== 13) throw new Error('decodePng: invalid IHDR');
      width = dv.getUint32(pos + 8);
      height = dv.getUint32(pos + 12);
      depth = body[8];
      ctype = body[9];
      if (body[12] !== 0) throw new Error('decodePng: interlaced PNG not supported');
    } else if (type === 'PLTE') plte = body;
    else if (type === 'tRNS') trns = body;
    else if (type === 'IDAT') idat.push(body);
    else if (type === 'IEND') seenEnd = true;
    pos += 12 + len;
  }
  if (!width || !height) throw new Error('decodePng: missing IHDR');
  if (!Number.isSafeInteger(width * height) || width * height > maxPixels) throw new Error('decodePng: pixel limit exceeded');
  if (depth !== 8) throw new Error(`decodePng: bit depth ${depth} not supported`);
  const channels = ctype === 0 ? 1 : ctype === 2 ? 3 : ctype === 3 ? 1 : ctype === 4 ? 2 : ctype === 6 ? 4 : 0;
  if (!channels) throw new Error(`decodePng: colour type ${ctype} not supported`);
  let total = 0;
  for (const p of idat) total += p.length;
  const z = new Uint8Array(total);
  let o = 0;
  for (const p of idat) {
    z.set(p, o);
    o += p.length;
  }
  const stride = width * channels;
  const raw = zlibInflate(z, (stride + 1) * height);
  if (raw.length !== (stride + 1) * height) throw new Error('decodePng: wrong data size');
  const px = new Uint8Array(stride * height);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    const ro = y * (stride + 1) + 1;
    const wo = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? px[wo + x - channels] : 0;
      const b = y > 0 ? px[wo - stride + x] : 0;
      const c = x >= channels && y > 0 ? px[wo - stride + x - channels] : 0;
      let v = raw[ro + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      } else if (f !== 0) throw new Error('decodePng: bad filter');
      px[wo + x] = v & 255;
    }
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    if (ctype === 6) {
      rgba[i * 4] = px[i * 4];
      rgba[i * 4 + 1] = px[i * 4 + 1];
      rgba[i * 4 + 2] = px[i * 4 + 2];
      rgba[i * 4 + 3] = px[i * 4 + 3];
    } else if (ctype === 2) {
      rgba[i * 4] = px[i * 3];
      rgba[i * 4 + 1] = px[i * 3 + 1];
      rgba[i * 4 + 2] = px[i * 3 + 2];
      rgba[i * 4 + 3] = 255;
    } else if (ctype === 0) {
      rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = px[i];
      rgba[i * 4 + 3] = 255;
    } else if (ctype === 4) {
      rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = px[i * 2];
      rgba[i * 4 + 3] = px[i * 2 + 1];
    } else {
      if (!plte) throw new Error('decodePng: missing PLTE');
      const k = px[i];
      rgba[i * 4] = plte[k * 3];
      rgba[i * 4 + 1] = plte[k * 3 + 1];
      rgba[i * 4 + 2] = plte[k * 3 + 2];
      rgba[i * 4 + 3] = trns && k < trns.length ? trns[k] : 255;
    }
  }
  return { width, height, rgba };
}

/** Names of the chunks in a PNG, in file order (used by the chunk-stripped conformance test). */
export function pngChunkNames(data: Uint8Array): string[] {
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const names: string[] = [];
  let pos = 8;
  while (pos + 12 <= data.length) {
    const len = dv.getUint32(pos);
    names.push(String.fromCharCode(data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]));
    pos += 12 + len;
  }
  return names;
}

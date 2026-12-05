/**
 * Deterministic GIF89a encoder: one global colour table, NETSCAPE2.0 loop block,
 * per-frame delay, optional transparent index (frames then use disposal 2), LZW with
 * a fixed dictionary policy. No comment or application chunks beyond the loop block.
 */

export interface GifFrame {
  /** width*height palette indices. */
  indices: Uint8Array;
  /** Frame delay in centiseconds. */
  delay_cs: number;
}

export interface GifOptions {
  transparentIndex?: number;
  /** 0 = loop forever (default). */
  loop?: number;
}

function lzw(indices: Uint8Array, minCode: number): Uint8Array {
  const out: number[] = [];
  let acc = 0;
  let nb = 0;
  const clear = 1 << minCode;
  const eoi = clear + 1;
  let next = eoi + 1;
  let size = minCode + 1;
  const emit = (code: number): void => {
    acc |= code << nb;
    nb += size;
    while (nb >= 8) {
      out.push(acc & 255);
      acc >>>= 8;
      nb -= 8;
    }
  };
  const dict = new Map<number, number>();
  emit(clear);
  if (indices.length > 0) {
    let cur = indices[0];
    for (let i = 1; i < indices.length; i++) {
      const px = indices[i];
      const key = (cur << 8) | px;
      const hit = dict.get(key);
      if (hit !== undefined) {
        cur = hit;
        continue;
      }
      emit(cur);
      if (next < 4096) {
        dict.set(key, next);
        if (next === 1 << size && size < 12) size++;
        next++;
      } else {
        emit(clear);
        dict.clear();
        next = eoi + 1;
        size = minCode + 1;
      }
      cur = px;
    }
    emit(cur);
    if (next === 1 << size && size < 12) size++;
  }
  emit(eoi);
  if (nb > 0) out.push(acc & 255);
  return Uint8Array.from(out);
}

/** `palette` is RGB triples (1..256 colours). */
export function encodeGif(width: number, height: number, palette: Uint8Array, frames: GifFrame[], opts: GifOptions = {}): Uint8Array {
  const nColors = palette.length / 3;
  if (nColors < 1 || nColors > 256 || Math.floor(nColors) !== nColors) throw new Error('encodeGif: bad palette');
  if (frames.length === 0) throw new Error('encodeGif: no frames');
  let bitsPer = 1;
  while (1 << bitsPer < nColors) bitsPer++;
  const tableSize = 1 << bitsPer;
  const minCode = Math.max(2, bitsPer);
  const out: number[] = [];
  const u16 = (v: number): void => {
    out.push(v & 255, (v >> 8) & 255);
  };
  for (const c of 'GIF89a') out.push(c.charCodeAt(0));
  u16(width);
  u16(height);
  out.push(0x80 | ((bitsPer - 1) << 4) | (bitsPer - 1), 0, 0);
  for (let i = 0; i < tableSize * 3; i++) out.push(i < palette.length ? palette[i] : 0);
  out.push(0x21, 0xff, 11);
  for (const c of 'NETSCAPE2.0') out.push(c.charCodeAt(0));
  out.push(3, 1);
  u16(opts.loop ?? 0);
  out.push(0);
  const transparent = opts.transparentIndex;
  for (const f of frames) {
    if (f.indices.length !== width * height) throw new Error('encodeGif: frame size mismatch');
    out.push(0x21, 0xf9, 4, transparent === undefined ? 0x04 : 0x09);
    u16(f.delay_cs);
    out.push(transparent ?? 0, 0);
    out.push(0x2c);
    u16(0);
    u16(0);
    u16(width);
    u16(height);
    out.push(0);
    out.push(minCode);
    const data = lzw(f.indices, minCode);
    for (let i = 0; i < data.length; i += 255) {
      const n = Math.min(255, data.length - i);
      out.push(n);
      for (let k = 0; k < n; k++) out.push(data[i + k]);
    }
    out.push(0);
  }
  out.push(0x3b);
  return Uint8Array.from(out);
}

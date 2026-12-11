/**
 * Deterministic pure-TS zlib: a fixed-Huffman LZ77 deflate (one block, greedy matcher
 * with a bounded hash chain) and a full inflate (stored, fixed and dynamic blocks).
 * The encoder has no tunables, so the same input always gives the same bytes.
 */

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

class BitWriter {
  buf: Uint8Array;
  pos = 0;
  private acc = 0;
  private n = 0;
  constructor(cap: number) {
    this.buf = new Uint8Array(cap);
  }
  private byte(b: number): void {
    if (this.pos >= this.buf.length) {
      const nb = new Uint8Array(this.buf.length * 2 + 64);
      nb.set(this.buf);
      this.buf = nb;
    }
    this.buf[this.pos++] = b;
  }
  /** Write `count` bits, least-significant first. */
  bits(value: number, count: number): void {
    this.acc |= value << this.n;
    this.n += count;
    while (this.n >= 8) {
      this.byte(this.acc & 255);
      this.acc >>>= 8;
      this.n -= 8;
    }
  }
  /** Write a Huffman code (most-significant bit first). */
  code(code: number, count: number): void {
    let r = 0;
    for (let i = 0; i < count; i++) r |= ((code >>> i) & 1) << (count - 1 - i);
    this.bits(r, count);
  }
  finish(): Uint8Array {
    if (this.n > 0) this.byte(this.acc & 255);
    this.acc = 0;
    this.n = 0;
    return this.buf.subarray(0, this.pos);
  }
}

function fixedLit(w: BitWriter, sym: number): void {
  if (sym < 144) w.code(0x30 + sym, 8);
  else if (sym < 256) w.code(0x190 + (sym - 144), 9);
  else if (sym < 280) w.code(sym - 256, 7);
  else w.code(0xc0 + (sym - 280), 8);
}

function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; ) {
    const end = Math.min(i + 3800, data.length);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const HASH_BITS = 15;
const MAX_CHAIN = 48;

/** zlib-wrapped deflate stream (CMF/FLG 0x78 0x01, one fixed-Huffman block, Adler-32). */
export function zlibDeflate(data: Uint8Array): Uint8Array {
  const n = data.length;
  const w = new BitWriter((n >> 1) + 64);
  w.bits(0x78, 8);
  w.bits(0x01, 8);
  w.bits(1, 1); // BFINAL
  w.bits(1, 2); // BTYPE = fixed
  const head = new Int32Array(1 << HASH_BITS).fill(-1);
  const prev = new Int32Array(n);
  const hash = (i: number): number => ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & ((1 << HASH_BITS) - 1);
  let i = 0;
  while (i < n) {
    let bestLen = 0;
    let bestDist = 0;
    if (i + 2 < n) {
      const h = hash(i);
      let cand = head[h];
      let chain = 0;
      const maxLen = Math.min(258, n - i);
      while (cand >= 0 && i - cand <= 32768 && chain < MAX_CHAIN) {
        let l = 0;
        while (l < maxLen && data[cand + l] === data[i + l]) l++;
        if (l > bestLen) {
          bestLen = l;
          bestDist = i - cand;
          if (l === maxLen) break;
        }
        cand = prev[cand];
        chain++;
      }
    }
    if (bestLen >= 3) {
      let lc = 28;
      while (LEN_BASE[lc] > bestLen) lc--;
      fixedLit(w, 257 + lc);
      if (LEN_EXTRA[lc] > 0) w.bits(bestLen - LEN_BASE[lc], LEN_EXTRA[lc]);
      let dc = 29;
      while (DIST_BASE[dc] > bestDist) dc--;
      w.code(dc, 5);
      if (DIST_EXTRA[dc] > 0) w.bits(bestDist - DIST_BASE[dc], DIST_EXTRA[dc]);
      const end = i + bestLen;
      for (; i < end; i++) {
        if (i + 2 < n) {
          const h = hash(i);
          prev[i] = head[h];
          head[h] = i;
        }
      }
    } else {
      fixedLit(w, data[i]);
      if (i + 2 < n) {
        const h = hash(i);
        prev[i] = head[h];
        head[h] = i;
      }
      i++;
    }
  }
  fixedLit(w, 256);
  const body = w.finish();
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  const ad = adler32(data);
  out[body.length] = ad >>> 24;
  out[body.length + 1] = (ad >>> 16) & 255;
  out[body.length + 2] = (ad >>> 8) & 255;
  out[body.length + 3] = ad & 255;
  return out;
}

interface Huff {
  count: Uint16Array;
  symbol: Uint16Array;
}

function buildHuff(lengths: ArrayLike<number>, n: number): Huff {
  const count = new Uint16Array(16);
  const symbol = new Uint16Array(n);
  for (let i = 0; i < n; i++) count[lengths[i]]++;
  count[0] = 0;
  const offs = new Uint16Array(16);
  for (let i = 1; i < 16; i++) offs[i] = offs[i - 1] + count[i - 1];
  for (let i = 0; i < n; i++) if (lengths[i] !== 0) symbol[offs[lengths[i]]++] = i;
  return { count, symbol };
}

/** Inflate a zlib-wrapped stream. Throws on malformed input or Adler-32 mismatch. */
export function zlibInflate(src: Uint8Array, maxOutputBytes = Infinity): Uint8Array {
  if (src.length < 6 || (src[0] & 15) !== 8 || ((src[0] << 8) | src[1]) % 31 !== 0 || (src[1] & 32) !== 0) throw new Error('zlib: bad header');
  let pos = 2;
  let acc = 0;
  let nb = 0;
  let out = new Uint8Array(Math.min(maxOutputBytes, Math.max(1024, src.length * 4)));
  let op = 0;
  const need = (extra: number): void => {
    if (op + extra > maxOutputBytes) throw new Error('zlib: output exceeds size limit');
    if (op + extra > out.length) {
      const no = new Uint8Array(Math.min(maxOutputBytes, Math.max(out.length * 2, op + extra)));
      no.set(out.subarray(0, op));
      out = no;
    }
  };
  const bits = (count: number): number => {
    while (nb < count) {
      if (pos >= src.length) throw new Error('zlib: truncated');
      acc |= src[pos++] << nb;
      nb += 8;
    }
    const v = acc & ((1 << count) - 1);
    acc >>>= count;
    nb -= count;
    return v;
  };
  const decode = (h: Huff): number => {
    let code = 0;
    let first = 0;
    let index = 0;
    for (let len = 1; len < 16; len++) {
      code |= bits(1);
      const c = h.count[len];
      if (code - c < first) return h.symbol[index + (code - first)];
      index += c;
      first += c;
      first <<= 1;
      code <<= 1;
    }
    throw new Error('zlib: bad code');
  };
  const fixedLen = new Uint8Array(288);
  for (let i = 0; i < 288; i++) fixedLen[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  const fixedLit = buildHuff(fixedLen, 288);
  const fixedDist = buildHuff(new Uint8Array(30).fill(5), 30);
  const ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  let last = 0;
  while (!last) {
    last = bits(1);
    const type = bits(2);
    if (type === 0) {
      acc = 0;
      nb = 0;
      if (pos + 4 > src.length) throw new Error('zlib: truncated');
      const len = src[pos] | (src[pos + 1] << 8);
      const nlen = src[pos + 2] | (src[pos + 3] << 8);
      if ((len ^ 0xffff) !== nlen) throw new Error('zlib: bad stored block');
      pos += 4;
      if (pos + len > src.length) throw new Error('zlib: truncated');
      need(len);
      out.set(src.subarray(pos, pos + len), op);
      op += len;
      pos += len;
      continue;
    }
    let lit: Huff;
    let dist: Huff;
    if (type === 1) {
      lit = fixedLit;
      dist = fixedDist;
    } else if (type === 2) {
      const nlen = bits(5) + 257;
      const ndist = bits(5) + 1;
      const ncode = bits(4) + 4;
      const cl = new Uint8Array(19);
      for (let i = 0; i < ncode; i++) cl[ORDER[i]] = bits(3);
      const clh = buildHuff(cl, 19);
      const lens = new Uint8Array(nlen + ndist);
      for (let i = 0; i < nlen + ndist; ) {
        const sym = decode(clh);
        if (sym < 16) {
          lens[i++] = sym;
        } else {
          let rep = 0;
          let val = 0;
          if (sym === 16) {
            if (i === 0) throw new Error('zlib: bad repeat');
            val = lens[i - 1];
            rep = 3 + bits(2);
          } else if (sym === 17) {
            rep = 3 + bits(3);
          } else {
            rep = 11 + bits(7);
          }
          if (i + rep > nlen + ndist) throw new Error('zlib: bad lengths');
          while (rep--) lens[i++] = val;
        }
      }
      lit = buildHuff(lens.subarray(0, nlen), nlen);
      dist = buildHuff(lens.subarray(nlen), ndist);
    } else {
      throw new Error('zlib: bad block type');
    }
    for (;;) {
      const sym = decode(lit);
      if (sym < 256) {
        need(1);
        out[op++] = sym;
      } else if (sym === 256) {
        break;
      } else {
        const lc = sym - 257;
        if (lc >= 29) throw new Error('zlib: bad length');
        const len = LEN_BASE[lc] + bits(LEN_EXTRA[lc]);
        const dc = decode(dist);
        if (dc >= 30) throw new Error('zlib: bad distance');
        const d = DIST_BASE[dc] + bits(DIST_EXTRA[dc]);
        if (d > op) throw new Error('zlib: distance too far');
        need(len);
        for (let k = 0; k < len; k++) {
          out[op] = out[op - d];
          op++;
        }
      }
    }
  }
  const res = out.slice(0, op);
  acc = 0;
  nb = 0;
  if (pos + 4 > src.length) throw new Error('zlib: missing adler32');
  const want = ((src[pos] << 24) | (src[pos + 1] << 16) | (src[pos + 2] << 8) | src[pos + 3]) >>> 0;
  if (adler32(res) !== want) throw new Error('zlib: adler32 mismatch');
  return res;
}

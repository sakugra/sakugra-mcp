/**
 * Async WebGL2 `PIXEL_PACK_BUFFER` + `fenceSync` Ring-Buffer Readback Controller (`pboReadback.ts`).
 *
 * Eliminates pipeline stalls during 60fps off-screen streaming by rotating 2-3 PBO staging slots
 * with GPU fence synchronization, while falling back cleanly to synchronous `readPixels` when
 * running against headless or minimal mock WebGL2 contexts.
 *
 * Pure TypeScript, zero Node imports, MIT open-core safe.
 */

const GL_PIXEL_PACK_BUFFER = 0x88eb;
const GL_STREAM_READ = 0x88e1;
const GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117;
const GL_SYNC_FLUSH_COMMANDS_BIT = 0x00000001;
const GL_ALREADY_SIGNALED = 0x911a;
const GL_CONDITION_SATISFIED = 0x911c;
const GL_WAIT_FAILED = 0x911d;
const GL_RGBA = 0x1908;
const GL_UNSIGNED_BYTE = 0x1401;

export type PboReadbackMode = 'pbo_async' | 'sync_fallback';

export interface PboReadbackOptions {
  /** Number of staging PBO slots in the ring buffer (`2` or `3`, default `3`). */
  readonly slots?: 2 | 3;
  /** Flip WebGL bottom-up rows in place to top-down RGBA8 order (default `true`). */
  readonly flipY?: boolean;
}

export interface PboReadbackFrame {
  readonly frameIndex: number;
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
  readonly mode: PboReadbackMode;
}

interface PboRingSlot {
  pbo: WebGLBuffer;
  sync: WebGLSync | null;
  frameIndex: number;
  pending: boolean;
}

export function flipReadbackRowsInPlace(rgba: Uint8Array, width: number, height: number): void {
  const rowBytes = width * 4;
  const tmp = new Uint8Array(rowBytes);
  for (let y = 0; y < (height >> 1); y++) {
    const top = y * rowBytes;
    const bot = (height - 1 - y) * rowBytes;
    tmp.set(rgba.subarray(top, top + rowBytes));
    rgba.copyWithin(top, bot, bot + rowBytes);
    rgba.set(tmp, bot);
  }
}

/** Detect whether a `WebGL2RenderingContext` supports full async PBO + `fenceSync` readback. */
export function supportsWebgl2PboReadback(gl: WebGL2RenderingContext | null | undefined): boolean {
  if (!gl) return false;
  return (
    typeof gl.createBuffer === 'function' &&
    typeof gl.bindBuffer === 'function' &&
    typeof gl.bufferData === 'function' &&
    typeof gl.getBufferSubData === 'function' &&
    typeof gl.fenceSync === 'function' &&
    typeof gl.clientWaitSync === 'function' &&
    typeof gl.deleteSync === 'function' &&
    typeof gl.readPixels === 'function'
  );
}

export class PboAsyncReadbackRing {
  readonly slotCount: 2 | 3;
  readonly flipY: boolean;
  readonly asyncSupported: boolean;
  private readonly gl: WebGL2RenderingContext | null;
  private slots: PboRingSlot[] = [];
  private allocWidth = 0;
  private allocHeight = 0;
  private cursor = 0;
  private submittedFrames = 0;

  constructor(gl: WebGL2RenderingContext | null | undefined, opts: PboReadbackOptions = {}) {
    this.gl = gl ?? null;
    this.slotCount = opts.slots === 2 ? 2 : 3;
    this.flipY = opts.flipY !== false;
    this.asyncSupported = supportsWebgl2PboReadback(this.gl);
  }

  get pendingCount(): number {
    let n = 0;
    for (const s of this.slots) if (s.pending) n++;
    return n;
  }

  /**
   * Submit an asynchronous PBO readback for the currently bound `READ_FRAMEBUFFER`.
   *  - In `pbo_async` mode: returns the oldest completed frame once the ring is full (`null` during initial warmup).
   *  - In `sync_fallback` mode: reads immediately via `gl.readPixels` and returns the frame synchronously.
   */
  enqueueReadback(width: number, height: number): PboReadbackFrame | null {
    if (!(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0)) {
      throw new Error(`PboAsyncReadbackRing.enqueueReadback: invalid size ${width}x${height}`);
    }
    if (!this.gl) {
      return {
        frameIndex: this.submittedFrames++,
        width,
        height,
        rgba: new Uint8Array(width * height * 4),
        mode: 'sync_fallback',
      };
    }

    if (!this.asyncSupported) {
      return this.readSyncFallback(this.gl, width, height, this.submittedFrames++);
    }

    this.ensureSlots(this.gl, width, height);
    const slot = this.slots[this.cursor];
    let harvested: PboReadbackFrame | null = null;
    if (slot.pending) {
      harvested = this.harvestSlot(this.gl, slot, width, height);
    }

    const packTarget = this.gl.PIXEL_PACK_BUFFER ?? GL_PIXEL_PACK_BUFFER;
    const rgbaFmt = this.gl.RGBA ?? GL_RGBA;
    const ubyteType = this.gl.UNSIGNED_BYTE ?? GL_UNSIGNED_BYTE;
    const syncCond = this.gl.SYNC_GPU_COMMANDS_COMPLETE ?? GL_SYNC_GPU_COMMANDS_COMPLETE;

    this.gl.bindBuffer(packTarget, slot.pbo);
    this.gl.readPixels(0, 0, width, height, rgbaFmt, ubyteType, 0);
    this.gl.bindBuffer(packTarget, null);

    const sync = this.gl.fenceSync(syncCond, 0);
    if (!sync) {
      return this.readSyncFallback(this.gl, width, height, this.submittedFrames++);
    }

    slot.sync = sync;
    slot.frameIndex = this.submittedFrames++;
    slot.pending = true;
    this.cursor = (this.cursor + 1) % this.slotCount;
    return harvested;
  }

  /**
   * Read the current framebuffer immediately (uses PBO staging + fence wait when supported,
   * else direct synchronous `readPixels`).
   */
  readImmediate(width: number, height: number): PboReadbackFrame {
    if (!this.gl || !this.asyncSupported) {
      if (!this.gl) {
        return {
          frameIndex: this.submittedFrames++,
          width,
          height,
          rgba: new Uint8Array(width * height * 4),
          mode: 'sync_fallback',
        };
      }
      return this.readSyncFallback(this.gl, width, height, this.submittedFrames++);
    }
    this.ensureSlots(this.gl, width, height);
    const slot = this.slots[this.cursor];
    if (slot.pending) {
      // Drain any prior pending frame on this slot so resources never leak.
      this.harvestSlot(this.gl, slot, width, height);
    }
    const packTarget = this.gl.PIXEL_PACK_BUFFER ?? GL_PIXEL_PACK_BUFFER;
    const rgbaFmt = this.gl.RGBA ?? GL_RGBA;
    const ubyteType = this.gl.UNSIGNED_BYTE ?? GL_UNSIGNED_BYTE;
    const syncCond = this.gl.SYNC_GPU_COMMANDS_COMPLETE ?? GL_SYNC_GPU_COMMANDS_COMPLETE;

    this.gl.bindBuffer(packTarget, slot.pbo);
    this.gl.readPixels(0, 0, width, height, rgbaFmt, ubyteType, 0);
    this.gl.bindBuffer(packTarget, null);

    const sync = this.gl.fenceSync(syncCond, 0);
    if (!sync) {
      return this.readSyncFallback(this.gl, width, height, this.submittedFrames++);
    }
    slot.sync = sync;
    slot.frameIndex = this.submittedFrames++;
    slot.pending = true;
    this.cursor = (this.cursor + 1) % this.slotCount;
    return this.harvestSlot(this.gl, slot, width, height);
  }

  /** Drain all pending in-flight PBO frames in ascending `frameIndex` order at end of stream. */
  flushAll(): PboReadbackFrame[] {
    if (!this.gl || !this.asyncSupported || this.slots.length === 0) return [];
    const pendingSlots = this.slots.filter((s) => s.pending).sort((a, b) => a.frameIndex - b.frameIndex);
    const out: PboReadbackFrame[] = [];
    for (const slot of pendingSlots) {
      out.push(this.harvestSlot(this.gl, slot, this.allocWidth, this.allocHeight));
    }
    return out;
  }

  dispose(): void {
    if (!this.gl) return;
    for (const slot of this.slots) {
      if (slot.sync) this.gl.deleteSync(slot.sync);
      this.gl.deleteBuffer(slot.pbo);
    }
    this.slots = [];
    this.allocWidth = 0;
    this.allocHeight = 0;
    this.cursor = 0;
  }

  private readSyncFallback(gl: WebGL2RenderingContext, width: number, height: number, frameIndex: number): PboReadbackFrame {
    const rgba = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA ?? GL_RGBA, gl.UNSIGNED_BYTE ?? GL_UNSIGNED_BYTE, rgba);
    if (this.flipY) flipReadbackRowsInPlace(rgba, width, height);
    return { frameIndex, width, height, rgba, mode: 'sync_fallback' };
  }

  private ensureSlots(gl: WebGL2RenderingContext, width: number, height: number): void {
    if (this.slots.length === this.slotCount && this.allocWidth === width && this.allocHeight === height) {
      return;
    }
    this.dispose();
    const packTarget = gl.PIXEL_PACK_BUFFER ?? GL_PIXEL_PACK_BUFFER;
    const streamRead = gl.STREAM_READ ?? GL_STREAM_READ;
    const byteLength = width * height * 4;
    for (let i = 0; i < this.slotCount; i++) {
      const pbo = gl.createBuffer()!;
      gl.bindBuffer(packTarget, pbo);
      gl.bufferData(packTarget, byteLength, streamRead);
      this.slots.push({ pbo, sync: null, frameIndex: -1, pending: false });
    }
    gl.bindBuffer(packTarget, null);
    this.allocWidth = width;
    this.allocHeight = height;
    this.cursor = 0;
  }

  private harvestSlot(gl: WebGL2RenderingContext, slot: PboRingSlot, width: number, height: number): PboReadbackFrame {
    const flushBit = gl.SYNC_FLUSH_COMMANDS_BIT ?? GL_SYNC_FLUSH_COMMANDS_BIT;
    const okA = gl.ALREADY_SIGNALED ?? GL_ALREADY_SIGNALED;
    const okB = gl.CONDITION_SATISFIED ?? GL_CONDITION_SATISFIED;
    const failed = gl.WAIT_FAILED ?? GL_WAIT_FAILED;
    if (slot.sync) {
      let guard = 0;
      while (guard++ < 64) {
        const status = gl.clientWaitSync(slot.sync, flushBit, 1_000_000);
        if (status === okA || status === okB || status === failed) break;
      }
      gl.deleteSync(slot.sync);
      slot.sync = null;
    }
    const packTarget = gl.PIXEL_PACK_BUFFER ?? GL_PIXEL_PACK_BUFFER;
    const rgba = new Uint8Array(width * height * 4);
    gl.bindBuffer(packTarget, slot.pbo);
    gl.getBufferSubData(packTarget, 0, rgba);
    gl.bindBuffer(packTarget, null);
    if (this.flipY) flipReadbackRowsInPlace(rgba, width, height);
    const frameIndex = slot.frameIndex;
    slot.pending = false;
    return { frameIndex, width, height, rgba, mode: 'pbo_async' };
  }
}

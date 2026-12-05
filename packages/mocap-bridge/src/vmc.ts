/**
 * Live motion over the network: OSC 1.0 packet decoding and the VMC (Virtual Motion
 * Capture) message set on top of it. Nothing here opens a socket: the studio hands in the
 * bytes of each UDP datagram and gets poses back, so the same code runs in Node and in a
 * browser worker.
 *
 * Two uses:
 *   - `VmcLive`: the newest pose, smoothed with the 1-Euro filter. PREVIEW ONLY. The
 *     1-Euro filter lags by design and must never feed an export.
 *   - `VmcRecorder`: every received frame, unfiltered, turned into a `LandmarkTrack` so a
 *     recording goes through the same offline stages as any other capture.
 *
 * VMC speaks Unity's left-handed axes (x right, y up, z forward). The pipeline is
 * right-handed with +X the character's left, so positions map (x, y, z) -> (-x, y, z) and
 * rotations (x, y, z, w) -> (x, -y, -z, w).
 */
import { qHemisphere, qMul, qNormalize, qRotate, type Quat, type Vec3 } from '@sakugra/contracts';
import { OneEuro } from './filter.ts';
import { LM, N_POSE, type LandmarkTrack } from './landmarks.ts';
import { trackFrom3D, type LandmarkPoints } from './parsers.ts';

// ------------------------------------------------------------------------- OSC

export type OscArg = number | string | boolean | null | Uint8Array | bigint;

export interface OscMessage {
  address: string;
  /** The type tag string without its leading comma. */
  types: string;
  args: OscArg[];
  /** Time tag of the enclosing bundle, seconds since 1900 (null outside a bundle or for "immediately"). */
  time_s: number | null;
}

const pad4 = (n: number): number => (n + 3) & ~3;

function readString(b: Uint8Array, at: number): { s: string; next: number } {
  let end = at;
  while (end < b.length && b[end] !== 0) end++;
  if (end >= b.length) throw new Error('osc: a string runs off the end of the packet');
  let s = '';
  for (let i = at; i < end; i++) s += String.fromCharCode(b[i]);
  return { s, next: at + pad4(end - at + 1) };
}

/**
 * Decode one OSC packet (a message, or a bundle of messages and bundles) into a flat list
 * of messages in packet order. Throws on a packet that is cut short or malformed.
 */
export function decodeOsc(packet: Uint8Array, time_s: number | null = null, depth = 0): OscMessage[] {
  if (depth > 8) throw new Error('osc: bundles are nested too deep');
  if (packet.length === 0 || packet.length % 4 !== 0) throw new Error(`osc: a packet must be a non-zero multiple of 4 bytes, got ${packet.length}`);
  const view = new DataView(packet.buffer, packet.byteOffset, packet.byteLength);
  if (packet[0] === 0x23) {
    const head = readString(packet, 0);
    if (head.s !== '#bundle') throw new Error(`osc: unknown bundle tag ${head.s}`);
    if (packet.length < 16) throw new Error('osc: the bundle has no time tag');
    const secs = view.getUint32(8), frac = view.getUint32(12);
    const t = secs === 0 && frac <= 1 ? null : secs + frac / 4294967296;
    const out: OscMessage[] = [];
    let at = 16;
    while (at < packet.length) {
      if (at + 4 > packet.length) throw new Error('osc: the bundle is cut short');
      const size = view.getInt32(at);
      at += 4;
      if (size <= 0 || at + size > packet.length) throw new Error(`osc: a bundle element of ${size} bytes does not fit`);
      for (const m of decodeOsc(packet.subarray(at, at + size), t, depth + 1)) out.push(m);
      at += size;
    }
    return out;
  }
  if (packet[0] !== 0x2f) throw new Error('osc: an address must start with /');
  const addr = readString(packet, 0);
  if (addr.next >= packet.length) return [{ address: addr.s, types: '', args: [], time_s }];
  const tags = readString(packet, addr.next);
  if (tags.s[0] !== ',') throw new Error('osc: the type tag string must start with a comma');
  let at = tags.next;
  const args: OscArg[] = [];
  const need = (n: number): void => {
    if (at + n > packet.length) throw new Error(`osc: ${addr.s} is cut short`);
  };
  for (const t of tags.s.slice(1)) {
    switch (t) {
      case 'i':
        need(4);
        args.push(view.getInt32(at));
        at += 4;
        break;
      case 'f':
        need(4);
        args.push(view.getFloat32(at));
        at += 4;
        break;
      case 'd':
        need(8);
        args.push(view.getFloat64(at));
        at += 8;
        break;
      case 'h':
      case 't':
        need(8);
        args.push(view.getBigInt64(at));
        at += 8;
        break;
      case 's':
      case 'S': {
        const s = readString(packet, at);
        args.push(s.s);
        at = s.next;
        break;
      }
      case 'b': {
        need(4);
        const n = view.getInt32(at);
        at += 4;
        if (n < 0) throw new Error('osc: a blob has a negative size');
        need(n);
        args.push(packet.slice(at, at + n));
        at += pad4(n);
        break;
      }
      case 'T':
        args.push(true);
        break;
      case 'F':
        args.push(false);
        break;
      case 'N':
      case 'I':
        args.push(null);
        break;
      default:
        throw new Error(`osc: type tag ${t} is not supported`);
    }
  }
  return [{ address: addr.s, types: tags.s.slice(1), args, time_s }];
}

/** Encode one OSC message (numbers as float32 unless `types` says otherwise). For tests and loopback tools. */
export function encodeOscMessage(address: string, args: (number | string)[], types?: string): Uint8Array {
  const tags = types ?? args.map((a) => (typeof a === 'string' ? 's' : 'f')).join('');
  if (tags.length !== args.length) throw new Error('osc: one type tag per argument');
  const str = (s: string): number[] => {
    const out: number[] = [];
    for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i) & 0x7f);
    do out.push(0);
    while (out.length % 4 !== 0);
    return out;
  };
  const bytes: number[] = [...str(address), ...str(',' + tags)];
  const scratch = new DataView(new ArrayBuffer(4));
  args.forEach((a, i) => {
    if (tags[i] === 's') bytes.push(...str(String(a)));
    else {
      if (tags[i] === 'i') scratch.setInt32(0, a as number);
      else if (tags[i] === 'f') scratch.setFloat32(0, a as number);
      else throw new Error(`osc: cannot encode type ${tags[i]}`);
      for (let k = 0; k < 4; k++) bytes.push(scratch.getUint8(k));
    }
  });
  return Uint8Array.from(bytes);
}

/** Wrap encoded messages in a bundle with the "immediately" time tag. */
export function encodeOscBundle(messages: Uint8Array[]): Uint8Array {
  const total = 16 + messages.reduce((s, m) => s + 4 + m.length, 0);
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  '#bundle'.split('').forEach((c, i) => (out[i] = c.charCodeAt(0)));
  view.setUint32(12, 1);
  let at = 16;
  for (const m of messages) {
    view.setInt32(at, m.length);
    out.set(m, at + 4);
    at += 4 + m.length;
  }
  return out;
}

// ------------------------------------------------------------------------- VMC

export interface VmcTransform {
  /** Parent-relative, pipeline axes (+X character's left, +Y up, +Z forward), metres. */
  pos: Vec3;
  rot: Quat;
}

export interface VmcFrame {
  /** Sender's clock (`/VMC/Ext/T`), seconds; null when the sender did not say. */
  time_s: number | null;
  root: VmcTransform | null;
  /** Unity HumanBodyBones names: Hips, Spine, LeftUpperArm, ... */
  bones: Record<string, VmcTransform>;
  blendshapes: Record<string, number>;
}

const toPipeline = (a: OscArg[], from: number): VmcTransform => {
  const f = (i: number): number => {
    const v = a[from + i];
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error('vmc: a transform needs 7 finite numbers');
    return v;
  };
  return { pos: [-f(0), f(1), f(2)], rot: qNormalize([f(3), -f(4), -f(5), f(6)]) };
};

/**
 * Collects VMC messages into frames. A frame is complete when a new `/VMC/Ext/T` or
 * `/VMC/Ext/OK` arrives after bone data, or when `flush()` is called (once per datagram is
 * what senders mean: one bundle per frame).
 */
export class VmcAssembler {
  private cur: VmcFrame = { time_s: null, root: null, bones: {}, blendshapes: {} };
  private pendingBlend: Record<string, number> = {};
  private dirty = false;
  /** Messages whose address was not a known VMC address. */
  unknown = 0;

  /** Feed one datagram; returns the frame it completed (null if it carried no bone or root data). */
  push(packet: Uint8Array): VmcFrame | null {
    for (const m of decodeOsc(packet)) this.message(m);
    return this.flush();
  }

  message(m: OscMessage): void {
    switch (m.address) {
      case '/VMC/Ext/T':
        if (typeof m.args[0] === 'number') this.cur.time_s = m.args[0];
        break;
      case '/VMC/Ext/Root/Pos':
        if (m.args.length < 8) throw new Error('vmc: Root/Pos needs a name and 7 numbers');
        this.cur.root = toPipeline(m.args, 1);
        this.dirty = true;
        break;
      case '/VMC/Ext/Bone/Pos': {
        if (m.args.length < 8 || typeof m.args[0] !== 'string') throw new Error('vmc: Bone/Pos needs a name and 7 numbers');
        this.cur.bones[m.args[0]] = toPipeline(m.args, 1);
        this.dirty = true;
        break;
      }
      case '/VMC/Ext/Blend/Val':
        if (typeof m.args[0] === 'string' && typeof m.args[1] === 'number') this.pendingBlend[m.args[0]] = m.args[1];
        break;
      case '/VMC/Ext/Blend/Apply':
        this.cur.blendshapes = { ...this.cur.blendshapes, ...this.pendingBlend };
        this.pendingBlend = {};
        break;
      case '/VMC/Ext/OK':
      case '/VMC/Ext/Cam':
      case '/VMC/Ext/Tra/Pos':
      case '/VMC/Ext/Hmd/Pos':
      case '/VMC/Ext/Con/Pos':
        break;
      default:
        this.unknown++;
    }
  }

  flush(): VmcFrame | null {
    if (!this.dirty) return null;
    this.dirty = false;
    const c = this.cur;
    // bones a sender leaves out of a later frame keep their last value, as the protocol intends
    return { time_s: c.time_s, root: c.root, bones: { ...c.bones }, blendshapes: { ...c.blendshapes } };
  }
}

/** Unity humanoid parents (a missing optional bone is skipped up the chain). */
export const VMC_PARENT: Record<string, string | null> = {
  Hips: null,
  Spine: 'Hips', Chest: 'Spine', UpperChest: 'Chest', Neck: 'UpperChest', Head: 'Neck',
  LeftShoulder: 'UpperChest', LeftUpperArm: 'LeftShoulder', LeftLowerArm: 'LeftUpperArm', LeftHand: 'LeftLowerArm',
  RightShoulder: 'UpperChest', RightUpperArm: 'RightShoulder', RightLowerArm: 'RightUpperArm', RightHand: 'RightLowerArm',
  LeftUpperLeg: 'Hips', LeftLowerLeg: 'LeftUpperLeg', LeftFoot: 'LeftLowerLeg', LeftToes: 'LeftFoot',
  RightUpperLeg: 'Hips', RightLowerLeg: 'RightUpperLeg', RightFoot: 'RightLowerLeg', RightToes: 'RightFoot',
};

/** World transforms of the bones a frame carries (pipeline axes). */
export function vmcWorld(frame: VmcFrame): Record<string, VmcTransform> {
  const out: Record<string, VmcTransform> = {};
  const root: VmcTransform = frame.root ?? { pos: [0, 0, 0], rot: [0, 0, 0, 1] };
  const solve = (name: string): VmcTransform | null => {
    if (out[name]) return out[name];
    const local = frame.bones[name];
    if (!local) return null;
    let p = VMC_PARENT[name];
    while (p !== null && p !== undefined && !frame.bones[p]) p = VMC_PARENT[p];
    const parent = p ? solve(p)! : root;
    const r = qRotate(parent.rot, local.pos);
    out[name] = { pos: [parent.pos[0] + r[0], parent.pos[1] + r[1], parent.pos[2] + r[2]], rot: qNormalize(qMul(parent.rot, local.rot)) };
    return out[name];
  };
  for (const name of Object.keys(VMC_PARENT)) solve(name);
  return out;
}

/** The 33 landmark points a VMC frame implies (null where the frame has no such bone). */
export function vmcLandmarkPoints(frame: VmcFrame): LandmarkPoints {
  const w = vmcWorld(frame);
  const pts: LandmarkPoints = new Array<Vec3 | null>(N_POSE).fill(null);
  const at = (b: string): Vec3 | null => (w[b] ? w[b].pos : null);
  for (const [side, S] of [['left', 'Left'], ['right', 'Right']] as const) {
    pts[LM[`${side}_hip`]] = at(`${S}UpperLeg`);
    pts[LM[`${side}_knee`]] = at(`${S}LowerLeg`);
    pts[LM[`${side}_ankle`]] = at(`${S}Foot`);
    pts[LM[`${side}_shoulder`]] = at(`${S}UpperArm`);
    pts[LM[`${side}_elbow`]] = at(`${S}LowerArm`);
    pts[LM[`${side}_wrist`]] = at(`${S}Hand`);
    const toe = at(`${S}Toes`), ankle = at(`${S}Foot`);
    if (toe && ankle) {
      pts[LM[`${side}_foot_index`]] = toe;
      pts[LM[`${side}_heel`]] = [ankle[0] - 0.3 * (toe[0] - ankle[0]), toe[1], ankle[2] - 0.3 * (toe[2] - ankle[2])];
    }
  }
  if (w.Head) {
    const put = (v: Vec3): Vec3 => {
      const r = qRotate(w.Head.rot, v);
      return [w.Head.pos[0] + r[0], w.Head.pos[1] + r[1], w.Head.pos[2] + r[2]];
    };
    pts[LM.nose] = put([0, 0.1, 0.1]);
    pts[LM.left_ear] = put([0.075, 0.11, 0]);
    pts[LM.right_ear] = put([-0.075, 0.11, 0]);
  }
  return pts;
}

/**
 * Records VMC frames with their arrival times for the offline pipeline. No filtering
 * happens here: stage 2 does that, zero-phase, on the whole recording.
 */
export class VmcRecorder {
  private readonly asm = new VmcAssembler();
  readonly frames: VmcFrame[] = [];
  readonly t_s: number[] = [];

  /** `arrival_s` is used when the sender's own clock (`/VMC/Ext/T`) is missing. */
  push(packet: Uint8Array, arrival_s: number): VmcFrame | null {
    const f = this.asm.push(packet);
    if (!f) return null;
    const t = f.time_s ?? arrival_s;
    if (this.t_s.length && t <= this.t_s[this.t_s.length - 1]) return null; // a datagram that arrived out of order
    this.frames.push(f);
    this.t_s.push(t);
    return f;
  }

  /** The recording as a landmark track (front view of the sender's own axes). */
  toLandmarks(): LandmarkTrack {
    if (this.frames.length === 0) throw new Error('vmc: nothing was recorded');
    return trackFrom3D(this.frames.map(vmcLandmarkPoints), this.t_s, 0, 'vmc_osc', `frames=${this.frames.length}`);
  }
}

export interface VmcLiveOptions {
  /** 1-Euro parameters: lower `min_cutoff` is steadier at rest, higher `beta` follows fast moves closer. */
  min_cutoff: number;
  beta: number;
  d_cutoff: number;
}

export const VMC_LIVE_DEFAULTS: VmcLiveOptions = { min_cutoff: 1.4, beta: 0.04, d_cutoff: 1 };

/**
 * The newest pose, smoothed for the live preview. PREVIEW ONLY: the 1-Euro filter is
 * causal and lags, so nothing that comes out of here may be exported; record with
 * `VmcRecorder` and run the offline stages instead.
 */
export class VmcLive {
  readonly preview_only = true;
  private readonly asm = new VmcAssembler();
  private readonly opt: VmcLiveOptions;
  private readonly rotF: Record<string, OneEuro[]> = {};
  private readonly posF: OneEuro[];
  private last: { root: Vec3; bones: Record<string, Quat>; blendshapes: Record<string, number>; t_s: number } | null = null;

  constructor(o: Partial<VmcLiveOptions> = {}) {
    this.opt = { ...VMC_LIVE_DEFAULTS, ...o };
    this.posF = [0, 1, 2].map(() => new OneEuro(this.opt.min_cutoff, this.opt.beta, this.opt.d_cutoff));
  }

  /** Feed one datagram; returns the smoothed pose (parent-relative bone rotations, pipeline axes). */
  push(packet: Uint8Array, arrival_s: number): { root: Vec3; bones: Record<string, Quat>; blendshapes: Record<string, number>; t_s: number } | null {
    const f = this.asm.push(packet);
    if (!f) return this.last;
    const t = f.time_s ?? arrival_s;
    const hips = f.bones.Hips?.pos ?? [0, 0, 0];
    const rp = f.root?.pos ?? [0, 0, 0];
    const root: Vec3 = [0, 1, 2].map((a) => this.posF[a].filter(rp[a] + hips[a], t)) as Vec3;
    const bones: Record<string, Quat> = {};
    for (const name of Object.keys(f.bones)) {
      const prev = this.last?.bones[name];
      const q = prev ? qHemisphere(prev, f.bones[name].rot) : f.bones[name].rot;
      const fs = (this.rotF[name] ??= [0, 1, 2, 3].map(() => new OneEuro(this.opt.min_cutoff, this.opt.beta, this.opt.d_cutoff)));
      bones[name] = qNormalize([fs[0].filter(q[0], t), fs[1].filter(q[1], t), fs[2].filter(q[2], t), fs[3].filter(q[3], t)]);
    }
    this.last = { root, bones, blendshapes: f.blendshapes, t_s: t };
    return this.last;
  }
}

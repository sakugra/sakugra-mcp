/**
 * Inextensible follow-the-leader `ReticulatedChainRig`: a 2D ball-and-socket spine for long
 * swimming bodies (koi, eels, leviathans). The head is dragged along a path; every joint
 * follows its leader at exactly its segment length with the bend between neighbours clamped.
 * Pass A (ribbed joint bellows), Pass B (tail-to-head scale collars), polar veil-fins rooted
 * inside the spine, and Bezier / Verlet barbels and antlers ride on the solved spine.
 * MIT open-core safe (`@sakugra/rig-core`); all trigonometry is contracts detMath.
 */
import { PI, TAU, atan2, cos, pow, sin, smoothstep } from '@sakugra/contracts';

export interface ReticulatedChainConfig {
  readonly jointCount: number;
  /** jointCount - 1 lengths; entry i is the bone from joint i to joint i + 1 (head is joint 0). */
  readonly segmentLengths: readonly number[];
  /** Largest bend between consecutive bones, radians (default 0.28). */
  readonly maxBendRad?: number;
}

/** Lateral travelling S-wave added before the bend clamp. */
export interface ChainWave {
  readonly ampPx: number;
  readonly wavelengthPx: number;
  readonly phase: number;
}

export interface ChainPace {
  readonly swimSpeedPxPerSec: number;
  readonly finBillowRadPerSec: number;
  readonly sWaveLengthPx: number;
  readonly sWaveAmpPx: number;
}

/** Ordinary fish pace; giants divide it by `WHALE_PACE_GIANT_PRESET.slowdown`. */
export const BASE_SWIM_PACE: ChainPace = { swimSpeedPxPerSec: 69, finBillowRadPerSec: 6.21, sWaveLengthPx: 80, sWaveAmpPx: 18 };

/** Whale-pace giant: ~4.6x slower kinematics, ~15 px/s, 1.35 rad/s fin billow, ~370 px S-wave. */
export const WHALE_PACE_GIANT_PRESET: ChainPace & { readonly slowdown: number; readonly maxBendRad: number } = {
  slowdown: 4.6,
  swimSpeedPxPerSec: 15,
  finBillowRadPerSec: 1.35,
  sWaveLengthPx: 370,
  sWaveAmpPx: 18,
  maxBendRad: 0.28,
};

/** The S-wave a pace drives at time `tSec`: it travels backward along the body at swim speed. */
export function paceWave(pace: ChainPace, tSec: number): ChainWave {
  return { ampPx: pace.sWaveAmpPx, wavelengthPx: pace.sWaveLengthPx, phase: (TAU * pace.swimSpeedPxPerSec * tSec) / pace.sWaveLengthPx };
}

const hyp = (x: number, y: number): number => Math.sqrt(x * x + y * y);

function wrapPi(a: number): number {
  while (a > PI) a -= TAU;
  while (a < -PI) a += TAU;
  return a;
}

export class ReticulatedChainRig {
  readonly n: number;
  readonly segLen: Float64Array;
  readonly maxBendRad: number;
  readonly x: Float64Array;
  readonly y: Float64Array;

  constructor(cfg: ReticulatedChainConfig) {
    if (!Number.isInteger(cfg.jointCount) || cfg.jointCount < 2) throw new Error('ReticulatedChainRig needs >= 2 joints');
    if (cfg.segmentLengths.length !== cfg.jointCount - 1) throw new Error(`segmentLengths needs ${cfg.jointCount - 1} entries`);
    if (cfg.segmentLengths.some((l) => !(l > 0))) throw new Error('segment lengths must be > 0');
    this.n = cfg.jointCount;
    this.segLen = Float64Array.from(cfg.segmentLengths);
    this.maxBendRad = cfg.maxBendRad ?? 0.28;
    this.x = new Float64Array(this.n);
    this.y = new Float64Array(this.n);
  }

  /** Arc length from the head to joint i. */
  arcTo(i: number): number {
    let s = 0;
    for (let k = 0; k < i; k++) s += this.segLen[k];
    return s;
  }

  /** Lay the chain straight back from (hx, hy) away from `headingRad`. */
  layStraight(hx: number, hy: number, headingRad: number): void {
    const c = cos(headingRad), s = sin(headingRad);
    for (let i = 0; i < this.n; i++) {
      const d = this.arcTo(i);
      this.x[i] = hx - c * d;
      this.y[i] = hy - s * d;
    }
  }

  /** Move the head to (hx, hy) and let every joint follow its leader (bend clamped, lengths exact). */
  step(hx: number, hy: number, wave?: ChainWave): void {
    const { x, y, n } = this;
    x[0] = hx;
    y[0] = hy;
    const total = this.arcTo(n - 1);
    for (let i = 1; i < n; i++) {
      let dx = x[i] - x[i - 1], dy = y[i] - y[i - 1];
      let d = Math.max(1e-9, hyp(dx, dy));
      if (wave && wave.ampPx !== 0) {
        const tf = this.arcTo(i) / total;
        // Small per-step nudge toward the travelling wave; the tail swings wider than the neck.
        const w = (0.3 + 1.15 * pow(tf, 0.85)) * 0.08 * wave.ampPx * sin((TAU * this.arcTo(i)) / wave.wavelengthPx - wave.phase);
        const nx = -dy / d, ny = dx / d;
        dx += nx * w;
        dy += ny * w;
        d = Math.max(1e-9, hyp(dx, dy));
      }
      if (i >= 2) {
        const pAng = atan2(y[i - 1] - y[i - 2], x[i - 1] - x[i - 2]);
        const diff = wrapPi(atan2(dy, dx) - pAng);
        if (Math.abs(diff) > this.maxBendRad) {
          const a = pAng + (diff > 0 ? this.maxBendRad : -this.maxBendRad);
          dx = cos(a) * d;
          dy = sin(a) * d;
        }
      }
      const sc = this.segLen[i - 1] / d;
      x[i] = x[i - 1] + dx * sc;
      y[i] = y[i - 1] + dy * sc;
    }
  }

  /** Warmup solver: lay the chain straight behind `path(s0)` and swim it to `path(s1)` so frame 0 already trails naturally. */
  warmup(path: (s: number) => readonly [number, number], s0: number, s1: number, steps: number, waveAt?: (s: number) => ChainWave): void {
    const [x0, y0] = path(s0);
    const [xa, ya] = path(s0 + (s1 - s0) * 1e-3);
    this.layStraight(x0, y0, atan2(ya - y0, xa - x0));
    for (let k = 1; k <= steps; k++) {
      const s = s0 + ((s1 - s0) * k) / steps;
      const [hx, hy] = path(s);
      this.step(hx, hy, waveAt?.(s));
    }
  }

  /** Heading of each joint, pointing toward the head (central difference). */
  angles(): Float64Array {
    const out = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(this.n - 1, i + 1);
      out[i] = atan2(this.y[i0] - this.y[i1], this.x[i0] - this.x[i1]);
    }
    return out;
  }

  /** Tapered radius per joint from `taperedBodyRadius`. */
  radii(maxRadius: number): Float64Array {
    const out = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) out[i] = taperedBodyRadius(i / (this.n - 1), maxRadius);
    return out;
  }
}

/** Koi / leviathan profile at t in [0 head, 1 tail]: snout swells to a broad cranium by t = 0.12, then tapers to a slim peduncle. */
export function taperedBodyRadius(t: number, maxRadius: number): number {
  const prof = t < 0.12 ? 0.72 + 0.28 * sin((t / 0.12) * PI * 0.5) : 0.16 + 0.84 * pow(Math.max(0, 1 - (t - 0.12) / 0.88), 1.06);
  return maxRadius * prof;
}

// ------------------------------------------------------- Pass A: ribbed bellows

/** Bellows radius between joint i (h = 0) and i + 1 (h = 1): full at each joint, pinched into ribs between. */
export function bellowsRadius(r0: number, r1: number, h: number, ribsPerSegment = 3, ribDepth = 0.14): number {
  const base = r0 + (r1 - r0) * h;
  return base * (1 - ribDepth * 0.5 * (1 - cos(TAU * ribsPerSegment * h)));
}

/** Signed distance from (px, py) to the ribbed bellows skin (negative inside). */
export function bellowsSdf(rig: ReticulatedChainRig, radii: ArrayLike<number>, px: number, py: number, ribsPerSegment = 3, ribDepth = 0.14): number {
  let best = Infinity;
  for (let i = 0; i + 1 < rig.n; i++) {
    const ax = rig.x[i], ay = rig.y[i], bx = rig.x[i + 1] - ax, by = rig.y[i + 1] - ay;
    const L2 = bx * bx + by * by;
    const h = L2 > 0 ? Math.min(1, Math.max(0, ((px - ax) * bx + (py - ay) * by) / L2)) : 0;
    const d = hyp(px - ax - bx * h, py - ay - by * h) - bellowsRadius(radii[i], radii[i + 1], h, ribsPerSegment, ribDepth);
    if (d < best) best = d;
  }
  return best;
}

export interface ChainRing {
  readonly joint: number;
  readonly cx: number;
  readonly cy: number;
  readonly ang: number;
  readonly r: number;
}

/** Pass A groove rings (the pinched seams between ribs, the lines that get inked): `ribsPerSegment` per bone, head to tail. */
export function bellowsRibs(rig: ReticulatedChainRig, radii: ArrayLike<number>, ribsPerSegment = 3, ribDepth = 0.14): ChainRing[] {
  const ang = rig.angles();
  const out: ChainRing[] = [];
  for (let i = 0; i + 1 < rig.n; i++) {
    for (let k = 0; k < ribsPerSegment; k++) {
      const h = (k + 0.5) / ribsPerSegment;
      out.push({
        joint: i,
        cx: rig.x[i] + (rig.x[i + 1] - rig.x[i]) * h,
        cy: rig.y[i] + (rig.y[i + 1] - rig.y[i]) * h,
        ang: ang[i] + wrapPi(ang[i + 1] - ang[i]) * h,
        r: bellowsRadius(radii[i], radii[i + 1], h, ribsPerSegment, ribDepth),
      });
    }
  }
  return out;
}

// --------------------------------------------------- Pass B: scale collars

/** Pass B overlapping scale collars in paint order tail -> head, so each collar laps over the one behind it. */
export function scaleCollars(rig: ReticulatedChainRig, radii: ArrayLike<number>, overlap = 1.08): ChainRing[] {
  const ang = rig.angles();
  const out: ChainRing[] = [];
  for (let i = rig.n - 1; i >= 0; i--) out.push({ joint: i, cx: rig.x[i], cy: rig.y[i], ang: ang[i], r: radii[i] * overlap });
  return out;
}

// --------------------------------------------------------- polar veil-fins

export type VeilFinKind = 'pectoral' | 'pelvic' | 'caudal';

export interface PolarVeilFin {
  readonly kind: VeilFinKind;
  readonly joint: number;
  /** Root sits inside the body (fraction of the joint radius < 1), so fin and spine never show a gap. */
  readonly rootX: number;
  readonly rootY: number;
  readonly ux: number;
  readonly uy: number;
  readonly length: number;
  readonly halfAngle: number;
  readonly rays: number;
}

/** Fin edge radius at polar angle `theta` off the fin axis; the caudal fin is forked (short in the middle, long lobes). */
export function polarFinRadius(fin: PolarVeilFin, theta: number): number {
  const a = Math.abs(theta) / fin.halfAngle;
  if (a > 1) return 0;
  if (fin.kind === 'caudal') return fin.length * (0.55 + 0.45 * smoothstep(0, 0.85, a)) * (1 - 0.35 * smoothstep(0.85, 1, a));
  return fin.length * (1 - 0.45 * a * a);
}

/** Pectoral and pelvic pairs plus a forked caudal tail, billowing at `pace.finBillowRadPerSec`. */
export function polarVeilFins(rig: ReticulatedChainRig, radii: ArrayLike<number>, tSec: number, pace: ChainPace = WHALE_PACE_GIANT_PRESET, scale = 1): PolarVeilFin[] {
  const ang = rig.angles();
  const fins: PolarVeilFin[] = [];
  const pair = (kind: VeilFinKind, ji: number, L: number, halfAngle: number, sweepBack: number, rays: number): void => {
    const ca = cos(ang[ji]), sa = sin(ang[ji]);
    for (const sgn of [-1, 1]) {
      const nx = -sa * sgn, ny = ca * sgn;
      const flap = 0.09 * sin(tSec * pace.finBillowRadPerSec - ji * 0.35 + sgn * 0.6);
      const dx = -ca * (sweepBack - flap) + nx * (0.86 + flap * 0.3);
      const dy = -sa * (sweepBack - flap) + ny * (0.86 + flap * 0.3);
      const dl = Math.max(1e-9, hyp(dx, dy));
      fins.push({ kind, joint: ji, rootX: rig.x[ji] + nx * radii[ji] * 0.3, rootY: rig.y[ji] + ny * radii[ji] * 0.3, ux: dx / dl, uy: dy / dl, length: L * scale, halfAngle, rays });
    }
  };
  const last = rig.n - 1;
  pair('pectoral', Math.round(last * 0.18), 88, 0.6, 0.46, 11);
  pair('pelvic', Math.round(last * 0.54), 62, 0.52, 0.54, 9);
  const tail = Math.max(0, last - 1);
  const flick = 0.06 * sin(tSec * pace.finBillowRadPerSec);
  fins.push({ kind: 'caudal', joint: tail, rootX: rig.x[tail], rootY: rig.y[tail], ux: -cos(ang[last] + flick), uy: -sin(ang[last] + flick), length: 84 * scale, halfAngle: 0.98, rays: 15 });
  return fins;
}

// ------------------------------------------------- barbels and antlers

export interface StrandSegment {
  readonly x0: number;
  readonly y0: number;
  readonly r0: number;
  readonly x1: number;
  readonly y1: number;
  readonly r1: number;
}

/** Point on a quadratic Bezier. */
export function quadBezier(p0: readonly [number, number], p1: readonly [number, number], p2: readonly [number, number], t: number): [number, number] {
  const o = 1 - t;
  return [o * o * p0[0] + 2 * o * t * p1[0] + t * t * p2[0], o * o * p0[1] + 2 * o * t * p1[1] + t * t * p2[1]];
}

/** Swept-back Bezier whiskers off the snout (joint 0) and two tapered antlers off joint 1, both sides. */
export function bezierBarbelsAndAntlers(rig: ReticulatedChainRig, tSec: number, pace: ChainPace = WHALE_PACE_GIANT_PRESET, segments = 5, scale = 1): StrandSegment[] {
  if (rig.n < 2) return [];
  const ang = rig.angles();
  const ca0 = cos(ang[0]), sa0 = sin(ang[0]), ca1 = cos(ang[1]), sa1 = sin(ang[1]);
  const out: StrandSegment[] = [];
  for (const sgn of [-1, 1]) {
    const n0x = -sa0 * sgn, n0y = ca0 * sgn, n1x = -sa1 * sgn, n1y = ca1 * sgn;
    const hx = rig.x[1] + n1x * 10 * scale, hy = rig.y[1] + n1y * 10 * scale;
    out.push({ x0: hx, y0: hy, r0: 3.4 * scale, x1: hx + (-ca1 * 38 + n1x * 22) * scale, y1: hy + (-sa1 * 38 + n1y * 22) * scale, r1: 1.2 * scale });
    // Control point bows outward then sweeps back along the flow: no hard elbow.
    const sw = 3.5 * sin(tSec * pace.finBillowRadPerSec * 1.2 + sgn * 1.1);
    const p0: [number, number] = [rig.x[0] + (ca0 * 2 + n0x * 7) * scale, rig.y[0] + (sa0 * 2 + n0y * 7) * scale];
    const p1: [number, number] = [p0[0] + (ca0 * 6 + n0x * (22 + sw)) * scale, p0[1] + (sa0 * 6 + n0y * (22 + sw)) * scale];
    const p2: [number, number] = [p0[0] + (-ca0 * 30 + n0x * (34 - sw * 0.4)) * scale, p0[1] + (-sa0 * 30 + n0y * (34 - sw * 0.4)) * scale];
    let prev = p0, prevR = 2.8 * scale;
    for (let k = 1; k <= segments; k++) {
      const p = quadBezier(p0, p1, p2, k / segments);
      const r = (2.8 + (0.9 - 2.8) * (k / segments)) * scale;
      out.push({ x0: prev[0], y0: prev[1], r0: prevR, x1: p[0], y1: p[1], r1: r });
      prev = p;
      prevR = r;
    }
  }
  return out;
}

/** Verlet strand (trailing barbel / antler tassel): point 0 pinned to an anchor, fixed link length, damped inertia. */
export class VerletStrand {
  readonly x: Float64Array;
  readonly y: Float64Array;
  readonly px: Float64Array;
  readonly py: Float64Array;
  readonly count: number;
  readonly linkLen: number;
  readonly damping: number;
  constructor(count: number, linkLen: number, x0: number, y0: number, damping = 0.9) {
    if (count < 2 || !(linkLen > 0)) throw new Error('VerletStrand needs >= 2 points and linkLen > 0');
    this.count = count;
    this.linkLen = linkLen;
    this.damping = damping;
    this.x = new Float64Array(count).fill(x0);
    this.y = Float64Array.from({ length: count }, (_, k) => y0 + k * linkLen);
    this.px = Float64Array.from(this.x);
    this.py = Float64Array.from(this.y);
  }

  /** Pin point 0 to the anchor, integrate with a constant force, then restore link lengths. */
  step(ax: number, ay: number, fx: number, fy: number, iterations = 3): void {
    const { x, y, px, py } = this;
    x[0] = px[0] = ax;
    y[0] = py[0] = ay;
    for (let k = 1; k < this.count; k++) {
      const vx = (x[k] - px[k]) * this.damping, vy = (y[k] - py[k]) * this.damping;
      px[k] = x[k];
      py[k] = y[k];
      x[k] += vx + fx;
      y[k] += vy + fy;
    }
    for (let it = 0; it < iterations; it++) {
      for (let k = 1; k < this.count; k++) {
        const dx = x[k] - x[k - 1], dy = y[k] - y[k - 1], d = Math.max(1e-9, hyp(dx, dy));
        x[k] = x[k - 1] + (dx / d) * this.linkLen;
        y[k] = y[k - 1] + (dy / d) * this.linkLen;
      }
    }
  }
}

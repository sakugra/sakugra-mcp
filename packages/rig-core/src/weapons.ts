/**
 * The four Sovereign Living-Light Weapons. Every weapon hangs from one 3D bone socket
 * (no per-direction tables, no scabbards): the same WeaponSpec is posed by the skeleton and
 * rendered for all 8 directions.
 *
 * 1. Moon-Crystal Greatsword   socket RightHand
 * 2. Magic War-Javelin         socket RightHand
 * 3. 3B Twin Blades       Moon-Silver in RightHand, Heaven-Gold in LeftHand (two specs)
 * 4. 3D Halo Ball & Chain      socket UpperChest (the halo pivot rides behind and above it)
 */
import {
  ANCHOR,
  DEG2RAD,
  EMISSION_KIND,
  METRES_PER_TEXEL_96,
  OCCLUSION_GROUP,
  PART_CLASS,
  RAD2DEG,
  RAMP_SPECS,
  STROKE_FLAG,
  TAU,
  TRI_FLAG,
  WeaponSpec,
  acos,
  assertValid,
  atan2,
  clamp,
  cos,
  qFromAxisAngle,
  qMul,
  qRotate,
  sin,
  vAdd,
  vAddScaled,
  vCross,
  vDot,
  vLen,
  vNormalize,
  vScale,
  vSub,
  type CapsuleSpec,
  type CrystalSpec,
  type FrameSceneBuilder,
  type HaloOrbitSpec,
  type MotionClip,
  type PosedRigTrack,
  type Quat,
  type RigPreset,
  type TriAttrs,
  type Vec3,
} from '@sakugra/contracts';
import { PART } from './humanoid.ts';
import { QI, qAim, qFromBasis, rx } from './mathx.ts';
import { SIDES, mapClipKeys, type Poser } from './pose.ts';
import { boneXf, toWorld, type BoneXf } from './rig.ts';

export const WEAPON_IDS = ['moon_greatsword', 'war_javelin', 'twin_blades', 'halo_ball_chain'] as const;
export type WeaponId = (typeof WEAPON_IDS)[number];

export interface WeaponOptions {
  /** RampSpec the materials are resolved against (default `sakugra_ink`). */
  ramp_spec?: string;
  /** Emissive ramp of the main crystal and of the second blade. */
  light?: string;
  light_b?: string;
  /** Size multiplier (1 = adult Capsule Man). */
  scale?: number;
}

/** Sub-frames sampled for a crescent smear. */
export const SMEAR_SUBFRAMES = 8;
/** First switch group used by weapon blades (cloth uses the low numbers). */
export const WEAPON_SWITCH_BASE = 16;
export const SMEAR_SWITCH_BASE = 48;

function mat(rampSpec: string, names: string[]): number {
  const r = RAMP_SPECS[rampSpec];
  if (!r) throw new Error(`unknown ramp spec ${rampSpec}`);
  for (const n of names) {
    const i = r.ramps.findIndex((x) => x.name === n);
    if (i >= 0) return i;
  }
  throw new Error(`ramp spec ${rampSpec} has none of ${names.join(', ')}`);
}

function emissive(rampSpec: string, want: string | undefined, fallbacks: string[]): number {
  const r = RAMP_SPECS[rampSpec];
  const names = want ? [want, ...fallbacks] : fallbacks;
  for (const n of names) {
    const i = r.ramps.findIndex((x) => x.name === n && x.emissive);
    if (i >= 0) return i;
  }
  const any = r.ramps.findIndex((x) => x.emissive);
  if (any < 0) throw new Error(`ramp spec ${rampSpec} has no emissive ramp for a living-light weapon`);
  return any;
}

const GRIP = ['leather', 'husk_rot'];
const METAL = ['steel', 'iron', 'hair_silver', 'shawl_ash', 'leather', 'husk_rot'];
const WOOD = ['cloth_ash', 'shawl_ash', 'hair_silver', 'leather', 'husk_rot'];

/** Half width of the greatsword's flat and half thickness of its spine at adult scale, metres. */
export const GREATSWORD_HALF_WIDTH_M = 0.078;
export const GREATSWORD_HALF_DEPTH_M = 0.03;

function moonGreatsword(o: WeaponOptions): WeaponSpec[] {
  const rs = o.ramp_spec ?? 'sakugra_ink';
  const k = o.scale ?? 1;
  const light = emissive(rs, o.light, ['moon_silver']);
  const w: WeaponSpec = {
    id: 'moon_greatsword',
    socket: { bone: 'RightHand', pos: [0, 0.05 * k, 0], rot: rx(90) },
    // A greatsword has to read as one from every camera. The flat is 6 texels wide at adult
    // scale and the spine 2.3 texels thick: seen edge-on (the front and back cameras, blade
    // carried low) its stroke twin is a 2 texel bar (`bladeEdgePx`), not a 1 px line.
    crystals: [{ id: 'blade', kind: 'blade', a: [0, 0.15 * k, 0], b: [0, 1.22 * k, 0], half_width_m: GREATSWORD_HALF_WIDTH_M * k, half_depth_m: GREATSWORD_HALF_DEPTH_M * k, sides: 4, material: light }],
    shafts: [
      { id: 'grip', a: [0, -0.13 * k, 0], b: [0, 0.13 * k, 0], width_px: 2, material: mat(rs, GRIP), layer_priority: 6, depth_test: true },
      { id: 'guard', a: [-0.11 * k, 0.14 * k, 0], b: [0.11 * k, 0.14 * k, 0], width_px: 1, material: mat(rs, METAL), layer_priority: 6, depth_test: true },
    ],
    emission: [{ id: 'core', kind: 'core_segment', a: [0, 0.2 * k, 0], b: [0, 1.18 * k, 0], core_width_px: 1, halo_radius_px: 3, intensity: 0.85, material: light }],
    smear: { subframes: SMEAR_SUBFRAMES, trail: [[0, 0.3 * k, 0], [0, 1.22 * k, 0]], arc_bias_px: 1.5, max_width_px: 16, material: light },
    tip: [0, 1.22 * k, 0],
    occlusion_group: OCCLUSION_GROUP.weapon,
  };
  assertValid(WeaponSpec, w, w.id);
  return [w];
}

function warJavelin(o: WeaponOptions): WeaponSpec[] {
  const rs = o.ramp_spec ?? 'sakugra_ink';
  const k = o.scale ?? 1;
  const light = emissive(rs, o.light, ['moon_silver']);
  const w: WeaponSpec = {
    id: 'war_javelin',
    socket: { bone: 'RightHand', pos: [0, 0.05 * k, 0], rot: rx(90) },
    crystals: [
      { id: 'head', kind: 'prism', a: [0, 0.64 * k, 0], b: [0, 1.0 * k, 0], half_width_m: 0.045 * k, half_depth_m: 0.028 * k, sides: 6, material: light },
      { id: 'butt', kind: 'prism', a: [0, -0.72 * k, 0], b: [0, -0.6 * k, 0], half_width_m: 0.022 * k, half_depth_m: 0.022 * k, sides: 4, material: light },
    ],
    shafts: [{ id: 'shaft', a: [0, -0.62 * k, 0], b: [0, 0.66 * k, 0], width_px: 1, material: mat(rs, WOOD), layer_priority: 6, depth_test: true }],
    emission: [
      { id: 'head_core', kind: 'core_segment', a: [0, 0.68 * k, 0], b: [0, 0.97 * k, 0], core_width_px: 1, halo_radius_px: 3, intensity: 0.9, material: light },
      { id: 'butt_glow', kind: 'point_glow', a: [0, -0.66 * k, 0], b: [0, -0.66 * k, 0], core_width_px: 1, halo_radius_px: 2, intensity: 0.7, material: light },
    ],
    smear: { subframes: SMEAR_SUBFRAMES, trail: [[0, 0.45 * k, 0], [0, 1.0 * k, 0]], arc_bias_px: 1.5, max_width_px: 12, material: light },
    tip: [0, 1.0 * k, 0],
    occlusion_group: OCCLUSION_GROUP.weapon,
  };
  assertValid(WeaponSpec, w, w.id);
  return [w];
}

function twinBlades(o: WeaponOptions): WeaponSpec[] {
  const rs = o.ramp_spec ?? 'sakugra_ink';
  const k = o.scale ?? 1;
  const blade = (id: string, bone: string, light: number, group: number): WeaponSpec => {
    const w: WeaponSpec = {
      id,
      socket: { bone, pos: [0, 0.05 * k, 0], rot: rx(90) },
      crystals: [{ id: 'blade', kind: 'blade', a: [0, 0.07 * k, 0], b: [0, 0.6 * k, 0], half_width_m: 0.04 * k, half_depth_m: 0.01 * k, sides: 4, material: light }],
      shafts: [{ id: 'grip', a: [0, -0.07 * k, 0], b: [0, 0.07 * k, 0], width_px: 1, material: mat(rs, GRIP), layer_priority: 6, depth_test: true }],
      emission: [{ id: 'core', kind: 'core_segment', a: [0, 0.1 * k, 0], b: [0, 0.57 * k, 0], core_width_px: 1, halo_radius_px: 2.5, intensity: 0.85, material: light }],
      smear: { subframes: SMEAR_SUBFRAMES, trail: [[0, 0.15 * k, 0], [0, 0.6 * k, 0]], arc_bias_px: 1.5, max_width_px: 10, material: light },
      tip: [0, 0.6 * k, 0],
      occlusion_group: group,
    };
    assertValid(WeaponSpec, w, id);
    return w;
  };
  // 3B: Moon-Silver in the right hand, Heaven-Gold in the left. Never mirrored, so rows 5..7 are true west facings.
  return [
    blade('jane_blade_moon', 'RightHand', emissive(rs, o.light, ['moon_silver']), OCCLUSION_GROUP.weapon),
    blade('jane_blade_gold', 'LeftHand', emissive(rs, o.light_b, ['heaven_gold', 'moon_silver']), OCCLUSION_GROUP.weapon_b),
  ];
}

/** Radius of the halo's ball at adult scale and orbit reach 1, metres. */
export const HALO_BALL_RADIUS_M = 0.075;

function haloBallChain(o: WeaponOptions): WeaponSpec[] {
  const rs = o.ramp_spec ?? 'sakugra_ink';
  const k = o.scale ?? 1;
  const light = emissive(rs, o.light, ['heaven_gold', 'moon_silver']);
  const halo: HaloOrbitSpec = {
    center_bone: 'UpperChest',
    // The pivot floats just above the crown and the hair, so the head of the chain is never
    // hidden behind the body from any of the 8 cameras (gate 1 needs light in every cell) even
    // on the frames where the ball itself passes behind the head. The orbit is kept small and
    // nearly level so it also fits the 96 cell above an adult.
    center_offset: [0, 0.614 * k, -0.02 * k],
    radius_m: 0.34 * k,
    turns_per_loop: 1,
    tilt_deg: 7,
    precession_turns_per_loop: 1,
    // 5.8 texels across at adult scale, crowned with morningstar spikes and a 180-deg counter-orb.
    ball_radius_m: HALO_BALL_RADIUS_M * k,
    chain_links: 6,
    head_clearance_m: 0.04 * k,
    counter_lean_deg: [3, 8],
    tail_orb_radius_m: 0.036 * k,
    star_spikes: 6,
  };
  const w: WeaponSpec = {
    id: 'halo_ball_chain',
    socket: { bone: halo.center_bone, pos: halo.center_offset, rot: QI },
    crystals: [{ id: 'ball', kind: 'sphere', a: [0, 0, 0], b: [0, halo.ball_radius_m, 0], half_width_m: halo.ball_radius_m, half_depth_m: halo.ball_radius_m, sides: 8, material: light }],
    // The chain runs from the pivot to the ball; its far end is moved with the orbit every frame.
    shafts: [{ id: 'chain', a: [0, 0, 0], b: [halo.radius_m, 0, 0], width_px: 1, material: light, layer_priority: 6, depth_test: true, dotted: { on_px: 1, off_px: 1 } }],
    emission: [
      { id: 'ball_glow', kind: 'point_glow', a: [0, 0, 0], b: [0, 0, 0], core_width_px: 1, halo_radius_px: 5, intensity: 0.9, material: light },
      // The chain is light too: its core runs from the pivot to the ball.
      { id: 'chain_glow', kind: 'core_segment', a: [0, 0, 0], b: [halo.radius_m, 0, 0], core_width_px: 1, halo_radius_px: 1.5, intensity: 0.55, material: light },
    ],
    // The lash: on smear keys the ball trails a crescent along its orbit. The trail is given in
    // the chain frame of `haloXf` (local +Y runs from the pivot out to the ball).
    smear: { subframes: SMEAR_SUBFRAMES, trail: [[0, 0.55 * halo.radius_m, 0], [0, halo.radius_m, 0]], arc_bias_px: 2, max_width_px: 5, material: light },
    halo,
    tip: [halo.radius_m, 0, 0],
    occlusion_group: OCCLUSION_GROUP.weapon,
  };
  assertValid(WeaponSpec, w, w.id);
  return [w];
}

/** The arsenal: each builder returns one WeaponSpec per socket (two for the twin blades). */
export const WEAPONS: Record<WeaponId, (o?: WeaponOptions) => WeaponSpec[]> = {
  moon_greatsword: (o = {}) => moonGreatsword(o),
  war_javelin: (o = {}) => warJavelin(o),
  twin_blades: (o = {}) => twinBlades(o),
  halo_ball_chain: (o = {}) => haloBallChain(o),
};

// -------------------------------------------------------------- halo orbit

/**
 * Kinematic halo orbit. `phase` is t / T in [0, 1). The orbit plane is tilted `tilt_deg`
 * from horizontal and its tilt azimuth precesses `precession_turns_per_loop` turns per loop;
 * the ball's angle is measured from the precessing line of nodes and completes
 * `turns_per_loop` turns per loop. Both counts are integers, so p(0) = p(1) exactly and the
 * curve closes. Because the plane itself turns, the path is not planar: no 0-degree-pitch
 * camera sees it collapse to a fixed edge-on line. Returns the offset from the pivot.
 */
export function haloOffset(h: HaloOrbitSpec, phase: number, precession = h.precession_turns_per_loop): Vec3 {
  const psi = TAU * precession * phase;
  const phi = TAU * h.turns_per_loop * phase;
  const st = sin(h.tilt_deg * DEG2RAD), ct = cos(h.tilt_deg * DEG2RAD);
  const n: Vec3 = [st * cos(psi), ct, st * sin(psi)];
  const e1: Vec3 = [-sin(psi), 0, cos(psi)];
  const e2 = vCross(e1, n);
  const c = cos(phi), s = sin(phi);
  return [h.radius_m * (c * e1[0] + s * e2[0]), h.radius_m * (c * e1[1] + s * e2[1]), h.radius_m * (c * e1[2] + s * e2[2])];
}

/** Exact loop phase of a time on the base tick: integer ms modulo the integer period. */
export function loopPhase(t_ms: number, period_ms: number): number {
  const m = ((Math.round(t_ms) % period_ms) + period_ms) % period_ms;
  return m / period_ms;
}

function segDist(p: Vec3, a: Vec3, b: Vec3): number {
  const ab = vSub(b, a);
  const l2 = vDot(ab, ab);
  let t = l2 > 0 ? vDot(vSub(p, a), ab) / l2 : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return vLen(vSub(p, vAddScaled(a, ab, t)));
}

/** Shortest distance between two segments (sampled on the second one; exact enough for a gate with a margin). */
function segSegDist(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3): number {
  let best = Infinity;
  for (let i = 0; i <= 16; i++) best = Math.min(best, segDist(vAdd(vScale(b0, 1 - i / 16), vScale(b1, i / 16)), a0, a1));
  return best;
}

export interface HaloClearance {
  /** Smallest gap between the ball surface and the head capsule over the track, metres. */
  ball_gap_m: number;
  /** Smallest gap between the chain and the head capsule, metres. */
  chain_gap_m: number;
  required_m: number;
  pass: boolean;
  worst_tick: number;
}

/** Largest orbit reach (multiple of the spec radius) a halo draw accepts. */
export const HALO_REACH_MAX = 3;

/** Ball radius at a reach: the ball swells a little as it is lashed out and shrinks as it is drawn in. */
export function haloBallRadius(h: HaloOrbitSpec, reach = 1): number {
  return h.ball_radius_m * clamp(0.6 + 0.4 * reach, 0.6, 1.4);
}

/**
 * The head-clearance gate: over every tick the ball and its chain stay `head_clearance_m` off
 * the head capsule. `reach` gives the orbit reach at a tick (default 1: the spec radius).
 */
export function haloHeadClearance(preset: RigPreset, weapon: WeaponSpec, track: PosedRigTrack, reach: (tick: number) => number = () => 1): HaloClearance {
  const h = weapon.halo;
  if (!h) throw new Error(`weapon ${weapon.id} has no halo orbit`);
  const head = preset.capsules.find((c: CapsuleSpec) => c.id === 'head');
  if (!head) throw new Error(`preset ${preset.id} has no head capsule`);
  let ball = Infinity, chain = Infinity, worst = 0;
  for (let t = 0; t < track.n_ticks; t++) {
    const centre = toWorld(boneXf(track, t, h.center_bone), h.center_offset);
    const rc = clamp(reach(t), 0, HALO_REACH_MAX);
    const p = vAddScaled(centre, haloOffset(h, loopPhase(t * track.tick_ms, track.period_ms)), rc);
    const hx = boneXf(track, t, head.bone);
    const a = toWorld(hx, head.a), b = toWorld(hx, head.b);
    const gb = segDist(p, a, b) - head.radius - haloBallRadius(h, rc);
    const gc = segSegDist(a, b, centre, p) - head.radius;
    if (Math.min(gb, gc) < Math.min(ball, chain)) worst = t;
    ball = Math.min(ball, gb);
    chain = Math.min(chain, gc);
  }
  return { ball_gap_m: ball, chain_gap_m: chain, required_m: h.head_clearance_m, pass: ball >= h.head_clearance_m && chain >= h.head_clearance_m, worst_tick: worst };
}

/**
 * Smallest thickness of the ball's projected path over the 8 standard cameras, metres: the
 * path's extent across its own longest projected chord. Zero means some camera sees the orbit
 * edge-on as a line for the whole loop.
 */
export function haloPathThickness(h: HaloOrbitSpec, precession = h.precession_turns_per_loop, samples = 96): number {
  let least = Infinity;
  const pts: Vec3[] = [];
  for (let i = 0; i < samples; i++) pts.push(haloOffset(h, i / samples, precession));
  for (let d = 0; d < 8; d++) {
    const yaw = d * 45 * DEG2RAD;
    const right: Vec3 = [cos(yaw), 0, sin(yaw)];
    const proj = pts.map((p) => [vDot(p, right), p[1]] as [number, number]);
    // Principal direction by the farthest pair, then the extent across it.
    let bi = 0, bj = 0, far = -1;
    for (let i = 0; i < proj.length; i++) {
      for (let j = i + 1; j < proj.length; j++) {
        const ex = proj[i][0] - proj[j][0], ey = proj[i][1] - proj[j][1];
        const dd = ex * ex + ey * ey;
        if (dd > far) {
          far = dd;
          bi = i;
          bj = j;
        }
      }
    }
    const len = Math.sqrt(far) || 1;
    const nx = -(proj[bj][1] - proj[bi][1]) / len, ny = (proj[bj][0] - proj[bi][0]) / len;
    let lo = Infinity, hi = -Infinity;
    for (const p of proj) {
      const v = p[0] * nx + p[1] * ny;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    least = Math.min(least, hi - lo);
  }
  return least;
}

/** Steady-state response of the damped torso spring to the whirling ball: gain and phase lag. */
export function dampedResponse(omega: number, wn: number, zeta: number): { gain: number; lag: number } {
  const r = omega / wn;
  const re = 1 - r * r;
  const im = 2 * zeta * r;
  return { gain: 1 / Math.sqrt(re * re + im * im), lag: atan2(im, re) };
}

export interface HaloLean {
  /** Lean angle of the torso, degrees, always inside the spec's counter_lean_deg range. */
  angle_deg: number;
  /** Unit horizontal direction the torso leans toward (away from the ball, lagged). */
  dir: Vec3;
}

/** Share of the top of the lean range the torso settles at when the ball whirls far faster than the torso can follow. */
export const HALO_LEAN_SATURATION = 0.8;

/**
 * The conical counter-lean at one loop phase. The whirling ball is a rotating unbalance: its
 * pull grows with the square of the orbit speed and the torso answers through its damped
 * spring, so the lean is `r^2 * gain(r)` of the saturation angle (r = orbit speed over the
 * torso's natural frequency), lagging the ball, clamped to the spec's range.
 */
export function haloLean(h: HaloOrbitSpec, phase: number, period_ms: number, spring: { wn: number; zeta: number } = { wn: 14, zeta: 0.7 }): HaloLean {
  // The ball's world azimuth advances (turns + precession) turns per loop.
  const omega = (TAU * (h.turns_per_loop + h.precession_turns_per_loop) * 1000) / period_ms;
  const { gain, lag } = dampedResponse(omega, spring.wn, spring.zeta);
  const [lo, hi] = h.counter_lean_deg;
  const r = omega / spring.wn;
  const angle = clamp(hi * HALO_LEAN_SATURATION * r * r * gain, lo, hi);
  // Where the ball was `lag` radians of azimuth ago.
  const lagPhase = lag / (TAU * (h.turns_per_loop + h.precession_turns_per_loop));
  const p = haloOffset(h, phase - lagPhase);
  const d = vNormalize([-p[0], 0, -p[2]], [0, 0, 1]);
  return { angle_deg: angle, dir: d };
}

/**
 * Damped conical torso counter-lean for the halo: at every key the spine leans 3..8 degrees
 * away from the (lagged) ball, the neck gives half of it back, the pelvis slides the other
 * way by whole texels and tilts against the lean, and both feet are re-planted by IK exactly
 * where the source clip had them.
 */
export function withHaloCounterLean(preset: RigPreset, clip: MotionClip, weapon: WeaponSpec): MotionClip {
  const h = weapon.halo;
  if (!h) return clip;
  const mpt = preset.metres_per_texel;
  return mapClipKeys(preset, clip, (p: Poser, i: number) => {
    const lean = haloLean(h, loopPhase(clip.keys[i].t_ms, clip.period_ms), clip.period_ms, clip.spring);
    const ankles = SIDES.map((s) => ({ side: s, pos: p.wpos(`${s}Foot`), foot: p.wrot(`${s}Foot`), toes: p.wrot(`${s}Toes`) }));
    const axis: Vec3 = [lean.dir[2], 0, -lean.dir[0]];
    const world = (deg: number): Quat => qFromAxisAngle(axis, deg * DEG2RAD);
    // Pelvis compensation: slide by whole texels against the lean and tilt the other way.
    const lever = vLen(vSub(p.wpos('Neck'), p.wpos('Spine')));
    const slide = (0.6 * lever * sin(lean.angle_deg * DEG2RAD)) / mpt;
    const rt = p.rootTexels();
    p.setRootTexels([rt[0] - Math.floor(lean.dir[0] * slide + 0.5), rt[1], rt[2] - Math.floor(lean.dir[2] * slide + 0.5)]);
    p.setWorldRot('Hips', qMul(world(-0.3 * lean.angle_deg), p.wrot('Hips')));
    p.setWorldRot('Spine', qMul(world(0.5 * lean.angle_deg + 0.3 * lean.angle_deg), p.wrot('Spine')));
    p.setWorldRot('Chest', qMul(world(0.5 * lean.angle_deg), p.wrot('Chest')));
    p.setWorldRot('Neck', qMul(world(-0.5 * lean.angle_deg), p.wrot('Neck')));
    for (const a of ankles) {
      p.legIK(a.side, a.pos);
      p.setWorldRot(`${a.side}Foot`, a.foot);
      p.setWorldRot(`${a.side}Toes`, a.toes);
    }
  });
}

/**
 * Torso lean recovered from a posed key against the same key without the lean, degrees: the
 * angle of the rotation that carries the reference chest onto the leaned chest.
 */
export function torsoLeanDeg(p: Poser, ref: Poser): number {
  const a = p.wrot('Chest');
  const b = ref.wrot('Chest');
  const w = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * acos(clamp(w, 0, 1)) * RAD2DEG;
}

// ------------------------------------------------------------- geometry

export interface WeaponDraw {
  /**
   * Blade growth for the manifest clip: 0 = a spark in the fist, 1 = the whole weapon. For
   * the halo it is the orbit reach: the chain pays out from 0 to 1 while manifesting and may
   * go up to HALO_REACH_MAX when the ball is lashed out in an attack.
   */
  scale?: number;
  /** Loop phase for the halo orbit (t / T). */
  phase?: number;
  /** Part id and switch group base for this weapon (the second twin blade takes the next ones). */
  partId?: number;
  switchBase?: number;
  /** Skip the weapon_tip anchor (second blade). */
  noAnchor?: boolean;
}

function crystalFrame(c: CrystalSpec, xf: BoneXf): { a: Vec3; rot: Quat; len: number } {
  const a = toWorld(xf, c.a);
  const b = toWorld(xf, c.b);
  const axis = vSub(b, a);
  const len = vLen(axis);
  // Width runs along the weapon's local X, so the flat faces look along its local Z.
  const rot = qAim(axis, qRotate(xf.rot, [0, 0, 1]));
  return { a, rot, len };
}

/** Width in texels of a blade seen edge-on: its spine thickness (2 x half_depth_m) at the cast's texel size, at least 1. */
export function bladeEdgePx(c: CrystalSpec): number {
  return Math.max(1, Math.floor((2 * c.half_depth_m) / METRES_PER_TEXEL_96 + 0.5));
}

function appendBlade(b: FrameSceneBuilder, c: CrystalSpec, xf: BoneXf, at: TriAttrs, scale: number): void {
  const f = crystalFrame(c, xf);
  const len = f.len * scale;
  if (len < 1e-6) return;
  const P = (x: number, y: number): Vec3 => vAdd(f.a, qRotate(f.rot, [x, y, 0]));
  // A flat double-sided kite with a centre ridge: the two halves carry normals tilted about
  // the blade axis, so the face shades in two tones. Being a sheet, its projected width is
  // true to the eye and the renderer's mesh/stroke switch works as specified.
  const stations: [number, number][] = [[0, 0.8], [0.1, 1], [0.82, 0.62], [1, 0]];
  const tilt = 24 * DEG2RAD;
  const nL = vNormalize(qRotate(f.rot, [-sin(tilt), 0, cos(tilt)]));
  const nR = vNormalize(qRotate(f.rot, [sin(tilt), 0, cos(tilt)]));
  const attrs = { ...at, flags: TRI_FLAG.double_sided | TRI_FLAG.emissive };
  for (let i = 0; i + 1 < stations.length; i++) {
    const [t0, w0] = stations[i];
    const [t1, w1] = stations[i + 1];
    const y0 = t0 * len, y1 = t1 * len;
    const h0 = c.half_width_m * w0, h1 = c.half_width_m * w1;
    for (const [sx, n] of [[-1, nL], [1, nR]] as const) {
      const v0 = b.vertex(P(0, y0), n);
      const v1 = b.vertex(P(sx * h0, y0), n);
      const v2 = b.vertex(P(sx * h1, y1), n);
      const v3 = b.vertex(P(0, y1), n);
      if (sx > 0) {
        b.triangle(v0, v1, v2, attrs);
        b.triangle(v0, v2, v3, attrs);
      } else {
        b.triangle(v0, v2, v1, attrs);
        b.triangle(v0, v3, v2, attrs);
      }
    }
  }
}

function appendPrism(b: FrameSceneBuilder, c: CrystalSpec, xf: BoneXf, at: TriAttrs, scale: number): void {
  const f = crystalFrame(c, xf);
  const len = f.len * scale;
  if (len < 1e-6) return;
  const n = c.sides;
  const attrs = { ...at, flags: TRI_FLAG.emissive };
  const world = (p: Vec3): Vec3 => vAdd(f.a, qRotate(f.rot, p));
  const rings: [number, number][] = [[0.3, 1], [0.62, 0.8]];
  const loops: number[][] = rings.map(([t, w]) => {
    const loop: number[] = [];
    for (let k = 0; k < n; k++) {
      const th = (TAU * k) / n;
      const p: Vec3 = [c.half_width_m * w * cos(th), t * len, c.half_depth_m * w * sin(th)];
      loop.push(b.vertex(world(p), vNormalize(qRotate(f.rot, [cos(th) / c.half_width_m, 0, sin(th) / c.half_depth_m]))));
    }
    return loop;
  });
  const tail = b.vertex(world([0, 0, 0]), vNormalize(qRotate(f.rot, [0, -1, 0])));
  const tip = b.vertex(world([0, len, 0]), vNormalize(qRotate(f.rot, [0, 1, 0])));
  for (let k = 0; k < n; k++) {
    const k1 = (k + 1) % n;
    b.triangle(tail, loops[0][k], loops[0][k1], attrs);
    b.triangle(loops[0][k], loops[1][k], loops[1][k1], attrs);
    b.triangle(loops[0][k], loops[1][k1], loops[0][k1], attrs);
    b.triangle(loops[1][k], tip, loops[1][k1], attrs);
  }
}

function appendSphere(b: FrameSceneBuilder, centre: Vec3, r: number, sides: number, at: TriAttrs): void {
  const lat = Math.max(3, sides >> 1);
  const attrs = { ...at, flags: TRI_FLAG.emissive };
  const top = b.vertex([centre[0], centre[1] + r, centre[2]], [0, 1, 0]);
  const bot = b.vertex([centre[0], centre[1] - r, centre[2]], [0, -1, 0]);
  const loops: number[][] = [];
  for (let j = 1; j < lat; j++) {
    const a = (3.141592653589793 * j) / lat;
    const y = cos(a), rr = sin(a);
    const loop: number[] = [];
    for (let k = 0; k < sides; k++) {
      const th = (TAU * k) / sides;
      const nrm: Vec3 = [rr * cos(th), y, rr * sin(th)];
      loop.push(b.vertex(vAddScaled(centre, nrm, r), nrm));
    }
    loops.push(loop);
  }
  for (let k = 0; k < sides; k++) {
    const k1 = (k + 1) % sides;
    b.triangle(top, loops[0][k1], loops[0][k], attrs);
    for (let j = 0; j + 1 < loops.length; j++) {
      b.triangle(loops[j][k], loops[j][k1], loops[j + 1][k1], attrs);
      b.triangle(loops[j][k], loops[j + 1][k1], loops[j + 1][k], attrs);
    }
    b.triangle(bot, loops[loops.length - 1][k], loops[loops.length - 1][k1], attrs);
  }
}

function appendMorningstarSpikes(b: FrameSceneBuilder, centre: Vec3, r: number, count: number, at: TriAttrs): void {
  if (count <= 0) return;
  const attrs = { ...at, flags: TRI_FLAG.emissive };
  // Equatorial & low-cant spikes widen the morningstar silhouette in all 8 horizontal views
  // without reaching above the 96x96 cell's 2 px top margin.
  const dirs: Vec3[] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 0, 1],
    [0, 0, -1],
    [0.70710678, 0.22, 0.6720119],
    [-0.70710678, -0.22, -0.6720119],
  ];
  const baseR = r * 0.36;
  const tipLen = r * 1.38;
  for (let i = 0; i < Math.min(count, dirs.length); i++) {
    const d = vNormalize(dirs[i]);
    const up: Vec3 = Math.abs(d[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const t1 = vNormalize(vCross(up, d));
    const t2 = vCross(d, t1);
    const tip = b.vertex(vAddScaled(centre, d, tipLen), d);
    const ring: number[] = [];
    for (let k = 0; k < 4; k++) {
      const a = (TAU * k) / 4;
      const radial = vAdd(vScale(t1, cos(a)), vScale(t2, sin(a)));
      const p = vAdd(vAddScaled(centre, d, r * 0.76), vScale(radial, baseR));
      ring.push(b.vertex(p, vNormalize(vAdd(d, radial))));
    }
    for (let k = 0; k < 4; k++) {
      b.triangle(ring[k], ring[(k + 1) % 4], tip, attrs);
    }
  }
}
/** World socket transform of a weapon on any posed track. */
export function weaponXf(weapon: WeaponSpec, track: PosedRigTrack, tick: number): BoneXf {
  const xf = boneXf(track, tick, weapon.socket.bone);
  return { pos: toWorld(xf, weapon.socket.pos), rot: qMul(xf.rot, weapon.socket.rot as Quat) };
}

/** World position of the halo pivot and ball at a tick (`reach` multiplies the orbit radius). */
export function haloBallWorld(weapon: WeaponSpec, track: PosedRigTrack, tick: number, phase: number, reach = 1): { centre: Vec3; ball: Vec3 } {
  const h = weapon.halo!;
  const centre = toWorld(boneXf(track, tick, h.center_bone), h.center_offset);
  return { centre, ball: vAddScaled(centre, haloOffset(h, phase), clamp(reach, 0, HALO_REACH_MAX)) };
}

/**
 * The chain frame of a halo at a tick: local +Y runs from the pivot out along the chain and
 * the point [0, radius_m, 0] is the ball. Smears and the hitbox sample the halo through it.
 */
export function haloXf(weapon: WeaponSpec, track: PosedRigTrack, tick: number, phase: number, reach = 1): BoneXf {
  const h = weapon.halo!;
  const { ball } = haloBallWorld(weapon, track, tick, phase, reach);
  const dir = vNormalize(haloOffset(h, phase), [1, 0, 0]);
  return { pos: vAddScaled(ball, dir, -h.radius_m), rot: qAim(dir, [0, 1, 0]) };
}

/**
 * Append a weapon through its single socket: crystal meshes (with a StrokeSpec twin for thin
 * blades), shafts, emission primitives and the weapon_tip anchor. A halo weapon is drawn on
 * its orbit: ball, dotted chain, glow and the halo_center anchor.
 */
export function appendWeaponEx(b: FrameSceneBuilder, weapon: SheathedWeapon, track: PosedRigTrack, tick: number, draw: WeaponDraw = {}): void {
  const scale = clamp(draw.scale ?? 1, 0, 1);
  const partId = draw.partId ?? PART.weapon;
  const switchBase = draw.switchBase ?? WEAPON_SWITCH_BASE;
  const base: TriAttrs = { partId, occlusionGroup: weapon.occlusion_group, materialId: 0, layerPriority: 6, partClass: PART_CLASS.weapon };
  if (weapon.sheath) {
    const sx = boneXf(track, tick, weapon.sheath.socket.bone);
    appendSheathAt(b, weapon.sheath, { pos: toWorld(sx, weapon.sheath.socket.pos), rot: qMul(sx.rot, weapon.sheath.socket.rot) }, { ...base, materialId: weapon.sheath.material, layerPriority: 5 });
  }
  if (weapon.halo) {
    const h = weapon.halo;
    const reach = clamp(draw.scale ?? 1, 0, HALO_REACH_MAX);
    const { centre, ball } = haloBallWorld(weapon, track, tick, draw.phase ?? 0, reach);
    const ballR = haloBallRadius(h, reach);
    const c = weapon.crystals[0];
    if (c) {
      const matAt = { ...base, materialId: c.material };
      appendSphere(b, ball, ballR, c.sides, matAt);
      if (h.star_spikes && h.star_spikes > 0 && h.ball_radius_m >= 0.055) {
        appendMorningstarSpikes(b, ball, ballR, h.star_spikes, matAt);
      }
      if (h.tail_orb_radius_m && h.tail_orb_radius_m > 0 && reach >= 0.5 && h.ball_radius_m >= 0.055) {
        const trailPhase = ((draw.phase ?? 0) + 0.68) % 1;
        const opp = vAddScaled(centre, haloOffset(h, trailPhase), 0.52 * reach);
        appendSphere(b, opp, h.tail_orb_radius_m * clamp(reach, 0.6, 1.2), 6, { ...matAt, partId: PART.weapon_b });
      }
    }
    for (const s of weapon.shafts) {
      // No chain shows until it has paid out past the ball itself.
      if (reach * h.radius_m <= ballR) continue;
      const dir = vNormalize(vSub(ball, centre));
      b.stroke(centre, vAddScaled(ball, dir, -ballR), {
        ...base,
        materialId: s.material,
        layerPriority: s.layer_priority,
        widthPx: s.width_px,
        flags: STROKE_FLAG.dotted | (s.depth_test ? STROKE_FLAG.depth_test : 0) | STROKE_FLAG.emissive,
        dash: [s.dotted?.on_px ?? 1, s.dotted?.off_px ?? 1],
      });
    }
    for (const e of weapon.emission) {
      if (e.kind === 'point_glow') b.emission(EMISSION_KIND.point_glow, ball, ball, e.core_width_px, e.halo_radius_px, e.intensity, e.material);
      else b.emission(EMISSION_KIND.core_segment, centre, ball, e.core_width_px, e.halo_radius_px, e.intensity, e.material);
    }
    b.anchorPoint(ANCHOR.halo_center, centre);
    if (!draw.noAnchor) b.anchorPoint(ANCHOR.weapon_tip, ball);
    return;
  }
  appendWeaponBody(b, weapon, weaponXf(weapon, track, tick), draw, scale, base, switchBase);
}

/** Crystals, shafts, emission and tip anchor of a non-halo weapon in the world frame `xf` (its local origin). */
function appendWeaponBody(b: FrameSceneBuilder, weapon: WeaponSpec, xf: BoneXf, draw: WeaponDraw, scale: number, base: TriAttrs, switchBase: number): void {
  weapon.crystals.forEach((c, ci) => {
    const at: TriAttrs = { ...base, materialId: c.material };
    if (c.kind === 'blade') {
      const g = switchBase + ci;
      appendBlade(b, c, xf, { ...at, switchGroup: g }, scale);
      if (scale > 0) {
        const a = toWorld(xf, c.a);
        const tipW = vAdd(a, vScale(vSub(toWorld(xf, c.b), a), scale));
        // The blade's mesh is a flat sheet, so edge-on the renderer switches to this stroke twin.
        // Its width is the spine's thickness in texels (never under 1): a thick greatsword stays a
        // 2 px bar edge-on, a thin knife a 1 px line.
        b.stroke(a, tipW, { ...at, widthPx: bladeEdgePx(c), switchGroup: g, flags: STROKE_FLAG.depth_test | STROKE_FLAG.emissive });
      }
    } else if (c.kind === 'prism') {
      if (scale >= 1) appendPrism(b, c, xf, at, 1);
    } else if (scale >= 1) {
      appendSphere(b, toWorld(xf, c.a), c.half_width_m, c.sides, at);
    }
  });
  for (const s of weapon.shafts) {
    b.stroke(toWorld(xf, s.a), toWorld(xf, s.b), {
      ...base,
      materialId: s.material,
      layerPriority: s.layer_priority,
      widthPx: s.width_px,
      flags: (s.depth_test ? STROKE_FLAG.depth_test : 0) | (s.dotted ? STROKE_FLAG.dotted : 0),
      dash: s.dotted ? [s.dotted.on_px, s.dotted.off_px] : undefined,
    });
  }
  for (const e of weapon.emission) {
    const a = toWorld(xf, e.a);
    const full = toWorld(xf, e.b);
    if (scale <= 0) continue;
    const tipW = vAdd(a, vScale(vSub(full, a), scale));
    if (e.kind === 'point_glow') {
      if (scale >= 1) b.emission(EMISSION_KIND.point_glow, a, a, e.core_width_px, e.halo_radius_px, e.intensity, e.material);
    } else {
      b.emission(EMISSION_KIND.core_segment, a, tipW, e.core_width_px, e.halo_radius_px, e.intensity, e.material);
    }
  }
  if (scale < 1 && weapon.emission.length) {
    // The manifest spark: light gathered in the fist before (and while) the crystal grows.
    const e = weapon.emission[0];
    b.emission(EMISSION_KIND.point_glow, xf.pos, xf.pos, 1, 2.5 + 2 * scale, 0.95, e.material);
  }
  if (!draw.noAnchor) b.anchorPoint(ANCHOR.weapon_tip, vAdd(xf.pos, vScale(vSub(toWorld(xf, weapon.tip), xf.pos), Math.max(scale, 0.05))));
}

/**
 * Append a bone-less weapon (a shuriken or kunai in flight) whose local origin sits at `at`:
 * a BoneXf, or a 4x4 column-major world matrix (rotation and translation are read, scale is
 * ignored: use `scale` for growth). The weapon's own socket is not used. Part ids and switch
 * groups that are not given are taken from the ones the mesh has not used yet, so a projectile
 * never merges with a body part or another weapon in the renderer. Returns what it used.
 */
export function appendWeaponAt(b: FrameSceneBuilder, weapon: WeaponSpec, at: BoneXf | ArrayLike<number>, draw: WeaponDraw = {}): { partId: number; switchBase: number } {
  if (weapon.halo) throw new Error(`weapon ${weapon.id} is a halo and cannot be placed without a track`);
  const xf: BoneXf = 'pos' in at ? at : { pos: [at[12], at[13], at[14]], rot: qFromBasis([at[0], at[1], at[2]], [at[4], at[5], at[6]], [at[8], at[9], at[10]]) };
  let partId = draw.partId;
  let switchBase = draw.switchBase;
  if (partId === undefined || switchBase === undefined) {
    const s = b.finish();
    const parts = new Set<number>([...s.triPartId, ...s.strokePartId]);
    const groups = new Set<number>([...s.triSwitchGroup, ...s.strokeSwitchGroup]);
    if (partId === undefined) {
      partId = PART.weapon;
      while (parts.has(partId)) partId++;
    }
    if (switchBase === undefined) {
      const span = Math.max(1, weapon.crystals.length);
      switchBase = WEAPON_SWITCH_BASE;
      for (let i = 0; i < span; ) {
        if (groups.has(switchBase + i)) {
          switchBase += i + 1;
          i = 0;
        } else i++;
      }
    }
  }
  const base: TriAttrs = { partId, occlusionGroup: weapon.occlusion_group, materialId: 0, layerPriority: 6, partClass: PART_CLASS.weapon };
  appendWeaponBody(b, weapon, xf, { ...draw, noAnchor: draw.noAnchor ?? true }, clamp(draw.scale ?? 1, 0, 1), base, switchBase);
  return { partId, switchBase };
}

// ---------------------------------------------------------------- sheath

/**
 * A scabbard: a closed tapered tube from `a` (mouth, full width) to `b` (chape, 80% width) in
 * the frame of its own socket, which is usually on a different bone than the weapon's
 * (hip or back). Drawn as a lit-neutral mesh with the weapon's occlusion group.
 */
export interface SheathSpec {
  id: string;
  socket: { bone: string; pos: Vec3; rot: Quat };
  a: Vec3;
  b: Vec3;
  half_width_m: number;
  half_depth_m: number;
  /** Ring sides (default 6). */
  sides?: number;
  material: number;
}

/** A WeaponSpec that may carry a sheath. The contract schema has no field for it, so it lives beside the spec. */
export type SheathedWeapon = WeaponSpec & { sheath?: SheathSpec };

export function withSheath(weapon: WeaponSpec, sheath: SheathSpec): SheathedWeapon {
  return { ...weapon, sheath };
}

function appendSheathAt(b: FrameSceneBuilder, s: SheathSpec, xf: BoneXf, at: TriAttrs): void {
  const a = toWorld(xf, s.a);
  const axis = vSub(toWorld(xf, s.b), a);
  const len = vLen(axis);
  if (len < 1e-6) return;
  const rot = qAim(axis, qRotate(xf.rot, [0, 0, 1]));
  const n = s.sides ?? 6;
  const world = (p: Vec3): Vec3 => vAdd(a, qRotate(rot, p));
  const loops: number[][] = [[1, 0], [0.8, 1]].map(([w, t]) => {
    const loop: number[] = [];
    for (let k = 0; k < n; k++) {
      const th = (TAU * k) / n;
      loop.push(b.vertex(world([s.half_width_m * w * cos(th), t * len, s.half_depth_m * w * sin(th)]), vNormalize(qRotate(rot, [cos(th) / s.half_width_m, 0, sin(th) / s.half_depth_m]))));
    }
    return loop;
  });
  const tail = b.vertex(a, vNormalize(qRotate(rot, [0, -1, 0])));
  const tip = b.vertex(world([0, len, 0]), vNormalize(qRotate(rot, [0, 1, 0])));
  for (let k = 0; k < n; k++) {
    const k1 = (k + 1) % n;
    b.triangle(tail, loops[0][k], loops[0][k1], at);
    b.triangle(loops[0][k], loops[1][k], loops[1][k1], at);
    b.triangle(loops[0][k], loops[1][k1], loops[0][k1], at);
    b.triangle(loops[1][k], tip, loops[1][k1], at);
  }
}

// ---------------------------------------------------------------- smears

/**
 * A 3D crescent motion smear for one weapon at one smear-flagged key. `xfs` are the weapon's
 * socket transforms at K sub-frames ending on the key (oldest first), sampled from the
 * contracts cyclic spline. The crescent is a double-sided ribbon swept by the trail points:
 * full blade width at the key, tapering to nothing at the oldest sub-frame. A second ribbon
 * stands across the swing plane with half-width arc_bias_px, so a swing straight toward a
 * camera still shows a crescent instead of collapsing to a 1 px line.
 */
/** t^1.5 from sqrt only (no engine pow). */
const taper = (t: number): number => t * Math.sqrt(t);

export function appendSmear(b: FrameSceneBuilder, weapon: WeaponSpec, xfs: BoneXf[], metres_per_texel: number, draw: { partId?: number; switchGroup?: number } = {}): void {
  const sm = weapon.smear;
  if (!sm || xfs.length < 2) return;
  const K = xfs.length;
  const inner0 = sm.trail[0] as Vec3;
  const outer0 = sm.trail[sm.trail.length - 1] as Vec3;
  const maxW = sm.max_width_px * metres_per_texel;
  const bias = sm.arc_bias_px * metres_per_texel;
  const tips: Vec3[] = [];
  const inners: Vec3[] = [];
  for (let j = 0; j < K; j++) {
    const tip = toWorld(xfs[j], outer0);
    const root = toWorld(xfs[j], inner0);
    // Taper: nothing at the oldest sub-frame, the trail's full span (capped) at the key.
    const w = taper(j / (K - 1));
    const span = vSub(root, tip);
    const len = vLen(span);
    const use = Math.min(len, maxW) * w;
    tips.push(tip);
    inners.push(len > 0 ? vAddScaled(tip, span, use / len) : tip);
  }
  const at: TriAttrs = { partId: draw.partId ?? PART.smear, occlusionGroup: weapon.occlusion_group, materialId: sm.material, layerPriority: 5, partClass: PART_CLASS.weapon, flags: TRI_FLAG.double_sided | TRI_FLAG.emissive, switchGroup: draw.switchGroup ?? SMEAR_SWITCH_BASE };
  // Swing-plane normal per sub-frame (path direction x blade direction).
  const normals: Vec3[] = [];
  for (let j = 0; j < K; j++) {
    const along = vSub(tips[Math.min(K - 1, j + 1)], tips[Math.max(0, j - 1)]);
    const blade = vSub(toWorld(xfs[j], inner0), tips[j]);
    normals.push(vNormalize(vCross(along, blade), j > 0 ? normals[j - 1] : [0, 0, 1]));
  }
  const strip = (a: Vec3[], c: Vec3[], nrm: (j: number) => Vec3): void => {
    const ia: number[] = [];
    const ic: number[] = [];
    for (let j = 0; j < K; j++) {
      ia.push(b.vertex(a[j], nrm(j)));
      ic.push(b.vertex(c[j], nrm(j)));
    }
    for (let j = 0; j + 1 < K; j++) {
      b.triangle(ia[j], ic[j], ic[j + 1], at);
      b.triangle(ia[j], ic[j + 1], ia[j + 1], at);
    }
  };
  // 1. the crescent in the swing plane
  strip(tips, inners, (j) => normals[j]);
  // 2. the arc-bias fin across the swing plane, riding the tip path
  const up: Vec3[] = [];
  const dn: Vec3[] = [];
  const finN: Vec3[] = [];
  for (let j = 0; j < K; j++) {
    const w = taper(j / (K - 1)) * bias;
    up.push(vAddScaled(tips[j], normals[j], w));
    dn.push(vAddScaled(tips[j], normals[j], -w));
    const blade = vNormalize(vSub(toWorld(xfs[j], inner0), tips[j]), [0, 1, 0]);
    finN.push(vScale(blade, -1));
  }
  strip(up, dn, (j) => finN[j]);
  // StrokeSpec twin along the tip path, and light for the `_e` sheet on the newest half.
  for (let j = 0; j + 1 < K; j++) {
    b.stroke(tips[j], tips[j + 1], { ...at, widthPx: 1, flags: STROKE_FLAG.depth_test | STROKE_FLAG.emissive });
    if (j >= K >> 1) b.emission(EMISSION_KIND.core_segment, tips[j], tips[j + 1], 1, 2, 0.5 + (0.4 * j) / K, sm.material);
  }
}

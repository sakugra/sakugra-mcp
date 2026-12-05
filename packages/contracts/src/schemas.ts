/**
 * Frozen Phase 0 contract schemas (ARCHITECTURE.md v2.0, Section 3). Every schema is a
 * runtime validator plus an inferred static type. Changes follow the Contract Amendment
 * Protocol: bump SCHEMA_VERSION, log in CONTRACT_CHANGES.md, keep the conformance suite green.
 */
import { arr, bool, int, lit, nullable, num, obj, opt, rec, refine, str, tup, typed, union, type Infer } from './schema.ts';

export const SCHEMA_VERSION = '2.3.0';

// ------------------------------------------------------------- conventions

export const DIRS_8 = ['s', 'se', 'e', 'ne', 'n', 'nw', 'w', 'sw'] as const;
export type Dir = (typeof DIRS_8)[number];
/** Camera yaw per DIRS_8 row, degrees. */
export const DIR_YAW_DEG = [0, 45, 90, 135, 180, 225, 270, 315] as const;

export const BASE_TICK_MS = 5;
export const METRES_PER_TEXEL_96 = 0.026;
/** Occlusion-contour threshold, texels (3.9 cm at the 96 tier). */
export const CREASE_TAU_PX = 1.5;
/** Projected width below which thin features switch from mesh to StrokeSpec, texels. */
export const STROKE_SWITCH_PX = 1.5;
/** Sakugra reference floor tones for review plates. */
export const FLOOR_TONES = ['20211d', '33302c', '535047'] as const;
/**
 * The simulated PointLight2D sweep shared by the renderer's anti-confetti pass and gate 7.
 * Light k points along normalize(cos[k], cos[(k + 12) % 16], light_z); a texel with decoded
 * normal N is lit when N . L > lit_threshold. An interior texel is a confetti island when it
 * has >= 3 participating 8-neighbours and none of them shares its lit state.
 */
export const LIGHT_SWEEP = {
  angles: 16,
  light_z: 0.5,
  lit_threshold: 0.4,
  cos: [1, 0.9238795325112867, 0.7071067811865476, 0.3826834323650898, 0, -0.3826834323650898, -0.7071067811865476, -0.9238795325112867, -1, -0.9238795325112867, -0.7071067811865476, -0.3826834323650898, 0, 0.3826834323650898, 0.7071067811865476, 0.9238795325112867],
} as const;

/** Godot SkeletonProfileHumanoid bone names used by Sakugra, in canonical order. */
export const HUMANOID_BONES = [
  'Root', 'Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head',
  'LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand',
  'RightShoulder', 'RightUpperArm', 'RightLowerArm', 'RightHand',
  'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot', 'LeftToes',
  'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'RightToes',
] as const;
export type HumanoidBone = (typeof HUMANOID_BONES)[number];

/** Occlusion groups (uint8). Contours are inked only between different groups. */
export const OCCLUSION_GROUP = {
  none: 0, trunk: 1, arm_l: 2, arm_r: 3, leg_l: 4, leg_r: 5, weapon: 6, cloth: 7, hair: 8, attachment: 9, weapon_b: 10, cloth_b: 11,
} as const;

/** Part classes (uint8) used by the priority resolver's class weights. */
export const PART_CLASS = { trunk: 0, limb: 1, hand: 2, face: 3, weapon: 4, scarf: 5, hair: 6, attire: 7, prop: 8 } as const;
export const PART_CLASS_COUNT = 9;

/** Exported anchor ids (uint8). `hurtbox` and `hitbox` are boxes, the rest are points. */
export const ANCHOR = { hand_r: 1, hand_l: 2, weapon_tip: 3, head_top: 4, halo_center: 5, hurtbox: 6, hitbox: 7, root: 8, foot_l: 9, foot_r: 10 } as const;
export const ANCHOR_NAMES: Record<number, string> = Object.fromEntries(Object.entries(ANCHOR).map(([k, v]) => [v, k]));
export const ANCHOR_IS_BOX: Record<number, boolean> = { [ANCHOR.hurtbox]: true, [ANCHOR.hitbox]: true };

/** Triangle flags. */
export const TRI_FLAG = { double_sided: 1, shell: 2, emissive: 4 } as const;
/** Stroke flags. */
export const STROKE_FLAG = { dotted: 1, depth_test: 2, emissive: 4 } as const;
/** Emission primitive kinds. */
export const EMISSION_KIND = { core_segment: 0, point_glow: 1 } as const;

const vec3 = tup(num(), num(), num());
const quat = refine(tup(num(), num(), num(), num()), (q) => {
  const n = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  return Math.abs(n - 1) > 1e-6 ? `quaternion not unit (|q|^2 = ${n})` : null;
});
const idStr = str({ pattern: /^[a-z0-9][a-z0-9_]*$/ });
const hexColor = str({ pattern: /^[0-9a-f]{6}$/ });
const sha = str({ pattern: /^[0-9a-f]{64}$/ });
const dirSchema = lit(...DIRS_8);
const u8 = int({ min: 0, max: 255 });

// ------------------------------------------------------------------ camera

export const CameraSpec = refine(
  obj({
    cell_w: int({ min: 8, max: 1024 }),
    cell_h: int({ min: 8, max: 1024 }),
    /** Godot pivot inside the cell (cell centre minus sprite offset). */
    origin_px: tup(int(), int()),
    /** Last texel row a planted sole occupies; the continuous ground line is ground_y_px + 1. */
    ground_y_px: int(),
    metres_per_texel: num({ gt: 0 }),
    phi_deg: num({ min: -89, max: 89 }),
  }),
  (c) => (c.cell_w % 2 !== 0 ? 'cell_w must be even so X_0 = W/2 is an exact integer symmetry line' : c.ground_y_px >= c.cell_h - 1 ? 'ground_y_px must leave the border row free' : null),
);
export type CameraSpec = Infer<typeof CameraSpec>;

// ---------------------------------------------------------------- skeleton

export const BoneSpec = obj({
  name: str({ min: 1 }),
  /** Parent bone name, or null for the root. Parents must appear before children. */
  parent: nullable(str({ min: 1 })),
  /** Joint position in the parent joint frame at rest, metres. */
  rest_pos: vec3,
  /** Parent-relative rest orientation. Bone-local +Y runs from joint to tail. */
  rest_rot: quat,
  /** Rest length along bone-local +Y, metres. */
  length: num({ min: 0 }),
  limits: opt(obj({ swing_deg: num({ min: 0, max: 180 }), twist_deg: tup(num(), num()), hinge_deg: opt(tup(num(), num())) })),
});
export type BoneSpec = Infer<typeof BoneSpec>;

export const SocketSpec = obj({
  /** `CF_`-prefixed weapon socket or cloth anchor name. */
  name: str({ pattern: /^CF_[A-Za-z0-9_]+$/ }),
  bone: str({ min: 1 }),
  pos: vec3,
  rot: quat,
});
export type SocketSpec = Infer<typeof SocketSpec>;

export const SkeletonSpec = refine(obj({ id: idStr, bones: arr(BoneSpec, { min: 1 }), sockets: arr(SocketSpec) }), (s) => {
  const seen = new Set<string>();
  for (const b of s.bones) {
    if (seen.has(b.name)) return `duplicate bone ${b.name}`;
    if (b.parent !== null && !seen.has(b.parent)) return `bone ${b.name}: parent ${b.parent} must be declared first`;
    seen.add(b.name);
  }
  if (s.bones[0].parent !== null) return 'first bone must be the root (parent null)';
  for (const k of s.sockets) if (!seen.has(k.bone)) return `socket ${k.name}: unknown bone ${k.bone}`;
  return null;
});
export type SkeletonSpec = Infer<typeof SkeletonSpec>;

// --------------------------------------------------------------- rig preset

export const LoftRing = obj({
  bone: str({ min: 1 }),
  /** Position along the bone, 0 = joint, 1 = tail (may run slightly outside for caps). */
  s: num({ min: -0.5, max: 1.5 }),
  /** Superellipse half-extents in bone-local X and Z, metres. */
  rx: num({ gt: 0 }),
  rz: num({ gt: 0 }),
  /** Superellipse exponent (2 = ellipse, larger = squarer). */
  exponent: num({ min: 1, max: 12 }),
  /** Ring centre offset in bone-local X and Z, metres. */
  offset: tup(num(), num()),
  material: u8,
});
export type LoftRing = Infer<typeof LoftRing>;

export const TubeSpec = obj({
  id: idStr,
  occlusion_group: u8,
  part_class: u8,
  verts_per_ring: int({ min: 6, max: 64 }),
  rings: arr(LoftRing, { min: 2 }),
  cap_start: lit('round', 'flat', 'none'),
  cap_end: lit('round', 'flat', 'none'),
});
export type TubeSpec = Infer<typeof TubeSpec>;

export const AttireLayer = obj({
  id: idStr,
  kind: lit('paint', 'shell', 'attachment'),
  tube: opt(idStr),
  bone: opt(str({ min: 1 })),
  material: u8,
  /** Loft-space span: u along the tube (0..1), theta around it (degrees). */
  u_range: opt(tup(num(), num())),
  theta_range_deg: opt(tup(num(), num())),
  /** Shell layers only: normal offset in texels (>= 0.75) and ragged hem amplitude in px. */
  offset_texels: opt(num({ min: 0 })),
  hem_noise_px: opt(num({ min: 0 })),
  layer_priority: u8,
  part_class: opt(u8),
  seed: opt(int({ min: 0 })),
});
export type AttireLayer = Infer<typeof AttireLayer>;

export const SurfaceStroke = obj({
  id: idStr,
  tube: idStr,
  /** Polyline in loft space. */
  points: arr(obj({ u: num(), theta_deg: num() }), { min: 2 }),
  width_px: num({ gt: 0 }),
  material: u8,
  layer_priority: u8,
});
export type SurfaceStroke = Infer<typeof SurfaceStroke>;

export const CapsuleSpec = obj({ id: idStr, bone: str({ min: 1 }), a: vec3, b: vec3, radius: num({ gt: 0 }) });
export type CapsuleSpec = Infer<typeof CapsuleSpec>;

export const RigPreset = obj({
  id: idStr,
  skeleton: SkeletonSpec,
  cell: tup(int({ min: 8 }), int({ min: 8 })),
  metres_per_texel: num({ gt: 0 }),
  ramp_spec: idStr,
  tubes: arr(TubeSpec, { min: 1 }),
  layers: arr(AttireLayer),
  strokes: arr(SurfaceStroke),
  /** Collision capsules handed to cloth-sim (bone-local endpoints). */
  capsules: arr(CapsuleSpec),
  /** Rest pose as parent-relative rotations for named bones (unnamed bones use identity). */
  rest_pose: opt(rec(quat)),
});
export type RigPreset = Infer<typeof RigPreset>;

// ------------------------------------------------------------------ weapons

export const StrokeSpec = obj({
  id: idStr,
  /** Weapon-local endpoints, metres. */
  a: vec3,
  b: vec3,
  width_px: num({ gt: 0, max: 4 }),
  material: u8,
  layer_priority: u8,
  depth_test: bool(),
  dotted: opt(obj({ on_px: int({ min: 1, max: 255 }), off_px: int({ min: 1, max: 255 }) })),
});
export type StrokeSpec = Infer<typeof StrokeSpec>;

export const EmissionSpec = obj({
  id: idStr,
  kind: lit('core_segment', 'point_glow'),
  a: vec3,
  b: vec3,
  core_width_px: num({ min: 0 }),
  halo_radius_px: num({ min: 0 }),
  intensity: num({ min: 0, max: 1 }),
  /** Emissive ramp (material id) used for the `_e.png` sheet. */
  material: u8,
});
export type EmissionSpec = Infer<typeof EmissionSpec>;

export const SmearSpec = obj({
  /** Sub-frames sampled from the contracts cyclic spline on smear-flagged keys. */
  subframes: int({ min: 2, max: 32 }),
  /** Weapon-local points whose swept arc forms the crescent. */
  trail: arr(vec3, { min: 2 }),
  /** Continuous camera-plane arc bias, texels, so toward-camera swings never collapse to a line. */
  arc_bias_px: num({ min: 0 }),
  max_width_px: num({ gt: 0 }),
  material: u8,
});
export type SmearSpec = Infer<typeof SmearSpec>;

export const HaloOrbitSpec = obj({
  center_bone: str({ min: 1 }),
  center_offset: vec3,
  radius_m: num({ gt: 0 }),
  /** Exact integer orbit turns per loop. */
  turns_per_loop: int({ min: 1 }),
  tilt_deg: num({ min: 0, max: 89 }),
  /** Tilt azimuth precession turns per loop (1 keeps 0-degree-pitch cameras off a permanent edge-on line). */
  precession_turns_per_loop: int({ min: 1 }),
  ball_radius_m: num({ gt: 0 }),
  chain_links: int({ min: 1 }),
  head_clearance_m: num({ min: 0 }),
  counter_lean_deg: tup(num({ min: 0 }), num({ min: 0 })),
  /** 2.2.0, optional: 180-deg opposite tail counter-orb radius (metres) and morningstar spike count. */
  tail_orb_radius_m: opt(num({ min: 0 })),
  star_spikes: opt(int({ min: 0, max: 16 })),
});
export type HaloOrbitSpec = Infer<typeof HaloOrbitSpec>;

export const CrystalSpec = obj({
  id: idStr,
  kind: lit('blade', 'prism', 'sphere'),
  /** Weapon-local axis endpoints, metres. */
  a: vec3,
  b: vec3,
  half_width_m: num({ gt: 0 }),
  half_depth_m: num({ gt: 0 }),
  sides: int({ min: 3, max: 16 }),
  material: u8,
});
export type CrystalSpec = Infer<typeof CrystalSpec>;

export const WeaponSpec = obj({
  id: idStr,
  /** The single 3D bone socket (no per-direction tables, no scabbards). */
  socket: obj({ bone: str({ min: 1 }), pos: vec3, rot: quat }),
  crystals: arr(CrystalSpec),
  shafts: arr(StrokeSpec),
  emission: arr(EmissionSpec),
  smear: opt(SmearSpec),
  halo: opt(HaloOrbitSpec),
  /** Weapon-local tip used for the `weapon_tip` anchor and smear sampling. */
  tip: vec3,
  occlusion_group: u8,
});
export type WeaponSpec = Infer<typeof WeaponSpec>;

// ------------------------------------------------------------------- motion

export const MotionKey = obj({
  t_ms: int({ min: 0 }),
  /** Integer hold weight on base_tick_ms (default 1). */
  rel_duration: int({ min: 1 }),
  /** Root offset from the rest stance, integer texels along world [x, y, z]. */
  root_texels: tup(int(), int(), int()),
  /** Parent-relative pose rotations, one per entry of MotionClip.bones. */
  rot: arr(quat, { min: 1 }),
  flags: obj({ contact_l: bool(), contact_r: bool(), hit: bool(), smear: bool() }),
});
export type MotionKey = Infer<typeof MotionKey>;

export const MotionClip = refine(
  obj({
    id: idStr,
    fps: num({ gt: 0 }),
    base_tick_ms: int({ min: 1 }),
    periodic: bool(),
    /** Loop period (periodic) or total duration (one-shot), ms. */
    period_ms: int({ min: 1 }),
    /** World-space travel velocity the clip represents, m/s (cloth sees its negative as wind). */
    nominal_velocity: vec3,
    view_bias: num(),
    cell: tup(int({ min: 8 }), int({ min: 8 })),
    bones: arr(str({ min: 1 }), { min: 1 }),
    keys: arr(MotionKey, { min: 1 }),
    spring: opt(obj({ wn: num({ gt: 0 }), zeta: num({ min: 0 }) })),
  }),
  (c) => {
    if (c.period_ms % c.base_tick_ms !== 0) return 'period_ms must be a multiple of base_tick_ms';
    let prev = -1;
    for (const k of c.keys) {
      if (k.rot.length !== c.bones.length) return 'key.rot length must equal bones length';
      if (k.t_ms <= prev) return 'key t_ms must be strictly increasing';
      if (k.t_ms % c.base_tick_ms !== 0) return 'key t_ms must sit on base_tick_ms';
      prev = k.t_ms;
    }
    if (c.periodic && prev >= c.keys[0].t_ms + c.period_ms) return 'periodic keys must span less than one period';
    if (!c.periodic && prev > c.period_ms) return 'keys run past period_ms';
    for (let i = 1; i < c.keys.length; i++) {
      for (let b = 0; b < c.bones.length; b++) {
        const p = c.keys[i - 1].rot[b];
        const q = c.keys[i].rot[b];
        if (p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0) return `key ${i} bone ${c.bones[b]}: not hemisphere-continuous`;
      }
    }
    return null;
  },
);
export type MotionClip = Infer<typeof MotionClip>;

export const PosedRigTrack = refine(
  obj({
    clip_id: idStr,
    preset_id: idStr,
    periodic: bool(),
    period_ms: int({ min: 1 }),
    tick_ms: int({ min: 1 }),
    n_ticks: int({ min: 1 }),
    bones: arr(str({ min: 1 }), { min: 1 }),
    /** World joint positions, n_ticks * n_bones * 3, metres. */
    pos: typed(Float64Array, { multipleOf: 3 }),
    /** World joint rotations, n_ticks * n_bones * 4. */
    rot: typed(Float64Array, { multipleOf: 4 }),
    /** Tick index of each exported key frame. */
    key_ticks: arr(int({ min: 0 }), { min: 1 }),
    nominal_velocity: vec3,
    capsules: arr(CapsuleSpec),
  }),
  (t) => {
    if (t.period_ms !== t.tick_ms * t.n_ticks) return 'period_ms must equal tick_ms * n_ticks';
    if (t.pos.length !== t.n_ticks * t.bones.length * 3) return 'pos has the wrong length';
    if (t.rot.length !== t.n_ticks * t.bones.length * 4) return 'rot has the wrong length';
    for (const k of t.key_ticks) if (k >= t.n_ticks) return 'key tick out of range';
    return null;
  },
);
export type PosedRigTrack = Infer<typeof PosedRigTrack>;

// -------------------------------------------------------------------- cloth

export const ClothSpec = refine(
  obj({
    id: idStr,
    topology: lit('ladder', 'grid', 'chain'),
    /** Particle rows from the anchor down (rungs for a ladder). */
    rows: int({ min: 2, max: 64 }),
    /** Particles per row (2 for a ladder, 1 for a chain). */
    cols: int({ min: 1, max: 32 }),
    anchor: obj({ bone: str({ min: 1 }), /** Bone-local pin points, one per column. */ points: arr(vec3, { min: 1 }) }),
    seg_len_m: num({ gt: 0 }),
    particle_mass: num({ gt: 0 }),
    /** Hookean stretch stiffness (N/m) and velocity damping (1/s). */
    stretch_k: num({ gt: 0 }),
    /** Skip-1 bend spring stiffness (N/m). */
    bend_k: num({ min: 0 }),
    damping: num({ min: 0 }),
    twist_limit_deg: num({ gt: 0, max: 90 }),
    /** Hard tether clamp: max distance from the anchor as a ratio of rest path length. */
    tether_ratio: num({ min: 1 }),
    gravity: vec3,
    rest_hang: obj({ dir: vec3, k: num({ min: 0 }) }),
    aero: obj({ drag: num({ min: 0 }), lift: num({ min: 0 }) }),
    wind: obj({ base: vec3, curl_amp: num({ min: 0 }), curl_scale: num({ gt: 0 }), rho: num({ min: 0 }), seed: int({ min: 0 }) }),
    collision: obj({ margin_texels: num({ min: 0.5 }), friction: num({ min: 0, max: 1 }) }),
    render: obj({
      material_front: u8,
      material_back: u8,
      occlusion_group: u8,
      part_class: u8,
      layer_priority: u8,
      stroke_width_px: num({ gt: 0, max: 4 }),
      switch_group: int({ min: 1, max: 255 }),
    }),
    // ---- 2.1.0, all optional; absent = the solver default, so every 2.0.0 spec means the same thing.
    /** Damping ratio of the dashpot inside every spring (0 = undamped Hookean). Solver default 0.12. */
    spring_zeta: opt(num({ min: 0, max: 2 })),
    /** Width of the last row as a ratio of the anchor width, minus 1 (0.3 = hem 30% wider). */
    hem_flare: opt(num({ min: -0.9, max: 4 })),
    /** Pieces sharing `group` repel each other inside `distance_m` with a Hookean penalty `k` (N/m). */
    separation: opt(obj({ group: idStr, distance_m: num({ gt: 0 }), k: num({ gt: 0 }) })),
    /** Stiffness (N/m) of the skip-1 bend springs across the rows of a grid. Default: `bend_k`. */
    cross_bend_k: opt(num({ min: 0 })),
    /** How much of the anchor row's own curve every row of a grid keeps at rest: 0 = flat sheet, 1 = the arc it is pinned in. */
    row_curve: opt(num({ min: 0, max: 1000 })),
  }),
  (c) => {
    if (c.anchor.points.length !== c.cols) return 'anchor.points must have one entry per column';
    if (c.topology === 'ladder' && c.cols !== 2) return 'ladder topology needs cols = 2';
    if (c.topology === 'chain' && c.cols !== 1) return 'chain topology needs cols = 1';
    return null;
  },
);
export type ClothSpec = Infer<typeof ClothSpec>;

export const ClothBake = refine(
  obj({
    spec_id: idStr,
    clip_id: idStr,
    rows: int({ min: 2 }),
    cols: int({ min: 1 }),
    n_keys: int({ min: 1 }),
    key_ticks: arr(int({ min: 0 }), { min: 1 }),
    /** n_keys * rows * cols * 3 world positions (row-major), metres. */
    positions: typed(Float64Array, { multipleOf: 3 }),
    telemetry: obj({
      cycles: int({ min: 0 }),
      residual_texels: num({ min: 0 }),
      damping_scale: num({ gt: 0 }),
      period_doubling_detected: bool(),
      substeps_per_tick: int({ min: 1 }),
      tip_nyquist_ratio: num({ min: 0 }),
    }),
  }),
  (b) => (b.positions.length !== b.n_keys * b.rows * b.cols * 3 ? 'positions has the wrong length' : b.key_ticks.length !== b.n_keys ? 'key_ticks length must equal n_keys' : null),
);
export type ClothBake = Infer<typeof ClothBake>;

// ----------------------------------------------------------- palette & look

export const PaletteSpec = refine(obj({ id: idStr, colors: arr(hexColor, { min: 2, max: 255 }) }), (p) =>
  new Set(p.colors).size !== p.colors.length ? 'duplicate colours' : null,
);
export type PaletteSpec = Infer<typeof PaletteSpec>;

export const Ramp = obj({
  name: idStr,
  /** Palette indices from darkest to lightest. */
  indices: arr(u8, { min: 2, max: 8 }),
  emissive: bool(),
});
export type Ramp = Infer<typeof Ramp>;

export const RampSpec = refine(
  obj({
    id: idStr,
    palette: idStr,
    /** Material id = index into this array. */
    ramps: arr(Ramp, { min: 1, max: 255 }),
    /** Palette index for silhouette outline and occlusion ink. */
    outline: u8,
    ink: u8,
  }),
  (r) => (new Set(r.ramps.map((x) => x.name)).size !== r.ramps.length ? 'duplicate ramp names' : null),
);
export type RampSpec = Infer<typeof RampSpec>;

export const LookSpec = obj({
  id: idStr,
  style: lit('sakugra_pixel', 'carved_woodcut', 'cel_ink', 'portrait_chiaroscuro', 'dore_woodcut', 'obra_dinn'),
  shading_mode: lit('baked', 'relit_flat'),
  outline_mode: lit('outside', 'inside', 'none'),
  /** Key light direction in camera space (x right, y up, z toward the viewer), pointing from surface to light. */
  light_dir: vec3,
  ambient: num({ min: 0, max: 1 }),
  rim: num({ min: 0, max: 1 }),
  /** Texel is opaque when sub-sample coverage reaches this fraction. */
  coverage_threshold: num({ gt: 0, max: 1 }),
  crease_tau_px: num({ gt: 0 }),
  /** Owner score multiplier per PART_CLASS. */
  class_weights: arr(num({ gt: 0 }), { len: PART_CLASS_COUNT }),
  cluster_filter: bool(),
  emission_bayer: lit(2, 4),
});
export type LookSpec = Infer<typeof LookSpec>;

/**
 * A patch on a portrait cell (2.1.0 convention, no schema change): `clip_id: 'portrait'`,
 * `dir: 's'`, `frame: 0`. `geometry_hash` is what ties it to the pose.
 */
export const PixelPatch = obj({
  /** SHA-256 of the FrameScene the patch was painted on; a patch never applies to other geometry. */
  geometry_hash: sha,
  clip_id: idStr,
  dir: dirSchema,
  frame: int({ min: 0 }),
  edits: arr(obj({ x: int({ min: 0 }), y: int({ min: 0 }), /** Palette index, or -1 to erase. */ index: int({ min: -1, max: 254 }) }), { min: 1 }),
});
export type PixelPatch = Infer<typeof PixelPatch>;

// -------------------------------------------------------- manifest & report

const fileRef = obj({ path: str({ min: 1 }), sha256: sha });

export const ExportManifest = refine(
  obj({
    schema_version: lit(SCHEMA_VERSION),
    generator: lit('sakugra'),
    character: idStr,
    anim: idStr,
    weapon: nullable(idStr),
    /** 2.1.0, optional: every WeaponSpec id drawn, when a weapon is a set (twin blades). `weapon` stays the first id. */
    weapons: opt(arr(idStr, { min: 1 })),
    cell: tup(int({ min: 8 }), int({ min: 8 })),
    columns: int({ min: 1 }),
    rows: arr(dirSchema, { len: 8 }),
    origin_px: tup(int(), int()),
    ground_y_px: int(),
    metres_per_texel: num({ gt: 0 }),
    fps: num({ gt: 0 }),
    loop: bool(),
    base_tick_ms: int({ min: 1 }),
    rel_durations: arr(int({ min: 1 }), { min: 1 }),
    palette: idStr,
    palette_sha256: sha,
    look: idStr,
    shading_mode: lit('baked', 'relit_flat'),
    seed: int({ min: 0 }),
    files: obj({ diffuse: fileRef, normal: nullable(fileRef), emission: nullable(fileRef) }),
    /** SHA-256 of each column's FrameScene. */
    frame_scene_sha256: arr(sha, { min: 1 }),
    key_flags: arr(obj({ contact_l: bool(), contact_r: bool(), hit: bool(), smear: bool() }), { min: 1 }),
    /** anchors[name][row][column] = [x, y] cell-local texel, or [x, y, w, h] for boxes; null when absent. */
    anchors: rec(arr(arr(nullable(union(tup(int(), int()), tup(int(), int(), int(), int()))), { min: 1 }), { len: 8 })),
  }),
  (m) => {
    for (let i = 0; i < 8; i++) if (m.rows[i] !== DIRS_8[i]) return 'rows must equal DIRS_8';
    if (m.rel_durations.length !== m.columns) return 'rel_durations length must equal columns';
    if (m.frame_scene_sha256.length !== m.columns) return 'frame_scene_sha256 length must equal columns';
    if (m.key_flags.length !== m.columns) return 'key_flags length must equal columns';
    if (m.weapons && (m.weapon === null || m.weapons[0] !== m.weapon)) return 'weapons[0] must equal weapon';
    for (const k of Object.keys(m.anchors)) for (const row of m.anchors[k]) if (row.length !== m.columns) return `anchors.${k}: each row needs one entry per column`;
    return null;
  },
);
export type ExportManifest = Infer<typeof ExportManifest>;

export const GATE_NAMES = [
  'stripcheck_rows',
  'cross_runtime_sha256',
  'orphans_and_clearance',
  'limb_width_and_seams',
  'motion_8dir',
  'loop_fixed_point',
  'normals_and_light_sweep',
  'godot_calibration',
] as const;

export const GateResult = obj({
  /** 1..8, matching ARCHITECTURE.md Section 5. */
  id: int({ min: 1, max: 8 }),
  name: lit(...GATE_NAMES),
  status: lit('pass', 'fail', 'skip'),
  metrics: rec(union(num(), str(), bool())),
  failures: arr(str()),
});
export type GateResult = Infer<typeof GateResult>;

export const GateReport = refine(
  obj({
    schema_version: lit(SCHEMA_VERSION),
    tool: lit('sakugra-gate'),
    target: str({ min: 1 }),
    gates: arr(GateResult, { min: 1 }),
    pass: bool(),
  }),
  (r) => {
    for (const g of r.gates) {
      if (GATE_NAMES[g.id - 1] !== g.name) return `gate ${g.id} must be named ${GATE_NAMES[g.id - 1]}`;
      if (g.status === 'fail' && g.failures.length === 0) return `gate ${g.id}: fail needs at least one failure line`;
      if (g.status === 'pass' && g.failures.length > 0) return `gate ${g.id}: pass cannot carry failures`;
    }
    const allPass = r.gates.every((g) => g.status !== 'fail');
    return r.pass !== allPass ? 'pass must be true exactly when no gate failed' : null;
  },
);
export type GateReport = Infer<typeof GateReport>;

// ---------------------------------------------------------------- telemetry

/**
 * Sidecar `telemetry.json` written next to every export. It carries what the gates
 * cannot recover from pixels alone (3D ring widths, cloth convergence, the loop
 * closure re-render) in a form the gates can cross-check against the real files.
 */
export const ExportTelemetry = obj({
  schema_version: lit(SCHEMA_VERSION),
  /** Name of the recipe that reproduces this export (gate 2 re-runs it). */
  recipe: str({ min: 1 }),
  /** Cross-section width of every loft span over the whole clip, against its rest width. */
  limb_rings: arr(obj({ tube: idStr, ring: int({ min: 0 }), rest_width_m: num({ gt: 0 }), min_width_m: num({ min: 0 }) })),
  /** Occlusion-ink texel counts keyed "groupA-groupB" (ascending ids), summed over the sheet. */
  ink_pairs: rec(int({ min: 0 })),
  /** Intentionally thin texels (StrokeSpec pixels) exempt from the orphan gate: [row, column, x, y]. */
  flagged_texels: arr(tup(int({ min: 0 }), int({ min: 0 }), int({ min: 0 }), int({ min: 0 }))),
  /** Mesh/stroke decision per switch group, one entry per DIRS_8 row. */
  stroke_modes: rec(arr(lit('mesh', 'stroke'), { len: 8 })),
  cloth: arr(
    obj({
      spec_id: idStr,
      cycles: int({ min: 0 }),
      residual_texels: num({ min: 0 }),
      damping_scale: num({ gt: 0 }),
      period_doubling_detected: bool(),
      substeps_per_tick: int({ min: 1 }),
      tip_nyquist_ratio: num({ min: 0 }),
      // ---- 2.1.0, all optional: what the Phase 1 solver knows beyond the six numbers above.
      /** False for a one-shot clip (settled, then run forward once); gate 6 skips those. */
      periodic: opt(bool()),
      /** The orbit closed below tolerance inside the cycle budget. Gate 6 fails a piece that says false. */
      converged: opt(bool()),
      total_cycles: opt(int({ min: 0 })),
      damping_raises: opt(int({ min: 0 })),
      slow_contraction_detected: opt(bool()),
      overdamped_stall: opt(bool()),
      velocity_residual_texels: opt(num({ min: 0 })),
      settle_residual_texels: opt(num({ min: 0 })),
      substeps_for_travel: opt(int({ min: 1 })),
      substeps_for_stability: opt(int({ min: 1 })),
      max_bone_travel_per_substep_m: opt(num({ min: 0 })),
      min_capsule_radius_m: opt(num({ min: 0 })),
      contacts: opt(int({ min: 0 })),
      swept_contacts: opt(int({ min: 0 })),
      twist_clamps: opt(int({ min: 0 })),
      tether_clamps: opt(int({ min: 0 })),
      unsettled_substeps: opt(int({ min: 0 })),
      max_stretch_ratio: opt(num({ min: 0 })),
      min_separation_m: opt(num({ min: 0 })),
    }),
  ),
  /** 2.1.0, optional: least gap between the halo ball / chain and the head over the clip, against the required clearance (gate 3 checks it). */
  halo: opt(obj({ ball_gap_m: num(), chain_gap_m: num(), required_m: num({ min: 0 }) })),
  /**
   * 2.1.0, optional: cells [row, column] where every emitter was hidden by body or cloth and the
   * renderer's through-glow rule drew the emission (a dim dither along the hidden core).
   */
  occluded_emitter_cells: opt(arr(tup(int({ min: 0, max: 7 }), int({ min: 0 })))),
  /** Loop closure proof for periodic clips: SHA-256 of each row's column-0 cell RGBA after +T and +2T. */
  loop: nullable(obj({ frame0_after_T_sha256: arr(sha, { len: 8 }), frame0_after_2T_sha256: arr(sha, { len: 8 }), residual_2T_texels: num({ min: 0 }) })),
  /** Minimum changed texels between consecutive keys the clip claims in every direction. */
  motion_n_min: int({ min: 1 }),
  /** 2.2.0, optional: quantitative aesthetic readability telemetry for agentic critique. */
  critique: opt(
    obj({
      weapon_width_8dir_min_px: opt(num({ min: 0 })),
      vtaper_lat_to_waist_ratio: opt(num({ min: 0 })),
      silhouette_negative_space_px: opt(int({ min: 0 })),
      portrait_chiaroscuro_score: opt(num({ min: 0, max: 1 })),
    }),
  ),
});
export type ExportTelemetry = Infer<typeof ExportTelemetry>;

// ------------------------------------------------ 2.2.0 portrait, audio & stage

export const PortraitManifest = obj({
  schema_version: lit(SCHEMA_VERSION),
  generator: lit('sakugra'),
  kind: lit('portrait'),
  character: idStr,
  cell: tup(int({ min: 16 }), int({ min: 16 })),
  bust_cell: opt(tup(int({ min: 16 }), int({ min: 16 }))),
  strip_cell: opt(tup(int({ min: 16 }), int({ min: 16 }))),
  strip_grid: opt(tup(int({ min: 1 }), int({ min: 1 }))),
  look: idStr,
  palette: idStr,
  ramp: idStr,
  face: obj({
    source: lit('synthetic_landmarks', 'canonical_sculpt', 'mediapipe_capture'),
    seed: opt(int({ min: 0 })),
    relief: num({ min: 0 }),
    yaw_deg: num(),
    pitch_deg: num(),
    roll_deg: num(),
    mocap_blend: opt(num({ min: 0, max: 1 })),
    cheek_hollow: opt(num({ min: 0, max: 2 })),
    brow_veil: opt(num({ min: 0, max: 1 })),
    jaw_stubble: opt(num({ min: 0, max: 1 })),
    cranium_hair: opt(bool()),
    bayer_neck_fade: opt(bool()),
  }),
  geometry_hash: sha,
  opaque_texels: int({ min: 0 }),
  border_texels: int({ min: 0 }),
  landmarks_outside: int({ min: 0 }),
  chiaroscuro_score: opt(num({ min: 0, max: 1 })),
  files: obj({
    diffuse: fileRef,
    bust: opt(fileRef),
    talk_strip: opt(fileRef),
  }),
});
export type PortraitManifest = Infer<typeof PortraitManifest>;

export const AudioTransient = obj({
  t: num({ min: 0 }),
  strength: num({ min: 0, max: 1 }),
  kind: lit('chop_burst', 'kick', 'snare'),
});
export type AudioTransient = Infer<typeof AudioTransient>;

export const AudioAnalysisSpec = obj({
  duration: num({ gt: 0 }),
  waveformHz: int({ min: 1, max: 1000 }),
  waveform: arr(num({ min: 0, max: 2 })),
  envelopes: obj({
    fps: int({ min: 1, max: 240 }),
    sub: arr(num({ min: 0, max: 1 })),
    snare: arr(num({ min: 0, max: 1 })),
    pad: arr(num({ min: 0, max: 1 })),
  }),
  transients: arr(AudioTransient),
});
export type AudioAnalysisSpec = Infer<typeof AudioAnalysisSpec>;

export const FX_PARAM_KEYS = [
  'xeroxAmount',
  'asciiMix',
  'quadtreeMix',
  'datamoshSmear',
  'sliceTear',
  'negFlash',
  'selectiveGlow',
  'scanZScatter',
  'splitWipe',
] as const;
export type FxParamKey = (typeof FX_PARAM_KEYS)[number];

export const StageCurvePoint = obj({ t: num({ min: 0 }), v: num({ min: 0, max: 2 }) });
export type StageCurvePoint = Infer<typeof StageCurvePoint>;

export const StageFxModSpec = obj({
  base: num({ min: 0, max: 2 }),
  modSource: lit('none', 'sub', 'snare', 'pad'),
  modDepth: num({ min: -2, max: 2 }),
});
export type StageFxModSpec = Infer<typeof StageFxModSpec>;

export const StageFxRackSpec = obj({
  bypassRaw: bool(),
  /** Deterministic causal pre-roll window (frames at fps) so datamoshSmear is random-access scrub-safe. */
  causalPrerollFrames: int({ min: 0, max: 60 }),
  params: rec(StageFxModSpec),
  curves: rec(arr(StageCurvePoint)),
});
export type StageFxRackSpec = Infer<typeof StageFxRackSpec>;

export const StageCameraSpec = obj({
  id: idStr,
  name: str({ min: 1 }),
  position: vec3,
  target: vec3,
  fov: num({ gt: 5, max: 150 }),
  handheldShake: num({ min: 0, max: 2 }),
  rollDeg: num({ min: -90, max: 90 }),
});
export type StageCameraSpec = Infer<typeof StageCameraSpec>;

export const StageCameraCut = refine(
  obj({
    id: idStr,
    start: num({ min: 0 }),
    end: num({ gt: 0 }),
    cameraId: idStr,
    transition: lit('HARD_CUT', 'NEGATIVE_FLASH', 'DATAMOSH_BLEED'),
    beatSyncMode: opt(lit('transient', 'narrative_hold')),
    label: str({ min: 1 }),
  }),
  (c) => (c.end <= c.start ? 'cut end must be > start' : null),
);
export type StageCameraCut = Infer<typeof StageCameraCut>;

export const StageActorClip = obj({
  id: idStr,
  stateOrClip: str({ min: 1 }),
  start: num({ min: 0 }),
  duration: num({ gt: 0 }),
  inOffset: num({ min: 0 }),
  speed: num({ gt: 0, max: 8 }),
  loop: bool(),
});
export type StageActorClip = Infer<typeof StageActorClip>;

export const StageActorSpec = obj({
  id: idStr,
  name: str({ min: 1 }),
  renderMode: lit('SAKUGRA_ACTOR', 'HERO_HAND_ACTOR', 'DEPTH_SCAN_MESH', 'RAW_VIDEO_CARD'),
  character: opt(idStr),
  weapon: opt(nullable(idStr)),
  scale: num({ gt: 0, max: 5 }),
  position: vec3,
  endPosition: opt(vec3),
  rotation: vec3,
  accentHex: hexColor,
  extrudeDepth: opt(num({ min: 0, max: 2 })),
  zScatter: opt(num({ min: 0, max: 2 })),
  wireCage: opt(bool()),
  clips: arr(StageActorClip, { min: 1 }),
});
export type StageActorSpec = Infer<typeof StageActorSpec>;

export const StagePropSpec = obj({
  id: idStr,
  name: str({ min: 1 }),
  kind: lit('SHATTER_VESSEL', 'DOORWAY_PORTAL', 'CRT_DESK', 'SAVE_LANTERN'),
  position: vec3,
  rotation: vec3,
  scale: num({ gt: 0, max: 5 }),
  accentHex: hexColor,
  triggerTime: opt(num({ min: 0 })),
  shardCount: opt(int({ min: 4, max: 128 })),
  impulse: opt(num({ min: 0, max: 20 })),
  seed: opt(int({ min: 0 })),
});
export type StagePropSpec = Infer<typeof StagePropSpec>;

export const StageSceneDoc = refine(
  obj({
    schema_version: lit(SCHEMA_VERSION),
    slug: idStr,
    title: str({ min: 1 }),
    bpm: num({ gt: 20, max: 400 }),
    fps: int({ min: 12, max: 120 }),
    duration: num({ gt: 0, max: 600 }),
    aspect: lit('16:9', '9:16', '1:1'),
    audioFile: opt(nullable(str({ min: 1 }))),
    cameras: arr(StageCameraSpec, { min: 1 }),
    cameraCuts: arr(StageCameraCut, { min: 1 }),
    actors: arr(StageActorSpec),
    props: arr(StagePropSpec),
    fxRack: StageFxRackSpec,
  }),
  (doc) => {
    const camIds = new Set(doc.cameras.map((c) => c.id));
    for (const cut of doc.cameraCuts) {
      if (!camIds.has(cut.cameraId)) return `cut ${cut.id} references unknown camera ${cut.cameraId}`;
    }
    return null;
  },
);
export type StageSceneDoc = Infer<typeof StageSceneDoc>;

/** Compact Zero-AI Godot 4.7 playable MemoryStage export (CanonicalCast + pre-baked 2D/3D shards + .gdshader FX). */
export const MemoryStageSpec = obj({
  schema_version: lit(SCHEMA_VERSION),
  memory_id: idStr,
  title: str({ min: 1 }),
  viewport: tup(int({ min: 64 }), int({ min: 64 })),
  fps: int({ min: 12, max: 120 }),
  duration: num({ gt: 0 }),
  bpm: num({ gt: 20, max: 400 }),
  cuts: arr(
    obj({
      id: idStr,
      start: num({ min: 0 }),
      end: num({ gt: 0 }),
      transition: lit('HARD_CUT', 'NEGATIVE_FLASH', 'DATAMOSH_BLEED'),
      zoom: num({ gt: 0 }),
      pan_px: tup(num(), num()),
      roll_deg: num(),
      shake: num({ min: 0 }),
    }),
    { min: 1 },
  ),
  cast_tracks: arr(
    obj({
      id: idStr,
      character: idStr,
      weapon: nullable(idStr),
      anim: idStr,
      dir: dirSchema,
      start: num({ min: 0 }),
      duration: num({ gt: 0 }),
      start_px: tup(num(), num()),
      end_px: tup(num(), num()),
      scale: num({ gt: 0 }),
    }),
  ),
  shatter_props: arr(
    obj({
      id: idStr,
      kind: lit('SHATTER_VESSEL', 'DOORWAY_PORTAL', 'CRT_DESK', 'SAVE_LANTERN'),
      origin_px: tup(num(), num()),
      trigger_sec: num({ min: 0 }),
      accent_hex: hexColor,
      shards_count: int({ min: 0, max: 128 }),
      seed: int({ min: 0 }),
      impulse: num({ min: 0 }),
    }),
  ),
  fx_keyframes: rec(arr(StageCurvePoint)),
});
export type MemoryStageSpec = Infer<typeof MemoryStageSpec>;

// ------------------------------------------------ 2.3.0 cinema GPU, camera rigs & foley

export const TimeWarpPoint = obj({
  t: num({ min: 0 }),
  simTime: num({ min: 0 }),
});
export type TimeWarpPoint = Infer<typeof TimeWarpPoint>;

export const CinemaSplineControlPoint = obj({
  t: num({ min: 0 }),
  position: vec3,
  target: vec3,
  fov: opt(num({ gt: 5, max: 150 })),
  rollDeg: opt(num({ min: -180, max: 180 })),
});
export type CinemaSplineControlPoint = Infer<typeof CinemaSplineControlPoint>;

export const CINEMA_CAMERA_MODES = ['STATIC', 'SPLINE_DOLLY', 'BULLET_TIME_ORBIT', 'VERTIGO_DOLLY_ZOOM', 'WHIP_PAN'] as const;
export type CinemaCameraMode = (typeof CINEMA_CAMERA_MODES)[number];

export const CinemaCameraRigSpec = refine(
  obj({
    id: idStr,
    name: str({ min: 1 }),
    mode: lit(...CINEMA_CAMERA_MODES),
    position: vec3,
    target: vec3,
    fov: num({ gt: 5, max: 150 }),
    rollDeg: num({ min: -180, max: 180 }),
    spline: opt(arr(CinemaSplineControlPoint, { min: 2 })),
    orbitRadius: opt(num({ gt: 0, max: 500 })),
    orbitStartDeg: opt(num()),
    orbitEndDeg: opt(num()),
    orbitHeight: opt(num()),
    vertigoSubjectWidthM: opt(num({ gt: 0.05, max: 200 })),
    vertigoStartDistM: opt(num({ gt: 0.1, max: 500 })),
    vertigoEndDistM: opt(num({ gt: 0.1, max: 500 })),
    whipFromTarget: opt(vec3),
    whipToTarget: opt(vec3),
    focalDistM: opt(num({ gt: 0.05, max: 1000 })),
    apertureFStop: opt(num({ gt: 0.7, max: 32 })),
    shutterAngleDeg: opt(num({ min: 0, max: 360 })),
    envelopeMod: opt(
      obj({
        source: lit('none', 'sub', 'snare', 'pad'),
        fovBoostDeg: num({ min: -30, max: 30 }),
        shakeAmp: num({ min: 0, max: 2 }),
      }),
    ),
  }),
  (rig) => {
    if (rig.mode === 'SPLINE_DOLLY' && (!rig.spline || rig.spline.length < 2)) {
      return 'SPLINE_DOLLY camera rig requires spline with >= 2 control points';
    }
    if (rig.mode === 'VERTIGO_DOLLY_ZOOM' && (!rig.vertigoSubjectWidthM || !rig.vertigoStartDistM || !rig.vertigoEndDistM)) {
      return 'VERTIGO_DOLLY_ZOOM camera rig requires vertigoSubjectWidthM, vertigoStartDistM, and vertigoEndDistM';
    }
    return null;
  },
);
export type CinemaCameraRigSpec = Infer<typeof CinemaCameraRigSpec>;

export const CinemaCameraCut = refine(
  obj({
    id: idStr,
    start: num({ min: 0 }),
    end: num({ gt: 0 }),
    rigId: idStr,
    transition: lit('HARD_CUT', 'WHIP_BLUR', 'FLASH_CUT', 'ASCII_LOCK'),
    beatSyncMode: opt(lit('transient', 'narrative_hold')),
    label: str({ min: 1 }),
  }),
  (c) => (c.end <= c.start ? 'cut end must be > start' : null),
);
export type CinemaCameraCut = Infer<typeof CinemaCameraCut>;

export const CINEMA_MATERIAL_KINDS = [
  'PBR_STANDARD',
  'PBR_BRUSHED_METAL',
  'DISPERSIVE_GLASS',
  'VOLUMETRIC_FOG_VOLUME',
  'LASER_BEAM_VOLUMETRIC',
  'EMISSIVE_NEON',
] as const;
export type CinemaMaterialKind = (typeof CINEMA_MATERIAL_KINDS)[number];

export const CinemaMaterialSpec = obj({
  id: idStr,
  kind: lit(...CINEMA_MATERIAL_KINDS),
  albedoHex: hexColor,
  roughness: opt(num({ min: 0, max: 1 })),
  metallic: opt(num({ min: 0, max: 1 })),
  anisotropy: opt(num({ min: -1, max: 1 })),
  ior: opt(num({ gt: 1, max: 3 })),
  cauchyDispersion: opt(num({ min: 0, max: 0.25 })),
  emissionHex: opt(hexColor),
  emissionEnergy: opt(num({ min: 0, max: 64 })),
  fogDensity: opt(num({ min: 0, max: 4 })),
});
export type CinemaMaterialSpec = Infer<typeof CinemaMaterialSpec>;

export const CINEMA_NODE_KINDS = [
  'TERRAIN_HEIGHTFIELD',
  'CURVED_PLANET_ARC',
  'EXTRUDED_SKYLINE',
  'LATHE_REVOLUTION',
  'CHRONOGRAPH_WATCH',
  'CRYSTAL_PRISM',
  'VORONOI_SHATTER_BODY',
  'LASER_BEAM',
  'SAKUGRA_CAST_GLB',
  'HUD_CALLOUT',
] as const;
export type CinemaNodeKind = (typeof CINEMA_NODE_KINDS)[number];

export const CinemaNodeSpec = obj({
  id: idStr,
  name: str({ min: 1 }),
  kind: lit(...CINEMA_NODE_KINDS),
  position: vec3,
  rotation: vec3,
  scale: vec3,
  materialId: opt(idStr),
  seed: opt(int({ min: 0 })),
  visibleWindow: opt(tup(num({ min: 0 }), num({ gt: 0 }))),
  terrain: opt(
    obj({
      widthM: num({ gt: 0 }),
      depthM: num({ gt: 0 }),
      reliefM: num({ min: 0 }),
      boreTunnel: opt(obj({ radiusM: num({ gt: 0 }), axisZ: bool() })),
    }),
  ),
  planetArc: opt(
    obj({
      radiusM: num({ gt: 1 }),
      arcDeg: num({ gt: 1, max: 180 }),
      startMarker: opt(vec3),
      endMarker: opt(vec3),
    }),
  ),
  skyline: opt(
    obj({
      blocks: int({ min: 1, max: 256 }),
      maxHeightM: num({ gt: 0 }),
      spreadM: num({ gt: 0 }),
    }),
  ),
  lathe: opt(
    obj({
      profile: arr(tup(num({ min: 0 }), num()), { min: 2 }),
      segments: int({ min: 6, max: 96 }),
    }),
  ),
  shatter: opt(
    obj({
      triggerSimTime: num({ min: 0 }),
      shardCount: int({ min: 4, max: 256 }),
      impulse: num({ min: 0, max: 50 }),
    }),
  ),
  beam: opt(
    obj({
      from: vec3,
      to: vec3,
      radiusM: num({ gt: 0, max: 5 }),
      pulseHz: opt(num({ min: 0, max: 60 })),
    }),
  ),
  castGlb: opt(
    obj({
      character: idStr,
      weapon: opt(nullable(idStr)),
      glbRelPath: opt(str({ min: 1 })),
    }),
  ),
  hud: opt(
    obj({
      headline: str({ min: 1 }),
      subline: opt(str()),
      startSec: num({ min: 0 }),
      endSec: num({ gt: 0 }),
      anchorYFrac: opt(num({ min: 0.08, max: 0.88 })),
      silentReadSafe: opt(bool()),
    }),
  ),
});
export type CinemaNodeSpec = Infer<typeof CinemaNodeSpec>;

export const FOLEY_CUE_KINDS = [
  'watch_escapement_tick',
  'glass_shatter_heavy',
  'crystal_shards_settle',
  'rock_dynamite_blast',
  'granite_tunnel_crumble',
  'high_voltage_arc',
  'microwave_dish_servo',
  'mountain_altitude_wind',
  'cloth_whip_fast',
  'sub_braam_drop',
] as const;
export type FoleyCueKind = (typeof FOLEY_CUE_KINDS)[number];

export const ACOUSTIC_SPACES = [
  'tight_chronograph_booth',
  'blasted_rock_tunnel',
  'open_mountain_ridge',
  'vast_sanctuary',
] as const;
export type AcousticSpace = (typeof ACOUSTIC_SPACES)[number];

export const FoleyCueSpec = obj({
  id: idStr,
  kind: lit(...FOLEY_CUE_KINDS),
  startSec: num({ min: 0 }),
  durationSec: opt(num({ gt: 0, max: 60 })),
  gainDb: num({ min: -48, max: 12 }),
  pan: num({ min: -1, max: 1 }),
  pitchCents: opt(num({ min: -1200, max: 1200 })),
  space: opt(lit(...ACOUSTIC_SPACES)),
  followTimeWarp: opt(bool()),
});
export type FoleyCueSpec = Infer<typeof FoleyCueSpec>;

export const CinemaPostFxSpec = obj({
  bloomIntensity: num({ min: 0, max: 2 }),
  chromaticDispersion: num({ min: 0, max: 1 }),
  asciiEdgeMix: num({ min: 0, max: 1 }),
  beatGateAscii: bool(),
  shockwaveTimes: arr(num({ min: 0 })),
  vignette: num({ min: 0, max: 1 }),
});
export type CinemaPostFxSpec = Infer<typeof CinemaPostFxSpec>;

export const CinemaSceneDoc = refine(
  obj({
    schema_version: lit(SCHEMA_VERSION),
    slug: idStr,
    title: str({ min: 1 }),
    bpm: num({ gt: 20, max: 400 }),
    fps: int({ min: 24, max: 120 }),
    duration: num({ gt: 0, max: 600 }),
    aspect: lit('9:16', '16:9', '1:1'),
    audioFile: opt(nullable(str({ min: 1 }))),
    voiceoverActive: opt(bool()),
    acousticSpace: opt(lit(...ACOUSTIC_SPACES)),
    timeWarp: arr(TimeWarpPoint),
    materials: arr(CinemaMaterialSpec),
    cameraRigs: arr(CinemaCameraRigSpec, { min: 1 }),
    cameraCuts: arr(CinemaCameraCut, { min: 1 }),
    nodes: arr(CinemaNodeSpec, { min: 1 }),
    foleyCues: arr(FoleyCueSpec),
    postFx: CinemaPostFxSpec,
  }),
  (doc) => {
    const rigIds = new Set(doc.cameraRigs.map((r) => r.id));
    for (const cut of doc.cameraCuts) {
      if (!rigIds.has(cut.rigId)) return `cut ${cut.id} references unknown camera rig ${cut.rigId}`;
    }
    for (let i = 1; i < doc.timeWarp.length; i++) {
      if (doc.timeWarp[i].t < doc.timeWarp[i - 1].t) return 'timeWarp timestamps t must be non-decreasing';
    }
    return null;
  },
);
export type CinemaSceneDoc = Infer<typeof CinemaSceneDoc>;

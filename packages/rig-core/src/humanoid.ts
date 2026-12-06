/**
 * The Sakugra humanoid: the full Godot SkeletonProfileHumanoid skeleton (no fingers) and
 * the 4-tube welded loft body built from a BodyShape. Tube 1 is the trunk, one continuous
 * 14-vertex loft Hips -> Spine -> Chest -> UpperChest -> Neck -> Head with no waist, belt or
 * chest cut-line. Tubes 2..5 are the limbs, 12-vertex lofts that run on into the hand or the
 * foot, each with a rounded root cap sunk into the shoulder or hip cavity and its own
 * occlusion group (trunk, arm_l, arm_r, leg_l, leg_r).
 *
 * Frames: trunk bones are world-aligned (+Y up). Limb bones hang along -Y with bone-local
 * +Y from joint to tail, local X = world -X and local Z = world +Z, so a positive local-X
 * rotation swings a limb forward and a positive local-Z rotation moves it toward +X (the
 * character's left). Loft angle theta = 0 is local +X and theta = 90 is local +Z (the front).
 */
import { OCCLUSION_GROUP, PART_CLASS, RAMP_SPECS, RigPreset, assertValid, materialId, qConj, qMul, type BoneSpec, type CapsuleSpec, type LoftRing, type Quat, type TubeSpec } from '@sakugra/contracts';
import { QI, qChain, rx, rz } from './mathx.ts';

/** Proportions against the adult Capsule Man base (all multipliers, 1 = Capsule Man Frame B+). */
export interface BodyShape {
  /** Overall size: every length and girth is multiplied by this. */
  scale: number;
  /** Head size on top of `scale` (children carry a larger head). */
  head: number;
  /** Shoulder line and lat flare width. */
  shoulder: number;
  chest: number;
  waist: number;
  hip: number;
  /** Front-to-back depth of the trunk. */
  depth: number;
  /** Arm and leg girth. */
  arm: number;
  leg: number;
  /** Segment length multipliers on top of `scale`. */
  arm_len: number;
  leg_len: number;
  torso_len: number;
  /** Hand and foot size on top of `scale`. */
  extremity: number;
  /** Squareness of the chest ring (superellipse exponent). */
  chest_exponent: number;
}

/** Adult Capsule Man, Frame B+: narrow waist, cobra lat flare (~2:1 V-taper), square chest, +38% striker arms. */
export const FRAME_B_PLUS: BodyShape = {
  scale: 1,
  // Read at 96 px: the head, the trunk depth and the limbs carry a little more mass than life.
  head: 1.12,
  shoulder: 1.01,
  chest: 1.02,
  waist: 0.9,
  hip: 1,
  depth: 1.12,
  arm: 1.13,
  leg: 1.06,
  arm_len: 1,
  leg_len: 1,
  torso_len: 1,
  extremity: 1,
  chest_exponent: 3.4,
};

/** Ramp names the bare body is lofted in; attire layers paint over these. */
export interface BodyMaterials {
  skin: string;
  /** Hands and face use `skin` unless overridden. */
  hand?: string;
  /** Feet (bare unless a boot layer paints them). */
  foot?: string;
}

/** Stable part ids written to FrameScene triangles (one id per readable body part). */
export const PART = {
  torso: 1,
  head: 2,
  arm_l: 3,
  hand_l: 4,
  arm_r: 5,
  hand_r: 6,
  leg_l: 7,
  foot_l: 8,
  leg_r: 9,
  foot_r: 10,
  shell: 20,
  hair: 30,
  plate: 40,
  weapon: 100,
  weapon_b: 101,
  smear: 110,
  cloth: 200,
} as const;

export const TUBE_IDS = ['trunk', 'arm_l', 'arm_r', 'leg_l', 'leg_r'] as const;

/** Base segment lengths of adult Capsule Man, metres. */
const BASE = {
  hip_y: 0.96,
  hips: 0.1,
  spine: 0.12,
  chest: 0.13,
  upper_chest: 0.14,
  neck: 0.08,
  head: 0.24,
  clav: 0.16,
  clav_y: 0.1,
  clav_x: 0.03,
  upper_arm: 0.29,
  lower_arm: 0.26,
  hand: 0.1,
  hip_x: 0.088,
  hip_drop: 0.03,
  upper_leg: 0.44,
  lower_leg: 0.42,
  ankle: 0.07,
  foot: 0.158,
  toes: 0.07,
  arm_abduct_deg: 7,
};

const DOWN: Quat = [0, 0, 1, 0];
/** Foot bone pitch against the shin: the foot runs from the ankle down and forward to the ball. */
export const FOOT_PITCH_DEG = 71.565;
const TOE_PITCH_DEG = 90 - FOOT_PITCH_DEG;

export interface HumanoidDims {
  hip_y: number;
  upper_leg: number;
  lower_leg: number;
  ankle: number;
  upper_arm: number;
  lower_arm: number;
  hand: number;
  clav: number;
  head: number;
  /** Standing height to the crown, metres. */
  height: number;
  shoulder_half: number;
  hip_x: number;
}

/** Segment lengths for a shape (used by the pose solver and the presets). */
export function humanoidDims(s: BodyShape): HumanoidDims {
  const k = s.scale;
  const upper_leg = BASE.upper_leg * k * s.leg_len;
  const lower_leg = BASE.lower_leg * k * s.leg_len;
  const ankle = BASE.ankle * k * s.extremity;
  const hip_y = ankle + lower_leg + upper_leg + BASE.hip_drop * k;
  const t = k * s.torso_len;
  const head = BASE.head * k * s.head;
  return {
    hip_y,
    upper_leg,
    lower_leg,
    ankle,
    upper_arm: BASE.upper_arm * k * s.arm_len,
    lower_arm: BASE.lower_arm * k * s.arm_len,
    hand: BASE.hand * k * s.extremity,
    clav: BASE.clav * k * s.shoulder,
    head,
    height: hip_y + (BASE.hips + BASE.spine + BASE.chest + BASE.upper_chest + BASE.neck) * t + head,
    shoulder_half: (BASE.clav_x + BASE.clav) * k * s.shoulder,
    hip_x: BASE.hip_x * k * s.hip,
  };
}

function skeleton(id: string, s: BodyShape): RigPreset['skeleton'] {
  const d = humanoidDims(s);
  const k = s.scale;
  const t = k * s.torso_len;
  const bones: BoneSpec[] = [
    { name: 'Root', parent: null, rest_pos: [0, 0, 0], rest_rot: QI, length: 0 },
    { name: 'Hips', parent: 'Root', rest_pos: [0, d.hip_y, 0], rest_rot: QI, length: BASE.hips * t },
    { name: 'Spine', parent: 'Hips', rest_pos: [0, BASE.hips * t, 0], rest_rot: QI, length: BASE.spine * t, limits: { swing_deg: 25, twist_deg: [-20, 20] } },
    { name: 'Chest', parent: 'Spine', rest_pos: [0, BASE.spine * t, 0], rest_rot: QI, length: BASE.chest * t, limits: { swing_deg: 25, twist_deg: [-20, 20] } },
    { name: 'UpperChest', parent: 'Chest', rest_pos: [0, BASE.chest * t, 0], rest_rot: QI, length: BASE.upper_chest * t, limits: { swing_deg: 20, twist_deg: [-20, 20] } },
    { name: 'Neck', parent: 'UpperChest', rest_pos: [0, BASE.upper_chest * t, 0], rest_rot: QI, length: BASE.neck * t, limits: { swing_deg: 35, twist_deg: [-40, 40] } },
    { name: 'Head', parent: 'Neck', rest_pos: [0, BASE.neck * t, 0], rest_rot: QI, length: d.head, limits: { swing_deg: 35, twist_deg: [-45, 45] } },
  ];
  const side = (name: 'Left' | 'Right', sx: number): void => {
    // Clavicle: +Y runs from the sternum end out to the shoulder joint.
    const wClav = rz(-90 * sx);
    const wArm = qMul(DOWN, rz(BASE.arm_abduct_deg * sx));
    bones.push(
      { name: `${name}Shoulder`, parent: 'UpperChest', rest_pos: [sx * BASE.clav_x * k * s.shoulder, BASE.clav_y * t, 0], rest_rot: wClav, length: d.clav, limits: { swing_deg: 30, twist_deg: [-5, 5] } },
      { name: `${name}UpperArm`, parent: `${name}Shoulder`, rest_pos: [0, d.clav, 0], rest_rot: qMul(qConj(wClav), wArm), length: d.upper_arm, limits: { swing_deg: 170, twist_deg: [-90, 90] } },
      { name: `${name}LowerArm`, parent: `${name}UpperArm`, rest_pos: [0, d.upper_arm, 0], rest_rot: QI, length: d.lower_arm, limits: { swing_deg: 0, twist_deg: [-90, 90], hinge_deg: [0, 150] } },
      { name: `${name}Hand`, parent: `${name}LowerArm`, rest_pos: [0, d.lower_arm, 0], rest_rot: QI, length: d.hand, limits: { swing_deg: 80, twist_deg: [-20, 20] } },
    );
  };
  const leg = (name: 'Left' | 'Right', sx: number): void => {
    bones.push(
      { name: `${name}UpperLeg`, parent: 'Hips', rest_pos: [sx * d.hip_x, -BASE.hip_drop * k, 0], rest_rot: DOWN, length: d.upper_leg, limits: { swing_deg: 120, twist_deg: [-45, 45] } },
      { name: `${name}LowerLeg`, parent: `${name}UpperLeg`, rest_pos: [0, d.upper_leg, 0], rest_rot: QI, length: d.lower_leg, limits: { swing_deg: 0, twist_deg: [-10, 10], hinge_deg: [0, 150] } },
      { name: `${name}Foot`, parent: `${name}LowerLeg`, rest_pos: [0, d.lower_leg, 0], rest_rot: rx(FOOT_PITCH_DEG), length: BASE.foot * k * s.extremity, limits: { swing_deg: 50, twist_deg: [-15, 15] } },
      { name: `${name}Toes`, parent: `${name}Foot`, rest_pos: [0, BASE.foot * k * s.extremity, 0], rest_rot: rx(TOE_PITCH_DEG), length: BASE.toes * k * s.extremity, limits: { swing_deg: 50, twist_deg: [0, 0] } },
    );
  };
  side('Left', 1);
  side('Right', -1);
  leg('Left', 1);
  leg('Right', -1);
  const grip = d.hand * 0.5;
  return {
    id,
    bones,
    sockets: [
      // Hammer grip: the weapon's +Y leaves the fist toward the thumb side (bone-local +Z, forward at rest).
      { name: 'CF_Weapon_R', bone: 'RightHand', pos: [0, grip, 0], rot: rx(90) },
      { name: 'CF_Weapon_L', bone: 'LeftHand', pos: [0, grip, 0], rot: rx(90) },
      { name: 'CF_Halo', bone: 'UpperChest', pos: [0, 0.06 * t, -0.15 * k * s.depth], rot: QI },
      { name: 'CF_Scarf', bone: 'Neck', pos: [0, 0.02 * t, -0.07 * k], rot: QI },
      { name: 'CF_Cloak_L', bone: 'UpperChest', pos: [0.15 * k * s.shoulder, 0.13 * t, -0.1 * k * s.depth], rot: QI },
      { name: 'CF_Cloak_R', bone: 'UpperChest', pos: [-0.15 * k * s.shoulder, 0.13 * t, -0.1 * k * s.depth], rot: QI },
      { name: 'CF_Hair', bone: 'Head', pos: [0, d.head * 0.8, -0.09 * k * s.head], rot: QI },
    ],
  };
}

/** The five welded tubes of a shape, lofted in `mat` (attire layers repaint them). */
function tubes(s: BodyShape, mat: number, handMat: number, footMat: number): TubeSpec[] {
  const k = s.scale;
  const ring = (bone: string, at: number, rx_: number, rz_: number, exponent: number, material: number, oz = 0, ox = 0): LoftRing => ({ bone, s: at, rx: rx_, rz: rz_, exponent, offset: [ox, oz], material });
  const W = k; // widths scale with size; each ring also takes its own girth multiplier
  const dz = k * s.depth;
  const hd = k * s.head;
  const trunk: TubeSpec = {
    id: 'trunk',
    occlusion_group: OCCLUSION_GROUP.trunk,
    part_class: PART_CLASS.trunk,
    verts_per_ring: 14,
    rings: [
      ring('Hips', -0.42, 0.105 * W * s.hip, 0.085 * dz, 2.4, mat),
      ring('Hips', 0.1, 0.152 * W * s.hip, 0.108 * dz, 2.6, mat),
      ring('Hips', 0.85, 0.142 * W * s.hip, 0.102 * dz, 2.5, mat),
      // Narrow waist.
      ring('Spine', 0.55, 0.114 * W * s.waist, 0.09 * dz, 2.3, mat),
      ring('Chest', 0.2, 0.148 * W * s.chest, 0.104 * dz, 2.6, mat),
      // Cobra lat flare under a square pectoral shelf.
      ring('Chest', 0.9, 0.184 * W * s.chest * s.shoulder, 0.118 * dz, s.chest_exponent - 0.2, mat, 0.004 * dz),
      ring('UpperChest', 0.5, 0.198 * W * s.chest * s.shoulder, 0.12 * dz, s.chest_exponent, mat, 0.006 * dz),
      ring('UpperChest', 0.86, 0.165 * W * s.shoulder, 0.1 * dz, 2.8, mat),
      // Trapezius slope into the neck.
      ring('Neck', 0.12, 0.085 * W, 0.07 * dz, 2.2, mat),
      ring('Neck', 0.6, 0.054 * W, 0.058 * W, 2, mat),
      ring('Head', 0.05, 0.06 * hd, 0.074 * hd, 2.1, mat, 0.012 * hd),
      ring('Head', 0.33, 0.089 * hd, 0.1 * hd, 2.3, mat, 0.01 * hd),
      ring('Head', 0.68, 0.094 * hd, 0.106 * hd, 2.2, mat, 0.002 * hd),
      ring('Head', 0.93, 0.066 * hd, 0.078 * hd, 2, mat, -0.004 * hd),
    ],
    cap_start: 'round',
    cap_end: 'round',
  };
  const A = k * s.arm;
  const E = k * s.extremity;
  const arm = (name: 'Left' | 'Right', id: string, group: number): TubeSpec => ({
    id,
    occlusion_group: group,
    part_class: PART_CLASS.limb,
    verts_per_ring: 12,
    rings: [
      // Striker deltoid, bicep and brachioradialis: the +38% arm of Frame B+.
      ring(`${name}UpperArm`, 0, 0.062 * A, 0.066 * A, 2.1, mat),
      ring(`${name}UpperArm`, 0.24, 0.066 * A, 0.07 * A, 2.1, mat),
      ring(`${name}UpperArm`, 0.46, 0.062 * A, 0.067 * A, 2.1, mat, 0.003 * A),
      ring(`${name}UpperArm`, 0.6, 0.057 * A, 0.063 * A, 2.1, mat, 0.004 * A),
      ring(`${name}UpperArm`, 0.92, 0.046 * A, 0.05 * A, 2, mat),
      ring(`${name}LowerArm`, 0.1, 0.048 * A, 0.05 * A, 2, mat),
      ring(`${name}LowerArm`, 0.32, 0.053 * A, 0.05 * A, 2.1, mat),
      ring(`${name}LowerArm`, 0.7, 0.041 * A, 0.039 * A, 2, mat),
      ring(`${name}LowerArm`, 0.96, 0.033 * A, 0.03 * A, 2, mat),
      // A closed fist, big enough to read at 96 px.
      ring(`${name}Hand`, 0.18, 0.04 * E, 0.032 * E, 2.4, handMat),
      ring(`${name}Hand`, 0.55, 0.047 * E, 0.04 * E, 2.6, handMat, 0.004 * E),
      ring(`${name}Hand`, 0.95, 0.042 * E, 0.036 * E, 2.4, handMat, 0.006 * E),
    ],
    cap_start: 'round',
    cap_end: 'round',
  });
  const L = k * s.leg;
  const leg = (name: 'Left' | 'Right', id: string, group: number): TubeSpec => ({
    id,
    occlusion_group: group,
    part_class: PART_CLASS.limb,
    verts_per_ring: 12,
    rings: [
      ring(`${name}UpperLeg`, 0, 0.082 * L, 0.088 * L, 2.2, mat),
      ring(`${name}UpperLeg`, 0.3, 0.08 * L, 0.086 * L, 2.2, mat),
      ring(`${name}UpperLeg`, 0.65, 0.068 * L, 0.073 * L, 2.1, mat),
      ring(`${name}UpperLeg`, 0.93, 0.056 * L, 0.06 * L, 2, mat),
      ring(`${name}LowerLeg`, 0.08, 0.054 * L, 0.058 * L, 2, mat),
      ring(`${name}LowerLeg`, 0.34, 0.057 * L, 0.064 * L, 2.1, mat, -0.008 * L),
      ring(`${name}LowerLeg`, 0.7, 0.045 * L, 0.049 * L, 2, mat),
      ring(`${name}LowerLeg`, 0.95, 0.04 * L, 0.044 * L, 2, mat),
      // Foot: local +Z is the top of the foot, so a negative offset drops the sole to the ground.
      ring(`${name}Foot`, 0.12, 0.044 * E, 0.046 * E, 2.6, footMat, -0.014 * E),
      ring(`${name}Foot`, 0.6, 0.05 * E, 0.036 * E, 2.8, footMat, 0.004 * E),
      ring(`${name}Foot`, 1, 0.052 * E, 0.03 * E, 3, footMat, 0.006 * E),
      ring(`${name}Toes`, 0.55, 0.048 * E, 0.026 * E, 3, footMat, 0.004 * E),
      ring(`${name}Toes`, 0.95, 0.038 * E, 0.022 * E, 2.6, footMat, 0.002 * E),
    ],
    cap_start: 'round',
    cap_end: 'round',
  });
  return [trunk, arm('Left', 'arm_l', OCCLUSION_GROUP.arm_l), arm('Right', 'arm_r', OCCLUSION_GROUP.arm_r), leg('Left', 'leg_l', OCCLUSION_GROUP.leg_l), leg('Right', 'leg_r', OCCLUSION_GROUP.leg_r)];
}

/** Collision capsules a ClothSpec needs (bone-local endpoints), sized from the shape. */
function capsules(s: BodyShape, d: HumanoidDims): CapsuleSpec[] {
  const k = s.scale;
  const t = k * s.torso_len;
  const out: CapsuleSpec[] = [
    { id: 'pelvis', bone: 'Hips', a: [-0.06 * k * s.hip, 0, 0], b: [0.06 * k * s.hip, 0, 0], radius: 0.11 * k * s.depth },
    { id: 'waist', bone: 'Spine', a: [0, 0, 0], b: [0, BASE.spine * t, 0], radius: 0.105 * k * s.waist },
    { id: 'chest', bone: 'UpperChest', a: [-0.07 * k * s.chest, 0.02 * t, 0], b: [0.07 * k * s.chest, 0.02 * t, 0], radius: 0.13 * k * s.depth },
    { id: 'shoulders', bone: 'UpperChest', a: [-0.13 * k * s.shoulder, 0.1 * t, 0], b: [0.13 * k * s.shoulder, 0.1 * t, 0], radius: 0.09 * k * s.depth },
    { id: 'neck', bone: 'Neck', a: [0, 0, 0], b: [0, BASE.neck * t, 0], radius: 0.06 * k },
    { id: 'head', bone: 'Head', a: [0, d.head * 0.38, 0.004 * k], b: [0, d.head * 0.62, 0.004 * k], radius: 0.105 * k * s.head },
  ];
  for (const name of ['Left', 'Right'] as const) {
    const p = name === 'Left' ? 'l' : 'r';
    out.push(
      { id: `upper_arm_${p}`, bone: `${name}UpperArm`, a: [0, 0, 0], b: [0, d.upper_arm, 0], radius: 0.062 * k * s.arm },
      { id: `lower_arm_${p}`, bone: `${name}LowerArm`, a: [0, 0, 0], b: [0, d.lower_arm, 0], radius: 0.05 * k * s.arm },
      { id: `thigh_${p}`, bone: `${name}UpperLeg`, a: [0, 0, 0], b: [0, d.upper_leg, 0], radius: 0.082 * k * s.leg },
      { id: `shin_${p}`, bone: `${name}LowerLeg`, a: [0, 0, 0], b: [0, d.lower_leg, 0], radius: 0.056 * k * s.leg },
    );
  }
  return out;
}

export interface HumanoidOptions {
  id: string;
  shape: BodyShape;
  ramp_spec: string;
  materials: BodyMaterials;
  cell: [number, number];
  metres_per_texel?: number;
  /** Standing rest pose offsets (parent-relative), e.g. a hunch. */
  rest_pose?: Record<string, Quat>;
  /** User-defined named sockets (a scabbard on the hip, a quiver): `pos` is bone-local metres, `rot` defaults to identity. */
  extraSockets?: ExtraSocket[];
}

export interface ExtraSocket {
  name: string;
  bone: string;
  pos: [number, number, number];
  rot?: Quat;
}

/** A bare humanoid RigPreset: skeleton, the five welded tubes, cloth capsules. Attire is added by the cast presets. */
export function buildHumanoid(o: HumanoidOptions): RigPreset {
  const ramps = RAMP_SPECS[o.ramp_spec];
  if (!ramps) throw new Error(`unknown ramp spec ${o.ramp_spec}`);
  const skin = materialId(ramps, o.materials.skin);
  const d = humanoidDims(o.shape);
  const sk = skeleton(o.id, o.shape);
  for (const x of o.extraSockets ?? []) {
    if (!sk.bones.some((b) => b.name === x.bone)) throw new Error(`extra socket ${x.name}: unknown bone ${x.bone}`);
    if (sk.sockets.some((s) => s.name === x.name)) throw new Error(`extra socket ${x.name}: name already taken`);
    sk.sockets.push({ name: x.name, bone: x.bone, pos: [x.pos[0], x.pos[1], x.pos[2]], rot: x.rot ? [x.rot[0], x.rot[1], x.rot[2], x.rot[3]] : QI });
  }
  const preset: RigPreset = {
    id: o.id,
    skeleton: sk,
    cell: [o.cell[0], o.cell[1]],
    metres_per_texel: o.metres_per_texel ?? 0.026,
    ramp_spec: o.ramp_spec,
    tubes: tubes(o.shape, skin, materialId(ramps, o.materials.hand ?? o.materials.skin), materialId(ramps, o.materials.foot ?? o.materials.skin)),
    layers: [],
    strokes: [],
    capsules: capsules(o.shape, d),
    ...(o.rest_pose ? { rest_pose: o.rest_pose } : {}),
  };
  assertValid(RigPreset, preset, o.id);
  return preset;
}

/** Bone-local anchors a ClothSpec can pin to (cloth-sim builds the cloth; rig-core only says where it hangs). */
export interface ClothAnchors {
  /** Two pins at the back of the neck for the dual throat-scarf streamers. */
  scarf: { bone: string; points: [number, number, number][] };
  /** A row of pins across the shoulders for a cloak grid (5 columns). */
  cloak: { bone: string; points: [number, number, number][] };
  /** Three scalp pins for hair wind tufts. */
  hair: { bone: string; points: [number, number, number][] };
}

export function clothAnchors(preset: RigPreset): ClothAnchors {
  const sock = (n: string): { bone: string; pos: number[] } => {
    const k = preset.skeleton.sockets.find((x) => x.name === n);
    if (!k) throw new Error(`preset ${preset.id} has no socket ${n}`);
    return k;
  };
  const scarf = sock('CF_Scarf');
  const cl = sock('CF_Cloak_L');
  const cr = sock('CF_Cloak_R');
  const hair = sock('CF_Hair');
  const w = Math.abs(cl.pos[0]);
  const cloak: [number, number, number][] = [];
  for (let i = 0; i < 5; i++) {
    const f = i / 4;
    // A shallow arc: the middle pins sit further back, behind the trapezius.
    const bow = 1 - (2 * f - 1) * (2 * f - 1);
    cloak.push([cr.pos[0] + (cl.pos[0] - cr.pos[0]) * f, cl.pos[1] - 0.01 * bow, cl.pos[2] - 0.025 * bow]);
  }
  return {
    scarf: { bone: scarf.bone, points: [[-0.03, scarf.pos[1], scarf.pos[2]], [0.03, scarf.pos[1], scarf.pos[2]]] },
    cloak: { bone: cl.bone, points: cloak },
    hair: { bone: hair.bone, points: [[-0.05 * (w / 0.15), hair.pos[1], hair.pos[2]], [0, hair.pos[1] + 0.02, hair.pos[2] - 0.01], [0.05 * (w / 0.15), hair.pos[1], hair.pos[2]]] },
  };
}

export { qChain };

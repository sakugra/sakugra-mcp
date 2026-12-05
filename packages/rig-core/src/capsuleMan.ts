/** Capsule-Man: the Phase 0.5 tracer fixture (5 welded tubes, one light blade). */
import { OCCLUSION_GROUP, PART_CLASS, RAMP_SPECS, RigPreset, WeaponSpec, assertValid, materialId, qFromAxisAngle, DEG2RAD, type Quat, type MotionClip } from '@sakugra/contracts';

const I: Quat = [0, 0, 0, 1];
/** Limbs hang along -Y: bone-local +Y is down, local X is world -X, local Z is world +Z. */
const DOWN: Quat = [0, 0, 1, 0];
const M = (name: string): number => materialId(RAMP_SPECS.sakugra_ink, name);

export const CAPSULE_LEG = { upper: 0.46, lower: 0.46, hip_height: 0.92 };

export function capsuleManPreset(): RigPreset {
  const limb = (side: 'Left' | 'Right', x: number): RigPreset['skeleton']['bones'] => [
    { name: `${side}UpperArm`, parent: 'Spine', rest_pos: [x * 0.22, 0.27, 0], rest_rot: DOWN, length: 0.3 },
    { name: `${side}LowerArm`, parent: `${side}UpperArm`, rest_pos: [0, 0.3, 0], rest_rot: I, length: 0.3, limits: { swing_deg: 0, twist_deg: [-80, 80], hinge_deg: [5, 150] } },
    { name: `${side}UpperLeg`, parent: 'Hips', rest_pos: [x * 0.09, 0, 0], rest_rot: DOWN, length: CAPSULE_LEG.upper },
    { name: `${side}LowerLeg`, parent: `${side}UpperLeg`, rest_pos: [0, CAPSULE_LEG.upper, 0], rest_rot: I, length: CAPSULE_LEG.lower, limits: { swing_deg: 0, twist_deg: [-10, 10], hinge_deg: [5, 150] } },
  ];
  const arm = (side: 'Left' | 'Right', group: number): RigPreset['tubes'][number] => ({
    id: side === 'Left' ? 'arm_l' : 'arm_r',
    occlusion_group: group,
    part_class: PART_CLASS.limb,
    verts_per_ring: 12,
    rings: [
      { bone: `${side}UpperArm`, s: 0.02, rx: 0.055, rz: 0.055, exponent: 2, offset: [0, 0], material: M('tunic_charcoal') },
      { bone: `${side}UpperArm`, s: 0.5, rx: 0.055, rz: 0.055, exponent: 2, offset: [0, 0], material: M('tunic_charcoal') },
      { bone: `${side}UpperArm`, s: 0.9, rx: 0.05, rz: 0.05, exponent: 2, offset: [0, 0], material: M('skin') },
      { bone: `${side}LowerArm`, s: 0.1, rx: 0.05, rz: 0.05, exponent: 2, offset: [0, 0], material: M('skin') },
      { bone: `${side}LowerArm`, s: 0.6, rx: 0.045, rz: 0.045, exponent: 2, offset: [0, 0], material: M('skin') },
      { bone: `${side}LowerArm`, s: 1, rx: 0.042, rz: 0.042, exponent: 2, offset: [0, 0], material: M('skin') },
    ],
    cap_start: 'round',
    cap_end: 'round',
  });
  const leg = (side: 'Left' | 'Right', group: number): RigPreset['tubes'][number] => ({
    id: side === 'Left' ? 'leg_l' : 'leg_r',
    occlusion_group: group,
    part_class: PART_CLASS.limb,
    verts_per_ring: 12,
    rings: [
      { bone: `${side}UpperLeg`, s: 0.02, rx: 0.078, rz: 0.078, exponent: 2, offset: [0, 0], material: M('leather') },
      { bone: `${side}UpperLeg`, s: 0.5, rx: 0.072, rz: 0.072, exponent: 2, offset: [0, 0], material: M('leather') },
      { bone: `${side}UpperLeg`, s: 0.9, rx: 0.062, rz: 0.062, exponent: 2, offset: [0, 0], material: M('leather') },
      { bone: `${side}LowerLeg`, s: 0.1, rx: 0.062, rz: 0.062, exponent: 2, offset: [0, 0], material: M('boot_dark') },
      { bone: `${side}LowerLeg`, s: 0.6, rx: 0.054, rz: 0.054, exponent: 2, offset: [0, 0], material: M('boot_dark') },
      { bone: `${side}LowerLeg`, s: 1, rx: 0.054, rz: 0.06, exponent: 2.6, offset: [0, 0.01], material: M('boot_dark') },
    ],
    cap_start: 'round',
    cap_end: 'flat',
  });
  const preset: RigPreset = {
    id: 'capsule_man',
    skeleton: {
      id: 'capsule_man',
      bones: [
        { name: 'Root', parent: null, rest_pos: [0, 0, 0], rest_rot: I, length: 0 },
        { name: 'Hips', parent: 'Root', rest_pos: [0, CAPSULE_LEG.hip_height, 0], rest_rot: I, length: 0.2 },
        { name: 'Spine', parent: 'Hips', rest_pos: [0, 0.2, 0], rest_rot: I, length: 0.3 },
        { name: 'Head', parent: 'Spine', rest_pos: [0, 0.32, 0], rest_rot: I, length: 0.24 },
        ...limb('Left', 1),
        ...limb('Right', -1),
      ],
      sockets: [
        { name: 'CF_Weapon_R', bone: 'RightLowerArm', pos: [0, 0.3, 0], rot: qFromAxisAngle([1, 0, 0], 50 * DEG2RAD) },
        { name: 'CF_Scarf', bone: 'Spine', pos: [0, 0.27, -0.13], rot: I },
      ],
    },
    cell: [96, 96],
    metres_per_texel: 0.026,
    ramp_spec: 'sakugra_ink',
    tubes: [
      {
        id: 'trunk',
        occlusion_group: OCCLUSION_GROUP.trunk,
        part_class: PART_CLASS.trunk,
        verts_per_ring: 14,
        rings: [
          { bone: 'Hips', s: 0, rx: 0.15, rz: 0.11, exponent: 2.4, offset: [0, 0], material: M('tunic_charcoal') },
          { bone: 'Hips', s: 1, rx: 0.14, rz: 0.1, exponent: 2.4, offset: [0, 0], material: M('tunic_charcoal') },
          { bone: 'Spine', s: 0.5, rx: 0.16, rz: 0.11, exponent: 2.6, offset: [0, 0], material: M('tunic_charcoal') },
          { bone: 'Spine', s: 0.95, rx: 0.19, rz: 0.12, exponent: 2.8, offset: [0, 0], material: M('tunic_charcoal') },
          { bone: 'Head', s: -0.05, rx: 0.07, rz: 0.07, exponent: 2, offset: [0, 0], material: M('skin') },
          { bone: 'Head', s: 0.25, rx: 0.105, rz: 0.11, exponent: 2.2, offset: [0, 0], material: M('skin') },
          { bone: 'Head', s: 0.7, rx: 0.11, rz: 0.115, exponent: 2.2, offset: [0, 0], material: M('hair') },
          { bone: 'Head', s: 1, rx: 0.085, rz: 0.09, exponent: 2, offset: [0, 0], material: M('hair') },
        ],
        cap_start: 'round',
        cap_end: 'round',
      },
      arm('Left', OCCLUSION_GROUP.arm_l),
      arm('Right', OCCLUSION_GROUP.arm_r),
      leg('Left', OCCLUSION_GROUP.leg_l),
      leg('Right', OCCLUSION_GROUP.leg_r),
    ],
    layers: [],
    strokes: [],
    capsules: [
      { id: 'torso', bone: 'Spine', a: [0, -0.15, 0], b: [0, 0.25, 0], radius: 0.14 },
      { id: 'head', bone: 'Head', a: [0, 0.06, 0], b: [0, 0.18, 0], radius: 0.11 },
    ],
  };
  assertValid(RigPreset, preset, 'capsule_man');
  return preset;
}

/** One light blade: a 1 px living-light stroke with a core + Bayer halo emission. */
export function tracerBlade(): WeaponSpec {
  const w: WeaponSpec = {
    id: 'tracer_blade',
    socket: { bone: 'RightLowerArm', pos: [0, 0.3, 0], rot: qFromAxisAngle([1, 0, 0], 50 * DEG2RAD) },
    crystals: [],
    shafts: [{ id: 'blade', a: [0, 0.02, 0], b: [0, 0.8, 0], width_px: 1, material: M('moon_silver'), layer_priority: 6, depth_test: true }],
    emission: [{ id: 'core', kind: 'core_segment', a: [0, 0.02, 0], b: [0, 0.8, 0], core_width_px: 1, halo_radius_px: 2.5, intensity: 0.9, material: M('moon_silver') }],
    tip: [0, 0.8, 0],
    occlusion_group: OCCLUSION_GROUP.weapon,
  };
  assertValid(WeaponSpec, w, 'tracer_blade');
  return w;
}

/** A one-key clip holding the rest pose with the same timing as `like` (used for rest widths). */
export function restClip(like: MotionClip): MotionClip {
  return {
    ...like,
    id: `${like.id}_rest`,
    keys: [{ t_ms: 0, rel_duration: 1, root_texels: [0, 0, 0], rot: like.bones.map(() => [0, 0, 0, 1] as Quat), flags: { contact_l: true, contact_r: true, hit: false, smear: false } }],
  };
}

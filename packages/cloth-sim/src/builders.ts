/**
 * Named cloth builders. Each returns plain `ClothPiece` data (a contract `ClothSpec` plus the
 * Phase 1 `ClothExt` fields) for a given preset scale, hung from a bone-local anchor point the
 * caller takes from the rig preset's `CF_` sockets.
 *
 *   throatScarf  dual streamers (Variant 01): two 5 to 7 rung ladders tied at the nape
 *   cloak        one 5 x 6 grid across the shoulders
 *   hairTufts    `Hair B` wind tufts: 3-node chains on the head
 *
 * Tuning targets a 96 px adult (scale 1, 0.026 m per texel): a streamer is about 2.9 texels
 * wide, so it reads as a face when it is turned to the camera and hands off to a stroke when
 * it is edge-on.
 */
import { ClothSpec, OCCLUSION_GROUP, PART_CLASS, assertValid, cos, sin, type Vec3 } from '@sakugra/contracts';
import type { ClothPiece } from './types.ts';

export interface ClothBuildOptions {
  /** Preset scale: 1 is the adult figure. Lengths scale linearly, mass and drag with area. */
  scale?: number;
  /** Bone and bone-local point the piece hangs from (metres, already at the preset's scale). */
  anchor?: { bone: string; pos: Vec3 };
  /** Material ids (RampSpec indices) of the outer and inner face. */
  material_front: number;
  material_back?: number;
  /** Id prefix, so one character can carry several sets. */
  id?: string;
  /** First mesh/stroke switch group used by the pieces (each ribbon gets its own). */
  switch_group?: number;
  layer_priority?: number;
  seed?: number;
  /** Ambient wind in world space and the curl-noise part on top of it. */
  wind?: { base?: Vec3; curl_amp?: number; curl_scale?: number; rho?: number };
}

export interface ScarfOptions extends ClothBuildOptions {
  /** Rungs of the left and right streamer, each 5 to 7 (one number for both). Default [6, 7]. */
  rungs?: number | [number, number];
  /**
   * Tilts each streamer's two pins into a diagonal: the pin pair is turned by this angle in the
   * X-Y plane about its own midpoint (mirrored between the two streamers, so they fan out of
   * the knot). The pin spacing is unchanged. Default 0 (level pins).
   */
  pinAngleRad?: number;
}

export interface HairOptions extends ClothBuildOptions {
  /** Number of tufts, 1 to 5. Default 3. */
  count?: number;
}

const wind = (o: ClothBuildOptions, seed: number): ClothSpec['wind'] => ({
  base: o.wind?.base ?? [0, 0, 0],
  curl_amp: o.wind?.curl_amp ?? 0.35,
  curl_scale: o.wind?.curl_scale ?? 0.6,
  rho: o.wind?.rho ?? 0.6,
  seed,
});

function finish(spec: ClothSpec, ext: ClothPiece['ext']): ClothPiece {
  assertValid(ClothSpec, spec, spec.id);
  return { spec, ext };
}

/**
 * Dual throat-scarf streamers: two ladders hung side by side from the nape, a little apart
 * and of different length so they never read as one shape, each with its own wind seed and
 * switch group, kept from passing through each other by a Hookean penalty.
 */
export function throatScarf(o: ScarfOptions): ClothPiece[] {
  const s = o.scale ?? 1;
  const anchor = o.anchor ?? { bone: 'Spine', pos: [0, 0.285, -0.175] as Vec3 };
  const rungs = typeof o.rungs === 'number' ? [o.rungs, o.rungs] : (o.rungs ?? [6, 7]);
  for (const r of rungs) if (!(r >= 5 && r <= 7) || Math.floor(r) !== r) throw new Error('throatScarf: each streamer has 5 to 7 rungs');
  const width = 0.075 * s;
  const gap = 0.04 * s;
  const prefix = o.id ?? 'scarf';
  const group = o.switch_group ?? 1;
  const seed = o.seed ?? 11;
  const make = (side: 1 | -1, rows: number, idx: number): ClothPiece => {
    const inner = side * (gap / 2);
    const outer = side * (gap / 2 + width);
    // column 0 is always the character's right rail (-X), so both ribbons face the same way
    const xs = side > 0 ? [inner, outer] : [outer, inner];
    const pins = xs.map((x) => [anchor.pos[0] + x, anchor.pos[1], anchor.pos[2]] as Vec3);
    const tilt = (o.pinAngleRad ?? 0) * side;
    if (tilt !== 0) {
      const mx = (pins[0][0] + pins[1][0]) / 2, my = (pins[0][1] + pins[1][1]) / 2;
      const hx = (width / 2) * cos(tilt), hy = (width / 2) * sin(tilt);
      pins[0] = [mx - hx, my - hy, pins[0][2]];
      pins[1] = [mx + hx, my + hy, pins[1][2]];
    }
    return finish(
      {
        id: `${prefix}_${side > 0 ? 'l' : 'r'}`,
        topology: 'ladder',
        rows,
        cols: 2,
        anchor: { bone: anchor.bone, points: pins },
        seg_len_m: 0.07 * s,
        particle_mass: 0.02 * s * s,
        stretch_k: 600,
        bend_k: 26,
        damping: 5.5,
        twist_limit_deg: 35,
        tether_ratio: 1.08,
        gravity: [0, -9.81, 0],
        rest_hang: { dir: [side * 0.18, -1, -0.3], k: 0.25 },
        aero: { drag: 0.2 * s * s, lift: 0.22 * s * s },
        wind: wind(o, seed + idx),
        collision: { margin_texels: 0.6, friction: 0.25 },
        render: {
          material_front: o.material_front,
          material_back: o.material_back ?? o.material_front,
          occlusion_group: idx === 0 ? OCCLUSION_GROUP.cloth : OCCLUSION_GROUP.cloth_b,
          part_class: PART_CLASS.scarf,
          layer_priority: o.layer_priority ?? 5,
          stroke_width_px: 1,
          switch_group: group + idx,
        },
      },
      // the two inner rails are pinned exactly the separation distance apart
      { spring_zeta: 0.14, separation: { group: prefix, distance_m: gap, k: 60 } },
    );
  };
  return [make(1, rungs[0], 0), make(-1, rungs[1], 1)];
}

/** A 5 x 6 cloak: five columns pinned along the shoulder line, six rows down to the back of the thigh. */
export function cloak(o: ClothBuildOptions): ClothPiece[] {
  const s = o.scale ?? 1;
  const anchor = o.anchor ?? { bone: 'Spine', pos: [0, 0.27, -0.16] as Vec3 };
  // Shoulder arc: the outer columns sit forward of the centre, wrapping the upper back.
  const xs = [-0.19, -0.1, 0, 0.1, 0.19];
  const zs = [0.05, 0.012, 0, 0.012, 0.05];
  return [
    finish(
      {
        id: o.id ?? 'cloak',
        topology: 'grid',
        rows: 6,
        cols: 5,
        anchor: { bone: anchor.bone, points: xs.map((x, i) => [anchor.pos[0] + x * s, anchor.pos[1], anchor.pos[2] + zs[i] * s] as Vec3) },
        seg_len_m: 0.16 * s,
        particle_mass: 0.045 * s * s,
        stretch_k: 1200,
        bend_k: 40,
        damping: 6,
        twist_limit_deg: 35,
        tether_ratio: 1.06,
        gravity: [0, -9.81, 0],
        // the lean keeps the hem behind the thighs; the pull toward it is weak enough to let the
        // walk's own wind stream the cloak back
        rest_hang: { dir: [0, -1, -0.12], k: 0.75 },
        aero: { drag: 0.2 * s * s, lift: 0.3 * s * s },
        wind: wind(o, o.seed ?? 23),
        collision: { margin_texels: 0.6, friction: 0.35 },
        render: {
          material_front: o.material_front,
          material_back: o.material_back ?? o.material_front,
          occlusion_group: OCCLUSION_GROUP.cloth,
          part_class: PART_CLASS.attire,
          layer_priority: o.layer_priority ?? 4,
          stroke_width_px: 1,
          switch_group: o.switch_group ?? 3,
        },
      },
      // every row rests in a trough six times as deep as the shoulder arc it is pinned in: seen
      // from the side the cloak has a body, not the thickness of one texel
      { spring_zeta: 0.16, hem_flare: 0.3, row_curve: 6 },
    ),
  ];
}

/** `Hair B` wind tufts: short 3-node chains at the crown and the back of the head, drawn as strokes. */
export function hairTufts(o: HairOptions): ClothPiece[] {
  const s = o.scale ?? 1;
  const anchor = o.anchor ?? { bone: 'Head', pos: [0, 0.2, -0.09] as Vec3 };
  const count = o.count ?? 3;
  if (!(count >= 1 && count <= 5) || Math.floor(count) !== count) throw new Error('hairTufts: count is 1 to 5');
  const prefix = o.id ?? 'hair';
  const group = o.switch_group ?? 4;
  const seed = o.seed ?? 37;
  // Fan across the back of the crown: [x, y, z] offsets from the anchor and the rest direction.
  const fan: [number, number, number][] = [[0, 0, 0], [-0.05, -0.01, 0.015], [0.05, -0.01, 0.015], [-0.028, 0.02, 0.03], [0.028, 0.02, 0.03]];
  const out: ClothPiece[] = [];
  for (let i = 0; i < count; i++) {
    const f = fan[i];
    out.push(
      finish(
        {
          id: `${prefix}_tuft_${i}`,
          topology: 'chain',
          rows: 3,
          cols: 1,
          anchor: { bone: anchor.bone, points: [[anchor.pos[0] + f[0] * s, anchor.pos[1] + f[1] * s, anchor.pos[2] + f[2] * s]] },
          seg_len_m: 0.05 * s,
          particle_mass: 0.006 * s * s,
          stretch_k: 180,
          bend_k: 28,
          damping: 5,
          twist_limit_deg: 35,
          tether_ratio: 1.05,
          gravity: [0, -9.81, 0],
          // a tuft stands off the skull and droops: the rest direction leans back and out
          rest_hang: { dir: [f[0] * 6, -0.35, -1], k: 3.2 },
          aero: { drag: 0.035 * s * s, lift: 0.03 * s * s },
          wind: wind(o, seed + i),
          collision: { margin_texels: 0.5, friction: 0.3 },
          render: {
            material_front: o.material_front,
            material_back: o.material_back ?? o.material_front,
            occlusion_group: OCCLUSION_GROUP.hair,
            part_class: PART_CLASS.hair,
            layer_priority: o.layer_priority ?? 6,
            stroke_width_px: 1,
            switch_group: group + i,
          },
        },
        { spring_zeta: 0.2 },
      ),
    );
  }
  return out;
}

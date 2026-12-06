/**
 * One call that appends a whole posed character to a FrameScene: the swing-twist body lofts
 * with their paint, the shells, attachments, anatomy strokes and glows, the weapons through
 * their sockets, the crescent smears on smear-flagged keys, and the gameplay anchors.
 */
import {
  ANCHOR,
  BASE_TICK_MS,
  EMISSION_KIND,
  STROKE_FLAG,
  qMul,
  qRotate,
  splineRot,
  splineVec,
  vAdd,
  type FrameSceneBuilder,
  type MotionClip,
  type PosedRigTrack,
  type Quat,
  type RigPreset,
  type Vec3,
  type WeaponSpec,
} from '@sakugra/contracts';
import { appendAttachment, appendShell, appendSurfaceStroke, attireShader, shellTopU } from './attire.ts';
import { appendLoft, loftRings, measureLoft, rigIndex, type LoftOptions, type LoftRingEx } from './deform.ts';
import { PART } from './humanoid.ts';
import { castExtras, type CastExtras } from './presets.ts';
import { boneXf, toWorld, type BoneXf, type LimbRingTelemetry } from './rig.ts';
import { SMEAR_SUBFRAMES, SMEAR_SWITCH_BASE, WEAPON_SWITCH_BASE, type SheathedWeapon, appendSmear, appendWeaponEx, haloXf, loopPhase, weaponXf } from './weapons.ts';

const IDENT: Quat = [0, 0, 0, 1];

/**
 * Forward kinematics at arbitrary times through the shared cyclic C1 law: the same formulas
 * as `poseTrack`, but for any list of times (sub-frame smears, the +T and +2T loop proof).
 * The result has the PosedRigTrack layout with one "tick" per requested time.
 */
export function sampleTrack(preset: RigPreset, clip: MotionClip, times_ms: number[]): PosedRigTrack {
  const sk = preset.skeleton;
  const ix = rigIndex(preset);
  const nb = sk.bones.length;
  const times = clip.keys.map((k) => k.t_ms);
  const clipBone = sk.bones.map((b) => clip.bones.indexOf(b.name));
  const perBone: Quat[][] = clip.bones.map((_, bi) => clip.keys.map((k) => k.rot[bi] as Quat));
  const rootKeys = clip.keys.map((k) => k.root_texels.map((v) => v * preset.metres_per_texel));
  const n = times_ms.length;
  const pos = new Float64Array(n * nb * 3);
  const rot = new Float64Array(n * nb * 4);
  for (let t = 0; t < n; t++) {
    const ms = times_ms[t];
    const root = splineVec(times, rootKeys, clip.periodic, clip.period_ms, ms);
    for (let b = 0; b < nb; b++) {
      const spec = sk.bones[b];
      const pose = clipBone[b] >= 0 ? splineRot(times, perBone[clipBone[b]], clip.periodic, clip.period_ms, ms) : IDENT;
      const local = qMul(ix.restLocal[b], pose);
      let wp: Vec3;
      let wr: Quat;
      if (ix.parent[b] < 0) {
        wp = [spec.rest_pos[0] + root[0], spec.rest_pos[1] + root[1], spec.rest_pos[2] + root[2]];
        wr = local;
      } else {
        const o = (t * nb + ix.parent[b]) * 3;
        const q = (t * nb + ix.parent[b]) * 4;
        const pr: Quat = [rot[q], rot[q + 1], rot[q + 2], rot[q + 3]];
        wp = vAdd([pos[o], pos[o + 1], pos[o + 2]], qRotate(pr, spec.rest_pos as Vec3));
        wr = qMul(pr, local);
      }
      pos.set(wp, (t * nb + b) * 3);
      rot.set(wr, (t * nb + b) * 4);
    }
  }
  return {
    clip_id: clip.id,
    preset_id: preset.id,
    periodic: clip.periodic,
    period_ms: BASE_TICK_MS * n,
    tick_ms: BASE_TICK_MS,
    n_ticks: n,
    bones: sk.bones.map((b) => b.name),
    pos,
    rot,
    key_ticks: [0],
    nominal_velocity: [clip.nominal_velocity[0], clip.nominal_velocity[1], clip.nominal_velocity[2]],
    capsules: preset.capsules,
  };
}

export interface CharacterOptions {
  /** Extra attire geometry; defaults to the cast registry entry for preset.id. */
  extras?: CastExtras;
  loft?: LoftOptions;
  /** Weapons drawn through their sockets (two specs for the twin blades). */
  weapons?: SheathedWeapon[];
  /** Blade growth 0..1 (manifest clip); for the halo, the orbit reach (see `clipWeaponScale`). */
  weaponScale?: number;
  /** Time of this frame and loop period, for the halo orbit phase. */
  t_ms?: number;
  period_ms?: number;
  /**
   * Socket transforms of each weapon at the K smear sub-frames ending on this key (oldest
   * first); given only on smear-flagged keys. `smearSubframes` builds it from a clip.
   */
  smears?: BoneXf[][];
  /** Mark this frame's weapon reach as the hitbox anchor (hit-flagged keys). */
  hit?: boolean;
  /** Leave out attire (body only). */
  bare?: boolean;
  noAnchors?: boolean;
  /** Called with the names that could not be resolved: the preset id (no cast extras) or shell layers without params or tube. Drawing carries on without them. */
  onMissingExtras?: (missing: string[]) => void;
}

/**
 * Socket transforms of every weapon at K sub-frames ending on key `k` of a clip (oldest
 * first). A halo is sampled through its chain frame (`haloXf`) at the orbit phase of each
 * sub-frame; `scales` is the per-key weapon scale of the clip (`clipWeaponScale`), which for
 * the halo is the orbit reach and is interpolated across the sub-frames.
 */
export function smearSubframes(preset: RigPreset, clip: MotionClip, weapons: WeaponSpec[], k: number, subframes = SMEAR_SUBFRAMES, scales?: number[]): BoneXf[][] {
  const t1 = clip.keys[k].t_ms;
  // The interval that leads into this key: from the previous key, wrapping on a loop.
  const n = clip.keys.length;
  const prev = k > 0 ? clip.keys[k - 1].t_ms : clip.periodic ? clip.keys[n - 1].t_ms - clip.period_ms : t1;
  const times: number[] = [];
  for (let j = 0; j < subframes; j++) times.push(prev + ((t1 - prev) * (j + 1)) / subframes);
  const tr = sampleTrack(preset, clip, times);
  const s1 = scales?.[k] ?? 1;
  const s0 = k > 0 ? (scales?.[k - 1] ?? 1) : clip.periodic ? (scales?.[n - 1] ?? 1) : s1;
  return weapons.map((w) =>
    times.map((ms, j) => {
      if (!w.halo) return weaponXf(w, tr, j);
      const T = clip.period_ms;
      const phase = (((ms % T) + T) % T) / T;
      return haloXf(w, tr, j, phase, s0 + ((s1 - s0) * (j + 1)) / subframes);
    }),
  );
}

/** Append the body, attire, weapons, smears and anchors of a posed character. */
export function appendCharacter(b: FrameSceneBuilder, preset: RigPreset, track: PosedRigTrack, tick: number, o: CharacterOptions = {}): void {
  const extras = o.extras ?? castExtras(preset.id, o.onMissingExtras);
  const shade = o.bare ? undefined : attireShader(preset);
  const ringsByTube = new Map<string, LoftRingEx[]>();
  for (const tube of preset.tubes) {
    const rings = loftRings(preset, tube, track, tick, o.loft);
    ringsByTube.set(tube.id, rings);
    appendLoft(b, tube, rings, shade);
  }
  const mpt = preset.metres_per_texel;
  if (!o.bare) {
    const missing: string[] = [];
    for (const layer of preset.layers) {
      if (layer.kind !== 'shell') continue;
      const tube = preset.tubes.find((t) => t.id === layer.tube);
      const params = extras.shells.find((s) => s.id === layer.id);
      if (!tube || !params) {
        missing.push(layer.id);
        continue;
      }
      appendShell(b, preset, layer, params, tube, ringsByTube.get(tube.id)!, track, tick);
    }
    if (missing.length) o.onMissingExtras?.(missing);
    for (const a of extras.attachments) appendAttachment(b, a, track, tick);
    for (const s of preset.strokes) {
      const tube = preset.tubes.find((t) => t.id === s.tube);
      if (!tube) continue;
      // A line drawn where a shell covers the body rides on the shell, not under it.
      let lift = 0.35 * mpt;
      for (const l of preset.layers) {
        if (l.kind === 'shell' && l.tube === tube.id && s.points.every((p) => p.u <= shellTopU(preset, l, tube))) lift += (l.offset_texels ?? 0) * mpt;
      }
      appendSurfaceStroke(b, preset, s, tube, ringsByTube.get(tube.id)!, lift);
    }
    for (const g of extras.glows) {
      const p = toWorld(boneXf(track, tick, g.bone), g.pos);
      b.emission(EMISSION_KIND.point_glow, p, p, 1, g.radius_px, g.intensity, g.material);
      // The lit point itself, in the diffuse sheet.
      b.stroke(p, p, { partId: PART.head, occlusionGroup: 0, materialId: g.material, layerPriority: 7, partClass: 3, widthPx: 1, flags: STROKE_FLAG.depth_test | STROKE_FLAG.emissive });
    }
  }
  const weapons = o.weapons ?? [];
  const phase = o.period_ms ? loopPhase(o.t_ms ?? tick * track.tick_ms, o.period_ms) : 0;
  weapons.forEach((w, wi) => {
    appendWeaponEx(b, w, track, tick, { scale: o.weaponScale, phase, partId: wi === 0 ? PART.weapon : PART.weapon_b, switchBase: WEAPON_SWITCH_BASE + wi * 4, noAnchor: wi > 0 });
    if (o.smears?.[wi]) appendSmear(b, w, o.smears[wi], mpt, { partId: PART.smear + wi, switchGroup: SMEAR_SWITCH_BASE + wi });
  });
  if (o.noAnchors) return;
  appendCharacterAnchors(b, preset, track, tick);
  if (o.hit && weapons.length) {
    // Hitbox: the box swept by the weapon over the smear sub-frames (or its pose on this key).
    let lo: Vec3 = [Infinity, Infinity, Infinity];
    let hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    const grow = (p: Vec3): void => {
      lo = [Math.min(lo[0], p[0]), Math.min(lo[1], p[1]), Math.min(lo[2], p[2])];
      hi = [Math.max(hi[0], p[0]), Math.max(hi[1], p[1]), Math.max(hi[2], p[2])];
    };
    weapons.forEach((w, wi) => {
      const xfs = o.smears?.[wi] ?? [w.halo ? haloXf(w, track, tick, phase, o.weaponScale ?? 1) : weaponXf(w, track, tick)];
      // The halo's chain frame runs along local +Y with the ball at the spec radius.
      const tip: Vec3 = w.halo ? [0, w.halo.radius_m, 0] : (w.tip as Vec3);
      for (const xf of xfs) {
        if (!w.halo) grow(xf.pos);
        grow(toWorld(xf, tip));
      }
      if (w.halo) grow(toWorld(boneXf(track, tick, w.halo.center_bone), w.halo.center_offset));
    });
    b.anchorBox(ANCHOR.hitbox, lo, hi);
  }
}

/** Gameplay anchors of the full humanoid (hands at the grip, feet at the ankle, hurtbox around the trunk). */
export function appendCharacterAnchors(b: FrameSceneBuilder, preset: RigPreset, track: PosedRigTrack, tick: number): void {
  const has = (n: string): boolean => track.bones.includes(n);
  const len = (n: string): number => preset.skeleton.bones.find((x) => x.name === n)!.length;
  const at = (n: string, f: number): Vec3 => toWorld(boneXf(track, tick, n), [0, len(n) * f, 0]);
  b.anchorPoint(ANCHOR.root, boneXf(track, tick, track.bones[0]).pos);
  if (has('Head')) b.anchorPoint(ANCHOR.head_top, at('Head', 1));
  if (has('RightHand')) b.anchorPoint(ANCHOR.hand_r, at('RightHand', 0.5));
  if (has('LeftHand')) b.anchorPoint(ANCHOR.hand_l, at('LeftHand', 0.5));
  if (has('LeftFoot')) b.anchorPoint(ANCHOR.foot_l, at('LeftFoot', 0));
  if (has('RightFoot')) b.anchorPoint(ANCHOR.foot_r, at('RightFoot', 0));
  let r = 0;
  for (const c of preset.capsules) if (c.id === 'chest' || c.id === 'pelvis') r = Math.max(r, c.radius + Math.abs(c.a[0]));
  let lo: Vec3 = [Infinity, Infinity, Infinity];
  let hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const n of ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head', 'LeftFoot', 'RightFoot']) {
    if (!has(n)) continue;
    for (const p of [at(n, 0), at(n, 1)]) {
      lo = [Math.min(lo[0], p[0]), Math.min(lo[1], p[1]), Math.min(lo[2], p[2])];
      hi = [Math.max(hi[0], p[0]), Math.max(hi[1], p[1]), Math.max(hi[2], p[2])];
    }
  }
  b.anchorBox(ANCHOR.hurtbox, [lo[0] - r, Math.max(0, lo[1] - r), lo[2] - r], [hi[0] + r, hi[1], hi[2] + r]);
}

/** Gate 4 telemetry for a clip on the swing-twist loft (every tick of the track against the rest pose). */
export function limbRingTelemetry(preset: RigPreset, track: PosedRigTrack, rest: PosedRigTrack, loft?: LoftOptions): LimbRingTelemetry[] {
  return measureLoft(preset, track, rest, loft);
}

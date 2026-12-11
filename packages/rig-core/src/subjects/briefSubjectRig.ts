import {
  DEG2RAD, FrameSceneBuilder, PI, RAMP_SPECS, VIDEO_FPS, clamp01, cos, materialId, sin,
  type MotionClip, type RigPreset, type SubjectBriefSpec,
} from '@sakugra/contracts';
import { appendCharacter, sampleTrack } from '../character.ts';
import { gameplayClip, presetScale } from '../clips.ts';
import { buildHumanoid, clothAnchors, FRAME_B_PLUS, type BodyShape } from '../humanoid.ts';
import { ry } from '../mathx.ts';
import { Poser, assembleClip } from '../pose.ts';
import { poseKit } from '../poseKit.ts';
import { CAST_IDS, castRig, type CastId } from '../presets.ts';
import { WEAPONS } from '../weapons.ts';
import { appendBriefCape, CAPE_HISTORY_FRAMES } from './capeCloth.ts';
import { rasterizeBriefSubject, type BriefSubjectGbuffer } from './subjectRaster.ts';

type BriefAction = Exclude<NonNullable<SubjectBriefSpec['action']>, 'custom'>;

const ACTION_WORDS: readonly (readonly [BriefAction, RegExp])[] = [
  ['leap', /\b(?:leap(?:s|ed|ing|t)?|jump(?:s|ed|ing)?|bound(?:s|ed|ing)?)\b/],
  ['run', /\b(?:run(?:s|ning)?|ran|sprint(?:s|ed|ing)?|dash(?:es|ed|ing)?)\b/],
  ['slash', /\b(?:slash(?:es|ed|ing)?|lunge(?:s|d)?|lunging)\b/],
  ['turn', /\b(?:turn(?:s|ed|ing)?|pivot(?:s|ed|ing)?|spin(?:s|ning)?|spun)\b/],
];

/** Resolve character briefs and cast names without claiming unrelated poster ideas. */
export function inferSubjectBriefFromIdea(idea: string): SubjectBriefSpec | null {
  const prompt = idea.trim();
  const text = prompt.toLowerCase().replace(/[_-]+/g, ' ');
  if (!text) return null;
  const action = ACTION_WORDS.find(([, words]) => words.test(text))?.[0] ?? 'idle';
  const namedCast = CAST_IDS.find((id) => ` ${text.replace(/[^a-z0-9 ]/g, ' ')} `.includes(` ${id.replaceAll('_', ' ')} `));
  const capeCloth = /\b(?:cape[ds]?|cloak(?:s|ed)?|mantle(?:s)?|hooded)\b/.test(text);
  if (namedCast || /\b(?:knight|paladin)s?\b/.test(text)) {
    const castRef = namedCast ?? 'plate_armor_set';
    return { kind: 'vault_cast', castRef, prompt, action, capeCloth };
  }
  if (capeCloth) return { kind: 'caped_figure', prompt, action, capeCloth: true };
  const character = /\b(?:character|humanoid|hero(?:ine)?|performer|dancer|warrior|person|runner|parametric rig)s?\b/.test(text);
  const figurativeAction = action !== 'idle' && /\bfigures?\b/.test(text);
  const bareAction = text === action || (action !== 'idle' && !text.includes(' '));
  if (character || figurativeAction || bareAction) return { kind: 'parametric_rig', prompt, action };
  return null;
}

export interface BriefSubjectRenderOptions {
  /** Orthographic view azimuth in degrees. Default 48. */
  readonly yawDeg?: number;
  /** Shape multiplier overrides for parametric rigs. */
  readonly bodyShape?: Partial<BodyShape>;
}

const buildParametricRig = (shape: BodyShape): RigPreset => buildHumanoid({
  id: 'brief_humanoid', shape, ramp_spec: 'sakugra_ink', materials: { skin: 'skin' }, cell: [96, 96],
});
let defaultRig: RigPreset | undefined;

/** Anticipation, takeoff, airborne tuck, landing, and recovery on the ordinary humanoid skeleton. */
function leapClip(preset: RigPreset): MotionClip {
  const dims = poseKit.dims(preset);
  const keys = Array.from({ length: 7 }, (_, key) => {
    const u = clamp01((key - 1) / 4);
    const arc = 4 * u * (1 - u);
    const crouch = key === 0 || key === 5;
    const p = new Poser(preset);
    poseKit.torso(p, 9 + 18 * arc + (crouch ? 15 : 0), 12 * arc, -5 * arc);
    poseKit.head(p, -7 - 12 * arc, -6 * arc);
    const height = arc * 0.6 - (crouch ? 0.13 : 0);
    poseKit.stand(p, dims, height * dims.k / dims.mpt,
      { z: -0.17 - 0.37 * arc, lift: height + 0.12 * arc, pitch: 26 * arc, free: arc > 0 },
      { z: 0.20 + 0.28 * arc, lift: height + 0.27 * arc, pitch: 16 * arc, free: arc > 0 },
      0, (-0.60 + 1.20 * u) * dims.k / dims.mpt);
    poseKit.armFK(p, 'Left', -13 - 51 * arc, 18 + 12 * arc, 24 + 19 * arc);
    poseKit.armFK(p, 'Right', 17 + 53 * arc, 15 + 11 * arc, 44 + 15 * arc);
    p.coupleClavicles();
    return p.key({ contact_l: arc === 0, contact_r: arc === 0 });
  });
  return assembleClip(preset, { id: 'brief_leap', fps: 10, periodic: false, cell: preset.cell }, keys);
}

const motionCache = new WeakMap<RigPreset, Map<BriefAction, MotionClip>>();

function turnClip(preset: RigPreset): MotionClip {
  const dims = poseKit.dims(preset);
  const keys = Array.from({ length: 6 }, (_, key) => {
    const t = key / 5;
    const yaw = 76 * t * t * (3 - 2 * t);
    const look = 25 * sin(t * PI);
    const p = new Poser(preset).set('Hips', ry(yaw));
    poseKit.torso(p, 5, look * 0.4);
    poseKit.head(p, -3, look);
    poseKit.stand(p, dims, -1, { z: 0.10, yaw: yaw + 7 }, { z: -0.10 + 0.20 * t, yaw: yaw - 7 });
    poseKit.armFK(p, 'Left', -8, 13, 19);
    poseKit.armFK(p, 'Right', 8, 16, 23);
    return p.key();
  });
  return assembleClip(preset, { id: 'brief_turn', fps: 10, periodic: false, cell: preset.cell }, keys);
}

function motionFor(preset: RigPreset, action: BriefAction): MotionClip {
  let motions = motionCache.get(preset);
  if (!motions) motionCache.set(preset, motions = new Map());
  let clip = motions.get(action);
  if (!clip) {
    switch (action) {
      case 'leap': clip = leapClip(preset); break;
      case 'turn': clip = turnClip(preset); break;
      case 'run': clip = gameplayClip('run_armed', { preset }); break;
      case 'slash': clip = gameplayClip('crystal_slash', { preset }); break;
      case 'idle': clip = gameplayClip('idle_unarmed', { preset }); break;
    }
    motions.set(action, clip);
  }
  return clip;
}

/** Pose the existing welded capsule/superellipse lofts, drape the cape, and project both in one view. */
export function renderBriefSubjectGbuffer(
  subject: SubjectBriefSpec, width: number, height: number, frame: number, opts: BriefSubjectRenderOptions = {},
): BriefSubjectGbuffer {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1
    || !Number.isSafeInteger(frame) || frame < 0 || !Number.isFinite(opts.yawDeg ?? 0)) {
    throw new Error('brief subject requires positive integer dimensions, a nonnegative integer frame and finite yaw');
  }
  if (subject.kind !== 'caped_figure' && subject.kind !== 'parametric_rig' && subject.kind !== 'vault_cast') {
    throw new Error(`brief subject renderer does not handle ${subject.kind}`);
  }
  const action = subject.action ?? 'idle';
  if (action === 'custom') throw new Error('brief subject renderer requires a built-in pose action');
  const castRef = subject.kind === 'vault_cast' ? subject.castRef : subject.kind === 'caped_figure' ? 'ranger_cloak' : undefined;
  if (subject.kind === 'vault_cast' && !CAST_IDS.includes(castRef as CastId)) {
    throw new Error(`unknown brief subject cast: ${castRef}`);
  }
  const cast = castRef ? castRig(castRef as CastId) : undefined;
  const preset = cast?.preset ?? (opts.bodyShape
    ? buildParametricRig({ ...FRAME_B_PLUS, ...opts.bodyShape })
    : (defaultRig ??= buildParametricRig(FRAME_B_PLUS)));
  const scale = presetScale(preset);
  const cape = subject.capeCloth ?? (subject.kind === 'caped_figure' || castRef === 'ranger_cloak');
  const clip = motionFor(preset, action);
  const toMs = (f: number): number => (f * 1000) / VIDEO_FPS;
  const time = toMs(frame);
  const history = cape ? CAPE_HISTORY_FRAMES : 0;
  const times = Array.from({ length: history + 1 }, (_, i) => toMs(frame - history + i));
  const track = sampleTrack(preset, clip, times);
  const b = new FrameSceneBuilder(frame, time);
  const ramps = RAMP_SPECS[preset.ramp_spec];
  const weapons = action === 'slash' && ramps.ramps.some((ramp) => ramp.emissive)
    ? WEAPONS.moon_greatsword({ scale, ramp_spec: preset.ramp_spec }) : undefined;
  appendCharacter(b, preset, track, history, { extras: cast?.extras, weapons, t_ms: time, period_ms: clip.period_ms, noAnchors: true });
  if (cape) {
    const cloth = ramps.ramps.find((ramp) => /cloak|cloth|shawl|robe/.test(ramp.name)) ?? ramps.ramps[0];
    const trail = action === 'leap' ? 1 : action === 'run' ? 0.75 : 0.1;
    appendBriefCape(b, clothAnchors(preset).cloak, track, frame, scale, trail, materialId(ramps, cloth.name));
  }
  const azimuth = (opts.yawDeg ?? 48) * DEG2RAD;
  const c = cos(azimuth), s = sin(azimuth);
  const framing = action === 'leap' ? 3.15 : action === 'slash' ? 3.45 : 2.65;
  return rasterizeBriefSubject(b.finish(), width, height, {
    right: [c, 0, s],
    up: [0, 1, 0],
    toward: [-s, 0, c],
    centerY: scale * (action === 'leap' ? 1.22 : 0.96),
    pixelsPerUnit: Math.min(width, height) / (scale * framing),
    depthOffset: scale * 4,
  }, scale, preset.ramp_spec);
}

export { PART as BRIEF_SUBJECT_PARTS } from '../humanoid.ts';
export type { BriefSubjectGbuffer } from './subjectRaster.ts';
export type { SubjectBriefSpec } from '@sakugra/contracts';

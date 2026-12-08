/**
 * 4-Lane Deterministic Geometry & Subject Router.
 *
 * Routes natural-language briefs or structured subject specs onto one of four
 * deterministic 3D-to-2D geometry lanes:
 *   1. `portrait_head_sculpt`       — 4K PnP-clamped SDF head & bust sculpts
 *   2. `articulated_humanoid_mocap` — unified 3D lofted humanoid rigs & mocap clips
 *   3. `stateless_cloth_and_shards` — O(1) random-seek `renderAt(t)` drapery & Voronoi crystal weapons
 *   4. `sdf_hard_surface_prop`      — declarative CSG/SDF hard-surface props, architecture & set pieces
 *
 * Hard Law: Visual-hull orthographic silhouette carving (`ortho_hull`) is strictly
 * blocked from organic faces, curly hair silhouettes, and articulated acting characters,
 * even when explicitly requested in a brief.
 */
import { DIR_YAW_DEG, clamp01 } from '@sakugra/contracts';

export const GEOMETRY_LANES = [
  'portrait_head_sculpt',
  'articulated_humanoid_mocap',
  'stateless_cloth_and_shards',
  'sdf_hard_surface_prop',
] as const;

export type GeometryLane = (typeof GEOMETRY_LANES)[number];

export const SUBJECT_ATTACHMENT_SOCKETS = ['Head', 'RightHand', 'LeftHand', 'UpperChest', 'Ground'] as const;
export type SubjectAttachmentSocket = (typeof SUBJECT_ATTACHMENT_SOCKETS)[number];

export type SubjectCategoryHint =
  | 'portrait'
  | 'head'
  | 'bust'
  | 'character'
  | 'humanoid'
  | 'actor'
  | 'cloth'
  | 'scarf'
  | 'cloak'
  | 'crystal_weapon'
  | 'shards'
  | 'prop'
  | 'set_piece'
  | 'architecture'
  | 'foliage';

export type RequestedGeometryMethod =
  | 'ortho_hull'
  | 'head_sculpt'
  | 'humanoid_rig'
  | 'stateless_physics'
  | 'sdf_csg';

export interface SubjectSpecInput {
  prompt?: string;
  title?: string;
  category?: SubjectCategoryHint;
  tags?: readonly string[];
  /** Explicit flag indicating an organic human/creature face or articulated acting body. */
  organicFaceOrBody?: boolean;
  /** Caller-requested geometry method; `ortho_hull` is audited and blocked on organic subjects. */
  requestedMethod?: RequestedGeometryMethod;
  preferredSocket?: SubjectAttachmentSocket;
  isAnimated?: boolean;
  eightDirSheet?: boolean;
}

export type SubjectRouteInput = string | SubjectSpecInput;

export interface SocketGuidance {
  primarySocket: SubjectAttachmentSocket;
  allowedSockets: readonly SubjectAttachmentSocket[];
  /** True when the asset must project from one 3D bone socket across all 8 angles (no per-dir tables). */
  requiresSingle3dSocketTransform: boolean;
  /** True for manifested crystal weapons & streamers where physical scabbards/holsters are banned. */
  forbidsScabbardsAndPerDirTables: boolean;
}

export interface CameraFramingGuidance {
  mode: 'portrait_bust_3q' | 'isometric_8dir_actor' | 'isometric_8dir_vfx_prop' | 'turntable_or_8dir_prop';
  recommendedCellPx: 96 | 160 | 512;
  phiDeg: number;
  yawAnglesDeg: readonly number[];
  /** Restraint Law minimum negative space fraction (>= 0.22). */
  negativeSpaceMinRatio: number;
  /** Restraint Law post-impact / post-motion settle hold in frames. */
  settleHoldFrames: number;
  notes: string;
}

export interface SubjectRouteDecision {
  lane: GeometryLane;
  /** Deterministic normalized confidence in [0.5, 1.0]. */
  confidence: number;
  /** Whether 2-6 view signed-EDT orthographic visual-hull carving is permitted for this subject. */
  orthoHullAllowed: boolean;
  /** Non-null explanation whenever `orthoHullAllowed` is `false`. */
  orthoHullBlockedReason: string | null;
  /** Deterministic sorted list of matched lexical/structural signals. */
  matchedSignals: string[];
  socketGuidance: SocketGuidance;
  cameraFraming: CameraFramingGuidance;
  recommendedPipeline: string;
}

interface KeywordRule {
  token: string;
  weight: number;
}

const PORTRAIT_RULES: readonly KeywordRule[] = [
  { token: 'portrait', weight: 4.0 },
  { token: 'bust', weight: 3.6 },
  { token: 'head_sculpt', weight: 4.5 },
  { token: 'head sculpt', weight: 4.5 },
  { token: 'face', weight: 3.4 },
  { token: 'facial', weight: 3.4 },
  { token: 'curly', weight: 2.4 },
  { token: 'cheekbone', weight: 2.8 },
  { token: 'jawline', weight: 2.8 },
  { token: 'eyebrow', weight: 2.6 },
  { token: 'eyelid', weight: 2.6 },
  { token: 'nostril', weight: 2.6 },
  { token: 'lips', weight: 2.2 },
  { token: 'chin', weight: 2.2 },
  { token: 'headshot', weight: 3.6 },
  { token: 'selfie', weight: 3.2 },
  { token: 'visage', weight: 3.0 },
];

const HUMANOID_RULES: readonly KeywordRule[] = [
  { token: 'humanoid', weight: 4.2 },
  { token: 'character', weight: 3.6 },
  { token: 'actor', weight: 3.6 },
  { token: 'mocap', weight: 4.0 },
  { token: 'striker', weight: 3.2 },
  { token: 'vagabond', weight: 3.2 },
  { token: 'warrior', weight: 3.2 },
  { token: 'fighter', weight: 3.2 },
  { token: 'villager', weight: 3.2 },
  { token: 'knight', weight: 2.8 },
  { token: 'mage', weight: 2.8 },
  { token: 'ranger', weight: 2.8 },
  { token: 'locomotion', weight: 3.5 },
  { token: 'walk_cycle', weight: 3.5 },
  { token: 'walk cycle', weight: 3.5 },
  { token: 'run_cycle', weight: 3.5 },
  { token: 'run cycle', weight: 3.5 },
  { token: 'skeleton', weight: 2.8 },
  { token: 'biped', weight: 3.4 },
  { token: 'acting', weight: 3.0 },
  { token: 'full_body', weight: 3.4 },
  { token: 'full body', weight: 3.4 },
];

const CLOTH_SHARD_RULES: readonly KeywordRule[] = [
  { token: 'scarf', weight: 4.0 },
  { token: 'streamer', weight: 4.0 },
  { token: 'drapery', weight: 4.0 },
  { token: 'cloak', weight: 3.8 },
  { token: 'cape', weight: 3.8 },
  { token: 'ribbon', weight: 3.4 },
  { token: 'cloth', weight: 3.6 },
  { token: 'fabric', weight: 3.2 },
  { token: 'shawl', weight: 3.4 },
  { token: 'banner_cloth', weight: 3.4 },
  { token: 'voronoi', weight: 4.6 },
  { token: 'shard', weight: 4.0 },
  { token: 'crystal_blade', weight: 4.6 },
  { token: 'crystal blade', weight: 4.6 },
  { token: 'crystal greatsword', weight: 4.8 },
  { token: 'greatsword', weight: 3.6 },
  { token: 'war-javelin', weight: 4.2 },
  { token: 'war javelin', weight: 4.2 },
  { token: 'javelin', weight: 3.4 },
  { token: 'twin sabers', weight: 4.4 },
  { token: 'twin blades', weight: 4.2 },
  { token: 'halo flail', weight: 4.6 },
  { token: 'living-light', weight: 4.4 },
  { token: 'living light', weight: 4.4 },
  { token: 'shatter', weight: 3.6 },
  { token: 'reformation', weight: 3.8 },
];

const SDF_PROP_RULES: readonly KeywordRule[] = [
  { token: 'lantern', weight: 4.0 },
  { token: 'relic', weight: 3.8 },
  { token: 'prop', weight: 3.4 },
  { token: 'hard_surface', weight: 4.2 },
  { token: 'hard-surface', weight: 4.2 },
  { token: 'hard surface', weight: 4.2 },
  { token: 'pillar', weight: 3.6 },
  { token: 'column', weight: 3.4 },
  { token: 'altar', weight: 3.6 },
  { token: 'anvil', weight: 3.8 },
  { token: 'brazier', weight: 3.8 },
  { token: 'chest', weight: 3.0 },
  { token: 'crate', weight: 3.4 },
  { token: 'archway', weight: 3.6 },
  { token: 'gothic', weight: 2.8 },
  { token: 'chalice', weight: 3.6 },
  { token: 'astrolabe', weight: 3.8 },
  { token: 'compass', weight: 3.4 },
  { token: 'shield', weight: 3.4 },
  { token: 'pedestal', weight: 3.6 },
  { token: 'obelisk', weight: 3.8 },
  { token: 'foliage', weight: 3.2 },
  { token: 'planter', weight: 3.4 },
  { token: 'tuft', weight: 2.8 },
  { token: 'architecture', weight: 3.6 },
  { token: 'csg', weight: 4.0 },
  { token: 'sdf', weight: 3.2 },
];

const ORTHO_HULL_TOKENS: readonly string[] = [
  'ortho_hull',
  'ortho hull',
  'visual_hull',
  'visual hull',
  'silhouette carving',
  'orthographic carving',
];

function normalizeCorpus(spec: SubjectSpecInput): string {
  const parts: string[] = [];
  if (spec.title) parts.push(spec.title);
  if (spec.prompt) parts.push(spec.prompt);
  if (spec.category) parts.push(spec.category);
  if (spec.tags && spec.tags.length > 0) parts.push(spec.tags.join(' '));
  return parts.join(' ').toLowerCase().trim();
}

function hasPhrase(corpus: string, phrase: string): boolean {
  const idx = corpus.indexOf(phrase);
  if (idx < 0) return false;
  // Require token boundaries on ASCII letters/digits so 'face' does not match 'surface' or 'faceted'.
  const isWordChar = (ch: string): boolean => {
    if (!ch) return false;
    const c = ch.charCodeAt(0);
    return (c >= 97 && c <= 122) || (c >= 48 && c <= 57);
  };
  let pos = idx;
  while (pos >= 0) {
    const before = pos > 0 ? corpus[pos - 1] : '';
    const afterPos = pos + phrase.length;
    const after = afterPos < corpus.length ? corpus[afterPos] : '';
    if (!isWordChar(before) && !isWordChar(after)) return true;
    pos = corpus.indexOf(phrase, pos + 1);
  }
  return false;
}

function scoreRules(corpus: string, rules: readonly KeywordRule[], laneTag: string, signals: Set<string>): number {
  let score = 0;
  for (const r of rules) {
    if (hasPhrase(corpus, r.token)) {
      score += r.weight;
      signals.add(`${laneTag}:${r.token}`);
    }
  }
  return score;
}

function inferPropSocket(corpus: string, preferred?: SubjectAttachmentSocket): SocketGuidance {
  if (preferred) {
    return {
      primarySocket: preferred,
      allowedSockets: [preferred, 'Ground', 'RightHand', 'UpperChest', 'Head'].filter(
        (v, i, a) => a.indexOf(v) === i,
      ) as SubjectAttachmentSocket[],
      requiresSingle3dSocketTransform: preferred !== 'Ground',
      forbidsScabbardsAndPerDirTables: true,
    };
  }
  if (hasPhrase(corpus, 'crown') || hasPhrase(corpus, 'helm') || hasPhrase(corpus, 'helmet') || hasPhrase(corpus, 'mask') || hasPhrase(corpus, 'circlet')) {
    return {
      primarySocket: 'Head',
      allowedSockets: ['Head', 'Ground'],
      requiresSingle3dSocketTransform: true,
      forbidsScabbardsAndPerDirTables: true,
    };
  }
  if (hasPhrase(corpus, 'amulet') || hasPhrase(corpus, 'pauldron') || hasPhrase(corpus, 'brooch') || hasPhrase(corpus, 'crest') || hasPhrase(corpus, 'medallion')) {
    return {
      primarySocket: 'UpperChest',
      allowedSockets: ['UpperChest', 'Ground'],
      requiresSingle3dSocketTransform: true,
      forbidsScabbardsAndPerDirTables: true,
    };
  }
  if (
    hasPhrase(corpus, 'lantern') ||
    hasPhrase(corpus, 'torch') ||
    hasPhrase(corpus, 'chalice') ||
    hasPhrase(corpus, 'shield') ||
    hasPhrase(corpus, 'relic') ||
    hasPhrase(corpus, 'compass') ||
    hasPhrase(corpus, 'staff') ||
    hasPhrase(corpus, 'censer')
  ) {
    return {
      primarySocket: 'RightHand',
      allowedSockets: ['RightHand', 'LeftHand', 'Ground'],
      requiresSingle3dSocketTransform: true,
      forbidsScabbardsAndPerDirTables: true,
    };
  }
  return {
    primarySocket: 'Ground',
    allowedSockets: ['Ground', 'RightHand', 'UpperChest', 'Head'],
    requiresSingle3dSocketTransform: false,
    forbidsScabbardsAndPerDirTables: true,
  };
}

/**
 * Deterministically maps a natural-language brief or structured `SubjectSpecInput`
 * onto one of the 4 Sakugra geometry lanes, enforcing the organic visual-hull block
 * and returning socket + camera framing guidance.
 */
export function routeSubjectToGeometryLane(input: SubjectRouteInput): SubjectRouteDecision {
  const spec: SubjectSpecInput = typeof input === 'string' ? { prompt: input } : input;
  const corpus = normalizeCorpus(spec);
  const signals = new Set<string>();

  let sPortrait = scoreRules(corpus, PORTRAIT_RULES, 'portrait', signals);
  let sHumanoid = scoreRules(corpus, HUMANOID_RULES, 'humanoid', signals);
  let sClothShards = scoreRules(corpus, CLOTH_SHARD_RULES, 'cloth_shards', signals);
  let sProp = scoreRules(corpus, SDF_PROP_RULES, 'sdf_prop', signals);

  // Explicit category hints carry deterministic structural weight.
  switch (spec.category) {
    case 'portrait':
    case 'head':
    case 'bust':
      sPortrait += 6.0;
      signals.add(`category:${spec.category}`);
      break;
    case 'character':
    case 'humanoid':
    case 'actor':
      sHumanoid += 6.0;
      signals.add(`category:${spec.category}`);
      break;
    case 'cloth':
    case 'scarf':
    case 'cloak':
    case 'crystal_weapon':
    case 'shards':
      sClothShards += 6.0;
      signals.add(`category:${spec.category}`);
      break;
    case 'prop':
    case 'set_piece':
    case 'architecture':
    case 'foliage':
      sProp += 6.0;
      signals.add(`category:${spec.category}`);
      break;
    default:
      break;
  }

  const hasOrganicSignal =
    spec.organicFaceOrBody === true || sPortrait > 0 || sHumanoid > 0;

  const orthoHullRequested =
    spec.requestedMethod === 'ortho_hull' ||
    ORTHO_HULL_TOKENS.some((tok) => hasPhrase(corpus, tok));

  if (orthoHullRequested) {
    signals.add('requested:ortho_hull');
  }

  // Apply explicit method preference ONLY when compatible with the organic guardrail.
  if (spec.requestedMethod === 'head_sculpt') {
    sPortrait += 5.0;
    signals.add('method:head_sculpt');
  } else if (spec.requestedMethod === 'humanoid_rig') {
    sHumanoid += 5.0;
    signals.add('method:humanoid_rig');
  } else if (spec.requestedMethod === 'stateless_physics') {
    sClothShards += 5.0;
    signals.add('method:stateless_physics');
  } else if (spec.requestedMethod === 'sdf_csg' && !hasOrganicSignal) {
    sProp += 5.0;
    signals.add('method:sdf_csg');
  } else if (spec.requestedMethod === 'ortho_hull' && !hasOrganicSignal && sClothShards === 0) {
    sProp += 4.0;
  }

  if (spec.organicFaceOrBody === true) {
    signals.add('flag:organicFaceOrBody');
    if (sPortrait === 0 && sHumanoid === 0) {
      // Default bare organic flag to portrait head if head-focused, otherwise humanoid actor.
      if (spec.preferredSocket === 'Head') sPortrait += 4.0;
      else sHumanoid += 4.0;
    }
    // Never allow prop cues (like 'gothic' or 'ortho_hull') to hijack an organic face or acting character.
    sProp = 0;
  } else if (sPortrait >= 3.4 || sHumanoid >= 3.2) {
    // Organic face/character signals outrank hard-surface prop keywords when a character wears or holds gear,
    // unless the brief is explicitly dedicated to a standalone cloth/crystal weapon rig.
    if (orthoHullRequested) {
      sProp = 0;
    }
  }

  // Deterministic tie-breaking priority:
  // 1) portrait_head_sculpt (when portrait >= others and > 0)
  // 2) stateless_cloth_and_shards (when cloth/crystal weapon is the primary subject)
  // 3) articulated_humanoid_mocap
  // 4) sdf_hard_surface_prop (default clean hard-surface lane when no organic cues exist)
  const scores: readonly [GeometryLane, number][] = [
    ['portrait_head_sculpt', sPortrait],
    ['stateless_cloth_and_shards', sClothShards],
    ['articulated_humanoid_mocap', sHumanoid],
    ['sdf_hard_surface_prop', sProp],
  ];

  let bestLane: GeometryLane = 'sdf_hard_surface_prop';
  let bestScore = -1;
  let totalScore = 0;
  for (const [lane, sc] of scores) {
    totalScore += sc;
    if (sc > bestScore) {
      bestScore = sc;
      bestLane = lane;
    }
  }
  if (totalScore === 0) {
    bestLane = 'sdf_hard_surface_prop';
    signals.add('fallback:sdf_hard_surface_prop');
  }

  const confidence =
    totalScore <= 0
      ? 0.6
      : clamp01(0.55 + 0.45 * (bestScore / Math.max(bestScore, totalScore)));

  const matchedSignals = [...signals].sort();

  if (bestLane === 'portrait_head_sculpt') {
    return {
      lane: 'portrait_head_sculpt',
      confidence,
      orthoHullAllowed: false,
      orthoHullBlockedReason:
        'Visual-hull orthographic carving is blocked on organic faces, curly hair silhouettes, and portrait busts to prevent boxy silhouette drift; use the PnP-clamped 4K SDF head-sculpt lane.',
      matchedSignals,
      socketGuidance: {
        primarySocket: spec.preferredSocket ?? 'Head',
        allowedSockets: ['Head', 'UpperChest'],
        requiresSingle3dSocketTransform: true,
        forbidsScabbardsAndPerDirTables: true,
      },
      cameraFraming: {
        mode: 'portrait_bust_3q',
        recommendedCellPx: spec.eightDirSheet ? 160 : 512,
        phiDeg: 6,
        yawAnglesDeg: spec.eightDirSheet ? [...DIR_YAW_DEG] : [-15, 0, 15],
        negativeSpaceMinRatio: 0.28,
        settleHoldFrames: 4,
        notes: 'Frame bust with chin-safe neck continuation, +-7.5 deg yaw / +-4.5 deg pitch PnP pose clamp, and >= 28% negative space.',
      },
      recommendedPipeline: '4K Multigrid PnP-clamped SDF head sculpt',
    };
  }

  if (bestLane === 'articulated_humanoid_mocap') {
    return {
      lane: 'articulated_humanoid_mocap',
      confidence,
      orthoHullAllowed: false,
      orthoHullBlockedReason:
        'Visual-hull orthographic carving is blocked on articulated acting characters and humanoid rigs; use unified 3D lofted tubes with single-socket attachments.',
      matchedSignals,
      socketGuidance: {
        primarySocket: spec.preferredSocket ?? 'Ground',
        allowedSockets: ['Ground', 'RightHand', 'LeftHand', 'UpperChest', 'Head'],
        requiresSingle3dSocketTransform: true,
        forbidsScabbardsAndPerDirTables: true,
      },
      cameraFraming: {
        mode: 'isometric_8dir_actor',
        recommendedCellPx: 96,
        phiDeg: 0,
        yawAnglesDeg: [...DIR_YAW_DEG],
        negativeSpaceMinRatio: 0.22,
        settleHoldFrames: 4,
        notes: 'Unified 4-tube 3D-to-2D humanoid projection across all 8 yaw angles (0..315 deg) with >= 2px border margin and 4-frame settle holds.',
      },
      recommendedPipeline: 'poseTrack + unified 3D humanoid loft + single-socket props',
    };
  }

  if (bestLane === 'stateless_cloth_and_shards') {
    const isClothPrimary =
      hasPhrase(corpus, 'scarf') ||
      hasPhrase(corpus, 'streamer') ||
      hasPhrase(corpus, 'drapery') ||
      hasPhrase(corpus, 'cloak') ||
      hasPhrase(corpus, 'cape') ||
      hasPhrase(corpus, 'ribbon') ||
      spec.category === 'cloth' ||
      spec.category === 'scarf' ||
      spec.category === 'cloak';
    const isHalo = hasPhrase(corpus, 'halo');
    const primarySocket: SubjectAttachmentSocket =
      spec.preferredSocket ?? (isClothPrimary || isHalo ? 'UpperChest' : 'RightHand');

    return {
      lane: 'stateless_cloth_and_shards',
      confidence,
      orthoHullAllowed: false,
      orthoHullBlockedReason:
        'Visual-hull orthographic carving is blocked on dynamic cloth drapery and Voronoi crystal shard trajectories; evaluate stateless O(1) renderAt(t) 3D geometry instead.',
      matchedSignals,
      socketGuidance: {
        primarySocket,
        allowedSockets: isClothPrimary
          ? ['UpperChest', 'Head']
          : ['RightHand', 'LeftHand', 'UpperChest'],
        requiresSingle3dSocketTransform: true,
        forbidsScabbardsAndPerDirTables: true,
      },
      cameraFraming: {
        mode: 'isometric_8dir_vfx_prop',
        recommendedCellPx: 160,
        phiDeg: 0,
        yawAnglesDeg: [...DIR_YAW_DEG],
        negativeSpaceMinRatio: 0.22,
        settleHoldFrames: 4,
        notes: 'Stateless O(1) renderAt(t) evaluation across 8 isometric yaw angles with topological non-vanishing shard clusters, zero scabbards, and 4-frame settle damping.',
      },
      recommendedPipeline: isClothPrimary
        ? 'statelessCloth.renderAt(t) + analytical radial capsule clamp'
        : 'voronoiShardBlade.renderAt(t) + rasterizeScintillationFreeCrystalSheet',
    };
  }

  const propSocket = inferPropSocket(corpus, spec.preferredSocket);
  return {
    lane: 'sdf_hard_surface_prop',
    confidence,
    orthoHullAllowed: true,
    orthoHullBlockedReason: null,
    matchedSignals,
    socketGuidance: propSocket,
    cameraFraming: {
      mode: 'turntable_or_8dir_prop',
      recommendedCellPx: spec.eightDirSheet ? 96 : 160,
      phiDeg: 22.5,
      yawAnglesDeg: [...DIR_YAW_DEG],
      negativeSpaceMinRatio: 0.22,
      settleHoldFrames: 4,
      notes: 'Crease-preserving SDF/CSG mesh extraction (> 60 deg sharp dihedral normals) audited by lintSdfPropMesh across all 8 directions.',
    },
    recommendedPipeline: 'sdfForge.compileSdfPropRecipe + lintSdfPropMesh',
  };
}

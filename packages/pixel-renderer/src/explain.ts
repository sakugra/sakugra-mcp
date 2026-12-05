/**
 * explainTexel: why one texel of one cell looks the way it does.
 *
 * The cell is rendered again with a trace (per-pass snapshots), the texel's 8x8 sub-samples are
 * read back from the kernel's scratch buffers, and the ink measure is recomputed for the
 * texel's four neighbour pairs. Nothing is estimated: every number is the one the kernel used.
 */
import { vNormalize, type CameraSpec, type FrameScene, type LookSpec, type RampSpec } from '@sakugra/contracts';
import { KIND, RULE, TRANSPARENT, newCellTrace, type TracePass } from './kinds.ts';
import { SUB, acquireScratch } from './raster.ts';
import { renderCellWith, type CellResult, type StrokeModes } from './render.ts';
import { DEFAULT_OPTIONS, toneOf, type RenderOptions } from './shade.ts';

const KIND_NAMES = ['none', 'mesh', 'stroke', 'ink', 'outline', 'glow_stroke', 'patch'] as const;
export type KindName = (typeof KIND_NAMES)[number];
const RULE_NAMES: [number, string][] = Object.entries(RULE).map(([name, bit]) => [bit, name]);

export interface OwnerCandidate {
  part: number;
  /** Sub-samples of this part in the texel (of 64). */
  samples: number;
  part_class: number;
  class_weight: number;
  /** samples x class_weight: the resolver's score. */
  score: number;
  layer_priority: number;
  occlusion_group: number;
  material: number;
}

export interface InkPair {
  /** Where the neighbour is. */
  side: 'left' | 'right' | 'up' | 'down';
  neighbour: [number, number];
  /** Occlusion groups of this texel and of the neighbour. */
  groups: [number, number];
  /** The guiding normal (the one with the larger |n_z|) and whose it is. */
  n_star: [number, number, number];
  n_star_from: 'this' | 'neighbour';
  /** Depth of the neighbour minus depth of this texel, texels (positive = neighbour is nearer). */
  depth_step: number;
  /** D_guided = |n* . (P_B - P_A)|, texels. */
  d_guided: number;
  tau: number;
  /** Which texel of the pair the rule marks: the farther one, when D > tau. */
  marks: 'this' | 'neighbour' | 'nothing';
}

export interface TexelStage {
  pass: TracePass;
  kind: KindName;
  index: number | null;
  part: number;
}

export interface TexelExplanation {
  x: number;
  y: number;
  /** Final state. `index` and `emission` are palette indices, null when transparent. */
  kind: KindName;
  index: number | null;
  emission: number | null;
  /** Owner part (-1 when none), its occlusion group and material, as resolved from the mesh. */
  part: number;
  occlusion_group: number;
  material: number;
  material_name: string | null;
  /** Covered sub-samples of 64, the count the look needs, and whether the mesh made the texel opaque. */
  coverage: { samples: number; needed: number; opaque: boolean };
  /** Every part with a sample in the texel, winner first. */
  candidates: OwnerCandidate[];
  /** Mean depth of the owner's samples, texels (null off the mesh). */
  depth: number | null;
  normal: { raw: [number, number, number] | null; encoded: [number, number, number]; neutral: boolean };
  /** Tone under the look, the ramp step drawn and the ramp length (null off the mesh). */
  shading: { tone: number; step: number; steps: number } | null;
  /** The occlusion-ink measure against each 4-neighbour of another occlusion group. */
  ink: InkPair[];
  /** Names of the RULE flags set on the texel. */
  rules: string[];
  /** The diffuse texel after each pass that changed it. */
  history: TexelStage[];
  /** The same story in sentences, in pass order. */
  why: string[];
}

const f3 = (v: number): string => (Math.round(v * 1000) / 1000).toString();

/** Explain texel (x, y) of the cell `renderCellWith(scene, cam, dir, look, ramps, modes, opts)` renders. */
export function explainTexel(scene: FrameScene, cam: CameraSpec, dir: number, look: LookSpec, ramps: RampSpec, modes: StrokeModes, x: number, y: number, opts: RenderOptions = DEFAULT_OPTIONS): TexelExplanation {
  const W = cam.cell_w, H = cam.cell_h;
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= W || y >= H) throw new Error(`texel (${x}, ${y}) is outside the ${W}x${H} cell`);
  const trace = newCellTrace();
  const c: CellResult = renderCellWith(scene, cam, dir, look, ramps, modes, { ...opts, trace });
  const k = y * W + x;
  const rule = c.rule ? c.rule[k] : 0;
  const stage = (pass: TracePass) => trace.stages.find((s) => s.pass === pass);
  const resolved = stage('resolve')!;
  const tDepth = trace.depth!, tGroup = trace.group!, tMat = trace.material!;
  const why: string[] = [];

  // ---- resolver: read the texel's 64 sub-samples back from the kernel's scratch
  const S = acquireScratch(W, H, scene.indices.length / 3);
  const byPart = new Map<number, OwnerCandidate>();
  let covered = 0;
  for (let j = 0; j < SUB; j++) {
    for (let i = 0; i < SUB; i++) {
      const t = S.tri[(y * SUB + j) * S.sw + x * SUB + i];
      if (t < 0) continue;
      covered++;
      const id = scene.triPartId[t];
      let cand = byPart.get(id);
      if (!cand) {
        const cls = scene.triPartClass[t];
        cand = { part: id, samples: 0, part_class: cls, class_weight: look.class_weights[cls], score: 0, layer_priority: scene.triLayerPriority[t], occlusion_group: scene.triOcclusionGroup[t], material: scene.triMaterialId[t] };
        byPart.set(id, cand);
      }
      cand.samples++;
      if (scene.triLayerPriority[t] > cand.layer_priority) cand.layer_priority = scene.triLayerPriority[t];
    }
  }
  const candidates = [...byPart.values()];
  for (const cand of candidates) cand.score = cand.samples * cand.class_weight;
  candidates.sort((a, b) => b.score - a.score || b.layer_priority - a.layer_priority || a.part - b.part);
  const needed = Math.ceil(look.coverage_threshold * SUB * SUB);
  const meshOpaque = resolved.kind[k] === KIND.mesh;
  if (covered === 0) why.push('no mesh sample falls in this texel');
  else if (!meshOpaque) why.push(`coverage ${covered}/64 is below the ${needed} the look needs (threshold ${look.coverage_threshold}): the mesh leaves it transparent`);
  else {
    const w = candidates[0];
    let s = `coverage ${covered}/64 >= ${needed}: opaque. Owner is part ${w.part}: ${w.samples} samples x class weight ${w.class_weight} = ${f3(w.score)}`;
    if (candidates.length > 1) {
      const r = candidates[1];
      if (r.score < w.score) s += `, ahead of part ${r.part} (${r.samples} x ${r.class_weight} = ${f3(r.score)})`;
      else if (r.layer_priority < w.layer_priority) s += `, tied with part ${r.part} on score and ahead on layer priority (${w.layer_priority} over ${r.layer_priority})`;
      else s += `, tied with part ${r.part} on score and layer priority; the lower part id wins`;
    }
    why.push(s);
  }

  // ---- shading
  let shading: TexelExplanation['shading'] = null;
  let raw: [number, number, number] | null = null;
  if (meshOpaque) {
    raw = [c.rawNormal[k * 3], c.rawNormal[k * 3 + 1], c.rawNormal[k * 3 + 2]];
    const light = vNormalize([look.light_dir[0], look.light_dir[1], look.light_dir[2]]);
    const steps = ramps.ramps[tMat[k]].indices.length;
    shading = { tone: toneOf(look, light, raw[0], raw[1], raw[2]), step: c.shade[k], steps };
    let s = `shading (${look.style}, ${look.shading_mode}): normal (${raw.map(f3).join(', ')}), tone ${f3(shading.tone)}, step ${c.shade[k]} of ${steps} on ramp "${ramps.ramps[tMat[k]].name}"`;
    if (rule & RULE.cluster_filtered) s += '; the 3x3 cluster filter replaced a lone step with its neighbours\' step';
    why.push(s);
  }

  // ---- occlusion ink: the measure against each 4-neighbour of another group
  const ink: InkPair[] = [];
  if (meshOpaque) {
    const sides: [InkPair['side'], number, number][] = [['left', -1, 0], ['right', 1, 0], ['up', 0, -1], ['down', 0, 1]];
    for (const [side, dx, dy] of sides) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
      const q = ny * W + nx;
      if (resolved.kind[q] !== KIND.mesh || tGroup[q] === tGroup[k]) continue;
      // the kernel walks pairs as (a, b) = (left, right) and (upper, lower) and takes a's normal on a tie of |n_z|
      const thisIsA = dx > 0 || dy > 0;
      const a = thisIsA ? k : q, b = thisIsA ? q : k;
      const zk = Math.abs(c.rawNormal[k * 3 + 2]), zq = Math.abs(c.rawNormal[q * 3 + 2]);
      const mine = thisIsA ? zk >= zq : zk > zq;
      const o = (mine ? k : q) * 3;
      const n: [number, number, number] = [c.rawNormal[o], c.rawNormal[o + 1], c.rawNormal[o + 2]];
      const d = Math.abs((dx !== 0 ? n[0] : -n[1]) + n[2] * (tDepth[b] - tDepth[a]));
      const far = tDepth[a] <= tDepth[b] ? a : b;
      const marks: InkPair['marks'] = d > look.crease_tau_px ? (far === k ? 'this' : 'neighbour') : 'nothing';
      ink.push({ side, neighbour: [nx, ny], groups: [tGroup[k], tGroup[q]], n_star: n, n_star_from: mine ? 'this' : 'neighbour', depth_step: tDepth[q] - tDepth[k], d_guided: d, tau: look.crease_tau_px, marks });
    }
    const marked = ink.filter((p) => p.marks === 'this');
    if (rule & RULE.ink_occlusion) {
      const p = marked[0];
      why.push(
        p
          ? `occlusion ink: against the ${p.side} neighbour (group ${p.groups[1]} over group ${p.groups[0]}) D = |n* . dP| = ${f3(p.d_guided)} > tau ${p.tau} with n* = (${p.n_star.map(f3).join(', ')}) from ${p.n_star_from === 'this' ? 'this texel' : 'the neighbour'}; this texel is the farther one (${f3(-p.depth_step)} texels behind), so it takes the ink`
          : 'occlusion ink: marked by the guided normal-z rule',
      );
    } else if (rule & RULE.ink_dropped_lone) {
      why.push(`occlusion ink was marked here (D = ${marked[0] ? f3(marked[0].d_guided) : '?'} > tau) but no neighbouring texel was marked, so the lone mark was dropped`);
    } else if (ink.length > 0) {
      const top = ink.reduce((m, p) => (p.d_guided > m.d_guided ? p : m));
      if (top.marks === 'neighbour') why.push(`no ink here: D = ${f3(top.d_guided)} > tau ${top.tau} against the ${top.side} neighbour, but that neighbour is the farther texel and takes it`);
      else why.push(`no ink here: the largest D against a neighbour of another group is ${f3(top.d_guided)} <= tau ${top.tau}`);
    }
    if (rule & RULE.style_ink) why.push(`style ink (${look.style}): a hard tonal edge on its dark side (Sobel on the tone field)`);
  }

  // ---- later passes, from the snapshots
  const history: TexelStage[] = [];
  let prev: TexelStage | null = null;
  for (const s of trace.stages) {
    const cur: TexelStage = { pass: s.pass, kind: KIND_NAMES[s.kind[k]], index: s.index[k] === TRANSPARENT ? null : s.index[k], part: s.part[k] };
    if (!prev || prev.kind !== cur.kind || prev.index !== cur.index || prev.part !== cur.part) history.push(cur);
    prev = cur;
  }
  const after = (pass: TracePass): TexelStage | null => {
    const s = stage(pass);
    return s ? { pass, kind: KIND_NAMES[s.kind[k]], index: s.index[k] === TRANSPARENT ? null : s.index[k], part: s.part[k] } : null;
  };
  const shade = after('shade')!, stroke = after('stroke')!;
  if (stroke.kind !== shade.kind || stroke.part !== shade.part || stroke.index !== shade.index) {
    if (stroke.kind === 'stroke' || stroke.kind === 'glow_stroke') why.push(`stroke: part ${stroke.part} draws over it (${stroke.kind === 'glow_stroke' ? 'emissive stroke' : 'stroke'}, palette index ${stroke.index}); it passed the depth test`);
  }
  if (rule & RULE.stroke_corner_cleaned) why.push('stroke corner clean: this was the corner texel of an L where two 1 px segments meet; it was put back to what was under it');
  const outline = after('outline');
  if (outline && outline.kind === 'outline' && stroke.kind !== 'outline') {
    why.push(look.outline_mode === 'outside' ? 'outline (outside): an empty texel with a solid 4-neighbour takes the outline colour' : 'outline (inside): a mesh texel with an empty 4-neighbour takes the outline colour');
  }
  if (rule & RULE.orphan_absorbed) {
    const o = after('orphan')!;
    why.push(o.kind === 'none' ? 'orphan pass: a lone texel with nothing around it was removed' : `orphan pass: no neighbour shared its colour, so it took palette index ${o.index} from its neighbours`);
  }
  const patch = after('patch');
  if (patch && c.kind[k] === KIND.patch) why.push(`pixel patch: painted with palette index ${patch.index}`);
  else if (patch && patch.kind === 'none' && after('orphan')!.kind !== 'none') why.push('pixel patch: erased');
  if (rule & RULE.confetti_fixed) why.push('anti-confetti: its normal was lit or shadowed alone under the 16-angle sweep and was set to its most similar neighbour\'s');
  const encoded: [number, number, number] = [c.normal[k * 3], c.normal[k * 3 + 1], c.normal[k * 3 + 2]];
  const neutral = encoded[0] === 128 && encoded[1] === 128 && encoded[2] === 255;
  if (c.index[k] !== TRANSPARENT) why.push(c.kind[k] === KIND.mesh ? `normal map: (${encoded.join(', ')}), smoothed over the 3x3 texels of part ${c.part[k]}` : `normal map: neutral (128, 128, 255), because the texel is ${KIND_NAMES[c.kind[k]]}`);
  if (c.emission[k] !== TRANSPARENT) {
    const r = ramps.ramps.find((rr) => rr.indices.includes(c.emission[k]));
    why.push(`emission: palette index ${c.emission[k]}${r ? ` (${r.name}, ${r.indices[r.indices.length - 1] === c.emission[k] ? 'core' : 'Bayer halo'})` : ''}`);
  }
  if (c.index[k] === TRANSPARENT && why.length === 1 && covered === 0) why.push('nothing else drew here: transparent');

  return {
    x,
    y,
    kind: KIND_NAMES[c.kind[k]],
    index: c.index[k] === TRANSPARENT ? null : c.index[k],
    emission: c.emission[k] === TRANSPARENT ? null : c.emission[k],
    part: meshOpaque ? resolved.part[k] : c.part[k],
    occlusion_group: meshOpaque ? tGroup[k] : c.group[k],
    material: meshOpaque ? tMat[k] : c.material[k],
    material_name: meshOpaque || c.kind[k] === KIND.stroke || c.kind[k] === KIND.glow_stroke ? (ramps.ramps[meshOpaque ? tMat[k] : c.material[k]]?.name ?? null) : null,
    coverage: { samples: covered, needed, opaque: meshOpaque },
    candidates,
    depth: meshOpaque ? tDepth[k] : null,
    normal: { raw, encoded, neutral },
    shading,
    ink,
    rules: RULE_NAMES.filter(([bit]) => rule & bit).map(([, name]) => name),
    history,
    why,
  };
}

/**
 * Robustness benchmark: the synthetic walk and slash, filmed with the failure modes a
 * landmark tracker really has (white jitter, slow correlated drift that moves a whole limb,
 * left/right limb swaps, landmark dropouts), run through the stages and scored against the
 * known truth.
 *
 * Every number comes from synthetic ground truth. It says how the stages behave under a
 * named disturbance; it does not say how a real filmed person will come out.
 */
import { MotionClip, qRotate, validate, type Vec3 } from '@sakugra/contracts';
import { detectContacts, lockFeet, measureFootSlide } from './contacts.ts';
import { CONDITION_DEFAULTS, conditionLandmarks, repairLimbSwaps, resampleLandmarks, toDenseLandmarks, type ConditionOptions, type DenseLandmarks } from './filter.ts';
import { LM, N_POSE, POSE_STRIDE } from './landmarks.ts';
import { percentile, vAngle } from './math3.ts';
import { PIPELINE_TICK_MS, runPipeline } from './pipeline.ts';
import { fk, fkTrack, trackColumns } from './skeleton.ts';
import { solveRig } from './solver.ts';
import { captureLandmarks, synthSlashTruth, synthWalkTruth, type CaptureOptions, type NoiseSpec, type TruthClip } from './synth.ts';

export interface BenchmarkCase {
  id: string;
  motion: 'walk' | 'slash';
  noise: Partial<NoiseSpec>;
  view_yaw_deg?: number;
  /** false switches the limb-swap repair off (the negative control). */
  repair_swaps?: boolean;
}

const WHITE: Partial<NoiseSpec> = { white_px: 2 };
const CORRELATED: Partial<NoiseSpec> = { corr_px: 3, corr_ms: 200, limb_share: 0.5, world_m: 0.01 };
const SWAPS: Partial<NoiseSpec> = { swap_rate: 0.04, swap_frames: 4 };
const DROPOUT: Partial<NoiseSpec> = { dropout_rate: 0.02, dropout_frames: 3 };
const COMBINED: Partial<NoiseSpec> = { white_px: 2, corr_px: 2, corr_ms: 200, limb_share: 0.5, world_m: 0.01, swap_rate: 0.03, swap_frames: 4, dropout_rate: 0.01, dropout_frames: 3 };

/** The fixed benchmark set (seeds included: the numbers in STATE.md are these cases). */
export const BENCHMARK_CASES: BenchmarkCase[] = [
  { id: 'walk.clean', motion: 'walk', noise: {} },
  { id: 'walk.white', motion: 'walk', noise: { seed: 11, ...WHITE } },
  { id: 'walk.correlated', motion: 'walk', noise: { seed: 12, ...CORRELATED } },
  { id: 'walk.swaps', motion: 'walk', noise: { seed: 21, ...SWAPS } },
  { id: 'walk.swaps.no_repair', motion: 'walk', noise: { seed: 21, ...SWAPS }, repair_swaps: false },
  { id: 'walk.dropout', motion: 'walk', noise: { seed: 9, ...DROPOUT } },
  { id: 'walk.combined', motion: 'walk', noise: { seed: 31, ...COMBINED } },
  { id: 'slash.clean', motion: 'slash', noise: {} },
  { id: 'slash.white', motion: 'slash', noise: { seed: 11, ...WHITE } },
  { id: 'slash.correlated', motion: 'slash', noise: { seed: 12, ...CORRELATED } },
  { id: 'slash.swaps', motion: 'slash', noise: { seed: 21, ...SWAPS } },
  { id: 'slash.dropout', motion: 'slash', noise: { seed: 9, ...DROPOUT } },
  { id: 'slash.combined', motion: 'slash', noise: { seed: 31, ...COMBINED } },
];

export interface BenchmarkRow {
  id: string;
  frames: number;
  /** Bone-direction error of arms and legs against the truth after stages 2 to 4, degrees. */
  limb_mean_deg: number;
  limb_p95_deg: number;
  limb_max_deg: number;
  trunk_mean_deg: number;
  /** Share of (tick, foot) pairs whose contact flag equals the truth. */
  contact_agreement: number;
  /** Largest planted-foot slide in the travelling frame before and after the lock, metres. */
  slide_before_m: number;
  slide_after_m: number;
  /** Capture frames with a limb pair exchanged, and how many are still exchanged after the repair. */
  swap_frames_injected: number;
  swap_frames_left: number;
  /** Landmark samples the capture marked unreliable, and how many stage 2 bridged. */
  samples_dropped: number;
  samples_bridged: number;
  /** The clip the whole pipeline made of this capture. */
  keys: number;
  min_change_texels: number;
  period_ms: number;
  clip_valid: boolean;
  clip_error: string | null;
}

const LIMBS = ['LeftUpperArm', 'LeftLowerArm', 'RightUpperArm', 'RightLowerArm', 'LeftUpperLeg', 'LeftLowerLeg', 'RightUpperLeg', 'RightLowerLeg'];
const TRUNK = ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head'];
const RAD2DEG = 57.29577951308232;

/** Frames in which a left limb's landmarks are not where the reference has them (an exchanged limb pair). */
function exchangedFrames(a: DenseLandmarks, b: DenseLandmarks): number {
  let frames = 0;
  for (let i = 0; i < Math.min(a.n, b.n); i++) {
    let bad = false;
    for (const lm of [LM.left_wrist, LM.left_ankle]) if (Math.abs(a.img[(i * N_POSE + lm) * 3] - b.img[(i * N_POSE + lm) * 3]) > 1e-6) bad = true;
    if (bad) frames++;
  }
  return frames;
}

export function benchmarkCapture(c: BenchmarkCase): { truth: TruthClip; options: CaptureOptions; filter: Partial<ConditionOptions> } {
  const truth = c.motion === 'walk' ? synthWalkTruth() : synthSlashTruth();
  const base: CaptureOptions = c.motion === 'walk' ? { duration_ms: 2400, fps: 30 } : { duration_ms: 900, fps: 60 };
  const filter: Partial<ConditionOptions> = { ...(c.motion === 'slash' ? { cutoff_hz: 12 } : {}), ...(c.repair_swaps === false ? { repair_swaps: false } : {}) };
  return { truth, options: { ...base, view_yaw_deg: c.view_yaw_deg ?? 0, noise: c.noise }, filter };
}

/** Run one case. Deterministic: the same case gives the same row. */
export function runBenchmarkCase(c: BenchmarkCase): BenchmarkRow {
  const { truth, options, filter } = benchmarkCapture(c);
  const capture = captureLandmarks(truth, options);
  // the same seed without swaps is the same capture minus the exchanges (the generator draws
  // its swap numbers whether or not it uses them)
  const reference = toDenseLandmarks(captureLandmarks(truth, { ...options, noise: { ...c.noise, swap_rate: 0 } }));
  const raw = toDenseLandmarks(capture);
  const injected = exchangedFrames(raw, reference);
  if (c.repair_swaps !== false) repairLimbSwaps(raw, CONDITION_DEFAULTS.swap_bias, CONDITION_DEFAULTS.min_confidence);
  const left = exchangedFrames(raw, reference);
  let dropped = 0;
  for (const f of capture.frames) for (let lm = 0; lm < N_POSE; lm++) if (f.pose![lm * POSE_STRIDE + 3] < CONDITION_DEFAULTS.min_confidence) dropped++;

  // stages 2 to 4 on the open capture, scored tick by tick against the truth
  const cond = conditionLandmarks(capture, filter);
  const solved = solveRig(resampleLandmarks(cond.dense, PIPELINE_TICK_MS), truth.skeleton);
  const { info, limbs } = solved;
  const contactOpt = { root_depth_axis: solved.diagnostics.depth_axis };
  const contacts = detectContacts(info, limbs, solved.track, contactOpt);
  const before = measureFootSlide(info, limbs, solved.track, contacts);
  const locked = lockFeet(info, limbs, solved.track, contacts, contactOpt);
  const after = measureFootSlide(info, limbs, locked.track, contacts);
  const cols = trackColumns(info, locked.track);
  const n = locked.track.n;
  const edge = 20;
  const limbErr: number[] = [];
  let trunkSum = 0, trunkCount = 0, agree = 0, total = 0;
  const Y: Vec3 = [0, 1, 0];
  for (let i = edge; i < n - edge; i += 2) {
    const s = truth.sample(i * PIPELINE_TICK_MS);
    const want = fk(truth.info, (b) => s.pose[b], s.root);
    const got = fkTrack(info, locked.track, cols, i);
    for (const b of LIMBS) limbErr.push(vAngle(qRotate(got.rot[info.index[b]], Y), qRotate(want.rot[truth.info.index[b]], Y)) * RAD2DEG);
    for (const b of TRUNK) {
      trunkSum += vAngle(qRotate(got.rot[info.index[b]], Y), qRotate(want.rot[truth.info.index[b]], Y)) * RAD2DEG;
      trunkCount++;
    }
    agree += (contacts.contact[0][i] === (s.contact_l ? 1 : 0) ? 1 : 0) + (contacts.contact[1][i] === (s.contact_r ? 1 : 0) ? 1 : 0);
    total += 2;
  }
  let limbSum = 0, limbMax = 0;
  for (const e of limbErr) {
    limbSum += e;
    if (e > limbMax) limbMax = e;
  }

  // the whole pipeline on the same capture
  let keys = 0, minChange = 0, period = 0, valid = false, error: string | null = null;
  try {
    const r = runPipeline(capture, truth.skeleton, c.motion === 'walk' ? { id: 'bench_walk', filter } : { id: 'bench_slash', cell: [160, 160], filter, cartoon: { sigma_ms: 50 }, weapon: { bone: 'RightHand', tip: [0, 0.75, 0] } });
    keys = r.clip.keys.length;
    minChange = r.keys.min_change;
    period = r.clip.period_ms;
    const problems = validate(MotionClip, r.clip, 'clip');
    valid = problems.length === 0;
    if (!valid) error = problems[0];
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
  }
  const round = (x: number, p: number): number => Math.round(x * p) / p;
  return {
    id: c.id,
    frames: capture.frames.length,
    limb_mean_deg: round(limbSum / limbErr.length, 100),
    limb_p95_deg: round(percentile(limbErr, 0.95), 100),
    limb_max_deg: round(limbMax, 100),
    trunk_mean_deg: round(trunkSum / trunkCount, 100),
    contact_agreement: round(agree / total, 1000),
    slide_before_m: round(before, 1e4),
    slide_after_m: round(after, 1e9),
    swap_frames_injected: injected,
    swap_frames_left: left,
    samples_dropped: dropped,
    samples_bridged: cond.diagnostics.samples_bridged,
    keys,
    min_change_texels: minChange,
    period_ms: period,
    clip_valid: valid,
    clip_error: error,
  };
}

export function runBenchmark(cases: BenchmarkCase[] = BENCHMARK_CASES): BenchmarkRow[] {
  return cases.map(runBenchmarkCase);
}

/** The benchmark as a Markdown table (what STATE.md carries). */
export function formatBenchmark(rows: BenchmarkRow[]): string {
  const head = '| Case | Limb error mean / p95 / max (deg) | Trunk mean (deg) | Contacts agree | Slide before -> after lock (m) | Swapped frames in -> left | Samples dropped / bridged | Clip |';
  const sep = '| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |';
  const lines = rows.map((r) => {
    const clip = r.clip_valid ? `${r.keys} keys, ${r.min_change_texels} texels, ${r.period_ms} ms` : `FAILED: ${r.clip_error ?? 'invalid'}`;
    const after = r.slide_after_m < 1e-9 ? '< 1e-9' : r.slide_after_m.toExponential(1);
    return `| ${r.id} | ${r.limb_mean_deg} / ${r.limb_p95_deg} / ${r.limb_max_deg} | ${r.trunk_mean_deg} | ${(r.contact_agreement * 100).toFixed(1)} % | ${r.slide_before_m} -> ${after} | ${r.swap_frames_injected} -> ${r.swap_frames_left} | ${r.samples_dropped} / ${r.samples_bridged} | ${clip} |`;
  });
  return [head, sep, ...lines].join('\n') + '\n';
}

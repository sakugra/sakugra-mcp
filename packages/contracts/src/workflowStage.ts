/**
 * Shared Workflow & Approval Stage State Machine Contracts (`workflowStage.ts`).
 *
 * MIT open-core safe (zero Pro cartridge IDs, zero game IP, zero Node-only APIs).
 * Used identically by headless MCP (`sakugra_create` / `sakugra_approve`) and the
 * Live Viewer Stage Rail so both surfaces share one deterministic approval loop.
 */

export const SAKUGRA_WORKFLOW_KINDS = ['still_poster', 'motion_reel', 'sprite_sheet', 'sketch_lift'] as const;
export type SakugraWorkflowKind = (typeof SAKUGRA_WORKFLOW_KINDS)[number];

export const STAGE_GATE_IDS = [
  'mood_and_beat',
  'sketch_and_silhouette',
  'style_and_lighting',
  'motion_micro_burst',
  'turntable_8dir',
  'final_cut_and_export',
] as const;
export type StageGateId = (typeof STAGE_GATE_IDS)[number];

export const STAGE_APPROVAL_STATUSES = ['draft', 'awaiting_approval', 'locked'] as const;
export type StageApprovalStatus = (typeof STAGE_APPROVAL_STATUSES)[number];

export const STAGE_GATE_LABELS: Readonly<Record<StageGateId, string>> = {
  mood_and_beat: 'Mood & Beat',
  sketch_and_silhouette: 'Sketch & Silhouette',
  style_and_lighting: 'Style & Lighting',
  motion_micro_burst: '12-Frame Motion Test',
  turntable_8dir: '8-Dir Turntable',
  final_cut_and_export: 'Final Cut & Export',
};

export const WORKFLOW_LABELS: Readonly<Record<SakugraWorkflowKind, string>> = {
  still_poster: 'Poster / Still',
  motion_reel: 'Motion / Reel',
  sprite_sheet: 'Sprite / Prop',
  sketch_lift: 'Sketch -> 3D',
};

export const WORKFLOW_STAGE_SEQUENCES: Readonly<Record<SakugraWorkflowKind, readonly StageGateId[]>> = {
  still_poster: ['sketch_and_silhouette', 'style_and_lighting', 'final_cut_and_export'],
  motion_reel: ['mood_and_beat', 'sketch_and_silhouette', 'motion_micro_burst', 'final_cut_and_export'],
  sprite_sheet: ['sketch_and_silhouette', 'turntable_8dir', 'final_cut_and_export'],
  sketch_lift: ['sketch_and_silhouette', 'style_and_lighting', 'final_cut_and_export'],
};

export interface StageCandidate {
  readonly id: 'A' | 'B';
  readonly label: string;
  readonly cartridgeId: string;
  readonly summary: string;
  readonly previewSha256?: string;
}

export interface WorkflowStageState {
  readonly workflow: SakugraWorkflowKind;
  readonly stages: readonly StageGateId[];
  readonly activeStageIndex: number;
  readonly status: StageApprovalStatus;
  readonly lockedStages: readonly StageGateId[];
  readonly candidates: readonly StageCandidate[];
  readonly selectedCandidate: 'A' | 'B';
  /** Human texture/atmosphere dial (`0` ultra-clean .. `100` raw grit/grain; default `50`). */
  readonly grit: number;
  /** Sketch stabilization & guide assist (`0` raw hand .. `100` strong snap/smooth; default `60`). */
  readonly craftAssist: number;
}

export const GRIT_DEFAULT = 50;
export const CRAFT_ASSIST_DEFAULT = 60;

export function clampPercent(value: number, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  return Math.max(0, Math.min(100, Math.round(value)));
}

export function isWorkflowKind(v: unknown): v is SakugraWorkflowKind {
  return typeof v === 'string' && (SAKUGRA_WORKFLOW_KINDS as readonly string[]).includes(v);
}

export function isStageGateId(v: unknown): v is StageGateId {
  return typeof v === 'string' && (STAGE_GATE_IDS as readonly string[]).includes(v);
}

/** Deterministically infer workflow kind from a plain-English user prompt when not explicitly specified. */
export function inferWorkflowKindFromIdea(idea: string): SakugraWorkflowKind {
  const lower = idea.toLowerCase();
  if (/\b(sketch|draw|drawing|pad|tablet|silhouette\s+lift|doodle|redline)\b/.test(lower)) return 'sketch_lift';
  if (/\b(sprite|8[\s-]?dir|spritesheet|sheet|hitbox|walk\s+cycle|turntable|prop|item\s+icon|game\s+character)\b/.test(lower)) {
    return 'sprite_sheet';
  }
  if (/\b(video|reel|short|mp4|animat\w*|motion|60\s?fps|edit|cut|beat\s+drop|music|song|track|amv|trailer|camera\s+(?:orbit|pan|zoom))\b/.test(lower)) {
    return 'motion_reel';
  }
  return 'still_poster';
}

export function createInitialWorkflowState(
  workflow: SakugraWorkflowKind = 'still_poster',
  opts: {
    readonly candidates?: readonly StageCandidate[];
    readonly selectedCandidate?: 'A' | 'B';
    readonly grit?: number;
    readonly craftAssist?: number;
  } = {},
): WorkflowStageState {
  const stages = WORKFLOW_STAGE_SEQUENCES[workflow];
  return {
    workflow,
    stages,
    activeStageIndex: 0,
    status: opts.candidates && opts.candidates.length > 0 ? 'awaiting_approval' : 'draft',
    lockedStages: [],
    candidates: opts.candidates ? [...opts.candidates] : [],
    selectedCandidate: opts.selectedCandidate === 'B' ? 'B' : 'A',
    grit: clampPercent(opts.grit ?? GRIT_DEFAULT, GRIT_DEFAULT),
    craftAssist: clampPercent(opts.craftAssist ?? CRAFT_ASSIST_DEFAULT, CRAFT_ASSIST_DEFAULT),
  };
}

export function activeStageId(state: WorkflowStageState): StageGateId {
  const idx = Math.max(0, Math.min(state.stages.length - 1, state.activeStageIndex));
  return state.stages[idx] ?? 'final_cut_and_export';
}

/** Lock the active stage and advance cleanly to the next stage (or mark the final stage locked). */
export function approveWorkflowStage(
  state: WorkflowStageState,
  opts: { readonly pick?: 'A' | 'B'; readonly stage?: StageGateId } = {},
): WorkflowStageState {
  const targetIdx = opts.stage ? state.stages.indexOf(opts.stage) : state.activeStageIndex;
  const idx = targetIdx >= 0 ? targetIdx : state.activeStageIndex;
  const stageToLock = state.stages[idx];
  const lockedSet = new Set<StageGateId>(state.lockedStages);
  if (stageToLock) lockedSet.add(stageToLock);
  const nextIdx = Math.min(state.stages.length - 1, idx + 1);
  const isFinalLocked = idx >= state.stages.length - 1;
  return {
    ...state,
    activeStageIndex: nextIdx,
    status: isFinalLocked ? 'locked' : 'awaiting_approval',
    lockedStages: state.stages.filter((s) => lockedSet.has(s)),
    selectedCandidate: opts.pick ?? state.selectedCandidate,
  };
}

export function validateWorkflowStageState(raw: unknown): WorkflowStageState | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const o = raw as Record<string, unknown>;
  if (!isWorkflowKind(o.workflow)) return null;
  const stages = WORKFLOW_STAGE_SEQUENCES[o.workflow];
  const activeIdxRaw = typeof o.activeStageIndex === 'number' && Number.isInteger(o.activeStageIndex) ? o.activeStageIndex : 0;
  const activeStageIndex = Math.max(0, Math.min(stages.length - 1, activeIdxRaw));
  const status: StageApprovalStatus =
    typeof o.status === 'string' && (STAGE_APPROVAL_STATUSES as readonly string[]).includes(o.status)
      ? (o.status as StageApprovalStatus)
      : 'draft';
  const lockedRaw = Array.isArray(o.lockedStages) ? o.lockedStages.filter(isStageGateId) : [];
  const lockedSet = new Set(lockedRaw);
  const candidates: StageCandidate[] = [];
  if (Array.isArray(o.candidates)) {
    for (const c of o.candidates.slice(0, 2)) {
      if (!c || typeof c !== 'object') continue;
      const cc = c as Record<string, unknown>;
      const id = cc.id === 'B' ? 'B' : 'A';
      if (typeof cc.cartridgeId !== 'string' || !cc.cartridgeId) continue;
      candidates.push({
        id,
        label: typeof cc.label === 'string' ? cc.label.slice(0, 80) : `Take ${id}`,
        cartridgeId: cc.cartridgeId.slice(0, 64),
        summary: typeof cc.summary === 'string' ? cc.summary.slice(0, 240) : '',
        ...(typeof cc.previewSha256 === 'string' ? { previewSha256: cc.previewSha256.slice(0, 64) } : {}),
      });
    }
  }
  const selectedCandidate = o.selectedCandidate === 'B' ? 'B' : 'A';
  return {
    workflow: o.workflow,
    stages,
    activeStageIndex,
    status,
    lockedStages: stages.filter((s) => lockedSet.has(s)),
    candidates,
    selectedCandidate,
    grit: clampPercent(typeof o.grit === 'number' ? o.grit : GRIT_DEFAULT, GRIT_DEFAULT),
    craftAssist: clampPercent(typeof o.craftAssist === 'number' ? o.craftAssist : CRAFT_ASSIST_DEFAULT, CRAFT_ASSIST_DEFAULT),
  };
}

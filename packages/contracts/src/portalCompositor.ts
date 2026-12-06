/**
 * Declarative Multi-Pass Spatial Portal & Echo-Trail Compositor contract (`PortalCompositorDoc`).
 *
 * A base pass shades a turntable mesh over the whole canvas; each portal layer is a moving lens
 * (`os_window` / `rect` / `circle` / `split`) that reveals the same mesh through its own pass mode and
 * per-layer style override, and leaves a FIFO echo trail of historical window cards behind it.
 * Pure TS, zero dependencies beyond `detMath`: deterministic across Node, browsers and workers.
 */
import { cos, sin, TAU } from './detMath.ts';
import { arr, bool, int, lit, num, obj, opt, refine, str, type Infer } from './schema.ts';

export const PORTAL_PASS_MODES = ['cartridge', 'dense_ascii', 'xray_translucent', 'wire_silhouette', 'smooth_shaded'] as const;
export const PORTAL_SHAPES = ['os_window', 'rect', 'circle', 'split'] as const;
export const PORTAL_MOTION_DRIVERS = ['static', 'lissajous', 'orbit', 'keyframed', 'pointer', 'hand_mocap'] as const;
export const PORTAL_TRAIL_MODES = ['snapshot', 'live_stencil'] as const;

export type PortalPassMode = (typeof PORTAL_PASS_MODES)[number];
export type PortalShape = (typeof PORTAL_SHAPES)[number];
export type PortalMotionDriver = (typeof PORTAL_MOTION_DRIVERS)[number];
export type PortalTrailMode = (typeof PORTAL_TRAIL_MODES)[number];

const HEX6_RE = /^#?[0-9a-fA-F]{6}$/;
const hex6 = () => str({ pattern: HEX6_RE });

export const LayerStyleOverride = obj({
  passMode: opt(lit(...PORTAL_PASS_MODES)),
  bgHex: opt(hex6()),
  inkHex: opt(hex6()),
  accentHex: opt(hex6()),
  /** 2..8 stops, darkest -> brightest. */
  rampHexes: opt(arr(hex6(), { min: 2, max: 8 })),
  /** Scales the glyph / halftone / cartridge lattice. */
  cellScale: opt(num({ min: 0.25, max: 8 })),
  contrast: opt(num({ min: 0.2, max: 3 })),
  invert: opt(bool()),
  gridOpacity: opt(num({ min: 0, max: 1 })),
});
export type LayerStyleOverride = Infer<typeof LayerStyleOverride>;

export const PortalKeyframePoint = obj({
  t: num({ min: 0 }),
  x: num({ min: -0.5, max: 1.5 }),
  y: num({ min: -0.5, max: 1.5 }),
});
export type PortalKeyframePoint = Infer<typeof PortalKeyframePoint>;

export const PortalMotionSpec = refine(
  obj({
    driver: lit(...PORTAL_MOTION_DRIVERS),
    centerX: num({ min: 0, max: 1 }),
    centerY: num({ min: 0, max: 1 }),
    ampX: opt(num({ min: 0, max: 1 })),
    ampY: opt(num({ min: 0, max: 1 })),
    /** Cycles per loop (`angle = TAU * freq * (tSec / durationSec) + phaseRad`): integers loop seamlessly. */
    freqX: opt(num({ min: 0, max: 16 })),
    freqY: opt(num({ min: 0, max: 16 })),
    phaseRad: opt(num({ min: -64, max: 64 })),
    /** Keyframe times are seconds, strictly ascending. */
    keyframes: opt(arr(PortalKeyframePoint, { max: 256 })),
  }),
  (m) => {
    if (m.driver === 'keyframed' && !(m.keyframes && m.keyframes.length > 0)) return 'keyframed driver needs at least one keyframe';
    const k = m.keyframes ?? [];
    for (let i = 1; i < k.length; i++) if (!(k[i].t > k[i - 1].t)) return `keyframes[${i}].t must be > keyframes[${i - 1}].t`;
    return null;
  },
);
export type PortalMotionSpec = Infer<typeof PortalMotionSpec>;

export const PortalEchoTrailSpec = obj({
  echoCount: int({ min: 0, max: 24 }),
  /** Frames between echoes (default `1`). */
  frameStep: int({ min: 1, max: 8 }),
  /** `snapshot` (default) keeps each echo's historical pixels; `live_stencil` re-samples the current frame. */
  mode: opt(lit(...PORTAL_TRAIL_MODES)),
  /** Drop-shadow alpha behind every card (default `0.35`). */
  shadowOpacity: opt(num({ min: 0, max: 1 })),
  /** Window frame ids read `#${baseSpawnNumber + frameIndex}` (default `7200`). */
  baseSpawnNumber: opt(int({ min: 0, max: 999999 })),
});
export type PortalEchoTrailSpec = Infer<typeof PortalEchoTrailSpec>;

export const PortalWindowLayerSpec = obj({
  id: str({ min: 1 }),
  name: str(),
  title: str(),
  hudTag: str(),
  visible: opt(bool()),
  solo: opt(bool()),
  shape: lit(...PORTAL_SHAPES),
  widthFrac: num({ min: 0.08, max: 1 }),
  heightFrac: num({ min: 0.08, max: 1 }),
  cartridgeId: str({ min: 1 }),
  styleOverride: opt(LayerStyleOverride),
  showTitlebar: opt(bool()),
  showCornerReticles: opt(bool()),
  showCoordsHud: opt(bool()),
  showFrameId: opt(bool()),
  motion: PortalMotionSpec,
  trail: PortalEchoTrailSpec,
});
export type PortalWindowLayerSpec = Infer<typeof PortalWindowLayerSpec>;

export const PortalSceneMeshSource = obj({
  kind: lit('vault_statue', 'obj_text', 'glb_base64', 'mesh_path', 'custom_buffers'),
  /** Vault id, relative file path, inline `.obj` text or base64 `.glb`. */
  ref: opt(str()),
  shading: opt(lit('smooth', 'flat')),
  turntableTurnsPerLoop: opt(num({ min: -8, max: 8 })),
  yawOffsetDeg: opt(num({ min: -360, max: 360 })),
  pitchDeg: opt(num({ min: -85, max: 85 })),
  cameraZoom: opt(num({ min: 0.25, max: 4 })),
  lightAzDeg: opt(num({ min: -180, max: 180 })),
  lightElDeg: opt(num({ min: -85, max: 85 })),
});
export type PortalSceneMeshSource = Infer<typeof PortalSceneMeshSource>;

export const PortalCompositorDoc = refine(
  obj({
    version: lit('1.0'),
    slug: str({ min: 1 }),
    title: str(),
    width: int({ min: 64, max: 3840 }),
    height: int({ min: 64, max: 3840 }),
    fps: int({ min: 1, max: 120 }),
    durationSec: num({ min: 0.1, max: 120 }),
    seed: opt(int({ min: 0 })),
    mesh: PortalSceneMeshSource,
    baseCartridgeId: str({ min: 1 }),
    baseStyleOverride: opt(LayerStyleOverride),
    portals: arr(PortalWindowLayerSpec, { max: 16 }),
  }),
  (d) => {
    const seen = new Set<string>();
    for (const p of d.portals) {
      if (seen.has(p.id)) return `duplicate portal id "${p.id}"`;
      seen.add(p.id);
    }
    return null;
  },
);
export type PortalCompositorDoc = Infer<typeof PortalCompositorDoc>;

/** 6-char lowercase hex without `#`; `fallback` (normalised the same way) when `hex` is missing or malformed. */
export function normalizeHex6(hex: string | undefined, fallback: string): string {
  if (hex !== undefined && HEX6_RE.test(hex)) return hex.replace('#', '').toLowerCase();
  return HEX6_RE.test(fallback) ? fallback.replace('#', '').toLowerCase() : '000000';
}

export interface PortalExternalInput {
  readonly pointerX?: number;
  readonly pointerY?: number;
  readonly handX?: number;
  readonly handY?: number;
}

const finiteOr = (v: number | undefined, fb: number): number => (v !== undefined && Number.isFinite(v) ? v : fb);

/** Cubic Hermite through ascending keyframes (Catmull-Rom tangents, non-uniform), clamped at both ends. */
function hermiteKeyframes(kf: readonly PortalKeyframePoint[], t: number): { cx: number; cy: number } {
  const n = kf.length;
  if (n === 1 || t <= kf[0].t) return { cx: kf[0].x, cy: kf[0].y };
  if (t >= kf[n - 1].t) return { cx: kf[n - 1].x, cy: kf[n - 1].y };
  let i = 0;
  while (i < n - 2 && t >= kf[i + 1].t) i++;
  const a = kf[i];
  const b = kf[i + 1];
  const dt = b.t - a.t;
  const prev = kf[Math.max(0, i - 1)];
  const next = kf[Math.min(n - 1, i + 2)];
  const span0 = i > 0 ? b.t - prev.t : dt;
  const span1 = i + 2 < n ? next.t - a.t : dt;
  const m0x = ((b.x - prev.x) / span0) * dt, m0y = ((b.y - prev.y) / span0) * dt;
  const m1x = ((next.x - a.x) / span1) * dt, m1y = ((next.y - a.y) / span1) * dt;
  const s = (t - a.t) / dt;
  const s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
  return { cx: h00 * a.x + h10 * m0x + h01 * b.x + h11 * m1x, cy: h00 * a.y + h10 * m0y + h01 * b.y + h11 * m1y };
}

/** Normalised portal centre at `tSec` (`0..1` canvas units, may leave the canvas for off-screen sweeps). */
export function evalPortalCenterAt(motion: PortalMotionSpec, tSec: number, durationSec: number, ext?: PortalExternalInput): { cx: number; cy: number } {
  const { centerX, centerY } = motion;
  const ampX = motion.ampX ?? 0.25;
  const ampY = motion.ampY ?? 0.25;
  const phase = motion.phaseRad ?? 0;
  // Loop phase in [0, 1): t = durationSec lands exactly on t = 0, so integer frequencies loop seamlessly.
  let u = durationSec > 0 ? tSec / durationSec : 0;
  u -= Math.floor(u);
  switch (motion.driver) {
    case 'lissajous':
      return {
        cx: centerX + ampX * sin(TAU * (motion.freqX ?? 1) * u + phase),
        cy: centerY + ampY * sin(TAU * (motion.freqY ?? 2) * u + phase * 0.5),
      };
    case 'orbit': {
      const a = TAU * (motion.freqX ?? 1) * u + phase;
      return { cx: centerX + ampX * cos(a), cy: centerY + ampY * sin(a) };
    }
    case 'keyframed':
      return motion.keyframes && motion.keyframes.length > 0 ? hermiteKeyframes(motion.keyframes, tSec) : { cx: centerX, cy: centerY };
    case 'pointer':
      return { cx: finiteOr(ext?.pointerX, centerX), cy: finiteOr(ext?.pointerY, centerY) };
    case 'hand_mocap':
      return { cx: finiteOr(ext?.handX, centerX), cy: finiteOr(ext?.handY, centerY) };
    default:
      return { cx: centerX, cy: centerY };
  }
}

/** Integer pixel rect of a portal centred on its motion path at `tSec`. */
export function evalPortalRectAt(
  layer: PortalWindowLayerSpec,
  tSec: number,
  durationSec: number,
  canvasW: number,
  canvasH: number,
  ext?: PortalExternalInput,
): { x: number; y: number; w: number; h: number } {
  const { cx, cy } = evalPortalCenterAt(layer.motion, tSec, durationSec, ext);
  const w = Math.max(1, Math.round(layer.widthFrac * canvasW));
  const h = Math.max(1, Math.round(layer.heightFrac * canvasH));
  return { x: Math.round(cx * canvasW - w * 0.5), y: Math.round(cy * canvasH - h * 0.5), w, h };
}

const defaultTrail = (echoCount: number, baseSpawnNumber: number): PortalEchoTrailSpec => ({
  echoCount, frameStep: 1, mode: 'snapshot', shadowOpacity: 0.35, baseSpawnNumber,
});

/** The study archetype: Klein-blue dense ASCII base + three drifting OS-window lenses (real / x-ray / wire). */
export function createDefaultPortalCascadeDoc(opts: Partial<Pick<PortalCompositorDoc, 'width' | 'height' | 'fps' | 'durationSec'>> = {}): PortalCompositorDoc {
  const chrome = { visible: true, solo: false, shape: 'os_window' as const, showTitlebar: true, showCornerReticles: true, showCoordsHud: true, showFrameId: true };
  return {
    version: '1.0',
    slug: 'portal-cascade',
    title: 'Portal Cascade',
    width: opts.width ?? 540,
    height: opts.height ?? 960,
    fps: opts.fps ?? 60,
    durationSec: opts.durationSec ?? 6.0,
    seed: 7,
    mesh: {
      kind: 'vault_statue', ref: 'winged_victory_statue', shading: 'smooth', turntableTurnsPerLoop: 1,
      yawOffsetDeg: 18, pitchDeg: 8, cameraZoom: 1.05, lightAzDeg: -42, lightElDeg: 34,
    },
    baseCartridgeId: 'sobel_ascii',
    baseStyleOverride: { passMode: 'dense_ascii', bgHex: '0022ee', inkHex: 'ffffff', accentHex: '7aa2ff', cellScale: 1, contrast: 1.22, gridOpacity: 0.22 },
    portals: [
      {
        id: 'angel_real', name: 'Angel (real)', title: 'angel.real', hudTag: 'REAL', ...chrome,
        widthFrac: 0.46, heightFrac: 0.3, cartridgeId: 'dore_engraving',
        styleOverride: { passMode: 'smooth_shaded', bgHex: '0b28c8', inkHex: 'f5f8ff', accentHex: '0028ff' },
        motion: { driver: 'lissajous', centerX: 0.36, centerY: 0.34, ampX: 0.14, ampY: 0.12, freqX: 1, freqY: 2, phaseRad: 0 },
        trail: defaultTrail(14, 7200),
      },
      {
        id: 'xray_exe', name: 'X-Ray', title: 'xray.exe', hudTag: 'XRAY', ...chrome,
        widthFrac: 0.44, heightFrac: 0.28, cartridgeId: 'sobel_ascii',
        styleOverride: { passMode: 'xray_translucent', bgHex: '05070d', inkHex: 'eef6ff', accentHex: '58a6ff', gridOpacity: 0.45 },
        motion: { driver: 'lissajous', centerX: 0.64, centerY: 0.62, ampX: 0.14, ampY: 0.12, freqX: 1, freqY: 2, phaseRad: 3.141592653589793 },
        trail: defaultTrail(14, 7260),
      },
      {
        id: 'mesh_obj', name: 'Mesh', title: 'mesh.obj', hudTag: 'WIRE', ...chrome,
        widthFrac: 0.4, heightFrac: 0.24, cartridgeId: 'maritime_1bit_stipple',
        styleOverride: { passMode: 'wire_silhouette', bgHex: 'f5f7ff', inkHex: '0028ff', accentHex: '0028ff' },
        motion: { driver: 'orbit', centerX: 0.5, centerY: 0.5, ampX: 0.2, ampY: 0.26, freqX: 1, phaseRad: 1.5707963267948966 },
        trail: defaultTrail(12, 7320),
      },
    ],
  };
}

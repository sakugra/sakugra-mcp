/**
 * Gate 9 Music Acoustic Sight Plate (`acoustic_sight_plate.png`, 960x640).
 *
 * Pure deterministic RGBA PNG renderer in the Copperplate & Risograph palette
 * (`#F7F3EA` rag paper, `#141311` ink, `#D6361F` vermilion, `#1E3F73` cobalt, zero `#FFE845`).
 * Uses `detMath`-pure coordinates and `@sakugra/contracts` chunk-stripped PNG encoding.
 */
import { clamp, drawVectorTextRgba, encodePng, measureVectorTextWidth, sha256Hex, type MixPlan, type SonicMixProfileWindows } from '@sakugra/contracts';
import { detRound, type AcousticIntegrityMetrics, type AudioBufferLike, type MusicGateCheck } from './acousticIntegrity.ts';
import type { AcousticLawMetrics } from './acousticLaw.ts';

export const MUSIC_SIGHT_PLATE_SIZE = { width: 960, height: 640 } as const;

type Rgb = readonly [number, number, number];

const PALETTE = {
  rag: [0xf7, 0xf3, 0xea] as Rgb,
  well: [0xed, 0xe6, 0xd6] as Rgb,
  card: [0xfc, 0xfa, 0xf4] as Rgb,
  border: [0xbd, 0xb4, 0xa2] as Rgb,
  grid: [0xd9, 0xd1, 0xc0] as Rgb,
  ink: [0x14, 0x13, 0x11] as Rgb,
  muted: [0x61, 0x5b, 0x51] as Rgb,
  vermilion: [0xd6, 0x36, 0x1f] as Rgb,
  cobalt: [0x1e, 0x3f, 0x73] as Rgb,
  white: [0xf7, 0xf3, 0xea] as Rgb,
} as const;

export interface MusicSightPlateInput {
  readonly title?: string;
  readonly integrity: AcousticIntegrityMetrics;
  readonly law: AcousticLawMetrics;
  readonly checks: readonly MusicGateCheck[];
  readonly profileWindows?: SonicMixProfileWindows;
  readonly mixPlan?: MixPlan;
  readonly limiterGrDb?: AudioBufferLike | { readonly maxDb: number; readonly p95Db: number; readonly traceDb?: AudioBufferLike };
}

export interface MusicSightPlateOutput {
  readonly width: number;
  readonly height: number;
  readonly png: Uint8Array;
  readonly sha256: string;
}

function fmt(x: number, d = 1): string {
  if (!Number.isFinite(x)) return x > 0 ? 'INF' : '-INF';
  return detRound(x, d).toFixed(d);
}

const FALLBACK_PROFILE_WINDOWS: SonicMixProfileWindows = {
  profile: 'engraved-chamber',
  group: 'B',
  spread400MinDb: 13,
  plrMinDb: 12,
  subLowPctRange: [40, 60],
  bodyPctRange: [25, 42],
  snapDbRange: [-14, -10],
  airDbRange: [-20, -15],
  duckDepthDbRange: [0, 3],
  duckReleaseMsRange: [200, 300],
  onsetsPerSecRange: [0.5, 4],
  reverbVsDryLuRange: [-16, -10],
};

export function renderMusicSightPlate(input: MusicSightPlateInput): MusicSightPlateOutput {
  const { width: W, height: H } = MUSIC_SIGHT_PLATE_SIZE;
  const rgba = new Uint8Array(W * H * 4);
  const { integrity, law, checks } = input;
  const profileWin = input.profileWindows ?? FALLBACK_PROFILE_WINDOWS;

  const rect = (x: number, y: number, w: number, h: number, c: Rgb, alpha = 1): void => {
    const xa = Math.max(0, Math.round(x));
    const xb = Math.min(W, Math.round(x + w));
    const ya = Math.max(0, Math.round(y));
    const yb = Math.min(H, Math.round(y + h));
    for (let yy = ya; yy < yb; yy++) {
      for (let xx = xa; xx < xb; xx++) {
        const o = (yy * W + xx) * 4;
        if (alpha >= 1) {
          rgba[o] = c[0];
          rgba[o + 1] = c[1];
          rgba[o + 2] = c[2];
          rgba[o + 3] = 255;
        } else {
          rgba[o] = Math.round(rgba[o] + (c[0] - rgba[o]) * alpha);
          rgba[o + 1] = Math.round(rgba[o + 1] + (c[1] - rgba[o + 1]) * alpha);
          rgba[o + 2] = Math.round(rgba[o + 2] + (c[2] - rgba[o + 2]) * alpha);
          rgba[o + 3] = 255;
        }
      }
    }
  };

  const line = (x0: number, y0: number, x1: number, y1: number, c: Rgb, thickness = 1): void => {
    const steps = Math.max(1, Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
    const half = (thickness - 1) * 0.5;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      rect(x0 + (x1 - x0) * t - half, y0 + (y1 - y0) * t - half, thickness, thickness, c);
    }
  };

  const dashH = (x0: number, x1: number, y: number, c: Rgb): void => {
    for (let x = x0; x < x1; x += 7) rect(x, y, Math.min(4, x1 - x), 1, c);
  };

  const dashV = (x: number, y0: number, y1: number, c: Rgb): void => {
    for (let y = y0; y < y1; y += 7) rect(x, y, 1, Math.min(4, y1 - y), c);
  };

  const text = (
    s: string,
    x: number,
    y: number,
    c: Rgb = PALETTE.ink,
    cap = 9,
    align: 'l' | 'r' | 'c' = 'l',
  ): number => {
    const opts = { capHeightPx: cap, weightFrac: cap >= 12 ? 0.15 : 0.13, trackingFrac: 0.14 };
    const w = measureVectorTextWidth(s, opts);
    const drawX = Math.round(align === 'l' ? x : align === 'r' ? x - w : x - w * 0.5);
    drawVectorTextRgba(rgba, W, H, drawX, Math.round(y), s, c, opts);
    return w;
  };

  const panel = (x: number, y: number, w: number, h: number, title: string): void => {
    rect(x, y, w, h, PALETTE.border);
    rect(x + 1, y + 1, w - 2, h - 2, PALETTE.card);
    text(title, x + 10, y + 8, PALETTE.ink, 9);
  };

  const badge = (x: number, y: number, w: number, h: number, label: string, ok: boolean, cap = 9): void => {
    rect(x, y, w, h, ok ? PALETTE.cobalt : PALETTE.vermilion);
    text(label, x + w * 0.5, y + (h - cap) * 0.5, PALETTE.white, cap, 'c');
  };

  // Fill background rag paper
  rect(0, 0, W, H, PALETTE.rag);

  // ---- 1. Header
  const tierTChecks = checks.filter((c) => c.tier === 'T');
  const tierLChecks = checks.filter((c) => c.tier === 'L');
  const tierAChecks = checks.filter((c) => c.tier === 'A');
  const tierTOk = tierTChecks.every((c) => c.ok);
  const tierLOk = tierLChecks.every((c) => c.ok);
  const hasV2Checks =
    Boolean(law.comfort) ||
    tierLChecks.some((c) => c.id === 'L14' || c.id === 'L15' || c.id === 'L16' || c.id === 'L17' || c.id === 'L18' || c.id === 'L19');

  const stMaxLufs =
    law.comfort?.maxShortTermLufs ??
    (law.shortTermCurve.length > 0
      ? law.shortTermCurve.reduce((m, p) => (p.lufs > m ? p.lufs : m), -Infinity)
      : integrity.integratedLufs);
  const mMaxLufs = law.comfort?.maxMomentaryLufs ?? law.momentaryMaxLufs;
  const maxGrNum =
    law.comfort?.limiterMaxGrDb ??
    (input.limiterGrDb && 'maxDb' in input.limiterGrDb ? input.limiterGrDb.maxDb : null);
  const maxGrLabel = maxGrNum !== null && Number.isFinite(maxGrNum) ? `${fmt(maxGrNum)}DB` : 'N/A';

  rect(0, 0, W, 56, PALETTE.ink);
  rect(0, 54, W, 2, tierTOk && tierLOk ? PALETTE.cobalt : PALETTE.vermilion);
  const headerTitle = `SAKUGRA MUSIC SIGHT PLATE  //  ${(input.title ?? law.profile).toUpperCase()}`;
  text(headerTitle, 16, 10, PALETTE.white, 13);
  const metricsLine = hasV2Checks
    ? `LUFS-I ${fmt(integrity.integratedLufs)}  ST-MAX ${fmt(stMaxLufs)}  M-MAX ${fmt(mMaxLufs)}  ` +
      `MAX-GR ${maxGrLabel}  TP ${fmt(integrity.truePeakDbtp)}  SPREAD ${fmt(law.spread400Db)}`
    : `LUFS-I ${fmt(integrity.integratedLufs)}   TP ${fmt(integrity.truePeakDbtp)} DBTP   ` +
      `PLR ${fmt(law.plrDb)} DB   SPREAD400 ${fmt(law.spread400Db)} DB   ` +
      `NEG-SPACE ${fmt(law.sonicNegativeSpacePct)}%`;
  text(metricsLine, 16, 33, PALETTE.border, hasV2Checks ? 8 : 9);

  badge(W - 216, 12, 98, 28, `TIER T ${tierTOk ? 'PASS' : 'FAIL'}`, tierTOk);
  badge(W - 110, 12, 98, 28, `TIER L ${tierLOk ? 'PASS' : 'FAIL'}`, tierLOk);

  // Shared timeline X mapping
  const dur = Math.max(0.1, law.durationSec);
  const PX0 = 62;
  const PW = 870;
  const xOfSec = (tSec: number): number => PX0 + clamp(tSec / dur, 0, 1) * PW;

  // ---- 2. Momentary (400 ms) + Short-Term (3 s) Loudness Panel
  const p1Y = 64;
  const p1H = 196;
  panel(14, p1Y, W - 28, p1H, 'MOMENTARY (400 MS) & SHORT-TERM (3 S) LOUDNESS // 60-85% CLIMAX WINDOW');
  const lY0 = p1Y + 28;
  const lH = 144;
  rect(PX0, lY0, PW, lH, PALETTE.well);

  // Shaded 60..85% climax window
  const cX0 = xOfSec(dur * 0.6);
  const cX1 = xOfSec(dur * 0.85);
  rect(cX0, lY0, Math.max(2, cX1 - cX0), lH, PALETTE.vermilion, 0.11);
  dashV(Math.round(cX0), lY0, lY0 + lH, PALETTE.vermilion);
  dashV(Math.round(cX1), lY0, lY0 + lH, PALETTE.vermilion);
  text('60-85% CLIMAX', cX0 + (cX1 - cX0) * 0.5, lY0 + 5, PALETTE.vermilion, 8, 'c');

  // Loudness Y-axis (-60..0 LUFS)
  const dbY = (lufs: number): number => lY0 + lH * (clamp(lufs, -60, 0) / -60);
  for (let d = 0; d >= -60; d -= 15) {
    const yy = Math.round(dbY(d));
    rect(PX0, yy, PW, 1, PALETTE.grid);
    text(`${d}`, PX0 - 6, yy - 4, PALETTE.muted, 8, 'r');
  }
  dashH(PX0, PX0 + PW, Math.round(dbY(-14)), PALETTE.ink);
  text('-14', PX0 - 6, dbY(-14) - 4, PALETTE.ink, 8, 'r');

  // Impact & vacuum markers
  const sr = integrity.sampleRate || 48_000;
  for (const v of law.detectedVacuums) {
    const vx0 = xOfSec(v.startSec);
    const vx1 = xOfSec(v.endSec);
    rect(vx0, lY0, Math.max(2, vx1 - vx0), lH, PALETTE.cobalt, 0.22);
    rect(Math.round(xOfSec(v.hitSec)), lY0, 2, lH, PALETTE.vermilion);
  }
  if (input.mixPlan) {
    for (const imp of input.mixPlan.impacts) {
      const vx0 = xOfSec(imp.vacuumStart / sr);
      const vx1 = xOfSec(imp.hit / sr);
      rect(vx0, lY0, Math.max(2, vx1 - vx0), 6, PALETTE.cobalt);
      rect(Math.round(xOfSec(imp.hit / sr)), lY0, 2, lH, PALETTE.vermilion);
    }
    const cx = Math.round(xOfSec(input.mixPlan.climaxSample / sr));
    dashV(cx, lY0, lY0 + lH, PALETTE.ink);
  }

  // Curves: 3s short-term (cobalt), 400ms momentary (vermilion)
  if (law.shortTermCurve.length > 1) {
    for (let i = 1; i < law.shortTermCurve.length; i++) {
      const a = law.shortTermCurve[i - 1];
      const b = law.shortTermCurve[i];
      line(xOfSec(a.timeSec), dbY(a.lufs), xOfSec(b.timeSec), dbY(b.lufs), PALETTE.cobalt, 2);
    }
  }
  if (law.momentaryCurve.length > 1) {
    for (let i = 1; i < law.momentaryCurve.length; i++) {
      const a = law.momentaryCurve[i - 1];
      const b = law.momentaryCurve[i];
      line(xOfSec(a.timeSec), dbY(a.lufs), xOfSec(b.timeSec), dbY(b.lufs), PALETTE.vermilion, 2);
    }
  }

  // Time axis labels
  const tStep = dur <= 8 ? 1 : dur <= 20 ? 2 : dur <= 45 ? 5 : 10;
  for (let t = 0; t <= dur + 1e-6; t += tStep) {
    const tx = Math.round(xOfSec(t));
    rect(tx, lY0 + lH, 1, 4, PALETTE.muted);
    text(`${Math.round(t)}S`, tx, lY0 + lH + 6, PALETTE.muted, 8, 'c');
  }

  // Legend
  rect(W - 252, p1Y + 8, 10, 3, PALETTE.vermilion);
  text('400MS', W - 238, p1Y + 7, PALETTE.vermilion, 8);
  rect(W - 180, p1Y + 8, 10, 3, PALETTE.cobalt);
  text('3S', W - 166, p1Y + 7, PALETTE.cobalt, 8);
  rect(W - 132, p1Y + 6, 8, 8, PALETTE.cobalt, 0.35);
  text('VACUUM', W - 120, p1Y + 7, PALETTE.muted, 8);

  // ---- 3. Limiter Gain-Reduction Strip
  const p2Y = 268;
  const p2H = 86;
  const grPanelTitle = hasV2Checks
    ? `LIMITER GAIN REDUCTION (DB) // V2 L14 HARD CAP  MAX-GR ${maxGrLabel} (<= 4 DB, P95 <= 1.5 DB)`
    : 'LIMITER GAIN REDUCTION (DB) // ADVISORY MAX <= 6 DB, P95 <= 3 DB';
  panel(14, p2Y, W - 28, p2H, grPanelTitle);
  const gY0 = p2Y + 24;
  const gH = 50;
  rect(PX0, gY0, PW, gH, PALETTE.well);
  const grY = (db: number): number => gY0 + (clamp(db, 0, 12) / 12) * gH;
  const grRedMax = hasV2Checks ? 4 : 6;
  const grMarks = hasV2Checks ? [0, 1.5, 4, 12] : [0, 3, 6, 12];
  for (const d of grMarks) {
    const yy = Math.round(grY(d));
    if (d === grMarks[1] || d === grMarks[2]) dashH(PX0, PX0 + PW, yy, PALETTE.vermilion);
    else rect(PX0, yy, PW, 1, PALETTE.grid);
    if (!hasV2Checks || d !== 1.5) {
      text(`${d}`, PX0 - 6, yy - 4, d === grRedMax ? PALETTE.vermilion : PALETTE.muted, 8, 'r');
    }
  }

  let grTrace: AudioBufferLike | null = null;
  let grFlatVal = 0;
  if (input.limiterGrDb) {
    if ('maxDb' in input.limiterGrDb) {
      grTrace = input.limiterGrDb.traceDb ?? null;
      grFlatVal = input.limiterGrDb.p95Db;
    } else {
      grTrace = input.limiterGrDb;
    }
  }
  if (grTrace && grTrace.length > 0) {
    const step = Math.max(1, Math.floor(grTrace.length / PW));
    for (let c = 0; c < PW; c++) {
      const a = Math.floor((c / PW) * grTrace.length);
      const b = Math.min(grTrace.length, a + step);
      let mx = 0;
      for (let i = a; i < b; i++) {
        const v = Math.abs(grTrace[i]);
        if (v > mx) mx = v;
      }
      const yy = grY(mx);
      if (yy > gY0) {
        rect(PX0 + c, gY0, 1, yy - gY0, mx > grRedMax ? PALETTE.vermilion : PALETTE.cobalt);
      }
    }
  } else if (grFlatVal > 0) {
    rect(PX0, gY0, PW, grY(grFlatVal) - gY0, grFlatVal > grRedMax ? PALETTE.vermilion : PALETTE.cobalt, 0.55);
  } else {
    rect(PX0, gY0, PW, 2, PALETTE.cobalt);
  }

  // ---- 4. Spectral Band Profile vs Per-Profile Target Curve + Scorecard
  const p3Y = 362;
  const p3H = 172;
  const spW = 556;
  panel(14, p3Y, spW, p3H, `SPECTRAL PROFILE VS ${profileWin.profile.toUpperCase()} TARGET`);
  {
    const rows: readonly {
      readonly label: string;
      readonly value: number;
      readonly min: number;
      readonly max: number;
      readonly target: readonly [number, number];
      readonly unit: string;
    }[] = [
      { label: '<250 HZ', value: law.sub250Pct, min: 0, max: 100, target: profileWin.subLowPctRange, unit: '%' },
      { label: 'BODY 250-2K', value: law.bodyPct, min: 0, max: 100, target: profileWin.bodyPctRange, unit: '%' },
      { label: 'SNAP 2-6K', value: law.snapDb, min: -30, max: 0, target: profileWin.snapDbRange, unit: 'DB' },
      { label: 'AIR 8-16K', value: law.airDb, min: -30, max: 0, target: profileWin.airDbRange, unit: 'DB' },
    ];
    const lx = 26;
    const bx = 132;
    const bw = 310;
    const y0 = p3Y + 34;
    const rowH = 31;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const y = y0 + i * rowH;
      const span = r.max - r.min;
      const norm = (v: number): number => clamp((v - r.min) / span, 0, 1);
      text(r.label, lx, y + 4, PALETTE.ink, 8);
      rect(bx, y, bw, 18, PALETTE.well);
      const t0 = bx + norm(r.target[0]) * bw;
      const t1 = bx + norm(r.target[1]) * bw;
      rect(t0, y, Math.max(2, t1 - t0), 18, PALETTE.cobalt, 0.24);
      rect(t0, y, 1, 18, PALETTE.cobalt);
      rect(t1, y, 1, 18, PALETTE.cobalt);
      const ok = r.value >= r.target[0] && r.value <= r.target[1];
      const barW = Math.max(2, norm(r.value) * bw);
      rect(bx, y + 5, barW, 8, ok ? PALETTE.cobalt : PALETTE.vermilion);
      text(`${fmt(r.value)}${r.unit}`, bx + bw + 8, y + 4, ok ? PALETTE.ink : PALETTE.vermilion, 8);
    }
  }

  // Scorecard panel
  const scX = 14 + spW + 8;
  const scW = W - scX - 14;
  panel(scX, p3Y, scW, p3H, `SCORECARD  (A: ${tierAChecks.filter((c) => !c.ok).length} WARN)`);
  if (hasV2Checks) {
    const sx0 = scX + 10;
    const sy0 = p3Y + 30;
    for (let i = 0; i < tierTChecks.length; i++) {
      const c = tierTChecks[i];
      const col = i < 5 ? 0 : 1;
      const row = i % 5;
      badge(sx0 + col * 66, sy0 + row * 26, 62, 20, `${c.id} ${c.ok ? 'OK' : 'FAIL'}`, c.ok, 7);
    }
    const lx0 = scX + 144;
    for (let i = 0; i < tierLChecks.length; i++) {
      const c = tierLChecks[i];
      const col = Math.floor(i / 7);
      const row = i % 7;
      badge(lx0 + col * 72, sy0 + row * 19, 68, 15, `${c.id} ${c.skipped ? 'N/A' : c.ok ? 'OK' : 'FAIL'}`, c.ok, 7);
    }
  } else {
    const colW = 86;
    const sx0 = scX + 12;
    const sy0 = p3Y + 30;
    for (let i = 0; i < tierTChecks.length; i++) {
      const c = tierTChecks[i];
      const col = i < 5 ? 0 : 1;
      const row = i % 5;
      const cx = sx0 + col * colW;
      const cy = sy0 + row * 26;
      badge(cx, cy, 78, 20, `${c.id} ${c.ok ? 'OK' : 'FAIL'}`, c.ok);
    }
    for (let i = 0; i < tierLChecks.length; i++) {
      const c = tierLChecks[i];
      const col = 2 + Math.floor(i / 7);
      const row = i % 7;
      const cx = sx0 + col * 88;
      const cy = sy0 + row * 19;
      badge(cx, cy, 80, 15, `${c.id} ${c.skipped ? 'N/A' : c.ok ? 'OK' : 'FAIL'}`, c.ok);
    }
  }

  // ---- 5. Foreground-Stream Lane Over Time (0..4, S1 ceiling = 3)
  const p4Y = 542;
  const p4H = 86;
  panel(14, p4Y, W - 28, p4H, 'FOREGROUND STREAMS OVER TIME (0..4) // S1 CEILING AT 3');
  const fY0 = p4Y + 24;
  const fH = 50;
  rect(PX0, fY0, PW, fH, PALETTE.well);
  const sY = (streams: number): number => fY0 + fH - (clamp(streams, 0, 4) / 4) * fH;
  for (let s = 0; s <= 4; s++) {
    const yy = Math.round(sY(s));
    if (s === 3) dashH(PX0, PX0 + PW, yy, PALETTE.vermilion);
    else rect(PX0, yy, PW, 1, PALETTE.grid);
    text(`${s}`, PX0 - 6, yy - 4, s === 3 ? PALETTE.vermilion : PALETTE.muted, 8, 'r');
  }
  const act = law.stemActivityPer100ms;
  if (act.length > 0) {
    const slotW = PW / act.length;
    for (let i = 0; i < act.length; i++) {
      const count = act[i];
      const x = PX0 + i * slotW;
      const yy = sY(count);
      const barH = fY0 + fH - yy;
      if (barH > 0) {
        rect(x, yy, Math.max(1, Math.ceil(slotW)), barH, count > 3 ? PALETTE.vermilion : PALETTE.cobalt);
      }
    }
  }

  const png = encodePng(W, H, rgba);
  return {
    width: W,
    height: H,
    png,
    sha256: sha256Hex(png),
  };
}

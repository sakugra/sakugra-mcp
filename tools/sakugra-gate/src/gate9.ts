/**
 * Gate 9: cinema deliverables (ffprobe stream checks, ebur128 loudness, freeze/PSNR, safe zone, provenance and
 * SHA manifests) plus the S4.2 acoustic sight plate. Split out of `gates.ts`, which re-exports it.
 */
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { SAFE_ZONE_9X16, sha256Hex, verifyProvenanceReceipt, type SakugraProvenanceReceipt } from '@sakugra/contracts';
import { renderAcousticSightPlate, type AcousticSightReport } from './acousticSight.ts';
import type { Gate9Profile } from './gate9Profiles.ts';

export interface Gate9Check {
  id: string;
  ok: boolean;
  value: unknown;
  want: string;
}

/** Gate 9 is not one of the eight export gates (GateReport is fixed at eight), so it has its own result: every check, and one line per failed check. */
export interface Gate9Result {
  status: 'pass' | 'fail';
  checks: Gate9Check[];
  failures: string[];
  /** Acoustic sight metrics of the first audio file (else the video's track), and where its plate was written (null = not written). */
  acousticSight?: AcousticSightReport & { platePath: string | null };
  /** Resolved comfort profile the acoustic sight thresholds came from (`'sound-law-s4.2'` when none was given). */
  sonicProfile?: string;
}

export interface SafeBox {
  id: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Gate9Options {
  /** Binary paths (default: `ffmpeg` / `ffprobe` from PATH). */
  ffmpeg?: string;
  ffprobe?: string;
  width?: number;
  height?: number;
  fps?: number;
  codec?: string;
  pixFmt?: string;
  /** When set: exact decoded frame count, and duration = frames / fps. */
  frames?: number;
  /** Required audio stream of the video; `false` = no audio requirement. */
  audio?: { codec: string; sampleRate: number; channels: number } | false;
  lufs?: number;
  lufsTolerance?: number;
  truePeakMaxDbtp?: number;
  freezeNoise?: number;
  freezeMinSeconds?: number;
  psnrMinDb?: number;
  psnrMeanDb?: number;
  safe?: { x0: number; y0: number; x1: number; y1: number };
  /** Fail the gate on the S4.2 acoustic sight thresholds instead of only reporting them. */
  enforceAcousticSight?: boolean;
}

export interface Gate9Input {
  video: string;
  /** Extra audio files (e.g. the master WAV) held to the same loudness window as the video's own track. */
  audioFiles?: string[];
  /** Hero frames: decoded frame `frame` of the video against its lossless PNG, encoder loss only (ideal BT.709 4:2:0). */
  psnr?: { frame: number; png: string }[];
  /** UI / caption boxes that must lie inside the safe zone. */
  boxes?: SafeBox[];
  /** A provenance receipt, with the directory its asset paths are relative to. */
  receipt?: { receipt: SakugraProvenanceReceipt; root: string };
  /** SHA-256 manifest: file path (relative to `root`) -> expected hex digest. */
  manifest?: { root: string; sha256: Record<string, string> };
  /** Where to write acoustic_sight_plate.png (default: beside the video, whenever there is audio); `false` skips it. */
  acousticSightPlatePath?: string | false;
  /**
   * Comfort profile / sonic cartridge for the acoustic sight thresholds (`resolveComfortTargets`); `'rave-hyperpop'` / `'S-rave'` opts into S-rave.
   * A `Gate9Profile` (`'cinematic_impact' | 'ambient_chamber' | 'electronic_rave'`) selects the calibrated genre targets and enforces the whistle / hiss detectors.
   */
  profile?: Gate9Profile | (string & {});
  cartridgeId?: string;
  /** Force the narrowband-whistle / hiss detectors to hard checks without a `Gate9Profile`. */
  enforceArtifacts?: boolean;
}

export const GATE9_SAFE = { x0: SAFE_ZONE_9X16.x0, y0: SAFE_ZONE_9X16.y0, x1: SAFE_ZONE_9X16.x1, y1: SAFE_ZONE_9X16.y1 } as const;

type ProbeStream = Record<string, string | number | undefined>;

/** ffprobe `-show_streams -of json` against the delivery contract (pure). */
export function checkCinemaProbe(probe: { streams?: ProbeStream[] }, o: Gate9Options = {}): Gate9Check[] {
  const { width = 1080, height = 1920, fps = 60, codec = 'h264', pixFmt = 'yuv420p' } = o;
  const audio = o.audio === undefined ? { codec: 'aac', sampleRate: 48000, channels: 2 } : o.audio;
  const checks: Gate9Check[] = [];
  const v = (probe.streams ?? []).find((s) => s.codec_type === 'video');
  const a = (probe.streams ?? []).find((s) => s.codec_type === 'audio');
  const add = (id: string, ok: boolean, value: unknown, want: string): void => void checks.push({ id, ok, value, want });
  if (!v) return [{ id: 'video.stream', ok: false, value: null, want: 'a video stream' }];
  add('video.codec', v.codec_name === codec, v.codec_name, codec);
  add('video.size', v.width === width && v.height === height, `${v.width}x${v.height}`, `${width}x${height}`);
  add('video.pix_fmt', v.pix_fmt === pixFmt, v.pix_fmt, pixFmt);
  add('video.fps', v.r_frame_rate === `${fps}/1` && v.avg_frame_rate === `${fps}/1`, `${v.r_frame_rate} avg ${v.avg_frame_rate}`, `${fps}/1 exactly`);
  if (o.frames !== undefined) {
    add('video.frames', Number(v.nb_read_frames) === o.frames, Number(v.nb_read_frames), String(o.frames));
    add('video.duration', Math.abs(Number(v.duration) - o.frames / fps) < 1e-6, Number(v.duration), `${o.frames / fps} s`);
  }
  if (audio) add('audio.stream', a?.codec_name === audio.codec && Number(a.sample_rate) === audio.sampleRate && Number(a.channels) === audio.channels, a ? `${a.codec_name} ${a.sample_rate} Hz ${a.channels} ch` : null, `${audio.codec} ${audio.sampleRate} Hz ${audio.channels} ch`);
  return checks;
}

/** Integrated loudness / true peak / LRA from the `Summary:` block of ffmpeg's `ebur128=peak=true` stderr (pure). NaN when absent. */
export function parseEbur128(stderr: string): { lufs: number; true_peak_dbtp: number; lra: number } {
  const summary = stderr.slice(stderr.lastIndexOf('Summary:'));
  const num = (re: RegExp): number => {
    const m = re.exec(summary)?.[1];
    return m === undefined ? NaN : m === '-inf' ? -Infinity : Number(m);
  };
  return { lufs: num(/I:\s+(-?[\d.]+|-inf) LUFS/), true_peak_dbtp: num(/Peak:\s+(-?[\d.]+|-inf) dBFS/), lra: num(/LRA:\s+(-?[\d.]+) LU/) };
}

/** `freeze_start` timestamps (seconds) from ffmpeg freezedetect stderr (pure). */
export function parseFreezeStarts(stderr: string): number[] {
  return (stderr.match(/freeze_start: [\d.]+/g) ?? []).map((s) => Number(s.split(': ')[1]));
}

/** `average` PSNR in dB from ffmpeg's psnr filter stderr (pure). NaN when absent, Infinity when identical. */
export function parsePsnrAverage(stderr: string): number {
  const m = /average:(inf|[\d.]+)/.exec(stderr)?.[1];
  return m === undefined ? NaN : m === 'inf' ? Infinity : Number(m);
}

/** Boxes outside the safe zone, one sentence each (pure). */
export function checkSafeZone(boxes: readonly SafeBox[], zone: { x0: number; y0: number; x1: number; y1: number } = GATE9_SAFE): string[] {
  return boxes.filter((b) => b.x0 < zone.x0 || b.x1 > zone.x1 || b.y0 < zone.y0 || b.y1 > zone.y1).map((b) => `${b.id} [${b.x0},${b.y0}..${b.x1},${b.y1}] leaves the safe zone x ${zone.x0}..${zone.x1}, y ${zone.y0}..${zone.y1}`);
}

/** Every listed file exists and hashes to its manifest digest (pure over `read`). */
export function checkSha256Manifest(sha256: Readonly<Record<string, string>>, read: (path: string) => Uint8Array | null): string[] {
  const out: string[] = [];
  for (const [path, want] of Object.entries(sha256)) {
    const bytes = read(path);
    if (!bytes) out.push(`${path}: missing`);
    else if (sha256Hex(bytes) !== want) out.push(`${path}: sha256 ${sha256Hex(bytes).slice(0, 12)} !== manifest ${want.slice(0, 12)}`);
  }
  return out;
}

const readOrNull = (root: string, path: string): Uint8Array | null => {
  try {
    return new Uint8Array(readFileSync(join(root, path)));
  } catch {
    return null;
  }
};

/**
 * Gate 9: the encoded cinema deliverable against its delivery contract, measured on the
 * files and not on the renderer's claims. ffprobe cadence/dimensions, ebur128 loudness and
 * true peak, freezedetect, encoder-only PSNR against lossless references, the provenance
 * receipt, a SHA-256 manifest, and the 9:16 safe zone. Each optional input is checked only when given.
 */
export function gate9Cinema(input: Gate9Input, o: Gate9Options = {}): Gate9Result {
  const ffmpeg = o.ffmpeg ?? 'ffmpeg';
  const ffprobe = o.ffprobe ?? 'ffprobe';
  const { lufs = -14, lufsTolerance = 0.4, truePeakMaxDbtp = -1, freezeNoise = 0.0005, freezeMinSeconds = 0.25, psnrMinDb = 30, psnrMeanDb = 38 } = o;
  const checks: Gate9Check[] = [];
  const check = (id: string, ok: boolean, value: unknown, want: string): void => void checks.push({ id, ok, value, want });
  const run = (bin: string, args: string[]) => spawnSync(bin, args, { encoding: 'utf8', maxBuffer: 1 << 26 });
  let acousticSight: Gate9Result['acousticSight'];
  const finish = (): Gate9Result => {
    const failures = checks.filter((c) => !c.ok).map((c) => `${c.id}: got ${JSON.stringify(c.value)}, want ${c.want}`);
    return { status: failures.length ? 'fail' : 'pass', checks, failures, ...(acousticSight ? { acousticSight, sonicProfile: acousticSight.sonicProfile } : {}) };
  };

  const probeRun = run(ffprobe, ['-v', 'error', ...(o.frames !== undefined ? ['-count_frames'] : []), '-show_streams', '-show_format', '-of', 'json', input.video]);
  let probe: { streams?: ProbeStream[] } = {};
  try {
    probe = JSON.parse(probeRun.stdout) as typeof probe;
  } catch {
    // reported below
  }
  if (probeRun.status !== 0 || !probe.streams) {
    check('probe.run', false, (probeRun.error?.message ?? probeRun.stderr ?? '').trim().slice(0, 200) || `exit ${probeRun.status}`, 'ffprobe reads the video');
    return finish();
  }
  checks.push(...checkCinemaProbe(probe, o));
  const hasAudio = probe.streams.some((s) => s.codec_type === 'audio');

  const fz = run(ffmpeg, ['-hide_banner', '-nostats', '-i', input.video, '-map', '0:v:0', '-vf', `freezedetect=n=${freezeNoise}:d=${freezeMinSeconds}`, '-f', 'null', '-']);
  const freezes = parseFreezeStarts(fz.stderr ?? '');
  check('motion.freezedetect', fz.status === 0 && freezes.length === 0, fz.status === 0 ? freezes : `ffmpeg exit ${fz.status}`, `no frozen span >= ${freezeMinSeconds} s`);

  const loud = (label: string, file: string): void => {
    const m = parseEbur128(run(ffmpeg, ['-hide_banner', '-nostats', '-i', file, '-map', '0:a:0', '-af', 'ebur128=peak=true', '-f', 'null', '-']).stderr ?? '');
    check(`audio.${label}.lufs`, Math.abs(m.lufs - lufs) <= lufsTolerance, m.lufs, `${lufs} +- ${lufsTolerance} LUFS`);
    check(`audio.${label}.true_peak`, m.true_peak_dbtp <= truePeakMaxDbtp, m.true_peak_dbtp, `<= ${truePeakMaxDbtp} dBTP`);
  };
  if (hasAudio) loud('video', input.video);
  for (const f of input.audioFiles ?? []) loud(basename(f), f);

  const sightSrc = input.audioFiles?.[0] ?? (hasAudio ? input.video : null);
  if (sightSrc && (input.acousticSightPlatePath !== false || o.enforceAcousticSight)) {
    const pcm = spawnSync(ffmpeg, ['-v', 'error', '-i', sightSrc, '-map', '0:a:0', '-ac', '2', '-ar', '48000', '-f', 'f32le', '-'], { maxBuffer: 1 << 30 });
    const frames = pcm.status === 0 ? Math.floor(pcm.stdout.byteLength / 8) : 0;
    if (frames > 0) {
      const inter = new Float32Array(pcm.stdout.buffer.slice(pcm.stdout.byteOffset, pcm.stdout.byteOffset + frames * 8));
      const left = new Float32Array(frames), right = new Float32Array(frames);
      for (let i = 0; i < frames; i++) {
        left[i] = inter[2 * i];
        right[i] = inter[2 * i + 1];
      }
      const plate = renderAcousticSightPlate({ left, right, sampleRate: 48000 }, { title: basename(sightSrc), profile: input.profile, cartridgeId: input.cartridgeId, enforceArtifacts: input.enforceArtifacts });
      const platePath = input.acousticSightPlatePath === false ? null : (input.acousticSightPlatePath ?? join(dirname(input.video), 'acoustic_sight_plate.png'));
      if (platePath) writeFileSync(platePath, plate.png);
      acousticSight = { ...plate.report, platePath };
      if (o.enforceAcousticSight) for (const c of plate.report.checks) if (c.hard) check(`acoustic.${c.id}`, c.ok, c.value, c.want);
    } else if (o.enforceAcousticSight) {
      check('acoustic.decode', false, (pcm.error?.message ?? pcm.stderr?.toString() ?? '').trim().slice(0, 200) || `exit ${pcm.status}`, `ffmpeg decodes ${basename(sightSrc)} to PCM`);
    }
  }

  if (input.psnr?.length) {
    const dbs = input.psnr.map((p) => {
      const sel = `[0:v]select='eq(n\\,${p.frame})',setpts=PTS-STARTPTS`;
      const lavfi = `${sel},format=yuv420p[a];[1:v]scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p[b];[a][b]psnr`;
      return parsePsnrAverage(run(ffmpeg, ['-hide_banner', '-nostats', '-i', input.video, '-i', p.png, '-lavfi', lavfi, '-frames:v', '1', '-f', 'null', '-']).stderr ?? '');
    });
    const mean = dbs.reduce((s, x) => s + x, 0) / dbs.length;
    check('fidelity.encoder_psnr', dbs.every((x) => x >= psnrMinDb) && mean >= psnrMeanDb, { mean_db: Math.round(mean * 100) / 100, frames: dbs }, `encoder loss only: >= ${psnrMinDb} dB every frame, mean >= ${psnrMeanDb} dB`);
  }

  if (input.boxes) {
    const bad = checkSafeZone(input.boxes, o.safe ?? GATE9_SAFE);
    check('safe.boxes', bad.length === 0, bad.slice(0, 5), 'every box inside the safe zone');
  }
  if (input.receipt) {
    const { receipt, root } = input.receipt;
    const bytes: Record<string, Uint8Array> = {};
    for (const a of receipt.assets) {
      const b = readOrNull(root, a.path);
      if (b) bytes[a.path] = b;
    }
    const problems = verifyProvenanceReceipt(receipt, bytes);
    check('provenance.verifyProvenanceReceipt', problems.length === 0, problems.slice(0, 5), '[] (receipt matches the bytes on disk, ai_generated_pixels === 0)');
  }
  if (input.manifest) {
    const { root, sha256 } = input.manifest;
    const bad = checkSha256Manifest(sha256, (p) => readOrNull(root, p));
    check('provenance.sha256_manifest', bad.length === 0, bad.slice(0, 5), `${Object.keys(sha256).length} files hash as listed`);
  }
  return finish();
}

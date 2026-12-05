/**
 * Off-Screen Godot 4.7.2 Forward+ Vulkan `--write-movie` & FFmpeg VBV Pipe (`moviePipe.ts`).
 *
 * Node-only entry (`@sakugra/cinema-gpu/node`):
 *  - Bakes `60 Hz` `EvaluatedCinemaCamera` frames (`SPLINE_DOLLY`, `BULLET_TIME_ORBIT` + `simTime(t)`, `VERTIGO_DOLLY_ZOOM`).
 *  - Runs Godot 4.7.2 Forward+ (`vulkan`) `--write-movie <raw.avi> --fixed-fps <fps>` off-screen (`-4000,-4000`)
 *    eliminating the `75%` Playwright screenshot IPC bottleneck.
 *  - Encodes both a VBV-capped H.264 master MP4 (`-crf 19 -maxrate 16M -bufsize 32M`) and an optional
 *    true `60 fps` lightweight review MP4 (`360x640` / `640x360`, `-crf 24 -maxrate 1300k -bufsize 2600k`, `~5 MB/30s`).
 */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CinemaSceneDoc, sha256Hex, validate, type AudioAnalysisSpec } from '@sakugra/contracts';
import {
  godotOffscreenDisplayArgs,
  isolatedToolEnv,
  resolveFfmpegPath,
  resolveGodotPath,
  resolveVaapiDevice,
} from '@sakugra/contracts/node-host';
import { analyzeBreakcorePcm, encodeStereoWav16, synthesizeStarterBreakcoreStereo } from '@sakugra/mocap-bridge';
import { bakeCameraTrackFrames, type EvaluatedCinemaCamera } from './cameraRig.ts';

const RUNTIME_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'godot-runtime');

export interface CinemaVulkanRenderOptions {
  doc: CinemaSceneDoc;
  outPath: string;
  reviewOutPath?: string | null;
  repoRoot: string;
  width?: number;
  height?: number;
  maxFrames?: number;
  audio?: AudioAnalysisSpec | null;
  wavBytes?: Uint8Array | null;
  videoEncoder?: 'libx264' | 'h264_amf' | 'h264_vaapi';
}

export interface CinemaVulkanRenderResult {
  ok: true;
  outPath: string;
  bytes: number;
  sha256: string;
  reviewOutPath: string | null;
  reviewBytes: number | null;
  frames: number;
  fps: number;
  width: number;
  height: number;
  godotElapsedMs: number;
  encodeElapsedMs: number;
  effectiveRenderFps: number;
  cameraFrames: EvaluatedCinemaCamera[];
}

export function defaultAspectResolution(aspect: CinemaSceneDoc['aspect'], preview = false): [number, number] {
  if (aspect === '9:16') return preview ? [360, 640] : [1080, 1920];
  if (aspect === '1:1') return preview ? [480, 480] : [1080, 1080];
  return preview ? [640, 360] : [1920, 1080];
}

export function renderCinemaSceneVulkan(opts: CinemaVulkanRenderOptions): CinemaVulkanRenderResult {
  const errs = validate(CinemaSceneDoc, opts.doc);
  if (errs.length > 0) throw new Error(`CinemaSceneDoc invalid: ${errs[0]}`);

  const godot = resolveGodotPath();
  if (!godot || !existsSync(godot)) {
    throw new Error(`Godot 4.7.2 binary not found at ${godot} (set CF_GODOT)`);
  }
  const ffmpeg = resolveFfmpegPath();
  if (!ffmpeg) {
    throw new Error('ffmpeg binary not found (set CF_FFMPEG or install system ffmpeg)');
  }

  const [defW, defH] = defaultAspectResolution(opts.doc.aspect, false);
  const width = Math.max(64, Math.min(2160, (opts.width ?? defW) & ~1));
  const height = Math.max(64, Math.min(2160, (opts.height ?? defH) & ~1));
  const fps = opts.doc.fps || 60;
  const totalFrames = Math.max(2, Math.min(opts.maxFrames ?? Math.round(opts.doc.duration * fps), Math.round(opts.doc.duration * fps)));
  const renderDurationSec = totalFrames / fps;

  let wavBytes = opts.wavBytes ?? null;
  let audio = opts.audio ?? null;
  if (!wavBytes || !audio) {
    const pcm = synthesizeStarterBreakcoreStereo(renderDurationSec, 48000, Math.round(opts.doc.bpm || 174));
    if (!wavBytes) wavBytes = encodeStereoWav16(pcm.left, pcm.right, pcm.sampleRate);
    if (!audio) audio = analyzeBreakcorePcm(pcm.mono, pcm.sampleRate, fps);
  }

  const cameraFrames = bakeCameraTrackFrames(opts.doc, audio, totalFrames);
  const runId = `cinema_${process.pid}_${Date.now()}`;
  const workDir = join(resolve(opts.repoRoot), '.tools', 'tmp', 'cinema-gpu', runId);
  mkdirSync(workDir, { recursive: true });
  mkdirSync(dirname(opts.outPath), { recursive: true });

  const jobJsonPath = join(workDir, 'job.json');
  const rawAviPath = join(workDir, 'raw_vulkan.avi');
  const wavPath = join(workDir, 'master_audio.wav');

  writeFileSync(
    jobJsonPath,
    JSON.stringify({ width, height, doc: opts.doc, cameraFrames }, null, 2) + '\n',
  );
  writeFileSync(wavPath, wavBytes);

  const env = isolatedToolEnv(opts.repoRoot, 'godot-cinema');

  try {
    const t0 = performance.now();
    const gRun = spawnSync(
      godot,
      [
        ...godotOffscreenDisplayArgs(),
        '--rendering-driver',
        'vulkan',
        '--resolution',
        `${width}x${height}`,
        '--position',
        '-4000,-4000',
        '--path',
        RUNTIME_DIR,
        'res://cinema_stage.tscn',
        '--write-movie',
        rawAviPath,
        '--fixed-fps',
        String(fps),
        '--',
        '--job',
        jobJsonPath,
      ],
      {
        cwd: RUNTIME_DIR,
        env,
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024,
        timeout: 180_000,
        windowsHide: true,
      },
    );
    const godotElapsedMs = Math.round(performance.now() - t0);

    if (gRun.error) throw new Error(`Godot Vulkan movie render failed: ${gRun.error.message}`);
    if (gRun.status !== 0 || !existsSync(rawAviPath)) {
      throw new Error(`Godot Vulkan exited ${gRun.status}: ${(gRun.stderr || gRun.stdout || '').slice(0, 600)}`);
    }

    const tEnc0 = performance.now();
    const vaapiDev = opts.videoEncoder === 'h264_vaapi' ? resolveVaapiDevice() : null;
    if (opts.videoEncoder === 'h264_vaapi' && !vaapiDev) {
      throw new Error('h264_vaapi requested, but no VA-API render device (/dev/dri/renderD128) was found');
    }
    const vaapiPreArgs = vaapiDev ? ['-vaapi_device', vaapiDev] : [];
    const vCodecArgs =
      opts.videoEncoder === 'h264_amf'
        ? ['-c:v', 'h264_amf', '-rc', 'vbr_peak', '-b:v', '12M', '-maxrate', '16M', '-bufsize', '32M', '-pix_fmt', 'yuv420p']
        : opts.videoEncoder === 'h264_vaapi'
          ? ['-vf', 'format=nv12,hwupload', '-c:v', 'h264_vaapi', '-rc_mode', 'VBR', '-b:v', '12M', '-maxrate', '16M']
          : ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-maxrate', '16M', '-bufsize', '32M', '-pix_fmt', 'yuv420p'];

    const ffMaster = spawnSync(
      ffmpeg,
      [
        '-y',
        '-v',
        'error',
        ...vaapiPreArgs,
        '-i',
        rawAviPath,
        '-i',
        wavPath,
        ...vCodecArgs,
        '-r',
        String(fps),
        '-c:a',
        'aac',
        '-b:a',
        '192k',
        '-shortest',
        '-movflags',
        '+faststart',
        opts.outPath,
      ],
      { env, encoding: 'utf8', windowsHide: true },
    );
    if (ffMaster.status !== 0) {
      throw new Error(`ffmpeg master encode exited ${ffMaster.status}: ${ffMaster.stderr}`);
    }

    let reviewBytes: number | null = null;
    if (opts.reviewOutPath) {
      mkdirSync(dirname(opts.reviewOutPath), { recursive: true });
      const [revW, revH] = defaultAspectResolution(opts.doc.aspect, true);
      const ffRev = spawnSync(
        ffmpeg,
        [
          '-y',
          '-v',
          'error',
          '-i',
          rawAviPath,
          '-i',
          wavPath,
          '-vf',
          `scale=${revW}:${revH}:flags=lanczos`,
          '-c:v',
          'libx264',
          '-preset',
          'veryfast',
          '-crf',
          '24',
          '-maxrate',
          '1300k',
          '-bufsize',
          '2600k',
          '-r',
          String(fps),
          '-pix_fmt',
          'yuv420p',
          '-c:a',
          'aac',
          '-b:a',
          '128k',
          '-shortest',
          '-movflags',
          '+faststart',
          opts.reviewOutPath,
        ],
        { env, encoding: 'utf8', windowsHide: true },
      );
      if (ffRev.status !== 0) {
        throw new Error(`ffmpeg review encode exited ${ffRev.status}: ${ffRev.stderr}`);
      }
      reviewBytes = statSync(opts.reviewOutPath).size;
    }
    const encodeElapsedMs = Math.round(performance.now() - tEnc0);

    const bytes = statSync(opts.outPath).size;
    const sha256 = sha256Hex(new Uint8Array(readFileSync(opts.outPath)));
    const effectiveRenderFps = Math.round((totalFrames / Math.max(0.001, godotElapsedMs / 1000)) * 10) / 10;

    return {
      ok: true,
      outPath: opts.outPath,
      bytes,
      sha256,
      reviewOutPath: opts.reviewOutPath ?? null,
      reviewBytes,
      frames: totalFrames,
      fps,
      width,
      height,
      godotElapsedMs,
      encodeElapsedMs,
      effectiveRenderFps,
      cameraFrames,
    };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

/**
 * Render a fast single-frame (or micro-burst) Vulkan shot preview PNG at timestamp `tSec` in `< 2s`.
 */
export function renderCinemaShotPreviewVulkan(opts: {
  doc: CinemaSceneDoc;
  tSec: number;
  repoRoot: string;
  width?: number;
  height?: number;
  audio?: AudioAnalysisSpec | null;
}): { pngBytes: Uint8Array; width: number; height: number; camera: EvaluatedCinemaCamera; elapsedMs: number } {
  const errs = validate(CinemaSceneDoc, opts.doc);
  if (errs.length > 0) throw new Error(`CinemaSceneDoc invalid: ${errs[0]}`);

  const godot = resolveGodotPath();
  if (!godot || !existsSync(godot)) {
    throw new Error(`Godot 4.7.2 binary not found at ${godot}`);
  }

  const [defW, defH] = defaultAspectResolution(opts.doc.aspect, true);
  const width = Math.max(64, Math.min(1920, (opts.width ?? defW) & ~1));
  const height = Math.max(64, Math.min(1920, (opts.height ?? defH) & ~1));
  const fps = opts.doc.fps || 60;
  const clampedT = Math.max(0, Math.min(opts.doc.duration - 1 / fps, opts.tSec));
  // Render 2 frames so Godot SubViewport screen_texture mipmap is populated cleanly on frame 1!
  const f0 = bakeCameraTrackFrames(opts.doc, opts.audio)[Math.min(Math.round(clampedT * fps), Math.max(0, Math.round(opts.doc.duration * fps) - 1))];
  const runId = `shot_${process.pid}_${Date.now()}`;
  const workDir = join(resolve(opts.repoRoot), '.tools', 'tmp', 'cinema-gpu', runId);
  mkdirSync(workDir, { recursive: true });

  const jobJsonPath = join(workDir, 'job.json');
  const pngPatternPath = join(workDir, 'shot.png');
  writeFileSync(jobJsonPath, JSON.stringify({ width, height, doc: opts.doc, cameraFrames: [f0, f0] }, null, 2) + '\n');

  const env = isolatedToolEnv(opts.repoRoot, 'godot-cinema');
  try {
    const t0 = performance.now();
    const gRun = spawnSync(
      godot,
      [
        ...godotOffscreenDisplayArgs(),
        '--rendering-driver',
        'vulkan',
        '--resolution',
        `${width}x${height}`,
        '--position',
        '-4000,-4000',
        '--path',
        RUNTIME_DIR,
        'res://cinema_stage.tscn',
        '--write-movie',
        pngPatternPath,
        '--fixed-fps',
        String(fps),
        '--',
        '--job',
        jobJsonPath,
      ],
      { cwd: RUNTIME_DIR, env, encoding: 'utf8', timeout: 60_000, windowsHide: true },
    );
    const elapsedMs = Math.round(performance.now() - t0);
    // Godot --write-movie with `.png` writes `shot00000000.png`, `shot00000001.png`!
    const frame1 = join(workDir, 'shot00000001.png');
    const frame0 = join(workDir, 'shot00000000.png');
    const picked = existsSync(frame1) ? frame1 : existsSync(frame0) ? frame0 : null;
    if (gRun.status !== 0 || !picked) {
      throw new Error(`Godot Vulkan shot preview exited ${gRun.status}: ${(gRun.stderr || gRun.stdout || '').slice(0, 500)}`);
    }
    return {
      pngBytes: new Uint8Array(readFileSync(picked)),
      width,
      height,
      camera: f0,
      elapsedMs,
    };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

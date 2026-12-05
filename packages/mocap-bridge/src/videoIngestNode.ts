/**
 * Node-only `ffmpeg` audio decoder and handheld Pixel `.mp4` frame + depth-atlas ingester.
 * Exported via `@sakugra/mocap-bridge/node-ingest` so the root `@sakugra/mocap-bridge`
 * bundle remains 100% Node-free for browser Web Workers.
 *
 * Privacy rule: decoded frames and media stay strictly inside git-ignored `.tools/local-media/`.
 */
import { spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { encodePng, type AudioAnalysisSpec } from '@sakugra/contracts';
import { isolatedToolEnv, resolveFfmpegPath } from '@sakugra/contracts/node-host';
import { analyzeBreakcorePcm, encodeStereoWav16 } from './audioBreakcore.ts';
import { silhouetteDistanceDome } from './depthAtlas.ts';

export interface DecodedAudioBundle {
  sampleRate: number;
  wavBytes: Uint8Array;
  audio: AudioAnalysisSpec;
}

/** Decode any audio/video file to stereo 16-bit PCM WAV + `AudioAnalysisSpec` via system `ffmpeg`. */
export function decodeAudioFileBundle(
  audioPath: string,
  opts: { sampleRate?: number; fps?: number; waveformHz?: number; durationSec?: number; ffmpegPath?: string } = {},
): DecodedAudioBundle {
  const sr = opts.sampleRate ?? 44100;
  const ffmpeg = opts.ffmpegPath ?? resolveFfmpegPath();
  if (!ffmpeg) throw new Error('ffmpeg not found on PATH (set CF_FFMPEG)');
  const args = ['-v', 'error', '-i', resolve(audioPath)];
  if (opts.durationSec !== undefined && opts.durationSec > 0) {
    args.push('-t', String(opts.durationSec));
  }
  args.push('-ac', '2', '-ar', String(sr), '-f', 'f32le', '-');
  const r = spawnSync(ffmpeg, args, { maxBuffer: 128 * 1024 * 1024, windowsHide: true });
  if (r.error) throw new Error(`ffmpeg audio decode failed: ${r.error.message}`);
  if (r.status !== 0) throw new Error(`ffmpeg exited ${r.status}: ${(r.stderr ?? Buffer.alloc(0)).toString('utf8').trim()}`);
  const raw = r.stdout;
  const totalFloats = Math.floor(raw.byteLength / 4) & ~1;
  const frames = totalFloats >> 1;
  if (frames < 1) throw new Error(`no audio samples decoded from ${audioPath}`);
  const aligned = new Uint8Array(totalFloats * 4);
  aligned.set(new Uint8Array(raw.buffer, raw.byteOffset, totalFloats * 4));
  const interleaved = new Float32Array(aligned.buffer);
  const left = new Float32Array(frames);
  const right = new Float32Array(frames);
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    const l = interleaved[i * 2];
    const rr = interleaved[i * 2 + 1];
    left[i] = l;
    right[i] = rr;
    mono[i] = (l + rr) * 0.5;
  }
  const wavBytes = encodeStereoWav16(left, right, sr);
  const audio = analyzeBreakcorePcm(mono, sr, opts.fps ?? 60, opts.waveformHz ?? 160);
  return { sampleRate: sr, wavBytes, audio };
}

/** Decode any audio/video file to mono `44.1 kHz` Float32 PCM via system `ffmpeg` and analyze it. */
export function analyzeAudioFile(audioPath: string, opts: { sampleRate?: number; fps?: number; waveformHz?: number; ffmpegPath?: string } = {}): AudioAnalysisSpec {
  return decodeAudioFileBundle(audioPath, opts).audio;
}

export interface VideoIngestResult {
  clipId: string;
  outDir: string;
  fps: number;
  width: number;
  height: number;
  frameCount: number;
  atlasCols: number;
  atlasRows: number;
  depthAtlasPath: string;
}

/**
 * Extract RGBA frames from a local `.mp4` / `.webm` clip via `ffmpeg`, auto-segment foreground
 * against border background colour when alpha is opaque, and bake a tiled Euclidean-dome
 * `depth_atlas.png` inside git-ignored `.tools/local-media/<clipId>/`.
 */
export function ingestVideoDepthAtlas(
  videoPath: string,
  repoRoot: string,
  opts: { clipId?: string; fps?: number; cellW?: number; cellH?: number; maxFrames?: number; ffmpegPath?: string } = {},
): VideoIngestResult {
  const clipId = (opts.clipId ?? 'clip_01').replace(/[^a-zA-Z0-9_-]/g, '_');
  const fps = opts.fps ?? 24;
  const cellW = opts.cellW ?? 92;
  const cellH = opts.cellH ?? 120;
  const maxFrames = opts.maxFrames ?? 48;
  const ffmpeg = opts.ffmpegPath ?? resolveFfmpegPath();
  if (!ffmpeg) throw new Error('ffmpeg not found on PATH (set CF_FFMPEG)');
  const outDir = join(resolve(repoRoot), '.tools', 'local-media', clipId);
  mkdirSync(outDir, { recursive: true });

  const r = spawnSync(
    ffmpeg,
    [
      '-v', 'error',
      '-i', resolve(videoPath),
      '-vf', `fps=${fps},scale=${cellW}:${cellH}:flags=bilinear`,
      '-frames:v', String(maxFrames),
      '-f', 'rawvideo',
      '-pix_fmt', 'rgba',
      '-',
    ],
    { maxBuffer: 128 * 1024 * 1024, env: isolatedToolEnv(repoRoot, 'ffmpeg-home'), windowsHide: true },
  );
  if (r.error) throw new Error(`ffmpeg video ingest failed: ${r.error.message}`);
  if (r.status !== 0) throw new Error(`ffmpeg video ingest exited ${r.status}: ${(r.stderr ?? Buffer.alloc(0)).toString('utf8').trim()}`);

  const frameBytes = cellW * cellH * 4;
  const frameCount = Math.floor(r.stdout.byteLength / frameBytes);
  if (frameCount < 1) throw new Error(`no frames decoded from ${videoPath}`);

  const atlasCols = Math.min(8, frameCount);
  const atlasRows = Math.ceil(frameCount / atlasCols);
  const atlasW = atlasCols * cellW;
  const atlasH = atlasRows * cellH;
  const atlasRgba = new Uint8Array(atlasW * atlasH * 4);

  const mask = new Uint8Array(cellW * cellH);
  const luma = new Uint8Array(cellW * cellH);

  for (let fi = 0; fi < frameCount; fi++) {
    const src = new Uint8Array(r.stdout.buffer, r.stdout.byteOffset + fi * frameBytes, frameBytes);
    // Estimate border corner colour for automatic foreground matte when video has no alpha channel.
    const bgR = (src[0] + src[(cellW - 1) * 4]) >> 1;
    const bgG = (src[1] + src[(cellW - 1) * 4 + 1]) >> 1;
    const bgB = (src[2] + src[(cellW - 1) * 4 + 2]) >> 1;

    for (let i = 0, o = 0; i < cellW * cellH; i++, o += 4) {
      const pr = src[o], pg = src[o + 1], pb = src[o + 2], pa = src[o + 3];
      luma[i] = (77 * pr + 150 * pg + 29 * pb) >> 8;
      if (pa < 250) {
        mask[i] = pa;
      } else {
        const diff = Math.abs(pr - bgR) + Math.abs(pg - bgG) + Math.abs(pb - bgB);
        mask[i] = diff > 36 ? 255 : 0;
      }
    }
    const dome = silhouetteDistanceDome(mask, cellW, cellH, { luma });
    const col = fi % atlasCols;
    const row = Math.floor(fi / atlasCols);
    for (let y = 0; y < cellH; y++) {
      for (let x = 0; x < cellW; x++) {
        const i = y * cellW + x;
        const so = i * 4;
        const dst = ((row * cellH + y) * atlasW + (col * cellW + x)) * 4;
        // Pack RGB colour + dome depth in A (or grayscale depth in RGB + mask in A):
        // Store RGB = video colour, A = dome depth (0 = background, 1..255 = foreground 3D depth) so a single PNG carries both!
        atlasRgba[dst] = src[so];
        atlasRgba[dst + 1] = src[so + 1];
        atlasRgba[dst + 2] = src[so + 2];
        atlasRgba[dst + 3] = dome[i];
      }
    }
  }

  const depthAtlasPath = join(outDir, 'depth_atlas.png');
  writeFileSync(depthAtlasPath, encodePng(atlasW, atlasH, atlasRgba));
  writeFileSync(
    join(outDir, 'ingest.json'),
    JSON.stringify({ clipId, fps, width: cellW, height: cellH, frameCount, atlasCols, atlasRows, depthAtlas: 'depth_atlas.png' }, null, 2) + '\n',
  );
  return { clipId, outDir, fps, width: cellW, height: cellH, frameCount, atlasCols, atlasRows, depthAtlasPath };
}

/**
 * Cross-platform Windows + Linux (CachyOS / Debian / Arch) host binary and tool-directory
 * discovery. Node-only (`@sakugra/contracts/node-host`): NEVER imported by `@sakugra/contracts`
 * root index so Web Worker and browser bundles remain 100% Node-free.
 */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, homedir, tmpdir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';

export const IS_WINDOWS = process.platform === 'win32';

/** Find an executable along PATH (appending `.exe` on Windows when needed). */
export function findInPath(bin: string): string | null {
  const pathEnv = process.env.PATH ?? '';
  const exts = IS_WINDOWS && !/\.[a-z0-9]+$/i.test(bin) ? ['.exe', '.cmd', ''] : [''];
  for (const dir of pathEnv.split(delimiter)) {
    if (!dir) continue;
    // Skip Windows Store shim directory (`WindowsApps`), which triggers installer popups for `python`.
    if (IS_WINDOWS && /microsoft[\\/]windowsapps/i.test(dir)) continue;
    for (const ext of exts) {
      const cand = join(dir, bin + ext);
      if (existsSync(cand)) return cand;
    }
  }
  return null;
}

function envVal(...keys: string[]): string | undefined {
  for (const k of keys) {
    const v = process.env[k];
    if (v) return v;
  }
  return undefined;
}

/**
 * Resolve the Godot 4.7.2 binary across Windows (`win64_console.exe`) and Linux
 * (`~/projects/tools/godot/Godot_v4.7.2-stable_linux.x86_64`, `~/.local/bin/godot`, or PATH `godot`).
 */
export function resolveGodotPath(): string {
  const override = envVal('SAKUGRA_GODOT', 'CF_GODOT');
  if (override) return override;
  const home = homedir();
  const candidates = IS_WINDOWS
    ? [
        join(home, 'projects', 'tools', 'godot', 'Godot_v4.7.2-stable_win64_console.exe'),
        join(process.env.USERPROFILE ?? home, 'projects', 'tools', 'godot', 'Godot_v4.7.2-stable_win64_console.exe'),
      ]
    : [
        join(home, 'projects', 'tools', 'godot', 'Godot_v4.7.2-stable_linux.x86_64'),
        join(home, '.local', 'bin', 'godot'),
        '/usr/local/bin/godot',
        '/usr/bin/godot',
      ];
  for (const c of candidates) if (existsSync(c)) return c;
  return findInPath('godot') ?? candidates[0];
}

/**
 * On Linux Wayland sessions with XWayland (`DISPLAY` present), Godot's `--position -4000,-4000`
 * is ignored by native Wayland compositors (causing window pop during `--write-movie`) whereas
 * `--display-driver x11` honors off-screen coordinates while still binding RADV discrete Vulkan!
 */
export function godotOffscreenDisplayArgs(): string[] {
  if (IS_WINDOWS) return [];
  const forced = envVal('SAKUGRA_DISPLAY_DRIVER', 'CF_DISPLAY_DRIVER');
  if (forced) return ['--display-driver', forced];
  if (process.env.WAYLAND_DISPLAY && process.env.DISPLAY) {
    return ['--display-driver', 'x11'];
  }
  return [];
}

/** Resolve Linux VA-API render node (`/dev/dri/render-9070xt` or `/dev/dri/renderD128`) for hardware H.264 encode. */
export function resolveVaapiDevice(): string | null {
  if (IS_WINDOWS) return null;
  const override = envVal('SAKUGRA_VAAPI_DEVICE', 'CF_VAAPI_DEVICE');
  if (override) return existsSync(override) ? override : null;
  for (const cand of ['/dev/dri/render-9070xt', '/dev/dri/renderD128']) {
    if (existsSync(cand)) return cand;
  }
  return null;
}

/** Resolve `ffmpeg` across Windows and Linux (`SAKUGRA_FFMPEG` / `CF_FFMPEG` override supported). */
export function resolveFfmpegPath(): string | null {
  const override = envVal('SAKUGRA_FFMPEG', 'CF_FFMPEG');
  if (override) return existsSync(override) ? override : null;
  const fromPath = findInPath('ffmpeg');
  if (fromPath) return fromPath;
  if (!IS_WINDOWS && existsSync('/usr/bin/ffmpeg')) return '/usr/bin/ffmpeg';
  return null;
}

export function hasFfmpeg(): boolean {
  const ff = resolveFfmpegPath();
  if (!ff) return false;
  const r = spawnSync(ff, ['-version'], { stdio: 'ignore', timeout: 5000, windowsHide: true });
  return r.status === 0;
}

export interface BrowserLaunchChoice {
  channel?: string;
  executablePath?: string;
  extraArgs: string[];
}

const WIN_EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const WIN_CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const LINUX_BROWSERS = [
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/google-chrome',
  '/usr/bin/brave',
  '/usr/bin/brave-browser',
  '/usr/bin/microsoft-edge-stable',
  '/usr/bin/microsoft-edge',
];

/**
 * Resolve a local Chromium-based browser without downloading anything:
 *  - Respects `CF_BROWSER_EXECUTABLE` and `CF_BROWSER_CHANNEL`.
 *  - Windows: installed Edge (`msedge`) or Chrome.
 *  - Linux (CachyOS / Arch / Debian): `/usr/bin/chromium`, `google-chrome-stable`, `brave`, etc.
 */
export function resolveBrowserLaunch(): BrowserLaunchChoice | null {
  const winFlags = IS_WINDOWS
    ? ['--disable-features=MediaFoundationVideoCapture,MediaFoundationD3D11VideoCapture']
    : [];
  const browserExe = envVal('SAKUGRA_BROWSER_EXECUTABLE', 'CF_BROWSER_EXECUTABLE');
  if (browserExe) {
    return existsSync(browserExe)
      ? { executablePath: browserExe, extraArgs: winFlags }
      : null;
  }
  const browserChannel = envVal('SAKUGRA_BROWSER_CHANNEL', 'CF_BROWSER_CHANNEL');
  if (browserChannel) {
    return { channel: browserChannel, extraArgs: winFlags };
  }
  if (IS_WINDOWS) {
    if (existsSync(WIN_EDGE)) return { channel: 'msedge', extraArgs: winFlags };
    if (existsSync(WIN_CHROME)) return { executablePath: WIN_CHROME, extraArgs: winFlags };
    return null;
  }
  for (const exe of LINUX_BROWSERS) {
    if (existsSync(exe)) return { executablePath: exe, extraArgs: [] };
  }
  for (const bin of ['chromium', 'chromium-browser', 'google-chrome-stable', 'google-chrome', 'brave']) {
    const found = findInPath(bin);
    if (found) return { executablePath: found, extraArgs: [] };
  }
  return null;
}

export function hasLocalBrowser(): boolean {
  return resolveBrowserLaunch() !== null;
}

/**
 * Chromium launch flags for invisible hardware-accelerated WebGL2 (`--headless=new`).
 * Playwright's legacy `headless: true` forces CPU SwiftShader (`0x0000C0DE`) on Linux Wayland/DRM;
 * `headless: false` with `--headless=new --use-gl=angle --use-angle=gl` binds the real discrete GPU
 * (e.g. AMD Radeon RX 9070 XT `radeonsi gfx1201 ACO` / NVIDIA / D3D11) with zero visible window.
 */
export function hardwareWebgl2BrowserArgs(): { headless: false; args: string[] } {
  const noThrottle = [
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
  ];
  const args = IS_WINDOWS
    ? ['--headless=new', '--ignore-gpu-blocklist', '--disable-gpu-vsync', '--mute-audio', ...noThrottle]
    : ['--headless=new', '--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist', '--disable-gpu-vsync', '--mute-audio', ...noThrottle];
  return { headless: false, args };
}

export interface CooperativeWorkerSlotOptions {
  /** Upper bound for a single solo render job (default `12`). */
  maxWorkers?: number;
  /** Logical cores reserved for desktop/Wayland/VAAPI feed (default `2`). */
  reserveCores?: number;
  /** Override total logical cores (for deterministic unit tests). */
  totalCores?: number;
  /** Directory storing live PID slot files (default `<tmpdir>/sakugra-worker-slots`). */
  slotDir?: string;
  /** Optional label written into the slot metadata for diagnostics. */
  label?: string;
  env?: NodeJS.ProcessEnv;
}

export interface CooperativeWorkerSlot {
  /** Fair worker thread count allocated to this job (`1..maxWorkers`). */
  readonly workers: number;
  /** Number of concurrently active render jobs detected on this host (including this job). */
  readonly activeJobs: number;
  /** Total shared worker thread budget across the host (`totalCores - reserveCores`). */
  readonly hostThreadBudget: number;
  /** True when `SAKUGRA_WORKERS` / `CF_WORKERS` explicitly overrode the count. */
  readonly overriddenByEnv: boolean;
  readonly slotFile: string;
  /** Release this job's slot immediately so subsequent jobs reclaim full core budget. */
  release: () => void;
}

let slotNonce = 0;

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  if (pid === process.pid) return true;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException)?.code === 'EPERM';
  }
}

/**
 * Register an active batch-render job on this host and return a fair `worker_threads` count so
 * running N videos in parallel divides `(availableParallelism() - reserveCores) / N` instead of
 * oversubscribing `N * 12` threads across the CPU.
 */
export function acquireCooperativeWorkerSlot(opts: CooperativeWorkerSlotOptions = {}): CooperativeWorkerSlot {
  const env = opts.env ?? process.env;
  const maxWorkers = Math.max(1, Math.floor(opts.maxWorkers ?? 12));
  const reserveCores = Math.max(0, Math.floor(opts.reserveCores ?? 2));
  const totalCores = Math.max(1, Math.floor(opts.totalCores ?? availableParallelism()));
  const hostThreadBudget = Math.max(1, Math.min(totalCores, totalCores - reserveCores || 1));
  const dir = opts.slotDir ?? join(tmpdir(), 'sakugra-worker-slots');
  mkdirSync(dir, { recursive: true });

  // Prune any stale slot files from exited/killed processes before counting active jobs.
  let liveSiblings = 0;
  for (const entry of readdirSync(dir)) {
    if (!entry.endsWith('.slot.json')) continue;
    const full = join(dir, entry);
    try {
      const parsed = JSON.parse(readFileSync(full, 'utf8')) as { pid?: number };
      if (typeof parsed.pid === 'number' && isPidAlive(parsed.pid)) {
        liveSiblings++;
      } else {
        rmSync(full, { force: true });
      }
    } catch {
      rmSync(full, { force: true });
    }
  }

  const id = `${process.pid}-${Date.now()}-${++slotNonce}`;
  const slotFile = join(dir, `${id}.slot.json`);
  writeFileSync(
    slotFile,
    JSON.stringify({
      pid: process.pid,
      label: opts.label ?? 'video-render',
      startedAt: new Date().toISOString(),
    }),
  );

  const activeJobs = liveSiblings + 1;
  const rawOverride = (env.SAKUGRA_WORKERS ?? env.CF_WORKERS ?? '').trim();
  const parsedOverride = rawOverride ? Number(rawOverride) : NaN;
  const overriddenByEnv = Number.isInteger(parsedOverride) && parsedOverride >= 1;
  const workers = overriddenByEnv
    ? Math.min(totalCores, parsedOverride)
    : Math.max(1, Math.min(maxWorkers, Math.floor(hostThreadBudget / activeJobs)));

  let released = false;
  const release = (): void => {
    if (released) return;
    released = true;
    process.off('exit', release);
    rmSync(slotFile, { force: true });
  };
  process.once('exit', release);

  return {
    workers,
    activeJobs,
    hostThreadBudget,
    overriddenByEnv,
    slotFile,
    release,
  };
}

/**
 * Build a child-process environment that confines temp, AppData (Windows), and XDG cache/config/data
 * (Linux) strictly inside `<repoRoot>/.tools/` so tests and gates never write outside the repo.
 */
export function isolatedToolEnv(repoRoot: string, subHome?: string): Record<string, string> {
  const tools = join(repoRoot, '.tools');
  const rawTmp = join(tools, 'tmp');
  mkdirSync(rawTmp, { recursive: true });
  // POSIX AF_UNIX sun_path max is 107 bytes; Chromium appends `/org.chromium.Chromium.XXXXXX/SingletonSocket` (+45 chars).
  let pathHash = 0;
  for (let i = 0; i < repoRoot.length; i++) pathHash = (pathHash * 31 + repoRoot.charCodeAt(i)) | 0;
  // `tools/env.sh` points TMPDIR back into the long worktree path, so fall back to `/tmp` when tmpdir() is long too.
  const shortBase = tmpdir().length <= 40 ? tmpdir() : '/tmp';
  const tmp = !IS_WINDOWS && rawTmp.length > 58 ? join(shortBase, `sk-${Math.abs(pathHash).toString(36)}`) : rawTmp;
  const localApp = subHome ? join(tools, subHome) : join(tools, 'localappdata');
  const appData = subHome ? join(tools, subHome) : join(tools, 'appdata');
  const xdgCache = subHome ? join(tools, subHome, 'cache') : join(tools, 'xdg-cache');
  const xdgConfig = subHome ? join(tools, subHome, 'config') : join(tools, 'xdg-config');
  const xdgData = subHome ? join(tools, subHome, 'data') : join(tools, 'xdg-data');
  for (const d of [tmp, localApp, appData, xdgCache, xdgConfig, xdgData]) mkdirSync(d, { recursive: true });
  return {
    ...(process.env as Record<string, string>),
    TEMP: tmp,
    TMP: tmp,
    TMPDIR: tmp,
    LOCALAPPDATA: localApp,
    APPDATA: appData,
    XDG_CACHE_HOME: xdgCache,
    XDG_CONFIG_HOME: xdgConfig,
    XDG_DATA_HOME: xdgData,
  };
}

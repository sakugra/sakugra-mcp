/**
 * Sakugra Developer Doctor: host readiness across CachyOS Linux and Windows (Node, ffmpeg + h264_vaapi,
 * local Chromium, pure-TS stripcheck, plus optional Blender 5.3 and Godot 4 target integrations),
 * LAN / Tailscale discovery, the Phone-in-Bed `/atelier` URLs, and ready-to-paste MCP client configs.
 */
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { networkInterfaces, type NetworkInterfaceInfo } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveBrowserLaunch, resolveFfmpegPath, resolveGodotPath, resolveVaapiDevice } from '@sakugra/contracts/node-host';

export const DOCTOR_REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
export const STUDIO_PORT = 5185;

export type CheckStatus = 'ok' | 'warn' | 'fail';

export interface DoctorCheck {
  id: 'node' | 'godot' | 'blender' | 'ffmpeg' | 'vaapi' | 'browser' | 'stripcheck';
  status: CheckStatus;
  detail: string;
  path?: string;
}

export interface McpServerConfig {
  command: string;
  args: string[];
  env?: Record<string, string>;
}

export interface DoctorReport {
  platform: NodeJS.Platform;
  repoRoot: string;
  checks: DoctorCheck[];
  /** Opt-in external 3D/game target integrations (Blender 5.3, Godot 4); missing binaries are never errors. */
  optionalTargets?: DoctorCheck[];
  network: { tailscale: string[]; lan: string[] };
  /** `http://<tailscale-or-lan>:5185/atelier`, Tailscale first. */
  phoneUrls: string[];
  /** The studio server binds loopback only today, so phone URLs need a LAN-bind slice first. */
  phoneNote: string;
  mcp: {
    antigravity: { mcpServers: Record<string, McpServerConfig> };
    claudeCode: { mcpServers: Record<string, McpServerConfig> };
    cursor: { mcpServers: Record<string, McpServerConfig> };
    harness: { name: string; transport: 'stdio'; command: string; args: string[]; cwd: string };
  };
  ok: boolean;
}

export interface DoctorOptions {
  repoRoot?: string;
  /** Injected for tests; defaults to `os.networkInterfaces()`. */
  interfaces?: NodeJS.Dict<NetworkInterfaceInfo[]>;
  /** Spawn `godot --version` / `ffmpeg -encoders` (default true). */
  probe?: boolean;
}

/** Tailscale CGNAT range 100.64.0.0/10. */
export function isTailscaleIpv4(ip: string): boolean {
  const [a, b] = ip.split('.').map(Number);
  return a === 100 && b >= 64 && b <= 127;
}

function isPrivateLanIpv4(ip: string): boolean {
  const [a, b] = ip.split('.').map(Number);
  return a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168);
}

export function discoverAddresses(ifaces: NodeJS.Dict<NetworkInterfaceInfo[]> = networkInterfaces()): { tailscale: string[]; lan: string[] } {
  const tailscale = new Set<string>();
  const lan = new Set<string>();
  for (const name of Object.keys(ifaces).sort()) {
    for (const a of ifaces[name] ?? []) {
      if (a.family !== 'IPv4' || a.internal) continue;
      if (isTailscaleIpv4(a.address)) tailscale.add(a.address);
      else if (isPrivateLanIpv4(a.address)) lan.add(a.address);
    }
  }
  return { tailscale: [...tailscale].sort(), lan: [...lan].sort() };
}

function run(cmd: string, args: string[]): string | null {
  const r = spawnSync(cmd, args, { encoding: 'utf8', timeout: 10000, windowsHide: true, maxBuffer: 8 * 1024 * 1024 });
  return r.status === 0 ? `${r.stdout}${r.stderr}` : null;
}

function nodeCheck(): DoctorCheck {
  const major = Number(process.versions.node.split('.')[0]);
  return { id: 'node', status: major >= 24 ? 'ok' : 'fail', detail: `node v${process.versions.node} (need >= 24)`, path: process.execPath };
}

const OPTIONAL_TARGET_NOTE = 'optional target integration (Standalone engine needs no external 3D/game app)';

function resolveBlenderBinary(): string | null {
  const candidates = [
    process.env.SAKUGRA_BLENDER,
    process.env.BLENDER,
    ...(process.platform === 'win32'
      ? [
          'C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe',
          'C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe',
        ]
      : process.platform === 'darwin'
        ? ['/Applications/Blender.app/Contents/MacOS/Blender']
        : ['/usr/bin/blender', '/usr/local/bin/blender']),
  ].filter((v): v is string => Boolean(v));
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  const found = run(process.platform === 'win32' ? 'where' : 'which', ['blender'])?.trim().split(/\r?\n/)[0]?.trim();
  return found && existsSync(found) ? found : null;
}

export function blenderCheck(probe: boolean): DoctorCheck {
  const path = resolveBlenderBinary();
  if (!path) return { id: 'blender', status: 'ok', detail: OPTIONAL_TARGET_NOTE };
  if (!probe) return { id: 'blender', status: 'ok', detail: 'optional Blender target found (version not probed)', path };
  const env: NodeJS.ProcessEnv = { ...process.env };
  delete env.PYTHONPATH;
  if (process.platform === 'linux') {
    env.PYTHONHOME = '/usr';
    env.PATH = '/usr/bin:/bin';
  }
  const r = spawnSync(path, ['--version'], { encoding: 'utf8', timeout: 10000, windowsHide: true, env });
  const v = r.status === 0 ? (r.stdout || '').trim().split(/\r?\n/)[0]?.trim() ?? '' : '';
  return {
    id: 'blender',
    status: 'ok',
    detail: v ? `${v} (optional Blender target ready)` : OPTIONAL_TARGET_NOTE,
    path,
  };
}

export function godotCheck(probe: boolean): DoctorCheck {
  const path = resolveGodotPath();
  if (!existsSync(path)) return { id: 'godot', status: 'ok', detail: OPTIONAL_TARGET_NOTE };
  if (!probe) return { id: 'godot', status: 'ok', detail: 'optional Godot target found (version not probed)', path };
  const v = run(path, ['--version'])?.trim().split(/\r?\n/).pop() ?? '';
  return {
    id: 'godot',
    status: 'ok',
    detail: v ? `Godot ${v} (optional Godot target ready)` : OPTIONAL_TARGET_NOTE,
    path,
  };
}

function ffmpegChecks(probe: boolean): DoctorCheck[] {
  const ff = resolveFfmpegPath();
  const vaapi = resolveVaapiDevice();
  const out: DoctorCheck[] = [ff ? { id: 'ffmpeg', status: 'ok', detail: 'ffmpeg found', path: ff } : { id: 'ffmpeg', status: 'warn', detail: 'ffmpeg not found (set SAKUGRA_FFMPEG)' }];
  if (process.platform === 'win32') {
    out.push({ id: 'vaapi', status: 'ok', detail: 'VA-API is Linux-only; Windows uses h264_amf / libx264' });
    return out;
  }
  const encoder = ff && probe ? /\bh264_vaapi\b/.test(run(ff, ['-hide_banner', '-encoders']) ?? '') : null;
  const ready = vaapi !== null && encoder !== false;
  out.push({
    id: 'vaapi',
    status: ready ? 'ok' : 'warn',
    detail: `render node ${vaapi ?? 'missing'}, h264_vaapi encoder ${encoder === null ? 'not probed' : encoder ? 'present' : 'missing'}${ready ? '' : ' (falls back to libx264)'}`,
    ...(vaapi ? { path: vaapi } : {}),
  });
  return out;
}

function browserCheck(): DoctorCheck {
  const b = resolveBrowserLaunch();
  if (!b) return { id: 'browser', status: 'warn', detail: 'no local Chromium (set SAKUGRA_BROWSER_EXECUTABLE); gate 2 browser run skips' };
  return { id: 'browser', status: 'ok', detail: b.channel ? `channel ${b.channel}` : 'local Chromium', ...(b.executablePath ? { path: b.executablePath } : {}) };
}

function stripcheckCheck(repoRoot: string): DoctorCheck {
  const path = join(repoRoot, 'tools', 'sakugra-gate', 'src', 'stripcheck.ts');
  const forced = process.env.SAKUGRA_PURE_STRIPCHECK === '1' || process.env.CF_PURE_STRIPCHECK === '1';
  return existsSync(path)
    ? { id: 'stripcheck', status: 'ok', detail: `pure-TS Gate 1 ready${forced ? ' (forced by SAKUGRA_PURE_STRIPCHECK=1)' : ''}`, path }
    : { id: 'stripcheck', status: 'fail', detail: 'pure-TS stripcheck.ts missing', path };
}

function mcpConfigs(repoRoot: string): DoctorReport['mcp'] {
  const cli = join(repoRoot, 'packages', 'studio-app', 'src', 'cli.ts').replace(/\\/g, '/');
  const server: McpServerConfig = { command: 'node', args: [cli, 'mcp'] };
  const servers = { sakugra: server };
  return {
    antigravity: { mcpServers: servers },
    claudeCode: { mcpServers: servers },
    cursor: { mcpServers: servers },
    harness: { name: 'sakugra', transport: 'stdio', command: 'node', args: [cli, 'mcp'], cwd: repoRoot.replace(/\\/g, '/') },
  };
}

export function runSakugraDoctor(opts: DoctorOptions = {}): DoctorReport {
  const repoRoot = opts.repoRoot ?? DOCTOR_REPO_ROOT;
  const probe = opts.probe ?? true;
  const gCheck = godotCheck(probe);
  const bCheck = blenderCheck(probe);
  const checks = [nodeCheck(), gCheck, ...ffmpegChecks(probe), browserCheck(), stripcheckCheck(repoRoot)];
  const network = discoverAddresses(opts.interfaces);
  const phoneUrls = [...network.tailscale, ...network.lan].map((ip) => `http://${ip}:${STUDIO_PORT}/atelier`);
  return {
    platform: process.platform,
    repoRoot,
    checks,
    optionalTargets: [bCheck, gCheck],
    network,
    phoneUrls,
    phoneNote: phoneUrls.length
      ? "studio 'serve' binds loopback 127.0.0.1/[::1] only; run 'pnpm serve:phone' (cli.ts serve-phone) to bind Tailscale/LAN for Phone-in-Bed"
      : 'no LAN or Tailscale IPv4 found',
    mcp: mcpConfigs(repoRoot),
    ok: checks.every((c) => c.status !== 'fail'),
  };
}

export function formatDoctorReport(r: DoctorReport): string {
  const mark = { ok: 'OK  ', warn: 'WARN', fail: 'FAIL' } as const;
  const lines = [`Sakugra doctor (${r.platform}) — ${r.ok ? 'READY' : 'NOT READY'}`, ''];
  for (const c of r.checks) lines.push(`  [${mark[c.status]}] ${c.id.padEnd(10)} ${c.detail}${c.path ? `  (${c.path})` : ''}`);
  if (r.optionalTargets?.length) {
    lines.push('', 'Optional target integrations (Standalone needs none):');
    for (const c of r.optionalTargets) lines.push(`  [${mark[c.status]}] ${c.id.padEnd(10)} ${c.detail}${c.path ? `  (${c.path})` : ''}`);
  }
  lines.push('', `Tailscale: ${r.network.tailscale.join(', ') || '-'}`, `LAN:       ${r.network.lan.join(', ') || '-'}`, '', 'Phone-in-Bed:');
  for (const u of r.phoneUrls) lines.push(`  ${u}`);
  lines.push(`  note: ${r.phoneNote}`, '', 'MCP (Antigravity / Claude Code / Cursor — paste into mcpServers):');
  lines.push(JSON.stringify(r.mcp.claudeCode, null, 2), '', 'Harness adapter:', JSON.stringify(r.mcp.harness, null, 2));
  return lines.join('\n');
}

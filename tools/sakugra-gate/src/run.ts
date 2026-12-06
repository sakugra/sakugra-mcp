/**
 * sakugra-gate driver (Node only): loads an export directory, runs the external
 * processes the gates need (unmodified stripcheck, two fresh Node CLI runs, the
 * browser worker, Godot) and assembles a GateReport.
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ExportManifest,
  ExportTelemetry,
  GATE_NAMES,
  GateReport,
  SCHEMA_VERSION,
  assertValid,
  decodePng,
  encodePng,
  sha256Hex,
  validate,
  type GateResult,
  type Image,
} from '@sakugra/contracts';
import { isolatedToolEnv, resolveGodotPath } from '@sakugra/contracts/node-host';
import {
  gate1Stripcheck,
  gate2Determinism,
  gate3OrphansClearance,
  gate4LimbWidthSeams,
  gate5Motion,
  gate6LoopFixedPoint,
  gate7Normals,
  gate8Godot,
  parseStripcheck,
  sliceRow,
  type ExportData,
  type GodotRun,
  type HashRun,
  type StripcheckLine,
} from './gates.ts';
import { applyStripMotion, runStripcheckPureTs } from './stripcheck.ts';

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');

export interface ProcResult {
  code: number | null;
  stdout: string;
  stderr: string;
  error?: string;
}

export function runProc(cmd: string, args: string[], opts: { cwd?: string; env?: NodeJS.ProcessEnv; timeoutMs?: number } = {}): Promise<ProcResult> {
  return new Promise((done) => {
    let stdout = '';
    let stderr = '';
    let settled = false;
    const finish = (r: ProcResult): void => {
      if (!settled) {
        settled = true;
        done(r);
      }
    };
    let child;
    try {
      child = spawn(cmd, args, { cwd: opts.cwd ?? REPO_ROOT, env: opts.env ?? process.env, windowsHide: true });
    } catch (e) {
      finish({ code: null, stdout, stderr, error: String(e) });
      return;
    }
    const timer = setTimeout(() => {
      child.kill();
      finish({ code: null, stdout, stderr, error: `timed out after ${opts.timeoutMs ?? 120000} ms` });
    }, opts.timeoutMs ?? 120000);
    child.stdout.on('data', (b: Buffer) => (stdout += b.toString('utf8')));
    child.stderr.on('data', (b: Buffer) => (stderr += b.toString('utf8')));
    child.on('error', (e) => {
      clearTimeout(timer);
      finish({ code: null, stdout, stderr, error: e.message });
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      finish({ code, stdout, stderr });
    });
  });
}

// ------------------------------------------------------------------ loading

export function loadExport(dir: string): { data?: ExportData; errors: string[] } {
  const errors: string[] = [];
  const read = (name: string): Uint8Array | null => {
    const p = join(dir, name);
    return existsSync(p) && statSync(p).isFile() ? new Uint8Array(readFileSync(p)) : null;
  };
  const json = (name: string): unknown => {
    const b = read(name);
    if (!b) {
      errors.push(`${name} is missing`);
      return null;
    }
    try {
      return JSON.parse(Buffer.from(b).toString('utf8'));
    } catch (e) {
      errors.push(`${name} is not valid JSON (${(e as Error).message})`);
      return null;
    }
  };
  const manifest = json('manifest.json');
  const telemetry = json('telemetry.json');
  if (manifest) errors.push(...validate(ExportManifest, manifest).map((e) => `manifest.json: ${e}`));
  if (telemetry) errors.push(...validate(ExportTelemetry, telemetry).map((e) => `telemetry.json: ${e}`));
  if (errors.length || !manifest || !telemetry) return { errors };
  const m = manifest as ExportManifest;
  const png = (ref: { path: string } | null, need: boolean): Image | null => {
    if (!ref) return null;
    const b = read(ref.path);
    if (!b) {
      if (need) errors.push(`${ref.path} is missing`);
      return null;
    }
    try {
      return decodePng(b);
    } catch (e) {
      errors.push(`${ref.path} does not decode (${(e as Error).message})`);
      return null;
    }
  };
  const diffuse = png(m.files.diffuse, true);
  const normal = png(m.files.normal, true);
  const emission = png(m.files.emission, true);
  const fileHashes: Record<string, string> = {};
  for (const name of readdirSync(dir).sort()) {
    const b = read(name);
    if (b) fileHashes[name] = sha256Hex(b);
  }
  if (errors.length || !diffuse) return { errors };
  return { data: { manifest: m, telemetry: telemetry as ExportTelemetry, diffuse, normal, emission, fileHashes }, errors };
}

// ------------------------------------------------------------------ external runs

/** Slice both sheets into row strips and verify them with the pure-TypeScript stripcheck. */
export async function runStripcheck(d: ExportData, paletteFile: string): Promise<StripcheckLine[] | { error: string }> {
  return runStripcheckPureTs(d, paletteFile);
}

/** One fresh Node process running the recipe through the studio CLI. */
export async function nodeHashRun(recipe: string, label: string): Promise<HashRun> {
  const r = await runProc(process.execPath, [join(REPO_ROOT, 'packages', 'studio-app', 'src', 'cli.ts'), 'hash', recipe]);
  if (r.error || r.code !== 0) return { label, error: r.error ?? `exit ${r.code}: ${r.stderr.trim().slice(0, 300)}` };
  try {
    return { label, hashes: JSON.parse(r.stdout) as Record<string, string> };
  } catch {
    return { label, error: `unparseable output: ${r.stdout.slice(0, 200)}` };
  }
}

export interface GodotOptions {
  /** Export directories the calibration script should also load and slice. */
  exports?: string[];
  timeoutMs?: number;
  /** Extra engine flags (before `--`), e.g. `--headless`. */
  engineArgs?: string[];
  /** Extra script flags (after `--`): the calibration self-test switches. */
  scriptArgs?: string[];
}

export const godotPath = (): string => resolveGodotPath();

export async function runGodot(opts: GodotOptions = {}): Promise<GodotRun> {
  const exe = godotPath();
  if (!existsSync(exe)) return { exitCode: null, output: '', skipped: `Godot not found at ${exe} (set CF_GODOT)` };
  const project = join(REPO_ROOT, 'godot-calib');
  if (!existsSync(join(project, 'project.godot'))) return { exitCode: null, output: '', error: 'godot-calib/project.godot is missing' };
  const args = ['--path', project, ...(opts.engineArgs ?? []), '--', ...(opts.exports ?? []).flatMap((e) => ['--export', resolve(e)]), ...(opts.scriptArgs ?? [])];
  // Keep Godot's user/cache data inside the repo-local tool directory across Windows and Linux (XDG).
  const r = await runProc(exe, args, { timeoutMs: opts.timeoutMs ?? 90000, env: isolatedToolEnv(REPO_ROOT, 'godot-home') });
  return { exitCode: r.code, output: r.stdout + '\n' + r.stderr, error: r.error };
}

// ------------------------------------------------------------------ report

export interface RunOptions {
  /** Browser Web Worker run for gate 2; omitted = reported as skip. */
  browserRun?: (recipe: string) => Promise<HashRun>;
  /** Shared Godot result (the calibration is run once per invocation). */
  godot?: GodotRun;
  /** False when the shared Godot run was not given this export to load (engine checks only). */
  godotChecksExport?: boolean;
  /** Skip the two Node re-runs (unit tests only; the gate then cannot pass). */
  hashRuns?: HashRun[];
  writeReport?: boolean;
  /** Gate 1 also fails a row strip whose frames are all byte-identical (`--require-motion`). */
  requireMotion?: boolean;
}

/** CLI argument split: `--flags` and the export roots. */
export function parseGateArgs(args: readonly string[]): { roots: string[]; flags: Set<string>; requireMotion: boolean } {
  const flags = new Set(args.filter((a) => a.startsWith('--')));
  return { roots: args.filter((a) => !a.startsWith('--')), flags, requireMotion: flags.has('--require-motion') };
}

export function paletteFilePath(id: string): string {
  return join(REPO_ROOT, 'packages', 'contracts', 'palettes', `${id}.hex`);
}

export async function runGates(dir: string, opts: RunOptions = {}): Promise<GateReport> {
  const target = resolve(dir);
  const loaded = loadExport(target);
  let gates: GateResult[];
  if (!loaded.data) {
    gates = GATE_NAMES.map((name, i) => ({ id: i + 1, name, status: 'fail' as const, metrics: {}, failures: i === 0 ? loaded.errors.slice(0, 12) : ['export could not be loaded'] }));
  } else {
    const d = loaded.data;
    const paletteFile = paletteFilePath(d.manifest.palette);
    const paletteSha = existsSync(paletteFile) ? sha256Hex(new Uint8Array(readFileSync(paletteFile))) : null;
    const recipe = d.telemetry.recipe;
    const [strips, hashRuns, godot] = await Promise.all([
      runStripcheck(d, paletteFile),
      opts.hashRuns ??
        Promise.all([nodeHashRun(recipe, 'node run 1'), nodeHashRun(recipe, 'node run 2'), opts.browserRun ? opts.browserRun(recipe) : Promise.resolve<HashRun>({ label: 'browser worker', skipped: true })]),
      opts.godot ?? runGodot({ exports: [target] }),
    ]);
    gates = [
      gate1Stripcheck(d, opts.requireMotion ? applyStripMotion(d, strips) : strips, paletteSha),
      gate2Determinism(d, hashRuns),
      gate3OrphansClearance(d),
      gate4LimbWidthSeams(d),
      gate5Motion(d),
      gate6LoopFixedPoint(d),
      gate7Normals(d),
      gate8Godot(godot, opts.godotChecksExport === false ? undefined : target),
    ];
  }
  // Repo-relative when the export lives in the repo, so a committed report is not machine-specific.
  const rel = relative(REPO_ROOT, target);
  const shown = (rel && !rel.startsWith('..') && !isAbsolute(rel) ? rel : target).replace(/\\/g, '/');
  const report: GateReport = { schema_version: SCHEMA_VERSION, tool: 'sakugra-gate', target: shown, gates, pass: gates.every((g) => g.status !== 'fail') };
  assertValid(GateReport, report, 'gate report');
  if (opts.writeReport) writeFileSync(join(target, 'gate_report.json'), JSON.stringify(report, null, 2) + '\n');
  return report;
}

/** Every directory under `root` that holds a manifest.json. */
export function findExports(root: string): string[] {
  const out: string[] = [];
  const walk = (dir: string): void => {
    const names = readdirSync(dir).sort();
    if (names.includes('manifest.json')) out.push(dir);
    for (const n of names) {
      const p = join(dir, n);
      if (statSync(p).isDirectory()) walk(p);
    }
  };
  if (existsSync(root) && statSync(root).isDirectory()) walk(root);
  return out;
}

export function formatReport(r: GateReport): string {
  const lines = [`${r.pass ? 'PASS' : 'FAIL'} ${r.target}`];
  for (const g of r.gates) {
    const metrics = Object.keys(g.metrics).map((k) => `${k}=${g.metrics[k]}`).join(' ');
    lines.push(`  gate ${g.id} ${g.name}: ${g.status.toUpperCase()}${metrics ? `  (${metrics})` : ''}`);
    for (const f of g.failures) lines.push(`      ${f}`);
  }
  return lines.join('\n');
}

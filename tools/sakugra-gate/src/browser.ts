/**
 * Gate 2, browser leg: build the studio page, serve it on 127.0.0.1, open it in a
 * Chromium browser (Edge, already on the machine; nothing is downloaded) and ask its
 * module Web Worker to run the recipe. Returns the worker's SHA-256 per file.
 */
import { existsSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import { extname, join, normalize, sep } from 'node:path';
import { isolatedToolEnv, resolveBrowserLaunch } from '@sakugra/contracts/node-host';
import { type HashRun } from './gates.ts';
import { REPO_ROOT, runProc } from './run.ts';

const STUDIO = join(REPO_ROOT, 'packages', 'studio-app');
const DIST = join(STUDIO, 'dist');
const TOOLS = join(REPO_ROOT, '.tools');
const MIME: Record<string, string> = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png' };

interface Session {
  server: Server;
  url: string;
  close: () => Promise<void>;
  run: (recipe: string) => Promise<{ ok: boolean; error?: string; scope: string; hashes?: Record<string, string> }>;
  browserVersion: string;
}
let session: Promise<Session> | null = null;

async function buildStudio(): Promise<void> {
  const vite = join(STUDIO, 'node_modules', 'vite', 'bin', 'vite.js');
  if (!existsSync(vite)) throw new Error('vite is not installed (run pnpm install)');
  const r = await runProc(process.execPath, [vite, 'build', '--config', join(STUDIO, 'vite.config.ts')], { cwd: STUDIO, timeoutMs: 180000 });
  if (r.error || r.code !== 0) throw new Error(`vite build failed: ${r.error ?? (r.stderr || r.stdout).trim().slice(-400)}`);
  if (!existsSync(join(DIST, 'index.html'))) throw new Error('vite build produced no dist/index.html');
}

function serveDist(): Promise<{ server: Server; url: string }> {
  return new Promise((done, fail) => {
    const server = createServer((req, res) => {
      const path = decodeURIComponent((req.url ?? '/').split('?')[0]);
      const file = normalize(join(DIST, path === '/' ? 'index.html' : path));
      if (req.method !== 'GET' || (file !== DIST && !file.startsWith(DIST + sep)) || !existsSync(file) || !statSync(file).isFile()) {
        res.writeHead(404).end();
        return;
      }
      res.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' }).end(readFileSync(file));
    });
    server.on('error', fail);
    // Loopback only, on a port the OS picks.
    server.listen(0, '127.0.0.1', () => {
      const a = server.address();
      done({ server, url: `http://127.0.0.1:${typeof a === 'object' && a ? a.port : 0}/` });
    });
  });
}

async function open(): Promise<Session> {
  await buildStudio();
  const { server, url } = await serveDist();
  try {
    // Keep the browser's temp and profile data inside isolatedToolEnv's short-socket-safe tmpdir.
    const env = isolatedToolEnv(REPO_ROOT);
    const tmp = env.TMPDIR ?? join(TOOLS, 'tmp');
    const profile = join(tmp, `bp-${process.pid}`);
    mkdirSync(tmp, { recursive: true });
    mkdirSync(profile, { recursive: true });
    const browserChoice = resolveBrowserLaunch();
    if (!browserChoice) throw new Error('no local Chromium/Edge browser found (set CF_BROWSER_EXECUTABLE or CF_BROWSER_CHANNEL)');
    process.env.TEMP = tmp;
    process.env.TMP = tmp;
    const { chromium } = await import('playwright-core');
    const context = await chromium.launchPersistentContext(profile, {
      ...(browserChoice.executablePath ? { executablePath: browserChoice.executablePath } : { channel: browserChoice.channel }),
      headless: true,
      env,
      args: ['--no-first-run', '--disable-sync', '--disable-extensions', ...browserChoice.extraArgs],
    });
    const page = context.pages()[0] ?? (await context.newPage());
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(url, { waitUntil: 'load' });
    await page.waitForFunction(() => typeof (globalThis as unknown as { cfRunRecipe?: unknown }).cfRunRecipe === 'function', undefined, { timeout: 30000 });
    return {
      server,
      url,
      browserVersion: /Chrome\/([\d.]+)/.exec(await page.evaluate(() => navigator.userAgent))?.[1] ?? 'unknown',
      run: async (recipe) => {
        const r = await page.evaluate((name) => (globalThis as unknown as { cfRunRecipe: (n: string) => Promise<{ ok: boolean; error?: string; scope: string; hashes?: Record<string, string> }> }).cfRunRecipe(name), recipe);
        return errors.length ? { ...r, ok: false, error: `page error: ${errors.join('; ')}` } : r;
      },
      close: async () => {
        await context.close();
        await new Promise<void>((d) => server.close(() => d()));
        rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
      },
    };
  } catch (e) {
    server.close();
    throw e;
  }
}

/** Run `recipe` inside the studio page's Web Worker and return its file hashes. */
export async function browserHashRun(recipe: string): Promise<HashRun> {
  const label = 'browser worker';
  try {
    session ??= open();
    const s = await session;
    const r = await s.run(recipe);
    if (!r.ok || !r.hashes) return { label, error: r.error ?? 'worker returned no hashes' };
    // The recipe must really have run off the main thread, in a dedicated worker.
    if (r.scope !== 'DedicatedWorkerGlobalScope') return { label, error: `recipe ran in ${r.scope}, not in a Web Worker` };
    return { label: `${label} (Chromium ${s.browserVersion})`, hashes: r.hashes };
  } catch (e) {
    session = null;
    return { label, error: (e as Error).message.split('\n')[0] };
  }
}

export async function closeBrowser(): Promise<void> {
  const s = session;
  session = null;
  if (s) await (await s.catch(() => null))?.close();
}

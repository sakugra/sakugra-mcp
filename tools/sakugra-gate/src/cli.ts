/**
 * sakugra-gate CLI.
 *   node tools/sakugra-gate/src/cli.ts <export dir | root>... [--no-browser] [--no-report] [--json]
 * A directory with a manifest.json is gated as one export; any other directory is searched
 * recursively. Exit code 0 only when no gate failed on any export (a skip is not a fail,
 * and is always printed as SKIP with its reason).
 */
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { type GateReport } from '@sakugra/contracts';
import { findExports, formatReport, runGates, runGodot, type RunOptions } from './run.ts';

const args = process.argv.slice(2);
const flags = new Set(args.filter((a) => a.startsWith('--')));
const roots = args.filter((a) => !a.startsWith('--'));
if (roots.length === 0) {
  console.error('usage: sakugra-gate <export dir | root>... [--no-browser] [--no-report] [--json]');
  process.exit(2);
}
const dirs = roots.flatMap((r) => (existsSync(join(r, 'manifest.json')) ? [r] : findExports(r)));
if (dirs.length === 0) {
  console.error(`no exports (manifest.json) found under: ${roots.join(', ')}`);
  process.exit(2);
}

const opts: RunOptions = { writeReport: !flags.has('--no-report') };
if (!flags.has('--no-browser')) {
  const { browserHashRun } = await import('./browser.ts');
  opts.browserRun = browserHashRun;
}
// The engine calibration runs once and also loads and slices every export's sheets.
opts.godot = await runGodot({ exports: dirs });

const reports: GateReport[] = [];
for (const dir of dirs) {
  const report = await runGates(dir, opts);
  reports.push(report);
  if (!flags.has('--json')) console.log(formatReport(report));
}
const { closeBrowser } = await import('./browser.ts');
await closeBrowser();
if (flags.has('--json')) console.log(JSON.stringify(reports, null, 2));
else console.log(`${reports.filter((r) => r.pass).length} of ${reports.length} exports pass all gates`);
process.exit(reports.every((r) => r.pass) ? 0 : 1);

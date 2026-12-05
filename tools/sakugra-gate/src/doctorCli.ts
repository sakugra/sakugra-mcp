/**
 * Sakugra Developer Doctor CLI:
 *   node tools/sakugra-gate/src/doctorCli.ts [--json] [--no-probe]
 * Exit 0 when no check fails (warnings are fine), 1 otherwise.
 */
import { formatDoctorReport, runSakugraDoctor } from './doctor.ts';

const args = new Set(process.argv.slice(2));
const report = runSakugraDoctor({ probe: !args.has('--no-probe') });
console.log(args.has('--json') ? JSON.stringify(report, null, 2) : formatDoctorReport(report));
process.exitCode = report.ok ? 0 : 1;

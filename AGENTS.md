# Sakugra open core — agent notes

- Determinism law: in `packages/contracts`, `rig-core`, `cloth-sim`, `mocap-bridge`, `pixel-renderer`
  use `detMath` (`sin`, `cos`, `atan2`) from `@sakugra/contracts`; never `Math.random()` or OS trig in hashed paths.
- Keep browser/worker bundles free of `node:*` imports; Node-only host discovery lives in `@sakugra/contracts/node-host`.
- Zero AI-generated pixels: every asset is produced by code in this repo.
- Gate 1 stripcheck is pure TypeScript (`tools/sakugra-gate/src/stripcheck.ts`); there is no Python dependency.
- Check your host: `node tools/sakugra-gate/src/doctorCli.ts --json`.

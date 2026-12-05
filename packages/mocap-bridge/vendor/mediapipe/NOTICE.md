# Vendored MediaPipe (local, offline use)

Everything in this directory except this file and `VENDOR.json` is third-party work,
copied unmodified:

- `vision_bundle.mjs` and `wasm/*`: the MediaPipe Tasks Vision runtime, from the npm package
  `@mediapipe/tasks-vision` version 1.2.3. Copyright The MediaPipe Authors. Licence:
  Apache-2.0 (the package's `package.json` says so; the package ships no licence file).
- `models/*.task`: the Pose Landmarker (full), Hand Landmarker and Face Landmarker models,
  float16, version 1, from `https://storage.googleapis.com/mediapipe-models/`. Licence:
  Apache-2.0 as stated on the MediaPipe model cards. That statement was not re-read while
  vendoring (no page other than the three model files was fetched).

`VENDOR.json` lists every file with its source URL, licence, size and SHA-256.
`scripts/vendor-mediapipe.sh` recreates the directory; `scripts/vendor-manifest.ts --check`
and `test/vendor.test.ts` re-hash it.

The Apache-2.0 licence text: https://www.apache.org/licenses/LICENSE-2.0
A copy of that text is NOT in this directory yet. Add one before these files are
distributed outside this machine.

## Network behaviour: loads locally, but the runtime tries to phone home

Nothing here is LOADED from the network at run time: the studio serves this directory
itself and points `FilesetResolver.forVisionTasks()` and each task's `modelAssetPath` at it.
`scripts/offline-proof.ts` shows the three landmarkers loading and running on the CPU
delegate in headless Edge with every non-loopback request refused.

The runtime is NOT silent, though. `vision_bundle.mjs` contains a usage logger:

- Measured (headless Edge 158, three tasks created, used and closed): three
  `POST https://odml.pa.googleapis.com/v1/log` requests, `application/x-protobuf`, 136 bytes
  each, carrying an `x-goog-api-key` header. All three were aborted before leaving the
  browser; nothing was sent.
- Read from the minified source, not measured: one logger per task, created
  unconditionally when the task is created; it flushes when the task is closed and once
  every 60 s while it lives; after the first failed send it stops for good; requests are
  made with `fetch` without credentials. No option that switches it off was found.
- What the 136 bytes say was not decoded. The package's own README has a "Privacy Notice"
  section that speaks of performance, usage and debug data.
- That address is the only absolute URL in `vision_bundle.mjs`
  (`test/vendor.test.ts` pins this; a new address in a later version fails the test).

As shipped, a studio that only serves these files would therefore let the runtime report
to Google whenever the machine is online. That contradicts "local-only". The files are
left unmodified (their hashes match the published package); the fix belongs where the page
is served:

- Send the policy exported as `MEDIAPIPE_CSP` from `src/mediapipe.ts`
  (`connect-src 'self'`) with the page, and with the worker script if the tasks run in a
  Web Worker. Measured with the tasks on the main thread
  (`node packages/mocap-bridge/scripts/offline-proof.ts --csp --strict`, exit 0): the
  landmarkers still load and run, the browser refuses the three log requests itself, and
  none reaches the network layer. Not measured inside a Web Worker.
- Without that policy the same script with `--strict` exits 1.

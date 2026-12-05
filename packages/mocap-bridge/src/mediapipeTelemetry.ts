/**
 * Kept in its own module and NOT re-exported from `index.ts`: tests and the vendor script import
 * it by path, so the address never lands in a studio bundle (the studio offline test greps the
 * built files for outside hosts).
 */

/**
 * The vendored MediaPipe bundle is not silent. Every task it creates builds a usage logger
 * that POSTs a small protobuf to this address when the task is closed (measured in headless
 * Edge: three tasks closed, three POSTs of 136 bytes each, all refused before leaving the
 * browser). Read from the minified source, not measured: it also flushes once a minute while
 * a task lives, stops after its first failed send, and no option switches it off. Nothing in
 * this package sends anything; the address is here so the studio can refuse it by name and
 * a test can pin what the bundle contains.
 */
export const MEDIAPIPE_TELEMETRY_URL = 'https://odml.pa.googleapis.com/v1/log';

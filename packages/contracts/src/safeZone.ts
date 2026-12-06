// Kept out of camera.ts: that file is in the SCHEMA_VERSION-pinned validator surface (schemas.test.ts).

/** Canonical 9:16 (1080x1920) title/caption safe rect in px, plus the same edges as plate fractions. */
export const SAFE_ZONE_9X16 = {
  width: 1080, height: 1920,
  x0: 90, x1: 990, y0: 220, y1: 1520,
  fx0: 90 / 1080, fx1: 990 / 1080, fy0: 220 / 1920, fy1: 1520 / 1920,
} as const;

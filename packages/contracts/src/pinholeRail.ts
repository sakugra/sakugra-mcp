/**
 * 1-point pinhole perspective projection for rails, roads and oncoming vehicles (`pinholeRail.ts`).
 * World X is lateral, Y is screen-down height, z > 0 is depth (focal length folded into X, Y);
 * every line parallel to +z converges analytically onto the vanishing point `(vpX, vpY)`.
 */

export interface PinholeRailViewport {
  readonly vpX: number;
  readonly vpY: number;
}

export interface PinholePoint {
  readonly u: number;
  readonly v: number;
  /** Screen size of one world unit at this depth (`1 / z`). */
  readonly scale: number;
}

export function projectPinhole1Pt(vp: PinholeRailViewport, X: number, Y: number, z: number): PinholePoint {
  return { u: vp.vpX + X / z, v: vp.vpY + Y / z, scale: 1 / z };
}

/** Depth at which the horizontal plane at height `Y` crosses screen row `v` (`Infinity` when behind camera). */
export function unprojectPinholePlaneZFromV(vp: PinholeRailViewport, v: number, Y: number): number {
  const z = Y / (v - vp.vpY);
  return z > 0 && Number.isFinite(z) ? z : Infinity;
}

/** Depth at which the vertical plane at lateral `X` crosses screen column `u` (`Infinity` when behind camera). */
export function unprojectPinholePlaneZFromU(vp: PinholeRailViewport, u: number, X: number): number {
  const z = X / (u - vp.vpX);
  return z > 0 && Number.isFinite(z) ? z : Infinity;
}

/** Both rails of a track (lateral `xLeft`, `xRight` at bed height `Y`) at depth `z`; both lines meet at `(vpX, vpY)`. */
export function evalConvergingRailPair(
  vp: PinholeRailViewport,
  xLeft: number,
  xRight: number,
  Y: number,
  z: number,
): { left: PinholePoint; right: PinholePoint } {
  return { left: projectPinhole1Pt(vp, xLeft, Y, z), right: projectPinhole1Pt(vp, xRight, Y, z) };
}

/** A z-aligned box (vehicle body): lateral `[x0, x1]`, height `[yTop, yBottom]`, depth `[zFront, zRear]`. */
export interface RakedBox {
  readonly x0: number;
  readonly x1: number;
  readonly yTop: number;
  readonly yBottom: number;
  readonly zFront: number;
  readonly zRear: number;
  /** Extra depth of the top front edge (raked windscreen / cab nose); `0` is a flat face. */
  readonly rakeDepth?: number;
}

/** Corner order: top-left, top-right, bottom-right, bottom-left. */
export type PinholeQuad = readonly [PinholePoint, PinholePoint, PinholePoint, PinholePoint];

/**
 * Front face and the one visible flank of an oncoming box. The visible flank is the side wall
 * facing the vanishing point (the inner X); a box straddling `X = 0` shows no flank.
 */
export function projectRakedBoxFrontAndFlank(
  vp: PinholeRailViewport,
  box: RakedBox,
): { front: PinholeQuad; flank: PinholeQuad | null; flankX: number | null } {
  if (!(box.zFront > 0) || !(box.zRear > box.zFront)) throw new Error('projectRakedBoxFrontAndFlank: need 0 < zFront < zRear');
  const zTop = box.zFront + (box.rakeDepth ?? 0);
  const p = (X: number, Y: number, z: number): PinholePoint => projectPinhole1Pt(vp, X, Y, z);
  const front: PinholeQuad = [p(box.x0, box.yTop, zTop), p(box.x1, box.yTop, zTop), p(box.x1, box.yBottom, box.zFront), p(box.x0, box.yBottom, box.zFront)];
  const flankX = box.x1 <= 0 ? box.x1 : box.x0 >= 0 ? box.x0 : null;
  if (flankX === null) return { front, flank: null, flankX: null };
  const flank: PinholeQuad = [p(flankX, box.yTop, zTop), p(flankX, box.yTop, box.zRear), p(flankX, box.yBottom, box.zRear), p(flankX, box.yBottom, box.zFront)];
  return { front, flank, flankX };
}

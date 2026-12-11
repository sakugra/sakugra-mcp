import {
  OCCLUSION_GROUP, PART_CLASS, qRotate, sin, vAddScaled, vCross, vDot, vLen, vNormalize, vSub,
  type FrameSceneBuilder, type PosedRigTrack, type Vec3,
} from '@sakugra/contracts';
import { clothAnchors, PART } from '../humanoid.ts';
import { boneXf, toWorld } from '../rig.ts';

const ROWS = 8;
export const CAPE_HISTORY_FRAMES = 28;

/** Fixed-window Verlet replay with pinned shoulders and longitudinal, crosswise and shear links. */
export function appendBriefCape(
  scene: FrameSceneBuilder, anchors: ReturnType<typeof clothAnchors>['cloak'], track: PosedRigTrack,
  time: number, scale: number, trail: number, materialId: number,
): void {
  const cols = anchors.points.length;
  const firstShoulder = boneXf(track, 0, anchors.bone);
  const nodes: Vec3[] = [];
  for (let row = 0; row < ROWS; row++) {
    const u = row / (ROWS - 1);
    for (let col = 0; col < cols; col++) {
      const pin = anchors.points[col];
      const v = 2 * col / (cols - 1) - 1;
      nodes.push(toWorld(firstShoulder, [
        pin[0] + v * u * 0.22 * scale,
        pin[1] - u * (1.05 - 0.11 * Math.abs(v)) * scale,
        pin[2] - u * (0.28 + 0.32 * trail + 0.045 * sin(col * 2.2)) * scale,
      ]));
    }
  }
  const previous = nodes.slice();
  const links: { a: number; b: number; length: number }[] = [];
  const link = (a: number, b: number): void => {
    links.push({ a, b, length: vLen(vSub(nodes[b], nodes[a])) });
  };
  for (let row = 0; row < ROWS; row++) {
    for (let col = 0; col < cols; col++) {
      const k = row * cols + col;
      if (col + 1 < cols) link(k, k + 1);
      if (row + 1 < ROWS) {
        link(k, k + cols);
        if (col + 1 < cols) link(k, k + cols + 1);
        if (col > 0) link(k, k + cols - 1);
      }
    }
  }
  for (let tick = 1; tick < track.n_ticks; tick++) {
    const shoulder = boneXf(track, tick, anchors.bone);
    const pins = anchors.points.map((point) => toWorld(shoulder, point));
    const backward = qRotate(shoulder.rot, [0, 0, -1]);
    for (let col = 0; col < cols; col++) nodes[col] = pins[col];
    const phase = (time + tick - (track.n_ticks - 1)) * 0.19;
    for (let k = cols; k < nodes.length; k++) {
      const p = nodes[k];
      const inertial = vAddScaled(p, vSub(p, previous[k]), 0.92);
      const flutter = sin(phase + (k % cols) * 1.45 - 0.58 * Math.floor(k / cols));
      const next = vAddScaled(inertial, backward, (0.0013 + trail * 0.005 + 0.0019 * flutter) * scale);
      next[0] += 0.0017 * flutter * scale;
      next[1] -= 0.0030 * scale;
      previous[k] = p;
      nodes[k] = next;
    }
    for (let iteration = 0; iteration < 6; iteration++) {
      for (const { a, b, length } of links) {
        if (b < cols) continue;
        const delta = vSub(nodes[b], nodes[a]);
        const distance = vLen(delta);
        const correction = (distance - length) / (distance || 1);
        const pinned = a < cols;
        if (!pinned) nodes[a] = vAddScaled(nodes[a], delta, correction * 0.5);
        nodes[b] = vAddScaled(nodes[b], delta, -correction * (pinned ? 1 : 0.5));
      }
      // Keep the cloth behind the body as the trailing edge overtakes the shoulders on landing.
      for (let k = cols; k < nodes.length; k++) {
        const clearance = scale * 0.05 * Math.min(3, Math.floor(k / cols));
        const behind = vDot(vSub(nodes[k], pins[k % cols]), backward);
        if (behind < clearance) nodes[k] = vAddScaled(nodes[k], backward, clearance - behind);
      }
    }
  }
  const attrs = { partId: PART.cloth, occlusionGroup: OCCLUSION_GROUP.attachment, materialId, layerPriority: 1, partClass: PART_CLASS.attire };
  const indices = nodes.map((p, k) => {
    const row = Math.floor(k / cols), col = k % cols;
    const across = vSub(nodes[k + (col < cols - 1 ? 1 : 0)], nodes[k - (col > 0 ? 1 : 0)]);
    const down = vSub(nodes[k + (row < ROWS - 1 ? cols : 0)], nodes[k - (row > 0 ? cols : 0)]);
    return scene.vertex(p, vNormalize(vCross(down, across), [0, 0, 1]));
  });
  for (let row = 0; row < ROWS - 1; row++) {
    for (let col = 0; col < cols - 1; col++) {
      const k = row * cols + col;
      scene.quad(indices[k], indices[k + cols], indices[k + cols + 1], indices[k + 1], attrs);
    }
  }
}

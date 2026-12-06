/**
 * Sakugra open-core MCP server (`openCoreMcp.ts`): five Zero-AI tools built only on the public
 * packages (contracts, rig-core, pixel-renderer). Newline-delimited JSON-RPC 2.0 over stdio;
 * start it with `openCoreMcpCli.ts`. In `sakugra-mcp` the cartridge list is the 3 `free_core` starters.
 */
import {
  BASE_TICK_MS,
  FrameSceneBuilder,
  PALETTES,
  SAKUGRA_CONCISE_GUIDE,
  RAMP_SPECS,
  STYLE_CARTRIDGES,
  STYLE_CARTRIDGE_BY_ID,
  createProvenanceReceipt,
  encodePng,
  evalKitsuneFudeField,
  evalStyleCartridgePixel,
  sha256Hex,
  standardCamera,
  verifyProvenanceReceipt,
  type CartridgeSurfaceSample,
  type MotionClip,
  type SakugraProvenanceReceipt,
  type StyleCartridgeSpec,
} from '@sakugra/contracts';
import { appendAnchors, appendBody, capsuleManPreset, poseTrack } from '@sakugra/rig-core';
import { CEL_INK, applyStyleCartridgeToGbuffer, explainCartridgeTexel, gbufferFromRenderedSheets, renderSheet, type CartridgeGbuffer } from '@sakugra/pixel-renderer';

export const OPEN_CORE_SERVER_INFO = { name: 'sakugra-open-core-mcp', version: '0.1.0' } as const;
const PROTOCOL_VERSIONS = ['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25'];
const CARTRIDGE_IDS = STYLE_CARTRIDGES.map((c) => c.id);
const DEFAULT_CARTRIDGE = 'dore_engraving';
/** Row 1 of the 8-direction sheet is the 3/4 view. */
const DEFAULT_DIRECTION = 1;

export interface OpenCoreToolResult {
  content: ({ type: 'text'; text: string } | { type: 'image'; mimeType: 'image/png'; data: string })[];
  structured: Record<string, unknown>;
  isError?: boolean;
}

const cartridgeProp = { type: 'string', enum: CARTRIDGE_IDS };
const directionProp = { type: 'integer', minimum: 0, maximum: 7 };

export const OPEN_CORE_MCP_TOOLS = [
  {
    name: 'sakugra_list_cartridges',
    description: 'List the deterministic Zero-AI Style Cartridges in this build (id, short code, group, tier, kernel).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'sakugra_preview_cartridge',
    description: 'Render the Kitsune-Fude brush spirit (or an emblem disc) through a Style Cartridge; returns a PNG plus a SHA-256 Zero-AI provenance receipt.',
    inputSchema: {
      type: 'object',
      properties: { cartridgeId: cartridgeProp, subject: { type: 'string', enum: ['kitsune', 'emblem'] }, size: { type: 'integer', minimum: 32, maximum: 256 } },
      additionalProperties: false,
    },
  },
  {
    name: 'sakugra_bake_capsule_sprite',
    description: 'Bake a real 3D capsule-man cell (rest pose, direction 0-7) with the fixed-point rasterizer, restyle it through a Style Cartridge; returns a PNG plus a provenance receipt.',
    inputSchema: { type: 'object', properties: { cartridgeId: cartridgeProp, direction: directionProp }, additionalProperties: false },
  },
  {
    name: 'sakugra_explain_texel',
    description: 'Explain one texel of the baked capsule-man cell: surface sample (sdf, normal, luma, edge, rim), kernel and output colour.',
    inputSchema: {
      type: 'object',
      properties: { cartridgeId: cartridgeProp, x: { type: 'integer', minimum: 0 }, y: { type: 'integer', minimum: 0 }, direction: directionProp },
      required: ['cartridgeId', 'x', 'y'],
      additionalProperties: false,
    },
  },
  {
    name: 'sakugra_verify_provenance',
    description: 'Verify a Sakugra provenance receipt tree hash, and optionally the PNG bytes (base64) of its first asset.',
    inputSchema: { type: 'object', properties: { receipt: { type: 'object' }, pngBase64: { type: 'string' } }, required: ['receipt'], additionalProperties: false },
  },
] as const;

function result(structured: Record<string, unknown>, png?: Uint8Array): OpenCoreToolResult {
  const content: OpenCoreToolResult['content'] = [{ type: 'text', text: JSON.stringify(structured, null, 2) }];
  if (png) content.push({ type: 'image', mimeType: 'image/png', data: Buffer.from(png).toString('base64') });
  return { content, structured };
}

function failure(error: string): OpenCoreToolResult {
  return { isError: true, structured: { ok: false, error }, content: [{ type: 'text', text: JSON.stringify({ ok: false, error }) }] };
}

function cartridgeOf(id: unknown): StyleCartridgeSpec {
  const c = typeof id === 'string' ? STYLE_CARTRIDGE_BY_ID[id] : undefined;
  if (!c) throw new Error(`unknown cartridgeId "${String(id)}" (have: ${CARTRIDGE_IDS.join(', ')})`);
  return c;
}

function directionOf(v: unknown): number {
  const d = v ?? DEFAULT_DIRECTION;
  if (!Number.isInteger(d) || (d as number) < 0 || (d as number) > 7) throw new Error('direction must be an integer 0..7');
  return d as number;
}

const cartridgeInfo = (c: StyleCartridgeSpec): Record<string, unknown> => ({ index: c.index, id: c.id, title: c.title, shortCode: c.shortCode, group: c.group, tier: c.tier, kernel: c.kernel });
const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

/** Render `subject` through `cartridge` into an RGBA plate (same shading recipe as the Atelier preview). */
function renderCartridgePlate(cartridge: StyleCartridgeSpec, subject: 'kitsune' | 'emblem', size: number): Uint8Array {
  const rgba = new Uint8Array(size * size * 4);
  const span = 2.1;
  const pxWorld = span / size;
  for (let y = 0; y < size; y++) {
    const ny = ((y + 0.5) / size) * span - span / 2;
    for (let x = 0; x < size; x++) {
      const nx = ((x + 0.5) / size) * span - span / 2;
      let sdf: number, snx: number, sny: number, snz: number, partId: number, rim: number, construction: number, spark: number;
      if (subject === 'kitsune') {
        const f = evalKitsuneFudeField(nx, ny, pxWorld);
        ({ sdf, nx: snx, ny: sny, nz: snz, partId, rimMask: rim, gengaPencilMask: construction, sparkMask: spark } = f);
      } else {
        const radius = 0.8;
        const r = Math.sqrt(nx * nx + ny * ny);
        sdf = r - radius;
        const inside = sdf <= 0;
        snx = inside ? nx / radius : 0;
        sny = inside ? -ny / radius : 0;
        snz = inside ? Math.sqrt(Math.max(0, 1 - snx * snx - sny * sny)) : 1;
        partId = inside ? (r < 0.22 ? 4 : 1) : 0;
        rim = inside ? 1 - clamp01(-sdf / 0.06) : 0;
        construction = Math.abs(r - 0.9) < pxWorld ? 1 : 0;
        spark = 1 / (1 + r * r * 14);
      }
      const ndl = Math.max(0, snx * -0.45 + sny * 0.62 + snz * 0.64);
      const s: CartridgeSurfaceSample = {
        x, y, width: size, height: size, sdf, nx: snx, ny: sny, nz: snz,
        luma: clamp01(0.18 + 0.74 * ndl + rim * 0.22),
        edgeGx: snx,
        edgeGy: -sny,
        edgeMag: Math.min(1, rim * 0.95 + (partId === 4 ? 0.5 : 0)),
        partId,
        constructionMask: construction,
        sparkMask: spark,
        rimMask: rim,
      };
      const col = evalStyleCartridgePixel(cartridge, s);
      const o = (y * size + x) * 4;
      rgba[o] = col[0];
      rgba[o + 1] = col[1];
      rgba[o + 2] = col[2];
      rgba[o + 3] = 255;
    }
  }
  return rgba;
}

let capsuleCells: CartridgeGbuffer[] | undefined;

/** Capsule-man rest pose rendered once as a 1-column, 8-direction sheet; each row becomes a G-buffer. */
function capsuleCell(direction: number): CartridgeGbuffer {
  if (!capsuleCells) {
    const preset = capsuleManPreset();
    const flags = { contact_l: true, contact_r: true, hit: false, smear: false };
    const clip: MotionClip = {
      id: 'rest', fps: 1, base_tick_ms: BASE_TICK_MS, periodic: true, period_ms: BASE_TICK_MS, nominal_velocity: [0, 0, 0], view_bias: 0,
      cell: [preset.cell[0], preset.cell[1]],
      bones: [preset.skeleton.bones[1].name],
      keys: [{ t_ms: 0, rel_duration: 1, root_texels: [0, 0, 0], rot: [[0, 0, 0, 1]], flags }],
    };
    const track = poseTrack(preset, clip);
    const b = new FrameSceneBuilder(0, 0);
    appendBody(b, preset, track, track.key_ticks[0]);
    appendAnchors(b, preset, track, track.key_ticks[0]);
    const ramps = RAMP_SPECS[preset.ramp_spec];
    const [W, H] = preset.cell;
    const sheet = renderSheet({
      character: preset.id, anim: 'rest', weapon: null,
      camera: standardCamera(W, H, preset.metres_per_texel),
      look: CEL_INK, palette: PALETTES[ramps.palette], ramps,
      scenes: [b.finish()], fps: 1, loop: true, base_tick_ms: BASE_TICK_MS, rel_durations: [1], key_flags: [flags], seed: 1,
    });
    // One column, so row r is the contiguous byte range [r*W*H*4, (r+1)*W*H*4).
    capsuleCells = sheet.cells.map((row, r) => {
      const crop = (rgba: Uint8Array) => ({ width: W, height: H, rgba: rgba.slice(r * W * H * 4, (r + 1) * W * H * 4) });
      return gbufferFromRenderedSheets({ diffuse: crop(sheet.diffuseRgba), normal: crop(sheet.normalRgba), emission: crop(sheet.emissionRgba), partIds: row[0].part });
    });
  }
  return capsuleCells[direction];
}

function pngReceipt(c: StyleCartridgeSpec, bundleId: string, path: string, kernels: string[], w: number, h: number, png: Uint8Array): SakugraProvenanceReceipt {
  return createProvenanceReceipt({
    bundleId,
    seed: c.index,
    styleCartridges: [c.id],
    kernels: [c.kernel, ...kernels],
    assets: [{ path, bytes: png.byteLength, sha256: sha256Hex(png), dimensions: [w, h], format: 'png' }],
  });
}

function previewCartridge(args: Record<string, unknown>): OpenCoreToolResult {
  const c = cartridgeOf(args.cartridgeId ?? DEFAULT_CARTRIDGE);
  const subject = args.subject === 'emblem' ? 'emblem' : 'kitsune';
  const size = Math.min(256, Math.max(32, Math.round(Number(args.size ?? 128)) || 128));
  const png = encodePng(size, size, renderCartridgePlate(c, subject, size));
  const receipt = pngReceipt(c, `sakugra-preview-${c.id}-${subject}-${size}`, `preview/${c.id}_${subject}_${size}.png`, [subject === 'kitsune' ? 'evalKitsuneFudeField' : 'emblemDiscSdf'], size, size, png);
  return result({ kind: 'preview', ok: true, cartridge: cartridgeInfo(c), subject, width: size, height: size, png_sha256: sha256Hex(png), receipt }, png);
}

function bakeCapsuleSprite(args: Record<string, unknown>): OpenCoreToolResult {
  const c = cartridgeOf(args.cartridgeId ?? DEFAULT_CARTRIDGE);
  const direction = directionOf(args.direction);
  const img = applyStyleCartridgeToGbuffer(c.id, capsuleCell(direction));
  const png = encodePng(img.width, img.height, img.rgba);
  const receipt = pngReceipt(c, `sakugra-capsule-${c.id}-d${direction}`, `capsule/${c.id}_d${direction}.png`, ['renderSheet', 'applyStyleCartridgeToGbuffer'], img.width, img.height, png);
  return result({ kind: 'bake', ok: true, cartridge: cartridgeInfo(c), subject: 'capsule_man', direction, width: img.width, height: img.height, png_sha256: sha256Hex(png), receipt }, png);
}

function explainTexel(args: Record<string, unknown>): OpenCoreToolResult {
  const c = cartridgeOf(args.cartridgeId);
  const direction = directionOf(args.direction);
  const explanation = explainCartridgeTexel(c.id, capsuleCell(direction), Number(args.x), Number(args.y));
  return { ...result({ kind: 'explain', ok: true, direction, explanation }), content: [{ type: 'text', text: explanation.summary }, { type: 'text', text: JSON.stringify(explanation, null, 2) }] };
}

function verifyProvenance(args: Record<string, unknown>): OpenCoreToolResult {
  const receipt = args.receipt as SakugraProvenanceReceipt | undefined;
  if (!receipt || typeof receipt !== 'object' || !receipt.zero_ai_attestation || !Array.isArray(receipt.assets)) return failure('receipt (SakugraProvenanceReceipt object) is required');
  const files = typeof args.pngBase64 === 'string' && receipt.assets.length > 0 ? { [receipt.assets[0].path]: new Uint8Array(Buffer.from(args.pngBase64, 'base64')) } : undefined;
  const errors = verifyProvenanceReceipt(receipt, files);
  return result({ kind: 'verify', ok: errors.length === 0, errors, tree_sha256: receipt.tree_sha256, bytes_checked: Boolean(files) });
}

export function callOpenCoreTool(name: string, args: Record<string, unknown> = {}): OpenCoreToolResult {
  try {
    switch (name) {
      case 'sakugra_list_cartridges':
        return result({ kind: 'cartridges', ok: true, count: STYLE_CARTRIDGES.length, cartridges: STYLE_CARTRIDGES.map(cartridgeInfo) });
      case 'sakugra_preview_cartridge':
        return previewCartridge(args);
      case 'sakugra_bake_capsule_sprite':
        return bakeCapsuleSprite(args);
      case 'sakugra_explain_texel':
        return explainTexel(args);
      case 'sakugra_verify_provenance':
        return verifyProvenance(args);
      default:
        return failure(`unknown tool "${name}"`);
    }
  } catch (e) {
    return failure((e as Error).message ?? String(e));
  }
}

type JsonRpcMessage = { jsonrpc?: string; id?: unknown; method?: string; params?: Record<string, unknown> };

/** Handle one JSON-RPC 2.0 MCP message; returns the response (or `null` for notifications). */
export function handleOpenCoreMcpJsonRpc(msg: JsonRpcMessage): Record<string, unknown> | null {
  const id = msg.id ?? null;
  const method = msg.method ?? '';
  const ok = (res: Record<string, unknown>): Record<string, unknown> => ({ jsonrpc: '2.0', id, result: res });
  if (method.startsWith('notifications/')) return null;
  switch (method) {
    case 'initialize': {
      const requested = String(msg.params?.protocolVersion ?? '');
      const protocolVersion = PROTOCOL_VERSIONS.includes(requested) ? requested : PROTOCOL_VERSIONS[PROTOCOL_VERSIONS.length - 1];
      return ok({ protocolVersion, capabilities: { tools: {} }, serverInfo: { ...OPEN_CORE_SERVER_INFO }, instructions: SAKUGRA_CONCISE_GUIDE });
    }
    case 'ping':
      return ok({});
    case 'tools/list':
      return ok({ tools: OPEN_CORE_MCP_TOOLS });
    case 'tools/call': {
      const res = callOpenCoreTool(String(msg.params?.name ?? ''), (msg.params?.arguments as Record<string, unknown> | undefined) ?? {});
      return ok({ content: res.content, structuredContent: res.structured, isError: res.isError === true });
    }
    default:
      if (msg.id === undefined) return null;
      return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } };
  }
}

/** Serve newline-delimited JSON-RPC 2.0 MCP on stdin/stdout. */
export function startOpenCoreMcpStdioServer(): void {
  let buf = '';
  process.stdout.on('error', () => {});
  const send = (obj: Record<string, unknown>): void => void process.stdout.write(`${JSON.stringify(obj)}\n`);
  process.stdin.setEncoding('utf8');
  process.stdin.on('data', (chunk: string) => {
    buf += chunk;
    let nl: number;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      let msg: JsonRpcMessage;
      try {
        msg = JSON.parse(line) as JsonRpcMessage;
      } catch {
        send({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
        continue;
      }
      const reply = handleOpenCoreMcpJsonRpc(msg);
      if (reply) send(reply);
    }
  });
}

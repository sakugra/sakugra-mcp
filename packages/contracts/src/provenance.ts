/**
 * Sakugra Zero-AI Provenance Receipt Codec (`provenance.ts`).
 *
 * Cryptographically pins every exported asset's SHA-256 digest, seed, Style Cartridge IDs,
 * and deterministic kernel lineage (`ai_generated_pixels: 0`, `diffusion_weights: false`,
 * `cloud_compute_usd: 0`) as a technical record of process, not legal authorship or clearance.
 */
import { sha256Hex, utf8 } from './sha256.ts';
import { SCHEMA_VERSION } from './schemas.ts';
import { verifyMusicReceipt, type SakugraMusicReceipt } from './music/receipt.ts';

/** Asset format; must equal the path's file extension (case-insensitive). */
export type ProvenanceAssetFormat =
  | 'png' | 'svg' | 'mp4' | 'glb' | 'json' | 'wav'
  | 'gif' | 'html' | 'tres' | 'jsonl' | 'm4a' | 'hex' | 'txt';

export interface ProvenanceAssetEntry {
  readonly path: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly dimensions?: readonly [number, number] | null;
  readonly format: ProvenanceAssetFormat;
}

export interface SakugraProvenanceReceipt {
  readonly receipt_version: '1.0.0';
  readonly schema_version: string;
  readonly engine: 'sakugra';
  readonly tagline: 'What if instead of generating... you taught AI to draw?';
  readonly bundle_id: string;
  readonly seed: number;
  readonly zero_ai_attestation: {
    readonly ai_generated_pixels: 0;
    readonly diffusion_weights_loaded: false;
    readonly cloud_compute_usd: 0;
    readonly deterministic_reproducible: true;
  };
  readonly style_cartridges: readonly string[];
  readonly kernels: readonly string[];
  readonly assets: readonly ProvenanceAssetEntry[];
  /** Canonical SHA-256 over `(bundle_id, seed, style_cartridges, kernels, sorted assets)`. */
  readonly tree_sha256: string;
  /** Optional ComputeMode attestation (`cpu_exact` cross-vendor bit-exact vs `gpu_fast` SSIM >= 0.995). */
  readonly compute_mode?: 'gpu_fast' | 'cpu_exact';
  readonly render_backend?: string;
  readonly cross_vendor_bit_exact?: boolean;
}

export function computeProvenanceTreeHash(input: {
  bundleId: string;
  seed: number;
  styleCartridges: readonly string[];
  kernels: readonly string[];
  assets: readonly ProvenanceAssetEntry[];
}): string {
  const canonicalAssets = [...input.assets]
    .sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
    .map((a) => `${a.path}:${a.bytes}:${a.sha256}:${a.format}`);
  const payload = JSON.stringify({
    bundleId: input.bundleId,
    seed: input.seed,
    styleCartridges: [...input.styleCartridges],
    kernels: [...input.kernels],
    assets: canonicalAssets,
  });
  return sha256Hex(utf8(payload));
}

export function createProvenanceReceipt(input: {
  bundleId: string;
  seed: number;
  styleCartridges: readonly string[];
  kernels: readonly string[];
  assets: readonly ProvenanceAssetEntry[];
  computeMode?: 'gpu_fast' | 'cpu_exact';
  renderBackend?: string;
  crossVendorBitExact?: boolean;
}): SakugraProvenanceReceipt {
  const sortedAssets = [...input.assets].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  const extra: {
    compute_mode?: 'gpu_fast' | 'cpu_exact';
    render_backend?: string;
    cross_vendor_bit_exact?: boolean;
  } = {};
  if (input.computeMode !== undefined) extra.compute_mode = input.computeMode;
  if (input.renderBackend !== undefined) extra.render_backend = input.renderBackend;
  if (input.crossVendorBitExact !== undefined) extra.cross_vendor_bit_exact = input.crossVendorBitExact;
  return {
    receipt_version: '1.0.0',
    schema_version: SCHEMA_VERSION,
    engine: 'sakugra',
    tagline: 'What if instead of generating... you taught AI to draw?',
    bundle_id: input.bundleId,
    seed: input.seed,
    zero_ai_attestation: {
      ai_generated_pixels: 0,
      diffusion_weights_loaded: false,
      cloud_compute_usd: 0,
      deterministic_reproducible: true,
    },
    style_cartridges: [...input.styleCartridges],
    kernels: [...input.kernels],
    assets: sortedAssets,
    tree_sha256: computeProvenanceTreeHash({
      bundleId: input.bundleId,
      seed: input.seed,
      styleCartridges: input.styleCartridges,
      kernels: input.kernels,
      assets: sortedAssets,
    }),
    ...extra,
  };
}

export function verifyProvenanceReceipt(
  receipt: SakugraProvenanceReceipt | SakugraMusicReceipt,
  fileBytesByPath?: Readonly<Record<string, Uint8Array>>,
): string[] {
  if (!receipt || typeof receipt !== 'object') return ['receipt must be an object'];
  if ((receipt as { receipt_version?: unknown }).receipt_version === '1.1.0') {
    return verifyMusicReceipt(receipt as SakugraMusicReceipt, fileBytesByPath);
  }
  const errors: string[] = [];
  if (receipt.receipt_version !== '1.0.0') {
    errors.push(`unexpected receipt_version "${String((receipt as { receipt_version?: unknown }).receipt_version)}"`);
  }
  if (receipt.engine !== 'sakugra') errors.push(`unexpected engine "${String(receipt.engine)}"`);
  if (receipt.zero_ai_attestation.ai_generated_pixels !== 0) errors.push('ai_generated_pixels must be 0');
  if (receipt.zero_ai_attestation.diffusion_weights_loaded !== false) errors.push('diffusion_weights_loaded must be false');

  const expectedTree = computeProvenanceTreeHash({
    bundleId: receipt.bundle_id,
    seed: receipt.seed,
    styleCartridges: receipt.style_cartridges,
    kernels: receipt.kernels,
    assets: receipt.assets,
  });
  if (receipt.tree_sha256 !== expectedTree) {
    errors.push(`tree_sha256 mismatch: expected ${expectedTree}, got ${receipt.tree_sha256}`);
  }

  for (const asset of receipt.assets) {
    const ext = /\.([^./\\]+)$/.exec(asset.path)?.[1].toLowerCase();
    if (ext !== asset.format) errors.push(`${asset.path}: extension "${ext ?? ''}" does not match format "${asset.format}"`);
  }

  if (fileBytesByPath) {
    for (const asset of receipt.assets) {
      const bytes = fileBytesByPath[asset.path];
      if (!bytes) {
        errors.push(`missing asset bytes for ${asset.path}`);
        continue;
      }
      if (bytes.byteLength !== asset.bytes) {
        errors.push(`${asset.path}: byte length ${bytes.byteLength} !== receipt ${asset.bytes}`);
      }
      const actualSha = sha256Hex(bytes);
      if (actualSha !== asset.sha256) {
        errors.push(`${asset.path}: sha256 ${actualSha} !== receipt ${asset.sha256}`);
      }
    }
  }
  return errors;
}

/** 5-line "what Sakugra can do" card: MCP `initialize.instructions`, the MCP App strip and the Co-Director skill. */
export const SAKUGRA_CONCISE_GUIDE = [
  '- Posters & 33 Styles: sakugra_compose_poster / sakugra_preview_cartridge render posters or restyle scenes, 0 AI pixels.',
  '- 8-Dir Sprites: sakugra_bake_sprite bakes pixel sheets + normal maps for Godot/Unity.',
  '- 60fps Stage & Sound: sakugra_stage_apply / sakugra_stage_render_mp4 cut beat-synced shots + -14 LUFS foley.',
  '- Human Mocap: sakugra_direct_human_mocap retargets hand, face or body takes onto rigs + Verlet cloth.',
  '- Zero-AI Proof: sakugra_verify_provenance checks SHA-256 receipts (ai_generated_pixels: 0).',
].join('\n');

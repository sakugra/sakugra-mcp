/**
 * Provenance receipt 1.1.0 contract for Sakugra Music and AV renders.
 *
 * A receipt is a technical record of process and deterministic lineage, not a legal
 * clearance or guarantee of authorship. `tree_sha256` covers the canonical JSON of the
 * full receipt except `tree_sha256` itself and optional `signature`.
 */
import type { ProvenanceAssetEntry } from '../provenance.ts';
import { SCHEMA_VERSION } from '../schemas.ts';
import { sha256Hex, toHex, utf8 } from '../sha256.ts';
import type { ScoreAuthorship, ScoreTakeRef } from './score.ts';

export interface MusicReceiptZeroAiAttestation {
  readonly ai_generated_pixels: 0;
  readonly ai_generated_samples: 0;
  readonly diffusion_weights_loaded: false;
  readonly neural_audio_models_loaded: false;
  readonly cloud_compute_usd: 0;
  readonly deterministic_reproducible: true;
}

export interface MusicReceiptAuthorship {
  readonly composition: ScoreAuthorship;
  readonly human_inputs: readonly ScoreTakeRef[];
}

export interface MusicReceiptAudioMaster {
  readonly pcm_sha256: string;
  readonly pcm_format: 's24le' | 's16le';
  readonly lufs_i: number;
  readonly true_peak_dbtp: number;
}

export interface MusicReceiptInstrumentEntry {
  readonly vault_id: string;
  readonly manifest_sha256: string;
  readonly license: string;
  readonly source: string;
}

export interface MusicReceiptDspEntry {
  readonly preset_id: string;
  readonly module_sha256: string;
}

export interface MusicReceiptAudioBlock {
  readonly score_sha256: string;
  readonly master: MusicReceiptAudioMaster;
  readonly instruments: readonly MusicReceiptInstrumentEntry[];
  readonly dsp: readonly MusicReceiptDspEntry[];
  readonly pull_sheet: { readonly vault_pct: number; readonly ok: boolean };
  readonly merkle: { readonly chunk: 'bar'; readonly root: string };
  readonly similarity: { readonly result: 'no_match_in_corpus' | 'review' | 'not_run' };
}

export interface MusicReceiptEngineBuild {
  readonly composer: string;
  readonly engine: string;
  readonly chain: number;
}

export interface MusicReceiptSignature {
  readonly algorithm: 'ed25519';
  readonly public_key_hex: string;
  readonly sig_hex: string;
}

export interface SakugraMusicReceipt {
  readonly receipt_version: '1.1.0';
  readonly schema_version: string;
  readonly engine: 'sakugra';
  readonly bundle_id: string;
  readonly seed: number;
  readonly project_salt: string;
  readonly engine_build: MusicReceiptEngineBuild;
  readonly zero_ai_attestation: MusicReceiptZeroAiAttestation;
  readonly authorship: MusicReceiptAuthorship;
  readonly style_cartridges: readonly string[];
  readonly kernels: readonly string[];
  readonly assets: readonly ProvenanceAssetEntry[];
  readonly audio: MusicReceiptAudioBlock;
  readonly tree_sha256: string;
  readonly compute_mode?: 'gpu_fast' | 'cpu_exact';
  readonly render_backend?: string;
  readonly cross_vendor_bit_exact?: boolean;
  readonly signature?: MusicReceiptSignature;
}

/** Deterministic canonical JSON stringification with lexicographically sorted object keys. */
export function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => canonicalJson(v)).join(',')}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj)
    .filter((k) => obj[k] !== undefined)
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`).join(',')}}`;
}

/**
 * Compute `tree_sha256` for a receipt 1.1.0 body, covering every field including
 * `zero_ai_attestation`, `authorship`, and `audio`, while excluding `tree_sha256` and `signature`.
 */
export function computeMusicReceiptTreeHash(
  receipt: Omit<SakugraMusicReceipt, 'tree_sha256' | 'signature'> & {
    readonly tree_sha256?: string;
    readonly signature?: MusicReceiptSignature;
  },
): string {
  const { tree_sha256: _tree, signature: _sig, ...body } = receipt;
  return sha256Hex(utf8(canonicalJson(body)));
}

/** Canonical UTF-8 payload signed by optional Ed25519 receipt signatures. */
export function musicReceiptSigningPayload(
  receipt: Omit<SakugraMusicReceipt, 'tree_sha256' | 'signature'> & {
    readonly tree_sha256?: string;
    readonly signature?: MusicReceiptSignature;
  },
): Uint8Array {
  const { tree_sha256: _tree, signature: _sig, ...body } = receipt;
  return utf8(canonicalJson(body));
}

export interface CreateMusicReceiptInput {
  readonly bundleId: string;
  readonly seed: number;
  readonly projectSalt: string;
  readonly engineBuild: MusicReceiptEngineBuild;
  readonly authorship: MusicReceiptAuthorship;
  readonly styleCartridges: readonly string[];
  readonly kernels: readonly string[];
  readonly assets: readonly ProvenanceAssetEntry[];
  readonly audio: MusicReceiptAudioBlock;
  readonly computeMode?: 'gpu_fast' | 'cpu_exact';
  readonly renderBackend?: string;
  readonly crossVendorBitExact?: boolean;
}

/** Build a `1.1.0` music provenance receipt with canonical `tree_sha256`. */
export function createMusicReceipt(input: CreateMusicReceiptInput): SakugraMusicReceipt {
  const sortedAssets = [...input.assets].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  const base: Omit<SakugraMusicReceipt, 'tree_sha256'> = {
    receipt_version: '1.1.0',
    schema_version: SCHEMA_VERSION,
    engine: 'sakugra',
    bundle_id: input.bundleId,
    seed: input.seed,
    project_salt: input.projectSalt,
    engine_build: input.engineBuild,
    zero_ai_attestation: {
      ai_generated_pixels: 0,
      ai_generated_samples: 0,
      diffusion_weights_loaded: false,
      neural_audio_models_loaded: false,
      cloud_compute_usd: 0,
      deterministic_reproducible: true,
    },
    authorship: input.authorship,
    style_cartridges: [...input.styleCartridges],
    kernels: [...input.kernels],
    assets: sortedAssets,
    audio: input.audio,
    ...(input.computeMode !== undefined ? { compute_mode: input.computeMode } : {}),
    ...(input.renderBackend !== undefined ? { render_backend: input.renderBackend } : {}),
    ...(input.crossVendorBitExact !== undefined ? { cross_vendor_bit_exact: input.crossVendorBitExact } : {}),
  };
  return {
    ...base,
    tree_sha256: computeMusicReceiptTreeHash(base),
  };
}

export interface VerifyMusicReceiptOptions {
  readonly requireSignature?: boolean;
  readonly verifySignature?: (payload: Uint8Array, signature: MusicReceiptSignature) => boolean;
}

function fromHex(hex: string): Uint8Array | null {
  if (hex.length % 2 !== 0 || !/^[0-9a-f]+$/i.test(hex)) return null;
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

/**
 * Verify a `1.1.0` Sakugra Music provenance receipt synchronously.
 * Checks receipt version, Zero-AI attestation (pixels & samples), pull sheet 80/20 gate,
 * full-body `tree_sha256`, asset extension & optional file byte hashes, and optional signature hook.
 */
export function verifyMusicReceipt(
  receipt: SakugraMusicReceipt,
  fileBytesByPath?: Readonly<Record<string, Uint8Array>>,
  options?: VerifyMusicReceiptOptions,
): string[] {
  const errors: string[] = [];
  if (!receipt || typeof receipt !== 'object' || Array.isArray(receipt)) {
    return ['receipt must be an object'];
  }
  if (receipt.receipt_version !== '1.1.0') {
    errors.push(`unexpected receipt_version "${String((receipt as { receipt_version?: unknown }).receipt_version)}"`);
  }
  if (receipt.engine !== 'sakugra') {
    errors.push(`unexpected engine "${String((receipt as { engine?: unknown }).engine)}"`);
  }

  const att = receipt.zero_ai_attestation;
  if (!att || typeof att !== 'object') {
    errors.push('missing zero_ai_attestation');
  } else {
    if (att.ai_generated_pixels !== 0) errors.push('ai_generated_pixels must be 0');
    if (att.ai_generated_samples !== 0) errors.push('ai_generated_samples must be 0');
    if (att.diffusion_weights_loaded !== false) errors.push('diffusion_weights_loaded must be false');
    if (att.neural_audio_models_loaded !== false) errors.push('neural_audio_models_loaded must be false');
    if (att.cloud_compute_usd !== 0) errors.push('cloud_compute_usd must be 0');
    if (att.deterministic_reproducible !== true) errors.push('deterministic_reproducible must be true');
  }

  const audio = receipt.audio;
  if (!audio || typeof audio !== 'object') {
    errors.push('missing audio block');
  } else {
    if (!audio.pull_sheet || typeof audio.pull_sheet !== 'object') {
      errors.push('missing audio.pull_sheet');
    } else {
      if (audio.pull_sheet.ok !== true) errors.push('audio.pull_sheet.ok must be true');
      if (typeof audio.pull_sheet.vault_pct !== 'number' || !Number.isFinite(audio.pull_sheet.vault_pct) || audio.pull_sheet.vault_pct < 80) {
        errors.push(`audio.pull_sheet.vault_pct must be >= 80, got ${String(audio.pull_sheet.vault_pct)}`);
      }
    }
  }

  const expectedTree = computeMusicReceiptTreeHash(receipt);
  if (receipt.tree_sha256 !== expectedTree) {
    errors.push(`tree_sha256 mismatch: expected ${expectedTree}, got ${receipt.tree_sha256}`);
  }

  if (!Array.isArray(receipt.assets)) {
    errors.push('assets must be an array');
  } else {
    for (const asset of receipt.assets) {
      const ext = /\.([^./\\]+)$/.exec(asset.path)?.[1].toLowerCase();
      if (ext !== asset.format) {
        errors.push(`${asset.path}: extension "${ext ?? ''}" does not match format "${asset.format}"`);
      }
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
  }

  if (options?.requireSignature && !receipt.signature) {
    errors.push('missing required Ed25519 signature');
  }
  if (receipt.signature) {
    const sig = receipt.signature;
    if (sig.algorithm !== 'ed25519') {
      errors.push(`unsupported signature algorithm "${String(sig.algorithm)}"`);
    }
    if (!/^[0-9a-f]{64}$/i.test(sig.public_key_hex)) {
      errors.push('signature.public_key_hex must be a 32-byte hex key');
    }
    if (!/^[0-9a-f]{128}$/i.test(sig.sig_hex)) {
      errors.push('signature.sig_hex must be a 64-byte hex signature');
    }
    if (options?.verifySignature && !options.verifySignature(musicReceiptSigningPayload(receipt), sig)) {
      errors.push('Ed25519 signature verification failed');
    }
  }

  return errors;
}

/** Browser-safe WebCrypto Ed25519 signer for receipt 1.1.0 (requires `crypto.subtle` Ed25519). */
export async function signMusicReceiptEd25519(
  receipt: SakugraMusicReceipt,
  privateKey: CryptoKey,
  publicKey: CryptoKey | string,
): Promise<SakugraMusicReceipt> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new Error('signMusicReceiptEd25519: WebCrypto subtle API unavailable');
  const pubHex =
    typeof publicKey === 'string'
      ? publicKey.toLowerCase()
      : toHex(new Uint8Array(await subtle.exportKey('raw', publicKey)));
  const payload = musicReceiptSigningPayload(receipt);
  const sigBuf = await subtle.sign('Ed25519', privateKey, payload as Uint8Array<ArrayBuffer>);
  return {
    ...receipt,
    signature: {
      algorithm: 'ed25519',
      public_key_hex: pubHex,
      sig_hex: toHex(new Uint8Array(sigBuf)),
    },
  };
}

/**
 * Browser-safe WebCrypto Ed25519 verification for receipt 1.1.0.
 * Runs `verifyMusicReceipt` and, when `receipt.signature` is present (or `requireSignature` is true),
 * verifies the Ed25519 signature over `musicReceiptSigningPayload(receipt)`.
 */
export async function verifyMusicReceiptEd25519(
  receipt: SakugraMusicReceipt,
  fileBytesByPath?: Readonly<Record<string, Uint8Array>>,
  options?: { readonly requireSignature?: boolean },
): Promise<string[]> {
  const errors = verifyMusicReceipt(receipt, fileBytesByPath, { requireSignature: options?.requireSignature });
  if (receipt.signature) {
    const subtle = globalThis.crypto?.subtle;
    if (!subtle) {
      errors.push('WebCrypto subtle API unavailable for Ed25519 verification');
      return errors;
    }
    const pubBytes = fromHex(receipt.signature.public_key_hex);
    const sigBytes = fromHex(receipt.signature.sig_hex);
    if (pubBytes && sigBytes && pubBytes.length === 32 && sigBytes.length === 64) {
      try {
        const key = await subtle.importKey('raw', pubBytes as Uint8Array<ArrayBuffer>, 'Ed25519', false, ['verify']);
        const ok = await subtle.verify(
          'Ed25519',
          key,
          sigBytes as Uint8Array<ArrayBuffer>,
          musicReceiptSigningPayload(receipt) as Uint8Array<ArrayBuffer>,
        );
        if (!ok) errors.push('Ed25519 signature verification failed');
      } catch {
        errors.push('Ed25519 signature verification threw');
      }
    }
  }
  return errors;
}

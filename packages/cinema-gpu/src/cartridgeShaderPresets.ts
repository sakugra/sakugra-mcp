/**
 * S4: Style Cartridge -> Vulkan Cinema preset mapper (`cartridgeShaderPresets.ts`).
 *
 * Re-skins any CinemaSceneDoc with one of the 25 STYLE_CARTRIDGES: material albedo/emission
 * from the cartridge ramp + accent, surface kind from the kernel family, and postFx uniforms
 * from the cartridge's shared `glslPreset` (bloom only caps the authored value; emission energy
 * stays authored). Pure and deterministic; validates its output.
 */
import { CinemaSceneDoc, STYLE_CARTRIDGE_BY_ID, assertValid, type CinemaMaterialSpec } from '@sakugra/contracts';

/** Kernels whose look is a polished metal lobe; everything else reads as matte print/ink. */
const METAL_KERNELS = new Set(['chrome_reflection', 'silver_starburst', 'cauchy_pbr_noir']);
/** Material kinds that drive geometry/volume behaviour and must keep their kind. */
const FUNCTIONAL_KINDS = new Set<CinemaMaterialSpec['kind']>(['DISPERSIVE_GLASS', 'VOLUMETRIC_FOG_VOLUME', 'LASER_BEAM_VOLUMETRIC', 'EMISSIVE_NEON']);

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
const r3 = (v: number): number => Math.round(v * 1000) / 1000;

export function applyCartridgeToCinemaDoc(doc: CinemaSceneDoc, cartridgeId: string): CinemaSceneDoc {
  const c = STYLE_CARTRIDGE_BY_ID[cartridgeId];
  if (!c) throw new Error(`unknown style cartridge "${cartridgeId}"`);
  const ramp = c.paletteRamp.map((h) => h.toLowerCase());
  const accent = c.accentHex.toLowerCase();
  const metal = METAL_KERNELS.has(c.kernel);
  const telemetry = c.group === 'C_BREAKCORE_TELEMETRY';
  const p = c.glslPreset;

  const materials = doc.materials.map((m, i): CinemaMaterialSpec => {
    const out: CinemaMaterialSpec = {
      ...m,
      // Skip the darkest ramp step (it is the ground) so every surface stays readable.
      albedoHex: ramp[Math.min(ramp.length - 1, 1 + (i % Math.max(1, ramp.length - 1)))],
    };
    if (!FUNCTIONAL_KINDS.has(m.kind)) {
      out.kind = metal ? 'PBR_BRUSHED_METAL' : 'PBR_STANDARD';
      out.roughness = metal ? 0.18 : 0.82;
      out.metallic = metal ? 0.92 : 0.04;
      if (!metal) delete out.anisotropy;
    }
    // Re-tint only: authored emissionEnergy is kept (the old `* (0.5 + bloom)` blew P3 frames out to white).
    if (m.emissionHex !== undefined || m.kind === 'EMISSIVE_NEON' || m.kind === 'LASER_BEAM_VOLUMETRIC') out.emissionHex = accent;
    if (m.kind === 'DISPERSIVE_GLASS') out.cauchyDispersion = r3(clamp(0.01 + p.chromaticDispersion * 0.12, 0, 0.25));
    return out;
  });

  const out: CinemaSceneDoc = {
    ...doc,
    slug: `${doc.slug}_${c.id}`,
    title: `${doc.title} // ${c.shortCode}`,
    materials,
    postFx: {
      ...doc.postFx,
      shockwaveTimes: [...doc.postFx.shockwaveTimes],
      // Cartridge bloom caps the authored bloom; it never raises it.
      bloomIntensity: r3(Math.min(doc.postFx.bloomIntensity, clamp(p.bloom, 0, 2))),
      chromaticDispersion: r3(clamp(p.chromaticDispersion, 0, 1)),
      asciiEdgeMix: c.kernel === 'sobel_ascii_glyph' ? 0.85 : telemetry ? 0.4 : 0,
      beatGateAscii: telemetry,
      vignette: r3(clamp(0.18 + (p.contrast - 1) * 0.4, 0, 1)),
    },
  };
  assertValid(CinemaSceneDoc, out, `CinemaSceneDoc[${c.id}]`);
  return out;
}

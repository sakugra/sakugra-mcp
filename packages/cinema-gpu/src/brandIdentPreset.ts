/**
 * Flagship SAKUGRA 60fps Brand Ident Preset (`brandIdentPreset.ts`).
 *
 * Renders the 6.4s `1080x1920 @ 60fps` 3-Pass Forward+ Vulkan Launch Ident:
 *  - Act I (`0.0s .. 3.15s`): `BULLET_TIME_ORBIT` around the Cauchy Dispersive Prism + frozen 48-shard
 *    Voronoi crystal shatter (`simTime(t)` bullet-time hold + reverse-suck assembly) pierced by twin
 *    Vermilion & Telemetry Cyan volumetric drafting lasers.
 *  - Act II (`3.15s .. 6.40s`): `VERTIGO_DOLLY_ZOOM` locking exact constant subject width onto the
 *    Brushed-Titanium Compass Chronograph & Parabolic Aperture with beat-gated Sobel-ASCII!
 *  - Silent-read-safe top-layer HUD cards (`<= 6 words`, `>= 3.05s` hold, `t = 0.04s` hook).
 */
import { CinemaSceneDoc, SCHEMA_VERSION, assertValid } from '@sakugra/contracts';

export function createSakugraBrandIdentCinemaDoc(opts: {
  durationSec?: number;
  aspect?: '9:16' | '16:9' | '1:1';
  slug?: string;
} = {}): CinemaSceneDoc {
  const duration = Math.max(6.2, opts.durationSec ?? 6.4);
  const aspect = opts.aspect ?? '9:16';
  const cutMid = Math.round(duration * 0.492 * 1000) / 1000; // ~3.15s (>= 3.0s hold on both cards!)
  const trigSim = 0.28;

  const doc: CinemaSceneDoc = {
    schema_version: SCHEMA_VERSION,
    slug: opts.slug ?? 'sakugra_ident_morph_60fps',
    title: 'SAKUGRA — Taught AI To Draw (60fps Vulkan Ident)',
    bpm: 174,
    fps: 60,
    duration,
    aspect,
    audioFile: null,
    voiceoverActive: false,
    acousticSpace: 'vast_sanctuary',
    timeWarp: [
      { t: 0, simTime: 0 },
      { t: 0.42, simTime: 0.42 },
      // Bullet-time 0.05x freeze mid-shatter while camera sweeps 180 deg around suspended prism shards
      { t: Math.round((cutMid * 0.78) * 1000) / 1000, simTime: 0.56 },
      // Reverse-assembly snap right into the Titanium Compass Vertigo zoom!
      { t: cutMid, simTime: 0.22 },
      { t: duration, simTime: Math.round((0.22 + (duration - cutMid)) * 1000) / 1000 },
    ],
    materials: [
      { id: 'mat_sakugra_titanium', kind: 'PBR_BRUSHED_METAL', albedoHex: 'd8e2f2', roughness: 0.18, metallic: 0.96, anisotropy: 0.86 },
      { id: 'mat_obsidian_plate', kind: 'PBR_STANDARD', albedoHex: '121622', roughness: 0.82, metallic: 0.14 },
      { id: 'mat_cauchy_nib', kind: 'DISPERSIVE_GLASS', albedoHex: 'eef8ff', roughness: 0.02, ior: 1.58, cauchyDispersion: 0.068 },
      { id: 'mat_cyan_laser', kind: 'LASER_BEAM_VOLUMETRIC', albedoHex: '38f2ff', emissionHex: '38f2ff', emissionEnergy: 16.5 },
      { id: 'mat_vermilion_spark', kind: 'EMISSIVE_NEON', albedoHex: 'ff3b2f', emissionHex: 'ff3b2f', emissionEnergy: 10.5 },
      { id: 'mat_vellum_gold', kind: 'PBR_BRUSHED_METAL', albedoHex: 'f4efe6', roughness: 0.28, metallic: 0.84, emissionHex: 'f2bd3f', emissionEnergy: 1.1 },
    ],
    cameraRigs: [
      {
        id: 'rig_nib_prism_orbit',
        name: '180-Deg Bullet-Time Sakugra Prism Orbit',
        mode: 'BULLET_TIME_ORBIT',
        position: [-2.95, 1.52, 0],
        target: [0, 1.38, 0],
        fov: 39,
        rollDeg: -3,
        orbitRadius: 2.95,
        orbitStartDeg: -82,
        orbitEndDeg: 98,
        orbitHeight: 1.52,
        envelopeMod: { source: 'pad', fovBoostDeg: 1.1, shakeAmp: 0.008 },
      },
      {
        id: 'rig_compass_vertigo',
        name: 'Drafting Compass Chronograph Vertigo Lock',
        mode: 'VERTIGO_DOLLY_ZOOM',
        position: [0.0, 1.78, 3.2],
        target: [0.0, 1.58, -3.6],
        fov: 40,
        rollDeg: 2,
        vertigoSubjectWidthM: 2.55,
        vertigoStartDistM: 2.65,
        vertigoEndDistM: 5.85,
        envelopeMod: { source: 'snare', fovBoostDeg: 1.4, shakeAmp: 0.015 },
      },
    ],
    cameraCuts: [
      {
        id: 'cut_act1_orbit',
        start: 0,
        end: cutMid,
        rigId: 'rig_nib_prism_orbit',
        transition: 'HARD_CUT',
        beatSyncMode: 'narrative_hold',
        label: 'Prism Shatter Orbit',
      },
      {
        id: 'cut_act2_vertigo',
        start: cutMid,
        end: duration,
        rigId: 'rig_compass_vertigo',
        transition: 'FLASH_CUT',
        beatSyncMode: 'narrative_hold',
        label: 'Compass Vertigo Lock',
      },
    ],
    nodes: [
      {
        id: 'obsidian_drafting_arc',
        name: 'Curved Obsidian Drafting Horizon',
        kind: 'CURVED_PLANET_ARC',
        position: [0, -18.4, -4],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_obsidian_plate',
        planetArc: { radiusM: 18.2, arcDeg: 58, startMarker: [-2.2, 0, 8], endMarker: [2.2, 0, -12] },
      },
      {
        id: 'sakugra_cauchy_prism',
        name: 'Sakugra Cauchy Dispersive Nib Prism',
        kind: 'CRYSTAL_PRISM',
        position: [0, 1.38, 0],
        rotation: [18, 45, -12],
        scale: [1.22, 1.48, 1.22],
        materialId: 'mat_cauchy_nib',
      },
      {
        id: 'vermilion_voronoi_core',
        name: 'Sakuga Vermilion Impact Shards',
        kind: 'VORONOI_SHATTER_BODY',
        position: [0, 1.38, 0],
        rotation: [0, 0, 0],
        scale: [0.95, 0.95, 0.95],
        materialId: 'mat_vermilion_spark',
        seed: 202612,
        shatter: { triggerSimTime: trigSim, shardCount: 48, impulse: 4.6 },
      },
      {
        id: 'cyan_compass_laser',
        name: 'Telemetry Cyan Drafting Scan Beam',
        kind: 'LASER_BEAM',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_cyan_laser',
        beam: { from: [-4.5, 2.35, 6.0], to: [4.5, 0.85, -9.0], radiusM: 0.075, pulseHz: 12 },
      },
      {
        id: 'vermilion_slash_laser',
        name: 'Sakuga Vermilion Counter-Slash Beam',
        kind: 'LASER_BEAM',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_vermilion_spark',
        beam: { from: [4.2, 2.25, 5.5], to: [-4.2, 0.95, -8.5], radiusM: 0.065, pulseHz: 10 },
      },
      {
        id: 'compass_aperture_dish',
        name: 'Lathed Titanium Compass Aperture Ring',
        kind: 'LATHE_REVOLUTION',
        position: [0, 1.62, -3.85],
        rotation: [88, 0, 0],
        scale: [1.35, 1.35, 1.35],
        materialId: 'mat_sakugra_titanium',
        lathe: {
          profile: [
            [0.48, 0.0],
            [0.82, 0.08],
            [1.12, 0.22],
            [1.24, 0.34],
            [1.16, 0.42],
          ],
          segments: 40,
        },
      },
      {
        id: 'precision_chronograph',
        name: '60Hz Deterministic Chronograph Core',
        kind: 'CHRONOGRAPH_WATCH',
        position: [0, 1.58, -3.55],
        rotation: [-8, 0, 0],
        scale: [0.88, 0.88, 0.88],
        materialId: 'mat_vellum_gold',
      },
      {
        id: 'hud_hook_card',
        name: 'Brand Hook Card',
        kind: 'HUD_CALLOUT',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        hud: {
          headline: 'DONT GENERATE SLOP',
          subline: 'TEACH YOUR AI TO DRAW',
          startSec: 0.04,
          endSec: cutMid - 0.04,
          anchorYFrac: 0.17,
          silentReadSafe: true,
        },
      },
      {
        id: 'hud_brand_verdict',
        name: 'Sakugra Lockup Card',
        kind: 'HUD_CALLOUT',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        hud: {
          headline: 'SAKUGRA STUDIO ENGINE',
          subline: 'ZERO AI PIXELS // 60FPS MATH',
          startSec: cutMid + 0.04,
          endSec: duration - 0.04,
          anchorYFrac: 0.17,
          silentReadSafe: true,
        },
      },
    ],
    foleyCues: [
      { id: 'ident_tick_1', kind: 'watch_escapement_tick', startSec: 0.05, gainDb: -4.5, pan: -0.18, space: 'tight_chronograph_booth' },
      { id: 'ident_shatter', kind: 'glass_shatter_heavy', startSec: 0.28, gainDb: -1.5, pan: 0.06, space: 'vast_sanctuary', followTimeWarp: true },
      { id: 'ident_shards', kind: 'crystal_shards_settle', startSec: 0.65, gainDb: -5.0, pan: -0.15, space: 'vast_sanctuary', followTimeWarp: true },
      { id: 'ident_arc', kind: 'high_voltage_arc', startSec: 0.35, durationSec: 1.5, gainDb: -5.5, pan: 0.12, space: 'vast_sanctuary' },
      { id: 'ident_whip', kind: 'cloth_whip_fast', startSec: cutMid - 0.05, gainDb: -2.8, pan: 0.2, space: 'open_mountain_ridge' },
      { id: 'ident_tick_2', kind: 'watch_escapement_tick', startSec: cutMid + 0.32, gainDb: -4.2, pan: 0.18, space: 'tight_chronograph_booth' },
      { id: 'ident_tick_3', kind: 'watch_escapement_tick', startSec: cutMid + 0.96, gainDb: -4.8, pan: -0.18, space: 'tight_chronograph_booth' },
    ],
    postFx: {
      bloomIntensity: 0.78,
      chromaticDispersion: 0.28,
      asciiEdgeMix: 0.38,
      beatGateAscii: true,
      shockwaveTimes: [0.28, cutMid],
      vignette: 0.34,
    },
  };

  assertValid(CinemaSceneDoc, doc, 'SakugraBrandIdentCinemaDoc');
  return doc;
}

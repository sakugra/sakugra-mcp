/**
 * Flagship Cinema 3D Preset Builder (`presets.ts`): *Wall Street vs. Speed of Light*.
 *
 * Demonstrates the full 3-Pass Vulkan Cinema architecture:
 *  - Curved Earth skyline -> blasted Allegheny mountain bore tunnel (`SPLINE_DOLLY`)
 *  - `180-deg` bullet-time orbit + reverse-shatter `simTime(t)` around a Cauchy dispersive crystal prism
 *    while a continuous beam-clamped volumetric sky laser races overhead (`BULLET_TIME_ORBIT`)
 *  - Brushed-titanium microsecond chronograph + parabolic microwave relay dish (`VERTIGO_DOLLY_ZOOM`)
 *  - Silent-read-safe (`<= 6 words`, `>= 3.0s` payoff hold, `t <= 0.10s` hook) crisp top-layer HUD cards
 */
import { CinemaSceneDoc, SCHEMA_VERSION, assertValid } from '@sakugra/contracts';

export function createWallStreetLightspeedCinemaDoc(opts: {
  durationSec?: number;
  aspect?: '9:16' | '16:9';
  slug?: string;
} = {}): CinemaSceneDoc {
  const duration = Math.max(4.5, opts.durationSec ?? 9.6);
  const aspect = opts.aspect ?? '9:16';
  const c1 = Math.round(duration * 0.3125 * 1000) / 1000; // ~3.0s
  const c2 = Math.round(duration * 0.6875 * 1000) / 1000; // ~6.6s
  const trigSim = Math.round((c1 + 0.12) * 1000) / 1000;

  const doc: CinemaSceneDoc = {
    schema_version: SCHEMA_VERSION,
    slug: opts.slug ?? 'wall_street_vulkan_60fps',
    title: 'Wall Street vs. Speed of Light — Vulkan 60fps',
    bpm: 174,
    fps: 60,
    duration,
    aspect,
    audioFile: null,
    voiceoverActive: false,
    acousticSpace: 'blasted_rock_tunnel',
    timeWarp: [
      { t: 0, simTime: 0 },
      { t: c1, simTime: c1 },
      // Bullet-time 0.04x freeze right after prism shatter so camera orbits frozen crystal shards!
      { t: Math.round((c1 + (c2 - c1) * 0.68) * 1000) / 1000, simTime: Math.round((c1 + 0.42) * 1000) / 1000 },
      // Reverse-shatter rewind before snapping into the microwave dish Vertigo zoom!
      { t: c2, simTime: Math.round((c1 + 0.04) * 1000) / 1000 },
      { t: duration, simTime: Math.round((c1 + 0.04 + (duration - c2)) * 1000) / 1000 },
    ],
    materials: [
      { id: 'mat_titanium', kind: 'PBR_BRUSHED_METAL', albedoHex: 'cdd8ea', roughness: 0.22, metallic: 0.95, anisotropy: 0.82 },
      { id: 'mat_granite', kind: 'PBR_STANDARD', albedoHex: '2a3140', roughness: 0.86, metallic: 0.08 },
      { id: 'mat_skyline', kind: 'PBR_BRUSHED_METAL', albedoHex: '1d2638', roughness: 0.34, metallic: 0.78, emissionHex: 'ff9e3d', emissionEnergy: 1.4 },
      { id: 'mat_cauchy_prism', kind: 'DISPERSIVE_GLASS', albedoHex: 'eaf7ff', roughness: 0.03, ior: 1.54, cauchyDispersion: 0.055 },
      { id: 'mat_sky_laser', kind: 'LASER_BEAM_VOLUMETRIC', albedoHex: '38f2ff', emissionHex: '38f2ff', emissionEnergy: 16.0 },
      { id: 'mat_crimson_fiber', kind: 'EMISSIVE_NEON', albedoHex: 'ff3856', emissionHex: 'ff3856', emissionEnergy: 8.5 },
    ],
    cameraRigs: [
      {
        id: 'rig_earth_dive',
        name: 'Chicago Skyline to Mountain Shaft Dive',
        mode: 'SPLINE_DOLLY',
        position: [0, 7.5, 16.0],
        target: [0, 1.4, -2.0],
        fov: 52,
        rollDeg: 0,
        spline: [
          { t: 0, position: [-1.4, 7.8, 16.5], target: [0, 1.6, -4.0], fov: 54, rollDeg: -2 },
          { t: c1 * 0.55, position: [0.6, 3.2, 8.2], target: [0, 1.4, -1.5], fov: 48, rollDeg: 3 },
          { t: c1, position: [0.15, 1.55, 3.8], target: [0, 1.35, 0], fov: 42, rollDeg: -1 },
        ],
        envelopeMod: { source: 'sub', fovBoostDeg: 1.8, shakeAmp: 0.025 },
      },
      {
        id: 'rig_prism_bullet_orbit',
        name: '180-Deg Bullet-Time Cauchy Prism Orbit',
        mode: 'BULLET_TIME_ORBIT',
        position: [-3.1, 1.55, 0],
        target: [0, 1.35, 0],
        fov: 40,
        rollDeg: -3,
        orbitRadius: 3.15,
        orbitStartDeg: -85,
        orbitEndDeg: 95,
        orbitHeight: 1.58,
        envelopeMod: { source: 'pad', fovBoostDeg: 1.2, shakeAmp: 0.01 },
      },
      {
        id: 'rig_dish_vertigo',
        name: 'Microwave Relay Dish & Chronograph Vertigo',
        mode: 'VERTIGO_DOLLY_ZOOM',
        position: [1.35, 2.35, -4.6],
        target: [0.35, 1.92, -8.1],
        fov: 42,
        rollDeg: -2,
        vertigoSubjectWidthM: 2.8,
        vertigoStartDistM: 2.8,
        vertigoEndDistM: 6.4,
        envelopeMod: { source: 'snare', fovBoostDeg: 1.5, shakeAmp: 0.02 },
      },
    ],
    cameraCuts: [
      { id: 'cut_dive', start: 0, end: c1, rigId: 'rig_earth_dive', transition: 'HARD_CUT', beatSyncMode: 'narrative_hold', label: 'Skyline Dive' },
      { id: 'cut_orbit', start: c1, end: c2, rigId: 'rig_prism_bullet_orbit', transition: 'FLASH_CUT', beatSyncMode: 'narrative_hold', label: 'Bullet-Time Prism' },
      { id: 'cut_vertigo', start: c2, end: duration, rigId: 'rig_dish_vertigo', transition: 'WHIP_BLUR', beatSyncMode: 'narrative_hold', label: 'Relay Dish Vertigo' },
    ],
    nodes: [
      {
        id: 'earth_horizon',
        name: 'Curved Geodesic Corridor',
        kind: 'CURVED_PLANET_ARC',
        position: [0, -18.5, -6],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_granite',
        planetArc: { radiusM: 18.2, arcDeg: 64, startMarker: [-2.5, 0, 10], endMarker: [2.5, 0, -14] },
      },
      {
        id: 'chicago_towers',
        name: 'Willis Corridor Skyline',
        kind: 'EXTRUDED_SKYLINE',
        position: [-2.4, 0, 9.5],
        rotation: [0, 14, 0],
        scale: [1, 1, 1],
        materialId: 'mat_skyline',
        seed: 312,
        skyline: { blocks: 18, maxHeightM: 6.2, spreadM: 7.5 },
      },
      {
        id: 'allegheny_bore',
        name: 'Blasted Allegheny Rock Bore',
        kind: 'TERRAIN_HEIGHTFIELD',
        position: [0, 0, -1.5],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_granite',
        seed: 827,
        terrain: { widthM: 28, depthM: 36, reliefM: 6.4, boreTunnel: { radiusM: 2.35, axisZ: true } },
      },
      {
        id: 'glass_prism',
        name: 'Cauchy Dispersive Fiber Prism',
        kind: 'CRYSTAL_PRISM',
        position: [0, 1.35, 0],
        rotation: [14, 32, -8],
        scale: [1.15, 1.35, 1.15],
        materialId: 'mat_cauchy_prism',
      },
      {
        id: 'prism_shatter',
        name: 'Voronoi Glass Shards',
        kind: 'VORONOI_SHATTER_BODY',
        position: [0, 1.35, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_crimson_fiber',
        seed: 14809,
        shatter: { triggerSimTime: trigSim, shardCount: 44, impulse: 4.8 },
      },
      {
        id: 'air_laser_beam',
        name: 'Line-of-Sight Air Microwave Beam',
        kind: 'LASER_BEAM',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        materialId: 'mat_sky_laser',
        beam: { from: [0, 2.25, 14], to: [0, 2.15, -16], radiusM: 0.09, pulseHz: 14 },
      },
      {
        id: 'relay_dish',
        name: 'Parabolic Microwave Relay Tower',
        kind: 'LATHE_REVOLUTION',
        position: [0, 2.05, -8.5],
        rotation: [78, 0, 0],
        scale: [1.3, 1.3, 1.3],
        materialId: 'mat_titanium',
        lathe: {
          profile: [
            [0.04, 0.0],
            [0.42, 0.08],
            [0.88, 0.28],
            [1.18, 0.56],
            [1.24, 0.62],
          ],
          segments: 36,
        },
      },
      {
        id: 'titanium_chronograph',
        name: '4.18ms Brushed Titanium Chronograph',
        kind: 'CHRONOGRAPH_WATCH',
        position: [0.85, 1.72, -7.4],
        rotation: [-12, -26, 6],
        scale: [0.75, 0.75, 0.75],
        materialId: 'mat_titanium',
      },
      {
        id: 'hud_hook',
        name: 'Silent Hook Card',
        kind: 'HUD_CALLOUT',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        hud: {
          headline: 'GLASS IS 31% TOO SLOW',
          subline: 'CHICAGO TO WALL STREET // 1,180 KM',
          startSec: 0.05,
          endSec: c1,
          anchorYFrac: 0.18,
          silentReadSafe: true,
        },
      },
      {
        id: 'hud_payoff',
        name: 'Physics Payoff Hold Card',
        kind: 'HUD_CALLOUT',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        hud: {
          headline: 'SILICA SLOWS LIGHT TO 0.69C',
          subline: 'BULLET-TIME PRISM REFRACTION',
          startSec: c1 + 0.04,
          endSec: c2,
          anchorYFrac: 0.18,
          silentReadSafe: true,
        },
      },
      {
        id: 'hud_verdict',
        name: 'Microwave Verdict Card',
        kind: 'HUD_CALLOUT',
        position: [0, 0, 0],
        rotation: [0, 0, 0],
        scale: [1, 1, 1],
        hud: {
          headline: '4.18 MS SAVED IN AIR',
          subline: 'LINE-OF-SIGHT MICROWAVE RELAY',
          startSec: c2 + 0.04,
          endSec: duration - 0.05,
          anchorYFrac: 0.18,
          silentReadSafe: true,
        },
      },
    ],
    foleyCues: [
      { id: 'f_tick_1', kind: 'watch_escapement_tick', startSec: 0.08, gainDb: -4.5, pan: -0.2, space: 'tight_chronograph_booth' },
      { id: 'f_tick_2', kind: 'watch_escapement_tick', startSec: 0.42, gainDb: -5.0, pan: 0.2, space: 'tight_chronograph_booth' },
      { id: 'f_wind', kind: 'mountain_altitude_wind', startSec: 0.2, durationSec: c1, gainDb: -9.0, pan: 0, space: 'open_mountain_ridge' },
      { id: 'f_blast', kind: 'rock_dynamite_blast', startSec: Math.max(0.5, c1 * 0.58), gainDb: -2.0, pan: 0, space: 'blasted_rock_tunnel' },
      { id: 'f_crumble', kind: 'granite_tunnel_crumble', startSec: Math.max(0.7, c1 * 0.66), gainDb: -4.5, pan: -0.15, space: 'blasted_rock_tunnel' },
      { id: 'f_shatter', kind: 'glass_shatter_heavy', startSec: c1 + 0.06, gainDb: -1.2, pan: 0.08, space: 'blasted_rock_tunnel', followTimeWarp: true },
      { id: 'f_shards', kind: 'crystal_shards_settle', startSec: c1 + 0.48, gainDb: -5.5, pan: -0.18, space: 'vast_sanctuary', followTimeWarp: true },
      { id: 'f_arc', kind: 'high_voltage_arc', startSec: c1 + 0.15, durationSec: 1.4, gainDb: -5.0, pan: 0.12, space: 'open_mountain_ridge' },
      { id: 'f_whip', kind: 'cloth_whip_fast', startSec: Math.max(0.2, c2 - 0.06), gainDb: -3.5, pan: 0.25, space: 'open_mountain_ridge' },
      { id: 'f_servo', kind: 'microwave_dish_servo', startSec: c2 + 0.08, durationSec: 1.6, gainDb: -5.5, pan: -0.1, space: 'open_mountain_ridge' },
      { id: 'f_braam', kind: 'sub_braam_drop', startSec: c2 + 0.02, gainDb: -2.5, pan: 0, space: 'vast_sanctuary' },
    ],
    postFx: {
      bloomIntensity: 0.78,
      chromaticDispersion: 0.26,
      asciiEdgeMix: 0.34,
      beatGateAscii: true,
      shockwaveTimes: [c1 + 0.06],
      vignette: 0.34,
    },
  };

  assertValid(CinemaSceneDoc, doc, 'WallStreetLightspeedCinemaDoc');
  return doc;
}

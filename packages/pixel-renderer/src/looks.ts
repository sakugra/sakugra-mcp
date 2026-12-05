import { LookSpec, assertValid } from '@sakugra/contracts';

/** Default Sakugra look: baked key light from the upper left, outside outline. */
export const SAKUGRA_PIXEL: LookSpec = {
  id: 'sakugra_pixel',
  style: 'sakugra_pixel',
  shading_mode: 'baked',
  outline_mode: 'outside',
  light_dir: [-0.4082482904638631, 0.8164965809277261, 0.4082482904638631],
  ambient: 0.3,
  rim: 0,
  coverage_threshold: 0.5,
  crease_tau_px: 1.5,
  // trunk, limb, hand, face, weapon, scarf, hair, attire, prop
  class_weights: [1, 1.2, 2, 2, 2, 1.8, 1.4, 1.1, 1.5],
  cluster_filter: true,
  emission_bayer: 4,
};
assertValid(LookSpec, SAKUGRA_PIXEL, 'sakugra_pixel');

/**
 * The same figure as flat albedo: one ramp step per material, no baked light. Godot lights it
 * with `<anim>_n.png`. Silhouette, ink, strokes, normals and emission are those of SAKUGRA_PIXEL.
 */
export const SAKUGRA_PIXEL_RELIT: LookSpec = { ...SAKUGRA_PIXEL, id: 'sakugra_pixel_relit', shading_mode: 'relit_flat' };
assertValid(LookSpec, SAKUGRA_PIXEL_RELIT, 'sakugra_pixel_relit');

/** Woodcut: solid shadow, a hatched mid band and bare light; a harder side light and a lower ink threshold. */
export const CARVED_WOODCUT: LookSpec = {
  ...SAKUGRA_PIXEL,
  id: 'carved_woodcut',
  style: 'carved_woodcut',
  light_dir: [-0.5773502691896258, 0.5773502691896258, 0.5773502691896258],
  ambient: 0.12,
  crease_tau_px: 1.25,
};
assertValid(LookSpec, CARVED_WOODCUT, 'carved_woodcut');

/** Cel: two flat tones per material, a rim highlight on the far side, ink at every contact. */
export const CEL_INK: LookSpec = {
  ...SAKUGRA_PIXEL,
  id: 'cel_ink',
  style: 'cel_ink',
  ambient: 0.2,
  rim: 0.6,
  crease_tau_px: 1,
};
assertValid(LookSpec, CEL_INK, 'cel_ink');

/** Face woodcut: one hard side light, almost no fill, Bayer-stepped tone and Sobel ink. Used by the portrait entry. */
export const PORTRAIT_CHIAROSCURO: LookSpec = {
  ...SAKUGRA_PIXEL,
  id: 'portrait_chiaroscuro',
  style: 'portrait_chiaroscuro',
  light_dir: [-0.7427813527082074, 0.3713906763541037, 0.5570860145311556],
  ambient: 0.06,
  rim: 0.3,
  cluster_filter: false,
};
assertValid(LookSpec, PORTRAIT_CHIAROSCURO, 'portrait_chiaroscuro');

/** Doré woodcut engraving: normal-tangent contour hatching, DoG sharpening and Sobel crease ink. */
export const DORE_WOODCUT: LookSpec = {
  ...SAKUGRA_PIXEL,
  id: 'dore_woodcut',
  style: 'dore_woodcut',
  light_dir: [-0.6859943405700354, 0.5144957554275266, 0.5144957554275266],
  ambient: 0.08,
  rim: 0.28,
  crease_tau_px: 1.2,
  cluster_filter: false,
};
assertValid(LookSpec, DORE_WOODCUT, 'dore_woodcut');

/** Obra Dinn 2-tone clustered halftone woodblock stippling with stark rim & Sobel ink. */
export const OBRA_DINN: LookSpec = {
  ...SAKUGRA_PIXEL,
  id: 'obra_dinn',
  style: 'obra_dinn',
  light_dir: [-0.7071067811865475, 0.408248290463863, 0.5773502691896257],
  ambient: 0.04,
  rim: 0.42,
  crease_tau_px: 1.1,
  cluster_filter: false,
};
assertValid(LookSpec, OBRA_DINN, 'obra_dinn');

/** All registered looks, by id. */
export const LOOKS: Record<
  'sakugra_pixel' | 'sakugra_pixel_relit' | 'carved_woodcut' | 'cel_ink' | 'portrait_chiaroscuro' | 'dore_woodcut' | 'obra_dinn',
  LookSpec
> = {
  sakugra_pixel: SAKUGRA_PIXEL,
  sakugra_pixel_relit: SAKUGRA_PIXEL_RELIT,
  carved_woodcut: CARVED_WOODCUT,
  cel_ink: CEL_INK,
  portrait_chiaroscuro: PORTRAIT_CHIAROSCURO,
  dore_woodcut: DORE_WOODCUT,
  obra_dinn: OBRA_DINN,
};

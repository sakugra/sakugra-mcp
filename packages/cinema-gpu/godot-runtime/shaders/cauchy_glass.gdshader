shader_type spatial;
render_mode blend_mix, depth_draw_always, cull_disabled, specular_schlick_ggx;

uniform sampler2D screen_tex : hint_screen_texture, repeat_disable, filter_linear_mipmap;
uniform vec3 glass_tint : source_color = vec3(0.90, 0.97, 1.0);
uniform float ior : hint_range(1.05, 2.60) = 1.54;
uniform float cauchy_dispersion : hint_range(0.0, 0.25) = 0.055;
uniform float facet_rim_boost : hint_range(0.0, 4.0) = 1.65;

void fragment() {
	vec3 n = normalize(NORMAL);
	vec3 v = normalize(VIEW);
	float ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
	// Schlick Fresnel reflection + Cauchy 3-wavelength RGB Snell screen-space dispersion
	float f0 = pow((1.0 - ior) / (1.0 + ior), 2.0);
	float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 4.5);

	vec2 refr_dir = n.xy * (1.0 - 1.0 / ior) * 0.14;
	float r = textureLod(screen_tex, clamp(SCREEN_UV + refr_dir * (1.0 + cauchy_dispersion * 3.2), vec2(0.002), vec2(0.998)), 0.6).r;
	float g = textureLod(screen_tex, clamp(SCREEN_UV + refr_dir, vec2(0.002), vec2(0.998)), 0.6).g;
	float b = textureLod(screen_tex, clamp(SCREEN_UV + refr_dir * (1.0 - cauchy_dispersion * 3.2), vec2(0.002), vec2(0.998)), 0.6).b;

	// Spectral rainbow caustic edge flare along grazing crystal facets
	vec3 spectral_edge = vec3(1.0, 0.38, 0.52) * pow(1.0 - ndotv, 3.0) + vec3(0.22, 0.92, 1.0) * pow(1.0 - ndotv, 5.0);
	vec3 refracted = vec3(r, g, b) * glass_tint;

	ALBEDO = mix(refracted, glass_tint, fresnel * 0.55);
	EMISSION = refracted * 0.65 + spectral_edge * facet_rim_boost * fresnel;
	ROUGHNESS = 0.04;
	METALLIC = 0.08;
	SPECULAR = 0.95;
	ALPHA = clamp(0.76 + fresnel * 0.24, 0.0, 1.0);
}

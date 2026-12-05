shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_back, specular_schlick_ggx;

uniform vec3 base_albedo : source_color = vec3(0.78, 0.84, 0.92);
uniform float base_roughness : hint_range(0.02, 1.0) = 0.22;
uniform float base_metallic : hint_range(0.0, 1.0) = 0.95;
uniform float brush_anisotropy : hint_range(-1.0, 1.0) = 0.82;
uniform vec3 accent_emission : source_color = vec3(0.0, 0.0, 0.0);
uniform float emission_energy : hint_range(0.0, 16.0) = 0.0;

void fragment() {
	// Fine radial/linear brushed titanium micro-grooves
	float groove = sin(UV.x * 220.0 + UV.y * 18.0) * 0.5 + 0.5;
	float micro = sin(UV.y * 460.0) * 0.5 + 0.5;
	float grain = mix(groove, micro, 0.35);

	ALBEDO = base_albedo * (0.88 + 0.16 * grain);
	METALLIC = base_metallic;
	ROUGHNESS = clamp(base_roughness + (grain - 0.5) * 0.08, 0.04, 0.96);
	ANISOTROPY = brush_anisotropy;
	EMISSION = accent_emission * emission_energy * step(0.72, fract(UV.y * 12.0)) * step(0.45, fract(UV.x * 8.0));
}

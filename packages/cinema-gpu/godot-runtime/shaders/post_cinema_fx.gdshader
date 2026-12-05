shader_type canvas_item;

uniform float bloom_intensity : hint_range(0.0, 2.0) = 0.75;
uniform float chromatic_disp : hint_range(0.0, 1.0) = 0.25;
uniform float ascii_edge_mix : hint_range(0.0, 1.0) = 0.34;
uniform float beat_gate : hint_range(0.0, 1.0) = 0.0;
uniform float whip_blur : hint_range(0.0, 1.0) = 0.0;
uniform float flash_cut : hint_range(0.0, 1.0) = 0.0;
uniform float shockwave_age : hint_range(-1.0, 4.0) = -1.0;
uniform float vignette : hint_range(0.0, 1.0) = 0.32;
uniform vec2 viewport_px = vec2(1080.0, 1920.0);

float luma(vec3 c) {
	return dot(c, vec3(0.299, 0.587, 0.114));
}

float glyph_mask(vec2 local_uv, float slot) {
	// Crisp procedural 8x8 ASCII / '+' / '[+]' edge-directed strokes
	vec2 p = floor(local_uv * 8.0);
	if (slot > 3.5) {
		// '[+]' lock box on strong edges & beat peaks
		float border = step(6.5, max(abs(p.x - 3.5) * 2.0, abs(p.y - 3.5) * 2.0));
		float cross_line = step(abs(p.x - 3.5), 0.6) + step(abs(p.y - 3.5), 0.6);
		return clamp(border + cross_line, 0.0, 1.0);
	} else if (slot > 2.5) {
		// Vertical '|'
		return step(abs(p.x - 3.5), 0.75);
	} else if (slot > 1.5) {
		// Horizontal '-'
		return step(abs(p.y - 3.5), 0.75);
	} else if (slot > 0.5) {
		// Diagonal '/'
		return step(abs((p.x + p.y) - 7.0), 0.95);
	}
	return step(abs(p.x - 3.5), 0.8) * step(abs(p.y - 3.5), 0.8);
}

void fragment() {
	vec2 uv = UV;
	vec2 px = 1.0 / max(viewport_px, vec2(64.0));

	// 1. UV Shockwave refraction ring on shatter impacts
	if (shockwave_age >= 0.0 && shockwave_age < 0.85) {
		vec2 aspect_d = (uv - vec2(0.5)) * vec2(viewport_px.x / viewport_px.y, 1.0);
		float dist = length(aspect_d);
		float radius = shockwave_age * 1.15;
		float ring = exp(-pow((dist - radius) * 18.0, 2.0)) * (1.0 - shockwave_age / 0.85);
		uv += normalize(aspect_d + vec2(0.0001)) * ring * 0.024;
	}

	// 2. Directional whip / radial blur + optical chromatic dispersion
	vec2 center_vec = uv - vec2(0.5);
	float disp = (0.0012 + chromatic_disp * 0.0045 + whip_blur * 0.008) * length(center_vec);
	vec3 col = vec3(0.0);
	col.r = texture(TEXTURE, clamp(uv + center_vec * disp, vec2(0.001), vec2(0.999))).r;
	col.g = texture(TEXTURE, clamp(uv, vec2(0.001), vec2(0.999))).g;
	col.b = texture(TEXTURE, clamp(uv - center_vec * disp, vec2(0.001), vec2(0.999))).b;

	if (whip_blur > 0.02) {
		vec3 blur_acc = col;
		for (int s = 1; s <= 4; s++) {
			float w = float(s) * whip_blur * 0.006;
			blur_acc += texture(TEXTURE, clamp(uv - vec2(w, w * 0.25), vec2(0.001), vec2(0.999))).rgb;
		}
		col = blur_acc / 5.0;
	}

	// 3. Anamorphic horizontal lens flare bloom on bright highlights
	vec3 anamorphic = vec3(0.0);
	for (int k = -3; k <= 3; k++) {
		if (k == 0) {
			continue;
		}
		vec3 sc = texture(TEXTURE, clamp(uv + vec2(float(k) * px.x * 9.0, 0.0), vec2(0.001), vec2(0.999))).rgb;
		float hi = max(0.0, luma(sc) - 0.62);
		anamorphic += sc * hi;
	}
	col += anamorphic * bloom_intensity * 0.26;

	// 4. Edge-gated + beat-gated Sobel-ASCII (keeps dark space pure obsidian for compact VBV H.264!)
	float cell_size = 10.0;
	vec2 cell_idx = floor(uv * viewport_px / cell_size);
	vec2 cell_uv = (cell_idx + 0.5) * cell_size / viewport_px;
	vec2 local_uv = fract(uv * viewport_px / cell_size);

	float l_tl = luma(texture(TEXTURE, clamp(cell_uv + vec2(-px.x, -px.y) * 2.0, vec2(0.001), vec2(0.999))).rgb);
	float l_tr = luma(texture(TEXTURE, clamp(cell_uv + vec2(px.x, -px.y) * 2.0, vec2(0.001), vec2(0.999))).rgb);
	float l_bl = luma(texture(TEXTURE, clamp(cell_uv + vec2(-px.x, px.y) * 2.0, vec2(0.001), vec2(0.999))).rgb);
	float l_br = luma(texture(TEXTURE, clamp(cell_uv + vec2(px.x, px.y) * 2.0, vec2(0.001), vec2(0.999))).rgb);
	float gx = (l_tr + l_br) - (l_tl + l_bl);
	float gy = (l_bl + l_br) - (l_tl + l_tr);
	float edge_mag = length(vec2(gx, gy));
	float base_luma = luma(col);

	// Gate strictly off in low-luma featureless sky/space so zero noisy dither inflates bitrate!
	float edge_gate = smoothstep(0.14, 0.42, edge_mag) * smoothstep(0.06, 0.20, base_luma + edge_mag);
	float active_ascii = ascii_edge_mix * edge_gate * (0.45 + 0.55 * beat_gate);
	if (active_ascii > 0.01) {
		float slot = 0.0;
		if (edge_mag > 0.52 && beat_gate > 0.35) {
			slot = 4.0;
		} else if (abs(gx) > abs(gy) * 1.45) {
			slot = 3.0;
		} else if (abs(gy) > abs(gx) * 1.45) {
			slot = 2.0;
		} else {
			slot = 1.0;
		}
		float gm = glyph_mask(local_uv, slot);
		vec3 glyph_col = mix(col * 0.35, vec3(0.72, 0.96, 1.0), gm);
		col = mix(col, glyph_col, active_ascii);
	}

	// 5. Flash-cut negative pulse + clean radial vignette
	if (flash_cut > 0.01) {
		vec3 inv = vec3(1.0) - col;
		col = mix(col, inv, flash_cut * 0.72);
	}
	float vig = 1.0 - vignette * dot(center_vec, center_vec) * 1.45;
	col *= clamp(vig, 0.25, 1.0);

	COLOR = vec4(col, 1.0);
}

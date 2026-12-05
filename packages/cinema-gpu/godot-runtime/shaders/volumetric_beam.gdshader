shader_type spatial;
render_mode unshaded, blend_add, cull_front, depth_test_disabled;

uniform vec3 beam_from = vec3(0.0, 2.25, 14.0);
uniform vec3 beam_to = vec3(0.0, 2.15, -16.0);
uniform float beam_radius = 0.09;
uniform vec3 beam_color : source_color = vec3(0.22, 0.95, 1.0);
uniform float beam_energy = 14.0;
uniform float sim_time = 0.0;
uniform float pulse_hz = 14.0;

varying vec3 v_world_pos;

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

float sd_capsule(vec3 p, vec3 a, vec3 b, float r) {
	vec3 pa = p - a;
	vec3 ba = b - a;
	float h = clamp(dot(pa, ba) / max(0.0001, dot(ba, ba)), 0.0, 1.0);
	return length(pa - ba * h) - r;
}

float dust_noise(vec3 p) {
	return 0.5 + 0.5 * sin(p.x * 2.3 + sim_time * 1.4) * cos(p.y * 3.1 - p.z * 1.7 + sim_time * 0.9);
}

void fragment() {
	vec3 ro = CAMERA_POSITION_WORLD;
	vec3 rd = normalize(v_world_pos - ro);
	float max_t = min(48.0, length(v_world_pos - ro));

	// Beam-distance step clamping law (v3 post-mortem):
	// Never take huge terrain steps past a thin sky laser capsule!
	vec3 beam_dir = normalize(beam_to - beam_from);
	float coaxial_damp = 1.0 - 0.72 * pow(abs(dot(rd, beam_dir)), 2.0);
	float t = 0.05;
	vec3 accum = vec3(0.0);
	for (int i = 0; i < 44; i++) {
		if (t >= max_t) {
			break;
		}
		vec3 p = ro + rd * t;
		float d_beam = sd_capsule(p, beam_from, beam_to, beam_radius);
		float core = exp(-max(0.0, d_beam) * 44.0);
		float halo = exp(-max(0.0, d_beam) * 12.5);
		float packet = 0.72 + 0.28 * sin(p.z * 2.2 - sim_time * pulse_hz * 6.28318);
		float dust = 0.65 + 0.35 * dust_noise(p);
		float step_d = max(0.04, min((abs(d_beam) + beam_radius) * 0.55, 0.36));
		accum += beam_color * (core * 1.45 + halo * 0.14 * dust) * packet * step_d * 0.24 * coaxial_damp;
		t += step_d;
	}

	ALBEDO = clamp(accum * min(beam_energy, 3.6), vec3(0.0), vec3(2.6));
	ALPHA = 1.0;
}

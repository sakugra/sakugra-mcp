extends Node
## Strict-typed 3-Pass Godot 4.7.2 Forward+ Vulkan Movie-Maker Runner (`cinema_runner.gd`).
##
## Pass 1 (`SubViewport`): 3D Forward+ ACES PBR world + Cauchy dispersive glass + beam-clamped volumetric laser + Voronoi shatter.
## Pass 2 (`TextureRect` + `post_cinema_fx.gdshader`): Anamorphic bloom, whip blur, shockwaves & edge/beat-gated Sobel-ASCII.
## Pass 3 (`CanvasLayer` layer=10): Unblurred razor-sharp outlined kinetic typography over feathered obsidian readability bands.

const CauchyShader := preload("res://shaders/cauchy_glass.gdshader")
const BrushedMetalShader := preload("res://shaders/brushed_metal.gdshader")
const VolumetricBeamShader := preload("res://shaders/volumetric_beam.gdshader")
const PostCinemaShader := preload("res://shaders/post_cinema_fx.gdshader")

var job_doc: Dictionary = {}
var camera_frames: Array = []
var total_frames: int = 0
var frame_idx: int = 0
var vp_size: Vector2i = Vector2i(1080, 1920)

var sub_vp: SubViewport
var world_root: Node3D
var cam3d: Camera3D
var post_mat: ShaderMaterial
var hud_cards: Array = []
var shatter_groups: Array = []
var beam_materials: Array = []
var chrono_hands: Array = []
var prism_nodes: Array = []


func _ready() -> void:
	# Keep Movie-Maker window completely off-screen & non-focus-stealing while preserving real Vulkan Forward+ rendering!
	DisplayServer.window_set_position(Vector2i(-4000, -4000))

	var job_path: String = _parse_job_arg()
	if job_path == "" or not FileAccess.file_exists(job_path):
		push_error("cinema_runner: missing --job <path.json>")
		get_tree().quit(2)
		return

	var parsed: Variant = JSON.parse_string(FileAccess.get_file_as_string(job_path))
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("cinema_runner: invalid JSON in %s" % job_path)
		get_tree().quit(2)
		return

	var payload: Dictionary = parsed
	job_doc = payload.get("doc", {})
	camera_frames = payload.get("cameraFrames", [])
	var req_w: int = int(payload.get("width", get_viewport().size.x))
	var req_h: int = int(payload.get("height", get_viewport().size.y))
	vp_size = Vector2i(maxi(64, req_w), maxi(64, req_h))
	var root: Window = get_tree().root
	root.content_scale_mode = Window.CONTENT_SCALE_MODE_VIEWPORT
	root.content_scale_aspect = Window.CONTENT_SCALE_ASPECT_IGNORE
	root.content_scale_size = vp_size
	root.size = vp_size
	if not _viewport_matches():
		return
	total_frames = camera_frames.size()
	if total_frames <= 0:
		push_error("cinema_runner: cameraFrames is empty")
		get_tree().quit(2)
		return

	_build_three_pass_pipeline()
	_apply_frame(0)


## Root viewport texture is what Movie Maker captures; Window.size is the OS window KWin may clamp.
func _viewport_matches() -> bool:
	var rs: Vector2i = Vector2i(get_viewport().get_texture().get_size())
	if rs != vp_size:
		printerr("cinema_runner: root viewport %s != job %s (window %s)" % [rs, vp_size, DisplayServer.window_get_size()])
		get_tree().quit(2)
		return false
	return true


func _material_spec(mid: String) -> Dictionary:
	for m_var: Variant in job_doc.get("materials", []):
		var m: Dictionary = m_var
		if str(m.get("id", "")) == mid:
			return m
	return {}


func _parse_job_arg() -> String:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	for i: int in args.size():
		if args[i] == "--job" and i + 1 < args.size():
			return args[i + 1]
	return ""


func _hex_color(hex_str: String, alpha: float = 1.0) -> Color:
	var clean: String = hex_str.trim_prefix("#")
	if clean.length() != 6:
		return Color(0.85, 0.90, 0.96, alpha)
	return Color.html("#" + clean + ("%02x" % clampi( int(round(alpha * 255.0)), 0, 255 )))


func _vec3_from_arr(arr: Array, def_val: Vector3 = Vector3.ZERO) -> Vector3:
	if arr.size() < 3:
		return def_val
	return Vector3(float(arr[0]), float(arr[1]), float(arr[2]))


func _build_materials_map() -> Dictionary:
	var out: Dictionary = {}
	var mats: Array = job_doc.get("materials", [])
	for m_var: Variant in mats:
		var m: Dictionary = m_var
		var mid: String = str(m.get("id", "default"))
		var kind: String = str(m.get("kind", "PBR_STANDARD"))
		var albedo: Color = _hex_color(str(m.get("albedoHex", "ccd6e6")))
		if kind == "DISPERSIVE_GLASS":
			var sm: ShaderMaterial = ShaderMaterial.new()
			sm.shader = CauchyShader
			sm.set_shader_parameter("glass_tint", Vector3(albedo.r, albedo.g, albedo.b))
			sm.set_shader_parameter("ior", float(m.get("ior", 1.54)))
			sm.set_shader_parameter("cauchy_dispersion", float(m.get("cauchyDispersion", 0.055)))
			out[mid] = sm
		elif kind == "PBR_BRUSHED_METAL":
			var bm: ShaderMaterial = ShaderMaterial.new()
			bm.shader = BrushedMetalShader
			bm.set_shader_parameter("base_albedo", Vector3(albedo.r, albedo.g, albedo.b))
			bm.set_shader_parameter("base_roughness", float(m.get("roughness", 0.22)))
			bm.set_shader_parameter("base_metallic", float(m.get("metallic", 0.95)))
			bm.set_shader_parameter("brush_anisotropy", float(m.get("anisotropy", 0.82)))
			if m.has("emissionHex") and m["emissionHex"] != null:
				var em_c: Color = _hex_color(str(m["emissionHex"]))
				bm.set_shader_parameter("accent_emission", Vector3(em_c.r, em_c.g, em_c.b))
				bm.set_shader_parameter("emission_energy", float(m.get("emissionEnergy", 1.2)))
			out[mid] = bm
		else:
			var std: StandardMaterial3D = StandardMaterial3D.new()
			std.albedo_color = albedo
			std.roughness = float(m.get("roughness", 0.55))
			std.metallic = float(m.get("metallic", 0.15))
			if kind == "EMISSIVE_NEON" or (m.has("emissionHex") and m["emissionHex"] != null):
				var ec: Color = _hex_color(str(m.get("emissionHex", m.get("albedoHex", "ff3856"))))
				std.emission_enabled = true
				std.emission = ec
				std.emission_energy_multiplier = float(m.get("emissionEnergy", 6.0))
			out[mid] = std
	return out


func _build_terrain_mesh(t_spec: Dictionary, seed_val: int) -> ArrayMesh:
	var width_m: float = float(t_spec.get("widthM", 28.0))
	var depth_m: float = float(t_spec.get("depthM", 36.0))
	var relief_m: float = float(t_spec.get("reliefM", 6.0))
	var has_bore: bool = t_spec.has("boreTunnel") and t_spec["boreTunnel"] != null
	var bore_r: float = 2.35
	var axis_z: bool = true
	if has_bore:
		var bt: Dictionary = t_spec["boreTunnel"]
		bore_r = float(bt.get("radiusM", 2.35))
		axis_z = bool(bt.get("axisZ", true))

	var gx: int = 44
	var gz: int = 44
	var st: SurfaceTool = SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)

	var s_off: float = float(seed_val) * 0.137
	for iz: int in gz:
		for ix: int in gx:
			var quad_uvs: Array = [
				Vector2(float(ix) / float(gx), float(iz) / float(gz)),
				Vector2(float(ix + 1) / float(gx), float(iz) / float(gz)),
				Vector2(float(ix) / float(gx), float(iz + 1) / float(gz)),
				Vector2(float(ix + 1) / float(gx), float(iz + 1) / float(gz)),
			]
			var pts: Array = []
			for q_var: Variant in quad_uvs:
				var q: Vector2 = q_var
				var wx: float = (q.x - 0.5) * width_m
				var wz: float = (q.y - 0.5) * depth_m
				var n1: float = 1.0 - absf(sin(wx * 0.21 + s_off) * cos(wz * 0.17 - s_off * 0.7))
				var n2: float = 1.0 - absf(sin(wx * 0.53 - wz * 0.39 + s_off * 1.9))
				var wy: float = (n1 * n1 * 0.68 + n2 * 0.32) * (0.45 + 0.75 * exp(-(wx * wx) / 90.0)) * relief_m
				if has_bore:
					var perp: float = absf(wx) if axis_z else absf(wz)
					if perp < bore_r * 1.45:
						var cut_t: float = maxf(0.0, 1.0 - perp / (bore_r * 1.45))
						wy = wy * (1.0 - cut_t * 0.88) - cut_t * 0.35
				pts.append(Vector3(wx, wy, wz))
			var p0: Vector3 = pts[0]
			var p1: Vector3 = pts[1]
			var p2: Vector3 = pts[2]
			var p3: Vector3 = pts[3]
			var uv0: Vector2 = quad_uvs[0] * 8.0
			var uv1: Vector2 = quad_uvs[1] * 8.0
			var uv2: Vector2 = quad_uvs[2] * 8.0
			var uv3: Vector2 = quad_uvs[3] * 8.0
			st.set_uv(uv0); st.add_vertex(p0)
			st.set_uv(uv1); st.add_vertex(p1)
			st.set_uv(uv2); st.add_vertex(p2)
			st.set_uv(uv1); st.add_vertex(p1)
			st.set_uv(uv3); st.add_vertex(p3)
			st.set_uv(uv2); st.add_vertex(p2)

	st.generate_normals()
	st.generate_tangents()
	return st.commit()


func _build_lathe_mesh(profile: Array, segments: int) -> ArrayMesh:
	var cols: int = maxi(8, segments)
	var st: SurfaceTool = SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for r: int in range(profile.size() - 1):
		var p_a: Array = profile[r]
		var p_b: Array = profile[r + 1]
		var r0: float = float(p_a[0])
		var y0: float = float(p_a[1])
		var r1: float = float(p_b[0])
		var y1: float = float(p_b[1])
		for c: int in cols:
			var u0: float = float(c) / float(cols)
			var u1: float = float(c + 1) / float(cols)
			var a0: float = u0 * TAU
			var a1: float = u1 * TAU
			var v00: Vector3 = Vector3(r0 * cos(a0), y0, r0 * sin(a0))
			var v10: Vector3 = Vector3(r0 * cos(a1), y0, r0 * sin(a1))
			var v01: Vector3 = Vector3(r1 * cos(a0), y1, r1 * sin(a0))
			var v11: Vector3 = Vector3(r1 * cos(a1), y1, r1 * sin(a1))
			st.set_uv(Vector2(u0, float(r) / float(profile.size() - 1))); st.add_vertex(v00)
			st.set_uv(Vector2(u1, float(r) / float(profile.size() - 1))); st.add_vertex(v10)
			st.set_uv(Vector2(u0, float(r + 1) / float(profile.size() - 1))); st.add_vertex(v01)
			st.set_uv(Vector2(u1, float(r) / float(profile.size() - 1))); st.add_vertex(v10)
			st.set_uv(Vector2(u1, float(r + 1) / float(profile.size() - 1))); st.add_vertex(v11)
			st.set_uv(Vector2(u0, float(r + 1) / float(profile.size() - 1))); st.add_vertex(v01)
	st.generate_normals()
	st.generate_tangents()
	return st.commit()


func _hash_float(seed_val: int, idx: int) -> float:
	var v: int = ((seed_val * 1664525) + (idx * 1013904223)) & 0x7fffffff
	return float(v) / float(0x7fffffff)


func _build_three_pass_pipeline() -> void:
	# ---------------- PASS 1: SubViewport 3D Forward+ World ----------------
	sub_vp = SubViewport.new()
	sub_vp.name = "Pass1World3D"
	sub_vp.size = vp_size
	sub_vp.own_world_3d = true
	sub_vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	sub_vp.msaa_3d = Viewport.MSAA_2X
	add_child(sub_vp)

	world_root = Node3D.new()
	world_root.name = "WorldRoot"
	sub_vp.add_child(world_root)

	var env: Environment = Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.018, 0.024, 0.042, 1.0)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.14, 0.20, 0.34, 1.0)
	env.ambient_light_energy = 0.85
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.glow_enabled = true
	env.glow_intensity = 0.55
	env.glow_bloom = 0.14
	env.volumetric_fog_enabled = true
	env.volumetric_fog_density = 0.0038
	env.volumetric_fog_albedo = Color(0.14, 0.26, 0.44, 1.0)
	var world_env: WorldEnvironment = WorldEnvironment.new()
	world_env.environment = env
	world_root.add_child(world_env)

	var key_sun: DirectionalLight3D = DirectionalLight3D.new()
	key_sun.light_color = Color(0.95, 0.97, 1.0)
	key_sun.light_energy = 2.4
	key_sun.shadow_enabled = true
	key_sun.rotation_degrees = Vector3(-42.0, 34.0, 0.0)
	world_root.add_child(key_sun)

	var cyan_rim: DirectionalLight3D = DirectionalLight3D.new()
	cyan_rim.light_color = Color(0.22, 0.88, 1.0)
	cyan_rim.light_energy = 1.25
	cyan_rim.rotation_degrees = Vector3(-18.0, -142.0, 0.0)
	world_root.add_child(cyan_rim)

	cam3d = Camera3D.new()
	cam3d.current = true
	if vp_size.y > vp_size.x:
		cam3d.keep_aspect = Camera3D.KEEP_WIDTH
	var cam_attrs: CameraAttributesPractical = CameraAttributesPractical.new()
	cam_attrs.dof_blur_far_enabled = true
	cam_attrs.dof_blur_far_distance = 18.0
	cam_attrs.dof_blur_far_transition = 12.0
	cam_attrs.dof_blur_amount = 0.06
	cam3d.attributes = cam_attrs
	world_root.add_child(cam3d)

	var mat_map: Dictionary = _build_materials_map()
	var nodes: Array = job_doc.get("nodes", [])
	for n_var: Variant in nodes:
		var n: Dictionary = n_var
		var kind: String = str(n.get("kind", ""))
		if kind == "HUD_CALLOUT":
			if n.has("hud") and n["hud"] != null:
				hud_cards.append(n["hud"])
			continue

		var pos: Vector3 = _vec3_from_arr(n.get("position", [0, 0, 0]))
		var rot_deg: Vector3 = _vec3_from_arr(n.get("rotation", [0, 0, 0]))
		var scl: Vector3 = _vec3_from_arr(n.get("scale", [1, 1, 1]), Vector3.ONE)
		var mat_id: String = str(n.get("materialId", ""))
		var assigned_mat: Material = mat_map.get(mat_id, null)
		var seed_val: int = int(n.get("seed", 827))

		if kind == "TERRAIN_HEIGHTFIELD":
			var mi: MeshInstance3D = MeshInstance3D.new()
			var t_spec: Dictionary = n.get("terrain", {"widthM": 28.0, "depthM": 36.0, "reliefM": 6.0})
			mi.mesh = _build_terrain_mesh(t_spec, seed_val)
			mi.position = pos
			mi.rotation_degrees = rot_deg
			mi.scale = scl
			if assigned_mat != null:
				mi.material_override = assigned_mat
			world_root.add_child(mi)
		elif kind == "CURVED_PLANET_ARC":
			var p_spec: Dictionary = n.get("planetArc", {})
			var p_rad: float = float(p_spec.get("radiusM", 18.0))
			var sphere_mi: MeshInstance3D = MeshInstance3D.new()
			var smesh: SphereMesh = SphereMesh.new()
			smesh.radius = p_rad
			smesh.height = p_rad * 2.0
			smesh.radial_segments = 48
			smesh.rings = 24
			sphere_mi.mesh = smesh
			sphere_mi.position = pos
			if assigned_mat != null:
				sphere_mi.material_override = assigned_mat
			world_root.add_child(sphere_mi)
		elif kind == "EXTRUDED_SKYLINE":
			var sky_holder: Node3D = Node3D.new()
			sky_holder.position = pos
			sky_holder.rotation_degrees = rot_deg
			sky_holder.scale = scl
			var s_spec: Dictionary = n.get("skyline", {})
			var blocks: int = int(s_spec.get("blocks", 16))
			var max_h: float = float(s_spec.get("maxHeightM", 6.0))
			var spread: float = float(s_spec.get("spreadM", 7.0))
			for bi: int in blocks:
				var tower: MeshInstance3D = MeshInstance3D.new()
				var bmesh: BoxMesh = BoxMesh.new()
				var th: float = 0.9 + _hash_float(seed_val, bi * 5 + 1) * max_h
				var tw: float = 0.32 + _hash_float(seed_val, bi * 5 + 2) * 0.55
				var td: float = 0.32 + _hash_float(seed_val, bi * 5 + 3) * 0.55
				bmesh.size = Vector3(tw, th, td)
				tower.mesh = bmesh
				tower.position = Vector3(
					(_hash_float(seed_val, bi * 5 + 4) - 0.5) * spread,
					th * 0.5,
					(_hash_float(seed_val, bi * 5 + 5) - 0.5) * spread
				)
				if assigned_mat != null:
					tower.material_override = assigned_mat
				sky_holder.add_child(tower)
			world_root.add_child(sky_holder)
		elif kind == "LATHE_REVOLUTION":
			var l_spec: Dictionary = n.get("lathe", {})
			var prof: Array = l_spec.get("profile", [[0.05, 0.0], [1.0, 0.45]])
			var segs: int = int(l_spec.get("segments", 32))
			var dish_holder: Node3D = Node3D.new()
			dish_holder.position = pos
			dish_holder.rotation_degrees = rot_deg
			dish_holder.scale = scl
			var dish_mi: MeshInstance3D = MeshInstance3D.new()
			dish_mi.mesh = _build_lathe_mesh(prof, segs)
			if assigned_mat != null:
				dish_mi.material_override = assigned_mat
			dish_holder.add_child(dish_mi)
			# Feedhorn mast at dish focal point
			var horn: MeshInstance3D = MeshInstance3D.new()
			var cyl: CylinderMesh = CylinderMesh.new()
			cyl.top_radius = 0.04
			cyl.bottom_radius = 0.06
			cyl.height = 0.85
			horn.mesh = cyl
			horn.position = Vector3(0.0, 0.42, 0.0)
			if assigned_mat != null:
				horn.material_override = assigned_mat
			dish_holder.add_child(horn)
			world_root.add_child(dish_holder)
		elif kind == "CHRONOGRAPH_WATCH":
			var watch_holder: Node3D = Node3D.new()
			watch_holder.position = pos
			watch_holder.rotation_degrees = rot_deg
			watch_holder.scale = scl
			var bezel: MeshInstance3D = MeshInstance3D.new()
			var torus: TorusMesh = TorusMesh.new()
			torus.inner_radius = 0.62
			torus.outer_radius = 0.78
			bezel.mesh = torus
			bezel.rotation_degrees = Vector3(90.0, 0.0, 0.0)
			if assigned_mat != null:
				bezel.material_override = assigned_mat
			watch_holder.add_child(bezel)

			var dial: MeshInstance3D = MeshInstance3D.new()
			var dial_cyl: CylinderMesh = CylinderMesh.new()
			dial_cyl.top_radius = 0.64
			dial_cyl.bottom_radius = 0.64
			dial_cyl.height = 0.08
			dial.mesh = dial_cyl
			dial.rotation_degrees = Vector3(90.0, 0.0, 0.0)
			var dial_mat: StandardMaterial3D = StandardMaterial3D.new()
			dial_mat.albedo_color = Color(0.05, 0.07, 0.11)
			dial_mat.roughness = 0.25
			dial_mat.metallic = 0.65
			dial.material_override = dial_mat
			watch_holder.add_child(dial)

			var hand_pivot: Node3D = Node3D.new()
			hand_pivot.position = Vector3(0.0, 0.0, 0.06)
			var hand_mi: MeshInstance3D = MeshInstance3D.new()
			var hand_box: BoxMesh = BoxMesh.new()
			hand_box.size = Vector3(0.04, 0.52, 0.02)
			hand_mi.mesh = hand_box
			hand_mi.position = Vector3(0.0, 0.22, 0.0)
			var hand_mat: StandardMaterial3D = StandardMaterial3D.new()
			hand_mat.albedo_color = Color(0.22, 0.95, 1.0)
			hand_mat.emission_enabled = true
			hand_mat.emission = Color(0.22, 0.95, 1.0)
			hand_mat.emission_energy_multiplier = 4.5
			hand_mi.material_override = hand_mat
			hand_pivot.add_child(hand_mi)
			watch_holder.add_child(hand_pivot)
			chrono_hands.append(hand_pivot)
			world_root.add_child(watch_holder)
		elif kind == "CRYSTAL_PRISM":
			var prism_mi: MeshInstance3D = MeshInstance3D.new()
			var pmesh: CylinderMesh = CylinderMesh.new()
			pmesh.radial_segments = 6
			pmesh.top_radius = 0.52
			pmesh.bottom_radius = 0.62
			pmesh.height = 1.25
			prism_mi.mesh = pmesh
			prism_mi.position = pos
			prism_mi.rotation_degrees = rot_deg
			prism_mi.scale = scl
			if assigned_mat != null:
				prism_mi.material_override = assigned_mat
			world_root.add_child(prism_mi)
			prism_nodes.append(prism_mi)
		elif kind == "VORONOI_SHATTER_BODY":
			var sh_spec: Dictionary = n.get("shatter", {})
			var shard_count: int = int(sh_spec.get("shardCount", 36))
			var trig_sim: float = float(sh_spec.get("triggerSimTime", 3.0))
			var impulse: float = float(sh_spec.get("impulse", 4.5))
			var group_node: Node3D = Node3D.new()
			group_node.position = pos
			var shard_entries: Array = []
			for si: int in shard_count:
				var smi: MeshInstance3D = MeshInstance3D.new()
				var prism_shard: PrismMesh = PrismMesh.new()
				var sx: float = 0.08 + _hash_float(seed_val, si * 7 + 1) * 0.14
				var sy: float = 0.07 + _hash_float(seed_val, si * 7 + 2) * 0.16
				var sz: float = 0.08 + _hash_float(seed_val, si * 7 + 3) * 0.13
				prism_shard.size = Vector3(sx, sy, sz)
				smi.mesh = prism_shard
				if assigned_mat != null:
					smi.material_override = assigned_mat
				group_node.add_child(smi)

				var th: float = _hash_float(seed_val, si * 7 + 4) * TAU
				var ph: float = (_hash_float(seed_val, si * 7 + 5) - 0.35) * PI * 0.85
				var spd: float = (0.38 + _hash_float(seed_val, si * 7 + 6) * 0.88) * impulse
				var vel: Vector3 = Vector3(cos(ph) * cos(th) * spd, sin(ph) * spd + 1.15, cos(ph) * sin(th) * spd)
				var rest_off: Vector3 = Vector3(
					(_hash_float(seed_val, si * 7 + 7) - 0.5) * 0.28,
					(_hash_float(seed_val, si * 7 + 8) - 0.5) * 0.42,
					(_hash_float(seed_val, si * 7 + 9) - 0.5) * 0.28
				)
				var spin: Vector3 = Vector3(
					(_hash_float(seed_val, si * 7 + 10) - 0.5) * 420.0,
					(_hash_float(seed_val, si * 7 + 11) - 0.5) * 540.0,
					(_hash_float(seed_val, si * 7 + 12) - 0.5) * 380.0
				)
				shard_entries.append({"node": smi, "vel": vel, "rest": rest_off, "spin": spin})
			world_root.add_child(group_node)
			shatter_groups.append({
				"holder": group_node,
				"triggerSimTime": trig_sim,
				"shards": shard_entries,
			})
		elif kind == "LASER_BEAM":
			var b_spec: Dictionary = n.get("beam", {})
			var b_from: Vector3 = _vec3_from_arr(b_spec.get("from", [0, 2.2, 12]))
			var b_to: Vector3 = _vec3_from_arr(b_spec.get("to", [0, 2.2, -12]))
			var b_rad: float = float(b_spec.get("radiusM", 0.09))
			var b_pulse: float = float(b_spec.get("pulseHz", 14.0))
			var beam_box: MeshInstance3D = MeshInstance3D.new()
			var bounds: BoxMesh = BoxMesh.new()
			var mid: Vector3 = (b_from + b_to) * 0.5
			var span: Vector3 = (b_to - b_from).abs() + Vector3(8.0, 8.0, 8.0)
			bounds.size = span
			beam_box.mesh = bounds
			beam_box.position = mid
			var vmat: ShaderMaterial = ShaderMaterial.new()
			vmat.shader = VolumetricBeamShader
			vmat.set_shader_parameter("beam_from", b_from)
			vmat.set_shader_parameter("beam_to", b_to)
			vmat.set_shader_parameter("beam_radius", b_rad)
			vmat.set_shader_parameter("pulse_hz", b_pulse)
			# Authored emission drives the beam; unauthored falls back to the shader defaults.
			var b_mat: Dictionary = _material_spec(mat_id)
			var b_energy: float = 14.0
			if b_mat.get("emissionEnergy") != null:
				b_energy = float(b_mat["emissionEnergy"])
			var b_color: Color = Color(0.22, 0.95, 1.0)
			if b_mat.get("emissionHex") != null:
				b_color = _hex_color(str(b_mat["emissionHex"]))
			vmat.set_shader_parameter("beam_energy", b_energy)
			vmat.set_shader_parameter("beam_color", b_color)
			print("cinema_runner: beam %s energy=%.3f color=%s" % [str(n.get("id", "")), b_energy, b_color.to_html(false)])
			beam_box.material_override = vmat
			beam_materials.append(vmat)
			world_root.add_child(beam_box)
		elif kind == "SAKUGRA_CAST_GLB":
			var c_spec: Dictionary = n.get("castGlb", {})
			var glb_path: String = str(c_spec.get("glbRelPath", ""))
			if glb_path != "" and FileAccess.file_exists(glb_path):
				var doc_gltf: GLTFDocument = GLTFDocument.new()
				var state_gltf: GLTFState = GLTFState.new()
				if doc_gltf.append_from_file(glb_path, state_gltf) == OK:
					var scene_node: Node = doc_gltf.generate_scene(state_gltf)
					if scene_node is Node3D:
						var cast_3d: Node3D = scene_node as Node3D
						cast_3d.position = pos
						cast_3d.rotation_degrees = rot_deg
						cast_3d.scale = scl
						world_root.add_child(cast_3d)

	# ---------------- PASS 2: Full-Res Post-FX Shader ----------------
	var post_layer: CanvasLayer = CanvasLayer.new()
	post_layer.layer = 1
	add_child(post_layer)

	var tex_rect: TextureRect = TextureRect.new()
	tex_rect.position = Vector2.ZERO
	tex_rect.size = Vector2(float(vp_size.x), float(vp_size.y))
	tex_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	tex_rect.stretch_mode = TextureRect.STRETCH_SCALE
	tex_rect.texture = sub_vp.get_texture()

	post_mat = ShaderMaterial.new()
	post_mat.shader = PostCinemaShader
	var pfx: Dictionary = job_doc.get("postFx", {})
	post_mat.set_shader_parameter("bloom_intensity", float(pfx.get("bloomIntensity", 0.75)))
	post_mat.set_shader_parameter("chromatic_disp", float(pfx.get("chromaticDispersion", 0.25)))
	post_mat.set_shader_parameter("ascii_edge_mix", float(pfx.get("asciiEdgeMix", 0.34)))
	post_mat.set_shader_parameter("vignette", float(pfx.get("vignette", 0.32)))
	post_mat.set_shader_parameter("viewport_px", Vector2(float(vp_size.x), float(vp_size.y)))
	tex_rect.material = post_mat
	post_layer.add_child(tex_rect)

	# ---------------- PASS 3: Unblurred Top CanvasLayer HUD ----------------
	var hud_layer: CanvasLayer = CanvasLayer.new()
	hud_layer.layer = 10
	add_child(hud_layer)

	var scale_k: float = clampf(float(vp_size.x) / 1080.0, 0.30, 2.0)
	var built_huds: Array = []
	for h_var: Variant in hud_cards:
		var hc: Dictionary = h_var
		var anchor_y: float = float(hc.get("anchorYFrac", 0.18))
		var band_h: float = roundf(148.0 * scale_k)
		var band_y: float = roundf(float(vp_size.y) * anchor_y - band_h * 0.5)

		var band: ColorRect = ColorRect.new()
		band.color = Color(0.02, 0.03, 0.06, 0.76)
		band.position = Vector2(roundf(float(vp_size.x) * 0.06), band_y)
		band.size = Vector2(roundf(float(vp_size.x) * 0.88), band_h)
		hud_layer.add_child(band)

		var accent_bar: ColorRect = ColorRect.new()
		accent_bar.color = Color(0.22, 0.95, 1.0, 0.95)
		accent_bar.position = Vector2(0.0, 0.0)
		accent_bar.size = Vector2(maxf(3.0, roundf(6.0 * scale_k)), band_h)
		band.add_child(accent_bar)

		var title_lbl: Label = Label.new()
		title_lbl.text = str(hc.get("headline", ""))
		title_lbl.position = Vector2(roundf(22.0 * scale_k), roundf(18.0 * scale_k))
		title_lbl.size = Vector2(band.size.x - roundf(36.0 * scale_k), roundf(68.0 * scale_k))
		title_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		var ts: LabelSettings = LabelSettings.new()
		ts.font_size = maxi(12, int(roundf(44.0 * scale_k)))
		ts.font_color = Color(0.97, 0.99, 1.0, 1.0)
		ts.outline_size = maxi(3, int(roundf(9.0 * scale_k)))
		ts.outline_color = Color(0.02, 0.03, 0.06, 0.98)
		title_lbl.label_settings = ts
		band.add_child(title_lbl)

		var sub_text: String = str(hc.get("subline", ""))
		if sub_text != "":
			var sub_lbl: Label = Label.new()
			sub_lbl.text = sub_text
			sub_lbl.position = Vector2(roundf(22.0 * scale_k), roundf(84.0 * scale_k))
			sub_lbl.size = Vector2(band.size.x - roundf(36.0 * scale_k), roundf(44.0 * scale_k))
			sub_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
			var ss: LabelSettings = LabelSettings.new()
			ss.font_size = maxi(9, int(roundf(22.0 * scale_k)))
			ss.font_color = Color(0.56, 0.92, 1.0, 0.96)
			ss.outline_size = maxi(2, int(roundf(6.0 * scale_k)))
			ss.outline_color = Color(0.02, 0.03, 0.06, 0.96)
			sub_lbl.label_settings = ss
			band.add_child(sub_lbl)

		built_huds.append({
			"band": band,
			"startSec": float(hc.get("startSec", 0.0)),
			"endSec": float(hc.get("endSec", 1.0)),
		})
	hud_cards = built_huds


func _apply_frame(idx: int) -> void:
	var cf: Dictionary = camera_frames[mini(idx, camera_frames.size() - 1)]
	var t_sec: float = float(cf.get("t", 0.0))
	var sim_t: float = float(cf.get("simTime", t_sec))
	var pos: Vector3 = _vec3_from_arr(cf.get("position", [0, 2, 6]))
	var tgt: Vector3 = _vec3_from_arr(cf.get("target", [0, 1, 0]))
	var fov: float = float(cf.get("fovDeg", 45.0))
	var roll_deg: float = float(cf.get("rollDeg", 0.0))

	if pos.distance_to(tgt) < 0.01:
		tgt = pos + Vector3(0.0, 0.0, -1.0)
	cam3d.look_at_from_position(pos, tgt, Vector3.UP)
	cam3d.rotate_object_local(Vector3.FORWARD, deg_to_rad(roll_deg))
	cam3d.fov = fov

	# Update reversible Voronoi shatter bodies at simTime(t) + hide intact prism while shattered!
	var any_shattered: bool = false
	for sg_var: Variant in shatter_groups:
		var sg: Dictionary = sg_var
		var trig: float = float(sg["triggerSimTime"])
		var dt_sim: float = sim_t - trig
		var shards: Array = sg["shards"]
		var holder: Node3D = sg["holder"]
		if dt_sim <= 0.0:
			holder.visible = false
		else:
			any_shattered = true
			holder.visible = true
			var drag: float = (1.0 - exp(-dt_sim * 1.45)) / 1.45
			for se_var: Variant in shards:
				var se: Dictionary = se_var
				var snode: MeshInstance3D = se["node"]
				var rest_v: Vector3 = se["rest"]
				var vel_v: Vector3 = se["vel"]
				var spin_v: Vector3 = se["spin"]
				var p: Vector3 = rest_v + vel_v * drag + Vector3(0.0, -0.5 * 4.8 * dt_sim * dt_sim, 0.0)
				p.y = maxf(-1.1, p.y)
				snode.position = p
				snode.rotation_degrees = spin_v * dt_sim

	for pn_var: Variant in prism_nodes:
		var pn: MeshInstance3D = pn_var
		pn.scale = Vector3(1.15, 1.35, 1.15) * (0.42 if any_shattered else 1.0)
		pn.rotation_degrees.y = 32.0 + sim_t * 24.0

	for bm_var: Variant in beam_materials:
		var bmat: ShaderMaterial = bm_var
		bmat.set_shader_parameter("sim_time", sim_t)

	for ch_var: Variant in chrono_hands:
		var ch: Node3D = ch_var
		ch.rotation_degrees.z = -sim_t * 360.0 * 1.5

	# Pass 2 uniforms
	var pfx: Dictionary = job_doc.get("postFx", {})
	var sw_times: Array = pfx.get("shockwaveTimes", [])
	var sw_age: float = -1.0
	for st_var: Variant in sw_times:
		var dt_sw: float = t_sec - float(st_var)
		if dt_sw >= 0.0 and dt_sw < 0.85:
			sw_age = dt_sw
			break
	post_mat.set_shader_parameter("beat_gate", float(cf.get("beatEnergy", 0.0)) if bool(pfx.get("beatGateAscii", true)) else 1.0)
	post_mat.set_shader_parameter("whip_blur", float(cf.get("whipBlurAmount", 0.0)))
	post_mat.set_shader_parameter("flash_cut", float(cf.get("flashCutAmount", 0.0)))
	post_mat.set_shader_parameter("shockwave_age", sw_age)

	# Pass 3 crisp HUD cards (<= 100ms snap-in, zero blur)
	for hc_var: Variant in hud_cards:
		var hc: Dictionary = hc_var
		var band: ColorRect = hc["band"]
		var s0: float = float(hc["startSec"])
		var s1: float = float(hc["endSec"])
		if t_sec >= s0 and t_sec <= s1:
			band.visible = true
			var snap_in: float = clampf((t_sec - s0) / 0.09, 0.0, 1.0)
			band.modulate = Color(1.0, 1.0, 1.0, snap_in)
		else:
			band.visible = false


func _process(_delta: float) -> void:
	frame_idx += 1
	if not _viewport_matches():
		return
	if frame_idx >= total_frames:
		get_tree().quit(0)
		return
	_apply_frame(frame_idx)

// WGSL shaders for the 3D risk surface heightfield and reference zero-plane grid.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    // x: surface grid opacity (0..1)
    // y: zero-contour highlight strength (0..1)
    // z: grid spacing in mesh cells (e.g. 5.0)
    // w: unused
    display_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct SurfaceVsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) grid_uv: vec2<f32>,
    @location(4) signed_norm: f32,
};

struct SurfaceVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) grid_uv: vec2<f32>,
    @location(4) signed_norm: f32,
};

@vertex
fn vs_surface(in: SurfaceVsIn) -> SurfaceVsOut {
    var out: SurfaceVsOut;
    out.clip_pos = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.world_normal = in.normal;
    out.color = in.color;
    out.grid_uv = in.grid_uv;
    out.signed_norm = in.signed_norm;
    return out;
}

@fragment
fn fs_surface(in: SurfaceVsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives unconditionally in uniform control flow (WGSL spec).
    let spacing = max(camera.display_params.z, 1.0);
    let coord = in.grid_uv / spacing;
    let coord_deriv = max(fwidth(coord), vec2<f32>(1e-4, 1e-4));
    let zero_deriv = max(fwidth(in.signed_norm), 1e-4);

    // Two-sided lighting so underside inspection stays clearly shaded.
    let n_unit = normalize(in.world_normal);
    let n = select(-n_unit, n_unit, front_facing);

    let key_dir = normalize(vec3<f32>(0.55, 0.85, 0.45));
    let fill_dir = normalize(vec3<f32>(-0.65, 0.35, -0.55));
    let view_dir = normalize(camera.eye_pos.xyz - in.world_pos);
    let half_vec = normalize(key_dir + view_dir);

    let key_diff = max(dot(n, key_dir), 0.0);
    let fill_diff = max(dot(n, fill_dir), 0.0);
    let spec = pow(max(dot(n, half_vec), 0.0), 36.0);

    var lit = in.color * (0.34 + 0.56 * key_diff + 0.16 * fill_diff) + vec3<f32>(0.14 * spec);

    // Subtle anti-aliased grid overlay directly in screen space via fwidth().
    let grid_opacity = camera.display_params.x;
    let grid_dist = abs(fract(coord - 0.5) - 0.5) / coord_deriv;
    let line_dist = min(grid_dist.x, grid_dist.y);
    let line_mask = 1.0 - smoothstep(0.55, 1.45, line_dist);
    lit = mix(lit, vec3<f32>(0.08, 0.10, 0.14), line_mask * grid_opacity);

    // Crisp zero-crossing contour line (metric == 0.0) for neutrality/breakeven visibility.
    let zero_strength = camera.display_params.y;
    let zero_px = abs(in.signed_norm) / zero_deriv;
    let zero_mask = 1.0 - smoothstep(0.7, 1.8, zero_px);
    lit = mix(lit, vec3<f32>(0.05, 0.06, 0.09), zero_mask * 0.85 * zero_strength);

    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// --- Reference grid & axes pipeline ---

struct LineVsIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_grid(in: LineVsIn) -> LineVsOut {
    var out: LineVsOut;
    out.clip_pos = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_grid(in: LineVsOut) -> @location(0) vec4<f32> {
    return in.color;
}

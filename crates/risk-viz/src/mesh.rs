//! Converts a flat [`risk_core::RiskSurface`] into a GPU-ready 3D heightfield mesh and
//! reference coordinate grid (zero financial math here).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use risk_core::RiskSurface;

use crate::colormap::{diverging_rgb, sequential_rgb};

/// Vertex layout for the 3D risk surface heightfield.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SurfaceVertex {
    /// World-space coordinates: X = primary axis `[-1, 1]`, Y = metric height, Z = secondary axis `[-1, 1]`.
    pub position: [f32; 3],
    /// Smooth upward-oriented surface normal for directional lighting.
    pub normal: [f32; 3],
    /// Zero-centered diverging RGB color.
    pub color: [f32; 3],
    /// Grid indices `(ix, iy)` for crisp anti-aliased grid lines in the fragment shader.
    pub grid_uv: [f32; 2],
    /// Signed normalized metric value in `[-1, 1]` for highlighting the `value == 0` contour.
    pub signed_norm: f32,
}

/// Vertex layout for 3D reference axes and the `y = 0` ground plane wireframe.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

/// Display scaling options for heightfield generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshOptions {
    /// Half-height of the normalized `[-1, 1]` metric range in world units.
    pub height_scale: f32,
    /// When true, clips extreme isolated spikes (e.g. near-expiry digital pin-risk) at the 98.5th
    /// absolute percentile so the broader landscape remains legible.
    pub clamp_outliers: bool,
}

impl Default for MeshOptions {
    fn default() -> Self {
        Self {
            height_scale: 0.65,
            clamp_outliers: false,
        }
    }
}

/// Display scale mapping raw surface values onto world height `[-height_scale, +height_scale]`
/// and vertex colors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DisplayScale {
    /// Zero-centered symmetric range `[-scale_abs, +scale_abs]` for signed risk metrics.
    Diverging { scale_abs: f32 },
    /// Positive range `[min, max]` for strictly positive volatility surfaces.
    Sequential { min: f32, max: f32 },
}

/// CPU-side triangle mesh built from a [`RiskSurface`].
#[derive(Debug, Clone)]
pub struct SurfaceMesh {
    pub vertices: Vec<SurfaceVertex>,
    pub indices: Vec<u32>,
    /// Value range corresponding to `[-height_scale, +height_scale]` and the colormap.
    pub display_scale: DisplayScale,
}

/// Builds a smooth, lit 3D heightfield mesh from `surface`.
pub fn build_surface_mesh(surface: &RiskSurface, options: MeshOptions) -> SurfaceMesh {
    let nx = surface.nx();
    let ny = surface.ny();
    if nx < 2 || ny < 2 || surface.values.len() != nx * ny {
        return SurfaceMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            display_scale: DisplayScale::Diverging { scale_abs: 1.0 },
        };
    }

    let is_vol = surface.kind.is_volatility_surface();
    let display_scale = if is_vol {
        let (min, max) = compute_sequential_range(&surface.values, options.clamp_outliers);
        DisplayScale::Sequential { min, max }
    } else {
        DisplayScale::Diverging {
            scale_abs: compute_display_scale(&surface.values, options.clamp_outliers),
        }
    };
    let h_scale = options.height_scale;

    let inv_nx = 1.0 / (nx - 1) as f32;
    let inv_ny = 1.0 / (ny - 1) as f32;

    // Precompute world positions and normalized values in row-major order.
    let mut positions = Vec::with_capacity(nx * ny);
    let mut norms = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let z = -1.0 + 2.0 * (iy as f32 * inv_ny);
        for ix in 0..nx {
            let x = -1.0 + 2.0 * (ix as f32 * inv_nx);
            let raw = surface.values[iy * nx + ix];
            let (y_norm, color_param) = match display_scale {
                DisplayScale::Diverging { scale_abs } => {
                    let s = if raw.is_finite() {
                        (raw / scale_abs).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    (s, s)
                }
                DisplayScale::Sequential { min, max } => {
                    let t = if raw.is_finite() {
                        ((raw - min) / (max - min)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    (-1.0 + 2.0 * t, t)
                }
            };
            positions.push(Vec3::new(x, y_norm * h_scale, z));
            norms.push(color_param);
        }
    }

    // Compute smooth per-vertex normals via central differences:
    // Tangent along +Z (dp_dz) crossed with tangent along +X (dp_dx) yields +Y for a flat surface.
    let mut vertices = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let iy_prev = iy.saturating_sub(1);
        let iy_next = (iy + 1).min(ny - 1);
        for ix in 0..nx {
            let ix_prev = ix.saturating_sub(1);
            let ix_next = (ix + 1).min(nx - 1);

            let dp_dx = positions[iy * nx + ix_next] - positions[iy * nx + ix_prev];
            let dp_dz = positions[iy_next * nx + ix] - positions[iy_prev * nx + ix];
            let normal = dp_dz.cross(dp_dx).normalize_or(Vec3::Y);

            let idx = iy * nx + ix;
            let p = norms[idx];
            let (color, signed_norm) = match display_scale {
                DisplayScale::Diverging { .. } => (diverging_rgb(p), p),
                DisplayScale::Sequential { .. } => (sequential_rgb(p), 1.0),
            };
            vertices.push(SurfaceVertex {
                position: positions[idx].to_array(),
                normal: normal.to_array(),
                color,
                grid_uv: [ix as f32, iy as f32],
                signed_norm,
            });
        }
    }

    // Two CCW triangles per quad cell (when viewed from +Y).
    let mut indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let i00 = (iy * nx + ix) as u32;
            let i10 = (iy * nx + ix + 1) as u32;
            let i01 = ((iy + 1) * nx + ix) as u32;
            let i11 = ((iy + 1) * nx + ix + 1) as u32;

            indices.push(i00);
            indices.push(i01);
            indices.push(i10);

            indices.push(i10);
            indices.push(i01);
            indices.push(i11);
        }
    }

    SurfaceMesh {
        vertices,
        indices,
        display_scale,
    }
}

/// Computes a positive `[min, max]` display range (`max > min`) for sequential volatility surfaces.
fn compute_sequential_range(values: &[f32], clamp_outliers: bool) -> (f32, f32) {
    let (mut lo, mut hi) = if clamp_outliers {
        let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            return (0.0, 1.0);
        }
        if finite.len() >= 10 {
            let lo_idx = ((finite.len() - 1) * 15) / 1000;
            let hi_idx = ((finite.len() - 1) * 985) / 1000;
            let (_, lo_v, _) = finite.select_nth_unstable_by(lo_idx, f32::total_cmp);
            let lo_val = *lo_v;
            let (_, hi_v, _) = finite.select_nth_unstable_by(hi_idx, f32::total_cmp);
            (lo_val, *hi_v)
        } else {
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in &finite {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            (min_v, max_v)
        }
    } else {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut found_finite = false;
        for &v in values {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                found_finite = true;
            }
        }
        if !found_finite {
            return (0.0, 1.0);
        }
        (min_v, max_v)
    };
    if (hi - lo) < 0.5 {
        let mid = f32::midpoint(lo, hi);
        lo = (mid - 0.5).max(0.0);
        hi = mid + 0.5;
    }
    (lo, hi)
}

/// Computes a positive symmetric display scale `> 0` for mapping raw values to `[-1, 1]`.
fn compute_display_scale(values: &[f32], clamp_outliers: bool) -> f32 {
    if !clamp_outliers {
        let max_abs = values
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        return if max_abs > 1e-12 { max_abs } else { 1.0 };
    }

    let mut abs_vals: Vec<f32> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .collect();
    if abs_vals.is_empty() {
        return 1.0;
    }
    let idx = ((abs_vals.len() - 1) * 985) / 1000;
    let (_, nth, _) = abs_vals.select_nth_unstable_by(idx, f32::total_cmp);
    if *nth > 1e-12 { *nth } else { 1.0 }
}

/// Builds line segments for the `y = 0` reference plane grid and RGB-tinted X/Y/Z axes.
pub fn build_reference_grid(height_scale: f32) -> Vec<LineVertex> {
    let mut lines = Vec::new();
    let grid_color = [0.42, 0.46, 0.54, 0.32];
    let border_color = [0.58, 0.63, 0.72, 0.55];

    let divisions = 8;
    for i in 0..=divisions {
        let t = -1.0 + 2.0 * (i as f32 / divisions as f32);
        let c = if i == 0 || i == divisions {
            border_color
        } else {
            grid_color
        };

        // Lines parallel to X (Spot)
        lines.push(LineVertex {
            position: [-1.0, 0.0, t],
            color: c,
        });
        lines.push(LineVertex {
            position: [1.0, 0.0, t],
            color: c,
        });

        // Lines parallel to Z (Vol / Time)
        lines.push(LineVertex {
            position: [t, 0.0, -1.0],
            color: c,
        });
        lines.push(LineVertex {
            position: [t, 0.0, 1.0],
            color: c,
        });
    }

    // Subtle vertical corner posts showing [-height_scale, +height_scale] extent
    let post_color = [0.50, 0.55, 0.64, 0.30];
    let h = height_scale.max(0.1);
    for (cx, cz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        lines.push(LineVertex {
            position: [cx, -h, cz],
            color: post_color,
        });
        lines.push(LineVertex {
            position: [cx, h, cz],
            color: post_color,
        });
    }

    // Highlighted primary axes originating at (-1, 0, -1) with tick notches and arrowheads
    // pointing toward increasing values:
    // X (Spot): warm coral, Z (Vol/Time): teal, Y (Metric height): crisp gold
    let x_color = [0.98, 0.46, 0.42, 0.95];
    let z_color = [0.34, 0.86, 0.82, 0.95];
    let y_color = [0.98, 0.84, 0.36, 0.95];

    let push_seg = |buf: &mut Vec<LineVertex>, a: [f32; 3], b: [f32; 3], color: [f32; 4]| {
        buf.push(LineVertex { position: a, color });
        buf.push(LineVertex { position: b, color });
    };

    // X-axis (Spot: small at -1 -> large at +1) + arrowhead + 5 tick notches
    push_seg(&mut lines, [-1.0, 0.0, -1.0], [1.14, 0.0, -1.0], x_color);
    push_seg(&mut lines, [1.14, 0.0, -1.0], [1.05, 0.0, -1.06], x_color);
    push_seg(&mut lines, [1.14, 0.0, -1.0], [1.05, 0.0, -0.94], x_color);
    for i in 0..=4 {
        let t = -1.0 + 0.5 * i as f32;
        push_seg(&mut lines, [t, 0.0, -1.0], [t, 0.0, -1.07], x_color);
    }

    // Z-axis (Vol/Time: small at -1 -> large at +1) + arrowhead + 5 tick notches
    push_seg(&mut lines, [-1.0, 0.0, -1.0], [-1.0, 0.0, 1.14], z_color);
    push_seg(&mut lines, [-1.0, 0.0, 1.14], [-1.06, 0.0, 1.05], z_color);
    push_seg(&mut lines, [-1.0, 0.0, 1.14], [-0.94, 0.0, 1.05], z_color);
    for i in 0..=4 {
        let t = -1.0 + 0.5 * i as f32;
        push_seg(&mut lines, [-1.0, 0.0, t], [-1.07, 0.0, t], z_color);
    }

    // Y-axis (Metric height: -scale .. 0 .. +scale) + arrowhead + -scale / 0 / +scale ticks
    let y_top = h * 1.16;
    push_seg(&mut lines, [-1.0, -h, -1.0], [-1.0, y_top, -1.0], y_color);
    push_seg(
        &mut lines,
        [-1.0, y_top, -1.0],
        [-1.05, y_top - 0.08, -1.05],
        y_color,
    );
    push_seg(
        &mut lines,
        [-1.0, y_top, -1.0],
        [-0.95, y_top - 0.08, -0.95],
        y_color,
    );
    for y_tick in [-h, 0.0, h] {
        push_seg(
            &mut lines,
            [-1.0, y_tick, -1.0],
            [-1.08, y_tick, -1.08],
            y_color,
        );
    }

    lines
}

#[cfg(test)]
mod tests {
    use risk_core::{RiskMetric, SurfaceKind};

    use super::*;

    #[test]
    fn flat_surface_mesh_has_valid_indices_and_upward_normals() {
        let nx = 5;
        let ny = 4;
        let surface = RiskSurface {
            kind: SurfaceKind::RiskMetric(RiskMetric::Delta),
            x_label: "Spot",
            y_label: "Volatility",
            z_label: "Delta",
            x_axis: (0..nx).map(|i| 80.0 + i as f32 * 10.0).collect(),
            y_axis: (0..ny).map(|j| 0.1 + j as f32 * 0.1).collect(),
            values: vec![0.0; nx * ny],
            min_value: 0.0,
            max_value: 0.0,
        };

        let mesh = build_surface_mesh(&surface, MeshOptions::default());
        assert_eq!(mesh.vertices.len(), nx * ny);
        assert_eq!(mesh.indices.len(), (nx - 1) * (ny - 1) * 6);
        assert!(
            mesh.indices
                .iter()
                .all(|&i| (i as usize) < mesh.vertices.len())
        );

        // Every normal on a horizontal plane must point strictly upward (+Y)
        for v in &mesh.vertices {
            assert!(
                (v.normal[0]).abs() < 1e-6
                    && (v.normal[1] - 1.0).abs() < 1e-6
                    && (v.normal[2]).abs() < 1e-6,
                "unexpected flat normal: {:?}",
                v.normal
            );
        }
    }

    #[test]
    fn outlier_clamping_prevents_single_spike_from_flattening_surface() {
        let mut values = vec![1.0_f32; 100];
        values[50] = 500.0;
        let surface = RiskSurface {
            kind: SurfaceKind::RiskMetric(RiskMetric::Gamma),
            x_label: "Spot",
            y_label: "Time",
            z_label: "Gamma",
            x_axis: (0..10).map(|i| i as f32).collect(),
            y_axis: (0..10).map(|i| i as f32).collect(),
            values,
            min_value: 1.0,
            max_value: 500.0,
        };

        let unclamped = build_surface_mesh(
            &surface,
            MeshOptions {
                height_scale: 0.65,
                clamp_outliers: false,
            },
        );
        let clamped = build_surface_mesh(
            &surface,
            MeshOptions {
                height_scale: 0.65,
                clamp_outliers: true,
            },
        );

        let DisplayScale::Diverging { scale_abs: s_un } = unclamped.display_scale else {
            panic!("expected diverging scale");
        };
        let DisplayScale::Diverging { scale_abs: s_cl } = clamped.display_scale else {
            panic!("expected diverging scale");
        };
        assert!((s_un - 500.0).abs() < 1e-3);
        assert!((s_cl - 1.0).abs() < 1e-3);
    }
}

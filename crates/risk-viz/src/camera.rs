//! 3D orbit camera backed by `glam` for inspecting risk surfaces from any angle.

use glam::{Mat4, Vec3};

const MIN_PITCH: f32 = -1.45;
const MAX_PITCH: f32 = 1.45;
const MIN_DISTANCE: f32 = 1.15;
const MAX_DISTANCE: f32 = 12.0;

/// Spherical-coordinate orbit camera targeting a 3D point in normalized surface space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub fov_y_radians: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.54,
            distance: 3.35,
            target: Vec3::ZERO,
            fov_y_radians: 42.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Rotates camera around `target` from pointer drag delta in screen pixels.
    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        const SENSITIVITY: f32 = 0.0075;
        self.yaw -= delta_x * SENSITIVITY;
        self.pitch = (self.pitch + delta_y * SENSITIVITY).clamp(MIN_PITCH, MAX_PITCH);
    }

    /// Pans `target` in the camera's local right/up plane.
    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let eye = self.eye_position();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();

        let scale = self.distance * 0.0018;
        self.target += (-right * delta_x + up * delta_y) * scale;
    }

    /// Exponentially zooms camera distance in or out.
    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0025).exp();
        self.distance = (self.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Computes camera world-space eye position.
    pub fn eye_position(&self) -> Vec3 {
        let cos_p = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cos_p * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cos_p * self.yaw.cos(),
        );
        self.target + offset
    }

    /// Builds right-handed view-projection matrix for `wgpu` NDC depth `[0, 1]`.
    pub fn view_proj(&self, aspect_ratio: f32) -> Mat4 {
        let safe_aspect = aspect_ratio.max(0.05);
        let view = glam::camera::rh::view::look_at_mat4(self.eye_position(), self.target, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fov_y_radians,
            safe_aspect,
            0.05,
            100.0,
        );
        proj * view
    }

    /// Projects a 3D world-space point into 2D `egui` viewport coordinates.
    ///
    /// Returns `None` if the point lies behind the near plane (`w <= 0`).
    pub fn project_to_screen(
        &self,
        world_pos: Vec3,
        viewport: eframe::egui::Rect,
    ) -> Option<eframe::egui::Pos2> {
        let aspect = (viewport.width() / viewport.height().max(1.0)).max(0.05);
        let clip = self.view_proj(aspect) * world_pos.extend(1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !(0.0..=1.0).contains(&ndc.z) {
            return None;
        }
        let sx = viewport.left() + (ndc.x * 0.5 + 0.5) * viewport.width();
        let sy = viewport.top() + (0.5 - ndc.y * 0.5) * viewport.height();
        Some(eframe::egui::pos2(sx, sy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_camera_clamps_pitch_and_distance_and_produces_finite_matrix() {
        let mut cam = OrbitCamera::default();
        cam.orbit(0.0, 10_000.0);
        assert!(cam.pitch <= MAX_PITCH);
        cam.orbit(0.0, -20_000.0);
        assert!(cam.pitch >= MIN_PITCH);

        cam.zoom(100_000.0);
        assert!(cam.distance >= MIN_DISTANCE);
        cam.zoom(-100_000.0);
        assert!(cam.distance <= MAX_DISTANCE);

        let vp = cam.view_proj(16.0 / 9.0);
        assert!(vp.to_cols_array().iter().all(|v| v.is_finite()));
        // Target should project to the exact center of the viewport
        let rect = eframe::egui::Rect::from_min_size(
            eframe::egui::pos2(100.0, 50.0),
            eframe::egui::vec2(800.0, 600.0),
        );
        let projected = cam.project_to_screen(cam.target, rect).unwrap();
        assert!((projected.x - rect.center().x).abs() < 1e-3);
        assert!((projected.y - rect.center().y).abs() < 1e-3);
    }
}

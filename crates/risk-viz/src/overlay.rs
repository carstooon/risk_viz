//! 2D `egui` overlays projected onto the 3D `wgpu` viewport (axis ticks, start marker, colorbar).

use eframe::egui::{self, Color32, CornerRadius, Rect, Sense, Stroke, Vec2};
use glam::Vec3;
use risk_core::{MarketData, RiskSurface};

use crate::camera::OrbitCamera;
use crate::colormap::{diverging_rgb, sequential_rgb, to_color32};
use crate::mesh::DisplayScale;

/// Interactive axis layout mode shared between UI controls and 3D overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisMode {
    SpotVsVol,
    SpotVsTime,
    StrikeVsMaturity,
}

/// Shared projection/scaling parameters for 3D viewport overlays.
#[derive(Debug, Clone, Copy)]
pub struct OverlayContext<'a> {
    pub rect: Rect,
    pub camera: &'a OrbitCamera,
    pub surface: &'a RiskSurface,
    pub axis_mode: AxisMode,
    pub height_scale: f32,
    pub display_scale: DisplayScale,
}

/// Renders the active colorbar (diverging with zero tick, or sequential) in the bottom HUD.
pub fn draw_colorbar(ui: &mut egui::Ui, size: Vec2, display_scale: DisplayScale) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();
    let segments = 32;
    let seg_w = rect.width() / segments as f32;
    for i in 0..segments {
        let u = (i as f32 + 0.5) / segments as f32;
        let rgb = match display_scale {
            DisplayScale::Diverging { .. } => diverging_rgb(-1.0 + 2.0 * u),
            DisplayScale::Sequential { .. } => sequential_rgb(u),
        };
        let x0 = rect.left() + i as f32 * seg_w;
        let seg_rect = Rect::from_min_max(
            egui::pos2(x0, rect.top()),
            egui::pos2(x0 + seg_w + 0.5, rect.bottom()),
        );
        painter.rect_filled(seg_rect, CornerRadius::ZERO, to_color32(rgb));
    }
    if matches!(display_scale, DisplayScale::Diverging { .. }) {
        let cx = rect.center().x;
        painter.line_segment(
            [egui::pos2(cx, rect.top()), egui::pos2(cx, rect.bottom())],
            Stroke::new(1.5, Color32::from_rgb(18, 22, 30)),
        );
    }
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_gray(95)),
        egui::StrokeKind::Inside,
    );
}

/// Renders corner legends (axis ranges and camera controls) over the 3D viewport.
pub fn draw_viewport_overlay(
    ui: &egui::Ui,
    rect: Rect,
    surface: &RiskSurface,
    display_scale: DisplayScale,
) {
    let painter = ui.painter();
    let x_min = surface.x_axis.first().copied().unwrap_or(0.0);
    let x_max = surface.x_axis.last().copied().unwrap_or(0.0);
    let y_min = surface.y_axis.first().copied().unwrap_or(0.0);
    let y_max = surface.y_axis.last().copied().unwrap_or(0.0);

    let font = egui::FontId::monospace(12.0);
    let pad = 12.0;

    painter.text(
        egui::pos2(rect.left() + pad, rect.top() + pad),
        egui::Align2::LEFT_TOP,
        format!("X: {} [{x_min:.1} .. {x_max:.1}]", surface.x_label),
        font.clone(),
        Color32::from_rgb(242, 118, 108),
    );
    painter.text(
        egui::pos2(rect.left() + pad, rect.top() + pad + 16.0),
        egui::Align2::LEFT_TOP,
        format!("Z: {} [{y_min:.2} .. {y_max:.2}]", surface.y_label),
        font.clone(),
        Color32::from_rgb(88, 214, 202),
    );
    let y_range_label = match display_scale {
        DisplayScale::Diverging { scale_abs } => {
            format!("Y: {} [±{scale_abs:.3}]", surface.z_label)
        }
        DisplayScale::Sequential { min, max } => {
            format!("Y: {} [{min:.1}% .. {max:.1}%]", surface.z_label)
        }
    };
    painter.text(
        egui::pos2(rect.left() + pad, rect.top() + pad + 32.0),
        egui::Align2::LEFT_TOP,
        y_range_label,
        font,
        Color32::from_rgb(242, 210, 96),
    );

    painter.text(
        egui::pos2(rect.right() - pad, rect.bottom() - pad),
        egui::Align2::RIGHT_BOTTOM,
        "Left-Drag: Orbit  |  Right-Drag: Pan  |  Scroll: Zoom  |  Double-Click: Reset",
        egui::FontId::proportional(11.5),
        Color32::from_gray(145),
    );
}

/// Draws a dark translucent pill behind a 3D-projected label so text stays readable over any mesh.
fn paint_pill_label(
    painter: &egui::Painter,
    pos: egui::Pos2,
    text: &str,
    font: egui::FontId,
    text_color: Color32,
    bg_color: Color32,
    border_color: Color32,
) {
    let galley = painter.layout_no_wrap(text.to_owned(), font, text_color);
    let pad = Vec2::new(5.0, 2.0);
    let box_rect = Rect::from_center_size(pos, galley.size() + pad * 2.0);
    painter.rect_filled(box_rect, CornerRadius::same(4), bg_color);
    painter.rect_stroke(
        box_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, border_color),
        egui::StrokeKind::Inside,
    );
    painter.galley(box_rect.min + pad, galley, text_color);
}

/// Projects numeric tick labels and bold axis-direction titles directly onto the 3D axes.
pub fn draw_3d_axis_labels(ui: &egui::Ui, ctx: &OverlayContext<'_>) {
    let painter = ui.painter().with_clip_rect(ctx.rect);
    let bg = Color32::from_rgba_unmultiplied(12, 16, 24, 210);
    let tick_font = egui::FontId::monospace(11.0);
    let title_font = egui::FontId::proportional(13.0);

    let x_col = Color32::from_rgb(248, 128, 118);
    let z_col = Color32::from_rgb(92, 224, 212);
    let y_col = Color32::from_rgb(250, 218, 102);

    let x_min = ctx.surface.x_axis.first().copied().unwrap_or(0.0);
    let x_max = ctx.surface.x_axis.last().copied().unwrap_or(1.0);
    let z_min = ctx.surface.y_axis.first().copied().unwrap_or(0.0);
    let z_max = ctx.surface.y_axis.last().copied().unwrap_or(1.0);

    // X-axis (Spot) ticks along z = -1.16
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let world = Vec3::new(-1.0 + 2.0 * frac, 0.0, -1.16);
        let val = x_min + frac * (x_max - x_min);
        if let Some(p) = ctx.camera.project_to_screen(world, ctx.rect) {
            paint_pill_label(
                &painter,
                p,
                &format!("{val:.0}"),
                tick_font.clone(),
                x_col,
                bg,
                Color32::from_rgba_unmultiplied(248, 128, 118, 90),
            );
        }
    }
    if let Some(p) = ctx
        .camera
        .project_to_screen(Vec3::new(1.26, 0.0, -1.0), ctx.rect)
    {
        let x_title = format!("{} ->", ctx.surface.x_label);
        paint_pill_label(&painter, p, &x_title, title_font.clone(), x_col, bg, x_col);
    }

    // Z-axis (Vol or Time/Maturity) ticks along x = -1.18
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let world = Vec3::new(-1.18, 0.0, -1.0 + 2.0 * frac);
        let val = z_min + frac * (z_max - z_min);
        let label = match ctx.axis_mode {
            AxisMode::SpotVsVol => format!("{:.0}%", val * 100.0),
            AxisMode::SpotVsTime | AxisMode::StrikeVsMaturity => format!("{val:.2}y"),
        };
        if let Some(p) = ctx.camera.project_to_screen(world, ctx.rect) {
            paint_pill_label(
                &painter,
                p,
                &label,
                tick_font.clone(),
                z_col,
                bg,
                Color32::from_rgba_unmultiplied(92, 224, 212, 90),
            );
        }
    }
    let z_title = match ctx.axis_mode {
        AxisMode::SpotVsVol => "Vol ->",
        AxisMode::SpotVsTime => "Time ->",
        AxisMode::StrikeVsMaturity => "Maturity ->",
    };
    if let Some(p) = ctx
        .camera
        .project_to_screen(Vec3::new(-1.0, 0.0, 1.26), ctx.rect)
    {
        paint_pill_label(&painter, p, z_title, title_font.clone(), z_col, bg, z_col);
    }

    // Y-axis (Metric height): -scale, highlighted 0, +scale
    draw_y_axis_labels(&painter, ctx, &tick_font, title_font, y_col, bg);
}

fn draw_y_axis_labels(
    painter: &egui::Painter,
    ctx: &OverlayContext<'_>,
    tick_font: &egui::FontId,
    title_font: egui::FontId,
    y_col: Color32,
    bg: Color32,
) {
    let h = ctx.height_scale.max(0.1);
    let ticks = match ctx.display_scale {
        DisplayScale::Diverging { scale_abs } => [
            (-h, format!("-{scale_abs:.2}"), false),
            (0.0, "0".to_owned(), true),
            (h, format!("+{scale_abs:.2}"), false),
        ],
        DisplayScale::Sequential { min, max } => [
            (-h, format!("{min:.1}%"), false),
            (0.0, format!("{:.1}%", f32::midpoint(min, max)), false),
            (h, format!("{max:.1}%"), false),
        ],
    };
    for (y_world, label, is_zero) in ticks {
        let world = Vec3::new(-1.14, y_world, -1.14);
        if let Some(p) = ctx.camera.project_to_screen(world, ctx.rect) {
            let (fg, pill_bg, border) = if is_zero {
                (
                    Color32::from_rgb(16, 20, 28),
                    Color32::from_rgb(245, 247, 250),
                    y_col,
                )
            } else {
                (
                    y_col,
                    bg,
                    Color32::from_rgba_unmultiplied(250, 218, 102, 110),
                )
            };
            paint_pill_label(painter, p, &label, tick_font.clone(), fg, pill_bg, border);
        }
    }
    if let Some(p) = ctx
        .camera
        .project_to_screen(Vec3::new(-1.0, h * 1.28, -1.0), ctx.rect)
    {
        paint_pill_label(
            painter,
            p,
            &format!("{} ^", ctx.surface.z_label),
            title_font,
            y_col,
            bg,
            y_col,
        );
    }
}

/// Projects a clear marker onto the 3D surface at the portfolio's reference starting point
/// `(S0, Vol0)` or `(S0, t=0)` whenever it lies inside the current grid.
pub fn draw_start_point_marker(ui: &egui::Ui, ctx: &OverlayContext<'_>, market: &MarketData) {
    if ctx.axis_mode == AxisMode::StrikeVsMaturity || ctx.surface.kind.is_volatility_surface() {
        return;
    }
    let x_min = ctx.surface.x_axis.first().copied().unwrap_or(0.0);
    let x_max = ctx.surface.x_axis.last().copied().unwrap_or(1.0);
    let z_min = ctx.surface.y_axis.first().copied().unwrap_or(0.0);
    let z_max = ctx.surface.y_axis.last().copied().unwrap_or(1.0);

    let ref_x = market.spot.value() as f32;
    let (ref_z, tag) = match ctx.axis_mode {
        AxisMode::SpotVsVol => {
            let v = market.flat_vol.value() as f32;
            (v, format!("Start ({ref_x:.0}, {:.0}%)", v * 100.0))
        }
        AxisMode::SpotVsTime => (0.0_f32, format!("Start ({ref_x:.0}, t=0)")),
        AxisMode::StrikeVsMaturity => return,
    };

    if ref_x < x_min || ref_x > x_max || ref_z < z_min || ref_z > z_max {
        return;
    }

    let fx = ((ref_x - x_min) / (x_max - x_min).max(1e-6)).clamp(0.0, 1.0);
    let fz = ((ref_z - z_min) / (z_max - z_min).max(1e-6)).clamp(0.0, 1.0);
    let raw_val = sample_surface(ctx.surface, fx, fz);
    let y_norm = match ctx.display_scale {
        DisplayScale::Diverging { scale_abs } => (raw_val / scale_abs.max(1e-12)).clamp(-1.0, 1.0),
        DisplayScale::Sequential { min, max } => {
            let t = ((raw_val - min) / (max - min).max(1e-6)).clamp(0.0, 1.0);
            -1.0 + 2.0 * t
        }
    };

    let world = Vec3::new(-1.0 + 2.0 * fx, y_norm * ctx.height_scale, -1.0 + 2.0 * fz);

    if let Some(p) = ctx.camera.project_to_screen(world, ctx.rect) {
        let painter = ui.painter().with_clip_rect(ctx.rect);
        painter.circle_filled(p, 5.5, Color32::from_rgb(255, 232, 102));
        painter.circle_stroke(p, 5.5, Stroke::new(1.8, Color32::from_rgb(16, 20, 28)));
        paint_pill_label(
            &painter,
            egui::pos2(p.x, p.y - 18.0),
            &format!("{tag}: {raw_val:+.2}"),
            egui::FontId::monospace(11.0),
            Color32::from_rgb(255, 240, 150),
            Color32::from_rgba_unmultiplied(12, 16, 24, 220),
            Color32::from_rgb(255, 232, 102),
        );
    }
}

/// Bilinearly samples a `RiskSurface` at normalized grid fractions `(fx, fz) in [0, 1]^2`.
fn sample_surface(surface: &RiskSurface, fx: f32, fz: f32) -> f32 {
    let nx = surface.nx();
    let ny = surface.ny();
    if nx < 2 || ny < 2 {
        return 0.0;
    }
    let gx = fx * (nx - 1) as f32;
    let gz = fz * (ny - 1) as f32;
    #[allow(clippy::cast_sign_loss)]
    let ix0 = (gx.floor() as usize).min(nx - 2);
    #[allow(clippy::cast_sign_loss)]
    let iz0 = (gz.floor() as usize).min(ny - 2);
    let tx = gx - ix0 as f32;
    let tz = gz - iz0 as f32;

    let v00 = surface.get(ix0, iz0).unwrap_or(0.0);
    let v10 = surface.get(ix0 + 1, iz0).unwrap_or(0.0);
    let v01 = surface.get(ix0, iz0 + 1).unwrap_or(0.0);
    let v11 = surface.get(ix0 + 1, iz0 + 1).unwrap_or(0.0);

    let top = v00 + tx * (v10 - v00);
    let bot = v01 + tx * (v11 - v01);
    top + tz * (bot - top)
}

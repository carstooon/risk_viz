//! Main `eframe`/`egui` application shell coupling `risk-core` evaluation to the `wgpu` 3D viewport.

use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Rect, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use risk_core::{
    AxisSpec, MarketData, PortfolioSoA, RiskMetric, RiskSurface, SurfaceAxes, TimeToMaturity,
    Volatility, evaluate_analytic_surface, reference_issuer_portfolio, reference_market,
};

use crate::camera::OrbitCamera;
use crate::colormap::{diverging_rgb, to_color32};
use crate::mesh::{MeshOptions, SurfaceMesh, build_surface_mesh};
use crate::renderer::{CameraUniform, SurfacePaintCallback};

/// Interactive axis layout mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AxisMode {
    SpotVsVol,
    SpotVsTime,
}

/// User-controlled scenario and display parameters (changes trigger re-evaluation/re-meshing).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ScenarioState {
    metric: RiskMetric,
    axis_mode: AxisMode,
    spot_min: f64,
    spot_max: f64,
    vol_min_pct: f64,
    vol_max_pct: f64,
    fixed_vol_pct: f64,
    time_advance: f64,
    time_max: f64,
    rate_shift_bps: f64,
    grid_steps: usize,
    mesh_options: MeshOptions,
    show_surface_grid: bool,
    show_zero_contour: bool,
    show_ref_grid: bool,
}

impl Default for ScenarioState {
    fn default() -> Self {
        Self {
            metric: RiskMetric::Vanna,
            axis_mode: AxisMode::SpotVsVol,
            spot_min: 70.0,
            spot_max: 130.0,
            vol_min_pct: 8.0,
            vol_max_pct: 45.0,
            fixed_vol_pct: 20.0,
            time_advance: 0.0,
            time_max: 0.90,
            rate_shift_bps: 0.0,
            grid_steps: 100,
            mesh_options: MeshOptions::default(),
            show_surface_grid: true,
            show_zero_contour: true,
            show_ref_grid: true,
        }
    }
}

/// Real-time 3D portfolio risk landscape application.
pub struct RiskVizApp {
    base_market: MarketData,
    portfolio: PortfolioSoA,
    state: ScenarioState,
    camera: OrbitCamera,
    surface: RiskSurface,
    mesh: Arc<SurfaceMesh>,
    mesh_gen: u64,
    last_compute_ms: f64,
    last_mesh_ms: f64,
    smoothed_frame_ms: f64,
    last_frame_instant: Instant,
    last_error: Option<String>,
}

impl std::fmt::Debug for RiskVizApp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RiskVizApp")
            .field("state", &self.state)
            .field("mesh_gen", &self.mesh_gen)
            .field("last_compute_ms", &self.last_compute_ms)
            .finish_non_exhaustive()
    }
}

impl RiskVizApp {
    /// Initializes the reference market, issuer portfolio, and initial 3D surface.
    ///
    /// # Errors
    /// Returns an error string if the initial reference market/portfolio fails validation.
    pub fn try_new() -> Result<Self, String> {
        let base_market = reference_market().map_err(|e| e.to_string())?;
        let portfolio = reference_issuer_portfolio(&base_market).map_err(|e| e.to_string())?;
        let state = ScenarioState::default();

        let (surface, compute_ms) =
            compute_surface(&portfolio, &base_market, state).map_err(|e| e.to_string())?;
        let mesh_t0 = Instant::now();
        let mesh = Arc::new(build_surface_mesh(&surface, state.mesh_options));
        let mesh_ms = mesh_t0.elapsed().as_secs_f64() * 1e3;

        Ok(Self {
            base_market,
            portfolio,
            state,
            camera: OrbitCamera::default(),
            surface,
            mesh,
            mesh_gen: 1,
            last_compute_ms: compute_ms,
            last_mesh_ms: mesh_ms,
            smoothed_frame_ms: 16.6,
            last_frame_instant: Instant::now(),
            last_error: None,
        })
    }

    fn recompute_surface(&mut self) {
        match compute_surface(&self.portfolio, &self.base_market, self.state) {
            Ok((surface, compute_ms)) => {
                self.surface = surface;
                self.last_compute_ms = compute_ms;
                self.last_error = None;
                self.rebuild_mesh();
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
            }
        }
    }

    fn rebuild_mesh(&mut self) {
        let t0 = Instant::now();
        self.mesh = Arc::new(build_surface_mesh(&self.surface, self.state.mesh_options));
        self.last_mesh_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.mesh_gen = self.mesh_gen.saturating_add(1);
    }

    fn draw_side_panel(&mut self, ui: &mut egui::Ui) {
        let prev = self.state;

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Risk Landscape");
            ui.label(
                egui::RichText::new("1D Single-Underlying Analytic M1/M2")
                    .small()
                    .color(Color32::from_gray(160)),
            );
            ui.separator();

            self.draw_metric_controls(ui);
            ui.add_space(8.0);
            ui.separator();

            self.draw_scenario_controls(ui);
            ui.add_space(8.0);
            ui.separator();

            self.draw_display_controls(ui);

            if let Some(err) = &self.last_error {
                ui.add_space(6.0);
                ui.colored_label(Color32::from_rgb(240, 90, 90), format!("Error: {err}"));
            }

            ui.add_space(10.0);
            ui.separator();
            draw_portfolio_summary(ui);
        });

        let core_changed = self.state.metric != prev.metric
            || self.state.axis_mode != prev.axis_mode
            || (self.state.spot_min - prev.spot_min).abs() > 1e-9
            || (self.state.spot_max - prev.spot_max).abs() > 1e-9
            || (self.state.vol_min_pct - prev.vol_min_pct).abs() > 1e-9
            || (self.state.vol_max_pct - prev.vol_max_pct).abs() > 1e-9
            || (self.state.fixed_vol_pct - prev.fixed_vol_pct).abs() > 1e-9
            || (self.state.time_advance - prev.time_advance).abs() > 1e-9
            || (self.state.time_max - prev.time_max).abs() > 1e-9
            || (self.state.rate_shift_bps - prev.rate_shift_bps).abs() > 1e-9
            || self.state.grid_steps != prev.grid_steps;

        if core_changed {
            self.recompute_surface();
        } else if self.state.mesh_options != prev.mesh_options {
            self.rebuild_mesh();
        }
    }

    fn draw_metric_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Risk Metric").strong());
        egui::Grid::new("metric_grid")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                for (idx, &metric) in RiskMetric::ALL.iter().enumerate() {
                    let selected = self.state.metric == metric;
                    let btn = egui::Button::selectable(selected, metric.label())
                        .min_size(Vec2::new(115.0, 24.0));
                    if ui.add(btn).clicked() {
                        self.state.metric = metric;
                    }
                    if idx % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
    }

    fn draw_scenario_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Scenario Axes").strong());
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.state.axis_mode, AxisMode::SpotVsVol, "Spot x Vol");
            ui.selectable_value(
                &mut self.state.axis_mode,
                AxisMode::SpotVsTime,
                "Spot x Time",
            );
        });

        ui.add_space(6.0);
        ui.add(
            egui::Slider::new(&mut self.state.spot_min, 30.0..=(self.state.spot_max - 5.0))
                .text("Spot Min")
                .fixed_decimals(1),
        );
        ui.add(
            egui::Slider::new(
                &mut self.state.spot_max,
                (self.state.spot_min + 5.0)..=180.0,
            )
            .text("Spot Max")
            .fixed_decimals(1),
        );

        match self.state.axis_mode {
            AxisMode::SpotVsVol => {
                ui.add(
                    egui::Slider::new(
                        &mut self.state.vol_min_pct,
                        2.0..=(self.state.vol_max_pct - 2.0),
                    )
                    .text("Vol Min (%)")
                    .fixed_decimals(1),
                );
                ui.add(
                    egui::Slider::new(
                        &mut self.state.vol_max_pct,
                        (self.state.vol_min_pct + 2.0)..=100.0,
                    )
                    .text("Vol Max (%)")
                    .fixed_decimals(1),
                );

                ui.add_space(4.0);
                ui.add(
                    egui::Slider::new(&mut self.state.time_advance, 0.0..=0.95)
                        .text("Time dt (yr)")
                        .fixed_decimals(3),
                );
                ui.horizontal_wrapped(|ui| {
                    for (label, dt) in [
                        ("t=0", 0.0),
                        ("Pre-Div", 0.24),
                        ("Post-Div", 0.26),
                        ("Pin-Risk", 0.49),
                        ("Post-Exp", 0.51),
                    ] {
                        if ui.small_button(label).clicked() {
                            self.state.time_advance = dt;
                        }
                    }
                });
            }
            AxisMode::SpotVsTime => {
                ui.add(
                    egui::Slider::new(&mut self.state.fixed_vol_pct, 5.0..=80.0)
                        .text("Flat Vol (%)")
                        .fixed_decimals(1),
                );
                ui.add(
                    egui::Slider::new(&mut self.state.time_max, 0.05..=0.98)
                        .text("Max dt (yr)")
                        .fixed_decimals(2),
                );
            }
        }

        ui.add_space(4.0);
        ui.add(
            egui::Slider::new(&mut self.state.rate_shift_bps, -200.0..=200.0)
                .text("Rate Shift (bps)")
                .fixed_decimals(0),
        );

        ui.horizontal(|ui| {
            ui.label("Grid:");
            for &steps in &[50_usize, 80, 100, 150] {
                ui.selectable_value(&mut self.state.grid_steps, steps, format!("{steps}"));
            }
        });
    }

    fn draw_display_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("3D Display").strong());
        ui.add(
            egui::Slider::new(&mut self.state.mesh_options.height_scale, 0.15..=1.40)
                .text("Height Scale")
                .fixed_decimals(2),
        );
        ui.checkbox(&mut self.state.show_surface_grid, "Surface Grid Overlay");
        ui.checkbox(
            &mut self.state.show_zero_contour,
            "Highlight Zero Contour (= 0)",
        );
        ui.checkbox(&mut self.state.show_ref_grid, "Reference Plane & Axes");
        ui.checkbox(
            &mut self.state.mesh_options.clamp_outliers,
            "Clamp Extreme Spikes (98.5%)",
        );

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("Reset Camera").clicked() {
                self.camera.reset();
            }
            if ui.button("Reset Scenario").clicked() {
                self.state = ScenarioState::default();
            }
        });
    }

    fn draw_bottom_hud(&self, ui: &mut egui::Ui) {
        let fps = if self.smoothed_frame_ms > 0.01 {
            1000.0 / self.smoothed_frame_ms
        } else {
            0.0
        };

        ui.horizontal(|ui| {
            ui.monospace(format!(
                "Compute: {:5.2} ms  |  Mesh: {:4.2} ms  |  Frame: {:5.2} ms ({:5.1} FPS)  |  Grid: {}x{}",
                self.last_compute_ms,
                self.last_mesh_ms,
                self.smoothed_frame_ms,
                fps,
                self.surface.nx(),
                self.surface.ny(),
            ));

            ui.separator();

            let scale = self.mesh.display_scale_abs;
            ui.monospace(format!("-{scale:.3}"));
            draw_colorbar(ui, Vec2::new(150.0, 14.0));
            ui.monospace(format!("+{scale:.3}"));

            ui.separator();
            ui.monospace(format!(
                "Raw [{:+.3}, {:+.3}]",
                self.surface.min_value, self.surface.max_value
            ));
        });
    }

    fn draw_viewport(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(available, Sense::click_and_drag());

        // Camera interaction
        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            self.camera.orbit(delta.x, delta.y);
        }
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            let delta = response.drag_delta();
            self.camera.pan(delta.x, delta.y);
        }
        if response.double_clicked() {
            self.camera.reset();
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.camera.zoom(scroll);
            }
        }

        // Deep trading-desk viewport background
        ui.painter()
            .rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(14, 18, 26));

        let aspect = (rect.width() / rect.height().max(1.0)).max(0.05);
        let vp = self.camera.view_proj(aspect);
        let eye = self.camera.eye_position();
        let grid_spacing = ((self.surface.nx().saturating_sub(1)) as f32 / 16.0).max(1.0);

        let uniform = CameraUniform {
            view_proj: vp.to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            display_params: [
                if self.state.show_surface_grid {
                    0.26
                } else {
                    0.0
                },
                if self.state.show_zero_contour {
                    1.0
                } else {
                    0.0
                },
                grid_spacing,
                0.0,
            ],
        };

        let callback = SurfacePaintCallback {
            uniform,
            mesh_gen: self.mesh_gen,
            mesh: Arc::clone(&self.mesh),
            grid_height_scale: self.state.mesh_options.height_scale,
            show_ref_grid: self.state.show_ref_grid,
        };

        ui.painter()
            .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

        draw_viewport_overlay(ui, rect, &self.surface, self.mesh.display_scale_abs);
    }
}

impl eframe::App for RiskVizApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt_ms = now.duration_since(self.last_frame_instant).as_secs_f64() * 1e3;
        self.last_frame_instant = now;
        if dt_ms > 0.0 && dt_ms < 500.0 {
            self.smoothed_frame_ms = 0.90 * self.smoothed_frame_ms + 0.10 * dt_ms;
        }

        egui::Panel::left("controls_panel")
            .resizable(true)
            .default_size(275.0)
            .min_size(230.0)
            .show(ui, |ui| {
                self.draw_side_panel(ui);
            });

        egui::Panel::bottom("hud_panel")
            .resizable(false)
            .show(ui, |ui| {
                self.draw_bottom_hud(ui);
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                self.draw_viewport(ui);
            });
    }
}

fn compute_surface(
    portfolio: &PortfolioSoA,
    base_market: &MarketData,
    state: ScenarioState,
) -> Result<(RiskSurface, f64), risk_core::DomainError> {
    let mut market = base_market.clone();
    if state.rate_shift_bps.abs() > 1e-9 {
        market.discount_curve = market
            .discount_curve
            .parallel_shift(state.rate_shift_bps * 1e-4)?;
    }

    let spot = AxisSpec::positive(state.spot_min, state.spot_max, state.grid_steps)?;
    let axes = match state.axis_mode {
        AxisMode::SpotVsVol => SurfaceAxes::SpotVsVol {
            spot,
            vol: AxisSpec::positive(
                state.vol_min_pct * 0.01,
                state.vol_max_pct * 0.01,
                state.grid_steps,
            )?,
            time_advance: TimeToMaturity::new(state.time_advance)?,
        },
        AxisMode::SpotVsTime => SurfaceAxes::SpotVsTime {
            spot,
            time_advance: AxisSpec::non_negative(0.0, state.time_max, state.grid_steps)?,
            vol: Volatility::new(state.fixed_vol_pct * 0.01)?,
        },
    };

    let t0 = Instant::now();
    let surface = evaluate_analytic_surface(portfolio, &market, &axes, state.metric);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((surface, elapsed_ms))
}

fn draw_colorbar(ui: &mut egui::Ui, size: Vec2) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();
    let segments = 32;
    let seg_w = rect.width() / segments as f32;
    for i in 0..segments {
        let t = -1.0 + 2.0 * (i as f32 + 0.5) / segments as f32;
        let x0 = rect.left() + i as f32 * seg_w;
        let seg_rect = Rect::from_min_max(
            egui::pos2(x0, rect.top()),
            egui::pos2(x0 + seg_w + 0.5, rect.bottom()),
        );
        painter.rect_filled(seg_rect, CornerRadius::ZERO, to_color32(diverging_rgb(t)));
    }
    // Center tick at 0
    let cx = rect.center().x;
    painter.line_segment(
        [egui::pos2(cx, rect.top()), egui::pos2(cx, rect.bottom())],
        Stroke::new(1.5, Color32::from_rgb(18, 22, 30)),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_gray(95)),
        egui::StrokeKind::Inside,
    );
}

fn draw_viewport_overlay(ui: &egui::Ui, rect: Rect, surface: &RiskSurface, scale_abs: f32) {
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
    painter.text(
        egui::pos2(rect.left() + pad, rect.top() + pad + 32.0),
        egui::Align2::LEFT_TOP,
        format!("Y: {} [±{scale_abs:.3}]", surface.metric.label()),
        font.clone(),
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

fn draw_portfolio_summary(ui: &mut egui::Ui) {
    ui.label(egui::RichText::new("Reference Issuer Portfolio").strong());
    ui.label(
        egui::RichText::new(
            "S0=100, Vol=20%, Curve 2.5%..3.8%, q=0.5%\n\
             Divs: 2.0 @ 0.25y, 2.0 @ 0.75y\n\
             • -10x 1Y 90-Put (downside)\n\
             • -50x 6M 95-Digital Put (pin-risk)\n\
             • Long 1Y 105-Call (Vega hedge)\n\
             • Short Underlying (Delta hedge)",
        )
        .small()
        .color(Color32::from_gray(175)),
    );
}

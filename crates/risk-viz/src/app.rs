//! Main `eframe`/`egui` application shell coupling `risk-core` evaluation to the `wgpu` 3D viewport.

use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Rect, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use glam::Vec3;
use risk_core::{
    DividendPolicy, Greeks, MarketData, NonNegativeAxis, PdeConfig, Portfolio, PositiveAxis, Rate,
    RiskMetric, RiskSurface, SurfaceAxes, TimeAdvance, Volatility, evaluate_analytic_surface,
    evaluate_pde_surface, price_portfolio_at_market, price_portfolio_pde_at_market,
    reference_market,
};

use crate::camera::OrbitCamera;
use crate::colormap::{diverging_rgb, to_color32};
use crate::mesh::{MeshOptions, SurfaceMesh, build_surface_mesh};
use crate::portfolio_manager::{PortfolioManager, PortfolioPreset};
use crate::renderer::{CameraUniform, SurfacePaintCallback};

/// Pricing engine selection (`PDE` supports all M3 exotics & exact cash dividends).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PricingEngine {
    Pde,
    Analytic,
}

/// PDE grid resolution preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PdeQuality {
    Interactive,
    Accurate,
}

/// Left-tail discrete cash dividend convention exposed in the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DividendTailMode {
    FlooredCash,
    ProportionalTail,
}

impl DividendTailMode {
    fn to_policy(self) -> DividendPolicy {
        match self {
            Self::FlooredCash => DividendPolicy::FlooredCash,
            Self::ProportionalTail => DividendPolicy::ProportionalTail {
                threshold_multiple: 2.0,
            },
        }
    }
}

/// Interactive axis layout mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AxisMode {
    SpotVsVol,
    SpotVsTime,
}

/// Scenario parameters whose changes require re-evaluating the `risk-core` surface.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ComputeParams {
    engine: PricingEngine,
    pde_quality: PdeQuality,
    dividend_tail: DividendTailMode,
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
}

impl ComputeParams {
    fn pde_config(self) -> PdeConfig {
        let base = match self.pde_quality {
            PdeQuality::Interactive => PdeConfig::interactive(),
            PdeQuality::Accurate => PdeConfig::accurate(),
        };
        base.with_dividend_policy(self.dividend_tail.to_policy())
    }
}

impl Default for ComputeParams {
    fn default() -> Self {
        Self {
            engine: PricingEngine::Pde,
            pde_quality: PdeQuality::Interactive,
            dividend_tail: DividendTailMode::FlooredCash,
            metric: RiskMetric::Gamma,
            axis_mode: AxisMode::SpotVsVol,
            spot_min: 70.0,
            spot_max: 130.0,
            vol_min_pct: 8.0,
            vol_max_pct: 45.0,
            fixed_vol_pct: 20.0,
            time_advance: 0.0,
            time_max: 0.95,
            rate_shift_bps: 0.0,
            grid_steps: 100,
        }
    }
}

/// Pure visual/rendering options (changes never re-run `risk-core` pricing).
#[derive(Debug, Clone, Copy, PartialEq)]
struct DisplayOptions {
    mesh_options: MeshOptions,
    show_surface_grid: bool,
    show_zero_contour: bool,
    show_ref_grid: bool,
}

impl Default for DisplayOptions {
    fn default() -> Self {
        Self {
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
    portfolio_manager: PortfolioManager,
    show_portfolio_manager: bool,
    portfolio: Portfolio,
    start_greeks: Greeks,
    compute: ComputeParams,
    display: DisplayOptions,
    playing_time: bool,
    time_play_speed: f64,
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
            .field("compute", &self.compute)
            .field("display", &self.display)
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
        let compute = ComputeParams::default();
        let display = DisplayOptions::default();
        let pde_cfg = compute.pde_config();
        let mut portfolio_manager = PortfolioManager::from_exotic_reference(&base_market, pde_cfg)
            .map_err(|e| e.to_string())?;
        let portfolio = portfolio_manager
            .build_portfolio(&base_market, true, pde_cfg)
            .map_err(|e| e.to_string())?;
        let start_greeks = price_portfolio_pde_at_market(&portfolio, &base_market, pde_cfg)
            .map_err(|e| e.to_string())?;

        let (surface, compute_ms) =
            compute_surface(&portfolio, &base_market, compute).map_err(|e| e.to_string())?;
        let mesh_t0 = Instant::now();
        let mesh = Arc::new(build_surface_mesh(&surface, display.mesh_options));
        let mesh_ms = mesh_t0.elapsed().as_secs_f64() * 1e3;

        Ok(Self {
            base_market,
            portfolio_manager,
            show_portfolio_manager: false,
            portfolio,
            start_greeks,
            compute,
            display,
            playing_time: false,
            time_play_speed: 0.20,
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

    fn effective_use_pde(&self) -> bool {
        self.compute.engine == PricingEngine::Pde || self.portfolio_manager.has_exotics()
    }

    fn rebuild_portfolio_and_surface(&mut self) {
        if self.portfolio_manager.has_exotics() {
            self.compute.engine = PricingEngine::Pde;
        }
        let use_pde = self.effective_use_pde();
        let pde_cfg = self.compute.pde_config();
        match self
            .portfolio_manager
            .build_portfolio(&self.base_market, use_pde, pde_cfg)
        {
            Ok(portfolio) => {
                let greeks_res = if use_pde || portfolio.has_exotics() {
                    price_portfolio_pde_at_market(&portfolio, &self.base_market, pde_cfg)
                } else if let Some(soa) = portfolio.try_to_soa() {
                    Ok(price_portfolio_at_market(&soa, &self.base_market))
                } else {
                    price_portfolio_pde_at_market(&portfolio, &self.base_market, pde_cfg)
                };
                match greeks_res {
                    Ok(g) => {
                        self.start_greeks = g;
                        self.portfolio = portfolio;
                        self.recompute_surface();
                    }
                    Err(err) => self.last_error = Some(err.to_string()),
                }
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
            }
        }
    }

    fn recompute_surface(&mut self) {
        match compute_surface(&self.portfolio, &self.base_market, self.compute) {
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
        self.mesh = Arc::new(build_surface_mesh(&self.surface, self.display.mesh_options));
        self.last_mesh_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.mesh_gen = self.mesh_gen.saturating_add(1);
    }

    fn draw_side_panel(&mut self, ui: &mut egui::Ui) {
        let prev_compute = self.compute;
        let prev_mesh_options = self.display.mesh_options;

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Risk Landscape");
            let subtitle = if self.effective_use_pde() {
                "1D PDE (CN + Rannacher) · M3"
            } else {
                "Analytic Black-Scholes · M1/M2"
            };
            ui.label(
                egui::RichText::new(subtitle)
                    .small()
                    .color(Color32::from_gray(160)),
            );
            ui.separator();

            self.draw_engine_controls(ui);
            ui.add_space(6.0);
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
            self.draw_portfolio_panel_summary(ui);
        });

        if self.compute != prev_compute {
            let pde_changed = self.compute.pde_quality != prev_compute.pde_quality
                || self.compute.dividend_tail != prev_compute.dividend_tail
                || self.compute.engine != prev_compute.engine;
            if pde_changed {
                let pde_cfg = self.compute.pde_config();
                let use_pde = self.effective_use_pde();
                let greeks_res = if use_pde || self.portfolio.has_exotics() {
                    price_portfolio_pde_at_market(&self.portfolio, &self.base_market, pde_cfg)
                } else if let Some(soa) = self.portfolio.try_to_soa() {
                    Ok(price_portfolio_at_market(&soa, &self.base_market))
                } else {
                    price_portfolio_pde_at_market(&self.portfolio, &self.base_market, pde_cfg)
                };
                if let Ok(g) = greeks_res {
                    self.start_greeks = g;
                }
            }
            self.recompute_surface();
        } else if self.display.mesh_options != prev_mesh_options {
            self.rebuild_mesh();
        }
    }

    fn draw_engine_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Pricing Engine").strong());
        let has_exotics = self.portfolio_manager.has_exotics();
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.compute.engine, PricingEngine::Pde, "PDE 1D");
            ui.add_enabled_ui(!has_exotics, |ui| {
                ui.selectable_value(
                    &mut self.compute.engine,
                    PricingEngine::Analytic,
                    "Analytic BS",
                )
                .on_disabled_hover_text(
                    "Current portfolio contains exotic legs (Barrier / RC / BRC) requiring PDE.",
                );
            });
        });

        if self.effective_use_pde() {
            ui.horizontal(|ui| {
                ui.label("Grid:");
                ui.selectable_value(
                    &mut self.compute.pde_quality,
                    PdeQuality::Interactive,
                    "Fast (120)",
                );
                ui.selectable_value(
                    &mut self.compute.pde_quality,
                    PdeQuality::Accurate,
                    "High (240)",
                );
            });
            ui.horizontal(|ui| {
                ui.label("Div Tail:");
                ui.selectable_value(
                    &mut self.compute.dividend_tail,
                    DividendTailMode::FlooredCash,
                    "Floored",
                );
                ui.selectable_value(
                    &mut self.compute.dividend_tail,
                    DividendTailMode::ProportionalTail,
                    "Prop (2x)",
                );
            });
        }
    }

    fn draw_metric_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Risk Metric").strong());
        egui::Grid::new("metric_grid")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                for (idx, &metric) in RiskMetric::ALL.iter().enumerate() {
                    let selected = self.compute.metric == metric;
                    let btn = egui::Button::selectable(selected, metric.label())
                        .min_size(Vec2::new(115.0, 24.0));
                    if ui.add(btn).clicked() {
                        self.compute.metric = metric;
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
            ui.selectable_value(
                &mut self.compute.axis_mode,
                AxisMode::SpotVsVol,
                "Spot x Vol",
            );
            ui.selectable_value(
                &mut self.compute.axis_mode,
                AxisMode::SpotVsTime,
                "Spot x Time",
            );
        });

        ui.add_space(6.0);
        ui.add(
            egui::Slider::new(
                &mut self.compute.spot_min,
                30.0..=(self.compute.spot_max - 5.0),
            )
            .text("Spot Min")
            .fixed_decimals(1),
        );
        ui.add(
            egui::Slider::new(
                &mut self.compute.spot_max,
                (self.compute.spot_min + 5.0)..=180.0,
            )
            .text("Spot Max")
            .fixed_decimals(1),
        );

        match self.compute.axis_mode {
            AxisMode::SpotVsVol => {
                ui.add(
                    egui::Slider::new(
                        &mut self.compute.vol_min_pct,
                        2.0..=(self.compute.vol_max_pct - 2.0),
                    )
                    .text("Vol Min (%)")
                    .fixed_decimals(1),
                );
                ui.add(
                    egui::Slider::new(
                        &mut self.compute.vol_max_pct,
                        (self.compute.vol_min_pct + 2.0)..=100.0,
                    )
                    .text("Vol Max (%)")
                    .fixed_decimals(1),
                );

                ui.add_space(4.0);
                self.draw_time_travel_controls(ui);
            }
            AxisMode::SpotVsTime => {
                ui.add(
                    egui::Slider::new(&mut self.compute.fixed_vol_pct, 5.0..=80.0)
                        .text("Flat Vol (%)")
                        .fixed_decimals(1),
                );
                ui.add(
                    egui::Slider::new(&mut self.compute.time_max, 0.05..=0.98)
                        .text("Max dt (yr)")
                        .fixed_decimals(2),
                );
            }
        }

        ui.add_space(4.0);
        ui.add(
            egui::Slider::new(&mut self.compute.rate_shift_bps, -200.0..=200.0)
                .text("Rate Shift (bps)")
                .fixed_decimals(0),
        );

        ui.horizontal(|ui| {
            ui.label("Grid:");
            for &steps in &[50_usize, 80, 100, 150] {
                ui.selectable_value(&mut self.compute.grid_steps, steps, format!("{steps}"));
            }
        });
    }

    fn draw_time_travel_controls(&mut self, ui: &mut egui::Ui) {
        ui.add(
            egui::Slider::new(&mut self.compute.time_advance, 0.0..=0.99)
                .text("Time dt (yr)")
                .fixed_decimals(3),
        );
        ui.horizontal(|ui| {
            let play_label = if self.playing_time { "Pause" } else { "Play" };
            if ui.button(play_label).clicked() {
                self.playing_time = !self.playing_time;
                if self.playing_time && self.compute.time_advance >= 0.985 {
                    self.compute.time_advance = 0.0;
                }
            }
            for &spd in &[0.10_f64, 0.20, 0.40] {
                ui.selectable_value(&mut self.time_play_speed, spd, format!("{spd:.2}x"));
            }
        });
        ui.horizontal_wrapped(|ui| {
            for (label, dt) in [
                ("t=0", 0.0),
                ("Pre-D1", 0.24),
                ("Post-D1", 0.26),
                ("Pin-6M", 0.49),
                ("Post-6M", 0.51),
                ("Pre-D2", 0.74),
                ("Post-D2", 0.76),
                ("Near-1Y", 0.98),
            ] {
                if ui.small_button(label).clicked() {
                    self.playing_time = false;
                    self.compute.time_advance = dt;
                }
            }
        });
    }

    fn draw_display_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("3D Display").strong());
        ui.add(
            egui::Slider::new(&mut self.display.mesh_options.height_scale, 0.15..=1.40)
                .text("Height Scale")
                .fixed_decimals(2),
        );
        ui.checkbox(&mut self.display.show_surface_grid, "Surface Grid Overlay");
        ui.checkbox(
            &mut self.display.show_zero_contour,
            "Highlight Zero Contour (= 0)",
        );
        ui.checkbox(&mut self.display.show_ref_grid, "Reference Plane & Axes");
        ui.checkbox(
            &mut self.display.mesh_options.clamp_outliers,
            "Clamp Extreme Spikes (98.5%)",
        );

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("Reset Camera").clicked() {
                self.camera.reset();
            }
            if ui.button("Reset Scenario").clicked() {
                self.compute = ComputeParams::default();
                self.display = DisplayOptions::default();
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
                if self.display.show_surface_grid {
                    0.26
                } else {
                    0.0
                },
                if self.display.show_zero_contour {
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
            grid_height_scale: self.display.mesh_options.height_scale,
            show_ref_grid: self.display.show_ref_grid,
        };

        ui.painter()
            .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

        if self.display.show_ref_grid {
            draw_3d_axis_labels(
                ui,
                rect,
                &self.camera,
                &self.surface,
                self.compute.axis_mode,
                self.display.mesh_options.height_scale,
                self.mesh.display_scale_abs,
            );
        }
        draw_start_point_marker(
            ui,
            rect,
            &self.camera,
            &self.surface,
            &self.base_market,
            self.compute.axis_mode,
            self.display.mesh_options.height_scale,
            self.mesh.display_scale_abs,
        );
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

        // Animated time-travel scrubbing in SpotVsVol mode
        if self.playing_time && self.compute.axis_mode == AxisMode::SpotVsVol {
            let dt_yr = (dt_ms.clamp(0.0, 100.0) * 1e-3) * self.time_play_speed;
            if dt_yr > 0.0 {
                let next_t = self.compute.time_advance + dt_yr;
                if next_t >= 0.99 {
                    self.compute.time_advance = 0.99;
                    self.playing_time = false;
                } else {
                    self.compute.time_advance = next_t;
                }
                self.recompute_surface();
            }
            ui.ctx().request_repaint();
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

        let use_pde = self.effective_use_pde();
        let pde_cfg = self.compute.pde_config();
        if self.portfolio_manager.show_window(
            ui.ctx(),
            &mut self.show_portfolio_manager,
            &self.base_market,
            self.start_greeks,
            use_pde,
            pde_cfg,
        ) {
            self.rebuild_portfolio_and_surface();
        }
    }
}

fn compute_surface(
    portfolio: &Portfolio,
    base_market: &MarketData,
    params: ComputeParams,
) -> Result<(RiskSurface, f64), risk_core::DomainError> {
    let mut market = base_market.clone();
    if params.rate_shift_bps.abs() > 1e-9 {
        let shift = Rate::new(params.rate_shift_bps * 1e-4)?;
        market.discount_curve = market.discount_curve.parallel_shift(shift)?;
    }

    let spot = PositiveAxis::new(params.spot_min, params.spot_max, params.grid_steps)?;
    let axes = match params.axis_mode {
        AxisMode::SpotVsVol => SurfaceAxes::SpotVsVol {
            spot,
            vol: PositiveAxis::new(
                params.vol_min_pct * 0.01,
                params.vol_max_pct * 0.01,
                params.grid_steps,
            )?,
            time_advance: TimeAdvance::new(params.time_advance)?,
        },
        AxisMode::SpotVsTime => SurfaceAxes::SpotVsTime {
            spot,
            time_advance: NonNegativeAxis::new(0.0, params.time_max, params.grid_steps)?,
            vol: Volatility::new(params.fixed_vol_pct * 0.01)?,
        },
    };

    let t0 = Instant::now();
    let surface = if params.engine == PricingEngine::Pde || portfolio.has_exotics() {
        evaluate_pde_surface(
            portfolio,
            &market,
            &axes,
            params.metric,
            params.pde_config(),
        )?
    } else if let Some(soa) = portfolio.try_to_soa() {
        evaluate_analytic_surface(&soa, &market, &axes, params.metric)
    } else {
        evaluate_pde_surface(
            portfolio,
            &market,
            &axes,
            params.metric,
            params.pde_config(),
        )?
    };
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
fn draw_3d_axis_labels(
    ui: &egui::Ui,
    rect: Rect,
    camera: &OrbitCamera,
    surface: &RiskSurface,
    axis_mode: AxisMode,
    height_scale: f32,
    scale_abs: f32,
) {
    let painter = ui.painter().with_clip_rect(rect);
    let bg = Color32::from_rgba_unmultiplied(12, 16, 24, 210);
    let tick_font = egui::FontId::monospace(11.0);
    let title_font = egui::FontId::proportional(13.0);

    let x_col = Color32::from_rgb(248, 128, 118);
    let z_col = Color32::from_rgb(92, 224, 212);
    let y_col = Color32::from_rgb(250, 218, 102);

    let x_min = surface.x_axis.first().copied().unwrap_or(0.0);
    let x_max = surface.x_axis.last().copied().unwrap_or(1.0);
    let z_min = surface.y_axis.first().copied().unwrap_or(0.0);
    let z_max = surface.y_axis.last().copied().unwrap_or(1.0);

    // X-axis (Spot) ticks along z = -1.16
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let world = Vec3::new(-1.0 + 2.0 * frac, 0.0, -1.16);
        let val = x_min + frac * (x_max - x_min);
        if let Some(p) = camera.project_to_screen(world, rect) {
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
    if let Some(p) = camera.project_to_screen(Vec3::new(1.26, 0.0, -1.0), rect) {
        paint_pill_label(&painter, p, "Spot ->", title_font.clone(), x_col, bg, x_col);
    }

    // Z-axis (Vol or Time) ticks along x = -1.18
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let world = Vec3::new(-1.18, 0.0, -1.0 + 2.0 * frac);
        let val = z_min + frac * (z_max - z_min);
        let label = match axis_mode {
            AxisMode::SpotVsVol => format!("{:.0}%", val * 100.0),
            AxisMode::SpotVsTime => format!("{val:.2}y"),
        };
        if let Some(p) = camera.project_to_screen(world, rect) {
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
    let z_title = match axis_mode {
        AxisMode::SpotVsVol => "Vol ->",
        AxisMode::SpotVsTime => "Time ->",
    };
    if let Some(p) = camera.project_to_screen(Vec3::new(-1.0, 0.0, 1.26), rect) {
        paint_pill_label(&painter, p, z_title, title_font.clone(), z_col, bg, z_col);
    }

    // Y-axis (Metric height): -scale, highlighted 0, +scale
    let h = height_scale.max(0.1);
    for (y_world, label, is_zero) in [
        (-h, format!("-{scale_abs:.2}"), false),
        (0.0, "0".to_owned(), true),
        (h, format!("+{scale_abs:.2}"), false),
    ] {
        let world = Vec3::new(-1.14, y_world, -1.14);
        if let Some(p) = camera.project_to_screen(world, rect) {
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
            paint_pill_label(&painter, p, &label, tick_font.clone(), fg, pill_bg, border);
        }
    }
    if let Some(p) = camera.project_to_screen(Vec3::new(-1.0, h * 1.28, -1.0), rect) {
        paint_pill_label(
            &painter,
            p,
            &format!("{} ^", surface.metric.label()),
            title_font,
            y_col,
            bg,
            y_col,
        );
    }
}

/// Projects a clear marker onto the 3D surface at the portfolio's reference starting point
/// `(S0, Vol0)` or `(S0, t=0)` whenever it lies inside the current grid.
#[allow(clippy::too_many_arguments)]
fn draw_start_point_marker(
    ui: &egui::Ui,
    rect: Rect,
    camera: &OrbitCamera,
    surface: &RiskSurface,
    base_market: &MarketData,
    axis_mode: AxisMode,
    height_scale: f32,
    scale_abs: f32,
) {
    let x_min = surface.x_axis.first().copied().unwrap_or(0.0);
    let x_max = surface.x_axis.last().copied().unwrap_or(1.0);
    let z_min = surface.y_axis.first().copied().unwrap_or(0.0);
    let z_max = surface.y_axis.last().copied().unwrap_or(1.0);

    let ref_x = base_market.spot.value() as f32;
    let (ref_z, tag) = match axis_mode {
        AxisMode::SpotVsVol => {
            let v = base_market.flat_vol.value() as f32;
            (v, format!("Start ({ref_x:.0}, {:.0}%)", v * 100.0))
        }
        AxisMode::SpotVsTime => (0.0_f32, format!("Start ({ref_x:.0}, t=0)")),
    };

    if ref_x < x_min || ref_x > x_max || ref_z < z_min || ref_z > z_max {
        return;
    }

    let fx = ((ref_x - x_min) / (x_max - x_min).max(1e-6)).clamp(0.0, 1.0);
    let fz = ((ref_z - z_min) / (z_max - z_min).max(1e-6)).clamp(0.0, 1.0);
    let raw_val = sample_surface(surface, fx, fz);
    let signed_norm = (raw_val / scale_abs.max(1e-12)).clamp(-1.0, 1.0);

    let world = Vec3::new(-1.0 + 2.0 * fx, signed_norm * height_scale, -1.0 + 2.0 * fz);

    if let Some(p) = camera.project_to_screen(world, rect) {
        let painter = ui.painter().with_clip_rect(rect);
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

impl RiskVizApp {
    fn draw_portfolio_panel_summary(&mut self, ui: &mut egui::Ui) {
        let title = match self.portfolio_manager.preset() {
            PortfolioPreset::ExoticIssuer => "Portfolio (Exotic M3)",
            PortfolioPreset::AnalyticRef => "Portfolio (Analytic M1)",
            PortfolioPreset::Custom => "Portfolio (Custom)",
        };
        ui.label(egui::RichText::new(title).strong());

        let hedge_status = match (
            self.portfolio_manager.has_vega_hedge(),
            self.portfolio_manager.has_delta_hedge(),
        ) {
            (true, true) => "Delta + Vega hedged",
            (false, true) => "Delta hedged",
            (true, false) => "Vega hedged",
            (false, false) => "Unhedged",
        };
        ui.label(
            egui::RichText::new(format!(
                "{} legs | {}\nDelta {:+.2} | Vega {:+.2} | Gamma {:+.3}",
                self.portfolio_manager.user_leg_count(),
                hedge_status,
                self.start_greeks.delta,
                self.start_greeks.vega,
                self.start_greeks.gamma,
            ))
            .small()
            .color(Color32::from_gray(175)),
        );

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let label = if self.show_portfolio_manager {
                "Hide Manager"
            } else {
                "Portfolio Manager..."
            };
            if ui.button(label).clicked() {
                self.show_portfolio_manager = !self.show_portfolio_manager;
            }
            if self.portfolio_manager.preset() != PortfolioPreset::ExoticIssuer
                && ui.button("Exotic M3").clicked()
            {
                let pde_cfg = self.compute.pde_config();
                match self
                    .portfolio_manager
                    .reset_to_exotic_reference(&self.base_market, pde_cfg)
                {
                    Ok(()) => self.rebuild_portfolio_and_surface(),
                    Err(err) => self.last_error = Some(err.to_string()),
                }
            }
        });
    }
}

//! Main `eframe`/`egui` application shell coupling `risk-core` evaluation to the `wgpu` 3D viewport.

use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Sense, Vec2};
use eframe::egui_wgpu;
use risk_core::{
    AtmVarianceCurve, CashDividend, DividendPolicy, DividendSchedule, Greeks, ImpliedVolSurface,
    LocalVolConfig, LocalVolDiagnostics, LocalVolSurface, MarketData, NonNegativeAxis, PdeConfig,
    Portfolio, PositiveAxis, PricingEngine as CorePricingEngine, Rate, RiskMetric, RiskSurface,
    SsviParams, SurfaceAxes, TimeAdvance, VolStickyRule, Volatility, evaluate_implied_vol_surface,
    evaluate_local_vol_surface, evaluate_surface, price_portfolio_with_engine, reference_market,
};

use crate::camera::OrbitCamera;
use crate::mesh::{DisplayScale, MeshOptions, SurfaceMesh, build_surface_mesh};
use crate::methodology::{MethodologyContext, draw_methodology_tab};
use crate::overlay::{
    AxisMode, OverlayContext, draw_3d_axis_labels, draw_colorbar, draw_start_point_marker,
    draw_viewport_overlay,
};
use crate::portfolio_manager::{PortfolioManager, PortfolioPreset};
use crate::renderer::{CameraUniform, SurfacePaintCallback};
use crate::worker::{ComputeRequest, ComputeWorker, ReadySurface};

/// Active tab in the left sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SidePanelTab {
    #[default]
    Controls,
    Methodology,
}

/// UI engine selection (`PDE` supports all M3 exotics & exact cash dividends).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineChoice {
    Pde,
    Analytic,
}

/// PDE grid resolution preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdeQuality {
    Interactive,
    Accurate,
}

/// Left-tail discrete cash dividend convention exposed in the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DividendTailMode {
    FlooredCash,
    ProportionalTail,
}

/// Volatility model toggle (`Flat Vol` vs. `Dupire Local Vol`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VolModelChoice {
    Flat,
    DupireLocalVol,
}

/// Selectable 3D surface displayed in the central viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurfaceViewMode {
    PortfolioRisk,
    ImpliedVol,
    LocalVol,
}

impl DividendTailMode {
    fn to_policy(self) -> DividendPolicy {
        match self {
            Self::FlooredCash => DividendPolicy::FlooredCash,
            Self::ProportionalTail => DividendPolicy::proportional_tail_default(),
        }
    }
}

/// Scenario parameters whose changes require re-evaluating the `risk-core` surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ComputeParams {
    pub(crate) engine: EngineChoice,
    pde_quality: PdeQuality,
    dividend_tail: DividendTailMode,
    pub(crate) vol_model: VolModelChoice,
    view_mode: SurfaceViewMode,
    sticky_rule: VolStickyRule,
    ssvi_term_structure: bool,
    ssvi_atm_vol_pct: f64,
    ssvi_rho: f64,
    ssvi_eta: f64,
    ssvi_gamma: f64,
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
    pub(crate) grid_steps: usize,
}

impl ComputeParams {
    fn pde_config(self) -> PdeConfig {
        let base = match self.pde_quality {
            PdeQuality::Interactive => PdeConfig::interactive(),
            PdeQuality::Accurate => PdeConfig::accurate(),
        };
        base.with_dividend_policy(self.dividend_tail.to_policy())
            .with_sticky_rule(self.sticky_rule)
    }

    fn core_engine(self, force_pde: bool) -> CorePricingEngine {
        if force_pde
            || self.engine == EngineChoice::Pde
            || self.vol_model == VolModelChoice::DupireLocalVol
        {
            CorePricingEngine::Pde(self.pde_config())
        } else {
            CorePricingEngine::Analytic
        }
    }

    pub(crate) fn overlay_axis_mode(self) -> AxisMode {
        if self.vol_model == VolModelChoice::DupireLocalVol {
            match self.view_mode {
                SurfaceViewMode::ImpliedVol => AxisMode::StrikeVsMaturity,
                SurfaceViewMode::LocalVol => AxisMode::SpotVsTime,
                SurfaceViewMode::PortfolioRisk => self.axis_mode,
            }
        } else {
            self.axis_mode
        }
    }
}

impl Default for ComputeParams {
    fn default() -> Self {
        let eq = SsviParams::reference_equity();
        Self {
            engine: EngineChoice::Pde,
            pde_quality: PdeQuality::Interactive,
            dividend_tail: DividendTailMode::FlooredCash,
            vol_model: VolModelChoice::DupireLocalVol,
            view_mode: SurfaceViewMode::PortfolioRisk,
            sticky_rule: VolStickyRule::StickyStrike,
            ssvi_term_structure: true,
            ssvi_atm_vol_pct: 20.0,
            ssvi_rho: eq.rho(),
            ssvi_eta: eq.eta(),
            ssvi_gamma: eq.gamma(),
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

/// Editable row for a discrete cash dividend in the side-panel editor.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DividendDraft {
    ex_time: f64,
    amount: f64,
}

impl DividendDraft {
    fn from_schedule(schedule: &DividendSchedule) -> Vec<Self> {
        schedule
            .as_slice()
            .iter()
            .map(|d| Self {
                ex_time: d.ex_time(),
                amount: d.amount(),
            })
            .collect()
    }
}

/// Tracks independent UI validation, surface-worker, and Greeks-worker error messages so
/// completing an unrelated background job never masks or clears another active error.
#[derive(Debug, Default)]
struct AppErrorState {
    sync: Option<String>,
    surface: Option<String>,
    greeks: Option<String>,
}

impl AppErrorState {
    fn set_sync_error(&mut self, msg: String) {
        self.sync = Some(msg);
    }

    fn clear_sync_error(&mut self) {
        self.sync = None;
    }

    fn set_surface_error(&mut self, msg: String) {
        self.surface = Some(msg);
    }

    fn clear_surface_error(&mut self) {
        self.surface = None;
    }

    fn set_greeks_error(&mut self, msg: String) {
        self.greeks = Some(msg);
    }

    fn clear_greeks_error(&mut self) {
        self.greeks = None;
    }

    fn active(&self) -> Option<&str> {
        self.sync
            .as_deref()
            .or(self.surface.as_deref())
            .or(self.greeks.as_deref())
    }
}

/// Real-time 3D portfolio risk landscape application.
pub struct RiskVizApp {
    base_market: MarketData,
    effective_market: MarketData,
    dividend_drafts: Vec<DividendDraft>,
    portfolio_manager: PortfolioManager,
    show_portfolio_manager: bool,
    portfolio: Arc<Portfolio>,
    start_greeks: Greeks,
    compute: ComputeParams,
    display: DisplayOptions,
    active_tab: SidePanelTab,
    playing_time: bool,
    time_play_speed: f64,
    camera: OrbitCamera,
    worker: ComputeWorker,
    latest_job_id: u64,
    completed_job_id: u64,
    surface: RiskSurface,
    surface_axis_mode: AxisMode,
    surface_market: MarketData,
    mesh: Arc<SurfaceMesh>,
    mesh_gen: u64,
    last_lv_diag: Option<LocalVolDiagnostics>,
    last_compute_ms: f64,
    last_mesh_ms: f64,
    smoothed_frame_ms: f64,
    last_frame_instant: Instant,
    errors: AppErrorState,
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
    pub fn try_new(egui_ctx: egui::Context) -> Result<Self, String> {
        let base_market = reference_market().map_err(|e| e.to_string())?;
        let dividend_drafts = DividendDraft::from_schedule(&base_market.dividends);
        let compute = ComputeParams::default();
        let display = DisplayOptions::default();
        let pde_cfg = compute.pde_config();
        let engine = CorePricingEngine::Pde(pde_cfg);
        let init_market =
            build_effective_market(&base_market, compute).map_err(|e| e.to_string())?;
        let mut portfolio_manager = PortfolioManager::from_exotic_reference(&init_market, pde_cfg)
            .map_err(|e| e.to_string())?;
        let portfolio = Arc::new(
            portfolio_manager
                .build_portfolio(&init_market, engine)
                .map_err(|e| e.to_string())?,
        );
        let start_greeks =
            price_portfolio_with_engine(&portfolio, &init_market, TimeAdvance::ZERO, engine)
                .map_err(|e| e.to_string())?;

        let (surface, compute_ms) = compute_surface(&portfolio, &init_market, compute, engine)
            .map_err(|e| e.to_string())?;
        let last_lv_diag = compute_lv_diagnostics(&init_market, compute);
        let mesh_t0 = Instant::now();
        let mesh = Arc::new(build_surface_mesh(&surface, display.mesh_options));
        let mesh_ms = mesh_t0.elapsed().as_secs_f64() * 1e3;
        let worker = ComputeWorker::try_new(egui_ctx)?;
        let surface_axis_mode = compute.overlay_axis_mode();
        let surface_market = init_market.clone();

        Ok(Self {
            base_market,
            effective_market: init_market,
            dividend_drafts,
            portfolio_manager,
            show_portfolio_manager: false,
            portfolio,
            start_greeks,
            compute,
            display,
            active_tab: SidePanelTab::Controls,
            playing_time: false,
            time_play_speed: 0.20,
            camera: OrbitCamera::default(),
            worker,
            latest_job_id: 0,
            completed_job_id: 0,
            surface,
            surface_axis_mode,
            surface_market,
            mesh,
            mesh_gen: 1,
            last_lv_diag,
            last_compute_ms: compute_ms,
            last_mesh_ms: mesh_ms,
            smoothed_frame_ms: 16.6,
            last_frame_instant: Instant::now(),
            errors: AppErrorState::default(),
        })
    }

    fn effective_use_pde(&self) -> bool {
        self.compute.engine == EngineChoice::Pde
            || self.portfolio_manager.has_exotics()
            || self.compute.vol_model == VolModelChoice::DupireLocalVol
    }

    fn core_engine(&self) -> CorePricingEngine {
        self.compute
            .core_engine(self.portfolio_manager.has_exotics())
    }

    fn sync_effective_market(&mut self) -> bool {
        match build_effective_market(&self.base_market, self.compute) {
            Ok(m) => {
                self.effective_market = m;
                true
            }
            Err(err) => {
                self.errors.set_sync_error(err.to_string());
                false
            }
        }
    }

    fn is_computing(&self) -> bool {
        self.latest_job_id > self.completed_job_id
    }

    fn enqueue_compute(&mut self, recompute_greeks: bool) {
        if !self.sync_effective_market() {
            return;
        }
        self.errors.clear_sync_error();
        self.latest_job_id = self.latest_job_id.saturating_add(1);
        self.worker.submit(ComputeRequest {
            job_id: self.latest_job_id,
            portfolio: Arc::clone(&self.portfolio),
            market: self.effective_market.clone(),
            params: self.compute,
            engine: self.core_engine(),
            mesh_options: self.display.mesh_options,
            recompute_greeks,
        });
    }

    fn poll_worker(&mut self) {
        let mut latest_surface_result: Option<Result<ReadySurface, String>> = None;
        for resp in self.worker.drain_responses() {
            self.completed_job_id = self.completed_job_id.max(resp.job_id);
            if let Some(greeks_res) = resp.start_greeks {
                match greeks_res {
                    Ok(g) => {
                        self.start_greeks = g;
                        self.errors.clear_greeks_error();
                    }
                    Err(err) => self.errors.set_greeks_error(err),
                }
            }
            latest_surface_result = Some(resp.surface_result);
        }

        if let Some(surface_res) = latest_surface_result {
            match surface_res {
                Ok(ready) => {
                    self.surface = ready.surface;
                    self.surface_axis_mode = ready.axis_mode;
                    self.surface_market = ready.market;
                    self.last_lv_diag = ready.lv_diag;
                    self.last_compute_ms = ready.compute_ms;
                    self.errors.clear_surface_error();
                    if ready.mesh_options == self.display.mesh_options {
                        self.mesh = ready.mesh;
                        self.last_mesh_ms = ready.mesh_ms;
                        self.mesh_gen = self.mesh_gen.saturating_add(1);
                    } else {
                        self.rebuild_mesh();
                    }
                }
                Err(err) => {
                    self.errors.set_surface_error(err);
                }
            }
        }
    }

    fn rebuild_portfolio_and_surface(&mut self) {
        if self.portfolio_manager.has_exotics()
            || self.compute.vol_model == VolModelChoice::DupireLocalVol
        {
            self.compute.engine = EngineChoice::Pde;
        }
        if !self.sync_effective_market() {
            return;
        }
        let engine = self.core_engine();
        match self
            .portfolio_manager
            .build_portfolio(&self.effective_market, engine)
        {
            Ok(portfolio) => {
                self.portfolio = Arc::new(portfolio);
                self.enqueue_compute(true);
            }
            Err(err) => {
                self.errors.set_sync_error(err.to_string());
            }
        }
    }

    fn rebuild_mesh(&mut self) {
        let t0 = Instant::now();
        self.mesh = Arc::new(build_surface_mesh(&self.surface, self.display.mesh_options));
        self.last_mesh_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.mesh_gen = self.mesh_gen.saturating_add(1);
    }

    fn methodology_context(&self) -> MethodologyContext<'_> {
        MethodologyContext {
            engine: self.compute.engine,
            effective_use_pde: self.effective_use_pde(),
            forced_by_exotics: self.portfolio_manager.has_exotics(),
            pde_quality: self.compute.pde_quality,
            pde_config: self.compute.pde_config(),
            vol_model: self.compute.vol_model,
            view_mode: self.compute.view_mode,
            sticky_rule: self.compute.sticky_rule,
            ssvi_term_structure: self.compute.ssvi_term_structure,
            ssvi_atm_vol_pct: self.compute.ssvi_atm_vol_pct,
            ssvi_rho: self.compute.ssvi_rho,
            ssvi_eta: self.compute.ssvi_eta,
            ssvi_gamma: self.compute.ssvi_gamma,
            fixed_vol_pct: self.compute.fixed_vol_pct,
            metric: self.compute.metric,
            axis_mode: self.compute.overlay_axis_mode(),
            time_advance: self.compute.time_advance,
            rate_shift_bps: self.compute.rate_shift_bps,
            grid_steps: self.compute.grid_steps,
            spot_ref: self.effective_market.spot.value(),
            dividends: &self.effective_market.dividends,
            lv_diag: self.last_lv_diag,
            instrument_count: self.portfolio.len(),
        }
    }

    fn draw_side_panel(&mut self, ui: &mut egui::Ui) {
        let prev_compute = self.compute;
        let prev_mesh_options = self.display.mesh_options;

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Risk Landscape");
            let subtitle = if self.compute.vol_model == VolModelChoice::DupireLocalVol {
                "1D PDE + Dupire Local Vol · SIMD"
            } else if self.effective_use_pde() {
                "1D PDE (CN + Rannacher) · SIMD"
            } else {
                "Analytic Black-Scholes (SoA)"
            };
            ui.label(
                egui::RichText::new(subtitle)
                    .small()
                    .color(Color32::from_gray(160)),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.active_tab, SidePanelTab::Controls, "Controls");
                ui.selectable_value(
                    &mut self.active_tab,
                    SidePanelTab::Methodology,
                    "Methodology",
                );
            });
            ui.separator();

            match self.active_tab {
                SidePanelTab::Controls => {
                    self.draw_engine_controls(ui);
                    ui.add_space(6.0);
                    ui.separator();

                    self.draw_vol_model_controls(ui);
                    ui.add_space(6.0);
                    ui.separator();

                    self.draw_metric_controls(ui);
                    ui.add_space(8.0);
                    ui.separator();

                    self.draw_scenario_controls(ui);
                    ui.add_space(6.0);
                    ui.separator();

                    self.draw_dividend_controls(ui);
                    ui.add_space(6.0);
                    ui.separator();

                    self.draw_display_controls(ui);

                    if let Some(err) = self.errors.active() {
                        ui.add_space(6.0);
                        ui.colored_label(Color32::from_rgb(240, 90, 90), format!("Error: {err}"));
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    self.draw_portfolio_panel_summary(ui);
                }
                SidePanelTab::Methodology => {
                    let ctx = self.methodology_context();
                    draw_methodology_tab(ui, &ctx);
                }
            }
        });

        if self.compute != prev_compute {
            if self.compute.vol_model == VolModelChoice::DupireLocalVol {
                self.compute.engine = EngineChoice::Pde;
            }
            let greeks_changed = self.compute.pde_quality != prev_compute.pde_quality
                || self.compute.dividend_tail != prev_compute.dividend_tail
                || self.compute.engine != prev_compute.engine
                || self.compute.vol_model != prev_compute.vol_model
                || self.compute.sticky_rule != prev_compute.sticky_rule
                || self.compute.ssvi_term_structure != prev_compute.ssvi_term_structure
                || (self.compute.ssvi_atm_vol_pct - prev_compute.ssvi_atm_vol_pct).abs() > 1e-9
                || (self.compute.ssvi_rho - prev_compute.ssvi_rho).abs() > 1e-9
                || (self.compute.ssvi_eta - prev_compute.ssvi_eta).abs() > 1e-9
                || (self.compute.ssvi_gamma - prev_compute.ssvi_gamma).abs() > 1e-9
                || (self.compute.rate_shift_bps - prev_compute.rate_shift_bps).abs() > 1e-9;
            self.enqueue_compute(greeks_changed);
        } else if self.display.mesh_options != prev_mesh_options {
            self.rebuild_mesh();
        }
    }

    fn draw_vol_model_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Volatility Model").strong());
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.compute.vol_model,
                VolModelChoice::Flat,
                "Flat Vol",
            );
            ui.selectable_value(
                &mut self.compute.vol_model,
                VolModelChoice::DupireLocalVol,
                "Dupire Local Vol",
            );
        });

        if self.compute.vol_model != VolModelChoice::DupireLocalVol {
            self.compute.view_mode = SurfaceViewMode::PortfolioRisk;
            return;
        }

        ui.horizontal(|ui| {
            ui.label("View:");
            ui.selectable_value(
                &mut self.compute.view_mode,
                SurfaceViewMode::PortfolioRisk,
                "Risk",
            );
            ui.selectable_value(
                &mut self.compute.view_mode,
                SurfaceViewMode::ImpliedVol,
                "Implied Vol",
            );
            ui.selectable_value(
                &mut self.compute.view_mode,
                SurfaceViewMode::LocalVol,
                "Local Vol",
            );
        });

        ui.horizontal(|ui| {
            ui.label("Rule:");
            ui.selectable_value(
                &mut self.compute.sticky_rule,
                VolStickyRule::StickyStrike,
                "Strike",
            )
            .on_hover_text("Sticky-Strike: IV(K, T) stays fixed at each strike as Spot moves.");
            ui.selectable_value(
                &mut self.compute.sticky_rule,
                VolStickyRule::StickyDelta,
                "Delta",
            )
            .on_hover_text("Sticky-Delta: IV(y, T) stays fixed at log-moneyness as Spot moves.");
            ui.selectable_value(
                &mut self.compute.sticky_rule,
                VolStickyRule::StickyLocalVol,
                "Local Vol",
            )
            .on_hover_text("Sticky-Local-Vol: fixed Dupire sigma_loc(S, t) surface (fastest).");
        });

        self.draw_ssvi_sliders(ui);
        self.draw_lv_diagnostics(ui);
    }

    fn draw_ssvi_sliders(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("ATM Curve:");
            ui.selectable_value(&mut self.compute.ssvi_term_structure, false, "Flat");
            ui.selectable_value(&mut self.compute.ssvi_term_structure, true, "Term Struct");
        });
        ui.add(
            egui::Slider::new(&mut self.compute.ssvi_atm_vol_pct, 5.0..=60.0)
                .text("ATM Vol (%)")
                .fixed_decimals(1),
        );
        ui.add(
            egui::Slider::new(&mut self.compute.ssvi_rho, -0.85..=0.50)
                .text("Skew (rho)")
                .fixed_decimals(2),
        );
        ui.add(
            egui::Slider::new(&mut self.compute.ssvi_gamma, 0.15..=0.50)
                .text("Decay (gamma)")
                .fixed_decimals(2),
        );
        let max_eta =
            SsviParams::max_arbitrage_free_eta(self.compute.ssvi_rho, self.compute.ssvi_gamma);
        if self.compute.ssvi_eta > max_eta {
            self.compute.ssvi_eta = max_eta;
        }
        ui.add(
            egui::Slider::new(&mut self.compute.ssvi_eta, 0.0..=max_eta)
                .text("Smile (eta)")
                .fixed_decimals(2),
        );

        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Flat").clicked() {
                self.compute.ssvi_rho = 0.0;
                self.compute.ssvi_eta = 0.0;
                self.compute.ssvi_gamma = 0.50;
            }
            if ui.small_button("Equity").clicked() {
                let eq = SsviParams::reference_equity();
                self.compute.ssvi_rho = eq.rho();
                self.compute.ssvi_eta = eq.eta();
                self.compute.ssvi_gamma = eq.gamma();
            }
            if ui.small_button("Crash").clicked() {
                self.compute.ssvi_rho = -0.78;
                self.compute.ssvi_eta = 1.05;
                self.compute.ssvi_gamma = 0.50;
            }
            if ui.small_button("Sym").clicked() {
                self.compute.ssvi_rho = 0.0;
                self.compute.ssvi_eta = 0.85;
                self.compute.ssvi_gamma = 0.45;
            }
        });
    }

    fn draw_lv_diagnostics(&self, ui: &mut egui::Ui) {
        let Some(diag) = self.last_lv_diag else {
            return;
        };
        let (status, color) = if diag.is_clean() {
            ("No-Arb OK".to_owned(), Color32::from_rgb(90, 215, 130))
        } else {
            let regs = diag.denom_regularizations
                + diag.calendar_clamps
                + diag.floor_clamps
                + diag.cap_clamps;
            (format!("Reg: {regs}"), Color32::from_rgb(245, 190, 75))
        };
        ui.horizontal(|ui| {
            ui.colored_label(color, egui::RichText::new(status).small().strong());
            ui.label(
                egui::RichText::new(format!(
                    "LV [{:.1}%..{:.1}%] | g_min {:.3}",
                    diag.min_local_vol * 100.0,
                    diag.max_local_vol * 100.0,
                    diag.min_butterfly_denom,
                ))
                .small()
                .color(Color32::from_gray(165)),
            );
        });
    }

    fn draw_engine_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Pricing Engine").strong());
        let force_pde = self.portfolio_manager.has_exotics()
            || self.compute.vol_model == VolModelChoice::DupireLocalVol;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.compute.engine, EngineChoice::Pde, "PDE 1D");
            ui.add_enabled_ui(!force_pde, |ui| {
                ui.selectable_value(
                    &mut self.compute.engine,
                    EngineChoice::Analytic,
                    "Analytic BS",
                )
                .on_disabled_hover_text(
                    "Current portfolio (exotics) or Dupire Local Volatility requires the 1D PDE engine.",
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
            AxisMode::SpotVsTime | AxisMode::StrikeVsMaturity => {
                if self.compute.vol_model == VolModelChoice::Flat {
                    ui.add(
                        egui::Slider::new(&mut self.compute.fixed_vol_pct, 5.0..=80.0)
                            .text("Flat Vol (%)")
                            .fixed_decimals(1),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(format!(
                            "ATM Vol: {:.1}% (controlled above)",
                            self.compute.ssvi_atm_vol_pct
                        ))
                        .small()
                        .color(Color32::from_gray(160)),
                    );
                }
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
        let presets = self.time_travel_presets();
        ui.horizontal_wrapped(|ui| {
            for (label, dt) in presets {
                if ui.small_button(label).clicked() {
                    self.playing_time = false;
                    self.compute.time_advance = dt;
                }
            }
        });
    }

    /// Derives time-travel jump buttons dynamically from the market dividend schedule
    /// and portfolio maturities so custom portfolios always show relevant event dates.
    fn time_travel_presets(&self) -> Vec<(String, f64)> {
        let mut events: Vec<(f64, String)> = vec![(0.0, "t=0".to_owned())];

        for (idx, div) in self.base_market.dividends.as_slice().iter().enumerate() {
            let t = div.ex_time();
            if t > 0.02 && t < 0.98 {
                let n = idx + 1;
                events.push(((t - 0.01).max(0.0), format!("Pre-D{n}")));
                events.push(((t + 0.01).min(0.99), format!("Post-D{n}")));
            }
        }

        let mut maturities: Vec<f64> = self
            .portfolio
            .positions()
            .iter()
            .map(|p| p.instrument().maturity().years())
            .filter(|&t| t > 0.02 && t <= 1.05)
            .collect();
        maturities.sort_by(f64::total_cmp);
        maturities.dedup_by(|a, b| (*a - *b).abs() < 1e-3);

        for t in maturities {
            if t < 0.98 {
                events.push(((t - 0.01).max(0.0), format!("Pin-{t:.2}y")));
                events.push(((t + 0.01).min(0.99), format!("Post-{t:.2}y")));
            } else {
                events.push((0.98, format!("Near-{t:.1}y")));
            }
        }

        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        events.into_iter().map(|(t, label)| (label, t)).collect()
    }

    fn draw_dividend_controls(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        let mut remove_idx: Option<usize> = None;
        let header = format!("Dividends ({})", self.dividend_drafts.len());

        egui::CollapsingHeader::new(egui::RichText::new(header).strong())
            .default_open(false)
            .show(ui, |ui| {
                if self.dividend_drafts.is_empty() {
                    ui.label(
                        egui::RichText::new("No discrete cash dividends.")
                            .small()
                            .color(Color32::from_gray(160)),
                    );
                } else {
                    egui::Grid::new("dividend_editor_grid")
                        .num_columns(4)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("#").small());
                            ui.label(egui::RichText::new("t (yr)").small());
                            ui.label(egui::RichText::new("Amount").small());
                            ui.label("");
                            ui.end_row();

                            for (idx, draft) in self.dividend_drafts.iter_mut().enumerate() {
                                ui.label(egui::RichText::new(format!("D{}", idx + 1)).small());
                                let t_resp = ui.add(
                                    egui::DragValue::new(&mut draft.ex_time)
                                        .range(0.01..=5.0)
                                        .speed(0.01)
                                        .fixed_decimals(2),
                                );
                                let amt_resp = ui.add(
                                    egui::DragValue::new(&mut draft.amount)
                                        .range(0.0..=50.0)
                                        .speed(0.1)
                                        .fixed_decimals(2),
                                );
                                if t_resp.changed() || amt_resp.changed() {
                                    changed = true;
                                }
                                if ui
                                    .small_button("×")
                                    .on_hover_text("Remove dividend")
                                    .clicked()
                                {
                                    remove_idx = Some(idx);
                                }
                                ui.end_row();
                            }
                        });
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.small_button("+ Add").clicked() {
                        let next_t = self
                            .dividend_drafts
                            .iter()
                            .map(|d| d.ex_time)
                            .fold(0.0_f64, f64::max)
                            + 0.25;
                        self.dividend_drafts.push(DividendDraft {
                            ex_time: next_t.min(5.0),
                            amount: 2.0,
                        });
                        changed = true;
                    }
                    if !self.dividend_drafts.is_empty() && ui.small_button("Clear").clicked() {
                        self.dividend_drafts.clear();
                        changed = true;
                    }
                    if ui.small_button("Reset").clicked() {
                        match reference_market() {
                            Ok(ref_mkt) => {
                                self.dividend_drafts =
                                    DividendDraft::from_schedule(&ref_mkt.dividends);
                                changed = true;
                            }
                            Err(err) => self.errors.set_sync_error(err.to_string()),
                        }
                    }
                });
            });

        if let Some(idx) = remove_idx {
            self.dividend_drafts.remove(idx);
            changed = true;
        }
        if changed {
            self.apply_dividend_drafts();
        }
    }

    fn apply_dividend_drafts(&mut self) {
        let mut sorted = self.dividend_drafts.clone();
        sorted.sort_by(|a, b| a.ex_time.total_cmp(&b.ex_time));

        let mut divs = Vec::with_capacity(sorted.len());
        for row in &sorted {
            match CashDividend::new(row.ex_time, row.amount) {
                Ok(d) => divs.push(d),
                Err(err) => {
                    self.errors.set_sync_error(err.to_string());
                    return;
                }
            }
        }

        match DividendSchedule::new(divs) {
            Ok(schedule) => {
                self.dividend_drafts = sorted;
                self.base_market.dividends = schedule;
                self.rebuild_portfolio_and_surface();
            }
            Err(err) => {
                self.errors.set_sync_error(err.to_string());
            }
        }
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
            if self.is_computing() {
                ui.colored_label(
                    Color32::from_rgb(245, 190, 75),
                    egui::RichText::new("Updating...").monospace(),
                );
            }

            ui.separator();

            match self.mesh.display_scale {
                DisplayScale::Diverging { scale_abs } => {
                    ui.monospace(format!("-{scale_abs:.3}"));
                    draw_colorbar(ui, Vec2::new(150.0, 14.0), self.mesh.display_scale);
                    ui.monospace(format!("+{scale_abs:.3}"));
                }
                DisplayScale::Sequential { min, max } => {
                    ui.monospace(format!("{min:.1}%"));
                    draw_colorbar(ui, Vec2::new(150.0, 14.0), self.mesh.display_scale);
                    ui.monospace(format!("{max:.1}%"));
                }
            }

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
                if self.display.show_zero_contour && !self.surface.kind.is_volatility_surface() {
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

        let overlay_ctx = OverlayContext {
            rect,
            camera: &self.camera,
            surface: &self.surface,
            axis_mode: self.surface_axis_mode,
            height_scale: self.display.mesh_options.height_scale,
            display_scale: self.mesh.display_scale,
        };
        if self.display.show_ref_grid {
            draw_3d_axis_labels(ui, &overlay_ctx);
        }
        draw_start_point_marker(ui, &overlay_ctx, &self.surface_market);
        draw_viewport_overlay(ui, rect, &self.surface, self.mesh.display_scale);
    }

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
                    .reset_to_exotic_reference(&self.effective_market, pde_cfg)
                {
                    Ok(()) => self.rebuild_portfolio_and_surface(),
                    Err(err) => self.errors.set_sync_error(err.to_string()),
                }
            }
        });
    }
}

impl eframe::App for RiskVizApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_worker();

        let now = Instant::now();
        let dt_ms = now.duration_since(self.last_frame_instant).as_secs_f64() * 1e3;
        self.last_frame_instant = now;
        if dt_ms > 0.0 && dt_ms < 500.0 {
            self.smoothed_frame_ms = 0.90 * self.smoothed_frame_ms + 0.10 * dt_ms;
        }

        // Animated time-travel scrubbing in PortfolioRisk SpotVsVol mode
        if self.playing_time
            && self.compute.axis_mode == AxisMode::SpotVsVol
            && self.compute.view_mode == SurfaceViewMode::PortfolioRisk
        {
            let dt_yr = (dt_ms.clamp(0.0, 100.0) * 1e-3) * self.time_play_speed;
            if dt_yr > 0.0 {
                let next_t = self.compute.time_advance + dt_yr;
                if next_t >= 0.99 {
                    self.compute.time_advance = 0.99;
                    self.playing_time = false;
                } else {
                    self.compute.time_advance = next_t;
                }
                self.enqueue_compute(false);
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

        if self.show_portfolio_manager {
            let engine = self.core_engine();
            let pde_cfg = self.compute.pde_config();
            if self.portfolio_manager.show_window(
                ui.ctx(),
                &mut self.show_portfolio_manager,
                &self.effective_market,
                self.start_greeks,
                engine,
                pde_cfg,
            ) {
                self.rebuild_portfolio_and_surface();
            }
        }
    }
}

fn build_effective_market(
    base_market: &MarketData,
    params: ComputeParams,
) -> Result<MarketData, risk_core::DomainError> {
    let mut market = base_market.clone();
    if params.rate_shift_bps.abs() > 1e-9 {
        let shift = Rate::new(params.rate_shift_bps * 1e-4)?;
        market.discount_curve = market.discount_curve.parallel_shift(shift)?;
    }
    if params.vol_model == VolModelChoice::DupireLocalVol {
        let atm_vol = Volatility::new(params.ssvi_atm_vol_pct * 0.01)?;
        let ssvi_params = SsviParams::new(params.ssvi_rho, params.ssvi_eta, params.ssvi_gamma)?;
        let iv = if params.ssvi_term_structure {
            ImpliedVolSurface::reference_equity_smile(atm_vol)?.with_params(ssvi_params)
        } else {
            ImpliedVolSurface::new(AtmVarianceCurve::flat(atm_vol), ssvi_params)
        };
        market.flat_vol = atm_vol;
        market = market.with_vol_surface(iv);
    }
    Ok(market)
}

pub(crate) fn compute_lv_diagnostics(
    market: &MarketData,
    params: ComputeParams,
) -> Option<LocalVolDiagnostics> {
    if params.vol_model != VolModelChoice::DupireLocalVol {
        return None;
    }
    let iv = market.vol_surface.as_ref()?;
    let lv = LocalVolSurface::from_market(
        iv.clone(),
        market,
        params.sticky_rule,
        LocalVolConfig::default(),
    )
    .ok()?;
    let spot_axis = PositiveAxis::new(params.spot_min, params.spot_max, 25).ok()?;
    let time_axis = PositiveAxis::new(0.02, params.time_max.max(0.5), 16).ok()?;
    Some(lv.diagnose(spot_axis, time_axis))
}

pub(crate) fn compute_surface(
    portfolio: &Portfolio,
    market: &MarketData,
    params: ComputeParams,
    engine: CorePricingEngine,
) -> Result<(RiskSurface, f64), risk_core::DomainError> {
    let spot = PositiveAxis::new(params.spot_min, params.spot_max, params.grid_steps)?;
    let t0 = Instant::now();

    let surface = match (params.vol_model, params.view_mode) {
        (VolModelChoice::DupireLocalVol, SurfaceViewMode::ImpliedVol) => {
            let iv = market
                .vol_surface
                .as_ref()
                .ok_or(risk_core::DomainError::PdeFailure {
                    reason: "missing implied volatility surface for IV view",
                })?;
            let mat = PositiveAxis::new(0.05, params.time_max.max(0.25), params.grid_steps)?;
            evaluate_implied_vol_surface(iv, market, spot, mat)?
        }
        (VolModelChoice::DupireLocalVol, SurfaceViewMode::LocalVol) => {
            let iv = market
                .vol_surface
                .as_ref()
                .ok_or(risk_core::DomainError::PdeFailure {
                    reason: "missing implied volatility surface for Local Vol view",
                })?;
            let lv = LocalVolSurface::from_market(
                iv.clone(),
                market,
                params.sticky_rule,
                LocalVolConfig::default(),
            )?;
            let time = PositiveAxis::new(0.02, params.time_max.max(0.25), params.grid_steps)?;
            evaluate_local_vol_surface(&lv, spot, time)
        }
        (_, SurfaceViewMode::PortfolioRisk)
        | (VolModelChoice::Flat, SurfaceViewMode::ImpliedVol | SurfaceViewMode::LocalVol) => {
            let fixed_vol = if params.vol_model == VolModelChoice::DupireLocalVol {
                params.ssvi_atm_vol_pct
            } else {
                params.fixed_vol_pct
            };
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
                AxisMode::SpotVsTime | AxisMode::StrikeVsMaturity => SurfaceAxes::SpotVsTime {
                    spot,
                    time_advance: NonNegativeAxis::new(0.0, params.time_max, params.grid_steps)?,
                    vol: Volatility::new(fixed_vol * 0.01)?,
                },
            };
            evaluate_surface(portfolio, market, &axes, params.metric, engine)?
        }
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((surface, elapsed_ms))
}

#[cfg(test)]
mod tests {
    use super::AppErrorState;

    #[test]
    fn error_state_preserves_greeks_error_when_surface_clears() {
        let mut errors = AppErrorState::default();
        errors.set_greeks_error("greeks failed".to_owned());
        errors.clear_surface_error();
        assert_eq!(errors.active(), Some("greeks failed"));

        errors.clear_greeks_error();
        assert_eq!(errors.active(), None);
    }

    #[test]
    fn error_state_preserves_sync_error_across_worker_clears() {
        let mut errors = AppErrorState::default();
        errors.set_sync_error("invalid dividend".to_owned());
        errors.clear_surface_error();
        errors.clear_greeks_error();
        assert_eq!(errors.active(), Some("invalid dividend"));

        errors.clear_sync_error();
        assert_eq!(errors.active(), None);
    }
}

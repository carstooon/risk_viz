//! Context-sensitive Methodology & Active Model inspector for `risk-viz`.
//!
//! Renders the exact mathematical equations, numerical discretization settings,
//! modeling conventions, and live arbitrage diagnostics currently driving the
//! 3D viewport — purely as a presentation layer over `risk-core` state.

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};
use risk_core::{
    DividendPolicy, DividendSchedule, LocalVolDiagnostics, PdeConfig, RiskMetric, VolStickyRule,
};

use crate::overlay::AxisMode;
use crate::scenario::{EngineChoice, PdeQuality, SurfaceViewMode, VolModelChoice};

/// Read-only snapshot of the currently active model configuration for display.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MethodologyContext<'a> {
    pub engine: EngineChoice,
    pub effective_use_pde: bool,
    pub forced_by_exotics: bool,
    pub pde_quality: PdeQuality,
    pub pde_config: PdeConfig,
    pub vol_model: VolModelChoice,
    pub view_mode: SurfaceViewMode,
    pub sticky_rule: VolStickyRule,
    pub ssvi_term_structure: bool,
    pub ssvi_atm_vol_pct: f64,
    pub ssvi_rho: f64,
    pub ssvi_eta: f64,
    pub ssvi_gamma: f64,
    pub fixed_vol_pct: f64,
    pub metric: RiskMetric,
    pub axis_mode: AxisMode,
    pub time_advance: f64,
    pub rate_shift_bps: f64,
    pub grid_steps: usize,
    pub spot_ref: f64,
    pub dividends: &'a DividendSchedule,
    pub lv_diag: Option<LocalVolDiagnostics>,
    pub instrument_count: usize,
}

/// Renders the context-sensitive Methodology tab inside the side panel scroll area.
pub(crate) fn draw_methodology_tab(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    draw_active_pipeline_card(ui, ctx);
    ui.add_space(6.0);
    draw_pricing_engine_section(ui, ctx);
    ui.add_space(6.0);
    draw_vol_model_section(ui, ctx);
    ui.add_space(6.0);
    draw_market_and_dividends_section(ui, ctx);
    ui.add_space(6.0);
    draw_metric_and_axes_section(ui, ctx);
}

fn draw_active_pipeline_card(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    section_frame(ui, "Active Model Pipeline", |ui| {
        let engine_str = if ctx.effective_use_pde {
            "1D PDE (CN + Rannacher)"
        } else {
            "Analytic Black-Scholes (SoA)"
        };
        let vol_str = match ctx.vol_model {
            VolModelChoice::Flat => format!("Flat Vol ({:.1}%)", ctx.fixed_vol_pct),
            VolModelChoice::DupireLocalVol => {
                format!("Dupire Local Vol (SSVI · {})", ctx.sticky_rule.label())
            }
        };
        let view_str = match ctx.view_mode {
            SurfaceViewMode::PortfolioRisk => format!("Portfolio {}", ctx.metric.label()),
            SurfaceViewMode::ImpliedVol => "Implied Vol Surface".to_owned(),
            SurfaceViewMode::LocalVol => "Local Vol Surface".to_owned(),
        };

        kv_row(ui, "Engine", engine_str);
        kv_row(ui, "Volatility", &vol_str);
        kv_row(ui, "Surface", &view_str);
        kv_row(
            ui,
            "Dividends",
            &format!(
                "{} ex-date(s) · {}",
                ctx.dividends.as_slice().len(),
                if ctx.effective_use_pde {
                    ctx.pde_config.dividend_policy().label()
                } else {
                    "Escrowed PV"
                }
            ),
        );
        kv_row(
            ui,
            "Portfolio",
            &format!(
                "{} legs{}",
                ctx.instrument_count,
                if ctx.forced_by_exotics {
                    " (includes exotics)"
                } else {
                    " (vanilla / digital)"
                }
            ),
        );
    });
}

fn draw_pricing_engine_section(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    section_frame(ui, "1. Pricing Engine", |ui| {
        if ctx.effective_use_pde {
            let pde_reason = match (ctx.engine, ctx.vol_model, ctx.forced_by_exotics) {
                (EngineChoice::Analytic, VolModelChoice::DupireLocalVol, true) => {
                    Some("PDE enforced by Dupire Local Vol & exotic payoffs.")
                }
                (EngineChoice::Analytic, VolModelChoice::DupireLocalVol, false) => {
                    Some("PDE enforced by Dupire Local Vol.")
                }
                (EngineChoice::Analytic, VolModelChoice::Flat, true) => {
                    Some("PDE enforced by exotic payoffs in portfolio.")
                }
                (EngineChoice::Pde, _, _)
                | (EngineChoice::Analytic, VolModelChoice::Flat, false) => None,
            };
            if let Some(reason) = pde_reason {
                ui.colored_label(
                    Color32::from_rgb(235, 185, 80),
                    RichText::new(reason).size(13.0),
                );
                ui.add_space(3.0);
            }

            let sigma_sym = match ctx.vol_model {
                VolModelChoice::Flat => "σ²",
                VolModelChoice::DupireLocalVol => "σ_loc²(S,t)",
            };
            formula_box(
                ui,
                &format!(
                    "∂V/∂t + ½ {sigma_sym} S² ∂²V/∂S²\n  + (r(t) − q(t)) S ∂V/∂S − r(t) V = 0"
                ),
            );

            let quality_label = match ctx.pde_quality {
                PdeQuality::Interactive => "Interactive",
                PdeQuality::Accurate => "Accurate",
            };
            let cfg = ctx.pde_config;
            kv_row(ui, "Preset", quality_label);
            kv_row(
                ui,
                "Spatial Grid",
                &format!(
                    "N_S = {} (sinh-stretched, c = {:.2})",
                    cfg.space_steps(),
                    cfg.stretch_factor()
                ),
            );
            kv_row(
                ui,
                "Time Grid",
                &format!(
                    "{} steps/yr (min {})",
                    cfg.time_steps_per_year(),
                    cfg.min_time_steps()
                ),
            );
            kv_row(
                ui,
                "Damping",
                &format!(
                    "Crank-Nicolson + {} Rannacher ½-steps",
                    cfg.rannacher_half_steps()
                ),
            );
            kv_row(
                ui,
                "Linear Solver",
                "O(N_S) Thomas tridiagonal (zero-alloc)",
            );

            muted_note(
                ui,
                "Rannacher implicit Euler half-steps are applied after maturity, discrete barrier \
                 observations, and ex-dividend jumps to suppress Crank-Nicolson oscillations at \
                 payoff discontinuities.",
            );
        } else {
            formula_box(
                ui,
                "d₁ = [ln(S_eff / K) + (r̄ − q + ½σ²)T] / (σ√T)\n\
                 d₂ = d₁ − σ√T\n\
                 C = S_eff e^(−qT) Φ(d₁) − K P(0,T) Φ(d₂)",
            );
            kv_row(ui, "Layout", "Structure-of-Arrays (PortfolioSoA)");
            kv_row(ui, "Rates", "Effective zero-rate r̄(T) = −ln P(0,T) / T");
            kv_row(ui, "Greeks", "Closed-form analytical (all 8 metrics)");
            muted_note(
                ui,
                "Serves as the fast vanilla/digital baseline and exact convergence reference for \
                 the 1D PDE solver in the flat-vol, zero-dividend limit.",
            );
        }
    });
}

fn draw_vol_model_section(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    section_frame(ui, "2. Volatility Model & Dynamics", |ui| {
        match ctx.vol_model {
            VolModelChoice::Flat => {
                formula_box(ui, "σ(S, t) ≡ σ_flat  (constant across K, T)");
                kv_row(ui, "ATM / Flat Vol", &format!("{:.2}%", ctx.fixed_vol_pct));
                muted_note(
                    ui,
                    "Constant log-normal volatility with no skew, smile, or term structure. Switch to \
                 Dupire Local Vol to enable SSVI skew and sticky smile dynamics.",
                );
            }
            VolModelChoice::DupireLocalVol => {
                sub_heading(ui, "SSVI Implied Total Variance (Gatheral & Jacquier)");
                formula_box(
                    ui,
                    "w(k,T) = (θ/2)·[1 + ρφ(θ)k + √((φ(θ)k + ρ)² + 1 − ρ²)]\n\
                 φ(θ)   = η / [θ^γ · (1 + θ)^(1 − γ)]",
                );
                kv_row(
                    ui,
                    "ATM Curve θ(T)",
                    if ctx.ssvi_term_structure {
                        "Piecewise-const fwd var (term struct)"
                    } else {
                        "Flat ATM variance θ(T) = σ²T"
                    },
                );
                kv_row(
                    ui,
                    "SSVI Params",
                    &format!(
                        "σ_ATM={:.1}%, ρ={:.2}, η={:.2}, γ={:.2}",
                        ctx.ssvi_atm_vol_pct, ctx.ssvi_rho, ctx.ssvi_eta, ctx.ssvi_gamma
                    ),
                );

                ui.add_space(5.0);
                sub_heading(ui, "Dupire Local Vol + Buehler Pure-Spot");
                formula_box(
                    ui,
                    "S_t = X_t + D_pv(t),   y = ln(X / F_X(t))\n\
                 σ_loc²(X,t) = ∂_t w / g(y, w)\n\
                 g = 1 − (y/w)w_y + ¼(−¼ − 1/w + y²/w²)w_y² + ½w_yy\n\
                 σ_spot(S,t) = (X / S) · σ_loc(X,t)",
                );

                ui.add_space(5.0);
                sub_heading(ui, &format!("Dynamics: {}", ctx.sticky_rule.label()));
                let sticky_desc = match ctx.sticky_rule {
                    VolStickyRule::StickyStrike => {
                        "Implied vol σ_imp(K,T) stays fixed per absolute strike K as spot moves \
                     (ref_spot fixed, scenario_spot updates). Evaluated across spot anchors via \
                     cubic-spline interpolation."
                    }
                    VolStickyRule::StickyDelta => {
                        "Implied vol σ_imp(y,T) stays fixed per log-moneyness / Delta (smile translates \
                     with scenario_spot). Captures skew-slide impact on Delta, Gamma, and Vanna."
                    }
                    VolStickyRule::StickyLocalVol => {
                        "Calibrated local-vol surface σ_loc(S,t) stays fixed at ref_spot. Allows a \
                     single PDE pass across the entire spot axis."
                    }
                };
                muted_note(ui, sticky_desc);

                draw_lv_diagnostics_block(ui, ctx);
            }
        }
    });
}

fn draw_lv_diagnostics_block(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    if let Some(diag) = ctx.lv_diag {
        ui.add_space(4.0);
        let cfg = ctx.pde_config.local_vol_config();
        let (badge, color) = if diag.is_clean() {
            ("No-Arbitrage Clean", Color32::from_rgb(90, 215, 130))
        } else {
            ("Regularized (clamped)", Color32::from_rgb(245, 190, 75))
        };
        ui.colored_label(color, RichText::new(badge).size(13.5).strong());
        kv_row(
            ui,
            "LV Range",
            &format!(
                "{:.1}% .. {:.1}% (bounds {:.0}%..{:.0}%)",
                diag.min_local_vol * 100.0,
                diag.max_local_vol * 100.0,
                cfg.min_local_vol() * 100.0,
                cfg.max_local_vol() * 100.0
            ),
        );
        kv_row(
            ui,
            "Butterfly g_min",
            &format!(
                "{:.4} (floor {:.1e}, reg: {})",
                diag.min_butterfly_denom,
                cfg.denom_floor(),
                diag.denom_regularizations
            ),
        );
        kv_row(
            ui,
            "Calendar ∂_t w",
            &format!(
                "min {:.4} (clamps: {})",
                diag.min_calendar_dw_dt, diag.calendar_clamps
            ),
        );
        kv_row(
            ui,
            "Vol Clamps",
            &format!("floor: {}, cap: {}", diag.floor_clamps, diag.cap_clamps),
        );
    }

    if let DividendPolicy::ProportionalTail(threshold) = ctx.pde_config.dividend_policy() {
        ui.add_space(4.0);
        ui.colored_label(
            Color32::from_rgb(235, 185, 80),
            RichText::new(format!(
                "Note: Buehler pure-spot coordinates X = S − D_pv(t) assume pure cash \
                 dividends, while the PDE jump uses Proportional Tail for S < {:.1}·D_i.",
                threshold.value()
            ))
            .size(12.5),
        );
    }
}

fn draw_market_and_dividends_section(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    section_frame(ui, "3. Rates & Discrete Cash Dividends", |ui| {
        formula_box(ui, "P(0, t) = exp(−∫₀ᵗ r(u) du),   S_ref = spot anchor");
        kv_row(ui, "Ref Spot", &format!("{:.2}", ctx.spot_ref));
        kv_row(
            ui,
            "Rate Shift",
            &format!("{:+.0} bps (parallel on fwd curve)", ctx.rate_shift_bps),
        );

        ui.add_space(4.0);
        if ctx.effective_use_pde {
            sub_heading(ui, "Ex-Dividend Backward Jump Condition");
            let (jump_formula, policy_note) = match ctx.pde_config.dividend_policy() {
                DividendPolicy::FlooredCash => (
                    "V(S, t_i⁻) = V(S_post, t_i⁺)\nS_post = max(S − D_i, 0)".to_owned(),
                    "Pure cash dividend floored at zero. Continuous across S = D_i; matches \
                     Buehler pure-spot coordinates exactly."
                        .to_owned(),
                ),
                DividendPolicy::ProportionalTail(threshold) => {
                    let m = threshold.value();
                    (
                        format!(
                            "V(S, t_i⁻) = V(S_post, t_i⁺)\n\
                             S_post = S − D_i             if S ≥ {m:.1}·D_i\n\
                             S_post = S · (1 − 1/{m:.1})       if S < {m:.1}·D_i"
                        ),
                        format!(
                            "Smoothly transitions to a proportional dividend in the left tail \
                             (m = {m:.1}), keeping S_post > 0 for all S > 0."
                        ),
                    )
                }
            };
            formula_box(ui, &jump_formula);
            muted_note(ui, &policy_note);
        } else {
            sub_heading(ui, "Escrowed-Dividend Approximation (Analytic)");
            formula_box(ui, "S_eff = max(S − Σ_{t_i ≤ T} D_i · P(0, t_i), ε)");
            muted_note(
                ui,
                "Analytic baseline subtracts PV of ex-dividends up to maturity. Switch to PDE 1D \
                 for exact ex-dividend jump conditions.",
            );
        }

        if ctx.dividends.is_empty() {
            kv_row(ui, "Schedule", "None (zero discrete dividends)");
        } else {
            let summary: Vec<String> = ctx
                .dividends
                .as_slice()
                .iter()
                .map(|d| format!("t={:.2}y: {:.2}", d.ex_time(), d.amount()))
                .collect();
            kv_row(ui, "Schedule", &summary.join(" | "));
        }
    });
}

fn draw_metric_and_axes_section(ui: &mut egui::Ui, ctx: &MethodologyContext<'_>) {
    section_frame(ui, "4. Active Surface & Metric", |ui| {
        match ctx.view_mode {
            SurfaceViewMode::PortfolioRisk => {
                let (formula, method) = metric_methodology(ctx.metric, ctx.effective_use_pde);
                kv_row(ui, "Metric", ctx.metric.label());
                formula_box(ui, formula);
                muted_note(ui, method);
            }
            SurfaceViewMode::ImpliedVol => {
                kv_row(ui, "Surface", "Implied Volatility σ_imp(K, T)");
                formula_box(ui, "σ_imp(K, T) = √(w(k, T) / T),   k = ln(K / F(T))");
                muted_note(
                    ui,
                    "Direct visualization of the arbitrage-free SSVI implied volatility surface \
                     across strike K and maturity T.",
                );
            }
            SurfaceViewMode::LocalVol => {
                kv_row(ui, "Surface", "Dupire Local Volatility σ_loc(S, t)");
                formula_box(ui, "σ_spot(S, t) = (X / S) · √(∂_t w / g(y, w))");
                muted_note(
                    ui,
                    "Instantaneous diffusion volatility fed into the 1D PDE solver across spot S \
                     and calendar time t.",
                );
            }
        }

        ui.add_space(4.0);
        let axis_desc = match ctx.axis_mode {
            AxisMode::SpotVsVol => format!(
                "Spot × Vol ({0}×{0} grid, Δt = {1:.2}y)",
                ctx.grid_steps, ctx.time_advance
            ),
            AxisMode::SpotVsTime => {
                format!("Spot × Time-Advance ({0}×{0} grid)", ctx.grid_steps)
            }
            AxisMode::StrikeVsMaturity => {
                format!("Strike × Maturity ({0}×{0} grid)", ctx.grid_steps)
            }
        };
        kv_row(ui, "Axes", &axis_desc);

        if ctx.view_mode == SurfaceViewMode::PortfolioRisk {
            muted_note(
                ui,
                "Time-Travel advances valuation date t₀ → t₀ + Δt, crossing ex-dividend dates, \
                 barrier observations, and instrument expiries.",
            );
        }
    });
}

/// Returns `(formula, computation_note)` for each [`RiskMetric`].
const fn metric_methodology(metric: RiskMetric, use_pde: bool) -> (&'static str, &'static str) {
    match (metric, use_pde) {
        (RiskMetric::Pv, true) => (
            "V(S, t₀)  [Present Value]",
            "Interpolated directly from the 1D PDE spatial solution across the spot axis.",
        ),
        (RiskMetric::Pv, false) => (
            "V(S, t₀)  [Present Value]",
            "Exact closed-form Black-Scholes valuation summed over all portfolio legs.",
        ),
        (RiskMetric::Delta, true) => (
            "Δ = ∂V / ∂S",
            "Computed in a single PDE pass via non-uniform central finite differences on the \
             spatial grid.",
        ),
        (RiskMetric::Delta, false) => (
            "Δ = ∂V / ∂S",
            "Exact analytical Black-Scholes first spot derivative.",
        ),
        (RiskMetric::Gamma, true) => (
            "Γ = ∂²V / ∂S²",
            "Computed in the same single PDE pass via 3-point non-uniform second differences on \
             the spatial grid.",
        ),
        (RiskMetric::Gamma, false) => (
            "Γ = ∂²V / ∂S²",
            "Exact analytical Black-Scholes second spot derivative.",
        ),
        (RiskMetric::Vega, true) => (
            "ν = ∂V / ∂σ  (per 1.00 = 100% vol move)",
            "Central finite-difference bump on parallel vol / ATM SSVI level (±Δσ), parallelized \
             via rayon.",
        ),
        (RiskMetric::Vega, false) => (
            "ν = ∂V / ∂σ  (per 1.00 = 100% vol move)",
            "Exact analytical Black-Scholes volatility sensitivity.",
        ),
        (RiskMetric::Vanna, true) => (
            "Vanna = ∂²V / (∂S ∂σ) = ∂Δ / ∂σ",
            "Central vol bump of the PDE spatial Delta profile: [Δ(σ+Δσ) − Δ(σ−Δσ)] / (2Δσ).",
        ),
        (RiskMetric::Vanna, false) => (
            "Vanna = ∂²V / (∂S ∂σ) = −e^(−qT) φ(d₁) d₂ / σ",
            "Exact analytical cross-sensitivity between spot Delta and volatility.",
        ),
        (RiskMetric::Volga, true) => (
            "Volga = ∂²V / ∂σ²",
            "Second-order central vol bump: [V(σ+Δσ) − 2V(σ) + V(σ−Δσ)] / Δσ².",
        ),
        (RiskMetric::Volga, false) => (
            "Volga = ∂²V / ∂σ² = ν · d₁ d₂ / σ",
            "Exact analytical second derivative with respect to volatility (Vomma).",
        ),
        (RiskMetric::Charm, true) => (
            "Charm = −∂Δ / ∂τ = ∂Δ / ∂t  (per year)",
            "Forward time-step difference of the PDE spatial Delta profile.",
        ),
        (RiskMetric::Charm, false) => (
            "Charm = ∂Δ / ∂t  (per year)",
            "Exact analytical Delta decay over calendar time.",
        ),
        (RiskMetric::Theta, true) => (
            "Θ = ∂V / ∂t  (per year)",
            "Extracted from the PDE time-stepping derivative at valuation time t₀.",
        ),
        (RiskMetric::Theta, false) => (
            "Θ = ∂V / ∂t  (per year)",
            "Exact analytical Black-Scholes calendar time decay.",
        ),
    }
}

fn section_frame(ui: &mut egui::Ui, title: &str, body: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(Color32::from_rgb(28, 31, 38))
        .stroke(Stroke::new(1.0, Color32::from_rgb(52, 58, 70)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .size(15.0)
                    .strong()
                    .color(Color32::from_rgb(225, 232, 245)),
            );
            ui.add_space(5.0);
            body(ui);
        });
}

fn sub_heading(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(13.5)
            .strong()
            .color(Color32::from_rgb(210, 220, 235)),
    );
    ui.add_space(2.0);
}

fn formula_box(ui: &mut egui::Ui, formula: &str) {
    egui::Frame::new()
        .fill(Color32::from_rgb(20, 23, 29))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 50, 62)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(formula)
                    .monospace()
                    .size(13.0)
                    .color(Color32::from_rgb(175, 215, 255)),
            );
        });
    ui.add_space(5.0);
}

fn kv_row(ui: &mut egui::Ui, key: &str, value: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("{key}:"))
                .size(13.0)
                .strong()
                .color(Color32::from_gray(185)),
        );
        ui.label(
            RichText::new(value)
                .size(13.0)
                .color(Color32::from_gray(232)),
        );
    });
}

fn muted_note(ui: &mut egui::Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .size(12.5)
            .color(Color32::from_gray(175)),
    );
}

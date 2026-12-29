//! Scenario parameter types and `risk-core` evaluation adapters decoupled from the UI shell.

use std::time::Instant;

use risk_core::{
    AtmVarianceCurve, DividendPolicy, ImpliedVolSurface, LocalVolConfig, LocalVolDiagnostics,
    LocalVolSurface, MarketData, NonNegativeAxis, PdeConfig, Portfolio, PositiveAxis,
    PricingEngine as CorePricingEngine, Rate, RiskMetric, RiskSurface, SsviParams, SurfaceAxes,
    TimeAdvance, VolStickyRule, Volatility, evaluate_implied_vol_surface,
    evaluate_local_vol_surface, evaluate_surface,
};

use crate::overlay::AxisMode;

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
pub(crate) enum DividendTailMode {
    FlooredCash,
    ProportionalTail,
}

impl DividendTailMode {
    pub(crate) fn to_policy(self) -> DividendPolicy {
        match self {
            Self::FlooredCash => DividendPolicy::FlooredCash,
            Self::ProportionalTail => DividendPolicy::proportional_tail_default(),
        }
    }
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

/// Scenario parameters whose changes require re-evaluating the `risk-core` surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ComputeParams {
    pub(crate) engine: EngineChoice,
    pub(crate) pde_quality: PdeQuality,
    pub(crate) dividend_tail: DividendTailMode,
    pub(crate) vol_model: VolModelChoice,
    pub(crate) view_mode: SurfaceViewMode,
    pub(crate) sticky_rule: VolStickyRule,
    pub(crate) ssvi_term_structure: bool,
    pub(crate) ssvi_atm_vol_pct: f64,
    pub(crate) ssvi_rho: f64,
    pub(crate) ssvi_eta: f64,
    pub(crate) ssvi_gamma: f64,
    pub(crate) metric: RiskMetric,
    pub(crate) axis_mode: AxisMode,
    pub(crate) spot_min: f64,
    pub(crate) spot_max: f64,
    pub(crate) vol_min_pct: f64,
    pub(crate) vol_max_pct: f64,
    pub(crate) fixed_vol_pct: f64,
    pub(crate) time_advance: f64,
    pub(crate) time_max: f64,
    pub(crate) rate_shift_bps: f64,
    pub(crate) grid_steps: usize,
}

impl ComputeParams {
    pub(crate) fn pde_config(self) -> PdeConfig {
        let base = match self.pde_quality {
            PdeQuality::Interactive => PdeConfig::interactive(),
            PdeQuality::Accurate => PdeConfig::accurate(),
        };
        base.with_dividend_policy(self.dividend_tail.to_policy())
            .with_sticky_rule(self.sticky_rule)
    }

    pub(crate) fn core_engine(self, force_pde: bool) -> CorePricingEngine {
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

pub(crate) fn build_effective_market(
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

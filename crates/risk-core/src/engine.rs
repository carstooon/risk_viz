//! Unified pricing, surface-evaluation, and hedging dispatch over [`Portfolio`].
//!
//! Centralizes the selection between the fast analytical `PortfolioSoA` engine and the
//! 1D finite-difference PDE engine so UI / caller crates never duplicate engine-dispatch
//! boilerplate.

use crate::{
    DomainError,
    analytic::price_portfolio,
    hedge::{
        HedgeSolution, VegaHedgeInstrument, solve_delta_hedge, solve_delta_hedge_pde,
        solve_delta_vega_hedge, solve_delta_vega_hedge_pde, zero_pv_cash_offset,
        zero_pv_cash_offset_pde,
    },
    instrument::Portfolio,
    market::MarketData,
    pde::{PdeConfig, evaluate_pde_surface, price_portfolio_pde},
    portfolio::{Greeks, RiskMetric},
    surface::{RiskSurface, SurfaceAxes, evaluate_analytic_surface},
    types::TimeAdvance,
};

/// Selectable pricing backend for unified [`Portfolio`] evaluation.
///
/// When [`PricingEngine::Analytic`] is requested on a portfolio containing exotic legs
/// (Barriers / Reverse Convertibles), all dispatch functions automatically fall back to
/// [`PdeConfig::interactive`] so callers never encounter partial evaluation failures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PricingEngine {
    /// Fast closed-form Black-Scholes `SoA` engine (Vanilla & Digital; escrowed dividends).
    Analytic,
    /// 1D Crank-Nicolson PDE engine with Rannacher damping and exact discrete cash dividends.
    Pde(PdeConfig),
}

/// Evaluates all 8 [`Greeks`] for a [`Portfolio`] using `engine`.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation fails.
pub fn price_portfolio_with_engine(
    portfolio: &Portfolio,
    market: &MarketData,
    time_advance: TimeAdvance,
    engine: PricingEngine,
) -> Result<Greeks, DomainError> {
    match engine {
        PricingEngine::Pde(cfg) => price_portfolio_pde(portfolio, market, time_advance, cfg),
        PricingEngine::Analytic => match portfolio.try_to_soa() {
            Some(soa) => Ok(price_portfolio(&soa, market, time_advance)),
            None => price_portfolio_pde(portfolio, market, time_advance, PdeConfig::interactive()),
        },
    }
}

/// Evaluates a 2D [`RiskSurface`] for a [`Portfolio`] using `engine`.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation fails.
pub fn evaluate_surface(
    portfolio: &Portfolio,
    market: &MarketData,
    axes: &SurfaceAxes,
    metric: RiskMetric,
    engine: PricingEngine,
) -> Result<RiskSurface, DomainError> {
    match engine {
        PricingEngine::Pde(cfg) => evaluate_pde_surface(portfolio, market, axes, metric, cfg),
        PricingEngine::Analytic => match portfolio.try_to_soa() {
            Some(soa) => Ok(evaluate_analytic_surface(&soa, market, axes, metric)),
            None => evaluate_pde_surface(portfolio, market, axes, metric, PdeConfig::interactive()),
        },
    }
}

/// Computes the PV-zeroing cash offset for a [`Portfolio`] using `engine`.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation fails.
pub fn zero_pv_cash_offset_with_engine(
    portfolio: &Portfolio,
    market: &MarketData,
    engine: PricingEngine,
) -> Result<f64, DomainError> {
    match engine {
        PricingEngine::Pde(cfg) => zero_pv_cash_offset_pde(portfolio, market, cfg),
        PricingEngine::Analytic => match portfolio.try_to_soa() {
            Some(soa) => Ok(zero_pv_cash_offset(&soa, market)),
            None => zero_pv_cash_offset_pde(portfolio, market, PdeConfig::interactive()),
        },
    }
}

/// Computes a Delta-neutralizing hedge for a [`Portfolio`] using `engine`.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation fails.
pub fn solve_delta_hedge_with_engine(
    portfolio: &Portfolio,
    market: &MarketData,
    engine: PricingEngine,
) -> Result<HedgeSolution, DomainError> {
    match engine {
        PricingEngine::Pde(cfg) => solve_delta_hedge_pde(portfolio, market, cfg),
        PricingEngine::Analytic => match portfolio.try_to_soa() {
            Some(soa) => Ok(solve_delta_hedge(&soa, market)),
            None => solve_delta_hedge_pde(portfolio, market, PdeConfig::interactive()),
        },
    }
}

/// Computes a simultaneous Delta + Vega hedge for a [`Portfolio`] using `engine`.
///
/// # Errors
/// Returns [`DomainError`] if hedging or PDE evaluation fails.
pub fn solve_delta_vega_hedge_with_engine(
    portfolio: &Portfolio,
    vega_instrument: VegaHedgeInstrument,
    market: &MarketData,
    engine: PricingEngine,
) -> Result<HedgeSolution, DomainError> {
    match engine {
        PricingEngine::Pde(cfg) => {
            solve_delta_vega_hedge_pde(portfolio, vega_instrument, market, cfg)
        }
        PricingEngine::Analytic => match portfolio.try_to_soa() {
            Some(soa) => solve_delta_vega_hedge(&soa, vega_instrument, market),
            None => solve_delta_vega_hedge_pde(
                portfolio,
                vega_instrument,
                market,
                PdeConfig::interactive(),
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analytic::reference_market,
        instrument::{Instrument, OptionType},
        pde::reference_exotic_issuer_portfolio,
        types::{Strike, TimeToMaturity},
    };

    #[test]
    fn unified_engine_dispatches_analytic_and_falls_back_to_pde_for_exotics() {
        let mkt = reference_market().unwrap();

        let mut vanilla_pf = Portfolio::new();
        vanilla_pf
            .add_position(
                Instrument::Vanilla {
                    option_type: OptionType::Call,
                    strike: Strike::new(100.0).unwrap(),
                    maturity: TimeToMaturity::new(1.0).unwrap(),
                },
                1.0,
            )
            .unwrap();
        let g_an = price_portfolio_with_engine(
            &vanilla_pf,
            &mkt,
            TimeAdvance::ZERO,
            PricingEngine::Analytic,
        )
        .unwrap();
        let g_pde = price_portfolio_with_engine(
            &vanilla_pf,
            &mkt,
            TimeAdvance::ZERO,
            PricingEngine::Pde(PdeConfig::interactive()),
        )
        .unwrap();
        assert!((g_an.pv - g_pde.pv).abs() < 0.25);

        // Exotic portfolio must cleanly fall back to PDE even if Analytic is requested
        let exotic_pf = reference_exotic_issuer_portfolio(&mkt, PdeConfig::interactive()).unwrap();
        let g_ex = price_portfolio_with_engine(
            &exotic_pf,
            &mkt,
            TimeAdvance::ZERO,
            PricingEngine::Analytic,
        )
        .unwrap();
        assert!(g_ex.pv.abs() < 1e-8);
    }
}

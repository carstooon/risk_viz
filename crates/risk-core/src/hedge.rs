//! Pure analytical Delta and Vega hedging solvers for single-underlying portfolios.
//!
//! All solvers operate on validated `PortfolioSoA` and `MarketData` values without mutating
//! the input portfolio, so callers (such as a portfolio manager UI) can cleanly replace previous
//! auto-hedge positions on re-hedging instead of accumulating stale hedge legs.

use crate::{
    DomainError,
    analytic::{price_option, price_portfolio_at_market},
    instrument::{Instrument, Portfolio},
    market::MarketData,
    pde::{PdeConfig, price_instrument_pde, price_portfolio_pde_at_market},
    portfolio::{AnalyticKind, PortfolioSoA},
    types::{Strike, TimeToMaturity},
};

const MIN_HEDGE_VEGA: f64 = 1e-12;

/// Validated option instrument used to neutralize portfolio Vega.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VegaHedgeInstrument {
    pub kind: AnalyticKind,
    pub strike: Strike,
    pub maturity: TimeToMaturity,
}

impl VegaHedgeInstrument {
    /// Creates a new validated Vega hedge instrument.
    #[must_use]
    pub const fn new(kind: AnalyticKind, strike: Strike, maturity: TimeToMaturity) -> Self {
        Self {
            kind,
            strike,
            maturity,
        }
    }

    /// Creates an ATM (`K = S_0`) Vanilla Call hedge instrument with the given maturity.
    #[must_use]
    pub fn atm_call(market: &MarketData, maturity: TimeToMaturity) -> Self {
        Self {
            kind: AnalyticKind::VanillaCall,
            strike: Strike::from(market.spot),
            maturity,
        }
    }
}

/// Computes the static cash offset required so `portfolio` has `PV == 0` at `market` (`PnL` view).
///
/// Returns `0.0` when initial PV is already within numerical noise (`<= 1e-12`).
#[must_use]
pub fn zero_pv_cash_offset(portfolio: &PortfolioSoA, market: &MarketData) -> f64 {
    let pv = price_portfolio_at_market(portfolio, market).pv;
    if pv.abs() > 1e-12 { -pv } else { 0.0 }
}

/// Result of a Delta or Delta/Vega hedge calculation at a reference market state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HedgeSolution {
    /// Quantity of the Vega hedge option leg (`0.0` for Delta-only hedging).
    pub vega_hedge_qty: f64,
    /// Underlying shares required to neutralize portfolio Delta after applying any Vega hedge.
    pub delta_hedge_shares: f64,
    /// Cash offset required so total portfolio PV equals `0.0` at the reference market (`PnL` view).
    pub cash_offset: f64,
}

/// Computes the underlying share hedge and PV-zeroing cash offset for Delta neutrality at `market`.
#[must_use]
pub fn solve_delta_hedge(base_portfolio: &PortfolioSoA, market: &MarketData) -> HedgeSolution {
    let g = price_portfolio_at_market(base_portfolio, market);
    let delta_hedge_shares = -g.delta;
    let pv_after_delta = g.pv + delta_hedge_shares * market.spot.value();
    HedgeSolution {
        vega_hedge_qty: 0.0,
        delta_hedge_shares,
        cash_offset: -pv_after_delta,
    }
}

/// Computes the Vega hedge option quantity, residual Delta underlying shares, and PV-zeroing
/// cash offset to make `base_portfolio` simultaneously **Delta-neutral** and **Vega-neutral**
/// at `market`.
///
/// # Errors
/// Returns [`DomainError::HedgeFailure`] if the portfolio has non-zero Vega and the chosen
/// `vega_instrument` has near-zero Vega (e.g. expired or deep out-of-the-money).
pub fn solve_delta_vega_hedge(
    base_portfolio: &PortfolioSoA,
    vega_instrument: VegaHedgeInstrument,
    market: &MarketData,
) -> Result<HedgeSolution, DomainError> {
    let base = price_portfolio_at_market(base_portfolio, market);
    let hedge = price_option(
        vega_instrument.kind,
        vega_instrument.strike,
        vega_instrument.maturity,
        market,
    );

    let vega_hedge_qty = if base.vega.abs() < MIN_HEDGE_VEGA {
        0.0
    } else if hedge.vega.abs() < MIN_HEDGE_VEGA {
        return Err(DomainError::HedgeFailure {
            reason: "selected Vega hedge instrument has near-zero Vega at reference market",
        });
    } else {
        -base.vega / hedge.vega
    };

    if !vega_hedge_qty.is_finite() {
        return Err(DomainError::HedgeFailure {
            reason: "computed Vega hedge quantity is not finite",
        });
    }

    let delta_after_vega = base.delta + vega_hedge_qty * hedge.delta;
    let delta_hedge_shares = -delta_after_vega;
    let pv_after_hedges =
        base.pv + vega_hedge_qty * hedge.pv + delta_hedge_shares * market.spot.value();

    Ok(HedgeSolution {
        vega_hedge_qty,
        delta_hedge_shares,
        cash_offset: -pv_after_hedges,
    })
}

/// Applies a [`HedgeSolution`] to a copy of `base_portfolio`.
///
/// When `include_cash_offset` is `true`, `solution.cash_offset` is added so `PV == 0` at the
/// reference market.
///
/// # Errors
/// Returns [`DomainError`] if any computed quantity is non-finite.
pub fn apply_hedge(
    base_portfolio: &PortfolioSoA,
    vega_instrument: Option<VegaHedgeInstrument>,
    solution: HedgeSolution,
    include_cash_offset: bool,
) -> Result<PortfolioSoA, DomainError> {
    let mut hedged = base_portfolio.clone();
    if let Some(inst) = vega_instrument
        && solution.vega_hedge_qty.abs() > 0.0
    {
        hedged.add_option(
            inst.kind,
            inst.strike,
            inst.maturity,
            solution.vega_hedge_qty,
        )?;
    }
    if solution.delta_hedge_shares.abs() > 0.0 {
        hedged.add_underlying(solution.delta_hedge_shares)?;
    }
    if include_cash_offset && solution.cash_offset.abs() > 0.0 {
        hedged.add_cash(solution.cash_offset)?;
    }
    Ok(hedged)
}

/// Computes the static cash offset required so a [`Portfolio`] has `PV == 0` under the PDE engine.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation fails.
pub fn zero_pv_cash_offset_pde(
    portfolio: &Portfolio,
    market: &MarketData,
    config: PdeConfig,
) -> Result<f64, DomainError> {
    let pv = price_portfolio_pde_at_market(portfolio, market, config)?.pv;
    Ok(if pv.abs() > 1e-12 { -pv } else { 0.0 })
}

/// Computes the underlying share hedge and PV-zeroing cash offset for Delta neutrality of a
/// [`Portfolio`] using the 1D PDE engine.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation fails.
pub fn solve_delta_hedge_pde(
    base_portfolio: &Portfolio,
    market: &MarketData,
    config: PdeConfig,
) -> Result<HedgeSolution, DomainError> {
    let g = price_portfolio_pde_at_market(base_portfolio, market, config)?;
    let delta_hedge_shares = -g.delta;
    let pv_after_delta = g.pv + delta_hedge_shares * market.spot.value();
    Ok(HedgeSolution {
        vega_hedge_qty: 0.0,
        delta_hedge_shares,
        cash_offset: -pv_after_delta,
    })
}

/// Computes the Vega hedge option quantity, residual Delta underlying shares, and PV-zeroing
/// cash offset for a [`Portfolio`] using the 1D PDE engine.
///
/// # Errors
/// Returns [`DomainError::HedgeFailure`] if the chosen hedge instrument has near-zero Vega,
/// or propagates PDE errors.
pub fn solve_delta_vega_hedge_pde(
    base_portfolio: &Portfolio,
    vega_instrument: VegaHedgeInstrument,
    market: &MarketData,
    config: PdeConfig,
) -> Result<HedgeSolution, DomainError> {
    let base = price_portfolio_pde_at_market(base_portfolio, market, config)?;
    let hedge_inst = Instrument::from_analytic(
        vega_instrument.kind,
        vega_instrument.strike,
        vega_instrument.maturity,
    );
    let hedge = price_instrument_pde(&hedge_inst, market, config)?;

    let vega_hedge_qty = if base.vega.abs() < MIN_HEDGE_VEGA {
        0.0
    } else if hedge.vega.abs() < MIN_HEDGE_VEGA {
        return Err(DomainError::HedgeFailure {
            reason: "selected Vega hedge instrument has near-zero Vega at reference market",
        });
    } else {
        -base.vega / hedge.vega
    };

    if !vega_hedge_qty.is_finite() {
        return Err(DomainError::HedgeFailure {
            reason: "computed Vega hedge quantity is not finite",
        });
    }

    let delta_after_vega = base.delta + vega_hedge_qty * hedge.delta;
    let delta_hedge_shares = -delta_after_vega;
    let pv_after_hedges =
        base.pv + vega_hedge_qty * hedge.pv + delta_hedge_shares * market.spot.value();

    Ok(HedgeSolution {
        vega_hedge_qty,
        delta_hedge_shares,
        cash_offset: -pv_after_hedges,
    })
}

/// Applies a [`HedgeSolution`] to a copy of a unified [`Portfolio`].
///
/// # Errors
/// Returns [`DomainError`] if any computed quantity is non-finite.
pub fn apply_hedge_portfolio(
    base_portfolio: &Portfolio,
    vega_instrument: Option<VegaHedgeInstrument>,
    solution: HedgeSolution,
    include_cash_offset: bool,
) -> Result<Portfolio, DomainError> {
    let mut hedged = base_portfolio.clone();
    if let Some(inst) = vega_instrument
        && solution.vega_hedge_qty.abs() > 0.0
    {
        hedged.add_position(
            Instrument::from_analytic(inst.kind, inst.strike, inst.maturity),
            solution.vega_hedge_qty,
        )?;
    }
    if solution.delta_hedge_shares.abs() > 0.0 {
        hedged.add_underlying(solution.delta_hedge_shares)?;
    }
    if include_cash_offset && solution.cash_offset.abs() > 0.0 {
        hedged.add_cash(solution.cash_offset)?;
    }
    Ok(hedged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic::reference_market;

    #[test]
    fn delta_hedge_zeroes_delta_and_pv() {
        let mkt = reference_market().unwrap();
        let mut base = PortfolioSoA::new();
        base.add_option(
            AnalyticKind::VanillaPut,
            Strike::new(95.0).unwrap(),
            TimeToMaturity::new(0.75).unwrap(),
            -10.0,
        )
        .unwrap();

        let sol = solve_delta_hedge(&base, &mkt);
        let hedged = apply_hedge(&base, None, sol, true).unwrap();
        let g = price_portfolio_at_market(&hedged, &mkt);

        assert!(
            g.delta.abs() < 1e-11,
            "expected zero delta, got {}",
            g.delta
        );
        assert!(g.pv.abs() < 1e-11, "expected zero pv, got {}", g.pv);
        // Delta hedge with underlying leaves Vega unchanged.
        let base_g = price_portfolio_at_market(&base, &mkt);
        assert!((g.vega - base_g.vega).abs() < 1e-11);
    }

    #[test]
    fn delta_vega_hedge_zeroes_delta_vega_and_pv() {
        let mkt = reference_market().unwrap();
        let mut base = PortfolioSoA::new();
        base.add_option(
            AnalyticKind::VanillaPut,
            Strike::new(90.0).unwrap(),
            TimeToMaturity::new(1.0).unwrap(),
            -10.0,
        )
        .unwrap();
        base.add_option(
            AnalyticKind::DigitalPut,
            Strike::new(95.0).unwrap(),
            TimeToMaturity::new(0.5).unwrap(),
            -50.0,
        )
        .unwrap();

        let inst = VegaHedgeInstrument::atm_call(&mkt, TimeToMaturity::new(1.0).unwrap());
        let sol = solve_delta_vega_hedge(&base, inst, &mkt).unwrap();
        let hedged = apply_hedge(&base, Some(inst), sol, true).unwrap();
        let g = price_portfolio_at_market(&hedged, &mkt);

        assert!(
            g.delta.abs() < 1e-11,
            "expected zero delta, got {}",
            g.delta
        );
        assert!(g.vega.abs() < 1e-11, "expected zero vega, got {}", g.vega);
        assert!(g.pv.abs() < 1e-11, "expected zero pv, got {}", g.pv);
    }

    #[test]
    fn expired_vega_hedge_instrument_returns_error() {
        let mkt = reference_market().unwrap();
        let mut base = PortfolioSoA::new();
        base.add_option(
            AnalyticKind::VanillaCall,
            Strike::new(100.0).unwrap(),
            TimeToMaturity::new(1.0).unwrap(),
            5.0,
        )
        .unwrap();

        let expired = VegaHedgeInstrument::atm_call(&mkt, TimeToMaturity::ZERO);
        let err = solve_delta_vega_hedge(&base, expired, &mkt).unwrap_err();
        assert!(matches!(err, DomainError::HedgeFailure { .. }));
    }
}

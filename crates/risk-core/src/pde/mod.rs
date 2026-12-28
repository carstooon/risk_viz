//! Public 1D finite-difference PDE pricing, Greeks, parallel `RiskSurface` evaluation,
//! and canonical exotic issuer portfolio presets.

pub mod config;
pub mod grid;
pub mod solver;
pub mod surface;
#[cfg(test)]
mod tests;
pub mod tridiag;

use crate::{
    DomainError,
    hedge::{VegaHedgeInstrument, apply_hedge_portfolio, solve_delta_vega_hedge_pde},
    instrument::{
        AdvancedInstrument, BarrierKind, BarrierMonitoring, BarrierOption, Instrument, OptionType,
        Portfolio, Position, RebateTiming, ReverseConvertible,
    },
    market::MarketData,
    portfolio::Greeks,
    types::{BarrierLevel, NonNegativeF64, PositiveF64, Spot, Strike, TimeAdvance, TimeToMaturity},
    vol::local_vol::{LocalVolSurface, VolStickyRule},
};

pub use config::{DividendPolicy, PdeConfig, PdeWorkspace};
use config::{PdeMarket, PdeVol};
use solver::{effective_vol_bump, solve_instrument_vol_bumps};
pub use surface::evaluate_pde_surface;

pub(crate) const TIME_TOL: f64 = 1e-12;

/// Evaluates all 8 risk metrics for a single [`Instrument`] using the 1D Crank-Nicolson PDE solver.
///
/// # Errors
/// Returns [`DomainError`] if grid construction or tridiagonal solve fails.
pub fn price_instrument_pde(
    instrument: &Instrument,
    market: &MarketData,
    config: PdeConfig,
) -> Result<Greeks, DomainError> {
    let mut ws = PdeWorkspace::new();
    let lv = build_local_vol(market, config)?;
    let spot = market.spot.value();
    price_instrument_with_local_vol(instrument, market, lv.as_ref(), spot, config, &mut ws)
}

pub(crate) fn build_local_vol(
    market: &MarketData,
    config: PdeConfig,
) -> Result<Option<LocalVolSurface>, DomainError> {
    match market.vol_surface.as_ref() {
        None => Ok(None),
        Some(iv) => Ok(Some(LocalVolSurface::from_market(
            iv.clone(),
            market,
            config.sticky_rule(),
            config.local_vol_config(),
        )?)),
    }
}

#[inline]
pub(crate) fn needs_sticky_anchor_chain_rule(lv: Option<&LocalVolSurface>) -> bool {
    lv.is_some_and(|s| {
        s.sticky_rule() != VolStickyRule::StickyLocalVol && s.iv_surface().params().eta() != 0.0
    })
}

#[inline]
pub(crate) fn make_pde_mkt<'a>(
    market: &'a MarketData,
    config: PdeConfig,
    vol: PdeVol<'a>,
) -> PdeMarket<'a> {
    PdeMarket {
        vol,
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: market.dividends.as_slice(),
        dividend_policy: config.dividend_policy(),
    }
}

fn price_instrument_with_local_vol(
    instrument: &Instrument,
    market: &MarketData,
    lv: Option<&LocalVolSurface>,
    spot: f64,
    config: PdeConfig,
    ws: &mut PdeWorkspace,
) -> Result<Greeks, DomainError> {
    let mat = instrument.maturity().years();
    if mat <= TIME_TOL {
        return Ok(Greeks {
            pv: instrument.expiry_payoff(spot),
            ..Greeks::ZERO
        });
    }

    let Some(lv_surf) = lv else {
        let pde_mkt = make_pde_mkt(market, config, PdeVol::Flat(market.flat_vol.value()));
        return price_instrument_with_ws(instrument, pde_mkt, spot, config, ws);
    };

    let ref_vol = lv_surf.representative_vol();
    let mid = price_instrument_with_ws(
        instrument,
        make_pde_mkt(
            market,
            config,
            PdeVol::Local {
                surface: lv_surf,
                ref_vol,
            },
        ),
        spot,
        config,
        ws,
    )?;

    if !needs_sticky_anchor_chain_rule(Some(lv_surf)) {
        return Ok(mid);
    }

    let pure_headroom = spot - lv_surf.d_pv_0();
    if pure_headroom <= 1e-2 {
        return Ok(mid);
    }
    let ds = (0.005 * spot).max(1e-3).min(0.25 * pure_headroom);
    let lv_dn = lv_surf.reanchor(Spot::new(spot - ds)?)?;
    let lv_up = lv_surf.reanchor(Spot::new(spot + ds)?)?;

    // Exact chain-rule anchor bumps at fixed spot `spot` (zero barrier/digital smearing).
    let anc_dn = price_instrument_with_ws(
        instrument,
        make_pde_mkt(
            market,
            config,
            PdeVol::Local {
                surface: &lv_dn,
                ref_vol,
            },
        ),
        spot,
        config,
        ws,
    )?;
    let anc_up = price_instrument_with_ws(
        instrument,
        make_pde_mkt(
            market,
            config,
            PdeVol::Local {
                surface: &lv_up,
                ref_vol,
            },
        ),
        spot,
        config,
        ws,
    )?;

    let inv_2ds = 1.0 / (2.0 * ds);
    let inv_ds2 = 1.0 / (ds * ds);
    Ok(Greeks {
        pv: mid.pv,
        delta: mid.delta + (anc_up.pv - anc_dn.pv) * inv_2ds,
        gamma: mid.gamma
            + 2.0 * (anc_up.delta - anc_dn.delta) * inv_2ds
            + (anc_up.pv - 2.0 * mid.pv + anc_dn.pv) * inv_ds2,
        vega: mid.vega,
        vanna: mid.vanna + (anc_up.vega - anc_dn.vega) * inv_2ds,
        volga: mid.volga,
        charm: mid.charm + (anc_up.theta - anc_dn.theta) * inv_2ds,
        theta: mid.theta,
    })
}

fn price_instrument_with_ws(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    spot: f64,
    config: PdeConfig,
    ws: &mut PdeWorkspace,
) -> Result<Greeks, DomainError> {
    let mat = instrument.maturity().years();
    if mat <= TIME_TOL {
        return Ok(Greeks {
            pv: instrument.expiry_payoff(spot),
            ..Greeks::ZERO
        });
    }

    let spots = [spot];
    let snaps = [0.0];
    let dvol = effective_vol_bump(market.vol.base_atm_vol());
    let (dn, up, mid) =
        solve_instrument_vol_bumps(instrument, market, &spots, &snaps, config, true, ws)?;
    let base = mid.as_ref().ok_or(DomainError::PdeFailure {
        reason: "missing center snapshot from frozen vol-bump solve",
    })?;

    let (bond_pv, bond_theta) = match instrument {
        Instrument::ReverseConvertible(rc) => rc.bond_pv_theta_at(market.discount_curve, 0.0),
        Instrument::Vanilla { .. } | Instrument::Digital { .. } | Instrument::Barrier(_) => {
            (0.0, 0.0)
        }
    };

    Ok(Greeks {
        pv: base.pv[0] + bond_pv,
        delta: base.delta[0],
        gamma: base.gamma[0],
        vega: (up.pv[0] - dn.pv[0]) / (2.0 * dvol),
        vanna: (up.delta[0] - dn.delta[0]) / (2.0 * dvol),
        volga: (up.pv[0] - 2.0 * base.pv[0] + dn.pv[0]) / (dvol * dvol),
        charm: base.charm[0],
        theta: base.theta[0] + bond_theta,
    })
}

/// Evaluates all 8 risk metrics across a [`Portfolio`] at `market` and calendar time advance `dt`.
///
/// # Errors
/// Returns [`DomainError`] if any PDE solve fails.
pub fn price_portfolio_pde(
    portfolio: &Portfolio,
    market: &MarketData,
    time_advance: TimeAdvance,
    config: PdeConfig,
) -> Result<Greeks, DomainError> {
    if time_advance.is_zero() {
        return price_portfolio_pde_at_market(portfolio, market, config);
    }
    let shifted_market = market.advance_time(time_advance);
    let lv = build_local_vol(&shifted_market, config)?;

    let spot = shifted_market.spot.value();
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };
    let mut ws = PdeWorkspace::new();

    for pos in portfolio.positions() {
        let g = match pos.instrument().advance_time(time_advance) {
            AdvancedInstrument::Live(inst) => price_instrument_with_local_vol(
                &inst,
                &shifted_market,
                lv.as_ref(),
                spot,
                config,
                &mut ws,
            )?,
            AdvancedInstrument::Expired => Greeks {
                pv: pos.instrument().expiry_payoff(spot),
                ..Greeks::ZERO
            },
            AdvancedInstrument::CashAtExpiry { amount, maturity } => {
                let pv = amount * (-shifted_market.discount_curve.integral_raw(maturity)).exp();
                let r0 = shifted_market.discount_curve.forward_rate_raw(0.0);
                Greeks {
                    pv,
                    theta: r0 * pv,
                    ..Greeks::ZERO
                }
            }
            AdvancedInstrument::RcBondOnly(rc) => {
                let (pv, theta) = rc.bond_pv_theta_at(&shifted_market.discount_curve, 0.0);
                Greeks {
                    pv,
                    theta,
                    ..Greeks::ZERO
                }
            }
        };
        total += g.scale(pos.quantity());
    }
    Ok(total)
}

/// Evaluates all 8 risk metrics across a [`Portfolio`] at `time_advance == 0`.
///
/// # Errors
/// Returns [`DomainError`] if any PDE solve fails.
pub fn price_portfolio_pde_at_market(
    portfolio: &Portfolio,
    market: &MarketData,
    config: PdeConfig,
) -> Result<Greeks, DomainError> {
    let lv = build_local_vol(market, config)?;
    let spot = market.spot.value();
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };
    let mut ws = PdeWorkspace::new();

    for pos in portfolio.positions() {
        let g = price_instrument_with_local_vol(
            pos.instrument(),
            market,
            lv.as_ref(),
            spot,
            config,
            &mut ws,
        )?;
        total += g.scale(pos.quantity());
    }
    Ok(total)
}

/// Canonical unhedged positions and Vega hedge instrument for the M3 stylized exotic issuer book:
/// - Short 1× 1Y Barrier Reverse Convertible (Notional 1000, K=100, Coupon 9%, Continuous D&I B=80)
/// - Short 5× 6M Continuous Up-and-Out Call (K=98, Barrier=118, zero rebate)
/// - Short 40× 6M Digital Put (K=95)
/// - Vega Hedge: 1Y `K=105` Vanilla Call
///
/// # Errors
/// Returns [`DomainError`] only if internal constants fail validation (never happens).
pub fn reference_exotic_issuer_spec() -> Result<(Vec<Position>, VegaHedgeInstrument), DomainError> {
    let brc = ReverseConvertible::barrier(
        PositiveF64::new(1000.0, "notional")?,
        Strike::new(100.0)?,
        TimeToMaturity::new(1.0)?,
        NonNegativeF64::new(0.09, "coupon_rate")?,
        BarrierLevel::new(80.0)?,
        BarrierMonitoring::Continuous,
    )?;

    let uo_call = BarrierOption::new(
        OptionType::Call,
        BarrierKind::UpAndOut,
        Strike::new(98.0)?,
        BarrierLevel::new(118.0)?,
        TimeToMaturity::new(0.5)?,
        BarrierMonitoring::Continuous,
        NonNegativeF64::ZERO,
        RebateTiming::AtExpiry,
    )?;

    let dig_put = Instrument::Digital {
        option_type: OptionType::Put,
        strike: Strike::new(95.0)?,
        maturity: TimeToMaturity::new(0.5)?,
    };

    let positions = vec![
        Position::new(Instrument::ReverseConvertible(brc), -1.0)?,
        Position::new(Instrument::Barrier(uo_call), -5.0)?,
        Position::new(dig_put, -40.0)?,
    ];

    let vega_hedge = VegaHedgeInstrument::new(
        crate::portfolio::AnalyticKind::VanillaCall,
        Strike::new(105.0)?,
        TimeToMaturity::new(1.0)?,
    );

    Ok((positions, vega_hedge))
}

/// Builds the canonical M3 exotic issuer portfolio initially **delta-neutral**, **vega-neutral**,
/// and **PV-neutral (`PnL` view)** under the 1D-PDE engine.
///
/// # Errors
/// Returns [`DomainError`] if PDE evaluation or hedging fails.
pub fn reference_exotic_issuer_portfolio(
    market: &MarketData,
    config: PdeConfig,
) -> Result<Portfolio, DomainError> {
    let (positions, vega_hedge) = reference_exotic_issuer_spec()?;
    let mut base = Portfolio::with_capacity(positions.len() + 2);
    for pos in positions {
        base.push_position(pos);
    }
    let sol = solve_delta_vega_hedge_pde(&base, vega_hedge, market, config)?;
    apply_hedge_portfolio(&base, Some(vega_hedge), sol, true)
}

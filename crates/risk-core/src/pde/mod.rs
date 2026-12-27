//! Public 1D finite-difference PDE pricing, Greeks, parallel `RiskSurface` evaluation,
//! and canonical exotic issuer portfolio presets for Milestone 3 (M3).

pub mod grid;
pub mod solver;
#[cfg(test)]
mod tests;
pub mod tridiag;

use rayon::prelude::*;

use crate::{
    DomainError,
    hedge::{VegaHedgeInstrument, apply_hedge_portfolio, solve_delta_vega_hedge_pde},
    instrument::{
        BarrierKind, BarrierMonitoring, BarrierOption, Instrument, OptionType, Portfolio, Position,
        RebateTiming, ReverseConvertible,
    },
    market::MarketData,
    portfolio::{Greeks, RiskMetric},
    surface::{NonNegativeAxis, PositiveAxis, RiskSurface, SurfaceAxes},
    types::{BarrierLevel, NonNegativeF64, PositiveF64, Strike, TimeAdvance, TimeToMaturity},
};

pub use solver::{DividendPolicy, PdeConfig, PdeWorkspace};
use solver::{
    PdeMarket, PdeSnapshotSet, effective_vol_bump, rc_bond_pv_theta_raw, solve_instrument_into,
    solve_instrument_snapshots, solve_instrument_vol_bumps,
};

const TIME_TOL: f64 = 1e-12;

/// Materializes a [`DividendSchedule`] as `(ex_time, amount)` tuples for the PDE kernel.
fn dividends_vec(market: &MarketData) -> Vec<(f64, f64)> {
    market
        .dividends
        .as_slice()
        .iter()
        .map(|d| (d.ex_time(), d.amount()))
        .collect()
}

/// Evaluates intrinsic payoff for an expired instrument (`rem_t == 0`) at spot `s`.
fn expiry_payoff_value(instrument: &Instrument, spot: f64) -> f64 {
    match instrument {
        Instrument::Vanilla {
            option_type: OptionType::Call,
            strike,
            ..
        } => (spot - strike.value()).max(0.0),
        Instrument::Vanilla {
            option_type: OptionType::Put,
            strike,
            ..
        } => (strike.value() - spot).max(0.0),
        Instrument::Digital {
            option_type: OptionType::Call,
            strike,
            ..
        } => {
            if spot > strike.value() {
                1.0
            } else {
                0.0
            }
        }
        Instrument::Digital {
            option_type: OptionType::Put,
            strike,
            ..
        } => {
            if spot < strike.value() {
                1.0
            } else {
                0.0
            }
        }
        Instrument::Barrier(bar) => {
            let knocked = if bar.barrier_kind.is_down() {
                spot <= bar.barrier.value()
            } else {
                spot >= bar.barrier.value()
            };
            let vanilla = match bar.option_type {
                OptionType::Call => (spot - bar.strike.value()).max(0.0),
                OptionType::Put => (bar.strike.value() - spot).max(0.0),
            };
            if bar.barrier_kind.is_knock_out() {
                if knocked { bar.rebate.value() } else { vanilla }
            } else if knocked {
                vanilla
            } else {
                bar.rebate.value()
            }
        }
        Instrument::ReverseConvertible(rc) => {
            let put = (rc.strike.value() - spot).max(0.0);
            let put_active = match &rc.knock_in_barrier {
                None => true,
                Some((bar, _)) => spot <= bar.value(),
            };
            let put_val = if put_active { put } else { 0.0 };
            rc.notional.value() - rc.put_ratio() * put_val
        }
    }
}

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
    let divs = dividends_vec(market);
    let pde_mkt = PdeMarket {
        vol: market.flat_vol.value(),
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: &divs,
        dividend_policy: config.dividend_policy,
    };
    price_instrument_with_ws(instrument, pde_mkt, market.spot.value(), config, &mut ws)
}

fn price_instrument_with_ws(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    spot: f64,
    config: PdeConfig,
    ws: &mut PdeWorkspace,
) -> Result<Greeks, DomainError> {
    // Handle expired instruments cleanly without calling PDE solver.
    let mat = instrument_maturity(instrument);
    if mat <= TIME_TOL {
        return Ok(Greeks {
            pv: expiry_payoff_value(instrument, spot),
            ..Greeks::ZERO
        });
    }

    let spots = [spot];
    let snaps = [0.0];
    let base = solve_instrument_snapshots(instrument, market, &spots, &snaps, config, ws)?;
    let dvol = effective_vol_bump(market.vol);
    let (dn, up, mid) =
        solve_instrument_vol_bumps(instrument, market, &spots, &snaps, config, true, ws)?;
    let mid_pv = mid.map_or(base.pv[0], |m| m.pv[0]);

    Ok(Greeks {
        pv: base.pv[0],
        delta: base.delta[0],
        gamma: base.gamma[0],
        vega: (up.pv[0] - dn.pv[0]) / (2.0 * dvol),
        vanna: (up.delta[0] - dn.delta[0]) / (2.0 * dvol),
        volga: (up.pv[0] - 2.0 * mid_pv + dn.pv[0]) / (dvol * dvol),
        charm: base.charm[0],
        theta: base.theta[0],
    })
}

fn instrument_maturity(instrument: &Instrument) -> f64 {
    match instrument {
        Instrument::Vanilla { maturity, .. } | Instrument::Digital { maturity, .. } => {
            maturity.years()
        }
        Instrument::Barrier(bar) => bar.maturity.years(),
        Instrument::ReverseConvertible(rc) => rc.maturity.years(),
    }
}

/// Result of advancing a live instrument forward in valuation time by `dt`.
enum AdvancedInstrument {
    Live(Instrument),
    Expired,
    /// Deterministic discounted cash payout (e.g. Knock-In with no remaining discrete observations).
    CashAtExpiry {
        amount: f64,
        maturity: f64,
    },
    /// Reverse Convertible whose discrete Knock-In barrier expired unhit (pure bond + coupons).
    RcBondOnly(ReverseConvertible),
}

fn advance_instrument(instrument: &Instrument, dt: TimeAdvance) -> AdvancedInstrument {
    if dt.is_zero() {
        return AdvancedInstrument::Live(instrument.clone());
    }
    match instrument {
        Instrument::Vanilla {
            option_type,
            strike,
            maturity,
        } => {
            let rem = maturity.advance(dt);
            if rem.years() <= TIME_TOL {
                AdvancedInstrument::Expired
            } else {
                AdvancedInstrument::Live(Instrument::Vanilla {
                    option_type: *option_type,
                    strike: *strike,
                    maturity: rem,
                })
            }
        }
        Instrument::Digital {
            option_type,
            strike,
            maturity,
        } => {
            let rem = maturity.advance(dt);
            if rem.years() <= TIME_TOL {
                AdvancedInstrument::Expired
            } else {
                AdvancedInstrument::Live(Instrument::Digital {
                    option_type: *option_type,
                    strike: *strike,
                    maturity: rem,
                })
            }
        }
        Instrument::Barrier(bar) => {
            let (shifted, has_obs) = bar.advance_time_with_monitoring(dt);
            if shifted.maturity.years() <= TIME_TOL {
                AdvancedInstrument::Expired
            } else if !has_obs {
                if bar.barrier_kind.is_knock_out() {
                    AdvancedInstrument::Live(Instrument::Vanilla {
                        option_type: shifted.option_type,
                        strike: shifted.strike,
                        maturity: shifted.maturity,
                    })
                } else {
                    AdvancedInstrument::CashAtExpiry {
                        amount: shifted.rebate.value(),
                        maturity: shifted.maturity.years(),
                    }
                }
            } else {
                AdvancedInstrument::Live(Instrument::Barrier(shifted))
            }
        }
        Instrument::ReverseConvertible(rc) => {
            let rem = rc.maturity.advance(dt);
            if rem.years() <= TIME_TOL {
                AdvancedInstrument::Expired
            } else {
                let coupons = rc.coupons.advance_time(dt);
                match &rc.knock_in_barrier {
                    None => AdvancedInstrument::Live(Instrument::ReverseConvertible(
                        ReverseConvertible {
                            notional: rc.notional,
                            strike: rc.strike,
                            maturity: rem,
                            coupons,
                            knock_in_barrier: None,
                        },
                    )),
                    Some((barrier, mon)) => match mon.advance_time(dt) {
                        Some(rem_mon) => AdvancedInstrument::Live(Instrument::ReverseConvertible(
                            ReverseConvertible {
                                notional: rc.notional,
                                strike: rc.strike,
                                maturity: rem,
                                coupons,
                                knock_in_barrier: Some((*barrier, rem_mon)),
                            },
                        )),
                        None => AdvancedInstrument::RcBondOnly(ReverseConvertible {
                            notional: rc.notional,
                            strike: rc.strike,
                            maturity: rem,
                            coupons,
                            knock_in_barrier: None,
                        }),
                    },
                }
            }
        }
    }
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
    let divs = dividends_vec(&shifted_market);
    let pde_mkt = PdeMarket {
        vol: shifted_market.flat_vol.value(),
        discount_curve: &shifted_market.discount_curve,
        borrow_curve: &shifted_market.borrow_curve,
        dividends: &divs,
        dividend_policy: config.dividend_policy,
    };

    let spot = shifted_market.spot.value();
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };
    let mut ws = PdeWorkspace::new();

    for pos in portfolio.positions() {
        let g = match advance_instrument(&pos.instrument, time_advance) {
            AdvancedInstrument::Live(inst) => {
                price_instrument_with_ws(&inst, pde_mkt, spot, config, &mut ws)?
            }
            AdvancedInstrument::Expired => Greeks {
                pv: expiry_payoff_value(&pos.instrument, spot),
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
                let (pv, theta) = rc_bond_pv_theta_raw(&rc, &shifted_market.discount_curve, 0.0);
                Greeks {
                    pv,
                    theta,
                    ..Greeks::ZERO
                }
            }
        };
        total += g.scale(pos.quantity);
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
    let divs = dividends_vec(market);
    let pde_mkt = PdeMarket {
        vol: market.flat_vol.value(),
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: &divs,
        dividend_policy: config.dividend_policy,
    };
    let spot = market.spot.value();
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };
    let mut ws = PdeWorkspace::new();

    for pos in portfolio.positions() {
        let g = price_instrument_with_ws(&pos.instrument, pde_mkt, spot, config, &mut ws)?;
        total += g.scale(pos.quantity);
    }
    Ok(total)
}

/// Evaluates a 2D [`RiskSurface`] across a [`Portfolio`] using the 1D PDE engine.
///
/// - **`SpotVsTime`**: Executes **1 backward PDE pass per instrument** to obtain all time rows
///   and spot columns simultaneously (2 passes for `Vega`/`Vanna`, 3 for `Volga`).
/// - **`SpotVsVol`**: Parallelizes across volatility rows with `rayon` using reusable
///   per-thread [`PdeWorkspace`] buffers (zero per-step allocations).
///
/// # Errors
/// Returns [`DomainError`] if any PDE solve fails.
pub fn evaluate_pde_surface(
    portfolio: &Portfolio,
    market: &MarketData,
    axes: &SurfaceAxes,
    metric: RiskMetric,
    config: PdeConfig,
) -> Result<RiskSurface, DomainError> {
    match *axes {
        SurfaceAxes::SpotVsVol {
            spot,
            vol,
            time_advance,
        } => eval_pde_spot_vs_vol(portfolio, market, spot, vol, time_advance, metric, config),
        SurfaceAxes::SpotVsTime {
            spot,
            time_advance,
            vol,
        } => eval_pde_spot_vs_time(portfolio, market, spot, time_advance, vol, metric, config),
    }
}

type VolRow = (Vec<f64>, Vec<f64>);

struct SpotVsVolContext<'a> {
    shifted_market: &'a MarketData,
    divs: &'a [(f64, f64)],
    advanced: &'a [(AdvancedInstrument, f64, &'a Instrument)],
    spots: &'a [f64],
    vols: &'a [f64],
    cash: f64,
    shares: f64,
    metric: RiskMetric,
    config: PdeConfig,
}

fn eval_pde_spot_vs_vol(
    portfolio: &Portfolio,
    market: &MarketData,
    spot_axis: PositiveAxis,
    vol_axis: PositiveAxis,
    time_advance: TimeAdvance,
    metric: RiskMetric,
    config: PdeConfig,
) -> Result<RiskSurface, DomainError> {
    let spots = spot_axis.ticks();
    let vols = vol_axis.ticks();
    let ny = vols.len();

    let shifted_market = market.advance_time(time_advance);
    let divs = dividends_vec(&shifted_market);
    let advanced: Vec<(AdvancedInstrument, f64, &Instrument)> = portfolio
        .positions()
        .iter()
        .map(|p| {
            (
                advance_instrument(&p.instrument, time_advance),
                p.quantity,
                &p.instrument,
            )
        })
        .collect();

    let ctx = SpotVsVolContext {
        shifted_market: &shifted_market,
        divs: &divs,
        advanced: &advanced,
        spots: &spots,
        vols: &vols,
        cash: portfolio.cash(),
        shares: portfolio.underlying_shares(),
        metric,
        config,
    };

    let need_vol_fd = matches!(
        metric,
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga
    );
    let dv_axis = if ny >= 2 {
        (vol_axis.max() - vol_axis.min()) / ((ny - 1) as f64)
    } else {
        1.0
    };
    let values = if need_vol_fd && dv_axis <= 0.015 && (vol_axis.min() - dv_axis) > 1e-4 {
        eval_spot_vs_vol_padded(&ctx, vol_axis, dv_axis)?
    } else {
        eval_spot_vs_vol_direct(&ctx, need_vol_fd)?
    };
    Ok(build_surface(
        metric,
        "Spot",
        "Volatility",
        &spots,
        &vols,
        values,
    ))
}

fn eval_spot_vs_vol_padded(
    ctx: &SpotVsVolContext<'_>,
    vol_axis: PositiveAxis,
    dv_axis: f64,
) -> Result<Vec<f32>, DomainError> {
    let nx = ctx.spots.len();
    let ny = ctx.vols.len();
    let mut ext_vols = Vec::with_capacity(ny + 2);
    ext_vols.push(vol_axis.min() - dv_axis);
    ext_vols.extend_from_slice(ctx.vols);
    ext_vols.push(vol_axis.max() + dv_axis);

    let row_results: Vec<Result<VolRow, DomainError>> = ext_vols
        .par_iter()
        .map_init(PdeWorkspace::new, |ws, &sigma| {
            let pde_mkt = PdeMarket {
                vol: sigma,
                discount_curve: &ctx.shifted_market.discount_curve,
                borrow_curve: &ctx.shifted_market.borrow_curve,
                dividends: ctx.divs,
                dividend_policy: ctx.config.dividend_policy,
            };
            let mut pv_row = vec![0.0; nx];
            let mut delta_row = vec![0.0; nx];
            let mut buf = PdeSnapshotSet::zeros(nx, 1);

            for (adv, qty, orig) in ctx.advanced {
                match adv {
                    AdvancedInstrument::Live(inst) => {
                        solve_instrument_into(
                            inst,
                            pde_mkt,
                            ctx.spots,
                            &[0.0],
                            ctx.config,
                            ws,
                            &mut buf,
                        )?;
                        for ix in 0..nx {
                            pv_row[ix] += qty * buf.pv[ix];
                            delta_row[ix] += qty * buf.delta[ix];
                        }
                    }
                    AdvancedInstrument::Expired => {
                        for (ix, &s) in ctx.spots.iter().enumerate() {
                            pv_row[ix] += qty * expiry_payoff_value(orig, s);
                        }
                    }
                    AdvancedInstrument::CashAtExpiry { amount, maturity } => {
                        let pv = amount
                            * (-ctx.shifted_market.discount_curve.integral_raw(*maturity)).exp();
                        for c in &mut pv_row {
                            *c += qty * pv;
                        }
                    }
                    AdvancedInstrument::RcBondOnly(rc) => {
                        let (pv, _) =
                            rc_bond_pv_theta_raw(rc, &ctx.shifted_market.discount_curve, 0.0);
                        for c in &mut pv_row {
                            *c += qty * pv;
                        }
                    }
                }
            }
            Ok((pv_row, delta_row))
        })
        .collect();

    let mut rows = Vec::with_capacity(row_results.len());
    for res in row_results {
        rows.push(res?);
    }

    let mut values = vec![0.0_f32; nx * ny];
    for iy in 0..ny {
        let (pv_dn, d_dn) = &rows[iy];
        let (pv_mid, _) = &rows[iy + 1];
        let (pv_up, d_up) = &rows[iy + 2];
        let out_row = &mut values[iy * nx..(iy + 1) * nx];
        for ix in 0..nx {
            let v = match ctx.metric {
                RiskMetric::Vega => (pv_up[ix] - pv_dn[ix]) / (2.0 * dv_axis),
                RiskMetric::Vanna => (d_up[ix] - d_dn[ix]) / (2.0 * dv_axis),
                RiskMetric::Volga => {
                    (pv_up[ix] - 2.0 * pv_mid[ix] + pv_dn[ix]) / (dv_axis * dv_axis)
                }
                RiskMetric::Pv
                | RiskMetric::Delta
                | RiskMetric::Gamma
                | RiskMetric::Charm
                | RiskMetric::Theta => 0.0,
            };
            out_row[ix] = v as f32;
        }
    }
    Ok(values)
}

fn eval_spot_vs_vol_direct(
    ctx: &SpotVsVolContext<'_>,
    need_vol_fd: bool,
) -> Result<Vec<f32>, DomainError> {
    let nx = ctx.spots.len();
    let ny = ctx.vols.len();
    let mut values = vec![0.0_f32; nx * ny];

    let err: Result<(), DomainError> = values
        .par_chunks_mut(nx)
        .enumerate()
        .map_init(PdeWorkspace::new, |ws, (iy, row)| {
            let acc = eval_single_vol_row(ctx, ctx.vols[iy], need_vol_fd, ws)?;
            for (ix, cell) in row.iter_mut().enumerate() {
                *cell = acc[ix] as f32;
            }
            Ok(())
        })
        .collect();
    err?;
    Ok(values)
}

fn eval_single_vol_row(
    ctx: &SpotVsVolContext<'_>,
    sigma: f64,
    need_vol_fd: bool,
    ws: &mut PdeWorkspace,
) -> Result<Vec<f64>, DomainError> {
    let nx = ctx.spots.len();
    let pde_mkt = PdeMarket {
        vol: sigma,
        discount_curve: &ctx.shifted_market.discount_curve,
        borrow_curve: &ctx.shifted_market.borrow_curve,
        dividends: ctx.divs,
        dividend_policy: ctx.config.dividend_policy,
    };

    let mut acc = vec![0.0; nx];
    match ctx.metric {
        RiskMetric::Pv => {
            for (ix, &s) in ctx.spots.iter().enumerate() {
                acc[ix] = ctx.cash + ctx.shares * s;
            }
        }
        RiskMetric::Delta => acc.fill(ctx.shares),
        RiskMetric::Gamma
        | RiskMetric::Vega
        | RiskMetric::Vanna
        | RiskMetric::Volga
        | RiskMetric::Charm
        | RiskMetric::Theta => {}
    }

    let dvol = effective_vol_bump(sigma);
    let mut buf = PdeSnapshotSet::zeros(nx, 1);

    for (adv, qty, orig) in ctx.advanced {
        match adv {
            AdvancedInstrument::Live(inst) => {
                if need_vol_fd {
                    let (dn, up, mid) = solve_instrument_vol_bumps(
                        inst,
                        pde_mkt,
                        ctx.spots,
                        &[0.0],
                        ctx.config,
                        ctx.metric == RiskMetric::Volga,
                        ws,
                    )?;
                    accumulate_vol_metric(&mut acc, *qty, ctx.metric, dvol, &dn, &up, mid.as_ref());
                } else {
                    solve_instrument_into(
                        inst,
                        pde_mkt,
                        ctx.spots,
                        &[0.0],
                        ctx.config,
                        ws,
                        &mut buf,
                    )?;
                    accumulate_base_metric(&mut acc, *qty, ctx.metric, &buf);
                }
            }
            AdvancedInstrument::Expired => {
                if ctx.metric == RiskMetric::Pv {
                    for (ix, &s) in ctx.spots.iter().enumerate() {
                        acc[ix] += qty * expiry_payoff_value(orig, s);
                    }
                }
            }
            AdvancedInstrument::CashAtExpiry { amount, maturity } => {
                let pv =
                    amount * (-ctx.shifted_market.discount_curve.integral_raw(*maturity)).exp();
                let r0 = ctx.shifted_market.discount_curve.forward_rate_raw(0.0);
                accumulate_pv_theta(&mut acc, *qty, ctx.metric, pv, r0 * pv);
            }
            AdvancedInstrument::RcBondOnly(rc) => {
                let (pv, theta) = rc_bond_pv_theta_raw(rc, &ctx.shifted_market.discount_curve, 0.0);
                accumulate_pv_theta(&mut acc, *qty, ctx.metric, pv, theta);
            }
        }
    }
    Ok(acc)
}

#[inline]
fn accumulate_pv_theta(acc: &mut [f64], qty: f64, metric: RiskMetric, pv: f64, theta: f64) {
    match metric {
        RiskMetric::Pv => acc.iter_mut().for_each(|c| *c += qty * pv),
        RiskMetric::Theta => acc.iter_mut().for_each(|c| *c += qty * theta),
        RiskMetric::Delta
        | RiskMetric::Gamma
        | RiskMetric::Vega
        | RiskMetric::Vanna
        | RiskMetric::Volga
        | RiskMetric::Charm => {}
    }
}

#[inline]
fn accumulate_base_metric(acc: &mut [f64], qty: f64, metric: RiskMetric, buf: &PdeSnapshotSet) {
    for (ix, cell) in acc.iter_mut().enumerate() {
        let v = match metric {
            RiskMetric::Pv => buf.pv[ix],
            RiskMetric::Delta => buf.delta[ix],
            RiskMetric::Gamma => buf.gamma[ix],
            RiskMetric::Charm => buf.charm[ix],
            RiskMetric::Theta => buf.theta[ix],
            RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => 0.0,
        };
        *cell += qty * v;
    }
}

#[inline]
fn accumulate_vol_metric(
    acc: &mut [f64],
    qty: f64,
    metric: RiskMetric,
    dvol: f64,
    dn: &PdeSnapshotSet,
    up: &PdeSnapshotSet,
    mid: Option<&PdeSnapshotSet>,
) {
    for (ix, cell) in acc.iter_mut().enumerate() {
        let v = match metric {
            RiskMetric::Vega => (up.pv[ix] - dn.pv[ix]) / (2.0 * dvol),
            RiskMetric::Vanna => (up.delta[ix] - dn.delta[ix]) / (2.0 * dvol),
            RiskMetric::Volga => {
                let m = mid.map_or(0.0, |mm| mm.pv[ix]);
                (up.pv[ix] - 2.0 * m + dn.pv[ix]) / (dvol * dvol)
            }
            RiskMetric::Pv
            | RiskMetric::Delta
            | RiskMetric::Gamma
            | RiskMetric::Charm
            | RiskMetric::Theta => 0.0,
        };
        *cell += qty * v;
    }
}

fn eval_pde_spot_vs_time(
    portfolio: &Portfolio,
    market: &MarketData,
    spot_axis: PositiveAxis,
    time_axis: NonNegativeAxis,
    vol: crate::types::Volatility,
    metric: RiskMetric,
    config: PdeConfig,
) -> Result<RiskSurface, DomainError> {
    let spots = spot_axis.ticks();
    let times = time_axis.ticks();
    let nx = spots.len();
    let ny = times.len();
    let sigma = vol.value();
    let divs = dividends_vec(market);

    let pde_mkt = PdeMarket {
        vol: sigma,
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: &divs,
        dividend_policy: config.dividend_policy,
    };

    let inst_contributions: Vec<Result<Vec<f64>, DomainError>> = portfolio
        .positions()
        .par_iter()
        .map_init(PdeWorkspace::new, |ws, pos| {
            eval_position_time_surface(pos, pde_mkt, &spots, &times, metric, config, ws)
        })
        .collect();

    let mut total = vec![0.0; nx * ny];
    let cash = portfolio.cash();
    let shares = portfolio.underlying_shares();
    match metric {
        RiskMetric::Pv => {
            for iy in 0..ny {
                for (ix, &s) in spots.iter().enumerate() {
                    total[iy * nx + ix] = cash + shares * s;
                }
            }
        }
        RiskMetric::Delta => total.fill(shares),
        RiskMetric::Gamma
        | RiskMetric::Vega
        | RiskMetric::Vanna
        | RiskMetric::Volga
        | RiskMetric::Charm
        | RiskMetric::Theta => {}
    }

    for res in inst_contributions {
        let local = res?;
        for i in 0..total.len() {
            total[i] += local[i];
        }
    }

    let values = total.into_iter().map(|v| v as f32).collect();
    Ok(build_surface(
        metric,
        "Spot",
        "Time Advance (yr)",
        &spots,
        &times,
        values,
    ))
}

fn eval_position_time_surface(
    pos: &Position,
    pde_mkt: PdeMarket<'_>,
    spots: &[f64],
    times: &[f64],
    metric: RiskMetric,
    config: PdeConfig,
    ws: &mut PdeWorkspace,
) -> Result<Vec<f64>, DomainError> {
    let nx = spots.len();
    let ny = times.len();
    let mat = instrument_maturity(&pos.instrument);
    let mut live_indices = Vec::with_capacity(ny);
    let mut live_times = Vec::with_capacity(ny);
    let mut local = vec![0.0; nx * ny];

    for (iy, &t) in times.iter().enumerate() {
        if t <= mat + TIME_TOL {
            live_indices.push(iy);
            live_times.push(t.min(mat));
        } else if metric == RiskMetric::Pv {
            for (ix, &s) in spots.iter().enumerate() {
                local[iy * nx + ix] = pos.quantity * expiry_payoff_value(&pos.instrument, s);
            }
        }
    }

    if live_times.is_empty() {
        return Ok(local);
    }

    let need_vol_fd = matches!(
        metric,
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga
    );
    if need_vol_fd {
        let dvol = effective_vol_bump(pde_mkt.vol);
        let (dn, up, mid) = solve_instrument_vol_bumps(
            &pos.instrument,
            pde_mkt,
            spots,
            &live_times,
            config,
            metric == RiskMetric::Volga,
            ws,
        )?;
        for (snap_idx, &iy) in live_indices.iter().enumerate() {
            let srow = snap_idx * nx;
            let drow = iy * nx;
            for ix in 0..nx {
                let v = match metric {
                    RiskMetric::Vega => (up.pv[srow + ix] - dn.pv[srow + ix]) / (2.0 * dvol),
                    RiskMetric::Vanna => (up.delta[srow + ix] - dn.delta[srow + ix]) / (2.0 * dvol),
                    RiskMetric::Volga => {
                        let m = mid.as_ref().map_or(0.0, |mm| mm.pv[srow + ix]);
                        (up.pv[srow + ix] - 2.0 * m + dn.pv[srow + ix]) / (dvol * dvol)
                    }
                    RiskMetric::Pv
                    | RiskMetric::Delta
                    | RiskMetric::Gamma
                    | RiskMetric::Charm
                    | RiskMetric::Theta => 0.0,
                };
                local[drow + ix] = pos.quantity * v;
            }
        }
    } else {
        let snap_set =
            solve_instrument_snapshots(&pos.instrument, pde_mkt, spots, &live_times, config, ws)?;
        for (snap_idx, &iy) in live_indices.iter().enumerate() {
            let srow = snap_idx * nx;
            let drow = iy * nx;
            for ix in 0..nx {
                let v = match metric {
                    RiskMetric::Pv => snap_set.pv[srow + ix],
                    RiskMetric::Delta => snap_set.delta[srow + ix],
                    RiskMetric::Gamma => snap_set.gamma[srow + ix],
                    RiskMetric::Charm => snap_set.charm[srow + ix],
                    RiskMetric::Theta => snap_set.theta[srow + ix],
                    RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => 0.0,
                };
                local[drow + ix] = pos.quantity * v;
            }
        }
    }
    Ok(local)
}

fn build_surface(
    metric: RiskMetric,
    x_label: &'static str,
    y_label: &'static str,
    x_f64: &[f64],
    y_f64: &[f64],
    values: Vec<f32>,
) -> RiskSurface {
    let mut min_value = f32::INFINITY;
    let mut max_value = f32::NEG_INFINITY;
    for &v in &values {
        if v < min_value {
            min_value = v;
        }
        if v > max_value {
            max_value = v;
        }
    }

    RiskSurface {
        metric,
        x_label,
        y_label,
        x_axis: x_f64.iter().map(|&x| x as f32).collect(),
        y_axis: y_f64.iter().map(|&y| y as f32).collect(),
        values,
        min_value,
        max_value,
    }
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

//! Public 1D finite-difference PDE pricing, Greeks, parallel `RiskSurface` evaluation,
//! and canonical exotic issuer portfolio presets for Milestone 3 (M3).

pub mod config;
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
        AdvancedInstrument, BarrierKind, BarrierMonitoring, BarrierOption, Instrument, OptionType,
        Portfolio, Position, RebateTiming, ReverseConvertible,
    },
    market::MarketData,
    portfolio::{Greeks, RiskMetric},
    surface::{NonNegativeAxis, PositiveAxis, RiskSurface, SurfaceAxes, build_surface},
    types::{BarrierLevel, NonNegativeF64, PositiveF64, Strike, TimeAdvance, TimeToMaturity},
};

pub use config::{DividendPolicy, PdeConfig, PdeWorkspace};
use config::{PdeMarket, PdeSnapshotSet};
use solver::{
    VolSweepSpec, VolSweepTarget, accumulate_instrument_vol_sweep_frozen, effective_vol_bump,
    solve_instrument_into, solve_instrument_snapshots, solve_instrument_vol_bumps,
};

const TIME_TOL: f64 = 1e-12;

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
    let pde_mkt = PdeMarket {
        vol: market.flat_vol.value(),
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: market.dividends.as_slice(),
        dividend_policy: config.dividend_policy(),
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
    let mat = instrument.maturity().years();
    if mat <= TIME_TOL {
        return Ok(Greeks {
            pv: instrument.expiry_payoff(spot),
            ..Greeks::ZERO
        });
    }

    let spots = [spot];
    let snaps = [0.0];
    let dvol = effective_vol_bump(market.vol);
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
    let pde_mkt = PdeMarket {
        vol: shifted_market.flat_vol.value(),
        discount_curve: &shifted_market.discount_curve,
        borrow_curve: &shifted_market.borrow_curve,
        dividends: shifted_market.dividends.as_slice(),
        dividend_policy: config.dividend_policy(),
    };

    let spot = shifted_market.spot.value();
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };
    let mut ws = PdeWorkspace::new();

    for pos in portfolio.positions() {
        let g = match pos.instrument().advance_time(time_advance) {
            AdvancedInstrument::Live(inst) => {
                price_instrument_with_ws(&inst, pde_mkt, spot, config, &mut ws)?
            }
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
    let pde_mkt = PdeMarket {
        vol: market.flat_vol.value(),
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: market.dividends.as_slice(),
        dividend_policy: config.dividend_policy(),
    };
    let spot = market.spot.value();
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };
    let mut ws = PdeWorkspace::new();

    for pos in portfolio.positions() {
        let g = price_instrument_with_ws(pos.instrument(), pde_mkt, spot, config, &mut ws)?;
        total += g.scale(pos.quantity());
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

struct SpotVsVolContext<'a> {
    shifted_market: &'a MarketData,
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
    let advanced: Vec<(AdvancedInstrument, f64, &Instrument)> = portfolio
        .positions()
        .iter()
        .map(|p| {
            (
                p.instrument().advance_time(time_advance),
                p.quantity(),
                p.instrument(),
            )
        })
        .collect();

    let ctx = SpotVsVolContext {
        shifted_market: &shifted_market,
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
    let values = if !need_vol_fd {
        eval_spot_vs_vol_base_frozen(&ctx)?
    } else if dv_axis <= 0.015 && (vol_axis.min() - dv_axis) > 1e-4 {
        eval_spot_vs_vol_padded(&ctx, vol_axis, dv_axis)?
    } else {
        eval_spot_vs_vol_direct(&ctx, true)?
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
    let n_ext = ext_vols.len();

    let base_mkt = PdeMarket {
        vol: vol_axis.max() + dv_axis,
        discount_curve: &ctx.shifted_market.discount_curve,
        borrow_curve: &ctx.shifted_market.borrow_curve,
        dividends: ctx.shifted_market.dividends.as_slice(),
        dividend_policy: ctx.config.dividend_policy(),
    };

    // Evaluate each live instrument across all ext_vols on a single frozen spatial/time grid
    // sized at max_vol, eliminating moving-grid discretization noise in Vega/Vanna/Volga.
    // Expired / CashAtExpiry / RcBondOnly have identically zero vol sensitivity and are skipped.
    let sweep_spec = VolSweepSpec {
        base_market: base_mkt,
        vols: &ext_vols,
        query_spots: ctx.spots,
        config: ctx.config,
    };
    let total_cells = n_ext * nx;
    let inst_sweeps = ctx
        .advanced
        .par_iter()
        .filter_map(|(adv, qty, _)| match adv {
            AdvancedInstrument::Live(inst) => Some((inst, *qty)),
            AdvancedInstrument::Expired
            | AdvancedInstrument::CashAtExpiry { .. }
            | AdvancedInstrument::RcBondOnly(_) => None,
        })
        .map_init(PdeWorkspace::new, |ws, (inst, qty)| {
            let mut pv_grid = vec![0.0; total_cells];
            let mut delta_grid = vec![0.0; total_cells];
            let mut target = VolSweepTarget::PvAndDelta {
                pv_grid: &mut pv_grid,
                delta_grid: &mut delta_grid,
            };
            accumulate_instrument_vol_sweep_frozen(inst, sweep_spec, qty, ws, &mut target)?;
            Ok((pv_grid, delta_grid))
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let mut pv_grid = vec![0.0; total_cells];
    let mut delta_grid = vec![0.0; total_cells];
    for (pvs, deltas) in inst_sweeps {
        for i in 0..total_cells {
            pv_grid[i] += pvs[i];
            delta_grid[i] += deltas[i];
        }
    }

    let mut values = vec![0.0_f32; nx * ny];
    for iy in 0..ny {
        let dn = iy * nx;
        let mid = (iy + 1) * nx;
        let up = (iy + 2) * nx;
        let out_row = &mut values[iy * nx..(iy + 1) * nx];
        for ix in 0..nx {
            let v = match ctx.metric {
                RiskMetric::Vega => (pv_grid[up + ix] - pv_grid[dn + ix]) / (2.0 * dv_axis),
                RiskMetric::Vanna => (delta_grid[up + ix] - delta_grid[dn + ix]) / (2.0 * dv_axis),
                RiskMetric::Volga => {
                    (pv_grid[up + ix] - 2.0 * pv_grid[mid + ix] + pv_grid[dn + ix])
                        / (dv_axis * dv_axis)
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

/// Evaluates base metrics (`Pv`, `Delta`, `Gamma`, `Charm`, `Theta`) across all `vols` using
/// a single frozen spatial/time grid per live instrument (avoiding `N_y - 1` grid rebuilds).
fn eval_spot_vs_vol_base_frozen(ctx: &SpotVsVolContext<'_>) -> Result<Vec<f32>, DomainError> {
    let nx = ctx.spots.len();
    let ny = ctx.vols.len();
    let total_cells = nx * ny;
    let max_vol = ctx.vols.iter().copied().fold(0.0_f64, f64::max);
    let base_mkt = PdeMarket {
        vol: max_vol,
        discount_curve: &ctx.shifted_market.discount_curve,
        borrow_curve: &ctx.shifted_market.borrow_curve,
        dividends: ctx.shifted_market.dividends.as_slice(),
        dividend_policy: ctx.config.dividend_policy(),
    };
    let sweep_spec = VolSweepSpec {
        base_market: base_mkt,
        vols: ctx.vols,
        query_spots: ctx.spots,
        config: ctx.config,
    };

    let inst_grids = ctx
        .advanced
        .par_iter()
        .map_init(PdeWorkspace::new, |ws, (adv, qty, orig)| {
            let mut out_grid = vec![0.0; total_cells];
            match adv {
                AdvancedInstrument::Live(inst) => {
                    let mut target = VolSweepTarget::SingleMetric {
                        metric: ctx.metric,
                        out_grid: &mut out_grid,
                    };
                    accumulate_instrument_vol_sweep_frozen(
                        inst,
                        sweep_spec,
                        *qty,
                        ws,
                        &mut target,
                    )?;
                }
                AdvancedInstrument::Expired => {
                    if ctx.metric == RiskMetric::Pv {
                        for iy in 0..ny {
                            let row = iy * nx;
                            for (ix, &s) in ctx.spots.iter().enumerate() {
                                out_grid[row + ix] += qty * orig.expiry_payoff(s);
                            }
                        }
                    }
                }
                AdvancedInstrument::CashAtExpiry { amount, maturity } => {
                    let pv =
                        amount * (-ctx.shifted_market.discount_curve.integral_raw(*maturity)).exp();
                    let r0 = ctx.shifted_market.discount_curve.forward_rate_raw(0.0);
                    accumulate_pv_theta(&mut out_grid, *qty, ctx.metric, pv, r0 * pv);
                }
                AdvancedInstrument::RcBondOnly(rc) => {
                    let (pv, theta) = rc.bond_pv_theta_at(&ctx.shifted_market.discount_curve, 0.0);
                    accumulate_pv_theta(&mut out_grid, *qty, ctx.metric, pv, theta);
                }
            }
            Ok(out_grid)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let mut total = vec![0.0; total_cells];
    match ctx.metric {
        RiskMetric::Pv => {
            for iy in 0..ny {
                let row = iy * nx;
                for (ix, &s) in ctx.spots.iter().enumerate() {
                    total[row + ix] = ctx.cash + ctx.shares * s;
                }
            }
        }
        RiskMetric::Delta => total.fill(ctx.shares),
        RiskMetric::Gamma
        | RiskMetric::Vega
        | RiskMetric::Vanna
        | RiskMetric::Volga
        | RiskMetric::Charm
        | RiskMetric::Theta => {}
    }

    for grid in inst_grids {
        for i in 0..total_cells {
            total[i] += grid[i];
        }
    }
    Ok(total.into_iter().map(|v| v as f32).collect())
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
        dividends: ctx.shifted_market.dividends.as_slice(),
        dividend_policy: ctx.config.dividend_policy(),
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
                    accumulate_vol_metric(
                        &mut acc,
                        *qty,
                        ctx.metric,
                        VolBumpSnapshots {
                            dn: &dn,
                            up: &up,
                            mid: mid.as_ref(),
                            dvol,
                        },
                        0,
                    );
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
                    accumulate_base_metric(&mut acc, *qty, ctx.metric, &buf, 0);
                }
            }
            AdvancedInstrument::Expired => {
                if ctx.metric == RiskMetric::Pv {
                    for (ix, &s) in ctx.spots.iter().enumerate() {
                        acc[ix] += qty * orig.expiry_payoff(s);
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
                let (pv, theta) = rc.bond_pv_theta_at(&ctx.shifted_market.discount_curve, 0.0);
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
fn accumulate_base_metric(
    acc: &mut [f64],
    qty: f64,
    metric: RiskMetric,
    buf: &PdeSnapshotSet,
    src_offset: usize,
) {
    for (ix, cell) in acc.iter_mut().enumerate() {
        let idx = src_offset + ix;
        let v = match metric {
            RiskMetric::Pv => buf.pv[idx],
            RiskMetric::Delta => buf.delta[idx],
            RiskMetric::Gamma => buf.gamma[idx],
            RiskMetric::Charm => buf.charm[idx],
            RiskMetric::Theta => buf.theta[idx],
            RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => 0.0,
        };
        *cell += qty * v;
    }
}

#[derive(Clone, Copy)]
struct VolBumpSnapshots<'a> {
    dn: &'a PdeSnapshotSet,
    up: &'a PdeSnapshotSet,
    mid: Option<&'a PdeSnapshotSet>,
    dvol: f64,
}

#[inline]
fn accumulate_vol_metric(
    acc: &mut [f64],
    qty: f64,
    metric: RiskMetric,
    snaps: VolBumpSnapshots<'_>,
    src_offset: usize,
) {
    for (ix, cell) in acc.iter_mut().enumerate() {
        let idx = src_offset + ix;
        let v = match metric {
            RiskMetric::Vega => (snaps.up.pv[idx] - snaps.dn.pv[idx]) / (2.0 * snaps.dvol),
            RiskMetric::Vanna => (snaps.up.delta[idx] - snaps.dn.delta[idx]) / (2.0 * snaps.dvol),
            RiskMetric::Volga => {
                let m = snaps.mid.map_or(0.0, |mm| mm.pv[idx]);
                (snaps.up.pv[idx] - 2.0 * m + snaps.dn.pv[idx]) / (snaps.dvol * snaps.dvol)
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

    let pde_mkt = PdeMarket {
        vol: sigma,
        discount_curve: &market.discount_curve,
        borrow_curve: &market.borrow_curve,
        dividends: market.dividends.as_slice(),
        dividend_policy: config.dividend_policy(),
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
    let mat = pos.instrument().maturity().years();
    let mut live_indices = Vec::with_capacity(ny);
    let mut live_times = Vec::with_capacity(ny);
    let mut local = vec![0.0; nx * ny];

    for (iy, &t) in times.iter().enumerate() {
        if t <= mat + TIME_TOL {
            live_indices.push(iy);
            live_times.push(t.min(mat));
        } else if metric == RiskMetric::Pv {
            for (ix, &s) in spots.iter().enumerate() {
                local[iy * nx + ix] = pos.quantity() * pos.instrument().expiry_payoff(s);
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
            pos.instrument(),
            pde_mkt,
            spots,
            &live_times,
            config,
            metric == RiskMetric::Volga,
            ws,
        )?;
        for (snap_idx, &iy) in live_indices.iter().enumerate() {
            let drow = iy * nx;
            accumulate_vol_metric(
                &mut local[drow..drow + nx],
                pos.quantity(),
                metric,
                VolBumpSnapshots {
                    dn: &dn,
                    up: &up,
                    mid: mid.as_ref(),
                    dvol,
                },
                snap_idx * nx,
            );
        }
    } else {
        let snap_set =
            solve_instrument_snapshots(pos.instrument(), pde_mkt, spots, &live_times, config, ws)?;
        for (snap_idx, &iy) in live_indices.iter().enumerate() {
            let drow = iy * nx;
            accumulate_base_metric(
                &mut local[drow..drow + nx],
                pos.quantity(),
                metric,
                &snap_set,
                snap_idx * nx,
            );
        }
    }
    Ok(local)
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

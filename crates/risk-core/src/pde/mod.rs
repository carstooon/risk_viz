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

use crate::{
    types::Spot,
    vol::local_vol::{LocalVolSurface, VolStickyRule},
};
pub use config::{DividendPolicy, PdeConfig, PdeWorkspace};
use config::{PdeMarket, PdeSnapshotSet, PdeVol};
use solver::{
    VolSweepSpec, VolSweepTarget, accumulate_instrument_vol_sweep_frozen, effective_vol_bump,
    solve_instrument_into, solve_instrument_snapshots, solve_instrument_vol_bumps,
};
use tridiag::{ThomasWorkspace, natural_cubic_spline_coeffs, natural_cubic_spline_eval_jet};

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
    let lv = build_local_vol(market, config)?;
    let spot = market.spot.value();
    price_instrument_with_local_vol(instrument, market, lv.as_ref(), spot, config, &mut ws)
}

fn build_local_vol(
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
fn needs_sticky_anchor_chain_rule(lv: Option<&LocalVolSurface>) -> bool {
    lv.is_some_and(|s| {
        s.sticky_rule() != VolStickyRule::StickyLocalVol && s.iv_surface().params().eta() != 0.0
    })
}

#[inline]
fn make_pde_mkt<'a>(market: &'a MarketData, config: PdeConfig, vol: PdeVol<'a>) -> PdeMarket<'a> {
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
    local_vol: Option<&'a LocalVolSurface>,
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
    let lv = build_local_vol(&shifted_market, config)?;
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

    if let Some(ref lv_surf) = lv
        && needs_sticky_anchor_chain_rule(Some(lv_surf))
    {
        let values = eval_spot_vs_vol_sticky_anchors(
            &shifted_market,
            lv_surf,
            &advanced,
            &spots,
            &vols,
            vol_axis,
            portfolio.cash(),
            portfolio.underlying_shares(),
            metric,
            config,
        )?;
        return Ok(build_surface(
            metric,
            "Spot",
            "Volatility",
            &spots,
            &vols,
            values,
        ));
    }

    let ctx = SpotVsVolContext {
        shifted_market: &shifted_market,
        local_vol: lv.as_ref(),
        advanced: &advanced,
        spots: &spots,
        vols: &vols,
        cash: portfolio.cash(),
        shares: portfolio.underlying_shares(),
        metric,
        config,
    };

    let values = eval_spot_vs_vol_single_anchor(&ctx, vol_axis, ny)?;
    Ok(build_surface(
        metric,
        "Spot",
        "Volatility",
        &spots,
        &vols,
        values,
    ))
}

fn eval_spot_vs_vol_single_anchor(
    ctx: &SpotVsVolContext<'_>,
    vol_axis: PositiveAxis,
    ny: usize,
) -> Result<Vec<f32>, DomainError> {
    let need_vol_fd = matches!(
        ctx.metric,
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga
    );
    let dv_axis = if ny >= 2 {
        (vol_axis.max() - vol_axis.min()) / ((ny - 1) as f64)
    } else {
        1.0
    };
    if !need_vol_fd {
        eval_spot_vs_vol_base_frozen(ctx)
    } else if dv_axis <= 0.015 && (vol_axis.min() - dv_axis) > 1e-4 {
        eval_spot_vs_vol_padded(ctx, vol_axis, dv_axis)
    } else {
        eval_spot_vs_vol_direct(ctx, true)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_spot_vs_vol_sticky_anchors(
    shifted_market: &MarketData,
    base_lv: &LocalVolSurface,
    advanced: &[(AdvancedInstrument, f64, &Instrument)],
    spots: &[f64],
    vols: &[f64],
    vol_axis: PositiveAxis,
    cash: f64,
    shares: f64,
    metric: RiskMetric,
    config: PdeConfig,
) -> Result<Vec<f32>, DomainError> {
    let nx = spots.len();
    let ny = vols.len();
    let min_a = spots[0].max(base_lv.d_pv_0() + 0.5);
    let max_a = spots[nx - 1].max(min_a + 1.0);
    let m_count = config.local_vol_config().sticky_anchor_count().max(3);
    let anchors: Vec<f64> = (0..m_count)
        .map(|k| min_a + (max_a - min_a) * (k as f64) / ((m_count - 1) as f64))
        .collect();

    let needed = required_anchor_metrics(metric);
    let anchor_lvs: Vec<LocalVolSurface> = anchors
        .iter()
        .map(|&a| base_lv.reanchor(Spot::new(a)?))
        .collect::<Result<Vec<_>, _>>()?;

    let per_anchor: Vec<Vec<Vec<f32>>> = anchor_lvs
        .par_iter()
        .map(|lv_a| {
            let mut grids = Vec::with_capacity(needed.len());
            for &comp in needed {
                let ctx = SpotVsVolContext {
                    shifted_market,
                    local_vol: Some(lv_a),
                    advanced,
                    spots,
                    vols,
                    cash: 0.0,
                    shares: 0.0,
                    metric: comp,
                    config,
                };
                grids.push(eval_spot_vs_vol_single_anchor(&ctx, vol_axis, ny)?);
            }
            Ok(grids)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let total_cells = nx * ny;
    let mut values = vec![0.0_f32; total_cells];
    let mut spline_ws = ThomasWorkspace::new();
    let mut ys = vec![0.0; m_count];
    let mut m_coeffs = vec![0.0; m_count];

    for iy in 0..ny {
        let row = iy * nx;
        for (ix, &s) in spots.iter().enumerate() {
            let cell = row + ix;
            let mut eval_jet = |slot: usize| -> Result<(f64, f64, f64), DomainError> {
                for k in 0..m_count {
                    ys[k] = f64::from(per_anchor[k][slot][cell]);
                }
                natural_cubic_spline_coeffs(&anchors, &ys, &mut m_coeffs, &mut spline_ws)?;
                Ok(natural_cubic_spline_eval_jet(&anchors, &ys, &m_coeffs, s))
            };
            let v = combine_sticky_anchor_metric(metric, cash, shares, s, 1.0, &mut eval_jet)?;
            values[cell] = v as f32;
        }
    }
    Ok(values)
}

fn combine_sticky_anchor_metric<F>(
    metric: RiskMetric,
    cash: f64,
    shares: f64,
    spot: f64,
    inv_g: f64,
    eval_jet: &mut F,
) -> Result<f64, DomainError>
where
    F: FnMut(usize) -> Result<(f64, f64, f64), DomainError>,
{
    match metric {
        RiskMetric::Pv => Ok(cash + shares * spot + eval_jet(0)?.0),
        RiskMetric::Delta => {
            let (_, dv_da, _) = eval_jet(0)?;
            Ok(shares + eval_jet(1)?.0 + dv_da * inv_g)
        }
        RiskMetric::Gamma => {
            let (_, _, d2pv_da2) = eval_jet(0)?;
            let (_, ddelta_da, _) = eval_jet(1)?;
            Ok(eval_jet(2)?.0 + 2.0 * ddelta_da * inv_g + d2pv_da2 * (inv_g * inv_g))
        }
        RiskMetric::Vega | RiskMetric::Volga | RiskMetric::Theta => Ok(eval_jet(0)?.0),
        RiskMetric::Vanna | RiskMetric::Charm => {
            let (_, dbase_da, _) = eval_jet(0)?;
            Ok(eval_jet(1)?.0 + dbase_da * inv_g)
        }
    }
}

#[inline]
const fn required_anchor_metrics(metric: RiskMetric) -> &'static [RiskMetric] {
    match metric {
        RiskMetric::Pv => &[RiskMetric::Pv],
        RiskMetric::Delta => &[RiskMetric::Pv, RiskMetric::Delta],
        RiskMetric::Gamma => &[RiskMetric::Pv, RiskMetric::Delta, RiskMetric::Gamma],
        RiskMetric::Vega => &[RiskMetric::Vega],
        RiskMetric::Vanna => &[RiskMetric::Vega, RiskMetric::Vanna],
        RiskMetric::Volga => &[RiskMetric::Volga],
        RiskMetric::Theta => &[RiskMetric::Theta],
        RiskMetric::Charm => &[RiskMetric::Theta, RiskMetric::Charm],
    }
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

    let base_vol = match ctx.local_vol {
        None => PdeVol::Flat(vol_axis.max() + dv_axis),
        Some(lv) => PdeVol::Local {
            surface: lv,
            ref_vol: lv.representative_vol() + dv_axis,
        },
    };
    let base_mkt = PdeMarket {
        vol: base_vol,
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
    let base_vol = match ctx.local_vol {
        None => PdeVol::Flat(max_vol),
        Some(lv) => PdeVol::Local {
            surface: lv,
            ref_vol: lv.representative_vol(),
        },
    };
    let base_mkt = PdeMarket {
        vol: base_vol,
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
    let shifted_lv = ctx.local_vol.map(|lv| {
        let delta = sigma - lv.iv_surface().base_atm_vol();
        let iv_shifted = lv.iv_surface().with_parallel_vol_shift_floored(delta, 1e-3);
        lv.with_iv_surface(iv_shifted)
    });
    let pde_vol = match shifted_lv.as_ref() {
        None => PdeVol::Flat(sigma),
        Some(lv) => PdeVol::Local {
            surface: lv,
            ref_vol: lv.representative_vol(),
        },
    };
    let pde_mkt = PdeMarket {
        vol: pde_vol,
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
    let shifted_lv = market
        .vol_surface
        .as_ref()
        .map(|iv| {
            let base_atm = iv.base_atm_vol();
            let eff_iv = if (sigma - base_atm).abs() > 1e-12 {
                iv.with_parallel_vol_shift_floored(sigma - base_atm, 1e-3)
            } else {
                iv.clone()
            };
            LocalVolSurface::from_market(
                eff_iv,
                market,
                config.sticky_rule(),
                config.local_vol_config(),
            )
        })
        .transpose()?;

    if let Some(ref lv_surf) = shifted_lv
        && needs_sticky_anchor_chain_rule(Some(lv_surf))
    {
        let values = eval_spot_vs_time_sticky_anchors(
            portfolio, market, lv_surf, &spots, &times, metric, config,
        )?;
        return Ok(build_surface(
            metric,
            "Spot",
            "Time Advance (yr)",
            &spots,
            &times,
            values,
        ));
    }

    let pde_vol = match shifted_lv.as_ref() {
        None => PdeVol::Flat(sigma),
        Some(lv_surf) => PdeVol::Local {
            surface: lv_surf,
            ref_vol: lv_surf.representative_vol(),
        },
    };
    let pde_mkt = PdeMarket {
        vol: pde_vol,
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
        let dvol = effective_vol_bump(pde_mkt.vol.base_atm_vol());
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

fn sticky_anchor_grid_for_time(
    base_lv: &LocalVolSurface,
    spots: &[f64],
    times: &[f64],
    config: PdeConfig,
) -> Result<(Vec<f64>, Vec<LocalVolSurface>), DomainError> {
    let d_pv_0 = base_lv.d_pv_0();
    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;
    for &t in &[times[0], times[times.len() - 1]] {
        let g_t = base_lv.pure_growth(t).max(1e-6);
        let d_pv_t = base_lv.pure_div_pv(t);
        for &s in &[spots[0], spots[spots.len() - 1]] {
            let a_star = (s - d_pv_t) / g_t + d_pv_0;
            min_a = min_a.min(a_star);
            max_a = max_a.max(a_star);
        }
    }
    min_a = min_a.max(d_pv_0 + 0.5);
    max_a = max_a.max(min_a + 1.0);
    let m_count = config.local_vol_config().sticky_anchor_count().max(3);
    let anchors: Vec<f64> = (0..m_count)
        .map(|k| min_a + (max_a - min_a) * (k as f64) / ((m_count - 1) as f64))
        .collect();
    let anchor_lvs: Vec<LocalVolSurface> = anchors
        .iter()
        .map(|&a| base_lv.reanchor(Spot::new(a)?))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((anchors, anchor_lvs))
}

fn eval_spot_vs_time_sticky_anchors(
    portfolio: &Portfolio,
    market: &MarketData,
    base_lv: &LocalVolSurface,
    spots: &[f64],
    times: &[f64],
    metric: RiskMetric,
    config: PdeConfig,
) -> Result<Vec<f32>, DomainError> {
    let nx = spots.len();
    let ny = times.len();
    let total_cells = nx * ny;
    let d_pv_0 = base_lv.d_pv_0();
    let (anchors, anchor_lvs) = sticky_anchor_grid_for_time(base_lv, spots, times, config)?;
    let m_count = anchors.len();
    let needed = required_anchor_metrics(metric);

    let per_anchor: Vec<Vec<Vec<f64>>> = anchor_lvs
        .par_iter()
        .map(|lv_a| {
            let pde_mkt = make_pde_mkt(
                market,
                config,
                PdeVol::Local {
                    surface: lv_a,
                    ref_vol: lv_a.representative_vol(),
                },
            );
            let mut grids = Vec::with_capacity(needed.len());
            for &comp in needed {
                let mut total = vec![0.0; total_cells];
                let mut ws = PdeWorkspace::new();
                for pos in portfolio.positions() {
                    let local = eval_position_time_surface(
                        pos, pde_mkt, spots, times, comp, config, &mut ws,
                    )?;
                    for i in 0..total_cells {
                        total[i] += local[i];
                    }
                }
                grids.push(total);
            }
            Ok(grids)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let cash = portfolio.cash();
    let shares = portfolio.underlying_shares();
    let mut values = vec![0.0_f32; total_cells];
    let mut spline_ws = ThomasWorkspace::new();
    let mut ys = vec![0.0; m_count];
    let mut m_coeffs = vec![0.0; m_count];

    for (iy, &t) in times.iter().enumerate() {
        let g_t = base_lv.pure_growth(t).max(1e-6);
        let d_pv_t = base_lv.pure_div_pv(t);
        let inv_g = 1.0 / g_t;
        let row = iy * nx;
        for (ix, &s) in spots.iter().enumerate() {
            let cell = row + ix;
            let a_query = (s - d_pv_t) * inv_g + d_pv_0;
            let mut eval_jet = |slot: usize| -> Result<(f64, f64, f64), DomainError> {
                for k in 0..m_count {
                    ys[k] = per_anchor[k][slot][cell];
                }
                natural_cubic_spline_coeffs(&anchors, &ys, &mut m_coeffs, &mut spline_ws)?;
                Ok(natural_cubic_spline_eval_jet(
                    &anchors, &ys, &m_coeffs, a_query,
                ))
            };
            let v = combine_sticky_anchor_metric(metric, cash, shares, s, inv_g, &mut eval_jet)?;
            values[cell] = v as f32;
        }
    }
    Ok(values)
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

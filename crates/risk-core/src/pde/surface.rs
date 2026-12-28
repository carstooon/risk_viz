//! Parallel 2D PDE `RiskSurface` evaluation (`SpotVsVol` and `SpotVsTime`), including
//! frozen-grid volatility sweeps and multi-anchor `C^2` cubic-spline sticky dynamics.

use rayon::prelude::*;

use crate::{
    DomainError,
    instrument::{AdvancedInstrument, Instrument, Portfolio, Position},
    market::MarketData,
    pde::{
        TIME_TOL, build_local_vol,
        config::{PdeConfig, PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace},
        make_pde_mkt, needs_sticky_anchor_chain_rule,
        solver::{
            VolSweepSpec, VolSweepTarget, accumulate_instrument_vol_sweep_frozen,
            effective_vol_bump, solve_instrument_snapshots, solve_instrument_vol_bumps,
        },
        tridiag::NaturalCubicSplinePlan,
    },
    portfolio::RiskMetric,
    surface::{NonNegativeAxis, PositiveAxis, RiskSurface, SurfaceAxes, build_surface},
    types::{Spot, TimeAdvance, Volatility},
    vol::local_vol::LocalVolSurface,
};

/// Evaluates a 2D [`RiskSurface`] across a [`Portfolio`] using the 1D PDE engine.
///
/// - **`SpotVsTime`**: Executes **1 backward PDE pass per instrument** to obtain all time rows
///   and spot columns simultaneously (2 passes for `Vega`/`Vanna`, 3 for `Volga`).
/// - **`SpotVsVol`**: Parallelizes across volatility rows or instruments with `rayon` using
///   reusable per-thread [`PdeWorkspace`] buffers (zero per-step allocations).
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

    let values = if let Some(ref lv_surf) = lv
        && needs_sticky_anchor_chain_rule(Some(lv_surf))
    {
        eval_spot_vs_vol_sticky_anchors(&ctx, lv_surf, vol_axis)?
    } else {
        let mut grids = eval_spot_vs_vol_single_anchor_f64(&ctx, &[metric], vol_axis, ny)?;
        grids
            .pop()
            .unwrap_or_default()
            .into_iter()
            .map(|v| v as f32)
            .collect()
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

fn eval_spot_vs_vol_single_anchor_f64(
    ctx: &SpotVsVolContext<'_>,
    metrics: &[RiskMetric],
    vol_axis: PositiveAxis,
    ny: usize,
) -> Result<Vec<Vec<f64>>, DomainError> {
    let need_vol_fd = metrics
        .iter()
        .any(|m| matches!(m, RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga));
    let dv_axis = if ny >= 2 {
        (vol_axis.max() - vol_axis.min()) / ((ny - 1) as f64)
    } else {
        1.0
    };
    if !need_vol_fd {
        eval_spot_vs_vol_base_frozen_f64(ctx, metrics)
    } else if dv_axis <= 0.015 && (vol_axis.min() - dv_axis) > 1e-4 {
        eval_spot_vs_vol_padded_f64(ctx, metrics, vol_axis, dv_axis)
    } else {
        eval_spot_vs_vol_direct_f64(ctx, metrics)
    }
}

fn eval_spot_vs_vol_sticky_anchors(
    ctx: &SpotVsVolContext<'_>,
    base_lv: &LocalVolSurface,
    vol_axis: PositiveAxis,
) -> Result<Vec<f32>, DomainError> {
    let nx = ctx.spots.len();
    let ny = ctx.vols.len();
    let headroom = (0.005 * ctx.spots[0]).max(1e-3);
    let min_a = ctx.spots[0].max(base_lv.d_pv_0() + headroom);
    let max_a = ctx.spots[nx - 1].max(min_a + headroom);
    let m_count = ctx.config.local_vol_config().sticky_anchor_count().max(3);
    let anchors: Vec<f64> = (0..m_count)
        .map(|k| min_a + (max_a - min_a) * (k as f64) / ((m_count - 1) as f64))
        .collect();

    let needed = required_anchor_metrics(ctx.metric);
    let anchor_lvs: Vec<LocalVolSurface> = anchors
        .iter()
        .map(|&a| base_lv.reanchor(Spot::new(a)?))
        .collect::<Result<Vec<_>, _>>()?;

    // Single PDE sweep per anchor populating all required components in full f64 precision.
    let per_anchor: Vec<Vec<Vec<f64>>> = anchor_lvs
        .par_iter()
        .map(|lv_a| {
            let anchor_ctx = SpotVsVolContext {
                local_vol: Some(lv_a),
                cash: 0.0,
                shares: 0.0,
                ..*ctx
            };
            eval_spot_vs_vol_single_anchor_f64(&anchor_ctx, needed, vol_axis, ny)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let spline_plan = NaturalCubicSplinePlan::new(&anchors)?;
    let total_cells = nx * ny;
    let mut values = vec![0.0_f32; total_cells];
    let mut ys = vec![0.0; m_count];
    let mut m_coeffs = vec![0.0; m_count];
    let mut d_prime = vec![0.0; m_count - 2];

    for iy in 0..ny {
        let row = iy * nx;
        for (ix, &s) in ctx.spots.iter().enumerate() {
            let cell = row + ix;
            let mut eval_jet = |slot: usize| -> Result<(f64, f64, f64), DomainError> {
                for k in 0..m_count {
                    ys[k] = per_anchor[k][slot][cell];
                }
                spline_plan.solve_into(&ys, &mut m_coeffs, &mut d_prime)?;
                Ok(spline_plan.eval_jet(&ys, &m_coeffs, s))
            };
            let v = combine_sticky_anchor_metric(
                ctx.metric,
                ctx.cash,
                ctx.shares,
                s,
                1.0,
                &mut eval_jet,
            )?;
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

fn eval_spot_vs_vol_padded_f64(
    ctx: &SpotVsVolContext<'_>,
    metrics: &[RiskMetric],
    vol_axis: PositiveAxis,
    dv_axis: f64,
) -> Result<Vec<Vec<f64>>, DomainError> {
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

    let mut out_grids = vec![vec![0.0_f64; nx * ny]; metrics.len()];
    for (&metric, values) in metrics.iter().zip(out_grids.iter_mut()) {
        for iy in 0..ny {
            let dn = iy * nx;
            let mid = (iy + 1) * nx;
            let up = (iy + 2) * nx;
            let out_row = &mut values[iy * nx..(iy + 1) * nx];
            for ix in 0..nx {
                out_row[ix] = match metric {
                    RiskMetric::Vega => (pv_grid[up + ix] - pv_grid[dn + ix]) / (2.0 * dv_axis),
                    RiskMetric::Vanna => {
                        (delta_grid[up + ix] - delta_grid[dn + ix]) / (2.0 * dv_axis)
                    }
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
            }
        }
    }
    Ok(out_grids)
}

fn eval_spot_vs_vol_base_frozen_f64(
    ctx: &SpotVsVolContext<'_>,
    metrics: &[RiskMetric],
) -> Result<Vec<Vec<f64>>, DomainError> {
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
            let mut out_grids = vec![vec![0.0; total_cells]; metrics.len()];
            match adv {
                AdvancedInstrument::Live(inst) => {
                    let mut target = VolSweepTarget::BaseMetrics {
                        metrics,
                        out_grids: &mut out_grids,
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
                    for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                        if metric == RiskMetric::Pv {
                            for iy in 0..ny {
                                let row = iy * nx;
                                for (ix, &s) in ctx.spots.iter().enumerate() {
                                    out_grid[row + ix] += qty * orig.expiry_payoff(s);
                                }
                            }
                        }
                    }
                }
                AdvancedInstrument::CashAtExpiry { amount, maturity } => {
                    let pv =
                        amount * (-ctx.shifted_market.discount_curve.integral_raw(*maturity)).exp();
                    let r0 = ctx.shifted_market.discount_curve.forward_rate_raw(0.0);
                    for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                        accumulate_pv_theta(out_grid, *qty, metric, pv, r0 * pv);
                    }
                }
                AdvancedInstrument::RcBondOnly(rc) => {
                    let (pv, theta) = rc.bond_pv_theta_at(&ctx.shifted_market.discount_curve, 0.0);
                    for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                        accumulate_pv_theta(out_grid, *qty, metric, pv, theta);
                    }
                }
            }
            Ok(out_grids)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let mut totals = init_cash_shares_grids(metrics, ctx.spots, ny, ctx.cash, ctx.shares);
    for grids in inst_grids {
        for (total, grid) in totals.iter_mut().zip(grids) {
            for i in 0..total_cells {
                total[i] += grid[i];
            }
        }
    }
    Ok(totals)
}

fn init_cash_shares_grids(
    metrics: &[RiskMetric],
    spots: &[f64],
    ny: usize,
    cash: f64,
    shares: f64,
) -> Vec<Vec<f64>> {
    let nx = spots.len();
    let total_cells = nx * ny;
    let mut totals = vec![vec![0.0; total_cells]; metrics.len()];
    for (&metric, total) in metrics.iter().zip(totals.iter_mut()) {
        match metric {
            RiskMetric::Pv => {
                for iy in 0..ny {
                    let row = iy * nx;
                    for (ix, &s) in spots.iter().enumerate() {
                        total[row + ix] = cash + shares * s;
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
    }
    totals
}

fn eval_spot_vs_vol_direct_f64(
    ctx: &SpotVsVolContext<'_>,
    metrics: &[RiskMetric],
) -> Result<Vec<Vec<f64>>, DomainError> {
    let nx = ctx.spots.len();
    let ny = ctx.vols.len();

    let rows: Vec<Vec<Vec<f64>>> = (0..ny)
        .into_par_iter()
        .map_init(PdeWorkspace::new, |ws, iy| {
            eval_single_vol_row_fd(ctx, ctx.vols[iy], metrics, ws)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let mut out_grids = vec![vec![0.0_f64; nx * ny]; metrics.len()];
    for (iy, row_metrics) in rows.into_iter().enumerate() {
        let row_start = iy * nx;
        for (slot, row_vals) in row_metrics.into_iter().enumerate() {
            out_grids[slot][row_start..row_start + nx].copy_from_slice(&row_vals);
        }
    }
    Ok(out_grids)
}

fn eval_single_vol_row_fd(
    ctx: &SpotVsVolContext<'_>,
    sigma: f64,
    metrics: &[RiskMetric],
    ws: &mut PdeWorkspace,
) -> Result<Vec<Vec<f64>>, DomainError> {
    let nx = ctx.spots.len();
    let shifted_lv = ctx
        .local_vol
        .map(|lv| lv.shift_parallel_to_vol(sigma, 1e-3));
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

    let mut accs = vec![vec![0.0; nx]; metrics.len()];
    let need_volga = metrics.contains(&RiskMetric::Volga);
    let dvol = effective_vol_bump(sigma);

    for (adv, qty, _) in ctx.advanced {
        if let AdvancedInstrument::Live(inst) = adv {
            let (dn, up, mid) = solve_instrument_vol_bumps(
                inst,
                pde_mkt,
                ctx.spots,
                &[0.0],
                ctx.config,
                need_volga,
                ws,
            )?;
            let snaps = VolBumpSnapshots {
                dn: &dn,
                up: &up,
                mid: mid.as_ref(),
                dvol,
            };
            for (&metric, acc) in metrics.iter().zip(accs.iter_mut()) {
                accumulate_vol_metric(acc, *qty, metric, snaps, 0);
            }
        }
    }
    Ok(accs)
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
    vol: Volatility,
    metric: RiskMetric,
    config: PdeConfig,
) -> Result<RiskSurface, DomainError> {
    let spots = spot_axis.ticks();
    let times = time_axis.ticks();
    let nx = spots.len();
    let ny = times.len();
    let sigma = vol.value();
    let shifted_lv = build_local_vol(market, config)?.map(|lv| {
        if (sigma - lv.iv_surface().base_atm_vol_raw()).abs() > 1e-12 {
            lv.shift_parallel_to_vol(sigma, 1e-3)
        } else {
            lv
        }
    });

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
            let mut grids = eval_position_time_surface_multi(
                pos,
                pde_mkt,
                &spots,
                &times,
                &[metric],
                config,
                ws,
            )?;
            Ok(grids.pop().unwrap_or_default())
        })
        .collect();

    let mut total = init_cash_shares_grids(
        &[metric],
        &spots,
        ny,
        portfolio.cash(),
        portfolio.underlying_shares(),
    )
    .pop()
    .unwrap_or_else(|| vec![0.0; nx * ny]);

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

fn eval_position_time_surface_multi(
    pos: &Position,
    pde_mkt: PdeMarket<'_>,
    spots: &[f64],
    times: &[f64],
    metrics: &[RiskMetric],
    config: PdeConfig,
    ws: &mut PdeWorkspace,
) -> Result<Vec<Vec<f64>>, DomainError> {
    let nx = spots.len();
    let ny = times.len();
    let mat = pos.instrument().maturity().years();
    let mut live_indices = Vec::with_capacity(ny);
    let mut live_times = Vec::with_capacity(ny);
    let mut locals = vec![vec![0.0; nx * ny]; metrics.len()];

    for (iy, &t) in times.iter().enumerate() {
        if t <= mat + TIME_TOL {
            live_indices.push(iy);
            live_times.push(t.min(mat));
        } else {
            for (&metric, local) in metrics.iter().zip(locals.iter_mut()) {
                if metric == RiskMetric::Pv {
                    for (ix, &s) in spots.iter().enumerate() {
                        local[iy * nx + ix] = pos.quantity() * pos.instrument().expiry_payoff(s);
                    }
                }
            }
        }
    }

    if live_times.is_empty() {
        return Ok(locals);
    }

    let need_vol_fd = metrics
        .iter()
        .any(|m| matches!(m, RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga));
    if need_vol_fd {
        let dvol = effective_vol_bump(pde_mkt.vol.base_atm_vol());
        let need_volga = metrics.contains(&RiskMetric::Volga);
        let (dn, up, mid) = solve_instrument_vol_bumps(
            pos.instrument(),
            pde_mkt,
            spots,
            &live_times,
            config,
            need_volga,
            ws,
        )?;
        let snaps = VolBumpSnapshots {
            dn: &dn,
            up: &up,
            mid: mid.as_ref(),
            dvol,
        };
        for (&metric, local) in metrics.iter().zip(locals.iter_mut()) {
            for (snap_idx, &iy) in live_indices.iter().enumerate() {
                let drow = iy * nx;
                accumulate_vol_metric(
                    &mut local[drow..drow + nx],
                    pos.quantity(),
                    metric,
                    snaps,
                    snap_idx * nx,
                );
            }
        }
    } else {
        let snap_set =
            solve_instrument_snapshots(pos.instrument(), pde_mkt, spots, &live_times, config, ws)?;
        for (&metric, local) in metrics.iter().zip(locals.iter_mut()) {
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
    }
    Ok(locals)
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
    // Scan every time row so intermediate ex-dividend jumps or negative rates never exceed bounds.
    let s_edges = [spots[0], spots[spots.len() - 1]];
    for &t in times {
        let g_t = base_lv.pure_growth(t).max(1e-6);
        let d_pv_t = base_lv.pure_div_pv(t);
        for s in s_edges {
            let a_star = (s - d_pv_t) / g_t + d_pv_0;
            min_a = min_a.min(a_star);
            max_a = max_a.max(a_star);
        }
    }
    let headroom = (0.005 * spots[0]).max(1e-3);
    min_a = min_a.max(d_pv_0 + headroom);
    max_a = max_a.max(min_a + headroom);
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
            let mut grids = vec![vec![0.0; total_cells]; needed.len()];
            let mut ws = PdeWorkspace::new();
            for pos in portfolio.positions() {
                let locals = eval_position_time_surface_multi(
                    pos, pde_mkt, spots, times, needed, config, &mut ws,
                )?;
                for (grid, local) in grids.iter_mut().zip(locals) {
                    for i in 0..total_cells {
                        grid[i] += local[i];
                    }
                }
            }
            Ok(grids)
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let spline_plan = NaturalCubicSplinePlan::new(&anchors)?;
    let cash = portfolio.cash();
    let shares = portfolio.underlying_shares();
    let mut values = vec![0.0_f32; total_cells];
    let mut ys = vec![0.0; m_count];
    let mut m_coeffs = vec![0.0; m_count];
    let mut d_prime = vec![0.0; m_count - 2];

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
                spline_plan.solve_into(&ys, &mut m_coeffs, &mut d_prime)?;
                Ok(spline_plan.eval_jet(&ys, &m_coeffs, a_query))
            };
            let v = combine_sticky_anchor_metric(metric, cash, shares, s, inv_g, &mut eval_jet)?;
            values[cell] = v as f32;
        }
    }
    Ok(values)
}

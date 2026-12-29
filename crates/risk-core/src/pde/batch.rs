//! Flat parallel Rayon batches for multi-anchor `SpotVsTime` surfaces and single-point
//! portfolio Greeks evaluation.

use rayon::prelude::*;

use crate::{
    DomainError,
    instrument::{Instrument, Position},
    pde::{
        config::{PdeConfig, PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace, SnapshotMask},
        problem::{PdeProblem, RcPutArena},
        solver::{
            CachedLocalSource, CachedLocalVol, FrozenPdePlan, SolveOverrides, StepRates, TIME_TOL,
            VOL_BUMP_FLOOR, build_plan, effective_vol_bump, precompute_step_rates,
            solve_problem_with_plan_core,
        },
    },
    portfolio::{Greeks, RiskMetric},
    types::Spot,
    vol::local_vol::{LocalVolSurface, SharedAnchorGeom, VolStickyRule},
};

struct TimeProblemPlan<'a> {
    problem: PdeProblem<'a>,
    scale: f64,
    live_indices: Vec<usize>,
    live_times: Vec<f64>,
    plan: FrozenPdePlan,
    step_rates: Vec<StepRates>,
    shared_geom: SharedAnchorGeom,
}

struct TimeJobResult {
    a_idx: usize,
    p_idx: usize,
    b_idx: usize,
    pv: Vec<f64>,
    delta: Vec<f64>,
    gamma: Vec<f64>,
    theta: Vec<f64>,
    charm: Vec<f64>,
}

/// Borrowed inputs for [`solve_time_surface_sticky_anchors`].
pub(crate) struct TimeSurfaceAnchorRequest<'a> {
    pub(crate) positions: &'a [Position],
    pub(crate) base_market: PdeMarket<'a>,
    pub(crate) base_lv: &'a LocalVolSurface,
    pub(crate) anchor_lvs: &'a [LocalVolSurface],
    pub(crate) spots: &'a [f64],
    pub(crate) times: &'a [f64],
    pub(crate) metrics: &'a [RiskMetric],
    pub(crate) config: PdeConfig,
}

/// Evaluates all live option problems across `(anchor_lvs, times)` in a single flat Rayon pass,
/// returning `per_anchor[anchor_idx][metric_slot][iy * nx + ix]`.
///
/// `req.metrics` must contain either exclusively vol-FD metrics (`Vega`/`Vanna`/`Volga`) or
/// exclusively base metrics (`Pv`/`Delta`/`Gamma`/`Theta`/`Charm`).
#[allow(clippy::too_many_lines)]
pub(crate) fn solve_time_surface_sticky_anchors(
    req: &TimeSurfaceAnchorRequest<'_>,
) -> Result<Vec<Vec<Vec<f64>>>, DomainError> {
    let spots = req.spots;
    let times = req.times;
    let metrics = req.metrics;
    let nx = spots.len();
    let ny = times.len();
    let total_cells = nx * ny;
    let m_count = req.anchor_lvs.len();

    let need_vol_fd = metrics
        .iter()
        .any(|m| matches!(m, RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga));
    let has_base_metric = metrics.iter().any(|m| {
        matches!(
            m,
            RiskMetric::Pv
                | RiskMetric::Delta
                | RiskMetric::Gamma
                | RiskMetric::Theta
                | RiskMetric::Charm
        )
    });
    debug_assert!(
        !(need_vol_fd && has_base_metric),
        "solve_time_surface_sticky_anchors does not support mixing vol-FD and base metrics"
    );

    let need_volga = metrics.contains(&RiskMetric::Volga);
    let mask = if need_vol_fd {
        SnapshotMask::for_vol_fd_metrics(metrics)
    } else {
        SnapshotMask::for_base_metrics(metrics)
    };

    let base_atm = req.base_lv.iv_surface().base_atm_vol_raw();
    let dvol = effective_vol_bump(base_atm);
    let iv_dn = req
        .base_lv
        .iv_surface()
        .with_parallel_vol_shift_floored(-dvol, VOL_BUMP_FLOOR);
    let iv_up = req
        .base_lv
        .iv_surface()
        .with_parallel_vol_shift_floored(dvol, VOL_BUMP_FLOOR);
    let ref_vol = req.base_lv.representative_vol();
    let plan_market = PdeMarket {
        vol: PdeVol::Flat(if need_vol_fd { ref_vol + dvol } else { ref_vol }),
        ..req.base_market
    };

    let mut arena = RcPutArena::with_capacity(req.positions.len());
    for (pi, pos) in req.positions.iter().enumerate() {
        arena.push(pi, pos.instrument(), pos.quantity());
    }
    let raw_problems = arena.expand_with(|idx| req.positions[idx].instrument());

    let mut plans: Vec<TimeProblemPlan<'_>> = Vec::with_capacity(raw_problems.len());
    for ep in raw_problems {
        let mat = ep.problem.maturity;
        let mut live_indices = Vec::with_capacity(ny);
        let mut live_times = Vec::with_capacity(ny);
        for (iy, &t) in times.iter().enumerate() {
            if t <= mat + TIME_TOL {
                live_indices.push(iy);
                live_times.push(t.min(mat));
            }
        }
        if live_times.is_empty() {
            continue;
        }
        let plan = build_plan(
            &ep.problem,
            ep.strike,
            plan_market,
            spots,
            &live_times,
            req.config,
        )?;
        let step_rates = precompute_step_rates(&plan, req.base_market);
        let step_mid_times: Vec<f64> = plan
            .time_grid
            .steps
            .iter()
            .map(|s| f64::midpoint(s.t_low, s.t_high))
            .collect();
        let shared_geom = req
            .base_lv
            .build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times);
        plans.push(TimeProblemPlan {
            problem: ep.problem,
            scale: ep.scale,
            live_indices,
            live_times,
            plan,
            step_rates,
            shared_geom,
        });
    }

    let n_probs = plans.len();
    let mut per_anchor = vec![vec![vec![0.0_f64; total_cells]; metrics.len()]; m_count];
    if n_probs == 0 {
        return Ok(per_anchor);
    }

    // Flat task list: `(anchor_idx, problem_idx, bump_idx)` where `bump_idx` is 0=dn, 1=up, 2=mid
    // when `need_vol_fd` is true (or always 0 for base metrics).
    let n_bumps = if need_vol_fd {
        if need_volga { 3 } else { 2 }
    } else {
        1
    };
    let mut jobs = Vec::with_capacity(m_count * n_probs * n_bumps);
    for a_idx in 0..m_count {
        for p_idx in 0..n_probs {
            for b_idx in 0..n_bumps {
                jobs.push((a_idx, p_idx, b_idx));
            }
        }
    }

    let need_pv_buf = mask.has_pv();
    let need_delta_buf = mask.has_delta();
    let need_gamma_buf = mask.has_gamma();
    let need_theta_buf = mask.has_theta();
    let need_charm_buf = mask.has_charm();

    let results: Vec<TimeJobResult> = jobs
        .par_iter()
        .map_init(
            || (PdeWorkspace::new(), PdeSnapshotSet::default()),
            |(ws, buf), &(a_idx, p_idx, b_idx)| {
                let tp = &plans[p_idx];
                let lv_a = &req.anchor_lvs[a_idx];
                let iv_ref = if need_vol_fd {
                    match b_idx {
                        0 => &iv_dn,
                        1 => &iv_up,
                        _ => req.base_lv.iv_surface(),
                    }
                } else {
                    req.base_lv.iv_surface()
                };
                let overrides = SolveOverrides {
                    step_rates: Some(&tp.step_rates),
                    lv_cached: Some(CachedLocalVol {
                        source: CachedLocalSource::SharedAnchor {
                            geom: &tp.shared_geom,
                            anchor_spot: lv_a.scenario_spot().value(),
                        },
                        iv: iv_ref,
                        base: lv_a,
                    }),
                    mask,
                };
                solve_problem_with_plan_core(
                    &tp.problem,
                    &tp.plan,
                    req.base_market,
                    spots,
                    &tp.live_times,
                    overrides,
                    ws,
                    buf,
                )?;
                let n_live = tp.live_times.len() * nx;
                Ok(TimeJobResult {
                    a_idx,
                    p_idx,
                    b_idx,
                    pv: if need_pv_buf {
                        buf.pv[..n_live].to_vec()
                    } else {
                        Vec::new()
                    },
                    delta: if need_delta_buf {
                        buf.delta[..n_live].to_vec()
                    } else {
                        Vec::new()
                    },
                    gamma: if need_gamma_buf {
                        buf.gamma[..n_live].to_vec()
                    } else {
                        Vec::new()
                    },
                    theta: if need_theta_buf {
                        buf.theta[..n_live].to_vec()
                    } else {
                        Vec::new()
                    },
                    charm: if need_charm_buf {
                        buf.charm[..n_live].to_vec()
                    } else {
                        Vec::new()
                    },
                })
            },
        )
        .collect::<Result<Vec<_>, DomainError>>()?;

    if need_vol_fd {
        let mut by_ap: Vec<Vec<[Option<&TimeJobResult>; 3]>> =
            vec![vec![[None; 3]; n_probs]; m_count];
        for r in &results {
            by_ap[r.a_idx][r.p_idx][r.b_idx] = Some(r);
        }
        let inv_2dv = 1.0 / (2.0 * dvol);
        let inv_dv2 = 1.0 / (dvol * dvol);
        for (a_idx, anchor_slots) in per_anchor.iter_mut().enumerate() {
            for (p_idx, tp) in plans.iter().enumerate() {
                let (Some(dn), Some(up)) = (by_ap[a_idx][p_idx][0], by_ap[a_idx][p_idx][1]) else {
                    continue;
                };
                let mid = by_ap[a_idx][p_idx][2];
                for (&metric, grid) in metrics.iter().zip(anchor_slots.iter_mut()) {
                    for (snap_idx, &iy) in tp.live_indices.iter().enumerate() {
                        let srow = snap_idx * nx;
                        let drow = iy * nx;
                        match metric {
                            RiskMetric::Vega => {
                                for ix in 0..nx {
                                    grid[drow + ix] +=
                                        tp.scale * (up.pv[srow + ix] - dn.pv[srow + ix]) * inv_2dv;
                                }
                            }
                            RiskMetric::Vanna => {
                                for ix in 0..nx {
                                    grid[drow + ix] += tp.scale
                                        * (up.delta[srow + ix] - dn.delta[srow + ix])
                                        * inv_2dv;
                                }
                            }
                            RiskMetric::Volga => {
                                if let Some(m) = mid {
                                    for ix in 0..nx {
                                        grid[drow + ix] += tp.scale
                                            * (up.pv[srow + ix] - 2.0 * m.pv[srow + ix]
                                                + dn.pv[srow + ix])
                                            * inv_dv2;
                                    }
                                }
                            }
                            RiskMetric::Pv
                            | RiskMetric::Delta
                            | RiskMetric::Gamma
                            | RiskMetric::Charm
                            | RiskMetric::Theta => {}
                        }
                    }
                }
            }
        }
    } else {
        for r in &results {
            let tp = &plans[r.p_idx];
            let anchor_slots = &mut per_anchor[r.a_idx];
            for (&metric, grid) in metrics.iter().zip(anchor_slots.iter_mut()) {
                let src = match metric {
                    RiskMetric::Pv => &r.pv,
                    RiskMetric::Delta => &r.delta,
                    RiskMetric::Gamma => &r.gamma,
                    RiskMetric::Theta => &r.theta,
                    RiskMetric::Charm => &r.charm,
                    RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => continue,
                };
                for (snap_idx, &iy) in tp.live_indices.iter().enumerate() {
                    let srow = snap_idx * nx;
                    let drow = iy * nx;
                    for ix in 0..nx {
                        grid[drow + ix] += tp.scale * src[srow + ix];
                    }
                }
            }
        }
    }

    Ok(per_anchor)
}

// ============================================================================
// Flat parallel single-point PDE pricing (shared by instrument & portfolio)
// ============================================================================

struct SinglePointPlan<'a> {
    problem: PdeProblem<'a>,
    scale: f64,
    plan: FrozenPdePlan,
    step_rates: Vec<StepRates>,
    shared_geom: Option<SharedAnchorGeom>,
}

#[derive(Clone, Copy)]
struct SingleJob {
    p_idx: usize,
    anchor_slot: usize,
    vol_slot: usize,
    mask: SnapshotMask,
}

/// Evaluates all 8 [`Greeks`] across a batch of live `(Instrument, qty)` pairs at a single
/// `(spot, t = 0)` point using one flat Rayon job pool over `(problem, anchor_bump, vol_bump)`,
/// sharing each problem's [`FrozenPdePlan`], `StepRates`, and [`SharedAnchorGeom`].
#[allow(clippy::too_many_lines)]
pub(crate) fn price_live_instruments_pde_parallel(
    items: &[(Instrument, f64)],
    market: PdeMarket<'_>,
    lv: Option<&LocalVolSurface>,
    spot: f64,
    config: PdeConfig,
) -> Result<Greeks, DomainError> {
    let mut total = Greeks::ZERO;
    let mut arena = RcPutArena::with_capacity(items.len());

    for (idx, (inst, qty)) in items.iter().enumerate() {
        let mat = inst.maturity().years();
        if mat <= TIME_TOL {
            total += Greeks {
                pv: inst.expiry_payoff(spot),
                ..Greeks::ZERO
            }
            .scale(*qty);
            continue;
        }
        if let Instrument::ReverseConvertible(rc) = inst {
            let (bond_pv, bond_theta) = rc.bond_pv_theta_at(market.discount_curve, 0.0);
            total.pv += qty * bond_pv;
            total.theta += qty * bond_theta;
        }
        arena.push(idx, inst, *qty);
    }

    if arena.is_empty() {
        return Ok(total);
    }

    let raw_problems = arena.expand_with(|idx| &items[idx].0);

    let base_atm = market.vol.base_atm_vol();
    let dvol = effective_vol_bump(base_atm);
    let spots = [spot];
    let snaps = [0.0];

    let (need_chain_rule, ds, anchor_lvs) = if let Some(lv_surf) = lv
        && lv_surf.sticky_rule() != VolStickyRule::StickyLocalVol
        && lv_surf.iv_surface().params().eta() != 0.0
    {
        let pure_headroom = spot - lv_surf.d_pv_0();
        if pure_headroom > 1e-2 {
            let ds = (0.005 * spot).max(1e-3).min(0.25 * pure_headroom);
            let lv_dn = lv_surf.reanchor(Spot::new(spot - ds)?)?;
            let lv_up = lv_surf.reanchor(Spot::new(spot + ds)?)?;
            (true, ds, vec![lv_dn, lv_surf.clone(), lv_up])
        } else {
            (false, 0.0, vec![lv_surf.clone()])
        }
    } else if let Some(lv_surf) = lv {
        (false, 0.0, vec![lv_surf.clone()])
    } else {
        (false, 0.0, Vec::new())
    };

    let (iv_dn, iv_up) = match lv {
        None => (None, None),
        Some(lv_surf) => (
            Some(
                lv_surf
                    .iv_surface()
                    .with_parallel_vol_shift_floored(-dvol, VOL_BUMP_FLOOR),
            ),
            Some(
                lv_surf
                    .iv_surface()
                    .with_parallel_vol_shift_floored(dvol, VOL_BUMP_FLOOR),
            ),
        ),
    };

    let plan_vol = match market.vol {
        PdeVol::Flat(sigma) => PdeVol::Flat(sigma + dvol),
        PdeVol::Local { ref_vol, .. } => PdeVol::Flat(ref_vol + dvol),
    };
    let plan_market = PdeMarket {
        vol: plan_vol,
        ..market
    };

    let mut plans: Vec<SinglePointPlan<'_>> = Vec::with_capacity(raw_problems.len());
    for ep in raw_problems {
        let plan = build_plan(&ep.problem, ep.strike, plan_market, &spots, &snaps, config)?;
        let step_rates = precompute_step_rates(&plan, market);
        let shared_geom = lv.map(|lv_surf| {
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            lv_surf.build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times)
        });
        plans.push(SinglePointPlan {
            problem: ep.problem,
            scale: ep.scale,
            plan,
            step_rates,
            shared_geom,
        });
    }

    // `anchor_slot`: 0=dn, 1=mid, 2=up (when `need_chain_rule` else only 1=mid)
    // `vol_slot`: 0=dn, 1=mid, 2=up
    let n_probs = plans.len();
    let jobs_per_prob = if need_chain_rule { 9 } else { 3 };
    let mut jobs = Vec::with_capacity(n_probs * jobs_per_prob);
    let mask_pv = SnapshotMask::PV;
    let mask_pv_d = SnapshotMask::PV.union(SnapshotMask::DELTA);
    let mask_pv_d_g_t = SnapshotMask::PV
        .union(SnapshotMask::DELTA)
        .union(SnapshotMask::GAMMA)
        .union(SnapshotMask::THETA);
    for p_idx in 0..n_probs {
        jobs.push(SingleJob {
            p_idx,
            anchor_slot: 1,
            vol_slot: 0,
            mask: mask_pv_d,
        });
        jobs.push(SingleJob {
            p_idx,
            anchor_slot: 1,
            vol_slot: 1,
            mask: SnapshotMask::ALL,
        });
        jobs.push(SingleJob {
            p_idx,
            anchor_slot: 1,
            vol_slot: 2,
            mask: mask_pv_d,
        });
        if need_chain_rule {
            for a_slot in [0, 2] {
                jobs.push(SingleJob {
                    p_idx,
                    anchor_slot: a_slot,
                    vol_slot: 0,
                    mask: mask_pv,
                });
                jobs.push(SingleJob {
                    p_idx,
                    anchor_slot: a_slot,
                    vol_slot: 1,
                    mask: mask_pv_d_g_t,
                });
                jobs.push(SingleJob {
                    p_idx,
                    anchor_slot: a_slot,
                    vol_slot: 2,
                    mask: mask_pv,
                });
            }
        }
    }

    let flat_vol_base = match market.vol {
        PdeVol::Flat(sigma) => sigma,
        PdeVol::Local { .. } => 0.0,
    };

    let job_results: Vec<[f64; 5]> = jobs
        .par_iter()
        .map_init(
            || (PdeWorkspace::new(), PdeSnapshotSet::zeros(1, 1)),
            |(ws, buf), &job| {
                let sp = &plans[job.p_idx];
                if let (Some(geom), Some(iv_d), Some(iv_u)) =
                    (sp.shared_geom.as_ref(), iv_dn.as_ref(), iv_up.as_ref())
                {
                    let a_idx = if need_chain_rule { job.anchor_slot } else { 0 };
                    let lv_a = &anchor_lvs[a_idx];
                    let iv_ref = match job.vol_slot {
                        0 => iv_d,
                        1 => lv_a.iv_surface(),
                        _ => iv_u,
                    };
                    let overrides = SolveOverrides {
                        step_rates: Some(&sp.step_rates),
                        lv_cached: Some(CachedLocalVol {
                            source: CachedLocalSource::SharedAnchor {
                                geom,
                                anchor_spot: lv_a.scenario_spot().value(),
                            },
                            iv: iv_ref,
                            base: lv_a,
                        }),
                        mask: job.mask,
                    };
                    solve_problem_with_plan_core(
                        &sp.problem,
                        &sp.plan,
                        market,
                        &spots,
                        &snaps,
                        overrides,
                        ws,
                        buf,
                    )?;
                } else {
                    let sigma = match job.vol_slot {
                        0 => flat_vol_base - dvol,
                        1 => flat_vol_base,
                        _ => flat_vol_base + dvol,
                    };
                    let m = PdeMarket {
                        vol: PdeVol::Flat(sigma),
                        ..market
                    };
                    let overrides = SolveOverrides {
                        step_rates: Some(&sp.step_rates),
                        lv_cached: None,
                        mask: job.mask,
                    };
                    solve_problem_with_plan_core(
                        &sp.problem,
                        &sp.plan,
                        m,
                        &spots,
                        &snaps,
                        overrides,
                        ws,
                        buf,
                    )?;
                }
                Ok([
                    buf.pv[0],
                    buf.delta[0],
                    buf.gamma[0],
                    buf.theta[0],
                    buf.charm[0],
                ])
            },
        )
        .collect::<Result<Vec<_>, DomainError>>()?;

    let inv_2dv = 1.0 / (2.0 * dvol);
    let inv_dv2 = 1.0 / (dvol * dvol);
    for (p_idx, sp) in plans.iter().enumerate() {
        let base_off = p_idx * jobs_per_prob;
        let dn = job_results[base_off];
        let mid = job_results[base_off + 1];
        let up = job_results[base_off + 2];

        let mid_vega = (up[0] - dn[0]) * inv_2dv;
        let mut g = Greeks {
            pv: mid[0],
            delta: mid[1],
            gamma: mid[2],
            vega: mid_vega,
            vanna: (up[1] - dn[1]) * inv_2dv,
            volga: (up[0] - 2.0 * mid[0] + dn[0]) * inv_dv2,
            charm: mid[4],
            theta: mid[3],
        };

        if need_chain_rule {
            let adn_vdn = job_results[base_off + 3];
            let adn_mid = job_results[base_off + 4];
            let adn_vup = job_results[base_off + 5];
            let aup_vdn = job_results[base_off + 6];
            let aup_mid = job_results[base_off + 7];
            let aup_vup = job_results[base_off + 8];

            let adn_vega = (adn_vup[0] - adn_vdn[0]) * inv_2dv;
            let aup_vega = (aup_vup[0] - aup_vdn[0]) * inv_2dv;
            let inv_2ds = 1.0 / (2.0 * ds);
            let inv_ds2 = 1.0 / (ds * ds);

            g.delta += (aup_mid[0] - adn_mid[0]) * inv_2ds;
            g.gamma += 2.0 * (aup_mid[1] - adn_mid[1]) * inv_2ds
                + (aup_mid[0] - 2.0 * mid[0] + adn_mid[0]) * inv_ds2;
            g.vanna += (aup_vega - adn_vega) * inv_2ds;
            g.charm += (aup_mid[3] - adn_mid[3]) * inv_2ds;
        }
        total += g.scale(sp.scale);
    }

    Ok(total)
}

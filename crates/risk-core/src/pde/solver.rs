//! Core scalar 1D Crank-Nicolson finite-difference PDE solver with Rannacher damping,
//! non-uniform `sinh`-stretched grids, PCHIP discrete dividend jumps, and continuous/discrete
//! barrier support.
//!
//! Solves the 1D Black-Scholes backward PDE:
//! ```text
//! dV/dt + 0.5 * sigma^2 * S^2 * d^2V/dS^2 + (r(t) - q(t)) * S * dV/dS - r(t) * V = 0
//! ```

use crate::{
    DomainError,
    instrument::{BarrierOption, Instrument, ReverseConvertible},
    market::YieldCurve,
    pde::{
        config::{PdeConfig, PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace, SnapshotMask},
        grid::{
            DividendJumpNode, QuerySpotInterp, SpatialGrid, StencilNode, TimeDiscretization,
            TimeGrid, TimeKnot, TimeStep,
        },
        problem::{
            ActiveBarrier, BarrierProblems, BoundaryCondition, PdeProblem, TerminalPayoff,
            barrier_problems, plain_problem,
        },
        tridiag::{pchip_slopes_grid, solve_tridiagonal},
    },
    vol::{
        implied::ImpliedVolSurface,
        local_vol::{FrozenLocalVolGeom, LocalVolSurface, SharedAnchorGeom},
    },
};

pub(super) const TIME_TOL: f64 = 1e-12;
const DEFAULT_VOL_BUMP: f64 = 5e-4;
pub(crate) const VOL_SWEEP_FLOOR: f64 = 1e-3;
pub(crate) const VOL_BUMP_FLOOR: f64 = 1e-4;

/// Precomputed spatial + temporal grid pair that can be frozen across vol bumps (`Vega`, `Vanna`, `Volga`).
pub(super) struct FrozenPdePlan {
    pub(super) grid: SpatialGrid,
    pub(super) time_grid: TimeGrid,
    pub(super) query_interp: Vec<QuerySpotInterp>,
    pub(super) div_jumps: Vec<Option<Vec<DividendJumpNode>>>,
}

#[derive(Clone, Copy)]
pub(super) struct StepRates {
    pub(super) r_bar: f64,
    pub(super) drift_rate: f64,
}

#[derive(Clone, Copy)]
pub(super) struct CachedLocalVol<'a> {
    pub(super) source: CachedLocalSource<'a>,
    pub(super) iv: &'a ImpliedVolSurface,
    pub(super) base: &'a LocalVolSurface,
}

#[derive(Clone, Copy)]
pub(super) enum CachedLocalSource<'a> {
    Frozen(&'a FrozenLocalVolGeom),
    SharedAnchor {
        geom: &'a SharedAnchorGeom,
        anchor_spot: f64,
    },
    MaterializedAnchor {
        geom: &'a SharedAnchorGeom,
        y_dupire: &'a [f64],
    },
}

#[derive(Clone, Copy)]
pub(super) struct SolveOverrides<'a> {
    pub(super) step_rates: Option<&'a [StepRates]>,
    pub(super) lv_cached: Option<CachedLocalVol<'a>>,
    pub(super) mask: SnapshotMask,
}

impl SolveOverrides<'_> {
    const fn with_mask(mask: SnapshotMask) -> Self {
        Self {
            step_rates: None,
            lv_cached: None,
            mask,
        }
    }
}

#[derive(Clone, Copy)]
enum StepVolSource<'a> {
    Market(PdeVol<'a>),
    CachedLocal {
        source: CachedLocalSource<'a>,
        iv: &'a ImpliedVolSurface,
        step_idx: usize,
    },
}

#[derive(Clone, Copy)]
pub(super) enum SnapshotVol<'a> {
    Market(PdeVol<'a>),
    ShiftedLocal {
        base: &'a LocalVolSurface,
        iv: &'a ImpliedVolSurface,
    },
}

pub(crate) fn precompute_shifted_ivs(
    surface: &LocalVolSurface,
    vols: &[f64],
) -> Vec<ImpliedVolSurface> {
    let base_iv = surface.iv_surface();
    let base_atm = base_iv.base_atm_vol_raw();
    vols.iter()
        .map(|&sigma| base_iv.with_parallel_vol_shift_floored(sigma - base_atm, VOL_SWEEP_FLOOR))
        .collect()
}

pub(super) fn precompute_step_rates(plan: &FrozenPdePlan, market: PdeMarket<'_>) -> Vec<StepRates> {
    plan.time_grid
        .steps
        .iter()
        .map(|s| {
            let dt = s.t_high - s.t_low;
            if dt <= 0.0 {
                return StepRates {
                    r_bar: 0.0,
                    drift_rate: 0.0,
                };
            }
            let r_bar = (market.discount_curve.integral_raw(s.t_high)
                - market.discount_curve.integral_raw(s.t_low))
                / dt;
            let q_bar = (market.borrow_curve.integral_raw(s.t_high)
                - market.borrow_curve.integral_raw(s.t_low))
                / dt;
            StepRates {
                r_bar,
                drift_rate: r_bar - q_bar,
            }
        })
        .collect()
}

/// Evaluates an [`Instrument`] at one or more `query_spots` and `snapshot_times`
/// (with `0 <= snapshot_times[j] <= maturity`, sorted or unsorted).
///
/// The contract is assumed to be live at `t = 0`. For `snapshot_times` representing calendar
/// time advances `dt`, the solver evaluates the live (not-yet-knocked) contract at `t = dt`
/// with remaining maturity `maturity - dt`.
pub(crate) fn solve_instrument_snapshots(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
) -> Result<PdeSnapshotSet, DomainError> {
    let mut out = PdeSnapshotSet::zeros(query_spots.len(), snapshot_times.len());
    solve_instrument_into(
        instrument,
        market,
        query_spots,
        snapshot_times,
        config,
        mask,
        ws,
        &mut out,
    )?;
    Ok(out)
}

/// Same as [`solve_instrument_snapshots`] but writes into an existing `out` buffer to avoid allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_instrument_into(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) -> Result<(), DomainError> {
    match instrument {
        Instrument::Vanilla {
            option_type,
            strike,
            maturity,
        } => {
            let problem = plain_problem(
                TerminalPayoff::Vanilla(*option_type, strike.value()),
                maturity.years(),
            );
            let plan = build_plan(
                &problem,
                strike.value(),
                market,
                query_spots,
                snapshot_times,
                config,
            )?;
            solve_problem_with_plan(
                &problem,
                &plan,
                market,
                query_spots,
                snapshot_times,
                mask,
                ws,
                out,
            )
        }
        Instrument::Digital {
            option_type,
            strike,
            maturity,
        } => {
            let problem = plain_problem(
                TerminalPayoff::Digital(*option_type, strike.value()),
                maturity.years(),
            );
            let plan = build_plan(
                &problem,
                strike.value(),
                market,
                query_spots,
                snapshot_times,
                config,
            )?;
            solve_problem_with_plan(
                &problem,
                &plan,
                market,
                query_spots,
                snapshot_times,
                mask,
                ws,
                out,
            )
        }
        Instrument::Barrier(bar) => solve_barrier_into(
            bar,
            market,
            query_spots,
            snapshot_times,
            config,
            mask,
            ws,
            out,
        ),
        Instrument::ReverseConvertible(rc) => solve_rc_into(
            rc,
            market,
            query_spots,
            snapshot_times,
            config,
            mask,
            ws,
            out,
        ),
    }
}

#[derive(Clone, Copy)]
struct VolBumpQuery<'a> {
    market: PdeMarket<'a>,
    m_dn: PdeMarket<'a>,
    m_up: PdeMarket<'a>,
    query_spots: &'a [f64],
    snapshot_times: &'a [f64],
    config: PdeConfig,
    need_volga: bool,
}

fn make_shared_anchor_overrides<'a>(
    vol: PdeVol<'a>,
    step_rates: &'a [StepRates],
    lv_geom: Option<&'a SharedAnchorGeom>,
    mask: SnapshotMask,
) -> SolveOverrides<'a> {
    SolveOverrides {
        step_rates: Some(step_rates),
        lv_cached: match (vol, lv_geom) {
            (PdeVol::Local { surface, .. }, Some(geom)) => Some(CachedLocalVol {
                source: CachedLocalSource::SharedAnchor {
                    geom,
                    anchor_spot: surface.scenario_spot().value(),
                },
                iv: surface.iv_surface(),
                base: surface,
            }),
            _ => None,
        },
        mask,
    }
}

fn solve_frozen_single_problem(
    problem: &PdeProblem<'_>,
    strike: f64,
    q: &VolBumpQuery<'_>,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let plan = build_plan(
        problem,
        strike,
        q.m_up,
        q.query_spots,
        q.snapshot_times,
        q.config,
    )?;
    let step_rates = precompute_step_rates(&plan, q.market);
    let lv_geom = match q.market.vol {
        PdeVol::Flat(_) => None,
        PdeVol::Local { surface, .. } => {
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            Some(surface.build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times))
        }
    };

    let ov_dn = make_shared_anchor_overrides(q.m_dn.vol, &step_rates, lv_geom.as_ref(), mask);
    let ov_up = make_shared_anchor_overrides(q.m_up.vol, &step_rates, lv_geom.as_ref(), mask);

    let mut out_dn = PdeSnapshotSet::zeros(q.query_spots.len(), q.snapshot_times.len());
    let mut out_up = PdeSnapshotSet::zeros(q.query_spots.len(), q.snapshot_times.len());
    solve_problem_with_plan_core(
        problem,
        &plan,
        q.m_dn,
        q.query_spots,
        q.snapshot_times,
        ov_dn,
        ws,
        &mut out_dn,
    )?;
    solve_problem_with_plan_core(
        problem,
        &plan,
        q.m_up,
        q.query_spots,
        q.snapshot_times,
        ov_up,
        ws,
        &mut out_up,
    )?;
    let out_mid = if q.need_volga {
        let ov_mid =
            make_shared_anchor_overrides(q.market.vol, &step_rates, lv_geom.as_ref(), mask);
        let mut mid = PdeSnapshotSet::zeros(q.query_spots.len(), q.snapshot_times.len());
        solve_problem_with_plan_core(
            problem,
            &plan,
            q.market,
            q.query_spots,
            q.snapshot_times,
            ov_mid,
            ws,
            &mut mid,
        )?;
        Some(mid)
    } else {
        None
    };
    Ok((out_dn, out_up, out_mid))
}

/// Computes `Vega`, `Vanna`, or `Volga` for a single instrument on **frozen spatial and time grids**
/// sized at `vol + dvol` so grid discretization noise cancels out completely across bumps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_instrument_vol_bumps(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    need_volga: bool,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let base_atm = market.vol.base_atm_vol();
    let dvol = effective_vol_bump(base_atm);
    let lv_pair = match market.vol {
        PdeVol::Flat(_) => None,
        PdeVol::Local { surface, .. } => {
            let iv_dn = surface
                .iv_surface()
                .with_parallel_vol_shift_floored(-dvol, VOL_BUMP_FLOOR);
            let iv_up = surface
                .iv_surface()
                .with_parallel_vol_shift_floored(dvol, VOL_BUMP_FLOOR);
            Some((
                surface.with_iv_surface(iv_dn),
                surface.with_iv_surface(iv_up),
            ))
        }
    };
    let (vol_dn, vol_up) = match (&market.vol, lv_pair.as_ref()) {
        (PdeVol::Flat(sigma), _) => (PdeVol::Flat(*sigma - dvol), PdeVol::Flat(*sigma + dvol)),
        (PdeVol::Local { ref_vol, .. }, Some((lv_dn, lv_up))) => (
            PdeVol::Local {
                surface: lv_dn,
                ref_vol: (*ref_vol - dvol).max(VOL_BUMP_FLOOR),
            },
            PdeVol::Local {
                surface: lv_up,
                ref_vol: *ref_vol + dvol,
            },
        ),
        (PdeVol::Local { .. }, None) => {
            return Err(DomainError::PdeFailure {
                reason: "missing shifted local volatility surfaces for vol bump",
            });
        }
    };
    let q = VolBumpQuery {
        market,
        m_up: PdeMarket {
            vol: vol_up,
            ..market
        },
        m_dn: PdeMarket {
            vol: vol_dn,
            ..market
        },
        query_spots,
        snapshot_times,
        config,
        need_volga,
    };

    match instrument {
        Instrument::Vanilla {
            option_type,
            strike,
            maturity,
        } => {
            let problem = plain_problem(
                TerminalPayoff::Vanilla(*option_type, strike.value()),
                maturity.years(),
            );
            solve_frozen_single_problem(&problem, strike.value(), &q, mask, ws)
        }
        Instrument::Digital {
            option_type,
            strike,
            maturity,
        } => {
            let problem = plain_problem(
                TerminalPayoff::Digital(*option_type, strike.value()),
                maturity.years(),
            );
            solve_frozen_single_problem(&problem, strike.value(), &q, mask, ws)
        }
        Instrument::Barrier(bar) => solve_barrier_frozen(bar, &q, mask, ws),
        Instrument::ReverseConvertible(rc) => {
            let embedded = rc.embedded_put();
            let ratio = rc.put_ratio();
            let (mut dn, mut up, mid) = solve_instrument_vol_bumps(
                &embedded,
                market,
                query_spots,
                snapshot_times,
                config,
                need_volga,
                mask,
                ws,
            )?;
            // Bond + coupons have zero vol sensitivity, so only the scaled short put contributes.
            scale_snapshot_set(&mut dn, -ratio);
            scale_snapshot_set(&mut up, -ratio);
            let mid_scaled = mid.map(|mut m| {
                scale_snapshot_set(&mut m, -ratio);
                m
            });
            Ok((dn, up, mid_scaled))
        }
    }
}

/// Effective vol bump step used by [`solve_instrument_vol_bumps`].
#[inline]
pub(crate) fn effective_vol_bump(vol: f64) -> f64 {
    if !vol.is_finite() || vol <= 0.0 {
        DEFAULT_VOL_BUMP
    } else {
        DEFAULT_VOL_BUMP.min(vol * 0.25)
    }
}

fn scale_snapshot_set(set: &mut PdeSnapshotSet, scale: f64) {
    for v in &mut set.pv {
        *v *= scale;
    }
    for v in &mut set.delta {
        *v *= scale;
    }
    for v in &mut set.gamma {
        *v *= scale;
    }
    for v in &mut set.theta {
        *v *= scale;
    }
    for v in &mut set.charm {
        *v *= scale;
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_barrier_into(
    bar: &BarrierOption,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) -> Result<(), DomainError> {
    let k = bar.strike().value();
    match barrier_problems(bar) {
        BarrierProblems::KnockOut(problem) => {
            let plan = build_plan(&problem, k, market, query_spots, snapshot_times, config)?;
            solve_problem_with_plan(
                &problem,
                &plan,
                market,
                query_spots,
                snapshot_times,
                mask,
                ws,
                out,
            )
        }
        BarrierProblems::KnockIn { vanilla, out_adj } => {
            let v_plan = build_plan(&vanilla, k, market, query_spots, snapshot_times, config)?;
            solve_problem_with_plan(
                &vanilla,
                &v_plan,
                market,
                query_spots,
                snapshot_times,
                mask,
                ws,
                out,
            )?;

            let o_plan = build_plan(&out_adj, k, market, query_spots, snapshot_times, config)?;
            let mut sub = std::mem::take(&mut ws.scratch_sub);
            sub.ensure_zeroed(query_spots.len(), snapshot_times.len());
            let res = solve_problem_with_plan(
                &out_adj,
                &o_plan,
                market,
                query_spots,
                snapshot_times,
                mask,
                ws,
                &mut sub,
            );
            if res.is_ok() {
                out.add_scaled_masked(&sub, -1.0, mask);
            }
            ws.scratch_sub = sub;
            res
        }
    }
}

fn solve_barrier_frozen(
    bar: &BarrierOption,
    q: &VolBumpQuery<'_>,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let k = bar.strike().value();
    match barrier_problems(bar) {
        BarrierProblems::KnockOut(problem) => solve_frozen_single_problem(&problem, k, q, mask, ws),
        BarrierProblems::KnockIn { vanilla, out_adj } => {
            let (mut out_dn, mut out_up, mut out_mid) =
                solve_frozen_single_problem(&vanilla, k, q, mask, ws)?;
            let (o_dn, o_up, o_mid) = solve_frozen_single_problem(&out_adj, k, q, mask, ws)?;
            out_dn.add_scaled_masked(&o_dn, -1.0, mask);
            out_up.add_scaled_masked(&o_up, -1.0, mask);
            if let (Some(mid), Some(om)) = (&mut out_mid, &o_mid) {
                mid.add_scaled_masked(om, -1.0, mask);
            }
            Ok((out_dn, out_up, out_mid))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_rc_into(
    rc: &ReverseConvertible,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) -> Result<(), DomainError> {
    let embedded_put = rc.embedded_put();
    let ratio = rc.put_ratio();
    solve_instrument_into(
        &embedded_put,
        market,
        query_spots,
        snapshot_times,
        config,
        mask,
        ws,
        out,
    )?;
    scale_snapshot_set(out, -ratio);

    // Add deterministic bond + coupon PV and Theta identically across all spots at each snapshot time.
    let n_spots = query_spots.len();
    for (snap_idx, &t_snap) in snapshot_times.iter().enumerate() {
        let (bond_pv, bond_theta) = rc.bond_pv_theta_at(market.discount_curve, t_snap);
        let row_start = snap_idx * n_spots;
        if mask.has_pv() {
            for ix in 0..n_spots {
                out.pv[row_start + ix] += bond_pv;
            }
        }
        if mask.has_theta() {
            for ix in 0..n_spots {
                out.theta[row_start + ix] += bond_theta;
            }
        }
    }
    Ok(())
}

pub(super) fn build_plan(
    problem: &PdeProblem<'_>,
    strike: f64,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
) -> Result<FrozenPdePlan, DomainError> {
    let max_query = query_spots.iter().copied().fold(strike, f64::max);
    let mat = problem.maturity;
    let vol_sqrt_t = market.vol.ref_vol() * mat.sqrt();
    let tail_mult = (4.5 * vol_sqrt_t).exp().clamp(4.5, 16.0);
    let base_max = (strike * tail_mult).max(max_query * 1.5);

    let (s_min, s_max, focus) = if let Some(bar) = problem.barrier
        && bar.is_continuous
    {
        if bar.is_down {
            let s_min = bar.barrier;
            let s_max = base_max.max(bar.barrier * 2.5);
            let focus = strike.clamp(s_min, s_max);
            (s_min, s_max, focus)
        } else {
            let s_min = 0.0;
            let s_max = bar.barrier;
            let focus = strike.clamp(s_min, s_max);
            (s_min, s_max, focus)
        }
    } else {
        let s_max = if let Some(bar) = problem.barrier {
            base_max.max(bar.barrier * 2.5)
        } else {
            base_max
        };
        let focus = strike.clamp(0.0, s_max);
        (0.0, s_max, focus)
    };

    let grid = SpatialGrid::sinh_stretched(
        s_min,
        s_max,
        focus,
        config.stretch_factor(),
        config.space_steps() + 1,
    )?;

    let t_start = snapshot_times
        .iter()
        .copied()
        .filter(|&t| t <= mat + TIME_TOL)
        .fold(mat, f64::min)
        .max(0.0);

    let time_grid = TimeGrid::build(
        t_start,
        mat,
        market.dividends,
        problem.discrete_obs_times,
        snapshot_times,
        TimeDiscretization {
            steps_per_year: config.time_steps_per_year(),
            min_steps: config.min_time_steps(),
            rannacher_half_steps: config.rannacher_half_steps(),
        },
    )?;

    let query_interp = grid.build_query_interp(query_spots);
    let mut post_spots = Vec::new();
    let mut knocked_flags = Vec::new();
    let div_jumps: Vec<Option<Vec<DividendJumpNode>>> = time_grid
        .knots
        .iter()
        .map(|knot| {
            let div_amount = knot.dividend_amount?;
            if div_amount <= 0.0 {
                return None;
            }
            post_spots.clear();
            knocked_flags.clear();
            post_spots.reserve(grid.nodes.len());
            knocked_flags.reserve(grid.nodes.len());
            for &s in &grid.nodes {
                let s_post = market.dividend_policy.post_dividend_spot(s, div_amount);
                post_spots.push(s_post);
                knocked_flags.push(
                    problem
                        .barrier
                        .is_some_and(|bar| bar.is_continuous && bar.is_knocked(s_post)),
                );
            }
            Some(grid.build_dividend_jump_nodes(&post_spots, &knocked_flags))
        })
        .collect();
    Ok(FrozenPdePlan {
        grid,
        time_grid,
        query_interp,
        div_jumps,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_problem_with_plan(
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    mask: SnapshotMask,
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) -> Result<(), DomainError> {
    solve_problem_with_plan_core(
        problem,
        plan,
        market,
        query_spots,
        snapshot_times,
        SolveOverrides::with_mask(mask),
        ws,
        out,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn solve_problem_with_plan_core(
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    overrides: SolveOverrides<'_>,
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) -> Result<(), DomainError> {
    let grid = &plan.grid;
    let tg = &plan.time_grid;
    let n = grid.len();
    let n_spots = query_spots.len();
    let n_snaps = snapshot_times.len();

    out.ensure_zeroed(n_spots, n_snaps);

    let snap_vol = match overrides.lv_cached {
        Some(cached) => SnapshotVol::ShiftedLocal {
            base: cached.base,
            iv: cached.iv,
        },
        None => SnapshotVol::Market(market.vol),
    };

    ws.ensure_len(n);
    initialize_terminal_state(
        problem,
        grid,
        tg,
        market,
        snap_vol,
        overrides.mask,
        query_spots,
        &plan.query_interp,
        ws,
        out,
    );

    let mut has_prev = false;
    let mut t_prev = problem.maturity;
    let track_charm = overrides.mask.has_charm();

    for (step_idx, step) in tg.steps.iter().enumerate() {
        let dt = step.t_high - step.t_low;
        if dt <= 0.0 {
            continue;
        }
        let rates = overrides.step_rates.map(|sr| sr[step_idx]);
        let vol_src = match overrides.lv_cached {
            Some(cached) => StepVolSource::CachedLocal {
                source: cached.source,
                iv: cached.iv,
                step_idx,
            },
            None => StepVolSource::Market(market.vol),
        };
        assemble_tridiag_step_with(problem, grid, market, *step, rates, vol_src, ws);

        let need_charm_prev = track_charm
            && step
                .end_knot
                .is_some_and(|ki| !tg.knots[ki].snapshot_indices.is_empty());
        if need_charm_prev {
            grid.compute_delta(&ws.v_curr[..n], &mut ws.delta_prev[..n]);
            has_prev = true;
            t_prev = step.t_high;
        }

        solve_tridiagonal(
            &ws.lower[..n],
            &ws.diag[..n],
            &ws.upper[..n],
            &ws.rhs[..n],
            &mut ws.v_next[..n],
            &mut ws.thomas,
        )?;
        std::mem::swap(&mut ws.v_curr, &mut ws.v_next);

        if let Some(knot_idx) = step.end_knot {
            let knot = &tg.knots[knot_idx];
            let jumped = apply_knot_events(
                problem,
                grid,
                knot,
                plan.div_jumps[knot_idx].as_deref(),
                market,
                ws,
            );
            if !knot.snapshot_indices.is_empty() {
                let prev_time =
                    if track_charm && has_prev && !jumped && (t_prev - knot.time) > TIME_TOL {
                        Some(t_prev)
                    } else {
                        None
                    };
                for &snap_idx in &knot.snapshot_indices {
                    record_snapshot(
                        problem,
                        grid,
                        market,
                        snap_vol,
                        SnapshotMeta {
                            t_snap: knot.time,
                            prev_time,
                            snap_idx,
                            mask: overrides.mask,
                        },
                        query_spots,
                        &plan.query_interp,
                        ws,
                        out,
                    );
                }
            }
            if jumped {
                has_prev = false;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn initialize_terminal_state(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    tg: &TimeGrid,
    market: PdeMarket<'_>,
    snap_vol: SnapshotVol<'_>,
    mask: SnapshotMask,
    query_spots: &[f64],
    query_interp: &[QuerySpotInterp],
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) {
    let n = grid.len();
    for i in 0..n {
        ws.v_curr[i] = problem
            .payoff
            .cell_average(grid.cell_left[i], grid.cell_right[i]);
    }
    apply_dirichlet_endpoints(
        problem.left_bc,
        problem.right_bc,
        problem.maturity,
        problem.maturity,
        market.discount_curve,
        &mut ws.v_curr[..n],
    );

    if let Some(mat_knot) = tg.maturity_knot() {
        if mat_knot.is_discrete_barrier
            && let Some(bar) = problem.barrier
            && !bar.is_continuous
        {
            let reb_pv = bar.rebate_pv(problem.maturity, problem.maturity, market.discount_curve);
            apply_discrete_barrier_projection(grid, bar, reb_pv, &mut ws.v_curr[..n]);
        }
        for &snap_idx in &mat_knot.snapshot_indices {
            record_snapshot(
                problem,
                grid,
                market,
                snap_vol,
                SnapshotMeta {
                    t_snap: problem.maturity,
                    prev_time: None,
                    snap_idx,
                    mask,
                },
                query_spots,
                query_interp,
                ws,
                out,
            );
        }
    }
}

#[derive(Clone, Copy)]
struct StepCoeffs {
    drift_rate: f64,
    r_bar: f64,
    t_dt: f64,
    omt_dt: f64,
}

#[allow(clippy::too_many_lines)]
fn assemble_tridiag_step_with(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    step: TimeStep,
    rates: Option<StepRates>,
    vol_src: StepVolSource<'_>,
    ws: &mut PdeWorkspace,
) {
    let t_low = step.t_low;
    let t_high = step.t_high;
    let theta = step.theta;
    let n = grid.len();
    let dt = t_high - t_low;
    let one_minus_theta = 1.0 - theta;
    let (r_bar, drift_rate) = if let Some(sr) = rates {
        (sr.r_bar, sr.drift_rate)
    } else {
        let r_bar = (market.discount_curve.integral_raw(t_high)
            - market.discount_curve.integral_raw(t_low))
            / dt;
        let q_bar = (market.borrow_curve.integral_raw(t_high)
            - market.borrow_curve.integral_raw(t_low))
            / dt;
        (r_bar, r_bar - q_bar)
    };

    // Left boundary (i = 0)
    ws.lower[0] = 0.0;
    ws.upper[0] = 0.0;
    match problem.left_bc {
        BoundaryCondition::DirichletRebate { rebate, timing } => {
            ws.diag[0] = 1.0;
            ws.rhs[0] = eval_rebate_pv(
                rebate,
                timing,
                t_low,
                problem.maturity,
                market.discount_curve,
            );
        }
        BoundaryCondition::AbsorbingZero | BoundaryCondition::LinearityFarField => {
            ws.diag[0] = 1.0 + theta * dt * r_bar;
            ws.rhs[0] = (1.0 - one_minus_theta * dt * r_bar) * ws.v_curr[0];
        }
    }

    // Interior nodes (i = 1..n-1) using packed 64-byte StencilNode entries.
    let coeffs = StepCoeffs {
        drift_rate,
        r_bar,
        t_dt: theta * dt,
        omt_dt: one_minus_theta * dt,
    };
    let t_dt = coeffs.t_dt;
    let omt_dt = coeffs.omt_dt;
    match vol_src {
        StepVolSource::Market(PdeVol::Flat(sigma)) => {
            let half_sigma_sq = 0.5 * sigma * sigma;
            for (j, st) in grid.stencils.iter().enumerate() {
                let i = j + 1;
                let s = grid.nodes[i];
                fill_interior_node(i, half_sigma_sq * s * s, st, coeffs, ws);
            }
        }
        StepVolSource::Market(PdeVol::Local { surface, .. }) => {
            let slice = surface.time_slice(f64::midpoint(t_low, t_high));
            for (j, st) in grid.stencils.iter().enumerate() {
                let i = j + 1;
                let a = slice.diffusion_coeff_at_spot(grid.nodes[i]);
                fill_interior_node(i, a, st, coeffs, ws);
            }
        }
        StepVolSource::CachedLocal {
            source,
            iv,
            step_idx,
        } => {
            match source {
                CachedLocalSource::Frozen(geom) => {
                    geom.eval_step_diffusion_coeffs(step_idx, iv, &mut ws.diff_a[..n - 2]);
                }
                CachedLocalSource::SharedAnchor { geom, anchor_spot } => {
                    geom.eval_step_diffusion_coeffs_for_anchor(
                        step_idx,
                        anchor_spot,
                        iv,
                        &mut ws.diff_a[..n - 2],
                    );
                }
                CachedLocalSource::MaterializedAnchor { geom, y_dupire } => {
                    geom.eval_step_diffusion_coeffs_with_y_dupire(
                        step_idx,
                        y_dupire,
                        iv,
                        &mut ws.diff_a[..n - 2],
                    );
                }
            }
            for (j, st) in grid.stencils.iter().enumerate() {
                fill_interior_node(j + 1, ws.diff_a[j], st, coeffs, ws);
            }
        }
    }

    // Right boundary (i = n - 1)
    let last = n - 1;
    ws.upper[last] = 0.0;
    match problem.right_bc {
        BoundaryCondition::LinearityFarField => {
            let s = grid.nodes[last];
            let alpha = (drift_rate * s) / (s - grid.nodes[last - 1]);
            let beta = -alpha - r_bar;
            ws.lower[last] = -t_dt * alpha;
            ws.diag[last] = 1.0 - t_dt * beta;
            ws.rhs[last] =
                omt_dt * alpha * ws.v_curr[last - 1] + (1.0 + omt_dt * beta) * ws.v_curr[last];
        }
        BoundaryCondition::DirichletRebate { rebate, timing } => {
            ws.lower[last] = 0.0;
            ws.diag[last] = 1.0;
            ws.rhs[last] = eval_rebate_pv(
                rebate,
                timing,
                t_low,
                problem.maturity,
                market.discount_curve,
            );
        }
        BoundaryCondition::AbsorbingZero => {
            ws.lower[last] = 0.0;
            ws.diag[last] = 1.0 + theta * dt * r_bar;
            ws.rhs[last] = (1.0 - one_minus_theta * dt * r_bar) * ws.v_curr[last];
        }
    }
}

fn apply_knot_events(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    knot: &TimeKnot,
    div_jump: Option<&[DividendJumpNode]>,
    market: PdeMarket<'_>,
    ws: &mut PdeWorkspace,
) -> bool {
    let n = grid.len();
    let mut jumped = false;

    if knot.is_discrete_barrier
        && let Some(bar) = problem.barrier
        && !bar.is_continuous
    {
        let reb_pv = bar.rebate_pv(knot.time, problem.maturity, market.discount_curve);
        apply_discrete_barrier_projection(grid, bar, reb_pv, &mut ws.v_curr[..n]);
        jumped = true;
    }

    if let Some(jump_nodes) = div_jump {
        pchip_slopes_grid(grid, &ws.v_curr[..n], &mut ws.slopes[..n]);
        let reb_pv = problem.barrier.map_or(0.0, |b| {
            b.rebate_pv(knot.time, problem.maturity, market.discount_curve)
        });

        for (dst, node) in ws.v_next[..n].iter_mut().zip(jump_nodes) {
            *dst = if node.knocked_continuous {
                reb_pv
            } else {
                node.interp.eval_pchip(&ws.v_curr[..n], &ws.slopes[..n])
            };
        }
        apply_dirichlet_endpoints(
            problem.left_bc,
            problem.right_bc,
            knot.time,
            problem.maturity,
            market.discount_curve,
            &mut ws.v_next[..n],
        );
        std::mem::swap(&mut ws.v_curr, &mut ws.v_next);
        jumped = true;
    }

    jumped
}

#[inline]
pub(super) fn eval_rebate_pv(
    rebate: f64,
    timing: crate::instrument::RebateTiming,
    t: f64,
    maturity: f64,
    discount_curve: &YieldCurve,
) -> f64 {
    if rebate == 0.0 {
        return 0.0;
    }
    match timing {
        crate::instrument::RebateTiming::AtHit => rebate,
        crate::instrument::RebateTiming::AtExpiry => {
            let disc = discount_curve.integral_raw(maturity) - discount_curve.integral_raw(t);
            rebate * (-disc).clamp(-700.0, 700.0).exp()
        }
    }
}

pub(super) fn apply_dirichlet_endpoints(
    left_bc: BoundaryCondition,
    right_bc: BoundaryCondition,
    t: f64,
    maturity: f64,
    discount_curve: &YieldCurve,
    v: &mut [f64],
) {
    if let BoundaryCondition::DirichletRebate { rebate, timing } = left_bc {
        v[0] = eval_rebate_pv(rebate, timing, t, maturity, discount_curve);
    }
    if let BoundaryCondition::DirichletRebate { rebate, timing } = right_bc {
        let last = v.len() - 1;
        v[last] = eval_rebate_pv(rebate, timing, t, maturity, discount_curve);
    }
}

/// Projects cell values onto the knock-out rebate on the knocked portion using exact cell fractions.
pub(super) fn apply_discrete_barrier_projection(
    grid: &SpatialGrid,
    bar: ActiveBarrier,
    rebate_pv: f64,
    v: &mut [f64],
) {
    for i in 0..grid.len() {
        let a = grid.cell_left[i];
        let b = grid.cell_right[i];
        let w = b - a;
        let survival_frac = if w <= 0.0 {
            if bar.is_knocked(a) { 0.0 } else { 1.0 }
        } else if bar.is_down {
            ((b - bar.barrier) / w).clamp(0.0, 1.0)
        } else {
            ((bar.barrier - a) / w).clamp(0.0, 1.0)
        };
        v[i] = survival_frac * v[i] + (1.0 - survival_frac) * rebate_pv;
    }
}

#[derive(Clone, Copy)]
pub(super) struct SnapshotMeta {
    pub(super) t_snap: f64,
    pub(super) prev_time: Option<f64>,
    pub(super) snap_idx: usize,
    pub(super) mask: SnapshotMask,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn record_snapshot(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    snap_vol: SnapshotVol<'_>,
    meta: SnapshotMeta,
    query_spots: &[f64],
    query_interp: &[QuerySpotInterp],
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) {
    let t_snap = meta.t_snap;
    let prev_time = meta.prev_time;
    let snap_idx = meta.snap_idx;
    let mask = meta.mask;
    let n = grid.len();
    let n_spots = query_spots.len();
    let row = snap_idx * n_spots;

    let need_theta = mask.has_theta();
    let need_charm = mask.has_charm();
    let need_pv = mask.has_pv() || need_theta;
    let need_delta = mask.has_delta() || need_theta || need_charm;
    let need_gamma = mask.has_gamma() || need_theta;

    // Special exact handling right at expiry T (delta/gamma/theta/charm zero).
    if problem.maturity - t_snap <= TIME_TOL {
        if need_pv {
            for (ix, &s) in query_spots.iter().enumerate() {
                let val = if let Some(bar) = problem.barrier
                    && bar.monitored_at_expiry
                    && bar.is_knocked(s)
                {
                    bar.rebate
                } else {
                    problem.payoff.point_value(s)
                };
                out.pv[row + ix] = val;
            }
        }
        return;
    }

    if need_delta {
        grid.compute_delta(&ws.v_curr[..n], &mut ws.delta_curr[..n]);
    }
    if need_gamma {
        grid.compute_gamma(&ws.v_curr[..n], &mut ws.gamma_curr[..n]);
    }
    // Use monotone PCHIP for PV interpolation (prevents overshoots near barrier/digital cliffs)
    // and linear interpolation for finite-difference derivatives.
    if need_pv {
        pchip_slopes_grid(grid, &ws.v_curr[..n], &mut ws.slopes[..n]);
    }

    let (r, drift_rate, lv_slice) = if need_theta {
        let r = market.discount_curve.forward_rate_raw(t_snap);
        let q = market.borrow_curve.forward_rate_raw(t_snap);
        let lv_slice = match snap_vol {
            SnapshotVol::Market(PdeVol::Flat(_)) => None,
            SnapshotVol::Market(PdeVol::Local { surface, .. }) => Some(surface.time_slice(t_snap)),
            SnapshotVol::ShiftedLocal { base, iv } => Some(base.time_slice_with_iv(iv, t_snap)),
        };
        (r, r - q, lv_slice)
    } else {
        (0.0, 0.0, None)
    };

    for (ix, (&s, &interp)) in query_spots.iter().zip(query_interp).enumerate() {
        if let Some(bar) = problem.barrier
            && bar.is_continuous
            && bar.is_knocked(s)
        {
            if mask.has_pv() {
                out.pv[row + ix] = bar.rebate_pv(t_snap, problem.maturity, market.discount_curve);
            }
            if need_theta {
                out.theta[row + ix] =
                    bar.rebate_theta(t_snap, problem.maturity, market.discount_curve);
            }
            continue;
        }

        let pv = if need_pv {
            interp.eval_pchip(&ws.v_curr[..n], &ws.slopes[..n])
        } else {
            0.0
        };
        let delta = if need_delta {
            interp.eval_linear(&ws.delta_curr[..n])
        } else {
            0.0
        };
        let gamma = if need_gamma {
            interp.eval_linear(&ws.gamma_curr[..n])
        } else {
            0.0
        };
        if mask.has_pv() {
            out.pv[row + ix] = pv;
        }
        if mask.has_delta() {
            out.delta[row + ix] = delta;
        }
        if mask.has_gamma() {
            out.gamma[row + ix] = gamma;
        }
        if need_theta {
            let half_sigma_sq_s_sq = match (snap_vol, lv_slice.as_ref()) {
                (SnapshotVol::Market(PdeVol::Flat(sigma)), _) => 0.5 * sigma * sigma * s * s,
                (_, Some(slice)) => slice.diffusion_coeff_at_spot(s),
                (SnapshotVol::Market(PdeVol::Local { ref_vol, .. }), None) => {
                    0.5 * ref_vol * ref_vol * s * s
                }
                (SnapshotVol::ShiftedLocal { .. }, None) => 0.0,
            };
            // PDE identity: dV/dt = r * V - (r - q) * S * Delta - 0.5 * sigma^2 * S^2 * Gamma
            out.theta[row + ix] = r * pv - drift_rate * s * delta - half_sigma_sq_s_sq * gamma;
        }
        if need_charm {
            out.charm[row + ix] = prev_time.map_or(0.0, |tp| {
                let d_prev = interp.eval_linear(&ws.delta_prev[..n]);
                (d_prev - delta) / (tp - t_snap)
            });
        }
    }
}

#[inline]
fn fill_interior_node(i: usize, a: f64, st: &StencilNode, c: StepCoeffs, ws: &mut PdeWorkspace) {
    let mut alpha = a * st.d2_m + c.drift_rate * st.s_d1_m;
    let mut beta = a * st.d2_z + c.drift_rate * st.s_d1_z - c.r_bar;
    let mut gamma = a * st.d2_p + c.drift_rate * st.s_d1_p;

    // Selective upwind fallback ONLY if central convection breaks M-matrix positivity.
    if alpha < 0.0 {
        let b_inv_hp = c.drift_rate * st.s_inv_hp;
        alpha = a * st.d2_m;
        beta = a * st.d2_z - b_inv_hp - c.r_bar;
        gamma = a * st.d2_p + b_inv_hp;
    } else if gamma < 0.0 {
        let b_inv_hm = c.drift_rate * st.s_inv_hm;
        alpha = a * st.d2_m - b_inv_hm;
        beta = a * st.d2_z + b_inv_hm - c.r_bar;
        gamma = a * st.d2_p;
    }

    ws.lower[i] = -c.t_dt * alpha;
    ws.diag[i] = 1.0 - c.t_dt * beta;
    ws.upper[i] = -c.t_dt * gamma;
    ws.rhs[i] = c.omt_dt * alpha * ws.v_curr[i - 1]
        + (1.0 + c.omt_dt * beta) * ws.v_curr[i]
        + c.omt_dt * gamma * ws.v_curr[i + 1];
}

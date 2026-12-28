//! Core 1D Crank-Nicolson finite-difference PDE solver with Rannacher damping,
//! non-uniform `sinh`-stretched grids, exact cell-averaging, PCHIP discrete dividend jumps,
//! and continuous/discrete barrier support.
//!
//! Solves the 1D Black-Scholes backward PDE:
//! ```text
//! dV/dt + 0.5 * sigma^2 * S^2 * d^2V/dS^2 + (r(t) - q(t)) * S * dV/dS - r(t) * V = 0
//! ```

use rayon::prelude::*;

use crate::{
    DomainError,
    instrument::{
        BarrierMonitoring, BarrierOption, Instrument, OptionType, RebateTiming, ReverseConvertible,
    },
    market::YieldCurve,
    pde::{
        config::{PdeConfig, PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace},
        grid::{SpatialGrid, TimeDiscretization, TimeGrid, TimeStep},
        tridiag::{pchip_eval, pchip_slopes, solve_tridiagonal},
    },
    portfolio::RiskMetric,
    vol::{
        implied::ImpliedVolSurface,
        local_vol::{FrozenLocalVolGeom, LocalVolSurface},
    },
};

const TIME_TOL: f64 = 1e-12;
const DEFAULT_VOL_BUMP: f64 = 5e-4;

#[derive(Clone, Copy)]
enum TerminalPayoff {
    Vanilla(OptionType, f64),
    Digital(OptionType, f64),
    /// `vanilla(S) - rebate`, used as the Out-leg terminal payoff in Knock-In parity.
    VanillaMinusRebate(OptionType, f64, f64),
}

impl TerminalPayoff {
    #[inline]
    fn point_value(self, s: f64) -> f64 {
        match self {
            Self::Vanilla(OptionType::Call, k) => (s - k).max(0.0),
            Self::Vanilla(OptionType::Put, k) => (k - s).max(0.0),
            Self::Digital(OptionType::Call, k) => {
                if s > k {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Digital(OptionType::Put, k) => {
                if s < k {
                    1.0
                } else {
                    0.0
                }
            }
            Self::VanillaMinusRebate(ot, k, r) => Self::Vanilla(ot, k).point_value(s) - r,
        }
    }

    /// Exact average of the payoff over `[a, b]` to eliminate sub-grid kink/jump error.
    #[inline]
    fn cell_average(self, a: f64, b: f64) -> f64 {
        let w = b - a;
        if w <= 0.0 {
            return self.point_value(a);
        }
        match self {
            Self::Vanilla(OptionType::Call, k) => {
                if b <= k {
                    0.0
                } else if a >= k {
                    f64::midpoint(a, b) - k
                } else {
                    let excess = b - k;
                    0.5 * excess * excess / w
                }
            }
            Self::Vanilla(OptionType::Put, k) => {
                if a >= k {
                    0.0
                } else if b <= k {
                    k - f64::midpoint(a, b)
                } else {
                    let excess = k - a;
                    0.5 * excess * excess / w
                }
            }
            Self::Digital(OptionType::Call, k) => {
                if b <= k {
                    0.0
                } else if a >= k {
                    1.0
                } else {
                    (b - k) / w
                }
            }
            Self::Digital(OptionType::Put, k) => {
                if a >= k {
                    0.0
                } else if b <= k {
                    1.0
                } else {
                    (k - a) / w
                }
            }
            Self::VanillaMinusRebate(ot, k, r) => Self::Vanilla(ot, k).cell_average(a, b) - r,
        }
    }
}

#[derive(Clone, Copy)]
enum BoundaryCondition {
    /// Zero-spot absorbing boundary: `dV/dt - r * V = 0`.
    AbsorbingZero,
    /// Far-field linearity boundary: `d^2V/dS^2 = 0`.
    LinearityFarField,
    /// Dirichlet knock-out boundary paying `rebate` with `timing`.
    DirichletRebate { rebate: f64, timing: RebateTiming },
}

#[derive(Clone, Copy)]
struct ActiveBarrier {
    barrier: f64,
    is_down: bool,
    is_continuous: bool,
    monitored_at_expiry: bool,
    rebate: f64,
    timing: RebateTiming,
}

impl ActiveBarrier {
    #[inline]
    fn rebate_pv(self, t: f64, maturity: f64, discount_curve: &YieldCurve) -> f64 {
        eval_rebate_pv(self.rebate, self.timing, t, maturity, discount_curve)
    }

    #[inline]
    fn rebate_theta(self, t: f64, maturity: f64, discount_curve: &YieldCurve) -> f64 {
        if self.rebate == 0.0 {
            return 0.0;
        }
        match self.timing {
            RebateTiming::AtHit => 0.0,
            RebateTiming::AtExpiry => {
                discount_curve.forward_rate_raw(t) * self.rebate_pv(t, maturity, discount_curve)
            }
        }
    }

    #[inline]
    fn is_knocked(self, spot: f64) -> bool {
        if self.is_down {
            spot <= self.barrier
        } else {
            spot >= self.barrier
        }
    }
}

/// Core specification for a single continuous/discrete PDE backward solve.
struct PdeProblem<'a> {
    payoff: TerminalPayoff,
    maturity: f64,
    left_bc: BoundaryCondition,
    right_bc: BoundaryCondition,
    barrier: Option<ActiveBarrier>,
    discrete_obs_times: &'a [f64],
}

/// Decomposition of a [`BarrierOption`] into either one Knock-Out PDE or two Knock-In parity PDEs.
enum BarrierProblems<'a> {
    KnockOut(PdeProblem<'a>),
    KnockIn {
        vanilla: PdeProblem<'static>,
        out_adj: PdeProblem<'a>,
    },
}

#[inline]
fn plain_problem(payoff: TerminalPayoff, maturity: f64) -> PdeProblem<'static> {
    PdeProblem {
        payoff,
        maturity,
        left_bc: BoundaryCondition::AbsorbingZero,
        right_bc: BoundaryCondition::LinearityFarField,
        barrier: None,
        discrete_obs_times: &[],
    }
}

fn barrier_problems(bar: &BarrierOption) -> BarrierProblems<'_> {
    let mat = bar.maturity().years();
    let k = bar.strike().value();
    let b = bar.barrier().value();
    let rebate = bar.rebate().value();
    let obs_times: &[f64] = match bar.monitoring() {
        BarrierMonitoring::Continuous => &[],
        BarrierMonitoring::Discrete(sched) => sched.as_slice(),
    };
    let is_continuous = obs_times.is_empty();
    let monitored_at_expiry = bar.is_monitored_at_expiry();
    let is_down = bar.barrier_kind().is_down();

    if bar.barrier_kind().is_knock_out() {
        let (left_bc, right_bc) =
            barrier_boundary_conditions(is_continuous, is_down, rebate, bar.rebate_timing());
        BarrierProblems::KnockOut(PdeProblem {
            payoff: TerminalPayoff::Vanilla(bar.option_type(), k),
            maturity: mat,
            left_bc,
            right_bc,
            barrier: Some(ActiveBarrier {
                barrier: b,
                is_down,
                is_continuous,
                monitored_at_expiry,
                rebate,
                timing: bar.rebate_timing(),
            }),
            discrete_obs_times: obs_times,
        })
    } else {
        let (left_bc, right_bc) =
            barrier_boundary_conditions(is_continuous, is_down, 0.0, RebateTiming::AtExpiry);
        BarrierProblems::KnockIn {
            vanilla: plain_problem(TerminalPayoff::Vanilla(bar.option_type(), k), mat),
            out_adj: PdeProblem {
                payoff: TerminalPayoff::VanillaMinusRebate(bar.option_type(), k, rebate),
                maturity: mat,
                left_bc,
                right_bc,
                barrier: Some(ActiveBarrier {
                    barrier: b,
                    is_down,
                    is_continuous,
                    monitored_at_expiry,
                    rebate: 0.0,
                    timing: RebateTiming::AtExpiry,
                }),
                discrete_obs_times: obs_times,
            },
        }
    }
}

/// Precomputed spatial + temporal grid pair that can be frozen across vol bumps (`Vega`, `Vanna`, `Volga`).
pub(crate) struct FrozenPdePlan {
    grid: SpatialGrid,
    time_grid: TimeGrid,
}

/// Output target for [`accumulate_instrument_vol_sweep_frozen`].
pub(crate) enum VolSweepTarget<'a> {
    /// Accumulate both `PV` and `Delta` grids for cross-row vol finite differences (`Vega`/`Vanna`/`Volga`).
    PvAndDelta {
        pv_grid: &'a mut [f64],
        delta_grid: &'a mut [f64],
    },
    /// Accumulate one or more base metrics (`Pv`, `Delta`, `Gamma`, `Charm`, `Theta`) across all
    /// vol rows in a single PDE sweep.
    BaseMetrics {
        metrics: &'a [RiskMetric],
        out_grids: &'a mut [Vec<f64>],
    },
}

/// Shared parameters for a frozen-grid volatility sweep.
#[derive(Clone, Copy)]
pub(crate) struct VolSweepSpec<'a> {
    pub(crate) base_market: PdeMarket<'a>,
    pub(crate) vols: &'a [f64],
    pub(crate) query_spots: &'a [f64],
    pub(crate) config: PdeConfig,
}

#[derive(Clone, Copy)]
struct VolSweepCtx<'a> {
    spec: VolSweepSpec<'a>,
    m_max: PdeMarket<'a>,
}

/// Evaluates an [`Instrument`] across multiple volatilities on a single **frozen** spatial and
/// temporal grid sized at `max_vol`, avoiding `N_y - 1` redundant grid constructions and
/// eliminating moving-grid discretization noise across volatility rows.
pub(crate) fn accumulate_instrument_vol_sweep_frozen(
    instrument: &Instrument,
    spec: VolSweepSpec<'_>,
    qty: f64,
    target: &mut VolSweepTarget<'_>,
) -> Result<(), DomainError> {
    if spec.vols.is_empty() {
        return Ok(());
    }
    let max_vol = spec
        .vols
        .iter()
        .copied()
        .fold(spec.base_market.vol.ref_vol(), f64::max);
    let max_ref_vol = match spec.base_market.vol {
        PdeVol::Flat(_) => max_vol,
        PdeVol::Local { surface, .. } => {
            let base = surface.iv_surface().base_atm_vol_raw();
            let shift = (max_vol - base).max(0.0);
            surface.representative_vol() + shift
        }
    };
    let sweep = VolSweepCtx {
        spec,
        m_max: PdeMarket {
            vol: PdeVol::Flat(max_ref_vol),
            ..spec.base_market
        },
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
            sweep_single_problem_frozen(&problem, strike.value(), &sweep, qty, target)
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
            sweep_single_problem_frozen(&problem, strike.value(), &sweep, qty, target)
        }
        Instrument::Barrier(bar) => {
            let k = bar.strike().value();
            match barrier_problems(bar) {
                BarrierProblems::KnockOut(problem) => {
                    sweep_single_problem_frozen(&problem, k, &sweep, qty, target)
                }
                BarrierProblems::KnockIn { vanilla, out_adj } => {
                    sweep_single_problem_frozen(&vanilla, k, &sweep, qty, target)?;
                    sweep_single_problem_frozen(&out_adj, k, &sweep, -qty, target)
                }
            }
        }
        Instrument::ReverseConvertible(rc) => {
            let embedded = rc.embedded_put();
            accumulate_instrument_vol_sweep_frozen(
                &embedded,
                spec,
                -qty * rc.put_ratio(),
                target,
            )?;
            // Deterministic bond + coupons have zero vol sensitivity (no effect on PvAndDelta
            // vol differences), but contribute to PV and Theta in BaseMetrics sweeps.
            if let VolSweepTarget::BaseMetrics { metrics, out_grids } = target {
                let (bond_pv, bond_theta) =
                    rc.bond_pv_theta_at(spec.base_market.discount_curve, 0.0);
                for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                    let add = match metric {
                        RiskMetric::Pv => qty * bond_pv,
                        RiskMetric::Theta => qty * bond_theta,
                        RiskMetric::Delta
                        | RiskMetric::Gamma
                        | RiskMetric::Vega
                        | RiskMetric::Vanna
                        | RiskMetric::Volga
                        | RiskMetric::Charm => 0.0,
                    };
                    if add != 0.0 {
                        for cell in out_grid.iter_mut() {
                            *cell += add;
                        }
                    }
                }
            }
            Ok(())
        }
    }
}

#[derive(Clone, Copy)]
struct StepRates {
    r_bar: f64,
    drift_rate: f64,
}

#[derive(Clone, Copy)]
struct CachedLocalVol<'a> {
    geom: &'a FrozenLocalVolGeom,
    iv: &'a ImpliedVolSurface,
    base: &'a LocalVolSurface,
}

#[derive(Clone, Copy)]
struct SolveOverrides<'a> {
    step_rates: Option<&'a [StepRates]>,
    lv_cached: Option<CachedLocalVol<'a>>,
    compute_theta: bool,
}

impl SolveOverrides<'_> {
    const NONE: Self = Self {
        step_rates: None,
        lv_cached: None,
        compute_theta: true,
    };
}

#[derive(Clone, Copy)]
enum StepVolSource<'a> {
    Market(PdeVol<'a>),
    CachedLocal {
        geom: &'a FrozenLocalVolGeom,
        iv: &'a ImpliedVolSurface,
        step_idx: usize,
    },
}

#[derive(Clone, Copy)]
enum SnapshotVol<'a> {
    Market(PdeVol<'a>),
    ShiftedLocal {
        base: &'a LocalVolSurface,
        iv: &'a ImpliedVolSurface,
    },
}

#[inline]
fn extract_metric(metric: RiskMetric, buf: &PdeSnapshotSet, ix: usize) -> f64 {
    match metric {
        RiskMetric::Pv => buf.pv[ix],
        RiskMetric::Delta => buf.delta[ix],
        RiskMetric::Gamma => buf.gamma[ix],
        RiskMetric::Charm => buf.charm[ix],
        RiskMetric::Theta => buf.theta[ix],
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => 0.0,
    }
}

#[derive(Clone, Copy)]
struct FrozenSweepRunner<'a> {
    problem: &'a PdeProblem<'a>,
    plan: &'a FrozenPdePlan,
    sweep: &'a VolSweepCtx<'a>,
    step_rates: &'a [StepRates],
    lv_geom: Option<&'a FrozenLocalVolGeom>,
    compute_theta: bool,
}

impl FrozenSweepRunner<'_> {
    fn solve_row(
        self,
        sigma: f64,
        ws: &mut PdeWorkspace,
        buf: &mut PdeSnapshotSet,
    ) -> Result<(), DomainError> {
        let snaps = [0.0];
        if let (PdeVol::Local { surface, .. }, Some(geom)) =
            (self.sweep.spec.base_market.vol, self.lv_geom)
        {
            let delta = sigma - surface.iv_surface().base_atm_vol_raw();
            let iv_shifted = surface
                .iv_surface()
                .with_parallel_vol_shift_floored(delta, 1e-3);
            let overrides = SolveOverrides {
                step_rates: Some(self.step_rates),
                lv_cached: Some(CachedLocalVol {
                    geom,
                    iv: &iv_shifted,
                    base: surface,
                }),
                compute_theta: self.compute_theta,
            };
            solve_problem_with_plan_core(
                self.problem,
                self.plan,
                self.sweep.spec.base_market,
                self.sweep.spec.query_spots,
                &snaps,
                overrides,
                ws,
                buf,
            )
        } else {
            let m = PdeMarket {
                vol: PdeVol::Flat(sigma),
                ..self.sweep.spec.base_market
            };
            let overrides = SolveOverrides {
                step_rates: Some(self.step_rates),
                lv_cached: None,
                compute_theta: self.compute_theta,
            };
            solve_problem_with_plan_core(
                self.problem,
                self.plan,
                m,
                self.sweep.spec.query_spots,
                &snaps,
                overrides,
                ws,
                buf,
            )
        }
    }
}

fn precompute_step_rates(plan: &FrozenPdePlan, market: PdeMarket<'_>) -> Vec<StepRates> {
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

fn sweep_base_metrics(
    runner: FrozenSweepRunner<'_>,
    vols: &[f64],
    nx: usize,
    scale: f64,
    metrics: &[RiskMetric],
    out_grids: &mut [Vec<f64>],
) -> Result<(), DomainError> {
    let init_buf = || (PdeWorkspace::new(), PdeSnapshotSet::zeros(nx, 1));
    match out_grids {
        [g0] => {
            let m0 = metrics[0];
            g0.par_chunks_mut(nx)
                .enumerate()
                .try_for_each_init(init_buf, |(ws, buf), (row_idx, r0)| {
                    runner.solve_row(vols[row_idx], ws, buf)?;
                    for (ix, cell) in r0.iter_mut().enumerate() {
                        *cell += scale * extract_metric(m0, buf, ix);
                    }
                    Ok(())
                })
        }
        [g0, g1] => {
            let (m0, m1) = (metrics[0], metrics[1]);
            g0.par_chunks_mut(nx)
                .zip(g1.par_chunks_mut(nx))
                .enumerate()
                .try_for_each_init(init_buf, |(ws, buf), (row_idx, (r0, r1))| {
                    runner.solve_row(vols[row_idx], ws, buf)?;
                    for ix in 0..nx {
                        r0[ix] += scale * extract_metric(m0, buf, ix);
                        r1[ix] += scale * extract_metric(m1, buf, ix);
                    }
                    Ok(())
                })
        }
        [g0, g1, g2] => {
            let (m0, m1, m2) = (metrics[0], metrics[1], metrics[2]);
            g0.par_chunks_mut(nx)
                .zip(g1.par_chunks_mut(nx))
                .zip(g2.par_chunks_mut(nx))
                .enumerate()
                .try_for_each_init(init_buf, |(ws, buf), (row_idx, ((r0, r1), r2))| {
                    runner.solve_row(vols[row_idx], ws, buf)?;
                    for ix in 0..nx {
                        r0[ix] += scale * extract_metric(m0, buf, ix);
                        r1[ix] += scale * extract_metric(m1, buf, ix);
                        r2[ix] += scale * extract_metric(m2, buf, ix);
                    }
                    Ok(())
                })
        }
        _ => {
            let (mut ws, mut buf) = init_buf();
            for (row_idx, &sigma) in vols.iter().enumerate() {
                runner.solve_row(sigma, &mut ws, &mut buf)?;
                let row = row_idx * nx;
                for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                    for ix in 0..nx {
                        out_grid[row + ix] += scale * extract_metric(metric, &buf, ix);
                    }
                }
            }
            Ok(())
        }
    }
}

fn sweep_single_problem_frozen(
    problem: &PdeProblem<'_>,
    strike: f64,
    sweep: &VolSweepCtx<'_>,
    scale: f64,
    target: &mut VolSweepTarget<'_>,
) -> Result<(), DomainError> {
    let snaps = [0.0];
    let nx = sweep.spec.query_spots.len();
    let plan = build_plan(
        problem,
        strike,
        sweep.m_max,
        sweep.spec.query_spots,
        &snaps,
        sweep.spec.config,
    )?;

    let step_rates = precompute_step_rates(&plan, sweep.spec.base_market);
    let lv_geom = match sweep.spec.base_market.vol {
        PdeVol::Flat(_) => None,
        PdeVol::Local { surface, .. } => {
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            Some(surface.build_frozen_geom(&plan.grid.nodes, &step_mid_times))
        }
    };
    let vols = sweep.spec.vols;

    match target {
        VolSweepTarget::PvAndDelta {
            pv_grid,
            delta_grid,
        } => {
            let runner = FrozenSweepRunner {
                problem,
                plan: &plan,
                sweep,
                step_rates: &step_rates,
                lv_geom: lv_geom.as_ref(),
                compute_theta: false,
            };
            let init_buf = || (PdeWorkspace::new(), PdeSnapshotSet::zeros(nx, 1));
            pv_grid
                .par_chunks_mut(nx)
                .zip(delta_grid.par_chunks_mut(nx))
                .enumerate()
                .try_for_each_init(init_buf, |(ws, buf), (row_idx, (pv_row, delta_row))| {
                    runner.solve_row(vols[row_idx], ws, buf)?;
                    for ix in 0..nx {
                        pv_row[ix] += scale * buf.pv[ix];
                        delta_row[ix] += scale * buf.delta[ix];
                    }
                    Ok(())
                })
        }
        VolSweepTarget::BaseMetrics { metrics, out_grids } => {
            let runner = FrozenSweepRunner {
                problem,
                plan: &plan,
                sweep,
                step_rates: &step_rates,
                lv_geom: lv_geom.as_ref(),
                compute_theta: metrics.contains(&RiskMetric::Theta),
            };
            sweep_base_metrics(runner, vols, nx, scale, metrics, out_grids)
        }
    }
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
    ws: &mut PdeWorkspace,
) -> Result<PdeSnapshotSet, DomainError> {
    let mut out = PdeSnapshotSet::zeros(query_spots.len(), snapshot_times.len());
    solve_instrument_into(
        instrument,
        market,
        query_spots,
        snapshot_times,
        config,
        ws,
        &mut out,
    )?;
    Ok(out)
}

/// Same as [`solve_instrument_snapshots`] but writes into an existing `out` buffer to avoid allocations.
pub(crate) fn solve_instrument_into(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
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
                ws,
                out,
            )
        }
        Instrument::Barrier(bar) => {
            solve_barrier_into(bar, market, query_spots, snapshot_times, config, ws, out)
        }
        Instrument::ReverseConvertible(rc) => {
            solve_rc_into(rc, market, query_spots, snapshot_times, config, ws, out)
        }
    }
}

fn barrier_boundary_conditions(
    is_continuous: bool,
    is_down: bool,
    rebate: f64,
    timing: RebateTiming,
) -> (BoundaryCondition, BoundaryCondition) {
    if !is_continuous {
        return (
            BoundaryCondition::AbsorbingZero,
            BoundaryCondition::LinearityFarField,
        );
    }
    let dirichlet = BoundaryCondition::DirichletRebate { rebate, timing };
    if is_down {
        (dirichlet, BoundaryCondition::LinearityFarField)
    } else {
        (BoundaryCondition::AbsorbingZero, dirichlet)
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

fn solve_frozen_single_problem(
    problem: &PdeProblem<'_>,
    strike: f64,
    q: &VolBumpQuery<'_>,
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
    let mut out_dn = PdeSnapshotSet::zeros(q.query_spots.len(), q.snapshot_times.len());
    let mut out_up = PdeSnapshotSet::zeros(q.query_spots.len(), q.snapshot_times.len());
    solve_problem_with_plan(
        problem,
        &plan,
        q.m_dn,
        q.query_spots,
        q.snapshot_times,
        ws,
        &mut out_dn,
    )?;
    solve_problem_with_plan(
        problem,
        &plan,
        q.m_up,
        q.query_spots,
        q.snapshot_times,
        ws,
        &mut out_up,
    )?;
    let out_mid = if q.need_volga {
        let mut mid = PdeSnapshotSet::zeros(q.query_spots.len(), q.snapshot_times.len());
        solve_problem_with_plan(
            problem,
            &plan,
            q.market,
            q.query_spots,
            q.snapshot_times,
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
pub(crate) fn solve_instrument_vol_bumps(
    instrument: &Instrument,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    need_volga: bool,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let base_atm = market.vol.base_atm_vol();
    let dvol = effective_vol_bump(base_atm);
    let lv_pair = match market.vol {
        PdeVol::Flat(_) => None,
        PdeVol::Local { surface, .. } => {
            let iv_dn = surface
                .iv_surface()
                .with_parallel_vol_shift_floored(-dvol, 1e-4);
            let iv_up = surface
                .iv_surface()
                .with_parallel_vol_shift_floored(dvol, 1e-4);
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
                ref_vol: (*ref_vol - dvol).max(1e-4),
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
            solve_frozen_single_problem(&problem, strike.value(), &q, ws)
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
            solve_frozen_single_problem(&problem, strike.value(), &q, ws)
        }
        Instrument::Barrier(bar) => solve_barrier_frozen(bar, &q, ws),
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
    DEFAULT_VOL_BUMP.min(vol * 0.25).max(1e-6)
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

fn solve_barrier_into(
    bar: &BarrierOption,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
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
                ws,
                &mut sub,
            );
            if res.is_ok() {
                out.add_scaled(&sub, -1.0);
            }
            ws.scratch_sub = sub;
            res
        }
    }
}

fn solve_barrier_frozen(
    bar: &BarrierOption,
    q: &VolBumpQuery<'_>,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let k = bar.strike().value();
    match barrier_problems(bar) {
        BarrierProblems::KnockOut(problem) => solve_frozen_single_problem(&problem, k, q, ws),
        BarrierProblems::KnockIn { vanilla, out_adj } => {
            let (mut out_dn, mut out_up, mut out_mid) =
                solve_frozen_single_problem(&vanilla, k, q, ws)?;
            let (o_dn, o_up, o_mid) = solve_frozen_single_problem(&out_adj, k, q, ws)?;
            out_dn.add_scaled(&o_dn, -1.0);
            out_up.add_scaled(&o_up, -1.0);
            if let (Some(mid), Some(om)) = (&mut out_mid, &o_mid) {
                mid.add_scaled(om, -1.0);
            }
            Ok((out_dn, out_up, out_mid))
        }
    }
}

fn solve_rc_into(
    rc: &ReverseConvertible,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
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
        ws,
        out,
    )?;
    scale_snapshot_set(out, -ratio);

    // Add deterministic bond + coupon PV and Theta identically across all spots at each snapshot time.
    let n_spots = query_spots.len();
    for (snap_idx, &t_snap) in snapshot_times.iter().enumerate() {
        let (bond_pv, bond_theta) = rc.bond_pv_theta_at(market.discount_curve, t_snap);
        let row_start = snap_idx * n_spots;
        for ix in 0..n_spots {
            out.pv[row_start + ix] += bond_pv;
            out.theta[row_start + ix] += bond_theta;
        }
    }
    Ok(())
}

fn build_plan(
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

    Ok(FrozenPdePlan { grid, time_grid })
}

fn solve_problem_with_plan(
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) -> Result<(), DomainError> {
    solve_problem_with_plan_core(
        problem,
        plan,
        market,
        query_spots,
        snapshot_times,
        SolveOverrides::NONE,
        ws,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_problem_with_plan_core(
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

    if out.n_spots != n_spots || out.n_snaps != n_snaps {
        *out = PdeSnapshotSet::zeros(n_spots, n_snaps);
    } else {
        out.zero_out();
    }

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
        overrides.compute_theta,
        query_spots,
        ws,
        out,
    );

    let mut has_prev = false;
    let mut t_prev = problem.maturity;

    for (step_idx, step) in tg.steps.iter().enumerate() {
        let dt = step.t_high - step.t_low;
        if dt <= 0.0 {
            continue;
        }
        let rates = overrides.step_rates.map(|sr| sr[step_idx]);
        let vol_src = match overrides.lv_cached {
            Some(cached) => StepVolSource::CachedLocal {
                geom: cached.geom,
                iv: cached.iv,
                step_idx,
            },
            None => StepVolSource::Market(market.vol),
        };
        assemble_tridiag_step_with(problem, grid, market, *step, rates, vol_src, ws);

        let need_charm_prev = step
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
            let jumped = apply_knot_events(problem, grid, knot, market, ws);
            if !knot.snapshot_indices.is_empty() {
                let prev_time = if has_prev && !jumped && (t_prev - knot.time) > TIME_TOL {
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
                            compute_theta: overrides.compute_theta,
                        },
                        query_spots,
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
    compute_theta: bool,
    query_spots: &[f64],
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
                    compute_theta,
                },
                query_spots,
                ws,
                out,
            );
        }
    }
}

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

    // Interior nodes (i = 1..n-1)
    let t_dt = theta * dt;
    let omt_dt = one_minus_theta * dt;
    match vol_src {
        StepVolSource::Market(PdeVol::Flat(sigma)) => {
            let sigma_sq = sigma * sigma;
            for i in 1..n - 1 {
                let s = grid.nodes[i];
                let a = 0.5 * sigma_sq * s * s;
                let b = drift_rate * s;
                fill_interior_node(i, s, a, b, r_bar, t_dt, omt_dt, grid, ws);
            }
        }
        StepVolSource::Market(PdeVol::Local { surface, .. }) => {
            let slice = surface.time_slice(f64::midpoint(t_low, t_high));
            for i in 1..n - 1 {
                let s = grid.nodes[i];
                let a = slice.diffusion_coeff_at_spot(s);
                let b = drift_rate * s;
                fill_interior_node(i, s, a, b, r_bar, t_dt, omt_dt, grid, ws);
            }
        }
        StepVolSource::CachedLocal { geom, iv, step_idx } => {
            geom.eval_step_diffusion_coeffs(step_idx, iv, &mut ws.diff_a[..n - 2]);
            for j in 0..n - 2 {
                let i = j + 1;
                let s = grid.nodes[i];
                let a = ws.diff_a[j];
                let b = drift_rate * s;
                fill_interior_node(i, s, a, b, r_bar, t_dt, omt_dt, grid, ws);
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
    knot: &crate::pde::grid::TimeKnot,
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

    if let Some(div_amount) = knot.dividend_amount
        && div_amount > 0.0
    {
        pchip_slopes(&grid.nodes[..n], &ws.v_curr[..n], &mut ws.slopes[..n]);
        let reb_pv = problem.barrier.map_or(0.0, |b| {
            b.rebate_pv(knot.time, problem.maturity, market.discount_curve)
        });

        for i in 0..n {
            let s_post = market
                .dividend_policy
                .post_dividend_spot(grid.nodes[i], div_amount);
            ws.v_next[i] = if let Some(bar) = problem.barrier
                && bar.is_continuous
                && bar.is_knocked(s_post)
            {
                reb_pv
            } else {
                pchip_eval(&grid.nodes[..n], &ws.v_curr[..n], &ws.slopes[..n], s_post)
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
fn eval_rebate_pv(
    rebate: f64,
    timing: RebateTiming,
    t: f64,
    maturity: f64,
    discount_curve: &YieldCurve,
) -> f64 {
    if rebate == 0.0 {
        return 0.0;
    }
    match timing {
        RebateTiming::AtHit => rebate,
        RebateTiming::AtExpiry => {
            let disc = discount_curve.integral_raw(maturity) - discount_curve.integral_raw(t);
            rebate * (-disc).clamp(-700.0, 700.0).exp()
        }
    }
}

fn apply_dirichlet_endpoints(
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
fn apply_discrete_barrier_projection(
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
struct SnapshotMeta {
    t_snap: f64,
    prev_time: Option<f64>,
    snap_idx: usize,
    compute_theta: bool,
}

#[allow(clippy::too_many_arguments)]
fn record_snapshot(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    snap_vol: SnapshotVol<'_>,
    meta: SnapshotMeta,
    query_spots: &[f64],
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) {
    let t_snap = meta.t_snap;
    let prev_time = meta.prev_time;
    let snap_idx = meta.snap_idx;
    let n = grid.len();
    let n_spots = query_spots.len();
    let row = snap_idx * n_spots;

    // Special exact handling right at expiry T (delta/gamma/theta/charm zero).
    if problem.maturity - t_snap <= TIME_TOL {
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
        return;
    }

    grid.compute_delta(&ws.v_curr[..n], &mut ws.delta_curr[..n]);
    grid.compute_gamma(&ws.v_curr[..n], &mut ws.gamma_curr[..n]);

    // Use monotone PCHIP for PV interpolation (prevents overshoots near barrier/digital cliffs)
    // and linear interpolation for finite-difference derivatives.
    pchip_slopes(&grid.nodes[..n], &ws.v_curr[..n], &mut ws.slopes[..n]);

    let (r, drift_rate, lv_slice) = if meta.compute_theta {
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

    for (ix, &s) in query_spots.iter().enumerate() {
        if let Some(bar) = problem.barrier
            && bar.is_continuous
            && bar.is_knocked(s)
        {
            out.pv[row + ix] = bar.rebate_pv(t_snap, problem.maturity, market.discount_curve);
            if meta.compute_theta {
                out.theta[row + ix] =
                    bar.rebate_theta(t_snap, problem.maturity, market.discount_curve);
            }
            continue;
        }

        let pv = pchip_eval(&grid.nodes[..n], &ws.v_curr[..n], &ws.slopes[..n], s);
        let delta = grid.interp_linear(&ws.delta_curr[..n], s);
        let gamma = grid.interp_linear(&ws.gamma_curr[..n], s);
        let theta = if meta.compute_theta {
            let half_sigma_sq_s_sq = match (snap_vol, lv_slice.as_ref()) {
                (SnapshotVol::Market(PdeVol::Flat(sigma)), _) => 0.5 * sigma * sigma * s * s,
                (_, Some(slice)) => slice.diffusion_coeff_at_spot(s),
                (SnapshotVol::Market(PdeVol::Local { ref_vol, .. }), None) => {
                    0.5 * ref_vol * ref_vol * s * s
                }
                (SnapshotVol::ShiftedLocal { .. }, None) => 0.0,
            };
            // PDE identity: dV/dt = r * V - (r - q) * S * Delta - 0.5 * sigma^2 * S^2 * Gamma
            r * pv - drift_rate * s * delta - half_sigma_sq_s_sq * gamma
        } else {
            0.0
        };
        let charm = prev_time.map_or(0.0, |tp| {
            let d_prev = grid.interp_linear(&ws.delta_prev[..n], s);
            (d_prev - delta) / (tp - t_snap)
        });

        out.pv[row + ix] = pv;
        out.delta[row + ix] = delta;
        out.gamma[row + ix] = gamma;
        out.theta[row + ix] = theta;
        out.charm[row + ix] = charm;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_interior_node(
    i: usize,
    s: f64,
    a: f64,
    b: f64,
    r_bar: f64,
    t_dt: f64,
    omt_dt: f64,
    grid: &SpatialGrid,
    ws: &mut PdeWorkspace,
) {
    let mut alpha = a * grid.d2_minus[i] + b * grid.d1_minus[i];
    let mut beta = a * grid.d2_zero[i] + b * grid.d1_zero[i] - r_bar;
    let mut gamma = a * grid.d2_plus[i] + b * grid.d1_plus[i];

    // Selective upwind fallback ONLY if central convection breaks M-matrix positivity.
    if alpha < 0.0 {
        let inv_hp = 1.0 / (grid.nodes[i + 1] - s);
        alpha = a * grid.d2_minus[i];
        beta = a * grid.d2_zero[i] - b * inv_hp - r_bar;
        gamma = a * grid.d2_plus[i] + b * inv_hp;
    } else if gamma < 0.0 {
        let inv_hm = 1.0 / (s - grid.nodes[i - 1]);
        alpha = a * grid.d2_minus[i] - b * inv_hm;
        beta = a * grid.d2_zero[i] + b * inv_hm - r_bar;
        gamma = a * grid.d2_plus[i];
    }

    ws.lower[i] = -t_dt * alpha;
    ws.diag[i] = 1.0 - t_dt * beta;
    ws.upper[i] = -t_dt * gamma;
    ws.rhs[i] = omt_dt * alpha * ws.v_curr[i - 1]
        + (1.0 + omt_dt * beta) * ws.v_curr[i]
        + omt_dt * gamma * ws.v_curr[i + 1];
}

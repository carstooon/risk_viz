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
        config::{PdeConfig, PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace, SnapshotMask},
        grid::{
            DividendJumpNode, QuerySpotInterp, SpatialGrid, TimeDiscretization, TimeGrid, TimeStep,
        },
        simd_x4::{
            PdeWorkspaceX4, StepVolSourceX4, StickyStrikeAnchorWorkspaceX4,
            solve_problem_sticky_strike_anchors_x4_dispatched, solve_problem_x4_dispatched,
        },
        tridiag::{pchip_slopes_grid, solve_tridiagonal},
    },
    portfolio::{Greeks, RiskMetric},
    types::Spot,
    vol::{
        implied::ImpliedVolSurface,
        local_vol::{FrozenLocalVolGeom, LocalVolSurface, SharedAnchorGeom, VolStickyRule},
    },
};

pub(super) const TIME_TOL: f64 = 1e-12;
const DEFAULT_VOL_BUMP: f64 = 5e-4;
pub(crate) const VOL_SWEEP_FLOOR: f64 = 1e-3;
pub(crate) const VOL_BUMP_FLOOR: f64 = 1e-4;

#[derive(Clone, Copy)]
pub(super) enum TerminalPayoff {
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
    pub(super) fn cell_average(self, a: f64, b: f64) -> f64 {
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
pub(super) enum BoundaryCondition {
    /// Zero-spot absorbing boundary: `dV/dt - r * V = 0`.
    AbsorbingZero,
    /// Far-field linearity boundary: `d^2V/dS^2 = 0`.
    LinearityFarField,
    /// Dirichlet knock-out boundary paying `rebate` with `timing`.
    DirichletRebate { rebate: f64, timing: RebateTiming },
}

#[derive(Clone, Copy)]
pub(super) struct ActiveBarrier {
    pub(super) barrier: f64,
    pub(super) is_down: bool,
    pub(super) is_continuous: bool,
    pub(super) monitored_at_expiry: bool,
    pub(super) rebate: f64,
    pub(super) timing: RebateTiming,
}

impl ActiveBarrier {
    #[inline]
    pub(super) fn rebate_pv(self, t: f64, maturity: f64, discount_curve: &YieldCurve) -> f64 {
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
    pub(super) fn is_knocked(self, spot: f64) -> bool {
        if self.is_down {
            spot <= self.barrier
        } else {
            spot >= self.barrier
        }
    }
}

/// Core specification for a single continuous/discrete PDE backward solve.
pub(super) struct PdeProblem<'a> {
    pub(super) payoff: TerminalPayoff,
    pub(super) maturity: f64,
    pub(super) left_bc: BoundaryCondition,
    pub(super) right_bc: BoundaryCondition,
    pub(super) barrier: Option<ActiveBarrier>,
    discrete_obs_times: &'a [f64],
}

/// Decomposition of a [`BarrierOption`] into either one Knock-Out PDE or two Knock-In parity PDEs.
pub(super) enum BarrierProblems<'a> {
    KnockOut(PdeProblem<'a>),
    KnockIn {
        vanilla: PdeProblem<'static>,
        out_adj: PdeProblem<'a>,
    },
}

#[inline]
pub(super) fn plain_problem(payoff: TerminalPayoff, maturity: f64) -> PdeProblem<'static> {
    PdeProblem {
        payoff,
        maturity,
        left_bc: BoundaryCondition::AbsorbingZero,
        right_bc: BoundaryCondition::LinearityFarField,
        barrier: None,
        discrete_obs_times: &[],
    }
}

pub(super) fn barrier_problems(bar: &BarrierOption) -> BarrierProblems<'_> {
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
pub(super) struct FrozenPdePlan {
    pub(super) grid: SpatialGrid,
    pub(super) time_grid: TimeGrid,
    pub(super) query_interp: Vec<QuerySpotInterp>,
    pub(super) div_jumps: Vec<Option<Vec<DividendJumpNode>>>,
}

/// Output target for [`accumulate_instrument_vol_sweep_frozen`].
pub(crate) enum VolSweepTarget<'a> {
    /// Accumulate both `PV` and `Delta` grids for cross-row vol finite differences (`Vega`/`Vanna`/`Volga`).
    PvAndDelta {
        pv_grid: &'a mut [f64],
        delta_grid: &'a mut [f64],
        mask: SnapshotMask,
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
            accumulate_instrument_vol_sweep_frozen(&embedded, spec, -qty * rc.put_ratio(), target)?;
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

enum RowTask<T> {
    Simd4 { vol_base: usize, dst: T },
    Scalar { vol_idx: usize, dst: T },
}

#[derive(Clone, Copy)]
struct FrozenSweepRunner<'a> {
    problem: &'a PdeProblem<'a>,
    plan: &'a FrozenPdePlan,
    sweep: &'a VolSweepCtx<'a>,
    step_rates: &'a [StepRates],
    lv_geom: Option<&'a FrozenLocalVolGeom>,
    shifted_ivs: Option<&'a [ImpliedVolSurface]>,
    mask: SnapshotMask,
    simd_level: fearless_simd::Level,
}

impl FrozenSweepRunner<'_> {
    fn solve_row(
        self,
        row_idx: usize,
        sigma: f64,
        ws: &mut PdeWorkspace,
        buf: &mut PdeSnapshotSet,
    ) -> Result<(), DomainError> {
        let snaps = [0.0];
        if let (PdeVol::Local { surface, .. }, Some(geom), Some(ivs)) = (
            self.sweep.spec.base_market.vol,
            self.lv_geom,
            self.shifted_ivs,
        ) {
            let overrides = SolveOverrides {
                step_rates: Some(self.step_rates),
                lv_cached: Some(CachedLocalVol {
                    source: CachedLocalSource::Frozen(geom),
                    iv: &ivs[row_idx],
                    base: surface,
                }),
                mask: self.mask,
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
                mask: self.mask,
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

    fn solve_chunk4(
        self,
        vol_base: usize,
        vols: &[f64],
        ws: &mut PdeWorkspaceX4,
        outs: &mut [PdeSnapshotSet; 4],
    ) -> Result<(), DomainError> {
        let snaps = [0.0];
        let vol_src = if let (PdeVol::Local { surface, .. }, Some(geom), Some(ivs)) = (
            self.sweep.spec.base_market.vol,
            self.lv_geom,
            self.shifted_ivs,
        ) {
            StepVolSourceX4::FrozenLocal {
                geom,
                ivs: [
                    &ivs[vol_base],
                    &ivs[vol_base + 1],
                    &ivs[vol_base + 2],
                    &ivs[vol_base + 3],
                ],
                base: surface,
            }
        } else {
            StepVolSourceX4::Flat([
                vols[vol_base],
                vols[vol_base + 1],
                vols[vol_base + 2],
                vols[vol_base + 3],
            ])
        };
        solve_problem_x4_dispatched(
            self.simd_level,
            self.problem,
            self.plan,
            self.sweep.spec.base_market,
            self.step_rates,
            vol_src,
            self.sweep.spec.query_spots,
            &snaps,
            self.mask,
            ws,
            outs,
        )
    }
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

fn init_x4_worker(nx: usize) -> (PdeWorkspaceX4, [PdeSnapshotSet; 4]) {
    (
        PdeWorkspaceX4::new(),
        std::array::from_fn(|_| PdeSnapshotSet::zeros(nx, 1)),
    )
}

fn push_tasks_1<'a>(tasks: &mut Vec<RowTask<&'a mut [f64]>>, g0: &'a mut [f64], nx: usize) {
    let mut c4 = g0.chunks_exact_mut(4 * nx);
    let mut vol_idx = 0;
    for s0 in c4.by_ref() {
        tasks.push(RowTask::Simd4 {
            vol_base: vol_idx,
            dst: s0,
        });
        vol_idx += 4;
    }
    for s0 in c4.into_remainder().chunks_exact_mut(nx) {
        tasks.push(RowTask::Scalar { vol_idx, dst: s0 });
        vol_idx += 1;
    }
}

fn push_tasks_2<'a>(
    tasks: &mut Vec<RowTask<(&'a mut [f64], &'a mut [f64])>>,
    g0: &'a mut [f64],
    g1: &'a mut [f64],
    nx: usize,
) {
    let mut c0 = g0.chunks_exact_mut(4 * nx);
    let mut c1 = g1.chunks_exact_mut(4 * nx);
    let mut vol_idx = 0;
    for (s0, s1) in c0.by_ref().zip(c1.by_ref()) {
        tasks.push(RowTask::Simd4 {
            vol_base: vol_idx,
            dst: (s0, s1),
        });
        vol_idx += 4;
    }
    for (s0, s1) in c0
        .into_remainder()
        .chunks_exact_mut(nx)
        .zip(c1.into_remainder().chunks_exact_mut(nx))
    {
        tasks.push(RowTask::Scalar {
            vol_idx,
            dst: (s0, s1),
        });
        vol_idx += 1;
    }
}

type SliceTriple<'a> = (&'a mut [f64], &'a mut [f64], &'a mut [f64]);

fn push_tasks_3<'a>(
    tasks: &mut Vec<RowTask<SliceTriple<'a>>>,
    g0: &'a mut [f64],
    g1: &'a mut [f64],
    g2: &'a mut [f64],
    nx: usize,
) {
    let mut c0 = g0.chunks_exact_mut(4 * nx);
    let mut c1 = g1.chunks_exact_mut(4 * nx);
    let mut c2 = g2.chunks_exact_mut(4 * nx);
    let mut vol_idx = 0;
    for ((s0, s1), s2) in c0.by_ref().zip(c1.by_ref()).zip(c2.by_ref()) {
        tasks.push(RowTask::Simd4 {
            vol_base: vol_idx,
            dst: (s0, s1, s2),
        });
        vol_idx += 4;
    }
    for ((s0, s1), s2) in c0
        .into_remainder()
        .chunks_exact_mut(nx)
        .zip(c1.into_remainder().chunks_exact_mut(nx))
        .zip(c2.into_remainder().chunks_exact_mut(nx))
    {
        tasks.push(RowTask::Scalar {
            vol_idx,
            dst: (s0, s1, s2),
        });
        vol_idx += 1;
    }
}

#[inline]
fn accum_metric_row(metric: RiskMetric, buf: &PdeSnapshotSet, scale: f64, dst: &mut [f64]) {
    for (ix, cell) in dst.iter_mut().enumerate() {
        *cell += scale * extract_metric(metric, buf, ix);
    }
}

#[inline]
fn accum_metric_chunk4(
    metric: RiskMetric,
    outs: &[PdeSnapshotSet; 4],
    scale: f64,
    nx: usize,
    dst: &mut [f64],
) {
    for (lane, out) in outs.iter().enumerate() {
        accum_metric_row(metric, out, scale, &mut dst[lane * nx..(lane + 1) * nx]);
    }
}

fn sweep_base_metrics(
    runner: FrozenSweepRunner<'_>,
    vols: &[f64],
    nx: usize,
    scale: f64,
    metrics: &[RiskMetric],
    out_grids: &mut [Vec<f64>],
) -> Result<(), DomainError> {
    let init_buf = || init_x4_worker(nx);
    match out_grids {
        [g0] => {
            let m0 = metrics[0];
            let mut tasks = Vec::new();
            push_tasks_1(&mut tasks, g0, nx);
            tasks
                .into_par_iter()
                .try_for_each_init(init_buf, |(ws, bufs), task| match task {
                    RowTask::Simd4 { vol_base, dst, .. } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        accum_metric_chunk4(m0, bufs, scale, nx, dst);
                        Ok(())
                    }
                    RowTask::Scalar { vol_idx, dst, .. } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        accum_metric_row(m0, &bufs[0], scale, dst);
                        Ok(())
                    }
                })
        }
        [g0, g1] => {
            let (m0, m1) = (metrics[0], metrics[1]);
            let mut tasks = Vec::new();
            push_tasks_2(&mut tasks, g0, g1, nx);
            tasks
                .into_par_iter()
                .try_for_each_init(init_buf, |(ws, bufs), task| match task {
                    RowTask::Simd4 {
                        vol_base,
                        dst: (r0, r1),
                        ..
                    } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        accum_metric_chunk4(m0, bufs, scale, nx, r0);
                        accum_metric_chunk4(m1, bufs, scale, nx, r1);
                        Ok(())
                    }
                    RowTask::Scalar {
                        vol_idx,
                        dst: (r0, r1),
                        ..
                    } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        accum_metric_row(m0, &bufs[0], scale, r0);
                        accum_metric_row(m1, &bufs[0], scale, r1);
                        Ok(())
                    }
                })
        }
        [g0, g1, g2] => {
            let (m0, m1, m2) = (metrics[0], metrics[1], metrics[2]);
            let mut tasks = Vec::new();
            push_tasks_3(&mut tasks, g0, g1, g2, nx);
            tasks
                .into_par_iter()
                .try_for_each_init(init_buf, |(ws, bufs), task| match task {
                    RowTask::Simd4 {
                        vol_base,
                        dst: (r0, r1, r2),
                        ..
                    } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        accum_metric_chunk4(m0, bufs, scale, nx, r0);
                        accum_metric_chunk4(m1, bufs, scale, nx, r1);
                        accum_metric_chunk4(m2, bufs, scale, nx, r2);
                        Ok(())
                    }
                    RowTask::Scalar {
                        vol_idx,
                        dst: (r0, r1, r2),
                        ..
                    } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        accum_metric_row(m0, &bufs[0], scale, r0);
                        accum_metric_row(m1, &bufs[0], scale, r1);
                        accum_metric_row(m2, &bufs[0], scale, r2);
                        Ok(())
                    }
                })
        }
        _ => {
            let mut ws = PdeWorkspace::new();
            let mut buf = PdeSnapshotSet::zeros(nx, 1);
            for (row_idx, &sigma) in vols.iter().enumerate() {
                runner.solve_row(row_idx, sigma, &mut ws, &mut buf)?;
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

    let vols = sweep.spec.vols;
    let step_rates = precompute_step_rates(&plan, sweep.spec.base_market);
    let simd_level = fearless_simd::Level::new();
    let (lv_geom, shifted_ivs) = match sweep.spec.base_market.vol {
        PdeVol::Flat(_) => (None, None),
        PdeVol::Local { surface, .. } => {
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            (
                Some(surface.build_frozen_geom(&plan.grid.nodes, &step_mid_times)),
                Some(precompute_shifted_ivs(surface, vols)),
            )
        }
    };

    match target {
        VolSweepTarget::PvAndDelta {
            pv_grid,
            delta_grid,
            mask,
        } => {
            let mask = *mask;
            let runner = FrozenSweepRunner {
                problem,
                plan: &plan,
                sweep,
                step_rates: &step_rates,
                lv_geom: lv_geom.as_ref(),
                shifted_ivs: shifted_ivs.as_deref(),
                mask,
                simd_level,
            };
            let mut tasks = Vec::new();
            push_tasks_2(&mut tasks, pv_grid, delta_grid, nx);
            tasks.into_par_iter().try_for_each_init(
                || init_x4_worker(nx),
                |(ws, bufs), task| match task {
                    RowTask::Simd4 {
                        vol_base,
                        dst: (pv_chunk, delta_chunk),
                        ..
                    } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        if mask.has_pv() {
                            accum_metric_chunk4(RiskMetric::Pv, bufs, scale, nx, pv_chunk);
                        }
                        if mask.has_delta() {
                            accum_metric_chunk4(RiskMetric::Delta, bufs, scale, nx, delta_chunk);
                        }
                        Ok(())
                    }
                    RowTask::Scalar {
                        vol_idx,
                        dst: (pv_row, delta_row),
                        ..
                    } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        if mask.has_pv() {
                            accum_metric_row(RiskMetric::Pv, &bufs[0], scale, pv_row);
                        }
                        if mask.has_delta() {
                            accum_metric_row(RiskMetric::Delta, &bufs[0], scale, delta_row);
                        }
                        Ok(())
                    }
                },
            )
        }
        VolSweepTarget::BaseMetrics { metrics, out_grids } => {
            let runner = FrozenSweepRunner {
                problem,
                plan: &plan,
                sweep,
                step_rates: &step_rates,
                lv_geom: lv_geom.as_ref(),
                shifted_ivs: shifted_ivs.as_deref(),
                mask: SnapshotMask::for_base_metrics(metrics),
                simd_level,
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
                fill_interior_node(i, a, b, r_bar, t_dt, omt_dt, grid, ws);
            }
        }
        StepVolSource::Market(PdeVol::Local { surface, .. }) => {
            let slice = surface.time_slice(f64::midpoint(t_low, t_high));
            for i in 1..n - 1 {
                let s = grid.nodes[i];
                let a = slice.diffusion_coeff_at_spot(s);
                let b = drift_rate * s;
                fill_interior_node(i, a, b, r_bar, t_dt, omt_dt, grid, ws);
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
            for j in 0..n - 2 {
                let i = j + 1;
                let s = grid.nodes[i];
                let a = ws.diff_a[j];
                let b = drift_rate * s;
                fill_interior_node(i, a, b, r_bar, t_dt, omt_dt, grid, ws);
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
#[allow(clippy::too_many_arguments)]
fn fill_interior_node(
    i: usize,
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
    let st = grid.stencils[i - 1];
    if alpha < 0.0 {
        let s = grid.nodes[i];
        let drift = if s > 0.0 { b / s } else { 0.0 };
        let b_inv_hp = drift * st.s_inv_hp;
        alpha = a * st.d2_m;
        beta = a * st.d2_z - b_inv_hp - r_bar;
        gamma = a * st.d2_p + b_inv_hp;
    } else if gamma < 0.0 {
        let s = grid.nodes[i];
        let drift = if s > 0.0 { b / s } else { 0.0 };
        let b_inv_hm = drift * st.s_inv_hm;
        alpha = a * st.d2_m - b_inv_hm;
        beta = a * st.d2_z + b_inv_hm - r_bar;
        gamma = a * st.d2_p;
    }

    ws.lower[i] = -t_dt * alpha;
    ws.diag[i] = 1.0 - t_dt * beta;
    ws.upper[i] = -t_dt * gamma;
    ws.rhs[i] = omt_dt * alpha * ws.v_curr[i - 1]
        + (1.0 + omt_dt * beta) * ws.v_curr[i]
        + omt_dt * gamma * ws.v_curr[i + 1];
}

// ============================================================================
// Flat multi-anchor SpotVsVol sweep
// ============================================================================

/// Flat multi-anchor output target with layout `grid[(anchor_idx * ny + vol_idx) * nx + spot_idx]`.
pub(crate) enum MultiAnchorSweepTarget<'a> {
    PvAndDelta {
        pv_grids: &'a mut [f64],
        delta_grids: &'a mut [f64],
        mask: SnapshotMask,
    },
    BaseMetrics {
        metrics: &'a [RiskMetric],
        out_grids: &'a mut [Vec<f64>],
    },
}

/// Shared parameters for [`accumulate_instrument_vol_sweep_multi_anchor`].
#[derive(Clone, Copy)]
pub(crate) struct MultiAnchorSweepSpec<'a> {
    pub(crate) base_market: PdeMarket<'a>,
    pub(crate) base_lv: &'a LocalVolSurface,
    pub(crate) anchor_lvs: &'a [LocalVolSurface],
    pub(crate) vols: &'a [f64],
    pub(crate) shifted_ivs: &'a [ImpliedVolSurface],
    pub(crate) query_spots: &'a [f64],
    pub(crate) config: PdeConfig,
}

struct MultiAnchorProblemPlan<'a> {
    problem: PdeProblem<'a>,
    scale: f64,
    plan: FrozenPdePlan,
    step_rates: Vec<StepRates>,
    shared_geom: SharedAnchorGeom,
    anchor_y_dupires: Vec<Vec<f64>>,
}

enum MultiAnchorPortfolioTask<'a> {
    SharedJetBatch4 {
        p_idx: usize,
        c_idx: usize,
        a_start: usize,
        a_len: usize,
        dst: &'a mut [f64],
    },
    Simd4 {
        p_idx: usize,
        a_idx: usize,
        c_idx: usize,
        dst: &'a mut [f64],
    },
    Scalar {
        p_idx: usize,
        a_idx: usize,
        iy: usize,
        dst: &'a mut [f64],
    },
}

#[inline]
fn metric_slice(metric: RiskMetric, buf: &PdeSnapshotSet) -> &[f64] {
    match metric {
        RiskMetric::Pv => &buf.pv,
        RiskMetric::Delta => &buf.delta,
        RiskMetric::Gamma => &buf.gamma,
        RiskMetric::Charm => &buf.charm,
        RiskMetric::Theta => &buf.theta,
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => &[],
    }
}

#[inline]
fn write_scaled_metrics_chunk4(
    active_metrics: &[RiskMetric],
    outs: &[PdeSnapshotSet; 4],
    scale: f64,
    nx: usize,
    dst: &mut [f64],
) {
    let lane_stride = nx;
    let metric_stride = 4 * nx;
    for (m_slot, &metric) in active_metrics.iter().enumerate() {
        let m_base = m_slot * metric_stride;
        for (lane, out) in outs.iter().enumerate() {
            let src = metric_slice(metric, out);
            let out_row = &mut dst[m_base + lane * lane_stride..m_base + (lane + 1) * lane_stride];
            for (d, &s) in out_row.iter_mut().zip(&src[..nx]) {
                *d = scale * s;
            }
        }
    }
}

#[inline]
fn write_scaled_metrics_scalar(
    active_metrics: &[RiskMetric],
    out: &PdeSnapshotSet,
    scale: f64,
    nx: usize,
    dst: &mut [f64],
) {
    for (m_slot, &metric) in active_metrics.iter().enumerate() {
        let src = metric_slice(metric, out);
        let out_row = &mut dst[m_slot * nx..(m_slot + 1) * nx];
        for (d, &s) in out_row.iter_mut().zip(&src[..nx]) {
            *d = scale * s;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reduce_multi_anchor_slot(
    dst_grid: &mut [f64],
    m_slot: usize,
    k_active: usize,
    n_probs: usize,
    m_anchors: usize,
    ny: usize,
    nx: usize,
    n_chunks: usize,
    rem_start: usize,
    n_rem: usize,
    shared_jet_layout: bool,
    chunk_buf: &[f64],
    rem_buf: &[f64],
) {
    let chunk_metric_stride = 4 * nx;
    let chunk_anchor_stride = k_active * chunk_metric_stride;
    let rem_row_stride = k_active * nx;

    dst_grid
        .par_chunks_exact_mut(nx)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let a_idx = global_row / ny;
            let iy = global_row % ny;
            if iy < rem_start {
                let c_idx = iy / 4;
                let lane = iy % 4;
                for p_idx in 0..n_probs {
                    let slot_idx = if shared_jet_layout {
                        (p_idx * n_chunks + c_idx) * m_anchors + a_idx
                    } else {
                        (p_idx * m_anchors + a_idx) * n_chunks + c_idx
                    };
                    let src_off =
                        slot_idx * chunk_anchor_stride + m_slot * chunk_metric_stride + lane * nx;
                    let src = &chunk_buf[src_off..src_off + nx];
                    for (d, &s) in dst_row.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            } else {
                let r_idx = iy - rem_start;
                for p_idx in 0..n_probs {
                    let src_off = ((p_idx * m_anchors + a_idx) * n_rem + r_idx) * rem_row_stride
                        + m_slot * nx;
                    let src = &rem_buf[src_off..src_off + nx];
                    for (d, &s) in dst_row.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            }
        });
}

/// Evaluates all live portfolio instruments across ALL `(anchor, vol)` rows in a single flat
/// Rayon sweep. Under `StickyStrike`, shares the L1d-resident SSVI-jet across anchors per
/// `(problem, vol_chunk4)`.
#[allow(clippy::too_many_lines)]
pub(crate) fn accumulate_portfolio_vol_sweep_multi_anchor(
    live_items: &[(&Instrument, f64)],
    spec: MultiAnchorSweepSpec<'_>,
    target: &mut MultiAnchorSweepTarget<'_>,
) -> Result<(), DomainError> {
    let nx = spec.query_spots.len();
    let ny = spec.vols.len();
    let m_anchors = spec.anchor_lvs.len();
    if ny == 0 || m_anchors == 0 || live_items.is_empty() {
        return Ok(());
    }

    let (active_metrics, mask): (Vec<RiskMetric>, SnapshotMask) = match target {
        MultiAnchorSweepTarget::BaseMetrics { metrics, .. } => {
            (metrics.to_vec(), SnapshotMask::for_base_metrics(metrics))
        }
        MultiAnchorSweepTarget::PvAndDelta { mask, .. } => {
            let mut active = Vec::with_capacity(2);
            if mask.has_pv() {
                active.push(RiskMetric::Pv);
            }
            if mask.has_delta() {
                active.push(RiskMetric::Delta);
            }
            (active, *mask)
        }
    };
    let k_active = active_metrics.len();
    if k_active == 0 {
        return Ok(());
    }

    let max_vol = spec
        .vols
        .iter()
        .copied()
        .fold(spec.base_market.vol.ref_vol(), f64::max);
    let base_atm = spec.base_lv.iv_surface().base_atm_vol_raw();
    let max_ref_vol = spec.base_lv.representative_vol() + (max_vol - base_atm).max(0.0);
    let m_max = PdeMarket {
        vol: PdeVol::Flat(max_ref_vol),
        ..spec.base_market
    };

    // Materialize embedded puts for ReverseConvertibles so all PdeProblems share one lifetime.
    let mut rc_puts: Vec<(Instrument, f64)> = Vec::new();
    let mut expanded_specs: Vec<(usize, bool, f64)> = Vec::with_capacity(live_items.len());
    for (li, &(inst, qty)) in live_items.iter().enumerate() {
        match inst {
            Instrument::ReverseConvertible(rc) => {
                rc_puts.push((rc.embedded_put(), -qty * rc.put_ratio()));
                expanded_specs.push((rc_puts.len() - 1, true, 0.0));
            }
            Instrument::Vanilla { .. } | Instrument::Digital { .. } | Instrument::Barrier(_) => {
                expanded_specs.push((li, false, qty));
            }
        }
    }

    let mut raw_problems: Vec<ExpandedProblem<'_>> = Vec::with_capacity(expanded_specs.len() + 2);
    for &(idx, is_rc, qty) in &expanded_specs {
        if is_rc {
            let (ref put_inst, put_qty) = rc_puts[idx];
            expand_instrument_problems(put_inst, put_qty, &mut raw_problems);
        } else {
            expand_instrument_problems(live_items[idx].0, qty, &mut raw_problems);
        }
    }
    if raw_problems.is_empty() {
        return Ok(());
    }

    let snaps = [0.0];
    let plans: Vec<MultiAnchorProblemPlan<'_>> = raw_problems
        .into_par_iter()
        .map(|ep| {
            let plan = build_plan(
                &ep.problem,
                ep.strike,
                m_max,
                spec.query_spots,
                &snaps,
                spec.config,
            )?;
            let step_rates = precompute_step_rates(&plan, spec.base_market);
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            let shared_geom = spec
                .base_lv
                .build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times);
            let anchor_y_dupires: Vec<Vec<f64>> = spec
                .anchor_lvs
                .iter()
                .map(|lv_a| shared_geom.materialize_anchor_y_dupire(lv_a.scenario_spot().value()))
                .collect();
            Ok(MultiAnchorProblemPlan {
                problem: ep.problem,
                scale: ep.scale,
                plan,
                step_rates,
                shared_geom,
                anchor_y_dupires,
            })
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let n_probs = plans.len();
    let n_chunks = ny / 4;
    let rem_start = n_chunks * 4;
    let n_rem = ny - rem_start;

    let use_shared_jet = spec.base_lv.sticky_rule() == VolStickyRule::StickyStrike
        && m_anchors >= 2
        && plans.first().is_some_and(|p| p.shared_geom.eta() != 0.0);

    let chunk_anchor_stride = k_active * 4 * nx;
    let rem_row_stride = k_active * nx;
    let mut chunk_buf = vec![0.0_f64; n_probs * n_chunks * m_anchors * chunk_anchor_stride];
    let mut rem_buf = vec![0.0_f64; n_probs * m_anchors * n_rem * rem_row_stride];
    let mut tasks: Vec<MultiAnchorPortfolioTask<'_>> = Vec::new();

    if use_shared_jet {
        let anchor_batch = if n_probs * n_chunks >= 48 {
            m_anchors
        } else {
            m_anchors.div_ceil(2).max(1)
        };
        let mut rest_chunk = chunk_buf.as_mut_slice();
        for p_idx in 0..n_probs {
            for c_idx in 0..n_chunks {
                let (block, next_rest) = rest_chunk.split_at_mut(m_anchors * chunk_anchor_stride);
                rest_chunk = next_rest;
                let mut block_rest = block;
                let mut a_start = 0;
                while a_start < m_anchors {
                    let a_len = anchor_batch.min(m_anchors - a_start);
                    let (batch_slice, after_batch) =
                        block_rest.split_at_mut(a_len * chunk_anchor_stride);
                    block_rest = after_batch;
                    tasks.push(MultiAnchorPortfolioTask::SharedJetBatch4 {
                        p_idx,
                        c_idx,
                        a_start,
                        a_len,
                        dst: batch_slice,
                    });
                    a_start += a_len;
                }
            }
        }
    } else {
        let mut rest_chunk = chunk_buf.as_mut_slice();
        for p_idx in 0..n_probs {
            for a_idx in 0..m_anchors {
                for c_idx in 0..n_chunks {
                    let (slot, next_rest) = rest_chunk.split_at_mut(chunk_anchor_stride);
                    rest_chunk = next_rest;
                    tasks.push(MultiAnchorPortfolioTask::Simd4 {
                        p_idx,
                        a_idx,
                        c_idx,
                        dst: slot,
                    });
                }
            }
        }
    }

    if n_rem > 0 {
        let mut rest_rem = rem_buf.as_mut_slice();
        for p_idx in 0..n_probs {
            for a_idx in 0..m_anchors {
                for r_idx in 0..n_rem {
                    let (slot, next_rest) = rest_rem.split_at_mut(rem_row_stride);
                    rest_rem = next_rest;
                    tasks.push(MultiAnchorPortfolioTask::Scalar {
                        p_idx,
                        a_idx,
                        iy: rem_start + r_idx,
                        dst: slot,
                    });
                }
            }
        }
    }

    let simd_level = fearless_simd::Level::new();
    let y_dup_refs_per_prob: Vec<Vec<&[f64]>> = plans
        .iter()
        .map(|p| p.anchor_y_dupires.iter().map(Vec::as_slice).collect())
        .collect();

    tasks.into_par_iter().try_for_each_init(
        || {
            (
                StickyStrikeAnchorWorkspaceX4::default(),
                Vec::<[PdeSnapshotSet; 4]>::new(),
                PdeSnapshotSet::zeros(nx, 1),
            )
        },
        |(ws_anchor, outs_vec, scalar_buf), task| {
            let ivs = spec.shifted_ivs;
            match task {
                MultiAnchorPortfolioTask::SharedJetBatch4 {
                    p_idx,
                    c_idx,
                    a_start,
                    a_len,
                    dst,
                } => {
                    let pp = &plans[p_idx];
                    let vol_base = c_idx * 4;
                    let iv_refs = [
                        &ivs[vol_base],
                        &ivs[vol_base + 1],
                        &ivs[vol_base + 2],
                        &ivs[vol_base + 3],
                    ];
                    if outs_vec.len() < a_len {
                        outs_vec.resize_with(a_len, || {
                            std::array::from_fn(|_| PdeSnapshotSet::zeros(nx, 1))
                        });
                    }
                    let a_end = a_start + a_len;
                    solve_problem_sticky_strike_anchors_x4_dispatched(
                        simd_level,
                        &pp.problem,
                        &pp.plan,
                        spec.base_market,
                        &pp.step_rates,
                        &pp.shared_geom,
                        &y_dup_refs_per_prob[p_idx][a_start..a_end],
                        &spec.anchor_lvs[a_start..a_end],
                        iv_refs,
                        spec.query_spots,
                        &snaps,
                        mask,
                        ws_anchor,
                        &mut outs_vec[..a_len],
                    )?;
                    for (local_a, dst_a) in dst.chunks_exact_mut(chunk_anchor_stride).enumerate() {
                        write_scaled_metrics_chunk4(
                            &active_metrics,
                            &outs_vec[local_a],
                            pp.scale,
                            nx,
                            dst_a,
                        );
                    }
                    Ok(())
                }
                MultiAnchorPortfolioTask::Simd4 {
                    p_idx,
                    a_idx,
                    c_idx,
                    dst,
                } => {
                    let pp = &plans[p_idx];
                    let vol_base = c_idx * 4;
                    let vol_src = StepVolSourceX4::MaterializedAnchor {
                        geom: &pp.shared_geom,
                        y_dupire: &pp.anchor_y_dupires[a_idx],
                        ivs: [
                            &ivs[vol_base],
                            &ivs[vol_base + 1],
                            &ivs[vol_base + 2],
                            &ivs[vol_base + 3],
                        ],
                        base: &spec.anchor_lvs[a_idx],
                    };
                    if outs_vec.is_empty() {
                        outs_vec.push(std::array::from_fn(|_| PdeSnapshotSet::zeros(nx, 1)));
                    }
                    solve_problem_x4_dispatched(
                        simd_level,
                        &pp.problem,
                        &pp.plan,
                        spec.base_market,
                        &pp.step_rates,
                        vol_src,
                        spec.query_spots,
                        &snaps,
                        mask,
                        &mut ws_anchor.base,
                        &mut outs_vec[0],
                    )?;
                    write_scaled_metrics_chunk4(&active_metrics, &outs_vec[0], pp.scale, nx, dst);
                    Ok(())
                }
                MultiAnchorPortfolioTask::Scalar {
                    p_idx,
                    a_idx,
                    iy,
                    dst,
                } => {
                    let pp = &plans[p_idx];
                    let overrides = SolveOverrides {
                        step_rates: Some(&pp.step_rates),
                        lv_cached: Some(CachedLocalVol {
                            source: CachedLocalSource::MaterializedAnchor {
                                geom: &pp.shared_geom,
                                y_dupire: &pp.anchor_y_dupires[a_idx],
                            },
                            iv: &ivs[iy],
                            base: &spec.anchor_lvs[a_idx],
                        }),
                        mask,
                    };
                    solve_problem_with_plan_core(
                        &pp.problem,
                        &pp.plan,
                        spec.base_market,
                        spec.query_spots,
                        &snaps,
                        overrides,
                        &mut ws_anchor.base.scalar,
                        scalar_buf,
                    )?;
                    write_scaled_metrics_scalar(&active_metrics, scalar_buf, pp.scale, nx, dst);
                    Ok(())
                }
            }
        },
    )?;

    match target {
        MultiAnchorSweepTarget::PvAndDelta {
            pv_grids,
            delta_grids,
            ..
        } => {
            for (m_slot, &metric) in active_metrics.iter().enumerate() {
                let dst_grid: &mut [f64] = match metric {
                    RiskMetric::Pv => pv_grids,
                    RiskMetric::Delta => delta_grids,
                    RiskMetric::Gamma
                    | RiskMetric::Vega
                    | RiskMetric::Vanna
                    | RiskMetric::Volga
                    | RiskMetric::Charm
                    | RiskMetric::Theta => continue,
                };
                reduce_multi_anchor_slot(
                    dst_grid,
                    m_slot,
                    k_active,
                    n_probs,
                    m_anchors,
                    ny,
                    nx,
                    n_chunks,
                    rem_start,
                    n_rem,
                    use_shared_jet,
                    &chunk_buf,
                    &rem_buf,
                );
            }
        }
        MultiAnchorSweepTarget::BaseMetrics { out_grids, .. } => {
            for (m_slot, out_grid) in out_grids.iter_mut().enumerate() {
                reduce_multi_anchor_slot(
                    out_grid,
                    m_slot,
                    k_active,
                    n_probs,
                    m_anchors,
                    ny,
                    nx,
                    n_chunks,
                    rem_start,
                    n_rem,
                    use_shared_jet,
                    &chunk_buf,
                    &rem_buf,
                );
            }
        }
    }

    Ok(())
}

// ============================================================================
// Flat multi-anchor SpotVsTime sweep
// ============================================================================

struct ExpandedProblem<'a> {
    problem: PdeProblem<'a>,
    strike: f64,
    scale: f64,
}

fn expand_instrument_problems<'a>(
    inst: &'a Instrument,
    qty: f64,
    out: &mut Vec<ExpandedProblem<'a>>,
) {
    match inst {
        Instrument::Vanilla {
            option_type,
            strike,
            maturity,
        } => {
            out.push(ExpandedProblem {
                problem: plain_problem(
                    TerminalPayoff::Vanilla(*option_type, strike.value()),
                    maturity.years(),
                ),
                strike: strike.value(),
                scale: qty,
            });
        }
        Instrument::Digital {
            option_type,
            strike,
            maturity,
        } => {
            out.push(ExpandedProblem {
                problem: plain_problem(
                    TerminalPayoff::Digital(*option_type, strike.value()),
                    maturity.years(),
                ),
                strike: strike.value(),
                scale: qty,
            });
        }
        Instrument::Barrier(bar) => {
            let k = bar.strike().value();
            match barrier_problems(bar) {
                BarrierProblems::KnockOut(problem) => {
                    out.push(ExpandedProblem {
                        problem,
                        strike: k,
                        scale: qty,
                    });
                }
                BarrierProblems::KnockIn { vanilla, out_adj } => {
                    out.push(ExpandedProblem {
                        problem: vanilla,
                        strike: k,
                        scale: qty,
                    });
                    out.push(ExpandedProblem {
                        problem: out_adj,
                        strike: k,
                        scale: -qty,
                    });
                }
            }
        }
        Instrument::ReverseConvertible(_) => {
            // Callers pre-expand ReverseConvertible into its embedded put plus deterministic bond.
        }
    }
}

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

/// Evaluates all live option problems across `(anchor_lvs, times)` in a single flat Rayon pass,
/// returning `per_anchor[anchor_idx][metric_slot][iy * nx + ix]`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn solve_time_surface_sticky_anchors(
    positions: &[crate::instrument::Position],
    base_market: PdeMarket<'_>,
    base_lv: &LocalVolSurface,
    anchor_lvs: &[LocalVolSurface],
    spots: &[f64],
    times: &[f64],
    metrics: &[RiskMetric],
    config: PdeConfig,
) -> Result<Vec<Vec<Vec<f64>>>, DomainError> {
    let nx = spots.len();
    let ny = times.len();
    let total_cells = nx * ny;
    let m_count = anchor_lvs.len();

    let need_vol_fd = metrics
        .iter()
        .any(|m| matches!(m, RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga));
    let need_volga = metrics.contains(&RiskMetric::Volga);
    let mask = if need_vol_fd {
        SnapshotMask::for_vol_fd_metrics(metrics)
    } else {
        SnapshotMask::for_base_metrics(metrics)
    };

    let base_atm = base_lv.iv_surface().base_atm_vol_raw();
    let dvol = effective_vol_bump(base_atm);
    let iv_dn = base_lv
        .iv_surface()
        .with_parallel_vol_shift_floored(-dvol, VOL_BUMP_FLOOR);
    let iv_up = base_lv
        .iv_surface()
        .with_parallel_vol_shift_floored(dvol, VOL_BUMP_FLOOR);
    let ref_vol = base_lv.representative_vol();
    let plan_market = PdeMarket {
        vol: PdeVol::Flat(if need_vol_fd { ref_vol + dvol } else { ref_vol }),
        ..base_market
    };

    // Materialize embedded puts for ReverseConvertibles so all PdeProblems share one lifetime.
    let mut rc_puts: Vec<(Instrument, f64)> = Vec::new();
    let mut expanded_specs: Vec<(usize, bool, f64)> = Vec::new();
    for (pi, pos) in positions.iter().enumerate() {
        match pos.instrument() {
            Instrument::ReverseConvertible(rc) => {
                rc_puts.push((rc.embedded_put(), -pos.quantity() * rc.put_ratio()));
                expanded_specs.push((rc_puts.len() - 1, true, 0.0));
            }
            Instrument::Vanilla { .. } | Instrument::Digital { .. } | Instrument::Barrier(_) => {
                expanded_specs.push((pi, false, pos.quantity()));
            }
        }
    }

    let mut raw_problems: Vec<ExpandedProblem<'_>> = Vec::with_capacity(positions.len() + 2);
    for &(idx, is_rc, qty) in &expanded_specs {
        if is_rc {
            let (ref put_inst, put_qty) = rc_puts[idx];
            expand_instrument_problems(put_inst, put_qty, &mut raw_problems);
        } else {
            expand_instrument_problems(positions[idx].instrument(), qty, &mut raw_problems);
        }
    }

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
            config,
        )?;
        let step_rates = precompute_step_rates(&plan, base_market);
        let step_mid_times: Vec<f64> = plan
            .time_grid
            .steps
            .iter()
            .map(|s| f64::midpoint(s.t_low, s.t_high))
            .collect();
        let shared_geom = base_lv.build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times);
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
                let lv_a = &anchor_lvs[a_idx];
                let iv_ref = if need_vol_fd {
                    match b_idx {
                        0 => &iv_dn,
                        1 => &iv_up,
                        _ => base_lv.iv_surface(),
                    }
                } else {
                    base_lv.iv_surface()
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
                    base_market,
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
    let mut rc_puts: Vec<(Instrument, f64)> = Vec::new();
    let mut live_refs: Vec<(usize, bool, f64)> = Vec::with_capacity(items.len());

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
            rc_puts.push((rc.embedded_put(), -qty * rc.put_ratio()));
            live_refs.push((rc_puts.len() - 1, true, 0.0));
        } else {
            live_refs.push((idx, false, *qty));
        }
    }

    if live_refs.is_empty() {
        return Ok(total);
    }

    let mut raw_problems: Vec<ExpandedProblem<'_>> = Vec::with_capacity(live_refs.len() + 2);
    for &(idx, is_rc, qty) in &live_refs {
        if is_rc {
            let (ref put_inst, put_qty) = rc_puts[idx];
            expand_instrument_problems(put_inst, put_qty, &mut raw_problems);
        } else {
            expand_instrument_problems(&items[idx].0, qty, &mut raw_problems);
        }
    }

    let base_atm = market.vol.base_atm_vol();
    let dvol = effective_vol_bump(base_atm);
    let spots = [spot];
    let snaps = [0.0];

    let (need_chain_rule, ds, anchor_lvs) = if let Some(lv_surf) = lv
        && lv_surf.sticky_rule() != crate::vol::local_vol::VolStickyRule::StickyLocalVol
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

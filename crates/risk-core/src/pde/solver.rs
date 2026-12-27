//! Core 1D Crank-Nicolson finite-difference PDE solver with Rannacher damping,
//! non-uniform `sinh`-stretched grids, exact cell-averaging, PCHIP discrete dividend jumps,
//! and continuous/discrete barrier support.
//!
//! Solves the 1D Black-Scholes backward PDE:
//! ```text
//! dV/dt + 0.5 * sigma^2 * S^2 * d^2V/dS^2 + (r(t) - q(t)) * S * dV/dS - r(t) * V = 0
//! ```

use crate::{
    DomainError,
    instrument::{
        BarrierMonitoring, BarrierOption, Instrument, OptionType, RebateTiming, ReverseConvertible,
    },
    market::{CashDividend, YieldCurve},
    pde::{
        grid::{SpatialGrid, TimeDiscretization, TimeGrid},
        tridiag::{ThomasWorkspace, pchip_eval, pchip_slopes, solve_tridiagonal},
    },
    types::TailThreshold,
};

const TIME_TOL: f64 = 1e-12;
const DEFAULT_VOL_BUMP: f64 = 5e-4;

/// Left-tail convention when mapping `V(S, t_i^-) = V(S_post, t_i^+)` across a discrete
/// cash dividend `D_i` so spots never become negative.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DividendPolicy {
    /// Pure cash dividend floored at zero: `S_post = max(S - D_i, 0)`.
    #[default]
    FlooredCash,
    /// Cash dividend `D_i` for `S >= threshold * D_i`, smoothly switching to
    /// proportional dividend `S * (1 - 1 / threshold)` in the left tail.
    ///
    /// Continuous at `S = threshold * D_i` and strictly positive for all `S > 0`.
    ProportionalTail(TailThreshold),
}

impl DividendPolicy {
    /// Creates a validated [`DividendPolicy::ProportionalTail`] requiring `threshold_multiple > 1.0`.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] or [`DomainError::OutOfRange`] if invalid.
    pub fn proportional_tail(threshold_multiple: f64) -> Result<Self, DomainError> {
        TailThreshold::new(threshold_multiple).map(Self::ProportionalTail)
    }

    /// Standard 2x proportional-tail convention (`S < 2 * D_i`).
    #[must_use]
    pub const fn proportional_tail_default() -> Self {
        Self::ProportionalTail(TailThreshold::TWO)
    }

    /// Maps a pre-dividend spot `spot` to its post-dividend spot `S_post >= 0`.
    #[inline]
    pub fn post_dividend_spot(self, spot: f64, div_amount: f64) -> f64 {
        if div_amount <= 0.0 {
            return spot;
        }
        match self {
            Self::FlooredCash => (spot - div_amount).max(0.0),
            Self::ProportionalTail(threshold_multiple) => {
                let mult = threshold_multiple.value();
                let threshold = mult * div_amount;
                if spot >= threshold {
                    spot - div_amount
                } else {
                    (spot * (1.0 - 1.0 / mult)).max(0.0)
                }
            }
        }
    }

    /// Short human-readable label for UI.
    pub const fn label(self) -> &'static str {
        match self {
            Self::FlooredCash => "Floored Cash",
            Self::ProportionalTail(_) => "Proportional Tail",
        }
    }
}

/// Numerical discretization configuration for the 1D PDE solver.
///
/// All grid/stepping invariants are enforced at construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdeConfig {
    space_steps: usize,
    time_steps_per_year: usize,
    min_time_steps: usize,
    rannacher_half_steps: usize,
    stretch_factor: f64,
    dividend_policy: DividendPolicy,
}

impl Default for PdeConfig {
    fn default() -> Self {
        Self::interactive()
    }
}

impl PdeConfig {
    /// Fast configuration balanced for real-time 3D visualization in `risk-viz`.
    #[must_use]
    pub const fn interactive() -> Self {
        Self {
            space_steps: 120,
            time_steps_per_year: 60,
            min_time_steps: 24,
            rannacher_half_steps: 4,
            stretch_factor: 0.15,
            dividend_policy: DividendPolicy::FlooredCash,
        }
    }

    /// High-accuracy configuration for verification, pricing reports, and deep inspection.
    #[must_use]
    pub const fn accurate() -> Self {
        Self {
            space_steps: 240,
            time_steps_per_year: 120,
            min_time_steps: 48,
            rannacher_half_steps: 4,
            stretch_factor: 0.15,
            dividend_policy: DividendPolicy::FlooredCash,
        }
    }

    /// Creates a validated custom PDE configuration.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidGrid`] if any parameter is out of range.
    pub fn new(
        space_steps: usize,
        time_steps_per_year: usize,
        min_time_steps: usize,
        rannacher_half_steps: usize,
        stretch_factor: f64,
        dividend_policy: DividendPolicy,
    ) -> Result<Self, DomainError> {
        if space_steps < 5 {
            return Err(DomainError::InvalidGrid {
                reason: "space_steps must be at least 5",
            });
        }
        if time_steps_per_year == 0 || min_time_steps == 0 {
            return Err(DomainError::InvalidGrid {
                reason: "time_steps_per_year and min_time_steps must be >= 1",
            });
        }
        if !stretch_factor.is_finite() || stretch_factor <= 0.0 {
            return Err(DomainError::InvalidGrid {
                reason: "stretch_factor must be finite and > 0",
            });
        }
        Ok(Self {
            space_steps,
            time_steps_per_year,
            min_time_steps,
            rannacher_half_steps,
            stretch_factor,
            dividend_policy,
        })
    }

    /// Returns a copy with the requested [`DividendPolicy`].
    #[must_use]
    pub const fn with_dividend_policy(mut self, dividend_policy: DividendPolicy) -> Self {
        self.dividend_policy = dividend_policy;
        self
    }

    #[inline]
    pub const fn space_steps(self) -> usize {
        self.space_steps
    }

    #[inline]
    pub const fn time_steps_per_year(self) -> usize {
        self.time_steps_per_year
    }

    #[inline]
    pub const fn min_time_steps(self) -> usize {
        self.min_time_steps
    }

    #[inline]
    pub const fn rannacher_half_steps(self) -> usize {
        self.rannacher_half_steps
    }

    #[inline]
    pub const fn stretch_factor(self) -> f64 {
        self.stretch_factor
    }

    #[inline]
    pub const fn dividend_policy(self) -> DividendPolicy {
        self.dividend_policy
    }
}

/// Reusable scratch buffers for zero-allocation PDE solves.
#[derive(Debug, Clone, Default)]
pub struct PdeWorkspace {
    v_curr: Vec<f64>,
    v_next: Vec<f64>,
    rhs: Vec<f64>,
    lower: Vec<f64>,
    diag: Vec<f64>,
    upper: Vec<f64>,
    delta_curr: Vec<f64>,
    delta_prev: Vec<f64>,
    gamma_curr: Vec<f64>,
    slopes: Vec<f64>,
    thomas: ThomasWorkspace,
    scratch_sub: PdeSnapshotSet,
}

impl PdeWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_len(&mut self, n: usize) {
        if self.v_curr.len() < n {
            self.v_curr.resize(n, 0.0);
            self.v_next.resize(n, 0.0);
            self.rhs.resize(n, 0.0);
            self.lower.resize(n, 0.0);
            self.diag.resize(n, 0.0);
            self.upper.resize(n, 0.0);
            self.delta_curr.resize(n, 0.0);
            self.delta_prev.resize(n, 0.0);
            self.gamma_curr.resize(n, 0.0);
            self.slopes.resize(n, 0.0);
        }
    }
}

/// Slice outputs produced by a single PDE backward pass at requested `(spot, time)` snapshots.
///
/// Layout: `pv[snap_idx * n_spots + spot_idx]` (and likewise for `delta`, `gamma`, `theta`, `charm`).
#[derive(Debug, Clone, Default)]
pub(crate) struct PdeSnapshotSet {
    pub(crate) n_spots: usize,
    pub(crate) n_snaps: usize,
    pub(crate) pv: Vec<f64>,
    pub(crate) delta: Vec<f64>,
    pub(crate) gamma: Vec<f64>,
    pub(crate) theta: Vec<f64>,
    pub(crate) charm: Vec<f64>,
}

impl PdeSnapshotSet {
    pub(crate) fn zeros(n_spots: usize, n_snaps: usize) -> Self {
        let total = n_spots * n_snaps;
        Self {
            n_spots,
            n_snaps,
            pv: vec![0.0; total],
            delta: vec![0.0; total],
            gamma: vec![0.0; total],
            theta: vec![0.0; total],
            charm: vec![0.0; total],
        }
    }

    pub(crate) fn ensure_zeroed(&mut self, n_spots: usize, n_snaps: usize) {
        let total = n_spots * n_snaps;
        self.n_spots = n_spots;
        self.n_snaps = n_snaps;
        if self.pv.len() == total {
            self.zero_out();
        } else {
            self.pv.resize(total, 0.0);
            self.delta.resize(total, 0.0);
            self.gamma.resize(total, 0.0);
            self.theta.resize(total, 0.0);
            self.charm.resize(total, 0.0);
            self.zero_out();
        }
    }

    pub(crate) fn zero_out(&mut self) {
        self.pv.fill(0.0);
        self.delta.fill(0.0);
        self.gamma.fill(0.0);
        self.theta.fill(0.0);
        self.charm.fill(0.0);
    }

    pub(crate) fn add_scaled(&mut self, other: &Self, scale: f64) {
        debug_assert_eq!(self.pv.len(), other.pv.len());
        for i in 0..self.pv.len() {
            self.pv[i] += scale * other.pv[i];
            self.delta[i] += scale * other.delta[i];
            self.gamma[i] += scale * other.gamma[i];
            self.theta[i] += scale * other.theta[i];
            self.charm[i] += scale * other.charm[i];
        }
    }
}

/// Borrowed market inputs for internal PDE kernels (already shifted to `t = 0` or absolute).
#[derive(Clone, Copy)]
pub(crate) struct PdeMarket<'a> {
    pub(crate) vol: f64,
    pub(crate) discount_curve: &'a YieldCurve,
    pub(crate) borrow_curve: &'a YieldCurve,
    /// Validated strictly increasing discrete cash dividends.
    pub(crate) dividends: &'a [CashDividend],
    pub(crate) dividend_policy: DividendPolicy,
}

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

#[derive(Clone, Copy)]
struct VolSweepCtx<'a> {
    base_market: PdeMarket<'a>,
    m_max: PdeMarket<'a>,
    vols: &'a [f64],
    query_spots: &'a [f64],
    config: PdeConfig,
}

/// Evaluates an [`Instrument`] across multiple volatilities on a single **frozen** spatial and
/// temporal grid sized at `max_vol`, eliminating moving-grid discretization noise when taking
/// finite differences across adjacent volatility rows (`Vega`, `Vanna`, `Volga`).
///
/// Accumulates `+= qty * val` into flat row-major buffers `pv_grid` and `delta_grid`
/// (`[row_idx * n_spots + spot_idx]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_instrument_vol_sweep_frozen(
    instrument: &Instrument,
    base_market: PdeMarket<'_>,
    vols: &[f64],
    query_spots: &[f64],
    config: PdeConfig,
    qty: f64,
    ws: &mut PdeWorkspace,
    pv_grid: &mut [f64],
    delta_grid: &mut [f64],
) -> Result<(), DomainError> {
    let nx = query_spots.len();
    debug_assert_eq!(vols.len() * nx, pv_grid.len());
    debug_assert_eq!(vols.len() * nx, delta_grid.len());
    if vols.is_empty() {
        return Ok(());
    }
    let sweep = VolSweepCtx {
        base_market,
        m_max: PdeMarket {
            vol: vols.iter().copied().fold(base_market.vol, f64::max),
            ..base_market
        },
        vols,
        query_spots,
        config,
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
            sweep_single_problem_frozen(
                &problem,
                strike.value(),
                sweep,
                qty,
                ws,
                pv_grid,
                delta_grid,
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
            sweep_single_problem_frozen(
                &problem,
                strike.value(),
                sweep,
                qty,
                ws,
                pv_grid,
                delta_grid,
            )
        }
        Instrument::Barrier(bar) => {
            let k = bar.strike().value();
            match barrier_problems(bar) {
                BarrierProblems::KnockOut(problem) => {
                    sweep_single_problem_frozen(&problem, k, sweep, qty, ws, pv_grid, delta_grid)
                }
                BarrierProblems::KnockIn { vanilla, out_adj } => {
                    sweep_single_problem_frozen(&vanilla, k, sweep, qty, ws, pv_grid, delta_grid)?;
                    sweep_single_problem_frozen(&out_adj, k, sweep, -qty, ws, pv_grid, delta_grid)
                }
            }
        }
        Instrument::ReverseConvertible(rc) => {
            let embedded = rc.embedded_put();
            accumulate_instrument_vol_sweep_frozen(
                &embedded,
                base_market,
                vols,
                query_spots,
                config,
                -qty * rc.put_ratio(),
                ws,
                pv_grid,
                delta_grid,
            )
        }
    }
}

fn sweep_single_problem_frozen(
    problem: &PdeProblem<'_>,
    strike: f64,
    sweep: VolSweepCtx<'_>,
    scale: f64,
    ws: &mut PdeWorkspace,
    pv_grid: &mut [f64],
    delta_grid: &mut [f64],
) -> Result<(), DomainError> {
    let snaps = [0.0];
    let nx = sweep.query_spots.len();
    let plan = build_plan(
        problem,
        strike,
        sweep.m_max,
        sweep.query_spots,
        &snaps,
        sweep.config,
    )?;
    let mut buf = std::mem::take(&mut ws.scratch_sub);
    buf.ensure_zeroed(nx, 1);
    let res = (|| {
        for (row_idx, &sigma) in sweep.vols.iter().enumerate() {
            let m = PdeMarket {
                vol: sigma,
                ..sweep.base_market
            };
            solve_problem_with_plan(problem, &plan, m, sweep.query_spots, &snaps, ws, &mut buf)?;
            let row = row_idx * nx;
            for ix in 0..nx {
                pv_grid[row + ix] += scale * buf.pv[ix];
                delta_grid[row + ix] += scale * buf.delta[ix];
            }
        }
        Ok(())
    })();
    ws.scratch_sub = buf;
    res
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

#[allow(clippy::too_many_arguments)]
fn solve_frozen_single_problem(
    problem: &PdeProblem<'_>,
    strike: f64,
    market: PdeMarket<'_>,
    m_dn: PdeMarket<'_>,
    m_up: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    need_volga: bool,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let plan = build_plan(problem, strike, m_up, query_spots, snapshot_times, config)?;
    let mut out_dn = PdeSnapshotSet::zeros(query_spots.len(), snapshot_times.len());
    let mut out_up = PdeSnapshotSet::zeros(query_spots.len(), snapshot_times.len());
    solve_problem_with_plan(
        problem,
        &plan,
        m_dn,
        query_spots,
        snapshot_times,
        ws,
        &mut out_dn,
    )?;
    solve_problem_with_plan(
        problem,
        &plan,
        m_up,
        query_spots,
        snapshot_times,
        ws,
        &mut out_up,
    )?;
    let out_mid = if need_volga {
        let mut mid = PdeSnapshotSet::zeros(query_spots.len(), snapshot_times.len());
        solve_problem_with_plan(
            problem,
            &plan,
            market,
            query_spots,
            snapshot_times,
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
    let dvol = effective_vol_bump(market.vol);
    let m_up = PdeMarket {
        vol: market.vol + dvol,
        ..market
    };
    let m_dn = PdeMarket {
        vol: market.vol - dvol,
        ..market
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
            solve_frozen_single_problem(
                &problem,
                strike.value(),
                market,
                m_dn,
                m_up,
                query_spots,
                snapshot_times,
                config,
                need_volga,
                ws,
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
            solve_frozen_single_problem(
                &problem,
                strike.value(),
                market,
                m_dn,
                m_up,
                query_spots,
                snapshot_times,
                config,
                need_volga,
                ws,
            )
        }
        Instrument::Barrier(bar) => solve_barrier_frozen(
            bar,
            market,
            m_dn,
            m_up,
            query_spots,
            snapshot_times,
            config,
            need_volga,
            ws,
        ),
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

#[allow(clippy::too_many_arguments)]
fn solve_barrier_frozen(
    bar: &BarrierOption,
    market: PdeMarket<'_>,
    m_dn: PdeMarket<'_>,
    m_up: PdeMarket<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    config: PdeConfig,
    need_volga: bool,
    ws: &mut PdeWorkspace,
) -> Result<(PdeSnapshotSet, PdeSnapshotSet, Option<PdeSnapshotSet>), DomainError> {
    let k = bar.strike().value();
    match barrier_problems(bar) {
        BarrierProblems::KnockOut(problem) => solve_frozen_single_problem(
            &problem,
            k,
            market,
            m_dn,
            m_up,
            query_spots,
            snapshot_times,
            config,
            need_volga,
            ws,
        ),
        BarrierProblems::KnockIn { vanilla, out_adj } => {
            let (mut out_dn, mut out_up, mut out_mid) = solve_frozen_single_problem(
                &vanilla,
                k,
                market,
                m_dn,
                m_up,
                query_spots,
                snapshot_times,
                config,
                need_volga,
                ws,
            )?;
            let (o_dn, o_up, o_mid) = solve_frozen_single_problem(
                &out_adj,
                k,
                market,
                m_dn,
                m_up,
                query_spots,
                snapshot_times,
                config,
                need_volga,
                ws,
            )?;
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
    let vol_sqrt_t = market.vol * mat.sqrt();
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
        config.stretch_factor,
        config.space_steps + 1,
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
            steps_per_year: config.time_steps_per_year,
            min_steps: config.min_time_steps,
            rannacher_half_steps: config.rannacher_half_steps,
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

    ws.ensure_len(n);
    initialize_terminal_state(problem, grid, tg, market, query_spots, ws, out);

    let mut has_prev = false;
    let mut t_prev = problem.maturity;
    let sigma_sq = market.vol * market.vol;

    for step in &tg.steps {
        let dt = step.t_high - step.t_low;
        if dt <= 0.0 {
            continue;
        }
        assemble_tridiag_step(
            problem,
            grid,
            market,
            step.t_low,
            step.t_high,
            step.theta,
            sigma_sq,
            ws,
        );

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
                        knot.time,
                        prev_time,
                        query_spots,
                        snap_idx,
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

fn initialize_terminal_state(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    tg: &TimeGrid,
    market: PdeMarket<'_>,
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
                problem.maturity,
                None,
                query_spots,
                snap_idx,
                ws,
                out,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_tridiag_step(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    t_low: f64,
    t_high: f64,
    theta: f64,
    sigma_sq: f64,
    ws: &mut PdeWorkspace,
) {
    let n = grid.len();
    let dt = t_high - t_low;
    let one_minus_theta = 1.0 - theta;
    let r_bar = (market.discount_curve.integral_raw(t_high)
        - market.discount_curve.integral_raw(t_low))
        / dt;
    let q_bar =
        (market.borrow_curve.integral_raw(t_high) - market.borrow_curve.integral_raw(t_low)) / dt;
    let drift_rate = r_bar - q_bar;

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
    for i in 1..n - 1 {
        let s = grid.nodes[i];
        let a = 0.5 * sigma_sq * s * s;
        let b = drift_rate * s;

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

#[allow(clippy::too_many_arguments)]
fn record_snapshot(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    t_snap: f64,
    prev_time: Option<f64>,
    query_spots: &[f64],
    snap_idx: usize,
    ws: &mut PdeWorkspace,
    out: &mut PdeSnapshotSet,
) {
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

    let r = market.discount_curve.forward_rate_raw(t_snap);
    let q = market.borrow_curve.forward_rate_raw(t_snap);
    let drift_rate = r - q;
    let sigma_sq = market.vol * market.vol;

    for (ix, &s) in query_spots.iter().enumerate() {
        if let Some(bar) = problem.barrier
            && bar.is_continuous
            && bar.is_knocked(s)
        {
            out.pv[row + ix] = bar.rebate_pv(t_snap, problem.maturity, market.discount_curve);
            out.theta[row + ix] = bar.rebate_theta(t_snap, problem.maturity, market.discount_curve);
            continue;
        }

        let pv = pchip_eval(&grid.nodes[..n], &ws.v_curr[..n], &ws.slopes[..n], s);
        let delta = grid.interp_linear(&ws.delta_curr[..n], s);
        let gamma = grid.interp_linear(&ws.gamma_curr[..n], s);
        // PDE identity: dV/dt = r * V - (r - q) * S * Delta - 0.5 * sigma^2 * S^2 * Gamma
        let theta = r * pv - drift_rate * s * delta - 0.5 * sigma_sq * s * s * gamma;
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

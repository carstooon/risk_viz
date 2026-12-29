//! Configuration, dividend policy, reusable scratch workspace, and snapshot containers
//! for the 1D finite-difference PDE engine.

use crate::{
    DomainError,
    market::{CashDividend, YieldCurve},
    pde::tridiag::ThomasWorkspace,
    portfolio::RiskMetric,
    types::TailThreshold,
    vol::local_vol::{LocalVolConfig, LocalVolSurface, VolStickyRule},
};

/// Bitmask selecting which snapshot quantities `record_snapshot` and `solve_problem_with_plan_core`
/// actually need to compute and store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SnapshotMask(u8);

impl SnapshotMask {
    pub(crate) const PV: Self = Self(1 << 0);
    pub(crate) const DELTA: Self = Self(1 << 1);
    pub(crate) const GAMMA: Self = Self(1 << 2);
    pub(crate) const THETA: Self = Self(1 << 3);
    pub(crate) const CHARM: Self = Self(1 << 4);
    pub(crate) const ALL: Self = Self(0b1_1111);

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(crate) const fn has_pv(self) -> bool {
        (self.0 & Self::PV.0) != 0
    }

    #[inline]
    pub(crate) const fn has_delta(self) -> bool {
        (self.0 & Self::DELTA.0) != 0
    }

    #[inline]
    pub(crate) const fn has_gamma(self) -> bool {
        (self.0 & Self::GAMMA.0) != 0
    }

    #[inline]
    pub(crate) const fn has_theta(self) -> bool {
        (self.0 & Self::THETA.0) != 0
    }

    #[inline]
    pub(crate) const fn has_charm(self) -> bool {
        (self.0 & Self::CHARM.0) != 0
    }

    pub(crate) fn for_base_metrics(metrics: &[RiskMetric]) -> Self {
        let mut mask = Self(0);
        for &m in metrics {
            match m {
                RiskMetric::Pv => mask = mask.union(Self::PV),
                RiskMetric::Delta => mask = mask.union(Self::DELTA),
                RiskMetric::Gamma => mask = mask.union(Self::GAMMA),
                RiskMetric::Theta => mask = mask.union(Self::THETA),
                RiskMetric::Charm => mask = mask.union(Self::CHARM),
                RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => {}
            }
        }
        mask
    }

    pub(crate) fn for_vol_fd_metrics(metrics: &[RiskMetric]) -> Self {
        let mut mask = Self(0);
        for &m in metrics {
            match m {
                RiskMetric::Vega | RiskMetric::Volga => mask = mask.union(Self::PV),
                RiskMetric::Vanna => mask = mask.union(Self::DELTA),
                RiskMetric::Pv
                | RiskMetric::Delta
                | RiskMetric::Gamma
                | RiskMetric::Charm
                | RiskMetric::Theta => {}
            }
        }
        mask
    }
}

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
    sticky_rule: VolStickyRule,
    local_vol_config: LocalVolConfig,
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
            sticky_rule: VolStickyRule::StickyStrike,
            local_vol_config: LocalVolConfig::DEFAULT,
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
            sticky_rule: VolStickyRule::StickyStrike,
            local_vol_config: LocalVolConfig::DEFAULT,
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
            sticky_rule: VolStickyRule::StickyStrike,
            local_vol_config: LocalVolConfig::DEFAULT,
        })
    }

    /// Returns a copy with the requested [`DividendPolicy`].
    #[must_use]
    pub const fn with_dividend_policy(mut self, dividend_policy: DividendPolicy) -> Self {
        self.dividend_policy = dividend_policy;
        self
    }

    /// Returns a copy with the requested [`VolStickyRule`].
    #[must_use]
    pub const fn with_sticky_rule(mut self, sticky_rule: VolStickyRule) -> Self {
        self.sticky_rule = sticky_rule;
        self
    }

    /// Returns a copy with the requested [`LocalVolConfig`].
    #[must_use]
    pub const fn with_local_vol_config(mut self, local_vol_config: LocalVolConfig) -> Self {
        self.local_vol_config = local_vol_config;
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

    #[inline]
    pub const fn sticky_rule(self) -> VolStickyRule {
        self.sticky_rule
    }

    #[inline]
    pub const fn local_vol_config(self) -> LocalVolConfig {
        self.local_vol_config
    }
}

/// Reusable scratch buffers for zero-allocation PDE solves.
#[derive(Debug, Clone, Default)]
pub struct PdeWorkspace {
    pub(crate) v_curr: Vec<f64>,
    pub(crate) v_next: Vec<f64>,
    pub(crate) rhs: Vec<f64>,
    pub(crate) lower: Vec<f64>,
    pub(crate) diag: Vec<f64>,
    pub(crate) upper: Vec<f64>,
    pub(crate) delta_curr: Vec<f64>,
    pub(crate) delta_prev: Vec<f64>,
    pub(crate) gamma_curr: Vec<f64>,
    pub(crate) slopes: Vec<f64>,
    pub(crate) diff_a: Vec<f64>,
    pub(crate) thomas: ThomasWorkspace,
    pub(crate) scratch_sub: PdeSnapshotSet,
}

impl PdeWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn ensure_len(&mut self, n: usize) {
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
            self.diff_a.resize(n, 0.0);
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

    pub(crate) fn add_scaled_masked(&mut self, other: &Self, scale: f64, mask: SnapshotMask) {
        debug_assert_eq!(self.pv.len(), other.pv.len());
        if mask.has_pv() {
            for i in 0..self.pv.len() {
                self.pv[i] += scale * other.pv[i];
            }
        }
        if mask.has_delta() {
            for i in 0..self.delta.len() {
                self.delta[i] += scale * other.delta[i];
            }
        }
        if mask.has_gamma() {
            for i in 0..self.gamma.len() {
                self.gamma[i] += scale * other.gamma[i];
            }
        }
        if mask.has_theta() {
            for i in 0..self.theta.len() {
                self.theta[i] += scale * other.theta[i];
            }
        }
        if mask.has_charm() {
            for i in 0..self.charm.len() {
                self.charm[i] += scale * other.charm[i];
            }
        }
    }
}

/// Volatility model input passed into internal PDE kernels.
#[derive(Clone, Copy)]
pub(crate) enum PdeVol<'a> {
    Flat(f64),
    Local {
        surface: &'a LocalVolSurface,
        ref_vol: f64,
    },
}

impl PdeVol<'_> {
    /// Conservative reference volatility for spatial domain sizing and finite-difference bumps.
    #[inline]
    pub(crate) const fn ref_vol(self) -> f64 {
        match self {
            Self::Flat(sigma) => sigma,
            Self::Local { ref_vol, .. } => ref_vol,
        }
    }

    /// Base ATM volatility used as the center of parallel vol shifts.
    #[inline]
    pub(crate) fn base_atm_vol(self) -> f64 {
        match self {
            Self::Flat(sigma) => sigma,
            Self::Local { surface, .. } => surface.iv_surface().base_atm_vol_raw(),
        }
    }
}

/// Borrowed market inputs for internal PDE kernels (already shifted to `t = 0` or absolute).
#[derive(Clone, Copy)]
pub(crate) struct PdeMarket<'a> {
    pub(crate) vol: PdeVol<'a>,
    pub(crate) discount_curve: &'a YieldCurve,
    pub(crate) borrow_curve: &'a YieldCurve,
    /// Validated strictly increasing discrete cash dividends.
    pub(crate) dividends: &'a [CashDividend],
    pub(crate) dividend_policy: DividendPolicy,
}

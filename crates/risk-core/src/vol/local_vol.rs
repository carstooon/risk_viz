//! Dupire Local Volatility extraction under Buehler (2006) pure-spot discrete dividends
//! and explicit Sticky-Strike / Sticky-Delta / Sticky-Local-Vol dynamics.
//!
//! # Dividend Modeling Assumption
//! Buehler's pure-spot decomposition `S_t = X_t + D_pv(t)` assumes pure cash dividends
//! (matching [`crate::DividendPolicy::FlooredCash`]), where spot local volatility vanishes
//! for `S <= D_pv(t)`. When paired with [`crate::DividendPolicy::ProportionalTail`] in the
//! PDE solver, the left tail `S < threshold * D_i` uses proportional dividend scaling while
//! Dupire local vol continues to use pure-spot coordinates `X_t = S_t - D_pv(t)`.

use crate::{
    DomainError,
    market::{DividendSchedule, MarketData, YieldCurve},
    surface::PositiveAxis,
    types::{Spot, Strike, TimeToMaturity, Volatility},
    vol::{
        black76::{black76_implied_vol_raw, black76_price_raw, otm_option_type},
        implied::{ImpliedVolSurface, THETA_FLOOR, eval_ssvi_jet_from_slice},
    },
};

/// Volatility surface dynamics convention as the underlying spot moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VolStickyRule {
    /// Fixed Dupire local volatility surface `sigma_loc(S, t)` calibrated at `ref_spot`.
    StickyLocalVol,
    /// Fixed implied volatility per strike `sigma_imp(K, T)` (standard equity-desk smile rule).
    #[default]
    StickyStrike,
    /// Fixed implied volatility per log-moneyness / Delta `sigma_imp(y, T)`.
    StickyDelta,
}

impl VolStickyRule {
    pub const ALL: [Self; 3] = [Self::StickyStrike, Self::StickyDelta, Self::StickyLocalVol];

    pub const fn label(self) -> &'static str {
        match self {
            Self::StickyStrike => "Sticky-Strike",
            Self::StickyDelta => "Sticky-Delta",
            Self::StickyLocalVol => "Sticky-Local-Vol",
        }
    }
}

/// Numerical guardrails and sticky-anchor configuration for Dupire local volatility extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalVolConfig {
    min_local_vol: f64,
    max_local_vol: f64,
    denom_floor: f64,
    min_time: f64,
    y_clamp: f64,
    sticky_anchor_count: usize,
}

impl Default for LocalVolConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl LocalVolConfig {
    /// Default validated guardrails balanced for equity index smiles.
    pub const DEFAULT: Self = Self {
        min_local_vol: 0.01,
        max_local_vol: 2.50,
        denom_floor: 1e-4,
        min_time: 1e-4,
        y_clamp: 4.0,
        sticky_anchor_count: 7,
    };

    /// Creates a validated [`LocalVolConfig`].
    ///
    /// # Errors
    /// Returns [`DomainError`] if any parameter is non-finite or out of valid bounds.
    pub fn new(
        min_local_vol: f64,
        max_local_vol: f64,
        denom_floor: f64,
        min_time: f64,
        y_clamp: f64,
        sticky_anchor_count: usize,
    ) -> Result<Self, DomainError> {
        if !min_local_vol.is_finite() || min_local_vol <= 0.0 {
            return Err(DomainError::NotPositive {
                name: "min_local_vol",
                value: min_local_vol,
            });
        }
        if !max_local_vol.is_finite() || max_local_vol <= min_local_vol {
            return Err(DomainError::OutOfRange {
                name: "max_local_vol",
                range: "(min_local_vol, inf)",
                value: max_local_vol,
            });
        }
        if !denom_floor.is_finite() || denom_floor <= 0.0 {
            return Err(DomainError::NotPositive {
                name: "denom_floor",
                value: denom_floor,
            });
        }
        if !min_time.is_finite() || min_time <= 0.0 {
            return Err(DomainError::NotPositive {
                name: "min_time",
                value: min_time,
            });
        }
        if !y_clamp.is_finite() || y_clamp <= 0.0 {
            return Err(DomainError::NotPositive {
                name: "y_clamp",
                value: y_clamp,
            });
        }
        if sticky_anchor_count < 3 {
            return Err(DomainError::InvalidGrid {
                reason: "sticky_anchor_count must be at least 3 for cubic spline interpolation",
            });
        }
        Ok(Self {
            min_local_vol,
            max_local_vol,
            denom_floor,
            min_time,
            y_clamp,
            sticky_anchor_count,
        })
    }

    /// Returns a copy with an updated sticky-anchor count (`>= 3`).
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidGrid`] if `count < 3`.
    pub fn with_sticky_anchor_count(mut self, count: usize) -> Result<Self, DomainError> {
        if count < 3 {
            return Err(DomainError::InvalidGrid {
                reason: "sticky_anchor_count must be at least 3 for cubic spline interpolation",
            });
        }
        self.sticky_anchor_count = count;
        Ok(self)
    }

    #[inline]
    pub const fn min_local_vol(self) -> f64 {
        self.min_local_vol
    }

    #[inline]
    pub const fn max_local_vol(self) -> f64 {
        self.max_local_vol
    }

    #[inline]
    pub const fn denom_floor(self) -> f64 {
        self.denom_floor
    }

    #[inline]
    pub const fn min_time(self) -> f64 {
        self.min_time
    }

    #[inline]
    pub const fn y_clamp(self) -> f64 {
        self.y_clamp
    }

    #[inline]
    pub const fn sticky_anchor_count(self) -> usize {
        self.sticky_anchor_count
    }
}

/// Transparent regularization and arbitrage diagnostics collected while evaluating Dupire local vol.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalVolDiagnostics {
    pub min_local_vol: f64,
    pub max_local_vol: f64,
    pub min_butterfly_denom: f64,
    pub min_calendar_dw_dt: f64,
    pub floor_clamps: usize,
    pub cap_clamps: usize,
    pub denom_regularizations: usize,
    pub calendar_clamps: usize,
}

impl LocalVolDiagnostics {
    fn empty() -> Self {
        Self {
            min_local_vol: f64::INFINITY,
            max_local_vol: f64::NEG_INFINITY,
            min_butterfly_denom: f64::INFINITY,
            min_calendar_dw_dt: f64::INFINITY,
            floor_clamps: 0,
            cap_clamps: 0,
            denom_regularizations: 0,
            calendar_clamps: 0,
        }
    }

    /// Returns `true` if no clamping or denominator/calendar regularization occurred.
    #[inline]
    pub const fn is_clean(&self) -> bool {
        self.floor_clamps == 0
            && self.cap_clamps == 0
            && self.denom_regularizations == 0
            && self.calendar_clamps == 0
    }
}

/// Precomputed per-time-step Dupire local-vol state.
///
/// Computing this once per PDE time step removes all yield-curve lookups, dividend summations,
/// and `powf` calls from the inner spatial loop.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LocalVolTimeSlice {
    d_pv: f64,
    inv_f_x: f64,
    y_ssvi_offset: f64,
    min_lv_sq: f64,
    max_lv_sq: f64,
    theta: f64,
    theta_prime: f64,
    phi: f64,
    rho: f64,
    eta: f64,
    lambda: f64,
    config: LocalVolConfig,
}

impl LocalVolTimeSlice {
    /// Evaluates the PDE diffusion coefficient `0.5 * sigma_loc(S, t)^2 * S^2` directly in
    /// pure-spot variance space (`0.5 * sigma_pure^2 * (S - D_pv)^2`), avoiding the outer
    /// `sqrt`, squaring, and `x / s` division on the hot path.
    #[inline]
    pub(crate) fn diffusion_coeff_at_spot(&self, s: f64) -> f64 {
        let x = s - self.d_pv;
        if x <= 0.0 || s <= 0.0 {
            return 0.0;
        }
        0.5 * self.eval_pure_local_var_inner(x, None) * x * x
    }

    /// Evaluates spot Dupire local volatility `sigma_loc(S, t)` on the PDE hot path.
    #[inline]
    pub(crate) fn local_vol_at_spot(&self, s: f64) -> f64 {
        self.eval_local_vol_inner(s, None)
    }

    /// Evaluates spot Dupire local volatility while updating diagnostic counters.
    #[inline]
    pub(crate) fn local_vol_at_spot_with_diag(
        &self,
        s: f64,
        diag: &mut LocalVolDiagnostics,
    ) -> f64 {
        self.eval_local_vol_inner(s, Some(diag))
    }

    #[inline]
    fn eval_pure_local_var_inner(&self, x: f64, mut diag: Option<&mut LocalVolDiagnostics>) -> f64 {
        let pure_var = if self.eta == 0.0 {
            let num = self.theta_prime;
            if let Some(d) = diag.as_deref_mut() {
                d.min_calendar_dw_dt = d.min_calendar_dw_dt.min(num);
                d.min_butterfly_denom = d.min_butterfly_denom.min(1.0);
                if num < 0.0 {
                    d.calendar_clamps += 1;
                }
            }
            num.max(0.0)
        } else {
            let ln_x_over_f = (x * self.inv_f_x).ln();
            let y_clamp = self.config.y_clamp;
            let y_dupire = ln_x_over_f.clamp(-y_clamp, y_clamp);
            let y_ssvi = if self.y_ssvi_offset == 0.0 {
                y_dupire
            } else {
                (ln_x_over_f + self.y_ssvi_offset).clamp(-y_clamp, y_clamp)
            };
            let jet = eval_ssvi_jet_from_slice(
                y_ssvi,
                self.theta,
                self.theta_prime,
                self.phi,
                self.rho,
                self.lambda,
            );
            let g = ImpliedVolSurface::butterfly_denom(y_dupire, jet);
            if let Some(d) = diag.as_deref_mut() {
                d.min_calendar_dw_dt = d.min_calendar_dw_dt.min(jet.dw_dt);
                d.min_butterfly_denom = d.min_butterfly_denom.min(g);
                if g < self.config.denom_floor {
                    d.denom_regularizations += 1;
                }
                if jet.dw_dt < 0.0 {
                    d.calendar_clamps += 1;
                }
            }
            jet.dw_dt.max(0.0) / g.max(self.config.denom_floor)
        };

        if pure_var < self.min_lv_sq {
            if let Some(d) = diag {
                d.floor_clamps += 1;
            }
            self.min_lv_sq
        } else if pure_var > self.max_lv_sq {
            if let Some(d) = diag {
                d.cap_clamps += 1;
            }
            self.max_lv_sq
        } else {
            pure_var
        }
    }

    #[inline]
    fn eval_local_vol_inner(&self, s: f64, mut diag: Option<&mut LocalVolDiagnostics>) -> f64 {
        let x = s - self.d_pv;
        if x <= 0.0 || s <= 0.0 {
            return 0.0;
        }
        let clamped = self
            .eval_pure_local_var_inner(x, diag.as_deref_mut())
            .sqrt();
        let spot_lv = if self.d_pv == 0.0 {
            clamped
        } else {
            clamped * (x / s)
        };
        if let Some(d) = diag {
            d.min_local_vol = d.min_local_vol.min(spot_lv);
            d.max_local_vol = d.max_local_vol.max(spot_lv);
        }
        spot_lv
    }
}

/// Borrows all step-constant parameters and spatial geometry slices required by the fused
/// 4-wide SIMD Dupire-SSVI PDE assembly kernel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepDiffusionViewX4<'a> {
    pub(crate) eta: f64,
    pub(crate) rho: f64,
    pub(crate) denom_floor: f64,
    pub(crate) min_lv_sq: f64,
    pub(crate) max_lv_sq: f64,
    pub(crate) theta: [f64; 4],
    pub(crate) theta_prime: [f64; 4],
    pub(crate) phi: [f64; 4],
    pub(crate) lambda: [f64; 4],
    pub(crate) half_x_sq: &'a [f64],
    pub(crate) y_dupire: &'a [f64],
    pub(crate) y_ssvi: Option<&'a [f64]>,
}

/// Borrows all step-constant parameters and anchor-independent `StickyStrike` geometry slices
/// required to compute the shared 4-wide SSVI jet once across all anchors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SharedJetStepViewX4<'a> {
    pub(crate) rho: f64,
    pub(crate) denom_floor: f64,
    pub(crate) min_lv_sq: f64,
    pub(crate) max_lv_sq: f64,
    pub(crate) theta: [f64; 4],
    pub(crate) theta_prime: [f64; 4],
    pub(crate) phi: [f64; 4],
    pub(crate) lambda: [f64; 4],
    pub(crate) half_x_sq: &'a [f64],
    pub(crate) y_ssvi: &'a [f64],
}

#[derive(Clone, Copy)]
struct StepViewMeta {
    eta: f64,
    rho: f64,
    gamma: f64,
    denom_floor: f64,
    min_lv_sq: f64,
    max_lv_sq: f64,
    t_eff: f64,
}

#[inline]
fn eval_step_iv_lanes(
    meta: StepViewMeta,
    ivs: [&ImpliedVolSurface; 4],
) -> ([f64; 4], [f64; 4], [f64; 4], [f64; 4]) {
    let mut theta = [0.0; 4];
    let mut theta_prime = [0.0; 4];
    let mut phi = [0.0; 4];
    let mut lambda = [0.0; 4];
    for k in 0..4 {
        let atm = ivs[k].atm_curve();
        let th = atm.total_variance_raw(meta.t_eff).max(THETA_FLOOR);
        theta[k] = th;
        theta_prime[k] = atm.forward_variance_raw(meta.t_eff);
        if meta.eta != 0.0 {
            phi[k] = ivs[k].params().phi(th);
            lambda[k] = (1.0 - meta.gamma) / (1.0 + th);
        }
    }
    (theta, theta_prime, phi, lambda)
}

#[inline]
fn build_step_view_x4<'a>(
    meta: StepViewMeta,
    ivs: [&ImpliedVolSurface; 4],
    half_x_sq: &'a [f64],
    y_dupire: &'a [f64],
    y_ssvi: Option<&'a [f64]>,
) -> StepDiffusionViewX4<'a> {
    let (theta, theta_prime, phi, lambda) = eval_step_iv_lanes(meta, ivs);
    StepDiffusionViewX4 {
        eta: meta.eta,
        rho: meta.rho,
        denom_floor: meta.denom_floor,
        min_lv_sq: meta.min_lv_sq,
        max_lv_sq: meta.max_lv_sq,
        theta,
        theta_prime,
        phi,
        lambda,
        half_x_sq,
        y_dupire,
        y_ssvi,
    }
}

/// Precomputed volatility-independent pure-spot geometry (`half_x_sq`, `y_dupire`, optional
/// `y_ssvi`) for a frozen `(SpatialGrid, TimeGrid)` across all rows of a `SpotVsVol` sweep.
#[derive(Debug, Clone)]
pub(crate) struct FrozenLocalVolGeom {
    n_int: usize,
    eta: f64,
    rho: f64,
    gamma: f64,
    denom_floor: f64,
    min_lv_sq: f64,
    max_lv_sq: f64,
    has_distinct_y_ssvi: bool,
    step_t_eff: Vec<f64>,
    half_x_sq: Vec<f64>,
    y_dupire: Vec<f64>,
    y_ssvi: Vec<f64>,
}

impl FrozenLocalVolGeom {
    /// Evaluates `0.5 * sigma_loc(S_i, t_step)^2 * S_i^2` for every interior spatial node
    /// `i = 1..n-1` into `out_a[..n_int]`, with zero `.ln()`, `clamp()` on moneyness, `sqrt()`,
    /// or `LocalVolSurface` cloning.
    #[inline]
    pub(crate) fn eval_step_diffusion_coeffs(
        &self,
        step_idx: usize,
        iv: &ImpliedVolSurface,
        out_a: &mut [f64],
    ) {
        let t_eff = self.step_t_eff[step_idx];
        let atm = iv.atm_curve();
        let params = iv.params();
        let theta = atm.total_variance_raw(t_eff).max(THETA_FLOOR);
        let theta_prime = atm.forward_variance_raw(t_eff);

        let row_start = step_idx * self.n_int;
        let row_end = row_start + self.n_int;
        let hx2 = &self.half_x_sq[row_start..row_end];
        let out = &mut out_a[..self.n_int];

        if self.eta == 0.0 {
            let clamped_var = theta_prime.max(0.0).clamp(self.min_lv_sq, self.max_lv_sq);
            for (a_out, &h) in out.iter_mut().zip(hx2) {
                *a_out = clamped_var * h;
            }
            return;
        }

        let phi = params.phi(theta);
        let lambda = (1.0 - self.gamma) / (1.0 + theta);
        let y_dup = &self.y_dupire[row_start..row_end];

        if self.has_distinct_y_ssvi {
            let y_s = &self.y_ssvi[row_start..row_end];
            for (((a_out, &h), &yd), &ys) in out.iter_mut().zip(hx2).zip(y_dup).zip(y_s) {
                if h == 0.0 {
                    *a_out = 0.0;
                    continue;
                }
                let jet = eval_ssvi_jet_from_slice(ys, theta, theta_prime, phi, self.rho, lambda);
                let g = ImpliedVolSurface::butterfly_denom(yd, jet);
                let pure_var = (jet.dw_dt.max(0.0) / g.max(self.denom_floor))
                    .clamp(self.min_lv_sq, self.max_lv_sq);
                *a_out = pure_var * h;
            }
        } else {
            for ((a_out, &h), &yd) in out.iter_mut().zip(hx2).zip(y_dup) {
                if h == 0.0 {
                    *a_out = 0.0;
                    continue;
                }
                let jet = eval_ssvi_jet_from_slice(yd, theta, theta_prime, phi, self.rho, lambda);
                let g = ImpliedVolSurface::butterfly_denom(yd, jet);
                let pure_var = (jet.dw_dt.max(0.0) / g.max(self.denom_floor))
                    .clamp(self.min_lv_sq, self.max_lv_sq);
                *a_out = pure_var * h;
            }
        }
    }

    #[inline]
    pub(crate) fn step_diffusion_view_x4<'a>(
        &'a self,
        step_idx: usize,
        ivs: [&ImpliedVolSurface; 4],
    ) -> StepDiffusionViewX4<'a> {
        let row_start = step_idx * self.n_int;
        let row_end = row_start + self.n_int;
        let y_ssvi = if self.has_distinct_y_ssvi {
            Some(&self.y_ssvi[row_start..row_end])
        } else {
            None
        };
        build_step_view_x4(
            StepViewMeta {
                eta: self.eta,
                rho: self.rho,
                gamma: self.gamma,
                denom_floor: self.denom_floor,
                min_lv_sq: self.min_lv_sq,
                max_lv_sq: self.max_lv_sq,
                t_eff: self.step_t_eff[step_idx],
            },
            ivs,
            &self.half_x_sq[row_start..row_end],
            &self.y_dupire[row_start..row_end],
            y_ssvi,
        )
    }
}

/// Anchor-independent pure-spot geometry shared across sticky-rule anchors and volatility rows
/// on a frozen `(SpatialGrid, TimeGrid)`.
///
/// Storing `ln(x / G(t))` once avoids all per-node `.ln()` calls for every additional anchor
/// and volatility bump.
#[derive(Debug, Clone)]
pub(crate) struct SharedAnchorGeom {
    n_int: usize,
    eta: f64,
    rho: f64,
    gamma: f64,
    denom_floor: f64,
    min_lv_sq: f64,
    max_lv_sq: f64,
    y_clamp: f64,
    sticky_rule: VolStickyRule,
    d_pv_0: f64,
    step_t_eff: Vec<f64>,
    half_x_sq: Vec<f64>,
    ln_x_over_g: Vec<f64>,
    /// Populated only for [`VolStickyRule::StickyStrike`] (`ln(x / G(t)) - ln(ref_spot - D_pv(0))`).
    y_ssvi_ref: Vec<f64>,
}

impl SharedAnchorGeom {
    #[inline]
    pub(crate) const fn eta(&self) -> f64 {
        self.eta
    }

    #[inline]
    pub(crate) const fn n_int(&self) -> usize {
        self.n_int
    }

    #[inline]
    pub(crate) fn step_shared_jet_view_x4<'a>(
        &'a self,
        step_idx: usize,
        ivs: [&ImpliedVolSurface; 4],
    ) -> SharedJetStepViewX4<'a> {
        let row_start = step_idx * self.n_int;
        let row_end = row_start + self.n_int;
        let meta = StepViewMeta {
            eta: self.eta,
            rho: self.rho,
            gamma: self.gamma,
            denom_floor: self.denom_floor,
            min_lv_sq: self.min_lv_sq,
            max_lv_sq: self.max_lv_sq,
            t_eff: self.step_t_eff[step_idx],
        };
        let (theta, theta_prime, phi, lambda) = eval_step_iv_lanes(meta, ivs);
        SharedJetStepViewX4 {
            rho: self.rho,
            denom_floor: self.denom_floor,
            min_lv_sq: self.min_lv_sq,
            max_lv_sq: self.max_lv_sq,
            theta,
            theta_prime,
            phi,
            lambda,
            half_x_sq: &self.half_x_sq[row_start..row_end],
            y_ssvi: &self.y_ssvi_ref[row_start..row_end],
        }
    }

    /// Materializes `y_dupire = clamp(ln(x / G(t)) - ln(anchor - D_pv(0)), -y_clamp, y_clamp)`
    /// for all `(step, interior_node)` entries with zero `.ln()` calls in the inner loop.
    pub(crate) fn materialize_anchor_y_dupire(&self, anchor_spot: f64) -> Vec<f64> {
        let ln_pure_a = (anchor_spot - self.d_pv_0).max(1e-12).ln();
        let y_clamp = self.y_clamp;
        let mut out = vec![0.0; self.ln_x_over_g.len()];
        for ((dst, &ln_xg), &h) in out.iter_mut().zip(&self.ln_x_over_g).zip(&self.half_x_sq) {
            if h != 0.0 {
                *dst = (ln_xg - ln_pure_a).clamp(-y_clamp, y_clamp);
            }
        }
        out
    }

    /// Evaluates step diffusion coefficients for a single `anchor_spot` without materializing a
    /// full `y_dupire` buffer (ideal for `SpotVsTime` and single-point solves).
    #[inline]
    pub(crate) fn eval_step_diffusion_coeffs_for_anchor(
        &self,
        step_idx: usize,
        anchor_spot: f64,
        iv: &ImpliedVolSurface,
        out_a: &mut [f64],
    ) {
        let t_eff = self.step_t_eff[step_idx];
        let atm = iv.atm_curve();
        let params = iv.params();
        let theta = atm.total_variance_raw(t_eff).max(THETA_FLOOR);
        let theta_prime = atm.forward_variance_raw(t_eff);

        let row_start = step_idx * self.n_int;
        let row_end = row_start + self.n_int;
        let hx2 = &self.half_x_sq[row_start..row_end];
        let out = &mut out_a[..self.n_int];

        if self.eta == 0.0 {
            let clamped_var = theta_prime.max(0.0).clamp(self.min_lv_sq, self.max_lv_sq);
            for (a_out, &h) in out.iter_mut().zip(hx2) {
                *a_out = clamped_var * h;
            }
            return;
        }

        let phi = params.phi(theta);
        let lambda = (1.0 - self.gamma) / (1.0 + theta);
        let ln_pure_a = (anchor_spot - self.d_pv_0).max(1e-12).ln();
        let y_clamp = self.y_clamp;
        let ln_xg_row = &self.ln_x_over_g[row_start..row_end];

        if self.sticky_rule == VolStickyRule::StickyStrike {
            let y_s_row = &self.y_ssvi_ref[row_start..row_end];
            for (((a_out, &h), &ln_xg), &ys) in out.iter_mut().zip(hx2).zip(ln_xg_row).zip(y_s_row)
            {
                if h == 0.0 {
                    *a_out = 0.0;
                    continue;
                }
                let yd = (ln_xg - ln_pure_a).clamp(-y_clamp, y_clamp);
                let jet = eval_ssvi_jet_from_slice(ys, theta, theta_prime, phi, self.rho, lambda);
                let g = ImpliedVolSurface::butterfly_denom(yd, jet);
                let pure_var = (jet.dw_dt.max(0.0) / g.max(self.denom_floor))
                    .clamp(self.min_lv_sq, self.max_lv_sq);
                *a_out = pure_var * h;
            }
        } else {
            for ((a_out, &h), &ln_xg) in out.iter_mut().zip(hx2).zip(ln_xg_row) {
                if h == 0.0 {
                    *a_out = 0.0;
                    continue;
                }
                let yd = (ln_xg - ln_pure_a).clamp(-y_clamp, y_clamp);
                let jet = eval_ssvi_jet_from_slice(yd, theta, theta_prime, phi, self.rho, lambda);
                let g = ImpliedVolSurface::butterfly_denom(yd, jet);
                let pure_var = (jet.dw_dt.max(0.0) / g.max(self.denom_floor))
                    .clamp(self.min_lv_sq, self.max_lv_sq);
                *a_out = pure_var * h;
            }
        }
    }

    /// Evaluates step diffusion coefficients reusing a pre-materialized `y_dupire` array
    /// produced by [`Self::materialize_anchor_y_dupire`].
    #[inline]
    pub(crate) fn eval_step_diffusion_coeffs_with_y_dupire(
        &self,
        step_idx: usize,
        y_dupire: &[f64],
        iv: &ImpliedVolSurface,
        out_a: &mut [f64],
    ) {
        let t_eff = self.step_t_eff[step_idx];
        let atm = iv.atm_curve();
        let params = iv.params();
        let theta = atm.total_variance_raw(t_eff).max(THETA_FLOOR);
        let theta_prime = atm.forward_variance_raw(t_eff);

        let row_start = step_idx * self.n_int;
        let row_end = row_start + self.n_int;
        let hx2 = &self.half_x_sq[row_start..row_end];
        let out = &mut out_a[..self.n_int];

        if self.eta == 0.0 {
            let clamped_var = theta_prime.max(0.0).clamp(self.min_lv_sq, self.max_lv_sq);
            for (a_out, &h) in out.iter_mut().zip(hx2) {
                *a_out = clamped_var * h;
            }
            return;
        }

        let phi = params.phi(theta);
        let lambda = (1.0 - self.gamma) / (1.0 + theta);
        let y_dup = &y_dupire[row_start..row_end];

        if self.sticky_rule == VolStickyRule::StickyStrike {
            let y_s = &self.y_ssvi_ref[row_start..row_end];
            for (((a_out, &h), &yd), &ys) in out.iter_mut().zip(hx2).zip(y_dup).zip(y_s) {
                if h == 0.0 {
                    *a_out = 0.0;
                    continue;
                }
                let jet = eval_ssvi_jet_from_slice(ys, theta, theta_prime, phi, self.rho, lambda);
                let g = ImpliedVolSurface::butterfly_denom(yd, jet);
                let pure_var = (jet.dw_dt.max(0.0) / g.max(self.denom_floor))
                    .clamp(self.min_lv_sq, self.max_lv_sq);
                *a_out = pure_var * h;
            }
        } else {
            for ((a_out, &h), &yd) in out.iter_mut().zip(hx2).zip(y_dup) {
                if h == 0.0 {
                    *a_out = 0.0;
                    continue;
                }
                let jet = eval_ssvi_jet_from_slice(yd, theta, theta_prime, phi, self.rho, lambda);
                let g = ImpliedVolSurface::butterfly_denom(yd, jet);
                let pure_var = (jet.dw_dt.max(0.0) / g.max(self.denom_floor))
                    .clamp(self.min_lv_sq, self.max_lv_sq);
                *a_out = pure_var * h;
            }
        }
    }

    #[inline]
    pub(crate) fn step_diffusion_view_x4<'a>(
        &'a self,
        step_idx: usize,
        y_dupire: &'a [f64],
        ivs: [&ImpliedVolSurface; 4],
    ) -> StepDiffusionViewX4<'a> {
        let row_start = step_idx * self.n_int;
        let row_end = row_start + self.n_int;
        let y_ssvi = if self.sticky_rule == VolStickyRule::StickyStrike {
            Some(&self.y_ssvi_ref[row_start..row_end])
        } else {
            None
        };
        build_step_view_x4(
            StepViewMeta {
                eta: self.eta,
                rho: self.rho,
                gamma: self.gamma,
                denom_floor: self.denom_floor,
                min_lv_sq: self.min_lv_sq,
                max_lv_sq: self.max_lv_sq,
                t_eff: self.step_t_eff[step_idx],
            },
            ivs,
            &self.half_x_sq[row_start..row_end],
            &y_dupire[row_start..row_end],
            y_ssvi,
        )
    }
}

/// Dupire Local Volatility surface extracted from an [`ImpliedVolSurface`] consistently with
/// the yield curve, borrow curve, and discrete cash dividends (Buehler 2006 pure-spot model).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalVolSurface {
    iv_surface: ImpliedVolSurface,
    ref_spot: Spot,
    scenario_spot: Spot,
    sticky_rule: VolStickyRule,
    discount_curve: YieldCurve,
    borrow_curve: YieldCurve,
    dividends: DividendSchedule,
    /// Precomputed `D_pv(0) = sum_{all t_i} D_i / G(t_i)`.
    d_pv_0: f64,
    /// Precomputed `G(t_i) = exp(integral_0^{t_i} (r - q) du)` for each dividend date.
    div_growths: Vec<f64>,
    config: LocalVolConfig,
}

impl LocalVolSurface {
    /// Constructs a validated [`LocalVolSurface`] anchored at `market.spot`.
    ///
    /// # Errors
    /// Returns [`DomainError::NotPositive`] if `market.spot` does not strictly exceed total
    /// discounted discrete dividends `D_pv(0)`.
    pub fn from_market(
        iv_surface: ImpliedVolSurface,
        market: &MarketData,
        sticky_rule: VolStickyRule,
        config: LocalVolConfig,
    ) -> Result<Self, DomainError> {
        let mut div_growths = Vec::with_capacity(market.dividends.as_slice().len());
        let mut d_pv_0 = 0.0;
        for d in market.dividends.as_slice() {
            let g = market.pure_growth(d.ex_time());
            div_growths.push(g);
            d_pv_0 += d.amount() / g;
        }
        if market.spot.value() <= d_pv_0 {
            return Err(DomainError::NotPositive {
                name: "pure_spot",
                value: market.spot.value() - d_pv_0,
            });
        }
        Ok(Self {
            iv_surface,
            ref_spot: market.spot,
            scenario_spot: market.spot,
            sticky_rule,
            discount_curve: market.discount_curve.clone(),
            borrow_curve: market.borrow_curve.clone(),
            dividends: market.dividends.clone(),
            d_pv_0,
            div_growths,
            config,
        })
    }

    /// Re-anchors the local-volatility surface to a new `scenario_spot` according to
    /// [`VolStickyRule`]:
    /// - `StickyLocalVol`: keeps both `ref_spot` and `scenario_spot` fixed.
    /// - `StickyStrike`: keeps `ref_spot` fixed, updates `scenario_spot`.
    /// - `StickyDelta`: updates both `ref_spot` and `scenario_spot`.
    ///
    /// # Errors
    /// Returns [`DomainError::NotPositive`] if `scenario_spot <= D_pv(0)`.
    pub fn reanchor(&self, scenario_spot: Spot) -> Result<Self, DomainError> {
        if scenario_spot.value() <= self.d_pv_0 {
            return Err(DomainError::NotPositive {
                name: "pure_scenario_spot",
                value: scenario_spot.value() - self.d_pv_0,
            });
        }
        let mut out = self.clone();
        match self.sticky_rule {
            VolStickyRule::StickyLocalVol => {}
            VolStickyRule::StickyStrike => {
                out.scenario_spot = scenario_spot;
            }
            VolStickyRule::StickyDelta => {
                out.ref_spot = scenario_spot;
                out.scenario_spot = scenario_spot;
            }
        }
        Ok(out)
    }

    /// Returns a copy replacing the underlying [`ImpliedVolSurface`] without re-computing dividends.
    #[must_use]
    pub fn with_iv_surface(&self, iv_surface: ImpliedVolSurface) -> Self {
        let mut out = self.clone();
        out.iv_surface = iv_surface;
        out
    }

    /// Returns a copy whose ATM curve is shifted in parallel so its short-end vol matches `target_vol`,
    /// floored at `min_vol`.
    #[inline]
    pub(crate) fn shift_parallel_to_vol(&self, target_vol: f64, min_vol: f64) -> Self {
        let delta = target_vol - self.iv_surface.base_atm_vol_raw();
        let iv_shifted = self
            .iv_surface
            .with_parallel_vol_shift_floored(delta, min_vol);
        self.with_iv_surface(iv_shifted)
    }

    #[inline]
    pub const fn iv_surface(&self) -> &ImpliedVolSurface {
        &self.iv_surface
    }

    #[inline]
    pub const fn ref_spot(&self) -> Spot {
        self.ref_spot
    }

    #[inline]
    pub const fn scenario_spot(&self) -> Spot {
        self.scenario_spot
    }

    #[inline]
    pub const fn sticky_rule(&self) -> VolStickyRule {
        self.sticky_rule
    }

    #[inline]
    pub const fn config(&self) -> LocalVolConfig {
        self.config
    }

    /// Precomputed total discounted discrete dividends `D_pv(0) = sum_{all t_i} D_i / G(t_i)`.
    #[inline]
    pub(crate) const fn d_pv_0(&self) -> f64 {
        self.d_pv_0
    }

    /// Cumulative deterministic growth factor `G(t) = exp(integral_0^t (r(u) - q(u)) du)`.
    #[inline]
    pub(crate) fn pure_growth(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        (self.discount_curve.integral_raw(t) - self.borrow_curve.integral_raw(t)).exp()
    }

    /// Present value at time `t` of all remaining discrete cash dividends `t_i > t`:
    /// `D_pv(t) = G(t) * sum_{t_i > t} D_i / G(t_i)`.
    #[inline]
    pub(crate) fn pure_div_pv(&self, t: f64) -> f64 {
        let divs = self.dividends.as_slice();
        if divs.is_empty() {
            return 0.0;
        }
        let g_t = self.pure_growth(t);
        let mut sum = 0.0;
        for (d, &g_i) in divs.iter().zip(&self.div_growths) {
            if d.ex_time() > t {
                sum += d.amount() / g_i;
            }
        }
        g_t * sum
    }

    /// Precomputes a [`LocalVolTimeSlice`] at calendar time `t >= 0` for fast PDE step assembly.
    #[inline]
    pub(crate) fn time_slice(&self, t: f64) -> LocalVolTimeSlice {
        self.time_slice_with_iv(&self.iv_surface, t)
    }

    /// Precomputes a [`LocalVolTimeSlice`] using an overridden [`ImpliedVolSurface`] without
    /// cloning the enclosing [`LocalVolSurface`].
    #[inline]
    pub(crate) fn time_slice_with_iv(&self, iv: &ImpliedVolSurface, t: f64) -> LocalVolTimeSlice {
        let t_eff = t.max(self.config.min_time);
        let g_t = self.pure_growth(t_eff);
        let d_pv = self.pure_div_pv(t_eff);
        let f_x = ((self.scenario_spot.value() - self.d_pv_0) * g_t).max(1e-12);
        let f_x_ref = ((self.ref_spot.value() - self.d_pv_0) * g_t).max(1e-12);

        let atm = iv.atm_curve();
        let params = iv.params();
        let theta = atm.total_variance_raw(t_eff).max(THETA_FLOOR);
        let theta_prime = atm.forward_variance_raw(t_eff);
        let phi = params.phi(theta);
        let lambda = (1.0 - params.gamma()) / (1.0 + theta);

        let y_ssvi_offset = match self.sticky_rule {
            VolStickyRule::StickyStrike => (f_x / f_x_ref).ln(),
            VolStickyRule::StickyLocalVol | VolStickyRule::StickyDelta => 0.0,
        };

        LocalVolTimeSlice {
            d_pv,
            inv_f_x: 1.0 / f_x,
            y_ssvi_offset,
            min_lv_sq: self.config.min_local_vol * self.config.min_local_vol,
            max_lv_sq: self.config.max_local_vol * self.config.max_local_vol,
            theta,
            theta_prime,
            phi,
            rho: params.rho(),
            eta: params.eta(),
            lambda,
            config: self.config,
        }
    }

    /// Precomputes all volatility-independent pure-spot geometry (`half_x_sq`, `y_dupire`, and
    /// optional `y_ssvi`) on a frozen `(SpatialGrid, TimeGrid)` across all vol-sweep rows.
    pub(crate) fn build_frozen_geom(
        &self,
        nodes: &[f64],
        step_mid_times: &[f64],
    ) -> FrozenLocalVolGeom {
        let n_int = nodes.len().saturating_sub(2);
        let n_steps = step_mid_times.len();
        let total = n_steps * n_int;
        let params = self.iv_surface.params();
        let y_clamp = self.config.y_clamp;
        let has_distinct_y_ssvi = self.sticky_rule == VolStickyRule::StickyStrike
            && (self.scenario_spot.value() - self.ref_spot.value()).abs() > 0.0;

        let mut step_t_eff = Vec::with_capacity(n_steps);
        let mut half_x_sq = vec![0.0; total];
        let mut y_dupire = vec![0.0; total];
        let mut y_ssvi = vec![0.0; if has_distinct_y_ssvi { total } else { 0 }];

        for (si, &t_mid) in step_mid_times.iter().enumerate() {
            let t_eff = t_mid.max(self.config.min_time);
            step_t_eff.push(t_eff);
            let g_t = self.pure_growth(t_eff);
            let d_pv = self.pure_div_pv(t_eff);
            let f_x = ((self.scenario_spot.value() - self.d_pv_0) * g_t).max(1e-12);
            let inv_f_x = 1.0 / f_x;
            let y_ssvi_offset = if has_distinct_y_ssvi {
                let f_x_ref = ((self.ref_spot.value() - self.d_pv_0) * g_t).max(1e-12);
                (f_x / f_x_ref).ln()
            } else {
                0.0
            };

            let base = si * n_int;
            for j in 0..n_int {
                let s = nodes[j + 1];
                let x = s - d_pv;
                if x <= 0.0 || s <= 0.0 {
                    continue;
                }
                half_x_sq[base + j] = 0.5 * x * x;
                let ln_x_over_f = (x * inv_f_x).ln();
                y_dupire[base + j] = ln_x_over_f.clamp(-y_clamp, y_clamp);
                if has_distinct_y_ssvi {
                    y_ssvi[base + j] = (ln_x_over_f + y_ssvi_offset).clamp(-y_clamp, y_clamp);
                }
            }
        }

        FrozenLocalVolGeom {
            n_int,
            eta: params.eta(),
            rho: params.rho(),
            gamma: params.gamma(),
            denom_floor: self.config.denom_floor,
            min_lv_sq: self.config.min_local_vol * self.config.min_local_vol,
            max_lv_sq: self.config.max_local_vol * self.config.max_local_vol,
            has_distinct_y_ssvi,
            step_t_eff,
            half_x_sq,
            y_dupire,
            y_ssvi,
        }
    }

    /// Precomputes anchor-independent pure-spot geometry (`half_x_sq`, `ln_x_over_g`, and
    /// `y_ssvi_ref` for `StickyStrike`) on a frozen `(SpatialGrid, TimeGrid)` shared across all
    /// sticky anchors and volatility rows.
    pub(crate) fn build_shared_anchor_geom(
        &self,
        nodes: &[f64],
        step_mid_times: &[f64],
    ) -> SharedAnchorGeom {
        let n_int = nodes.len().saturating_sub(2);
        let n_steps = step_mid_times.len();
        let total = n_steps * n_int;
        let params = self.iv_surface.params();
        let y_clamp = self.config.y_clamp;
        let is_sticky_strike = self.sticky_rule == VolStickyRule::StickyStrike;
        let ln_pure_ref = (self.ref_spot.value() - self.d_pv_0).max(1e-12).ln();

        let mut step_t_eff = Vec::with_capacity(n_steps);
        let mut half_x_sq = vec![0.0; total];
        let mut ln_x_over_g = vec![0.0; total];
        let mut y_ssvi_ref = vec![0.0; if is_sticky_strike { total } else { 0 }];

        for (si, &t_mid) in step_mid_times.iter().enumerate() {
            let t_eff = t_mid.max(self.config.min_time);
            step_t_eff.push(t_eff);
            let g_t = self.pure_growth(t_eff).max(1e-12);
            let inv_g_t = 1.0 / g_t;
            let d_pv = self.pure_div_pv(t_eff);

            let base = si * n_int;
            for j in 0..n_int {
                let s = nodes[j + 1];
                let x = s - d_pv;
                if x <= 0.0 || s <= 0.0 {
                    continue;
                }
                half_x_sq[base + j] = 0.5 * x * x;
                let ln_xg = (x * inv_g_t).ln();
                ln_x_over_g[base + j] = ln_xg;
                if is_sticky_strike {
                    y_ssvi_ref[base + j] = (ln_xg - ln_pure_ref).clamp(-y_clamp, y_clamp);
                }
            }
        }

        SharedAnchorGeom {
            n_int,
            eta: params.eta(),
            rho: params.rho(),
            gamma: params.gamma(),
            denom_floor: self.config.denom_floor,
            min_lv_sq: self.config.min_local_vol * self.config.min_local_vol,
            max_lv_sq: self.config.max_local_vol * self.config.max_local_vol,
            y_clamp,
            sticky_rule: self.sticky_rule,
            d_pv_0: self.d_pv_0,
            step_t_eff,
            half_x_sq,
            ln_x_over_g,
            y_ssvi_ref,
        }
    }

    /// Evaluates spot Dupire local volatility `sigma_loc(spot, t)`.
    #[inline]
    pub fn local_vol(&self, spot: Spot, t: TimeToMaturity) -> f64 {
        self.time_slice(t.years()).local_vol_at_spot(spot.value())
    }

    /// Market-consistent Black-76 implied volatility for a European option `(strike, maturity)`
    /// implied by this surface (converting from Buehler pure-spot coordinates when dividends exist).
    ///
    /// # Errors
    /// Returns [`DomainError::ImpliedVolFailure`] if `maturity == 0`, `strike <= D_pv(T)`, or
    /// inversion fails.
    pub fn market_implied_vol(
        &self,
        strike: Strike,
        maturity: TimeToMaturity,
    ) -> Result<Volatility, DomainError> {
        let k = strike.value();
        let t = maturity.years();
        if t <= 0.0 {
            return Err(DomainError::ImpliedVolFailure {
                reason: "maturity must be strictly positive",
            });
        }
        let g_t = self.pure_growth(t);
        let spot_for_iv = match self.sticky_rule {
            VolStickyRule::StickyLocalVol | VolStickyRule::StickyStrike => self.ref_spot.value(),
            VolStickyRule::StickyDelta => self.scenario_spot.value(),
        };
        let f_x = (spot_for_iv - self.d_pv_0) * g_t;
        if self.dividends.is_empty() {
            let y = (k / f_x).ln();
            return Volatility::new(self.iv_surface.implied_vol_at_moneyness(y, maturity));
        }

        let d_pv_t = self.pure_div_pv(t);
        let k_pure = k - d_pv_t;
        if k_pure <= 0.0 {
            return Err(DomainError::ImpliedVolFailure {
                reason: "strike must exceed future dividend PV for market IV conversion",
            });
        }
        let y_pure = (k_pure / f_x).ln();
        let iv_pure = self.iv_surface.implied_vol_at_moneyness(y_pure, maturity);
        let df = self.discount_curve.discount_factor(maturity).value();
        let f_mkt = f_x + d_pv_t;
        // Invert via OTM option (Put for K < F, Call for K >= F) for best numerical conditioning.
        let ot = otm_option_type(f_mkt, k);
        let px = black76_price_raw(ot, f_x, k_pure, t, df, iv_pure);
        black76_implied_vol_raw(ot, f_mkt, k, t, df, px)
    }

    /// Scans a validated `(spot, time)` grid to collect transparent local-vol regularization
    /// diagnostics.
    pub fn diagnose(
        &self,
        spot_axis: PositiveAxis,
        time_axis: PositiveAxis,
    ) -> LocalVolDiagnostics {
        let ns = spot_axis.steps();
        let nt = time_axis.steps();
        let mut diag = LocalVolDiagnostics::empty();

        for it in 0..nt {
            let slice = self.time_slice(time_axis.value_at(it));
            for ix in 0..ns {
                let _ = slice.local_vol_at_spot_with_diag(spot_axis.value_at(ix), &mut diag);
            }
        }
        if !diag.min_local_vol.is_finite() {
            diag.min_local_vol = 0.0;
        }
        if !diag.max_local_vol.is_finite() {
            diag.max_local_vol = 0.0;
        }
        diag
    }

    /// Conservative representative volatility used for PDE spatial domain sizing.
    #[inline]
    pub(crate) fn representative_vol(&self) -> f64 {
        let mult = (1.0 + 0.45 * self.iv_surface.params().eta()).clamp(1.0, 2.0);
        self.iv_surface.base_atm_vol_raw() * mult
    }
}

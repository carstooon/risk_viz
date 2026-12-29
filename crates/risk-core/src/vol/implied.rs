//! Arbitrage-free Gatheral & Jacquier (2014) SSVI implied volatility surface and
//! piecewise-constant ATM forward variance term structure.

use crate::{
    DomainError,
    market::MarketData,
    surface::PositiveAxis,
    types::{PositiveF64, TimeAdvance, TimeToMaturity, Volatility},
    vol::calibration::{CalibrationReport, VolQuote, calibrate_ssvi_from_quotes},
};

pub(crate) const TIME_FLOOR: f64 = 1e-8;
pub(crate) const THETA_FLOOR: f64 = 1e-12;
const ARB_MARGIN: f64 = 1e-6;

/// Piecewise-constant ATM forward variance curve `v(t) = theta'(t) > 0`.
///
/// Because every segment has strictly positive forward variance, the integrated ATM total
/// variance `theta(T) = integral_0^T v(u) du` is strictly increasing everywhere, guaranteeing
/// zero ATM calendar arbitrage by construction.
#[derive(Debug, Clone, PartialEq)]
pub struct AtmVarianceCurve {
    /// Strictly increasing pillar maturities `T_k > 0`.
    times: Vec<f64>,
    /// Constant ATM forward variance `v_k > 0` on `(T_{k-1}, T_k]`.
    forward_vars: Vec<f64>,
    /// Precomputed total variance `theta_k = integral_0^{T_k} v(u) du`.
    cumulative_theta: Vec<f64>,
    /// Short-end ATM volatility `sqrt(forward_vars[0])`.
    base_vol: f64,
}

impl AtmVarianceCurve {
    /// Constructs a flat ATM volatility term structure.
    #[must_use]
    pub fn flat(vol: Volatility) -> Self {
        let s = vol.value();
        let v = s * s;
        Self {
            times: vec![1.0],
            forward_vars: vec![v],
            cumulative_theta: vec![v],
            base_vol: s,
        }
    }

    /// Constructs a calendar-arbitrage-free curve from ATM implied volatility pillars `(T_k, sigma_k)`.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidSchedule`] for empty or non-increasing maturities, or
    /// [`DomainError::ArbitrageViolation`] if total variance `sigma_k^2 * T_k` fails to strictly
    /// increase across maturities.
    pub fn from_atm_vols(pillars: &[(f64, f64)]) -> Result<Self, DomainError> {
        if pillars.is_empty() {
            return Err(DomainError::InvalidSchedule {
                reason: "ATM variance curve must contain at least one pillar",
            });
        }

        let mut times = Vec::with_capacity(pillars.len());
        let mut forward_vars = Vec::with_capacity(pillars.len());
        let mut cumulative_theta = Vec::with_capacity(pillars.len());

        let mut prev_t = 0.0;
        let mut prev_theta = 0.0;

        for &(t, sigma) in pillars {
            let t = PositiveF64::new(t, "pillar_time")?.value();
            let sigma = Volatility::new(sigma)?.value();
            if t <= prev_t {
                return Err(DomainError::InvalidSchedule {
                    reason: "ATM variance curve pillar times must be strictly increasing",
                });
            }
            let theta = sigma * sigma * t;
            if theta <= prev_theta {
                return Err(DomainError::ArbitrageViolation {
                    reason: "ATM total variance sigma^2 * T must strictly increase with maturity",
                });
            }
            let fwd_var = (theta - prev_theta) / (t - prev_t);
            times.push(t);
            forward_vars.push(fwd_var);
            cumulative_theta.push(theta);
            prev_t = t;
            prev_theta = theta;
        }

        let base_vol = forward_vars[0].sqrt();
        Ok(Self {
            times,
            forward_vars,
            cumulative_theta,
            base_vol,
        })
    }

    /// Constructs a curve directly from piecewise-constant forward volatility pillars `(T_k, vol_k)`.
    ///
    /// # Errors
    /// Returns an error if `pillars` is empty, times are not strictly increasing and positive,
    /// or any volatility is invalid.
    pub fn from_forward_vols(pillars: &[(f64, f64)]) -> Result<Self, DomainError> {
        if pillars.is_empty() {
            return Err(DomainError::InvalidSchedule {
                reason: "ATM variance curve must contain at least one pillar",
            });
        }

        let mut times = Vec::with_capacity(pillars.len());
        let mut forward_vars = Vec::with_capacity(pillars.len());
        let mut cumulative_theta = Vec::with_capacity(pillars.len());

        let mut prev_t = 0.0;
        let mut acc_theta = 0.0;

        for &(t, sigma) in pillars {
            let t = PositiveF64::new(t, "pillar_time")?.value();
            let sigma = Volatility::new(sigma)?.value();
            if t <= prev_t {
                return Err(DomainError::InvalidSchedule {
                    reason: "ATM variance curve pillar times must be strictly increasing",
                });
            }
            let v = sigma * sigma;
            acc_theta += v * (t - prev_t);
            times.push(t);
            forward_vars.push(v);
            cumulative_theta.push(acc_theta);
            prev_t = t;
        }

        let base_vol = forward_vars[0].sqrt();
        Ok(Self {
            times,
            forward_vars,
            cumulative_theta,
            base_vol,
        })
    }

    /// Integrated ATM total variance `theta(T) = integral_0^T v(u) du` for validated `maturity`.
    #[inline]
    pub fn total_variance(&self, maturity: TimeToMaturity) -> f64 {
        self.total_variance_raw(maturity.years())
    }

    /// Internal hot-path total variance lookup on a validated non-negative time `t`.
    #[inline]
    pub(crate) fn total_variance_raw(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        if self.times.len() == 1 {
            return self.forward_vars[0] * t;
        }
        let idx = self.times.partition_point(|&tk| tk < t);
        if idx == 0 {
            self.forward_vars[0] * t
        } else if idx >= self.times.len() {
            let last = self.times.len() - 1;
            self.cumulative_theta[last] + self.forward_vars[last] * (t - self.times[last])
        } else {
            let prev = idx - 1;
            self.cumulative_theta[prev] + self.forward_vars[idx] * (t - self.times[prev])
        }
    }

    /// Instantaneous ATM forward variance `v(T) = theta'(T) > 0`.
    #[inline]
    pub fn forward_variance(&self, maturity: TimeToMaturity) -> f64 {
        self.forward_variance_raw(maturity.years())
    }

    /// Internal hot-path instantaneous ATM forward variance lookup on a validated non-negative `t`.
    #[inline]
    pub(crate) fn forward_variance_raw(&self, t: f64) -> f64 {
        if self.times.len() == 1 || t <= self.times[0] {
            return self.forward_vars[0];
        }
        let idx = self.times.partition_point(|&tk| tk < t);
        if idx >= self.forward_vars.len() {
            self.forward_vars[self.forward_vars.len() - 1]
        } else {
            self.forward_vars[idx]
        }
    }

    /// Effective ATM implied volatility `sqrt(theta(T) / T)` at `maturity`.
    #[inline]
    pub fn atm_vol(&self, maturity: TimeToMaturity) -> Volatility {
        let v = if maturity.is_expired() {
            self.base_vol
        } else {
            let t = maturity.years();
            (self.total_variance_raw(t) / t).sqrt()
        };
        Volatility::from_validated_raw(v.max(1e-12))
    }

    /// Short-end ATM forward volatility `sqrt(v(0+))`.
    #[inline]
    pub const fn base_atm_vol(&self) -> Volatility {
        Volatility::from_validated_raw(self.base_vol)
    }

    /// Internal raw short-end ATM forward volatility.
    #[inline]
    pub(crate) const fn base_atm_vol_raw(&self) -> f64 {
        self.base_vol
    }

    /// Pillar times `T_k`.
    #[inline]
    pub fn pillar_times(&self) -> &[f64] {
        &self.times
    }

    /// Shifts every forward volatility `sqrt(v_k)` by `delta_sigma`.
    ///
    /// # Errors
    /// Returns [`DomainError::NotPositive`] if any shifted forward volatility is `<= 0.0`.
    pub fn parallel_shift_vol(&self, delta_sigma: f64) -> Result<Self, DomainError> {
        let mut pillars = Vec::with_capacity(self.times.len());
        for (&t, &v) in self.times.iter().zip(&self.forward_vars) {
            let shifted = v.sqrt() + delta_sigma;
            let checked = Volatility::new(shifted)?.value();
            pillars.push((t, checked));
        }
        Self::from_forward_vols(&pillars)
    }

    /// Shifts every forward volatility `sqrt(v_k)` by `delta_sigma`, clamping each segment at `min_vol`.
    ///
    /// Used internally on extreme `SpotVsVol` grid rows so term-structured curves remain well-defined
    /// even when a low-vol grid row sits below the short-end differential.
    pub(crate) fn parallel_shift_vol_floored(&self, delta_sigma: f64, min_vol: f64) -> Self {
        let floor = min_vol.max(1e-6);
        let mut forward_vars = Vec::with_capacity(self.forward_vars.len());
        let mut cumulative_theta = Vec::with_capacity(self.times.len());
        let mut prev_t = 0.0;
        let mut acc = 0.0;

        for (&t, &v) in self.times.iter().zip(&self.forward_vars) {
            let s = (v.sqrt() + delta_sigma).max(floor);
            let vv = s * s;
            acc += vv * (t - prev_t);
            forward_vars.push(vv);
            cumulative_theta.push(acc);
            prev_t = t;
        }
        let base_vol = forward_vars[0].sqrt();
        Self {
            times: self.times.clone(),
            forward_vars,
            cumulative_theta,
            base_vol,
        }
    }

    /// Shifts the forward variance curve forward in valuation time by `dt`.
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Self {
        let shift = dt.years();
        if shift == 0.0 || self.times.len() == 1 {
            return self.clone();
        }

        let mut remaining_times = Vec::new();
        let mut remaining_vars = Vec::new();
        let mut remaining_theta = Vec::new();
        let mut prev_t = 0.0;
        let mut acc = 0.0;

        for (&t, &v) in self.times.iter().zip(&self.forward_vars) {
            if t > shift {
                let new_t = t - shift;
                acc += v * (new_t - prev_t);
                remaining_times.push(new_t);
                remaining_vars.push(v);
                remaining_theta.push(acc);
                prev_t = new_t;
            }
        }

        if remaining_times.is_empty() {
            let last_v = self.forward_vars[self.forward_vars.len() - 1];
            Self {
                times: vec![1.0],
                forward_vars: vec![last_v],
                cumulative_theta: vec![last_v],
                base_vol: last_v.sqrt(),
            }
        } else {
            let base_vol = remaining_vars[0].sqrt();
            Self {
                times: remaining_times,
                forward_vars: remaining_vars,
                cumulative_theta: remaining_theta,
                base_vol,
            }
        }
    }
}

/// Computes `f*(gamma) = sup_{theta > 0} theta^(1 - 2*gamma) / (1 + theta)^(2 - 2*gamma)`
/// for Gatheral-Jacquier (2014) Theorem 4.2.
#[inline]
fn ssvi_f_star(gamma: f64) -> f64 {
    if (0.5 - gamma).abs() < 1e-12 {
        1.0
    } else {
        let a = 1.0 - 2.0 * gamma;
        let b = 2.0 - 2.0 * gamma;
        a.powf(a) / b.powf(b)
    }
}

/// Validated power-law SSVI smile/skew parameters (Gatheral & Jacquier 2014):
/// `phi(theta) = eta * theta^(-gamma) * (1 + theta)^(gamma - 1)`.
///
/// Construction enforces analytical butterfly and calendar no-arbitrage bounds:
/// - `-1 < rho < 1`
/// - `eta >= 0` (`eta == 0` degenerates identically to flat vol)
/// - `0 < gamma <= 0.5`
/// - `eta * (1 + |rho|) < 4`
/// - `eta^2 * f*(gamma) * (1 + |rho|) <= 4`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsviParams {
    rho: f64,
    eta: f64,
    gamma: f64,
}

impl SsviParams {
    /// Creates validated arbitrage-free SSVI parameters.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`], [`DomainError::OutOfRange`], or
    /// [`DomainError::ArbitrageViolation`].
    pub fn new(rho: f64, eta: f64, gamma: f64) -> Result<Self, DomainError> {
        if !rho.is_finite() {
            return Err(DomainError::NotFinite {
                name: "ssvi_rho",
                value: rho,
            });
        }
        if !eta.is_finite() {
            return Err(DomainError::NotFinite {
                name: "ssvi_eta",
                value: eta,
            });
        }
        if !gamma.is_finite() {
            return Err(DomainError::NotFinite {
                name: "ssvi_gamma",
                value: gamma,
            });
        }
        if rho <= -1.0 || rho >= 1.0 {
            return Err(DomainError::OutOfRange {
                name: "ssvi_rho",
                range: "(-1.0, 1.0)",
                value: rho,
            });
        }
        if eta < 0.0 {
            return Err(DomainError::Negative {
                name: "ssvi_eta",
                value: eta,
            });
        }
        if gamma <= 0.0 || gamma > 0.5 {
            return Err(DomainError::OutOfRange {
                name: "ssvi_gamma",
                range: "(0.0, 0.5]",
                value: gamma,
            });
        }

        let one_plus_abs_rho = 1.0 + rho.abs();
        if eta * one_plus_abs_rho >= 4.0 - ARB_MARGIN {
            return Err(DomainError::ArbitrageViolation {
                reason: "SSVI Theorem 4.2 violated: eta * (1 + |rho|) must be < 4",
            });
        }
        let f_star = ssvi_f_star(gamma);
        if eta * eta * f_star * one_plus_abs_rho > 4.0 - ARB_MARGIN {
            return Err(DomainError::ArbitrageViolation {
                reason: "SSVI Theorem 4.2 violated: eta^2 * f*(gamma) * (1 + |rho|) must be <= 4",
            });
        }

        Ok(Self { rho, eta, gamma })
    }

    /// Safe upper bound for `eta` given `(rho, gamma)` so live UI sliders stay strictly
    /// arbitrage-free.
    #[must_use]
    pub fn max_arbitrage_free_eta(rho: f64, gamma: f64) -> f64 {
        let r = rho.clamp(-0.999, 0.999).abs();
        let g = gamma.clamp(1e-4, 0.5);
        let one_plus_r = 1.0 + r;
        let bound_lin = 4.0 / one_plus_r;
        let bound_quad = (4.0 / (ssvi_f_star(g) * one_plus_r)).sqrt();
        0.995 * bound_lin.min(bound_quad)
    }

    /// Flat smile (`eta = 0`).
    #[must_use]
    pub const fn flat() -> Self {
        Self {
            rho: 0.0,
            eta: 0.0,
            gamma: 0.5,
        }
    }

    /// Stylized equity index smile (`rho = -0.60, eta = 0.75, gamma = 0.50`).
    #[must_use]
    pub const fn reference_equity() -> Self {
        Self {
            rho: -0.60,
            eta: 0.75,
            gamma: 0.50,
        }
    }

    /// Evaluates the power-law mixing function `phi(theta) = eta * theta^(-gamma) * (1 + theta)^(gamma - 1)`.
    #[inline]
    pub(crate) fn phi(self, theta: f64) -> f64 {
        if self.eta == 0.0 {
            0.0
        } else if (self.gamma - 0.5).abs() < 1e-12 {
            self.eta / (theta * (1.0 + theta)).sqrt()
        } else {
            self.eta * theta.powf(-self.gamma) * (1.0 + theta).powf(self.gamma - 1.0)
        }
    }

    #[inline]
    pub const fn rho(self) -> f64 {
        self.rho
    }

    #[inline]
    pub const fn eta(self) -> f64 {
        self.eta
    }

    #[inline]
    pub const fn gamma(self) -> f64 {
        self.gamma
    }
}

/// Total variance `w(y, t)` and exact closed-form partial derivatives required by Dupire.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TotalVarianceJet {
    pub w: f64,
    pub dw_dy: f64,
    pub d2w_dy2: f64,
    pub dw_dt: f64,
}

/// Result of scanning an [`ImpliedVolSurface`] for calendar and butterfly arbitrage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceArbitrageReport {
    pub min_calendar_dw_dt: f64,
    pub min_butterfly_denom: f64,
    pub calendar_violations: usize,
    pub butterfly_violations: usize,
}

impl SurfaceArbitrageReport {
    #[inline]
    pub const fn is_arbitrage_free(&self) -> bool {
        self.calendar_violations == 0 && self.butterfly_violations == 0
    }
}

/// Arbitrage-free SSVI implied volatility surface parametrized over pure-spot log-moneyness `y`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpliedVolSurface {
    atm_curve: AtmVarianceCurve,
    params: SsviParams,
}

impl ImpliedVolSurface {
    /// Combines a validated ATM variance curve and SSVI smile parameters.
    #[must_use]
    pub const fn new(atm_curve: AtmVarianceCurve, params: SsviParams) -> Self {
        Self { atm_curve, params }
    }

    /// Flat implied volatility surface (`eta = 0`).
    #[must_use]
    pub fn flat(vol: Volatility) -> Self {
        Self {
            atm_curve: AtmVarianceCurve::flat(vol),
            params: SsviParams::flat(),
        }
    }

    /// Stylized negative-skew equity smile anchored at `atm_vol`.
    ///
    /// # Errors
    /// Returns [`DomainError`] only if internal constants fail validation (never happens).
    pub fn reference_equity_smile(atm_vol: Volatility) -> Result<Self, DomainError> {
        let s = atm_vol.value();
        let atm_curve = AtmVarianceCurve::from_atm_vols(&[
            (0.25, (s * 1.08).max(0.01)),
            (0.50, (s * 1.03).max(0.01)),
            (1.00, s),
            (2.00, (s * 0.96).max(0.01)),
        ])?;
        Ok(Self {
            atm_curve,
            params: SsviParams::reference_equity(),
        })
    }

    #[inline]
    pub const fn atm_curve(&self) -> &AtmVarianceCurve {
        &self.atm_curve
    }

    #[inline]
    pub const fn params(&self) -> SsviParams {
        self.params
    }

    /// Short-end ATM forward volatility.
    #[inline]
    pub const fn base_atm_vol(&self) -> Volatility {
        self.atm_curve.base_atm_vol()
    }

    #[inline]
    pub(crate) const fn base_atm_vol_raw(&self) -> f64 {
        self.atm_curve.base_atm_vol_raw()
    }

    /// Computes total variance `w(y, t)` and exact closed-form derivatives `dw/dy`, `d2w/dy2`,
    /// `dw/dt` using cancellation-free algebra in the deep wings.
    #[inline]
    pub fn total_variance_and_derivs(&self, y: f64, t: f64) -> TotalVarianceJet {
        let t_eff = t.max(TIME_FLOOR);
        let theta = self.atm_curve.total_variance_raw(t_eff).max(THETA_FLOOR);
        let theta_prime = self.atm_curve.forward_variance_raw(t_eff);

        if self.params.eta == 0.0 {
            return TotalVarianceJet {
                w: theta,
                dw_dy: 0.0,
                d2w_dy2: 0.0,
                dw_dt: theta_prime,
            };
        }

        let phi = self.params.phi(theta);
        let lambda = (1.0 - self.params.gamma) / (1.0 + theta);
        eval_ssvi_jet_from_slice(y, theta, theta_prime, phi, self.params.rho, lambda)
    }

    /// Implied volatility `sigma_imp(y, T) = sqrt(w(y, T) / T)`.
    #[inline]
    pub fn implied_vol_at_moneyness(&self, y: f64, maturity: TimeToMaturity) -> f64 {
        let t_eff = maturity.years().max(TIME_FLOOR);
        let jet = self.total_variance_and_derivs(y, t_eff);
        (jet.w / t_eff).max(0.0).sqrt()
    }

    /// Gatheral's butterfly-density denominator `g(y, t)` evaluated at Dupire log-moneyness `y_dupire`.
    #[inline]
    pub fn butterfly_denom(y_dupire: f64, jet: TotalVarianceJet) -> f64 {
        let inv_w = 1.0 / jet.w.max(THETA_FLOOR);
        let term1 = 1.0 - 0.5 * y_dupire * jet.dw_dy * inv_w;
        term1 * term1 - 0.25 * jet.dw_dy * jet.dw_dy * (inv_w + 0.25) + 0.5 * jet.d2w_dy2
    }

    /// Scans a uniform `(y, t)` grid for calendar (`dw/dt < 0`) and butterfly (`g(y, t) <= 0`)
    /// arbitrage.
    pub fn check_arbitrage(
        &self,
        y_range: (f64, f64),
        n_y: usize,
        t_axis: PositiveAxis,
    ) -> SurfaceArbitrageReport {
        let ny = n_y.max(2);
        let nt = t_axis.steps();
        let mut min_calendar_dw_dt = f64::INFINITY;
        let mut min_butterfly_denom = f64::INFINITY;
        let mut calendar_violations = 0usize;
        let mut butterfly_violations = 0usize;

        for it in 0..nt {
            let t = t_axis.value_at(it);
            for iy in 0..ny {
                let fy = (iy as f64) / ((ny - 1) as f64);
                let y = y_range.0 + fy * (y_range.1 - y_range.0);
                let jet = self.total_variance_and_derivs(y, t);
                let g = Self::butterfly_denom(y, jet);
                if jet.dw_dt < min_calendar_dw_dt {
                    min_calendar_dw_dt = jet.dw_dt;
                }
                if g < min_butterfly_denom {
                    min_butterfly_denom = g;
                }
                if jet.dw_dt < -1e-12 {
                    calendar_violations += 1;
                }
                if g <= 0.0 {
                    butterfly_violations += 1;
                }
            }
        }

        SurfaceArbitrageReport {
            min_calendar_dw_dt,
            min_butterfly_denom,
            calendar_violations,
            butterfly_violations,
        }
    }

    /// Returns a copy with all forward volatilities shifted in parallel by `delta_sigma`.
    ///
    /// # Errors
    /// Returns [`DomainError::NotPositive`] if any shifted volatility becomes `<= 0.0`.
    pub fn with_parallel_vol_shift(&self, delta_sigma: f64) -> Result<Self, DomainError> {
        Ok(Self {
            atm_curve: self.atm_curve.parallel_shift_vol(delta_sigma)?,
            params: self.params,
        })
    }

    /// Returns a copy with all forward volatilities shifted in parallel, floored at `min_vol`.
    pub(crate) fn with_parallel_vol_shift_floored(&self, delta_sigma: f64, min_vol: f64) -> Self {
        Self {
            atm_curve: self
                .atm_curve
                .parallel_shift_vol_floored(delta_sigma, min_vol),
            params: self.params,
        }
    }

    /// Returns a copy with replaced validated [`SsviParams`].
    #[must_use]
    pub fn with_params(&self, params: SsviParams) -> Self {
        Self {
            atm_curve: self.atm_curve.clone(),
            params,
        }
    }

    /// Returns a copy with skew `rho` shifted by `delta_rho` and re-validated.
    ///
    /// # Errors
    /// Returns [`DomainError`] if the shifted parameters violate bounds or Theorem 4.2.
    pub fn with_skew_shift(&self, delta_rho: f64) -> Result<Self, DomainError> {
        let params = SsviParams::new(
            self.params.rho + delta_rho,
            self.params.eta,
            self.params.gamma,
        )?;
        Ok(self.with_params(params))
    }

    /// Returns a copy with smile curvature `eta` shifted by `delta_eta` and re-validated.
    ///
    /// # Errors
    /// Returns [`DomainError`] if the shifted parameters violate bounds or Theorem 4.2.
    pub fn with_smile_shift(&self, delta_eta: f64) -> Result<Self, DomainError> {
        let params = SsviParams::new(
            self.params.rho,
            self.params.eta + delta_eta,
            self.params.gamma,
        )?;
        Ok(self.with_params(params))
    }

    /// Shifts the ATM variance term structure forward by `dt`.
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Self {
        Self {
            atm_curve: self.atm_curve.advance_time(dt),
            params: self.params,
        }
    }

    /// Calibrates an arbitrage-free SSVI surface from validated [`VolQuote`]s
    /// using deterministic Nelder-Mead optimization in pure-spot coordinates (Buehler 2006).
    ///
    /// # Errors
    /// Returns [`DomainError::CalibrationFailure`] if fewer than 3 quotes are supplied,
    /// market data cannot yield valid pure-spot coordinates, or optimization fails.
    pub fn calibrate_from_quotes(
        quotes: &[VolQuote],
        market: &MarketData,
    ) -> Result<(Self, CalibrationReport), DomainError> {
        calibrate_ssvi_from_quotes(quotes, market)
    }
}

/// Core cancellation-free SSVI slice evaluation used by both [`ImpliedVolSurface`] and
/// precomputed `LocalVolTimeSlice` kernels (zero `powf` calls here).
#[inline]
pub(crate) fn eval_ssvi_jet_from_slice(
    y: f64,
    theta: f64,
    theta_prime: f64,
    phi: f64,
    rho: f64,
    lambda: f64,
) -> TotalVarianceJet {
    let p = phi * y;
    let z = p + rho;
    let one_m_rho2 = 1.0 - rho * rho;
    let r = (z * z + one_m_rho2).sqrt();
    let rp = rho * p;
    let r_plus_rp = if rp >= 0.0 {
        r + rp
    } else {
        (one_m_rho2 * p * p + 2.0 * rp + 1.0) / (r - rp)
    };
    let w = (0.5 * theta * (1.0 + r_plus_rp)).max(THETA_FLOOR);
    let inv_r = 1.0 / r;
    let z_over_r = z * inv_r;
    let dw_dy = 0.5 * theta * phi * (rho + z_over_r);
    let inv_r3 = inv_r * inv_r * inv_r;
    let d2w_dy2 = 0.5 * theta * phi * phi * one_m_rho2 * inv_r3;
    let dw_dtheta = 0.5 * (1.0 + (1.0 + rp) * inv_r + lambda * p * (rho + z_over_r));
    let dw_dt = dw_dtheta * theta_prime;

    TotalVarianceJet {
        w,
        dw_dy,
        d2w_dy2,
        dw_dt,
    }
}

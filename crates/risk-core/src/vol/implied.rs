//! Arbitrage-free Gatheral & Jacquier (2014) SSVI implied volatility surface,
//! Black-76 pricing/inversion, and market-quote calibration.

use crate::{
    DomainError,
    instrument::OptionType,
    market::MarketData,
    math::{norm_cdf, norm_pdf},
    types::{PositiveF64, TimeAdvance, TimeToMaturity, Volatility},
};

const TIME_FLOOR: f64 = 1e-8;
const THETA_FLOOR: f64 = 1e-12;
const ARB_MARGIN: f64 = 1e-6;

/// Black-76 undiscounted-forward European option price:
/// - Call: `P(0, T) * (F * N(d1) - K * N(d2))`
/// - Put:  `P(0, T) * (K * N(-d2) - F * N(-d1))`
#[inline]
pub fn black76_price(
    option_type: OptionType,
    forward: f64,
    strike: f64,
    maturity: f64,
    discount_factor: f64,
    vol: f64,
) -> f64 {
    if maturity <= 0.0 || vol <= 0.0 {
        let intrinsic = match option_type {
            OptionType::Call => (forward - strike).max(0.0),
            OptionType::Put => (strike - forward).max(0.0),
        };
        return discount_factor * intrinsic;
    }
    let vol_sqrt_t = vol * maturity.sqrt();
    if vol_sqrt_t <= 1e-15 {
        let intrinsic = match option_type {
            OptionType::Call => (forward - strike).max(0.0),
            OptionType::Put => (strike - forward).max(0.0),
        };
        return discount_factor * intrinsic;
    }
    let d1 = ((forward / strike).ln() + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    match option_type {
        OptionType::Call => discount_factor * (forward * norm_cdf(d1) - strike * norm_cdf(d2)),
        OptionType::Put => discount_factor * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1)),
    }
}

#[inline]
fn black76_vega(forward: f64, strike: f64, maturity: f64, discount_factor: f64, vol: f64) -> f64 {
    let sqrt_t = maturity.sqrt();
    let vol_sqrt_t = vol * sqrt_t;
    if vol_sqrt_t <= 1e-15 {
        return 0.0;
    }
    let d1 = ((forward / strike).ln() + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
    discount_factor * forward * norm_pdf(d1) * sqrt_t
}

/// Inverts a European option price to its unique Black-76 implied volatility via
/// safeguarded Newton-Raphson with bisection fallback.
///
/// # Errors
/// Returns [`DomainError::ImpliedVolFailure`] if inputs are non-finite/non-positive,
/// `target_price` violates strict no-arbitrage bounds `(intrinsic, upper)`, or the solver
/// fails to converge.
pub fn black76_implied_vol(
    option_type: OptionType,
    forward: f64,
    strike: f64,
    maturity: f64,
    discount_factor: f64,
    target_price: f64,
) -> Result<Volatility, DomainError> {
    if !forward.is_finite()
        || !strike.is_finite()
        || !maturity.is_finite()
        || !discount_factor.is_finite()
        || !target_price.is_finite()
    {
        return Err(DomainError::ImpliedVolFailure {
            reason: "inputs must be finite",
        });
    }
    if forward <= 0.0 || strike <= 0.0 || maturity <= 0.0 || discount_factor <= 0.0 {
        return Err(DomainError::ImpliedVolFailure {
            reason: "forward, strike, maturity, and discount factor must be strictly positive",
        });
    }

    let intrinsic = discount_factor
        * match option_type {
            OptionType::Call => (forward - strike).max(0.0),
            OptionType::Put => (strike - forward).max(0.0),
        };
    let upper = discount_factor
        * match option_type {
            OptionType::Call => forward,
            OptionType::Put => strike,
        };

    if target_price <= intrinsic || target_price >= upper {
        return Err(DomainError::ImpliedVolFailure {
            reason: "target price violates strict Black-76 no-arbitrage bounds",
        });
    }

    let mut lo = 1e-8;
    let mut hi = 5.0;
    let mut f_lo =
        black76_price(option_type, forward, strike, maturity, discount_factor, lo) - target_price;
    if f_lo > 0.0 {
        // Price is indistinguishable from intrinsic below 1e-8 volatility.
        return Err(DomainError::ImpliedVolFailure {
            reason: "target price is below minimum resolvable volatility (1e-8)",
        });
    }
    if f_lo.abs() <= 1e-15 {
        return Volatility::new(lo);
    }

    let mut f_hi =
        black76_price(option_type, forward, strike, maturity, discount_factor, hi) - target_price;
    while f_hi < 0.0 && hi < 20.0 {
        lo = hi;
        f_lo = f_hi;
        hi = (hi * 2.0).min(20.0);
        f_hi = black76_price(option_type, forward, strike, maturity, discount_factor, hi)
            - target_price;
    }
    if f_hi < 0.0 {
        return Err(DomainError::ImpliedVolFailure {
            reason: "target price exceeds maximum volatility bracket (20.0)",
        });
    }

    let price_tol = 1e-14 * upper.max(1.0);
    // Start at Brenner-Subrahmanyam guess clamped inside bracket.
    let mut sigma = (2.0 * std::f64::consts::PI / maturity).sqrt() * (target_price / upper);
    if !sigma.is_finite() || sigma <= lo || sigma >= hi {
        sigma = f64::midpoint(lo, hi);
    }

    for _ in 0..100 {
        let diff = black76_price(
            option_type,
            forward,
            strike,
            maturity,
            discount_factor,
            sigma,
        ) - target_price;

        if diff.abs() <= price_tol || (hi - lo) <= 1e-12 * sigma.max(1.0) {
            return Volatility::new(sigma);
        }

        if diff < 0.0 {
            lo = sigma;
            let _ = f_lo;
            f_lo = diff;
        } else {
            hi = sigma;
            let _ = f_hi;
            f_hi = diff;
        }

        let vega = black76_vega(forward, strike, maturity, discount_factor, sigma);
        let newton = if vega > 1e-14 * upper {
            sigma - diff / vega
        } else {
            f64::NAN
        };

        sigma = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
    }

    Err(DomainError::ImpliedVolFailure {
        reason: "safeguarded Newton-bisection failed to converge within 100 iterations",
    })
}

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

    /// Integrated ATM total variance `theta(t) = integral_0^t v(u) du` for `t >= 0`.
    #[inline]
    pub fn total_variance(&self, t: f64) -> f64 {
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

    /// Instantaneous ATM forward variance `v(t) = theta'(t) > 0`.
    #[inline]
    pub fn forward_variance(&self, t: f64) -> f64 {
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
            (self.total_variance(t) / t).sqrt()
        };
        Volatility::from_validated_raw(v.max(1e-12))
    }

    /// Short-end ATM forward volatility `sqrt(v(0+))`.
    #[inline]
    pub const fn base_atm_vol(&self) -> f64 {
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

/// Single implied-volatility market quote for calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolQuote {
    pub strike: f64,
    pub maturity: f64,
    pub implied_vol: f64,
}

/// Diagnostics returned by [`ImpliedVolSurface::calibrate_from_quotes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationReport {
    pub rmse_vol: f64,
    pub max_abs_error_vol: f64,
    pub iterations: usize,
    pub arbitrage: SurfaceArbitrageReport,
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
        let params = SsviParams::reference_equity();
        // Verify parameters explicitly against Gatheral-Jacquier bounds.
        let _ = SsviParams::new(params.rho, params.eta, params.gamma)?;
        let atm_curve = AtmVarianceCurve::from_atm_vols(&[
            (0.25, (s * 1.08).max(0.01)),
            (0.50, (s * 1.03).max(0.01)),
            (1.00, s),
            (2.00, (s * 0.96).max(0.01)),
        ])?;
        Ok(Self { atm_curve, params })
    }

    #[inline]
    pub const fn atm_curve(&self) -> &AtmVarianceCurve {
        &self.atm_curve
    }

    #[inline]
    pub const fn params(&self) -> SsviParams {
        self.params
    }

    #[inline]
    pub const fn base_atm_vol(&self) -> f64 {
        self.atm_curve.base_vol
    }

    /// Computes total variance `w(y, t)` and exact closed-form derivatives `dw/dy`, `d2w/dy2`,
    /// `dw/dt` using cancellation-free algebra in the deep wings.
    #[inline]
    pub fn total_variance_and_derivs(&self, y: f64, t: f64) -> TotalVarianceJet {
        let t_eff = t.max(TIME_FLOOR);
        let theta = self.atm_curve.total_variance(t_eff).max(THETA_FLOOR);
        let theta_prime = self.atm_curve.forward_variance(t_eff);

        if self.params.eta == 0.0 {
            return TotalVarianceJet {
                w: theta,
                dw_dy: 0.0,
                d2w_dy2: 0.0,
                dw_dt: theta_prime,
            };
        }

        let phi = self.params.eta
            * theta.powf(-self.params.gamma)
            * (1.0 + theta).powf(self.params.gamma - 1.0);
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
        let w = jet.w.max(THETA_FLOOR);
        let term1 = 1.0 - y_dupire * jet.dw_dy / (2.0 * w);
        term1 * term1 - 0.25 * jet.dw_dy * jet.dw_dy * (1.0 / w + 0.25) + 0.5 * jet.d2w_dy2
    }

    /// Scans a uniform `(y, t)` grid for calendar (`dw/dt < 0`) and butterfly (`g(y, t) <= 0`)
    /// arbitrage.
    pub fn check_arbitrage(
        &self,
        y_range: (f64, f64),
        t_range: (f64, f64),
        n_y: usize,
        n_t: usize,
    ) -> SurfaceArbitrageReport {
        let ny = n_y.max(2);
        let nt = n_t.max(2);
        let mut min_calendar_dw_dt = f64::INFINITY;
        let mut min_butterfly_denom = f64::INFINITY;
        let mut calendar_violations = 0usize;
        let mut butterfly_violations = 0usize;

        for it in 0..nt {
            let ft = (it as f64) / ((nt - 1) as f64);
            let t = t_range.0 + ft * (t_range.1 - t_range.0);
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

    /// Calibrates an arbitrage-free SSVI surface from market implied-volatility quotes `(K, T, iv)`
    /// using deterministic Nelder-Mead optimization in pure-spot coordinates (Buehler 2006).
    ///
    /// # Errors
    /// Returns [`DomainError::CalibrationFailure`] if fewer than 3 quotes are supplied,
    /// market data cannot yield valid pure-spot coordinates, or optimization fails.
    pub fn calibrate_from_quotes(
        quotes: &[VolQuote],
        market: &MarketData,
    ) -> Result<(Self, CalibrationReport), DomainError> {
        let pure_quotes = convert_quotes_to_pure_spot(quotes, market)?;

        // Group quotes by maturity and estimate initial ATM total variances.
        let (maturities, initial_theta) = estimate_initial_atm_thetas(&pure_quotes)?;
        let base_curve = build_atm_curve_from_thetas(&maturities, &initial_theta)?;

        // Nelder-Mead in unconstrained 3D parameters: (rho_u, eta_u, gamma_u)
        // Mapped cleanly inside Theorem 4.2 bounds via smooth transforms.
        let objective = |x: [f64; 3], curve: &AtmVarianceCurve| -> f64 {
            let Some(params) = decode_ssvi_params(x) else {
                return 1e6;
            };
            let surf = Self::new(curve.clone(), params);
            let mut sum_sq = 0.0;
            for &(t, y, target_iv) in &pure_quotes {
                let jet = surf.total_variance_and_derivs(y, t);
                let model_iv = (jet.w / t.max(TIME_FLOOR)).max(0.0).sqrt();
                let diff = model_iv - target_iv;
                sum_sq += diff * diff;
            }
            sum_sq / (pure_quotes.len() as f64)
        };

        let init = encode_ssvi_params(SsviParams::reference_equity());
        let (best_x, iters1) = nelder_mead_3d(init, 250, 1e-9, |x| objective(x, &base_curve));
        let mut params = decode_ssvi_params(best_x).unwrap_or_else(SsviParams::reference_equity);

        // Short ATM theta refinement pass holding (rho, eta, gamma) fixed, then one more NM pass.
        let refined_theta = refine_atm_thetas(&maturities, &initial_theta, &pure_quotes, params);
        let refined_curve =
            build_atm_curve_from_thetas(&maturities, &refined_theta).unwrap_or(base_curve);
        let (best_x2, iters2) =
            nelder_mead_3d(best_x, 200, 1e-10, |x| objective(x, &refined_curve));
        if let Some(p2) = decode_ssvi_params(best_x2) {
            params = p2;
        }

        let final_theta = refine_atm_thetas(&maturities, &refined_theta, &pure_quotes, params);
        let final_curve =
            build_atm_curve_from_thetas(&maturities, &final_theta).unwrap_or(refined_curve);
        let surface = Self::new(final_curve, params);

        let mut sum_sq = 0.0;
        let mut max_abs = 0.0_f64;
        for &(t, y, target_iv) in &pure_quotes {
            let jet = surface.total_variance_and_derivs(y, t);
            let model_iv = (jet.w / t.max(TIME_FLOOR)).max(0.0).sqrt();
            let err = (model_iv - target_iv).abs();
            sum_sq += err * err;
            if err > max_abs {
                max_abs = err;
            }
        }
        let rmse_vol = (sum_sq / (pure_quotes.len() as f64)).sqrt();
        let min_t = maturities.first().copied().unwrap_or(0.1).max(0.05);
        let max_t = maturities.last().copied().unwrap_or(1.0).max(min_t + 0.1);
        let arbitrage = surface.check_arbitrage((-1.5, 1.5), (min_t, max_t), 41, 21);

        Ok((
            surface,
            CalibrationReport {
                rmse_vol,
                max_abs_error_vol: max_abs,
                iterations: iters1 + iters2,
                arbitrage,
            },
        ))
    }
}

fn convert_quotes_to_pure_spot(
    quotes: &[VolQuote],
    market: &MarketData,
) -> Result<Vec<(f64, f64, f64)>, DomainError> {
    if quotes.len() < 3 {
        return Err(DomainError::CalibrationFailure {
            reason: "at least 3 volatility quotes are required for SSVI calibration",
        });
    }

    let growth_at = |t: f64| -> f64 {
        (market.discount_curve.integral_raw(t) - market.borrow_curve.integral_raw(t)).exp()
    };
    let d_pv_0: f64 = market
        .dividends
        .as_slice()
        .iter()
        .map(|d| d.amount() / growth_at(d.ex_time()))
        .sum();
    let x0 = market.spot.value() - d_pv_0;
    if x0 <= 0.0 || !x0.is_finite() {
        return Err(DomainError::CalibrationFailure {
            reason: "spot minus total PV of discrete dividends must be strictly positive",
        });
    }

    let mut pure_quotes = Vec::with_capacity(quotes.len());
    for q in quotes {
        if !q.strike.is_finite()
            || !q.maturity.is_finite()
            || !q.implied_vol.is_finite()
            || q.strike <= 0.0
            || q.maturity <= 0.0
            || q.implied_vol <= 0.0
        {
            return Err(DomainError::CalibrationFailure {
                reason: "all quote fields (strike, maturity, implied_vol) must be finite and > 0",
            });
        }
        let g_t = growth_at(q.maturity);
        let f_x = x0 * g_t;
        let (y_pure, iv_pure) = if market.dividends.is_empty() {
            ((q.strike / f_x).ln(), q.implied_vol)
        } else {
            let d_pv_t: f64 = market
                .dividends
                .as_slice()
                .iter()
                .filter(|d| d.ex_time() > q.maturity)
                .map(|d| d.amount() / growth_at(d.ex_time()))
                .sum::<f64>()
                * g_t;
            let k_pure = q.strike - d_pv_t;
            if k_pure <= 0.0 {
                return Err(DomainError::CalibrationFailure {
                    reason: "quote strike must exceed future dividend PV for pure-spot conversion",
                });
            }
            let ttm = TimeToMaturity::new(q.maturity)?;
            let f_mkt = market.forward_price(ttm);
            let df = market.discount_curve.discount_factor(ttm).value();
            let call_px = black76_price(
                OptionType::Call,
                f_mkt,
                q.strike,
                q.maturity,
                df,
                q.implied_vol,
            );
            let iv_p = black76_implied_vol(OptionType::Call, f_x, k_pure, q.maturity, df, call_px)?
                .value();
            ((k_pure / f_x).ln(), iv_p)
        };
        pure_quotes.push((q.maturity, y_pure, iv_pure));
    }
    Ok(pure_quotes)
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
    let z_over_r = z / r;
    let dw_dy = 0.5 * theta * phi * (rho + z_over_r);
    let r3 = r * r * r;
    let d2w_dy2 = 0.5 * theta * phi * phi * one_m_rho2 / r3;
    let dw_dtheta = 0.5 * (1.0 + (1.0 + rp) / r + lambda * p * (rho + z_over_r));
    let dw_dt = dw_dtheta * theta_prime;

    TotalVarianceJet {
        w,
        dw_dy,
        d2w_dy2,
        dw_dt,
    }
}

fn estimate_initial_atm_thetas(
    pure_quotes: &[(f64, f64, f64)],
) -> Result<(Vec<f64>, Vec<f64>), DomainError> {
    let mut sorted = pure_quotes.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut maturities = Vec::new();
    let mut thetas = Vec::new();

    let mut idx = 0;
    while idx < sorted.len() {
        let t0 = sorted[idx].0;
        let mut slice = Vec::new();
        while idx < sorted.len() && (sorted[idx].0 - t0).abs() <= 1e-6 {
            slice.push((sorted[idx].1, sorted[idx].2 * sorted[idx].2 * t0));
            idx += 1;
        }
        slice.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Linearly interpolate total variance at y = 0 (or pick nearest quote).
        let theta_est = if slice.len() == 1 || slice[0].0 >= 0.0 {
            slice[0].1
        } else if slice[slice.len() - 1].0 <= 0.0 {
            slice[slice.len() - 1].1
        } else {
            let mut val = slice[0].1;
            for pair in slice.windows(2) {
                if pair[0].0 <= 0.0 && pair[1].0 >= 0.0 {
                    let frac = (0.0 - pair[0].0) / (pair[1].0 - pair[0].0).max(1e-12);
                    val = pair[0].1 + frac * (pair[1].1 - pair[0].1);
                    break;
                }
            }
            val
        };
        maturities.push(t0);
        thetas.push(theta_est.max(THETA_FLOOR));
    }

    // Enforce strict monotonicity across maturity buckets for initial guess.
    for i in 1..thetas.len() {
        if thetas[i] <= thetas[i - 1] {
            thetas[i] = thetas[i - 1] + 1e-4 * (maturities[i] - maturities[i - 1]).max(1e-3);
        }
    }

    if maturities.is_empty() {
        return Err(DomainError::CalibrationFailure {
            reason: "no maturity buckets found in quotes",
        });
    }
    Ok((maturities, thetas))
}

fn build_atm_curve_from_thetas(
    maturities: &[f64],
    thetas: &[f64],
) -> Result<AtmVarianceCurve, DomainError> {
    let mut pillars = Vec::with_capacity(maturities.len());
    let mut prev_theta = 0.0;
    for (&t, &th) in maturities.iter().zip(thetas) {
        let safe_th = th.max(prev_theta + 1e-8);
        pillars.push((t, (safe_th / t).sqrt()));
        prev_theta = safe_th;
    }
    AtmVarianceCurve::from_atm_vols(&pillars)
}

fn refine_atm_thetas(
    maturities: &[f64],
    thetas: &[f64],
    pure_quotes: &[(f64, f64, f64)],
    params: SsviParams,
) -> Vec<f64> {
    let mut out = thetas.to_vec();
    for (mi, &t_m) in maturities.iter().enumerate() {
        let mut sum_ratio = 0.0;
        let mut count = 0usize;
        let mut th = out[mi].max(THETA_FLOOR);
        for &(t, y, target_iv) in pure_quotes {
            if (t - t_m).abs() <= 1e-6 {
                let phi = params.eta * th.powf(-params.gamma) * (1.0 + th).powf(params.gamma - 1.0);
                let z = phi * y + params.rho;
                let r = (z * z + 1.0 - params.rho * params.rho).sqrt();
                let smile_mult = 0.5 * (1.0 + params.rho * phi * y + r);
                let target_w = target_iv * target_iv * t;
                if smile_mult > 1e-6 {
                    sum_ratio += target_w / smile_mult;
                    count += 1;
                }
            }
        }
        if count > 0 {
            th = (sum_ratio / (count as f64)).max(THETA_FLOOR);
            out[mi] = th;
        }
    }
    // Keep strictly increasing across maturities.
    for i in 1..out.len() {
        let min_next = out[i - 1] + 1e-6 * (maturities[i] - maturities[i - 1]).max(1e-3);
        if out[i] < min_next {
            out[i] = min_next;
        }
    }
    out
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    (pc / (1.0 - pc)).ln()
}

fn encode_ssvi_params(p: SsviParams) -> [f64; 3] {
    let rho_u = logit((p.rho + 0.99) / 1.98);
    let gamma_u = logit((p.gamma - 0.02) / 0.48);
    let max_eta = SsviParams::max_arbitrage_free_eta(p.rho, p.gamma);
    let eta_u = logit(p.eta / max_eta.max(1e-6));
    [rho_u, eta_u, gamma_u]
}

fn decode_ssvi_params(u: [f64; 3]) -> Option<SsviParams> {
    let rho = -0.99 + 1.98 * sigmoid(u[0]);
    let gamma = 0.02 + 0.48 * sigmoid(u[2]);
    let max_eta = SsviParams::max_arbitrage_free_eta(rho, gamma);
    let eta = (max_eta * 0.995) * sigmoid(u[1]);
    SsviParams::new(rho, eta, gamma).ok()
}

/// Deterministic 3D Nelder-Mead simplex optimizer (zero external dependencies, zero panics).
fn nelder_mead_3d<F: Fn([f64; 3]) -> f64>(
    x0: [f64; 3],
    max_iters: usize,
    tol: f64,
    f: F,
) -> ([f64; 3], usize) {
    let mut simplex = [
        (x0, f(x0)),
        ([x0[0] + 0.6, x0[1], x0[2]], 0.0),
        ([x0[0], x0[1] + 0.6, x0[2]], 0.0),
        ([x0[0], x0[1], x0[2] + 0.6], 0.0),
    ];
    for vertex in &mut simplex[1..] {
        vertex.1 = f(vertex.0);
    }

    let mut iters = 0;
    while iters < max_iters {
        iters += 1;
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        if (simplex[3].1 - simplex[0].1).abs() <= tol {
            break;
        }

        let mut c = [0.0; 3];
        for vertex in &simplex[..3] {
            for j in 0..3 {
                c[j] += vertex.0[j] / 3.0;
            }
        }
        let worst = simplex[3].0;
        let xr = [
            c[0] + (c[0] - worst[0]),
            c[1] + (c[1] - worst[1]),
            c[2] + (c[2] - worst[2]),
        ];
        let fr = f(xr);

        if fr < simplex[0].1 {
            let xe = [
                c[0] + 2.0 * (xr[0] - c[0]),
                c[1] + 2.0 * (xr[1] - c[1]),
                c[2] + 2.0 * (xr[2] - c[2]),
            ];
            let fe = f(xe);
            simplex[3] = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < simplex[2].1 {
            simplex[3] = (xr, fr);
        } else {
            let xc = if fr < simplex[3].1 {
                [
                    c[0] + 0.5 * (xr[0] - c[0]),
                    c[1] + 0.5 * (xr[1] - c[1]),
                    c[2] + 0.5 * (xr[2] - c[2]),
                ]
            } else {
                [
                    c[0] + 0.5 * (worst[0] - c[0]),
                    c[1] + 0.5 * (worst[1] - c[1]),
                    c[2] + 0.5 * (worst[2] - c[2]),
                ]
            };
            let fc = f(xc);
            if fc < simplex[3].1.min(fr) {
                simplex[3] = (xc, fc);
            } else {
                let best = simplex[0].0;
                for vertex in &mut simplex[1..] {
                    for j in 0..3 {
                        vertex.0[j] = best[j] + 0.5 * (vertex.0[j] - best[j]);
                    }
                    vertex.1 = f(vertex.0);
                }
            }
        }
    }

    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    (simplex[0].0, iters)
}

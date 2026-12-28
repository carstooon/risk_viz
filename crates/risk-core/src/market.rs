use crate::{
    DomainError,
    types::{
        DiscountFactor, NonNegativeF64, PositiveF64, Rate, Spot, TimeAdvance, TimeToMaturity,
        Volatility,
    },
    vol::implied::ImpliedVolSurface,
};

/// Deterministic term structure of continuously compounded piecewise-constant forward rates `r(t)`.
///
/// Given sorted pillars `[(t_1, r_1), ..., (t_n, r_n)]` with `0 < t_1 < ... < t_n`:
/// - For `t in [0, t_1]`, the instantaneous forward rate is `r_1`.
/// - For `t in (t_{k-1}, t_k]`, the instantaneous forward rate is `r_k`.
/// - For `t > t_n`, the last forward rate `r_n` extrapolates flatly.
///
/// Cumulative integrals at each pillar are precomputed at construction so discount factors,
/// effective zero rates, and instantaneous forward rates evaluate without allocations.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldCurve {
    /// Strictly increasing pillar times `t_k > 0`.
    times: Vec<f64>,
    /// Instantaneous forward rate `r_k` active on `(t_{k-1}, t_k]`.
    forward_rates: Vec<f64>,
    /// Cumulative integral `I_k = integral_0^{t_k} r(u) du`.
    cumulative_integrals: Vec<f64>,
}

impl YieldCurve {
    /// Constructs a flat curve with a constant continuously compounded rate.
    #[must_use]
    pub fn flat(rate: Rate) -> Self {
        let r = rate.value();
        Self {
            times: vec![1.0],
            forward_rates: vec![r],
            cumulative_integrals: vec![r],
        }
    }

    /// Constructs a curve from piecewise-constant forward rate pillars `(t_k, r_k)`.
    ///
    /// # Errors
    /// Returns an error if `pillars` is empty, times are not strictly increasing and positive,
    /// or any value is non-finite.
    pub fn from_forward_pillars(pillars: &[(f64, f64)]) -> Result<Self, DomainError> {
        if pillars.is_empty() {
            return Err(DomainError::InvalidSchedule {
                reason: "yield curve must contain at least one pillar",
            });
        }

        let mut times = Vec::with_capacity(pillars.len());
        let mut forward_rates = Vec::with_capacity(pillars.len());
        let mut cumulative_integrals = Vec::with_capacity(pillars.len());

        let mut prev_t = 0.0;
        let mut acc_integral = 0.0;

        for &(t, r) in pillars {
            let t = PositiveF64::new(t, "pillar_time")?.value();
            let r = Rate::new(r)?.value();
            if t <= prev_t {
                return Err(DomainError::InvalidSchedule {
                    reason: "yield curve pillar times must be strictly increasing",
                });
            }
            acc_integral += r * (t - prev_t);
            times.push(t);
            forward_rates.push(r);
            cumulative_integrals.push(acc_integral);
            prev_t = t;
        }

        Ok(Self {
            times,
            forward_rates,
            cumulative_integrals,
        })
    }

    /// Constructs a curve from continuously compounded zero-rate pillars `(t_k, z_k)`,
    /// where `P(0, t_k) = exp(-z_k * t_k)`.
    ///
    /// Forward rates on each segment `(t_{k-1}, t_k]` are inferred so that all input zero rates
    /// and discount factors are reproduced exactly.
    ///
    /// # Errors
    /// Returns an error if `pillars` is empty, times are not strictly increasing and positive,
    /// or any value is non-finite.
    pub fn from_zero_rates(pillars: &[(f64, f64)]) -> Result<Self, DomainError> {
        if pillars.is_empty() {
            return Err(DomainError::InvalidSchedule {
                reason: "yield curve must contain at least one pillar",
            });
        }

        let mut forward_pillars = Vec::with_capacity(pillars.len());
        let mut prev_t = 0.0;
        let mut prev_integral = 0.0;

        for &(t, z) in pillars {
            let t = PositiveF64::new(t, "pillar_time")?.value();
            let z = Rate::new(z)?.value();
            if t <= prev_t {
                return Err(DomainError::InvalidSchedule {
                    reason: "yield curve pillar times must be strictly increasing",
                });
            }
            let integral = z * t;
            let fwd = (integral - prev_integral) / (t - prev_t);
            forward_pillars.push((t, fwd));
            prev_t = t;
            prev_integral = integral;
        }

        Self::from_forward_pillars(&forward_pillars)
    }

    /// Instantaneous forward rate `r(t)` at time `t >= 0` (used per step in PDE solvers).
    #[inline]
    pub fn forward_rate(&self, t: TimeToMaturity) -> Rate {
        Rate::from_finite_raw(self.forward_rate_raw(t.years()))
    }

    /// Internal hot-path forward rate lookup on a validated non-negative time `t`.
    #[inline]
    pub(crate) fn forward_rate_raw(&self, t: f64) -> f64 {
        if self.times.len() == 1 || t <= self.times[0] {
            return self.forward_rates[0];
        }
        let idx = self.times.partition_point(|&tk| tk < t);
        if idx >= self.forward_rates.len() {
            self.forward_rates[self.forward_rates.len() - 1]
        } else {
            self.forward_rates[idx]
        }
    }

    /// Integral `integral_0^t r(u) du` for `t >= 0`.
    #[inline]
    pub fn integral(&self, t: TimeToMaturity) -> f64 {
        self.integral_raw(t.years())
    }

    /// Internal hot-path integral evaluation on a validated non-negative time `t`.
    #[inline]
    pub(crate) fn integral_raw(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        if self.times.len() == 1 {
            return self.forward_rates[0] * t;
        }

        let idx = self.times.partition_point(|&tk| tk < t);
        if idx == 0 {
            self.forward_rates[0] * t
        } else if idx >= self.times.len() {
            let last = self.times.len() - 1;
            self.cumulative_integrals[last] + self.forward_rates[last] * (t - self.times[last])
        } else {
            let prev = idx - 1;
            self.cumulative_integrals[prev] + self.forward_rates[idx] * (t - self.times[prev])
        }
    }

    /// Discount factor `P(0, t) = exp(-integral_0^t r(u) du)`.
    #[inline]
    pub fn discount_factor(&self, t: TimeToMaturity) -> DiscountFactor {
        DiscountFactor::from_integral(self.integral_raw(t.years()))
    }

    /// Effective continuously compounded zero rate `r_bar(T) = (1/T) * integral_0^T r(u) du`.
    ///
    /// At `T == 0`, returns the instantaneous short rate `r(0+)`.
    #[inline]
    pub fn zero_rate(&self, t: TimeToMaturity) -> Rate {
        let z = if t.is_expired() {
            self.forward_rates[0]
        } else {
            self.integral_raw(t.years()) / t.years()
        };
        Rate::from_finite_raw(z)
    }

    /// Returns a new curve shifted in parallel by `shift` (e.g., `+0.01` for +100 bps).
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if shifting overflows `f64`.
    pub fn parallel_shift(&self, shift: Rate) -> Result<Self, DomainError> {
        let delta = shift.value();
        let pillars: Vec<(f64, f64)> = self
            .times
            .iter()
            .zip(&self.forward_rates)
            .map(|(&t, &r)| (t, r + delta))
            .collect();
        Self::from_forward_pillars(&pillars)
    }

    /// Shifts the curve forward in valuation time by `dt` (`t -> t - dt`),
    /// preserving the forward rate structure for remaining maturities.
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Self {
        let shift = dt.years();
        if shift == 0.0 || self.times.len() == 1 {
            return self.clone();
        }

        let mut remaining_times = Vec::new();
        let mut remaining_fwds = Vec::new();
        let mut remaining_integrals = Vec::new();
        let mut prev_t = 0.0;
        let mut acc = 0.0;

        for (&t, &r) in self.times.iter().zip(&self.forward_rates) {
            if t > shift {
                let new_t = t - shift;
                acc += r * (new_t - prev_t);
                remaining_times.push(new_t);
                remaining_fwds.push(r);
                remaining_integrals.push(acc);
                prev_t = new_t;
            }
        }

        if remaining_times.is_empty() {
            let last_r = self.forward_rates[self.forward_rates.len() - 1];
            Self {
                times: vec![1.0],
                forward_rates: vec![last_r],
                cumulative_integrals: vec![last_r],
            }
        } else {
            Self {
                times: remaining_times,
                forward_rates: remaining_fwds,
                cumulative_integrals: remaining_integrals,
            }
        }
    }
}

/// Single discrete cash dividend paid at ex-dividend time `t_i > 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CashDividend {
    ex_time: PositiveF64,
    amount: NonNegativeF64,
}

impl CashDividend {
    /// Creates a validated discrete cash dividend.
    ///
    /// # Errors
    /// Returns an error if `ex_time <= 0.0`, `amount < 0.0`, or either value is non-finite.
    pub fn new(ex_time: f64, amount: f64) -> Result<Self, DomainError> {
        Ok(Self {
            ex_time: PositiveF64::new(ex_time, "dividend_ex_time")?,
            amount: NonNegativeF64::new(amount, "dividend_amount")?,
        })
    }

    #[inline]
    pub const fn ex_time(self) -> f64 {
        self.ex_time.value()
    }

    #[inline]
    pub const fn amount(self) -> f64 {
        self.amount.value()
    }

    /// Shifts this dividend earlier by `shift >= 0`, returning `None` once it has gone ex.
    #[inline]
    fn shift_earlier(self, shift: f64) -> Option<Self> {
        let rem = self.ex_time.value() - shift;
        PositiveF64::new(rem, "dividend_ex_time")
            .ok()
            .map(|ex_time| Self {
                ex_time,
                amount: self.amount,
            })
    }
}

/// Ordered schedule of discrete cash dividends `{(t_i, D_i)}` with `0 < t_1 < t_2 < ... < t_m`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DividendSchedule {
    dividends: Vec<CashDividend>,
}

impl DividendSchedule {
    /// Creates an empty dividend schedule.
    pub const fn empty() -> Self {
        Self {
            dividends: Vec::new(),
        }
    }

    /// Creates a validated strictly increasing dividend schedule.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidSchedule`] if ex-dividend times are not strictly increasing.
    pub fn new(dividends: Vec<CashDividend>) -> Result<Self, DomainError> {
        for pair in dividends.windows(2) {
            if pair[1].ex_time() <= pair[0].ex_time() {
                return Err(DomainError::InvalidSchedule {
                    reason: "dividend ex-times must be strictly increasing",
                });
            }
        }
        Ok(Self { dividends })
    }

    #[inline]
    pub fn as_slice(&self) -> &[CashDividend] {
        &self.dividends
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.dividends.is_empty()
    }

    /// Discounted cash-dividend adjustment for the analytical escrowed-dividend baseline.
    ///
    /// Under drift `(r(t) - q(t)) S` and cash jump `S -> S - D_i` at `t_i`, the exact PV of a
    /// forward contract `S_T - K` is:
    /// `V(S, 0) = P_q(0, T) * (S - sum_{0 < t_i <= T} D_i * P_r(0, t_i) / P_q(0, t_i)) - K * P_r(0, T)`.
    ///
    /// Returning `sum_{0 < t_i <= T} D_i * exp(-integral_0^{t_i} (r(u) - q(u)) du)` therefore keeps
    /// the analytical escrowed-spot model 100% consistent with Put-Call Parity and the 1D PDE drift.
    pub fn escrowed_adjustment(
        &self,
        maturity: TimeToMaturity,
        discount_curve: &YieldCurve,
        borrow_curve: &YieldCurve,
    ) -> f64 {
        self.escrowed_adjustment_raw(maturity.years(), discount_curve, borrow_curve)
    }

    /// Internal hot-path escrowed-dividend sum for a validated non-negative `tau`.
    #[inline]
    pub(crate) fn escrowed_adjustment_raw(
        &self,
        tau: f64,
        discount_curve: &YieldCurve,
        borrow_curve: &YieldCurve,
    ) -> f64 {
        self.dividends
            .iter()
            .take_while(|d| d.ex_time() <= tau)
            .map(|d| {
                let t = d.ex_time();
                let net_integral = discount_curve.integral_raw(t) - borrow_curve.integral_raw(t);
                d.amount() * (-net_integral).exp()
            })
            .sum()
    }

    /// Computes the escrowed spot `S_esc(T) = S - escrowed_adjustment(T)` used as the
    /// analytical M1 approximation for discrete cash dividends.
    ///
    /// # Errors
    /// Returns [`DomainError::NotPositive`] if discounted dividends meet or exceed `spot`.
    pub fn escrowed_spot(
        &self,
        spot: Spot,
        maturity: TimeToMaturity,
        discount_curve: &YieldCurve,
        borrow_curve: &YieldCurve,
    ) -> Result<Spot, DomainError> {
        let adj = self.escrowed_adjustment(maturity, discount_curve, borrow_curve);
        Spot::new(spot.value() - adj)
    }

    /// Advances valuation time by `dt`, dropping dividends that have already gone ex (`t_i <= dt`).
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Self {
        let shift = dt.years();
        if shift == 0.0 || self.dividends.is_empty() {
            return self.clone();
        }
        let dividends = self
            .dividends
            .iter()
            .filter_map(|d| d.shift_earlier(shift))
            .collect();
        Self { dividends }
    }
}

/// Complete single-underlying market state for pricing and scenario evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketData {
    pub spot: Spot,
    pub discount_curve: YieldCurve,
    pub borrow_curve: YieldCurve,
    pub dividends: DividendSchedule,
    pub flat_vol: Volatility,
    pub vol_surface: Option<ImpliedVolSurface>,
}

impl MarketData {
    /// Creates a new market state with zero continuous borrow yield and no discrete dividends.
    #[must_use]
    pub fn flat(spot: Spot, discount_rate: Rate, flat_vol: Volatility) -> Self {
        Self {
            spot,
            discount_curve: YieldCurve::flat(discount_rate),
            borrow_curve: YieldCurve::flat(Rate::ZERO),
            dividends: DividendSchedule::empty(),
            flat_vol,
            vol_surface: None,
        }
    }

    /// Attaches an arbitrage-free [`ImpliedVolSurface`] for Dupire Local Volatility pricing.
    #[must_use]
    pub fn with_vol_surface(mut self, vol_surface: ImpliedVolSurface) -> Self {
        self.vol_surface = Some(vol_surface);
        self
    }

    /// Exact forward price `F(0, T)` consistent with `discount_curve`, `borrow_curve`, and
    /// discrete cash dividends.
    pub fn forward_price(&self, maturity: TimeToMaturity) -> f64 {
        let t = maturity.years();
        let adj =
            self.dividends
                .escrowed_adjustment(maturity, &self.discount_curve, &self.borrow_curve);
        (self.spot.value() - adj) * self.pure_growth(t)
    }

    /// Cumulative deterministic growth factor `G(t) = exp(integral_0^t (r(u) - q(u)) du)`.
    #[inline]
    pub(crate) fn pure_growth(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        (self.discount_curve.integral_raw(t) - self.borrow_curve.integral_raw(t)).exp()
    }

    /// Total discounted discrete cash dividends at `t = 0`: `D_pv(0) = sum_{all t_i} D_i / G(t_i)`.
    #[inline]
    pub(crate) fn total_dividend_pv_0(&self) -> f64 {
        self.dividends
            .as_slice()
            .iter()
            .map(|d| d.amount() / self.pure_growth(d.ex_time()))
            .sum()
    }

    /// Present value at time `t` of remaining discrete cash dividends `t_i > t`:
    /// `D_pv(t) = G(t) * sum_{t_i > t} D_i / G(t_i)`.
    #[inline]
    pub(crate) fn remaining_dividend_pv_at(&self, t: f64) -> f64 {
        if self.dividends.is_empty() {
            return 0.0;
        }
        let sum: f64 = self
            .dividends
            .as_slice()
            .iter()
            .filter(|d| d.ex_time() > t)
            .map(|d| d.amount() / self.pure_growth(d.ex_time()))
            .sum();
        self.pure_growth(t) * sum
    }

    /// Returns a copy of `MarketData` with valuation time advanced by `dt`.
    ///
    /// Note: Spot is left unchanged here; callers modeling deterministic ex-dividend spot drops
    /// or scenario grids specify `spot` explicitly on the evaluation axis.
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Self {
        Self {
            spot: self.spot,
            discount_curve: self.discount_curve.advance_time(dt),
            borrow_curve: self.borrow_curve.advance_time(dt),
            dividends: self.dividends.advance_time(dt),
            flat_vol: self.flat_vol,
            vol_surface: self.vol_surface.as_ref().map(|s| s.advance_time(dt)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yield_curve_zero_rate_roundtrip_and_continuity() {
        let zero_pillars = [(0.25, 0.02), (1.0, 0.035), (2.0, 0.042), (5.0, 0.04)];
        let curve = YieldCurve::from_zero_rates(&zero_pillars).unwrap();

        // Every input zero rate and discount factor must be reproduced to machine precision.
        for &(t, z) in &zero_pillars {
            let ttm = TimeToMaturity::new(t).unwrap();
            let got_z = curve.zero_rate(ttm).value();
            assert!(
                (got_z - z).abs() < 1e-13,
                "zero rate mismatch at t={t}: got {got_z}, expected {z}"
            );
            let df = curve.discount_factor(ttm).value();
            let expected_df = (-z * t).exp();
            assert!((df - expected_df).abs() < 1e-13);
        }

        // Advancing time by dt must satisfy P(0, dt + tau) == P(0, dt) * P_shifted(0, tau).
        let dt = TimeAdvance::new(0.6).unwrap();
        let dt_ttm = TimeToMaturity::new(0.6).unwrap();
        let shifted = curve.advance_time(dt);
        for tau in [0.1, 0.4, 1.5, 6.0] {
            let lhs = curve
                .discount_factor(TimeToMaturity::new(dt.years() + tau).unwrap())
                .value();
            let rhs = curve.discount_factor(dt_ttm).value()
                * shifted
                    .discount_factor(TimeToMaturity::new(tau).unwrap())
                    .value();
            assert!(
                (lhs - rhs).abs() < 1e-13,
                "discount factor consistency failed at tau={tau}: lhs={lhs}, rhs={rhs}"
            );
        }
    }

    #[test]
    fn yield_curve_supports_negative_rates_and_rejects_invalid_pillars() {
        let neg = YieldCurve::flat(Rate::new(-0.005).unwrap());
        let df = neg.discount_factor(TimeToMaturity::new(2.0).unwrap());
        assert!(df.value() > 1.0);

        assert!(YieldCurve::from_forward_pillars(&[]).is_err());
        assert!(YieldCurve::from_forward_pillars(&[(1.0, 0.02), (0.5, 0.03)]).is_err());
        assert!(YieldCurve::from_forward_pillars(&[(0.0, 0.02)]).is_err());
    }

    #[test]
    fn dividend_schedule_validation_and_time_advance() {
        let d1 = CashDividend::new(0.25, 2.0).unwrap();
        let d2 = CashDividend::new(0.75, 2.5).unwrap();
        assert!(DividendSchedule::new(vec![d2, d1]).is_err());

        let sched = DividendSchedule::new(vec![d1, d2]).unwrap();
        let after_first = sched.advance_time(TimeAdvance::new(0.30).unwrap());
        assert_eq!(after_first.as_slice().len(), 1);
        assert!((after_first.as_slice()[0].ex_time() - 0.45).abs() < 1e-14);
        assert!((after_first.as_slice()[0].amount() - 2.5).abs() < 1e-14);
    }

    #[test]
    fn escrowed_forward_matches_discounting_with_borrow_yield() {
        let r_curve = YieldCurve::from_zero_rates(&[(0.5, 0.04), (1.0, 0.05)]).unwrap();
        let q_curve = YieldCurve::flat(Rate::new(0.015).unwrap());
        let divs = DividendSchedule::new(vec![CashDividend::new(0.5, 3.0).unwrap()]).unwrap();
        let mkt = MarketData {
            spot: Spot::new(100.0).unwrap(),
            discount_curve: r_curve.clone(),
            borrow_curve: q_curve.clone(),
            dividends: divs,
            flat_vol: Volatility::new(0.20).unwrap(),
            vol_surface: None,
        };

        let t = TimeToMaturity::new(1.0).unwrap();
        let t_half = TimeToMaturity::new(0.5).unwrap();
        let fwd = mkt.forward_price(t);
        // Forward from S=100 growing at (r-q) to t=0.5, dropping by 3.0, then growing to t=1.0:
        let g_0_half = (r_curve.integral(t_half) - q_curve.integral(t_half)).exp();
        let g_half_1 = ((r_curve.integral(t) - r_curve.integral(t_half))
            - (q_curve.integral(t) - q_curve.integral(t_half)))
        .exp();
        let expected_fwd = (100.0 * g_0_half - 3.0) * g_half_1;
        assert!((fwd - expected_fwd).abs() < 1e-12);
    }
}

//! Validated exotic and structured single-underlying instrument definitions for M3.
//!
//! Covers Vanilla, Cash-or-Nothing Digital, Barrier (Continuous & Discrete, Knock-Out & Knock-In,
//! with `AtHit` / `AtExpiry` rebate timing), and Reverse Convertible / Barrier Reverse Convertible.

use crate::{
    DomainError,
    market::MarketData,
    portfolio::{AnalyticKind, Greeks, PortfolioSoA},
    types::{BarrierLevel, NonNegativeF64, PositiveF64, Strike, TimeAdvance, TimeToMaturity},
};

const TIME_TOL: f64 = 1e-12;

/// Option payoff direction (`Call` or `Put`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptionType {
    Call,
    Put,
}

impl OptionType {
    pub const ALL: [Self; 2] = [Self::Call, Self::Put];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Call => "Call",
            Self::Put => "Put",
        }
    }
}

/// Barrier direction and knock-in / knock-out activation type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierKind {
    DownAndOut,
    DownAndIn,
    UpAndOut,
    UpAndIn,
}

impl BarrierKind {
    pub const ALL: [Self; 4] = [
        Self::DownAndOut,
        Self::DownAndIn,
        Self::UpAndOut,
        Self::UpAndIn,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::DownAndOut => "Down & Out",
            Self::DownAndIn => "Down & In",
            Self::UpAndOut => "Up & Out",
            Self::UpAndIn => "Up & In",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::DownAndOut => "D&O",
            Self::DownAndIn => "D&I",
            Self::UpAndOut => "U&O",
            Self::UpAndIn => "U&I",
        }
    }

    #[inline]
    pub const fn is_down(self) -> bool {
        matches!(self, Self::DownAndOut | Self::DownAndIn)
    }

    #[inline]
    pub const fn is_knock_out(self) -> bool {
        matches!(self, Self::DownAndOut | Self::UpAndOut)
    }

    /// Maps both `DownAndOut`/`DownAndIn` to `DownAndOut`, and `UpAndOut`/`UpAndIn` to `UpAndOut`.
    #[inline]
    #[must_use]
    pub const fn as_knock_out(self) -> Self {
        match self {
            Self::DownAndOut | Self::DownAndIn => Self::DownAndOut,
            Self::UpAndOut | Self::UpAndIn => Self::UpAndOut,
        }
    }
}

/// Timing convention for barrier rebate payments.
///
/// - For **Knock-Out** options: `AtHit` pays `rebate` immediately when the barrier is hit;
///   `AtExpiry` pays `rebate` at maturity `T` (so the live boundary value is `rebate * P_r(t, T)`).
/// - For **Knock-In** options: `rebate` is paid at expiry `T` if the barrier was never hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RebateTiming {
    AtHit,
    AtExpiry,
}

impl RebateTiming {
    pub const ALL: [Self; 2] = [Self::AtHit, Self::AtExpiry];

    pub const fn label(self) -> &'static str {
        match self {
            Self::AtHit => "At Hit",
            Self::AtExpiry => "At Expiry",
        }
    }
}

/// Ordered schedule of strictly positive discrete observation times `0 < t_1 < ... < t_k`.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationSchedule {
    times: Vec<f64>,
}

impl ObservationSchedule {
    /// Creates a validated strictly increasing observation schedule.
    ///
    /// # Errors
    /// Returns an error if `times` is empty, any time is non-finite or `<= 0.0`,
    /// or times are not strictly increasing.
    pub fn new(times: Vec<f64>) -> Result<Self, DomainError> {
        if times.is_empty() {
            return Err(DomainError::InvalidSchedule {
                reason: "observation schedule must contain at least one time",
            });
        }
        let mut prev = 0.0;
        for &t in &times {
            let t = PositiveF64::new(t, "observation_time")?.value();
            if t <= prev {
                return Err(DomainError::InvalidSchedule {
                    reason: "observation times must be strictly increasing",
                });
            }
            prev = t;
        }
        Ok(Self { times })
    }

    /// Generates `count` uniformly spaced observation dates ending at `maturity`
    /// (`t_j = maturity * j / count` for `j = 1..=count`).
    ///
    /// # Errors
    /// Returns an error if `count == 0` or `maturity == 0`.
    pub fn uniform(maturity: TimeToMaturity, count: usize) -> Result<Self, DomainError> {
        if count == 0 {
            return Err(DomainError::InvalidSchedule {
                reason: "observation count must be at least 1",
            });
        }
        if maturity.is_expired() {
            return Err(DomainError::InvalidSchedule {
                reason: "cannot create uniform observation schedule for zero maturity",
            });
        }
        let t_mat = maturity.years();
        let times = (1..=count)
            .map(|j| t_mat * (j as f64) / (count as f64))
            .collect();
        Ok(Self { times })
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.times
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Shifts all observation times earlier by `dt`, dropping dates that have already passed.
    ///
    /// Returns `None` if no future observation dates remain.
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Option<Self> {
        let shift = dt.years();
        if shift == 0.0 {
            return Some(self.clone());
        }
        let remaining: Vec<f64> = self
            .times
            .iter()
            .filter_map(|&t| {
                let rem = t - shift;
                if rem > TIME_TOL { Some(rem) } else { None }
            })
            .collect();
        if remaining.is_empty() {
            None
        } else {
            Some(Self { times: remaining })
        }
    }
}

/// Barrier monitoring convention (continuous vs. discrete observation dates).
#[derive(Debug, Clone, PartialEq)]
pub enum BarrierMonitoring {
    Continuous,
    Discrete(ObservationSchedule),
}

impl BarrierMonitoring {
    /// Shifts monitoring dates earlier by `dt`.
    ///
    /// If all discrete observation dates have passed, returns `None`.
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Option<Self> {
        match self {
            Self::Continuous => Some(Self::Continuous),
            Self::Discrete(sched) => sched.advance_time(dt).map(Self::Discrete),
        }
    }
}

/// Validated barrier option contract.
#[derive(Debug, Clone, PartialEq)]
pub struct BarrierOption {
    pub option_type: OptionType,
    pub barrier_kind: BarrierKind,
    pub strike: Strike,
    pub barrier: BarrierLevel,
    pub maturity: TimeToMaturity,
    pub monitoring: BarrierMonitoring,
    pub rebate: NonNegativeF64,
    pub rebate_timing: RebateTiming,
}

impl BarrierOption {
    /// Creates a validated barrier option.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidInstrument`] if any discrete observation time exceeds
    /// `maturity`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        option_type: OptionType,
        barrier_kind: BarrierKind,
        strike: Strike,
        barrier: BarrierLevel,
        maturity: TimeToMaturity,
        monitoring: BarrierMonitoring,
        rebate: NonNegativeF64,
        rebate_timing: RebateTiming,
    ) -> Result<Self, DomainError> {
        if let BarrierMonitoring::Discrete(ref sched) = monitoring
            && let Some(&last) = sched.as_slice().last()
            && last > maturity.years() + TIME_TOL
        {
            return Err(DomainError::InvalidInstrument {
                reason: "discrete barrier observation time exceeds maturity",
            });
        }
        Ok(Self {
            option_type,
            barrier_kind,
            strike,
            barrier,
            maturity,
            monitoring,
            rebate,
            rebate_timing,
        })
    }

    /// Advances valuation time by `dt` for a live (not-yet-knocked) barrier contract.
    ///
    /// Note: If a discrete barrier contract has no remaining observation dates left, it keeps an
    /// empty-equivalent sentinel by converting to `Continuous`? No — for a *live* Knock-Out with no
    /// remaining observation dates, it degenerates into a Vanilla; for a *live* Knock-In, it pays
    /// only the rebate at expiry. That distinction is handled via `Option<BarrierMonitoring>` in
    /// the solver via [`BarrierOption::advance_time_with_monitoring`].
    #[must_use]
    pub fn advance_time_with_monitoring(&self, dt: TimeAdvance) -> (Self, bool) {
        let new_mat = self.maturity.advance(dt);
        let (monitoring, has_remaining_obs) = match &self.monitoring {
            BarrierMonitoring::Continuous => (BarrierMonitoring::Continuous, true),
            BarrierMonitoring::Discrete(sched) => match sched.advance_time(dt) {
                Some(rem) => (BarrierMonitoring::Discrete(rem), true),
                None => (self.monitoring.clone(), false),
            },
        };
        (
            Self {
                option_type: self.option_type,
                barrier_kind: self.barrier_kind,
                strike: self.strike,
                barrier: self.barrier,
                maturity: new_mat,
                monitoring,
                rebate: self.rebate,
                rebate_timing: self.rebate_timing,
            },
            has_remaining_obs,
        )
    }
}

/// Single fixed coupon payment `(t_j, C_j)` with `t_j > 0` and `C_j >= 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CouponPayment {
    time: PositiveF64,
    amount: NonNegativeF64,
}

impl CouponPayment {
    /// Creates a validated coupon payment.
    ///
    /// # Errors
    /// Returns an error if `time <= 0.0`, `amount < 0.0`, or either value is non-finite.
    pub fn new(time: f64, amount: f64) -> Result<Self, DomainError> {
        Ok(Self {
            time: PositiveF64::new(time, "coupon_time")?,
            amount: NonNegativeF64::new(amount, "coupon_amount")?,
        })
    }

    #[inline]
    pub const fn time(self) -> f64 {
        self.time.value()
    }

    #[inline]
    pub const fn amount(self) -> f64 {
        self.amount.value()
    }
}

/// Ordered schedule of unconditional fixed coupon payments.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CouponSchedule {
    coupons: Vec<CouponPayment>,
}

impl CouponSchedule {
    pub const fn empty() -> Self {
        Self {
            coupons: Vec::new(),
        }
    }

    /// Creates a validated coupon schedule sorted by non-decreasing payment time.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidSchedule`] if payment times are not strictly increasing.
    pub fn new(coupons: Vec<CouponPayment>) -> Result<Self, DomainError> {
        for pair in coupons.windows(2) {
            if pair[1].time() <= pair[0].time() {
                return Err(DomainError::InvalidSchedule {
                    reason: "coupon payment times must be strictly increasing",
                });
            }
        }
        Ok(Self { coupons })
    }

    /// Single coupon paid at `maturity`.
    ///
    /// # Errors
    /// Returns an error if `maturity == 0` or `amount` is invalid.
    pub fn bullet(maturity: TimeToMaturity, amount: f64) -> Result<Self, DomainError> {
        if maturity.is_expired() {
            return Err(DomainError::InvalidSchedule {
                reason: "cannot create bullet coupon for zero maturity",
            });
        }
        Ok(Self {
            coupons: vec![CouponPayment::new(maturity.years(), amount)?],
        })
    }

    /// Periodic fixed coupons generated from an annualized simple rate `annual_rate`.
    ///
    /// # Errors
    /// Returns an error if `payments_per_year == 0`, `maturity == 0`, or `annual_rate < 0`.
    pub fn periodic(
        notional: PositiveF64,
        annual_rate: NonNegativeF64,
        maturity: TimeToMaturity,
        payments_per_year: usize,
    ) -> Result<Self, DomainError> {
        if payments_per_year == 0 {
            return Err(DomainError::InvalidSchedule {
                reason: "payments_per_year must be at least 1",
            });
        }
        if maturity.is_expired() {
            return Err(DomainError::InvalidSchedule {
                reason: "cannot create coupon schedule for zero maturity",
            });
        }
        let t_mat = maturity.years();
        let period = 1.0 / (payments_per_year as f64);
        #[allow(clippy::cast_sign_loss)]
        let full_count = (t_mat / period + 1e-9).floor().max(0.0) as usize;
        let count = full_count.max(1);
        let coupon_amount = notional.value() * annual_rate.value() * (t_mat / count as f64);

        let coupons = (1..=count)
            .map(|j| {
                let t = t_mat * (j as f64) / (count as f64);
                CouponPayment::new(t, coupon_amount)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self { coupons })
    }

    #[inline]
    pub fn as_slice(&self) -> &[CouponPayment] {
        &self.coupons
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coupons.is_empty()
    }

    /// Shifts all coupons earlier by `dt`, dropping coupons that have already been paid (`t <= dt`).
    #[must_use]
    pub fn advance_time(&self, dt: TimeAdvance) -> Self {
        let shift = dt.years();
        if shift == 0.0 || self.coupons.is_empty() {
            return self.clone();
        }
        let coupons = self
            .coupons
            .iter()
            .filter_map(|c| {
                let rem = c.time() - shift;
                if rem > TIME_TOL {
                    CouponPayment::new(rem, c.amount()).ok()
                } else {
                    None
                }
            })
            .collect();
        Self { coupons }
    }
}

/// Validated Reverse Convertible (or Barrier Reverse Convertible when `knock_in_barrier` is `Some`).
///
/// Payoff decomposition (long investor perspective; issuer holds negative quantity):
/// `RC = ZeroCouponBond(notional, T) + sum_j Coupon_j * P_r(0, t_j) - (notional / strike) * Put`
/// where `Put` is either a Vanilla Put (standard RC) or a Down-and-In Put (BRC).
#[derive(Debug, Clone, PartialEq)]
pub struct ReverseConvertible {
    pub notional: PositiveF64,
    pub strike: Strike,
    pub maturity: TimeToMaturity,
    pub coupons: CouponSchedule,
    pub knock_in_barrier: Option<(BarrierLevel, BarrierMonitoring)>,
}

impl ReverseConvertible {
    /// Creates a validated Reverse Convertible or Barrier Reverse Convertible.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidInstrument`] if any coupon or discrete barrier observation
    /// time exceeds `maturity`.
    pub fn new(
        notional: PositiveF64,
        strike: Strike,
        maturity: TimeToMaturity,
        coupons: CouponSchedule,
        knock_in_barrier: Option<(BarrierLevel, BarrierMonitoring)>,
    ) -> Result<Self, DomainError> {
        let t_mat = maturity.years();
        if let Some(last_c) = coupons.as_slice().last()
            && last_c.time() > t_mat + TIME_TOL
        {
            return Err(DomainError::InvalidInstrument {
                reason: "coupon payment time exceeds Reverse Convertible maturity",
            });
        }
        if let Some((_, BarrierMonitoring::Discrete(ref sched))) = knock_in_barrier
            && let Some(&last_o) = sched.as_slice().last()
            && last_o > t_mat + TIME_TOL
        {
            return Err(DomainError::InvalidInstrument {
                reason: "discrete barrier observation time exceeds Reverse Convertible maturity",
            });
        }
        Ok(Self {
            notional,
            strike,
            maturity,
            coupons,
            knock_in_barrier,
        })
    }

    /// Standard Reverse Convertible with a single bullet coupon at maturity (`notional * rate * T`).
    ///
    /// # Errors
    /// Returns [`DomainError`] if parameters are invalid.
    pub fn standard(
        notional: PositiveF64,
        strike: Strike,
        maturity: TimeToMaturity,
        annual_coupon_rate: NonNegativeF64,
    ) -> Result<Self, DomainError> {
        let coupons = if maturity.is_expired() {
            CouponSchedule::empty()
        } else {
            CouponSchedule::bullet(
                maturity,
                notional.value() * annual_coupon_rate.value() * maturity.years(),
            )?
        };
        Self::new(notional, strike, maturity, coupons, None)
    }

    /// Barrier Reverse Convertible (BRC) with a bullet coupon and a Down-and-In Put barrier.
    ///
    /// # Errors
    /// Returns [`DomainError`] if parameters are invalid.
    pub fn barrier(
        notional: PositiveF64,
        strike: Strike,
        maturity: TimeToMaturity,
        annual_coupon_rate: NonNegativeF64,
        barrier: BarrierLevel,
        monitoring: BarrierMonitoring,
    ) -> Result<Self, DomainError> {
        let coupons = if maturity.is_expired() {
            CouponSchedule::empty()
        } else {
            CouponSchedule::bullet(
                maturity,
                notional.value() * annual_coupon_rate.value() * maturity.years(),
            )?
        };
        Self::new(
            notional,
            strike,
            maturity,
            coupons,
            Some((barrier, monitoring)),
        )
    }

    /// Conversion ratio `notional / strike` multiplying the embedded short put.
    #[inline]
    pub fn put_ratio(&self) -> f64 {
        self.notional.value() / self.strike.value()
    }

    /// Returns the embedded Put instrument (Vanilla Put for RC, Down-and-In Put for BRC).
    pub fn embedded_put(&self) -> Instrument {
        match &self.knock_in_barrier {
            None => Instrument::Vanilla {
                option_type: OptionType::Put,
                strike: self.strike,
                maturity: self.maturity,
            },
            Some((barrier, monitoring)) => Instrument::Barrier(BarrierOption {
                option_type: OptionType::Put,
                barrier_kind: BarrierKind::DownAndIn,
                strike: self.strike,
                barrier: *barrier,
                maturity: self.maturity,
                monitoring: monitoring.clone(),
                rebate: NonNegativeF64::ZERO,
                rebate_timing: RebateTiming::AtExpiry,
            }),
        }
    }

    /// Exact analytical PV and Theta of the unconditional principal redemption + fixed coupons
    /// at valuation time `t_0 + time_advance`.
    ///
    /// All spot/vol sensitivities are identically zero. At exact expiry (`rem_t == 0`), the
    /// investor receives `notional` (plus any coupon scheduled exactly at `maturity`), with
    /// zero remaining Theta.
    pub fn bond_and_coupon_greeks(&self, market: &MarketData, time_advance: TimeAdvance) -> Greeks {
        let shift = time_advance.years();
        let rem_t = (self.maturity.years() - shift).max(0.0);

        if rem_t <= 0.0 {
            // Note: once strictly past maturity (shift > maturity + tol), coupons/principal are
            // already settled; at exact maturity (rem_t == 0), principal redeems.
            return Greeks {
                pv: self.notional.value(),
                ..Greeks::ZERO
            };
        }

        let shifted_curve = market.discount_curve.advance_time(time_advance);
        let r0 = shifted_curve.forward_rate_raw(0.0);
        let principal_pv = self.notional.value() * (-shifted_curve.integral_raw(rem_t)).exp();

        let mut coupons_pv = 0.0;
        for c in self.coupons.as_slice() {
            let ct = c.time() - shift;
            if ct > TIME_TOL {
                coupons_pv += c.amount() * (-shifted_curve.integral_raw(ct)).exp();
            }
        }

        let pv = principal_pv + coupons_pv;
        Greeks {
            pv,
            theta: r0 * pv,
            ..Greeks::ZERO
        }
    }
}

/// Unified single-underlying instrument enum supported by the M3 1D-PDE engine.
#[derive(Debug, Clone, PartialEq)]
pub enum Instrument {
    Vanilla {
        option_type: OptionType,
        strike: Strike,
        maturity: TimeToMaturity,
    },
    Digital {
        option_type: OptionType,
        strike: Strike,
        maturity: TimeToMaturity,
    },
    Barrier(BarrierOption),
    ReverseConvertible(ReverseConvertible),
}

impl Instrument {
    /// Returns `true` for path-dependent / structured instruments requiring the PDE engine.
    #[inline]
    pub const fn is_exotic(&self) -> bool {
        matches!(self, Self::Barrier(_) | Self::ReverseConvertible(_))
    }

    /// Converts an M1 [`AnalyticKind`] leg specification into an [`Instrument`].
    #[must_use]
    pub const fn from_analytic(
        kind: AnalyticKind,
        strike: Strike,
        maturity: TimeToMaturity,
    ) -> Self {
        match kind {
            AnalyticKind::VanillaCall => Self::Vanilla {
                option_type: OptionType::Call,
                strike,
                maturity,
            },
            AnalyticKind::VanillaPut => Self::Vanilla {
                option_type: OptionType::Put,
                strike,
                maturity,
            },
            AnalyticKind::DigitalCall => Self::Digital {
                option_type: OptionType::Call,
                strike,
                maturity,
            },
            AnalyticKind::DigitalPut => Self::Digital {
                option_type: OptionType::Put,
                strike,
                maturity,
            },
        }
    }

    /// Attempts to convert back to an M1 [`AnalyticKind`] tuple if this instrument is analytic.
    #[must_use]
    pub const fn as_analytic(&self) -> Option<(AnalyticKind, Strike, TimeToMaturity)> {
        match *self {
            Self::Vanilla {
                option_type: OptionType::Call,
                strike,
                maturity,
            } => Some((AnalyticKind::VanillaCall, strike, maturity)),
            Self::Vanilla {
                option_type: OptionType::Put,
                strike,
                maturity,
            } => Some((AnalyticKind::VanillaPut, strike, maturity)),
            Self::Digital {
                option_type: OptionType::Call,
                strike,
                maturity,
            } => Some((AnalyticKind::DigitalCall, strike, maturity)),
            Self::Digital {
                option_type: OptionType::Put,
                strike,
                maturity,
            } => Some((AnalyticKind::DigitalPut, strike, maturity)),
            Self::Barrier(_) | Self::ReverseConvertible(_) => None,
        }
    }

    /// Short human-readable label for tables and logs.
    pub const fn kind_label(&self) -> &'static str {
        match self {
            Self::Vanilla {
                option_type: OptionType::Call,
                ..
            } => "Vanilla Call",
            Self::Vanilla {
                option_type: OptionType::Put,
                ..
            } => "Vanilla Put",
            Self::Digital {
                option_type: OptionType::Call,
                ..
            } => "Digital Call",
            Self::Digital {
                option_type: OptionType::Put,
                ..
            } => "Digital Put",
            Self::Barrier(_) => "Barrier",
            Self::ReverseConvertible(rc) => {
                if rc.knock_in_barrier.is_some() {
                    "BRC"
                } else {
                    "RevConv"
                }
            }
        }
    }
}

/// Validated instrument position (`quantity > 0` long, `quantity < 0` short).
#[derive(Debug, Clone, PartialEq)]
pub struct Position {
    pub instrument: Instrument,
    pub quantity: f64,
}

impl Position {
    /// Creates a validated position.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `quantity` is non-finite.
    pub fn new(instrument: Instrument, quantity: f64) -> Result<Self, DomainError> {
        if !quantity.is_finite() {
            return Err(DomainError::NotFinite {
                name: "quantity",
                value: quantity,
            });
        }
        Ok(Self {
            instrument,
            quantity,
        })
    }
}

/// Unified single-underlying portfolio supporting both analytical and PDE/exotic instruments.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Portfolio {
    positions: Vec<Position>,
    underlying_shares: f64,
    cash: f64,
}

impl Portfolio {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            positions: Vec::with_capacity(capacity),
            underlying_shares: 0.0,
            cash: 0.0,
        }
    }

    /// Adds a pre-validated [`Position`].
    pub fn push_position(&mut self, position: Position) {
        self.positions.push(position);
    }

    /// Adds a validated instrument position (`quantity > 0` long, `quantity < 0` short).
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `quantity` is non-finite.
    pub fn add_position(
        &mut self,
        instrument: Instrument,
        quantity: f64,
    ) -> Result<(), DomainError> {
        self.positions.push(Position::new(instrument, quantity)?);
        Ok(())
    }

    /// Adds a linear underlying share position.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `shares` is non-finite.
    pub fn add_underlying(&mut self, shares: f64) -> Result<(), DomainError> {
        if !shares.is_finite() {
            return Err(DomainError::NotFinite {
                name: "underlying_shares",
                value: shares,
            });
        }
        self.underlying_shares += shares;
        Ok(())
    }

    /// Adds a static cash offset.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `amount` is non-finite.
    pub fn add_cash(&mut self, amount: f64) -> Result<(), DomainError> {
        if !amount.is_finite() {
            return Err(DomainError::NotFinite {
                name: "cash",
                value: amount,
            });
        }
        self.cash += amount;
        Ok(())
    }

    #[inline]
    pub fn positions(&self) -> &[Position] {
        &self.positions
    }

    #[inline]
    pub const fn underlying_shares(&self) -> f64 {
        self.underlying_shares
    }

    #[inline]
    pub const fn cash(&self) -> f64 {
        self.cash
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty() && self.underlying_shares == 0.0 && self.cash == 0.0
    }

    /// Returns `true` if any position requires the 1D-PDE engine.
    #[inline]
    pub fn has_exotics(&self) -> bool {
        self.positions.iter().any(|p| p.instrument.is_exotic())
    }

    /// Converts this portfolio into an analytical [`PortfolioSoA`] if all legs are Vanilla/Digital.
    #[must_use]
    pub fn try_to_soa(&self) -> Option<PortfolioSoA> {
        let mut soa = PortfolioSoA::with_capacity(self.positions.len());
        for pos in &self.positions {
            let (kind, strike, maturity) = pos.instrument.as_analytic()?;
            soa.add_option(kind, strike, maturity, pos.quantity).ok()?;
        }
        soa.add_underlying(self.underlying_shares).ok()?;
        soa.add_cash(self.cash).ok()?;
        Some(soa)
    }
}

impl From<&PortfolioSoA> for Portfolio {
    fn from(soa: &PortfolioSoA) -> Self {
        let kinds = soa.kinds();
        let strikes = soa.strikes();
        let maturities = soa.maturities();
        let quantities = soa.quantities();

        let mut pf = Self::with_capacity(kinds.len());
        for i in 0..kinds.len() {
            if let (Ok(strike), Ok(maturity)) =
                (Strike::new(strikes[i]), TimeToMaturity::new(maturities[i]))
            {
                pf.push_position(Position {
                    instrument: Instrument::from_analytic(kinds[i], strike, maturity),
                    quantity: quantities[i],
                });
            }
        }
        pf.underlying_shares = soa.underlying_shares();
        pf.cash = soa.cash();
        pf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic::reference_market;

    #[test]
    fn observation_and_coupon_schedule_validation_and_advance() {
        assert!(ObservationSchedule::new(vec![]).is_err());
        assert!(ObservationSchedule::new(vec![0.0]).is_err());
        assert!(ObservationSchedule::new(vec![0.5, 0.5]).is_err());
        assert!(ObservationSchedule::new(vec![0.6, 0.4]).is_err());

        let t = TimeToMaturity::new(1.0).unwrap();
        let obs = ObservationSchedule::uniform(t, 4).unwrap();
        assert_eq!(obs.as_slice().len(), 4);
        assert!((obs.as_slice()[0] - 0.25).abs() < 1e-14);
        assert!((obs.as_slice()[3] - 1.0).abs() < 1e-14);

        let after_q1 = obs.advance_time(TimeAdvance::new(0.30).unwrap()).unwrap();
        assert_eq!(after_q1.len(), 3);
        assert!((after_q1.as_slice()[0] - 0.20).abs() < 1e-14);
        assert!(obs.advance_time(TimeAdvance::new(1.0).unwrap()).is_none());

        let notional = PositiveF64::new(1000.0, "notional").unwrap();
        let rate = NonNegativeF64::new(0.08, "coupon").unwrap();
        let coups = CouponSchedule::periodic(notional, rate, t, 2).unwrap();
        assert_eq!(coups.as_slice().len(), 2);
        assert!((coups.as_slice()[0].amount() - 40.0).abs() < 1e-12);
        let coups_after = coups.advance_time(TimeAdvance::new(0.6).unwrap());
        assert_eq!(coups_after.as_slice().len(), 1);
    }

    #[test]
    fn barrier_and_rc_reject_events_past_maturity() {
        let strike = Strike::new(100.0).unwrap();
        let barrier = BarrierLevel::new(80.0).unwrap();
        let mat = TimeToMaturity::new(0.5).unwrap();
        let late_obs = ObservationSchedule::new(vec![0.25, 0.75]).unwrap();

        let err = BarrierOption::new(
            OptionType::Put,
            BarrierKind::DownAndOut,
            strike,
            barrier,
            mat,
            BarrierMonitoring::Discrete(late_obs.clone()),
            NonNegativeF64::ZERO,
            RebateTiming::AtExpiry,
        )
        .unwrap_err();
        assert!(matches!(err, DomainError::InvalidInstrument { .. }));

        let notional = PositiveF64::new(1000.0, "notional").unwrap();
        let late_coupon =
            CouponSchedule::new(vec![CouponPayment::new(0.75, 50.0).unwrap()]).unwrap();
        assert!(ReverseConvertible::new(notional, strike, mat, late_coupon, None).is_err());
        assert!(
            ReverseConvertible::new(
                notional,
                strike,
                mat,
                CouponSchedule::empty(),
                Some((barrier, BarrierMonitoring::Discrete(late_obs))),
            )
            .is_err()
        );
    }

    #[test]
    fn rc_bond_and_coupon_theta_matches_finite_difference() {
        let mkt = reference_market().unwrap();
        let notional = PositiveF64::new(1000.0, "notional").unwrap();
        let strike = Strike::new(100.0).unwrap();
        let mat = TimeToMaturity::new(1.0).unwrap();
        let coupons = CouponSchedule::periodic(
            notional,
            NonNegativeF64::new(0.09, "coupon").unwrap(),
            mat,
            4,
        )
        .unwrap();
        let rc = ReverseConvertible::new(notional, strike, mat, coupons, None).unwrap();

        let g0 = rc.bond_and_coupon_greeks(&mkt, TimeAdvance::ZERO);
        let dt = 1e-6;
        let g1 = rc.bond_and_coupon_greeks(&mkt, TimeAdvance::new(dt).unwrap());
        let fd_theta = (g1.pv - g0.pv) / dt;
        assert!(
            (g0.theta - fd_theta).abs() / g0.theta.abs().max(1.0) < 1e-5,
            "RC bond theta mismatch: analytic={}, fd={fd_theta}",
            g0.theta
        );
        // Spot/vol sensitivities must be zero
        assert_eq!(g0.delta, 0.0);
        assert_eq!(g0.vega, 0.0);
    }

    #[test]
    fn portfolio_soa_roundtrip_and_exotic_detection() {
        let mut soa = PortfolioSoA::new();
        soa.add_option(
            AnalyticKind::VanillaCall,
            Strike::new(100.0).unwrap(),
            TimeToMaturity::new(1.0).unwrap(),
            3.0,
        )
        .unwrap();
        soa.add_underlying(-1.5).unwrap();
        soa.add_cash(12.0).unwrap();

        let mut pf = Portfolio::from(&soa);
        assert!(!pf.has_exotics());
        assert_eq!(pf.try_to_soa(), Some(soa));

        let brc = ReverseConvertible::barrier(
            PositiveF64::new(1000.0, "notional").unwrap(),
            Strike::new(100.0).unwrap(),
            TimeToMaturity::new(1.0).unwrap(),
            NonNegativeF64::new(0.08, "coupon").unwrap(),
            BarrierLevel::new(80.0).unwrap(),
            BarrierMonitoring::Continuous,
        )
        .unwrap();
        pf.add_position(Instrument::ReverseConvertible(brc), -1.0)
            .unwrap();
        assert!(pf.has_exotics());
        assert!(pf.try_to_soa().is_none());
    }
}

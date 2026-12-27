use crate::DomainError;

/// Strictly positive finite floating-point number (`> 0.0`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PositiveF64(f64);

impl PositiveF64 {
    /// Creates a new strictly positive finite value.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] or [`DomainError::NotPositive`].
    pub fn new(value: f64, name: &'static str) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite { name, value });
        }
        if value <= 0.0 {
            return Err(DomainError::NotPositive { name, value });
        }
        Ok(Self(value))
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Non-negative finite floating-point number (`>= 0.0`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct NonNegativeF64(f64);

impl NonNegativeF64 {
    pub const ZERO: Self = Self(0.0);

    /// Creates a new non-negative finite value.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] or [`DomainError::Negative`].
    pub fn new(value: f64, name: &'static str) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite { name, value });
        }
        if value < 0.0 {
            return Err(DomainError::Negative { name, value });
        }
        Ok(Self(value))
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Underlying spot price (`> 0.0`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Spot(f64);

impl Spot {
    /// Creates a validated spot price.
    ///
    /// # Errors
    /// Returns an error if `value` is non-finite or `<= 0.0`.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        PositiveF64::new(value, "spot").map(|v| Self(v.value()))
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Option strike price (`> 0.0`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Strike(f64);

impl Strike {
    /// Creates a validated strike price.
    ///
    /// # Errors
    /// Returns an error if `value` is non-finite or `<= 0.0`.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        PositiveF64::new(value, "strike").map(|v| Self(v.value()))
    }

    /// Internal infallible constructor from an already-validated positive finite strike.
    #[inline]
    pub(crate) const fn from_validated_raw(value: f64) -> Self {
        Self(value)
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

impl From<Spot> for Strike {
    #[inline]
    fn from(spot: Spot) -> Self {
        Self(spot.0)
    }
}

/// Barrier level for barrier and barrier-reverse-convertible instruments (`> 0.0`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct BarrierLevel(f64);

impl BarrierLevel {
    /// Creates a validated strictly positive barrier level.
    ///
    /// # Errors
    /// Returns an error if `value` is non-finite or `<= 0.0`.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        PositiveF64::new(value, "barrier").map(|v| Self(v.value()))
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Annualized volatility (`> 0.0`, e.g., `0.20` for 20%).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Volatility(f64);

impl Volatility {
    /// Creates a validated strictly positive volatility.
    ///
    /// # Errors
    /// Returns an error if `value` is non-finite or `<= 0.0`.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        PositiveF64::new(value, "volatility").map(|v| Self(v.value()))
    }

    /// Internal infallible constructor from an already-validated strictly positive finite volatility.
    #[inline]
    pub(crate) const fn from_validated_raw(value: f64) -> Self {
        Self(value)
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Time to maturity in year fractions (`>= 0.0`).
///
/// Zero is explicitly permitted so time-travel scenarios can evaluate expiry payoffs cleanly.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct TimeToMaturity(f64);

impl TimeToMaturity {
    pub const ZERO: Self = Self(0.0);

    /// Creates a validated time to maturity in years.
    ///
    /// # Errors
    /// Returns an error if `years` is non-finite or `< 0.0`.
    pub fn new(years: f64) -> Result<Self, DomainError> {
        NonNegativeF64::new(years, "time_to_maturity").map(|v| Self(v.value()))
    }

    /// Internal infallible constructor from an already-validated non-negative finite tenor.
    #[inline]
    pub(crate) const fn from_validated_raw(years: f64) -> Self {
        Self(years)
    }

    #[inline]
    pub const fn years(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn is_expired(self) -> bool {
        self.0 == 0.0
    }

    /// Advances valuation time by `dt`, saturating at zero (expired).
    #[inline]
    #[must_use]
    pub fn advance(self, dt: TimeAdvance) -> Self {
        Self((self.0 - dt.0).max(0.0))
    }
}

/// Calendar valuation-time shift `dt >= 0` in year fractions (`t_0 -> t_0 + dt`).
///
/// Kept distinct from [`TimeToMaturity`] so remaining option tenors and scenario time advances
/// cannot be accidentally swapped at call sites.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct TimeAdvance(f64);

impl TimeAdvance {
    pub const ZERO: Self = Self(0.0);

    /// Creates a validated non-negative valuation-time advance in years.
    ///
    /// # Errors
    /// Returns an error if `years` is non-finite or `< 0.0`.
    pub fn new(years: f64) -> Result<Self, DomainError> {
        NonNegativeF64::new(years, "time_advance").map(|v| Self(v.value()))
    }

    /// Internal infallible constructor from an already-validated non-negative finite value.
    #[inline]
    pub(crate) const fn from_non_negative_raw(years: f64) -> Self {
        Self(years)
    }

    #[inline]
    pub const fn years(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        self.0 == 0.0
    }
}

/// Discount factor `P(0, t) = exp(-integral_0^t r(u) du)` (`> 0.0`).
///
/// Values `> 1.0` are permitted to support negative interest rates.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DiscountFactor(f64);

impl DiscountFactor {
    pub const ONE: Self = Self(1.0);

    /// Creates a validated discount factor.
    ///
    /// # Errors
    /// Returns an error if `value` is non-finite or `<= 0.0`.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        PositiveF64::new(value, "discount_factor").map(|v| Self(v.value()))
    }

    /// Internal infallible constructor from a known-finite integral `I = integral_0^t r(u) du`.
    ///
    /// Clamps the exponent to `[-700, 700]` so extreme integrals can never violate the
    /// strictly-positive finite invariant (`0 < P(0, t) < inf`).
    #[inline]
    pub(crate) fn from_integral(integral: f64) -> Self {
        Self((-integral).clamp(-700.0, 700.0).exp())
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Validated finite rate (e.g., interest rate or borrow yield; may be negative).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Rate(f64);

impl Rate {
    pub const ZERO: Self = Self(0.0);

    /// Creates a validated finite rate.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `value` is `NaN` or infinite.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                name: "rate",
                value,
            });
        }
        Ok(Self(value))
    }

    /// Internal infallible constructor from a known-finite rate.
    #[inline]
    pub(crate) const fn from_finite_raw(value: f64) -> Self {
        Self(value)
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Strictly-greater-than-one multiplier (`> 1.0`) for [`crate::DividendPolicy::ProportionalTail`].
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct TailThreshold(f64);

impl TailThreshold {
    /// Standard 2x cash-dividend tail threshold (`S < 2 * D` switches smoothly to proportional).
    pub const TWO: Self = Self(2.0);

    /// Creates a validated tail threshold strictly greater than `1.0`.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] or [`DomainError::OutOfRange`].
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                name: "threshold_multiple",
                value,
            });
        }
        if value <= 1.0 {
            return Err(DomainError::OutOfRange {
                name: "threshold_multiple",
                range: "(1.0, inf)",
                value,
            });
        }
        Ok(Self(value))
    }

    #[inline]
    pub const fn value(self) -> f64 {
        self.0
    }
}

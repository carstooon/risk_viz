use std::ops::{Add, AddAssign};

use crate::{
    DomainError,
    types::{Strike, TimeToMaturity},
};

/// Selectable risk metric for portfolio evaluation and 3D risk surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RiskMetric {
    Pv,
    Delta,
    Gamma,
    Vega,
    Vanna,
    Volga,
    Charm,
    Theta,
}

impl RiskMetric {
    /// All metrics in display order.
    pub const ALL: [Self; 8] = [
        Self::Pv,
        Self::Delta,
        Self::Gamma,
        Self::Vega,
        Self::Vanna,
        Self::Volga,
        Self::Charm,
        Self::Theta,
    ];

    /// Human-readable short label for tables and UI.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pv => "PV",
            Self::Delta => "Delta",
            Self::Gamma => "Gamma",
            Self::Vega => "Vega",
            Self::Vanna => "Vanna",
            Self::Volga => "Volga",
            Self::Charm => "Charm",
            Self::Theta => "Theta",
        }
    }
}

/// Complete analytical valuation and sensitivity snapshot.
///
/// Sign & unit conventions:
/// - `delta`: `dV / dS`
/// - `gamma`: `d^2V / dS^2`
/// - `vega`: `dV / dsigma` (per unit volatility, i.e., divide by 100 for per-1%-vol)
/// - `vanna`: `d^2V / (dS dsigma) = dDelta / dsigma = dVega / dS`
/// - `volga`: `d^2V / dsigma^2`
/// - `charm`: `dDelta / dt_0` (per year as valuation time advances)
/// - `theta`: `dV / dt_0` (per year as valuation time advances; typically negative for long vanillas)
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Greeks {
    pub pv: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub vanna: f64,
    pub volga: f64,
    pub charm: f64,
    pub theta: f64,
}

impl Greeks {
    pub const ZERO: Self = Self {
        pv: 0.0,
        delta: 0.0,
        gamma: 0.0,
        vega: 0.0,
        vanna: 0.0,
        volga: 0.0,
        charm: 0.0,
        theta: 0.0,
    };

    /// Scales all sensitivities linearly by position `quantity`.
    #[inline]
    #[must_use]
    pub fn scale(self, quantity: f64) -> Self {
        Self {
            pv: self.pv * quantity,
            delta: self.delta * quantity,
            gamma: self.gamma * quantity,
            vega: self.vega * quantity,
            vanna: self.vanna * quantity,
            volga: self.volga * quantity,
            charm: self.charm * quantity,
            theta: self.theta * quantity,
        }
    }

    /// Extracts the requested scalar metric.
    #[inline]
    pub const fn metric(self, metric: RiskMetric) -> f64 {
        match metric {
            RiskMetric::Pv => self.pv,
            RiskMetric::Delta => self.delta,
            RiskMetric::Gamma => self.gamma,
            RiskMetric::Vega => self.vega,
            RiskMetric::Vanna => self.vanna,
            RiskMetric::Volga => self.volga,
            RiskMetric::Charm => self.charm,
            RiskMetric::Theta => self.theta,
        }
    }
}

impl Add for Greeks {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            pv: self.pv + rhs.pv,
            delta: self.delta + rhs.delta,
            gamma: self.gamma + rhs.gamma,
            vega: self.vega + rhs.vega,
            vanna: self.vanna + rhs.vanna,
            volga: self.volga + rhs.volga,
            charm: self.charm + rhs.charm,
            theta: self.theta + rhs.theta,
        }
    }
}

impl AddAssign for Greeks {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.pv += rhs.pv;
        self.delta += rhs.delta;
        self.gamma += rhs.gamma;
        self.vega += rhs.vega;
        self.vanna += rhs.vanna;
        self.volga += rhs.volga;
        self.charm += rhs.charm;
        self.theta += rhs.theta;
    }
}

/// Option payoff kind supported by the analytical M1 Black-Scholes pricer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnalyticKind {
    VanillaCall,
    VanillaPut,
    /// Cash-or-nothing digital call paying `1.0` at maturity if `S_T > K`.
    DigitalCall,
    /// Cash-or-nothing digital put paying `1.0` at maturity if `S_T < K`.
    DigitalPut,
}

impl AnalyticKind {
    /// All analytical payoff kinds in display order.
    pub const ALL: [Self; 4] = [
        Self::VanillaCall,
        Self::VanillaPut,
        Self::DigitalCall,
        Self::DigitalPut,
    ];

    /// Human-readable label for UI and reports.
    pub const fn label(self) -> &'static str {
        match self {
            Self::VanillaCall => "Vanilla Call",
            Self::VanillaPut => "Vanilla Put",
            Self::DigitalCall => "Digital Call",
            Self::DigitalPut => "Digital Put",
        }
    }
}

/// Validated option leg specification (used for portfolio construction and reference presets).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionLeg {
    kind: AnalyticKind,
    strike: Strike,
    maturity: TimeToMaturity,
    quantity: f64,
}

impl OptionLeg {
    /// Creates a validated option leg.
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `quantity` is non-finite.
    pub fn new(
        kind: AnalyticKind,
        strike: Strike,
        maturity: TimeToMaturity,
        quantity: f64,
    ) -> Result<Self, DomainError> {
        if !quantity.is_finite() {
            return Err(DomainError::NotFinite {
                name: "quantity",
                value: quantity,
            });
        }
        Ok(Self {
            kind,
            strike,
            maturity,
            quantity,
        })
    }

    #[inline]
    pub const fn kind(self) -> AnalyticKind {
        self.kind
    }

    #[inline]
    pub const fn strike(self) -> Strike {
        self.strike
    }

    #[inline]
    pub const fn maturity(self) -> TimeToMaturity {
        self.maturity
    }

    #[inline]
    pub const fn quantity(self) -> f64 {
        self.quantity
    }
}

/// Structure-of-Arrays (`SoA`) single-underlying option portfolio for cache-friendly evaluation.
///
/// All numeric invariants (positive strikes, non-negative maturities, finite quantities) are
/// validated on insertion so hot-path loops operate directly on contiguous `&[f64]` slices.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PortfolioSoA {
    kinds: Vec<AnalyticKind>,
    strikes: Vec<f64>,
    maturities: Vec<f64>,
    quantities: Vec<f64>,
    underlying_shares: f64,
    cash: f64,
}

impl PortfolioSoA {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            kinds: Vec::with_capacity(capacity),
            strikes: Vec::with_capacity(capacity),
            maturities: Vec::with_capacity(capacity),
            quantities: Vec::with_capacity(capacity),
            underlying_shares: 0.0,
            cash: 0.0,
        }
    }

    /// Adds a pre-validated [`OptionLeg`] without re-validation.
    pub fn push_leg(&mut self, leg: OptionLeg) {
        self.kinds.push(leg.kind);
        self.strikes.push(leg.strike.value());
        self.maturities.push(leg.maturity.years());
        self.quantities.push(leg.quantity);
    }

    /// Adds a validated option leg (`quantity > 0` long, `quantity < 0` short).
    ///
    /// # Errors
    /// Returns [`DomainError::NotFinite`] if `quantity` is non-finite.
    pub fn add_option(
        &mut self,
        kind: AnalyticKind,
        strike: Strike,
        maturity: TimeToMaturity,
        quantity: f64,
    ) -> Result<(), DomainError> {
        if !quantity.is_finite() {
            return Err(DomainError::NotFinite {
                name: "quantity",
                value: quantity,
            });
        }
        self.kinds.push(kind);
        self.strikes.push(strike.value());
        self.maturities.push(maturity.years());
        self.quantities.push(quantity);
        Ok(())
    }

    /// Adds a linear underlying stock/index hedge position (`shares` may be negative).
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

    /// Adds a static cash offset (e.g., initial premium received so initial PV = 0 for `PnL` views).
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
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty() && self.underlying_shares == 0.0 && self.cash == 0.0
    }

    #[inline]
    pub fn kinds(&self) -> &[AnalyticKind] {
        &self.kinds
    }

    #[inline]
    pub fn strikes(&self) -> &[f64] {
        &self.strikes
    }

    #[inline]
    pub fn maturities(&self) -> &[f64] {
        &self.maturities
    }

    #[inline]
    pub fn quantities(&self) -> &[f64] {
        &self.quantities
    }

    #[inline]
    pub const fn underlying_shares(&self) -> f64 {
        self.underlying_shares
    }

    #[inline]
    pub const fn cash(&self) -> f64 {
        self.cash
    }
}

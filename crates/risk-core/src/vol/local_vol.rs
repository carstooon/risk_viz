//! Dupire Local Volatility extraction under Buehler (2006) pure-spot discrete dividends
//! and explicit Sticky-Strike / Sticky-Delta / Sticky-Local-Vol dynamics.

use crate::{
    DomainError,
    instrument::OptionType,
    market::{DividendSchedule, MarketData, YieldCurve},
    types::{Spot, TimeToMaturity},
    vol::implied::{
        ImpliedVolSurface, black76_implied_vol, black76_price, eval_ssvi_jet_from_slice,
    },
};

const THETA_FLOOR: f64 = 1e-12;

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
pub struct LocalVolTimeSlice {
    d_pv: f64,
    inv_f_x: f64,
    inv_f_x_ref: f64,
    theta: f64,
    theta_prime: f64,
    phi: f64,
    rho: f64,
    eta: f64,
    lambda: f64,
    config: LocalVolConfig,
    sticky_rule: VolStickyRule,
}

impl LocalVolTimeSlice {
    /// Evaluates spot Dupire local volatility `sigma_loc(S, t)` on the PDE hot path.
    #[inline]
    pub fn local_vol_at_spot(&self, s: f64) -> f64 {
        let x = s - self.d_pv;
        if x <= 0.0 || s <= 0.0 {
            return 0.0;
        }
        let pure_vol = if self.eta == 0.0 {
            self.theta_prime.max(0.0).sqrt()
        } else {
            let y_dupire = (x * self.inv_f_x)
                .ln()
                .clamp(-self.config.y_clamp, self.config.y_clamp);
            let y_ssvi = match self.sticky_rule {
                VolStickyRule::StickyStrike => (x * self.inv_f_x_ref)
                    .ln()
                    .clamp(-self.config.y_clamp, self.config.y_clamp),
                VolStickyRule::StickyLocalVol | VolStickyRule::StickyDelta => y_dupire,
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
            let g_eff = g.max(self.config.denom_floor);
            let num = jet.dw_dt.max(0.0);
            (num / g_eff).sqrt()
        };

        let clamped = pure_vol.clamp(self.config.min_local_vol, self.config.max_local_vol);
        if self.d_pv == 0.0 {
            clamped
        } else {
            clamped * (x / s)
        }
    }

    /// Evaluates spot Dupire local volatility while updating diagnostic counters.
    pub fn local_vol_at_spot_with_diag(&self, s: f64, diag: &mut LocalVolDiagnostics) -> f64 {
        let x = s - self.d_pv;
        if x <= 0.0 || s <= 0.0 {
            return 0.0;
        }
        let pure_vol = if self.eta == 0.0 {
            let num = self.theta_prime;
            if num < diag.min_calendar_dw_dt {
                diag.min_calendar_dw_dt = num;
            }
            if 1.0 < diag.min_butterfly_denom {
                diag.min_butterfly_denom = 1.0;
            }
            if num < 0.0 {
                diag.calendar_clamps += 1;
            }
            num.max(0.0).sqrt()
        } else {
            let y_dupire = (x * self.inv_f_x)
                .ln()
                .clamp(-self.config.y_clamp, self.config.y_clamp);
            let y_ssvi = match self.sticky_rule {
                VolStickyRule::StickyStrike => (x * self.inv_f_x_ref)
                    .ln()
                    .clamp(-self.config.y_clamp, self.config.y_clamp),
                VolStickyRule::StickyLocalVol | VolStickyRule::StickyDelta => y_dupire,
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
            if jet.dw_dt < diag.min_calendar_dw_dt {
                diag.min_calendar_dw_dt = jet.dw_dt;
            }
            if g < diag.min_butterfly_denom {
                diag.min_butterfly_denom = g;
            }
            if g < self.config.denom_floor {
                diag.denom_regularizations += 1;
            }
            if jet.dw_dt < 0.0 {
                diag.calendar_clamps += 1;
            }
            (jet.dw_dt.max(0.0) / g.max(self.config.denom_floor)).sqrt()
        };

        let clamped = if pure_vol < self.config.min_local_vol {
            diag.floor_clamps += 1;
            self.config.min_local_vol
        } else if pure_vol > self.config.max_local_vol {
            diag.cap_clamps += 1;
            self.config.max_local_vol
        } else {
            pure_vol
        };

        let spot_lv = if self.d_pv == 0.0 {
            clamped
        } else {
            clamped * (x / s)
        };
        if spot_lv < diag.min_local_vol {
            diag.min_local_vol = spot_lv;
        }
        if spot_lv > diag.max_local_vol {
            diag.max_local_vol = spot_lv;
        }
        spot_lv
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
    /// Creates a validated [`LocalVolSurface`].
    ///
    /// # Errors
    /// Returns [`DomainError::NotPositive`] if `ref_spot` or `scenario_spot` does not strictly
    /// exceed total discounted discrete dividends `D_pv(0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        iv_surface: ImpliedVolSurface,
        ref_spot: Spot,
        scenario_spot: Spot,
        sticky_rule: VolStickyRule,
        discount_curve: YieldCurve,
        borrow_curve: YieldCurve,
        dividends: DividendSchedule,
        config: LocalVolConfig,
    ) -> Result<Self, DomainError> {
        let mut div_growths = Vec::with_capacity(dividends.as_slice().len());
        let mut d_pv_0 = 0.0;
        for d in dividends.as_slice() {
            let t = d.ex_time();
            let g = (discount_curve.integral_raw(t) - borrow_curve.integral_raw(t)).exp();
            div_growths.push(g);
            d_pv_0 += d.amount() / g;
        }
        if ref_spot.value() <= d_pv_0 {
            return Err(DomainError::NotPositive {
                name: "pure_ref_spot",
                value: ref_spot.value() - d_pv_0,
            });
        }
        if scenario_spot.value() <= d_pv_0 {
            return Err(DomainError::NotPositive {
                name: "pure_scenario_spot",
                value: scenario_spot.value() - d_pv_0,
            });
        }
        Ok(Self {
            iv_surface,
            ref_spot,
            scenario_spot,
            sticky_rule,
            discount_curve,
            borrow_curve,
            dividends,
            d_pv_0,
            div_growths,
            config,
        })
    }

    /// Constructs a [`LocalVolSurface`] anchored at `market.spot`.
    ///
    /// # Errors
    /// Returns [`DomainError`] if `market.spot <= D_pv(0)`.
    pub fn from_market(
        iv_surface: ImpliedVolSurface,
        market: &MarketData,
        sticky_rule: VolStickyRule,
        config: LocalVolConfig,
    ) -> Result<Self, DomainError> {
        Self::new(
            iv_surface,
            market.spot,
            market.spot,
            sticky_rule,
            market.discount_curve.clone(),
            market.borrow_curve.clone(),
            market.dividends.clone(),
            config,
        )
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
    pub const fn d_pv_0(&self) -> f64 {
        self.d_pv_0
    }

    /// Cumulative deterministic growth factor `G(t) = exp(integral_0^t (r(u) - q(u)) du)`.
    #[inline]
    pub fn pure_growth(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        (self.discount_curve.integral_raw(t) - self.borrow_curve.integral_raw(t)).exp()
    }

    /// Present value at time `t` of all remaining discrete cash dividends `t_i > t`:
    /// `D_pv(t) = G(t) * sum_{t_i > t} D_i / G(t_i)`.
    #[inline]
    pub fn pure_div_pv(&self, t: f64) -> f64 {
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
    pub fn time_slice(&self, t: f64) -> LocalVolTimeSlice {
        let t_eff = t.max(self.config.min_time);
        let g_t = self.pure_growth(t_eff);
        let d_pv = self.pure_div_pv(t_eff);
        let f_x = ((self.scenario_spot.value() - self.d_pv_0) * g_t).max(1e-12);
        let f_x_ref = ((self.ref_spot.value() - self.d_pv_0) * g_t).max(1e-12);

        let atm = self.iv_surface.atm_curve();
        let params = self.iv_surface.params();
        let theta = atm.total_variance(t_eff).max(THETA_FLOOR);
        let theta_prime = atm.forward_variance(t_eff);
        let phi = if params.eta() == 0.0 {
            0.0
        } else {
            params.eta() * theta.powf(-params.gamma()) * (1.0 + theta).powf(params.gamma() - 1.0)
        };
        let lambda = (1.0 - params.gamma()) / (1.0 + theta);

        LocalVolTimeSlice {
            d_pv,
            inv_f_x: 1.0 / f_x,
            inv_f_x_ref: 1.0 / f_x_ref,
            theta,
            theta_prime,
            phi,
            rho: params.rho(),
            eta: params.eta(),
            lambda,
            config: self.config,
            sticky_rule: self.sticky_rule,
        }
    }

    /// Evaluates spot Dupire local volatility `sigma_loc(spot, t)`.
    #[inline]
    pub fn local_vol(&self, spot: f64, t: f64) -> f64 {
        self.time_slice(t).local_vol_at_spot(spot)
    }

    /// Market-consistent Black-76 implied volatility for a European option `(strike, maturity)`
    /// implied by this surface (converting from Buehler pure-spot coordinates when dividends exist).
    ///
    /// # Errors
    /// Returns [`DomainError::ImpliedVolFailure`] if `strike <= D_pv(T)` or inversion fails.
    pub fn market_implied_vol(
        &self,
        strike: f64,
        maturity: TimeToMaturity,
    ) -> Result<f64, DomainError> {
        let t = maturity.years();
        if t <= 0.0 || strike <= 0.0 {
            return Err(DomainError::ImpliedVolFailure {
                reason: "strike and maturity must be strictly positive",
            });
        }
        let g_t = self.pure_growth(t);
        let spot_for_iv = match self.sticky_rule {
            VolStickyRule::StickyLocalVol | VolStickyRule::StickyStrike => self.ref_spot.value(),
            VolStickyRule::StickyDelta => self.scenario_spot.value(),
        };
        let f_x = (spot_for_iv - self.d_pv_0) * g_t;
        if self.dividends.is_empty() {
            let y = (strike / f_x).ln();
            return Ok(self.iv_surface.implied_vol_at_moneyness(y, maturity));
        }

        let d_pv_t = self.pure_div_pv(t);
        let k_pure = strike - d_pv_t;
        if k_pure <= 0.0 {
            return Err(DomainError::ImpliedVolFailure {
                reason: "strike must exceed future dividend PV for market IV conversion",
            });
        }
        let y_pure = (k_pure / f_x).ln();
        let iv_pure = self.iv_surface.implied_vol_at_moneyness(y_pure, maturity);
        let df = self.discount_curve.discount_factor(maturity).value();
        let f_mkt = f_x + d_pv_t;
        let call_px = black76_price(OptionType::Call, f_x, k_pure, t, df, iv_pure);
        Ok(black76_implied_vol(OptionType::Call, f_mkt, strike, t, df, call_px)?.value())
    }

    /// Scans a `(spot, t)` grid to collect transparent local-vol regularization diagnostics.
    pub fn diagnose(
        &self,
        s_range: (f64, f64),
        t_range: (f64, f64),
        n_s: usize,
        n_t: usize,
    ) -> LocalVolDiagnostics {
        let ns = n_s.max(2);
        let nt = n_t.max(2);
        let mut diag = LocalVolDiagnostics::empty();

        for it in 0..nt {
            let ft = (it as f64) / ((nt - 1) as f64);
            let t = t_range.0 + ft * (t_range.1 - t_range.0);
            let slice = self.time_slice(t);
            for ix in 0..ns {
                let fx = (ix as f64) / ((ns - 1) as f64);
                let s = s_range.0 + fx * (s_range.1 - s_range.0);
                let _ = slice.local_vol_at_spot_with_diag(s, &mut diag);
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
    pub fn representative_vol(&self) -> f64 {
        let mult = (1.0 + 0.45 * self.iv_surface.params().eta()).clamp(1.0, 2.0);
        self.iv_surface.base_atm_vol() * mult
    }
}

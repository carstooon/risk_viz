//! Interactive Portfolio Manager window for building Vanilla, Digital, Barrier, and
//! Reverse Convertible / BRC portfolios with clean PDE/Analytic Delta & Vega re-hedging.

use eframe::egui::{self, Color32, RichText};
use risk_core::{
    AnalyticKind, BarrierKind, BarrierLevel, BarrierMonitoring, BarrierOption, CouponSchedule,
    DomainError, Greeks, Instrument, MarketData, NonNegativeF64, ObservationSchedule, OptionType,
    PdeConfig, Portfolio, PositiveF64, PricingEngine, RebateTiming, ReverseConvertible, Strike,
    TimeToMaturity, VegaHedgeInstrument, reference_exotic_issuer_spec, reference_issuer_spec,
    solve_delta_hedge_with_engine, solve_delta_vega_hedge_with_engine,
    zero_pv_cash_offset_with_engine,
};

/// Active portfolio preset state shown as a badge in the side panel and manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortfolioPreset {
    ExoticIssuer,
    AnalyticRef,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NewLegCategory {
    Vanilla,
    Digital,
    Barrier,
    ReverseConvertible,
}

impl NewLegCategory {
    const ALL: [Self; 4] = [
        Self::Vanilla,
        Self::Digital,
        Self::Barrier,
        Self::ReverseConvertible,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Vanilla => "Vanilla",
            Self::Digital => "Digital",
            Self::Barrier => "Barrier",
            Self::ReverseConvertible => "RevConv / BRC",
        }
    }
}

/// Editable position managed in the UI before compilation into a validated `Portfolio`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EditableLeg {
    Vanilla {
        option_type: OptionType,
        quantity: f64,
        strike: f64,
        maturity: f64,
    },
    Digital {
        option_type: OptionType,
        quantity: f64,
        strike: f64,
        maturity: f64,
    },
    Barrier {
        option_type: OptionType,
        barrier_kind: BarrierKind,
        quantity: f64,
        strike: f64,
        barrier: f64,
        maturity: f64,
        /// `None` for continuous monitoring; `Some(n)` for `n` uniform discrete dates.
        discrete_obs_count: Option<usize>,
        rebate: f64,
        rebate_timing: RebateTiming,
    },
    ReverseConvertible {
        quantity: f64,
        notional: f64,
        strike: f64,
        maturity: f64,
        coupon_pct: f64,
        /// Coupon frequency (`1` = bullet/annual, `2` = semi-annual, `4` = quarterly, etc.).
        coupon_freq: usize,
        /// `None` for standard RC; `Some(b)` for Barrier Reverse Convertible (Down-and-In Put).
        knock_in_barrier: Option<f64>,
        discrete_obs_count: Option<usize>,
    },
}

impl EditableLeg {
    const fn is_exotic(self) -> bool {
        matches!(self, Self::Barrier { .. } | Self::ReverseConvertible { .. })
    }

    fn from_position(instrument: &Instrument, quantity: f64) -> Self {
        match instrument {
            Instrument::Vanilla {
                option_type,
                strike,
                maturity,
            } => Self::Vanilla {
                option_type: *option_type,
                quantity,
                strike: strike.value(),
                maturity: maturity.years(),
            },
            Instrument::Digital {
                option_type,
                strike,
                maturity,
            } => Self::Digital {
                option_type: *option_type,
                quantity,
                strike: strike.value(),
                maturity: maturity.years(),
            },
            Instrument::Barrier(bar) => {
                let discrete_obs_count = match bar.monitoring() {
                    BarrierMonitoring::Continuous => None,
                    BarrierMonitoring::Discrete(sched) => Some(sched.len()),
                };
                Self::Barrier {
                    option_type: bar.option_type(),
                    barrier_kind: bar.barrier_kind(),
                    quantity,
                    strike: bar.strike().value(),
                    barrier: bar.barrier().value(),
                    maturity: bar.maturity().years(),
                    discrete_obs_count,
                    rebate: bar.rebate().value(),
                    rebate_timing: bar.rebate_timing(),
                }
            }
            Instrument::ReverseConvertible(rc) => {
                let (knock_in_barrier, discrete_obs_count) = match rc.knock_in_barrier() {
                    None => (None, None),
                    Some((b, BarrierMonitoring::Continuous)) => (Some(b.value()), None),
                    Some((b, BarrierMonitoring::Discrete(sched))) => {
                        (Some(b.value()), Some(sched.len()))
                    }
                };
                let t_mat = rc.maturity().years().max(1e-9);
                let total_coupons: f64 = rc.coupons().as_slice().iter().map(|c| c.amount()).sum();
                let coupon_pct = (total_coupons / (rc.notional().value() * t_mat)) * 100.0;
                let n_coupons = rc.coupons().as_slice().len();
                #[allow(clippy::cast_sign_loss)]
                let coupon_freq = if n_coupons <= 1 {
                    1
                } else {
                    ((n_coupons as f64) / t_mat).round().max(1.0) as usize
                };
                Self::ReverseConvertible {
                    quantity,
                    notional: rc.notional().value(),
                    strike: rc.strike().value(),
                    maturity: rc.maturity().years(),
                    coupon_pct,
                    coupon_freq,
                    knock_in_barrier,
                    discrete_obs_count,
                }
            }
        }
    }

    fn to_instrument(self) -> Result<(Instrument, f64), DomainError> {
        match self {
            Self::Vanilla {
                option_type,
                quantity,
                strike,
                maturity,
            } => Ok((
                Instrument::Vanilla {
                    option_type,
                    strike: Strike::new(strike)?,
                    maturity: TimeToMaturity::new(maturity)?,
                },
                quantity,
            )),
            Self::Digital {
                option_type,
                quantity,
                strike,
                maturity,
            } => Ok((
                Instrument::Digital {
                    option_type,
                    strike: Strike::new(strike)?,
                    maturity: TimeToMaturity::new(maturity)?,
                },
                quantity,
            )),
            Self::Barrier {
                option_type,
                barrier_kind,
                quantity,
                strike,
                barrier,
                maturity,
                discrete_obs_count,
                rebate,
                rebate_timing,
            } => {
                let mat = TimeToMaturity::new(maturity)?;
                let monitoring = build_monitoring(mat, discrete_obs_count)?;
                let bar = BarrierOption::new(
                    option_type,
                    barrier_kind,
                    Strike::new(strike)?,
                    BarrierLevel::new(barrier)?,
                    mat,
                    monitoring,
                    NonNegativeF64::new(rebate, "rebate")?,
                    rebate_timing,
                )?;
                Ok((Instrument::Barrier(bar), quantity))
            }
            Self::ReverseConvertible {
                quantity,
                notional,
                strike,
                maturity,
                coupon_pct,
                coupon_freq,
                knock_in_barrier,
                discrete_obs_count,
            } => {
                let mat = TimeToMaturity::new(maturity)?;
                let not = PositiveF64::new(notional, "notional")?;
                let k = Strike::new(strike)?;
                let rate = NonNegativeF64::new(coupon_pct * 0.01, "coupon_rate")?;
                let coupons = if mat.is_expired() {
                    CouponSchedule::empty()
                } else if coupon_freq <= 1 {
                    CouponSchedule::bullet(mat, not.value() * rate.value() * mat.years())?
                } else {
                    CouponSchedule::periodic(not, rate, mat, coupon_freq)?
                };
                let barrier_spec = match knock_in_barrier {
                    Some(b_val) => {
                        let monitoring = build_monitoring(mat, discrete_obs_count)?;
                        Some((BarrierLevel::new(b_val)?, monitoring))
                    }
                    None => None,
                };
                let rc = ReverseConvertible::new(not, k, mat, coupons, barrier_spec)?;
                Ok((Instrument::ReverseConvertible(rc), quantity))
            }
        }
    }

    fn summary_label(self) -> String {
        match self {
            Self::Vanilla {
                option_type,
                strike,
                maturity,
                ..
            } => format!(
                "Vanilla {} K={strike:.1} T={maturity:.2}y",
                option_type.label()
            ),
            Self::Digital {
                option_type,
                strike,
                maturity,
                ..
            } => format!(
                "Digital {} K={strike:.1} T={maturity:.2}y",
                option_type.label()
            ),
            Self::Barrier {
                option_type,
                barrier_kind,
                strike,
                barrier,
                maturity,
                discrete_obs_count,
                rebate,
                ..
            } => {
                let mon =
                    discrete_obs_count.map_or_else(|| "Cont".to_owned(), |n| format!("Disc({n})"));
                if rebate > 0.0 {
                    format!(
                        "{} {} K={strike:.1} B={barrier:.1} R={rebate:.1} {mon} T={maturity:.2}y",
                        barrier_kind.short_label(),
                        option_type.label()
                    )
                } else {
                    format!(
                        "{} {} K={strike:.1} B={barrier:.1} {mon} T={maturity:.2}y",
                        barrier_kind.short_label(),
                        option_type.label()
                    )
                }
            }
            Self::ReverseConvertible {
                notional,
                strike,
                maturity,
                coupon_pct,
                knock_in_barrier,
                discrete_obs_count,
                ..
            } => match knock_in_barrier {
                Some(b) => {
                    let mon =
                        discrete_obs_count.map_or_else(|| "Cont".to_owned(), |n| format!("D{n}"));
                    format!(
                        "BRC {notional:.0} K={strike:.1} KI={b:.1}({mon}) {coupon_pct:.1}% T={maturity:.2}y"
                    )
                }
                None => {
                    format!("RC {notional:.0} K={strike:.1} {coupon_pct:.1}% T={maturity:.2}y")
                }
            },
        }
    }
}

fn build_monitoring(
    maturity: TimeToMaturity,
    discrete_obs_count: Option<usize>,
) -> Result<BarrierMonitoring, DomainError> {
    match discrete_obs_count {
        None => Ok(BarrierMonitoring::Continuous),
        Some(count) => Ok(BarrierMonitoring::Discrete(ObservationSchedule::uniform(
            maturity,
            count.max(1),
        )?)),
    }
}

/// UI input form state for drafting a new instrument position.
#[derive(Debug, Clone, Copy)]
struct NewLegForm {
    category: NewLegCategory,
    option_type: OptionType,
    barrier_kind: BarrierKind,
    quantity: f64,
    strike: f64,
    barrier: f64,
    maturity: f64,
    discrete: bool,
    obs_count: usize,
    rebate: f64,
    rebate_timing: RebateTiming,
    rc_notional: f64,
    rc_coupon_pct: f64,
    rc_has_barrier: bool,
}

impl Default for NewLegForm {
    fn default() -> Self {
        Self {
            category: NewLegCategory::Barrier,
            option_type: OptionType::Call,
            barrier_kind: BarrierKind::UpAndOut,
            quantity: -5.0,
            strike: 100.0,
            barrier: 120.0,
            maturity: 0.5,
            discrete: false,
            obs_count: 12,
            rebate: 0.0,
            rebate_timing: RebateTiming::AtExpiry,
            rc_notional: 1000.0,
            rc_coupon_pct: 9.0,
            rc_has_barrier: true,
        }
    }
}

impl NewLegForm {
    fn draft_leg(&self) -> EditableLeg {
        match self.category {
            NewLegCategory::Vanilla => EditableLeg::Vanilla {
                option_type: self.option_type,
                quantity: self.quantity,
                strike: self.strike,
                maturity: self.maturity,
            },
            NewLegCategory::Digital => EditableLeg::Digital {
                option_type: self.option_type,
                quantity: self.quantity,
                strike: self.strike,
                maturity: self.maturity,
            },
            NewLegCategory::Barrier => EditableLeg::Barrier {
                option_type: self.option_type,
                barrier_kind: self.barrier_kind,
                quantity: self.quantity,
                strike: self.strike,
                barrier: self.barrier,
                maturity: self.maturity,
                discrete_obs_count: self.discrete.then_some(self.obs_count),
                rebate: self.rebate,
                rebate_timing: self.rebate_timing,
            },
            NewLegCategory::ReverseConvertible => EditableLeg::ReverseConvertible {
                quantity: self.quantity,
                notional: self.rc_notional,
                strike: self.strike,
                maturity: self.maturity,
                coupon_pct: self.rc_coupon_pct,
                coupon_freq: 1,
                knock_in_barrier: self.rc_has_barrier.then_some(self.barrier),
                discrete_obs_count: self.discrete.then_some(self.obs_count),
            },
        }
    }
}

/// UI input form state for selecting the Vega hedge instrument.
#[derive(Debug, Clone, Copy)]
struct HedgeForm {
    kind: AnalyticKind,
    strike: f64,
    maturity: f64,
}

impl Default for HedgeForm {
    fn default() -> Self {
        Self {
            kind: AnalyticKind::VanillaCall,
            strike: 105.0,
            maturity: 1.0,
        }
    }
}

impl HedgeForm {
    fn set_from(&mut self, inst: VegaHedgeInstrument) {
        self.kind = inst.kind;
        self.strike = inst.strike.value();
        self.maturity = inst.maturity.years();
    }

    fn to_instrument(self) -> Result<VegaHedgeInstrument, DomainError> {
        Ok(VegaHedgeInstrument::new(
            self.kind,
            Strike::new(self.strike)?,
            TimeToMaturity::new(self.maturity)?,
        ))
    }
}

/// Interactive portfolio editor state with separated user legs and auto-hedge legs.
#[derive(Debug, Clone)]
pub struct PortfolioManager {
    preset: PortfolioPreset,
    user_legs: Vec<EditableLeg>,
    manual_shares: f64,
    auto_vega_hedge: Option<(VegaHedgeInstrument, f64)>,
    auto_delta_shares: f64,
    zero_initial_pv: bool,
    auto_cash_offset: f64,
    new_leg: NewLegForm,
    hedge_form: HedgeForm,
    last_error: Option<String>,
}

impl PortfolioManager {
    /// Initializes the manager pre-populated with the M3 exotic issuer portfolio.
    ///
    /// # Errors
    /// Returns [`DomainError`] if reference hedge calculation fails.
    pub fn from_exotic_reference(
        market: &MarketData,
        pde_config: PdeConfig,
    ) -> Result<Self, DomainError> {
        let mut mgr = Self {
            preset: PortfolioPreset::ExoticIssuer,
            user_legs: Vec::new(),
            manual_shares: 0.0,
            auto_vega_hedge: None,
            auto_delta_shares: 0.0,
            zero_initial_pv: true,
            auto_cash_offset: 0.0,
            new_leg: NewLegForm::default(),
            hedge_form: HedgeForm::default(),
            last_error: None,
        };
        mgr.reset_to_exotic_reference(market, pde_config)?;
        Ok(mgr)
    }

    /// Resets the portfolio to the canonical M3 exotic issuer portfolio (BRC + U&O Call + Digital Put).
    ///
    /// # Errors
    /// Returns [`DomainError`] if PDE hedge calculation fails.
    pub fn reset_to_exotic_reference(
        &mut self,
        market: &MarketData,
        pde_config: PdeConfig,
    ) -> Result<(), DomainError> {
        let (positions, vega_hedge) = reference_exotic_issuer_spec()?;
        self.user_legs = positions
            .iter()
            .map(|p| EditableLeg::from_position(p.instrument(), p.quantity()))
            .collect();
        self.manual_shares = 0.0;
        self.zero_initial_pv = true;
        self.hedge_form.set_from(vega_hedge);
        self.apply_delta_vega_hedge(market, PricingEngine::Pde(pde_config))?;
        self.preset = PortfolioPreset::ExoticIssuer;
        self.last_error = None;
        Ok(())
    }

    /// Resets the portfolio to the canonical M1 analytic reference issuer portfolio.
    ///
    /// # Errors
    /// Returns [`DomainError`] if hedge calculation fails.
    pub fn reset_to_analytic_reference(
        &mut self,
        market: &MarketData,
        engine: PricingEngine,
    ) -> Result<(), DomainError> {
        let (legs, vega_hedge) = reference_issuer_spec()?;
        self.user_legs = legs
            .into_iter()
            .map(|leg| {
                let inst = Instrument::from_analytic(leg.kind(), leg.strike(), leg.maturity());
                EditableLeg::from_position(&inst, leg.quantity())
            })
            .collect();
        self.manual_shares = 0.0;
        self.zero_initial_pv = true;
        self.hedge_form.set_from(vega_hedge);
        self.apply_delta_vega_hedge(market, engine)?;
        self.preset = PortfolioPreset::AnalyticRef;
        self.last_error = None;
        Ok(())
    }

    /// Clears all user legs, manual shares, and auto-hedges.
    pub fn clear(&mut self) {
        self.user_legs.clear();
        self.manual_shares = 0.0;
        self.auto_vega_hedge = None;
        self.auto_delta_shares = 0.0;
        self.auto_cash_offset = 0.0;
        self.preset = PortfolioPreset::Custom;
        self.last_error = None;
    }

    #[must_use]
    pub const fn preset(&self) -> PortfolioPreset {
        self.preset
    }

    #[must_use]
    pub fn user_leg_count(&self) -> usize {
        self.user_legs.len()
    }

    #[must_use]
    pub fn has_exotics(&self) -> bool {
        self.user_legs.iter().any(|l| l.is_exotic())
    }

    #[must_use]
    pub const fn has_vega_hedge(&self) -> bool {
        self.auto_vega_hedge.is_some()
    }

    #[must_use]
    pub fn has_delta_hedge(&self) -> bool {
        self.auto_delta_shares.abs() > 1e-9
    }

    fn build_base_portfolio(&self) -> Result<Portfolio, DomainError> {
        let mut pf = Portfolio::with_capacity(self.user_legs.len() + 1);
        for leg in &self.user_legs {
            let (inst, qty) = leg.to_instrument()?;
            pf.add_position(inst, qty)?;
        }
        if self.manual_shares != 0.0 {
            pf.add_underlying(self.manual_shares)?;
        }
        Ok(pf)
    }

    /// Compiles the full portfolio (user legs + auto-hedges + optional PV=0 cash offset).
    ///
    /// # Errors
    /// Returns [`DomainError`] if any leg or hedge fails validation / PDE solve.
    pub fn build_portfolio(
        &mut self,
        market: &MarketData,
        engine: PricingEngine,
    ) -> Result<Portfolio, DomainError> {
        let mut pf = self.build_base_portfolio()?;

        if let Some((inst, qty)) = self.auto_vega_hedge {
            pf.add_position(
                Instrument::from_analytic(inst.kind, inst.strike, inst.maturity),
                qty,
            )?;
        }
        if self.auto_delta_shares != 0.0 {
            pf.add_underlying(self.auto_delta_shares)?;
        }

        if self.zero_initial_pv {
            let offset = zero_pv_cash_offset_with_engine(&pf, market, engine)?;
            self.auto_cash_offset = offset;
            if offset != 0.0 {
                pf.add_cash(offset)?;
            }
        } else {
            self.auto_cash_offset = 0.0;
        }
        Ok(pf)
    }

    fn apply_delta_vega_hedge(
        &mut self,
        market: &MarketData,
        engine: PricingEngine,
    ) -> Result<(), DomainError> {
        let base = self.build_base_portfolio()?;
        let inst = self.hedge_form.to_instrument()?;
        let sol = solve_delta_vega_hedge_with_engine(&base, inst, market, engine)?;

        self.auto_vega_hedge =
            (sol.vega_hedge_qty.abs() > 1e-12).then_some((inst, sol.vega_hedge_qty));
        self.auto_delta_shares = if sol.delta_hedge_shares.abs() > 1e-12 {
            sol.delta_hedge_shares
        } else {
            0.0
        };
        self.auto_cash_offset = if self.zero_initial_pv {
            sol.cash_offset
        } else {
            0.0
        };
        Ok(())
    }

    fn apply_delta_hedge(
        &mut self,
        market: &MarketData,
        engine: PricingEngine,
    ) -> Result<(), DomainError> {
        let base = self.build_base_portfolio()?;
        let sol = solve_delta_hedge_with_engine(&base, market, engine)?;

        self.auto_vega_hedge = None;
        self.auto_delta_shares = if sol.delta_hedge_shares.abs() > 1e-12 {
            sol.delta_hedge_shares
        } else {
            0.0
        };
        self.auto_cash_offset = if self.zero_initial_pv {
            sol.cash_offset
        } else {
            0.0
        };
        Ok(())
    }

    /// Draws the floating Portfolio Manager window. Returns `true` if the portfolio changed.
    pub fn show_window(
        &mut self,
        ctx: &egui::Context,
        open: &mut bool,
        market: &MarketData,
        current_greeks: Greeks,
        engine: PricingEngine,
        pde_config: PdeConfig,
    ) -> bool {
        let mut changed = false;

        egui::Window::new("Portfolio Manager (M3)")
            .open(open)
            .resizable(true)
            .default_width(540.0)
            .min_width(440.0)
            .show(ctx, |ui| {
                changed |= self.draw_contents(ui, market, current_greeks, engine, pde_config);
            });

        changed
    }

    fn draw_contents(
        &mut self,
        ui: &mut egui::Ui,
        market: &MarketData,
        current_greeks: Greeks,
        engine: PricingEngine,
        pde_config: PdeConfig,
    ) -> bool {
        let mut changed = false;

        changed |= self.draw_preset_bar(ui, market, engine, pde_config);
        ui.separator();

        changed |= self.draw_add_leg_form(ui);
        ui.add_space(6.0);
        ui.separator();

        changed |= self.draw_legs_table(ui);
        ui.add_space(6.0);
        ui.separator();

        changed |= self.draw_hedge_controls(ui, market, engine);

        if let Some(err) = &self.last_error {
            ui.add_space(4.0);
            ui.colored_label(Color32::from_rgb(240, 90, 90), format!("Error: {err}"));
        }

        ui.add_space(6.0);
        ui.separator();
        draw_start_greeks(ui, market, current_greeks);

        changed
    }

    fn draw_preset_bar(
        &mut self,
        ui: &mut egui::Ui,
        market: &MarketData,
        engine: PricingEngine,
        pde_config: PdeConfig,
    ) -> bool {
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            let badge = match self.preset {
                PortfolioPreset::ExoticIssuer => {
                    RichText::new("Exotic Issuer (M3)").color(Color32::from_rgb(100, 220, 195))
                }
                PortfolioPreset::AnalyticRef => {
                    RichText::new("Analytic Ref (M1)").color(Color32::from_rgb(110, 210, 155))
                }
                PortfolioPreset::Custom => {
                    RichText::new("Custom Portfolio").color(Color32::from_rgb(245, 200, 95))
                }
            };
            ui.label(badge.strong());

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Clear All").clicked() {
                    self.clear();
                    changed = true;
                }
                if ui.button("Analytic Ref (M1)").clicked() {
                    match self.reset_to_analytic_reference(market, engine) {
                        Ok(()) => changed = true,
                        Err(err) => self.last_error = Some(err.to_string()),
                    }
                }
                if ui.button("Exotic Issuer (M3)").clicked() {
                    match self.reset_to_exotic_reference(market, pde_config) {
                        Ok(()) => changed = true,
                        Err(err) => self.last_error = Some(err.to_string()),
                    }
                }
            });
        });
        changed
    }

    fn draw_add_leg_form(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.label(RichText::new("Add Instrument Position").strong());

        ui.horizontal_wrapped(|ui| {
            for cat in NewLegCategory::ALL {
                ui.selectable_value(&mut self.new_leg.category, cat, cat.label());
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.label("N:");
            ui.add(
                egui::DragValue::new(&mut self.new_leg.quantity)
                    .speed(0.5)
                    .range(-10_000.0..=10_000.0)
                    .fixed_decimals(1),
            );

            match self.new_leg.category {
                NewLegCategory::Vanilla | NewLegCategory::Digital => {
                    ui.selectable_value(&mut self.new_leg.option_type, OptionType::Call, "Call");
                    ui.selectable_value(&mut self.new_leg.option_type, OptionType::Put, "Put");
                }
                NewLegCategory::Barrier => {
                    egui::ComboBox::from_id_salt("new_bar_kind")
                        .selected_text(self.new_leg.barrier_kind.short_label())
                        .width(64.0)
                        .show_ui(ui, |ui| {
                            for bk in BarrierKind::ALL {
                                ui.selectable_value(&mut self.new_leg.barrier_kind, bk, bk.label());
                            }
                        });
                    ui.selectable_value(&mut self.new_leg.option_type, OptionType::Call, "C");
                    ui.selectable_value(&mut self.new_leg.option_type, OptionType::Put, "P");
                }
                NewLegCategory::ReverseConvertible => {
                    ui.label("Nom:");
                    ui.add(
                        egui::DragValue::new(&mut self.new_leg.rc_notional)
                            .speed(10.0)
                            .range(10.0..=100_000.0)
                            .fixed_decimals(0),
                    );
                    ui.label("Cpn%:");
                    ui.add(
                        egui::DragValue::new(&mut self.new_leg.rc_coupon_pct)
                            .speed(0.2)
                            .range(0.0..=50.0)
                            .fixed_decimals(1),
                    );
                }
            }

            ui.label("K:");
            ui.add(
                egui::DragValue::new(&mut self.new_leg.strike)
                    .speed(0.5)
                    .range(1.0..=1_000.0)
                    .fixed_decimals(1),
            );

            ui.label("T(y):");
            ui.add(
                egui::DragValue::new(&mut self.new_leg.maturity)
                    .speed(0.05)
                    .range(0.02..=10.0)
                    .fixed_decimals(2),
            );
        });

        // Second row for Barrier / BRC-specific parameters
        if matches!(
            self.new_leg.category,
            NewLegCategory::Barrier | NewLegCategory::ReverseConvertible
        ) {
            self.draw_add_leg_exotic_fields(ui);
        }

        if ui.button("+ Add Position").clicked() {
            let new_leg = self.new_leg.draft_leg();
            match new_leg.to_instrument() {
                Ok(_) => {
                    self.user_legs.push(new_leg);
                    self.preset = PortfolioPreset::Custom;
                    self.last_error = None;
                    changed = true;
                }
                Err(err) => self.last_error = Some(err.to_string()),
            }
        }
        changed
    }

    fn draw_add_leg_exotic_fields(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if self.new_leg.category == NewLegCategory::ReverseConvertible {
                ui.checkbox(&mut self.new_leg.rc_has_barrier, "KI Barrier:");
            } else {
                ui.label("Barrier:");
            }
            if self.new_leg.category == NewLegCategory::Barrier || self.new_leg.rc_has_barrier {
                ui.add(
                    egui::DragValue::new(&mut self.new_leg.barrier)
                        .speed(0.5)
                        .range(1.0..=1_000.0)
                        .fixed_decimals(1),
                );
                ui.checkbox(&mut self.new_leg.discrete, "Discrete");
                if self.new_leg.discrete {
                    ui.add(
                        egui::DragValue::new(&mut self.new_leg.obs_count)
                            .speed(1.0)
                            .range(1..=252)
                            .suffix(" obs"),
                    );
                }
            }
            if self.new_leg.category == NewLegCategory::Barrier {
                ui.label("Reb:");
                ui.add(
                    egui::DragValue::new(&mut self.new_leg.rebate)
                        .speed(0.2)
                        .range(0.0..=500.0)
                        .fixed_decimals(1),
                );
                egui::ComboBox::from_id_salt("new_reb_timing")
                    .selected_text(self.new_leg.rebate_timing.label())
                    .width(80.0)
                    .show_ui(ui, |ui| {
                        for rt in RebateTiming::ALL {
                            ui.selectable_value(&mut self.new_leg.rebate_timing, rt, rt.label());
                        }
                    });
            }
        });
    }

    fn draw_legs_table(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.label(RichText::new(format!("Positions ({})", self.user_legs.len())).strong());
        if self.user_legs.is_empty() {
            ui.label(
                RichText::new("No positions. Add legs above or load a preset.")
                    .italics()
                    .color(Color32::from_gray(150)),
            );
        } else {
            let mut remove_idx: Option<usize> = None;
            egui::Grid::new("user_legs_grid")
                .num_columns(3)
                .striped(true)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Qty (N)").small().strong());
                    ui.label(RichText::new("Instrument").small().strong());
                    ui.label("");
                    ui.end_row();

                    for (idx, leg) in self.user_legs.iter_mut().enumerate() {
                        let prev = *leg;
                        let qty_mut = match leg {
                            EditableLeg::Vanilla { quantity, .. }
                            | EditableLeg::Digital { quantity, .. }
                            | EditableLeg::Barrier { quantity, .. }
                            | EditableLeg::ReverseConvertible { quantity, .. } => quantity,
                        };
                        ui.add(
                            egui::DragValue::new(qty_mut)
                                .speed(0.5)
                                .range(-10_000.0..=10_000.0)
                                .fixed_decimals(2),
                        );
                        ui.monospace(leg.summary_label());
                        if ui
                            .small_button("x")
                            .on_hover_text("Remove position")
                            .clicked()
                        {
                            remove_idx = Some(idx);
                        }
                        ui.end_row();

                        if *leg != prev {
                            self.preset = PortfolioPreset::Custom;
                            changed = true;
                        }
                    }
                });

            if let Some(idx) = remove_idx {
                self.user_legs.remove(idx);
                self.preset = PortfolioPreset::Custom;
                changed = true;
            }
        }

        ui.add_space(4.0);
        let prev_shares = self.manual_shares;
        ui.horizontal(|ui| {
            ui.label("Manual Underlying Shares:");
            ui.add(
                egui::DragValue::new(&mut self.manual_shares)
                    .speed(0.25)
                    .range(-100_000.0..=100_000.0)
                    .fixed_decimals(2),
            );
        });
        if (self.manual_shares - prev_shares).abs() > 1e-12 {
            self.preset = PortfolioPreset::Custom;
            changed = true;
        }
        changed
    }

    fn draw_hedge_controls(
        &mut self,
        ui: &mut egui::Ui,
        market: &MarketData,
        engine: PricingEngine,
    ) -> bool {
        let mut changed = false;
        ui.label(RichText::new("Auto-Hedge (Clean Re-Hedging)").strong());
        ui.horizontal_wrapped(|ui| {
            ui.label("Vega Hedge:");
            egui::ComboBox::from_id_salt("hedge_kind")
                .selected_text(self.hedge_form.kind.label())
                .width(105.0)
                .show_ui(ui, |ui| {
                    for kind in [AnalyticKind::VanillaCall, AnalyticKind::VanillaPut] {
                        ui.selectable_value(&mut self.hedge_form.kind, kind, kind.label());
                    }
                });
            ui.label("K:");
            ui.add(
                egui::DragValue::new(&mut self.hedge_form.strike)
                    .speed(0.5)
                    .range(1.0..=1_000.0)
                    .fixed_decimals(1),
            );
            if ui.small_button("ATM").clicked() {
                self.hedge_form.strike = market.spot.value();
            }
            ui.label("T(y):");
            ui.add(
                egui::DragValue::new(&mut self.hedge_form.maturity)
                    .speed(0.05)
                    .range(0.05..=10.0)
                    .fixed_decimals(2),
            );
        });

        let prev_zero_pv = self.zero_initial_pv;
        ui.checkbox(
            &mut self.zero_initial_pv,
            "Zero initial PV at start (PnL view)",
        );
        if self.zero_initial_pv != prev_zero_pv {
            self.preset = PortfolioPreset::Custom;
            changed = true;
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button("Delta / Vega Hedge").clicked() {
                match self.apply_delta_vega_hedge(market, engine) {
                    Ok(()) => {
                        self.preset = PortfolioPreset::Custom;
                        self.last_error = None;
                        changed = true;
                    }
                    Err(err) => self.last_error = Some(err.to_string()),
                }
            }
            if ui.button("Delta Hedge Only").clicked() {
                match self.apply_delta_hedge(market, engine) {
                    Ok(()) => {
                        self.preset = PortfolioPreset::Custom;
                        self.last_error = None;
                        changed = true;
                    }
                    Err(err) => self.last_error = Some(err.to_string()),
                }
            }
            if ui.button("Clear Hedges").clicked() {
                self.auto_vega_hedge = None;
                self.auto_delta_shares = 0.0;
                self.preset = PortfolioPreset::Custom;
                self.last_error = None;
                changed = true;
            }
        });

        ui.add_space(4.0);
        self.draw_active_hedges(ui);
        changed
    }

    fn draw_active_hedges(&self, ui: &mut egui::Ui) {
        let hedge_col = Color32::from_rgb(130, 200, 240);
        if let Some((inst, qty)) = self.auto_vega_hedge {
            ui.monospace(
                RichText::new(format!(
                    "Vega Hedge:  {qty:+.2}x {:.2}Y K={:.1} {}",
                    inst.maturity.years(),
                    inst.strike.value(),
                    inst.kind.label(),
                ))
                .color(hedge_col),
            );
        } else {
            ui.monospace(RichText::new("Vega Hedge:  none").color(Color32::from_gray(135)));
        }
        if self.auto_delta_shares.abs() > 1e-9 {
            ui.monospace(
                RichText::new(format!(
                    "Delta Hedge: {:+.3} underlying shares",
                    self.auto_delta_shares
                ))
                .color(hedge_col),
            );
        } else {
            ui.monospace(RichText::new("Delta Hedge: none").color(Color32::from_gray(135)));
        }
        if self.zero_initial_pv {
            ui.monospace(
                RichText::new(format!(
                    "Cash Offset: {:+.2} (PV = 0)",
                    self.auto_cash_offset
                ))
                .color(Color32::from_gray(165)),
            );
        }
    }
}

fn draw_start_greeks(ui: &mut egui::Ui, market: &MarketData, current_greeks: Greeks) {
    ui.label(
        RichText::new(format!(
            "Start Greeks @ S0={:.1}, Vol={:.0}%",
            market.spot.value(),
            market.flat_vol.value() * 100.0
        ))
        .strong(),
    );
    egui::Grid::new("start_greeks_grid")
        .num_columns(4)
        .spacing([12.0, 3.0])
        .show(ui, |ui| {
            ui.monospace(format!("PV:    {:+.3}", current_greeks.pv));
            ui.monospace(format!("Delta: {:+.3}", current_greeks.delta));
            ui.monospace(format!("Gamma: {:+.4}", current_greeks.gamma));
            ui.monospace(format!("Vega:  {:+.3}", current_greeks.vega));
            ui.end_row();
            ui.monospace(format!("Vanna: {:+.3}", current_greeks.vanna));
            ui.monospace(format!("Volga: {:+.3}", current_greeks.volga));
            ui.monospace(format!("Charm: {:+.3}", current_greeks.charm));
            ui.monospace(format!("Theta: {:+.3}", current_greeks.theta));
            ui.end_row();
        });
}

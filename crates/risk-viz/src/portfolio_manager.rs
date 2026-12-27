//! Interactive Portfolio Manager window for building custom option portfolios,
//! switching back to the reference issuer portfolio, and applying clean Delta/Vega re-hedges.

use eframe::egui::{self, Color32, RichText};
use risk_core::{
    AnalyticKind, DomainError, Greeks, MarketData, PortfolioSoA, Strike, TimeToMaturity,
    VegaHedgeInstrument, price_portfolio_at_market, solve_delta_hedge, solve_delta_vega_hedge,
};

/// Editable option position managed in the UI before compilation into a validated `PortfolioSoA`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EditableLeg {
    pub kind: AnalyticKind,
    pub quantity: f64,
    pub strike: f64,
    pub maturity: f64,
}

/// Interactive portfolio editor state with separated user legs and auto-hedge legs
/// so re-hedging always cleanly replaces previous hedges.
#[derive(Debug, Clone)]
pub struct PortfolioManager {
    is_reference: bool,
    user_legs: Vec<EditableLeg>,
    manual_shares: f64,
    auto_vega_hedge: Option<EditableLeg>,
    auto_delta_shares: f64,
    zero_initial_pv: bool,
    auto_cash_offset: f64,

    // New-leg input form
    new_kind: AnalyticKind,
    new_quantity: f64,
    new_strike: f64,
    new_maturity: f64,

    // Configurable Vega hedge instrument
    hedge_kind: AnalyticKind,
    hedge_strike: f64,
    hedge_maturity: f64,

    last_error: Option<String>,
}

impl PortfolioManager {
    /// Initializes the manager pre-populated with the canonical reference issuer portfolio.
    ///
    /// # Errors
    /// Returns [`DomainError`] if reference hedge calculation fails.
    pub fn from_reference(market: &MarketData) -> Result<Self, DomainError> {
        let mut mgr = Self {
            is_reference: true,
            user_legs: Vec::new(),
            manual_shares: 0.0,
            auto_vega_hedge: None,
            auto_delta_shares: 0.0,
            zero_initial_pv: true,
            auto_cash_offset: 0.0,
            new_kind: AnalyticKind::VanillaCall,
            new_quantity: -10.0,
            new_strike: market.spot.value(),
            new_maturity: 1.0,
            hedge_kind: AnalyticKind::VanillaCall,
            hedge_strike: market.spot.value(),
            hedge_maturity: 1.0,
            last_error: None,
        };
        mgr.reset_to_reference(market)?;
        Ok(mgr)
    }

    /// Resets the portfolio to the canonical Delta/Vega-neutral reference issuer portfolio.
    ///
    /// # Errors
    /// Returns [`DomainError`] if reference hedge calculation fails.
    pub fn reset_to_reference(&mut self, market: &MarketData) -> Result<(), DomainError> {
        self.user_legs = vec![
            EditableLeg {
                kind: AnalyticKind::VanillaPut,
                quantity: -10.0,
                strike: 90.0,
                maturity: 1.0,
            },
            EditableLeg {
                kind: AnalyticKind::DigitalPut,
                quantity: -50.0,
                strike: 95.0,
                maturity: 0.5,
            },
        ];
        self.manual_shares = 0.0;
        self.zero_initial_pv = true;
        self.hedge_kind = AnalyticKind::VanillaCall;
        self.hedge_strike = 105.0;
        self.hedge_maturity = 1.0;
        self.apply_delta_vega_hedge(market)?;
        self.is_reference = true;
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
        self.is_reference = false;
        self.last_error = None;
    }

    /// Whether the current portfolio is the unmodified reference issuer portfolio.
    #[must_use]
    pub const fn is_reference(&self) -> bool {
        self.is_reference
    }

    /// Number of user-defined option legs (excluding any auto-hedge leg).
    #[must_use]
    pub fn user_leg_count(&self) -> usize {
        self.user_legs.len()
    }

    /// Whether an automatic Vega hedge leg is currently active.
    #[must_use]
    pub const fn has_vega_hedge(&self) -> bool {
        self.auto_vega_hedge.is_some()
    }

    /// Whether an automatic Delta underlying hedge is currently active.
    #[must_use]
    pub fn has_delta_hedge(&self) -> bool {
        self.auto_delta_shares.abs() > 1e-9
    }

    /// Compiles only the unhedged user legs + manual underlying shares into a `PortfolioSoA`.
    fn build_base_portfolio(&self) -> Result<PortfolioSoA, DomainError> {
        let mut p = PortfolioSoA::with_capacity(self.user_legs.len() + 1);
        for leg in &self.user_legs {
            p.add_option(
                leg.kind,
                Strike::new(leg.strike)?,
                TimeToMaturity::new(leg.maturity)?,
                leg.quantity,
            )?;
        }
        if self.manual_shares != 0.0 {
            p.add_underlying(self.manual_shares)?;
        }
        Ok(p)
    }

    /// Compiles the full portfolio (user legs + auto-hedges + optional PV=0 cash offset)
    /// into a validated `PortfolioSoA` ready for `risk-core` surface evaluation.
    ///
    /// # Errors
    /// Returns [`DomainError`] if any leg has invalid parameters.
    pub fn build_portfolio(&mut self, market: &MarketData) -> Result<PortfolioSoA, DomainError> {
        let mut p = self.build_base_portfolio()?;

        if let Some(hedge_leg) = self.auto_vega_hedge {
            p.add_option(
                hedge_leg.kind,
                Strike::new(hedge_leg.strike)?,
                TimeToMaturity::new(hedge_leg.maturity)?,
                hedge_leg.quantity,
            )?;
        }
        if self.auto_delta_shares != 0.0 {
            p.add_underlying(self.auto_delta_shares)?;
        }

        if self.zero_initial_pv {
            let pv = price_portfolio_at_market(&p, market).pv;
            let offset = if pv.abs() > 1e-12 { -pv } else { 0.0 };
            self.auto_cash_offset = offset;
            if offset != 0.0 {
                p.add_cash(offset)?;
            }
        } else {
            self.auto_cash_offset = 0.0;
        }

        Ok(p)
    }

    /// Cleanly replaces any existing auto-hedges with a fresh Delta + Vega hedge at `market`.
    fn apply_delta_vega_hedge(&mut self, market: &MarketData) -> Result<(), DomainError> {
        let base = self.build_base_portfolio()?;
        let inst = VegaHedgeInstrument::new(
            self.hedge_kind,
            Strike::new(self.hedge_strike)?,
            TimeToMaturity::new(self.hedge_maturity)?,
        );
        let sol = solve_delta_vega_hedge(&base, inst, market)?;

        self.auto_vega_hedge = if sol.vega_hedge_qty.abs() > 1e-12 {
            Some(EditableLeg {
                kind: inst.kind,
                quantity: sol.vega_hedge_qty,
                strike: inst.strike.value(),
                maturity: inst.maturity.years(),
            })
        } else {
            None
        };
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

    /// Cleanly replaces any existing auto-hedges with a Delta-only underlying hedge at `market`.
    fn apply_delta_hedge(&mut self, market: &MarketData) -> Result<(), DomainError> {
        let base = self.build_base_portfolio()?;
        let sol = solve_delta_hedge(&base, market);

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
    ) -> bool {
        let mut changed = false;

        egui::Window::new("Portfolio Manager")
            .open(open)
            .resizable(true)
            .default_width(470.0)
            .min_width(400.0)
            .show(ctx, |ui| {
                changed |= self.draw_contents(ui, market, current_greeks);
            });

        changed
    }

    fn draw_contents(
        &mut self,
        ui: &mut egui::Ui,
        market: &MarketData,
        current_greeks: Greeks,
    ) -> bool {
        let mut changed = false;

        changed |= self.draw_preset_bar(ui, market);
        ui.separator();

        changed |= self.draw_add_leg_form(ui);
        ui.add_space(6.0);
        ui.separator();

        changed |= self.draw_legs_table(ui);
        ui.add_space(6.0);
        ui.separator();

        changed |= self.draw_hedge_controls(ui, market);

        if let Some(err) = &self.last_error {
            ui.add_space(4.0);
            ui.colored_label(Color32::from_rgb(240, 90, 90), format!("Error: {err}"));
        }

        ui.add_space(6.0);
        ui.separator();

        draw_start_greeks(ui, market, current_greeks);

        changed
    }

    fn draw_preset_bar(&mut self, ui: &mut egui::Ui, market: &MarketData) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            let badge = if self.is_reference {
                RichText::new("Reference Issuer Portfolio").color(Color32::from_rgb(110, 210, 155))
            } else {
                RichText::new("Custom Portfolio").color(Color32::from_rgb(245, 200, 95))
            };
            ui.label(badge.strong());

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Clear All").clicked() {
                    self.clear();
                    changed = true;
                }
                if ui.button("Reference Portfolio").clicked() {
                    match self.reset_to_reference(market) {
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
        ui.label(RichText::new("Add Option Leg").strong());
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("new_leg_kind")
                .selected_text(self.new_kind.label())
                .width(108.0)
                .show_ui(ui, |ui| {
                    for kind in AnalyticKind::ALL {
                        ui.selectable_value(&mut self.new_kind, kind, kind.label());
                    }
                });

            ui.label("N:");
            ui.add(
                egui::DragValue::new(&mut self.new_quantity)
                    .speed(1.0)
                    .range(-10_000.0..=10_000.0)
                    .fixed_decimals(1),
            );

            ui.label("K:");
            ui.add(
                egui::DragValue::new(&mut self.new_strike)
                    .speed(0.5)
                    .range(1.0..=1_000.0)
                    .fixed_decimals(1),
            );

            ui.label("T(y):");
            ui.add(
                egui::DragValue::new(&mut self.new_maturity)
                    .speed(0.05)
                    .range(0.01..=10.0)
                    .fixed_decimals(2),
            );

            if ui.button("+ Add").clicked() {
                if let (Ok(_), Ok(_)) = (
                    Strike::new(self.new_strike),
                    TimeToMaturity::new(self.new_maturity),
                ) {
                    self.user_legs.push(EditableLeg {
                        kind: self.new_kind,
                        quantity: self.new_quantity,
                        strike: self.new_strike,
                        maturity: self.new_maturity,
                    });
                    self.is_reference = false;
                    self.last_error = None;
                    changed = true;
                } else {
                    self.last_error = Some("Invalid strike or maturity.".to_owned());
                }
            }
        });
        ui.label(
            RichText::new("Tip: N > 0 = Long, N < 0 = Short. Drag values in table to tweak live.")
                .small()
                .color(Color32::from_gray(150)),
        );
        changed
    }

    fn draw_legs_table(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.label(RichText::new(format!("Option Legs ({})", self.user_legs.len())).strong());
        if self.user_legs.is_empty() {
            ui.label(
                RichText::new("No option legs. Add legs above or load Reference Portfolio.")
                    .italics()
                    .color(Color32::from_gray(150)),
            );
        } else {
            let mut remove_idx: Option<usize> = None;
            egui::Grid::new("user_legs_grid")
                .num_columns(5)
                .striped(true)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Type").small().strong());
                    ui.label(RichText::new("Qty (N)").small().strong());
                    ui.label(RichText::new("Strike (K)").small().strong());
                    ui.label(RichText::new("Expiry (T)").small().strong());
                    ui.label("");
                    ui.end_row();

                    for (idx, leg) in self.user_legs.iter_mut().enumerate() {
                        let prev = *leg;
                        egui::ComboBox::from_id_salt(("leg_kind", idx))
                            .selected_text(leg.kind.label())
                            .width(105.0)
                            .show_ui(ui, |ui| {
                                for kind in AnalyticKind::ALL {
                                    ui.selectable_value(&mut leg.kind, kind, kind.label());
                                }
                            });
                        ui.add(
                            egui::DragValue::new(&mut leg.quantity)
                                .speed(0.5)
                                .range(-10_000.0..=10_000.0)
                                .fixed_decimals(2),
                        );
                        ui.add(
                            egui::DragValue::new(&mut leg.strike)
                                .speed(0.5)
                                .range(1.0..=1_000.0)
                                .fixed_decimals(1),
                        );
                        ui.add(
                            egui::DragValue::new(&mut leg.maturity)
                                .speed(0.02)
                                .range(0.01..=10.0)
                                .fixed_decimals(2),
                        );
                        if ui.small_button("x").on_hover_text("Remove leg").clicked() {
                            remove_idx = Some(idx);
                        }
                        ui.end_row();

                        if *leg != prev {
                            self.is_reference = false;
                            changed = true;
                        }
                    }
                });

            if let Some(idx) = remove_idx {
                self.user_legs.remove(idx);
                self.is_reference = false;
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
            self.is_reference = false;
            changed = true;
        }
        changed
    }

    fn draw_hedge_controls(&mut self, ui: &mut egui::Ui, market: &MarketData) -> bool {
        let mut changed = false;
        ui.label(RichText::new("Auto-Hedge (Clean Re-Hedging)").strong());
        ui.horizontal_wrapped(|ui| {
            ui.label("Vega Hedge:");
            egui::ComboBox::from_id_salt("hedge_kind")
                .selected_text(self.hedge_kind.label())
                .width(105.0)
                .show_ui(ui, |ui| {
                    for kind in [AnalyticKind::VanillaCall, AnalyticKind::VanillaPut] {
                        ui.selectable_value(&mut self.hedge_kind, kind, kind.label());
                    }
                });
            ui.label("K:");
            ui.add(
                egui::DragValue::new(&mut self.hedge_strike)
                    .speed(0.5)
                    .range(1.0..=1_000.0)
                    .fixed_decimals(1),
            );
            if ui.small_button("ATM").clicked() {
                self.hedge_strike = market.spot.value();
            }
            ui.label("T(y):");
            ui.add(
                egui::DragValue::new(&mut self.hedge_maturity)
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
            self.is_reference = false;
            changed = true;
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button("Delta / Vega Hedge").clicked() {
                match self.apply_delta_vega_hedge(market) {
                    Ok(()) => {
                        self.is_reference = false;
                        self.last_error = None;
                        changed = true;
                    }
                    Err(err) => self.last_error = Some(err.to_string()),
                }
            }
            if ui.button("Delta Hedge Only").clicked() {
                match self.apply_delta_hedge(market) {
                    Ok(()) => {
                        self.is_reference = false;
                        self.last_error = None;
                        changed = true;
                    }
                    Err(err) => self.last_error = Some(err.to_string()),
                }
            }
            if ui.button("Clear Hedges").clicked() {
                self.auto_vega_hedge = None;
                self.auto_delta_shares = 0.0;
                self.is_reference = false;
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
        if let Some(leg) = self.auto_vega_hedge {
            ui.monospace(
                RichText::new(format!(
                    "Vega Hedge:  {:+.2}x {:.2}Y K={:.1} {}",
                    leg.quantity,
                    leg.maturity,
                    leg.strike,
                    leg.kind.label(),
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

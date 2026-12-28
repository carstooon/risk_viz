//! Pure quantitative pricing and risk-surface evaluation library for `risk-viz`.
//!
//! Strictly decoupled from rendering, UI, and I/O.

pub mod analytic;
pub mod engine;
pub mod error;
pub mod hedge;
pub mod instrument;
pub mod market;
pub mod math;
pub mod pde;
pub mod portfolio;
pub mod surface;
pub mod types;
pub mod vol;

pub use analytic::{
    price_option, price_portfolio, price_portfolio_at_market, reference_issuer_portfolio,
    reference_issuer_spec, reference_market,
};
pub use engine::{
    PricingEngine, evaluate_surface, price_portfolio_with_engine, solve_delta_hedge_with_engine,
    solve_delta_vega_hedge_with_engine, zero_pv_cash_offset_with_engine,
};
pub use error::DomainError;
pub use hedge::{
    HedgeSolution, VegaHedgeInstrument, apply_hedge, apply_hedge_portfolio, solve_delta_hedge,
    solve_delta_hedge_pde, solve_delta_vega_hedge, solve_delta_vega_hedge_pde, zero_pv_cash_offset,
    zero_pv_cash_offset_pde,
};
pub use instrument::{
    AdvancedInstrument, BarrierKind, BarrierMonitoring, BarrierOption, CouponPayment,
    CouponSchedule, Instrument, ObservationSchedule, OptionType, Portfolio, Position, RebateTiming,
    ReverseConvertible,
};
pub use market::{CashDividend, DividendSchedule, MarketData, YieldCurve};
pub use pde::{
    DividendPolicy, PdeConfig, PdeWorkspace, evaluate_pde_surface, price_instrument_pde,
    price_portfolio_pde, price_portfolio_pde_at_market, reference_exotic_issuer_portfolio,
    reference_exotic_issuer_spec,
};
pub use portfolio::{AnalyticKind, Greeks, OptionLeg, PortfolioSoA, RiskMetric};
pub use surface::{
    NonNegativeAxis, PositiveAxis, RiskSurface, SurfaceAxes, SurfaceKind, evaluate_analytic_surface,
};
pub use types::{
    BarrierLevel, DiscountFactor, NonNegativeF64, PositiveF64, Rate, Spot, Strike, TailThreshold,
    TimeAdvance, TimeToMaturity, Volatility,
};
pub use vol::{
    AtmVarianceCurve, CalibrationReport, ImpliedVolSurface, LocalVolConfig, LocalVolDiagnostics,
    LocalVolSurface, SsviParams, SurfaceArbitrageReport, TotalVarianceJet, VolQuote, VolStickyRule,
    black76_implied_vol, black76_price, evaluate_implied_vol_surface, evaluate_local_vol_surface,
    reference_local_vol_market,
};

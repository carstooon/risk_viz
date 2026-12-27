//! Pure quantitative pricing and risk-surface evaluation library for `risk-viz`.
//!
//! Strictly decoupled from rendering, UI, and I/O.

pub mod analytic;
pub mod error;
pub mod hedge;
pub mod market;
pub mod math;
pub mod portfolio;
pub mod surface;
pub mod types;

pub use analytic::{
    price_option, price_portfolio, price_portfolio_at_market, reference_issuer_portfolio,
    reference_market,
};
pub use error::DomainError;
pub use hedge::{
    HedgeSolution, VegaHedgeInstrument, apply_hedge, solve_delta_hedge, solve_delta_vega_hedge,
};
pub use market::{CashDividend, DividendSchedule, MarketData, YieldCurve};
pub use portfolio::{AnalyticKind, Greeks, PortfolioSoA, RiskMetric};
pub use surface::{AxisSpec, RiskSurface, SurfaceAxes, evaluate_analytic_surface};
pub use types::{
    DiscountFactor, NonNegativeF64, PositiveF64, Rate, Spot, Strike, TimeToMaturity, Volatility,
};

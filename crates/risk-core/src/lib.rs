//! Pure quantitative pricing and risk-surface evaluation library for `risk-viz`.
//!
//! Strictly decoupled from rendering, UI, and I/O.

pub mod error;
pub mod market;
pub mod types;

pub use error::DomainError;
pub use market::{CashDividend, DividendSchedule, MarketData, YieldCurve};
pub use types::{
    DiscountFactor, NonNegativeF64, PositiveF64, Rate, Spot, Strike, TimeToMaturity, Volatility,
};

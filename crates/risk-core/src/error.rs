use thiserror::Error;

/// Domain and numerical validation errors for `risk-core`.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DomainError {
    #[error("{name} must be finite, got {value}")]
    NotFinite { name: &'static str, value: f64 },

    #[error("{name} must be strictly positive (> 0), got {value}")]
    NotPositive { name: &'static str, value: f64 },

    #[error("{name} must be non-negative (>= 0), got {value}")]
    Negative { name: &'static str, value: f64 },

    #[error("{name} must be in {range}, got {value}")]
    OutOfRange {
        name: &'static str,
        range: &'static str,
        value: f64,
    },

    #[error("invalid schedule: {reason}")]
    InvalidSchedule { reason: &'static str },

    #[error("invalid grid specification: {reason}")]
    InvalidGrid { reason: &'static str },

    #[error("hedge calculation failed: {reason}")]
    HedgeFailure { reason: &'static str },

    #[error("invalid instrument specification: {reason}")]
    InvalidInstrument { reason: &'static str },

    #[error("PDE solver failed: {reason}")]
    PdeFailure { reason: &'static str },

    #[error("arbitrage violation: {reason}")]
    ArbitrageViolation { reason: &'static str },

    #[error("implied volatility inversion failed: {reason}")]
    ImpliedVolFailure { reason: &'static str },

    #[error("volatility surface calibration failed: {reason}")]
    CalibrationFailure { reason: &'static str },
}

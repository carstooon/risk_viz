//! Black-76 forward option pricing and safeguarded Newton-bisection implied volatility inversion.

use crate::{
    DomainError,
    instrument::OptionType,
    math::{norm_cdf, norm_pdf},
    types::{DiscountFactor, NonNegativeF64, PositiveF64, Strike, TimeToMaturity, Volatility},
};

/// Selects the out-of-the-money option type (`Put` for `strike < forward`, `Call` otherwise)
/// for numerically well-conditioned Black-76 price/IV conversions.
#[inline]
pub(crate) fn otm_option_type(forward: f64, strike: f64) -> OptionType {
    if strike < forward {
        OptionType::Put
    } else {
        OptionType::Call
    }
}

/// Black-76 European option price from validated domain inputs:
/// - Call: `P(0, T) * (F * N(d1) - K * N(d2))`
/// - Put:  `P(0, T) * (K * N(-d2) - F * N(-d1))`
#[inline]
pub fn black76_price(
    option_type: OptionType,
    forward: PositiveF64,
    strike: Strike,
    maturity: TimeToMaturity,
    discount_factor: DiscountFactor,
    vol: Volatility,
) -> f64 {
    black76_price_raw(
        option_type,
        forward.value(),
        strike.value(),
        maturity.years(),
        discount_factor.value(),
        vol.value(),
    )
}

/// Internal hot-path Black-76 price on already-validated positive scalars.
#[inline]
pub(crate) fn black76_price_raw(
    option_type: OptionType,
    forward: f64,
    strike: f64,
    maturity: f64,
    discount_factor: f64,
    vol: f64,
) -> f64 {
    if maturity <= 0.0 || vol <= 0.0 {
        return discount_factor * intrinsic_value(option_type, forward, strike);
    }
    let vol_sqrt_t = vol * maturity.sqrt();
    if vol_sqrt_t <= 1e-15 {
        return discount_factor * intrinsic_value(option_type, forward, strike);
    }
    let d1 = ((forward / strike).ln() + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    match option_type {
        OptionType::Call => discount_factor * (forward * norm_cdf(d1) - strike * norm_cdf(d2)),
        OptionType::Put => discount_factor * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1)),
    }
}

#[inline]
fn intrinsic_value(option_type: OptionType, forward: f64, strike: f64) -> f64 {
    match option_type {
        OptionType::Call => (forward - strike).max(0.0),
        OptionType::Put => (strike - forward).max(0.0),
    }
}

#[inline]
fn black76_vega_raw(
    forward: f64,
    strike: f64,
    maturity: f64,
    discount_factor: f64,
    vol: f64,
) -> f64 {
    let sqrt_t = maturity.sqrt();
    let vol_sqrt_t = vol * sqrt_t;
    if vol_sqrt_t <= 1e-15 {
        return 0.0;
    }
    let d1 = ((forward / strike).ln() + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
    discount_factor * forward * norm_pdf(d1) * sqrt_t
}

/// Inverts a European option price to its unique Black-76 implied volatility via
/// safeguarded Newton-Raphson with bisection fallback.
///
/// # Errors
/// Returns [`DomainError::ImpliedVolFailure`] if `maturity == 0`, `target_price` violates strict
/// no-arbitrage bounds `(intrinsic, upper)`, or the solver fails to converge.
pub fn black76_implied_vol(
    option_type: OptionType,
    forward: PositiveF64,
    strike: Strike,
    maturity: TimeToMaturity,
    discount_factor: DiscountFactor,
    target_price: NonNegativeF64,
) -> Result<Volatility, DomainError> {
    black76_implied_vol_raw(
        option_type,
        forward.value(),
        strike.value(),
        maturity.years(),
        discount_factor.value(),
        target_price.value(),
    )
}

/// Internal Black-76 implied volatility inversion on raw validated scalars.
pub(crate) fn black76_implied_vol_raw(
    option_type: OptionType,
    forward: f64,
    strike: f64,
    maturity: f64,
    discount_factor: f64,
    target_price: f64,
) -> Result<Volatility, DomainError> {
    if !forward.is_finite()
        || !strike.is_finite()
        || !maturity.is_finite()
        || !discount_factor.is_finite()
        || !target_price.is_finite()
    {
        return Err(DomainError::ImpliedVolFailure {
            reason: "inputs must be finite",
        });
    }
    if forward <= 0.0 || strike <= 0.0 || maturity <= 0.0 || discount_factor <= 0.0 {
        return Err(DomainError::ImpliedVolFailure {
            reason: "forward, strike, maturity, and discount factor must be strictly positive",
        });
    }

    let intrinsic = discount_factor * intrinsic_value(option_type, forward, strike);
    let upper = discount_factor
        * match option_type {
            OptionType::Call => forward,
            OptionType::Put => strike,
        };

    if target_price <= intrinsic || target_price >= upper {
        return Err(DomainError::ImpliedVolFailure {
            reason: "target price violates strict Black-76 no-arbitrage bounds",
        });
    }

    let mut lo = 1e-8;
    let mut hi = 5.0;
    let f_lo = black76_price_raw(option_type, forward, strike, maturity, discount_factor, lo)
        - target_price;
    if f_lo > 0.0 {
        return Err(DomainError::ImpliedVolFailure {
            reason: "target price is below minimum resolvable volatility (1e-8)",
        });
    }
    if f_lo.abs() <= 1e-15 {
        return Volatility::new(lo);
    }

    let mut f_hi = black76_price_raw(option_type, forward, strike, maturity, discount_factor, hi)
        - target_price;
    while f_hi < 0.0 && hi < 20.0 {
        lo = hi;
        hi = (hi * 2.0).min(20.0);
        f_hi = black76_price_raw(option_type, forward, strike, maturity, discount_factor, hi)
            - target_price;
    }
    if f_hi < 0.0 {
        return Err(DomainError::ImpliedVolFailure {
            reason: "target price exceeds maximum volatility bracket (20.0)",
        });
    }

    let price_tol = 1e-14 * upper.max(1.0);
    // Start at Brenner-Subrahmanyam guess clamped inside bracket.
    let mut sigma = (2.0 * std::f64::consts::PI / maturity).sqrt() * (target_price / upper);
    if !sigma.is_finite() || sigma <= lo || sigma >= hi {
        sigma = f64::midpoint(lo, hi);
    }

    for _ in 0..100 {
        let diff = black76_price_raw(
            option_type,
            forward,
            strike,
            maturity,
            discount_factor,
            sigma,
        ) - target_price;

        if diff.abs() <= price_tol || (hi - lo) <= 1e-12 * sigma.max(1.0) {
            return Volatility::new(sigma);
        }

        if diff < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }

        let vega = black76_vega_raw(forward, strike, maturity, discount_factor, sigma);
        let newton = if vega > 1e-14 * upper {
            sigma - diff / vega
        } else {
            f64::NAN
        };

        sigma = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
    }

    Err(DomainError::ImpliedVolFailure {
        reason: "safeguarded Newton-bisection failed to converge within 100 iterations",
    })
}

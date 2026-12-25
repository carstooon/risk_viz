//! Core numerical math primitives (standard normal PDF/CDF backed by `libm::erfc`).

use std::f64::consts::FRAC_1_SQRT_2;

/// `1 / sqrt(2 * pi)`
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function `Phi(x) = 0.5 * erfc(-x / sqrt(2))`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_cdf_symmetry_and_reference_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((norm_cdf(1.0) - 0.841_344_746_068_542_9).abs() < 1e-15);
        assert!((norm_cdf(-1.959_963_984_540_054) - 0.025).abs() < 1e-14);
        assert!((norm_cdf(-6.0) - 9.865_876_450_376_98e-10).abs() < 1e-22);

        for x in [0.1, 0.45, 1.5, 3.7, 6.2] {
            assert!((norm_cdf(x) + norm_cdf(-x) - 1.0).abs() < 1e-15);
        }
    }
}

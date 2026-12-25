//! Core numerical math primitives (standard normal PDF/CDF via high-precision `erfc`).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// `1 / sqrt(2 * pi)`
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function `Phi(x) = 0.5 * erfc(-x / sqrt(2))`.
///
/// Full IEEE 754 `f64` accuracy (~1e-15 relative error across the entire real line, including deep
/// tails), avoiding the ~1e-7 truncation noise that breaks second-order finite-difference checks.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x * FRAC_1_SQRT_2)
}

/// Complementary error function `erfc(x)` using W. J. Cody's rational Chebyshev approximations
/// (Mathematics of Computation, 1969), accurate to ~1e-15 across all finite `f64`.
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();

    if y <= 0.46875 {
        // Evaluate erf(y) directly on [0, 0.46875] and return 1 - erf(x)
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-1,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let z = y * y;
        let mut xnum = A[4] * z;
        let mut xden = z;
        for i in 0..3 {
            xnum = (xnum + A[i]) * z;
            xden = (xden + B[i]) * z;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_val;
    }

    let result = if y <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-1,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-8,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let ratio = (xnum + C[7]) / (xden + D[7]);
        // Split y into 1/16 grid to preserve precision in exp(-y*y)
        let y_sq = (y * 16.0).trunc() / 16.0;
        let del = (y - y_sq) * (y + y_sq);
        (-y_sq * y_sq).exp() * (-del).exp() * ratio
    } else if y < 26.543 {
        const P: [f64; 6] = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let z = 1.0 / (y * y);
        let mut xnum = P[5] * z;
        let mut xden = z;
        for i in 0..4 {
            xnum = (xnum + P[i]) * z;
            xden = (xden + Q[i]) * z;
        }
        let inv_sqrt_pi = 1.0 / PI.sqrt();
        let ratio = (inv_sqrt_pi - z * (xnum + P[4]) / (xden + Q[4])) / y;
        let y_sq = (y * 16.0).trunc() / 16.0;
        let del = (y - y_sq) * (y + y_sq);
        (-y_sq * y_sq).exp() * (-del).exp() * ratio
    } else {
        0.0
    };

    if x < 0.0 { 2.0 - result } else { result }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_cdf_symmetry_and_reference_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-15);
        // Reference values from high-precision tables
        assert!((norm_cdf(1.0) - 0.841_344_746_068_542_9).abs() < 1e-15);
        assert!((norm_cdf(-1.959_963_984_540_054) - 0.025).abs() < 1e-14);
        assert!((norm_cdf(5.0) - 0.999_999_713_348_428_1).abs() < 1e-15);
        // Deep left tail accuracy (no catastrophic 1 - (1 - eps) cancellation)
        assert!((norm_cdf(-6.0) - 9.865_876_450_376_98e-10).abs() < 1e-22);

        for x in [0.1, 0.45, 1.5, 3.7, 6.2] {
            assert!((norm_cdf(x) + norm_cdf(-x) - 1.0).abs() < 1e-15);
        }
    }
}

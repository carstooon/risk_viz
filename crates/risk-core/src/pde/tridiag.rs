//! Tridiagonal Thomas solver (`O(N_S)`) and monotone cubic Hermite (PCHIP) interpolation.
//!
//! Both routines reuse caller-provided scratch buffers so inner PDE loops run with zero
//! heap allocations.

use fearless_simd::{Simd, f64x4, prelude::*};

use crate::DomainError;

const MIN_PIVOT: f64 = 1e-15;

/// Reusable scratch buffers for the tridiagonal Thomas algorithm.
#[derive(Debug, Clone, Default)]
pub struct ThomasWorkspace {
    c_prime: Vec<f64>,
    d_prime: Vec<f64>,
}

impl ThomasWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_len(&mut self, n: usize) {
        if self.c_prime.len() < n {
            self.c_prime.resize(n, 0.0);
        }
        if self.d_prime.len() < n {
            self.d_prime.resize(n, 0.0);
        }
    }
}

/// Solves a tridiagonal linear system `A x = rhs` using the Thomas algorithm in `O(n)` time.
///
/// Indexing convention:
/// - `diag[i]` is the main diagonal `A_{i,i}` for `i = 0..n`.
/// - `lower[i]` is the subdiagonal `A_{i,i-1}` for `i = 1..n` (`lower[0]` is ignored).
/// - `upper[i]` is the superdiagonal `A_{i,i+1}` for `i = 0..n-1` (`upper[n-1]` is ignored).
///
/// # Errors
/// Returns [`DomainError::PdeFailure`] if slice lengths mismatch, `n == 0`, or a near-zero /
/// non-finite pivot is encountered.
pub fn solve_tridiagonal(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    ws: &mut ThomasWorkspace,
) -> Result<(), DomainError> {
    let n = diag.len();
    if n == 0 || lower.len() != n || upper.len() != n || rhs.len() != n || out.len() != n {
        return Err(DomainError::PdeFailure {
            reason: "tridiagonal system dimension mismatch or empty system",
        });
    }

    ws.ensure_len(n);
    let c_prime = &mut ws.c_prime[..n];
    let d_prime = &mut ws.d_prime[..n];

    let pivot0 = diag[0];
    if !pivot0.is_finite() || pivot0.abs() < MIN_PIVOT {
        return Err(DomainError::PdeFailure {
            reason: "near-zero or non-finite initial pivot in Thomas solver",
        });
    }

    if n == 1 {
        let x0 = rhs[0] / pivot0;
        if !x0.is_finite() {
            return Err(DomainError::PdeFailure {
                reason: "non-finite solution in 1x1 tridiagonal solve",
            });
        }
        out[0] = x0;
        return Ok(());
    }

    c_prime[0] = upper[0] / pivot0;
    d_prime[0] = rhs[0] / pivot0;

    // Forward elimination
    for i in 1..n {
        let denom = diag[i] - lower[i] * c_prime[i - 1];
        if !denom.is_finite() || denom.abs() < MIN_PIVOT {
            return Err(DomainError::PdeFailure {
                reason: "near-zero or non-finite pivot during Thomas forward sweep",
            });
        }
        let inv_denom = 1.0 / denom;
        if i < n - 1 {
            c_prime[i] = upper[i] * inv_denom;
        }
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) * inv_denom;
    }

    // Back substitution
    out[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = d_prime[i] - c_prime[i] * out[i + 1];
    }

    Ok(())
}

/// Reusable AoSoA-4 scratch buffers for solving four independent tridiagonal systems in lockstep.
#[derive(Debug, Clone, Default)]
pub(crate) struct ThomasWorkspaceX4 {
    c_prime: Vec<[f64; 4]>,
    d_prime: Vec<[f64; 4]>,
}

impl ThomasWorkspaceX4 {
    fn ensure_len(&mut self, n: usize) {
        if self.c_prime.len() < n {
            self.c_prime.resize(n, [0.0; 4]);
        }
        if self.d_prime.len() < n {
            self.d_prime.resize(n, [0.0; 4]);
        }
    }
}

/// Solves four independent tridiagonal systems `A_k x_k = rhs_k` (`k = 0..4`) simultaneously in
/// lockstep using 4-wide `f64x4` SIMD lanes.
///
/// # Errors
/// Returns [`DomainError::PdeFailure`] if slice lengths mismatch, `n == 0`, or any lane encounters
/// a near-zero or non-finite pivot.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn solve_tridiagonal_x4<S: Simd>(
    simd: S,
    lower: &[[f64; 4]],
    diag: &[[f64; 4]],
    upper: &[[f64; 4]],
    rhs: &[[f64; 4]],
    out: &mut [[f64; 4]],
    ws: &mut ThomasWorkspaceX4,
) -> Result<(), DomainError> {
    let n = diag.len();
    if n == 0 || lower.len() != n || upper.len() != n || rhs.len() != n || out.len() != n {
        return Err(DomainError::PdeFailure {
            reason: "4-wide tridiagonal system dimension mismatch or empty system",
        });
    }

    let min_pivot = f64x4::splat(simd, MIN_PIVOT);
    let one = f64x4::splat(simd, 1.0);

    let pivot0 = f64x4::simd_from(simd, diag[0]);
    if !(pivot0.is_finite() & pivot0.abs().simd_ge(min_pivot)).all_true() {
        return Err(DomainError::PdeFailure {
            reason: "near-zero or non-finite initial pivot in 4-wide Thomas solver",
        });
    }

    if n == 1 {
        let x0 = f64x4::simd_from(simd, rhs[0]) / pivot0;
        if !x0.is_finite().all_true() {
            return Err(DomainError::PdeFailure {
                reason: "non-finite solution in 4-wide 1x1 tridiagonal solve",
            });
        }
        out[0] = x0.into();
        return Ok(());
    }

    ws.ensure_len(n);
    let c_prime = &mut ws.c_prime[..n];
    let d_prime = &mut ws.d_prime[..n];

    let inv_p0 = one / pivot0;
    let mut c_prev = f64x4::simd_from(simd, upper[0]) * inv_p0;
    let mut d_prev = f64x4::simd_from(simd, rhs[0]) * inv_p0;
    c_prime[0] = c_prev.into();
    d_prime[0] = d_prev.into();

    let last = n - 1;
    // Forward elimination (peeling `last` avoids storing unused `c_prime[last]`).
    for i in 1..last {
        let neg_l = -f64x4::simd_from(simd, lower[i]);
        let d = f64x4::simd_from(simd, diag[i]);
        let denom = neg_l.mul_add(c_prev, d);
        if !(denom.is_finite() & denom.abs().simd_ge(min_pivot)).all_true() {
            return Err(DomainError::PdeFailure {
                reason: "near-zero or non-finite pivot during 4-wide Thomas forward sweep",
            });
        }
        let inv_denom = one / denom;
        let u = f64x4::simd_from(simd, upper[i]);
        let r = f64x4::simd_from(simd, rhs[i]);
        c_prev = u * inv_denom;
        d_prev = neg_l.mul_add(d_prev, r) * inv_denom;
        c_prime[i] = c_prev.into();
        d_prime[i] = d_prev.into();
    }

    let neg_l_last = -f64x4::simd_from(simd, lower[last]);
    let denom_last = neg_l_last.mul_add(c_prev, f64x4::simd_from(simd, diag[last]));
    if !(denom_last.is_finite() & denom_last.abs().simd_ge(min_pivot)).all_true() {
        return Err(DomainError::PdeFailure {
            reason: "near-zero or non-finite final pivot in 4-wide Thomas solver",
        });
    }
    let mut x_next = neg_l_last.mul_add(d_prev, f64x4::simd_from(simd, rhs[last])) / denom_last;
    out[last] = x_next.into();

    // Back substitution keeping `x_next` in a SIMD register.
    for i in (0..last).rev() {
        let cp = f64x4::simd_from(simd, c_prime[i]);
        let dp = f64x4::simd_from(simd, d_prime[i]);
        x_next = (-cp).mul_add(x_next, dp);
        out[i] = x_next.into();
    }

    Ok(())
}

/// Computes Fritsch-Carlson / Brodlie monotone cubic Hermite (PCHIP) slopes on strictly
/// increasing non-uniform knots `xs` and values `ys`.
///
/// Monotonicity prevents spurious oscillations and negative option prices when mapping
/// `V(S, t_i^-) = V(S - D_i, t_i^+)` across discrete cash dividends near sharp barrier or
/// digital cliffs.
pub fn pchip_slopes(xs: &[f64], ys: &[f64], slopes: &mut [f64]) {
    let n = xs.len();
    debug_assert_eq!(n, ys.len());
    debug_assert_eq!(n, slopes.len());

    if n == 0 {
        return;
    }
    if n == 1 {
        slopes[0] = 0.0;
        return;
    }
    if n == 2 {
        let d = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        slopes[0] = d;
        slopes[1] = d;
        return;
    }

    // Interior nodes: weighted harmonic mean when adjacent secants share the same sign.
    for i in 1..n - 1 {
        let h0 = xs[i] - xs[i - 1];
        let h1 = xs[i + 1] - xs[i];
        let d0 = (ys[i] - ys[i - 1]) / h0;
        let d1 = (ys[i + 1] - ys[i]) / h1;
        if d0 * d1 <= 0.0 {
            slopes[i] = 0.0;
        } else {
            let w1 = 2.0 * h1 + h0;
            let w2 = h1 + 2.0 * h0;
            slopes[i] = (w1 + w2) / (w1 / d0 + w2 / d1);
        }
    }

    // Endpoints: non-centered three-point shape-preserving formula (standard PCHIP rule).
    let h0 = xs[1] - xs[0];
    let h1 = xs[2] - xs[1];
    let d0 = (ys[1] - ys[0]) / h0;
    let d1 = (ys[2] - ys[1]) / h1;
    slopes[0] = pchip_endpoint_slope(h0, h1, d0, d1);

    let hn = xs[n - 1] - xs[n - 2];
    let hm = xs[n - 2] - xs[n - 3];
    let dn = (ys[n - 1] - ys[n - 2]) / hn;
    let dm = (ys[n - 2] - ys[n - 3]) / hm;
    slopes[n - 1] = pchip_endpoint_slope(hn, hm, dn, dm);
}

#[inline]
fn pchip_endpoint_slope(h_edge: f64, h_next: f64, d_edge: f64, d_next: f64) -> f64 {
    if d_edge == 0.0 {
        return 0.0;
    }
    let d = ((2.0 * h_edge + h_next) * d_edge - h_edge * d_next) / (h_edge + h_next);
    if d.signum() != d_edge.signum() {
        0.0
    } else if d_edge.signum() != d_next.signum() && d.abs() > 3.0 * d_edge.abs() {
        3.0 * d_edge
    } else {
        d
    }
}

/// Evaluates the PCHIP interpolant at `x` given precomputed `slopes` from [`pchip_slopes`].
///
/// Outside `[xs[0], xs[n-1]]`, values clamp flatly at the left endpoint and extrapolate linearly
/// at the right endpoint (suitable for equity option far-field behavior).
#[inline]
pub fn pchip_eval(xs: &[f64], ys: &[f64], slopes: &[f64], x: f64) -> f64 {
    let n = xs.len();
    debug_assert!(n >= 2);

    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        let slope = (ys[n - 1] - ys[n - 2]) / (xs[n - 1] - xs[n - 2]);
        return ys[n - 1] + slope * (x - xs[n - 1]);
    }

    let idx = xs.partition_point(|&xk| xk < x);
    let i = idx.saturating_sub(1).min(n - 2);
    let h = xs[i + 1] - xs[i];
    let t = (x - xs[i]) / h;
    let t2 = t * t;
    let t3 = t2 * t;

    // Cubic Hermite basis functions
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    h00 * ys[i] + h10 * h * slopes[i] + h01 * ys[i + 1] + h11 * h * slopes[i + 1]
}

/// Precomputed linear basis weights for evaluating a [`NaturalCubicSplinePlan`] jet `(val, d1, d2)`
/// at a fixed query coordinate as three dot products against knot values `ys`.
#[derive(Debug, Clone)]
pub struct SplinePointWeights {
    pub val: Vec<f64>,
    pub d1: Vec<f64>,
    pub d2: Vec<f64>,
}

impl SplinePointWeights {
    /// Evaluates `(val, d1, d2)` via dot products against knot values `ys`.
    #[inline]
    pub fn eval_jet(&self, ys: &[f64]) -> (f64, f64, f64) {
        let mut v = 0.0;
        let mut d1 = 0.0;
        let mut d2 = 0.0;
        for (((&y, &wv), &wd1), &wd2) in ys.iter().zip(&self.val).zip(&self.d1).zip(&self.d2) {
            v += y * wv;
            d1 += y * wd1;
            d2 += y * wd2;
        }
        (v, d1, d2)
    }
}

/// Precomputed `C^2` natural cubic spline factorization (`m[0] = m[n-1] = 0`) on fixed,
/// strictly increasing knots `xs` (`n >= 3`).
///
/// Factoring the tridiagonal spline matrix once allows solving thousands of right-hand sides
/// across a 2D risk surface with **zero heap allocations** and no redundant forward elimination
/// of the matrix diagonals.
#[derive(Debug, Clone)]
pub struct NaturalCubicSplinePlan {
    xs: Vec<f64>,
    inv_h: Vec<f64>,
    lower: Vec<f64>,
    inv_denom: Vec<f64>,
    c_prime: Vec<f64>,
}

impl NaturalCubicSplinePlan {
    /// Precomputes the tridiagonal Thomas factorization for strictly increasing knots `xs` (`n >= 3`).
    ///
    /// # Errors
    /// Returns [`DomainError::PdeFailure`] if `xs.len() < 3`, knots are not strictly increasing,
    /// or a near-zero / non-finite pivot is encountered.
    pub fn new(xs: &[f64]) -> Result<Self, DomainError> {
        let n = xs.len();
        if n < 3 {
            return Err(DomainError::PdeFailure {
                reason: "natural cubic spline requires at least 3 knots",
            });
        }

        let mut inv_h = Vec::with_capacity(n - 1);
        for pair in xs.windows(2) {
            let h = pair[1] - pair[0];
            if !h.is_finite() || h <= 0.0 {
                return Err(DomainError::PdeFailure {
                    reason: "natural cubic spline knots must be finite and strictly increasing",
                });
            }
            inv_h.push(1.0 / h);
        }

        let inner = n - 2;
        let mut lower = vec![0.0; inner];
        let mut inv_denom = vec![0.0; inner];
        let mut c_prime = vec![0.0; inner];

        for k in 0..inner {
            let i = k + 1;
            let h_prev = xs[i] - xs[i - 1];
            let h_next = xs[i + 1] - xs[i];
            let l = if k > 0 { h_prev } else { 0.0 };
            let d = 2.0 * (h_prev + h_next);
            let u = if k + 1 < inner { h_next } else { 0.0 };
            lower[k] = l;

            let denom = if k == 0 { d } else { d - l * c_prime[k - 1] };
            if !denom.is_finite() || denom.abs() < MIN_PIVOT {
                return Err(DomainError::PdeFailure {
                    reason: "near-zero or non-finite pivot in natural cubic spline factorization",
                });
            }
            let inv = 1.0 / denom;
            inv_denom[k] = inv;
            if k + 1 < inner {
                c_prime[k] = u * inv;
            }
        }

        Ok(Self {
            xs: xs.to_vec(),
            inv_h,
            lower,
            inv_denom,
            c_prime,
        })
    }

    /// Number of knots `n >= 3`.
    #[inline]
    pub fn len(&self) -> usize {
        self.xs.len()
    }

    /// Returns `false` (a valid plan always has at least 3 knots).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }

    /// Solves for the second-derivative coefficients `m_out` (`len == n`) given knot values `ys`
    /// (`len == n`) using caller-provided scratch `d_prime` (`len >= n - 2`) with zero allocations.
    ///
    /// # Errors
    /// Returns [`DomainError::PdeFailure`] if slice lengths mismatch.
    pub fn solve_into(
        &self,
        ys: &[f64],
        m_out: &mut [f64],
        d_prime: &mut [f64],
    ) -> Result<(), DomainError> {
        let n = self.xs.len();
        let inner = n - 2;
        if ys.len() != n || m_out.len() != n || d_prime.len() < inner {
            return Err(DomainError::PdeFailure {
                reason: "natural cubic spline solve slice length mismatch",
            });
        }

        // Forward substitution with precomputed pivots.
        for k in 0..inner {
            let i = k + 1;
            let rhs = 6.0
                * ((ys[i + 1] - ys[i]) * self.inv_h[i] - (ys[i] - ys[i - 1]) * self.inv_h[i - 1]);
            let num = if k == 0 {
                rhs
            } else {
                rhs - self.lower[k] * d_prime[k - 1]
            };
            d_prime[k] = num * self.inv_denom[k];
        }

        // Back substitution into m_out[1..n-1] with natural BCs m_out[0] = m_out[n-1] = 0.
        m_out[0] = 0.0;
        m_out[n - 1] = 0.0;
        m_out[n - 2] = d_prime[inner - 1];
        for k in (0..inner - 1).rev() {
            m_out[k + 1] = d_prime[k] - self.c_prime[k] * m_out[k + 2];
        }
        Ok(())
    }

    /// Evaluates the `C^2` natural cubic spline and its exact first and second derivatives
    /// `(val, d1, d2)` at `x` (clamped safely to `[xs[0], xs[n-1]]`).
    #[inline]
    pub fn eval_jet(&self, ys: &[f64], m: &[f64], x: f64) -> (f64, f64, f64) {
        natural_cubic_spline_eval_jet(&self.xs, ys, m, x)
    }

    /// Precomputes cardinal basis weights at each coordinate in `query_xs` so repeated spline
    /// evaluations at those coordinates reduce to small dot products with zero tridiagonal solves.
    ///
    /// # Errors
    /// Returns [`DomainError::PdeFailure`] if solving the cardinal basis vectors fails.
    pub fn precompute_point_weights(
        &self,
        query_xs: &[f64],
    ) -> Result<Vec<SplinePointWeights>, DomainError> {
        let m = self.len();
        let mut e_k = vec![0.0; m];
        let mut d_prime = vec![0.0; m - 2];
        let mut m_basis = Vec::with_capacity(m);
        for k in 0..m {
            e_k[k] = 1.0;
            let mut m_k = vec![0.0; m];
            self.solve_into(&e_k, &mut m_k, &mut d_prime)?;
            m_basis.push(m_k);
            e_k[k] = 0.0;
        }

        let mut weights = Vec::with_capacity(query_xs.len());
        for &x in query_xs {
            let mut val = Vec::with_capacity(m);
            let mut d1 = Vec::with_capacity(m);
            let mut d2 = Vec::with_capacity(m);
            for (k, m_k) in m_basis.iter().enumerate() {
                e_k[k] = 1.0;
                let (vk, d1k, d2k) = self.eval_jet(&e_k, m_k, x);
                e_k[k] = 0.0;
                val.push(vk);
                d1.push(d1k);
                d2.push(d2k);
            }
            weights.push(SplinePointWeights { val, d1, d2 });
        }
        Ok(weights)
    }
}

/// Evaluates a `C^2` natural cubic spline and its exact first and second derivatives `(val, d1, d2)`
/// at `x` (clamped safely to `[xs[0], xs[n-1]]`).
#[inline]
pub fn natural_cubic_spline_eval_jet(xs: &[f64], ys: &[f64], m: &[f64], x: f64) -> (f64, f64, f64) {
    let n = xs.len();
    debug_assert!(n >= 3);
    let x_clamped = x.clamp(xs[0], xs[n - 1]);
    let idx = xs.partition_point(|&xk| xk < x_clamped);
    let i = idx.saturating_sub(1).min(n - 2);

    let h = xs[i + 1] - xs[i];
    let a = (xs[i + 1] - x_clamped) / h;
    let b = (x_clamped - xs[i]) / h;
    let h2_6 = (h * h) / 6.0;

    let val =
        a * ys[i] + b * ys[i + 1] + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) * h2_6;
    let d1 = (ys[i + 1] - ys[i]) / h
        + (-(3.0 * a * a - 1.0) * m[i] + (3.0 * b * b - 1.0) * m[i + 1]) * (h / 6.0);
    let d2 = a * m[i] + b * m[i + 1];
    (val, d1, d2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thomas_solver_reproduces_known_solution_and_reuses_workspace() {
        let n = 64;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() + 1.5).collect();
        let mut lower = vec![0.0; n];
        let mut diag = vec![0.0; n];
        let mut upper = vec![0.0; n];
        let mut rhs = vec![0.0; n];

        for i in 0..n {
            diag[i] = 4.0 + 0.1 * (i as f64);
            if i > 0 {
                lower[i] = -1.2;
            }
            if i + 1 < n {
                upper[i] = -0.8;
            }
        }
        for i in 0..n {
            let mut sum = diag[i] * x_true[i];
            if i > 0 {
                sum += lower[i] * x_true[i - 1];
            }
            if i + 1 < n {
                sum += upper[i] * x_true[i + 1];
            }
            rhs[i] = sum;
        }

        let mut ws = ThomasWorkspace::new();
        let mut out = vec![0.0; n];
        solve_tridiagonal(&lower, &diag, &upper, &rhs, &mut out, &mut ws).unwrap();

        for i in 0..n {
            assert!(
                (out[i] - x_true[i]).abs() < 1e-12,
                "Thomas mismatch at {i}: got {}, expected {}",
                out[i],
                x_true[i]
            );
        }

        // Singular matrix returns Err
        let bad_diag = vec![0.0; 3];
        let mut bad_out = vec![0.0; 3];
        assert!(
            solve_tridiagonal(
                &[0.0, 0.0, 0.0],
                &bad_diag,
                &[0.0, 0.0, 0.0],
                &[1.0, 1.0, 1.0],
                &mut bad_out,
                &mut ws
            )
            .is_err()
        );
    }

    #[test]
    fn pchip_preserves_monotonicity_near_step_and_matches_smooth_quadratic() {
        // Step-like profile representing a Digital payoff cliff: must never overshoot [0, 1].
        let xs = [0.0, 40.0, 80.0, 94.0, 95.0, 96.0, 110.0, 150.0];
        let ys = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
        let mut slopes = vec![0.0; xs.len()];
        pchip_slopes(&xs, &ys, &mut slopes);

        for k in 0..=300 {
            let x = 150.0 * f64::from(k) / 300.0;
            let v = pchip_eval(&xs, &ys, &slopes, x);
            assert!(
                (-1e-14..=1.0 + 1e-14).contains(&v),
                "PCHIP overshoot at x={x}: v={v}"
            );
        }

        // Non-uniform quadratic function f(x) = 0.01 x^2 + 0.3 x + 2.0
        let xq = [0.0, 1.0, 2.5, 5.0, 8.2, 12.0];
        let f = |x: f64| 0.01 * x * x + 0.3 * x + 2.0;
        let yq: Vec<f64> = xq.iter().map(|&x| f(x)).collect();
        let mut sq = vec![0.0; xq.len()];
        pchip_slopes(&xq, &yq, &mut sq);

        for x in [0.4, 1.7, 3.8, 6.6, 10.1] {
            let got = pchip_eval(&xq, &yq, &sq, x);
            let expected = f(x);
            assert!(
                (got - expected).abs() < 1e-2,
                "PCHIP quadratic error at x={x}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn natural_cubic_spline_matches_derivatives_on_smooth_function() {
        let xs: Vec<f64> = (0..=10).map(|i| 70.0 + 6.0 * f64::from(i)).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let u = (x - 70.0) / 60.0;
                (std::f64::consts::PI * u).sin()
            })
            .collect();
        let plan = NaturalCubicSplinePlan::new(&xs).unwrap();
        let mut m = vec![0.0; xs.len()];
        let mut d_prime = vec![0.0; xs.len() - 2];
        plan.solve_into(&ys, &mut m, &mut d_prime).unwrap();

        let w = std::f64::consts::PI / 60.0;
        for x in [78.0, 89.5, 100.0, 111.2, 122.0] {
            let u = x - 70.0;
            let (v, d1, d2) = plan.eval_jet(&ys, &m, x);
            assert!((v - (w * u).sin()).abs() < 1e-4, "val mismatch at {x}");
            assert!(
                (d1 - w * (w * u).cos()).abs() < 1e-4,
                "d1 mismatch at {x}: got {d1}, expected {}",
                w * (w * u).cos()
            );
            assert!(
                (d2 + w * w * (w * u).sin()).abs() < 1e-4,
                "d2 mismatch at {x}: got {d2}, expected {}",
                -w * w * (w * u).sin()
            );
        }
    }

    #[test]
    fn spline_point_weights_match_solve_into_eval_jet() {
        let xs: Vec<f64> = (0..7).map(|i| 70.0 + 10.0 * f64::from(i)).collect();
        let ys = [1.2, -0.4, 2.3, 0.7, -1.5, 3.1, 0.9];
        let plan = NaturalCubicSplinePlan::new(&xs).unwrap();
        let mut m = vec![0.0; xs.len()];
        let mut d_prime = vec![0.0; xs.len() - 2];
        plan.solve_into(&ys, &mut m, &mut d_prime).unwrap();

        let queries = [65.0, 70.0, 74.2, 95.0, 113.7, 130.0, 140.0];
        let weights = plan.precompute_point_weights(&queries).unwrap();

        for (&x, w) in queries.iter().zip(&weights) {
            let (v_ref, d1_ref, d2_ref) = plan.eval_jet(&ys, &m, x);
            let (v_got, d1_got, d2_got) = w.eval_jet(&ys);
            assert!((v_got - v_ref).abs() < 1e-13, "val mismatch at {x}");
            assert!((d1_got - d1_ref).abs() < 1e-13, "d1 mismatch at {x}");
            assert!((d2_got - d2_ref).abs() < 1e-13, "d2 mismatch at {x}");
        }
    }

    #[test]
    fn thomas_solver_x4_matches_scalar_and_rejects_singular() {
        use fearless_simd::{Level, dispatch};

        let n = 64;
        let mut lower_s = [(); 4].map(|()| vec![0.0; n]);
        let mut diag_s = [(); 4].map(|()| vec![0.0; n]);
        let mut upper_s = [(); 4].map(|()| vec![0.0; n]);
        let mut rhs_s = [(); 4].map(|()| vec![0.0; n]);
        let mut out_ref = [(); 4].map(|()| vec![0.0; n]);

        let mut ws_s = ThomasWorkspace::new();
        for lane in 0..4 {
            let scale = 1.0 + 0.35 * (lane as f64);
            for i in 0..n {
                diag_s[lane][i] = 4.0 * scale + 0.1 * (i as f64);
                if i > 0 {
                    lower_s[lane][i] = -1.1 - 0.1 * (lane as f64);
                }
                if i + 1 < n {
                    upper_s[lane][i] = -0.7 - 0.08 * (lane as f64);
                }
                rhs_s[lane][i] = ((i as f64) * (0.17 + 0.05 * (lane as f64))).sin() + scale;
            }
            solve_tridiagonal(
                &lower_s[lane],
                &diag_s[lane],
                &upper_s[lane],
                &rhs_s[lane],
                &mut out_ref[lane],
                &mut ws_s,
            )
            .unwrap();
        }

        let lower: Vec<[f64; 4]> = (0..n)
            .map(|i| std::array::from_fn(|k| lower_s[k][i]))
            .collect();
        let diag: Vec<[f64; 4]> = (0..n)
            .map(|i| std::array::from_fn(|k| diag_s[k][i]))
            .collect();
        let upper: Vec<[f64; 4]> = (0..n)
            .map(|i| std::array::from_fn(|k| upper_s[k][i]))
            .collect();
        let rhs: Vec<[f64; 4]> = (0..n)
            .map(|i| std::array::from_fn(|k| rhs_s[k][i]))
            .collect();

        for level in [Level::new(), Level::baseline()] {
            let mut ws4 = ThomasWorkspaceX4::default();
            let mut out4 = vec![[0.0; 4]; n];
            dispatch!(level, simd =>
                solve_tridiagonal_x4(simd, &lower, &diag, &upper, &rhs, &mut out4, &mut ws4)
            )
            .unwrap();

            for i in 0..n {
                for lane in 0..4 {
                    assert!(
                        (out4[i][lane] - out_ref[lane][i]).abs() < 1e-13,
                        "Thomas x4 mismatch at i={i}, lane={lane}: got {}, ref {}",
                        out4[i][lane],
                        out_ref[lane][i]
                    );
                }
            }

            // 1x1 system
            let mut out1 = [[0.0; 4]];
            dispatch!(level, simd =>
                solve_tridiagonal_x4(simd, &[[0.0; 4]], &[[2.0, 4.0, 5.0, 8.0]], &[[0.0; 4]], &[[4.0, 12.0, 15.0, 32.0]], &mut out1, &mut ws4)
            )
            .unwrap();
            assert_eq!(out1[0], [2.0, 3.0, 3.0, 4.0]);

            // Singular and NaN pivots detected in every individual lane
            for bad_lane in 0..4 {
                for bad_val in [0.0, f64::NAN] {
                    let mut d_bad = diag.clone();
                    d_bad[0][bad_lane] = bad_val;
                    assert!(
                        dispatch!(level, simd =>
                            solve_tridiagonal_x4(simd, &lower, &d_bad, &upper, &rhs, &mut out4, &mut ws4)
                        )
                        .is_err()
                    );

                    let mut d_bad_mid = diag.clone();
                    let mut l_bad_mid = lower.clone();
                    d_bad_mid[n / 2][bad_lane] = bad_val;
                    l_bad_mid[n / 2][bad_lane] = 0.0;
                    assert!(
                        dispatch!(level, simd =>
                            solve_tridiagonal_x4(simd, &l_bad_mid, &d_bad_mid, &upper, &rhs, &mut out4, &mut ws4)
                        )
                        .is_err()
                    );

                    let mut d_bad_last = diag.clone();
                    let mut l_bad_last = lower.clone();
                    d_bad_last[n - 1][bad_lane] = bad_val;
                    l_bad_last[n - 1][bad_lane] = 0.0;
                    assert!(
                        dispatch!(level, simd =>
                            solve_tridiagonal_x4(simd, &l_bad_last, &d_bad_last, &upper, &rhs, &mut out4, &mut ws4)
                        )
                        .is_err()
                    );
                }
            }
        }
    }
}

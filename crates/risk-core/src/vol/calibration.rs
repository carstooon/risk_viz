//! Deterministic Nelder-Mead SSVI calibration from market implied-volatility quotes
//! in Buehler (2006) pure-spot coordinates.

use crate::{
    DomainError,
    market::MarketData,
    surface::PositiveAxis,
    types::{PositiveF64, Strike, TimeToMaturity, Volatility},
    vol::{
        black76::{black76_implied_vol_raw, black76_price_raw, otm_option_type},
        implied::{
            AtmVarianceCurve, ImpliedVolSurface, SsviParams, SurfaceArbitrageReport, THETA_FLOOR,
            TIME_FLOOR, eval_ssvi_jet_from_slice,
        },
    },
};

/// Validated single implied-volatility market quote `(strike, maturity, implied_vol)` for calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolQuote {
    strike: Strike,
    maturity: PositiveF64,
    implied_vol: Volatility,
}

impl VolQuote {
    /// Creates a [`VolQuote`] from already-validated domain types.
    #[must_use]
    pub const fn new(strike: Strike, maturity: PositiveF64, implied_vol: Volatility) -> Self {
        Self {
            strike,
            maturity,
            implied_vol,
        }
    }

    /// Parses and validates raw `(strike, maturity, implied_vol)` scalars into a [`VolQuote`].
    ///
    /// # Errors
    /// Returns [`DomainError`] if any field is non-finite or `<= 0.0`.
    pub fn from_raw(strike: f64, maturity: f64, implied_vol: f64) -> Result<Self, DomainError> {
        Ok(Self {
            strike: Strike::new(strike)?,
            maturity: PositiveF64::new(maturity, "quote_maturity")?,
            implied_vol: Volatility::new(implied_vol)?,
        })
    }

    #[inline]
    pub const fn strike(self) -> Strike {
        self.strike
    }

    #[inline]
    pub const fn maturity(self) -> PositiveF64 {
        self.maturity
    }

    #[inline]
    pub const fn implied_vol(self) -> Volatility {
        self.implied_vol
    }
}

/// Diagnostics returned by [`ImpliedVolSurface::calibrate_from_quotes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationReport {
    pub rmse_vol: f64,
    pub max_abs_error_vol: f64,
    pub iterations: usize,
    pub arbitrage: SurfaceArbitrageReport,
}

/// Calibrates an arbitrage-free [`ImpliedVolSurface`] from validated [`VolQuote`]s using
/// deterministic Nelder-Mead optimization in pure-spot coordinates (Buehler 2006).
pub(crate) fn calibrate_ssvi_from_quotes(
    quotes: &[VolQuote],
    market: &MarketData,
) -> Result<(ImpliedVolSurface, CalibrationReport), DomainError> {
    let pure_quotes = convert_quotes_to_pure_spot(quotes, market)?;

    let (maturities, initial_theta) = estimate_initial_atm_thetas(&pure_quotes)?;
    let base_curve = build_atm_curve_from_thetas(&maturities, &initial_theta)?;

    // Zero-clone objective: evaluates SSVI directly against `&AtmVarianceCurve`.
    let objective = |x: [f64; 3], curve: &AtmVarianceCurve| -> f64 {
        let Some(params) = decode_ssvi_params(x) else {
            return 1e6;
        };
        let mut sum_sq = 0.0;
        for &(t, y, target_iv) in &pure_quotes {
            let model_iv = eval_model_iv(curve, params, y, t);
            let diff = model_iv - target_iv;
            sum_sq += diff * diff;
        }
        sum_sq / (pure_quotes.len() as f64)
    };

    // Deterministic 3-seed multi-start covering negative equity skew, symmetric smile, and positive skew.
    let seeds = [
        SsviParams::reference_equity(),
        SsviParams::new(0.0, 0.60, 0.45)?,
        SsviParams::new(0.50, 0.60, 0.45)?,
    ];
    let mut best_x = encode_ssvi_params(seeds[0]);
    let mut best_val = f64::INFINITY;
    let mut iters1 = 0usize;
    for seed in seeds {
        let (cand_x, it) = nelder_mead_3d(encode_ssvi_params(seed), 180, 1e-9, |x| {
            objective(x, &base_curve)
        });
        iters1 += it;
        let val = objective(cand_x, &base_curve);
        if val < best_val {
            best_val = val;
            best_x = cand_x;
        }
    }
    let mut params = decode_ssvi_params(best_x).unwrap_or_else(SsviParams::reference_equity);

    let refined_theta = refine_atm_thetas(&maturities, &initial_theta, &pure_quotes, params);
    let refined_curve =
        build_atm_curve_from_thetas(&maturities, &refined_theta).unwrap_or(base_curve);
    let (best_x2, iters2) = nelder_mead_3d(best_x, 200, 1e-10, |x| objective(x, &refined_curve));
    if let Some(p2) = decode_ssvi_params(best_x2) {
        params = p2;
    }

    let final_theta = refine_atm_thetas(&maturities, &refined_theta, &pure_quotes, params);
    let final_curve =
        build_atm_curve_from_thetas(&maturities, &final_theta).unwrap_or(refined_curve);
    let surface = ImpliedVolSurface::new(final_curve, params);

    let mut sum_sq = 0.0;
    let mut max_abs = 0.0_f64;
    for &(t, y, target_iv) in &pure_quotes {
        let jet = surface.total_variance_and_derivs(y, t);
        let model_iv = (jet.w / t.max(TIME_FLOOR)).max(0.0).sqrt();
        let err = (model_iv - target_iv).abs();
        sum_sq += err * err;
        if err > max_abs {
            max_abs = err;
        }
    }
    let rmse_vol = (sum_sq / (pure_quotes.len() as f64)).sqrt();
    let min_t = maturities.first().copied().unwrap_or(0.1).max(0.05);
    let max_t = maturities.last().copied().unwrap_or(1.0).max(min_t + 0.1);
    let t_axis = PositiveAxis::new(min_t, max_t, 21)?;
    let arbitrage = surface.check_arbitrage((-1.5, 1.5), 41, t_axis);

    Ok((
        surface,
        CalibrationReport {
            rmse_vol,
            max_abs_error_vol: max_abs,
            iterations: iters1 + iters2,
            arbitrage,
        },
    ))
}

#[inline]
fn eval_model_iv(curve: &AtmVarianceCurve, params: SsviParams, y: f64, t: f64) -> f64 {
    let t_eff = t.max(TIME_FLOOR);
    let theta = curve.total_variance_raw(t_eff).max(THETA_FLOOR);
    if params.eta() == 0.0 {
        return (theta / t_eff).sqrt();
    }
    let theta_prime = curve.forward_variance_raw(t_eff);
    let phi = params.phi(theta);
    let lambda = (1.0 - params.gamma()) / (1.0 + theta);
    let jet = eval_ssvi_jet_from_slice(y, theta, theta_prime, phi, params.rho(), lambda);
    (jet.w / t_eff).max(0.0).sqrt()
}

fn convert_quotes_to_pure_spot(
    quotes: &[VolQuote],
    market: &MarketData,
) -> Result<Vec<(f64, f64, f64)>, DomainError> {
    if quotes.len() < 3 {
        return Err(DomainError::CalibrationFailure {
            reason: "at least 3 volatility quotes are required for SSVI calibration",
        });
    }

    let d_pv_0 = market.total_dividend_pv_0();
    let x0 = market.spot.value() - d_pv_0;
    if x0 <= 0.0 || !x0.is_finite() {
        return Err(DomainError::CalibrationFailure {
            reason: "spot minus total PV of discrete dividends must be strictly positive",
        });
    }

    let mut pure_quotes = Vec::with_capacity(quotes.len());
    for q in quotes {
        let k = q.strike().value();
        let t = q.maturity().value();
        let iv = q.implied_vol().value();

        let g_t = market.pure_growth(t);
        let f_x = x0 * g_t;
        let (y_pure, iv_pure) = if market.dividends.is_empty() {
            ((k / f_x).ln(), iv)
        } else {
            let d_pv_t = market.remaining_dividend_pv_at(t);
            let k_pure = k - d_pv_t;
            if k_pure <= 0.0 {
                return Err(DomainError::CalibrationFailure {
                    reason: "quote strike must exceed future dividend PV for pure-spot conversion",
                });
            }
            let ttm = TimeToMaturity::from_validated_raw(t);
            let f_mkt = market.forward_price(ttm);
            let df = market.discount_curve.discount_factor(ttm).value();
            // Use OTM option (Put for K < F, Call for K >= F) for optimal numerical conditioning.
            let ot = otm_option_type(f_mkt, k);
            let mkt_px = black76_price_raw(ot, f_mkt, k, t, df, iv);
            let iv_p = black76_implied_vol_raw(ot, f_x, k_pure, t, df, mkt_px)?.value();
            ((k_pure / f_x).ln(), iv_p)
        };
        pure_quotes.push((t, y_pure, iv_pure));
    }
    Ok(pure_quotes)
}

fn estimate_initial_atm_thetas(
    pure_quotes: &[(f64, f64, f64)],
) -> Result<(Vec<f64>, Vec<f64>), DomainError> {
    let mut sorted = pure_quotes.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut maturities = Vec::new();
    let mut thetas = Vec::new();

    let mut idx = 0;
    while idx < sorted.len() {
        let t0 = sorted[idx].0;
        let mut slice = Vec::new();
        while idx < sorted.len() && (sorted[idx].0 - t0).abs() <= 1e-6 {
            slice.push((sorted[idx].1, sorted[idx].2 * sorted[idx].2 * t0));
            idx += 1;
        }
        slice.sort_by(|a, b| a.0.total_cmp(&b.0));

        let theta_est = if slice.len() == 1 || slice[0].0 >= 0.0 {
            slice[0].1
        } else if slice[slice.len() - 1].0 <= 0.0 {
            slice[slice.len() - 1].1
        } else {
            let mut val = slice[0].1;
            for pair in slice.windows(2) {
                if pair[0].0 <= 0.0 && pair[1].0 >= 0.0 {
                    let frac = (0.0 - pair[0].0) / (pair[1].0 - pair[0].0).max(1e-12);
                    val = pair[0].1 + frac * (pair[1].1 - pair[0].1);
                    break;
                }
            }
            val
        };
        maturities.push(t0);
        thetas.push(theta_est.max(THETA_FLOOR));
    }

    for i in 1..thetas.len() {
        if thetas[i] <= thetas[i - 1] {
            thetas[i] = thetas[i - 1] + 1e-4 * (maturities[i] - maturities[i - 1]).max(1e-3);
        }
    }

    if maturities.is_empty() {
        return Err(DomainError::CalibrationFailure {
            reason: "no maturity buckets found in quotes",
        });
    }
    Ok((maturities, thetas))
}

fn build_atm_curve_from_thetas(
    maturities: &[f64],
    thetas: &[f64],
) -> Result<AtmVarianceCurve, DomainError> {
    let mut pillars = Vec::with_capacity(maturities.len());
    let mut prev_theta = 0.0;
    for (&t, &th) in maturities.iter().zip(thetas) {
        let safe_th = th.max(prev_theta + 1e-8);
        pillars.push((t, (safe_th / t).sqrt()));
        prev_theta = safe_th;
    }
    AtmVarianceCurve::from_atm_vols(&pillars)
}

fn refine_atm_thetas(
    maturities: &[f64],
    thetas: &[f64],
    pure_quotes: &[(f64, f64, f64)],
    params: SsviParams,
) -> Vec<f64> {
    let mut out = thetas.to_vec();
    for (mi, &t_m) in maturities.iter().enumerate() {
        let th = out[mi].max(THETA_FLOOR);
        let phi = params.phi(th);
        let lambda = (1.0 - params.gamma()) / (1.0 + th);
        let mut sum_ratio = 0.0;
        let mut count = 0usize;

        for &(t, y, target_iv) in pure_quotes {
            if (t - t_m).abs() <= 1e-6 {
                // Use cancellation-free SSVI evaluation: w(y) / theta == smile_mult.
                let jet = eval_ssvi_jet_from_slice(y, th, 1.0, phi, params.rho(), lambda);
                let smile_mult = jet.w / th;
                let target_w = target_iv * target_iv * t;
                if smile_mult > 1e-6 {
                    sum_ratio += target_w / smile_mult;
                    count += 1;
                }
            }
        }
        if count > 0 {
            out[mi] = (sum_ratio / (count as f64)).max(THETA_FLOOR);
        }
    }
    for i in 1..out.len() {
        let min_next = out[i - 1] + 1e-6 * (maturities[i] - maturities[i - 1]).max(1e-3);
        if out[i] < min_next {
            out[i] = min_next;
        }
    }
    out
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    (pc / (1.0 - pc)).ln()
}

fn encode_ssvi_params(p: SsviParams) -> [f64; 3] {
    let rho_u = logit((p.rho() + 0.99) / 1.98);
    let gamma_u = logit((p.gamma() - 0.02) / 0.48);
    let max_eta = SsviParams::max_arbitrage_free_eta(p.rho(), p.gamma());
    let eta_u = logit(p.eta() / max_eta.max(1e-6));
    [rho_u, eta_u, gamma_u]
}

fn decode_ssvi_params(u: [f64; 3]) -> Option<SsviParams> {
    let rho = -0.99 + 1.98 * sigmoid(u[0]);
    let gamma = 0.02 + 0.48 * sigmoid(u[2]);
    // `max_arbitrage_free_eta` already applies the 0.995 safety margin below Theorem 4.2.
    let max_eta = SsviParams::max_arbitrage_free_eta(rho, gamma);
    let eta = max_eta * sigmoid(u[1]);
    SsviParams::new(rho, eta, gamma).ok()
}

/// Deterministic 3D Nelder-Mead simplex optimizer (zero external dependencies, zero panics).
fn nelder_mead_3d<F: Fn([f64; 3]) -> f64>(
    x0: [f64; 3],
    max_iters: usize,
    tol: f64,
    f: F,
) -> ([f64; 3], usize) {
    let mut simplex = [
        (x0, f(x0)),
        ([x0[0] + 0.6, x0[1], x0[2]], 0.0),
        ([x0[0], x0[1] + 0.6, x0[2]], 0.0),
        ([x0[0], x0[1], x0[2] + 0.6], 0.0),
    ];
    for vertex in &mut simplex[1..] {
        vertex.1 = f(vertex.0);
    }

    let mut iters = 0;
    while iters < max_iters {
        iters += 1;
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        if (simplex[3].1 - simplex[0].1).abs() <= tol {
            break;
        }

        let mut c = [0.0; 3];
        for vertex in &simplex[..3] {
            for j in 0..3 {
                c[j] += vertex.0[j] / 3.0;
            }
        }
        let worst = simplex[3].0;
        let xr = [
            c[0] + (c[0] - worst[0]),
            c[1] + (c[1] - worst[1]),
            c[2] + (c[2] - worst[2]),
        ];
        let fr = f(xr);

        if fr < simplex[0].1 {
            let xe = [
                c[0] + 2.0 * (xr[0] - c[0]),
                c[1] + 2.0 * (xr[1] - c[1]),
                c[2] + 2.0 * (xr[2] - c[2]),
            ];
            let fe = f(xe);
            simplex[3] = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < simplex[2].1 {
            simplex[3] = (xr, fr);
        } else {
            let xc = if fr < simplex[3].1 {
                [
                    c[0] + 0.5 * (xr[0] - c[0]),
                    c[1] + 0.5 * (xr[1] - c[1]),
                    c[2] + 0.5 * (xr[2] - c[2]),
                ]
            } else {
                [
                    c[0] + 0.5 * (worst[0] - c[0]),
                    c[1] + 0.5 * (worst[1] - c[1]),
                    c[2] + 0.5 * (worst[2] - c[2]),
                ]
            };
            let fc = f(xc);
            if fc < simplex[3].1.min(fr) {
                simplex[3] = (xc, fc);
            } else {
                let best = simplex[0].0;
                for vertex in &mut simplex[1..] {
                    for j in 0..3 {
                        vertex.0[j] = best[j] + 0.5 * (vertex.0[j] - best[j]);
                    }
                    vertex.1 = f(vertex.0);
                }
            }
        }
    }

    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    (simplex[0].0, iters)
}

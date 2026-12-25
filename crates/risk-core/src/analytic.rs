//! Analytical Black-Scholes pricer (Vanilla & Cash-or-Nothing Digital) with:
//! - Deterministic piecewise-constant forward yield curve `r(t)` and borrow curve `q(t)`
//! - Escrowed-cash discrete dividend baseline (explicitly marked as analytical approximation)
//! - Exact first- and higher-order Greeks: PV, Delta, Gamma, Vega, Vanna, Volga, Charm, Theta

use crate::{
    DomainError,
    market::{CashDividend, DividendSchedule, MarketData, YieldCurve},
    math::{norm_cdf, norm_pdf},
    portfolio::{AnalyticKind, Greeks, PortfolioSoA},
    types::{Spot, Strike, TimeToMaturity, Volatility},
};

/// Prices a single analytical option leg under Black-Scholes with time-dependent curves and
/// escrowed discrete cash dividends.
///
/// # Approximation note
/// Discrete cash dividends are incorporated via the escrowed-spot adjustment
/// `S_esc(T) = S - sum_{0 < t_i <= T} D_i * exp(-integral_0^{t_i} (r(u) - q(u)) du)`.
/// If `S_esc(T) <= 0` (e.g., extreme left-tail spot below discounted dividends), the option falls
/// back smoothly to the absorbed-spot limit (`S_esc -> 0+`) so risk-surface sweeps never panic.
pub fn price_option(
    kind: AnalyticKind,
    strike: Strike,
    maturity: TimeToMaturity,
    market: &MarketData,
) -> Greeks {
    price_option_raw(
        kind,
        strike.value(),
        maturity.years(),
        market.spot.value(),
        market.flat_vol.value(),
        &market.discount_curve,
        &market.borrow_curve,
        &market.dividends,
    )
}

/// Evaluates all 8 risk metrics across a `PortfolioSoA` at a given `market` state and
/// calendar time shift `time_advance` (`t_0 -> t_0 + time_advance`).
///
/// Expired options (`T <= time_advance`) are valued at their intrinsic expiry payoff with zero
/// sensitivities; remaining curves and dividends are shifted consistently by `time_advance`.
pub fn price_portfolio(
    portfolio: &PortfolioSoA,
    market: &MarketData,
    time_advance: TimeToMaturity,
) -> Greeks {
    let shift = time_advance.years();
    if shift == 0.0 {
        return price_portfolio_at_market(portfolio, market);
    }

    let shifted_market = market.advance_time(time_advance);
    let spot = shifted_market.spot.value();
    let vol = shifted_market.flat_vol.value();

    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };

    let kinds = portfolio.kinds();
    let strikes = portfolio.strikes();
    let maturities = portfolio.maturities();
    let quantities = portfolio.quantities();

    for i in 0..kinds.len() {
        let rem_t = (maturities[i] - shift).max(0.0);
        let g = price_option_raw(
            kinds[i],
            strikes[i],
            rem_t,
            spot,
            vol,
            &shifted_market.discount_curve,
            &shifted_market.borrow_curve,
            &shifted_market.dividends,
        );
        total += g.scale(quantities[i]);
    }

    total
}

/// Hot-path evaluator for a `PortfolioSoA` at `time_advance == 0` (zero heap allocations).
pub fn price_portfolio_at_market(portfolio: &PortfolioSoA, market: &MarketData) -> Greeks {
    price_portfolio_slices(
        portfolio,
        market.spot.value(),
        market.flat_vol.value(),
        &market.discount_curve,
        &market.borrow_curve,
        &market.dividends,
        0.0,
    )
}

/// Zero-allocation inner kernel operating directly on `SoA` slices and pre-shifted market curves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn price_portfolio_slices(
    portfolio: &PortfolioSoA,
    spot: f64,
    vol: f64,
    discount_curve: &YieldCurve,
    borrow_curve: &YieldCurve,
    dividends: &DividendSchedule,
    time_shift: f64,
) -> Greeks {
    let mut total = Greeks {
        pv: portfolio.cash() + portfolio.underlying_shares() * spot,
        delta: portfolio.underlying_shares(),
        ..Greeks::ZERO
    };

    let kinds = portfolio.kinds();
    let strikes = portfolio.strikes();
    let maturities = portfolio.maturities();
    let quantities = portfolio.quantities();

    for i in 0..kinds.len() {
        let rem_t = (maturities[i] - time_shift).max(0.0);
        let g = price_option_raw(
            kinds[i],
            strikes[i],
            rem_t,
            spot,
            vol,
            discount_curve,
            borrow_curve,
            dividends,
        );
        total += g.scale(quantities[i]);
    }

    total
}

/// Precomputed Black-Scholes intermediate quantities shared across vanilla and digital payoffs.
struct BsState {
    s_eff: f64,
    k: f64,
    tau: f64,
    sqrt_tau: f64,
    sigma: f64,
    vol_sqrt_t: f64,
    p_r: f64,
    p_q: f64,
    r0: f64,
    q0: f64,
    div_adj: f64,
    d1: f64,
    d2: f64,
    pdf_d1: f64,
    pdf_d2: f64,
    dd1_dt0: f64,
    dd2_dt0: f64,
}

/// Core Black-Scholes engine on already-validated primitives (`K > 0`, `T >= 0`, `S > 0`, `vol > 0`).
#[allow(clippy::too_many_arguments)]
fn price_option_raw(
    kind: AnalyticKind,
    k: f64,
    tau: f64,
    spot: f64,
    sigma: f64,
    discount_curve: &YieldCurve,
    borrow_curve: &YieldCurve,
    dividends: &DividendSchedule,
) -> Greeks {
    if tau <= 0.0 {
        return expiry_payoff(kind, spot, k);
    }

    let r_int = discount_curve.integral(tau);
    let q_int = borrow_curve.integral(tau);
    let p_r = (-r_int).exp();
    let p_q = (-q_int).exp();

    let r0 = discount_curve.forward_rate(0.0);
    let q0 = borrow_curve.forward_rate(0.0);

    // Escrowed discrete cash-dividend adjustment consistent with (r - q) drift.
    let div_adj: f64 = dividends
        .as_slice()
        .iter()
        .take_while(|d| d.ex_time() <= tau)
        .map(|d| {
            let t = d.ex_time();
            d.amount() * (-(discount_curve.integral(t) - borrow_curve.integral(t))).exp()
        })
        .sum();

    let s_eff = spot - div_adj;
    if s_eff <= 0.0 {
        return absorbed_spot_limit(kind, k, p_r, r0);
    }

    let sqrt_tau = tau.sqrt();
    let vol_sqrt_t = sigma * sqrt_tau;

    // d1 = [ln(S_eff * P_q / (K * P_r)) + 0.5 * sigma^2 * tau] / (sigma * sqrt(tau))
    let log_fwd_moneyness = (s_eff / k).ln() + (r_int - q_int);
    let d1 = (log_fwd_moneyness + 0.5 * sigma * sigma * tau) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;

    // Exact calendar-time derivatives dd1/dt_0 and dd2/dt_0 under piecewise-constant r(t), q(t)
    // and escrowed discrete cash dividends.
    let net_carry_ratio = (r0 - q0) * (spot / s_eff);
    let state = BsState {
        s_eff,
        k,
        tau,
        sqrt_tau,
        sigma,
        vol_sqrt_t,
        p_r,
        p_q,
        r0,
        q0,
        div_adj,
        d1,
        d2,
        pdf_d1: norm_pdf(d1),
        pdf_d2: norm_pdf(d2),
        dd1_dt0: d2 / (2.0 * tau) - net_carry_ratio / vol_sqrt_t,
        dd2_dt0: d1 / (2.0 * tau) - net_carry_ratio / vol_sqrt_t,
    };

    match kind {
        AnalyticKind::VanillaCall => vanilla_greeks(&state, true),
        AnalyticKind::VanillaPut => vanilla_greeks(&state, false),
        AnalyticKind::DigitalCall => digital_greeks(&state, true),
        AnalyticKind::DigitalPut => digital_greeks(&state, false),
    }
}

fn vanilla_greeks(s: &BsState, is_call: bool) -> Greeks {
    let gamma = s.p_q * s.pdf_d1 / (s.s_eff * s.vol_sqrt_t);
    let vega = s.s_eff * s.p_q * s.pdf_d1 * s.sqrt_tau;
    let vanna = -s.p_q * s.pdf_d1 * s.d2 / s.sigma;
    let volga = vega * s.d1 * s.d2 / s.sigma;
    let d_seff_pq_dt0 = (s.q0 * s.s_eff - (s.r0 - s.q0) * s.div_adj) * s.p_q;
    let time_decay = -s.s_eff * s.p_q * s.pdf_d1 * s.sigma / (2.0 * s.sqrt_tau);

    if is_call {
        let cdf_d1 = norm_cdf(s.d1);
        let cdf_d2 = norm_cdf(s.d2);
        Greeks {
            pv: s.s_eff * s.p_q * cdf_d1 - s.k * s.p_r * cdf_d2,
            delta: s.p_q * cdf_d1,
            gamma,
            vega,
            vanna,
            volga,
            charm: s.q0 * s.p_q * cdf_d1 + s.p_q * s.pdf_d1 * s.dd1_dt0,
            theta: time_decay + d_seff_pq_dt0 * cdf_d1 - s.r0 * s.k * s.p_r * cdf_d2,
        }
    } else {
        let cdf_neg_d1 = norm_cdf(-s.d1);
        let cdf_neg_d2 = norm_cdf(-s.d2);
        Greeks {
            pv: s.k * s.p_r * cdf_neg_d2 - s.s_eff * s.p_q * cdf_neg_d1,
            delta: -s.p_q * cdf_neg_d1,
            gamma,
            vega,
            vanna,
            volga,
            charm: -s.q0 * s.p_q * cdf_neg_d1 + s.p_q * s.pdf_d1 * s.dd1_dt0,
            theta: time_decay - d_seff_pq_dt0 * cdf_neg_d1 + s.r0 * s.k * s.p_r * cdf_neg_d2,
        }
    }
}

fn digital_greeks(s: &BsState, is_call: bool) -> Greeks {
    let sign = if is_call { 1.0 } else { -1.0 };
    let cdf_term = if is_call {
        norm_cdf(s.d2)
    } else {
        norm_cdf(-s.d2)
    };

    let call_delta = s.p_r * s.pdf_d2 / (s.s_eff * s.vol_sqrt_t);
    let call_gamma = -s.p_r * s.pdf_d2 * s.d1 / (s.s_eff * s.s_eff * s.sigma * s.sigma * s.tau);
    let call_vega = -s.p_r * s.pdf_d2 * s.d1 / s.sigma;
    let call_vanna =
        s.p_r * s.pdf_d2 * (s.d1 * s.d2 - 1.0) / (s.s_eff * s.sigma * s.sigma * s.sqrt_tau);
    let call_volga = s.p_r * s.pdf_d2 * (s.d1 + s.d2 - s.d1 * s.d1 * s.d2) / (s.sigma * s.sigma);
    let call_charm =
        call_delta * (s.r0 + (s.r0 - s.q0) * s.div_adj / s.s_eff + 0.5 / s.tau - s.d2 * s.dd2_dt0);

    Greeks {
        pv: s.p_r * cdf_term,
        delta: sign * call_delta,
        gamma: sign * call_gamma,
        vega: sign * call_vega,
        vanna: sign * call_vanna,
        volga: sign * call_volga,
        charm: sign * call_charm,
        theta: s.r0 * s.p_r * cdf_term + sign * s.p_r * s.pdf_d2 * s.dd2_dt0,
    }
}

/// Intrinsic payoff at `tau == 0`.
fn expiry_payoff(kind: AnalyticKind, spot: f64, k: f64) -> Greeks {
    let pv = match kind {
        AnalyticKind::VanillaCall => (spot - k).max(0.0),
        AnalyticKind::VanillaPut => (k - spot).max(0.0),
        AnalyticKind::DigitalCall => {
            if spot > k {
                1.0
            } else {
                0.0
            }
        }
        AnalyticKind::DigitalPut => {
            if spot < k {
                1.0
            } else {
                0.0
            }
        }
    };
    Greeks { pv, ..Greeks::ZERO }
}

/// Absorbed-spot limit (`S_eff <= 0`): Call expires worthless, Put pays discounted strike / 1.0.
fn absorbed_spot_limit(kind: AnalyticKind, k: f64, p_r: f64, r0: f64) -> Greeks {
    match kind {
        AnalyticKind::VanillaCall | AnalyticKind::DigitalCall => Greeks::ZERO,
        AnalyticKind::VanillaPut => Greeks {
            pv: k * p_r,
            theta: r0 * k * p_r,
            ..Greeks::ZERO
        },
        AnalyticKind::DigitalPut => Greeks {
            pv: p_r,
            theta: r0 * p_r,
            ..Greeks::ZERO
        },
    }
}

/// Constructs the canonical reference market at Spot = 100 used consistently across milestones:
/// - Upward-sloping EUR-like yield curve (2.5% -> 3.8%)
/// - 0.5% continuous borrow/repo yield
/// - Semi-annual discrete cash dividends of 2.0 at t = 0.25 and t = 0.75
/// - 20% flat volatility baseline
///
/// # Errors
/// Returns [`DomainError`] only if internal constants fail validation (never happens).
pub fn reference_market() -> Result<MarketData, DomainError> {
    Ok(MarketData {
        spot: Spot::new(100.0)?,
        discount_curve: YieldCurve::from_zero_rates(&[
            (0.25, 0.025),
            (0.5, 0.030),
            (1.0, 0.035),
            (2.0, 0.038),
        ])?,
        borrow_curve: YieldCurve::flat(0.005)?,
        dividends: DividendSchedule::new(vec![
            CashDividend::new(0.25, 2.0)?,
            CashDividend::new(0.75, 2.0)?,
        ])?,
        flat_vol: Volatility::new(0.20)?,
    })
}

/// Constructs the stylized issuer reference portfolio at `market` (Spot 100), initially
/// **delta-neutral** (`Delta == 0`) and **vega-neutral** (`Vega == 0`) with `PV == 0` (`PnL` view):
/// - Issuer liability: Short 10x 1Y 90-Put (Reverse-Convertible downside exposure)
///   + Short 50x 6M 95-Digital Put (cliff / pin-risk exposure)
/// - Vega hedge: Long 1Y 105-Call sized to zero out portfolio Vega at `market`
/// - Delta hedge: Underlying shares sized to zero out portfolio Delta at `market`
/// - Cash offset: Zeroes initial PV so `Pv` displays mark-to-market `PnL` under scenarios
///
/// # Errors
/// Returns [`DomainError`] if any parameter is invalid.
pub fn reference_issuer_portfolio(market: &MarketData) -> Result<PortfolioSoA, DomainError> {
    let mut portfolio = PortfolioSoA::with_capacity(4);

    // Core structured-product issuer liabilities
    let put_k = Strike::new(90.0)?;
    let put_t = TimeToMaturity::new(1.0)?;
    let dig_k = Strike::new(95.0)?;
    let dig_t = TimeToMaturity::new(0.5)?;
    let hedge_k = Strike::new(105.0)?;
    let hedge_t = TimeToMaturity::new(1.0)?;

    portfolio.add_option(AnalyticKind::VanillaPut, put_k, put_t, -10.0)?;
    portfolio.add_option(AnalyticKind::DigitalPut, dig_k, dig_t, -50.0)?;

    // Size vanilla call hedge for exact initial Vega neutrality
    let unhedged = price_portfolio_at_market(&portfolio, market);
    let hedge_greeks = price_option(AnalyticKind::VanillaCall, hedge_k, hedge_t, market);
    let vega_hedge_qty = -unhedged.vega / hedge_greeks.vega;
    portfolio.add_option(AnalyticKind::VanillaCall, hedge_k, hedge_t, vega_hedge_qty)?;

    // Size underlying shares for exact initial Delta neutrality
    let vega_hedged = price_portfolio_at_market(&portfolio, market);
    portfolio.add_underlying(-vega_hedged.delta)?;

    // Offset initial PV with cash so PV represents clean mark-to-market PnL
    let delta_vega_hedged = price_portfolio_at_market(&portfolio, market);
    portfolio.add_cash(-delta_vega_hedged.pv)?;

    Ok(portfolio)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_market() -> MarketData {
        reference_market().unwrap()
    }

    #[test]
    fn put_call_parity_holds_with_term_structure_borrow_and_dividends() {
        let mkt = test_market();
        for &k_val in &[80.0, 95.0, 100.0, 120.0] {
            for &t_val in &[0.15, 0.5, 1.0, 1.8] {
                let k = Strike::new(k_val).unwrap();
                let t = TimeToMaturity::new(t_val).unwrap();

                let c = price_option(AnalyticKind::VanillaCall, k, t, &mkt);
                let p = price_option(AnalyticKind::VanillaPut, k, t, &mkt);
                let p_r = mkt.discount_curve.discount_factor(t).value();
                let fwd = mkt.forward_price(t);

                // Vanilla parity: C - P == P_r(0, T) * (F(0, T) - K)
                let expected_diff = p_r * (fwd - k_val);
                assert!(
                    ((c.pv - p.pv) - expected_diff).abs() < 1e-12,
                    "vanilla parity failed at K={k_val}, T={t_val}: got {}, expected {expected_diff}",
                    c.pv - p.pv
                );

                // Digital parity: DigitalCall + DigitalPut == P_r(0, T)
                let dc = price_option(AnalyticKind::DigitalCall, k, t, &mkt);
                let dp = price_option(AnalyticKind::DigitalPut, k, t, &mkt);
                assert!(
                    ((dc.pv + dp.pv) - p_r).abs() < 1e-13,
                    "digital parity failed at K={k_val}, T={t_val}"
                );
            }
        }
    }

    #[test]
    fn all_seven_greeks_match_central_finite_differences_for_vanilla_and_digital() {
        let mkt = test_market();
        let kinds = [
            AnalyticKind::VanillaCall,
            AnalyticKind::VanillaPut,
            AnalyticKind::DigitalCall,
            AnalyticKind::DigitalPut,
        ];
        // Choose strikes/maturities away from ex-dividend dates (0.25, 0.75) so dt bump is smooth
        let cases = [(95.0, 0.6), (100.0, 1.0), (112.0, 1.4)];

        // Optimal step sizes balanced between truncation error and IEEE-754 cancellation:
        // O(eps^(1/3)) for first-order stencils, O(eps^(1/4)) for second-order PV stencils.
        let ds1 = 1e-4;
        let ds2 = 1e-3;
        let dv1 = 1e-6;
        let dv2 = 1e-4;
        let dt = 1e-6;

        for kind in kinds {
            for &(k_val, t_val) in &cases {
                let k = Strike::new(k_val).unwrap();
                let t = TimeToMaturity::new(t_val).unwrap();
                let g = price_option(kind, k, t, &mkt);

                // Spot bumps (Delta with ds1, Gamma with ds2)
                let mut m_up = mkt.clone();
                m_up.spot = Spot::new(mkt.spot.value() + ds1).unwrap();
                let mut m_dn = mkt.clone();
                m_dn.spot = Spot::new(mkt.spot.value() - ds1).unwrap();
                let fd_delta = (price_option(kind, k, t, &m_up).pv
                    - price_option(kind, k, t, &m_dn).pv)
                    / (2.0 * ds1);

                m_up.spot = Spot::new(mkt.spot.value() + ds2).unwrap();
                m_dn.spot = Spot::new(mkt.spot.value() - ds2).unwrap();
                let fd_gamma = (price_option(kind, k, t, &m_up).pv - 2.0 * g.pv
                    + price_option(kind, k, t, &m_dn).pv)
                    / (ds2 * ds2);

                // Vol bumps (Vega & Vanna with dv1, Volga with dv2)
                let mut m_vu = mkt.clone();
                m_vu.flat_vol = Volatility::new(mkt.flat_vol.value() + dv1).unwrap();
                let mut m_vd = mkt.clone();
                m_vd.flat_vol = Volatility::new(mkt.flat_vol.value() - dv1).unwrap();
                let g_vu1 = price_option(kind, k, t, &m_vu);
                let g_vd1 = price_option(kind, k, t, &m_vd);
                let fd_vega = (g_vu1.pv - g_vd1.pv) / (2.0 * dv1);
                let fd_vanna = (g_vu1.delta - g_vd1.delta) / (2.0 * dv1);

                m_vu.flat_vol = Volatility::new(mkt.flat_vol.value() + dv2).unwrap();
                m_vd.flat_vol = Volatility::new(mkt.flat_vol.value() - dv2).unwrap();
                let fd_volga = (price_option(kind, k, t, &m_vu).pv - 2.0 * g.pv
                    + price_option(kind, k, t, &m_vd).pv)
                    / (dv2 * dv2);

                // Calendar-time forward bump (Theta, Charm) using actual advance_time(dt)
                // We use two forward points (dt, 2*dt) with O(dt^2) one-sided stencil so we never
                // need negative time on the yield curve: f'(0) = (-3 f(0) + 4 f(dt) - f(2dt)) / (2dt)
                let dt1 = TimeToMaturity::new(dt).unwrap();
                let dt2 = TimeToMaturity::new(2.0 * dt).unwrap();
                let g_t1 = price_option(kind, k, t.advance(dt1), &mkt.advance_time(dt1));
                let g_t2 = price_option(kind, k, t.advance(dt2), &mkt.advance_time(dt2));

                let fd_theta = (-3.0 * g.pv + 4.0 * g_t1.pv - g_t2.pv) / (2.0 * dt);
                let fd_charm = (-3.0 * g.delta + 4.0 * g_t1.delta - g_t2.delta) / (2.0 * dt);

                let checks = [
                    ("delta", g.delta, fd_delta, 1e-8),
                    ("gamma", g.gamma, fd_gamma, 1e-6),
                    ("vega", g.vega, fd_vega, 1e-7),
                    ("vanna", g.vanna, fd_vanna, 1e-6),
                    ("volga", g.volga, fd_volga, 1e-5),
                    ("theta", g.theta, fd_theta, 1e-6),
                    ("charm", g.charm, fd_charm, 1e-6),
                ];

                for (name, analytic, fd, tol) in checks {
                    let scale = analytic.abs().max(1.0);
                    let err = (analytic - fd).abs() / scale;
                    assert!(
                        err < tol,
                        "{kind:?} K={k_val} T={t_val} {name}: analytic={analytic:.10}, fd={fd:.10}, rel_err={err:.2e}"
                    );
                }
            }
        }
    }

    #[test]
    fn boundary_limits_and_degree_one_homogeneity() {
        // Degree-1 homogeneity of vanilla options (zero discrete dividends): V(a*S, a*K) == a * V(S, K)
        let m1 = MarketData::flat(
            Spot::new(100.0).unwrap(),
            0.03,
            Volatility::new(0.25).unwrap(),
        )
        .unwrap();
        let m2 = MarketData::flat(
            Spot::new(250.0).unwrap(),
            0.03,
            Volatility::new(0.25).unwrap(),
        )
        .unwrap();
        let t = TimeToMaturity::new(0.8).unwrap();
        let c1 = price_option(
            AnalyticKind::VanillaCall,
            Strike::new(110.0).unwrap(),
            t,
            &m1,
        );
        let c2 = price_option(
            AnalyticKind::VanillaCall,
            Strike::new(275.0).unwrap(),
            t,
            &m2,
        );
        assert!((c2.pv - 2.5 * c1.pv).abs() < 1e-12);
        assert!((c2.delta - c1.delta).abs() < 1e-13);

        // Near-expiry convergence to intrinsic value
        let eps_t = TimeToMaturity::new(1e-9).unwrap();
        let itm_call = price_option(
            AnalyticKind::VanillaCall,
            Strike::new(90.0).unwrap(),
            eps_t,
            &m1,
        );
        let otm_call = price_option(
            AnalyticKind::VanillaCall,
            Strike::new(110.0).unwrap(),
            eps_t,
            &m1,
        );
        assert!((itm_call.pv - 10.0).abs() < 1e-6);
        assert!(otm_call.pv.abs() < 1e-12);

        // Exact expiry at T == 0
        let exp_call = price_option(
            AnalyticKind::VanillaCall,
            Strike::new(90.0).unwrap(),
            TimeToMaturity::ZERO,
            &m1,
        );
        assert!((exp_call.pv - 10.0).abs() < 1e-15);
    }

    #[test]
    fn reference_issuer_portfolio_starts_delta_vega_and_pv_neutral() {
        let mkt = test_market();
        let pf = reference_issuer_portfolio(&mkt).unwrap();
        let g = price_portfolio_at_market(&pf, &mkt);

        assert!(g.pv.abs() < 1e-11, "expected PV == 0, got {}", g.pv);
        assert!(
            g.delta.abs() < 1e-12,
            "expected Delta == 0, got {}",
            g.delta
        );
        assert!(g.vega.abs() < 1e-11, "expected Vega == 0, got {}", g.vega);
        // Should exhibit meaningful non-zero higher-order risks (Gamma, Vanna, Charm)
        assert!(g.gamma.abs() > 0.01);
        assert!(g.vanna.abs() > 0.1);
    }
}

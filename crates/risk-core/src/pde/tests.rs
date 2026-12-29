use super::*;
use crate::{
    analytic::{price_option, reference_market},
    instrument::ObservationSchedule,
    market::{CashDividend, DividendSchedule, MarketData, YieldCurve},
    math::norm_cdf,
    portfolio::{AnalyticKind, RiskMetric},
    surface::{NonNegativeAxis, PositiveAxis, SurfaceAxes},
    types::{Rate, Spot, Volatility},
};

fn flat_market(s: f64, r: f64, q: f64, vol: f64) -> MarketData {
    MarketData {
        spot: Spot::new(s).unwrap(),
        discount_curve: YieldCurve::flat(Rate::new(r).unwrap()),
        borrow_curve: YieldCurve::flat(Rate::new(q).unwrap()),
        dividends: DividendSchedule::empty(),
        flat_vol: Volatility::new(vol).unwrap(),
        vol_surface: None,
    }
}

/// Exact Reiner-Rubinstein (1991) closed-form formulas for continuous single-barrier options
/// under constant `(r, q, sigma)` and zero discrete dividends (matches Haug Ch. 4.17).
#[allow(clippy::too_many_arguments)]
fn reiner_rubinstein_price(
    option_type: OptionType,
    barrier_kind: BarrierKind,
    s: f64,
    k: f64,
    h: f64,
    t: f64,
    r: f64,
    q: f64,
    sigma: f64,
    rebate: f64,
    timing: RebateTiming,
) -> f64 {
    let b = r - q;
    let v2 = sigma * sigma;
    let vst = sigma * t.sqrt();
    let mu = (b - 0.5 * v2) / v2;
    let lambda = (mu * mu + 2.0 * r / v2).sqrt();

    let x1 = (s / k).ln() / vst + (1.0 + mu) * vst;
    let x2 = (s / h).ln() / vst + (1.0 + mu) * vst;
    let y1 = (h * h / (s * k)).ln() / vst + (1.0 + mu) * vst;
    let y2 = (h / s).ln() / vst + (1.0 + mu) * vst;
    let z = (h / s).ln() / vst + lambda * vst;

    let (phi, eta) = match (option_type, barrier_kind.is_down()) {
        (OptionType::Call, true) => (1.0, 1.0),
        (OptionType::Call, false) => (1.0, -1.0),
        (OptionType::Put, true) => (-1.0, 1.0),
        (OptionType::Put, false) => (-1.0, -1.0),
    };

    let df_q = (-q * t).exp();
    let df_r = (-r * t).exp();

    let a = phi * s * df_q * norm_cdf(phi * x1) - phi * k * df_r * norm_cdf(phi * (x1 - vst));
    let b_term = phi * s * df_q * norm_cdf(phi * x2) - phi * k * df_r * norm_cdf(phi * (x2 - vst));
    let c = phi * s * df_q * (h / s).powf(2.0 * (mu + 1.0)) * norm_cdf(eta * y1)
        - phi * k * df_r * (h / s).powf(2.0 * mu) * norm_cdf(eta * (y1 - vst));
    let d = phi * s * df_q * (h / s).powf(2.0 * (mu + 1.0)) * norm_cdf(eta * y2)
        - phi * k * df_r * (h / s).powf(2.0 * mu) * norm_cdf(eta * (y2 - vst));

    // For Knock-In, rebate is always paid at expiry (E).
    // For Knock-Out, AtExpiry uses E and AtHit uses F.
    let e = rebate
        * df_r
        * (norm_cdf(eta * (x2 - vst)) - (h / s).powf(2.0 * mu) * norm_cdf(eta * (y2 - vst)));
    let f = rebate
        * ((h / s).powf(mu + lambda) * norm_cdf(eta * z)
            + (h / s).powf(mu - lambda) * norm_cdf(eta * (z - 2.0 * lambda * vst)));

    let ko_reb = match timing {
        RebateTiming::AtHit => f,
        // Knock-Out AtExpiry pays R at maturity if the barrier IS hit (= R * df_r - E).
        RebateTiming::AtExpiry => rebate * df_r - e,
    };

    match (option_type, barrier_kind) {
        // Calls
        (OptionType::Call, BarrierKind::DownAndIn) => {
            if k > h {
                c + e
            } else {
                a - b_term + d + e
            }
        }
        (OptionType::Call, BarrierKind::UpAndIn) => {
            if k > h {
                a + e
            } else {
                b_term - c + d + e
            }
        }
        (OptionType::Call, BarrierKind::DownAndOut) => {
            if k > h {
                a - c + ko_reb
            } else {
                b_term - d + ko_reb
            }
        }
        (OptionType::Call, BarrierKind::UpAndOut) => {
            if k > h {
                ko_reb
            } else {
                a - b_term + c - d + ko_reb
            }
        }
        // Puts
        (OptionType::Put, BarrierKind::DownAndIn) => {
            if k > h {
                b_term - c + d + e
            } else {
                a + e
            }
        }
        (OptionType::Put, BarrierKind::UpAndIn) => {
            if k > h {
                a - b_term + d + e
            } else {
                c + e
            }
        }
        (OptionType::Put, BarrierKind::DownAndOut) => {
            if k > h {
                a - b_term + c - d + ko_reb
            } else {
                ko_reb
            }
        }
        (OptionType::Put, BarrierKind::UpAndOut) => {
            if k > h {
                b_term - d + ko_reb
            } else {
                a - c + ko_reb
            }
        }
    }
}

#[test]
fn spatial_convergence_second_order_vanilla_and_digital() {
    let mkt = flat_market(100.0, 0.03, 0.01, 0.22);
    let k = Strike::new(100.0).unwrap();
    let t = TimeToMaturity::new(1.0).unwrap();

    for (inst, analytic_kind) in [
        (
            Instrument::Vanilla {
                option_type: OptionType::Call,
                strike: k,
                maturity: t,
            },
            AnalyticKind::VanillaCall,
        ),
        (
            Instrument::Vanilla {
                option_type: OptionType::Put,
                strike: k,
                maturity: t,
            },
            AnalyticKind::VanillaPut,
        ),
        (
            Instrument::Digital {
                option_type: OptionType::Call,
                strike: k,
                maturity: t,
            },
            AnalyticKind::DigitalCall,
        ),
    ] {
        let exact = price_option(analytic_kind, k, t, &mkt).pv;
        let mut errs = Vec::new();
        for n_space in [60_usize, 120, 240] {
            let cfg =
                PdeConfig::new(n_space, 240, 240, 4, 0.15, DividendPolicy::FlooredCash).unwrap();
            let got = price_instrument_pde(&inst, &mkt, cfg).unwrap().pv;
            errs.push((got - exact).abs());
        }
        let ratio1 = errs[0] / errs[1];
        let ratio2 = errs[1] / errs[2];
        assert!(
            errs[2] < 5e-4,
            "{analytic_kind:?}: fine error too large: {errs:?}"
        );
        assert!(
            ratio1 > 3.2 || ratio2 > 3.2,
            "{analytic_kind:?}: expected ~O(dS^2) convergence, errs={errs:?}, ratios=({ratio1:.2}, {ratio2:.2})"
        );
    }
}

#[test]
fn temporal_convergence_second_order_with_rannacher() {
    let mkt = flat_market(100.0, 0.04, 0.005, 0.25);
    let k = Strike::new(100.0).unwrap();
    let t = TimeToMaturity::new(1.0).unwrap();

    for (inst, analytic_kind) in [
        (
            Instrument::Vanilla {
                option_type: OptionType::Call,
                strike: k,
                maturity: t,
            },
            AnalyticKind::VanillaCall,
        ),
        (
            Instrument::Digital {
                option_type: OptionType::Put,
                strike: k,
                maturity: t,
            },
            AnalyticKind::DigitalPut,
        ),
    ] {
        // Compute reference with very fine time step on the SAME spatial grid to isolate O(dt^2).
        let ref_cfg = PdeConfig::new(200, 640, 640, 4, 0.15, DividendPolicy::FlooredCash).unwrap();
        let ref_pv = price_instrument_pde(&inst, &mkt, ref_cfg).unwrap().pv;

        let mut errs = Vec::new();
        for n_time in [16_usize, 32, 64] {
            let cfg =
                PdeConfig::new(200, n_time, n_time, 4, 0.15, DividendPolicy::FlooredCash).unwrap();
            let got = price_instrument_pde(&inst, &mkt, cfg).unwrap().pv;
            errs.push((got - ref_pv).abs());
        }
        let ratio1 = errs[0] / errs[1];
        let ratio2 = errs[1] / errs[2];
        assert!(
            ratio1 > 3.2 && ratio2 > 3.2,
            "{analytic_kind:?}: expected O(dt^2) with Rannacher, errs={errs:?}, ratios=({ratio1:.2}, {ratio2:.2})"
        );
    }
}

#[test]
fn continuous_barriers_match_reiner_rubinstein_closed_form() {
    let mkt = flat_market(100.0, 0.05, 0.02, 0.25);
    let cfg = PdeConfig::new(240, 120, 60, 4, 0.15, DividendPolicy::FlooredCash).unwrap();
    let t = TimeToMaturity::new(0.75).unwrap();

    for option_type in OptionType::ALL {
        for barrier_kind in BarrierKind::ALL {
            let barrier_val = if barrier_kind.is_down() { 82.0 } else { 122.0 };
            for strike_val in [95.0, 105.0] {
                for (rebate_val, timing) in [
                    (0.0, RebateTiming::AtExpiry),
                    (3.0, RebateTiming::AtExpiry),
                    (3.0, RebateTiming::AtHit),
                ] {
                    // For Knock-In, rebate is always paid at expiry; skip AtHit duplicate.
                    if !barrier_kind.is_knock_out() && timing == RebateTiming::AtHit {
                        continue;
                    }
                    let bar = BarrierOption::new(
                        option_type,
                        barrier_kind,
                        Strike::new(strike_val).unwrap(),
                        BarrierLevel::new(barrier_val).unwrap(),
                        t,
                        BarrierMonitoring::Continuous,
                        NonNegativeF64::new(rebate_val, "rebate").unwrap(),
                        timing,
                    )
                    .unwrap();
                    let pde = price_instrument_pde(&Instrument::Barrier(bar), &mkt, cfg)
                        .unwrap()
                        .pv;
                    let exact = reiner_rubinstein_price(
                        option_type,
                        barrier_kind,
                        100.0,
                        strike_val,
                        barrier_val,
                        0.75,
                        0.05,
                        0.02,
                        0.25,
                        rebate_val,
                        timing,
                    );
                    let err = (pde - exact).abs();
                    assert!(
                        err < 0.04,
                        "{option_type:?} {barrier_kind:?} K={strike_val} B={barrier_val} R={rebate_val} {timing:?}: pde={pde:.5}, exact={exact:.5}, err={err:.5}"
                    );
                }
            }
        }
    }
}

#[test]
fn barrier_in_out_parity_with_term_structure_and_dividends() {
    let mkt = reference_market().unwrap();
    let cfg = PdeConfig::accurate();
    let t = TimeToMaturity::new(0.8).unwrap();
    let k = Strike::new(98.0).unwrap();

    for mon in [
        BarrierMonitoring::Continuous,
        BarrierMonitoring::Discrete(ObservationSchedule::uniform(t, 8).unwrap()),
    ] {
        for (option_type, out_kind, in_kind, b_val) in [
            (
                OptionType::Call,
                BarrierKind::UpAndOut,
                BarrierKind::UpAndIn,
                118.0,
            ),
            (
                OptionType::Put,
                BarrierKind::DownAndOut,
                BarrierKind::DownAndIn,
                82.0,
            ),
        ] {
            let out_opt = Instrument::Barrier(
                BarrierOption::new(
                    option_type,
                    out_kind,
                    k,
                    BarrierLevel::new(b_val).unwrap(),
                    t,
                    mon.clone(),
                    NonNegativeF64::ZERO,
                    RebateTiming::AtExpiry,
                )
                .unwrap(),
            );
            let in_opt = Instrument::Barrier(
                BarrierOption::new(
                    option_type,
                    in_kind,
                    k,
                    BarrierLevel::new(b_val).unwrap(),
                    t,
                    mon.clone(),
                    NonNegativeF64::ZERO,
                    RebateTiming::AtExpiry,
                )
                .unwrap(),
            );
            let vanilla = Instrument::Vanilla {
                option_type,
                strike: k,
                maturity: t,
            };

            let p_out = price_instrument_pde(&out_opt, &mkt, cfg).unwrap().pv;
            let p_in = price_instrument_pde(&in_opt, &mkt, cfg).unwrap().pv;
            let p_van = price_instrument_pde(&vanilla, &mkt, cfg).unwrap().pv;
            assert!(
                ((p_out + p_in) - p_van).abs() < 1e-10,
                "In-Out parity failed: out={p_out}, in={p_in}, van={p_van}"
            );
        }
    }
}

#[test]
fn discrete_barrier_converges_monotonically_to_continuous() {
    let mkt = flat_market(100.0, 0.03, 0.01, 0.22);
    let cfg = PdeConfig::new(200, 120, 60, 4, 0.15, DividendPolicy::FlooredCash).unwrap();
    let k = Strike::new(100.0).unwrap();
    let b = BarrierLevel::new(118.0).unwrap();
    let t = TimeToMaturity::new(0.5).unwrap();

    let cont = price_instrument_pde(
        &Instrument::Barrier(
            BarrierOption::new(
                OptionType::Call,
                BarrierKind::UpAndOut,
                k,
                b,
                t,
                BarrierMonitoring::Continuous,
                NonNegativeF64::ZERO,
                RebateTiming::AtExpiry,
            )
            .unwrap(),
        ),
        &mkt,
        cfg,
    )
    .unwrap()
    .pv;

    let mut prev = f64::INFINITY;
    for count in [4_usize, 12, 52, 252] {
        let obs = ObservationSchedule::uniform(t, count).unwrap();
        let disc = price_instrument_pde(
            &Instrument::Barrier(
                BarrierOption::new(
                    OptionType::Call,
                    BarrierKind::UpAndOut,
                    k,
                    b,
                    t,
                    BarrierMonitoring::Discrete(obs),
                    NonNegativeF64::ZERO,
                    RebateTiming::AtExpiry,
                )
                .unwrap(),
            ),
            &mkt,
            cfg,
        )
        .unwrap()
        .pv;
        assert!(disc >= cont - 1e-4, "discrete={disc} < continuous={cont}");
        assert!(
            disc <= prev + 1e-4,
            "expected monotonic decrease: count={count}, disc={disc}, prev={prev}"
        );
        prev = disc;
    }
    assert!(
        (prev - cont).abs() < 0.25,
        "252-obs discrete={prev} did not converge close to continuous={cont}"
    );
}

#[test]
fn discrete_cash_dividends_jump_condition_non_negativity_and_parity() {
    let divs = DividendSchedule::new(vec![
        CashDividend::new(0.25, 3.0).unwrap(),
        CashDividend::new(0.75, 3.0).unwrap(),
    ])
    .unwrap();
    let mkt = MarketData {
        spot: Spot::new(100.0).unwrap(),
        discount_curve: YieldCurve::from_zero_rates(&[(0.5, 0.03), (1.0, 0.04)]).unwrap(),
        borrow_curve: YieldCurve::flat(Rate::new(0.005).unwrap()),
        dividends: divs,
        flat_vol: Volatility::new(0.22).unwrap(),
        vol_surface: None,
    };
    let k = Strike::new(100.0).unwrap();
    let t = TimeToMaturity::new(1.0).unwrap();
    let call = Instrument::Vanilla {
        option_type: OptionType::Call,
        strike: k,
        maturity: t,
    };
    let put = Instrument::Vanilla {
        option_type: OptionType::Put,
        strike: k,
        maturity: t,
    };

    for policy in [
        DividendPolicy::FlooredCash,
        DividendPolicy::proportional_tail(2.0).unwrap(),
    ] {
        let cfg = PdeConfig::accurate().with_dividend_policy(policy);
        let c_pv = price_instrument_pde(&call, &mkt, cfg).unwrap().pv;
        let p_pv = price_instrument_pde(&put, &mkt, cfg).unwrap().pv;
        let p_r = mkt.discount_curve.discount_factor(t).value();
        let expected_diff = p_r * (mkt.forward_price(t) - k.value());
        assert!(
            ((c_pv - p_pv) - expected_diff).abs() < 0.02,
            "Put-Call parity with cash dividends failed ({policy:?}): got {}, expected {expected_diff}",
            c_pv - p_pv
        );

        // Extreme left-tail spot below dividend amount: strictly non-negative prices.
        let mut left_mkt = mkt.clone();
        left_mkt.spot = Spot::new(1.5).unwrap();
        let c_left = price_instrument_pde(&call, &left_mkt, cfg).unwrap().pv;
        let p_left = price_instrument_pde(&put, &left_mkt, cfg).unwrap().pv;
        assert!(c_left >= -1e-12 && c_left.is_finite());
        assert!(p_left >= -1e-12 && p_left.is_finite());
    }

    // Direct jump check across t = 0.25 ex-dividend date: V(S, 0.25^-) ~= V(S - 3, 0.25^+)
    let single_div = DividendSchedule::new(vec![CashDividend::new(0.25, 3.0).unwrap()]).unwrap();
    let m_div = MarketData {
        dividends: single_div,
        ..mkt.clone()
    };
    let mut m_post = m_div.advance_time(TimeAdvance::new(0.25).unwrap());
    m_post.spot = Spot::new(97.0).unwrap();
    let mut m_pre = m_div.advance_time(TimeAdvance::new(0.249).unwrap());
    m_pre.spot = Spot::new(100.0).unwrap();
    let call_pre = Instrument::Vanilla {
        option_type: OptionType::Call,
        strike: k,
        maturity: TimeToMaturity::new(0.751).unwrap(),
    };
    let call_post = Instrument::Vanilla {
        option_type: OptionType::Call,
        strike: k,
        maturity: TimeToMaturity::new(0.75).unwrap(),
    };
    let cfg = PdeConfig::accurate();
    let pv_pre = price_instrument_pde(&call_pre, &m_pre, cfg).unwrap().pv;
    let pv_post = price_instrument_pde(&call_post, &m_post, cfg).unwrap().pv;
    assert!(
        (pv_pre - pv_post).abs() < 0.05,
        "dividend jump mismatch: pv_pre={pv_pre}, pv_post={pv_post}"
    );
}

#[test]
fn reverse_convertible_and_brc_decomposition_and_continuity() {
    let mkt = reference_market().unwrap();
    let cfg = PdeConfig::accurate();
    let notional = PositiveF64::new(1000.0, "notional").unwrap();
    let strike = Strike::new(100.0).unwrap();
    let mat = TimeToMaturity::new(1.0).unwrap();
    let coupon = NonNegativeF64::new(0.09, "coupon").unwrap();

    let rc = ReverseConvertible::standard(notional, strike, mat, coupon).unwrap();
    let rc_pv = price_instrument_pde(&Instrument::ReverseConvertible(rc.clone()), &mkt, cfg)
        .unwrap()
        .pv;
    let bond_pv = rc.bond_and_coupon_greeks(&mkt, TimeAdvance::ZERO).pv;
    let put_pv = price_instrument_pde(&rc.embedded_put(), &mkt, cfg)
        .unwrap()
        .pv;
    assert!(
        (rc_pv - (bond_pv - rc.put_ratio() * put_pv)).abs() < 1e-10,
        "RC decomposition failed"
    );

    // BRC (Down-and-In Put) must be worth strictly more than standard RC above barrier
    let brc = ReverseConvertible::barrier(
        notional,
        strike,
        mat,
        coupon,
        BarrierLevel::new(80.0).unwrap(),
        BarrierMonitoring::Continuous,
    )
    .unwrap();
    let brc_pv = price_instrument_pde(&Instrument::ReverseConvertible(brc.clone()), &mkt, cfg)
        .unwrap()
        .pv;
    assert!(brc_pv > rc_pv, "BRC ({brc_pv}) should exceed RC ({rc_pv})");

    // At or below knock-in barrier (S = 80), BRC equals standard RC identically!
    let mut at_bar = mkt.clone();
    at_bar.spot = Spot::new(80.0).unwrap();
    let brc_at_b = price_instrument_pde(&Instrument::ReverseConvertible(brc), &at_bar, cfg)
        .unwrap()
        .pv;
    let rc_at_b = price_instrument_pde(&Instrument::ReverseConvertible(rc), &at_bar, cfg)
        .unwrap()
        .pv;
    assert!(
        (brc_at_b - rc_at_b).abs() < 1e-10,
        "BRC at barrier should equal RC: brc={brc_at_b}, rc={rc_at_b}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn pde_greeks_match_finite_differences_across_instruments() {
    let mkt = flat_market(100.0, 0.03, 0.01, 0.22);
    let cfg = PdeConfig::accurate();
    let t = TimeToMaturity::new(0.8).unwrap();

    let instruments = [
        (
            "VanillaCall",
            Instrument::Vanilla {
                option_type: OptionType::Call,
                strike: Strike::new(100.0).unwrap(),
                maturity: t,
            },
        ),
        (
            "DigitalPut",
            Instrument::Digital {
                option_type: OptionType::Put,
                strike: Strike::new(95.0).unwrap(),
                maturity: t,
            },
        ),
        (
            "ContDownOutCall",
            Instrument::Barrier(
                BarrierOption::new(
                    OptionType::Call,
                    BarrierKind::DownAndOut,
                    Strike::new(95.0).unwrap(),
                    BarrierLevel::new(80.0).unwrap(),
                    t,
                    BarrierMonitoring::Continuous,
                    NonNegativeF64::ZERO,
                    RebateTiming::AtExpiry,
                )
                .unwrap(),
            ),
        ),
        (
            "DiscUpOutPut",
            Instrument::Barrier(
                BarrierOption::new(
                    OptionType::Put,
                    BarrierKind::UpAndOut,
                    Strike::new(105.0).unwrap(),
                    BarrierLevel::new(120.0).unwrap(),
                    t,
                    BarrierMonitoring::Discrete(ObservationSchedule::uniform(t, 4).unwrap()),
                    NonNegativeF64::ZERO,
                    RebateTiming::AtExpiry,
                )
                .unwrap(),
            ),
        ),
        (
            "BRC",
            Instrument::ReverseConvertible(
                ReverseConvertible::barrier(
                    PositiveF64::new(1000.0, "notional").unwrap(),
                    Strike::new(100.0).unwrap(),
                    t,
                    NonNegativeF64::new(0.08, "coupon").unwrap(),
                    BarrierLevel::new(80.0).unwrap(),
                    BarrierMonitoring::Continuous,
                )
                .unwrap(),
            ),
        ),
    ];

    let ds = 0.05;
    let dv = 1e-3;
    let dt = 2e-4;

    for (name, inst) in instruments {
        let g = price_instrument_pde(&inst, &mkt, cfg).unwrap();

        let mut m_up = mkt.clone();
        m_up.spot = Spot::new(100.0 + ds).unwrap();
        let mut m_dn = mkt.clone();
        m_dn.spot = Spot::new(100.0 - ds).unwrap();
        let g_su = price_instrument_pde(&inst, &m_up, cfg).unwrap();
        let g_sd = price_instrument_pde(&inst, &m_dn, cfg).unwrap();
        let fd_delta = (g_su.pv - g_sd.pv) / (2.0 * ds);
        let fd_gamma = (g_su.pv - 2.0 * g.pv + g_sd.pv) / (ds * ds);

        let mut m_vu = mkt.clone();
        m_vu.flat_vol = Volatility::new(0.22 + dv).unwrap();
        let mut m_vd = mkt.clone();
        m_vd.flat_vol = Volatility::new(0.22 - dv).unwrap();
        let g_vu = price_instrument_pde(&inst, &m_vu, cfg).unwrap();
        let g_vd = price_instrument_pde(&inst, &m_vd, cfg).unwrap();
        let fd_vega = (g_vu.pv - g_vd.pv) / (2.0 * dv);
        let fd_vanna = (g_vu.delta - g_vd.delta) / (2.0 * dv);
        let fd_volga = (g_vu.pv - 2.0 * g.pv + g_vd.pv) / (dv * dv);

        let mut pf = Portfolio::new();
        pf.push_position(Position::new(inst.clone(), 1.0).unwrap());
        let g_t1 = price_portfolio_pde(&pf, &mkt, TimeAdvance::new(dt).unwrap(), cfg).unwrap();
        let fd_theta = (g_t1.pv - g.pv) / dt;
        let fd_charm = (g_t1.delta - g.delta) / dt;

        let checks = [
            ("delta", g.delta, fd_delta, 2e-2),
            ("gamma", g.gamma, fd_gamma, 5e-2),
            ("vega", g.vega, fd_vega, 2e-2),
            ("vanna", g.vanna, fd_vanna, 5e-2),
            ("volga", g.volga, fd_volga, 1e-1),
            ("theta", g.theta, fd_theta, 5e-2),
            ("charm", g.charm, fd_charm, 1e-1),
        ];

        for (greek, got, fd, rel_tol) in checks {
            let scale = fd.abs().max(got.abs()).max(1.0);
            let rel_err = (got - fd).abs() / scale;
            assert!(
                rel_err < rel_tol,
                "{name} {greek}: pde={got:.5}, fd={fd:.5}, rel_err={rel_err:.2e}"
            );
        }
    }
}

#[test]
fn reference_exotic_issuer_portfolio_and_surfaces_are_consistent() {
    let mkt = reference_market().unwrap();
    let cfg = PdeConfig::interactive();
    let pf = reference_exotic_issuer_portfolio(&mkt, cfg).unwrap();
    let g = price_portfolio_pde_at_market(&pf, &mkt, cfg).unwrap();

    assert!(g.pv.abs() < 1e-9, "expected PV == 0, got {}", g.pv);
    assert!(g.delta.abs() < 1e-9, "expected Delta == 0, got {}", g.delta);
    assert!(g.vega.abs() < 1e-9, "expected Vega == 0, got {}", g.vega);

    let axes_sv = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(70.0, 130.0, 25).unwrap(),
        vol: PositiveAxis::new(0.10, 0.40, 21).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };
    let axes_st = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(70.0, 130.0, 25).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.90, 19).unwrap(),
        vol: mkt.flat_vol,
    };

    for metric in RiskMetric::ALL {
        let s_sv = evaluate_pde_surface(&pf, &mkt, &axes_sv, metric, cfg).unwrap();
        let s_st = evaluate_pde_surface(&pf, &mkt, &axes_st, metric, cfg).unwrap();
        assert!(
            s_sv.values.iter().all(|v| v.is_finite()),
            "non-finite in SpotVsVol for {metric:?}"
        );
        assert!(
            s_st.values.iter().all(|v| v.is_finite()),
            "non-finite in SpotVsTime for {metric:?}"
        );
    }

    // Spot-check that SpotVsTime surface matches pointwise price_portfolio_pde at t=0.0, S=100.0
    let sv_pv = evaluate_pde_surface(&pf, &mkt, &axes_sv, RiskMetric::Pv, cfg).unwrap();
    let st_pv = evaluate_pde_surface(&pf, &mkt, &axes_st, RiskMetric::Pv, cfg).unwrap();
    let center_sv = sv_pv.get(12, 7).unwrap(); // S=100.0, vol=0.205 (near 0.20)
    let center_st = st_pv.get(12, 0).unwrap(); // S=100.0, t=0.0
    assert!(
        center_st.abs() < 1e-2,
        "expected SpotVsTime PV ~= 0 at start point, got {center_st}"
    );
    assert!(center_sv.is_finite(), "SpotVsVol center PV must be finite");
}

#[test]
fn spot_vs_vol_padded_frozen_grid_volga_matches_analytic_smoothly() {
    // Regression test: padded SpotVsVol fast-path (dv_axis <= 0.015) must use a frozen spatial grid
    // so second-order Volga differences have no moving-grid discretization spikes.
    let mkt = MarketData::flat(
        Spot::new(100.0).unwrap(),
        Rate::new(0.03).unwrap(),
        Volatility::new(0.20).unwrap(),
    );
    let mut pf = Portfolio::new();
    pf.add_position(
        Instrument::Vanilla {
            option_type: OptionType::Call,
            strike: Strike::new(100.0).unwrap(),
            maturity: TimeToMaturity::new(1.0).unwrap(),
        },
        1.0,
    )
    .unwrap();
    let soa = pf.try_to_soa().unwrap();

    // 31 vol steps over [0.10, 0.40] => dv_axis = 0.01 <= 0.015 (triggers padded fast-path)
    let axes = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(80.0, 120.0, 9).unwrap(),
        vol: PositiveAxis::new(0.10, 0.40, 31).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };
    let analytic = crate::surface::evaluate_analytic_surface(&soa, &mkt, &axes, RiskMetric::Volga);
    let pde =
        evaluate_pde_surface(&pf, &mkt, &axes, RiskMetric::Volga, PdeConfig::accurate()).unwrap();

    // Check interior rows/columns against analytic BS Volga
    for iy in 2..29 {
        for ix in 1..8 {
            let a = f64::from(analytic.get(ix, iy).unwrap());
            let p = f64::from(pde.get(ix, iy).unwrap());
            let rel = (p - a).abs() / a.abs().max(20.0);
            assert!(
                rel < 0.03,
                "frozen-grid padded Volga mismatch at ({ix}, {iy}): pde={p:.4}, analytic={a:.4}, rel={rel:.3}"
            );
        }
    }
}

#[test]
fn discrete_barrier_with_observations_ending_before_maturity_does_not_knock_at_expiry() {
    // Discrete Down-and-Out Call monitored ONLY at t = 0.25 and t = 0.50, maturing at T = 1.0.
    // At t = 1.0 (not an observation date), spot <= barrier must NOT knock out the terminal payoff.
    let mkt = MarketData::flat(
        Spot::new(100.0).unwrap(),
        Rate::new(0.03).unwrap(),
        Volatility::new(0.20).unwrap(),
    );
    let obs = ObservationSchedule::new(vec![0.25, 0.50]).unwrap();
    let bar = BarrierOption::new(
        OptionType::Call,
        BarrierKind::DownAndOut,
        Strike::new(80.0).unwrap(),
        BarrierLevel::new(90.0).unwrap(),
        TimeToMaturity::new(1.0).unwrap(),
        BarrierMonitoring::Discrete(obs),
        NonNegativeF64::ZERO,
        RebateTiming::AtExpiry,
    )
    .unwrap();
    let mut pf = Portfolio::new();
    pf.add_position(Instrument::Barrier(bar), 1.0).unwrap();

    // Evaluate SpotVsTime including exact expiry t = 1.0 at S = 85 (below barrier 90, above strike 80)
    let axes = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(85.0, 105.0, 5).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 1.0, 5).unwrap(),
        vol: mkt.flat_vol,
    };
    let surf =
        evaluate_pde_surface(&pf, &mkt, &axes, RiskMetric::Pv, PdeConfig::interactive()).unwrap();
    // ix = 0 => S = 85.0, iy = 4 => t = 1.0 (expiry): call payoff = 85 - 80 = 5.0
    let expiry_pv = surf.get(0, 4).unwrap();
    assert!(
        (expiry_pv - 5.0).abs() < 1e-4,
        "discrete barrier without expiry observation was wrongly knocked at T: got {expiry_pv}, expected 5.0"
    );
}

#[test]
fn reverse_convertible_includes_final_coupon_at_exact_expiry() {
    let mkt = reference_market().unwrap();
    let rc = ReverseConvertible::standard(
        PositiveF64::new(1000.0, "notional").unwrap(),
        Strike::new(100.0).unwrap(),
        TimeToMaturity::new(1.0).unwrap(),
        NonNegativeF64::new(0.09, "coupon_rate").unwrap(),
    )
    .unwrap();

    // Analytical bond + coupon at exact maturity T = 1.0 must include notional (1000) + coupon (90)
    let g_exp = rc.bond_and_coupon_greeks(&mkt, TimeAdvance::new(1.0).unwrap());
    assert!(
        (g_exp.pv - 1090.0).abs() < 1e-12,
        "expected 1090.0 at expiry, got {}",
        g_exp.pv
    );

    // PDE portfolio at expiry S = 110 (OTM put) must also yield 1090.0
    let mut pf = Portfolio::new();
    pf.add_position(Instrument::ReverseConvertible(rc), 1.0)
        .unwrap();
    let mut mkt_high = mkt.clone();
    mkt_high.spot = Spot::new(110.0).unwrap();
    let g_pde = price_portfolio_pde(
        &pf,
        &mkt_high,
        TimeAdvance::new(1.0).unwrap(),
        PdeConfig::interactive(),
    )
    .unwrap();
    assert!(
        (g_pde.pv - 1090.0).abs() < 1e-9,
        "expected PDE RC PV == 1090.0 at expiry, got {}",
        g_pde.pv
    );
}

#[test]
fn effective_vol_bump_stays_below_tiny_vol_and_prices_cleanly() {
    use crate::pde::solver::effective_vol_bump;

    for vol in [5e-7, 2e-6, 1e-5, 1e-3, 0.20] {
        let dvol = effective_vol_bump(vol);
        assert!(dvol > 0.0, "dvol must be positive for vol={vol}: {dvol}");
        assert!(
            dvol <= 0.25 * vol,
            "dvol must be <= 0.25 * vol for vol={vol}: dvol={dvol}"
        );
        assert!(
            vol - dvol > 0.0,
            "vol - dvol must remain positive for vol={vol}: dvol={dvol}"
        );
    }

    let mkt = flat_market(100.0, 0.03, 0.0, 5e-7);
    let call = Instrument::Vanilla {
        option_type: OptionType::Call,
        strike: Strike::new(100.0).unwrap(),
        maturity: TimeToMaturity::new(0.5).unwrap(),
    };
    let g = price_instrument_pde(&call, &mkt, PdeConfig::interactive()).unwrap();
    for val in [
        g.pv, g.delta, g.gamma, g.vega, g.vanna, g.volga, g.charm, g.theta,
    ] {
        assert!(val.is_finite(), "non-finite Greek at tiny vol: {g:?}");
    }
    assert!(
        g.vega >= -1e-9,
        "expected non-negative vanilla call Vega, got {}",
        g.vega
    );
}

#[test]
fn spot_vs_vol_vega_near_vol_sweep_floor_avoids_clamped_padding() {
    use crate::vol::reference_local_vol_market;

    let lv_mkt = reference_local_vol_market().unwrap();
    let mut pf = Portfolio::new();
    pf.add_position(
        Instrument::Vanilla {
            option_type: OptionType::Call,
            strike: Strike::new(100.0).unwrap(),
            maturity: TimeToMaturity::new(0.5).unwrap(),
        },
        1.0,
    )
    .unwrap();

    // dv_axis = (0.012 - 0.002) / 6 = 0.001667, so min - dv_axis = 0.000333 lies in (1e-4, 1e-3).
    let vol_axis = PositiveAxis::new(0.002, 0.012, 7).unwrap();
    let axes = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(90.0, 110.0, 5).unwrap(),
        vol: vol_axis,
        time_advance: TimeAdvance::ZERO,
    };
    let cfg = PdeConfig::interactive().with_sticky_rule(VolStickyRule::StickyLocalVol);
    let surf = evaluate_pde_surface(&pf, &lv_mkt, &axes, RiskMetric::Vega, cfg).unwrap();

    for iy in 0..surf.ny() {
        for ix in 0..surf.nx() {
            let v = surf.get(ix, iy).unwrap();
            assert!(v.is_finite(), "non-finite Vega at ({ix}, {iy}): {v}");
        }
    }

    // Compare ATM lowest vol row (ix = 2 => S = 100, iy = 0 => vol = 0.002) with direct PDE Vega.
    let v_surf = f64::from(surf.get(2, 0).unwrap());
    let mut mkt_low = lv_mkt.clone();
    let iv_base = lv_mkt.vol_surface.as_ref().unwrap();
    let iv_low = iv_base.with_parallel_vol_shift_floored(0.002 - iv_base.base_atm_vol_raw(), 1e-3);
    mkt_low.flat_vol = Volatility::new(0.002).unwrap();
    mkt_low = mkt_low.with_vol_surface(iv_low);
    let g_ref = price_portfolio_pde_at_market(&pf, &mkt_low, cfg).unwrap();
    assert!(
        (v_surf - g_ref.vega).abs() < 1e-2,
        "lowest vol row Vega mismatch: surf={v_surf}, direct={}",
        g_ref.vega
    );
}

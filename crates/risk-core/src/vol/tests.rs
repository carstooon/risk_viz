use crate::{
    DomainError,
    analytic::reference_market,
    instrument::{Instrument, OptionType},
    market::{DividendSchedule, MarketData, YieldCurve},
    pde::{
        PdeConfig, evaluate_pde_surface, price_instrument_pde, price_portfolio_pde,
        reference_exotic_issuer_portfolio,
    },
    portfolio::RiskMetric,
    surface::{NonNegativeAxis, PositiveAxis, SurfaceAxes},
    types::{
        DiscountFactor, NonNegativeF64, PositiveF64, Rate, Spot, Strike, TimeAdvance,
        TimeToMaturity, Volatility,
    },
    vol::{
        AtmVarianceCurve, ImpliedVolSurface, LocalVolConfig, LocalVolDiagnostics, LocalVolSurface,
        SsviParams, VolQuote, VolStickyRule, black76_implied_vol, black76_price,
        implied::eval_ssvi_jet_from_slice, reference_local_vol_market,
    },
};

#[test]
fn ssvi_closed_form_derivatives_match_finite_differences_and_flat_limit() {
    let atm =
        AtmVarianceCurve::from_atm_vols(&[(0.25, 0.22), (0.5, 0.205), (1.0, 0.20), (2.0, 0.19)])
            .unwrap();
    let params = SsviParams::new(-0.62, 0.78, 0.45).unwrap();
    let surf = ImpliedVolSurface::new(atm.clone(), params);

    let hy = 1e-5;
    let ht = 1e-5;
    for &t in &[0.12, 0.35, 0.75, 1.4] {
        for &y in &[-1.2, -0.5, -0.1, 0.0, 0.25, 0.8, 1.4] {
            let jet = surf.total_variance_and_derivs(y, t);
            let w_yp = surf.total_variance_and_derivs(y + hy, t).w;
            let w_ym = surf.total_variance_and_derivs(y - hy, t).w;
            let fd_dy = (w_yp - w_ym) / (2.0 * hy);
            let fd_d2y = (w_yp - 2.0 * jet.w + w_ym) / (hy * hy);
            let w_tp = surf.total_variance_and_derivs(y, t + ht).w;
            let w_tm = surf.total_variance_and_derivs(y, t - ht).w;
            let fd_dt = (w_tp - w_tm) / (2.0 * ht);

            assert!(
                (jet.dw_dy - fd_dy).abs() < 1e-7,
                "dw/dy mismatch at (y={y}, t={t}): got {}, fd {fd_dy}",
                jet.dw_dy
            );
            assert!(
                (jet.d2w_dy2 - fd_d2y).abs() < 1e-5,
                "d2w/dy2 mismatch at (y={y}, t={t}): got {}, fd {fd_d2y}",
                jet.d2w_dy2
            );
            assert!(
                (jet.dw_dt - fd_dt).abs() < 1e-7,
                "dw/dt mismatch at (y={y}, t={t}): got {}, fd {fd_dt}",
                jet.dw_dt
            );
        }
    }

    // Flat limit (eta == 0) recovers constant ATM volatility identically.
    let flat_iv = ImpliedVolSurface::new(atm, SsviParams::flat());
    for &t in &[0.25, 0.5, 1.0, 1.5] {
        let ttm = TimeToMaturity::new(t).unwrap();
        let expected = flat_iv.atm_curve().atm_vol(ttm).value();
        for &y in &[-1.0, 0.0, 1.0] {
            let jet = flat_iv.total_variance_and_derivs(y, t);
            assert_eq!(jet.dw_dy, 0.0);
            assert_eq!(jet.d2w_dy2, 0.0);
            assert!((flat_iv.implied_vol_at_moneyness(y, ttm) - expected).abs() < 1e-13);
        }
    }
}

#[test]
fn no_arbitrage_validation_rejects_calendar_and_butterfly_arbitrage() {
    // Calendar arbitrage: total variance decreases from T=0.5 (0.045) to T=1.0 (0.040).
    let cal_err = AtmVarianceCurve::from_atm_vols(&[(0.5, 0.30), (1.0, 0.20)]).unwrap_err();
    assert!(matches!(cal_err, DomainError::ArbitrageViolation { .. }));

    // Butterfly arbitrage: Theorem 4.2 violated for eta * (1 + |rho|) >= 4.
    let bfly_err = SsviParams::new(-0.70, 2.50, 0.50).unwrap_err();
    assert!(matches!(bfly_err, DomainError::ArbitrageViolation { .. }));

    // Out-of-range parameters rejected.
    assert!(SsviParams::new(-1.0, 0.5, 0.5).is_err());
    assert!(SsviParams::new(0.0, 0.5, 0.6).is_err());
    assert!(SsviParams::new(0.0, -0.1, 0.5).is_err());

    // Reference equity smile constants must satisfy SsviParams::new and pass full grid arbitrage check.
    let ref_p = SsviParams::reference_equity();
    assert!(SsviParams::new(ref_p.rho(), ref_p.eta(), ref_p.gamma()).is_ok());
    let iv = ImpliedVolSurface::reference_equity_smile(Volatility::new(0.20).unwrap()).unwrap();
    let t_axis = PositiveAxis::new(0.05, 2.0, 41).unwrap();
    let report = iv.check_arbitrage((-2.0, 2.0), 61, t_axis);
    assert!(
        report.is_arbitrage_free(),
        "expected arbitrage-free reference smile, got {report:?}"
    );

    // VolQuote rejects invalid inputs at construction ("Parse, don't validate").
    assert!(VolQuote::from_raw(-10.0, 1.0, 0.2).is_err());
    assert!(VolQuote::from_raw(100.0, 0.0, 0.2).is_err());
    assert!(VolQuote::from_raw(100.0, 1.0, f64::NAN).is_err());
}

#[test]
fn black76_implied_vol_roundtrip_and_bounds() {
    let f = PositiveF64::new(103.5, "forward").unwrap();
    let df = DiscountFactor::new(0.965).unwrap();
    for ot in [OptionType::Call, OptionType::Put] {
        for &k_raw in &[65.0, 90.0, 103.5, 120.0, 150.0] {
            let k = Strike::new(k_raw).unwrap();
            for &t_raw in &[0.1, 0.5, 1.5] {
                let t = TimeToMaturity::new(t_raw).unwrap();
                for &vol_raw in &[0.08, 0.20, 0.45, 0.85] {
                    let vol = Volatility::new(vol_raw).unwrap();
                    let px = black76_price(ot, f, k, t, df, vol);
                    let intrinsic = df.value()
                        * match ot {
                            OptionType::Call => (f.value() - k_raw).max(0.0),
                            OptionType::Put => (k_raw - f.value()).max(0.0),
                        };
                    // Skip extreme deep-OTM/short-tenor combinations where price underflows to intrinsic.
                    if px <= intrinsic + 1e-13 {
                        continue;
                    }
                    let target = NonNegativeF64::new(px, "target_price").unwrap();
                    let got = black76_implied_vol(ot, f, k, t, df, target).unwrap();
                    let px_rt = black76_price(ot, f, k, t, df, got);
                    assert!(
                        (px_rt - px).abs() < 1e-12,
                        "IV price roundtrip failed ({ot:?}, K={k_raw}, T={t_raw}, vol={vol_raw}): px_err={}",
                        (px_rt - px).abs()
                    );
                    if px > intrinsic + 1e-4 {
                        assert!(
                            (got.value() - vol_raw).abs() < 1e-7,
                            "IV vol roundtrip failed ({ot:?}, K={k_raw}, T={t_raw}, vol={vol_raw}): got {}",
                            got.value()
                        );
                    }
                }
            }
        }
    }

    // Arbitrage-violating prices must return ImpliedVolFailure.
    let f100 = PositiveF64::new(100.0, "forward").unwrap();
    let t1 = TimeToMaturity::new(1.0).unwrap();
    assert!(matches!(
        black76_implied_vol(
            OptionType::Call,
            f100,
            Strike::new(90.0).unwrap(),
            t1,
            DiscountFactor::ONE,
            NonNegativeF64::new(5.0, "target").unwrap(),
        )
        .unwrap_err(),
        DomainError::ImpliedVolFailure { .. }
    ));
    assert!(matches!(
        black76_implied_vol(
            OptionType::Put,
            f100,
            Strike::new(110.0).unwrap(),
            t1,
            DiscountFactor::ONE,
            NonNegativeF64::new(115.0, "target").unwrap(),
        )
        .unwrap_err(),
        DomainError::ImpliedVolFailure { .. }
    ));
}

#[test]
fn calibrate_from_quotes_recovers_zero_div_and_dividend_ssvi_smiles() {
    let true_iv = ImpliedVolSurface::new(
        AtmVarianceCurve::from_atm_vols(&[(0.25, 0.21), (0.5, 0.20), (1.0, 0.195)]).unwrap(),
        SsviParams::new(-0.58, 0.72, 0.50).unwrap(),
    );

    // 1) Zero-dividend market
    let mkt_no_div = MarketData {
        spot: Spot::new(100.0).unwrap(),
        discount_curve: YieldCurve::from_zero_rates(&[(0.5, 0.03), (1.0, 0.035)]).unwrap(),
        borrow_curve: YieldCurve::flat(Rate::new(0.005).unwrap()),
        dividends: DividendSchedule::empty(),
        flat_vol: Volatility::new(0.20).unwrap(),
        vol_surface: None,
    };
    let lv_no_div = LocalVolSurface::from_market(
        true_iv.clone(),
        &mkt_no_div,
        VolStickyRule::StickyStrike,
        LocalVolConfig::default(),
    )
    .unwrap();
    let mut quotes_no_div = Vec::new();
    for &t in &[0.25, 0.5, 1.0] {
        let ttm = TimeToMaturity::new(t).unwrap();
        let mat = PositiveF64::new(t, "quote_maturity").unwrap();
        for &k_raw in &[80.0, 90.0, 100.0, 110.0, 120.0] {
            let strike = Strike::new(k_raw).unwrap();
            let iv = lv_no_div.market_implied_vol(strike, ttm).unwrap();
            quotes_no_div.push(VolQuote::new(strike, mat, iv));
        }
    }
    let (cal_no_div, rep_no_div) =
        ImpliedVolSurface::calibrate_from_quotes(&quotes_no_div, &mkt_no_div).unwrap();
    assert!(
        rep_no_div.rmse_vol < 5e-4,
        "zero-div calibration RMSE too high: {} (max {})",
        rep_no_div.rmse_vol,
        rep_no_div.max_abs_error_vol
    );
    assert!(rep_no_div.arbitrage.is_arbitrage_free());
    assert!(cal_no_div.base_atm_vol().value() > 0.15);

    // 2) Discrete cash dividend market (reference market)
    let mkt_div = reference_market().unwrap();
    let lv_div = LocalVolSurface::from_market(
        true_iv,
        &mkt_div,
        VolStickyRule::StickyStrike,
        LocalVolConfig::default(),
    )
    .unwrap();
    let mut quotes_div = Vec::new();
    for &t in &[0.25, 0.5, 1.0] {
        let ttm = TimeToMaturity::new(t).unwrap();
        let mat = PositiveF64::new(t, "quote_maturity").unwrap();
        for &k_raw in &[80.0, 90.0, 100.0, 110.0, 120.0] {
            let strike = Strike::new(k_raw).unwrap();
            let iv = lv_div.market_implied_vol(strike, ttm).unwrap();
            quotes_div.push(VolQuote::new(strike, mat, iv));
        }
    }
    let (_cal_div, rep_div) =
        ImpliedVolSurface::calibrate_from_quotes(&quotes_div, &mkt_div).unwrap();
    assert!(
        rep_div.rmse_vol < 5e-4,
        "dividend calibration RMSE too high: {} (max {})",
        rep_div.rmse_vol,
        rep_div.max_abs_error_vol
    );
}

#[test]
fn dupire_roundtrip_zero_dividends_with_term_structure() {
    let iv = ImpliedVolSurface::reference_equity_smile(Volatility::new(0.20).unwrap()).unwrap();
    let mkt = MarketData {
        spot: Spot::new(100.0).unwrap(),
        discount_curve: YieldCurve::from_zero_rates(&[
            (0.25, 0.025),
            (0.5, 0.03),
            (1.0, 0.035),
            (2.0, 0.038),
        ])
        .unwrap(),
        borrow_curve: YieldCurve::flat(Rate::new(0.005).unwrap()),
        dividends: DividendSchedule::empty(),
        flat_vol: Volatility::new(0.20).unwrap(),
        vol_surface: Some(iv.clone()),
    };
    let lv = LocalVolSurface::from_market(
        iv,
        &mkt,
        VolStickyRule::StickyLocalVol,
        LocalVolConfig::default(),
    )
    .unwrap();
    let cfg = PdeConfig::accurate().with_sticky_rule(VolStickyRule::StickyLocalVol);

    let mut max_err_bps = 0.0_f64;
    for &t in &[0.25, 0.5, 1.0, 1.5] {
        let ttm = TimeToMaturity::new(t).unwrap();
        let fwd = PositiveF64::new(mkt.forward_price(ttm), "forward").unwrap();
        let df = mkt.discount_curve.discount_factor(ttm);
        for &k in &[80.0, 90.0, 100.0, 110.0, 120.0] {
            let strike = Strike::new(k).unwrap();
            let ot = if k < fwd.value() {
                OptionType::Put
            } else {
                OptionType::Call
            };
            let target_iv = lv.market_implied_vol(strike, ttm).unwrap().value();
            let inst = Instrument::Vanilla {
                option_type: ot,
                strike,
                maturity: ttm,
            };
            let pde_px =
                NonNegativeF64::new(price_instrument_pde(&inst, &mkt, cfg).unwrap().pv, "pde_px")
                    .unwrap();
            let got_iv = black76_implied_vol(ot, fwd, strike, ttm, df, pde_px)
                .unwrap()
                .value();
            let err_bps = (got_iv - target_iv).abs() * 1e4;
            if err_bps > max_err_bps {
                max_err_bps = err_bps;
            }
            assert!(
                err_bps < 20.0,
                "Dupire zero-div roundtrip mismatch ({ot:?} K={k}, T={t}): got {:.2}%, target {:.2}% ({err_bps:.2} bps)",
                got_iv * 100.0,
                target_iv * 100.0
            );
        }
    }
    let diag = lv.diagnose(
        PositiveAxis::new(50.0, 180.0, 60).unwrap(),
        PositiveAxis::new(0.01, 1.5, 40).unwrap(),
    );
    assert!(diag.min_butterfly_denom > 0.0);
    assert!(max_err_bps < 20.0);
}

#[test]
fn dupire_roundtrip_discrete_cash_dividends_pure_spot() {
    let mkt = reference_local_vol_market().unwrap();
    let iv = mkt.vol_surface.clone().unwrap();
    let lv = LocalVolSurface::from_market(
        iv,
        &mkt,
        VolStickyRule::StickyLocalVol,
        LocalVolConfig::default(),
    )
    .unwrap();
    let cfg = PdeConfig::accurate().with_sticky_rule(VolStickyRule::StickyLocalVol);

    for &t in &[0.20, 0.50, 1.00] {
        let ttm = TimeToMaturity::new(t).unwrap();
        let fwd = PositiveF64::new(mkt.forward_price(ttm), "forward").unwrap();
        let df = mkt.discount_curve.discount_factor(ttm);
        for &k in &[85.0, 95.0, 100.0, 110.0, 120.0] {
            let strike = Strike::new(k).unwrap();
            let ot = if k < fwd.value() {
                OptionType::Put
            } else {
                OptionType::Call
            };
            let target_iv = lv.market_implied_vol(strike, ttm).unwrap().value();
            let inst = Instrument::Vanilla {
                option_type: ot,
                strike,
                maturity: ttm,
            };
            let pde_px =
                NonNegativeF64::new(price_instrument_pde(&inst, &mkt, cfg).unwrap().pv, "pde_px")
                    .unwrap();
            let got_iv = black76_implied_vol(ot, fwd, strike, ttm, df, pde_px)
                .unwrap()
                .value();
            let err_bps = (got_iv - target_iv).abs() * 1e4;
            assert!(
                err_bps < 25.0,
                "Dupire dividend roundtrip mismatch ({ot:?} K={k}, T={t}): got {:.2}%, target {:.2}% ({err_bps:.2} bps)",
                got_iv * 100.0,
                target_iv * 100.0
            );
        }
    }
}

fn sticky_test_market(gamma: f64) -> MarketData {
    let params = SsviParams::new(-0.65, 0.80, gamma).unwrap();
    let iv = ImpliedVolSurface::new(
        AtmVarianceCurve::flat(Volatility::new(0.20).unwrap()),
        params,
    );
    MarketData {
        spot: Spot::new(100.0).unwrap(),
        discount_curve: YieldCurve::flat(Rate::new(0.03).unwrap()),
        borrow_curve: YieldCurve::flat(Rate::ZERO),
        dividends: DividendSchedule::empty(),
        flat_vol: Volatility::new(0.20).unwrap(),
        vol_surface: Some(iv),
    }
}

#[test]
fn sticky_rule_delta_ordering_matches_smile_theory() {
    let mkt = sticky_test_market(0.50);
    let call = Instrument::Vanilla {
        option_type: OptionType::Call,
        strike: Strike::new(100.0).unwrap(),
        maturity: TimeToMaturity::new(1.0).unwrap(),
    };

    let cfg_lv = PdeConfig::accurate().with_sticky_rule(VolStickyRule::StickyLocalVol);
    let cfg_ss = PdeConfig::accurate().with_sticky_rule(VolStickyRule::StickyStrike);
    let cfg_sd = PdeConfig::accurate().with_sticky_rule(VolStickyRule::StickyDelta);

    let g_lv = price_instrument_pde(&call, &mkt, cfg_lv).unwrap();
    let g_ss = price_instrument_pde(&call, &mkt, cfg_ss).unwrap();
    let g_sd = price_instrument_pde(&call, &mkt, cfg_sd).unwrap();

    // All three rules agree on PV at S_0.
    assert!((g_lv.pv - g_ss.pv).abs() < 1e-9);
    assert!((g_ss.pv - g_sd.pv).abs() < 1e-9);

    // Classic negative equity skew Delta ordering: Delta_LocalVol < Delta_StickyStrike < Delta_StickyDelta.
    assert!(
        g_lv.delta < g_ss.delta && g_ss.delta < g_sd.delta,
        "unexpected Delta ordering: LV={}, SS={}, SD={}",
        g_lv.delta,
        g_ss.delta,
        g_sd.delta
    );

    // Verify StickyStrike and StickyDelta Deltas against exact BS and smile-adjusted formulas.
    let smooth_mkt = sticky_test_market(0.35);
    let smooth_iv = smooth_mkt.vol_surface.as_ref().unwrap();
    let gs_ss = price_instrument_pde(&call, &smooth_mkt, cfg_ss).unwrap();
    let gs_sd = price_instrument_pde(&call, &smooth_mkt, cfg_sd).unwrap();

    let ttm = TimeToMaturity::new(1.0).unwrap();
    let fwd = mkt.forward_price(ttm);
    let y0 = (100.0 / fwd).ln();
    let iv_k = smooth_iv.implied_vol_at_moneyness(y0, ttm);
    let bs_mkt = MarketData {
        vol_surface: None,
        flat_vol: Volatility::new(iv_k).unwrap(),
        ..mkt
    };
    let g_bs = price_instrument_pde(&call, &bs_mkt, PdeConfig::accurate()).unwrap();
    assert!(
        (gs_ss.delta - g_bs.delta).abs() < 2e-3,
        "StickyStrike Delta mismatch (gamma=0.35): SS={:.6}, BS={:.6}",
        gs_ss.delta,
        g_bs.delta
    );

    let hy = 1e-4;
    let div_dy = (smooth_iv.implied_vol_at_moneyness(y0 + hy, ttm)
        - smooth_iv.implied_vol_at_moneyness(y0 - hy, ttm))
        / (2.0 * hy);
    let expected_sd_delta = g_bs.delta + g_bs.vega * (-div_dy / 100.0);
    assert!(
        (gs_sd.delta - expected_sd_delta).abs() < 2e-3,
        "StickyDelta Delta mismatch (gamma=0.35): SD={:.6}, EXP={:.6}",
        gs_sd.delta,
        expected_sd_delta
    );
}

#[test]
fn sticky_rule_surfaces_match_direct_portfolio_evaluation() {
    let mkt = sticky_test_market(0.50);
    let call = Instrument::Vanilla {
        option_type: OptionType::Call,
        strike: Strike::new(100.0).unwrap(),
        maturity: TimeToMaturity::new(1.0).unwrap(),
    };
    let mut pf = crate::instrument::Portfolio::new();
    pf.add_position(call, 1.0).unwrap();

    let axes_vol = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(85.0, 115.0, 7).unwrap(),
        vol: PositiveAxis::new(0.15, 0.25, 3).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };
    let axes_time = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(85.0, 115.0, 7).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.4, 5).unwrap(),
        vol: mkt.flat_vol,
    };

    for rule in VolStickyRule::ALL {
        let cfg = PdeConfig::interactive().with_sticky_rule(rule);
        for metric in [
            RiskMetric::Pv,
            RiskMetric::Delta,
            RiskMetric::Gamma,
            RiskMetric::Vega,
            RiskMetric::Vanna,
        ] {
            let test_cfg = if metric == RiskMetric::Vanna && rule != VolStickyRule::StickyLocalVol {
                cfg.with_local_vol_config(
                    LocalVolConfig::default()
                        .with_sticky_anchor_count(25)
                        .unwrap(),
                )
            } else {
                cfg
            };
            let s_vol = evaluate_pde_surface(&pf, &mkt, &axes_vol, metric, test_cfg).unwrap();
            let s_time = evaluate_pde_surface(&pf, &mkt, &axes_time, metric, test_cfg).unwrap();
            assert!(s_vol.values.iter().all(|v| v.is_finite()));
            assert!(s_time.values.iter().all(|v| v.is_finite()));

            let direct = price_portfolio_pde(&pf, &mkt, TimeAdvance::ZERO, cfg)
                .unwrap()
                .metric(metric);
            let got_vol = f64::from(s_vol.get(3, 1).unwrap());
            let got_time = f64::from(s_time.get(3, 0).unwrap());
            let tol = 0.03 * direct.abs().max(1.0);
            assert!(
                (got_vol - direct).abs() < tol,
                "SpotVsVol mismatch ({rule:?} {metric:?}): got {got_vol}, direct {direct}"
            );
            assert!(
                (got_time - direct).abs() < tol,
                "SpotVsTime mismatch ({rule:?} {metric:?}): got {got_time}, direct {direct}"
            );
        }
    }
}

#[test]
fn exotic_issuer_portfolio_under_dupire_local_vol_hedges_and_evaluates_all_metrics() {
    let mkt = reference_local_vol_market().unwrap();
    let cfg = PdeConfig::interactive().with_sticky_rule(VolStickyRule::StickyStrike);
    let pf = reference_exotic_issuer_portfolio(&mkt, cfg).unwrap();

    let g0 = price_portfolio_pde(&pf, &mkt, TimeAdvance::ZERO, cfg).unwrap();
    assert!(g0.pv.abs() < 1e-8, "expected zero PV, got {}", g0.pv);
    assert!(
        g0.delta.abs() < 1e-8,
        "expected zero Delta, got {}",
        g0.delta
    );
    assert!(g0.vega.abs() < 1e-8, "expected zero Vega, got {}", g0.vega);

    let axes_vol = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(75.0, 125.0, 9).unwrap(),
        vol: PositiveAxis::new(0.12, 0.35, 5).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };
    let axes_time = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(75.0, 125.0, 9).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.6, 5).unwrap(),
        vol: mkt.flat_vol,
    };

    for metric in RiskMetric::ALL {
        let sv = evaluate_pde_surface(&pf, &mkt, &axes_vol, metric, cfg).unwrap();
        let st = evaluate_pde_surface(&pf, &mkt, &axes_time, metric, cfg).unwrap();
        assert!(
            sv.values.iter().all(|v| v.is_finite()),
            "non-finite SpotVsVol cell for {metric:?}"
        );
        assert!(
            st.values.iter().all(|v| v.is_finite()),
            "non-finite SpotVsTime cell for {metric:?}"
        );
    }
}

#[test]
fn local_vol_time_slice_diffusion_and_sticky_strike_offset_match_direct_formula() {
    let mkt = reference_local_vol_market().unwrap();
    let iv = mkt.vol_surface.clone().unwrap();
    let cfg = LocalVolConfig::DEFAULT;
    let spots = [0.5, 2.0, 4.5, 6.0, 10.0, 75.0, 100.0, 125.0, 180.0];
    let times = [0.01, 0.25, 0.5, 1.0];

    for rule in VolStickyRule::ALL {
        let base_lv = LocalVolSurface::from_market(iv.clone(), &mkt, rule, cfg).unwrap();
        let reanchored = base_lv.reanchor(Spot::new(112.5).unwrap()).unwrap();

        for lv in [&base_lv, &reanchored] {
            for &t in &times {
                let slice = lv.time_slice(t);
                let t_eff = t.max(cfg.min_time());
                let g_t = lv.pure_growth(t_eff);
                let d_pv = lv.pure_div_pv(t_eff);
                let f_x = ((lv.scenario_spot().value() - lv.d_pv_0()) * g_t).max(1e-12);
                let f_x_ref = ((lv.ref_spot().value() - lv.d_pv_0()) * g_t).max(1e-12);
                let atm = iv.atm_curve();
                let params = iv.params();
                let theta = atm.total_variance_raw(t_eff).max(1e-12);
                let theta_prime = atm.forward_variance_raw(t_eff);
                let phi = params.phi(theta);
                let lambda = (1.0 - params.gamma()) / (1.0 + theta);

                for &s in &spots {
                    let sig = slice.local_vol_at_spot(s);
                    let mut diag = LocalVolDiagnostics {
                        min_local_vol: f64::INFINITY,
                        max_local_vol: f64::NEG_INFINITY,
                        min_butterfly_denom: f64::INFINITY,
                        min_calendar_dw_dt: f64::INFINITY,
                        floor_clamps: 0,
                        cap_clamps: 0,
                        denom_regularizations: 0,
                        calendar_clamps: 0,
                    };
                    let sig_diag = slice.local_vol_at_spot_with_diag(s, &mut diag);
                    assert!(
                        (sig - sig_diag).abs() <= 1e-14,
                        "diag mismatch for {rule:?} t={t} s={s}: {sig} vs {sig_diag}"
                    );

                    let diff = slice.diffusion_coeff_at_spot(s);
                    let expected_diff = 0.5 * sig * sig * s * s;
                    let tol = 1e-12 * expected_diff.abs().max(1.0);
                    assert!(
                        (diff - expected_diff).abs() <= tol,
                        "diffusion mismatch for {rule:?} t={t} s={s}: {diff} vs {expected_diff}"
                    );

                    // Cross-check StickyStrike against direct `(x / f_x_ref).ln()` computation.
                    if rule == VolStickyRule::StickyStrike {
                        let x = s - d_pv;
                        let expected_sig = if x <= 0.0 || s <= 0.0 {
                            0.0
                        } else {
                            let y_dupire = (x / f_x).ln().clamp(-cfg.y_clamp(), cfg.y_clamp());
                            let y_ssvi = (x / f_x_ref).ln().clamp(-cfg.y_clamp(), cfg.y_clamp());
                            let jet = eval_ssvi_jet_from_slice(
                                y_ssvi,
                                theta,
                                theta_prime,
                                phi,
                                params.rho(),
                                lambda,
                            );
                            let g = ImpliedVolSurface::butterfly_denom(y_dupire, jet);
                            let pure_vol = (jet.dw_dt.max(0.0) / g.max(cfg.denom_floor()))
                                .sqrt()
                                .clamp(cfg.min_local_vol(), cfg.max_local_vol());
                            if d_pv == 0.0 {
                                pure_vol
                            } else {
                                pure_vol * (x / s)
                            }
                        };
                        let vtol = 1e-12 * expected_sig.abs().max(1.0);
                        assert!(
                            (sig - expected_sig).abs() <= vtol,
                            "StickyStrike mismatch t={t} s={s}: {sig} vs {expected_sig}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn frozen_local_vol_geom_matches_time_slice_diffusion_across_vol_shifts_and_rules() {
    let mkt = reference_local_vol_market().unwrap();
    let eq_iv = mkt.vol_surface.clone().unwrap();
    let flat_iv = ImpliedVolSurface::new(eq_iv.atm_curve().clone(), SsviParams::flat());
    let cfg = LocalVolConfig::DEFAULT;
    let nodes = [
        0.0, 0.5, 2.0, 4.5, 6.0, 10.0, 75.0, 100.0, 125.0, 180.0, 300.0,
    ];
    let step_mid_times = [0.005, 0.15, 0.45, 0.95];
    let target_vols = [0.10, 0.20, 0.40];
    let n_int = nodes.len() - 2;
    let mut out_a = vec![0.0; n_int];

    for iv in [&eq_iv, &flat_iv] {
        for rule in VolStickyRule::ALL {
            let base_lv = LocalVolSurface::from_market(iv.clone(), &mkt, rule, cfg).unwrap();
            let reanchored = base_lv.reanchor(Spot::new(112.5).unwrap()).unwrap();

            for lv in [&base_lv, &reanchored] {
                let geom = lv.build_frozen_geom(&nodes, &step_mid_times);
                for &sigma in &target_vols {
                    let delta = sigma - lv.iv_surface().base_atm_vol_raw();
                    let iv_shifted = lv.iv_surface().with_parallel_vol_shift_floored(delta, 1e-3);
                    let shifted_lv = lv.shift_parallel_to_vol(sigma, 1e-3);

                    for (si, &t_mid) in step_mid_times.iter().enumerate() {
                        geom.eval_step_diffusion_coeffs(si, &iv_shifted, &mut out_a);
                        let slice = shifted_lv.time_slice(t_mid);
                        for j in 0..n_int {
                            let s = nodes[j + 1];
                            let expected = slice.diffusion_coeff_at_spot(s);
                            let tol = 1e-12 * expected.abs().max(1.0);
                            assert!(
                                (out_a[j] - expected).abs() <= tol,
                                "geom mismatch rule={rule:?} eta={} sigma={sigma} t={t_mid} s={s}: {} vs {expected}",
                                iv.params().eta(),
                                out_a[j]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn shared_anchor_geom_matches_time_slice_diffusion_for_all_sticky_rules() {
    let mkt = reference_local_vol_market().unwrap();
    let eq_iv = mkt.vol_surface.clone().unwrap();
    let flat_iv = ImpliedVolSurface::new(eq_iv.atm_curve().clone(), SsviParams::flat());
    let cfg = LocalVolConfig::DEFAULT;
    let nodes = [
        0.0, 0.5, 2.0, 4.5, 6.0, 10.0, 75.0, 100.0, 125.0, 180.0, 300.0,
    ];
    let step_mid_times = [0.005, 0.15, 0.45, 0.95];
    let target_vols = [0.10, 0.20, 0.40];
    let anchor_spots = [85.0, 100.0, 112.5];
    let n_int = nodes.len() - 2;
    let mut out_direct = vec![0.0; n_int];
    let mut out_mat = vec![0.0; n_int];

    for iv in [&eq_iv, &flat_iv] {
        for rule in VolStickyRule::ALL {
            let base_lv = LocalVolSurface::from_market(iv.clone(), &mkt, rule, cfg).unwrap();
            let shared = base_lv.build_shared_anchor_geom(&nodes, &step_mid_times);

            for &anchor_spot in &anchor_spots {
                let reanchored = base_lv.reanchor(Spot::new(anchor_spot).unwrap()).unwrap();
                let y_dup = shared.materialize_anchor_y_dupire(reanchored.scenario_spot().value());

                for &sigma in &target_vols {
                    let delta = sigma - base_lv.iv_surface().base_atm_vol_raw();
                    let iv_shifted = base_lv
                        .iv_surface()
                        .with_parallel_vol_shift_floored(delta, 1e-3);
                    let shifted_lv = reanchored.shift_parallel_to_vol(sigma, 1e-3);

                    for (si, &t_mid) in step_mid_times.iter().enumerate() {
                        shared.eval_step_diffusion_coeffs_for_anchor(
                            si,
                            reanchored.scenario_spot().value(),
                            &iv_shifted,
                            &mut out_direct,
                        );
                        shared.eval_step_diffusion_coeffs_with_y_dupire(
                            si,
                            &y_dup,
                            &iv_shifted,
                            &mut out_mat,
                        );
                        let slice = shifted_lv.time_slice(t_mid);
                        for j in 0..n_int {
                            let s = nodes[j + 1];
                            let expected = slice.diffusion_coeff_at_spot(s);
                            let tol = 1e-12 * expected.abs().max(1.0);
                            assert!(
                                (out_direct[j] - expected).abs() <= tol,
                                "shared direct mismatch rule={rule:?} eta={} a={anchor_spot} sigma={sigma} t={t_mid} s={s}: {} vs {expected}",
                                iv.params().eta(),
                                out_direct[j]
                            );
                            assert!(
                                (out_mat[j] - expected).abs() <= tol,
                                "shared mat mismatch rule={rule:?} eta={} a={anchor_spot} sigma={sigma} t={t_mid} s={s}: {} vs {expected}",
                                iv.params().eta(),
                                out_mat[j]
                            );
                        }
                    }
                }
            }
        }
    }
}

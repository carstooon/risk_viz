//! M1 numerical verification report: prints reference-portfolio Greeks, Spot-sweep drift,
//! Time-Travel pin-risk / ex-dividend behavior, and 100x100 surface evaluation timings.

use std::time::Instant;

use risk_core::{
    AxisSpec, DomainError, RiskMetric, Spot, SurfaceAxes, TimeToMaturity,
    evaluate_analytic_surface, price_portfolio, price_portfolio_at_market,
    reference_issuer_portfolio, reference_market,
};

fn main() -> Result<(), DomainError> {
    let market = reference_market()?;
    let portfolio = reference_issuer_portfolio(&market)?;

    println!("=== M1 Verification Report: Stylized Issuer Reference Portfolio ===");
    println!(
        "Market: S0 = {:.1}, Vol = {:.1}%, Curve = 2.5%..3.8%, q = 0.5%, Divs = [2.0@0.25y, 2.0@0.75y]",
        market.spot.value(),
        market.flat_vol.value() * 100.0
    );
    println!(
        "Legs: {} option legs, underlying hedge = {:+.4} shares, cash offset = {:+.4}\n",
        portfolio.len(),
        portfolio.underlying_shares(),
        portfolio.cash()
    );

    let g0 = price_portfolio_at_market(&portfolio, &market);
    println!("Initial Neutrality Check at (S0=100, Vol=20%, t=0):");
    println!(
        "  PV={:+.2e}  Delta={:+.2e}  Gamma={:+.4}  Vega={:+.2e}  Vanna={:+.4}  Volga={:+.4}  Charm={:+.4}  Theta={:+.4}\n",
        g0.pv, g0.delta, g0.gamma, g0.vega, g0.vanna, g0.volga, g0.charm, g0.theta
    );

    println!("--- Spot Sweep at t=0 (drift out of neutrality & K=95 Digital Put cliff) ---");
    println!(
        "{:>6} | {:>9} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Spot", "PnL", "Delta", "Gamma", "Vega", "Vanna", "Charm", "Theta"
    );
    println!("{}", "-".repeat(86));
    for s in [80.0, 88.0, 92.0, 95.0, 97.5, 100.0, 105.0, 110.0, 120.0] {
        let mut m = market.clone();
        m.spot = Spot::new(s)?;
        let g = price_portfolio_at_market(&portfolio, &m);
        println!(
            "{s:6.1} | {:+9.3} | {:+8.4} | {:+9.5} | {:+9.3} | {:+9.4} | {:+9.4} | {:+9.3}",
            g.pv, g.delta, g.gamma, g.vega, g.vanna, g.charm, g.theta
        );
    }

    println!(
        "\n--- Time-Travel at Spot = 96.0 (crossing ex-div t=0.25 & Digital expiry t=0.50) ---"
    );
    println!(
        "{:>6} | {:>9} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9}",
        "dt(yr)", "PnL", "Delta", "Gamma", "Vanna", "Charm", "Theta"
    );
    println!("{}", "-".repeat(74));
    let mut m_pin = market.clone();
    m_pin.spot = Spot::new(96.0)?;
    for dt in [0.0, 0.24, 0.26, 0.40, 0.48, 0.495, 0.51] {
        let g = price_portfolio(&portfolio, &m_pin, TimeToMaturity::new(dt)?);
        println!(
            "{dt:6.3} | {:+9.3} | {:+8.4} | {:+9.5} | {:+9.4} | {:+9.4} | {:+9.3}",
            g.pv, g.delta, g.gamma, g.vanna, g.charm, g.theta
        );
    }

    println!("\n--- 100x100 RiskSurface Evaluation Summary ---");
    let spot_vs_vol = SurfaceAxes::SpotVsVol {
        spot: AxisSpec::positive(70.0, 130.0, 100)?,
        vol: AxisSpec::positive(0.08, 0.45, 100)?,
        time_advance: TimeToMaturity::ZERO,
    };
    for metric in [
        RiskMetric::Pv,
        RiskMetric::Delta,
        RiskMetric::Gamma,
        RiskMetric::Vanna,
    ] {
        let t0 = Instant::now();
        let surf = evaluate_analytic_surface(&portfolio, &market, &spot_vs_vol, metric);
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        println!(
            "  Spot x Vol [{:<5}]: 100x100 min={:+10.3}, max={:+10.3}, time={:7.1} us",
            metric.label(),
            surf.min_value,
            surf.max_value,
            elapsed_us
        );
    }

    Ok(())
}

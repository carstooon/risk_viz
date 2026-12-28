#![allow(clippy::unwrap_used)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use risk_core::{
    AnalyticKind, NonNegativeAxis, PortfolioSoA, PositiveAxis, RiskMetric, Strike, SurfaceAxes,
    TimeAdvance, TimeToMaturity, evaluate_analytic_surface, price_portfolio_at_market,
    reference_issuer_portfolio, reference_market,
};

fn build_50_leg_portfolio() -> PortfolioSoA {
    let mut pf = PortfolioSoA::with_capacity(50);
    let kinds = [
        AnalyticKind::VanillaCall,
        AnalyticKind::VanillaPut,
        AnalyticKind::DigitalCall,
        AnalyticKind::DigitalPut,
    ];
    for i in 0..50 {
        let kind = kinds[i % kinds.len()];
        let strike = Strike::new(75.0 + (i as f64) * 1.0).unwrap();
        let maturity = TimeToMaturity::new(0.25 + (i % 10) as f64 * 0.15).unwrap();
        let qty = if i % 2 == 0 { -5.0 } else { 4.5 };
        pf.add_option(kind, strike, maturity, qty).unwrap();
    }
    pf
}

fn bench_analytic_evaluation(c: &mut Criterion) {
    let market = reference_market().unwrap();
    let ref_portfolio = reference_issuer_portfolio(&market).unwrap();
    let large_portfolio = build_50_leg_portfolio();

    c.bench_function("single_point_50_legs", |b| {
        b.iter(|| price_portfolio_at_market(black_box(&large_portfolio), black_box(&market)));
    });

    let spot_vs_vol = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(60.0, 140.0, 100).unwrap(),
        vol: PositiveAxis::new(0.08, 0.50, 100).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };

    c.bench_function("surface_100x100_reference_portfolio", |b| {
        b.iter(|| {
            evaluate_analytic_surface(
                black_box(&ref_portfolio),
                black_box(&market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Gamma),
            )
        });
    });

    c.bench_function("surface_100x100_50_legs", |b| {
        b.iter(|| {
            evaluate_analytic_surface(
                black_box(&large_portfolio),
                black_box(&market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Vanna),
            )
        });
    });

    let spot_vs_time = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(60.0, 140.0, 100).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.95, 100).unwrap(),
        vol: market.flat_vol,
    };

    c.bench_function("surface_100x100_spot_vs_time_reference", |b| {
        b.iter(|| {
            evaluate_analytic_surface(
                black_box(&ref_portfolio),
                black_box(&market),
                black_box(&spot_vs_time),
                black_box(RiskMetric::Charm),
            )
        });
    });
}

#[cfg(unix)]
fn criterion_config() -> Criterion {
    use pprof::criterion::{Output, PProfProfiler};
    Criterion::default().with_profiler(PProfProfiler::new(997, Output::Flamegraph(None)))
}

#[cfg(not(unix))]
fn criterion_config() -> Criterion {
    Criterion::default()
}

criterion_group! {
    name = benches;
    config = criterion_config();
    targets = bench_analytic_evaluation
}
criterion_main!(benches);

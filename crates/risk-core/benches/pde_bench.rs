#![allow(clippy::unwrap_used)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use risk_core::{
    NonNegativeAxis, PdeConfig, PositiveAxis, RiskMetric, SurfaceAxes, TimeAdvance,
    evaluate_pde_surface, price_portfolio_pde_at_market, reference_exotic_issuer_portfolio,
    reference_market,
};

fn bench_pde_evaluation(c: &mut Criterion) {
    let market = reference_market().unwrap();
    let interactive = PdeConfig::interactive();
    let accurate = PdeConfig::accurate();
    let pf = reference_exotic_issuer_portfolio(&market, interactive).unwrap();

    c.bench_function("pde_single_point_exotic_interactive", |b| {
        b.iter(|| {
            price_portfolio_pde_at_market(
                black_box(&pf),
                black_box(&market),
                black_box(interactive),
            )
            .unwrap()
        });
    });

    c.bench_function("pde_single_point_exotic_accurate", |b| {
        b.iter(|| {
            price_portfolio_pde_at_market(black_box(&pf), black_box(&market), black_box(accurate))
                .unwrap()
        });
    });

    let spot_vs_time = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(70.0, 130.0, 100).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.95, 100).unwrap(),
        vol: market.flat_vol,
    };

    c.bench_function("pde_surface_100x100_spot_vs_time_gamma", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&pf),
                black_box(&market),
                black_box(&spot_vs_time),
                black_box(RiskMetric::Gamma),
                black_box(interactive),
            )
            .unwrap()
        });
    });

    c.bench_function("pde_surface_100x100_spot_vs_time_vanna", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&pf),
                black_box(&market),
                black_box(&spot_vs_time),
                black_box(RiskMetric::Vanna),
                black_box(interactive),
            )
            .unwrap()
        });
    });

    let spot_vs_vol = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(70.0, 130.0, 100).unwrap(),
        vol: PositiveAxis::new(0.08, 0.45, 100).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };

    c.bench_function("pde_surface_100x100_spot_vs_vol_gamma", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&pf),
                black_box(&market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Gamma),
                black_box(interactive),
            )
            .unwrap()
        });
    });

    c.bench_function("pde_surface_100x100_spot_vs_vol_vanna", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&pf),
                black_box(&market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Vanna),
                black_box(interactive),
            )
            .unwrap()
        });
    });
}

criterion_group!(benches, bench_pde_evaluation);
criterion_main!(benches);

#![allow(clippy::unwrap_used)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use risk_core::{
    LocalVolConfig, LocalVolSurface, NonNegativeAxis, PdeConfig, PositiveAxis, RiskMetric,
    SurfaceAxes, TimeAdvance, VolStickyRule, evaluate_local_vol_surface, evaluate_pde_surface,
    price_portfolio_pde_at_market, reference_exotic_issuer_portfolio, reference_local_vol_market,
    reference_market,
};

fn bench_pde_flat_vol(c: &mut Criterion) {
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

fn bench_pde_local_vol(c: &mut Criterion) {
    let interactive = PdeConfig::interactive();
    let lv_market = reference_local_vol_market().unwrap();
    let cfg_lv = interactive.with_sticky_rule(VolStickyRule::StickyLocalVol);
    let cfg_sd = interactive.with_sticky_rule(VolStickyRule::StickyDelta);
    let lv_pf = reference_exotic_issuer_portfolio(&lv_market, cfg_lv).unwrap();

    let spot_vs_time = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(70.0, 130.0, 100).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.95, 100).unwrap(),
        vol: lv_market.flat_vol,
    };
    let spot_vs_vol = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(70.0, 130.0, 100).unwrap(),
        vol: PositiveAxis::new(0.08, 0.45, 100).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };

    c.bench_function("pde_local_vol_single_point_exotic_sticky_local", |b| {
        b.iter(|| {
            price_portfolio_pde_at_market(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(cfg_lv),
            )
            .unwrap()
        });
    });

    c.bench_function("pde_local_vol_single_point_exotic_sticky_delta", |b| {
        b.iter(|| {
            price_portfolio_pde_at_market(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(cfg_sd),
            )
            .unwrap()
        });
    });

    c.bench_function(
        "pde_local_vol_surface_100x100_spot_vs_time_gamma_sticky_local",
        |b| {
            b.iter(|| {
                evaluate_pde_surface(
                    black_box(&lv_pf),
                    black_box(&lv_market),
                    black_box(&spot_vs_time),
                    black_box(RiskMetric::Gamma),
                    black_box(cfg_lv),
                )
                .unwrap()
            });
        },
    );

    c.bench_function(
        "pde_local_vol_surface_100x100_spot_vs_time_gamma_sticky_delta",
        |b| {
            b.iter(|| {
                evaluate_pde_surface(
                    black_box(&lv_pf),
                    black_box(&lv_market),
                    black_box(&spot_vs_time),
                    black_box(RiskMetric::Gamma),
                    black_box(cfg_sd),
                )
                .unwrap()
            });
        },
    );

    c.bench_function(
        "pde_local_vol_surface_100x100_spot_vs_vol_gamma_sticky_local",
        |b| {
            b.iter(|| {
                evaluate_pde_surface(
                    black_box(&lv_pf),
                    black_box(&lv_market),
                    black_box(&spot_vs_vol),
                    black_box(RiskMetric::Gamma),
                    black_box(cfg_lv),
                )
                .unwrap()
            });
        },
    );

    let spot_vs_vol_60 = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(70.0, 130.0, 60).unwrap(),
        vol: PositiveAxis::new(0.08, 0.45, 60).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };
    c.bench_function(
        "pde_local_vol_surface_60x60_spot_vs_vol_gamma_sticky_delta",
        |b| {
            b.iter(|| {
                evaluate_pde_surface(
                    black_box(&lv_pf),
                    black_box(&lv_market),
                    black_box(&spot_vs_vol_60),
                    black_box(RiskMetric::Gamma),
                    black_box(cfg_sd),
                )
                .unwrap()
            });
        },
    );
}

#[allow(clippy::too_many_lines)]
fn bench_pde_local_vol_ui_paths(c: &mut Criterion) {
    let interactive = PdeConfig::interactive();
    let lv_market = reference_local_vol_market().unwrap();
    let cfg_lv = interactive.with_sticky_rule(VolStickyRule::StickyLocalVol);
    let cfg_ss = interactive.with_sticky_rule(VolStickyRule::StickyStrike);
    let lv_pf = reference_exotic_issuer_portfolio(&lv_market, cfg_lv).unwrap();

    let spot_vs_time = SurfaceAxes::SpotVsTime {
        spot: PositiveAxis::new(70.0, 130.0, 100).unwrap(),
        time_advance: NonNegativeAxis::new(0.0, 0.95, 100).unwrap(),
        vol: lv_market.flat_vol,
    };
    let spot_vs_vol = SurfaceAxes::SpotVsVol {
        spot: PositiveAxis::new(70.0, 130.0, 100).unwrap(),
        vol: PositiveAxis::new(0.08, 0.45, 100).unwrap(),
        time_advance: TimeAdvance::ZERO,
    };

    c.bench_function("pde_local_vol_single_point_exotic_sticky_strike", |b| {
        b.iter(|| {
            price_portfolio_pde_at_market(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(cfg_ss),
            )
            .unwrap()
        });
    });

    c.bench_function(
        "pde_local_vol_surface_100x100_spot_vs_time_gamma_sticky_strike",
        |b| {
            b.iter(|| {
                evaluate_pde_surface(
                    black_box(&lv_pf),
                    black_box(&lv_market),
                    black_box(&spot_vs_time),
                    black_box(RiskMetric::Gamma),
                    black_box(cfg_ss),
                )
                .unwrap()
            });
        },
    );

    c.bench_function(
        "pde_local_vol_surface_100x100_spot_vs_time_vanna_sticky_strike",
        |b| {
            b.iter(|| {
                evaluate_pde_surface(
                    black_box(&lv_pf),
                    black_box(&lv_market),
                    black_box(&spot_vs_time),
                    black_box(RiskMetric::Vanna),
                    black_box(cfg_ss),
                )
                .unwrap()
            });
        },
    );

    let lv_surf = LocalVolSurface::from_market(
        lv_market.vol_surface.as_ref().unwrap().clone(),
        &lv_market,
        VolStickyRule::StickyStrike,
        LocalVolConfig::DEFAULT,
    )
    .unwrap();
    let lv_spot_axis = PositiveAxis::new(70.0, 130.0, 100).unwrap();
    let lv_time_axis = PositiveAxis::new(0.05, 1.0, 100).unwrap();
    c.bench_function("local_vol_surface_eval_100x100", |b| {
        b.iter(|| {
            evaluate_local_vol_surface(
                black_box(&lv_surf),
                black_box(lv_spot_axis),
                black_box(lv_time_axis),
            )
        });
    });

    let cfg_sd = interactive.with_sticky_rule(VolStickyRule::StickyDelta);
    let mut group = c.benchmark_group("pde_local_vol_heavy");
    group.sample_size(10);

    group.bench_function("spot_vs_vol_100x100_gamma_sticky_strike", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Gamma),
                black_box(cfg_ss),
            )
            .unwrap()
        });
    });

    group.bench_function("spot_vs_vol_100x100_gamma_sticky_delta", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Gamma),
                black_box(cfg_sd),
            )
            .unwrap()
        });
    });

    group.bench_function("spot_vs_vol_100x100_vanna_sticky_strike", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Vanna),
                black_box(cfg_ss),
            )
            .unwrap()
        });
    });

    group.bench_function("spot_vs_vol_100x100_vanna_sticky_local", |b| {
        b.iter(|| {
            evaluate_pde_surface(
                black_box(&lv_pf),
                black_box(&lv_market),
                black_box(&spot_vs_vol),
                black_box(RiskMetric::Vanna),
                black_box(cfg_lv),
            )
            .unwrap()
        });
    });

    group.finish();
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
    targets = bench_pde_flat_vol, bench_pde_local_vol, bench_pde_local_vol_ui_paths
}
criterion_main!(benches);

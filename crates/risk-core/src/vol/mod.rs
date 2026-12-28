//! Implied volatility surfaces (SSVI), Black-76 inversion, quote calibration, Dupire local
//! volatility extraction with pure-spot discrete dividends, and 3D inspection surface evaluators
//! for Milestone 4 (M4).

pub mod black76;
pub mod calibration;
pub mod implied;
pub mod local_vol;
#[cfg(test)]
mod tests;

use rayon::prelude::*;

use crate::{
    DomainError,
    analytic::reference_market,
    market::MarketData,
    surface::{PositiveAxis, RiskSurface, SurfaceKind, build_custom_surface},
    types::{Strike, TimeToMaturity},
};

pub use black76::{black76_implied_vol, black76_price};
pub use calibration::{CalibrationReport, VolQuote};
pub use implied::{
    AtmVarianceCurve, ImpliedVolSurface, SsviParams, SurfaceArbitrageReport, TotalVarianceJet,
};
pub use local_vol::{LocalVolConfig, LocalVolDiagnostics, LocalVolSurface, VolStickyRule};

/// Returns the canonical M4 reference market equipped with a stylized negative-skew equity SSVI
/// smile anchored at 20% ATM volatility alongside term-structured rates and discrete dividends.
///
/// # Errors
/// Returns [`DomainError`] only if internal constants fail validation (never happens).
pub fn reference_local_vol_market() -> Result<MarketData, DomainError> {
    let mkt = reference_market()?;
    let iv = ImpliedVolSurface::reference_equity_smile(mkt.flat_vol)?;
    Ok(mkt.with_vol_surface(iv))
}

/// Evaluates market-consistent Black-76 implied volatility (in `%`) over `(Strike, Maturity)`
/// for 3D visualization in `risk-viz`.
///
/// # Errors
/// Returns [`DomainError`] if constructing the underlying [`LocalVolSurface`] fails.
pub fn evaluate_implied_vol_surface(
    iv_surface: &ImpliedVolSurface,
    market: &MarketData,
    strike_axis: PositiveAxis,
    maturity_axis: PositiveAxis,
) -> Result<RiskSurface, DomainError> {
    let lv = LocalVolSurface::from_market(
        iv_surface.clone(),
        market,
        VolStickyRule::StickyStrike,
        LocalVolConfig::default(),
    )?;
    let strikes = strike_axis.ticks();
    let maturities = maturity_axis.ticks();
    let nx = strikes.len();
    let ny = maturities.len();

    let mut values = vec![0.0_f32; nx * ny];
    values.par_chunks_mut(nx).enumerate().for_each(|(iy, row)| {
        let t_raw = maturities[iy];
        let ttm = TimeToMaturity::from_validated_raw(t_raw);
        let g_t = lv.pure_growth(t_raw);
        let f_x = (market.spot.value() - lv.d_pv_0()) * g_t;
        for (ix, cell) in row.iter_mut().enumerate() {
            let k_raw = strikes[ix];
            let k = Strike::from_validated_raw(k_raw);
            let iv = lv.market_implied_vol(k, ttm).map_or_else(
                |_| {
                    let y = (k_raw / f_x.max(1e-12)).ln();
                    iv_surface.implied_vol_at_moneyness(y, ttm)
                },
                crate::types::Volatility::value,
            );
            *cell = (iv * 100.0) as f32;
        }
    });

    Ok(build_custom_surface(
        SurfaceKind::ImpliedVol,
        "Strike",
        "Maturity (yr)",
        "Implied Vol (%)",
        &strikes,
        &maturities,
        values,
    ))
}

/// Evaluates Dupire spot local volatility (in `%`) over `(Spot, Time)` for 3D visualization
/// in `risk-viz`.
pub fn evaluate_local_vol_surface(
    lv_surface: &LocalVolSurface,
    spot_axis: PositiveAxis,
    time_axis: PositiveAxis,
) -> RiskSurface {
    let spots = spot_axis.ticks();
    let times = time_axis.ticks();
    let nx = spots.len();
    let ny = times.len();

    let mut values = vec![0.0_f32; nx * ny];
    values.par_chunks_mut(nx).enumerate().for_each(|(iy, row)| {
        let slice = lv_surface.time_slice(times[iy]);
        for (ix, cell) in row.iter_mut().enumerate() {
            *cell = (slice.local_vol_at_spot(spots[ix]) * 100.0) as f32;
        }
    });

    build_custom_surface(
        SurfaceKind::LocalVol,
        "Spot",
        "Time (yr)",
        "Local Vol (%)",
        &spots,
        &times,
        values,
    )
}

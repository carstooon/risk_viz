//! Parallel 2D risk-surface evaluation (`RiskSurface`) for real-time 3D visualization.

use rayon::prelude::*;

use crate::{
    DomainError,
    analytic::{MarketSlice, price_portfolio_slices},
    market::MarketData,
    portfolio::{PortfolioSoA, RiskMetric},
    types::{TimeAdvance, Volatility},
};

/// Internal shared representation for uniform 1D grid axes (`min < max`, `steps >= 2`, finite).
#[derive(Debug, Clone, Copy, PartialEq)]
struct UniformAxis {
    min: f64,
    max: f64,
    steps: usize,
}

impl UniformAxis {
    fn check_order_and_steps(min: f64, max: f64, steps: usize) -> Result<Self, DomainError> {
        if !min.is_finite() {
            return Err(DomainError::NotFinite {
                name: "axis_min",
                value: min,
            });
        }
        if !max.is_finite() {
            return Err(DomainError::NotFinite {
                name: "axis_max",
                value: max,
            });
        }
        if min >= max {
            return Err(DomainError::InvalidGrid {
                reason: "axis min must be strictly less than max",
            });
        }
        if steps < 2 {
            return Err(DomainError::InvalidGrid {
                reason: "axis must have at least 2 grid points",
            });
        }
        Ok(Self { min, max, steps })
    }

    #[inline]
    fn value_at(self, i: usize) -> f64 {
        let frac = i as f64 / (self.steps - 1) as f64;
        self.min + frac * (self.max - self.min)
    }

    fn ticks(self) -> Vec<f64> {
        (0..self.steps).map(|i| self.value_at(i)).collect()
    }
}

/// Validated uniform axis over a strictly positive domain (`0 < min < max`, `steps >= 2`).
///
/// Used for Spot and Volatility scenario axes so zero or negative grid points are impossible
/// at compile time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositiveAxis(UniformAxis);

impl PositiveAxis {
    /// Creates a validated strictly positive uniform axis.
    ///
    /// # Errors
    /// Returns an error if bounds are non-finite, `min <= 0.0`, `min >= max`, or `steps < 2`.
    pub fn new(min: f64, max: f64, steps: usize) -> Result<Self, DomainError> {
        let axis = UniformAxis::check_order_and_steps(min, max, steps)?;
        if axis.min <= 0.0 {
            return Err(DomainError::NotPositive {
                name: "axis_min",
                value: axis.min,
            });
        }
        Ok(Self(axis))
    }

    #[inline]
    pub const fn min(self) -> f64 {
        self.0.min
    }

    #[inline]
    pub const fn max(self) -> f64 {
        self.0.max
    }

    #[inline]
    pub const fn steps(self) -> usize {
        self.0.steps
    }

    /// Evaluates the coordinate at index `i` in `0..steps`.
    #[inline]
    pub fn value_at(self, i: usize) -> f64 {
        self.0.value_at(i)
    }

    /// Materializes all axis coordinates as `f64`.
    pub fn ticks(self) -> Vec<f64> {
        self.0.ticks()
    }
}

/// Validated uniform axis over a non-negative domain (`0 <= min < max`, `steps >= 2`).
///
/// Used for calendar time-advance scenario axes where `t = 0` is a valid starting point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonNegativeAxis(UniformAxis);

impl NonNegativeAxis {
    /// Creates a validated non-negative uniform axis.
    ///
    /// # Errors
    /// Returns an error if bounds are non-finite, `min < 0.0`, `min >= max`, or `steps < 2`.
    pub fn new(min: f64, max: f64, steps: usize) -> Result<Self, DomainError> {
        let axis = UniformAxis::check_order_and_steps(min, max, steps)?;
        if axis.min < 0.0 {
            return Err(DomainError::Negative {
                name: "axis_min",
                value: axis.min,
            });
        }
        Ok(Self(axis))
    }

    #[inline]
    pub const fn min(self) -> f64 {
        self.0.min
    }

    #[inline]
    pub const fn max(self) -> f64 {
        self.0.max
    }

    #[inline]
    pub const fn steps(self) -> usize {
        self.0.steps
    }

    /// Evaluates the coordinate at index `i` in `0..steps`.
    #[inline]
    pub fn value_at(self, i: usize) -> f64 {
        self.0.value_at(i)
    }

    /// Infallibly converts the coordinate at index `i` into a [`TimeAdvance`].
    #[inline]
    pub fn time_advance_at(self, i: usize) -> TimeAdvance {
        TimeAdvance::from_non_negative_raw(self.0.value_at(i))
    }

    /// Materializes all axis coordinates as `f64`.
    pub fn ticks(self) -> Vec<f64> {
        self.0.ticks()
    }
}

/// Supported 2D scenario axes for risk-landscape generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SurfaceAxes {
    /// Spot (`X`) vs. Volatility (`Y`) at a fixed calendar time advance `time_advance`.
    SpotVsVol {
        spot: PositiveAxis,
        vol: PositiveAxis,
        time_advance: TimeAdvance,
    },
    /// Spot (`X`) vs. Time Advance (`Y`, moving valuation date forward by `dt`) at fixed `vol`.
    SpotVsTime {
        spot: PositiveAxis,
        time_advance: NonNegativeAxis,
        vol: Volatility,
    },
}

/// Semantic category of a [`RiskSurface`] heightfield.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceKind {
    /// Portfolio risk metric (`PV`, `Delta`, `Gamma`, `Vega`, `Vanna`, `Volga`, `Charm`, `Theta`).
    RiskMetric(RiskMetric),
    /// Market-consistent Black-76 implied volatility surface (in `%`).
    ImpliedVol,
    /// Dupire spot local volatility surface (in `%`).
    LocalVol,
}

impl SurfaceKind {
    /// Returns `true` for strictly positive volatility inspection surfaces.
    #[inline]
    pub const fn is_volatility_surface(self) -> bool {
        matches!(self, Self::ImpliedVol | Self::LocalVol)
    }
}

/// Rendering-friendly flat 2D heightfield produced by `risk-core` and consumed by `risk-viz`.
///
/// Values are stored in row-major order: `values[iy * nx + ix]` corresponds to
/// `(x_axis[ix], y_axis[iy])`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskSurface {
    pub kind: SurfaceKind,
    pub x_label: &'static str,
    pub y_label: &'static str,
    pub z_label: &'static str,
    pub x_axis: Vec<f32>,
    pub y_axis: Vec<f32>,
    pub values: Vec<f32>,
    pub min_value: f32,
    pub max_value: f32,
}

impl RiskSurface {
    #[inline]
    pub fn nx(&self) -> usize {
        self.x_axis.len()
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.y_axis.len()
    }

    /// Returns the surface value at grid coordinate `(ix, iy)`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, ix: usize, iy: usize) -> Option<f32> {
        let nx = self.nx();
        if ix < nx && iy < self.ny() {
            self.values.get(iy * nx + ix).copied()
        } else {
            None
        }
    }
}

/// Evaluates a 2D [`RiskSurface`] across a [`PortfolioSoA`] in parallel via `rayon`.
pub fn evaluate_analytic_surface(
    portfolio: &PortfolioSoA,
    market: &MarketData,
    axes: &SurfaceAxes,
    metric: RiskMetric,
) -> RiskSurface {
    match *axes {
        SurfaceAxes::SpotVsVol {
            spot,
            vol,
            time_advance,
        } => eval_spot_vs_vol(portfolio, market, spot, vol, time_advance, metric),
        SurfaceAxes::SpotVsTime {
            spot,
            time_advance,
            vol,
        } => eval_spot_vs_time(portfolio, market, spot, time_advance, vol, metric),
    }
}

fn eval_spot_vs_vol(
    portfolio: &PortfolioSoA,
    market: &MarketData,
    spot_axis: PositiveAxis,
    vol_axis: PositiveAxis,
    time_advance: TimeAdvance,
    metric: RiskMetric,
) -> RiskSurface {
    let spots = spot_axis.ticks();
    let vols = vol_axis.ticks();
    let nx = spots.len();
    let ny = vols.len();

    // Pre-shift curves and dividend schedule once before fanning out across threads.
    let shifted_market = market.advance_time(time_advance);
    let time_shift = time_advance.years();

    let mut values = vec![0.0_f32; nx * ny];
    values.par_chunks_mut(nx).enumerate().for_each(|(iy, row)| {
        let sigma = vols[iy];
        for (ix, cell) in row.iter_mut().enumerate() {
            let slice = MarketSlice {
                spot: spots[ix],
                vol: sigma,
                discount_curve: &shifted_market.discount_curve,
                borrow_curve: &shifted_market.borrow_curve,
                dividends: &shifted_market.dividends,
            };
            let g = price_portfolio_slices(portfolio, slice, time_shift);
            *cell = g.metric(metric) as f32;
        }
    });

    build_surface(metric, "Spot", "Volatility", &spots, &vols, values)
}

fn eval_spot_vs_time(
    portfolio: &PortfolioSoA,
    market: &MarketData,
    spot_axis: PositiveAxis,
    time_axis: NonNegativeAxis,
    vol: Volatility,
    metric: RiskMetric,
) -> RiskSurface {
    let spots = spot_axis.ticks();
    let times = time_axis.ticks();
    let nx = spots.len();
    let ny = times.len();
    let sigma = vol.value();

    let mut values = vec![0.0_f32; nx * ny];
    values.par_chunks_mut(nx).enumerate().for_each(|(iy, row)| {
        let dt_advance = time_axis.time_advance_at(iy);
        let dt = dt_advance.years();
        let shifted_discount = market.discount_curve.advance_time(dt_advance);
        let shifted_borrow = market.borrow_curve.advance_time(dt_advance);
        let shifted_divs = market.dividends.advance_time(dt_advance);

        for (ix, cell) in row.iter_mut().enumerate() {
            let slice = MarketSlice {
                spot: spots[ix],
                vol: sigma,
                discount_curve: &shifted_discount,
                borrow_curve: &shifted_borrow,
                dividends: &shifted_divs,
            };
            let g = price_portfolio_slices(portfolio, slice, dt);
            *cell = g.metric(metric) as f32;
        }
    });

    build_surface(metric, "Spot", "Time Advance (yr)", &spots, &times, values)
}

pub(crate) fn build_surface(
    metric: RiskMetric,
    x_label: &'static str,
    y_label: &'static str,
    x_f64: &[f64],
    y_f64: &[f64],
    values: Vec<f32>,
) -> RiskSurface {
    build_custom_surface(
        SurfaceKind::RiskMetric(metric),
        x_label,
        y_label,
        metric.label(),
        x_f64,
        y_f64,
        values,
    )
}

pub(crate) fn build_custom_surface(
    kind: SurfaceKind,
    x_label: &'static str,
    y_label: &'static str,
    z_label: &'static str,
    x_f64: &[f64],
    y_f64: &[f64],
    values: Vec<f32>,
) -> RiskSurface {
    let mut min_value = f32::INFINITY;
    let mut max_value = f32::NEG_INFINITY;
    for &v in &values {
        if v < min_value {
            min_value = v;
        }
        if v > max_value {
            max_value = v;
        }
    }

    RiskSurface {
        kind,
        x_label,
        y_label,
        z_label,
        x_axis: x_f64.iter().map(|&x| x as f32).collect(),
        y_axis: y_f64.iter().map(|&y| y as f32).collect(),
        values,
        min_value,
        max_value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analytic::{price_portfolio, reference_issuer_portfolio, reference_market},
        types::Spot,
    };

    #[test]
    fn spot_vs_vol_surface_matches_direct_portfolio_evaluation() {
        let mkt = reference_market().unwrap();
        let pf = reference_issuer_portfolio(&mkt).unwrap();
        let axes = SurfaceAxes::SpotVsVol {
            spot: PositiveAxis::new(75.0, 125.0, 11).unwrap(),
            vol: PositiveAxis::new(0.10, 0.40, 7).unwrap(),
            time_advance: TimeAdvance::new(0.1).unwrap(),
        };

        let surface = evaluate_analytic_surface(&pf, &mkt, &axes, RiskMetric::Vanna);
        assert_eq!(surface.nx(), 11);
        assert_eq!(surface.ny(), 7);
        assert_eq!(surface.values.len(), 77);

        let mut expected_min = f32::INFINITY;
        let mut expected_max = f32::NEG_INFINITY;
        for iy in 0..surface.ny() {
            for ix in 0..surface.nx() {
                let mut m = mkt.clone();
                m.spot = Spot::new(f64::from(surface.x_axis[ix])).unwrap();
                m.flat_vol = Volatility::new(f64::from(surface.y_axis[iy])).unwrap();
                let direct = price_portfolio(&pf, &m, TimeAdvance::new(0.1).unwrap()).vanna as f32;
                let got = surface.get(ix, iy).unwrap();
                assert!(
                    (got - direct).abs() <= 1e-4 * direct.abs().max(1.0),
                    "mismatch at ({ix}, {iy}): got {got}, direct {direct}"
                );
                expected_min = expected_min.min(got);
                expected_max = expected_max.max(got);
            }
        }
        assert!((surface.min_value - expected_min).abs() < 1e-6);
        assert!((surface.max_value - expected_max).abs() < 1e-6);
    }

    #[test]
    fn spot_vs_time_surface_crosses_ex_dividends_and_expiry_cleanly() {
        let mkt = reference_market().unwrap();
        let pf = reference_issuer_portfolio(&mkt).unwrap();
        // Crosses ex-dividend at t = 0.25, digital expiry at t = 0.50, and second ex-div at 0.75
        let axes = SurfaceAxes::SpotVsTime {
            spot: PositiveAxis::new(70.0, 130.0, 25).unwrap(),
            time_advance: NonNegativeAxis::new(0.0, 0.9, 19).unwrap(),
            vol: mkt.flat_vol,
        };

        for metric in RiskMetric::ALL {
            let surface = evaluate_analytic_surface(&pf, &mkt, &axes, metric);
            assert!(
                surface.values.iter().all(|v| v.is_finite()),
                "non-finite value detected in SpotVsTime surface for {metric:?}"
            );
            assert!(surface.min_value <= surface.max_value);
        }
    }
}

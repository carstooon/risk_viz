//! Non-uniform `sinh`-stretched spatial grids and event-aligned backward time grids
//! with automatic Rannacher damping steps.

use crate::{DomainError, market::CashDividend};

const KNOT_TOL: f64 = 1e-12;

/// Compact 64-byte (one cache line) precomputed stencil data for a single interior node `i = 1..n-1`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct StencilNode {
    pub(crate) d2_m: f64,
    pub(crate) d2_z: f64,
    pub(crate) d2_p: f64,
    pub(crate) s_d1_m: f64,
    pub(crate) s_d1_z: f64,
    pub(crate) s_d1_p: f64,
    pub(crate) s_inv_hp: f64,
    pub(crate) s_inv_hm: f64,
}

/// Precomputed interior PCHIP harmonic-mean weights for a fixed [`SpatialGrid`] node `i = 1..n-1`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PchipWeight {
    pub(crate) inv_hp: f64,
    pub(crate) a1: f64,
    pub(crate) a2: f64,
}

/// Precomputed interpolation metadata for a single node across a discrete dividend jump.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DividendJumpNode {
    pub(crate) interp: QuerySpotInterp,
    pub(crate) knocked_continuous: bool,
}

/// Non-uniform 1D spot grid with precomputed 3-point finite-difference stencil weights.
///
/// Using a `sinh` coordinate transformation concentrates grid resolution around the strike
/// or barrier without wasting nodes in the far tails, achieving second-order accuracy at much
/// smaller node counts than uniform grids.
#[derive(Debug, Clone)]
pub struct SpatialGrid {
    pub(crate) nodes: Vec<f64>,
    pub(crate) cell_left: Vec<f64>,
    pub(crate) cell_right: Vec<f64>,
    // Interior 3-point central weights for first derivative dV/dS
    pub(crate) d1_minus: Vec<f64>,
    pub(crate) d1_zero: Vec<f64>,
    pub(crate) d1_plus: Vec<f64>,
    // Interior 3-point central weights for second derivative d^2V/dS^2
    pub(crate) d2_minus: Vec<f64>,
    pub(crate) d2_zero: Vec<f64>,
    pub(crate) d2_plus: Vec<f64>,
    // Packed 64-byte interior stencil entries (len = num_nodes - 2)
    pub(crate) stencils: Vec<StencilNode>,
    // Precomputed PCHIP weights for interior nodes (len = num_nodes - 2)
    pub(crate) pchip_weights: Vec<PchipWeight>,
    pub(crate) inv_h0: f64,
}

impl SpatialGrid {
    /// Builds a `sinh`-stretched grid over `[s_min, s_max]` clustered around `focus`.
    ///
    /// Endpoints `nodes[0] == s_min` and `nodes[num_nodes - 1] == s_max` are pinned exactly.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidGrid`] if bounds are invalid, `num_nodes < 5`,
    /// or `stretch_factor <= 0.0`.
    #[allow(clippy::too_many_lines)]
    pub fn sinh_stretched(
        s_min: f64,
        s_max: f64,
        focus: f64,
        stretch_factor: f64,
        num_nodes: usize,
    ) -> Result<Self, DomainError> {
        if !s_min.is_finite() || !s_max.is_finite() || !focus.is_finite() {
            return Err(DomainError::InvalidGrid {
                reason: "spatial grid bounds and focus must be finite",
            });
        }
        if s_min < 0.0 || s_min >= s_max {
            return Err(DomainError::InvalidGrid {
                reason: "spatial grid requires 0 <= s_min < s_max",
            });
        }
        if !stretch_factor.is_finite() || stretch_factor <= 0.0 {
            return Err(DomainError::InvalidGrid {
                reason: "stretch_factor must be strictly positive and finite",
            });
        }
        if num_nodes < 5 {
            return Err(DomainError::InvalidGrid {
                reason: "spatial grid requires at least 5 nodes",
            });
        }

        let focus = focus.clamp(s_min, s_max);
        let c = (stretch_factor * (s_max - s_min)).max(1e-6);
        let xi_min = ((s_min - focus) / c).asinh();
        let xi_max = ((s_max - focus) / c).asinh();

        let mut nodes = Vec::with_capacity(num_nodes);
        let denom = (num_nodes - 1) as f64;
        for i in 0..num_nodes {
            if i == 0 {
                nodes.push(s_min);
            } else if i == num_nodes - 1 {
                nodes.push(s_max);
            } else {
                let frac = (i as f64) / denom;
                let xi = xi_min + frac * (xi_max - xi_min);
                nodes.push(focus + c * xi.sinh());
            }
        }

        // Verify strict monotonicity (guards against pathological tiny spacing).
        for pair in nodes.windows(2) {
            if pair[1] <= pair[0] {
                return Err(DomainError::InvalidGrid {
                    reason: "spatial grid nodes collapsed (increase stretch_factor or narrow domain)",
                });
            }
        }

        let mut cell_left = vec![0.0; num_nodes];
        let mut cell_right = vec![0.0; num_nodes];
        cell_left[0] = nodes[0];
        cell_right[0] = f64::midpoint(nodes[0], nodes[1]);
        for i in 1..num_nodes - 1 {
            cell_left[i] = f64::midpoint(nodes[i - 1], nodes[i]);
            cell_right[i] = f64::midpoint(nodes[i], nodes[i + 1]);
        }
        cell_left[num_nodes - 1] = f64::midpoint(nodes[num_nodes - 2], nodes[num_nodes - 1]);
        cell_right[num_nodes - 1] = nodes[num_nodes - 1];

        let mut d1_minus = vec![0.0; num_nodes];
        let mut d1_zero = vec![0.0; num_nodes];
        let mut d1_plus = vec![0.0; num_nodes];
        let mut d2_minus = vec![0.0; num_nodes];
        let mut d2_zero = vec![0.0; num_nodes];
        let mut d2_plus = vec![0.0; num_nodes];
        let mut stencils = Vec::with_capacity(num_nodes - 2);
        let mut pchip_weights = Vec::with_capacity(num_nodes - 2);

        let inv_h0 = 1.0 / (nodes[1] - nodes[0]);

        for i in 1..num_nodes - 1 {
            let s = nodes[i];
            let hm = s - nodes[i - 1];
            let hp = nodes[i + 1] - s;
            let sum = hm + hp;
            let d1_m = -hp / (hm * sum);
            let d1_z = (hp - hm) / (hm * hp);
            let d1_p = hm / (hp * sum);
            let d2_m = 2.0 / (hm * sum);
            let d2_z = -2.0 / (hm * hp);
            let d2_p = 2.0 / (hp * sum);
            let inv_hm = 1.0 / hm;
            let inv_hp = 1.0 / hp;

            d1_minus[i] = d1_m;
            d1_zero[i] = d1_z;
            d1_plus[i] = d1_p;

            d2_minus[i] = d2_m;
            d2_zero[i] = d2_z;
            d2_plus[i] = d2_p;

            stencils.push(StencilNode {
                d2_m,
                d2_z,
                d2_p,
                s_d1_m: s * d1_m,
                s_d1_z: s * d1_z,
                s_d1_p: s * d1_p,
                s_inv_hp: s * inv_hp,
                s_inv_hm: s * inv_hm,
            });

            let w1 = 2.0 * hp + hm;
            let w2 = hp + 2.0 * hm;
            let inv_w = 1.0 / (w1 + w2);
            pchip_weights.push(PchipWeight {
                inv_hp,
                a1: w1 * inv_w,
                a2: w2 * inv_w,
            });
        }

        Ok(Self {
            nodes,
            cell_left,
            cell_right,
            d1_minus,
            d1_zero,
            d1_plus,
            d2_minus,
            d2_zero,
            d2_plus,
            stencils,
            pchip_weights,
            inv_h0,
        })
    }

    #[inline]
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn s_min(&self) -> f64 {
        self.nodes[0]
    }

    #[inline]
    pub fn s_max(&self) -> f64 {
        self.nodes[self.nodes.len() - 1]
    }

    /// Computes non-uniform 3-point `O(h^2)` first derivative `Delta = dV / dS` at all nodes.
    pub fn compute_delta(&self, v: &[f64], out: &mut [f64]) {
        let n = self.nodes.len();
        debug_assert_eq!(v.len(), n);
        debug_assert_eq!(out.len(), n);

        // Left boundary: one-sided 3-point O(h^2)
        let h0 = self.nodes[1] - self.nodes[0];
        let h1 = self.nodes[2] - self.nodes[1];
        let hs = h0 + h1;
        out[0] = (-(2.0 * h0 + h1) / (h0 * hs)) * v[0] + (hs / (h0 * h1)) * v[1]
            - (h0 / (h1 * hs)) * v[2];

        for i in 1..n - 1 {
            out[i] =
                self.d1_minus[i] * v[i - 1] + self.d1_zero[i] * v[i] + self.d1_plus[i] * v[i + 1];
        }

        // Right boundary: one-sided 3-point O(h^2)
        let hm = self.nodes[n - 1] - self.nodes[n - 2];
        let h2 = self.nodes[n - 2] - self.nodes[n - 3];
        let hsr = hm + h2;
        out[n - 1] = (hm / (h2 * hsr)) * v[n - 3] - (hsr / (h2 * hm)) * v[n - 2]
            + ((2.0 * hm + h2) / (hm * hsr)) * v[n - 1];
    }

    /// Computes non-uniform 3-point `O(h^2)` second derivative `Gamma = d^2V / dS^2` at all nodes.
    pub fn compute_gamma(&self, v: &[f64], out: &mut [f64]) {
        let n = self.nodes.len();
        debug_assert_eq!(v.len(), n);
        debug_assert_eq!(out.len(), n);

        for i in 1..n - 1 {
            out[i] =
                self.d2_minus[i] * v[i - 1] + self.d2_zero[i] * v[i] + self.d2_plus[i] * v[i + 1];
        }
        // Boundary Gamma copied from adjacent interior node (linear payoff far-field is 0).
        out[0] = out[1];
        out[n - 1] = out[n - 2];
    }

    /// Piecewise-linear interpolation on the grid (clamped left, linearly extrapolated right).
    #[inline]
    pub fn interp_linear(&self, values: &[f64], s: f64) -> f64 {
        let n = self.nodes.len();
        if s <= self.nodes[0] {
            return values[0];
        }
        if s >= self.nodes[n - 1] {
            let slope = (values[n - 1] - values[n - 2]) / (self.nodes[n - 1] - self.nodes[n - 2]);
            return values[n - 1] + slope * (s - self.nodes[n - 1]);
        }
        let idx = self.nodes.partition_point(|&xk| xk < s);
        let i = idx.saturating_sub(1).min(n - 2);
        let t = (s - self.nodes[i]) / (self.nodes[i + 1] - self.nodes[i]);
        values[i] + t * (values[i + 1] - values[i])
    }
}

/// Precomputed interpolation weights for a fixed query spot on a [`SpatialGrid`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct QuerySpotInterp {
    pub(crate) i: usize,
    pub(crate) lin_t: f64,
    pub(crate) h00: f64,
    pub(crate) h10_h: f64,
    pub(crate) h01: f64,
    pub(crate) h11_h: f64,
}

impl QuerySpotInterp {
    #[inline]
    pub(crate) fn eval_linear(self, values: &[f64]) -> f64 {
        values[self.i] + self.lin_t * (values[self.i + 1] - values[self.i])
    }

    #[inline]
    pub(crate) fn eval_pchip(self, values: &[f64], slopes: &[f64]) -> f64 {
        self.h00 * values[self.i]
            + self.h10_h * slopes[self.i]
            + self.h01 * values[self.i + 1]
            + self.h11_h * slopes[self.i + 1]
    }
}

impl SpatialGrid {
    /// Precomputes interval indices and linear/PCHIP basis weights for `query_spots`.
    pub(crate) fn build_query_interp(&self, query_spots: &[f64]) -> Vec<QuerySpotInterp> {
        let n = self.nodes.len();
        debug_assert!(n >= 2);
        let x_first = self.nodes[0];
        let x_last = self.nodes[n - 1];
        let h_last = x_last - self.nodes[n - 2];

        let mut out = Vec::with_capacity(query_spots.len());
        for &s in query_spots {
            let entry = if s <= x_first {
                QuerySpotInterp {
                    i: 0,
                    lin_t: 0.0,
                    h00: 1.0,
                    h10_h: 0.0,
                    h01: 0.0,
                    h11_h: 0.0,
                }
            } else if s >= x_last {
                let e = (s - x_last) / h_last;
                QuerySpotInterp {
                    i: n - 2,
                    lin_t: 1.0 + e,
                    h00: -e,
                    h10_h: 0.0,
                    h01: 1.0 + e,
                    h11_h: 0.0,
                }
            } else {
                let idx = self.nodes.partition_point(|&xk| xk < s);
                let i = idx.saturating_sub(1).min(n - 2);
                let h = self.nodes[i + 1] - self.nodes[i];
                let t = (s - self.nodes[i]) / h;
                let t2 = t * t;
                let t3 = t2 * t;
                QuerySpotInterp {
                    i,
                    lin_t: t,
                    h00: 2.0 * t3 - 3.0 * t2 + 1.0,
                    h10_h: (t3 - 2.0 * t2 + t) * h,
                    h01: -2.0 * t3 + 3.0 * t2,
                    h11_h: (t3 - t2) * h,
                }
            };
            out.push(entry);
        }
        out
    }

    /// Precomputes exact PCHIP interpolation weights and continuous knock-out flags for a discrete
    /// dividend jump mapping `V(S, t^-) = V(s_post, t^+)`.
    pub(crate) fn build_dividend_jump_nodes(
        &self,
        post_spots: &[f64],
        knocked_flags: &[bool],
    ) -> Vec<DividendJumpNode> {
        debug_assert_eq!(post_spots.len(), knocked_flags.len());
        self.build_query_interp(post_spots)
            .into_iter()
            .zip(knocked_flags)
            .map(|(interp, &knocked_continuous)| DividendJumpNode {
                interp,
                knocked_continuous,
            })
            .collect()
    }
}

/// Mandatory knot metadata attached to an event time in the backward [`TimeGrid`].
#[derive(Debug, Clone, Default)]
pub struct TimeKnot {
    pub time: f64,
    pub dividend_amount: Option<f64>,
    pub is_discrete_barrier: bool,
    pub snapshot_indices: Vec<usize>,
}

impl TimeKnot {
    /// Returns `true` if the payoff/solution has a discontinuity at this knot requiring
    /// Rannacher damping when stepping backward away from it.
    #[inline]
    pub fn is_discontinuity(&self, maturity: f64) -> bool {
        (self.time - maturity).abs() <= KNOT_TOL
            || self.dividend_amount.is_some()
            || self.is_discrete_barrier
    }
}

/// Single backward PDE step from `t_high` down to `t_low` with implicitness weight `theta`.
///
/// - `theta == 0.5`: Crank-Nicolson (`O(dt^2)`)
/// - `theta == 1.0`: Implicit Euler (Rannacher damping step)
#[derive(Debug, Clone, Copy)]
pub struct TimeStep {
    pub t_low: f64,
    pub t_high: f64,
    pub theta: f64,
    /// Index into [`TimeGrid::knots`] reached at the end of this step (`t_low`).
    /// `None` for intermediate grid steps with no events or snapshots.
    pub end_knot: Option<usize>,
}

/// Event-aligned backward time discretization with automatic Rannacher damping.
#[derive(Debug, Clone)]
pub struct TimeGrid {
    /// Sorted increasing knots covering `[t_start, maturity]`.
    pub knots: Vec<TimeKnot>,
    /// Backward steps ordered from `maturity` down to `t_start`.
    pub steps: Vec<TimeStep>,
}

impl TimeGrid {
    /// Constructs an event-aligned backward time grid from `t_start` to `maturity`.
    ///
    /// Every dividend ex-time, discrete barrier observation time, and requested snapshot time
    /// inside `[t_start, maturity]` is hit exactly. Immediately backward from each discontinuity
    /// (maturity, dividend, discrete barrier), `rannacher_half_steps` implicit Euler half-steps
    /// (`theta = 1.0`) damp high-frequency Crank-Nicolson oscillations.
    ///
    /// # Errors
    /// Returns [`DomainError::InvalidGrid`] if `t_start > maturity` or time bounds are non-finite.
    pub fn build(
        t_start: f64,
        maturity: f64,
        dividends: &[CashDividend],
        discrete_obs_times: &[f64],
        snapshot_times: &[f64],
        discretization: TimeDiscretization,
    ) -> Result<Self, DomainError> {
        if !t_start.is_finite() || !maturity.is_finite() || t_start > maturity + KNOT_TOL {
            return Err(DomainError::InvalidGrid {
                reason: "time grid requires finite t_start <= maturity",
            });
        }
        let maturity = maturity.max(t_start);
        let merged = collect_and_merge_knots(
            t_start,
            maturity,
            dividends,
            discrete_obs_times,
            snapshot_times,
        );
        let steps = build_backward_steps(&merged, t_start, maturity, discretization);

        Ok(Self {
            knots: merged,
            steps,
        })
    }

    /// Returns the knot at exact `maturity` (the last knot in sorted order), if present.
    #[inline]
    pub fn maturity_knot(&self) -> Option<&TimeKnot> {
        self.knots.last()
    }
}

/// Time-stepping density and Rannacher damping parameters for [`TimeGrid::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeDiscretization {
    pub steps_per_year: usize,
    pub min_steps: usize,
    pub rannacher_half_steps: usize,
}

fn collect_and_merge_knots(
    t_start: f64,
    maturity: f64,
    dividends: &[CashDividend],
    discrete_obs_times: &[f64],
    snapshot_times: &[f64],
) -> Vec<TimeKnot> {
    let mut knots =
        Vec::with_capacity(2 + dividends.len() + discrete_obs_times.len() + snapshot_times.len());
    knots.push(TimeKnot {
        time: t_start,
        ..TimeKnot::default()
    });
    if maturity - t_start > KNOT_TOL {
        knots.push(TimeKnot {
            time: maturity,
            ..TimeKnot::default()
        });
    }

    for div in dividends {
        let t = div.ex_time();
        let amt = div.amount();
        if t >= t_start - KNOT_TOL && t <= maturity + KNOT_TOL {
            knots.push(TimeKnot {
                time: t.clamp(t_start, maturity),
                dividend_amount: Some(amt),
                ..TimeKnot::default()
            });
        }
    }
    for &t in discrete_obs_times {
        if t >= t_start - KNOT_TOL && t <= maturity + KNOT_TOL {
            knots.push(TimeKnot {
                time: t.clamp(t_start, maturity),
                is_discrete_barrier: true,
                ..TimeKnot::default()
            });
        }
    }
    for (snap_idx, &t) in snapshot_times.iter().enumerate() {
        if t >= t_start - KNOT_TOL && t <= maturity + KNOT_TOL {
            knots.push(TimeKnot {
                time: t.clamp(t_start, maturity),
                snapshot_indices: vec![snap_idx],
                ..TimeKnot::default()
            });
        }
    }

    knots.sort_by(|a, b| a.time.total_cmp(&b.time));
    let mut merged: Vec<TimeKnot> = Vec::with_capacity(knots.len());
    for knot in knots {
        if let Some(last) = merged.last_mut()
            && (knot.time - last.time).abs() <= KNOT_TOL
        {
            if let Some(amt) = knot.dividend_amount {
                last.dividend_amount = Some(last.dividend_amount.unwrap_or(0.0) + amt);
            }
            last.is_discrete_barrier |= knot.is_discrete_barrier;
            last.snapshot_indices.extend(knot.snapshot_indices);
        } else {
            merged.push(knot);
        }
    }
    merged
}

fn build_backward_steps(
    merged: &[TimeKnot],
    t_start: f64,
    maturity: f64,
    disc: TimeDiscretization,
) -> Vec<TimeStep> {
    let total_span = maturity - t_start;
    if total_span <= KNOT_TOL || merged.len() < 2 {
        return Vec::new();
    }

    let effective_rate =
        (disc.steps_per_year as f64).max((disc.min_steps as f64) / total_span.max(1e-9));
    let rannacher_pairs = disc.rannacher_half_steps / 2;

    let mut steps = Vec::new();
    for seg_idx in (0..merged.len() - 1).rev() {
        let t_lo = merged[seg_idx].time;
        let t_hi = merged[seg_idx + 1].time;
        let seg_len = t_hi - t_lo;
        #[allow(clippy::cast_sign_loss)]
        let n_sub = ((seg_len * effective_rate).ceil().max(1.0)) as usize;
        let dt = seg_len / (n_sub as f64);

        let apply_rannacher =
            disc.rannacher_half_steps > 0 && merged[seg_idx + 1].is_discontinuity(maturity);
        let damp_regular_steps = if apply_rannacher {
            rannacher_pairs.max(1).min(n_sub)
        } else {
            0
        };

        for k in 0..n_sub {
            let hi = t_hi - (k as f64) * dt;
            let lo = if k + 1 == n_sub {
                t_lo
            } else {
                t_hi - ((k + 1) as f64) * dt
            };
            let is_last_in_seg = k + 1 == n_sub;

            if k < damp_regular_steps {
                let mid = f64::midpoint(lo, hi);
                steps.push(TimeStep {
                    t_low: mid,
                    t_high: hi,
                    theta: 1.0,
                    end_knot: None,
                });
                steps.push(TimeStep {
                    t_low: lo,
                    t_high: mid,
                    theta: 1.0,
                    end_knot: if is_last_in_seg { Some(seg_idx) } else { None },
                });
            } else {
                steps.push(TimeStep {
                    t_low: lo,
                    t_high: hi,
                    theta: 0.5,
                    end_knot: if is_last_in_seg { Some(seg_idx) } else { None },
                });
            }
        }
    }
    steps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_grid_stencils_are_exact_on_quadratics_and_cluster_around_focus() {
        let grid = SpatialGrid::sinh_stretched(0.0, 400.0, 100.0, 0.15, 81).unwrap();
        assert_eq!(grid.s_min(), 0.0);
        assert_eq!(grid.s_max(), 400.0);

        // Spacing near focus (100) must be substantially finer than near S_max (400).
        let mid_idx = grid.nodes.partition_point(|&s| s < 100.0);
        let h_focus = grid.nodes[mid_idx + 1] - grid.nodes[mid_idx];
        let h_tail = grid.nodes[80] - grid.nodes[79];
        assert!(h_focus * 3.0 < h_tail, "h_focus={h_focus}, h_tail={h_tail}");

        let f = |s: f64| 0.02 * s * s - 1.5 * s + 7.0;
        let v: Vec<f64> = grid.nodes.iter().map(|&s| f(s)).collect();
        let mut delta = vec![0.0; grid.len()];
        let mut gamma = vec![0.0; grid.len()];
        grid.compute_delta(&v, &mut delta);
        grid.compute_gamma(&v, &mut gamma);

        for i in 0..grid.len() {
            let expected_d = 0.04 * grid.nodes[i] - 1.5;
            assert!(
                (delta[i] - expected_d).abs() < 1e-10,
                "delta exactness failed at i={i}: got {}, expected {expected_d}",
                delta[i]
            );
            assert!(
                (gamma[i] - 0.04).abs() < 1e-10,
                "gamma exactness failed at i={i}: got {}",
                gamma[i]
            );
        }
    }

    #[test]
    fn time_grid_hits_events_and_places_rannacher_steps() {
        let divs = [
            CashDividend::new(0.25, 2.0).unwrap(),
            CashDividend::new(0.75, 2.0).unwrap(),
        ];
        let obs = [0.50, 1.00];
        let snaps = [0.0, 0.25, 0.60, 1.0];
        let tg = TimeGrid::build(
            0.0,
            1.0,
            &divs,
            &obs,
            &snaps,
            TimeDiscretization {
                steps_per_year: 40,
                min_steps: 20,
                rannacher_half_steps: 4,
            },
        )
        .unwrap();

        // First 4 backward steps after maturity must be implicit Euler (theta = 1.0)
        assert!(tg.steps.len() > 20);
        for s in &tg.steps[..4] {
            assert_eq!(s.theta, 1.0);
        }
        // Final step reaches knot 0 at t = 0.0
        let last = tg.steps.last().unwrap();
        assert!((last.t_low - 0.0).abs() < 1e-12);
        assert_eq!(last.end_knot, Some(0));

        // Merged knot at t=1.0 should carry both discrete barrier and snapshot index 3
        let mat_k = tg.maturity_knot().unwrap();
        assert!(mat_k.is_discrete_barrier);
        assert_eq!(mat_k.snapshot_indices, vec![3]);
    }

    #[test]
    fn query_spot_interp_matches_linear_and_pchip_eval() {
        use crate::pde::tridiag::{pchip_eval, pchip_slopes};

        let grid = SpatialGrid::sinh_stretched(10.0, 200.0, 100.0, 0.15, 41).unwrap();
        let ys: Vec<f64> = grid
            .nodes
            .iter()
            .map(|&s| (s * 0.05).sin() + 0.02 * s)
            .collect();
        let mut slopes = vec![0.0; grid.len()];
        pchip_slopes(&grid.nodes, &ys, &mut slopes);

        let queries = [0.0, 10.0, 12.5, 55.3, 100.0, 147.8, 200.0, 235.0];
        let interps = grid.build_query_interp(&queries);

        for (&q, &interp) in queries.iter().zip(&interps) {
            let lin_ref = grid.interp_linear(&ys, q);
            let lin_got = interp.eval_linear(&ys);
            assert!(
                (lin_got - lin_ref).abs() < 1e-13,
                "linear mismatch at q={q}: got {lin_got}, ref {lin_ref}"
            );

            let pchip_ref = pchip_eval(&grid.nodes, &ys, &slopes, q);
            let pchip_got = interp.eval_pchip(&ys, &slopes);
            assert!(
                (pchip_got - pchip_ref).abs() < 1e-13,
                "pchip mismatch at q={q}: got {pchip_got}, ref {pchip_ref}"
            );
        }
    }
}

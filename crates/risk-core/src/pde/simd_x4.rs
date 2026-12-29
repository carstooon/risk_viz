//! Fused 4-wide lockstep SIMD (`fearless_simd::f64x4`) PDE solver kernel.
//!
//! Packs four volatility rows into AoSoA-4 `[f64; 4]` lanes so spatial stencil weights,
//! `half_x_sq`, Dupire log-moneyness, rate drift terms, and the uniform `sign(rho * y)` SSVI
//! branch are shared across all four lanes while executing with runtime-dispatched AVX2+FMA
//! under `#![forbid(unsafe_code)]`.

use fearless_simd::{Level, Simd, dispatch, f64x4, prelude::*};

use crate::{
    DomainError,
    pde::{
        config::{PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace, SnapshotMask},
        grid::{SpatialGrid, TimeKnot, TimeStep},
        solver::{
            BoundaryCondition, FrozenPdePlan, PdeProblem, SnapshotMeta, SnapshotVol, StepRates,
            TIME_TOL, apply_dirichlet_endpoints, apply_discrete_barrier_projection, eval_rebate_pv,
            record_snapshot,
        },
        tridiag::{ThomasWorkspaceX4, pchip_eval, pchip_slopes, solve_tridiagonal_x4},
    },
    vol::{
        implied::{ImpliedVolSurface, THETA_FLOOR},
        local_vol::{FrozenLocalVolGeom, LocalVolSurface, SharedAnchorGeom, StepDiffusionViewX4},
    },
};

/// Reusable per-worker scratch buffers for 4-wide lockstep PDE solves.
///
/// At `n = 121`, the six `Vec<[f64; 4]>` working arrays occupy ~23 KB, keeping the inner
/// time-step working set resident in L1d cache.
#[derive(Debug, Clone, Default)]
pub(super) struct PdeWorkspaceX4 {
    v_curr: Vec<[f64; 4]>,
    v_next: Vec<[f64; 4]>,
    rhs: Vec<[f64; 4]>,
    lower: Vec<[f64; 4]>,
    diag: Vec<[f64; 4]>,
    upper: Vec<[f64; 4]>,
    delta_prev: [Vec<f64>; 4],
    thomas: ThomasWorkspaceX4,
    pub(super) scalar: PdeWorkspace,
}

impl PdeWorkspaceX4 {
    pub(super) fn new() -> Self {
        Self::default()
    }

    fn ensure_len(&mut self, n: usize) {
        if self.v_curr.len() < n {
            self.v_curr.resize(n, [0.0; 4]);
            self.v_next.resize(n, [0.0; 4]);
            self.rhs.resize(n, [0.0; 4]);
            self.lower.resize(n, [0.0; 4]);
            self.diag.resize(n, [0.0; 4]);
            self.upper.resize(n, [0.0; 4]);
            for dp in &mut self.delta_prev {
                dp.resize(n, 0.0);
            }
        }
        self.scalar.ensure_len(n);
    }
}

/// Four-lane volatility source evaluated simultaneously on a frozen `(SpatialGrid, TimeGrid)`.
#[derive(Clone, Copy)]
pub(super) enum StepVolSourceX4<'a> {
    Flat([f64; 4]),
    FrozenLocal {
        geom: &'a FrozenLocalVolGeom,
        ivs: [&'a ImpliedVolSurface; 4],
        base: &'a LocalVolSurface,
    },
    MaterializedAnchor {
        geom: &'a SharedAnchorGeom,
        y_dupire: &'a [f64],
        ivs: [&'a ImpliedVolSurface; 4],
        base: &'a LocalVolSurface,
    },
}

impl<'a> StepVolSourceX4<'a> {
    #[inline]
    fn snapshot_vol(self, lane: usize) -> SnapshotVol<'a> {
        match self {
            Self::Flat(sigmas) => SnapshotVol::Market(PdeVol::Flat(sigmas[lane])),
            Self::FrozenLocal { ivs, base, .. } | Self::MaterializedAnchor { ivs, base, .. } => {
                SnapshotVol::ShiftedLocal {
                    base,
                    iv: ivs[lane],
                }
            }
        }
    }
}

/// Dispatches [`solve_problem_x4`] under the cached CPU SIMD `level`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_problem_x4_dispatched(
    level: Level,
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    step_rates: &[StepRates],
    vol_src: StepVolSourceX4<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    mask: SnapshotMask,
    ws: &mut PdeWorkspaceX4,
    outs: &mut [PdeSnapshotSet; 4],
) -> Result<(), DomainError> {
    dispatch!(level, simd => solve_problem_x4(
        simd,
        problem,
        plan,
        market,
        step_rates,
        vol_src,
        query_spots,
        snapshot_times,
        mask,
        ws,
        outs,
    ))
}

#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
#[inline(always)]
fn solve_problem_x4<S: Simd>(
    simd: S,
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    step_rates: &[StepRates],
    vol_src: StepVolSourceX4<'_>,
    query_spots: &[f64],
    snapshot_times: &[f64],
    mask: SnapshotMask,
    ws: &mut PdeWorkspaceX4,
    outs: &mut [PdeSnapshotSet; 4],
) -> Result<(), DomainError> {
    let grid = &plan.grid;
    let tg = &plan.time_grid;
    let n = grid.len();
    let n_spots = query_spots.len();
    let n_snaps = snapshot_times.len();

    for out in outs.iter_mut() {
        if out.n_spots != n_spots || out.n_snaps != n_snaps {
            *out = PdeSnapshotSet::zeros(n_spots, n_snaps);
        } else {
            out.zero_out();
        }
    }

    ws.ensure_len(n);

    // Initialize terminal state once in scalar workspace, then splat into all four lanes.
    for i in 0..n {
        ws.scalar.v_curr[i] = problem
            .payoff
            .cell_average(grid.cell_left[i], grid.cell_right[i]);
    }
    apply_dirichlet_endpoints(
        problem.left_bc,
        problem.right_bc,
        problem.maturity,
        problem.maturity,
        market.discount_curve,
        &mut ws.scalar.v_curr[..n],
    );
    if let Some(mat_knot) = tg.maturity_knot() {
        if mat_knot.is_discrete_barrier
            && let Some(bar) = problem.barrier
            && !bar.is_continuous
        {
            let reb_pv = bar.rebate_pv(problem.maturity, problem.maturity, market.discount_curve);
            apply_discrete_barrier_projection(grid, bar, reb_pv, &mut ws.scalar.v_curr[..n]);
        }
        if !mat_knot.snapshot_indices.is_empty() {
            for (lane, out) in outs.iter_mut().enumerate() {
                let snap_vol = vol_src.snapshot_vol(lane);
                for &snap_idx in &mat_knot.snapshot_indices {
                    record_snapshot(
                        problem,
                        grid,
                        market,
                        snap_vol,
                        SnapshotMeta {
                            t_snap: problem.maturity,
                            prev_time: None,
                            snap_idx,
                            mask,
                        },
                        query_spots,
                        &plan.query_interp,
                        &mut ws.scalar,
                        out,
                    );
                }
            }
        }
    }
    for i in 0..n {
        ws.v_curr[i] = [ws.scalar.v_curr[i]; 4];
    }

    let mut has_prev = false;
    let mut t_prev = problem.maturity;
    let track_charm = mask.has_charm();

    for (step_idx, step) in tg.steps.iter().enumerate() {
        let dt = step.t_high - step.t_low;
        if dt <= 0.0 {
            continue;
        }
        assemble_tridiag_step_x4(
            simd,
            problem,
            grid,
            market,
            *step,
            step_rates[step_idx],
            vol_src,
            step_idx,
            ws,
        );

        let need_charm_prev = track_charm
            && step
                .end_knot
                .is_some_and(|ki| !tg.knots[ki].snapshot_indices.is_empty());
        if need_charm_prev {
            for (lane, dp) in ws.delta_prev.iter_mut().enumerate() {
                for i in 0..n {
                    ws.scalar.v_curr[i] = ws.v_curr[i][lane];
                }
                grid.compute_delta(&ws.scalar.v_curr[..n], &mut dp[..n]);
            }
            has_prev = true;
            t_prev = step.t_high;
        }

        solve_tridiagonal_x4(
            simd,
            &ws.lower[..n],
            &ws.diag[..n],
            &ws.upper[..n],
            &ws.rhs[..n],
            &mut ws.v_next[..n],
            &mut ws.thomas,
        )?;
        std::mem::swap(&mut ws.v_curr, &mut ws.v_next);

        if let Some(knot_idx) = step.end_knot {
            let knot = &tg.knots[knot_idx];
            let jumped = apply_knot_events_x4(problem, grid, knot, market, ws);
            if !knot.snapshot_indices.is_empty() {
                let prev_time =
                    if track_charm && has_prev && !jumped && (t_prev - knot.time) > TIME_TOL {
                        Some(t_prev)
                    } else {
                        None
                    };
                for (lane, out) in outs.iter_mut().enumerate() {
                    for i in 0..n {
                        ws.scalar.v_curr[i] = ws.v_curr[i][lane];
                    }
                    if prev_time.is_some() {
                        ws.scalar.delta_prev[..n].copy_from_slice(&ws.delta_prev[lane][..n]);
                    }
                    let snap_vol = vol_src.snapshot_vol(lane);
                    for &snap_idx in &knot.snapshot_indices {
                        record_snapshot(
                            problem,
                            grid,
                            market,
                            snap_vol,
                            SnapshotMeta {
                                t_snap: knot.time,
                                prev_time,
                                snap_idx,
                                mask,
                            },
                            query_spots,
                            &plan.query_interp,
                            &mut ws.scalar,
                            out,
                        );
                    }
                }
            }
            if jumped {
                has_prev = false;
            }
        }
    }

    Ok(())
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn assemble_tridiag_step_x4<S: Simd>(
    simd: S,
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    step: TimeStep,
    rates: StepRates,
    vol_src: StepVolSourceX4<'_>,
    step_idx: usize,
    ws: &mut PdeWorkspaceX4,
) {
    let t_low = step.t_low;
    let dt = step.t_high - t_low;
    let theta = step.theta;
    let one_minus_theta = 1.0 - theta;
    let t_dt = theta * dt;
    let omt_dt = one_minus_theta * dt;
    let r_bar = rates.r_bar;
    let drift_rate = rates.drift_rate;
    let n = grid.len();

    // Left boundary (i = 0)
    ws.lower[0] = [0.0; 4];
    ws.upper[0] = [0.0; 4];
    match problem.left_bc {
        BoundaryCondition::DirichletRebate { rebate, timing } => {
            ws.diag[0] = [1.0; 4];
            let reb = eval_rebate_pv(
                rebate,
                timing,
                t_low,
                problem.maturity,
                market.discount_curve,
            );
            ws.rhs[0] = [reb; 4];
        }
        BoundaryCondition::AbsorbingZero | BoundaryCondition::LinearityFarField => {
            ws.diag[0] = [1.0 + t_dt * r_bar; 4];
            let c = 1.0 - omt_dt * r_bar;
            ws.rhs[0] = (f64x4::simd_from(simd, ws.v_curr[0]) * c).into();
        }
    }

    let step_consts = StepConsts {
        r_bar,
        drift_rate,
        t_dt,
        omt_dt,
        is_implicit_euler: omt_dt == 0.0,
    };

    // Interior nodes (i = 1..n-1)
    match vol_src {
        StepVolSourceX4::Flat(sigmas) => {
            let sig = f64x4::simd_from(simd, sigmas);
            let half_sigma_sq = sig * sig * 0.5;
            for i in 1..n - 1 {
                let s = grid.nodes[i];
                let a = half_sigma_sq * (s * s);
                fill_interior_node_x4(simd, i, a, step_consts, grid, ws);
            }
        }
        StepVolSourceX4::FrozenLocal { geom, ivs, .. } => {
            let view = geom.step_diffusion_view_x4(step_idx, ivs);
            assemble_interior_local_x4(simd, &view, step_consts, grid, ws);
        }
        StepVolSourceX4::MaterializedAnchor {
            geom,
            y_dupire,
            ivs,
            ..
        } => {
            let view = geom.step_diffusion_view_x4(step_idx, y_dupire, ivs);
            assemble_interior_local_x4(simd, &view, step_consts, grid, ws);
        }
    }

    // Right boundary (i = n - 1)
    let last = n - 1;
    ws.upper[last] = [0.0; 4];
    match problem.right_bc {
        BoundaryCondition::LinearityFarField => {
            let s = grid.nodes[last];
            let alpha = (drift_rate * s) / (s - grid.nodes[last - 1]);
            let beta = -alpha - r_bar;
            ws.lower[last] = [-t_dt * alpha; 4];
            ws.diag[last] = [1.0 - t_dt * beta; 4];
            let v_prev = f64x4::simd_from(simd, ws.v_curr[last - 1]);
            let v_last = f64x4::simd_from(simd, ws.v_curr[last]);
            let c_prev = f64x4::splat(simd, omt_dt * alpha);
            let c_last = f64x4::splat(simd, 1.0 + omt_dt * beta);
            ws.rhs[last] = c_prev.mul_add(v_prev, c_last * v_last).into();
        }
        BoundaryCondition::DirichletRebate { rebate, timing } => {
            ws.lower[last] = [0.0; 4];
            ws.diag[last] = [1.0; 4];
            let reb = eval_rebate_pv(
                rebate,
                timing,
                t_low,
                problem.maturity,
                market.discount_curve,
            );
            ws.rhs[last] = [reb; 4];
        }
        BoundaryCondition::AbsorbingZero => {
            ws.lower[last] = [0.0; 4];
            ws.diag[last] = [1.0 + t_dt * r_bar; 4];
            let c = 1.0 - omt_dt * r_bar;
            ws.rhs[last] = (f64x4::simd_from(simd, ws.v_curr[last]) * c).into();
        }
    }
}

#[derive(Clone, Copy)]
struct StepConsts {
    r_bar: f64,
    drift_rate: f64,
    t_dt: f64,
    omt_dt: f64,
    is_implicit_euler: bool,
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn assemble_interior_local_x4<S: Simd>(
    simd: S,
    view: &StepDiffusionViewX4<'_>,
    sc: StepConsts,
    grid: &SpatialGrid,
    ws: &mut PdeWorkspaceX4,
) {
    let n_int = view.half_x_sq.len();
    let zero_v = f64x4::splat(simd, 0.0);
    let min_lv_sq_v = f64x4::splat(simd, view.min_lv_sq);
    let max_lv_sq_v = f64x4::splat(simd, view.max_lv_sq);

    if view.eta == 0.0 {
        let theta_prime_v = f64x4::simd_from(simd, view.theta_prime);
        let clamped_var = theta_prime_v.max(zero_v).clamp(min_lv_sq_v, max_lv_sq_v);
        for (j, &h) in view.half_x_sq.iter().enumerate() {
            fill_interior_node_x4(simd, j + 1, clamped_var * h, sc, grid, ws);
        }
        return;
    }

    let one_v = f64x4::splat(simd, 1.0);
    let two_v = f64x4::splat(simd, 2.0);
    let half_v = f64x4::splat(simd, 0.5);
    let quarter_v = f64x4::splat(simd, 0.25);
    let theta_floor_v = f64x4::splat(simd, THETA_FLOOR);
    let denom_floor_v = f64x4::splat(simd, view.denom_floor);

    let rho = view.rho;
    let one_m_rho2 = 1.0 - rho * rho;
    let rho_v = f64x4::splat(simd, rho);
    let one_m_rho2_v = f64x4::splat(simd, one_m_rho2);

    let theta_v = f64x4::simd_from(simd, view.theta);
    let half_theta = theta_v * half_v;
    let phi_v = f64x4::simd_from(simd, view.phi);
    let half_theta_phi = half_theta * phi_v;
    let half_theta_phi2_omr2 = half_theta_phi * phi_v * one_m_rho2_v;
    let half_theta_prime = f64x4::simd_from(simd, view.theta_prime) * half_v;
    let lambda_v = f64x4::simd_from(simd, view.lambda);

    let hoisted = SsviHoistedX4 {
        zero_v,
        one_v,
        two_v,
        half_v,
        quarter_v,
        theta_floor_v,
        denom_floor_v,
        min_lv_sq_v,
        max_lv_sq_v,
        rho,
        rho_v,
        one_m_rho2_v,
        half_theta,
        phi_v,
        half_theta_phi,
        half_theta_phi2_omr2,
        half_theta_prime,
        lambda_v,
    };

    if let Some(y_s) = view.y_ssvi {
        for j in 0..n_int {
            let h = view.half_x_sq[j];
            let a = if h == 0.0 {
                zero_v
            } else {
                eval_ssvi_diffusion_node_x4(simd, &hoisted, view.y_dupire[j], y_s[j], h)
            };
            fill_interior_node_x4(simd, j + 1, a, sc, grid, ws);
        }
    } else {
        for j in 0..n_int {
            let h = view.half_x_sq[j];
            let a = if h == 0.0 {
                zero_v
            } else {
                let yd = view.y_dupire[j];
                eval_ssvi_diffusion_node_x4(simd, &hoisted, yd, yd, h)
            };
            fill_interior_node_x4(simd, j + 1, a, sc, grid, ws);
        }
    }
}

struct SsviHoistedX4<S: Simd> {
    zero_v: f64x4<S>,
    one_v: f64x4<S>,
    two_v: f64x4<S>,
    half_v: f64x4<S>,
    quarter_v: f64x4<S>,
    theta_floor_v: f64x4<S>,
    denom_floor_v: f64x4<S>,
    min_lv_sq_v: f64x4<S>,
    max_lv_sq_v: f64x4<S>,
    rho: f64,
    rho_v: f64x4<S>,
    one_m_rho2_v: f64x4<S>,
    half_theta: f64x4<S>,
    phi_v: f64x4<S>,
    half_theta_phi: f64x4<S>,
    half_theta_phi2_omr2: f64x4<S>,
    half_theta_prime: f64x4<S>,
    lambda_v: f64x4<S>,
}

/// Evaluates `0.5 * sigma_pure^2 * (S - D_pv)^2` across 4 vol lanes at one spatial node.
///
/// Because `eta > 0` guarantees `phi > 0` in every lane, `sign(rho * phi * y_ssvi) ==
/// sign(rho * y_ssvi)` is identical across all four lanes, turning the cancellation-free wing
/// branch into a uniform scalar branch with zero wasted divisions.
#[allow(clippy::inline_always)]
#[inline(always)]
fn eval_ssvi_diffusion_node_x4<S: Simd>(
    simd: S,
    c: &SsviHoistedX4<S>,
    yd: f64,
    ys: f64,
    h: f64,
) -> f64x4<S> {
    let p = c.phi_v * ys;
    let z = p + c.rho_v;
    let r = z.mul_add(z, c.one_m_rho2_v).sqrt();
    let rp = c.rho_v * p;
    let r_plus_rp = if c.rho * ys >= 0.0 {
        r + rp
    } else {
        (p * p).mul_add(c.one_m_rho2_v, c.two_v.mul_add(rp, c.one_v)) / (r - rp)
    };
    let w = (c.half_theta * (c.one_v + r_plus_rp)).max(c.theta_floor_v);
    let inv_r = c.one_v / r;
    let z_over_r = z * inv_r;
    let rho_plus_zor = c.rho_v + z_over_r;
    let dw_dy = c.half_theta_phi * rho_plus_zor;
    let inv_r2 = inv_r * inv_r;
    let d2w_dy2 = c.half_theta_phi2_omr2 * inv_r2 * inv_r;
    let dw_dt =
        c.half_theta_prime * (c.one_v + (c.one_v + rp) * inv_r + c.lambda_v * p * rho_plus_zor);

    let inv_w = c.one_v / w;
    let neg_half_yd = f64x4::splat(simd, -0.5 * yd);
    let term1 = (neg_half_yd * dw_dy).mul_add(inv_w, c.one_v);
    let g = (c.quarter_v * dw_dy * dw_dy).mul_add(
        -(inv_w + c.quarter_v),
        term1.mul_add(term1, c.half_v * d2w_dy2),
    );
    let pure_var =
        (dw_dt.max(c.zero_v) / g.max(c.denom_floor_v)).clamp(c.min_lv_sq_v, c.max_lv_sq_v);
    pure_var * h
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_interior_node_x4<S: Simd>(
    simd: S,
    i: usize,
    a: f64x4<S>,
    sc: StepConsts,
    grid: &SpatialGrid,
    ws: &mut PdeWorkspaceX4,
) {
    let s = grid.nodes[i];
    let b = sc.drift_rate * s;
    let d2_m = grid.d2_minus[i];
    let d2_z = grid.d2_zero[i];
    let d2_p = grid.d2_plus[i];
    let bd1_m = b * grid.d1_minus[i];
    let bd1_z_mr = b * grid.d1_zero[i] - sc.r_bar;
    let bd1_p = b * grid.d1_plus[i];

    let alpha_c = a.mul_add(d2_m, bd1_m);
    let beta_c = a.mul_add(d2_z, bd1_z_mr);
    let gamma_c = a.mul_add(d2_p, bd1_p);

    let zero_v = f64x4::splat(simd, 0.0);
    let mask_a = alpha_c.simd_lt(zero_v);
    let mask_g = gamma_c.simd_lt(zero_v);
    let (alpha, beta, gamma) = if (mask_a | mask_g).any_true() {
        let b_inv_hp = b * grid.inv_hp[i];
        let b_inv_hm = b * grid.inv_hm[i];
        let a_d2_m = a * d2_m;
        let a_d2_z = a * d2_z;
        let a_d2_p = a * d2_p;
        let use_g = (!mask_a) & mask_g;
        let alpha = mask_a.select(a_d2_m, use_g.select(a_d2_m - b_inv_hm, alpha_c));
        let beta = mask_a.select(
            a_d2_z - (b_inv_hp + sc.r_bar),
            use_g.select(a_d2_z + (b_inv_hm - sc.r_bar), beta_c),
        );
        let gamma = mask_a.select(a_d2_p + b_inv_hp, use_g.select(a_d2_p, gamma_c));
        (alpha, beta, gamma)
    } else {
        (alpha_c, beta_c, gamma_c)
    };

    let one_v = f64x4::splat(simd, 1.0);
    let neg_t_dt = -sc.t_dt;
    ws.lower[i] = (alpha * neg_t_dt).into();
    ws.diag[i] = beta.mul_add(neg_t_dt, one_v).into();
    ws.upper[i] = (gamma * neg_t_dt).into();

    ws.rhs[i] = if sc.is_implicit_euler {
        ws.v_curr[i]
    } else {
        let v_m = f64x4::simd_from(simd, ws.v_curr[i - 1]);
        let v_0 = f64x4::simd_from(simd, ws.v_curr[i]);
        let v_p = f64x4::simd_from(simd, ws.v_curr[i + 1]);
        let c_m = alpha * sc.omt_dt;
        let c_0 = beta.mul_add(sc.omt_dt, one_v);
        let c_p = gamma * sc.omt_dt;
        c_m.mul_add(v_m, c_0.mul_add(v_0, c_p * v_p)).into()
    };
}

fn apply_knot_events_x4(
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    knot: &TimeKnot,
    market: PdeMarket<'_>,
    ws: &mut PdeWorkspaceX4,
) -> bool {
    let n = grid.len();
    let mut jumped = false;

    if knot.is_discrete_barrier
        && let Some(bar) = problem.barrier
        && !bar.is_continuous
    {
        let reb_pv = bar.rebate_pv(knot.time, problem.maturity, market.discount_curve);
        for i in 0..n {
            let a = grid.cell_left[i];
            let b = grid.cell_right[i];
            let w = b - a;
            let survival_frac = if w <= 0.0 {
                if bar.is_knocked(a) { 0.0 } else { 1.0 }
            } else if bar.is_down {
                ((b - bar.barrier) / w).clamp(0.0, 1.0)
            } else {
                ((bar.barrier - a) / w).clamp(0.0, 1.0)
            };
            let add_reb = (1.0 - survival_frac) * reb_pv;
            for v in &mut ws.v_curr[i] {
                *v = survival_frac * *v + add_reb;
            }
        }
        jumped = true;
    }

    if let Some(div_amount) = knot.dividend_amount
        && div_amount > 0.0
    {
        let reb_pv = problem.barrier.map_or(0.0, |b| {
            b.rebate_pv(knot.time, problem.maturity, market.discount_curve)
        });
        for lane in 0..4 {
            for i in 0..n {
                ws.scalar.v_curr[i] = ws.v_curr[i][lane];
            }
            pchip_slopes(
                &grid.nodes[..n],
                &ws.scalar.v_curr[..n],
                &mut ws.scalar.slopes[..n],
            );
            for i in 0..n {
                let s_post = market
                    .dividend_policy
                    .post_dividend_spot(grid.nodes[i], div_amount);
                ws.scalar.v_next[i] = if let Some(bar) = problem.barrier
                    && bar.is_continuous
                    && bar.is_knocked(s_post)
                {
                    reb_pv
                } else {
                    pchip_eval(
                        &grid.nodes[..n],
                        &ws.scalar.v_curr[..n],
                        &ws.scalar.slopes[..n],
                        s_post,
                    )
                };
            }
            apply_dirichlet_endpoints(
                problem.left_bc,
                problem.right_bc,
                knot.time,
                problem.maturity,
                market.discount_curve,
                &mut ws.scalar.v_next[..n],
            );
            for i in 0..n {
                ws.v_next[i][lane] = ws.scalar.v_next[i];
            }
        }
        std::mem::swap(&mut ws.v_curr, &mut ws.v_next);
        jumped = true;
    }

    jumped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        instrument::{
            BarrierKind, BarrierMonitoring, BarrierOption, ObservationSchedule, OptionType,
            RebateTiming,
        },
        market::{CashDividend, DividendSchedule, MarketData, YieldCurve},
        pde::{
            config::{DividendPolicy, PdeConfig},
            solver::{
                BarrierProblems, CachedLocalSource, CachedLocalVol, SolveOverrides, TerminalPayoff,
                barrier_problems, build_plan, plain_problem, precompute_shifted_ivs,
                precompute_step_rates, solve_problem_with_plan_core,
            },
        },
        types::{BarrierLevel, NonNegativeF64, Rate, Spot, Strike, TimeToMaturity, Volatility},
        vol::{
            implied::{AtmVarianceCurve, ImpliedVolSurface, SsviParams},
            local_vol::{LocalVolConfig, LocalVolSurface, VolStickyRule},
        },
    };

    fn assert_close(label: &str, got: f64, ref_val: f64) {
        let tol = 1e-12_f64.max(1e-11 * ref_val.abs());
        assert!(
            (got - ref_val).abs() <= tol,
            "{label}: got={got}, ref={ref_val}, diff={}",
            (got - ref_val).abs()
        );
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn check_problem_matches_scalar(
        label: &str,
        problem: &PdeProblem<'_>,
        strike: f64,
        market: PdeMarket<'_>,
        lv: Option<&LocalVolSurface>,
        use_materialized_anchor: bool,
        vols: [f64; 4],
        query_spots: &[f64],
        snaps: &[f64],
        config: PdeConfig,
    ) {
        let max_vol = vols.into_iter().fold(market.vol.ref_vol(), f64::max);
        let m_max = PdeMarket {
            vol: PdeVol::Flat(max_vol),
            ..market
        };
        let plan = build_plan(problem, strike, m_max, query_spots, snaps, config).unwrap();
        let step_rates = precompute_step_rates(&plan, market);
        let step_mid_times: Vec<f64> = plan
            .time_grid
            .steps
            .iter()
            .map(|s| f64::midpoint(s.t_low, s.t_high))
            .collect();

        let shifted_ivs = lv.map(|s| precompute_shifted_ivs(s, &vols));
        let frozen_geom = lv.map(|s| s.build_frozen_geom(&plan.grid.nodes, &step_mid_times));
        let shared_geom = lv.map(|s| s.build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times));
        let y_dupire = shared_geom
            .as_ref()
            .zip(lv)
            .map(|(g, s)| g.materialize_anchor_y_dupire(s.scenario_spot().value()));

        let mut ws_scalar = PdeWorkspace::new();
        let mut refs: [PdeSnapshotSet; 4] =
            std::array::from_fn(|_| PdeSnapshotSet::zeros(query_spots.len(), snaps.len()));
        for lane in 0..4 {
            if let (Some(base), Some(ivs)) = (lv, shifted_ivs.as_ref()) {
                let source = if use_materialized_anchor {
                    CachedLocalSource::MaterializedAnchor {
                        geom: shared_geom.as_ref().unwrap(),
                        y_dupire: y_dupire.as_deref().unwrap(),
                    }
                } else {
                    CachedLocalSource::Frozen(frozen_geom.as_ref().unwrap())
                };
                let overrides = SolveOverrides {
                    step_rates: Some(&step_rates),
                    lv_cached: Some(CachedLocalVol {
                        source,
                        iv: &ivs[lane],
                        base,
                    }),
                    mask: SnapshotMask::ALL,
                };
                solve_problem_with_plan_core(
                    problem,
                    &plan,
                    market,
                    query_spots,
                    snaps,
                    overrides,
                    &mut ws_scalar,
                    &mut refs[lane],
                )
                .unwrap();
            } else {
                let m = PdeMarket {
                    vol: PdeVol::Flat(vols[lane]),
                    ..market
                };
                let overrides = SolveOverrides {
                    step_rates: Some(&step_rates),
                    lv_cached: None,
                    mask: SnapshotMask::ALL,
                };
                solve_problem_with_plan_core(
                    problem,
                    &plan,
                    m,
                    query_spots,
                    snaps,
                    overrides,
                    &mut ws_scalar,
                    &mut refs[lane],
                )
                .unwrap();
            }
        }

        let vol_src = if let (Some(base), Some(ivs)) = (lv, shifted_ivs.as_ref()) {
            let iv_refs = [&ivs[0], &ivs[1], &ivs[2], &ivs[3]];
            if use_materialized_anchor {
                StepVolSourceX4::MaterializedAnchor {
                    geom: shared_geom.as_ref().unwrap(),
                    y_dupire: y_dupire.as_deref().unwrap(),
                    ivs: iv_refs,
                    base,
                }
            } else {
                StepVolSourceX4::FrozenLocal {
                    geom: frozen_geom.as_ref().unwrap(),
                    ivs: iv_refs,
                    base,
                }
            }
        } else {
            StepVolSourceX4::Flat(vols)
        };

        for level in [Level::new(), Level::baseline()] {
            let mut ws_x4 = PdeWorkspaceX4::new();
            let mut outs: [PdeSnapshotSet; 4] =
                std::array::from_fn(|_| PdeSnapshotSet::zeros(query_spots.len(), snaps.len()));
            solve_problem_x4_dispatched(
                level,
                problem,
                &plan,
                market,
                &step_rates,
                vol_src,
                query_spots,
                snaps,
                SnapshotMask::ALL,
                &mut ws_x4,
                &mut outs,
            )
            .unwrap();

            for lane in 0..4 {
                for idx in 0..refs[lane].pv.len() {
                    assert_close(
                        &format!("{label} lane={lane} pv[{idx}]"),
                        outs[lane].pv[idx],
                        refs[lane].pv[idx],
                    );
                    assert_close(
                        &format!("{label} lane={lane} delta[{idx}]"),
                        outs[lane].delta[idx],
                        refs[lane].delta[idx],
                    );
                    assert_close(
                        &format!("{label} lane={lane} gamma[{idx}]"),
                        outs[lane].gamma[idx],
                        refs[lane].gamma[idx],
                    );
                    assert_close(
                        &format!("{label} lane={lane} theta[{idx}]"),
                        outs[lane].theta[idx],
                        refs[lane].theta[idx],
                    );
                    assert_close(
                        &format!("{label} lane={lane} charm[{idx}]"),
                        outs[lane].charm[idx],
                        refs[lane].charm[idx],
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn simd_x4_matches_scalar_across_payoffs_dividends_and_sticky_rules() {
        let spot = Spot::new(100.0).unwrap();
        let strike = 100.0;
        let mat = 1.0;
        let discount = YieldCurve::from_zero_rates(&[(0.5, 0.04), (2.0, 0.03)]).unwrap();
        let borrow = YieldCurve::flat(Rate::new(0.01).unwrap());
        let divs = DividendSchedule::new(vec![
            CashDividend::new(0.25, 2.0).unwrap(),
            CashDividend::new(0.75, 2.5).unwrap(),
        ])
        .unwrap();
        let flat_vol = Volatility::new(0.25).unwrap();
        let query_spots = [72.0, 88.5, 100.0, 114.3, 132.0];
        let snaps = [0.0, 0.4, 1.0];
        let vols = [0.12, 0.22, 0.35, 0.55];

        let iv_smile = ImpliedVolSurface::reference_equity_smile(flat_vol).unwrap();
        let iv_flat_ssvi =
            ImpliedVolSurface::new(AtmVarianceCurve::flat(flat_vol), SsviParams::flat());

        let mkt_base = MarketData {
            spot,
            discount_curve: discount.clone(),
            borrow_curve: borrow.clone(),
            dividends: divs.clone(),
            flat_vol,
            vol_surface: None,
        };

        // 1. Flat vol Vanilla Call & Digital Put
        let p_vanilla = plain_problem(TerminalPayoff::Vanilla(OptionType::Call, strike), mat);
        let p_digital = plain_problem(TerminalPayoff::Digital(OptionType::Put, strike), mat);
        let cfg_floor = PdeConfig::new(60, 30, 16, 4, 0.15, DividendPolicy::FlooredCash).unwrap();
        let pde_mkt_flat = PdeMarket {
            vol: PdeVol::Flat(0.55),
            discount_curve: &discount,
            borrow_curve: &borrow,
            dividends: divs.as_slice(),
            dividend_policy: DividendPolicy::FlooredCash,
        };
        check_problem_matches_scalar(
            "flat_vanilla",
            &p_vanilla,
            strike,
            pde_mkt_flat,
            None,
            false,
            vols,
            &query_spots,
            &snaps,
            cfg_floor,
        );
        check_problem_matches_scalar(
            "flat_digital",
            &p_digital,
            strike,
            pde_mkt_flat,
            None,
            false,
            vols,
            &query_spots,
            &snaps,
            cfg_floor,
        );

        // 2. Continuous Down-and-Out Barrier (AtHit & AtExpiry rebate)
        for timing in [RebateTiming::AtHit, RebateTiming::AtExpiry] {
            let bar = BarrierOption::new(
                OptionType::Call,
                BarrierKind::DownAndOut,
                Strike::new(strike).unwrap(),
                BarrierLevel::new(80.0).unwrap(),
                TimeToMaturity::new(mat).unwrap(),
                BarrierMonitoring::Continuous,
                NonNegativeF64::new(3.0, "rebate").unwrap(),
                timing,
            )
            .unwrap();
            let BarrierProblems::KnockOut(prob) = barrier_problems(&bar) else {
                panic!("expected knock-out");
            };
            check_problem_matches_scalar(
                &format!("cont_dao_{timing:?}"),
                &prob,
                strike,
                pde_mkt_flat,
                None,
                false,
                vols,
                &query_spots,
                &snaps,
                cfg_floor,
            );
        }

        // 3. Discrete Up-and-Out Barrier with ProportionalTail dividends
        let disc_bar = BarrierOption::new(
            OptionType::Put,
            BarrierKind::UpAndOut,
            Strike::new(strike).unwrap(),
            BarrierLevel::new(120.0).unwrap(),
            TimeToMaturity::new(mat).unwrap(),
            BarrierMonitoring::Discrete(ObservationSchedule::new(vec![0.3, 0.6, 1.0]).unwrap()),
            NonNegativeF64::new(2.0, "rebate").unwrap(),
            RebateTiming::AtExpiry,
        )
        .unwrap();
        let BarrierProblems::KnockOut(prob_disc) = barrier_problems(&disc_bar) else {
            panic!("expected knock-out");
        };
        let prop_policy = DividendPolicy::proportional_tail_default();
        let cfg_prop = PdeConfig::new(60, 30, 16, 4, 0.15, prop_policy).unwrap();
        let pde_mkt_prop = PdeMarket {
            dividend_policy: prop_policy,
            ..pde_mkt_flat
        };
        check_problem_matches_scalar(
            "disc_uao_prop",
            &prob_disc,
            strike,
            pde_mkt_prop,
            None,
            false,
            vols,
            &query_spots,
            &snaps,
            cfg_prop,
        );

        // 4. Local Vol across all 3 sticky rules (reanchored away from ref_spot for StickyStrike)
        for rule in VolStickyRule::ALL {
            let lv_base = LocalVolSurface::from_market(
                iv_smile.clone(),
                &mkt_base,
                rule,
                LocalVolConfig::DEFAULT,
            )
            .unwrap();
            let lv = lv_base.reanchor(Spot::new(108.0).unwrap()).unwrap();
            let pde_mkt_lv = PdeMarket {
                vol: PdeVol::Local {
                    surface: &lv,
                    ref_vol: lv.representative_vol(),
                },
                ..pde_mkt_flat
            };
            check_problem_matches_scalar(
                &format!("lv_frozen_{rule:?}"),
                &p_vanilla,
                strike,
                pde_mkt_lv,
                Some(&lv),
                false,
                vols,
                &query_spots,
                &snaps,
                cfg_floor,
            );
            check_problem_matches_scalar(
                &format!("lv_shared_{rule:?}"),
                &p_vanilla,
                strike,
                pde_mkt_lv,
                Some(&lv),
                true,
                vols,
                &query_spots,
                &snaps,
                cfg_floor,
            );
        }

        // 5. Local Vol degenerate eta == 0
        let lv_eta0 = LocalVolSurface::from_market(
            iv_flat_ssvi,
            &mkt_base,
            VolStickyRule::StickyStrike,
            LocalVolConfig::DEFAULT,
        )
        .unwrap();
        let pde_mkt_eta0 = PdeMarket {
            vol: PdeVol::Local {
                surface: &lv_eta0,
                ref_vol: lv_eta0.representative_vol(),
            },
            ..pde_mkt_flat
        };
        check_problem_matches_scalar(
            "lv_eta0",
            &p_vanilla,
            strike,
            pde_mkt_eta0,
            Some(&lv_eta0),
            true,
            vols,
            &query_spots,
            &snaps,
            cfg_floor,
        );
    }
}

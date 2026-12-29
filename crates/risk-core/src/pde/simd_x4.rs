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
        grid::{DividendJumpNode, SpatialGrid, StencilNode, TimeKnot, TimeStep},
        solver::{
            BoundaryCondition, FrozenPdePlan, PdeProblem, SnapshotMeta, SnapshotVol, StepRates,
            TIME_TOL, apply_dirichlet_endpoints, apply_discrete_barrier_projection, eval_rebate_pv,
            record_snapshot,
        },
        tridiag::{
            ThomasWorkspaceX4, TridiagSystemX4, pchip_slopes_x4, solve_tridiagonal_x4,
            solve_tridiagonal_x4_pair,
        },
    },
    vol::{
        implied::{ImpliedVolSurface, THETA_FLOOR},
        local_vol::{
            FrozenLocalVolGeom, LocalVolSurface, SharedAnchorGeom, SharedJetStepViewX4,
            StepDiffusionViewX4,
        },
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
    slopes: Vec<[f64; 4]>,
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
            self.slopes.resize(n, [0.0; 4]);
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
            let jumped = apply_knot_events_x4(
                simd,
                problem,
                grid,
                knot,
                plan.div_jumps[knot_idx].as_deref(),
                market,
                ws,
            );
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

    let step_consts = StepConsts {
        r_bar,
        drift_rate,
        t_dt,
        omt_dt,
        is_implicit_euler: omt_dt == 0.0,
    };

    let mut out_bufs = TridiagOutX4 {
        lower: &mut ws.lower[..n],
        diag: &mut ws.diag[..n],
        upper: &mut ws.upper[..n],
        rhs: &mut ws.rhs[..n],
    };
    assemble_boundaries_x4(
        simd,
        problem,
        grid,
        market,
        t_low,
        step_consts,
        &ws.v_curr[..n],
        &mut out_bufs,
    );

    // Interior nodes (i = 1..n-1)
    let v_curr = &ws.v_curr[..n];
    let stencils = &grid.stencils;
    let n_int = stencils.len();
    match vol_src {
        StepVolSourceX4::Flat(sigmas) => {
            let sig = f64x4::simd_from(simd, sigmas);
            let half_sigma_sq = sig * sig * 0.5;
            let nodes_int = &grid.nodes[1..=n_int];
            let mut v_m = f64x4::simd_from(simd, v_curr[0]);
            let mut v_0 = f64x4::simd_from(simd, v_curr[1]);
            for (j, st) in stencils.iter().enumerate() {
                let node_s = nodes_int[j];
                let a = half_sigma_sq * (node_s * node_s);
                let v_p = f64x4::simd_from(simd, v_curr[j + 2]);
                fill_interior_node_fast_x4(
                    simd,
                    j,
                    a,
                    st,
                    step_consts,
                    v_m,
                    v_0,
                    v_p,
                    &mut out_bufs,
                );
                v_m = v_0;
                v_0 = v_p;
            }
        }
        StepVolSourceX4::FrozenLocal { geom, ivs, .. } => {
            let view = geom.step_diffusion_view_x4(step_idx, ivs);
            assemble_interior_local_x4(simd, &view, step_consts, stencils, v_curr, &mut out_bufs);
        }
        StepVolSourceX4::MaterializedAnchor {
            geom,
            y_dupire,
            ivs,
            ..
        } => {
            let view = geom.step_diffusion_view_x4(step_idx, y_dupire, ivs);
            assemble_interior_local_x4(simd, &view, step_consts, stencils, v_curr, &mut out_bufs);
        }
    }
}

struct TridiagOutX4<'a> {
    lower: &'a mut [[f64; 4]],
    diag: &'a mut [[f64; 4]],
    upper: &'a mut [[f64; 4]],
    rhs: &'a mut [[f64; 4]],
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn assemble_boundaries_x4<S: Simd>(
    simd: S,
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    t_low: f64,
    sc: StepConsts,
    v_curr: &[[f64; 4]],
    out: &mut TridiagOutX4<'_>,
) {
    let n = grid.len();
    let r_bar = sc.r_bar;
    let drift_rate = sc.drift_rate;
    let t_dt = sc.t_dt;
    let omt_dt = sc.omt_dt;

    // Left boundary (i = 0)
    out.lower[0] = [0.0; 4];
    out.upper[0] = [0.0; 4];
    match problem.left_bc {
        BoundaryCondition::DirichletRebate { rebate, timing } => {
            out.diag[0] = [1.0; 4];
            let reb = eval_rebate_pv(
                rebate,
                timing,
                t_low,
                problem.maturity,
                market.discount_curve,
            );
            out.rhs[0] = [reb; 4];
        }
        BoundaryCondition::AbsorbingZero | BoundaryCondition::LinearityFarField => {
            out.diag[0] = [1.0 + t_dt * r_bar; 4];
            let c = 1.0 - omt_dt * r_bar;
            out.rhs[0] = (f64x4::simd_from(simd, v_curr[0]) * c).into();
        }
    }

    // Right boundary (i = n - 1)
    let last = n - 1;
    out.upper[last] = [0.0; 4];
    match problem.right_bc {
        BoundaryCondition::LinearityFarField => {
            let s = grid.nodes[last];
            let alpha = (drift_rate * s) / (s - grid.nodes[last - 1]);
            let beta = -alpha - r_bar;
            out.lower[last] = [-t_dt * alpha; 4];
            out.diag[last] = [1.0 - t_dt * beta; 4];
            let v_prev = f64x4::simd_from(simd, v_curr[last - 1]);
            let v_last = f64x4::simd_from(simd, v_curr[last]);
            let c_prev = f64x4::splat(simd, omt_dt * alpha);
            let c_last = f64x4::splat(simd, 1.0 + omt_dt * beta);
            out.rhs[last] = c_prev.mul_add(v_prev, c_last * v_last).into();
        }
        BoundaryCondition::DirichletRebate { rebate, timing } => {
            out.lower[last] = [0.0; 4];
            out.diag[last] = [1.0; 4];
            let reb = eval_rebate_pv(
                rebate,
                timing,
                t_low,
                problem.maturity,
                market.discount_curve,
            );
            out.rhs[last] = [reb; 4];
        }
        BoundaryCondition::AbsorbingZero => {
            out.lower[last] = [0.0; 4];
            out.diag[last] = [1.0 + t_dt * r_bar; 4];
            let c = 1.0 - omt_dt * r_bar;
            out.rhs[last] = (f64x4::simd_from(simd, v_curr[last]) * c).into();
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

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn fill_interior_node_fast_x4<S: Simd>(
    simd: S,
    j: usize,
    a: f64x4<S>,
    st: &StencilNode,
    sc: StepConsts,
    v_m: f64x4<S>,
    v_0: f64x4<S>,
    v_p: f64x4<S>,
    out: &mut TridiagOutX4<'_>,
) {
    let zero_v = f64x4::splat(simd, 0.0);
    let one_v = f64x4::splat(simd, 1.0);
    let drift = sc.drift_rate;
    let r_bar = sc.r_bar;

    let alpha_c = a.mul_add(st.d2_m, drift * st.s_d1_m);
    let beta_c = a.mul_add(st.d2_z, drift * st.s_d1_z - r_bar);
    let gamma_c = a.mul_add(st.d2_p, drift * st.s_d1_p);

    let (alpha, beta, gamma) = if drift >= 0.0 {
        let mask_a = alpha_c.simd_lt(zero_v);
        if mask_a.any_true() {
            let b_inv_hp = drift * st.s_inv_hp;
            (
                mask_a.select(a * st.d2_m, alpha_c),
                mask_a.select(a.mul_add(st.d2_z, -(b_inv_hp + r_bar)), beta_c),
                mask_a.select(a.mul_add(st.d2_p, b_inv_hp), gamma_c),
            )
        } else {
            (alpha_c, beta_c, gamma_c)
        }
    } else {
        let mask_g = gamma_c.simd_lt(zero_v);
        if mask_g.any_true() {
            let b_inv_hm = drift * st.s_inv_hm;
            (
                mask_g.select(a.mul_add(st.d2_m, -b_inv_hm), alpha_c),
                mask_g.select(a.mul_add(st.d2_z, b_inv_hm - r_bar), beta_c),
                mask_g.select(a * st.d2_p, gamma_c),
            )
        } else {
            (alpha_c, beta_c, gamma_c)
        }
    };

    let neg_t_dt = -sc.t_dt;
    let i = j + 1;
    out.lower[i] = (alpha * neg_t_dt).into();
    out.diag[i] = beta.mul_add(neg_t_dt, one_v).into();
    out.upper[i] = (gamma * neg_t_dt).into();
    out.rhs[i] = if sc.is_implicit_euler {
        v_0.into()
    } else {
        let c_m = alpha * sc.omt_dt;
        let c_0 = beta.mul_add(sc.omt_dt, one_v);
        let c_p = gamma * sc.omt_dt;
        c_m.mul_add(v_m, c_0.mul_add(v_0, c_p * v_p)).into()
    };
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn assemble_interior_local_x4<S: Simd>(
    simd: S,
    view: &StepDiffusionViewX4<'_>,
    sc: StepConsts,
    stencils: &[StencilNode],
    v_curr: &[[f64; 4]],
    out: &mut TridiagOutX4<'_>,
) {
    let zero_v = f64x4::splat(simd, 0.0);
    let min_lv_sq_v = f64x4::splat(simd, view.min_lv_sq);
    let max_lv_sq_v = f64x4::splat(simd, view.max_lv_sq);
    let mut v_m = f64x4::simd_from(simd, v_curr[0]);
    let mut v_0 = f64x4::simd_from(simd, v_curr[1]);

    if view.eta == 0.0 {
        let theta_prime_v = f64x4::simd_from(simd, view.theta_prime);
        let clamped_var = theta_prime_v.max(zero_v).clamp(min_lv_sq_v, max_lv_sq_v);
        for (j, st) in stencils.iter().enumerate() {
            let v_p = f64x4::simd_from(simd, v_curr[j + 2]);
            fill_interior_node_fast_x4(
                simd,
                j,
                clamped_var * view.half_x_sq[j],
                st,
                sc,
                v_m,
                v_0,
                v_p,
                out,
            );
            v_m = v_0;
            v_0 = v_p;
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
        for (j, st) in stencils.iter().enumerate() {
            let h = view.half_x_sq[j];
            let a = if h == 0.0 {
                zero_v
            } else {
                eval_ssvi_diffusion_node_x4(simd, &hoisted, view.y_dupire[j], y_s[j], h)
            };
            let v_p = f64x4::simd_from(simd, v_curr[j + 2]);
            fill_interior_node_fast_x4(simd, j, a, st, sc, v_m, v_0, v_p, out);
            v_m = v_0;
            v_0 = v_p;
        }
    } else {
        for (j, st) in stencils.iter().enumerate() {
            let h = view.half_x_sq[j];
            let a = if h == 0.0 {
                zero_v
            } else {
                let yd = view.y_dupire[j];
                eval_ssvi_diffusion_node_x4(simd, &hoisted, yd, yd, h)
            };
            let v_p = f64x4::simd_from(simd, v_curr[j + 2]);
            fill_interior_node_fast_x4(simd, j, a, st, sc, v_m, v_0, v_p, out);
            v_m = v_0;
            v_0 = v_p;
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
    // Montgomery batching in the negative wing replaces two divisions (`1/r` and `1/(r - rp)`)
    // with one division `1 / (r * (r - rp))` while keeping cancellation-free accuracy for |rho| < 1.
    let (r_plus_rp, inv_r) = if c.rho * ys >= 0.0 {
        (r + rp, c.one_v / r)
    } else {
        let r_minus_rp = r - rp;
        let inv_prod = c.one_v / (r * r_minus_rp);
        let r_plus = (p * p).mul_add(c.one_m_rho2_v, c.two_v.mul_add(rp, c.one_v)) * (r * inv_prod);
        (r_plus, r_minus_rp * inv_prod)
    };
    let w = (c.half_theta * (c.one_v + r_plus_rp)).max(c.theta_floor_v);
    let z_over_r = z * inv_r;
    let rho_plus_zor = c.rho_v + z_over_r;
    let dw_dy = c.half_theta_phi * rho_plus_zor;
    let inv_r2 = inv_r * inv_r;
    let d2w_dy2 = c.half_theta_phi2_omr2 * inv_r2 * inv_r;
    let dw_dt =
        c.half_theta_prime * (c.one_v + (c.one_v + rp) * inv_r + c.lambda_v * p * rho_plus_zor);

    // Exact w^2-scaled butterfly denominator eliminates `1 / w` without changing clamping
    // (w >= THETA_FLOOR = 1e-12 > 0 => w^2 >= 1e-24 > 0).
    let w2 = w * w;
    let neg_half_yd = f64x4::splat(simd, -0.5 * yd);
    let w_term1 = neg_half_yd.mul_add(dw_dy, w);
    let dw_dy_sq = dw_dy * dw_dy;
    let w_plus_q_w2 = c.quarter_v.mul_add(w2, w);
    let g_w2 = (c.quarter_v * dw_dy_sq).mul_add(
        -w_plus_q_w2,
        w_term1.mul_add(w_term1, c.half_v * w2 * d2w_dy2),
    );
    let pure_var = ((w2 * dw_dt.max(c.zero_v)) / g_w2.max(w2 * c.denom_floor_v))
        .clamp(c.min_lv_sq_v, c.max_lv_sq_v);
    pure_var * h
}

/// Reusable per-worker scratch buffers for solving multiple `StickyStrike` anchors simultaneously
/// while sharing a single L1d-resident SSVI-jet evaluation per `(step, vol_chunk4)` and pairing
/// anchor tridiagonal solves two-at-a-time.
#[derive(Debug, Clone, Default)]
pub(super) struct StickyStrikeAnchorWorkspaceX4 {
    jet_c_lin: Vec<[f64; 4]>,
    jet_c_const: Vec<[f64; 4]>,
    jet_dw_dt_pos: Vec<[f64; 4]>,
    v_curr_anchors: Vec<Vec<[f64; 4]>>,
    delta_prev_anchors: Vec<[Vec<f64>; 4]>,
    pair_lower: Vec<[f64; 4]>,
    pair_diag: Vec<[f64; 4]>,
    pair_upper: Vec<[f64; 4]>,
    pair_rhs: Vec<[f64; 4]>,
    pair_v_next: Vec<[f64; 4]>,
    pair_thomas: ThomasWorkspaceX4,
    pub(super) base: PdeWorkspaceX4,
}

impl StickyStrikeAnchorWorkspaceX4 {
    fn ensure_dims(&mut self, m_anchors: usize, n: usize, track_charm: bool) {
        let n_int = n.saturating_sub(2);
        if self.jet_c_lin.len() < n_int {
            self.jet_c_lin.resize(n_int, [0.0; 4]);
            self.jet_c_const.resize(n_int, [0.0; 4]);
            self.jet_dw_dt_pos.resize(n_int, [0.0; 4]);
        }
        if self.pair_lower.len() < n {
            self.pair_lower.resize(n, [0.0; 4]);
            self.pair_diag.resize(n, [0.0; 4]);
            self.pair_upper.resize(n, [0.0; 4]);
            self.pair_rhs.resize(n, [0.0; 4]);
            self.pair_v_next.resize(n, [0.0; 4]);
        }
        if self.v_curr_anchors.len() < m_anchors {
            self.v_curr_anchors.resize_with(m_anchors, Vec::new);
        }
        for v in &mut self.v_curr_anchors[..m_anchors] {
            if v.len() < n {
                v.resize(n, [0.0; 4]);
            }
        }
        if track_charm {
            if self.delta_prev_anchors.len() < m_anchors {
                self.delta_prev_anchors
                    .resize_with(m_anchors, || std::array::from_fn(|_| Vec::new()));
            }
            for lanes in &mut self.delta_prev_anchors[..m_anchors] {
                for dp in lanes {
                    if dp.len() < n {
                        dp.resize(n, 0.0);
                    }
                }
            }
        }
        self.base.ensure_len(n);
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn eval_shared_ssvi_jet_step_x4<S: Simd>(
    simd: S,
    view: &SharedJetStepViewX4<'_>,
    c_lin_out: &mut [[f64; 4]],
    c_const_out: &mut [[f64; 4]],
    dw_dt_pos_out: &mut [[f64; 4]],
) {
    let n_int = view.half_x_sq.len();
    let zero_v = f64x4::splat(simd, 0.0);
    let one_v = f64x4::splat(simd, 1.0);
    let two_v = f64x4::splat(simd, 2.0);
    let half_v = f64x4::splat(simd, 0.5);
    let quarter_v = f64x4::splat(simd, 0.25);
    let theta_floor_v = f64x4::splat(simd, THETA_FLOOR);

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

    for j in 0..n_int {
        if view.half_x_sq[j] == 0.0 {
            c_lin_out[j] = [0.0; 4];
            c_const_out[j] = [1.0; 4];
            dw_dt_pos_out[j] = [0.0; 4];
            continue;
        }
        let ys = view.y_ssvi[j];
        let p = phi_v * ys;
        let z = p + rho_v;
        let r = z.mul_add(z, one_m_rho2_v).sqrt();
        let rp = rho_v * p;
        let (r_plus_rp, inv_r) = if rho * ys >= 0.0 {
            (r + rp, one_v / r)
        } else {
            let r_minus_rp = r - rp;
            let inv_prod = one_v / (r * r_minus_rp);
            let r_plus = (p * p).mul_add(one_m_rho2_v, two_v.mul_add(rp, one_v)) * (r * inv_prod);
            (r_plus, r_minus_rp * inv_prod)
        };
        let w = (half_theta * (one_v + r_plus_rp)).max(theta_floor_v);
        let z_over_r = z * inv_r;
        let rho_plus_zor = rho_v + z_over_r;
        let dw_dy = half_theta_phi * rho_plus_zor;
        let inv_r2 = inv_r * inv_r;
        let d2w_dy2 = half_theta_phi2_omr2 * inv_r2 * inv_r;
        let dw_dt = half_theta_prime * (one_v + (one_v + rp) * inv_r + lambda_v * p * rho_plus_zor);

        let inv_w = one_v / w;
        let c_lin = (-half_v * dw_dy) * inv_w;
        let c_const = (quarter_v * dw_dy * dw_dy).mul_add(-(inv_w + quarter_v), half_v * d2w_dy2);
        c_lin_out[j] = c_lin.into();
        c_const_out[j] = c_const.into();
        dw_dt_pos_out[j] = dw_dt.max(zero_v).into();
    }
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn assemble_tridiag_step_from_jet_x4<S: Simd>(
    simd: S,
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    market: PdeMarket<'_>,
    step: TimeStep,
    rates: StepRates,
    view: &SharedJetStepViewX4<'_>,
    y_dupire_step: &[f64],
    c_lin_slice: &[[f64; 4]],
    c_const_slice: &[[f64; 4]],
    dw_dt_pos_slice: &[[f64; 4]],
    v_curr: &[[f64; 4]],
    out: &mut TridiagOutX4<'_>,
) {
    let t_low = step.t_low;
    let dt = step.t_high - t_low;
    let theta = step.theta;
    let one_minus_theta = 1.0 - theta;
    let sc = StepConsts {
        r_bar: rates.r_bar,
        drift_rate: rates.drift_rate,
        t_dt: theta * dt,
        omt_dt: one_minus_theta * dt,
        is_implicit_euler: one_minus_theta * dt == 0.0,
    };

    assemble_boundaries_x4(simd, problem, grid, market, t_low, sc, v_curr, out);

    let zero_v = f64x4::splat(simd, 0.0);
    let one_v = f64x4::splat(simd, 1.0);
    let denom_floor_v = f64x4::splat(simd, view.denom_floor);
    let min_lv_sq_v = f64x4::splat(simd, view.min_lv_sq);
    let max_lv_sq_v = f64x4::splat(simd, view.max_lv_sq);

    let mut v_m = f64x4::simd_from(simd, v_curr[0]);
    let mut v_0 = f64x4::simd_from(simd, v_curr[1]);
    for (j, st) in grid.stencils.iter().enumerate() {
        let h = view.half_x_sq[j];
        let a = if h == 0.0 {
            zero_v
        } else {
            let c_lin = f64x4::simd_from(simd, c_lin_slice[j]);
            let c_const = f64x4::simd_from(simd, c_const_slice[j]);
            let dw_dt_pos = f64x4::simd_from(simd, dw_dt_pos_slice[j]);
            let term1 = c_lin.mul_add(f64x4::splat(simd, y_dupire_step[j]), one_v);
            let g = term1.mul_add(term1, c_const);
            (dw_dt_pos / g.max(denom_floor_v)).clamp(min_lv_sq_v, max_lv_sq_v) * h
        };
        let v_p = f64x4::simd_from(simd, v_curr[j + 2]);
        fill_interior_node_fast_x4(simd, j, a, st, sc, v_m, v_0, v_p, out);
        v_m = v_0;
        v_0 = v_p;
    }
}

/// Dispatches [`solve_problem_sticky_strike_anchors_x4`] under the cached CPU SIMD `level`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_problem_sticky_strike_anchors_x4_dispatched(
    level: Level,
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    step_rates: &[StepRates],
    geom: &SharedAnchorGeom,
    anchor_y_dupires: &[&[f64]],
    anchor_lvs: &[LocalVolSurface],
    ivs: [&ImpliedVolSurface; 4],
    query_spots: &[f64],
    snapshot_times: &[f64],
    mask: SnapshotMask,
    ws: &mut StickyStrikeAnchorWorkspaceX4,
    outs: &mut [[PdeSnapshotSet; 4]],
) -> Result<(), DomainError> {
    dispatch!(level, simd => solve_problem_sticky_strike_anchors_x4(
        simd,
        problem,
        plan,
        market,
        step_rates,
        geom,
        anchor_y_dupires,
        anchor_lvs,
        ivs,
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
fn solve_problem_sticky_strike_anchors_x4<S: Simd>(
    simd: S,
    problem: &PdeProblem<'_>,
    plan: &FrozenPdePlan,
    market: PdeMarket<'_>,
    step_rates: &[StepRates],
    geom: &SharedAnchorGeom,
    anchor_y_dupires: &[&[f64]],
    anchor_lvs: &[LocalVolSurface],
    ivs: [&ImpliedVolSurface; 4],
    query_spots: &[f64],
    snapshot_times: &[f64],
    mask: SnapshotMask,
    ws: &mut StickyStrikeAnchorWorkspaceX4,
    outs: &mut [[PdeSnapshotSet; 4]],
) -> Result<(), DomainError> {
    let m_anchors = anchor_lvs.len();
    if anchor_y_dupires.len() != m_anchors || outs.len() != m_anchors {
        return Err(DomainError::PdeFailure {
            reason: "sticky-strike shared-jet anchor slice length mismatch",
        });
    }
    if m_anchors == 0 {
        return Ok(());
    }

    let grid = &plan.grid;
    let tg = &plan.time_grid;
    let n = grid.len();
    let n_int = geom.n_int();
    let n_spots = query_spots.len();
    let n_snaps = snapshot_times.len();
    let track_charm = mask.has_charm();

    for anchor_outs in outs.iter_mut() {
        for out in anchor_outs.iter_mut() {
            if out.n_spots != n_spots || out.n_snaps != n_snaps {
                *out = PdeSnapshotSet::zeros(n_spots, n_snaps);
            } else {
                out.zero_out();
            }
        }
    }

    ws.ensure_dims(m_anchors, n, track_charm);

    // Initialize terminal state once in scalar workspace, then splat into every anchor.
    for i in 0..n {
        ws.base.scalar.v_curr[i] = problem
            .payoff
            .cell_average(grid.cell_left[i], grid.cell_right[i]);
    }
    apply_dirichlet_endpoints(
        problem.left_bc,
        problem.right_bc,
        problem.maturity,
        problem.maturity,
        market.discount_curve,
        &mut ws.base.scalar.v_curr[..n],
    );
    if let Some(mat_knot) = tg.maturity_knot() {
        if mat_knot.is_discrete_barrier
            && let Some(bar) = problem.barrier
            && !bar.is_continuous
        {
            let reb_pv = bar.rebate_pv(problem.maturity, problem.maturity, market.discount_curve);
            apply_discrete_barrier_projection(grid, bar, reb_pv, &mut ws.base.scalar.v_curr[..n]);
        }
        if !mat_knot.snapshot_indices.is_empty() {
            for (a, anchor_outs) in outs.iter_mut().enumerate() {
                for (lane, out) in anchor_outs.iter_mut().enumerate() {
                    let snap_vol = SnapshotVol::ShiftedLocal {
                        base: &anchor_lvs[a],
                        iv: ivs[lane],
                    };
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
                            &mut ws.base.scalar,
                            out,
                        );
                    }
                }
            }
        }
    }
    for a in 0..m_anchors {
        for i in 0..n {
            ws.v_curr_anchors[a][i] = [ws.base.scalar.v_curr[i]; 4];
        }
    }

    let mut has_prev = false;
    let mut t_prev = problem.maturity;

    for (step_idx, step) in tg.steps.iter().enumerate() {
        let dt = step.t_high - step.t_low;
        if dt <= 0.0 {
            continue;
        }
        let view = geom.step_shared_jet_view_x4(step_idx, ivs);
        eval_shared_ssvi_jet_step_x4(
            simd,
            &view,
            &mut ws.jet_c_lin[..n_int],
            &mut ws.jet_c_const[..n_int],
            &mut ws.jet_dw_dt_pos[..n_int],
        );

        let need_charm_prev = track_charm
            && step
                .end_knot
                .is_some_and(|ki| !tg.knots[ki].snapshot_indices.is_empty());
        if need_charm_prev {
            has_prev = true;
            t_prev = step.t_high;
        }
        let row_start = step_idx * n_int;
        let row_end = row_start + n_int;
        let mut step_jumped = false;

        let mut a = 0;
        while a + 1 < m_anchors {
            let a0 = a;
            let a1 = a + 1;

            let mut out0 = TridiagOutX4 {
                lower: &mut ws.base.lower[..n],
                diag: &mut ws.base.diag[..n],
                upper: &mut ws.base.upper[..n],
                rhs: &mut ws.base.rhs[..n],
            };
            assemble_tridiag_step_from_jet_x4(
                simd,
                problem,
                grid,
                market,
                *step,
                step_rates[step_idx],
                &view,
                &anchor_y_dupires[a0][row_start..row_end],
                &ws.jet_c_lin[..n_int],
                &ws.jet_c_const[..n_int],
                &ws.jet_dw_dt_pos[..n_int],
                &ws.v_curr_anchors[a0][..n],
                &mut out0,
            );

            let mut out1 = TridiagOutX4 {
                lower: &mut ws.pair_lower[..n],
                diag: &mut ws.pair_diag[..n],
                upper: &mut ws.pair_upper[..n],
                rhs: &mut ws.pair_rhs[..n],
            };
            assemble_tridiag_step_from_jet_x4(
                simd,
                problem,
                grid,
                market,
                *step,
                step_rates[step_idx],
                &view,
                &anchor_y_dupires[a1][row_start..row_end],
                &ws.jet_c_lin[..n_int],
                &ws.jet_c_const[..n_int],
                &ws.jet_dw_dt_pos[..n_int],
                &ws.v_curr_anchors[a1][..n],
                &mut out1,
            );

            if need_charm_prev {
                for anchor in [a0, a1] {
                    for (lane, dp) in ws.delta_prev_anchors[anchor].iter_mut().enumerate() {
                        for i in 0..n {
                            ws.base.scalar.v_curr[i] = ws.v_curr_anchors[anchor][i][lane];
                        }
                        grid.compute_delta(&ws.base.scalar.v_curr[..n], &mut dp[..n]);
                    }
                }
            }

            let sys0 = TridiagSystemX4 {
                lower: &ws.base.lower[..n],
                diag: &ws.base.diag[..n],
                upper: &ws.base.upper[..n],
                rhs: &ws.base.rhs[..n],
            };
            let sys1 = TridiagSystemX4 {
                lower: &ws.pair_lower[..n],
                diag: &ws.pair_diag[..n],
                upper: &ws.pair_upper[..n],
                rhs: &ws.pair_rhs[..n],
            };
            solve_tridiagonal_x4_pair(
                simd,
                sys0,
                sys1,
                &mut ws.base.v_next[..n],
                &mut ws.pair_v_next[..n],
                &mut ws.base.thomas,
                &mut ws.pair_thomas,
            )?;
            std::mem::swap(&mut ws.v_curr_anchors[a0], &mut ws.base.v_next);
            std::mem::swap(&mut ws.v_curr_anchors[a1], &mut ws.pair_v_next);

            if let Some(knot_idx) = step.end_knot {
                let knot = &tg.knots[knot_idx];
                let div_jump = plan.div_jumps[knot_idx].as_deref();
                for anchor in [a0, a1] {
                    std::mem::swap(&mut ws.base.v_curr, &mut ws.v_curr_anchors[anchor]);
                    let jumped = apply_knot_events_x4(
                        simd,
                        problem,
                        grid,
                        knot,
                        div_jump,
                        market,
                        &mut ws.base,
                    );
                    step_jumped |= jumped;
                    if !knot.snapshot_indices.is_empty() {
                        let prev_time = if track_charm
                            && has_prev
                            && !jumped
                            && (t_prev - knot.time) > TIME_TOL
                        {
                            Some(t_prev)
                        } else {
                            None
                        };
                        for (lane, out) in outs[anchor].iter_mut().enumerate() {
                            for i in 0..n {
                                ws.base.scalar.v_curr[i] = ws.base.v_curr[i][lane];
                            }
                            if prev_time.is_some() {
                                ws.base.scalar.delta_prev[..n]
                                    .copy_from_slice(&ws.delta_prev_anchors[anchor][lane][..n]);
                            }
                            let snap_vol = SnapshotVol::ShiftedLocal {
                                base: &anchor_lvs[anchor],
                                iv: ivs[lane],
                            };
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
                                    &mut ws.base.scalar,
                                    out,
                                );
                            }
                        }
                    }
                    std::mem::swap(&mut ws.base.v_curr, &mut ws.v_curr_anchors[anchor]);
                }
            }

            a += 2;
        }

        if a < m_anchors {
            let mut out0 = TridiagOutX4 {
                lower: &mut ws.base.lower[..n],
                diag: &mut ws.base.diag[..n],
                upper: &mut ws.base.upper[..n],
                rhs: &mut ws.base.rhs[..n],
            };
            assemble_tridiag_step_from_jet_x4(
                simd,
                problem,
                grid,
                market,
                *step,
                step_rates[step_idx],
                &view,
                &anchor_y_dupires[a][row_start..row_end],
                &ws.jet_c_lin[..n_int],
                &ws.jet_c_const[..n_int],
                &ws.jet_dw_dt_pos[..n_int],
                &ws.v_curr_anchors[a][..n],
                &mut out0,
            );

            if need_charm_prev {
                for (lane, dp) in ws.delta_prev_anchors[a].iter_mut().enumerate() {
                    for i in 0..n {
                        ws.base.scalar.v_curr[i] = ws.v_curr_anchors[a][i][lane];
                    }
                    grid.compute_delta(&ws.base.scalar.v_curr[..n], &mut dp[..n]);
                }
            }

            solve_tridiagonal_x4(
                simd,
                &ws.base.lower[..n],
                &ws.base.diag[..n],
                &ws.base.upper[..n],
                &ws.base.rhs[..n],
                &mut ws.base.v_next[..n],
                &mut ws.base.thomas,
            )?;
            std::mem::swap(&mut ws.v_curr_anchors[a], &mut ws.base.v_next);

            if let Some(knot_idx) = step.end_knot {
                let knot = &tg.knots[knot_idx];
                std::mem::swap(&mut ws.base.v_curr, &mut ws.v_curr_anchors[a]);
                let jumped = apply_knot_events_x4(
                    simd,
                    problem,
                    grid,
                    knot,
                    plan.div_jumps[knot_idx].as_deref(),
                    market,
                    &mut ws.base,
                );
                step_jumped |= jumped;
                if !knot.snapshot_indices.is_empty() {
                    let prev_time =
                        if track_charm && has_prev && !jumped && (t_prev - knot.time) > TIME_TOL {
                            Some(t_prev)
                        } else {
                            None
                        };
                    for (lane, out) in outs[a].iter_mut().enumerate() {
                        for i in 0..n {
                            ws.base.scalar.v_curr[i] = ws.base.v_curr[i][lane];
                        }
                        if prev_time.is_some() {
                            ws.base.scalar.delta_prev[..n]
                                .copy_from_slice(&ws.delta_prev_anchors[a][lane][..n]);
                        }
                        let snap_vol = SnapshotVol::ShiftedLocal {
                            base: &anchor_lvs[a],
                            iv: ivs[lane],
                        };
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
                                &mut ws.base.scalar,
                                out,
                            );
                        }
                    }
                }
                std::mem::swap(&mut ws.base.v_curr, &mut ws.v_curr_anchors[a]);
            }
        }

        if step_jumped {
            has_prev = false;
        }
    }

    Ok(())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_knot_events_x4<S: Simd>(
    simd: S,
    problem: &PdeProblem<'_>,
    grid: &SpatialGrid,
    knot: &TimeKnot,
    div_jump: Option<&[DividendJumpNode]>,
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

    if let Some(jump_nodes) = div_jump {
        let reb_pv = problem.barrier.map_or(0.0, |b| {
            b.rebate_pv(knot.time, problem.maturity, market.discount_curve)
        });
        let v_curr = &ws.v_curr[..n];
        let slopes = &mut ws.slopes[..n];
        pchip_slopes_x4(simd, grid, v_curr, slopes);

        let v_next = &mut ws.v_next[..n];
        for (dst, node) in v_next.iter_mut().zip(jump_nodes) {
            if node.knocked_continuous {
                *dst = [reb_pv; 4];
            } else {
                let k = node.interp.i;
                let y0 = f64x4::simd_from(simd, v_curr[k]);
                let m0 = f64x4::simd_from(simd, slopes[k]);
                let y1 = f64x4::simd_from(simd, v_curr[k + 1]);
                let m1 = f64x4::simd_from(simd, slopes[k + 1]);
                let h00 = f64x4::splat(simd, node.interp.h00);
                let h10 = f64x4::splat(simd, node.interp.h10_h);
                let h01 = f64x4::splat(simd, node.interp.h01);
                let h11 = f64x4::splat(simd, node.interp.h11_h);
                *dst = h00
                    .mul_add(y0, h10.mul_add(m0, h01.mul_add(y1, h11 * m1)))
                    .into();
            }
        }
        if let BoundaryCondition::DirichletRebate { rebate, timing } = problem.left_bc {
            let reb = eval_rebate_pv(
                rebate,
                timing,
                knot.time,
                problem.maturity,
                market.discount_curve,
            );
            v_next[0] = [reb; 4];
        }
        if let BoundaryCondition::DirichletRebate { rebate, timing } = problem.right_bc {
            let reb = eval_rebate_pv(
                rebate,
                timing,
                knot.time,
                problem.maturity,
                market.discount_curve,
            );
            v_next[n - 1] = [reb; 4];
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sticky_strike_shared_jet_x4_matches_scalar_across_anchors() {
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
        let iv_smile = ImpliedVolSurface::reference_equity_smile(flat_vol).unwrap();
        let mkt_base = MarketData {
            spot,
            discount_curve: discount.clone(),
            borrow_curve: borrow.clone(),
            dividends: divs.clone(),
            flat_vol,
            vol_surface: Some(iv_smile.clone()),
        };
        let lv_base = LocalVolSurface::from_market(
            iv_smile,
            &mkt_base,
            VolStickyRule::StickyStrike,
            LocalVolConfig::DEFAULT,
        )
        .unwrap();
        let anchor_spots = [70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0];
        let anchor_lvs: Vec<LocalVolSurface> = anchor_spots
            .iter()
            .map(|&a| lv_base.reanchor(Spot::new(a).unwrap()).unwrap())
            .collect();
        let query_spots = [72.0, 88.5, 100.0, 114.3, 132.0];
        let snaps = [0.0, 0.4, 1.0];
        let vols = [0.12, 0.22, 0.35, 0.55];
        let shifted_ivs = precompute_shifted_ivs(&lv_base, &vols);
        let iv_refs = [
            &shifted_ivs[0],
            &shifted_ivs[1],
            &shifted_ivs[2],
            &shifted_ivs[3],
        ];

        let p_vanilla = plain_problem(TerminalPayoff::Vanilla(OptionType::Call, strike), mat);
        let p_digital = plain_problem(TerminalPayoff::Digital(OptionType::Put, strike), mat);
        let dao = BarrierOption::new(
            OptionType::Put,
            BarrierKind::DownAndOut,
            Strike::new(strike).unwrap(),
            BarrierLevel::new(80.0).unwrap(),
            TimeToMaturity::new(mat).unwrap(),
            BarrierMonitoring::Continuous,
            NonNegativeF64::new(3.0, "rebate").unwrap(),
            RebateTiming::AtHit,
        )
        .unwrap();
        let BarrierProblems::KnockOut(p_dao) = barrier_problems(&dao) else {
            panic!("expected knock-out");
        };
        let uao = BarrierOption::new(
            OptionType::Call,
            BarrierKind::UpAndOut,
            Strike::new(98.0).unwrap(),
            BarrierLevel::new(118.0).unwrap(),
            TimeToMaturity::new(0.5).unwrap(),
            BarrierMonitoring::Continuous,
            NonNegativeF64::ZERO,
            RebateTiming::AtExpiry,
        )
        .unwrap();
        let BarrierProblems::KnockOut(p_uao) = barrier_problems(&uao) else {
            panic!("expected knock-out");
        };
        let disc = BarrierOption::new(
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
        let BarrierProblems::KnockOut(p_disc) = barrier_problems(&disc) else {
            panic!("expected knock-out");
        };

        let cases = [
            (
                "vanilla_floor",
                &p_vanilla,
                strike,
                DividendPolicy::FlooredCash,
            ),
            (
                "digital_floor",
                &p_digital,
                strike,
                DividendPolicy::FlooredCash,
            ),
            (
                "dao_athit_floor",
                &p_dao,
                strike,
                DividendPolicy::FlooredCash,
            ),
            ("uao_cont_floor", &p_uao, 98.0, DividendPolicy::FlooredCash),
            (
                "disc_uao_prop",
                &p_disc,
                strike,
                DividendPolicy::proportional_tail_default(),
            ),
        ];

        for (label, problem, k, policy) in cases {
            let cfg = PdeConfig::new(60, 30, 16, 4, 0.15, policy).unwrap();
            let pde_mkt = PdeMarket {
                vol: PdeVol::Local {
                    surface: &lv_base,
                    ref_vol: lv_base.representative_vol() + 0.30,
                },
                discount_curve: &discount,
                borrow_curve: &borrow,
                dividends: divs.as_slice(),
                dividend_policy: policy,
            };
            let plan = build_plan(problem, k, pde_mkt, &query_spots, &snaps, cfg).unwrap();
            let step_rates = precompute_step_rates(&plan, pde_mkt);
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            let shared_geom = lv_base.build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times);
            let anchor_y_dupires: Vec<Vec<f64>> = anchor_lvs
                .iter()
                .map(|lv_a| shared_geom.materialize_anchor_y_dupire(lv_a.scenario_spot().value()))
                .collect();
            let y_dup_refs: Vec<&[f64]> = anchor_y_dupires.iter().map(Vec::as_slice).collect();

            let mut ws_scalar = PdeWorkspace::new();
            let mut refs: Vec<[PdeSnapshotSet; 4]> = (0..anchor_lvs.len())
                .map(|_| {
                    std::array::from_fn(|_| PdeSnapshotSet::zeros(query_spots.len(), snaps.len()))
                })
                .collect();
            for a in 0..anchor_lvs.len() {
                for lane in 0..4 {
                    let overrides = SolveOverrides {
                        step_rates: Some(&step_rates),
                        lv_cached: Some(CachedLocalVol {
                            source: CachedLocalSource::MaterializedAnchor {
                                geom: &shared_geom,
                                y_dupire: y_dup_refs[a],
                            },
                            iv: iv_refs[lane],
                            base: &anchor_lvs[a],
                        }),
                        mask: SnapshotMask::ALL,
                    };
                    solve_problem_with_plan_core(
                        problem,
                        &plan,
                        pde_mkt,
                        &query_spots,
                        &snaps,
                        overrides,
                        &mut ws_scalar,
                        &mut refs[a][lane],
                    )
                    .unwrap();
                }
            }

            for level in [Level::new(), Level::baseline()] {
                let mut ws_x4 = StickyStrikeAnchorWorkspaceX4::default();
                let mut outs: Vec<[PdeSnapshotSet; 4]> = (0..anchor_lvs.len())
                    .map(|_| {
                        std::array::from_fn(|_| {
                            PdeSnapshotSet::zeros(query_spots.len(), snaps.len())
                        })
                    })
                    .collect();
                solve_problem_sticky_strike_anchors_x4_dispatched(
                    level,
                    problem,
                    &plan,
                    pde_mkt,
                    &step_rates,
                    &shared_geom,
                    &y_dup_refs,
                    &anchor_lvs,
                    iv_refs,
                    &query_spots,
                    &snaps,
                    SnapshotMask::ALL,
                    &mut ws_x4,
                    &mut outs,
                )
                .unwrap();

                for a in 0..anchor_lvs.len() {
                    for lane in 0..4 {
                        for idx in 0..refs[a][lane].pv.len() {
                            assert_close(
                                &format!("{label} a={a} lane={lane} pv[{idx}]"),
                                outs[a][lane].pv[idx],
                                refs[a][lane].pv[idx],
                            );
                            assert_close(
                                &format!("{label} a={a} lane={lane} delta[{idx}]"),
                                outs[a][lane].delta[idx],
                                refs[a][lane].delta[idx],
                            );
                            assert_close(
                                &format!("{label} a={a} lane={lane} gamma[{idx}]"),
                                outs[a][lane].gamma[idx],
                                refs[a][lane].gamma[idx],
                            );
                            // `theta` multiplies `gamma` by `0.5 * sigma_loc^2 * S^2` (up to ~2.4e4
                            // at `max_local_vol = 2.5`), amplifying sub-1e-15 gamma ULPs to ~1e-11.
                            let th_got = outs[a][lane].theta[idx];
                            let th_ref = refs[a][lane].theta[idx];
                            let th_tol = 2e-11_f64.max(1e-11 * th_ref.abs());
                            assert!(
                                (th_got - th_ref).abs() <= th_tol,
                                "{label} a={a} lane={lane} theta[{idx}]: got={th_got}, ref={th_ref}, diff={}",
                                (th_got - th_ref).abs()
                            );
                            assert_close(
                                &format!("{label} a={a} lane={lane} charm[{idx}]"),
                                outs[a][lane].charm[idx],
                                refs[a][lane].charm[idx],
                            );
                        }
                    }
                }
            }
        }
    }
}

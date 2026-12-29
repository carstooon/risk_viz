//! Frozen-grid volatility sweeps (single-anchor and multi-anchor `StickyStrike` shared-jet)
//! dispatching 4-wide lockstep SIMD chunks across Rayon workers.

use rayon::prelude::*;

use crate::{
    DomainError,
    instrument::Instrument,
    pde::{
        config::{PdeConfig, PdeMarket, PdeSnapshotSet, PdeVol, PdeWorkspace, SnapshotMask},
        problem::{
            BarrierProblems, PdeProblem, RcPutArena, TerminalPayoff, barrier_problems,
            plain_problem,
        },
        simd_x4::{
            PdeWorkspaceX4, SimdSolveCtx, StepVolSourceX4, StickyStrikeAnchorWorkspaceX4,
            solve_problem_sticky_strike_anchors_x4_dispatched, solve_problem_x4_dispatched,
        },
        solver::{
            CachedLocalSource, CachedLocalVol, FrozenPdePlan, SolveOverrides, StepRates,
            build_plan, precompute_shifted_ivs, precompute_step_rates,
            solve_problem_with_plan_core,
        },
    },
    portfolio::RiskMetric,
    vol::{
        implied::ImpliedVolSurface,
        local_vol::{FrozenLocalVolGeom, LocalVolSurface, SharedAnchorGeom, VolStickyRule},
    },
};

/// Output target for [`accumulate_instrument_vol_sweep_frozen`].
pub(crate) enum VolSweepTarget<'a> {
    /// Accumulate both `PV` and `Delta` grids for cross-row vol finite differences (`Vega`/`Vanna`/`Volga`).
    PvAndDelta {
        pv_grid: &'a mut [f64],
        delta_grid: &'a mut [f64],
        mask: SnapshotMask,
    },
    /// Accumulate one or more base metrics (`Pv`, `Delta`, `Gamma`, `Charm`, `Theta`) across all
    /// vol rows in a single PDE sweep.
    BaseMetrics {
        metrics: &'a [RiskMetric],
        out_grids: &'a mut [Vec<f64>],
    },
}

/// Shared parameters for a frozen-grid volatility sweep.
#[derive(Clone, Copy)]
pub(crate) struct VolSweepSpec<'a> {
    pub(crate) base_market: PdeMarket<'a>,
    pub(crate) vols: &'a [f64],
    pub(crate) query_spots: &'a [f64],
    pub(crate) config: PdeConfig,
}

#[derive(Clone, Copy)]
struct VolSweepCtx<'a> {
    spec: VolSweepSpec<'a>,
    m_max: PdeMarket<'a>,
}

/// Evaluates an [`Instrument`] across multiple volatilities on a single **frozen** spatial and
/// temporal grid sized at `max_vol`, avoiding `N_y - 1` redundant grid constructions and
/// eliminating moving-grid discretization noise across volatility rows.
pub(crate) fn accumulate_instrument_vol_sweep_frozen(
    instrument: &Instrument,
    spec: VolSweepSpec<'_>,
    qty: f64,
    target: &mut VolSweepTarget<'_>,
) -> Result<(), DomainError> {
    if spec.vols.is_empty() {
        return Ok(());
    }
    let max_vol = spec
        .vols
        .iter()
        .copied()
        .fold(spec.base_market.vol.ref_vol(), f64::max);
    let max_ref_vol = match spec.base_market.vol {
        PdeVol::Flat(_) => max_vol,
        PdeVol::Local { surface, .. } => {
            let base = surface.iv_surface().base_atm_vol_raw();
            let shift = (max_vol - base).max(0.0);
            surface.representative_vol() + shift
        }
    };
    let sweep = VolSweepCtx {
        spec,
        m_max: PdeMarket {
            vol: PdeVol::Flat(max_ref_vol),
            ..spec.base_market
        },
    };

    match instrument {
        Instrument::Vanilla {
            option_type,
            strike,
            maturity,
        } => {
            let problem = plain_problem(
                TerminalPayoff::Vanilla(*option_type, strike.value()),
                maturity.years(),
            );
            sweep_single_problem_frozen(&problem, strike.value(), &sweep, qty, target)
        }
        Instrument::Digital {
            option_type,
            strike,
            maturity,
        } => {
            let problem = plain_problem(
                TerminalPayoff::Digital(*option_type, strike.value()),
                maturity.years(),
            );
            sweep_single_problem_frozen(&problem, strike.value(), &sweep, qty, target)
        }
        Instrument::Barrier(bar) => {
            let k = bar.strike().value();
            match barrier_problems(bar) {
                BarrierProblems::KnockOut(problem) => {
                    sweep_single_problem_frozen(&problem, k, &sweep, qty, target)
                }
                BarrierProblems::KnockIn { vanilla, out_adj } => {
                    sweep_single_problem_frozen(&vanilla, k, &sweep, qty, target)?;
                    sweep_single_problem_frozen(&out_adj, k, &sweep, -qty, target)
                }
            }
        }
        Instrument::ReverseConvertible(rc) => {
            let embedded = rc.embedded_put();
            accumulate_instrument_vol_sweep_frozen(&embedded, spec, -qty * rc.put_ratio(), target)?;
            // Deterministic bond + coupons have zero vol sensitivity (no effect on PvAndDelta
            // vol differences), but contribute to PV and Theta in BaseMetrics sweeps.
            if let VolSweepTarget::BaseMetrics { metrics, out_grids } = target {
                let (bond_pv, bond_theta) =
                    rc.bond_pv_theta_at(spec.base_market.discount_curve, 0.0);
                for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                    let add = match metric {
                        RiskMetric::Pv => qty * bond_pv,
                        RiskMetric::Theta => qty * bond_theta,
                        RiskMetric::Delta
                        | RiskMetric::Gamma
                        | RiskMetric::Vega
                        | RiskMetric::Vanna
                        | RiskMetric::Volga
                        | RiskMetric::Charm => 0.0,
                    };
                    if add != 0.0 {
                        for cell in out_grid.iter_mut() {
                            *cell += add;
                        }
                    }
                }
            }
            Ok(())
        }
    }
}

#[inline]
fn extract_metric(metric: RiskMetric, buf: &PdeSnapshotSet, ix: usize) -> f64 {
    match metric {
        RiskMetric::Pv => buf.pv[ix],
        RiskMetric::Delta => buf.delta[ix],
        RiskMetric::Gamma => buf.gamma[ix],
        RiskMetric::Charm => buf.charm[ix],
        RiskMetric::Theta => buf.theta[ix],
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => 0.0,
    }
}

enum RowTask<T> {
    Simd4 { vol_base: usize, dst: T },
    Scalar { vol_idx: usize, dst: T },
}

#[derive(Clone, Copy)]
struct FrozenSweepRunner<'a> {
    problem: &'a PdeProblem<'a>,
    plan: &'a FrozenPdePlan,
    sweep: &'a VolSweepCtx<'a>,
    step_rates: &'a [StepRates],
    lv_geom: Option<&'a FrozenLocalVolGeom>,
    shifted_ivs: Option<&'a [ImpliedVolSurface]>,
    mask: SnapshotMask,
    simd_level: fearless_simd::Level,
}

impl FrozenSweepRunner<'_> {
    fn solve_row(
        self,
        row_idx: usize,
        sigma: f64,
        ws: &mut PdeWorkspace,
        buf: &mut PdeSnapshotSet,
    ) -> Result<(), DomainError> {
        let snaps = [0.0];
        if let (PdeVol::Local { surface, .. }, Some(geom), Some(ivs)) = (
            self.sweep.spec.base_market.vol,
            self.lv_geom,
            self.shifted_ivs,
        ) {
            let overrides = SolveOverrides {
                step_rates: Some(self.step_rates),
                lv_cached: Some(CachedLocalVol {
                    source: CachedLocalSource::Frozen(geom),
                    iv: &ivs[row_idx],
                    base: surface,
                }),
                mask: self.mask,
            };
            solve_problem_with_plan_core(
                self.problem,
                self.plan,
                self.sweep.spec.base_market,
                self.sweep.spec.query_spots,
                &snaps,
                overrides,
                ws,
                buf,
            )
        } else {
            let m = PdeMarket {
                vol: PdeVol::Flat(sigma),
                ..self.sweep.spec.base_market
            };
            let overrides = SolveOverrides {
                step_rates: Some(self.step_rates),
                lv_cached: None,
                mask: self.mask,
            };
            solve_problem_with_plan_core(
                self.problem,
                self.plan,
                m,
                self.sweep.spec.query_spots,
                &snaps,
                overrides,
                ws,
                buf,
            )
        }
    }

    fn solve_chunk4(
        self,
        vol_base: usize,
        vols: &[f64],
        ws: &mut PdeWorkspaceX4,
        outs: &mut [PdeSnapshotSet; 4],
    ) -> Result<(), DomainError> {
        let snaps = [0.0];
        let vol_src = if let (PdeVol::Local { surface, .. }, Some(geom), Some(ivs)) = (
            self.sweep.spec.base_market.vol,
            self.lv_geom,
            self.shifted_ivs,
        ) {
            StepVolSourceX4::FrozenLocal {
                geom,
                ivs: [
                    &ivs[vol_base],
                    &ivs[vol_base + 1],
                    &ivs[vol_base + 2],
                    &ivs[vol_base + 3],
                ],
                base: surface,
            }
        } else {
            StepVolSourceX4::Flat([
                vols[vol_base],
                vols[vol_base + 1],
                vols[vol_base + 2],
                vols[vol_base + 3],
            ])
        };
        let ctx = SimdSolveCtx {
            problem: self.problem,
            plan: self.plan,
            market: self.sweep.spec.base_market,
            step_rates: self.step_rates,
            query_spots: self.sweep.spec.query_spots,
            snapshot_times: &snaps,
            mask: self.mask,
        };
        solve_problem_x4_dispatched(self.simd_level, &ctx, vol_src, ws, outs)
    }
}

fn init_x4_worker(nx: usize) -> (PdeWorkspaceX4, [PdeSnapshotSet; 4]) {
    (
        PdeWorkspaceX4::new(),
        std::array::from_fn(|_| PdeSnapshotSet::zeros(nx, 1)),
    )
}

fn push_tasks_1<'a>(tasks: &mut Vec<RowTask<&'a mut [f64]>>, g0: &'a mut [f64], nx: usize) {
    let mut c4 = g0.chunks_exact_mut(4 * nx);
    let mut vol_idx = 0;
    for s0 in c4.by_ref() {
        tasks.push(RowTask::Simd4 {
            vol_base: vol_idx,
            dst: s0,
        });
        vol_idx += 4;
    }
    for s0 in c4.into_remainder().chunks_exact_mut(nx) {
        tasks.push(RowTask::Scalar { vol_idx, dst: s0 });
        vol_idx += 1;
    }
}

fn push_tasks_2<'a>(
    tasks: &mut Vec<RowTask<(&'a mut [f64], &'a mut [f64])>>,
    g0: &'a mut [f64],
    g1: &'a mut [f64],
    nx: usize,
) {
    let mut c0 = g0.chunks_exact_mut(4 * nx);
    let mut c1 = g1.chunks_exact_mut(4 * nx);
    let mut vol_idx = 0;
    for (s0, s1) in c0.by_ref().zip(c1.by_ref()) {
        tasks.push(RowTask::Simd4 {
            vol_base: vol_idx,
            dst: (s0, s1),
        });
        vol_idx += 4;
    }
    for (s0, s1) in c0
        .into_remainder()
        .chunks_exact_mut(nx)
        .zip(c1.into_remainder().chunks_exact_mut(nx))
    {
        tasks.push(RowTask::Scalar {
            vol_idx,
            dst: (s0, s1),
        });
        vol_idx += 1;
    }
}

type SliceTriple<'a> = (&'a mut [f64], &'a mut [f64], &'a mut [f64]);

fn push_tasks_3<'a>(
    tasks: &mut Vec<RowTask<SliceTriple<'a>>>,
    g0: &'a mut [f64],
    g1: &'a mut [f64],
    g2: &'a mut [f64],
    nx: usize,
) {
    let mut c0 = g0.chunks_exact_mut(4 * nx);
    let mut c1 = g1.chunks_exact_mut(4 * nx);
    let mut c2 = g2.chunks_exact_mut(4 * nx);
    let mut vol_idx = 0;
    for ((s0, s1), s2) in c0.by_ref().zip(c1.by_ref()).zip(c2.by_ref()) {
        tasks.push(RowTask::Simd4 {
            vol_base: vol_idx,
            dst: (s0, s1, s2),
        });
        vol_idx += 4;
    }
    for ((s0, s1), s2) in c0
        .into_remainder()
        .chunks_exact_mut(nx)
        .zip(c1.into_remainder().chunks_exact_mut(nx))
        .zip(c2.into_remainder().chunks_exact_mut(nx))
    {
        tasks.push(RowTask::Scalar {
            vol_idx,
            dst: (s0, s1, s2),
        });
        vol_idx += 1;
    }
}

#[inline]
fn accum_metric_row(metric: RiskMetric, buf: &PdeSnapshotSet, scale: f64, dst: &mut [f64]) {
    for (ix, cell) in dst.iter_mut().enumerate() {
        *cell += scale * extract_metric(metric, buf, ix);
    }
}

#[inline]
fn accum_metric_chunk4(
    metric: RiskMetric,
    outs: &[PdeSnapshotSet; 4],
    scale: f64,
    nx: usize,
    dst: &mut [f64],
) {
    for (lane, out) in outs.iter().enumerate() {
        accum_metric_row(metric, out, scale, &mut dst[lane * nx..(lane + 1) * nx]);
    }
}

fn sweep_base_metrics(
    runner: FrozenSweepRunner<'_>,
    vols: &[f64],
    nx: usize,
    scale: f64,
    metrics: &[RiskMetric],
    out_grids: &mut [Vec<f64>],
) -> Result<(), DomainError> {
    let init_buf = || init_x4_worker(nx);
    match out_grids {
        [g0] => {
            let m0 = metrics[0];
            let mut tasks = Vec::new();
            push_tasks_1(&mut tasks, g0, nx);
            tasks
                .into_par_iter()
                .try_for_each_init(init_buf, |(ws, bufs), task| match task {
                    RowTask::Simd4 { vol_base, dst } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        accum_metric_chunk4(m0, bufs, scale, nx, dst);
                        Ok(())
                    }
                    RowTask::Scalar { vol_idx, dst } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        accum_metric_row(m0, &bufs[0], scale, dst);
                        Ok(())
                    }
                })
        }
        [g0, g1] => {
            let (m0, m1) = (metrics[0], metrics[1]);
            let mut tasks = Vec::new();
            push_tasks_2(&mut tasks, g0, g1, nx);
            tasks
                .into_par_iter()
                .try_for_each_init(init_buf, |(ws, bufs), task| match task {
                    RowTask::Simd4 {
                        vol_base,
                        dst: (r0, r1),
                    } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        accum_metric_chunk4(m0, bufs, scale, nx, r0);
                        accum_metric_chunk4(m1, bufs, scale, nx, r1);
                        Ok(())
                    }
                    RowTask::Scalar {
                        vol_idx,
                        dst: (r0, r1),
                    } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        accum_metric_row(m0, &bufs[0], scale, r0);
                        accum_metric_row(m1, &bufs[0], scale, r1);
                        Ok(())
                    }
                })
        }
        [g0, g1, g2] => {
            let (m0, m1, m2) = (metrics[0], metrics[1], metrics[2]);
            let mut tasks = Vec::new();
            push_tasks_3(&mut tasks, g0, g1, g2, nx);
            tasks
                .into_par_iter()
                .try_for_each_init(init_buf, |(ws, bufs), task| match task {
                    RowTask::Simd4 {
                        vol_base,
                        dst: (r0, r1, r2),
                    } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        accum_metric_chunk4(m0, bufs, scale, nx, r0);
                        accum_metric_chunk4(m1, bufs, scale, nx, r1);
                        accum_metric_chunk4(m2, bufs, scale, nx, r2);
                        Ok(())
                    }
                    RowTask::Scalar {
                        vol_idx,
                        dst: (r0, r1, r2),
                    } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        accum_metric_row(m0, &bufs[0], scale, r0);
                        accum_metric_row(m1, &bufs[0], scale, r1);
                        accum_metric_row(m2, &bufs[0], scale, r2);
                        Ok(())
                    }
                })
        }
        _ => {
            let mut ws = PdeWorkspace::new();
            let mut buf = PdeSnapshotSet::zeros(nx, 1);
            for (row_idx, &sigma) in vols.iter().enumerate() {
                runner.solve_row(row_idx, sigma, &mut ws, &mut buf)?;
                let row = row_idx * nx;
                for (&metric, out_grid) in metrics.iter().zip(out_grids.iter_mut()) {
                    for ix in 0..nx {
                        out_grid[row + ix] += scale * extract_metric(metric, &buf, ix);
                    }
                }
            }
            Ok(())
        }
    }
}

fn sweep_single_problem_frozen(
    problem: &PdeProblem<'_>,
    strike: f64,
    sweep: &VolSweepCtx<'_>,
    scale: f64,
    target: &mut VolSweepTarget<'_>,
) -> Result<(), DomainError> {
    let snaps = [0.0];
    let nx = sweep.spec.query_spots.len();
    let plan = build_plan(
        problem,
        strike,
        sweep.m_max,
        sweep.spec.query_spots,
        &snaps,
        sweep.spec.config,
    )?;

    let vols = sweep.spec.vols;
    let step_rates = precompute_step_rates(&plan, sweep.spec.base_market);
    let simd_level = fearless_simd::Level::new();
    let (lv_geom, shifted_ivs) = match sweep.spec.base_market.vol {
        PdeVol::Flat(_) => (None, None),
        PdeVol::Local { surface, .. } => {
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            (
                Some(surface.build_frozen_geom(&plan.grid.nodes, &step_mid_times)),
                Some(precompute_shifted_ivs(surface, vols)),
            )
        }
    };

    match target {
        VolSweepTarget::PvAndDelta {
            pv_grid,
            delta_grid,
            mask,
        } => {
            let mask = *mask;
            let runner = FrozenSweepRunner {
                problem,
                plan: &plan,
                sweep,
                step_rates: &step_rates,
                lv_geom: lv_geom.as_ref(),
                shifted_ivs: shifted_ivs.as_deref(),
                mask,
                simd_level,
            };
            let mut tasks = Vec::new();
            push_tasks_2(&mut tasks, pv_grid, delta_grid, nx);
            tasks.into_par_iter().try_for_each_init(
                || init_x4_worker(nx),
                |(ws, bufs), task| match task {
                    RowTask::Simd4 {
                        vol_base,
                        dst: (pv_chunk, delta_chunk),
                    } => {
                        runner.solve_chunk4(vol_base, vols, ws, bufs)?;
                        if mask.has_pv() {
                            accum_metric_chunk4(RiskMetric::Pv, bufs, scale, nx, pv_chunk);
                        }
                        if mask.has_delta() {
                            accum_metric_chunk4(RiskMetric::Delta, bufs, scale, nx, delta_chunk);
                        }
                        Ok(())
                    }
                    RowTask::Scalar {
                        vol_idx,
                        dst: (pv_row, delta_row),
                    } => {
                        runner.solve_row(vol_idx, vols[vol_idx], &mut ws.scalar, &mut bufs[0])?;
                        if mask.has_pv() {
                            accum_metric_row(RiskMetric::Pv, &bufs[0], scale, pv_row);
                        }
                        if mask.has_delta() {
                            accum_metric_row(RiskMetric::Delta, &bufs[0], scale, delta_row);
                        }
                        Ok(())
                    }
                },
            )
        }
        VolSweepTarget::BaseMetrics { metrics, out_grids } => {
            let runner = FrozenSweepRunner {
                problem,
                plan: &plan,
                sweep,
                step_rates: &step_rates,
                lv_geom: lv_geom.as_ref(),
                shifted_ivs: shifted_ivs.as_deref(),
                mask: SnapshotMask::for_base_metrics(metrics),
                simd_level,
            };
            sweep_base_metrics(runner, vols, nx, scale, metrics, out_grids)
        }
    }
}

// ============================================================================
// Flat multi-anchor SpotVsVol sweep
// ============================================================================

/// Flat multi-anchor output target with layout `grid[(anchor_idx * ny + vol_idx) * nx + spot_idx]`.
pub(crate) enum MultiAnchorSweepTarget<'a> {
    PvAndDelta {
        pv_grids: &'a mut [f64],
        delta_grids: &'a mut [f64],
        mask: SnapshotMask,
    },
    BaseMetrics {
        metrics: &'a [RiskMetric],
        out_grids: &'a mut [Vec<f64>],
    },
}

/// Shared parameters for [`accumulate_portfolio_vol_sweep_multi_anchor`].
#[derive(Clone, Copy)]
pub(crate) struct MultiAnchorSweepSpec<'a> {
    pub(crate) base_market: PdeMarket<'a>,
    pub(crate) base_lv: &'a LocalVolSurface,
    pub(crate) anchor_lvs: &'a [LocalVolSurface],
    pub(crate) vols: &'a [f64],
    pub(crate) shifted_ivs: &'a [ImpliedVolSurface],
    pub(crate) query_spots: &'a [f64],
    pub(crate) config: PdeConfig,
}

struct MultiAnchorProblemPlan<'a> {
    problem: PdeProblem<'a>,
    scale: f64,
    plan: FrozenPdePlan,
    step_rates: Vec<StepRates>,
    shared_geom: SharedAnchorGeom,
    anchor_y_dupires: Vec<Vec<f64>>,
}

enum MultiAnchorPortfolioTask<'a> {
    SharedJetBatch4 {
        p_idx: usize,
        c_idx: usize,
        a_start: usize,
        a_len: usize,
        dst: &'a mut [f64],
    },
    Simd4 {
        p_idx: usize,
        a_idx: usize,
        c_idx: usize,
        dst: &'a mut [f64],
    },
    Scalar {
        p_idx: usize,
        a_idx: usize,
        iy: usize,
        dst: &'a mut [f64],
    },
}

struct MultiAnchorReduceLayout<'a> {
    k_active: usize,
    n_probs: usize,
    m_anchors: usize,
    ny: usize,
    nx: usize,
    n_chunks: usize,
    rem_start: usize,
    n_rem: usize,
    shared_jet_layout: bool,
    chunk_buf: &'a [f64],
    rem_buf: &'a [f64],
}

#[inline]
fn metric_slice(metric: RiskMetric, buf: &PdeSnapshotSet) -> &[f64] {
    match metric {
        RiskMetric::Pv => &buf.pv,
        RiskMetric::Delta => &buf.delta,
        RiskMetric::Gamma => &buf.gamma,
        RiskMetric::Charm => &buf.charm,
        RiskMetric::Theta => &buf.theta,
        RiskMetric::Vega | RiskMetric::Vanna | RiskMetric::Volga => &[],
    }
}

#[inline]
fn write_scaled_metrics_chunk4(
    active_metrics: &[RiskMetric],
    outs: &[PdeSnapshotSet; 4],
    scale: f64,
    nx: usize,
    dst: &mut [f64],
) {
    let lane_stride = nx;
    let metric_stride = 4 * nx;
    for (m_slot, &metric) in active_metrics.iter().enumerate() {
        let m_base = m_slot * metric_stride;
        for (lane, out) in outs.iter().enumerate() {
            let src = metric_slice(metric, out);
            let out_row = &mut dst[m_base + lane * lane_stride..m_base + (lane + 1) * lane_stride];
            for (d, &s) in out_row.iter_mut().zip(&src[..nx]) {
                *d = scale * s;
            }
        }
    }
}

#[inline]
fn write_scaled_metrics_scalar(
    active_metrics: &[RiskMetric],
    out: &PdeSnapshotSet,
    scale: f64,
    nx: usize,
    dst: &mut [f64],
) {
    for (m_slot, &metric) in active_metrics.iter().enumerate() {
        let src = metric_slice(metric, out);
        let out_row = &mut dst[m_slot * nx..(m_slot + 1) * nx];
        for (d, &s) in out_row.iter_mut().zip(&src[..nx]) {
            *d = scale * s;
        }
    }
}

fn reduce_multi_anchor_slot(
    dst_grid: &mut [f64],
    m_slot: usize,
    layout: &MultiAnchorReduceLayout<'_>,
) {
    let nx = layout.nx;
    let ny = layout.ny;
    let chunk_metric_stride = 4 * nx;
    let chunk_anchor_stride = layout.k_active * chunk_metric_stride;
    let rem_row_stride = layout.k_active * nx;

    dst_grid
        .par_chunks_exact_mut(nx)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let a_idx = global_row / ny;
            let iy = global_row % ny;
            if iy < layout.rem_start {
                let c_idx = iy / 4;
                let lane = iy % 4;
                for p_idx in 0..layout.n_probs {
                    let slot_idx = if layout.shared_jet_layout {
                        (p_idx * layout.n_chunks + c_idx) * layout.m_anchors + a_idx
                    } else {
                        (p_idx * layout.m_anchors + a_idx) * layout.n_chunks + c_idx
                    };
                    let src_off =
                        slot_idx * chunk_anchor_stride + m_slot * chunk_metric_stride + lane * nx;
                    let src = &layout.chunk_buf[src_off..src_off + nx];
                    for (d, &s) in dst_row.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            } else {
                let r_idx = iy - layout.rem_start;
                for p_idx in 0..layout.n_probs {
                    let src_off = ((p_idx * layout.m_anchors + a_idx) * layout.n_rem + r_idx)
                        * rem_row_stride
                        + m_slot * nx;
                    let src = &layout.rem_buf[src_off..src_off + nx];
                    for (d, &s) in dst_row.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            }
        });
}

/// Evaluates all live portfolio instruments across ALL `(anchor, vol)` rows in a single flat
/// Rayon sweep. Under `StickyStrike`, shares the L1d-resident SSVI-jet across anchors per
/// `(problem, vol_chunk4)`.
#[allow(clippy::too_many_lines)]
pub(crate) fn accumulate_portfolio_vol_sweep_multi_anchor(
    live_items: &[(&Instrument, f64)],
    spec: MultiAnchorSweepSpec<'_>,
    target: &mut MultiAnchorSweepTarget<'_>,
) -> Result<(), DomainError> {
    let nx = spec.query_spots.len();
    let ny = spec.vols.len();
    let m_anchors = spec.anchor_lvs.len();
    if ny == 0 || m_anchors == 0 || live_items.is_empty() {
        return Ok(());
    }

    let (active_metrics, mask): (Vec<RiskMetric>, SnapshotMask) = match target {
        MultiAnchorSweepTarget::BaseMetrics { metrics, .. } => {
            (metrics.to_vec(), SnapshotMask::for_base_metrics(metrics))
        }
        MultiAnchorSweepTarget::PvAndDelta { mask, .. } => {
            let mut active = Vec::with_capacity(2);
            if mask.has_pv() {
                active.push(RiskMetric::Pv);
            }
            if mask.has_delta() {
                active.push(RiskMetric::Delta);
            }
            (active, *mask)
        }
    };
    let k_active = active_metrics.len();
    if k_active == 0 {
        return Ok(());
    }

    let max_vol = spec
        .vols
        .iter()
        .copied()
        .fold(spec.base_market.vol.ref_vol(), f64::max);
    let base_atm = spec.base_lv.iv_surface().base_atm_vol_raw();
    let max_ref_vol = spec.base_lv.representative_vol() + (max_vol - base_atm).max(0.0);
    let m_max = PdeMarket {
        vol: PdeVol::Flat(max_ref_vol),
        ..spec.base_market
    };

    let mut arena = RcPutArena::with_capacity(live_items.len());
    for (li, &(inst, qty)) in live_items.iter().enumerate() {
        arena.push(li, inst, qty);
    }
    let raw_problems = arena.expand_with(|idx| live_items[idx].0);
    if raw_problems.is_empty() {
        return Ok(());
    }

    let snaps = [0.0];
    let plans: Vec<MultiAnchorProblemPlan<'_>> = raw_problems
        .into_par_iter()
        .map(|ep| {
            let plan = build_plan(
                &ep.problem,
                ep.strike,
                m_max,
                spec.query_spots,
                &snaps,
                spec.config,
            )?;
            let step_rates = precompute_step_rates(&plan, spec.base_market);
            let step_mid_times: Vec<f64> = plan
                .time_grid
                .steps
                .iter()
                .map(|s| f64::midpoint(s.t_low, s.t_high))
                .collect();
            let shared_geom = spec
                .base_lv
                .build_shared_anchor_geom(&plan.grid.nodes, &step_mid_times);
            let anchor_y_dupires: Vec<Vec<f64>> = spec
                .anchor_lvs
                .iter()
                .map(|lv_a| shared_geom.materialize_anchor_y_dupire(lv_a.scenario_spot().value()))
                .collect();
            Ok(MultiAnchorProblemPlan {
                problem: ep.problem,
                scale: ep.scale,
                plan,
                step_rates,
                shared_geom,
                anchor_y_dupires,
            })
        })
        .collect::<Result<Vec<_>, DomainError>>()?;

    let n_probs = plans.len();
    let n_chunks = ny / 4;
    let rem_start = n_chunks * 4;
    let n_rem = ny - rem_start;

    let use_shared_jet = spec.base_lv.sticky_rule() == VolStickyRule::StickyStrike
        && m_anchors >= 2
        && plans.first().is_some_and(|p| p.shared_geom.eta() != 0.0);

    let chunk_anchor_stride = k_active * 4 * nx;
    let rem_row_stride = k_active * nx;
    let mut chunk_buf = vec![0.0_f64; n_probs * n_chunks * m_anchors * chunk_anchor_stride];
    let mut rem_buf = vec![0.0_f64; n_probs * m_anchors * n_rem * rem_row_stride];
    let mut tasks: Vec<MultiAnchorPortfolioTask<'_>> = Vec::new();

    if use_shared_jet {
        let anchor_batch = if n_probs * n_chunks >= 48 {
            m_anchors
        } else {
            m_anchors.div_ceil(2).max(1)
        };
        let mut rest_chunk = chunk_buf.as_mut_slice();
        for p_idx in 0..n_probs {
            for c_idx in 0..n_chunks {
                let (block, next_rest) = rest_chunk.split_at_mut(m_anchors * chunk_anchor_stride);
                rest_chunk = next_rest;
                let mut block_rest = block;
                let mut a_start = 0;
                while a_start < m_anchors {
                    let a_len = anchor_batch.min(m_anchors - a_start);
                    let (batch_slice, after_batch) =
                        block_rest.split_at_mut(a_len * chunk_anchor_stride);
                    block_rest = after_batch;
                    tasks.push(MultiAnchorPortfolioTask::SharedJetBatch4 {
                        p_idx,
                        c_idx,
                        a_start,
                        a_len,
                        dst: batch_slice,
                    });
                    a_start += a_len;
                }
            }
        }
    } else {
        let mut rest_chunk = chunk_buf.as_mut_slice();
        for p_idx in 0..n_probs {
            for a_idx in 0..m_anchors {
                for c_idx in 0..n_chunks {
                    let (slot, next_rest) = rest_chunk.split_at_mut(chunk_anchor_stride);
                    rest_chunk = next_rest;
                    tasks.push(MultiAnchorPortfolioTask::Simd4 {
                        p_idx,
                        a_idx,
                        c_idx,
                        dst: slot,
                    });
                }
            }
        }
    }

    if n_rem > 0 {
        let mut rest_rem = rem_buf.as_mut_slice();
        for p_idx in 0..n_probs {
            for a_idx in 0..m_anchors {
                for r_idx in 0..n_rem {
                    let (slot, next_rest) = rest_rem.split_at_mut(rem_row_stride);
                    rest_rem = next_rest;
                    tasks.push(MultiAnchorPortfolioTask::Scalar {
                        p_idx,
                        a_idx,
                        iy: rem_start + r_idx,
                        dst: slot,
                    });
                }
            }
        }
    }

    let simd_level = fearless_simd::Level::new();
    let y_dup_refs_per_prob: Vec<Vec<&[f64]>> = plans
        .iter()
        .map(|p| p.anchor_y_dupires.iter().map(Vec::as_slice).collect())
        .collect();

    tasks.into_par_iter().try_for_each_init(
        || {
            (
                StickyStrikeAnchorWorkspaceX4::default(),
                Vec::<[PdeSnapshotSet; 4]>::new(),
                PdeSnapshotSet::zeros(nx, 1),
            )
        },
        |(ws_anchor, outs_vec, scalar_buf), task| {
            let ivs = spec.shifted_ivs;
            match task {
                MultiAnchorPortfolioTask::SharedJetBatch4 {
                    p_idx,
                    c_idx,
                    a_start,
                    a_len,
                    dst,
                } => {
                    let pp = &plans[p_idx];
                    let vol_base = c_idx * 4;
                    let iv_refs = [
                        &ivs[vol_base],
                        &ivs[vol_base + 1],
                        &ivs[vol_base + 2],
                        &ivs[vol_base + 3],
                    ];
                    if outs_vec.len() < a_len {
                        outs_vec.resize_with(a_len, || {
                            std::array::from_fn(|_| PdeSnapshotSet::zeros(nx, 1))
                        });
                    }
                    let a_end = a_start + a_len;
                    let ctx = SimdSolveCtx {
                        problem: &pp.problem,
                        plan: &pp.plan,
                        market: spec.base_market,
                        step_rates: &pp.step_rates,
                        query_spots: spec.query_spots,
                        snapshot_times: &snaps,
                        mask,
                    };
                    solve_problem_sticky_strike_anchors_x4_dispatched(
                        simd_level,
                        &ctx,
                        &pp.shared_geom,
                        &y_dup_refs_per_prob[p_idx][a_start..a_end],
                        &spec.anchor_lvs[a_start..a_end],
                        iv_refs,
                        ws_anchor,
                        &mut outs_vec[..a_len],
                    )?;
                    for (local_a, dst_a) in dst.chunks_exact_mut(chunk_anchor_stride).enumerate() {
                        write_scaled_metrics_chunk4(
                            &active_metrics,
                            &outs_vec[local_a],
                            pp.scale,
                            nx,
                            dst_a,
                        );
                    }
                    Ok(())
                }
                MultiAnchorPortfolioTask::Simd4 {
                    p_idx,
                    a_idx,
                    c_idx,
                    dst,
                } => {
                    let pp = &plans[p_idx];
                    let vol_base = c_idx * 4;
                    let vol_src = StepVolSourceX4::MaterializedAnchor {
                        geom: &pp.shared_geom,
                        y_dupire: &pp.anchor_y_dupires[a_idx],
                        ivs: [
                            &ivs[vol_base],
                            &ivs[vol_base + 1],
                            &ivs[vol_base + 2],
                            &ivs[vol_base + 3],
                        ],
                        base: &spec.anchor_lvs[a_idx],
                    };
                    if outs_vec.is_empty() {
                        outs_vec.push(std::array::from_fn(|_| PdeSnapshotSet::zeros(nx, 1)));
                    }
                    let ctx = SimdSolveCtx {
                        problem: &pp.problem,
                        plan: &pp.plan,
                        market: spec.base_market,
                        step_rates: &pp.step_rates,
                        query_spots: spec.query_spots,
                        snapshot_times: &snaps,
                        mask,
                    };
                    solve_problem_x4_dispatched(
                        simd_level,
                        &ctx,
                        vol_src,
                        &mut ws_anchor.base,
                        &mut outs_vec[0],
                    )?;
                    write_scaled_metrics_chunk4(&active_metrics, &outs_vec[0], pp.scale, nx, dst);
                    Ok(())
                }
                MultiAnchorPortfolioTask::Scalar {
                    p_idx,
                    a_idx,
                    iy,
                    dst,
                } => {
                    let pp = &plans[p_idx];
                    let overrides = SolveOverrides {
                        step_rates: Some(&pp.step_rates),
                        lv_cached: Some(CachedLocalVol {
                            source: CachedLocalSource::MaterializedAnchor {
                                geom: &pp.shared_geom,
                                y_dupire: &pp.anchor_y_dupires[a_idx],
                            },
                            iv: &ivs[iy],
                            base: &spec.anchor_lvs[a_idx],
                        }),
                        mask,
                    };
                    solve_problem_with_plan_core(
                        &pp.problem,
                        &pp.plan,
                        spec.base_market,
                        spec.query_spots,
                        &snaps,
                        overrides,
                        &mut ws_anchor.base.scalar,
                        scalar_buf,
                    )?;
                    write_scaled_metrics_scalar(&active_metrics, scalar_buf, pp.scale, nx, dst);
                    Ok(())
                }
            }
        },
    )?;

    let reduce_layout = MultiAnchorReduceLayout {
        k_active,
        n_probs,
        m_anchors,
        ny,
        nx,
        n_chunks,
        rem_start,
        n_rem,
        shared_jet_layout: use_shared_jet,
        chunk_buf: &chunk_buf,
        rem_buf: &rem_buf,
    };

    match target {
        MultiAnchorSweepTarget::PvAndDelta {
            pv_grids,
            delta_grids,
            ..
        } => {
            for (m_slot, &metric) in active_metrics.iter().enumerate() {
                let dst_grid: &mut [f64] = match metric {
                    RiskMetric::Pv => pv_grids,
                    RiskMetric::Delta => delta_grids,
                    RiskMetric::Gamma
                    | RiskMetric::Vega
                    | RiskMetric::Vanna
                    | RiskMetric::Volga
                    | RiskMetric::Charm
                    | RiskMetric::Theta => continue,
                };
                reduce_multi_anchor_slot(dst_grid, m_slot, &reduce_layout);
            }
        }
        MultiAnchorSweepTarget::BaseMetrics { out_grids, .. } => {
            for (m_slot, out_grid) in out_grids.iter_mut().enumerate() {
                reduce_multi_anchor_slot(out_grid, m_slot, &reduce_layout);
            }
        }
    }

    Ok(())
}

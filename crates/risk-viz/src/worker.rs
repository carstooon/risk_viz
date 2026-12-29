//! Latest-request-wins background compute worker decoupling `risk-core` pricing and mesh
//! generation from the `egui` UI thread.

use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use eframe::egui;
use risk_core::{
    Greeks, LocalVolDiagnostics, MarketData, Portfolio, PricingEngine as CorePricingEngine,
    RiskSurface, TimeAdvance, price_portfolio_with_engine,
};

use crate::mesh::{MeshOptions, SurfaceMesh, build_surface_mesh};
use crate::overlay::AxisMode;
use crate::scenario::{ComputeParams, compute_lv_diagnostics, compute_surface};

/// Snapshot of scenario parameters submitted to the background worker.
#[derive(Debug)]
pub(crate) struct ComputeRequest {
    pub job_id: u64,
    pub portfolio: Arc<Portfolio>,
    pub market: MarketData,
    pub params: ComputeParams,
    pub engine: CorePricingEngine,
    pub mesh_options: MeshOptions,
    pub recompute_greeks: bool,
}

/// Completed surface, mesh, and matching overlay metadata produced off-thread.
#[derive(Debug)]
pub(crate) struct ReadySurface {
    pub surface: RiskSurface,
    pub mesh: Arc<SurfaceMesh>,
    pub mesh_options: MeshOptions,
    pub axis_mode: AxisMode,
    pub market: MarketData,
    pub lv_diag: Option<LocalVolDiagnostics>,
    pub compute_ms: f64,
    pub mesh_ms: f64,
}

/// Result packet sent back from the compute thread to the UI thread.
#[derive(Debug)]
pub(crate) struct ComputeResponse {
    pub job_id: u64,
    pub start_greeks: Option<Result<Greeks, String>>,
    pub surface_result: Result<ReadySurface, String>,
}

#[derive(Default)]
struct WorkerSlot {
    pending: Option<ComputeRequest>,
    shutdown: bool,
}

/// Overwrites any pending unstarted request with `next`, preserving `recompute_greeks`
/// so an earlier portfolio/model change is never dropped during rapid slider drags.
fn coalesce_pending(slot: &mut Option<ComputeRequest>, mut next: ComputeRequest) {
    if let Some(prev) = slot.take() {
        next.recompute_greeks |= prev.recompute_greeks;
    }
    *slot = Some(next);
}

fn run_request(req: ComputeRequest) -> ComputeResponse {
    let start_greeks = req.recompute_greeks.then(|| {
        price_portfolio_with_engine(&req.portfolio, &req.market, TimeAdvance::ZERO, req.engine)
            .map_err(|e| e.to_string())
    });

    let surface_result = compute_surface(&req.portfolio, &req.market, req.params, req.engine)
        .map(|(surface, compute_ms)| {
            let lv_diag = compute_lv_diagnostics(&req.market, req.params);
            let mesh_t0 = Instant::now();
            let mesh = Arc::new(build_surface_mesh(&surface, req.mesh_options));
            let mesh_ms = mesh_t0.elapsed().as_secs_f64() * 1e3;
            ReadySurface {
                surface,
                mesh,
                mesh_options: req.mesh_options,
                axis_mode: req.params.overlay_axis_mode(),
                market: req.market,
                lv_diag,
                compute_ms,
                mesh_ms,
            }
        })
        .map_err(|e| e.to_string());

    ComputeResponse {
        job_id: req.job_id,
        start_greeks,
        surface_result,
    }
}

/// Single-slot background worker executing the latest submitted compute request.
pub(crate) struct ComputeWorker {
    shared: Arc<(Mutex<WorkerSlot>, Condvar)>,
    rx: mpsc::Receiver<ComputeResponse>,
    handle: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for ComputeWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputeWorker")
            .field("active", &self.handle.is_some())
            .finish_non_exhaustive()
    }
}

impl ComputeWorker {
    /// Spawns the named `"risk-viz-compute"` thread wired to wake `egui_ctx` on completion.
    pub(crate) fn try_new(egui_ctx: egui::Context) -> Result<Self, String> {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new((Mutex::new(WorkerSlot::default()), Condvar::new()));
        let worker_shared = Arc::clone(&shared);

        let handle = std::thread::Builder::new()
            .name("risk-viz-compute".to_owned())
            .spawn(move || {
                let (lock, cvar) = &*worker_shared;
                loop {
                    let req = {
                        let mut slot = lock.lock().unwrap_or_else(PoisonError::into_inner);
                        while !slot.shutdown && slot.pending.is_none() {
                            slot = cvar.wait(slot).unwrap_or_else(PoisonError::into_inner);
                        }
                        if slot.shutdown {
                            break;
                        }
                        slot.pending.take()
                    };

                    if let Some(req) = req {
                        let resp = run_request(req);
                        if tx.send(resp).is_err() {
                            break;
                        }
                        egui_ctx.request_repaint();
                    }
                }
            })
            .map_err(|e| format!("failed to spawn compute worker thread: {e}"))?;

        Ok(Self {
            shared,
            rx,
            handle: Some(handle),
        })
    }

    /// Submits `req`, coalescing over any unstarted pending request.
    pub(crate) fn submit(&self, req: ComputeRequest) {
        let (lock, cvar) = &*self.shared;
        let mut slot = lock.lock().unwrap_or_else(PoisonError::into_inner);
        coalesce_pending(&mut slot.pending, req);
        cvar.notify_one();
    }

    /// Non-blockingly drains all completed responses currently available.
    pub(crate) fn drain_responses(&self) -> Vec<ComputeResponse> {
        let mut responses = Vec::new();
        while let Ok(resp) = self.rx.try_recv() {
            responses.push(resp);
        }
        responses
    }
}

impl Drop for ComputeWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut slot = lock.lock().unwrap_or_else(PoisonError::into_inner);
            slot.shutdown = true;
            slot.pending = None;
            cvar.notify_one();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::time::{Duration, Instant};

    use risk_core::{reference_issuer_portfolio, reference_market};

    use super::*;

    fn test_request(job_id: u64, recompute_greeks: bool) -> ComputeRequest {
        let market = reference_market().unwrap();
        let soa = reference_issuer_portfolio(&market).unwrap();
        let portfolio = Arc::new(Portfolio::from(&soa));
        let params = ComputeParams {
            grid_steps: 16,
            vol_model: crate::scenario::VolModelChoice::Flat,
            engine: crate::scenario::EngineChoice::Analytic,
            ..Default::default()
        };
        ComputeRequest {
            job_id,
            portfolio,
            market,
            params,
            engine: CorePricingEngine::Analytic,
            mesh_options: MeshOptions::default(),
            recompute_greeks,
        }
    }

    #[test]
    fn coalesce_pending_preserves_recompute_greeks_flag() {
        let mut slot = None;
        coalesce_pending(&mut slot, test_request(1, true));
        coalesce_pending(&mut slot, test_request(2, false));

        let pending = slot.unwrap();
        assert_eq!(pending.job_id, 2);
        assert!(pending.recompute_greeks);
    }

    #[test]
    fn worker_computes_surface_and_greeks_cleanly() {
        let worker = ComputeWorker::try_new(egui::Context::default()).unwrap();
        worker.submit(test_request(1, true));

        let deadline = Instant::now() + Duration::from_secs(2);
        let resp = loop {
            let mut batch = worker.drain_responses();
            if let Some(r) = batch.pop() {
                break r;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for compute worker response"
            );
            std::thread::sleep(Duration::from_millis(5));
        };

        assert_eq!(resp.job_id, 1);
        assert!(matches!(resp.start_greeks, Some(Ok(_))));
        let ready = resp.surface_result.unwrap();
        assert_eq!(ready.surface.nx(), 16);
        assert_eq!(ready.surface.ny(), 16);
        assert!(!ready.mesh.vertices.is_empty());
    }
}

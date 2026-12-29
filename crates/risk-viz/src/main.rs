//! `risk-viz`: Interactive 3D real-time portfolio risk landscape visualizer (`eframe` + `wgpu`).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod camera;
mod colormap;
mod mesh;
mod methodology;
mod overlay;
mod portfolio_manager;
mod renderer;
mod scenario;
mod worker;

use eframe::egui;

use crate::app::RiskVizApp;
use crate::renderer::init_render_resources;

const DEPTH_BUFFER_BITS: u8 = 32;
const MSAA_SAMPLES: u16 = 4;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("risk-viz — Real-Time Portfolio Risk Landscape")
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([800.0, 520.0]),
        depth_buffer: DEPTH_BUFFER_BITS,
        multisampling: MSAA_SAMPLES,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "risk-viz",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            if let Some(wgpu_state) = &cc.wgpu_render_state {
                init_render_resources(wgpu_state, DEPTH_BUFFER_BITS, u32::from(MSAA_SAMPLES));
            }
            let app = RiskVizApp::try_new(cc.egui_ctx.clone())?;
            Ok(Box::new(app))
        }),
    )
}

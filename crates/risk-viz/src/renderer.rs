//! `wgpu` 3D surface and reference-grid renderer integrated into `eframe`/`egui` via
//! `egui_wgpu::CallbackTrait`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor, wgpu};

use crate::mesh::{LineVertex, SurfaceMesh, SurfaceVertex, build_reference_grid};

/// Uniform buffer uploaded once per frame for camera and shader display flags.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub eye_pos: [f32; 4],
    /// `[grid_opacity, zero_contour_strength, grid_cell_spacing, 0.0]`
    pub display_params: [f32; 4],
}

/// Persistent GPU resources stored in `egui_wgpu::CallbackResources`.
pub struct SurfaceRenderResources {
    surface_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_capacity: usize,
    index_count: u32,
    grid_vertex_buffer: wgpu::Buffer,
    grid_vertex_capacity: usize,
    grid_vertex_count: u32,
    uploaded_mesh_gen: u64,
    uploaded_grid_height: f32,
}

impl std::fmt::Debug for SurfaceRenderResources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceRenderResources")
            .field("vertex_capacity", &self.vertex_capacity)
            .field("index_capacity", &self.index_capacity)
            .field("index_count", &self.index_count)
            .field("uploaded_mesh_gen", &self.uploaded_mesh_gen)
            .finish_non_exhaustive()
    }
}

impl SurfaceRenderResources {
    /// Initializes shaders, pipelines, and initial GPU buffers for `render_state`.
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
        msaa_samples: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("risk_surface_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniform_buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("risk_viz_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let depth_stencil = depth_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let surface_pipeline = create_surface_pipeline(
            device,
            &pipeline_layout,
            &shader,
            target_format,
            depth_stencil.clone(),
            msaa_samples,
        );
        let grid_pipeline = create_grid_pipeline(
            device,
            &pipeline_layout,
            &shader,
            target_format,
            depth_stencil,
            msaa_samples,
        );

        // Preallocate vertex/index capacity for a 100x100 surface (grown automatically if needed).
        let initial_v_cap = 100 * 100;
        let initial_i_cap = 99 * 99 * 6;
        let vertex_buffer = create_vertex_buffer(device, initial_v_cap);
        let index_buffer = create_index_buffer(device, initial_i_cap);

        let initial_grid = build_reference_grid(0.65);
        let grid_vertex_capacity = initial_grid.len().max(1);
        let grid_vertex_buffer = create_grid_vertex_buffer(device, grid_vertex_capacity);

        Self {
            surface_pipeline,
            grid_pipeline,
            uniform_buffer,
            uniform_bind_group,
            vertex_buffer,
            vertex_capacity: initial_v_cap,
            index_buffer,
            index_capacity: initial_i_cap,
            index_count: 0,
            grid_vertex_buffer,
            grid_vertex_capacity,
            grid_vertex_count: initial_grid.len() as u32,
            uploaded_mesh_gen: 0,
            uploaded_grid_height: -1.0, // forces initial upload on first frame
        }
    }
}

fn create_surface_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    depth_stencil: Option<wgpu::DepthStencilState>,
    msaa_samples: u32,
) -> wgpu::RenderPipeline {
    let surface_vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x3,
            3 => Float32x2,
            4 => Float32,
        ],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("risk_surface_pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_surface"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(surface_vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: msaa_samples.max(1),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_surface"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_grid_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    depth_stencil: Option<wgpu::DepthStencilState>,
    msaa_samples: u32,
) -> wgpu::RenderPipeline {
    let grid_vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<LineVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x4,
        ],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("risk_grid_pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_grid"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(grid_vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: msaa_samples.max(1),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_grid"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_vertex_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    let bytes = (capacity.max(1) * std::mem::size_of::<SurfaceVertex>()) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("risk_surface_vertex_buffer"),
        size: bytes,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_grid_vertex_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    let bytes = (capacity.max(1) * std::mem::size_of::<LineVertex>()) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reference_grid_vertex_buffer"),
        size: bytes,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_index_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    let bytes = (capacity.max(1) * std::mem::size_of::<u32>()) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("risk_surface_index_buffer"),
        size: bytes,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Per-frame `egui_wgpu` paint callback driving the 3D risk landscape viewport.
#[derive(Debug)]
pub struct SurfacePaintCallback {
    pub uniform: CameraUniform,
    pub mesh_gen: u64,
    pub mesh: Arc<SurfaceMesh>,
    pub grid_height_scale: f32,
    pub show_ref_grid: bool,
}

impl CallbackTrait for SurfacePaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<SurfaceRenderResources>() else {
            return Vec::new();
        };

        queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&self.uniform));

        if self.mesh_gen != res.uploaded_mesh_gen {
            let v_len = self.mesh.vertices.len();
            let i_len = self.mesh.indices.len();

            if v_len > res.vertex_capacity {
                res.vertex_buffer = create_vertex_buffer(device, v_len);
                res.vertex_capacity = v_len;
            }
            if i_len > res.index_capacity {
                res.index_buffer = create_index_buffer(device, i_len);
                res.index_capacity = i_len;
            }

            if v_len > 0 && i_len > 0 {
                queue.write_buffer(
                    &res.vertex_buffer,
                    0,
                    bytemuck::cast_slice(&self.mesh.vertices),
                );
                queue.write_buffer(
                    &res.index_buffer,
                    0,
                    bytemuck::cast_slice(&self.mesh.indices),
                );
            }
            res.index_count = i_len as u32;
            res.uploaded_mesh_gen = self.mesh_gen;
        }

        if (self.grid_height_scale - res.uploaded_grid_height).abs() > 1e-4 {
            let grid_verts = build_reference_grid(self.grid_height_scale);
            if grid_verts.len() > res.grid_vertex_capacity {
                res.grid_vertex_buffer = create_grid_vertex_buffer(device, grid_verts.len());
                res.grid_vertex_capacity = grid_verts.len();
            }
            if !grid_verts.is_empty() {
                queue.write_buffer(
                    &res.grid_vertex_buffer,
                    0,
                    bytemuck::cast_slice(&grid_verts),
                );
            }
            res.grid_vertex_count = grid_verts.len() as u32;
            res.uploaded_grid_height = self.grid_height_scale;
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<SurfaceRenderResources>() else {
            return;
        };

        if res.index_count > 0 {
            render_pass.set_pipeline(&res.surface_pipeline);
            render_pass.set_bind_group(0, &res.uniform_bind_group, &[]);
            render_pass.set_vertex_buffer(0, res.vertex_buffer.slice(..));
            render_pass.set_index_buffer(res.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..res.index_count, 0, 0..1);
        }

        if self.show_ref_grid && res.grid_vertex_count > 0 {
            render_pass.set_pipeline(&res.grid_pipeline);
            render_pass.set_bind_group(0, &res.uniform_bind_group, &[]);
            render_pass.set_vertex_buffer(0, res.grid_vertex_buffer.slice(..));
            render_pass.draw(0..res.grid_vertex_count, 0..1);
        }
    }
}

/// Registers [`SurfaceRenderResources`] into `eframe`'s `wgpu` renderer during app startup.
pub fn init_render_resources(
    wgpu_render_state: &egui_wgpu::RenderState,
    depth_bits: u8,
    msaa_samples: u32,
) {
    let depth_format = egui_wgpu::depth_format_from_bits(depth_bits, 0);
    let resources = SurfaceRenderResources::new(
        &wgpu_render_state.device,
        wgpu_render_state.target_format,
        depth_format,
        msaa_samples,
    );
    wgpu_render_state
        .renderer
        .write()
        .callback_resources
        .insert(resources);
}

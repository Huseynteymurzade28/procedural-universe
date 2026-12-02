//! wgpu renderer: a full-screen sphere-tracing pass into an HDR target at an
//! adjustable internal resolution, then a composite pass (upscale, tonemap,
//! HUD) into the swapchain.

use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use winit::window::Window;

use crate::hud::{self, Anchor, Hud, PANELS};
use crate::terrain;

pub const MAX_BODIES: usize = 32;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Words reserved for HUD text codes after the font table.
const TEXT_CAPACITY: usize = 4096;

/// Mirrors the `Globals` uniform block in `shaders/universe.frag` (std140,
/// every member a vec4 so the layouts match trivially).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SceneUniforms {
    pub res: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub fwd: [f32; 4],
    pub planet: [f32; 4],
    pub terrain: [f32; 4],
    pub shape: [f32; 4],
    pub noise: [f32; 4],
    pub misc: [f32; 4],
    pub star: [f32; 4],
    pub star_color: [f32; 4],
    pub rayleigh: [f32; 4],
    pub ocean: [f32; 4],
    pub snow: [f32; 4],
    pub strata: [[f32; 4]; 4],
    pub space: [f32; 4],
    pub quality: [f32; 4],
    pub bodies: [[f32; 4]; MAX_BODIES],
    pub body_color: [[f32; 4]; MAX_BODIES],
    pub body_light: [[f32; 4]; MAX_BODIES],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PanelUniform {
    rect: [f32; 4],
    color: [f32; 4],
    info: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct CompositeUniforms {
    screen: [f32; 4],
    panels: [PanelUniform; PANELS],
}

pub struct Renderer {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    encode_srgb: bool,

    scene_pipeline: wgpu::RenderPipeline,
    scene_bind_group: wgpu::BindGroup,
    scene_buffer: wgpu::Buffer,

    composite_pipeline: wgpu::RenderPipeline,
    composite_layout: wgpu::BindGroupLayout,
    composite_bind_group: wgpu::BindGroup,
    composite_buffer: wgpu::Buffer,
    text_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    hdr_view: wgpu::TextureView,

    render_scale: f32,
    internal_size: (u32, u32),
    font_len: usize,
    text_scratch: Vec<u32>,
    /// Lazily created composite pipeline targeting RGBA8 for screenshots.
    capture_pipeline: Option<wgpu::RenderPipeline>,
    vs_module: wgpu::ShaderModule,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, display: winit::event_loop::OwnedDisplayHandle) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(display)));
        let surface = instance.create_surface(window.clone()).expect("cannot create surface");
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("no suitable GPU adapter");
        let info = adapter.get_info();
        eprintln!("gpu: {} ({:?})", info.name, info.backend);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("cannot create device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        // Prefer a linear-storage format so the composite pass controls sRGB
        // encoding and dithering itself.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let encode_srgb = !format.is_srgb();
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("surface not supported by adapter");
        config.format = format;
        config.present_mode = present_mode;
        config.alpha_mode = caps.alpha_modes[0];
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);

        // --- scene pass ------------------------------------------------------
        let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../shaders/composite.wgsl"))),
        });
        let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("universe.frag"),
            source: wgpu::ShaderSource::Glsl {
                shader: Cow::Borrowed(include_str!("../shaders/universe.frag")),
                stage: wgpu::naga::ShaderStage::Fragment,
                defines: &[],
            },
        });

        let scene_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene uniforms"),
            size: std::mem::size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let noise_view = create_noise_volume(&device, &queue);
        let noise_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("noise sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene bind group"),
            layout: &scene_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: scene_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&noise_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&noise_sampler) },
            ],
        });
        let scene_pipeline = fullscreen_pipeline(
            &device,
            "scene",
            &scene_layout,
            &vs_module,
            &fs_module,
            "main",
            HDR_FORMAT,
        );

        // --- composite pass ------------------------------------------------------
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let composite_pipeline = fullscreen_pipeline(
            &device,
            "composite",
            &composite_layout,
            &vs_module,
            &vs_module,
            "fs_composite",
            format,
        );
        let composite_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite uniforms"),
            size: std::mem::size_of::<CompositeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let font = hud::font_words();
        let font_len = font.len();
        let text_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud text"),
            size: ((font_len + TEXT_CAPACITY) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&text_buffer, 0, bytemuck::cast_slice(&font));

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let render_scale = 0.75;
        let internal_size = scaled(config.width, config.height, render_scale);
        let hdr_view = create_hdr(&device, internal_size);
        let composite_bind_group = composite_bind_group(
            &device,
            &composite_layout,
            &hdr_view,
            &sampler,
            &composite_buffer,
            &text_buffer,
        );

        Renderer {
            window,
            surface,
            device,
            queue,
            config,
            encode_srgb,
            scene_pipeline,
            scene_bind_group,
            scene_buffer,
            composite_pipeline,
            composite_layout,
            composite_bind_group,
            composite_buffer,
            text_buffer,
            sampler,
            hdr_view,
            render_scale,
            internal_size,
            font_len,
            text_scratch: Vec::with_capacity(TEXT_CAPACITY),
            capture_pipeline: None,
            vs_module,
        }
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.rebuild_target();
    }

    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    pub fn set_render_scale(&mut self, scale: f32) {
        let scale = scale.clamp(0.25, 1.0);
        if (scale - self.render_scale).abs() > 1e-3 {
            self.render_scale = scale;
            self.rebuild_target();
        }
    }

    /// Switch to offscreen-only rendering at an exact size and full scale
    /// (used by `--capture-size`; the window surface is no longer drawn).
    pub fn prepare_offscreen(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.render_scale = 1.0;
        self.rebuild_target();
    }

    /// Resolution the scene shader runs at.
    pub fn internal_size(&self) -> (u32, u32) {
        self.internal_size
    }

    fn rebuild_target(&mut self) {
        self.internal_size = scaled(self.config.width, self.config.height, self.render_scale);
        self.hdr_view = create_hdr(&self.device, self.internal_size);
        self.composite_bind_group = composite_bind_group(
            &self.device,
            &self.composite_layout,
            &self.hdr_view,
            &self.sampler,
            &self.composite_buffer,
            &self.text_buffer,
        );
    }

    pub fn render(&mut self, scene: &SceneUniforms, hud: &Hud, time: f32) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                self.surface.configure(&self.device, &self.config);
                f
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            _ => return,
        };

        self.upload(scene, hud, time, self.encode_srgb);
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        self.encode(&mut encoder, &view, &self.composite_pipeline);
        self.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);
    }

    fn upload(&mut self, scene: &SceneUniforms, hud: &Hud, time: f32, encode_srgb: bool) {
        self.queue.write_buffer(&self.scene_buffer, 0, bytemuck::bytes_of(scene));
        let composite = self.layout_hud(hud, time, encode_srgb);
        self.queue.write_buffer(&self.composite_buffer, 0, bytemuck::bytes_of(&composite));
        if !self.text_scratch.is_empty() {
            self.queue.write_buffer(
                &self.text_buffer,
                (self.font_len * 4) as u64,
                bytemuck::cast_slice(&self.text_scratch),
            );
        }
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, composite: &wgpu::RenderPipeline) {
        {
            let mut pass = begin_pass(encoder, &self.hdr_view, "scene pass");
            pass.set_pipeline(&self.scene_pipeline);
            pass.set_bind_group(0, &self.scene_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut pass = begin_pass(encoder, target, "composite pass");
        pass.set_pipeline(composite);
        pass.set_bind_group(0, &self.composite_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Render one frame offscreen at window size and save it as a binary PPM
    /// (no image crates needed).
    pub fn capture(&mut self, scene: &SceneUniforms, hud: &Hud, time: f32, path: &std::path::Path) -> std::io::Result<()> {
        const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
        if self.capture_pipeline.is_none() {
            let layout = &self.composite_layout;
            self.capture_pipeline = Some(fullscreen_pipeline(
                &self.device,
                "capture",
                layout,
                &self.vs_module,
                &self.vs_module,
                "fs_composite",
                FORMAT,
            ));
        }
        let (w, h) = (self.config.width, self.config.height);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let row = (w * 4).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture readback"),
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.upload(scene, hud, time, true);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("capture") });
        let pipeline = self.capture_pipeline.as_ref().expect("capture pipeline");
        self.encode(&mut encoder, &view, pipeline);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);

        buffer.map_async(wgpu::MapMode::Read, .., |_| {});
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map_err(std::io::Error::other)?;
        let data = buffer.get_mapped_range(..).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        ppm.reserve((w * h * 3) as usize);
        for y in 0..h {
            let start = (y * row) as usize;
            for px in data[start..start + (w * 4) as usize].as_chunks::<4>().0 {
                ppm.extend_from_slice(&px[..3]);
            }
        }
        std::fs::write(path, ppm)
    }

    /// Place HUD panels on screen and pack their text after the font table.
    fn layout_hud(&mut self, hud: &Hud, time: f32, encode_srgb: bool) -> CompositeUniforms {
        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let base = (h / 540.0).round().max(1.0);
        let mut out = CompositeUniforms {
            screen: [w, h, if encode_srgb { 1.0 } else { 0.0 }, time],
            ..Default::default()
        };
        self.text_scratch.clear();
        if !hud.visible {
            return out;
        }
        for (i, panel) in hud.panels.iter().enumerate() {
            let codes = panel.codes();
            if codes.is_empty() || panel.alpha <= 0.0 || self.text_scratch.len() + codes.len() > TEXT_CAPACITY {
                continue;
            }
            let scale = base + panel.scale_boost as f32;
            let pw = panel.cols() as f32 * hud::CELL_W as f32 * scale;
            let ph = panel.rows() as f32 * hud::CELL_H as f32 * scale;
            let margin = 14.0 * base;
            let (x, y) = match panel.anchor {
                Anchor::TopLeft => (margin, margin),
                Anchor::BottomLeft => (margin, h - margin - ph),
                Anchor::BottomCenter => (((w - pw) * 0.5).max(0.0), h - ph - h * 0.14),
            };
            out.panels[i] = PanelUniform {
                rect: [x.floor(), y.floor(), scale, panel.alpha.clamp(0.0, 1.0)],
                color: [panel.color[0], panel.color[1], panel.color[2], 1.0],
                info: [(self.font_len + self.text_scratch.len()) as u32, panel.cols(), panel.rows(), 0],
            };
            self.text_scratch.extend_from_slice(&codes);
        }
        out
    }
}

fn scaled(w: u32, h: u32, s: f32) -> (u32, u32) {
    (((w as f32 * s) as u32).max(1), ((h as f32 * s) as u32).max(1))
}

fn create_hdr(device: &wgpu::Device, (w, h): (u32, u32)) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr scene"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Upload the seeded gradient lattice as a 3D texture (generated in memory).
fn create_noise_volume(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let n = terrain::NOISE_SIZE as u32;
    let size = wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("noise volume"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        terrain::noise_table(),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn composite_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    hdr: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniforms: &wgpu::Buffer,
    text: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(hdr) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 2, resource: uniforms.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: text.as_entire_binding() },
        ],
    })
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    vs: &wgpu::ShaderModule,
    fs: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: vs,
            entry_point: Some("vs_fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: fs,
            entry_point: Some(fs_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn begin_pass<'a>(encoder: &'a mut wgpu::CommandEncoder, view: &'a wgpu::TextureView, label: &str) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

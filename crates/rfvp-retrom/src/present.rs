//! Dual renderer for `rfvp-retrom`:
//! - Hardware WebGL2 (`wgpu` 0.19 + `GpuPrimRenderer`) on `OffscreenCanvas` when real GPU WebGL2
//!   is available.
//! - Automatic fallback to our optimized axis-aligned scanline `SoftRenderer` + Canvas2D
//!   `putImageData` when WebGL2 is software-emulated (SwiftShader/llvmpipe) or unavailable.
//! - Synchronous CPU capture for save thumbnails (`SaveCreate(3)`), mask-dissolve snapshots,
//!   and screenshots — zero blocking `wgpu::Buffer::map_async` deadlocks on wasm32.

#[cfg(target_arch = "wasm32")]
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use glam::{vec3, vec4, Vec2, Vec3, Vec4};
#[cfg(target_arch = "wasm32")]
use image::{DynamicImage, RgbaImage};
use rfvp::soft_render::{PixelFormat, SoftRenderer};
#[cfg(target_arch = "wasm32")]
use rfvp::subsystem::resources::motion_manager::DissolveType;
use rfvp::subsystem::resources::motion_manager::MotionManager;
use rfvp::subsystem::world::GameData;

use crate::overlay::{ExitConfirmModal, LegacyMenuBar, LegacySaveLoadModal};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::{JsCast, JsValue};

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn is_software_renderer_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("swiftshader")
        || lower.contains("llvmpipe")
        || lower.contains("softpipe")
        || lower.contains("lavapipe")
        || lower.contains("subzero")
        || lower.contains("swrast")
        || lower.contains("software rasterizer")
        || lower.contains("microsoft basic render")
}

#[cfg(target_arch = "wasm32")]
mod gpu {
    use super::*;
    use rfvp::rendering::gpu_prim::GpuPrimRenderer;
    use rfvp::rfvp_render::{
        BindGroupLayouts, GpuCommonResources, GpuTexture, Pipelines, PosColTexVertex, PosVertex,
        RenderTarget, VertexSource,
    };
    use wgpu::util::DeviceExt;

    const MIN_TEXTURE_DIM: u32 = 2048;

    fn lose_webgl_context(gl: &web_sys::WebGl2RenderingContext) {
        if let Ok(Some(ext)) = gl.get_extension("WEBGL_lose_context") {
            if let Ok(lose_fn) = js_sys::Reflect::get(&ext, &JsValue::from_str("loseContext")) {
                if let Ok(func) = lose_fn.dyn_into::<js_sys::Function>() {
                    let _ = func.call0(&ext);
                }
            }
        }
    }

    pub fn probe_hw_webgl2() -> bool {
        let Ok(probe) = web_sys::OffscreenCanvas::new(1, 1) else {
            return false;
        };
        let opts = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&opts, &JsValue::from_str("antialias"), &JsValue::FALSE);
        let _ = js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("failIfMajorPerformanceCaveat"),
            &JsValue::TRUE,
        );
        let Ok(Some(ctx_obj)) = probe.get_context_with_context_options("webgl2", &opts) else {
            return false;
        };
        let Ok(gl) = ctx_obj.dyn_into::<web_sys::WebGl2RenderingContext>() else {
            return false;
        };
        let max_tex = gl
            .get_parameter(web_sys::WebGl2RenderingContext::MAX_TEXTURE_SIZE)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as u32;
        let renderer = gl
            .get_parameter(web_sys::WebGl2RenderingContext::RENDERER)
            .ok()
            .and_then(|v| v.as_string())
            .unwrap_or_default();
        let unmasked = gl
            .get_extension("WEBGL_debug_renderer_info")
            .ok()
            .flatten()
            .and_then(|_| gl.get_parameter(0x9246).ok())
            .and_then(|v| v.as_string())
            .unwrap_or_default();

        let hw_ok = max_tex >= MIN_TEXTURE_DIM
            && !is_software_renderer_name(&renderer)
            && !is_software_renderer_name(&unmasked);

        let wgpu_ok = if hw_ok {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::GL,
                ..Default::default()
            });
            let ok = (|| -> bool {
                let Ok(surface) =
                    instance.create_surface(wgpu::SurfaceTarget::OffscreenCanvas(probe.clone()))
                else {
                    return false;
                };
                let Some(adapter) = pollster::block_on(instance.request_adapter(
                    &wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        force_fallback_adapter: false,
                        compatible_surface: Some(&surface),
                    },
                )) else {
                    return false;
                };
                let limits =
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
                if limits.max_texture_dimension_2d < MIN_TEXTURE_DIM {
                    return false;
                }
                let Ok((_device, _queue)) = pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("rfvp-retrom webgl2 probe"),
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                    },
                    None,
                )) else {
                    return false;
                };
                !surface.get_capabilities(&adapter).formats.is_empty()
            })();
            drop(instance);
            ok
        } else {
            false
        };

        lose_webgl_context(&gl);
        wgpu_ok
    }

    pub struct GpuPresenter {
        surface: wgpu::Surface<'static>,
        surface_config: wgpu::SurfaceConfiguration,
        resources: Arc<GpuCommonResources>,
        render_target: RenderTarget,
        prim_renderer: GpuPrimRenderer,
        dissolve_vb: wgpu::Buffer,
        dissolve_ib: wgpu::Buffer,
        overlay_vb: wgpu::Buffer,
        overlay_ib: wgpu::Buffer,
        overlay_tex: GpuTexture,
        virtual_size: (u32, u32),
        context_lost: bool,
    }

    impl GpuPresenter {
        pub fn try_init(canvas: web_sys::OffscreenCanvas, size: (u32, u32)) -> Option<Self> {
            if !probe_hw_webgl2() {
                return None;
            }
            let (w, h) = (size.0.max(1), size.1.max(1));
            canvas.set_width(w);
            canvas.set_height(h);

            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::GL,
                ..Default::default()
            });
            let surface = instance
                .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))
                .ok()?;
            let adapter = pollster::block_on(instance.request_adapter(
                &wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: Some(&surface),
                },
            ))?;
            let limits =
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
            if limits.max_texture_dimension_2d < MIN_TEXTURE_DIM {
                return None;
            }
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("rfvp-retrom webgl2 device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                },
                None,
            ))
            .ok()?;

            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| f.is_srgb())
                .or_else(|| caps.formats.first().copied())?;
            let alpha_mode = caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto);
            let surface_config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surface.configure(&device, &surface_config);

            let queue = Arc::new(queue);
            let bind_group_layouts = BindGroupLayouts::new(&device);
            let pipelines = Pipelines::new(&device, &queue, &bind_group_layouts, format);
            let resources = Arc::new(GpuCommonResources {
                device,
                queue,
                render_buffer_size: std::sync::RwLock::new((w, h)),
                bind_group_layouts,
                pipelines,
            });
            let render_target = RenderTarget::new(&resources, (w, h), (w, h), Some("rfvp_rt"));
            let prim_renderer = GpuPrimRenderer::new(resources.clone(), (w, h));

            let wf = w as f32;
            let hf = h as f32;
            let dverts = [
                PosVertex { position: vec3(0.0, 0.0, 0.0) },
                PosVertex { position: vec3(wf, 0.0, 0.0) },
                PosVertex { position: vec3(wf, hf, 0.0) },
                PosVertex { position: vec3(0.0, hf, 0.0) },
            ];
            let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
            let dissolve_vb =
                resources
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rfvp.dissolve.vb"),
                        contents: bytemuck::cast_slice(&dverts),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
            let dissolve_ib =
                resources
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rfvp.dissolve.ib"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });

            let overts = [
                PosColTexVertex {
                    position: Vec3::new(0.0, 0.0, 0.0),
                    color: Vec4::ONE,
                    texture_coordinate: Vec2::new(0.0, 0.0),
                },
                PosColTexVertex {
                    position: Vec3::new(wf, 0.0, 0.0),
                    color: Vec4::ONE,
                    texture_coordinate: Vec2::new(1.0, 0.0),
                },
                PosColTexVertex {
                    position: Vec3::new(wf, hf, 0.0),
                    color: Vec4::ONE,
                    texture_coordinate: Vec2::new(1.0, 1.0),
                },
                PosColTexVertex {
                    position: Vec3::new(0.0, hf, 0.0),
                    color: Vec4::ONE,
                    texture_coordinate: Vec2::new(0.0, 1.0),
                },
            ];
            let overlay_vb =
                resources
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rfvp.overlay.vb"),
                        contents: bytemuck::cast_slice(&overts),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
            let overlay_ib =
                resources
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rfvp.overlay.ib"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });
            let blank = DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, image::Rgba([0, 0, 0, 0])));
            let overlay_tex = GpuTexture::new(&resources, &blank, Some("rfvp.overlay.tex"));

            Some(Self {
                surface,
                surface_config,
                resources,
                render_target,
                prim_renderer,
                dissolve_vb,
                dissolve_ib,
                overlay_vb,
                overlay_ib,
                overlay_tex,
                virtual_size: (w, h),
                context_lost: false,
            })
        }

        pub fn is_context_lost(&self) -> bool {
            self.context_lost
        }

        pub fn on_context_lost(&mut self) {
            self.context_lost = true;
        }

        pub fn render(
            &mut self,
            motion: &MotionManager,
            soft_helper: &mut SoftRenderer,
            overlay_rgba: Option<&[u8]>,
        ) {
            if self.context_lost {
                return;
            }
            // Synchronous mask-dissolve snapshot using the CPU helper (avoids wgpu map_async deadlock).
            if self.prim_renderer.mask_wants_snapshot(motion) {
                let (w, h) = self.virtual_size;
                let pixels = soft_helper.pixels_rgba8().to_vec();
                if let Some(img) = RgbaImage::from_raw(w, h, pixels) {
                    self.prim_renderer.set_mask_snapshot(motion, img);
                }
            }

            self.prim_renderer.rebuild(&self.resources, motion);

            let dissolve_color = match motion.get_dissolve_type() {
                DissolveType::Static | DissolveType::ColoredFadeIn | DissolveType::ColoredFadeOut => {
                    let alpha = motion.get_dissolve_alpha();
                    if alpha > 0.0 {
                        let c = motion.color_manager().get_entry(motion.get_dissolve_color_id() as u8);
                        Some(vec4(
                            c.get_r() as f32 / 255.0,
                            c.get_g() as f32 / 255.0,
                            c.get_b() as f32 / 255.0,
                            (c.get_a() as f32 / 255.0) * alpha,
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let alpha2 = motion.get_dissolve2_alpha();
            let dissolve2_color = if alpha2 > 0.0 {
                let c = motion
                    .color_manager()
                    .get_entry(motion.get_dissolve2_color_id() as u8);
                Some(vec4(
                    c.get_r() as f32 / 255.0,
                    c.get_g() as f32 / 255.0,
                    c.get_b() as f32 / 255.0,
                    (c.get_a() as f32 / 255.0) * alpha2,
                ))
            } else {
                None
            };

            if let Some(rgba) = overlay_rgba {
                let (w, h) = self.virtual_size;
                if let Some(img) = RgbaImage::from_raw(w, h, rgba.to_vec()) {
                    let dyn_img = DynamicImage::ImageRgba8(img);
                    if !self.overlay_tex.update_rgba8(&self.resources, &dyn_img) {
                        self.overlay_tex =
                            GpuTexture::new(&self.resources, &dyn_img, Some("rfvp.overlay.tex"));
                    }
                }
            }

            let mut encoder =
                self.resources
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rfvp.retrom.frame"),
                    });
            self.prim_renderer
                .capture_prev_frame(&self.resources, &mut encoder, &self.render_target);

            {
                let mut pass = self
                    .render_target
                    .begin_srgb_render_pass(&mut encoder, Some("rfvp.virtual"));
                let proj = self.render_target.projection_matrix();
                self.prim_renderer
                    .draw_virtual_root0(&mut pass, &self.resources.pipelines.sprite, proj);
                let mk_fill = || VertexSource::VertexIndexBuffer {
                    vertex_buffer: &self.dissolve_vb,
                    index_buffer: &self.dissolve_ib,
                    indices: 0..6,
                    instances: 0..1,
                };
                if let Some(color) = dissolve_color {
                    self.resources
                        .pipelines
                        .fill
                        .draw(&mut pass, mk_fill(), proj, color);
                }
                if let Some(color) = dissolve2_color {
                    self.resources
                        .pipelines
                        .fill
                        .draw(&mut pass, mk_fill(), proj, color);
                }
                self.prim_renderer
                    .draw_virtual_overlay(&mut pass, &self.resources.pipelines.sprite, proj);
            }

            let output = match self.surface.get_current_texture() {
                Ok(o) => o,
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    self.surface
                        .configure(&self.resources.device, &self.surface_config);
                    return;
                }
                Err(_) => return,
            };

            let view = output
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rfvp.present"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                let proj = self.render_target.projection_matrix();
                self.resources.pipelines.sprite_screen.draw(
                    &mut pass,
                    self.render_target.vertex_source(),
                    self.render_target.bind_group(),
                    proj,
                );
                if overlay_rgba.is_some() {
                    let src = VertexSource::VertexIndexBuffer {
                        vertex_buffer: &self.overlay_vb,
                        index_buffer: &self.overlay_ib,
                        indices: 0..6,
                        instances: 0..1,
                    };
                    self.resources.pipelines.sprite_screen.draw(
                        &mut pass,
                        src,
                        self.overlay_tex.bind_group(),
                        proj,
                    );
                }
            }
            self.resources.queue.submit(Some(encoder.finish()));
            output.present();
        }
    }
}

pub struct WebPresenter {
    size: (u32, u32),
    soft: SoftRenderer,
    #[cfg(target_arch = "wasm32")]
    gpu: Option<gpu::GpuPresenter>,
    /// Retained RGBA8 buffer for modal overlays and GPU screenshots (lazily allocated).
    present_buf: Vec<u8>,
    /// True when `present_buf` holds the current presented CPU frame (overlay or GPU screenshot).
    has_overlay: bool,
    frame_seq: u32,
}

impl WebPresenter {
    pub fn new(
        size: (u32, u32),
        #[cfg(target_arch = "wasm32")] canvas_js: JsValue,
    ) -> Self {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let soft = SoftRenderer::new(w, h, PixelFormat::Rgba8)
            .expect("SoftRenderer::new should succeed for valid dimensions");
        #[cfg(target_arch = "wasm32")]
        let gpu = if !canvas_js.is_null() && !canvas_js.is_undefined() {
            canvas_js
                .dyn_into::<web_sys::OffscreenCanvas>()
                .ok()
                .and_then(|c| gpu::GpuPresenter::try_init(c, (w, h)))
        } else {
            None
        };
        Self {
            size: (w, h),
            soft,
            #[cfg(target_arch = "wasm32")]
            gpu,
            present_buf: Vec::new(),
            has_overlay: false,
            frame_seq: 0,
        }
    }

    pub fn uses_gpu(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            false
        }
    }

    pub fn width(&self) -> u32 {
        self.size.0
    }

    pub fn height(&self) -> u32 {
        self.size.1
    }

    pub fn frame_seq(&self) -> u32 {
        self.frame_seq
    }

    pub fn present_pixels(&self) -> &[u8] {
        if self.has_overlay || self.uses_gpu() {
            &self.present_buf
        } else {
            self.soft.pixels_rgba8()
        }
    }

    pub fn is_gpu_context_lost(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.gpu.as_ref().is_some_and(|g| g.is_context_lost())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            false
        }
    }

    pub fn on_gpu_context_lost(&mut self) {
        #[cfg(target_arch = "wasm32")]
        if let Some(g) = self.gpu.as_mut() {
            g.on_context_lost();
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn recover_gpu_context(&mut self, canvas_js: JsValue) -> bool {
        let Ok(canvas) = canvas_js.dyn_into::<web_sys::OffscreenCanvas>() else {
            return false;
        };
        if let Some(new_gpu) = gpu::GpuPresenter::try_init(canvas, self.size) {
            self.gpu = Some(new_gpu);
            true
        } else {
            false
        }
    }

    /// Synchronously capture a save thumbnail from the last rendered scene (or render on demand
    /// when running on the GPU path) without any blocking GPU readback.
    pub fn capture_thumbnail(&mut self, motion: &MotionManager, thumb_w: u32, thumb_h: u32) -> Vec<u8> {
        if self.uses_gpu() {
            let _ = self.soft.render_motion(motion);
        }
        self.soft.capture_thumbnail_rgba(thumb_w, thumb_h)
    }

    /// Ensure `present_pixels()` returns an up-to-date RGBA8 frame for screenshot export.
    pub fn prepare_screenshot(
        &mut self,
        gd: &GameData,
        exit_modal: &ExitConfirmModal,
        legacy_modal: &LegacySaveLoadModal,
        legacy_bar: &LegacyMenuBar,
        legacy_bar_visible: bool,
    ) {
        if self.uses_gpu() {
            let _ = self.soft.render_motion(gd.motion_manager());
            self.copy_soft_with_overlays(
                gd,
                exit_modal,
                legacy_modal,
                legacy_bar,
                legacy_bar_visible,
            );
            self.has_overlay = true;
        }
    }

    fn copy_soft_with_overlays(
        &mut self,
        gd: &GameData,
        exit_modal: &ExitConfirmModal,
        legacy_modal: &LegacySaveLoadModal,
        legacy_bar: &LegacyMenuBar,
        legacy_bar_visible: bool,
    ) {
        let src = self.soft.pixels_rgba8();
        if self.present_buf.len() != src.len() {
            self.present_buf.resize(src.len(), 0);
        }
        self.present_buf.copy_from_slice(src);
        let (w, h) = self.size;
        if legacy_bar_visible {
            legacy_bar.composite_rgba(&mut self.present_buf, w, h);
        }
        if legacy_modal.is_active() {
            legacy_modal.composite_rgba(&mut self.present_buf, w, h, gd);
        }
        if exit_modal.is_active() {
            exit_modal.composite_rgba(&mut self.present_buf, w, h);
        }
    }

    pub fn render_frame(
        &mut self,
        gd: &GameData,
        exit_modal: &ExitConfirmModal,
        legacy_modal: &LegacySaveLoadModal,
        legacy_bar: &LegacyMenuBar,
        legacy_bar_visible: bool,
    ) {
        let need_overlay =
            exit_modal.is_active() || legacy_modal.is_active() || legacy_bar_visible;
        #[cfg(target_arch = "wasm32")]
        if let Some(gpu) = self.gpu.as_mut() {
            self.has_overlay = need_overlay;
            if need_overlay {
                let target_len = (self.size.0 as usize) * (self.size.1 as usize) * 4;
                if self.present_buf.len() != target_len {
                    self.present_buf.resize(target_len, 0);
                }
                self.present_buf.fill(0);
                let (w, h) = self.size;
                if legacy_bar_visible {
                    legacy_bar.composite_rgba(&mut self.present_buf, w, h);
                }
                if legacy_modal.is_active() {
                    legacy_modal.composite_rgba(&mut self.present_buf, w, h, gd);
                }
                if exit_modal.is_active() {
                    exit_modal.composite_rgba(&mut self.present_buf, w, h);
                }
                gpu.render(gd.motion_manager(), &mut self.soft, Some(&self.present_buf));
            } else {
                gpu.render(gd.motion_manager(), &mut self.soft, None);
            }
            self.frame_seq = self.frame_seq.wrapping_add(1);
            return;
        }

        let _ = self.soft.render_motion(gd.motion_manager());
        self.has_overlay = need_overlay;
        if need_overlay {
            self.copy_soft_with_overlays(
                gd,
                exit_modal,
                legacy_modal,
                legacy_bar,
                legacy_bar_visible,
            );
        }
        self.frame_seq = self.frame_seq.wrapping_add(1);
    }
}

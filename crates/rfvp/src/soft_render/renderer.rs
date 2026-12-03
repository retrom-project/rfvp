use glam::{vec2, vec3, vec4, Mat4, Vec2, Vec4};
use image::{DynamicImage, GenericImageView};

use super::{PixelFormat, SoftFramebuffer, SoftRenderError};
use crate::subsystem::resources::{
    color_manager::ColorManager,
    graph_buff::{GraphBuff, GraphBuffLoadKind},
    motion_manager::{snow::SnowMotion, DissolveType, MotionManager},
    prim::{Prim, PrimManager, PrimType},
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SoftRendererStats {
    pub quad_count: usize,
    pub draw_calls: usize,
}

#[derive(Debug)]
pub struct SoftRenderer {
    virtual_size: (u32, u32),
    framebuffer: SoftFramebuffer,
    stats: SoftRendererStats,
    /// Blend mode of the prim being rasterized: `PrimSetBlend(id, 1)` is additive
    /// (SRCALPHA/ONE) in the original engine.
    additive: bool,
    mask_frame: crate::rendering::mask_dissolve::MaskDissolveFrame,
    /// The frame last shown, for Sprt texture id -1 (when the last frame drew one).
    prev_frame: Option<DynamicImage>,
    /// Whether the frame drawn last has a Sprt with texture id -1.
    wants_prev_frame: bool,
}

#[derive(Debug, Clone, Copy)]
struct Vertex {
    pos: Vec2,
    uv: Vec2,
    color: Vec4,
}

#[derive(Debug, Clone, Copy)]
enum TextureRef<'a> {
    Graph {
        graph_id: u16,
        graph: &'a GraphBuff,
        image: &'a DynamicImage,
    },
    /// The frame last shown (Sprt texture id -1).
    PrevFrame(&'a DynamicImage),
    White,
}

impl SoftRenderer {
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Result<Self, SoftRenderError> {
        Ok(Self {
            virtual_size: (width.max(1), height.max(1)),
            framebuffer: SoftFramebuffer::new(width.max(1), height.max(1), format)?,
            stats: SoftRendererStats::default(),
            additive: false,
            mask_frame: Default::default(),
            prev_frame: None,
            wants_prev_frame: false,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), SoftRenderError> {
        self.virtual_size = (width.max(1), height.max(1));
        self.framebuffer.resize(width.max(1), height.max(1))
    }

    pub fn framebuffer(&self) -> &SoftFramebuffer {
        &self.framebuffer
    }

    pub fn framebuffer_mut(&mut self) -> &mut SoftFramebuffer {
        &mut self.framebuffer
    }

    pub fn stats(&self) -> SoftRendererStats {
        self.stats
    }

    pub fn pixels_rgba8(&self) -> &[u8] {
        self.framebuffer.pixels()
    }

    /// Render the current scene (or reuse the last rendered framebuffer when `already_rendered`)
    /// and downscale cleanly to `thumb_w x thumb_h` RGBA8 for native save thumbnails.
    pub fn capture_thumbnail_rgba(&self, thumb_w: u32, thumb_h: u32) -> Vec<u8> {
        let fb = &self.framebuffer;
        let tw = thumb_w.max(1);
        let th = thumb_h.max(1);
        let (w, h) = (fb.width(), fb.height());
        if fb.format() == PixelFormat::Rgba8 && fb.stride() == (w as usize) * 4 {
            if w == tw && h == th {
                return fb.pixels().to_vec();
            }
            return crate::host_api::soft_raster::downscale_rgba8(fb.pixels(), w, h, tw, th);
        }
        let Some(rgba) = self.framebuffer_rgba() else {
            return vec![0u8; (tw as usize) * (th as usize) * 4];
        };
        if w == tw && h == th {
            rgba.into_raw()
        } else {
            crate::host_api::soft_raster::downscale_rgba8(rgba.as_raw(), w, h, tw, th)
        }
    }

    pub fn render_frame(
        &mut self,
        motion: &MotionManager,
    ) -> Result<&SoftFramebuffer, SoftRenderError> {
        self.render_motion(motion)?;
        Ok(self.framebuffer())
    }

    pub fn render_motion(&mut self, motion: &MotionManager) -> Result<(), SoftRenderError> {
        self.stats = SoftRendererStats::default();
        // A mask dissolve that just started wipes away the frame last shown.
        if self.mask_frame.wants_snapshot(motion) {
            if let Some(frame) = self.framebuffer_rgba() {
                self.mask_frame.set_snapshot(motion, frame);
            }
        }
        // Sprt texture id -1 draws the frame last shown (when the last frame drew one).
        self.prev_frame = if self.wants_prev_frame {
            self.framebuffer_rgba().map(DynamicImage::ImageRgba8)
        } else {
            None
        };
        self.wants_prev_frame = false;
        self.framebuffer.clear_rgba(0, 0, 0, 255);

        let prim_manager = motion.prim_manager();
        let graphs = motion.graphs();
        let snow_motions = motion.snow_motions();

        let mut visit = [0u8; 4096];
        self.render_tree(
            prim_manager,
            &motion.color_manager,
            graphs,
            snow_motions,
            motion.get_v3d_x(),
            motion.get_v3d_y(),
            motion.get_v3d_z(),
            0,
            0.0,
            0.0,
            &mut visit,
            0,
        )?;

        self.mask_frame.prepare(motion);
        if let Some(image) = self.mask_frame.image.take() {
            let (w, h) = self.virtual_size;
            self.additive = false;
            if self.framebuffer.format() == PixelFormat::Rgba8
                && image.dimensions() == (w, h)
                && image.as_rgba8().is_some()
            {
                let rgba = image.as_rgba8().unwrap();
                let src_raw = rgba.as_raw();
                let src_stride = (w as usize) * 4;
                let dst_stride = self.framebuffer.stride();
                let dst_pixels = self.framebuffer.pixels_mut();
                for y in 0..h as usize {
                    let srow = &src_raw[y * src_stride..y * src_stride + src_stride];
                    let drow = &mut dst_pixels[y * dst_stride..y * dst_stride + src_stride];
                    blit_rgba8_opaque_or_alpha_row(drow, srow);
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let color = if image.dimensions() == (w, h) {
                            rgba_to_vec4(image.get_pixel(x, y).0)
                        } else {
                            sample_linear(&image, vec2((x as f32 + 0.5)/w as f32, (y as f32 + 0.5)/h as f32))
                        };
                        self.blend_pixel(x, y, color);
                    }
                }
            }
            self.mask_frame.image = Some(image);
            self.stats.quad_count += 1;
            self.stats.draw_calls += 1;
        }

        if let Some(color) = self.dissolve_color(motion)? {
            self.fill_rect(
                0.0,
                0.0,
                self.virtual_size.0 as f32,
                self.virtual_size.1 as f32,
                color,
            );
        }

        let alpha2 = motion.get_dissolve2_alpha();
        if alpha2 > 0.0 {
            let cid = motion.get_dissolve2_color_id() as u8;
            let c = motion.color_manager.get_entry(cid);
            self.fill_rect(
                0.0,
                0.0,
                self.virtual_size.0 as f32,
                self.virtual_size.1 as f32,
                vec4(
                    c.get_r() as f32 / 255.0,
                    c.get_g() as f32 / 255.0,
                    c.get_b() as f32 / 255.0,
                    (c.get_a() as f32 / 255.0) * alpha2,
                ),
            );
        }

        let root = prim_manager.get_custom_root_prim_id() as i16;
        if root != 0 {
            let mut visit = [0u8; 4096];
            self.render_tree(
                prim_manager,
                &motion.color_manager,
                graphs,
                snow_motions,
                motion.get_v3d_x(),
                motion.get_v3d_y(),
                motion.get_v3d_z(),
                root,
                0.0,
                0.0,
                &mut visit,
                0,
            )?;
        }

        Ok(())
    }

    fn dissolve_color(&self, motion: &MotionManager) -> Result<Option<Vec4>, SoftRenderError> {
        match motion.get_dissolve_type() {
            DissolveType::None => Ok(None),
            DissolveType::MaskFadeIn | DissolveType::MaskFadeInOut | DissolveType::MaskFadeOut => {
                // The mask was composited separately, before color overlays and HUD/text.
                Ok(None)
            }
            DissolveType::Static | DissolveType::ColoredFadeIn | DissolveType::ColoredFadeOut => {
                let alpha = motion.get_dissolve_alpha();
                if alpha <= 0.0 {
                    return Ok(None);
                }
                let cid = motion.get_dissolve_color_id() as u8;
                let c = motion.color_manager.get_entry(cid);
                Ok(Some(vec4(
                    c.get_r() as f32 / 255.0,
                    c.get_g() as f32 / 255.0,
                    c.get_b() as f32 / 255.0,
                    (c.get_a() as f32 / 255.0) * alpha,
                )))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_tree(
        &mut self,
        prim_manager: &PrimManager,
        color_manager: &ColorManager,
        graphs: &[GraphBuff],
        snow_motions: &[SnowMotion],
        v3d_x: i32,
        v3d_y: i32,
        v3d_z: i32,
        prim_id: i16,
        parent_x: f32,
        parent_y: f32,
        visit: &mut [u8],
        depth: usize,
    ) -> Result<(), SoftRenderError> {
        if prim_id < 0 {
            return Ok(());
        }
        let prim_idx = prim_id as usize;
        if prim_idx >= visit.len() || depth > 4096 || visit[prim_idx] != 0 {
            return Ok(());
        }
        visit[prim_idx] = 1;

        let base_prim = prim_manager.get_prim_immutable(prim_id);
        if !base_prim.get_draw_flag() {
            visit[prim_idx] = 2;
            return Ok(());
        }

        let draw_x = base_prim.get_x() as f32;
        let draw_y = base_prim.get_y() as f32;
        let draw_alpha = base_prim.get_alpha() as f32 / 255.0;

        let mut draw_id = prim_id;
        let mut sprt = base_prim.get_sprt();
        // A sprite chain that loops back on itself must not hang the frame.
        let mut sprt_steps = 0u32;
        while sprt != -1 {
            sprt_steps += 1;
            if sprt_steps > 4096 {
                visit[prim_idx] = 2;
                return Ok(());
            }
            if sprt < 0 || sprt >= 4096 {
                visit[prim_idx] = 2;
                return Ok(());
            }
            let sref = prim_manager.get_prim_immutable(sprt);
            if !sref.get_draw_flag() {
                visit[prim_idx] = 2;
                return Ok(());
            }
            draw_id = sprt;
            sprt = sref.get_sprt();
        }

        let draw_prim = prim_manager.get_prim_immutable(draw_id);
        let first_child = draw_prim.get_first_child_idx();
        self.additive = draw_prim.get_blend();

        match draw_prim.get_type() {
            PrimType::PrimTypeGroup | PrimType::PrimTypeNone => {}
            PrimType::PrimTypeSprt => self.draw_sprite_prim(
                &draw_prim, graphs, parent_x, parent_y, draw_x, draw_y, draw_alpha, v3d_x, v3d_y,
                v3d_z,
            )?,
            PrimType::PrimTypeText => self.draw_text_prim(
                &draw_prim, graphs, parent_x, parent_y, draw_x, draw_y, draw_alpha, v3d_x, v3d_y,
                v3d_z,
            )?,
            PrimType::PrimTypeSnow => self.draw_snow_prim(
                &draw_prim,
                graphs,
                snow_motions,
                parent_x,
                parent_y,
                draw_x,
                draw_y,
                draw_alpha,
            )?,
            PrimType::PrimTypeTile => self.draw_tile_prim(
                &draw_prim,
                color_manager,
                parent_x,
                parent_y,
                draw_x,
                draw_y,
                draw_alpha,
                v3d_x,
                v3d_y,
                v3d_z,
            ),
        }

        let mut children = Vec::new();
        let mut child = first_child;
        let mut steps = 0usize;
        while child != -1 && steps < 4096 {
            steps += 1;
            if child < 0 || child >= 4096 {
                break;
            }
            children.push(child);
            let p = prim_manager.get_prim_immutable(child);
            child = p.get_next_sibling_idx();
        }

        let next_parent_x = parent_x + draw_x;
        let next_parent_y = parent_y + draw_y;
        drop(draw_prim);
        drop(base_prim);

        for cid in children {
            self.render_tree(
                prim_manager,
                color_manager,
                graphs,
                snow_motions,
                v3d_x,
                v3d_y,
                v3d_z,
                cid,
                next_parent_x,
                next_parent_y,
                visit,
                depth + 1,
            )?;
        }

        visit[prim_idx] = 2;
        Ok(())
    }

    /// The framebuffer as RGBA8.
    fn framebuffer_rgba(&self) -> Option<image::RgbaImage> {
        let fb = &self.framebuffer;
        let (w, h) = (fb.width(), fb.height());
        let row_bytes = (w as usize) * 4;
        let stride = fb.stride();
        let src = fb.pixels();
        if fb.format() == PixelFormat::Rgba8 && stride == row_bytes {
            return image::RgbaImage::from_raw(w, h, src[..row_bytes * h as usize].to_vec());
        }
        let mut rgba = Vec::with_capacity(row_bytes * h as usize);
        match fb.format() {
            PixelFormat::Rgba8 => {
                for y in 0..h as usize {
                    rgba.extend_from_slice(&src[y * stride..y * stride + row_bytes]);
                }
            }
            PixelFormat::Bgra8 => {
                for y in 0..h as usize {
                    for px in src[y * stride..y * stride + row_bytes].chunks_exact(4) {
                        rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                    }
                }
            }
        }
        image::RgbaImage::from_raw(w, h, rgba)
    }

    /// Sprt texture id -1: the frame last shown, stretched over the screen (or the prim's W/H
    /// with attr bit 1). The whole frame is always sampled; U/V are not used.
    #[allow(clippy::too_many_arguments)]
    fn draw_prev_frame_prim(
        &mut self,
        prim: &Prim,
        parent_x: f32,
        parent_y: f32,
        draw_x: f32,
        draw_y: f32,
        draw_alpha: f32,
        v3d_x: i32,
        v3d_y: i32,
        v3d_z: i32,
    ) -> Result<(), SoftRenderError> {
        // Copy the frame only for a sprite that shows.
        self.wants_prev_frame |= draw_alpha > 0.0;
        let attr = prim.get_attr();
        let (mut w, mut h) = (self.virtual_size.0 as f32, self.virtual_size.1 as f32);
        if (attr & 1) != 0 {
            w = prim.get_w() as f32;
            h = prim.get_h() as f32;
        }
        if w <= 0.0 || h <= 0.0 {
            return Ok(());
        }
        let Some(frame) = self.prev_frame.take() else {
            return Ok(());
        };
        let (pivot_x, pivot_y) = if (attr & 2) != 0 {
            (prim.get_opx() as f32, prim.get_opy() as f32)
        } else {
            (0.0, 0.0)
        };
        let model = self.build_draw_model(
            prim, parent_x, parent_y, draw_x, draw_y, 0.0, 0.0, pivot_x, pivot_y, v3d_x, v3d_y,
            v3d_z,
        );
        let result = self.draw_textured_quad(
            model,
            w,
            h,
            vec2(0.0, 0.0),
            vec2(1.0, 1.0),
            vec4(1.0, 1.0, 1.0, draw_alpha),
            TextureRef::PrevFrame(&frame),
        );
        self.prev_frame = Some(frame);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_sprite_prim(
        &mut self,
        prim: &Prim,
        graphs: &[GraphBuff],
        parent_x: f32,
        parent_y: f32,
        draw_x: f32,
        draw_y: f32,
        draw_alpha: f32,
        v3d_x: i32,
        v3d_y: i32,
        v3d_z: i32,
    ) -> Result<(), SoftRenderError> {
        let tex_id = prim.get_texture_id();
        if tex_id == -1 {
            return self.draw_prev_frame_prim(
                prim, parent_x, parent_y, draw_x, draw_y, draw_alpha, v3d_x, v3d_y, v3d_z,
            );
        }
        let graph_id = if tex_id >= 0 {
            Some(tex_id as u16)
        } else if tex_id == -2 {
            Some(crate::subsystem::resources::videoplayer::MOVIE_GRAPH_ID)
        } else {
            None
        };
        let Some(graph_id) = graph_id else {
            return Ok(());
        };
        let Some(graph) = graphs.get(graph_id as usize) else {
            return Ok(());
        };
        let Some(image) = graph.get_texture().as_ref() else {
            return Ok(());
        };
        let (tw, th) = image.dimensions();
        if tw == 0 || th == 0 {
            return Ok(());
        }

        let attr = prim.get_attr();
        let use_rect = (attr & 1) != 0;
        let (mut w, mut h, mut u, mut v, mut clip_x, mut clip_y) = if use_rect {
            let mut w = prim.get_w() as f32;
            let mut h = prim.get_h() as f32;
            if w <= 0.0 {
                w = graph.get_width() as f32;
            }
            if h <= 0.0 {
                h = graph.get_height() as f32;
            }
            (
                w,
                h,
                prim.get_u() as f32 - graph.get_offset_x() as f32,
                prim.get_v() as f32 - graph.get_offset_y() as f32,
                0.0,
                0.0,
            )
        } else {
            (
                graph.get_width() as f32,
                graph.get_height() as f32,
                0.0,
                0.0,
                0.0,
                0.0,
            )
        };

        if use_rect {
            if u < 0.0 {
                clip_x = -u;
                w += u;
                u = 0.0;
            }
            if v < 0.0 {
                clip_y = -v;
                h += v;
                v = 0.0;
            }
            w = w.min(tw as f32 - u);
            h = h.min(th as f32 - v);
        }

        if w <= 0.0 || h <= 0.0 {
            return Ok(());
        }

        let (pivot_x, pivot_y) = if (attr & 2) != 0 {
            (prim.get_opx() as f32, prim.get_opy() as f32)
        } else {
            (graph.get_u() as f32, graph.get_v() as f32)
        };
        let model = self.build_draw_model(
            prim,
            parent_x,
            parent_y,
            draw_x,
            draw_y,
            graph.get_offset_x() as f32 + clip_x,
            graph.get_offset_y() as f32 + clip_y,
            pivot_x,
            pivot_y,
            v3d_x,
            v3d_y,
            v3d_z,
        );
        self.draw_textured_quad(
            model,
            w,
            h,
            vec2(u / tw as f32, v / th as f32),
            vec2((u + w) / tw as f32, (v + h) / th as f32),
            vec4(1.0, 1.0, 1.0, draw_alpha),
            TextureRef::Graph {
                graph_id,
                graph,
                image,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_prim(
        &mut self,
        prim: &Prim,
        graphs: &[GraphBuff],
        parent_x: f32,
        parent_y: f32,
        draw_x: f32,
        draw_y: f32,
        draw_alpha: f32,
        v3d_x: i32,
        v3d_y: i32,
        v3d_z: i32,
    ) -> Result<(), SoftRenderError> {
        let slot = prim.get_text_index();
        if !(0..=31).contains(&slot) {
            return Ok(());
        }
        let graph_id = 4064u16 + slot as u16;
        let Some(graph) = graphs.get(graph_id as usize) else {
            return Ok(());
        };
        let Some(image) = graph.get_texture().as_ref() else {
            return Ok(());
        };
        let (tw, th) = image.dimensions();
        if tw == 0 || th == 0 {
            return Ok(());
        }

        let attr = prim.get_attr();
        let use_rect = (attr & 1) != 0;
        let Some(region) = graph.text_texture_region(
            tw,
            th,
            use_rect,
            prim.get_u() as f32,
            prim.get_v() as f32,
            prim.get_w() as f32,
            prim.get_h() as f32,
        ) else {
            return Ok(());
        };

        let (pivot_x, pivot_y) = if (attr & 2) != 0 {
            (prim.get_opx() as f32, prim.get_opy() as f32)
        } else {
            (graph.get_u() as f32, graph.get_v() as f32)
        };
        let model = self.build_draw_model(
            prim,
            parent_x,
            parent_y,
            draw_x,
            draw_y,
            graph.get_offset_x() as f32 + region.draw_x,
            graph.get_offset_y() as f32 + region.draw_y,
            pivot_x,
            pivot_y,
            v3d_x,
            v3d_y,
            v3d_z,
        );
        self.draw_textured_quad(
            model,
            region.draw_w,
            region.draw_h,
            vec2(region.tex_x / tw as f32, region.tex_y / th as f32),
            vec2(
                (region.tex_x + region.tex_w) / tw as f32,
                (region.tex_y + region.tex_h) / th as f32,
            ),
            vec4(1.0, 1.0, 1.0, draw_alpha),
            TextureRef::Graph {
                graph_id,
                graph,
                image,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_snow_prim(
        &mut self,
        prim: &Prim,
        graphs: &[GraphBuff],
        snow_motions: &[SnowMotion],
        parent_x: f32,
        parent_y: f32,
        draw_x: f32,
        draw_y: f32,
        draw_alpha: f32,
    ) -> Result<(), SoftRenderError> {
        let snow_id = prim.get_texture_id();
        if snow_id < 0 {
            return Ok(());
        }
        let Some(sm) = snow_motions.get(snow_id as usize) else {
            return Ok(());
        };
        if !sm.enabled
            || sm.flake_count <= 0
            || sm.texture_id < 0
            || sm.flake_w <= 1
            || sm.flake_h <= 1
        {
            return Ok(());
        }

        let a0 = sm.color_r as f32;
        let a1 = sm.color_b_or_extra as f32;
        let a2 = sm.color_g as f32;
        let p0 = sm.period_min as f32;
        let p1 = sm.time_override as f32;
        let p2 = sm.period_max as f32;
        let base_tex = sm.texture_id as i32;
        let vcnt = sm.variant_count.max(1) as u32;
        let tile_w_cfg = (sm.flake_w - 1) as f32;
        let tile_h_cfg = (sm.flake_h - 1) as f32;
        let count = sm.flake_count.max(0).min(1024) as usize;
        for j in 0..count {
            let idx = sm.flake_ptrs[j];
            let flake = &sm.flakes[idx];
            let period = flake.period;
            let alpha_u8 = if period <= p0 || p1 <= p0 {
                a0
            } else if period <= p1 {
                a0 + (period - p0) * (a1 - a0) / (p1 - p0)
            } else if period <= p2 && p2 > p1 {
                a1 + (period - p1) * (a2 - a1) / (p2 - p1)
            } else {
                a2
            };
            let alpha = (alpha_u8.clamp(0.0, 255.0) / 255.0) * draw_alpha;
            let graph_i32 = base_tex + (flake.variant_idx % vcnt) as i32;
            if graph_i32 < 0 {
                continue;
            }
            let graph_id = graph_i32 as u16;
            let Some(graph) = graphs.get(graph_id as usize) else {
                continue;
            };
            let Some(image) = graph.get_texture().as_ref() else {
                continue;
            };
            let (tw, th) = image.dimensions();
            if tw == 0 || th == 0 {
                continue;
            }
            let scale = if flake.period > 0.0 {
                1000.0 / flake.period
            } else {
                1.0
            };
            let tile_w = tile_w_cfg.min(tw as f32 - 1.0).max(0.0);
            let tile_h = tile_h_cfg.min(th as f32 - 1.0).max(0.0);
            let w = tile_w * scale;
            let h = tile_h * scale;
            let model = Mat4::from_translation(vec3(
                parent_x + draw_x + flake.x - w * 0.5,
                parent_y + draw_y + flake.y - h * 0.5,
                0.0,
            ));
            self.draw_textured_quad(
                model,
                w,
                h,
                vec2(0.0, 0.0),
                vec2(tile_w / tw as f32, tile_h / th as f32),
                vec4(1.0, 1.0, 1.0, alpha),
                TextureRef::Graph {
                    graph_id,
                    graph,
                    image,
                },
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_tile_prim(
        &mut self,
        prim: &Prim,
        color_manager: &ColorManager,
        parent_x: f32,
        parent_y: f32,
        draw_x: f32,
        draw_y: f32,
        draw_alpha: f32,
        _v3d_x: i32,
        _v3d_y: i32,
        _v3d_z: i32,
    ) {
        let w = prim.get_w() as f32;
        let h = prim.get_h() as f32;
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let c = color_manager.tile_color(prim.get_tile());
        let color = vec4(
            c.get_r() as f32 / 255.0,
            c.get_g() as f32 / 255.0,
            c.get_b() as f32 / 255.0,
            draw_alpha * (c.get_a() as f32 / 255.0),
        );
        // The original engine's draw_color_tile() uses only the accumulated
        // parent position plus the tile's X/Y and W/H. Tile primitives do not
        // apply rotation, scale, pivot, or V3D.
        let model = Mat4::from_translation(vec3(
            parent_x + draw_x,
            parent_y + draw_y,
            0.0,
        ));
        let _ = self.draw_textured_quad(
            model,
            w,
            h,
            vec2(0.0, 0.0),
            vec2(1.0, 1.0),
            color,
            TextureRef::White,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn build_draw_model(
        &self,
        prim: &Prim,
        parent_x: f32,
        parent_y: f32,
        draw_x: f32,
        draw_y: f32,
        off_x: f32,
        off_y: f32,
        pivot_x: f32,
        pivot_y: f32,
        v3d_x: i32,
        v3d_y: i32,
        v3d_z: i32,
    ) -> Mat4 {
        let theta = -(prim.get_angle() as f32) * std::f32::consts::TAU / 3600.0;
        let attr = prim.get_attr();
        let pos_x = parent_x + draw_x;
        let pos_y = parent_y + draw_y;
        let local_x = off_x - pivot_x;
        let local_y = off_y - pivot_y;

        if (attr & 4) != 0 {
            let (vw, vh) = (self.virtual_size.0 as f32, self.virtual_size.1 as f32);
            let center_x = vw * 0.5;
            let center_y = vh * 0.5;
            let mut fx = prim.get_factor_x() as f32;
            let mut fy = prim.get_factor_y() as f32;
            if fx.abs() < 1e-6 {
                fx = 1.0;
            }
            if fy.abs() < 1e-6 {
                fy = 1.0;
            }
            let mut depth = prim.get_z() as f32 - v3d_z as f32;
            if depth.abs() < 1e-3 {
                depth = 1.0;
            }
            let sx = fx / depth;
            let sy = fy / depth;
            let cam_shift_x = 1000.0 * (v3d_x as f32) / fx;
            let cam_shift_y = 1000.0 * (v3d_y as f32) / fy;
            Mat4::from_translation(vec3(center_x, center_y, 0.0))
                * Mat4::from_scale(vec3(sx, sy, 1.0))
                * Mat4::from_translation(vec3(pos_x - cam_shift_x, pos_y - cam_shift_y, 0.0))
                * Mat4::from_rotation_z(theta)
                * Mat4::from_translation(vec3(local_x, local_y, 0.0))
        } else {
            let sx = prim.get_factor_x() as f32 / 1000.0;
            let sy = prim.get_factor_y() as f32 / 1000.0;
            Mat4::from_translation(vec3(pos_x + pivot_x, pos_y + pivot_y, 0.0))
                * Mat4::from_scale(vec3(sx, sy, 1.0))
                * Mat4::from_rotation_z(theta)
                * Mat4::from_translation(vec3(local_x, local_y, 0.0))
        }
    }

    fn draw_textured_quad(
        &mut self,
        model: Mat4,
        dst_w: f32,
        dst_h: f32,
        uv0: Vec2,
        uv1: Vec2,
        color: Vec4,
        texture: TextureRef<'_>,
    ) -> Result<(), SoftRenderError> {
        if color.w <= 0.0 || dst_w <= 0.0 || dst_h <= 0.0 {
            return Ok(());
        }
        // Fast path: axis-aligned quads (zero rotation/skew, positive scale) cover nearly all
        // VN backgrounds, sprites, text boxes, UI buttons, and color tiles.
        let no_rot = model.x_axis.y.abs() <= 1e-5
            && model.y_axis.x.abs() <= 1e-5
            && model.x_axis.x > 0.0
            && model.y_axis.y > 0.0;
        if self.framebuffer.format() == PixelFormat::Rgba8 {
            if no_rot {
                self.draw_axis_aligned_rgba8(model, dst_w, dst_h, uv0, uv1, color, texture);
            } else {
                self.draw_affine_quad_rgba8(model, dst_w, dst_h, uv0, uv1, color, texture);
            }
            self.stats.quad_count += 1;
            self.stats.draw_calls += 1;
            return Ok(());
        }

        let p0 = model.transform_point3(vec3(0.0, dst_h, 0.0)).truncate();
        let p1 = model.transform_point3(vec3(0.0, 0.0, 0.0)).truncate();
        let p2 = model.transform_point3(vec3(dst_w, dst_h, 0.0)).truncate();
        let p3 = model.transform_point3(vec3(dst_w, 0.0, 0.0)).truncate();
        let v0 = Vertex {
            pos: p0,
            color,
            uv: vec2(uv0.x, uv1.y),
        };
        let v1 = Vertex {
            pos: p1,
            color,
            uv: vec2(uv0.x, uv0.y),
        };
        let v2 = Vertex {
            pos: p2,
            color,
            uv: vec2(uv1.x, uv1.y),
        };
        let v3 = Vertex {
            pos: p3,
            color,
            uv: vec2(uv1.x, uv0.y),
        };
        self.raster_triangle(v0, v1, v2, texture);
        self.raster_triangle(v2, v1, v3, texture);
        self.stats.quad_count += 1;
        self.stats.draw_calls += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_axis_aligned_rgba8(
        &mut self,
        model: Mat4,
        dst_w: f32,
        dst_h: f32,
        uv0: Vec2,
        uv1: Vec2,
        color: Vec4,
        texture: TextureRef<'_>,
    ) {
        let x0f = model.w_axis.x;
        let y0f = model.w_axis.y;
        let x1f = x0f + model.x_axis.x * dst_w;
        let y1f = y0f + model.y_axis.y * dst_h;
        let fb_w = self.framebuffer.width() as i32;
        let fb_h = self.framebuffer.height() as i32;
        let min_x = (x0f.floor() as i32).max(0);
        let min_y = (y0f.floor() as i32).max(0);
        let max_x = (x1f.ceil() as i32).min(fb_w);
        let max_y = (y1f.ceil() as i32).min(fb_h);
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let cr = (color.x.clamp(0.0, 1.0) * 255.0).round() as u32;
        let cg = (color.y.clamp(0.0, 1.0) * 255.0).round() as u32;
        let cb = (color.z.clamp(0.0, 1.0) * 255.0).round() as u32;
        let ca = (color.w.clamp(0.0, 1.0) * 255.0).round() as u32;
        if ca == 0 {
            return;
        }
        let additive = self.additive;
        let stride = self.framebuffer.stride();
        let dst_pixels = self.framebuffer.pixels_mut();

        let src_img = match texture {
            TextureRef::White => {
                if !additive && ca == 255 {
                    let px = [cr as u8, cg as u8, cb as u8, 255];
                    let quad = [
                        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3], px[0], px[1],
                        px[2], px[3], px[0], px[1], px[2], px[3],
                    ];
                    for y in min_y..max_y {
                        let drow = &mut dst_pixels[(y as usize) * stride + (min_x as usize) * 4
                            ..(y as usize) * stride + (max_x as usize) * 4];
                        let mut chunks = drow.chunks_exact_mut(16);
                        for c in &mut chunks {
                            c.copy_from_slice(&quad);
                        }
                        for c in chunks.into_remainder().chunks_exact_mut(4) {
                            c.copy_from_slice(&px);
                        }
                    }
                } else {
                    let inv = 255 - ca;
                    let sr_a = cr * ca;
                    let sg_a = cg * ca;
                    let sb_a = cb * ca;
                    let add_r = div255(sr_a);
                    let add_g = div255(sg_a);
                    let add_b = div255(sb_a);
                    for y in min_y..max_y {
                        let drow = &mut dst_pixels[(y as usize) * stride + (min_x as usize) * 4
                            ..(y as usize) * stride + (max_x as usize) * 4];
                        if additive {
                            for d in drow.chunks_exact_mut(4) {
                                d[0] = (d[0] as u32 + add_r).min(255) as u8;
                                d[1] = (d[1] as u32 + add_g).min(255) as u8;
                                d[2] = (d[2] as u32 + add_b).min(255) as u8;
                            }
                        } else {
                            for d in drow.chunks_exact_mut(4) {
                                d[0] = div255(sr_a + d[0] as u32 * inv) as u8;
                                d[1] = div255(sg_a + d[1] as u32 * inv) as u8;
                                d[2] = div255(sb_a + d[2] as u32 * inv) as u8;
                                d[3] = 255;
                            }
                        }
                    }
                }
                return;
            }
            TextureRef::PrevFrame(image) => image,
            TextureRef::Graph { image, .. } => image,
        };

        let Some(src_slice) = SrcImageSlice::from_dynamic(src_img) else {
            // Non-standard DynamicImage fallback (rare): use triangle path.
            let p0 = model.transform_point3(vec3(0.0, dst_h, 0.0)).truncate();
            let p1 = model.transform_point3(vec3(0.0, 0.0, 0.0)).truncate();
            let p2 = model.transform_point3(vec3(dst_w, dst_h, 0.0)).truncate();
            let p3 = model.transform_point3(vec3(dst_w, 0.0, 0.0)).truncate();
            let v0 = Vertex { pos: p0, color, uv: vec2(uv0.x, uv1.y) };
            let v1 = Vertex { pos: p1, color, uv: vec2(uv0.x, uv0.y) };
            let v2 = Vertex { pos: p2, color, uv: vec2(uv1.x, uv1.y) };
            let v3 = Vertex { pos: p3, color, uv: vec2(uv1.x, uv0.y) };
            self.raster_triangle(v0, v1, v2, texture);
            self.raster_triangle(v2, v1, v3, texture);
            return;
        };

        let (tw, th) = src_slice.dimensions();
        if tw == 0 || th == 0 {
            return;
        }
        let span_x = (x1f - x0f).max(1e-5);
        let span_y = (y1f - y0f).max(1e-5);
        let u_start = uv0.x * tw as f32;
        let u_span = (uv1.x - uv0.x) * tw as f32;
        let v_start = uv0.y * th as f32;
        let v_span = (uv1.y - uv0.y) * th as f32;

        let du = u_span / span_x;
        let dv = v_span / span_y;
        let unit_scale = (du - 1.0).abs() <= 1e-4 && (dv - 1.0).abs() <= 1e-4;
        let white_tint = cr == 255 && cg == 255 && cb == 255;

        if let SrcImageSlice::Rgba8 { raw: src_raw, .. } = src_slice {
            let src_stride = (tw as usize) * 4;
            if unit_scale && white_tint {
                let sx_base = (u_start + (min_x as f32 + 0.5 - x0f) * du).floor() as i32;
                let sy_base = (v_start + (min_y as f32 + 0.5 - y0f) * dv).floor() as i32;
                let tw_i = tw as i32;
                let th_i = th as i32;
                let count = (max_x - min_x) as usize;

                for row_i in 0..(max_y - min_y) as usize {
                    let sy = (sy_base + row_i as i32).clamp(0, th_i - 1) as usize;
                    let srow = &src_raw[sy * src_stride..sy * src_stride + src_stride];
                    let dy = (min_y as usize) + row_i;
                    let drow = &mut dst_pixels[dy * stride + (min_x as usize) * 4..dy * stride + (max_x as usize) * 4];

                    if sx_base >= 0 && sx_base + count as i32 <= tw_i {
                        let sslice = &srow[(sx_base as usize) * 4..(sx_base as usize + count) * 4];
                        if !additive && ca == 255 {
                            blit_rgba8_opaque_or_alpha_row(drow, sslice);
                        } else if !additive {
                            blit_rgba8_alpha_scale_row(drow, sslice, ca);
                        } else {
                            blit_rgba8_additive_row(drow, sslice, ca);
                        }
                        continue;
                    }

                    for col in 0..count {
                        let sx = (sx_base + col as i32).clamp(0, tw_i - 1) as usize * 4;
                        let a = div255(srow[sx + 3] as u32 * ca);
                        if a == 0 {
                            continue;
                        }
                        let off = col * 4;
                        if additive {
                            drow[off] = (drow[off] as u32 + div255(srow[sx] as u32 * a)).min(255) as u8;
                            drow[off + 1] = (drow[off + 1] as u32 + div255(srow[sx + 1] as u32 * a)).min(255) as u8;
                            drow[off + 2] = (drow[off + 2] as u32 + div255(srow[sx + 2] as u32 * a)).min(255) as u8;
                        } else if a == 255 {
                            drow[off..off + 4].copy_from_slice(&srow[sx..sx + 4]);
                        } else {
                            let inv = 255 - a;
                            drow[off] = div255(srow[sx] as u32 * a + drow[off] as u32 * inv) as u8;
                            drow[off + 1] = div255(srow[sx + 1] as u32 * a + drow[off + 1] as u32 * inv) as u8;
                            drow[off + 2] = div255(srow[sx + 2] as u32 * a + drow[off + 2] as u32 * inv) as u8;
                            drow[off + 3] = 255;
                        }
                    }
                }
                return;
            }
        }

        // Scaled / LumaA8 / Rgb8 axis-aligned blit with fixed-point stepping.
        let tw_max = (tw - 1) as i32;
        let th_max = (th - 1) as i32;
        let du_fp = (du * 65536.0) as i64;
        let u0_fp = ((u_start + (min_x as f32 + 0.5 - x0f) * du) * 65536.0) as i64;
        let dv_fp = (dv * 65536.0) as i64;
        let mut v_fp = ((v_start + (min_y as f32 + 0.5 - y0f) * dv) * 65536.0) as i64;

        for y in min_y..max_y {
            let sy = ((v_fp >> 16) as i32).clamp(0, th_max) as usize;
            v_fp += dv_fp;
            let drow = &mut dst_pixels[(y as usize) * stride + (min_x as usize) * 4..(y as usize) * stride + (max_x as usize) * 4];
            let mut u_fp = u0_fp;
            match src_slice {
                SrcImageSlice::Rgba8 { raw, .. } => {
                    let srow = &raw[sy * (tw as usize) * 4..(sy + 1) * (tw as usize) * 4];
                    for d in drow.chunks_exact_mut(4) {
                        let sx = ((u_fp >> 16) as i32).clamp(0, tw_max) as usize * 4;
                        u_fp += du_fp;
                        let sa = srow[sx + 3] as u32;
                        if sa == 0 {
                            continue;
                        }
                        let a = if ca == 255 { sa } else { div255(sa * ca) };
                        if a == 0 {
                            continue;
                        }
                        let sr = if white_tint { srow[sx] as u32 } else { div255(srow[sx] as u32 * cr) };
                        let sg = if white_tint { srow[sx + 1] as u32 } else { div255(srow[sx + 1] as u32 * cg) };
                        let sb = if white_tint { srow[sx + 2] as u32 } else { div255(srow[sx + 2] as u32 * cb) };
                        blend_rgba8_pixel_u32(d, sr, sg, sb, a, additive);
                    }
                }
                SrcImageSlice::LumaA8 { raw, .. } => {
                    let srow = &raw[sy * (tw as usize) * 2..(sy + 1) * (tw as usize) * 2];
                    for d in drow.chunks_exact_mut(4) {
                        let sx = ((u_fp >> 16) as i32).clamp(0, tw_max) as usize * 2;
                        u_fp += du_fp;
                        let sa = srow[sx + 1] as u32;
                        if sa == 0 {
                            continue;
                        }
                        let a = if ca == 255 { sa } else { div255(sa * ca) };
                        if a == 0 {
                            continue;
                        }
                        let lum = srow[sx] as u32;
                        let (sr, sg, sb) = if white_tint {
                            (lum, lum, lum)
                        } else {
                            (div255(lum * cr), div255(lum * cg), div255(lum * cb))
                        };
                        blend_rgba8_pixel_u32(d, sr, sg, sb, a, additive);
                    }
                }
                SrcImageSlice::Rgb8 { raw, .. } => {
                    let srow = &raw[sy * (tw as usize) * 3..(sy + 1) * (tw as usize) * 3];
                    for d in drow.chunks_exact_mut(4) {
                        let sx = ((u_fp >> 16) as i32).clamp(0, tw_max) as usize * 3;
                        u_fp += du_fp;
                        let sr = if white_tint { srow[sx] as u32 } else { div255(srow[sx] as u32 * cr) };
                        let sg = if white_tint { srow[sx + 1] as u32 } else { div255(srow[sx + 1] as u32 * cg) };
                        let sb = if white_tint { srow[sx + 2] as u32 } else { div255(srow[sx + 2] as u32 * cb) };
                        blend_rgba8_pixel_u32(d, sr, sg, sb, ca, additive);
                    }
                }
            }
        }
    }

    /// Fast fixed-point scanline rasterizer for arbitrary 2D affine-transformed quads
    /// (rotation, negative-scale flips, skew, perspective-free V3D transforms, and PrevFrame
    /// trails). Replaces per-pixel float triangle/DynamicImage fallback with exact parallelogram
    /// edge-span clipping and 16.16 fixed-point texture stepping.
    #[allow(clippy::too_many_arguments)]
    fn draw_affine_quad_rgba8(
        &mut self,
        model: Mat4,
        dst_w: f32,
        dst_h: f32,
        uv0: Vec2,
        uv1: Vec2,
        color: Vec4,
        texture: TextureRef<'_>,
    ) {
        let a = model.x_axis.x;
        let b = model.y_axis.x;
        let tx = model.w_axis.x;
        let c = model.x_axis.y;
        let d = model.y_axis.y;
        let ty = model.w_axis.y;
        let det = a * d - b * c;
        if det.abs() <= 1e-8 {
            return;
        }

        let cr = (color.x.clamp(0.0, 1.0) * 255.0).round() as u32;
        let cg = (color.y.clamp(0.0, 1.0) * 255.0).round() as u32;
        let cb = (color.z.clamp(0.0, 1.0) * 255.0).round() as u32;
        let ca = (color.w.clamp(0.0, 1.0) * 255.0).round() as u32;
        if ca == 0 {
            return;
        }

        let src_slice = match texture {
            TextureRef::White => None,
            TextureRef::PrevFrame(img) | TextureRef::Graph { image: img, .. } => {
                match SrcImageSlice::from_dynamic(img) {
                    Some(s) => Some(s),
                    None => {
                        let p0 = model.transform_point3(vec3(0.0, dst_h, 0.0)).truncate();
                        let p1 = model.transform_point3(vec3(0.0, 0.0, 0.0)).truncate();
                        let p2 = model.transform_point3(vec3(dst_w, dst_h, 0.0)).truncate();
                        let p3 = model.transform_point3(vec3(dst_w, 0.0, 0.0)).truncate();
                        let v0 = Vertex { pos: p0, color, uv: vec2(uv0.x, uv1.y) };
                        let v1 = Vertex { pos: p1, color, uv: vec2(uv0.x, uv0.y) };
                        let v2 = Vertex { pos: p2, color, uv: vec2(uv1.x, uv1.y) };
                        let v3 = Vertex { pos: p3, color, uv: vec2(uv1.x, uv0.y) };
                        self.raster_triangle(v0, v1, v2, texture);
                        self.raster_triangle(v2, v1, v3, texture);
                        return;
                    }
                }
            }
        };

        let q = [
            vec2(tx, ty),
            vec2(tx + a * dst_w, ty + c * dst_w),
            vec2(tx + a * dst_w + b * dst_h, ty + c * dst_w + d * dst_h),
            vec2(tx + b * dst_h, ty + d * dst_h),
        ];
        let fb_w = self.framebuffer.width() as i32;
        let fb_h = self.framebuffer.height() as i32;
        let min_y = (q[0].y.min(q[1].y).min(q[2].y).min(q[3].y).floor() as i32).max(0);
        let max_y = (q[0].y.max(q[1].y).max(q[2].y).max(q[3].y).ceil() as i32).min(fb_h);
        if min_y >= max_y {
            return;
        }

        let additive = self.additive;
        let white_tint = cr == 255 && cg == 255 && cb == 255;
        let stride = self.framebuffer.stride();
        let dst_pixels = self.framebuffer.pixels_mut();

        let Some(src_slice) = src_slice else {
            for y in min_y..max_y {
                let Some((x0, x1)) = parallelogram_scanline_span(&q, y as f32 + 0.5, fb_w) else {
                    continue;
                };
                let drow = &mut dst_pixels[(y as usize) * stride + (x0 as usize) * 4..(y as usize) * stride + (x1 as usize) * 4];
                for px in drow.chunks_exact_mut(4) {
                    blend_rgba8_pixel_u32(px, cr, cg, cb, ca, additive);
                }
            }
            return;
        };

        let (tw, th) = src_slice.dimensions();
        if tw == 0 || th == 0 {
            return;
        }
        let inv_det = 1.0 / det;
        let u_start = uv0.x * tw as f32;
        let u_span = (uv1.x - uv0.x) * tw as f32;
        let v_start = uv0.y * th as f32;
        let v_span = (uv1.y - uv0.y) * th as f32;

        let u_scale = u_span * inv_det / dst_w;
        let v_scale = v_span * inv_det / dst_h;
        let du_dx = d * u_scale;
        let du_dy = -b * u_scale;
        let dv_dx = -c * v_scale;
        let dv_dy = a * v_scale;

        let du_dx_fp = (du_dx * 65536.0) as i64;
        let dv_dx_fp = (dv_dx * 65536.0) as i64;
        let tw_max = (tw - 1) as i32;
        let th_max = (th - 1) as i32;
        let tw_usize = tw as usize;

        for y in min_y..max_y {
            let py = y as f32 + 0.5;
            let Some((x0, x1)) = parallelogram_scanline_span(&q, py, fb_w) else {
                continue;
            };
            let dx0 = x0 as f32 + 0.5 - tx;
            let dy0 = py - ty;
            let mut u_fp = ((u_start + dx0 * du_dx + dy0 * du_dy) * 65536.0) as i64;
            let mut v_fp = ((v_start + dx0 * dv_dx + dy0 * dv_dy) * 65536.0) as i64;
            let drow = &mut dst_pixels[(y as usize) * stride + (x0 as usize) * 4..(y as usize) * stride + (x1 as usize) * 4];

            match src_slice {
                SrcImageSlice::Rgba8 { raw, .. } => {
                    for px in drow.chunks_exact_mut(4) {
                        let sx = ((u_fp >> 16) as i32).clamp(0, tw_max) as usize;
                        let sy = ((v_fp >> 16) as i32).clamp(0, th_max) as usize;
                        u_fp += du_dx_fp;
                        v_fp += dv_dx_fp;
                        let off = (sy * tw_usize + sx) * 4;
                        let sa = raw[off + 3] as u32;
                        if sa == 0 {
                            continue;
                        }
                        let a_eff = if ca == 255 { sa } else { div255(sa * ca) };
                        if a_eff == 0 {
                            continue;
                        }
                        let sr = if white_tint { raw[off] as u32 } else { div255(raw[off] as u32 * cr) };
                        let sg = if white_tint { raw[off + 1] as u32 } else { div255(raw[off + 1] as u32 * cg) };
                        let sb = if white_tint { raw[off + 2] as u32 } else { div255(raw[off + 2] as u32 * cb) };
                        blend_rgba8_pixel_u32(px, sr, sg, sb, a_eff, additive);
                    }
                }
                SrcImageSlice::LumaA8 { raw, .. } => {
                    for px in drow.chunks_exact_mut(4) {
                        let sx = ((u_fp >> 16) as i32).clamp(0, tw_max) as usize;
                        let sy = ((v_fp >> 16) as i32).clamp(0, th_max) as usize;
                        u_fp += du_dx_fp;
                        v_fp += dv_dx_fp;
                        let off = (sy * tw_usize + sx) * 2;
                        let sa = raw[off + 1] as u32;
                        if sa == 0 {
                            continue;
                        }
                        let a_eff = if ca == 255 { sa } else { div255(sa * ca) };
                        if a_eff == 0 {
                            continue;
                        }
                        let lum = raw[off] as u32;
                        let (sr, sg, sb) = if white_tint {
                            (lum, lum, lum)
                        } else {
                            (div255(lum * cr), div255(lum * cg), div255(lum * cb))
                        };
                        blend_rgba8_pixel_u32(px, sr, sg, sb, a_eff, additive);
                    }
                }
                SrcImageSlice::Rgb8 { raw, .. } => {
                    for px in drow.chunks_exact_mut(4) {
                        let sx = ((u_fp >> 16) as i32).clamp(0, tw_max) as usize;
                        let sy = ((v_fp >> 16) as i32).clamp(0, th_max) as usize;
                        u_fp += du_dx_fp;
                        v_fp += dv_dx_fp;
                        let off = (sy * tw_usize + sx) * 3;
                        let sr = if white_tint { raw[off] as u32 } else { div255(raw[off] as u32 * cr) };
                        let sg = if white_tint { raw[off + 1] as u32 } else { div255(raw[off + 1] as u32 * cg) };
                        let sb = if white_tint { raw[off + 2] as u32 } else { div255(raw[off + 2] as u32 * cb) };
                        blend_rgba8_pixel_u32(px, sr, sg, sb, ca, additive);
                    }
                }
            }
        }
    }

    fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Vec4) {
        self.additive = false;
        let model = Mat4::from_translation(vec3(x, y, 0.0));
        let _ = self.draw_textured_quad(
            model,
            w,
            h,
            vec2(0.0, 0.0),
            vec2(1.0, 1.0),
            color,
            TextureRef::White,
        );
    }

    fn raster_triangle(&mut self, a: Vertex, b: Vertex, c: Vertex, texture: TextureRef<'_>) {
        let area = edge(a.pos, b.pos, c.pos);
        if area.abs() <= f32::EPSILON {
            return;
        }
        let min_x = a.pos.x.min(b.pos.x).min(c.pos.x).floor().max(0.0) as i32;
        let min_y = a.pos.y.min(b.pos.y).min(c.pos.y).floor().max(0.0) as i32;
        let max_x = a
            .pos
            .x
            .max(b.pos.x)
            .max(c.pos.x)
            .ceil()
            .min(self.framebuffer.width() as f32) as i32;
        let max_y = a
            .pos
            .y
            .max(b.pos.y)
            .max(c.pos.y)
            .ceil()
            .min(self.framebuffer.height() as f32) as i32;
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let inv_area = 1.0 / area;
        for y in min_y..max_y {
            for x in min_x..max_x {
                let p = vec2(x as f32 + 0.5, y as f32 + 0.5);
                let w0 = edge(b.pos, c.pos, p) * inv_area;
                let w1 = edge(c.pos, a.pos, p) * inv_area;
                let w2 = edge(a.pos, b.pos, p) * inv_area;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let uv = a.uv * w0 + b.uv * w1 + c.uv * w2;
                let color = a.color * w0 + b.color * w1 + c.color * w2;
                let src = self.sample_texture(texture, uv) * color;
                self.blend_pixel(x as u32, y as u32, src);
            }
        }
    }

    fn sample_texture(&self, texture: TextureRef<'_>, uv: Vec2) -> Vec4 {
        match texture {
            TextureRef::White => Vec4::ONE,
            TextureRef::PrevFrame(image) => sample_nearest(image, uv),
            TextureRef::Graph {
                graph_id,
                graph,
                image,
            } => {
                let nearest = (4064..=4095).contains(&graph_id)
                    || graph.load_kind == GraphBuffLoadKind::GaijiGlyph;
                if nearest {
                    sample_nearest(image, uv)
                } else {
                    sample_linear(image, uv)
                }
            }
        }
    }

    fn blend_pixel(&mut self, x: u32, y: u32, src: Vec4) {
        let src_a = src.w.clamp(0.0, 1.0);
        if src_a <= 0.0 {
            return;
        }
        let width = self.framebuffer.width();
        let height = self.framebuffer.height();
        if x >= width || y >= height {
            return;
        }
        let format = self.framebuffer.format();
        let stride = self.framebuffer.stride();
        let off = y as usize * stride + x as usize * format.bytes_per_pixel();
        let pixels = self.framebuffer.pixels_mut();
        let (dr, dg, db, da) = match format {
            PixelFormat::Rgba8 => (
                pixels[off] as f32 / 255.0,
                pixels[off + 1] as f32 / 255.0,
                pixels[off + 2] as f32 / 255.0,
                pixels[off + 3] as f32 / 255.0,
            ),
            PixelFormat::Bgra8 => (
                pixels[off + 2] as f32 / 255.0,
                pixels[off + 1] as f32 / 255.0,
                pixels[off] as f32 / 255.0,
                pixels[off + 3] as f32 / 255.0,
            ),
        };
        let out = if self.additive {
            vec4(
                src.x.clamp(0.0, 1.0) * src_a + dr,
                src.y.clamp(0.0, 1.0) * src_a + dg,
                src.z.clamp(0.0, 1.0) * src_a + db,
                da,
            )
        } else {
            let inv = 1.0 - src_a;
            vec4(
                src.x.clamp(0.0, 1.0) * src_a + dr * inv,
                src.y.clamp(0.0, 1.0) * src_a + dg * inv,
                src.z.clamp(0.0, 1.0) * src_a + db * inv,
                src_a + da * inv,
            )
        };
        let r = (out.x.clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (out.y.clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (out.z.clamp(0.0, 1.0) * 255.0).round() as u8;
        let a = (out.w.clamp(0.0, 1.0) * 255.0).round() as u8;
        match format {
            PixelFormat::Rgba8 => pixels[off..off + 4].copy_from_slice(&[r, g, b, a]),
            PixelFormat::Bgra8 => pixels[off..off + 4].copy_from_slice(&[b, g, r, a]),
        }
    }
}

fn edge(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x)
}

fn sample_nearest(image: &DynamicImage, uv: Vec2) -> Vec4 {
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return Vec4::ZERO;
    }
    let u = uv.x.clamp(0.0, 1.0);
    let v = uv.y.clamp(0.0, 1.0);
    let x = (u * (w.saturating_sub(1)) as f32).round() as u32;
    let y = (v * (h.saturating_sub(1)) as f32).round() as u32;
    rgba_to_vec4(image.get_pixel(x.min(w - 1), y.min(h - 1)).0)
}

fn sample_linear(image: &DynamicImage, uv: Vec2) -> Vec4 {
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return Vec4::ZERO;
    }
    let u = uv.x.clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32;
    let v = uv.y.clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32;
    let x0 = u.floor() as u32;
    let y0 = v.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = u - x0 as f32;
    let ty = v - y0 as f32;
    let c00 = rgba_to_vec4(image.get_pixel(x0, y0).0);
    let c10 = rgba_to_vec4(image.get_pixel(x1, y0).0);
    let c01 = rgba_to_vec4(image.get_pixel(x0, y1).0);
    let c11 = rgba_to_vec4(image.get_pixel(x1, y1).0);
    c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
}

fn rgba_to_vec4(px: [u8; 4]) -> Vec4 {
    vec4(
        px[0] as f32 / 255.0,
        px[1] as f32 / 255.0,
        px[2] as f32 / 255.0,
        px[3] as f32 / 255.0,
    )
}

#[inline(always)]
fn div255(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

#[inline(always)]
fn blend_one_opaque_or_alpha(d: &mut [u8], s: &[u8]) {
    let a = s[3] as u32;
    if a == 0 {
        return;
    }
    if a == 255 {
        d.copy_from_slice(s);
    } else {
        let inv = 255 - a;
        d[0] = div255(s[0] as u32 * a + d[0] as u32 * inv) as u8;
        d[1] = div255(s[1] as u32 * a + d[1] as u32 * inv) as u8;
        d[2] = div255(s[2] as u32 * a + d[2] as u32 * inv) as u8;
        d[3] = 255;
    }
}

fn blit_rgba8_opaque_or_alpha_row(drow: &mut [u8], srow: &[u8]) {
    let mut d16 = drow.chunks_exact_mut(16);
    let mut s16 = srow.chunks_exact(16);
    for (dc, sc) in (&mut d16).zip(&mut s16) {
        let a_and = sc[3] & sc[7] & sc[11] & sc[15];
        if a_and == 255 {
            dc.copy_from_slice(sc);
            continue;
        }
        let a_or = sc[3] | sc[7] | sc[11] | sc[15];
        if a_or == 0 {
            continue;
        }
        blend_one_opaque_or_alpha(&mut dc[0..4], &sc[0..4]);
        blend_one_opaque_or_alpha(&mut dc[4..8], &sc[4..8]);
        blend_one_opaque_or_alpha(&mut dc[8..12], &sc[8..12]);
        blend_one_opaque_or_alpha(&mut dc[12..16], &sc[12..16]);
    }
    for (d, s) in d16
        .into_remainder()
        .chunks_exact_mut(4)
        .zip(s16.remainder().chunks_exact(4))
    {
        blend_one_opaque_or_alpha(d, s);
    }
}

#[inline(always)]
fn blend_one_alpha_scale(d: &mut [u8], s: &[u8], ca: u32) {
    let sa = s[3] as u32;
    if sa == 0 {
        return;
    }
    let a = div255(sa * ca);
    if a == 0 {
        return;
    }
    let inv = 255 - a;
    d[0] = div255(s[0] as u32 * a + d[0] as u32 * inv) as u8;
    d[1] = div255(s[1] as u32 * a + d[1] as u32 * inv) as u8;
    d[2] = div255(s[2] as u32 * a + d[2] as u32 * inv) as u8;
    d[3] = 255;
}

fn blit_rgba8_alpha_scale_row(drow: &mut [u8], srow: &[u8], ca: u32) {
    let mut d16 = drow.chunks_exact_mut(16);
    let mut s16 = srow.chunks_exact(16);
    for (dc, sc) in (&mut d16).zip(&mut s16) {
        if (sc[3] | sc[7] | sc[11] | sc[15]) == 0 {
            continue;
        }
        blend_one_alpha_scale(&mut dc[0..4], &sc[0..4], ca);
        blend_one_alpha_scale(&mut dc[4..8], &sc[4..8], ca);
        blend_one_alpha_scale(&mut dc[8..12], &sc[8..12], ca);
        blend_one_alpha_scale(&mut dc[12..16], &sc[12..16], ca);
    }
    for (d, s) in d16
        .into_remainder()
        .chunks_exact_mut(4)
        .zip(s16.remainder().chunks_exact(4))
    {
        blend_one_alpha_scale(d, s, ca);
    }
}

#[inline(always)]
fn blend_one_additive(d: &mut [u8], s: &[u8], ca: u32) {
    let sa = s[3] as u32;
    if sa == 0 {
        return;
    }
    let a = if ca == 255 { sa } else { div255(sa * ca) };
    if a == 0 {
        return;
    }
    d[0] = (d[0] as u32 + div255(s[0] as u32 * a)).min(255) as u8;
    d[1] = (d[1] as u32 + div255(s[1] as u32 * a)).min(255) as u8;
    d[2] = (d[2] as u32 + div255(s[2] as u32 * a)).min(255) as u8;
}

fn blit_rgba8_additive_row(drow: &mut [u8], srow: &[u8], ca: u32) {
    let mut d16 = drow.chunks_exact_mut(16);
    let mut s16 = srow.chunks_exact(16);
    for (dc, sc) in (&mut d16).zip(&mut s16) {
        if (sc[3] | sc[7] | sc[11] | sc[15]) == 0 {
            continue;
        }
        blend_one_additive(&mut dc[0..4], &sc[0..4], ca);
        blend_one_additive(&mut dc[4..8], &sc[4..8], ca);
        blend_one_additive(&mut dc[8..12], &sc[8..12], ca);
        blend_one_additive(&mut dc[12..16], &sc[12..16], ca);
    }
    for (d, s) in d16
        .into_remainder()
        .chunks_exact_mut(4)
        .zip(s16.remainder().chunks_exact(4))
    {
        blend_one_additive(d, s, ca);
    }
}

#[derive(Clone, Copy)]
enum SrcImageSlice<'a> {
    Rgba8 { raw: &'a [u8], w: u32, h: u32 },
    LumaA8 { raw: &'a [u8], w: u32, h: u32 },
    Rgb8 { raw: &'a [u8], w: u32, h: u32 },
}

impl<'a> SrcImageSlice<'a> {
    fn from_dynamic(img: &'a DynamicImage) -> Option<Self> {
        match img {
            DynamicImage::ImageRgba8(i) => {
                let (w, h) = i.dimensions();
                Some(Self::Rgba8 { raw: i.as_raw(), w, h })
            }
            DynamicImage::ImageLumaA8(i) => {
                let (w, h) = i.dimensions();
                Some(Self::LumaA8 { raw: i.as_raw(), w, h })
            }
            DynamicImage::ImageRgb8(i) => {
                let (w, h) = i.dimensions();
                Some(Self::Rgb8 { raw: i.as_raw(), w, h })
            }
            _ => None,
        }
    }

    #[inline(always)]
    fn dimensions(&self) -> (u32, u32) {
        match *self {
            Self::Rgba8 { w, h, .. } | Self::LumaA8 { w, h, .. } | Self::Rgb8 { w, h, .. } => {
                (w, h)
            }
        }
    }
}

#[inline(always)]
fn blend_rgba8_pixel_u32(d: &mut [u8], sr: u32, sg: u32, sb: u32, a: u32, additive: bool) {
    if additive {
        d[0] = (d[0] as u32 + div255(sr * a)).min(255) as u8;
        d[1] = (d[1] as u32 + div255(sg * a)).min(255) as u8;
        d[2] = (d[2] as u32 + div255(sb * a)).min(255) as u8;
    } else if a == 255 {
        d[0] = sr as u8;
        d[1] = sg as u8;
        d[2] = sb as u8;
        d[3] = 255;
    } else {
        let inv = 255 - a;
        d[0] = div255(sr * a + d[0] as u32 * inv) as u8;
        d[1] = div255(sg * a + d[1] as u32 * inv) as u8;
        d[2] = div255(sb * a + d[2] as u32 * inv) as u8;
        d[3] = 255;
    }
}

#[inline]
fn parallelogram_scanline_span(q: &[Vec2; 4], py: f32, fb_w: i32) -> Option<(i32, i32)> {
    let mut x_min = f32::INFINITY;
    let mut x_max = f32::NEG_INFINITY;
    let mut hits = 0u32;
    for i in 0..4 {
        let ea = q[i];
        let eb = q[(i + 1) & 3];
        if (ea.y <= py && eb.y > py) || (eb.y <= py && ea.y > py) {
            let t = (py - ea.y) / (eb.y - ea.y);
            let ix = ea.x + t * (eb.x - ea.x);
            if ix < x_min {
                x_min = ix;
            }
            if ix > x_max {
                x_max = ix;
            }
            hits += 1;
        }
    }
    if hits < 2 {
        return None;
    }
    let x0 = ((x_min - 0.5).ceil() as i32).max(0);
    let x1 = ((x_max - 0.5).ceil() as i32).min(fb_w);
    if x0 < x1 {
        Some((x0, x1))
    } else {
        None
    }
}

#[cfg(test)]
mod fast_blit_tests {
    use super::*;

    #[test]
    fn div255_matches_rounded_division_across_full_u8_product_range() {
        for x in 0u32..=65025u32 {
            assert_eq!(div255(x), (x + 127) / 255, "mismatch at x={x}");
        }
    }

    #[test]
    fn affine_and_luma_a8_blits_render_rotated_flipped_and_snow_textures() {
        let mut r = SoftRenderer::new(16, 16, PixelFormat::Rgba8).unwrap();
        r.framebuffer.clear_rgba(0, 0, 0, 255);

        // 1. LumaA8 axis-aligned snow sprite at (2, 2)
        let mut la = image::GrayAlphaImage::new(2, 2);
        la.put_pixel(0, 0, image::LumaA([200, 255]));
        la.put_pixel(1, 0, image::LumaA([100, 0]));
        la.put_pixel(0, 1, image::LumaA([200, 255]));
        la.put_pixel(1, 1, image::LumaA([200, 255]));
        let dyn_la = DynamicImage::ImageLumaA8(la);
        r.draw_textured_quad(
            Mat4::from_translation(vec3(2.0, 2.0, 0.0)),
            2.0,
            2.0,
            vec2(0.0, 0.0),
            vec2(1.0, 1.0),
            Vec4::ONE,
            TextureRef::PrevFrame(&dyn_la),
        )
        .unwrap();
        let px = r.pixels_rgba8();
        let at = |x: usize, y: usize| &px[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4];
        assert_eq!(at(2, 2), &[200, 200, 200, 255]);
        assert_eq!(at(3, 2), &[0, 0, 0, 255]); // alpha==0 preserved background

        // 2. Rotated 90deg RGBA8 sprite (left red, right blue -> after 90deg CW around center: top red, bottom blue)
        let mut img = image::RgbaImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                img.put_pixel(
                    x,
                    y,
                    if x < 2 {
                        image::Rgba([255, 0, 0, 255])
                    } else {
                        image::Rgba([0, 0, 255, 255])
                    },
                );
            }
        }
        let dyn_rgba = DynamicImage::ImageRgba8(img);
        let rot_model = Mat4::from_translation(vec3(10.0, 10.0, 0.0))
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2)
            * Mat4::from_translation(vec3(-2.0, -2.0, 0.0));
        r.draw_textured_quad(
            rot_model,
            4.0,
            4.0,
            vec2(0.0, 0.0),
            vec2(1.0, 1.0),
            Vec4::ONE,
            TextureRef::PrevFrame(&dyn_rgba),
        )
        .unwrap();
        let px = r.pixels_rgba8();
        let at = |x: usize, y: usize| &px[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4];
        assert_eq!(at(10, 8), &[255, 0, 0, 255]);
        assert_eq!(at(10, 11), &[0, 0, 255, 255]);

        // 3. Horizontally flipped RGBA8 sprite (sx = -1)
        let flip_model = Mat4::from_translation(vec3(14.0, 2.0, 0.0))
            * Mat4::from_scale(vec3(-1.0, 1.0, 1.0));
        r.draw_textured_quad(
            flip_model,
            4.0,
            4.0,
            vec2(0.0, 0.0),
            vec2(1.0, 1.0),
            Vec4::ONE,
            TextureRef::PrevFrame(&dyn_rgba),
        )
        .unwrap();
        let px = r.pixels_rgba8();
        let at = |x: usize, y: usize| &px[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4];
        // x=13 maps to local lx=1 (red), x=10 maps to local lx=4 (blue)
        assert_eq!(at(13, 3), &[255, 0, 0, 255]);
        assert_eq!(at(10, 3), &[0, 0, 255, 255]);
    }
}

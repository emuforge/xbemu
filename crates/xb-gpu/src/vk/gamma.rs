//! Fullscreen display gamma-ramp and color-keyed video overlay passes.
//!
//! [`GammaPass`] compiles its embedded GLSL 4.50 shaders lazily through
//! [`GlslCompiler`] and records:
//! - [`GammaPass::record_gamma`]: maps the presented surface through the Xbox
//!   256-entry RGB DAC gamma LUT into a display ring slot.
//! - [`GammaPass::record_overlay_key`]: composites a video overlay rectangle
//!   over the display image only where the pre-ramp frame pixel matches the
//!   configured color key within tolerance.

use ash::vk;

use crate::shader::HleShaderStage;
use crate::vk::compat::CompatRender;
use crate::vk::dev::VkDevice;
use crate::vk::pcache::GlslCompiler;
use crate::vk::quirks::FRAMES_IN_FLIGHT;
use crate::vk::surf::{SurfPool, cmd_transition_image};

const GAMMA_STRIDE: u64 = 1024;
const GAMMA_BYTES: usize = 768;
const GAMMA_MAX_VIEWS: usize = 8;

/// Vertex shader for fullscreen triangle passes (`gl_VertexIndex` 0..3).
pub const GAMMA_VS_GLSL: &str = "\
#version 450
layout(location = 0) out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

/// Fragment shader applying the 3x256-byte DAC gamma ramp stored in `binding 1`.
pub const GAMMA_FS_GLSL: &str = "\
#version 450
layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1, std140) uniform G { uvec4 w[48]; } g;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
uint lut(uint i) {
  uint word = g.w[i >> 4][(i >> 2) & 3u];
  return (word >> ((i & 3u) * 8u)) & 0xFFu;
}
void main() {
  vec4 c = texture(src, uv);
  uvec3 v = uvec3(clamp(c.rgb, 0.0, 1.0) * 255.0 + 0.5);
  o = vec4(float(lut(v.r)), float(lut(256u + v.g)), float(lut(512u + v.b)), 255.0) / 255.0;
  o.a = c.a;
}
";

/// Fragment shader compositing a color-keyed video overlay over the display
/// image.
pub const OVERLAY_KEY_FS_GLSL: &str = "\
#version 450
layout(set = 0, binding = 0) uniform sampler2D frame;
layout(set = 0, binding = 1) uniform sampler2D ov;
layout(push_constant) uniform K { vec4 fs, d, s, key, tol; } k;
layout(location = 0) out vec4 o;
void main() {
  vec2 px = gl_FragCoord.xy;
  ivec2 ft = clamp(ivec2(px * k.fs.xy), ivec2(0), textureSize(frame, 0) - 1);
  vec3 c = texelFetch(frame, ft, 0).rgb;
  if (any(greaterThan(abs(c - k.key.rgb), k.tol.rgb))) discard;
  vec2 t = k.s.xy + (px - k.d.xy) / (k.d.zw - k.d.xy) * (k.s.zw - k.s.xy);
  o = vec4(texture(ov, t / vec2(textureSize(ov, 0))).rgb, 1.0);
}
";

/// Parameters for [`GammaPass::record_gamma`].
#[derive(Clone, Copy, Debug)]
pub struct GammaPassReq<'a> {
    /// Active frame-in-flight slot index.
    pub slot: usize,
    /// Three 256-entry RGB channel LUTs (`[red, green, blue]`).
    pub ramp: &'a [[u8; 256]; 3],
    /// Source surface ID in [`SurfPool`].
    pub src_id: u32,
    /// Shown top-left source width in scaled pixels.
    pub shown_w: u32,
    /// Shown top-left source height in scaled pixels.
    pub shown_h: u32,
    /// Destination display ring `VkImage`.
    pub dst_image: vk::Image,
    /// Destination image width in pixels.
    pub dst_w: u32,
    /// Destination image height in pixels.
    pub dst_h: u32,
    /// Display ring generation counter (invalidates cached destination views
    /// when display images are recreated).
    pub dst_gen: u64,
}

/// Parameters for [`GammaPass::record_overlay_key`].
#[derive(Clone, Copy, Debug)]
pub struct OverlayKeyReq {
    /// Active frame-in-flight slot index.
    pub slot: usize,
    /// Pre-ramp presented frame surface ID in [`SurfPool`].
    pub frame_id: u32,
    /// Shown width of `frame_id` in scaled pixels.
    pub shown_w: u32,
    /// Shown height of `frame_id` in scaled pixels.
    pub shown_h: u32,
    /// Sampled `VkImageView` of the video overlay (in
    /// `SHADER_READ_ONLY_OPTIMAL`).
    pub overlay_view: vk::ImageView,
    /// Overlay source rectangle `[left, top, right, bottom]` in texels.
    pub src_rect: [i32; 4],
    /// Overlay destination rectangle `[left, top, right, bottom]` in display
    /// pixels.
    pub dst_rect: [i32; 4],
    /// Normalized RGB color key `[r, g, b]` in `0.0..=1.0`.
    pub key: [f32; 3],
    /// Normalized RGB tolerance `[r, g, b]`.
    pub tol: [f32; 3],
    /// Destination display ring `VkImage`.
    pub dst_image: vk::Image,
    /// Destination image width in pixels.
    pub dst_w: u32,
    /// Destination image height in pixels.
    pub dst_h: u32,
    /// Display ring generation counter.
    pub dst_gen: u64,
}

#[derive(Clone, Copy, Debug)]
struct DstViewEntry {
    image: vk::Image,
    view: vk::ImageView,
}

/// Lazily initialized Vulkan resources for display gamma and overlay keying.
pub struct GammaPass {
    dst_format: vk::Format,
    ready: bool,
    failed: bool,
    dsl: vk::DescriptorSetLayout,
    pl: vk::PipelineLayout,
    pipe: vk::Pipeline,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    ubo: vk::Buffer,
    ubo_mem: vk::DeviceMemory,
    ubo_map: *mut u8,
    dst_views: Vec<DstViewEntry>,
    dst_gen: u64,

    ok_ready: bool,
    ok_failed: bool,
    ok_dsl: vk::DescriptorSetLayout,
    ok_pl: vk::PipelineLayout,
    ok_pipe: vk::Pipeline,
    ok_pool: vk::DescriptorPool,
    ok_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
}

// SAFETY: `GammaPass` is exclusively owned by the render thread and only
// mutates its mapped UBO via `&mut self`.
unsafe impl Send for GammaPass {}

impl Default for GammaPass {
    fn default() -> Self {
        Self::new(vk::Format::B8G8R8A8_UNORM)
    }
}

impl GammaPass {
    /// Creates an uninitialized [`GammaPass`] targeting display images of
    /// `dst_format`.
    #[must_use]
    pub const fn new(dst_format: vk::Format) -> Self {
        Self {
            dst_format,
            ready: false,
            failed: false,
            dsl: vk::DescriptorSetLayout::null(),
            pl: vk::PipelineLayout::null(),
            pipe: vk::Pipeline::null(),
            sampler: vk::Sampler::null(),
            pool: vk::DescriptorPool::null(),
            sets: [vk::DescriptorSet::null(); FRAMES_IN_FLIGHT],
            ubo: vk::Buffer::null(),
            ubo_mem: vk::DeviceMemory::null(),
            ubo_map: std::ptr::null_mut(),
            dst_views: Vec::new(),
            dst_gen: 0,
            ok_ready: false,
            ok_failed: false,
            ok_dsl: vk::DescriptorSetLayout::null(),
            ok_pl: vk::PipelineLayout::null(),
            ok_pipe: vk::Pipeline::null(),
            ok_pool: vk::DescriptorPool::null(),
            ok_sets: [vk::DescriptorSet::null(); FRAMES_IN_FLIGHT],
        }
    }

    /// Returns the display attachment format configured for this pass.
    #[inline]
    #[must_use]
    pub const fn dst_format(&self) -> vk::Format {
        self.dst_format
    }

    /// Records the fullscreen gamma-ramp pass from `req.src_id` into
    /// `req.dst_image`, transitioning `req.dst_image` to
    /// `SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// Returns `false` if initialization or view creation fails (caller may
    /// fall back to an unfiltered blit).
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass, `req.dst_image`
    /// must be a valid display image of [`Self::dst_format`], and any prior
    /// GPU work using `req.slot` must have completed.
    pub unsafe fn record_gamma(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        compiler: &dyn GlslCompiler,
        cmd: vk::CommandBuffer,
        surf_pool: &mut SurfPool,
        req: GammaPassReq<'_>,
    ) -> bool {
        if !self.ensure_init(dev, compat, compiler) {
            return false;
        }
        let dv = self.get_dst_view(dev, compat, req.dst_image, req.dst_gen);
        if dv == vk::ImageView::null() {
            return false;
        }
        // SAFETY: Recording outside a render pass.
        unsafe {
            surf_pool.transition_surf(
                dev,
                compat,
                cmd,
                req.src_id,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        let Some(src) = surf_pool.get_surf(req.src_id) else {
            return false;
        };
        if src.view == vk::ImageView::null() {
            return false;
        }
        let (src_view, src_layout, src_w, src_h) =
            (src.view, src.layout, src.scaled_w, src.scaled_h);

        let slot = req.slot % FRAMES_IN_FLIGHT;
        let ubo_off = (slot as u64) * GAMMA_STRIDE;
        let mut packed = [0u8; GAMMA_BYTES];
        packed[0..256].copy_from_slice(&req.ramp[0]);
        packed[256..512].copy_from_slice(&req.ramp[1]);
        packed[512..768].copy_from_slice(&req.ramp[2]);
        // SAFETY: `self.ubo_map` is persistently mapped for
        // `FRAMES_IN_FLIGHT * GAMMA_STRIDE` bytes, and `slot`'s previous GPU
        // submission has completed per caller contract.
        unsafe {
            std::ptr::copy_nonoverlapping(
                packed.as_ptr(),
                self.ubo_map.add(ubo_off as usize),
                GAMMA_BYTES,
            );
        }

        let img_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: src_view,
            image_layout: src_layout,
        }];
        let buf_info = [vk::DescriptorBufferInfo {
            buffer: self.ubo,
            offset: ubo_off,
            range: GAMMA_BYTES as u64,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.sets[slot])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.sets[slot])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&buf_info),
        ];

        // SAFETY: Valid descriptor sets, pipeline, and recording command buffer.
        unsafe {
            dev.device().update_descriptor_sets(&writes, &[]);
            cmd_transition_image(
                dev,
                compat,
                cmd,
                req.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let ca = [vk::RenderingAttachmentInfo::default()
                .image_view(dv)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: req.dst_w, height: req.dst_h },
                })
                .layer_count(1)
                .color_attachments(&ca);
            if compat.begin_rendering(dev, cmd, &ri).is_err() {
                return false;
            }
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: (req.dst_w as f32) * (src_w as f32) / (req.shown_w.max(1) as f32),
                height: (req.dst_h as f32) * (src_h as f32) / (req.shown_h.max(1) as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: req.dst_w, height: req.dst_h },
            }];
            let d = dev.device();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe);
            d.cmd_set_viewport(cmd, 0, &vp);
            d.cmd_set_scissor(cmd, 0, &sc);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pl,
                0,
                &[self.sets[slot]],
                &[],
            );
            d.cmd_draw(cmd, 3, 1, 0, 0);
            compat.end_rendering(dev, cmd);
            cmd_transition_image(
                dev,
                compat,
                cmd,
                req.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        true
    }

    /// Records the color-keyed video overlay pass over `req.dst_image` (which
    /// must already hold the rendered frame in `SHADER_READ_ONLY_OPTIMAL`).
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass, `req.overlay_view`
    /// must be valid and in `SHADER_READ_ONLY_OPTIMAL`, and prior GPU work for
    /// `req.slot` must have completed.
    pub unsafe fn record_overlay_key(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        compiler: &dyn GlslCompiler,
        cmd: vk::CommandBuffer,
        surf_pool: &mut SurfPool,
        req: OverlayKeyReq,
    ) -> bool {
        if !self.ensure_overlay_init(dev, compat, compiler) {
            return false;
        }
        if req.overlay_view == vk::ImageView::null() {
            return false;
        }
        let dv = self.get_dst_view(dev, compat, req.dst_image, req.dst_gen);
        if dv == vk::ImageView::null() {
            return false;
        }
        let rw = req.dst_rect[2] - req.dst_rect[0];
        let rh = req.dst_rect[3] - req.dst_rect[1];
        if rw <= 0 || rh <= 0 {
            return false;
        }
        // SAFETY: Recording outside a render pass.
        unsafe {
            surf_pool.transition_surf(
                dev,
                compat,
                cmd,
                req.frame_id,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        let Some(frame) = surf_pool.get_surf(req.frame_id) else {
            return false;
        };
        if frame.view == vk::ImageView::null() {
            return false;
        }
        let (frame_view, frame_layout) = (frame.view, frame.layout);

        let slot = req.slot % FRAMES_IN_FLIGHT;
        let ii0 = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: frame_view,
            image_layout: frame_layout,
        }];
        let ii1 = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: req.overlay_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.ok_sets[slot])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.ok_sets[slot])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii1),
        ];

        let pc_floats: [f32; 20] = [
            (req.shown_w as f32) / (req.dst_w.max(1) as f32),
            (req.shown_h as f32) / (req.dst_h.max(1) as f32),
            0.0,
            0.0,
            req.dst_rect[0] as f32,
            req.dst_rect[1] as f32,
            req.dst_rect[2] as f32,
            req.dst_rect[3] as f32,
            req.src_rect[0] as f32,
            req.src_rect[1] as f32,
            req.src_rect[2] as f32,
            req.src_rect[3] as f32,
            req.key[0],
            req.key[1],
            req.key[2],
            0.0,
            req.tol[0],
            req.tol[1],
            req.tol[2],
            0.0,
        ];
        let mut pc_bytes = [0u8; 80];
        for (dst_chunk, &f) in pc_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&pc_floats) {
            *dst_chunk = f.to_ne_bytes();
        }

        // SAFETY: Valid handles and recording command buffer.
        unsafe {
            dev.device().update_descriptor_sets(&writes, &[]);
            cmd_transition_image(
                dev,
                compat,
                cmd,
                req.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let ca = [vk::RenderingAttachmentInfo::default()
                .image_view(dv)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: req.dst_w, height: req.dst_h },
                })
                .layer_count(1)
                .color_attachments(&ca);
            if compat.begin_rendering(dev, cmd, &ri).is_err() {
                return false;
            }
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: req.dst_w as f32,
                height: req.dst_h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: req.dst_rect[0], y: req.dst_rect[1] },
                extent: vk::Extent2D { width: rw as u32, height: rh as u32 },
            }];
            let d = dev.device();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.ok_pipe);
            d.cmd_set_viewport(cmd, 0, &vp);
            d.cmd_set_scissor(cmd, 0, &sc);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.ok_pl,
                0,
                &[self.ok_sets[slot]],
                &[],
            );
            d.cmd_push_constants(cmd, self.ok_pl, vk::ShaderStageFlags::FRAGMENT, 0, &pc_bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            compat.end_rendering(dev, cmd);
            cmd_transition_image(
                dev,
                compat,
                cmd,
                req.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        true
    }

    /// Destroys all Vulkan pipelines, layouts, descriptor pools, sampler, UBO,
    /// and cached destination image views owned by this pass.
    ///
    /// # Safety
    ///
    /// No in-flight GPU work may still reference any resource of [`GammaPass`].
    pub unsafe fn destroy(&mut self, dev: &VkDevice, compat: &CompatRender) {
        let d = dev.device();
        for entry in self.dst_views.drain(..) {
            // SAFETY: Device idle per caller contract.
            unsafe {
                compat.unregister_view(dev, entry.view);
                d.destroy_image_view(entry.view, None);
            }
        }
        // SAFETY: Device idle per caller contract.
        unsafe {
            if self.ok_pipe != vk::Pipeline::null() {
                d.destroy_pipeline(self.ok_pipe, None);
            }
            if self.ok_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.ok_pool, None);
            }
            if self.ok_pl != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.ok_pl, None);
            }
            if self.ok_dsl != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.ok_dsl, None);
            }
            if self.pipe != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipe, None);
            }
            if self.pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.pool, None);
            }
            if self.sampler != vk::Sampler::null() {
                d.destroy_sampler(self.sampler, None);
            }
            if self.pl != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.pl, None);
            }
            if self.dsl != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.dsl, None);
            }
            if !self.ubo_map.is_null() && self.ubo_mem != vk::DeviceMemory::null() {
                d.unmap_memory(self.ubo_mem);
            }
            if self.ubo != vk::Buffer::null() {
                d.destroy_buffer(self.ubo, None);
            }
            if self.ubo_mem != vk::DeviceMemory::null() {
                d.free_memory(self.ubo_mem, None);
            }
        }
        *self = Self::new(self.dst_format);
    }

    fn ensure_init(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        compiler: &dyn GlslCompiler,
    ) -> bool {
        if self.ready || self.failed {
            return self.ready;
        }
        self.failed = true;
        let d = dev.device();

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let Ok(dsl) = (unsafe { d.create_descriptor_set_layout(&dci, None) }) else {
            return false;
        };
        self.dsl = dsl;

        let set_layouts = [dsl];
        let pli = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: Valid pipeline layout create info on `dev`.
        let Ok(pl) = (unsafe { d.create_pipeline_layout(&pli, None) }) else {
            return false;
        };
        self.pl = pl;

        let sci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        // SAFETY: Valid sampler create info on `dev`.
        let Ok(sampler) = (unsafe { d.create_sampler(&sci, None) }) else {
            return false;
        };
        self.sampler = sampler;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: FRAMES_IN_FLIGHT as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: FRAMES_IN_FLIGHT as u32,
            },
        ];
        let dpi = vk::DescriptorPoolCreateInfo::default()
            .max_sets(FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: Valid descriptor pool create info on `dev`.
        let Ok(pool) = (unsafe { d.create_descriptor_pool(&dpi, None) }) else {
            return false;
        };
        self.pool = pool;

        let bci = vk::BufferCreateInfo::default()
            .size((FRAMES_IN_FLIGHT as u64) * GAMMA_STRIDE)
            .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid buffer create info on `dev`.
        let Ok(ubo) = (unsafe { d.create_buffer(&bci, None) }) else {
            return false;
        };
        self.ubo = ubo;

        // SAFETY: `ubo` belongs to `dev`.
        let req = unsafe { d.get_buffer_memory_requirements(ubo) };
        let Some(mt) = dev.find_mem_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) else {
            return false;
        };
        let mai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt);
        // SAFETY: Valid memory allocation matching `req`.
        let Ok(mem) = (unsafe { d.allocate_memory(&mai, None) }) else {
            return false;
        };
        self.ubo_mem = mem;
        // SAFETY: Binding and persistently mapping host-coherent buffer memory.
        let Ok(()) = (unsafe { d.bind_buffer_memory(ubo, mem, 0) }) else {
            return false;
        };
        // SAFETY: `mem` is host-visible and owned by `self`.
        let Ok(ptr) =
            (unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) })
        else {
            return false;
        };
        self.ubo_map = ptr.cast::<u8>();

        let layouts = [dsl; FRAMES_IN_FLIGHT];
        let dai =
            vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        // SAFETY: `pool` was sized for `FRAMES_IN_FLIGHT` sets of `dsl`.
        let Ok(sets) = (unsafe { d.allocate_descriptor_sets(&dai) }) else {
            return false;
        };
        self.sets.copy_from_slice(&sets);

        let pipe = make_fullscreen_pipe(dev, compat, compiler, pl, self.dst_format, GAMMA_FS_GLSL);
        if pipe == vk::Pipeline::null() {
            return false;
        }
        self.pipe = pipe;
        self.failed = false;
        self.ready = true;
        true
    }

    fn ensure_overlay_init(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        compiler: &dyn GlslCompiler,
    ) -> bool {
        if self.ok_ready || self.ok_failed {
            return self.ok_ready;
        }
        self.ok_failed = true;
        if !self.ensure_init(dev, compat, compiler) {
            return false;
        }
        let d = dev.device();

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let Ok(dsl) = (unsafe { d.create_descriptor_set_layout(&dci, None) }) else {
            return false;
        };
        self.ok_dsl = dsl;

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 80,
        }];
        let set_layouts = [dsl];
        let pli = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_range);
        // SAFETY: Valid pipeline layout create info on `dev`.
        let Ok(pl) = (unsafe { d.create_pipeline_layout(&pli, None) }) else {
            return false;
        };
        self.ok_pl = pl;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: (2 * FRAMES_IN_FLIGHT) as u32,
        }];
        let dpi = vk::DescriptorPoolCreateInfo::default()
            .max_sets(FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: Valid descriptor pool create info on `dev`.
        let Ok(pool) = (unsafe { d.create_descriptor_pool(&dpi, None) }) else {
            return false;
        };
        self.ok_pool = pool;

        let layouts = [dsl; FRAMES_IN_FLIGHT];
        let dai =
            vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        // SAFETY: `pool` was sized for `FRAMES_IN_FLIGHT` sets of `dsl`.
        let Ok(sets) = (unsafe { d.allocate_descriptor_sets(&dai) }) else {
            return false;
        };
        self.ok_sets.copy_from_slice(&sets);

        let pipe =
            make_fullscreen_pipe(dev, compat, compiler, pl, self.dst_format, OVERLAY_KEY_FS_GLSL);
        if pipe == vk::Pipeline::null() {
            return false;
        }
        self.ok_pipe = pipe;
        self.ok_failed = false;
        self.ok_ready = true;
        true
    }

    fn get_dst_view(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        img: vk::Image,
        gen_id: u64,
    ) -> vk::ImageView {
        if self.dst_gen != gen_id {
            for entry in self.dst_views.drain(..) {
                // SAFETY: Display ring waited before recreating display images
                // under a new generation.
                unsafe {
                    compat.unregister_view(dev, entry.view);
                    dev.device().destroy_image_view(entry.view, None);
                }
            }
            self.dst_gen = gen_id;
        }
        for entry in &self.dst_views {
            if entry.image == img {
                return entry.view;
            }
        }
        let vci = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(self.dst_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `img` is a valid display image of `self.dst_format` on `dev`.
        let Ok(view) = (unsafe { dev.device().create_image_view(&vci, None) }) else {
            return vk::ImageView::null();
        };
        compat.register_view(view, self.dst_format);
        if self.dst_views.len() >= GAMMA_MAX_VIEWS {
            let evicted = self.dst_views.remove(0);
            // SAFETY: Oldest display view evicted only past ring capacity.
            unsafe {
                compat.unregister_view(dev, evicted.view);
                dev.device().destroy_image_view(evicted.view, None);
            }
        }
        self.dst_views.push(DstViewEntry { image: img, view });
        view
    }
}

fn create_shader_module(
    dev: &VkDevice,
    compiler: &dyn GlslCompiler,
    stage: HleShaderStage,
    src: &str,
) -> vk::ShaderModule {
    let Ok(words) = compiler.compile(stage, src) else {
        return vk::ShaderModule::null();
    };
    let ci = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `words` is a valid SPIR-V slice produced by `compiler`.
    unsafe { dev.device().create_shader_module(&ci, None) }.unwrap_or(vk::ShaderModule::null())
}

fn make_fullscreen_pipe(
    dev: &VkDevice,
    compat: &CompatRender,
    compiler: &dyn GlslCompiler,
    layout: vk::PipelineLayout,
    color_fmt: vk::Format,
    fs_src: &str,
) -> vk::Pipeline {
    let vm = create_shader_module(dev, compiler, HleShaderStage::Vertex, GAMMA_VS_GLSL);
    let fm = create_shader_module(dev, compiler, HleShaderStage::Fragment, fs_src);
    let mut pipe = vk::Pipeline::null();

    if vm != vk::ShaderModule::null() && fm != vk::ShaderModule::null() {
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vm)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fm)
                .name(entry),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let cba = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let formats = [color_fmt];
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let mut gci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout);

        if dev.caps().dyn_render {
            gci = gci.push_next(&mut ri);
        } else if let Ok(rp) =
            compat.get_or_create_pipeline_render_pass(dev, color_fmt, vk::Format::UNDEFINED)
        {
            gci = gci.render_pass(rp);
        }

        // SAFETY: All borrowed pipeline creation descriptors remain valid
        // across `create_graphics_pipelines`.
        if let Ok(mut pipes) = unsafe {
            dev.device().create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None)
        } {
            pipe = pipes.pop().unwrap_or(vk::Pipeline::null());
        }
    }

    // SAFETY: Shader modules are no longer needed after pipeline creation.
    unsafe {
        if vm != vk::ShaderModule::null() {
            dev.device().destroy_shader_module(vm, None);
        }
        if fm != vk::ShaderModule::null() {
            dev.device().destroy_shader_module(fm, None);
        }
    }
    pipe
}

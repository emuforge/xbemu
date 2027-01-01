//! Depth-as-color (`ZRead`), color-as-depth (`ZWrite`), and box-filter
//! guest-resolution downsample passes.
//!
//! [`ZReadPass`] compiles its embedded GLSL 4.50 shaders lazily via
//! [`GlslCompiler`] and records:
//! - [`ZReadPass::record_zread`]: converts a D24S8/D16 depth-stencil surface
//!   into a color surface by packing `(depth << 8) | stencil` bytes according
//!   to a 4-channel byte map or [`ZREAD_HALVES`] 16-bit half-word unpacking.
//! - [`ZReadPass::record_zwrite`]: writes a 32-bit color surface's words back
//!   into a depth-stencil surface as `gl_FragDepth` plus 8 per-bit stencil
//!   passes without requiring shader stencil export.
//! - [`ZReadPass::record_box_down`]: averages `scale x scale` texels of a
//!   scaled color surface down to guest resolution for multi-tap filters.

use ash::vk;

use crate::shader::HleShaderStage;
use crate::vk::compat::CompatRender;
use crate::vk::dev::VkDevice;
use crate::vk::pcache::GlslCompiler;
use crate::vk::quirks::FRAMES_IN_FLIGHT;
use crate::vk::retire::RetireQueue;
use crate::vk::surf::SurfPool;

/// Byte-map code in `map[0]` selecting 16-bit half-word unpacking for a
/// double-width 16-bit texture over a 32-bit depth-stencil surface.
pub const ZREAD_HALVES: u8 = 5;

/// Maximum `ZRead` / `ZWrite` / `BoxDown` passes per command buffer recording.
pub const ZREAD_PER_SLOT: usize = 32;

/// Vertex shader for fullscreen triangle passes (`gl_VertexIndex` 0..3).
pub const ZREAD_VS_GLSL: &str = "\
#version 450
void main() {
  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

/// Fragment shader converting depth + stencil texels into mapped RGBA channels
/// or 16-bit half-words.
pub const ZREAD_FS_GLSL: &str = "\
#version 450
layout(set = 0, binding = 0) uniform sampler2D zt;
layout(set = 0, binding = 1) uniform usampler2D st;
layout(push_constant) uniform P { uvec4 map; } pc;
layout(location = 0) out vec4 o;
float ch(uint w, uint m) {
  return m > 3u ? 1.0 : float((w >> (8u * m)) & 0xFFu) / 255.0;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  bool halves = pc.map.x == 5u;
  ivec2 q = halves ? ivec2(p.x >> 1, p.y) : p;
  uint d = min(uint(clamp(texelFetch(zt, q, 0).r, 0.0, 1.0) * 16777215.0 + 0.5), 16777215u);
  uint w = (d << 8) | (texelFetch(st, q, 0).r & 0xFFu);
  if (halves) {
    uint h = pc.map.y > 1u || ((uint(p.x) / max(pc.map.y, 1u)) & 1u) != 0u ? (w >> 16) : (w & 0xFFFFu);
    o = vec4(float(h & 0xFFu) / 255.0, float(h >> 8) / 255.0, 0.0, 1.0);
    return;
  }
  o = vec4(ch(w, pc.map.x), ch(w, pc.map.y), ch(w, pc.map.z), ch(w, pc.map.w));
}
";

/// Fragment shader writing a 32-bit color surface's top 24 bits (`a.r.g`) as
/// `gl_FragDepth`, handling differing source/destination render scales and
/// matching exact 24-bit integer depth steps.
pub const ZWRITE_FS_GLSL: &str = "\
#version 450
layout(set = 0, binding = 0) uniform sampler2D ct;
layout(push_constant) uniform P { uvec4 map; } pc;
void main() {
  ivec2 p = (ivec2(gl_FragCoord.xy) * int(pc.map.y) + int(pc.map.y) / 2) / int(pc.map.z);
  uvec4 b = uvec4(clamp(texelFetch(ct, p, 0), 0.0, 1.0) * 255.0 + 0.5);
  float d = float((b.a << 16) | (b.r << 8) | b.g);
  { precise float zq = d * uintBitsToFloat(0x33800000u);
    precise float zr = zq + uintBitsToFloat(max(floatBitsToUint(zq), 0x0C000000u) - 0x0C000000u);
    gl_FragDepth = bitCount(uint(d)) == 1u ? uintBitsToFloat(floatBitsToUint(zr) + 1u) : zr; }
}
";

/// Fragment shader testing one stencil bit (`pc.map.x`) from a color surface's
/// blue byte and discarding pixels where that bit is clear.
pub const ZWRITE_STENCIL_FS_GLSL: &str = "\
#version 450
layout(set = 0, binding = 0) uniform sampler2D ct;
layout(push_constant) uniform P { uvec4 map; } pc;
void main() {
  ivec2 p = (ivec2(gl_FragCoord.xy) * int(pc.map.y) + int(pc.map.y) / 2) / int(pc.map.z);
  uint s = uint(clamp(texelFetch(ct, p, 0).b, 0.0, 1.0) * 255.0 + 0.5);
  if (((s >> pc.map.x) & 1u) == 0u) discard;
}
";

/// Fragment shader averaging a `scale x scale` block of texels down to 1x guest
/// resolution.
pub const BOX_DOWN_FS_GLSL: &str = "\
#version 450
layout(set = 0, binding = 0) uniform sampler2D ct;
layout(push_constant) uniform P { uvec4 map; } pc;
layout(location = 0) out vec4 o;
void main() {
  int s = int(pc.map.x);
  ivec2 b = ivec2(gl_FragCoord.xy) * s;
  ivec2 e = textureSize(ct, 0) - 1;
  vec4 a = vec4(0.0);
  for (int y = 0; y < s; y++)
    for (int x = 0; x < s; x++)
      a += texelFetch(ct, min(b + ivec2(x, y), e), 0);
  o = a / float(s * s);
}
";

/// Shared Vulkan environment passed into [`ZReadPass`] recording methods.
pub struct ZReadEnv<'a> {
    /// Active Vulkan device.
    pub dev: &'a VkDevice,
    /// Compatibility layer for dynamic rendering / synchronization2.
    pub compat: &'a CompatRender,
    /// GLSL-to-SPIR-V compiler used on lazy shader initialization.
    pub compiler: &'a dyn GlslCompiler,
}

/// Parameters for [`ZReadPass::record_zread`].
#[derive(Clone, Copy, Debug)]
pub struct ZReadReq {
    /// Active command-buffer slot index.
    pub slot: usize,
    /// Monotonic submission counter (resets per-slot descriptor allocation).
    pub submit_seq: u64,
    /// Source depth-stencil surface ID.
    pub src_id: u32,
    /// Destination color surface ID.
    pub dst_id: u32,
    /// Byte mapping table (`0..=3` selects byte, `4` writes `1.0`,
    /// `map[0] == ZREAD_HALVES` selects 16-bit half-word mode).
    pub map: [u8; 4],
}

/// Parameters for [`ZReadPass::record_zwrite`].
#[derive(Clone, Copy, Debug)]
pub struct ZWriteReq {
    /// Active command-buffer slot index.
    pub slot: usize,
    /// Monotonic submission counter.
    pub submit_seq: u64,
    /// Source 32-bit color surface ID.
    pub src_id: u32,
    /// Destination depth-stencil surface ID.
    pub dst_id: u32,
    /// When `true`, write only stencil bytes and leave depth untouched.
    pub stencil_only: bool,
}

/// Parameters for [`ZReadPass::record_box_down`].
#[derive(Clone, Copy, Debug)]
pub struct BoxDownReq {
    /// Active command-buffer slot index.
    pub slot: usize,
    /// Monotonic submission counter.
    pub submit_seq: u64,
    /// Source scaled color surface ID.
    pub src_id: u32,
    /// Destination 1x color `VkImageView` (already in
    /// `COLOR_ATTACHMENT_OPTIMAL`).
    pub dst_view: vk::ImageView,
    /// Destination attachment format.
    pub dst_fmt: vk::Format,
    /// Destination width in guest pixels.
    pub width: u32,
    /// Destination height in guest pixels.
    pub height: u32,
}

#[derive(Clone, Copy, Debug)]
struct ColorPipeEntry {
    fmt: vk::Format,
    fs: vk::ShaderModule,
    pipe: vk::Pipeline,
}

#[derive(Clone, Copy, Debug)]
struct ZWritePipeEntry {
    fmt: vk::Format,
    stencil_bits: bool,
    pipe: vk::Pipeline,
}

/// Lazily initialized Vulkan resources for `ZRead`, `ZWrite`, and box-filter
/// downsampling passes.
pub struct ZReadPass {
    ready: bool,
    failed: bool,
    dsl: vk::DescriptorSetLayout,
    pl: vk::PipelineLayout,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    sets: [[vk::DescriptorSet; ZREAD_PER_SLOT]; FRAMES_IN_FLIGHT],
    vs: vk::ShaderModule,
    fs: vk::ShaderModule,
    fs_zw: vk::ShaderModule,
    fs_zws: vk::ShaderModule,
    fs_box: vk::ShaderModule,
    color_pipes: Vec<ColorPipeEntry>,
    zw_pipes: Vec<ZWritePipeEntry>,
    cur_slot: usize,
    cur_submit: u64,
    used: usize,
}

impl Default for ZReadPass {
    fn default() -> Self {
        Self::new()
    }
}

impl ZReadPass {
    /// Creates an uninitialized [`ZReadPass`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ready: false,
            failed: false,
            dsl: vk::DescriptorSetLayout::null(),
            pl: vk::PipelineLayout::null(),
            sampler: vk::Sampler::null(),
            pool: vk::DescriptorPool::null(),
            sets: [[vk::DescriptorSet::null(); ZREAD_PER_SLOT]; FRAMES_IN_FLIGHT],
            vs: vk::ShaderModule::null(),
            fs: vk::ShaderModule::null(),
            fs_zw: vk::ShaderModule::null(),
            fs_zws: vk::ShaderModule::null(),
            fs_box: vk::ShaderModule::null(),
            color_pipes: Vec::new(),
            zw_pipes: Vec::new(),
            cur_slot: 0,
            cur_submit: u64::MAX,
            used: 0,
        }
    }

    /// Records a depth-as-color conversion pass (`HLE_OP_ZREAD`) from
    /// `req.src_id` into `req.dst_id`, leaving `req.dst_id` in
    /// `SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside an active render pass.
    pub unsafe fn record_zread(
        &mut self,
        env: &ZReadEnv<'_>,
        cmd: vk::CommandBuffer,
        surf_pool: &mut SurfPool,
        req: ZReadReq,
    ) -> Result<(), &'static str> {
        let (dev, compat, compiler) = (env.dev, env.compat, env.compiler);
        if !self.ensure_init(dev, compiler) {
            return Err("zread setup failed");
        }
        let dst_fmt =
            surf_pool.get_surf(req.dst_id).map(|s| s.vk_fmt).ok_or("missing zread destination")?;
        let pipe = self.get_color_pipe(dev, compat, dst_fmt, self.fs);
        if pipe == vk::Pipeline::null() {
            return Err("no zread pipeline");
        }
        let Some((depth_view, stencil_view)) = surf_pool.ensure_zread_views(dev, req.src_id) else {
            return Err("no depth/stencil views");
        };
        let set = self.alloc_slot_set(req.slot, req.submit_seq);
        if set == vk::DescriptorSet::null() {
            return Err("too many zread passes in recording");
        }

        // SAFETY: Recording outside an active render pass.
        unsafe {
            surf_pool.transition_surf(
                dev,
                compat,
                cmd,
                req.src_id,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            );
        }
        let (src_layout, src_w, src_h) = {
            let s = surf_pool.get_surf(req.src_id).ok_or("missing zread source")?;
            (s.layout, s.scaled_w, s.scaled_h)
        };

        let ii0 = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: depth_view,
            image_layout: src_layout,
        }];
        let ii1 = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: stencil_view,
            image_layout: src_layout,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii0),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii1),
        ];

        // SAFETY: Recording outside an active render pass.
        unsafe {
            dev.device().update_descriptor_sets(&writes, &[]);
            surf_pool.transition_surf(
                dev,
                compat,
                cmd,
                req.dst_id,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
        }
        let (dst_view, dst_layout, dst_w, dst_h, dst_scale) = {
            let d = surf_pool.get_surf(req.dst_id).ok_or("missing zread destination")?;
            (d.view, d.layout, d.scaled_w, d.scaled_h, d.scale)
        };

        let halves = req.map[0] == ZREAD_HALVES;
        let fw = src_w.saturating_mul(if halves { 2 } else { 1 }).min(dst_w);
        let fh = src_h.min(dst_h);
        if fw == 0 || fh == 0 {
            return Err("empty zread extent");
        }

        let pc_words: [u32; 4] = [
            u32::from(req.map[0]),
            if halves { dst_scale } else { u32::from(req.map[1]) },
            u32::from(req.map[2]),
            u32::from(req.map[3]),
        ];
        let pc_bytes = words_to_bytes(&pc_words);

        // SAFETY: Valid handles and recording command buffer.
        unsafe {
            let ca = [vk::RenderingAttachmentInfo::default()
                .image_view(dst_view)
                .image_layout(dst_layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: fw, height: fh },
                })
                .layer_count(1)
                .color_attachments(&ca);
            compat.begin_rendering(dev, cmd, &ri).map_err(|_| "begin_rendering failed")?;
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: fw as f32,
                height: fh as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: fw, height: fh },
            }];
            let d = dev.device();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_set_viewport(cmd, 0, &vp);
            d.cmd_set_scissor(cmd, 0, &sc);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pl,
                0,
                &[set],
                &[],
            );
            d.cmd_push_constants(cmd, self.pl, vk::ShaderStageFlags::FRAGMENT, 0, &pc_bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            compat.end_rendering(dev, cmd);
            surf_pool.transition_surf(
                dev,
                compat,
                cmd,
                req.dst_id,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        Ok(())
    }

    /// Records a color-as-depth write pass (`HLE_OP_ZWRITE`) writing 32-bit
    /// color words from `req.src_id` into depth-stencil surface `req.dst_id`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside an active render pass.
    pub unsafe fn record_zwrite(
        &mut self,
        env: &ZReadEnv<'_>,
        cmd: vk::CommandBuffer,
        surf_pool: &mut SurfPool,
        retire: &mut RetireQueue,
        req: ZWriteReq,
    ) -> Result<(), &'static str> {
        let (dev, compat, compiler) = (env.dev, env.compat, env.compiler);
        if !self.ensure_init(dev, compiler) {
            return Err("zwrite setup failed");
        }
        let (dst_fmt, stencil) = {
            let d = surf_pool.get_surf(req.dst_id).ok_or("missing zwrite destination")?;
            (d.vk_fmt, d.aspect.contains(vk::ImageAspectFlags::STENCIL))
        };
        if req.stencil_only && !stencil {
            return Err("no stencil");
        }
        let pipe_z = self.get_zwrite_pipe(dev, compat, dst_fmt, stencil, false);
        let pipe_s = if stencil {
            self.get_zwrite_pipe(dev, compat, dst_fmt, true, true)
        } else {
            vk::Pipeline::null()
        };
        if pipe_z == vk::Pipeline::null() || (stencil && pipe_s == vk::Pipeline::null()) {
            return Err("no zwrite pipeline");
        }
        let set = self.alloc_slot_set(req.slot, req.submit_seq);
        if set == vk::DescriptorSet::null() {
            return Err("too many zwrite passes in recording");
        }

        let src_general = surf_pool.get_surf(req.src_id).ok_or("missing zwrite source")?.general;
        let src_view = if src_general {
            surf_pool.sample_views(dev, req.src_id, retire).0
        } else {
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
            surf_pool.get_surf(req.src_id).map_or(vk::ImageView::null(), |s| s.view)
        };
        let (src_layout, src_w, src_h, src_scale) = {
            let s = surf_pool.get_surf(req.src_id).ok_or("missing zwrite source")?;
            (s.layout, s.scaled_w, s.scaled_h, s.scale.max(1))
        };
        if src_view == vk::ImageView::null() {
            return Err("missing zwrite source view");
        }

        let ii = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: src_view,
            image_layout: src_layout,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii),
        ];

        // SAFETY: Recording outside a render pass.
        unsafe {
            dev.device().update_descriptor_sets(&writes, &[]);
            surf_pool.transition_surf(
                dev,
                compat,
                cmd,
                req.dst_id,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );
        }
        let (dst_view, dst_layout, dst_w, dst_h, dst_scale) = {
            let d = surf_pool.get_surf(req.dst_id).ok_or("missing zwrite destination")?;
            (d.view, d.layout, d.scaled_w, d.scaled_h, d.scale.max(1))
        };
        let fw = (src_w / src_scale).min(dst_w / dst_scale) * dst_scale;
        let fh = (src_h / src_scale).min(dst_h / dst_scale) * dst_scale;
        if fw == 0 || fh == 0 {
            return Err("empty zwrite extent");
        }
        let mut pc_words = [0u32, src_scale, dst_scale, 0];

        let za = vk::RenderingAttachmentInfo::default()
            .image_view(dst_view)
            .image_layout(dst_layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let sa = vk::RenderingAttachmentInfo::default()
            .image_view(dst_view)
            .image_layout(dst_layout)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
            });
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: fw, height: fh },
            })
            .layer_count(1)
            .depth_attachment(&za);
        if stencil {
            ri = ri.stencil_attachment(&sa);
        }

        // SAFETY: Valid handles and recording command buffer.
        unsafe {
            compat.begin_rendering(dev, cmd, &ri).map_err(|_| "begin_rendering failed")?;
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: fw as f32,
                height: fh as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: fw, height: fh },
            }];
            let d = dev.device();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe_z);
            d.cmd_set_viewport(cmd, 0, &vp);
            d.cmd_set_scissor(cmd, 0, &sc);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pl,
                0,
                &[set],
                &[],
            );
            let pc_bytes = words_to_bytes(&pc_words);
            d.cmd_push_constants(cmd, self.pl, vk::ShaderStageFlags::FRAGMENT, 0, &pc_bytes);
            if !req.stencil_only {
                d.cmd_draw(cmd, 3, 1, 0, 0);
            }
            if stencil {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe_s);
                for bit in 0u32..8 {
                    pc_words[0] = bit;
                    let pc_bytes = words_to_bytes(&pc_words);
                    d.cmd_set_stencil_write_mask(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        1u32 << bit,
                    );
                    d.cmd_push_constants(
                        cmd,
                        self.pl,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &pc_bytes,
                    );
                    d.cmd_draw(cmd, 3, 1, 0, 0);
                }
            }
            compat.end_rendering(dev, cmd);
        }
        surf_pool.mark_written(req.dst_id);
        Ok(())
    }

    /// Records a `scale x scale` box-filter downsample pass from scaled color
    /// surface `req.src_id` into `req.dst_view` at guest resolution.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass, and
    /// `req.dst_view` must already be in `COLOR_ATTACHMENT_OPTIMAL`.
    pub unsafe fn record_box_down(
        &mut self,
        env: &ZReadEnv<'_>,
        cmd: vk::CommandBuffer,
        surf_pool: &mut SurfPool,
        req: BoxDownReq,
    ) -> Result<(), &'static str> {
        let (dev, compat, compiler) = (env.dev, env.compat, env.compiler);
        if !self.ensure_init(dev, compiler) {
            return Err("box pass setup failed");
        }
        let pipe = self.get_color_pipe(dev, compat, req.dst_fmt, self.fs_box);
        if pipe == vk::Pipeline::null() {
            return Err("no box pipeline");
        }
        let set = self.alloc_slot_set(req.slot, req.submit_seq);
        if set == vk::DescriptorSet::null() {
            return Err("too many box passes in recording");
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
        let (src_view, src_layout, src_scale) = {
            let s = surf_pool.get_surf(req.src_id).ok_or("missing box source")?;
            (s.view, s.layout, s.scale.max(1))
        };
        if src_view == vk::ImageView::null() {
            return Err("missing box source view");
        }

        let ii = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: src_view,
            image_layout: src_layout,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii),
        ];

        let pc_bytes = words_to_bytes(&[src_scale, 0, 0, 0]);
        // SAFETY: Valid handles and recording command buffer.
        unsafe {
            dev.device().update_descriptor_sets(&writes, &[]);
            let ca = [vk::RenderingAttachmentInfo::default()
                .image_view(req.dst_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: req.width, height: req.height },
                })
                .layer_count(1)
                .color_attachments(&ca);
            compat.begin_rendering(dev, cmd, &ri).map_err(|_| "begin_rendering failed")?;
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: req.width as f32,
                height: req.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: req.width, height: req.height },
            }];
            let d = dev.device();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_set_viewport(cmd, 0, &vp);
            d.cmd_set_scissor(cmd, 0, &sc);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pl,
                0,
                &[set],
                &[],
            );
            d.cmd_push_constants(cmd, self.pl, vk::ShaderStageFlags::FRAGMENT, 0, &pc_bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            compat.end_rendering(dev, cmd);
        }
        Ok(())
    }

    /// Destroys all Vulkan pipelines, shader modules, descriptor pool, sampler,
    /// and layouts owned by [`ZReadPass`].
    ///
    /// # Safety
    ///
    /// No in-flight GPU work may still reference any resource of [`ZReadPass`].
    pub unsafe fn destroy(&mut self, dev: &VkDevice) {
        let d = dev.device();
        // SAFETY: Device is idle per caller contract.
        unsafe {
            for e in self.color_pipes.drain(..) {
                if e.pipe != vk::Pipeline::null() {
                    d.destroy_pipeline(e.pipe, None);
                }
            }
            for e in self.zw_pipes.drain(..) {
                if e.pipe != vk::Pipeline::null() {
                    d.destroy_pipeline(e.pipe, None);
                }
            }
            for sm in [self.vs, self.fs, self.fs_zw, self.fs_zws, self.fs_box] {
                if sm != vk::ShaderModule::null() {
                    d.destroy_shader_module(sm, None);
                }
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
        }
        *self = Self::new();
    }

    fn ensure_init(&mut self, dev: &VkDevice, compiler: &dyn GlslCompiler) -> bool {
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
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: Valid descriptor set layout create info on `dev`.
        let Ok(dsl) = (unsafe { d.create_descriptor_set_layout(&dci, None) }) else {
            return false;
        };
        self.dsl = dsl;

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 16,
        }];
        let set_layouts = [dsl];
        let pli = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_range);
        // SAFETY: Valid pipeline layout create info on `dev`.
        let Ok(pl) = (unsafe { d.create_pipeline_layout(&pli, None) }) else {
            return false;
        };
        self.pl = pl;

        let sci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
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

        let total_sets = (FRAMES_IN_FLIGHT * ZREAD_PER_SLOT) as u32;
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 2 * total_sets,
        }];
        let dpi =
            vk::DescriptorPoolCreateInfo::default().max_sets(total_sets).pool_sizes(&pool_sizes);
        // SAFETY: Valid descriptor pool create info on `dev`.
        let Ok(pool) = (unsafe { d.create_descriptor_pool(&dpi, None) }) else {
            return false;
        };
        self.pool = pool;

        let layouts = vec![dsl; FRAMES_IN_FLIGHT * ZREAD_PER_SLOT];
        let dai =
            vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        // SAFETY: `pool` was sized for `FRAMES_IN_FLIGHT * ZREAD_PER_SLOT` sets.
        let Ok(alloc_sets) = (unsafe { d.allocate_descriptor_sets(&dai) }) else {
            return false;
        };
        for (slot_idx, chunk) in alloc_sets.as_chunks::<ZREAD_PER_SLOT>().0.iter().enumerate() {
            self.sets[slot_idx] = *chunk;
        }

        self.vs = compile_module(dev, compiler, HleShaderStage::Vertex, ZREAD_VS_GLSL);
        self.fs = compile_module(dev, compiler, HleShaderStage::Fragment, ZREAD_FS_GLSL);
        self.fs_zw = compile_module(dev, compiler, HleShaderStage::Fragment, ZWRITE_FS_GLSL);
        self.fs_zws =
            compile_module(dev, compiler, HleShaderStage::Fragment, ZWRITE_STENCIL_FS_GLSL);
        self.fs_box = compile_module(dev, compiler, HleShaderStage::Fragment, BOX_DOWN_FS_GLSL);

        if [self.vs, self.fs, self.fs_zw, self.fs_zws, self.fs_box]
            .contains(&vk::ShaderModule::null())
        {
            return false;
        }
        self.failed = false;
        self.ready = true;
        true
    }

    fn alloc_slot_set(&mut self, slot: usize, submit_seq: u64) -> vk::DescriptorSet {
        let s = slot % FRAMES_IN_FLIGHT;
        if s != self.cur_slot || submit_seq != self.cur_submit {
            self.cur_slot = s;
            self.cur_submit = submit_seq;
            self.used = 0;
        }
        if self.used >= ZREAD_PER_SLOT {
            return vk::DescriptorSet::null();
        }
        let ds = self.sets[s][self.used];
        self.used += 1;
        ds
    }

    fn get_color_pipe(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        fmt: vk::Format,
        fs: vk::ShaderModule,
    ) -> vk::Pipeline {
        for e in &self.color_pipes {
            if e.fmt == fmt && e.fs == fs {
                return e.pipe;
            }
        }
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vs)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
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

        let formats = [fmt];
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
            .layout(self.pl);

        if dev.caps().dyn_render {
            gci = gci.push_next(&mut ri);
        } else if let Ok(rp) =
            compat.get_or_create_pipeline_render_pass(dev, fmt, vk::Format::UNDEFINED)
        {
            gci = gci.render_pass(rp);
        }

        // SAFETY: All borrowed structs remain live across `create_graphics_pipelines`.
        let Ok(mut pipes) = (unsafe {
            dev.device().create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None)
        }) else {
            return vk::Pipeline::null();
        };
        let pipe = pipes.pop().unwrap_or(vk::Pipeline::null());
        if pipe != vk::Pipeline::null() {
            self.color_pipes.push(ColorPipeEntry { fmt, fs, pipe });
        }
        pipe
    }

    fn get_zwrite_pipe(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        fmt: vk::Format,
        stencil: bool,
        stencil_bits: bool,
    ) -> vk::Pipeline {
        for e in &self.zw_pipes {
            if e.fmt == fmt && e.stencil_bits == stencil_bits {
                return e.pipe;
            }
        }
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vs)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(if stencil_bits { self.fs_zws } else { self.fs_zw })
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
        let sop = vk::StencilOpState {
            fail_op: vk::StencilOp::KEEP,
            pass_op: vk::StencilOp::REPLACE,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: vk::CompareOp::ALWAYS,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0xFF,
        };
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(!stencil_bits)
            .depth_write_enable(!stencil_bits)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(stencil_bits)
            .front(sop)
            .back(sop);
        let cb = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_all = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        let dyn_slice = if stencil_bits { &dyn_all[..3] } else { &dyn_all[..2] };
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dyn_slice);

        let mut ri = vk::PipelineRenderingCreateInfo::default()
            .depth_attachment_format(fmt)
            .stencil_attachment_format(if stencil { fmt } else { vk::Format::UNDEFINED });
        let mut gci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(self.pl);

        if dev.caps().dyn_render {
            gci = gci.push_next(&mut ri);
        } else if let Ok(rp) =
            compat.get_or_create_pipeline_render_pass(dev, vk::Format::UNDEFINED, fmt)
        {
            gci = gci.render_pass(rp);
        }

        // SAFETY: All borrowed structs remain live across `create_graphics_pipelines`.
        let Ok(mut pipes) = (unsafe {
            dev.device().create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None)
        }) else {
            return vk::Pipeline::null();
        };
        let pipe = pipes.pop().unwrap_or(vk::Pipeline::null());
        if pipe != vk::Pipeline::null() {
            self.zw_pipes.push(ZWritePipeEntry { fmt, stencil_bits, pipe });
        }
        pipe
    }
}

fn compile_module(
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

fn words_to_bytes(words: &[u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (chunk, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *chunk = w.to_ne_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_glsl_shaders_include_required_entrypoints_and_bindings() {
        assert!(ZREAD_VS_GLSL.contains("#version 450"));
        assert!(ZREAD_FS_GLSL.contains("16777215u"));
        assert!(ZREAD_FS_GLSL.contains("pc.map.x == 5u"));
        assert!(ZWRITE_FS_GLSL.contains("gl_FragDepth"));
        assert!(ZWRITE_STENCIL_FS_GLSL.contains("discard"));
        assert!(BOX_DOWN_FS_GLSL.contains("texelFetch"));
    }
}

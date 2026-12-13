//! Vulkan 1.1 compatibility layer for dynamic rendering, synchronization2, and
//! copy commands.
//!
//! Translates `PipelineStageFlags2` and `AccessFlags2` bitmasks down to Vulkan
//! 1.0 equivalents, caches compatible `VkRenderPass` and `VkFramebuffer`
//! objects when `VK_KHR_dynamic_rendering` is absent, and provides unified
//! command helpers that dispatch transparently across core Vulkan 1.3, KHR
//! extensions, and Vulkan 1.1 fallbacks.

use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;

use crate::vk::dev::VkDevice;

/// Maps Vulkan 1.3 `PipelineStageFlags2` bits down to Vulkan 1.0
/// `PipelineStageFlags`.
#[must_use]
pub fn compat_stages(s: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    let mut out = vk::PipelineStageFlags::from_raw((s.as_raw() & 0x0001_FFFF) as u32);
    if s.contains(vk::PipelineStageFlags2::COPY)
        || s.contains(vk::PipelineStageFlags2::RESOLVE)
        || s.contains(vk::PipelineStageFlags2::BLIT)
        || s.contains(vk::PipelineStageFlags2::CLEAR)
    {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    if s.contains(vk::PipelineStageFlags2::INDEX_INPUT)
        || s.contains(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT)
    {
        out |= vk::PipelineStageFlags::VERTEX_INPUT;
    }
    if s.contains(vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS) {
        out |= vk::PipelineStageFlags::VERTEX_SHADER;
    }
    out
}

/// Maps Vulkan 1.3 `AccessFlags2` bits down to Vulkan 1.0 `AccessFlags`.
#[must_use]
pub fn compat_access(a: vk::AccessFlags2) -> vk::AccessFlags {
    let mut out = vk::AccessFlags::from_raw((a.as_raw() & 0x0001_FFFF) as u32);
    if a.contains(vk::AccessFlags2::SHADER_SAMPLED_READ)
        || a.contains(vk::AccessFlags2::SHADER_STORAGE_READ)
    {
        out |= vk::AccessFlags::SHADER_READ;
    }
    if a.contains(vk::AccessFlags2::SHADER_STORAGE_WRITE) {
        out |= vk::AccessFlags::SHADER_WRITE;
    }
    out
}

/// Maps a source stage mask to a non-zero Vulkan 1.0 `PipelineStageFlags`
/// (`TOP_OF_PIPE` when empty).
#[must_use]
pub fn compat_src_stage(s: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    let mapped = compat_stages(s);
    if mapped.is_empty() { vk::PipelineStageFlags::TOP_OF_PIPE } else { mapped }
}

/// Maps a destination stage mask to a non-zero Vulkan 1.0 `PipelineStageFlags`
/// (`BOTTOM_OF_PIPE` when empty).
#[must_use]
pub fn compat_dst_stage(s: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    let mapped = compat_stages(s);
    if mapped.is_empty() { vk::PipelineStageFlags::BOTTOM_OF_PIPE } else { mapped }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RpKey {
    color_fmt: vk::Format,
    depth_fmt: vk::Format,
    color_load: vk::AttachmentLoadOp,
    color_store: vk::AttachmentStoreOp,
    depth_load: vk::AttachmentLoadOp,
    depth_store: vk::AttachmentStoreOp,
    stencil_load: vk::AttachmentLoadOp,
    stencil_store: vk::AttachmentStoreOp,
    color_layout: vk::ImageLayout,
    depth_layout: vk::ImageLayout,
    has_color: bool,
    has_depth: bool,
    has_stencil: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FbKey {
    rp: vk::RenderPass,
    color_view: vk::ImageView,
    depth_view: vk::ImageView,
    width: u32,
    height: u32,
    layers: u32,
}

#[derive(Default)]
struct CompatCache {
    views: HashMap<vk::ImageView, vk::Format>,
    passes: HashMap<RpKey, vk::RenderPass>,
    fbs: HashMap<FbKey, vk::Framebuffer>,
}

/// Dynamic rendering and synchronization2 compatibility helper.
///
/// When the active device lacks `VK_KHR_dynamic_rendering`, tracks image view
/// formats and caches `VkRenderPass` / `VkFramebuffer` objects transparently so
/// higher layers can record passes through a single API.
pub struct CompatRender {
    cache: Mutex<CompatCache>,
}

impl Default for CompatRender {
    fn default() -> Self {
        Self::new()
    }
}

impl CompatRender {
    /// Creates an empty compatibility cache.
    #[must_use]
    pub fn new() -> Self {
        Self { cache: Mutex::new(CompatCache::default()) }
    }

    /// Associates `view` with its `format` so the fallback render-pass cache
    /// can build matching attachments when dynamic rendering is unavailable.
    pub fn register_view(&self, view: vk::ImageView, format: vk::Format) {
        if let Ok(mut cache) = self.cache.lock() {
            cache.views.insert(view, format);
        }
    }

    /// Removes `view` from the registry and destroys any cached framebuffers
    /// that referenced it.
    ///
    /// # Safety
    ///
    /// No in-flight GPU command buffer may still reference any framebuffer
    /// built with `view`.
    pub unsafe fn unregister_view(&self, dev: &VkDevice, view: vk::ImageView) {
        let mut stale = Vec::new();
        if let Ok(mut cache) = self.cache.lock() {
            cache.views.remove(&view);
            cache.fbs.retain(|k, &mut fb| {
                if k.color_view == view || k.depth_view == view {
                    stale.push(fb);
                    false
                } else {
                    true
                }
            });
        }
        for fb in stale {
            // SAFETY: Caller guarantees no GPU work still references `view` or
            // its cached framebuffers.
            unsafe {
                dev.device().destroy_framebuffer(fb, None);
            }
        }
    }

    /// Returns a cached `VkRenderPass` compatible with graphics pipelines
    /// targeting `color_fmt` and `depth_fmt` (`vk::Format::UNDEFINED` omits an
    /// attachment).
    pub fn get_or_create_pipeline_render_pass(
        &self,
        dev: &VkDevice,
        color_fmt: vk::Format,
        depth_fmt: vk::Format,
    ) -> Result<vk::RenderPass, vk::Result> {
        let has_color = color_fmt != vk::Format::UNDEFINED;
        let has_depth = depth_fmt != vk::Format::UNDEFINED;
        let has_stencil = format_has_stencil(depth_fmt);
        let key = RpKey {
            color_fmt,
            depth_fmt,
            color_load: vk::AttachmentLoadOp::LOAD,
            color_store: vk::AttachmentStoreOp::STORE,
            depth_load: vk::AttachmentLoadOp::LOAD,
            depth_store: vk::AttachmentStoreOp::STORE,
            stencil_load: vk::AttachmentLoadOp::LOAD,
            stencil_store: vk::AttachmentStoreOp::STORE,
            color_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            depth_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            has_color,
            has_depth,
            has_stencil,
        };
        self.get_or_create_rp(dev, key)
    }

    /// Begins a rendering pass via core Vulkan 1.3 dynamic rendering,
    /// `VK_KHR_dynamic_rendering`, or the cached Vulkan 1.1 render-pass
    /// fallback.
    ///
    /// # Safety
    ///
    /// `cmd` must be in the recording state on `dev`, and all attachment image
    /// views referenced by `info` must remain valid until the pass completes.
    pub unsafe fn begin_rendering(
        &self,
        dev: &VkDevice,
        cmd: vk::CommandBuffer,
        info: &vk::RenderingInfo<'_>,
    ) -> Result<(), vk::Result> {
        if dev.caps().dyn_render {
            if dev.caps().vk13 {
                // SAFETY: Core 1.3 `cmd_begin_rendering` with caller-validated `cmd`/`info`.
                unsafe {
                    dev.device().cmd_begin_rendering(cmd, info);
                }
                return Ok(());
            }
            if let Some(khr) = dev.khr_dynamic_rendering() {
                // SAFETY: `VK_KHR_dynamic_rendering` enabled on `dev`.
                unsafe {
                    khr.cmd_begin_rendering(cmd, info);
                }
                return Ok(());
            }
        }

        // Fallback: build or look up a compatible render pass and framebuffer.
        let color_att = if info.color_attachment_count > 0 && !info.p_color_attachments.is_null() {
            // SAFETY: `p_color_attachments` points to at least
            // `color_attachment_count` valid elements per `RenderingInfo`.
            Some(unsafe { *info.p_color_attachments })
        } else {
            None
        };
        let depth_att = if !info.p_depth_attachment.is_null() {
            // SAFETY: Non-null `p_depth_attachment` is valid per `RenderingInfo`.
            Some(unsafe { *info.p_depth_attachment })
        } else {
            None
        };
        let stencil_att = if !info.p_stencil_attachment.is_null() {
            // SAFETY: Non-null `p_stencil_attachment` is valid per `RenderingInfo`.
            Some(unsafe { *info.p_stencil_attachment })
        } else {
            None
        };

        let color_view = color_att.map_or(vk::ImageView::null(), |a| a.image_view);
        let depth_view = depth_att
            .map(|a| a.image_view)
            .or_else(|| stencil_att.map(|a| a.image_view))
            .unwrap_or(vk::ImageView::null());

        let (color_fmt, depth_fmt) = {
            let cache = self.cache.lock().map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            let cf = if color_view != vk::ImageView::null() {
                cache.views.get(&color_view).copied().unwrap_or(vk::Format::B8G8R8A8_UNORM)
            } else {
                vk::Format::UNDEFINED
            };
            let df = if depth_view != vk::ImageView::null() {
                cache.views.get(&depth_view).copied().unwrap_or(vk::Format::D24_UNORM_S8_UINT)
            } else {
                vk::Format::UNDEFINED
            };
            (cf, df)
        };

        let key = RpKey {
            color_fmt,
            depth_fmt,
            color_load: color_att.map_or(vk::AttachmentLoadOp::DONT_CARE, |a| a.load_op),
            color_store: color_att.map_or(vk::AttachmentStoreOp::DONT_CARE, |a| a.store_op),
            depth_load: depth_att.map_or(vk::AttachmentLoadOp::DONT_CARE, |a| a.load_op),
            depth_store: depth_att.map_or(vk::AttachmentStoreOp::DONT_CARE, |a| a.store_op),
            stencil_load: stencil_att.map_or(vk::AttachmentLoadOp::DONT_CARE, |a| a.load_op),
            stencil_store: stencil_att.map_or(vk::AttachmentStoreOp::DONT_CARE, |a| a.store_op),
            color_layout: color_att
                .map_or(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, |a| a.image_layout),
            depth_layout: depth_att
                .or(stencil_att)
                .map_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, |a| a.image_layout),
            has_color: color_view != vk::ImageView::null(),
            has_depth: depth_view != vk::ImageView::null(),
            has_stencil: stencil_att.is_some() || format_has_stencil(depth_fmt),
        };

        let rp = self.get_or_create_rp(dev, key)?;

        let width = (info.render_area.offset.x.max(0) as u32)
            .saturating_add(info.render_area.extent.width)
            .max(1);
        let height = (info.render_area.offset.y.max(0) as u32)
            .saturating_add(info.render_area.extent.height)
            .max(1);
        let layers = info.layer_count.max(1);

        let fb_key = FbKey { rp, color_view, depth_view, width, height, layers };
        let fb = self.get_or_create_fb(dev, fb_key)?;

        let mut clears = [vk::ClearValue::default(); 2];
        let mut clear_count = 0usize;
        if let Some(ca) = color_att {
            clears[clear_count] = ca.clear_value;
            clear_count += 1;
        }
        if depth_att.is_some() || stencil_att.is_some() {
            let mut ds = vk::ClearDepthStencilValue::default();
            if let Some(da) = depth_att {
                // SAFETY: Reading the depth/stencil member of a depth
                // attachment's `VkClearValue`.
                ds.depth = unsafe { da.clear_value.depth_stencil.depth };
            }
            if let Some(sa) = stencil_att {
                // SAFETY: Reading the depth/stencil member of a stencil
                // attachment's `VkClearValue`.
                ds.stencil = unsafe { sa.clear_value.depth_stencil.stencil };
            }
            clears[clear_count] = vk::ClearValue { depth_stencil: ds };
            clear_count += 1;
        }

        let rp_bi = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(fb)
            .render_area(info.render_area)
            .clear_values(&clears[..clear_count]);

        // SAFETY: `cmd` is recording and `rp`/`fb` are valid cached handles on
        // `dev`.
        unsafe {
            dev.device().cmd_begin_render_pass(cmd, &rp_bi, vk::SubpassContents::INLINE);
        }
        Ok(())
    }

    /// Ends the active rendering pass begun by [`Self::begin_rendering`].
    ///
    /// # Safety
    ///
    /// `cmd` must currently be inside a rendering pass begun by
    /// [`Self::begin_rendering`].
    pub unsafe fn end_rendering(&self, dev: &VkDevice, cmd: vk::CommandBuffer) {
        if dev.caps().dyn_render {
            if dev.caps().vk13 {
                // SAFETY: Matching core 1.3 `cmd_begin_rendering`.
                unsafe {
                    dev.device().cmd_end_rendering(cmd);
                }
                return;
            }
            if let Some(khr) = dev.khr_dynamic_rendering() {
                // SAFETY: Matching KHR `cmd_begin_rendering`.
                unsafe {
                    khr.cmd_end_rendering(cmd);
                }
                return;
            }
        }
        // SAFETY: Matching fallback `cmd_begin_render_pass`.
        unsafe {
            dev.device().cmd_end_render_pass(cmd);
        }
    }

    /// Records a synchronization2 pipeline barrier, translating down to
    /// `vkCmdPipelineBarrier` on Vulkan 1.1 devices without
    /// `VK_KHR_synchronization2`.
    ///
    /// # Safety
    ///
    /// `cmd` must be in the recording state and every slice referenced by `dep`
    /// must be valid.
    pub unsafe fn pipeline_barrier2(
        &self,
        dev: &VkDevice,
        cmd: vk::CommandBuffer,
        dep: &vk::DependencyInfo<'_>,
    ) {
        if dev.caps().sync2 {
            if dev.caps().vk13 {
                // SAFETY: Core 1.3 `cmd_pipeline_barrier2`.
                unsafe {
                    dev.device().cmd_pipeline_barrier2(cmd, dep);
                }
                return;
            }
            if let Some(khr) = dev.khr_synchronization2() {
                // SAFETY: `VK_KHR_synchronization2` enabled on `dev`.
                unsafe {
                    khr.cmd_pipeline_barrier2(cmd, dep);
                }
                return;
            }
        }

        let mut src_stage = vk::PipelineStageFlags2::empty();
        let mut dst_stage = vk::PipelineStageFlags2::empty();

        let mem_in = if dep.memory_barrier_count > 0 && !dep.p_memory_barriers.is_null() {
            // SAFETY: Pointer and count are validated by caller's `DependencyInfo`.
            unsafe {
                std::slice::from_raw_parts(dep.p_memory_barriers, dep.memory_barrier_count as usize)
            }
        } else {
            &[]
        };
        let buf_in =
            if dep.buffer_memory_barrier_count > 0 && !dep.p_buffer_memory_barriers.is_null() {
                // SAFETY: Pointer and count are validated by caller's `DependencyInfo`.
                unsafe {
                    std::slice::from_raw_parts(
                        dep.p_buffer_memory_barriers,
                        dep.buffer_memory_barrier_count as usize,
                    )
                }
            } else {
                &[]
            };
        let img_in = if dep.image_memory_barrier_count > 0 && !dep.p_image_memory_barriers.is_null()
        {
            // SAFETY: Pointer and count are validated by caller's `DependencyInfo`.
            unsafe {
                std::slice::from_raw_parts(
                    dep.p_image_memory_barriers,
                    dep.image_memory_barrier_count as usize,
                )
            }
        } else {
            &[]
        };

        let mut mem_out = Vec::with_capacity(mem_in.len());
        for b in mem_in {
            src_stage |= b.src_stage_mask;
            dst_stage |= b.dst_stage_mask;
            mem_out.push(
                vk::MemoryBarrier::default()
                    .src_access_mask(compat_access(b.src_access_mask))
                    .dst_access_mask(compat_access(b.dst_access_mask)),
            );
        }

        let mut buf_out = Vec::with_capacity(buf_in.len());
        for b in buf_in {
            src_stage |= b.src_stage_mask;
            dst_stage |= b.dst_stage_mask;
            buf_out.push(
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(compat_access(b.src_access_mask))
                    .dst_access_mask(compat_access(b.dst_access_mask))
                    .src_queue_family_index(b.src_queue_family_index)
                    .dst_queue_family_index(b.dst_queue_family_index)
                    .buffer(b.buffer)
                    .offset(b.offset)
                    .size(b.size),
            );
        }

        let mut img_out = Vec::with_capacity(img_in.len());
        for b in img_in {
            src_stage |= b.src_stage_mask;
            dst_stage |= b.dst_stage_mask;
            img_out.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(compat_access(b.src_access_mask))
                    .dst_access_mask(compat_access(b.dst_access_mask))
                    .old_layout(b.old_layout)
                    .new_layout(b.new_layout)
                    .src_queue_family_index(b.src_queue_family_index)
                    .dst_queue_family_index(b.dst_queue_family_index)
                    .image(b.image)
                    .subresource_range(b.subresource_range),
            );
        }

        // SAFETY: Translated Vulkan 1.0 barriers reference the exact same
        // caller-owned resources and remain alive across the call.
        unsafe {
            dev.device().cmd_pipeline_barrier(
                cmd,
                compat_src_stage(src_stage),
                compat_dst_stage(dst_stage),
                dep.dependency_flags,
                &mem_out,
                &buf_out,
                &img_out,
            );
        }
    }

    /// Submits synchronization2 command batches to `queue`, translating down to
    /// `vkQueueSubmit` (with `VkTimelineSemaphoreSubmitInfo` when needed) on
    /// devices without synchronization2.
    ///
    /// # Safety
    ///
    /// Caller must hold `dev.lock_queue()` and ensure all handles inside
    /// `submits` and `fence` are valid and synchronized.
    pub unsafe fn queue_submit2(
        &self,
        dev: &VkDevice,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        if dev.caps().sync2 {
            if dev.caps().vk13 {
                // SAFETY: Core 1.3 `queue_submit2` with queue lock held.
                return unsafe { dev.device().queue_submit2(queue, submits, fence) };
            }
            if let Some(khr) = dev.khr_synchronization2() {
                // SAFETY: `VK_KHR_synchronization2` enabled on `dev`.
                return unsafe { khr.queue_submit2(queue, submits, fence) };
            }
        }

        struct SubmitStorage {
            wait_sems: Vec<vk::Semaphore>,
            wait_stages: Vec<vk::PipelineStageFlags>,
            wait_vals: Vec<u64>,
            cmds: Vec<vk::CommandBuffer>,
            sig_sems: Vec<vk::Semaphore>,
            sig_vals: Vec<u64>,
            has_timeline: bool,
        }

        let mut storage = Vec::with_capacity(submits.len());
        for s in submits {
            let waits = if s.wait_semaphore_info_count > 0 && !s.p_wait_semaphore_infos.is_null() {
                // SAFETY: Validated by caller's `SubmitInfo2`.
                unsafe {
                    std::slice::from_raw_parts(
                        s.p_wait_semaphore_infos,
                        s.wait_semaphore_info_count as usize,
                    )
                }
            } else {
                &[]
            };
            let cmds_in = if s.command_buffer_info_count > 0 && !s.p_command_buffer_infos.is_null()
            {
                // SAFETY: Validated by caller's `SubmitInfo2`.
                unsafe {
                    std::slice::from_raw_parts(
                        s.p_command_buffer_infos,
                        s.command_buffer_info_count as usize,
                    )
                }
            } else {
                &[]
            };
            let sigs = if s.signal_semaphore_info_count > 0 && !s.p_signal_semaphore_infos.is_null()
            {
                // SAFETY: Validated by caller's `SubmitInfo2`.
                unsafe {
                    std::slice::from_raw_parts(
                        s.p_signal_semaphore_infos,
                        s.signal_semaphore_info_count as usize,
                    )
                }
            } else {
                &[]
            };

            let mut wait_sems = Vec::with_capacity(waits.len());
            let mut wait_stages = Vec::with_capacity(waits.len());
            let mut wait_vals = Vec::with_capacity(waits.len());
            let mut has_timeline = false;
            for w in waits {
                wait_sems.push(w.semaphore);
                wait_stages.push(compat_dst_stage(w.stage_mask));
                wait_vals.push(w.value);
                if w.value != 0 {
                    has_timeline = true;
                }
            }

            let cmds: Vec<vk::CommandBuffer> = cmds_in.iter().map(|c| c.command_buffer).collect();

            let mut sig_sems = Vec::with_capacity(sigs.len());
            let mut sig_vals = Vec::with_capacity(sigs.len());
            for sig in sigs {
                sig_sems.push(sig.semaphore);
                sig_vals.push(sig.value);
                if sig.value != 0 {
                    has_timeline = true;
                }
            }

            storage.push(SubmitStorage {
                wait_sems,
                wait_stages,
                wait_vals,
                cmds,
                sig_sems,
                sig_vals,
                has_timeline,
            });
        }

        let mut tl_infos: Vec<vk::TimelineSemaphoreSubmitInfo<'_>> = storage
            .iter()
            .map(|st| {
                vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&st.wait_vals)
                    .signal_semaphore_values(&st.sig_vals)
            })
            .collect();

        let mut out = Vec::with_capacity(storage.len());
        for (st, tl) in storage.iter().zip(tl_infos.iter_mut()) {
            let mut si = vk::SubmitInfo::default()
                .wait_semaphores(&st.wait_sems)
                .wait_dst_stage_mask(&st.wait_stages)
                .command_buffers(&st.cmds)
                .signal_semaphores(&st.sig_sems);
            if st.has_timeline {
                si = si.push_next(tl);
            }
            out.push(si);
        }

        // SAFETY: All borrowed vectors in `storage` and `tl_infos` stay alive
        // through `queue_submit`, and caller holds the queue lock.
        unsafe { dev.device().queue_submit(queue, &out, fence) }
    }

    /// Records a `vkCmdBlitImage2` (core 1.3) or translates down to
    /// `vkCmdBlitImage` on Vulkan 1.1 devices.
    ///
    /// # Safety
    ///
    /// `cmd` must be in the recording state and `info` must reference valid
    /// images and regions.
    pub unsafe fn blit_image2(
        &self,
        dev: &VkDevice,
        cmd: vk::CommandBuffer,
        info: &vk::BlitImageInfo2<'_>,
    ) {
        if dev.caps().vk13 {
            // SAFETY: Core 1.3 `cmd_blit_image2`.
            unsafe {
                dev.device().cmd_blit_image2(cmd, info);
            }
            return;
        }
        let regions_in = if info.region_count > 0 && !info.p_regions.is_null() {
            // SAFETY: Validated by caller's `BlitImageInfo2`.
            unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
        } else {
            &[]
        };
        let regions: Vec<vk::ImageBlit> = regions_in
            .iter()
            .map(|r| vk::ImageBlit {
                src_subresource: r.src_subresource,
                src_offsets: r.src_offsets,
                dst_subresource: r.dst_subresource,
                dst_offsets: r.dst_offsets,
            })
            .collect();
        // SAFETY: Translated `ImageBlit` regions match `info`.
        unsafe {
            dev.device().cmd_blit_image(
                cmd,
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                &regions,
                info.filter,
            );
        }
    }

    /// Records a `vkCmdCopyImage2` (core 1.3) or translates down to
    /// `vkCmdCopyImage` on Vulkan 1.1 devices.
    ///
    /// # Safety
    ///
    /// `cmd` must be in the recording state and `info` must reference valid
    /// images and regions.
    pub unsafe fn copy_image2(
        &self,
        dev: &VkDevice,
        cmd: vk::CommandBuffer,
        info: &vk::CopyImageInfo2<'_>,
    ) {
        if dev.caps().vk13 {
            // SAFETY: Core 1.3 `cmd_copy_image2`.
            unsafe {
                dev.device().cmd_copy_image2(cmd, info);
            }
            return;
        }
        let regions_in = if info.region_count > 0 && !info.p_regions.is_null() {
            // SAFETY: Validated by caller's `CopyImageInfo2`.
            unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
        } else {
            &[]
        };
        let regions: Vec<vk::ImageCopy> = regions_in
            .iter()
            .map(|r| vk::ImageCopy {
                src_subresource: r.src_subresource,
                src_offset: r.src_offset,
                dst_subresource: r.dst_subresource,
                dst_offset: r.dst_offset,
                extent: r.extent,
            })
            .collect();
        // SAFETY: Translated `ImageCopy` regions match `info`.
        unsafe {
            dev.device().cmd_copy_image(
                cmd,
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                &regions,
            );
        }
    }

    /// Destroys every cached `VkFramebuffer` and `VkRenderPass` and clears all
    /// registered image views.
    ///
    /// # Safety
    ///
    /// No in-flight GPU work may still reference any cached render pass or
    /// framebuffer.
    pub unsafe fn destroy(&self, dev: &VkDevice) {
        let (fbs, passes) = if let Ok(mut cache) = self.cache.lock() {
            let fbs: Vec<vk::Framebuffer> = cache.fbs.drain().map(|(_, fb)| fb).collect();
            let passes: Vec<vk::RenderPass> = cache.passes.drain().map(|(_, rp)| rp).collect();
            cache.views.clear();
            (fbs, passes)
        } else {
            return;
        };

        for fb in fbs {
            // SAFETY: Caller guarantees device idle / no live references.
            unsafe {
                dev.device().destroy_framebuffer(fb, None);
            }
        }
        for rp in passes {
            // SAFETY: Caller guarantees device idle / no live references.
            unsafe {
                dev.device().destroy_render_pass(rp, None);
            }
        }
    }

    fn get_or_create_rp(&self, dev: &VkDevice, key: RpKey) -> Result<vk::RenderPass, vk::Result> {
        if let Ok(cache) = self.cache.lock()
            && let Some(&rp) = cache.passes.get(&key)
        {
            return Ok(rp);
        }

        let mut atts = [vk::AttachmentDescription::default(); 2];
        let mut att_count = 0usize;
        let mut color_ref = vk::AttachmentReference::default();
        let mut has_color_ref = false;
        let mut depth_ref = vk::AttachmentReference::default();
        let mut has_depth_ref = false;

        if key.has_color {
            let idx = att_count as u32;
            atts[att_count] = vk::AttachmentDescription::default()
                .format(key.color_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(key.color_load)
                .store_op(key.color_store)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(key.color_layout)
                .final_layout(key.color_layout);
            att_count += 1;
            color_ref = vk::AttachmentReference::default().attachment(idx).layout(key.color_layout);
            has_color_ref = true;
        }
        if key.has_depth {
            let idx = att_count as u32;
            atts[att_count] = vk::AttachmentDescription::default()
                .format(key.depth_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(key.depth_load)
                .store_op(key.depth_store)
                .stencil_load_op(if key.has_stencil {
                    key.stencil_load
                } else {
                    vk::AttachmentLoadOp::DONT_CARE
                })
                .stencil_store_op(if key.has_stencil {
                    key.stencil_store
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .initial_layout(key.depth_layout)
                .final_layout(key.depth_layout);
            att_count += 1;
            depth_ref = vk::AttachmentReference::default().attachment(idx).layout(key.depth_layout);
            has_depth_ref = true;
        }

        let color_refs = if has_color_ref { std::slice::from_ref(&color_ref) } else { &[] };
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(color_refs);
        if has_depth_ref {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }

        let subpasses = [subpass];
        let rp_ci = vk::RenderPassCreateInfo::default()
            .attachments(&atts[..att_count])
            .subpasses(&subpasses);
        // SAFETY: `rp_ci` references valid local descriptions on `dev`.
        let rp = unsafe { dev.device().create_render_pass(&rp_ci, None) }?;

        if let Ok(mut cache) = self.cache.lock() {
            if let Some(&existing) = cache.passes.get(&key) {
                // Another thread beat us to it; destroy duplicate cleanly.
                // SAFETY: `rp` was never published or used.
                unsafe {
                    dev.device().destroy_render_pass(rp, None);
                }
                return Ok(existing);
            }
            cache.passes.insert(key, rp);
        }
        Ok(rp)
    }

    fn get_or_create_fb(&self, dev: &VkDevice, key: FbKey) -> Result<vk::Framebuffer, vk::Result> {
        if let Ok(cache) = self.cache.lock()
            && let Some(&fb) = cache.fbs.get(&key)
        {
            return Ok(fb);
        }

        let mut views = [vk::ImageView::null(); 2];
        let mut count = 0usize;
        if key.color_view != vk::ImageView::null() {
            views[count] = key.color_view;
            count += 1;
        }
        if key.depth_view != vk::ImageView::null() {
            views[count] = key.depth_view;
            count += 1;
        }

        let fb_ci = vk::FramebufferCreateInfo::default()
            .render_pass(key.rp)
            .attachments(&views[..count])
            .width(key.width)
            .height(key.height)
            .layers(key.layers);
        // SAFETY: `key.rp` and attachment views are valid on `dev`.
        let fb = unsafe { dev.device().create_framebuffer(&fb_ci, None) }?;

        if let Ok(mut cache) = self.cache.lock() {
            if let Some(&existing) = cache.fbs.get(&key) {
                // SAFETY: `fb` was never published or used.
                unsafe {
                    dev.device().destroy_framebuffer(fb, None);
                }
                return Ok(existing);
            }
            cache.fbs.insert(key, fb);
        }
        Ok(fb)
    }
}

const fn format_has_stencil(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::S8_UINT
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compat_stage_and_access_mapping_covers_sync2_extensions() {
        assert_eq!(
            compat_src_stage(vk::PipelineStageFlags2::NONE),
            vk::PipelineStageFlags::TOP_OF_PIPE
        );
        assert_eq!(
            compat_dst_stage(vk::PipelineStageFlags2::NONE),
            vk::PipelineStageFlags::BOTTOM_OF_PIPE
        );

        let st = compat_stages(
            vk::PipelineStageFlags2::COPY
                | vk::PipelineStageFlags2::BLIT
                | vk::PipelineStageFlags2::INDEX_INPUT
                | vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
        );
        assert!(st.contains(vk::PipelineStageFlags::TRANSFER));
        assert!(st.contains(vk::PipelineStageFlags::VERTEX_INPUT));
        assert!(st.contains(vk::PipelineStageFlags::VERTEX_SHADER));
        assert!(st.contains(vk::PipelineStageFlags::FRAGMENT_SHADER));

        let acc = compat_access(
            vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        assert!(acc.contains(vk::AccessFlags::SHADER_READ));
        assert!(acc.contains(vk::AccessFlags::SHADER_WRITE));
        assert!(acc.contains(vk::AccessFlags::COLOR_ATTACHMENT_WRITE));
    }
}

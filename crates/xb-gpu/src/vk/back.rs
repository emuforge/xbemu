//! Vulkan rendering backend thread, command consumer, and lifecycle owner.
//!
//! [`VkBack`] coordinates the entire Vulkan rendering stack:
//! - [`VkDevice`], optional zero-copy [`GuestRamVk`], [`DisplayRing`],
//!   [`Timeline`], [`CompatRender`], [`SurfPool`], [`PipelineCache`],
//!   [`GplCache`], [`GammaPass`], [`ZReadPass`], [`DrawEngine`], and
//!   [`PipeAsync`].
//! - Spawns the dedicated `hle.render` thread that drains typed [`HleCmd`]
//!   commands from [`CmdConsumer`] and staged payloads from [`ArenaReader`].
//! - Implements lazy dynamic-rendering pass open/close, deferred `ZWrite`
//!   settling, occlusion visibility queries, display presentation with gamma
//!   and color-keyed video overlay, asynchronous readback landings, and clean
//!   joinable shutdown with full Vulkan object teardown.

use crate::hle::hash::FastHashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ash::vk;

use crate::hle::cmd::{
    HLE_COPY_BYTES, HLE_DRAW_MAX_BIND, HLE_RB_DIRECT, HLE_RB_PACKED, HLE_TSS_STAGES,
    HLE_VIS_INDICES, HLE_VIS_TIMESTAMP, HleCmd, HleCmdClear, HleCmdCopy, HleCmdDevice, HleCmdDraw,
    HleCmdDrawMore, HleCmdGamma, HleCmdOverlay, HleCmdReadback, HleCmdSetRt, HleCmdSwap, HleCmdTex,
    HleCmdUpload, HleCmdViewport, HleCmdVis, HleCmdZRead, HleCmdZWrite, HleOp, HleSurfDesc,
};
use crate::hle::mem::GuestMem;
use crate::hle::ring::{Arena, ArenaReader, CmdConsumer, CmdWake};
use crate::shader::HleShaderStage;
use crate::shader::spv::{ShaderStage, SpirvTarget, compile_glsl};
use crate::tex::fmt_info;
use crate::vk::batch::BatchStats;
use crate::vk::compat::CompatRender;
use crate::vk::dev::{DeviceLostCallback, VkDevice, VkDeviceConfig, VkInitError};
use crate::vk::display::{DisplayRing, NotifyFrontFn};
use crate::vk::draw::{DrawEngine, DrawExecCtx, PipeBuildEnv, TexPrepReq};
use crate::vk::gamma::{GammaPass, GammaPassReq, MixPassReq, OverlayKeyReq};
use crate::vk::gpl::GplCache;
use crate::vk::guest_ram::{GuestRamVk, MappedBuffer};
use crate::vk::pcache::{GlslCompiler, PipelineCache, PipelineCacheConfig};
use crate::vk::pipeasync::{PipeAsync, PipeOptions};
use crate::vk::quirks::{FRAMES_IN_FLIGHT, GpuQuirks, any_read_access, any_write_access};
use crate::vk::retire::{RETIRE_PARKED, RetireQueue, RetiredResource};
use crate::vk::surf::{
    DownsampleReq, SurfDesc, SurfPool, TexDesc, cmd_transition_image, vk_format_for_xfmt,
};
use crate::vk::timeline::{LinearLand, SwizzledLand, Timeline, TimelineLandHooks};
use crate::vk::zread::{ZReadEnv, ZReadPass, ZReadReq, ZWriteReq};

/// Number of occlusion query slots in the visibility ring.
const VIS_SLOTS: u32 = 32_768;

/// Number of occlusion query slots reset at the start of a command recording.
const VIS_BLOCK: u32 = 1024;

/// Maximum per-pass query parts summed for a single visibility test.
const VIS_MAX_PARTS: usize = 16;

/// Maximum in-flight visibility tests waiting for GPU completion.
const VIS_PENDING: usize = 1024;

/// Minimum interval (2 ms) between display writes when another swap is queued.
const SWAP_MIN_NS: u64 = 2_000_000;

/// Staging upload buffer size for GPU copies and texture uploads (32 MiB when
/// hardware BC is available, 64 MiB when DXT is decoded to RGBA8).
const STAGE_BUF_BYTES_BC: u64 = 32 << 20;
const STAGE_BUF_BYTES_NOBC: u64 = 64 << 20;

/// Readback landing buffer size for asynchronous surface readbacks (16 MiB).
const LAND_BUF_BYTES: u64 = 16 << 20;

/// Maximum prebuilt pipelines loaded at startup from recorded title recipes.
const MAX_PREBUILD_RECIPES: usize = 2048;

/// D3D8 clear flag: clear render target color buffer.
const D3DCLEAR_TARGET: u32 = 0x0000_00F0;

/// D3D8 clear flag: clear depth buffer.
const D3DCLEAR_ZBUFFER: u32 = 0x0000_0001;

/// D3D8 clear flag: clear stencil buffer.
const D3DCLEAR_STENCIL: u32 = 0x0000_0002;

/// Pure-Rust GLSL-to-SPIR-V compiler backed by `crate::shader::spv`.
#[derive(Clone, Copy, Debug)]
pub struct SpvCompiler {
    target: SpirvTarget,
}

impl SpvCompiler {
    /// Creates a compiler targeting Vulkan 1.3 / SPIR-V 1.6 when `vk13` is
    /// `true`, or Vulkan 1.1 / SPIR-V 1.3 otherwise.
    #[inline]
    #[must_use]
    pub const fn new(vk13: bool) -> Self {
        Self { target: if vk13 { SpirvTarget::Vulkan13 } else { SpirvTarget::Vulkan11 } }
    }

    /// Returns the configured SPIR-V compilation target.
    #[inline]
    #[must_use]
    pub const fn target(&self) -> SpirvTarget {
        self.target
    }
}

impl GlslCompiler for SpvCompiler {
    fn compile(&self, stage: HleShaderStage, src: &str) -> Result<Vec<u32>, String> {
        let spv_stage = match stage {
            HleShaderStage::Vertex => ShaderStage::Vertex,
            HleShaderStage::Fragment => ShaderStage::Fragment,
            HleShaderStage::Compute => ShaderStage::Compute,
        };
        compile_glsl(spv_stage, src, self.target)
    }
}

/// Configuration for initializing and starting [`VkBack`].
pub struct VkBackConfig {
    /// Optional base directory for SPIR-V, pipeline, recipe, and driver-crash
    /// caches (`None` disables disk persistence).
    pub cache_dir: Option<PathBuf>,
    /// Active Xbox title identifier for cache partitioning.
    pub title_id: u32,
    /// XBE timestamp distinguishing builds of the same title.
    pub timedate: u32,
    /// Initial internal resolution scale (`1..=8`, clamped).
    pub render_scale: u8,
    /// Initial forced anisotropic filtering cap (`1..=16`, clamped).
    pub anisotropy: u8,
    /// Pipeline compilation mode (sync / async / hybrid / prebuild).
    pub pipe_opts: PipeOptions,
    /// Shared view of guest physical RAM (used for readbacks and visibility
    /// reports, plus optional zero-copy import).
    pub guest_ram: GuestMem,
    /// Explicit physical device index (overrides `XBASED_GPU`).
    pub gpu_index: Option<usize>,
    /// Optional capability override string (overrides `XBASED_HLE_CAPS`).
    pub caps_override: Option<String>,
    /// Optional quirk override string (overrides `XBASED_HLE_QUIRKS`).
    pub quirks_override: Option<String>,
    /// Callback invoked once on fatal Vulkan device loss.
    pub on_lose: Option<DeviceLostCallback>,
    /// Callback invoked whenever a display front frame is published or ready.
    pub on_front: Option<NotifyFrontFn>,
    /// Whether the display consumer applies the gamma ramp itself (skipping the
    /// backend's gamma pass on swap).
    pub gamma_by_consumer: bool,
    /// Callback invoked when a queued timeline `Note` landing completes
    /// `(tag, copied)`.
    pub on_land_note: Option<Arc<dyn Fn(u32, bool) + Send + Sync>>,
    /// Callback invoked after a swizzled readback landing writes `[pa, pa + len)`.
    pub on_land_swizzled: Option<Arc<dyn Fn(u32, u32) + Send + Sync>>,
    /// Callback invoked after a deferred guest-to-guest copy writes `[pa, pa + len)`.
    pub on_land_guest_copy: Option<Arc<dyn Fn(u32, u32) + Send + Sync>>,
    /// Callback invoked when a visibility report is written to guest RAM at
    /// physical address `pa`, waking any blocked guest barrier read.
    pub on_vis_report: Option<Arc<dyn Fn(u32) + Send + Sync>>,
    /// Optional predicate returning `true` when the 4 KiB page containing `pa`
    /// is hot beside a target guard.
    pub on_page_hot: Option<Arc<dyn Fn(u32) -> bool + Send + Sync>>,
}

impl Default for VkBackConfig {
    fn default() -> Self {
        Self {
            cache_dir: None,
            title_id: 0,
            timedate: 0,
            render_scale: 1,
            anisotropy: 1,
            pipe_opts: PipeOptions::default(),
            guest_ram: GuestMem::empty(),
            gpu_index: None,
            caps_override: None,
            quirks_override: None,
            on_lose: None,
            on_front: None,
            gamma_by_consumer: true,
            on_land_note: None,
            on_land_swizzled: None,
            on_land_guest_copy: None,
            on_vis_report: None,
            on_page_hot: None,
        }
    }
}

/// Cumulative render-thread command and submission counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkBackStats {
    /// Total commands processed from the ring.
    pub cmds: u64,
    /// Total clear commands processed.
    pub clears: u64,
    /// Total render passes opened.
    pub passes: u64,
    /// Total queue submissions executed.
    pub submits: u64,
    /// Total frame swaps completed.
    pub swaps: u64,
    /// Total readbacks issued.
    pub readbacks: u64,
    /// Total draw commands recorded.
    pub draws: u64,
    /// Total surface copy/resolve commands recorded.
    pub copies: u64,
    /// Total surface upload commands recorded.
    pub uploads: u64,
    /// Total `ZRead` passes recorded.
    pub zreads: u64,
    /// Draws skipped because no render target was active.
    pub nopass: u64,
}

#[derive(Clone, Copy, Debug)]
struct FrameSlot {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    value: u64,
    recording: bool,
}

#[derive(Clone, Copy, Debug)]
struct PendingClear {
    color: bool,
    depth: bool,
    stencil: bool,
    rgba: [f32; 4],
    z: f32,
    s: u32,
}

impl Default for PendingClear {
    fn default() -> Self {
        Self { color: false, depth: false, stencil: false, rgba: [0.0; 4], z: 1.0, s: 0 }
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingVis {
    index: u32,
    div: u32,
    nparts: usize,
    parts: [u32; VIS_MAX_PARTS],
    report: u32,
    after: u64,
    expect: u64,
}

struct VisState {
    pool: vk::QueryPool,
    next: u32,
    rec_first: u32,
    slot_after: Vec<u64>,
    reaped: u64,
    blk_first: u32,
    blk_n: u32,
    active: bool,
    in_pass: i32,
    parts: [u32; VIS_MAX_PARTS],
    nparts: usize,
    pend: Vec<PendingVis>,
}

impl VisState {
    fn new(pool: vk::QueryPool) -> Self {
        let slot_after =
            if pool != vk::QueryPool::null() { vec![0u64; VIS_SLOTS as usize] } else { Vec::new() };
        Self {
            pool,
            next: 0,
            rec_first: 0,
            slot_after,
            reaped: 0,
            blk_first: 0,
            blk_n: 0,
            active: false,
            in_pass: -1,
            parts: [0; VIS_MAX_PARTS],
            nparts: 0,
            pend: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OverlayTex {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    width: u32,
    height: u32,
    layout: vk::ImageLayout,
}

impl Default for OverlayTex {
    fn default() -> Self {
        Self {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            width: 0,
            height: 0,
            layout: vk::ImageLayout::UNDEFINED,
        }
    }
}

const MASKED_CLEAR_VS: &str = "#version 450\n\
void main() {\n\
  vec2 p = vec2(float((gl_VertexIndex & 1) * 4 - 1), float((gl_VertexIndex & 2) * 2 - 1));\n\
  gl_Position = vec4(p, 0.0, 1.0);\n\
}\n";

const MASKED_CLEAR_FS: &str = "#version 450\n\
layout(push_constant, std430) uniform Pc { vec4 c; } pc;\n\
layout(location = 0) out vec4 o;\n\
void main() { o = pc.c; }\n";

struct MaskedClearPass {
    layout: vk::PipelineLayout,
    vs: vk::ShaderModule,
    fs: vk::ShaderModule,
    pipes: FastHashMap<(vk::Format, vk::Format, bool, u8, bool), vk::Pipeline>,
    failed: bool,
}

impl MaskedClearPass {
    fn new() -> Self {
        Self {
            layout: vk::PipelineLayout::null(),
            vs: vk::ShaderModule::null(),
            fs: vk::ShaderModule::null(),
            pipes: FastHashMap::default(),
            failed: false,
        }
    }

    fn get_or_create(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        compiler: &SpvCompiler,
        key: (vk::Format, vk::Format, bool, u8, bool),
    ) -> vk::Pipeline {
        let (color_fmt, depth_fmt, has_stencil, mask, depth_write) = key;
        if self.failed || (mask == 0 && !depth_write) {
            return vk::Pipeline::null();
        }
        if let Some(&p) = self.pipes.get(&key) {
            return p;
        }
        let d = dev.device();
        if self.layout == vk::PipelineLayout::null() {
            let Ok(vs_spv) = compiler.compile(HleShaderStage::Vertex, MASKED_CLEAR_VS) else {
                self.failed = true;
                return vk::Pipeline::null();
            };
            let Ok(fs_spv) = compiler.compile(HleShaderStage::Fragment, MASKED_CLEAR_FS) else {
                self.failed = true;
                return vk::Pipeline::null();
            };
            let pr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                size: 16,
            }];
            let pli = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr);
            // SAFETY: Valid SPIR-V modules and push-constant layout on `dev`.
            let created = unsafe {
                let vs = dev.create_shader_module(&vs_spv);
                let fs = dev.create_shader_module(&fs_spv);
                let pl = d.create_pipeline_layout(&pli, None);
                (vs, fs, pl)
            };
            match created {
                (Ok(vs), Ok(fs), Ok(pl)) => {
                    self.vs = vs;
                    self.fs = fs;
                    self.layout = pl;
                }
                (vs, fs, pl) => {
                    // SAFETY: Clean up any partially created handles on failure.
                    unsafe {
                        if let Ok(m) = vs {
                            d.destroy_shader_module(m, None);
                        }
                        if let Ok(m) = fs {
                            d.destroy_shader_module(m, None);
                        }
                        if let Ok(l) = pl {
                            d.destroy_pipeline_layout(l, None);
                        }
                    }
                    self.failed = true;
                    return vk::Pipeline::null();
                }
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
                .module(self.fs)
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
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_write)
            .depth_write_enable(depth_write)
            .depth_compare_op(vk::CompareOp::ALWAYS);
        let cba = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::from_raw(u32::from(mask)))];
        let has_color = color_fmt != vk::Format::UNDEFINED;
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(if has_color {
            &cba
        } else {
            &[]
        });
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let color_fmts = [color_fmt];
        let mut ri = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(if has_color { &color_fmts } else { &[] })
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(if has_stencil { depth_fmt } else { vk::Format::UNDEFINED });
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
            .layout(self.layout);
        if dev.caps().dyn_render {
            gci = gci.push_next(&mut ri);
        } else if let Ok(rp) = compat.get_or_create_pipeline_render_pass(dev, color_fmt, depth_fmt)
        {
            gci = gci.render_pass(rp).subpass(0);
        } else {
            return vk::Pipeline::null();
        }
        // SAFETY: All pipeline state pointers stay alive across `create_graphics_pipelines`.
        let Ok(mut created) =
            (unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None) })
        else {
            return vk::Pipeline::null();
        };
        let pipe = created.pop().unwrap_or(vk::Pipeline::null());
        if pipe != vk::Pipeline::null() {
            self.pipes.insert(key, pipe);
        }
        pipe
    }

    unsafe fn destroy(&mut self, dev: &VkDevice) {
        let d = dev.device();
        // SAFETY: Caller guarantees device is idle.
        unsafe {
            for (_, p) in self.pipes.drain() {
                if p != vk::Pipeline::null() {
                    d.destroy_pipeline(p, None);
                }
            }
            if self.layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.layout, None);
                self.layout = vk::PipelineLayout::null();
            }
            if self.vs != vk::ShaderModule::null() {
                d.destroy_shader_module(self.vs, None);
                self.vs = vk::ShaderModule::null();
            }
            if self.fs != vk::ShaderModule::null() {
                d.destroy_shader_module(self.fs, None);
                self.fs = vk::ShaderModule::null();
            }
        }
    }
}

struct SharedState {
    dev: Arc<VkDevice>,
    guest_ram_vk: Option<Arc<GuestRamVk>>,
    guest_ram: GuestMem,
    display: Arc<DisplayRing>,
    timeline: Arc<Timeline>,
    compat: Arc<CompatRender>,
    pcache: Arc<PipelineCache>,
    gpl: Arc<GplCache>,
    compiler: Arc<SpvCompiler>,
    render_scale: Arc<AtomicU8>,
    anisotropy: Arc<AtomicU8>,
    swap_count: Arc<AtomicU64>,
    gamma_seq: Arc<AtomicU32>,
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    batch_stats: Arc<Mutex<BatchStats>>,
    back_stats: Arc<Mutex<VkBackStats>>,
    vis_pend_count: Arc<AtomicU32>,
    pend_urgent: Arc<AtomicBool>,
    on_vis_report: Option<Arc<dyn Fn(u32) + Send + Sync>>,
}

/// Maximum age of a coalesced kick boundary before submitting (1 ms).
const HLE_PEND_NS: u64 = 1_000_000;
/// Maximum number of kicks coalesced into a single submission.
const HLE_PEND_MAX: u32 = 16;

#[derive(Default)]
struct AheadCursor {
    valid: bool,
    at: u32,
    rt: u32,
    ds: u32,
}

struct RenderWorker {
    shared: SharedState,
    arena: ArenaReader,
    surf_pool: SurfPool,
    retire: RetireQueue,
    gamma_pass: GammaPass,
    zread_pass: ZReadPass,
    masked_clear: MaskedClearPass,
    draw_engine: DrawEngine,
    pipe_async: PipeAsync,
    frames: [FrameSlot; FRAMES_IN_FLIGHT],
    cur_slot: usize,
    submit_seq: u64,
    pend_value: u64,
    pend_count: u32,
    pend_since_ns: u64,
    stage_buf: MappedBuffer,
    stage_off: u64,
    land_buf: Option<Arc<MappedBuffer>>,
    land_off: u64,
    vis: VisState,
    rt_id: u32,
    ds_id: u32,
    present_id: u32,
    disp_w: u32,
    disp_h: u32,
    viewport: HleCmdViewport,
    pass_open: bool,
    zeq_wgen: u64,
    pending_clear: PendingClear,
    pending_zwrite: Option<HleCmdZWrite>,
    more_head: Option<HleCmdDraw>,
    last_swap_written_ns: u64,
    gamma_active: bool,
    gamma_ramp: [[u8; 256]; 3],
    overlay: HleCmdOverlay,
    overlay_tex: OverlayTex,
    stats: VkBackStats,
    epoch: Instant,
    ahead: AheadCursor,
    uber_warm: Option<JoinHandle<()>>,
}

impl RenderWorker {
    fn now_ns(&self) -> u64 {
        let _ = self.epoch;
        crate::os::monotonic_ns()
    }

    fn run(mut self, mut consumer: CmdConsumer) {
        self.shared.running.store(true, Ordering::Release);
        let mut had_work = false;
        while !self.shared.stop.load(Ordering::Acquire) {
            while !self.shared.stop.load(Ordering::Acquire) {
                let Some(cmd) = consumer.peek() else {
                    break;
                };
                had_work = true;
                if !self.shared.dev.is_lost() {
                    let swap_ahead =
                        matches!(cmd, HleCmd::Swap(_)) && consumer.ahead(HleOp::Swap, 255);
                    self.dispatch(cmd, swap_ahead);
                    if self.draw_engine.take_need_ahead()
                        && self.shared.gpl.is_enabled()
                        && self.pipe_async.mode() != crate::vk::pipeasync::PipeMode::Sync
                    {
                        self.ahead_scan(&consumer);
                    }
                    self.pend_age_check();
                    if (self.stats.cmds & 1023) == 0 {
                        self.poll_completions();
                    }
                }
                consumer.consume();
            }
            if self.shared.stop.load(Ordering::Acquire) {
                break;
            }
            self.poll_completions();
            if consumer.is_closed() {
                if !self.shared.dev.is_lost() {
                    self.pend_flush();
                }
                break;
            }
            if !self.shared.pend_urgent.load(Ordering::Acquire) && consumer.wait_brief() {
                continue;
            }
            if !self.shared.dev.is_lost() {
                self.pend_flush();
            }
            if consumer.peek().is_some() {
                continue;
            }
            self.sync_shared_stats();
            let _ = consumer.wait_sleep_or_wake(had_work);
            had_work = false;
        }
        self.teardown();
        self.shared.running.store(false, Ordering::Release);
    }

    fn ahead_scan(&mut self, consumer: &CmdConsumer) {
        let (start, head) = consumer.ahead_range();
        let resume = self.ahead.valid
            && (self.ahead.at.wrapping_sub(start) as i32) >= 0
            && (head.wrapping_sub(self.ahead.at) as i32) >= 0;
        let mut at = if resume { self.ahead.at } else { start };
        if at == head {
            return;
        }
        let mut rt = if resume { self.ahead.rt } else { self.rt_id };
        let mut ds = if resume { self.ahead.ds } else { self.ds_id };
        let t0 = self.now_ns();
        let mut draws = 0u32;
        let mut reset = false;
        self.draw_engine.ahead_begin(resume);
        let mut iter = consumer.ahead_iter_from(at, head);
        while draws < 4096 {
            let Some(cmd) = iter.next() else {
                break;
            };
            let mut stop = false;
            match cmd {
                HleCmd::DeviceCreate(_) | HleCmd::DeviceReset(_) => {
                    reset = true;
                    stop = true;
                }
                HleCmd::State(s) => self.draw_engine.cmd_state(s),
                HleCmd::StatePart(p) => self.draw_engine.cmd_state_part(p),
                HleCmd::SetRt(r) => {
                    rt = r.rt;
                    ds = r.ds;
                }
                HleCmd::Vsh(v) => self.draw_engine.cmd_vsh(v),
                HleCmd::Draw(d) => {
                    let _ = self.draw_engine.dry_draw(
                        &self.surf_pool,
                        &mut self.pipe_async,
                        d,
                        (rt, ds),
                    );
                    draws += 1;
                    if (draws & 63) == 0 && self.now_ns().saturating_sub(t0) > 3_000_000 {
                        stop = true;
                    }
                }
                _ => {}
            }
            at = iter.pos();
            if stop {
                break;
            }
        }
        self.draw_engine.ahead_end();
        self.ahead = AheadCursor { valid: !reset, at, rt, ds };
    }

    fn pend_flush(&mut self) {
        self.shared.pend_urgent.store(false, Ordering::Relaxed);
        if self.pend_count > 0 {
            let val = self.pend_value;
            self.pend_count = 0;
            self.pend_value = 0;
            let _ = self.submit_current(val);
            self.poll_completions();
        }
    }

    fn pend_boundary(&mut self, value: u64) {
        let now = self.now_ns();
        if self.pend_count == 0 {
            self.pend_since_ns = now;
        }
        self.pend_value = self.pend_value.max(value);
        self.pend_count = self.pend_count.saturating_add(1);
        if self.pend_count >= HLE_PEND_MAX
            || self.shared.pend_urgent.load(Ordering::Acquire)
            || now.saturating_sub(self.pend_since_ns) >= HLE_PEND_NS
        {
            self.pend_flush();
        }
    }

    fn pend_age_check(&mut self) {
        if self.pend_count > 0
            && (self.shared.pend_urgent.load(Ordering::Acquire)
                || self.now_ns().saturating_sub(self.pend_since_ns) >= HLE_PEND_NS)
        {
            self.pend_flush();
        }
    }

    fn sync_shared_stats(&self) {
        if let Ok(mut g) = self.shared.batch_stats.lock() {
            *g = self.draw_engine.batch_stats();
        }
        if let Ok(mut g) = self.shared.back_stats.lock() {
            *g = self.stats;
        }
    }

    fn zwrite_settle(&mut self, cmd: &HleCmd) {
        let Some(pend) = self.pending_zwrite else {
            return;
        };
        match cmd {
            HleCmd::SetRt(_)
            | HleCmd::Viewport(_)
            | HleCmd::State(_)
            | HleCmd::StatePart(_)
            | HleCmd::Vsh(_)
            | HleCmd::Gamma(_)
            | HleCmd::Overlay(_)
            | HleCmd::Tex(_)
            | HleCmd::Kick(_)
            | HleCmd::Swap(_)
            | HleCmd::DrawMore(_) => return,
            HleCmd::ZWrite(zw) => {
                if zw.dst == pend.dst {
                    return;
                }
            }
            HleCmd::Draw(d) => {
                let samples = d.tex.contains(&pend.dst);
                if !samples && self.draw_engine.depth_unused() {
                    return;
                }
            }
            HleCmd::Clear(c) => {
                if self.ds_id != pend.dst {
                    return;
                }
                let ds = self.surf_pool.get_surf(self.ds_id);
                let has_stencil =
                    ds.is_some_and(|s| s.aspect.contains(vk::ImageAspectFlags::STENCIL));
                if ds.is_some()
                    && c.nrects == 0
                    && (pend.stencil != 0 || (c.flags & D3DCLEAR_ZBUFFER) != 0)
                    && (!has_stencil || (c.flags & D3DCLEAR_STENCIL) != 0)
                {
                    self.pending_zwrite = None;
                    return;
                }
            }
            _ => {}
        }
        self.settle_pending_zwrite();
    }

    fn dispatch(&mut self, cmd: &HleCmd, swap_ahead: bool) {
        self.stats.cmds += 1;
        self.zwrite_settle(cmd);
        match cmd {
            HleCmd::DeviceCreate(c) => self.on_device_reset(c, false),
            HleCmd::DeviceReset(c) => self.on_device_reset(c, true),
            HleCmd::ObjCreate(c) => self.on_obj_create(&c.s),
            HleCmd::ObjDestroy(c) => self.on_obj_destroy(c.id, c.after),
            HleCmd::SetRt(c) => self.on_set_rt(c),
            HleCmd::Viewport(c) => self.on_viewport(c),
            HleCmd::Clear(c) => self.on_clear(c),
            HleCmd::Copy(c) => self.on_copy(c),
            HleCmd::Upload(c) => self.on_upload(c),
            HleCmd::Swap(c) => self.on_swap(c, swap_ahead),
            HleCmd::Kick(c) => self.on_kick(c.value),
            HleCmd::Readback(c) => self.on_readback(c),
            HleCmd::State(c) => {
                self.draw_engine.cmd_state(c);
            }
            HleCmd::StatePart(c) => {
                self.draw_engine.cmd_state_part(c);
            }
            HleCmd::Tex(c) => self.on_tex(c),
            HleCmd::Draw(c) => self.on_draw(c),
            HleCmd::DrawMore(c) => self.on_draw_more(c),
            HleCmd::Vsh(c) => {
                self.draw_engine.cmd_vsh(c);
            }
            HleCmd::VisBegin => self.on_vis_begin(),
            HleCmd::VisEnd(c) => self.on_vis_end(c),
            HleCmd::Gamma(c) => self.on_gamma(c),
            HleCmd::Overlay(c) => self.on_overlay(c),
            HleCmd::ZRead(c) => self.on_zread(c),
            HleCmd::ZWrite(c) => self.on_zwrite(c),
        }
    }

    fn flush_batch(&mut self) {
        if self.pass_open && self.frames[self.cur_slot].recording {
            let cb = self.frames[self.cur_slot].cb;
            // SAFETY: Command buffer is actively recording inside a render pass.
            unsafe {
                self.draw_engine.flush_batch(cb);
            }
        }
    }

    fn ensure_recording(&mut self) -> vk::CommandBuffer {
        if self.frames[self.cur_slot].recording {
            return self.frames[self.cur_slot].cb;
        }
        let slot = self.cur_slot;
        let prev_val = self.frames[slot].value;
        if prev_val > self.shared.timeline.completed() {
            let _ = self.shared.timeline.wait(Some(&self.shared.dev), prev_val, 5_000_000_000);
        }
        self.poll_completions();

        let d = self.shared.dev.device();
        let pool = self.frames[slot].pool;
        let cb = self.frames[slot].cb;
        // SAFETY: Previous GPU work for this frame slot has completed.
        unsafe {
            let _ = d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty());
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if let Err(e) = d.begin_command_buffer(cb, &bi) {
                let _ = self.shared.dev.vk_check(e, "begin_command_buffer");
            }
            // Make earlier submissions' writes visible to this command buffer's
            // loads and reads (submission order orders execution, not memory).
            let quirks = self.shared.dev.quirks();
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(any_write_access(quirks))
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(any_read_access(quirks) | any_write_access(quirks))];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            self.shared.compat.pipeline_barrier2(&self.shared.dev, cb, &dep);
        }
        self.frames[slot].recording = true;
        let slot_size = self.stage_buf.size() / (FRAMES_IN_FLIGHT as u64);
        self.stage_off = (slot as u64) * slot_size;
        self.draw_engine.begin_slot(slot);
        // SAFETY: `cb` is recording outside an active render pass.
        unsafe {
            self.draw_engine.ensure_dummies_init(cb, &self.shared.compat);
        }
        self.draw_engine.state_lost();
        self.vis_rec_begin(cb);
        self.surf_pool.rec_begin();
        cb
    }

    fn close_pass(&mut self) {
        if !self.pass_open {
            if self.pending_clear.color || self.pending_clear.depth || self.pending_clear.stencil {
                if !self.open_pass(false) {
                    self.pending_clear = PendingClear::default();
                    return;
                }
            } else {
                return;
            }
        }
        self.flush_batch();
        let cb = self.frames[self.cur_slot].cb;
        self.vis_pass_end(cb);
        // SAFETY: Render pass was opened on `cb` by `open_pass`.
        unsafe {
            self.shared.compat.end_rendering(&self.shared.dev, cb);
        }
        self.pass_open = false;
        self.zeq_wgen = 0;
        self.draw_engine.state_lost();
    }

    fn open_pass(&mut self, lrz_off: bool) -> bool {
        if self.pass_open {
            return true;
        }
        let has_rt = self.rt_id != 0
            && self.surf_pool.ensure_surf(&self.shared.dev, self.rt_id, &mut self.retire).is_ok();
        if has_rt && self.ds_id != 0 {
            let rescale_to = self.surf_pool.get_surf(self.rt_id).and_then(|rt| {
                let ds = self.surf_pool.get_surf(self.ds_id)?;
                (rt.desc.parent != 0
                    && ds.desc.parent == 0
                    && ds.desc.native == 0
                    && ds.scale < rt.scale)
                    .then_some(rt.scale)
            });
            if let Some(sc) = rescale_to {
                let _ = self.surf_pool.rescale_surf(self.ds_id, sc, self.shared.dev.caps());
                self.draw_engine.forget_surface(self.ds_id);
            }
        }
        let has_ds = self.ds_id != 0
            && self.surf_pool.ensure_surf(&self.shared.dev, self.ds_id, &mut self.retire).is_ok();
        if !has_rt && !has_ds {
            self.pending_clear = PendingClear::default();
            return false;
        }

        let cb = self.ensure_recording();
        let quirks = self.shared.dev.quirks();
        let pc = self.pending_clear;
        self.pending_clear = PendingClear::default();

        let (rt_info, rt_w, rt_h) = if has_rt {
            let (rt_fresh, rt_local_read) = self
                .surf_pool
                .get_surf(self.rt_id)
                .map_or((false, false), |s| (s.layout == vk::ImageLayout::UNDEFINED, s.local_read));
            let cfresh = rt_fresh && !pc.color;
            let rt_transition_to = if rt_local_read {
                vk::ImageLayout::RENDERING_LOCAL_READ_KHR
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            // SAFETY: Recording outside a render pass.
            unsafe {
                self.surf_pool.transition_surf(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    self.rt_id,
                    rt_transition_to,
                );
            }
            let _ = self.surf_pool.mark_written(self.rt_id);
            let (view, layout, w, h) = match self.surf_pool.get_surf(self.rt_id) {
                Some(s) => (s.view, s.layout, s.scaled_w, s.scaled_h),
                None => (vk::ImageView::null(), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, 0, 0),
            };
            let load_op = if pc.color || cfresh {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            };
            let clear_val = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: if cfresh { [0.0, 0.0, 0.0, 0.0] } else { pc.rgba },
                },
            };
            (
                Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(layout)
                        .load_op(load_op)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(clear_val),
                ),
                w,
                h,
            )
        } else {
            (None, 0, 0)
        };

        let mut in_pass_clear = vk::ImageAspectFlags::empty();
        let mut clear_z = pc.z;
        let mut clear_s = pc.s;

        let (depth_info, stencil_info, ds_w, ds_h) = if has_ds {
            let (ds_fresh, ds_local_read, has_stencil) =
                self.surf_pool.get_surf(self.ds_id).map_or((false, false, false), |s| {
                    (
                        s.layout == vk::ImageLayout::UNDEFINED,
                        s.local_read,
                        s.aspect.contains(vk::ImageAspectFlags::STENCIL),
                    )
                });
            let title_ds_clear = pc.depth || pc.stencil;
            if ds_fresh {
                if !pc.depth {
                    clear_z = 1.0;
                }
                if !pc.stencil {
                    clear_s = 0;
                }
            }
            let eff_depth = pc.depth || ds_fresh;
            let eff_stencil = pc.stencil || (ds_fresh && has_stencil);
            let ds_transition_to = if ds_local_read {
                vk::ImageLayout::RENDERING_LOCAL_READ_KHR
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            // SAFETY: Recording outside a render pass.
            unsafe {
                self.surf_pool.transition_surf(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    self.ds_id,
                    ds_transition_to,
                );
            }
            let (view, img, aspect, layout, w, h) = match self.surf_pool.get_surf(self.ds_id) {
                Some(s) => (s.view, s.image, s.aspect, s.layout, s.scaled_w, s.scaled_h),
                None => (
                    vk::ImageView::null(),
                    vk::Image::null(),
                    vk::ImageAspectFlags::empty(),
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    0,
                    0,
                ),
            };
            if eff_depth && lrz_off && quirks.contains(GpuQuirks::LRZ_CLEAR) {
                let za = vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(layout)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue { depth: clear_z, stencil: 0 },
                    });
                let zi = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: 1, height: 1 },
                    })
                    .layer_count(1)
                    .depth_attachment(&za);
                // SAFETY: Recording outside an active render pass on valid depth attachment.
                unsafe {
                    if self.shared.compat.begin_rendering(&self.shared.dev, cb, &zi).is_ok() {
                        self.shared.compat.end_rendering(&self.shared.dev, cb);
                        cmd_transition_image(
                            &self.shared.dev,
                            &self.shared.compat,
                            cb,
                            img,
                            aspect,
                            layout,
                            layout,
                        );
                    }
                }
            }
            if title_ds_clear {
                let _ = self.surf_pool.mark_written(self.ds_id);
            }
            let mut d_load =
                if eff_depth { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD };
            let mut s_load =
                if eff_stencil { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD };
            if has_stencil && d_load != s_load && quirks.contains(GpuQuirks::DS_SAME_LOAD) {
                in_pass_clear = if d_load == vk::AttachmentLoadOp::CLEAR {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::STENCIL
                };
                d_load = vk::AttachmentLoadOp::LOAD;
                s_load = vk::AttachmentLoadOp::LOAD;
            }
            let clear_val = vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue { depth: clear_z, stencil: clear_s },
            };
            let d_att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(layout)
                .load_op(d_load)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_val);
            let s_att = if has_stencil {
                Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(layout)
                        .load_op(s_load)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(clear_val),
                )
            } else {
                None
            };
            (Some(d_att), s_att, w, h)
        } else {
            (None, None, 0, 0)
        };

        let area_w = match (rt_w > 0, ds_w > 0) {
            (true, true) => rt_w.min(ds_w),
            (true, false) => rt_w,
            (false, true) => ds_w,
            (false, false) => 1,
        }
        .max(1);
        let area_h = match (rt_h > 0, ds_h > 0) {
            (true, true) => rt_h.min(ds_h),
            (true, false) => rt_h,
            (false, true) => ds_h,
            (false, false) => 1,
        }
        .max(1);

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: area_w, height: area_h },
        };
        let color_slice = rt_info.as_slice();
        let mut ri = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(color_slice);
        if let Some(ref d_att) = depth_info {
            ri = ri.depth_attachment(d_att);
        }
        if let Some(ref s_att) = stencil_info {
            ri = ri.stencil_attachment(s_att);
        }

        // SAFETY: `cb` is recording outside a render pass and attachments are
        // transitioned to their expected layouts.
        if unsafe { self.shared.compat.begin_rendering(&self.shared.dev, cb, &ri) }.is_err() {
            return false;
        }
        if quirks.contains(GpuQuirks::DEPTH_AFTER_PASS) {
            self.draw_engine.depth_lost();
        }
        if has_ds {
            let depth_cleared =
                depth_info.as_ref().is_some_and(|d| d.load_op == vk::AttachmentLoadOp::CLEAR);
            if depth_cleared {
                if let Some(ds) = self.surf_pool.get_surf_mut(self.ds_id) {
                    ds.lrz_old = area_w < ds.scaled_w || area_h < ds.scaled_h;
                }
            } else if quirks.contains(GpuQuirks::LRZ_OLD)
                && self.surf_pool.get_surf(self.ds_id).is_some_and(|ds| ds.lrz_old)
            {
                self.lrz_off_draw(cb);
            }
        }
        if !in_pass_clear.is_empty() {
            let za = vk::ClearAttachment {
                aspect_mask: in_pass_clear,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: clear_z, stencil: clear_s },
                },
            };
            let zr = vk::ClearRect { rect: render_area, base_array_layer: 0, layer_count: 1 };
            // SAFETY: Render pass is open with matching depth-stencil attachment.
            unsafe {
                self.shared.dev.device().cmd_clear_attachments(cb, &[za], &[zr]);
            }
            self.draw_engine.set0_lost();
            if has_ds
                && in_pass_clear.contains(vk::ImageAspectFlags::DEPTH)
                && let Some(ds) = self.surf_pool.get_surf_mut(self.ds_id)
            {
                ds.lrz_old = true;
            }
        }
        self.pass_open = true;
        self.zeq_wgen = 0;
        self.stats.passes += 1;
        true
    }

    fn lrz_off_draw(&mut self, cb: vk::CommandBuffer) {
        let Some((ds_fmt, has_stencil, ds_w, ds_h)) =
            self.surf_pool.get_surf(self.ds_id).map(|ds| {
                (
                    ds.vk_fmt,
                    ds.aspect.contains(vk::ImageAspectFlags::STENCIL),
                    ds.scaled_w.max(1),
                    ds.scaled_h.max(1),
                )
            })
        else {
            return;
        };
        let rt_fmt =
            self.surf_pool.get_surf(self.rt_id).map_or(vk::Format::UNDEFINED, |rt| rt.vk_fmt);
        let pipe = self.masked_clear.get_or_create(
            &self.shared.dev,
            &self.shared.compat,
            self.shared.compiler.as_ref(),
            (rt_fmt, ds_fmt, has_stencil, 0, true),
        );
        if pipe == vk::Pipeline::null() {
            return;
        }
        let d = self.shared.dev.device();
        let black = [0u8; 16];
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: ds_w as f32,
            height: ds_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let none = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: 0, height: 0 },
        }];
        // SAFETY: Render pass is open on `cb` with matching attachments.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_push_constants(
                cb,
                self.masked_clear.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &black,
            );
            d.cmd_set_viewport(cb, 0, &vp);
            d.cmd_set_scissor(cb, 0, &none);
            d.cmd_draw(cb, 3, 1, 0, 0);
        }
        self.draw_engine.state_lost();
    }

    fn submit_current(&mut self, explicit_value: u64) -> u64 {
        let val = self.shared.timeline.next_signal(explicit_value);
        self.submit_current_with_value(val)
    }

    fn submit_current_with_value(&mut self, val: u64) -> u64 {
        if self.pend_count > 0 && self.pend_value <= val {
            self.pend_count = 0;
            self.pend_value = 0;
            self.shared.pend_urgent.store(false, Ordering::Relaxed);
        }
        self.close_pass();
        let slot = self.cur_slot;

        if !self.frames[slot].recording {
            if !self.shared.timeline.is_fence_fallback() {
                let sig_info = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.shared.timeline.semaphore())
                    .value(val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                let submit = vk::SubmitInfo2::default().signal_semaphore_infos(&sig_info);
                let res = {
                    let _q_guard = self.shared.dev.lock_queue();
                    // SAFETY: Empty signal-only submit on the graphics queue.
                    unsafe {
                        self.shared.compat.queue_submit2(
                            &self.shared.dev,
                            self.shared.dev.queue(),
                            &[submit],
                            vk::Fence::null(),
                        )
                    }
                };
                if res.is_ok() {
                    self.surf_pool.stamp_parked(val);
                    self.vis_stamp(val);
                    self.draw_engine.stamp_retired_slots(val);
                    self.retire.stamp_parked(val);
                    self.shared.timeline.note_submitted(val);
                    self.stats.submits += 1;
                    return val;
                }
            }
            let prev_sub = self.shared.timeline.submitted();
            if prev_sub > 0 && self.shared.timeline.completed() < prev_sub {
                let _ = self.shared.timeline.wait(Some(&self.shared.dev), prev_sub, 2_000_000_000);
            }
            self.surf_pool.stamp_parked(val);
            self.vis_stamp(val);
            self.draw_engine.stamp_retired_slots(val);
            self.retire.stamp_parked(val);
            self.shared.timeline.publish_host(&self.shared.dev, val);
            self.stats.submits += 1;
            return val;
        }

        let cb = self.frames[slot].cb;
        // SAFETY: `cb` is recording and not inside a render pass.
        unsafe {
            if let Err(e) = self.shared.dev.device().end_command_buffer(cb) {
                let _ = self.shared.dev.vk_check(e, "end_command_buffer");
            }
        }
        self.frames[slot].recording = false;
        self.frames[slot].value = val;
        self.surf_pool.rec_end();
        self.surf_pool.stamp_parked(val);
        self.vis_stamp(val);
        self.draw_engine.stamp_retired_slots(val);
        self.retire.stamp_parked(val);

        let cb_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let sig_arr = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.shared.timeline.semaphore())
            .value(val)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let sig_info: &[vk::SemaphoreSubmitInfo] =
            if !self.shared.timeline.is_fence_fallback() { &sig_arr } else { &[] };
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cb_info)
            .signal_semaphore_infos(sig_info);

        let fence = if self.shared.timeline.is_fence_fallback() {
            let f = self.frames[slot].fence;
            // SAFETY: Fence is not in use because slot waited before begin.
            unsafe {
                let _ = self.shared.dev.device().reset_fences(&[f]);
            }
            f
        } else {
            vk::Fence::null()
        };

        {
            let _q_guard = self.shared.dev.lock_queue();
            // SAFETY: Queue lock held; command buffer finalized; fence/semaphore
            // valid for the duration of the submission.
            let res = unsafe {
                self.shared.compat.queue_submit2(
                    &self.shared.dev,
                    self.shared.dev.queue(),
                    &[submit],
                    fence,
                )
            };
            if let Err(e) = res {
                let _ = self.shared.dev.vk_check(e, "queue_submit2");
                self.shared.timeline.lose();
            }
        }

        if self.shared.timeline.is_fence_fallback() {
            self.shared.timeline.note_submitted_fence(val, fence);
        } else {
            self.shared.timeline.note_submitted(val);
        }

        self.submit_seq += 1;
        self.stats.submits += 1;
        self.cur_slot = (self.cur_slot + 1) % FRAMES_IN_FLIGHT;
        val
    }

    fn flush_idle(&mut self) {
        self.close_pass();
        let d = self.shared.dev.device();
        let slot = self.cur_slot;
        if self.frames[slot].recording {
            let cb = self.frames[slot].cb;
            // SAFETY: `cb` is recording outside an active render pass.
            unsafe {
                if let Err(e) = d.end_command_buffer(cb) {
                    let _ = self.shared.dev.vk_check(e, "end_command_buffer (flush)");
                }
            }
            let cb_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let submit = vk::SubmitInfo2::default().command_buffer_infos(&cb_info);
            {
                let _q_guard = self.shared.dev.lock_queue();
                // SAFETY: Queue lock held; CB finalized; no timeline semaphore signaled.
                let res = unsafe {
                    self.shared.compat.queue_submit2(
                        &self.shared.dev,
                        self.shared.dev.queue(),
                        &[submit],
                        vk::Fence::null(),
                    )
                };
                if let Err(e) = res {
                    let _ = self.shared.dev.vk_check(e, "queue_submit2 (flush)");
                    self.shared.timeline.lose();
                }
            }
            self.frames[slot].value = 0;
            self.frames[slot].recording = false;
            self.cur_slot = (self.cur_slot + 1) % FRAMES_IN_FLIGHT;
            self.surf_pool.rec_end();
        }
        {
            let _q_guard = self.shared.dev.lock_queue();
            // SAFETY: Queue lock held; drains both render and present submissions.
            let res = unsafe { d.queue_wait_idle(self.shared.dev.queue()) };
            if let Err(e) = res {
                let _ = self.shared.dev.vk_check(e, "queue_wait_idle");
            }
        }
        let completed = self.shared.timeline.completed().max(self.shared.timeline.submitted());
        self.surf_pool.stamp_parked(completed);
        self.vis_stamp(completed);
        self.draw_engine.stamp_retired_slots(completed);
        self.retire.stamp_parked(completed);
        // SAFETY: `queue_wait_idle` finished every submission on the queue.
        unsafe {
            self.surf_pool.reap(&self.shared.dev, completed);
            let _ = self.retire.reap(completed, self.shared.dev.device());
        }
        self.draw_engine.reap_slots(completed);
    }

    fn poll_completions(&mut self) {
        let completed = match self.shared.timeline.query_completed(&self.shared.dev) {
            Ok(v) => v,
            Err(_) => self.shared.timeline.completed(),
        };
        self.shared.display.on_complete(completed, self.now_ns());

        self.vis_reap(completed);

        let now_ns = self.now_ns() as i64;
        // SAFETY: All resources retired at `<= completed` are no longer in use
        // by the GPU.
        unsafe {
            if self.draw_engine.tex_slots_low() {
                self.surf_pool.reap(&self.shared.dev, completed);
            } else {
                self.surf_pool.reap_gradual(&self.shared.dev, completed, now_ns);
            }
            let _ = self.retire.reap(completed, self.shared.dev.device());
        }
        self.draw_engine.reap_slots(completed);

        let swap_count = self.shared.swap_count.load(Ordering::Relaxed);
        self.draw_engine.drain_async(&self.pipe_async, &self.shared.pcache, swap_count);
        self.draw_engine.set_vis_open(self.vis.active);
    }

    fn vis_rec_begin(&mut self, cb: vk::CommandBuffer) {
        self.vis.blk_first = self.vis.next;
        self.vis.blk_n = 0;
        if self.vis.pool == vk::QueryPool::null() {
            return;
        }
        let completed = self.shared.timeline.completed();
        self.vis_reap(completed);
        let mut n = 0u32;
        while n < VIS_BLOCK {
            let idx = (self.vis.next.wrapping_add(n) % VIS_SLOTS) as usize;
            let last = self.vis.slot_after[idx];
            if last == RETIRE_PARKED || last > self.vis.reaped {
                break;
            }
            n += 1;
        }
        if n == 0 {
            return;
        }
        let first = self.vis.next % VIS_SLOTS;
        let a = n.min(VIS_SLOTS - first);
        // SAFETY: Recording outside any render pass on valid query pool.
        unsafe {
            self.shared.dev.device().cmd_reset_query_pool(cb, self.vis.pool, first, a);
            if n > a {
                self.shared.dev.device().cmd_reset_query_pool(cb, self.vis.pool, 0, n - a);
            }
        }
        self.vis.blk_n = n;
    }

    fn vis_draw(&mut self, cb: vk::CommandBuffer) {
        if !self.vis.active
            || self.vis.in_pass >= 0
            || self.vis.nparts >= VIS_MAX_PARTS
            || self.vis.pool == vk::QueryPool::null()
        {
            return;
        }
        let slot = self.vis.next % VIS_SLOTS;
        let last = self.vis.slot_after[slot as usize];
        let qflags = if self.shared.dev.caps().occl_precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        if self.vis.next.wrapping_sub(self.vis.blk_first) < self.vis.blk_n {
            self.vis.next = self.vis.next.wrapping_add(1);
            self.vis.slot_after[slot as usize] = RETIRE_PARKED;
            // SAFETY: Slot was reset at recording start; recording inside render pass.
            unsafe {
                self.shared.dev.device().cmd_begin_query(cb, self.vis.pool, slot, qflags);
            }
            self.vis.in_pass = slot as i32;
            return;
        }
        if last == RETIRE_PARKED {
            return;
        }
        if last != 0 {
            if last > self.shared.timeline.completed() {
                let _ = self.shared.timeline.wait(Some(&self.shared.dev), last, 5_000_000_000);
            }
            if last > self.vis.reaped {
                let done = self.shared.timeline.completed();
                self.vis_reap(done);
            }
        }
        self.vis.next = self.vis.next.wrapping_add(1);
        self.vis.slot_after[slot as usize] = RETIRE_PARKED;
        // SAFETY: `host_query_reset` is enabled whenever `self.vis.pool != null`
        // and previous submission for `slot` has completed and been reaped.
        unsafe {
            self.shared.dev.device().reset_query_pool(self.vis.pool, slot, 1);
            self.shared.dev.device().cmd_begin_query(cb, self.vis.pool, slot, qflags);
        }
        self.vis.in_pass = slot as i32;
    }

    fn vis_pass_end(&mut self, cb: vk::CommandBuffer) {
        if self.vis.in_pass >= 0 {
            let slot = self.vis.in_pass as u32;
            // SAFETY: Matching `cmd_begin_query` was recorded on `slot`.
            unsafe {
                self.shared.dev.device().cmd_end_query(cb, self.vis.pool, slot);
            }
            if self.vis.nparts < VIS_MAX_PARTS {
                self.vis.parts[self.vis.nparts] = slot;
                self.vis.nparts += 1;
            }
            self.vis.in_pass = -1;
        }
    }

    fn vis_stamp(&mut self, value: u64) {
        if !self.vis.slot_after.is_empty() {
            while self.vis.rec_first != self.vis.next {
                let idx = (self.vis.rec_first % VIS_SLOTS) as usize;
                self.vis.slot_after[idx] = value;
                self.vis.rec_first = self.vis.rec_first.wrapping_add(1);
            }
        }
        for p in &mut self.vis.pend {
            if p.after == RETIRE_PARKED {
                p.after = value;
            }
        }
    }

    fn vis_reap(&mut self, completed: u64) {
        let mut keep = 0usize;
        let total = self.vis.pend.len();
        for i in 0..total {
            let p = self.vis.pend[i];
            if p.after == RETIRE_PARKED || p.after > completed {
                self.vis.pend[keep] = p;
                keep += 1;
                continue;
            }
            let mut sum = 0u64;
            if self.vis.pool != vk::QueryPool::null() {
                for &part in p.parts.iter().take(p.nparts) {
                    let mut n = [0u64; 1];
                    // SAFETY: Query slot's submission completed (`p.after <= completed`).
                    let mut res = unsafe {
                        self.shared.dev.device().get_query_pool_results(
                            self.vis.pool,
                            part,
                            &mut n,
                            vk::QueryResultFlags::TYPE_64,
                        )
                    };
                    if res == Err(vk::Result::NOT_READY) {
                        n[0] = 0;
                        // SAFETY: Submission already completed; wait briefly for
                        // drivers (such as MoltenVK) whose query results settle
                        // slightly after timeline completion.
                        res = unsafe {
                            self.shared.dev.device().get_query_pool_results(
                                self.vis.pool,
                                part,
                                &mut n,
                                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                            )
                        };
                    }
                    if res.is_ok() {
                        sum = sum.saturating_add(n[0]);
                    }
                }
            }
            let div = u64::from(p.div.max(1));
            let count = (sum / div).min(u64::from(u32::MAX)) as u32;
            let _ = (p.index, p.expect);
            self.write_vis_report(p.report, count);
        }
        self.vis.pend.truncate(keep);
        self.shared.vis_pend_count.store(self.vis.pend.len() as u32, Ordering::Release);
        self.vis.reaped = self.vis.reaped.max(completed);
    }

    fn write_vis_report(&self, report_pa: u32, passed: u32) {
        if report_pa == 0 {
            return;
        }
        let mut head = [0u8; 12];
        head[0..8].copy_from_slice(&HLE_VIS_TIMESTAMP.to_le_bytes());
        head[8..12].copy_from_slice(&passed.to_le_bytes());
        if self.shared.guest_ram.write_bytes(report_pa, &head) {
            std::sync::atomic::fence(Ordering::Release);
            let _ = self.shared.guest_ram.write_u32(report_pa.wrapping_add(12), 0);
            if let Some(ref cb) = self.shared.on_vis_report {
                cb(report_pa);
            }
        }
    }

    fn settle_pending_zwrite(&mut self) {
        let Some(zw) = self.pending_zwrite.take() else {
            return;
        };
        let (src_gen, dst_gen) = (
            self.surf_pool.get_surf(zw.src).map_or(0, |s| s.written_gen),
            self.surf_pool.get_surf(zw.dst).map_or(0, |d| d.written_gen),
        );
        if src_gen <= dst_gen {
            return;
        }
        self.close_pass();
        if self.surf_pool.ensure_surf(&self.shared.dev, zw.src, &mut self.retire).is_err()
            || self.surf_pool.ensure_surf(&self.shared.dev, zw.dst, &mut self.retire).is_err()
        {
            return;
        }
        let src_ok = self.surf_pool.get_surf(zw.src).is_some_and(|s| {
            s.layout != vk::ImageLayout::UNDEFINED
                && s.aspect.contains(vk::ImageAspectFlags::COLOR)
                && s.texel_bytes == 4
        });
        let dst_ok = self
            .surf_pool
            .get_surf(zw.dst)
            .is_some_and(|d| d.aspect.contains(vk::ImageAspectFlags::DEPTH));
        if !src_ok || !dst_ok {
            return;
        }
        let cb = self.ensure_recording();
        let env = ZReadEnv {
            dev: &self.shared.dev,
            compat: &self.shared.compat,
            compiler: self.shared.compiler.as_ref(),
        };
        let req = ZWriteReq {
            slot: self.cur_slot,
            submit_seq: self.submit_seq,
            src_id: zw.src,
            dst_id: zw.dst,
            stencil_only: zw.stencil != 0,
        };
        // SAFETY: Recording outside a render pass on valid `cb`.
        unsafe {
            if self
                .zread_pass
                .record_zwrite(&env, cb, &mut self.surf_pool, &mut self.retire, req)
                .is_ok()
            {
                let _ = self.surf_pool.mark_written(zw.dst);
                if let Some(ds) = self.surf_pool.get_surf_mut(zw.dst) {
                    ds.lrz_old = true;
                }
            }
        }
        self.draw_engine.state_lost();
    }

    fn alloc_stage(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let slot_size = self.stage_buf.size() / (FRAMES_IN_FLIGHT as u64);
        let slot_base = (self.cur_slot as u64) * slot_size;
        let slot_end = slot_base + slot_size;
        let mask = align.max(1) - 1;
        let aligned = (self.stage_off + mask) & !mask;
        if aligned.checked_add(bytes).is_none_or(|end| end > slot_end) {
            return None;
        }
        self.stage_off = aligned + bytes;
        Some(aligned)
    }

    fn alloc_stage_or_flush(&mut self, bytes: u64, align: u64) -> Option<u64> {
        if let Some(off) = self.alloc_stage(bytes, align) {
            return Some(off);
        }
        let slot_size = self.stage_buf.size() / (FRAMES_IN_FLIGHT as u64);
        if bytes > slot_size {
            return None;
        }
        self.flush_idle();
        let _ = self.ensure_recording();
        self.alloc_stage(bytes, align)
    }

    fn alloc_land(&mut self, bytes: u64) -> Option<u64> {
        let land = self.land_buf.as_ref()?;
        let cap = land.size();
        let aligned = (self.land_off + 15) & !15;
        let off = if aligned + bytes <= cap {
            aligned
        } else if bytes <= cap {
            0
        } else {
            return None;
        };
        self.land_off = off + bytes;
        Some(off)
    }

    fn on_device_reset(&mut self, c: &HleCmdDevice, is_reset: bool) {
        let scale = u32::from(self.shared.render_scale.load(Ordering::Relaxed).clamp(1, 8));
        let scale_changed = scale != self.surf_pool.rscale();
        // A fresh `DeviceCreate` (`!is_reset`) follows `PbDraw::reset_runtime`,
        // which wipes both surfaces and textures and resets object IDs to 1
        // (live rescale or savestate load). Clear all stale pool objects and
        // descriptor mappings whenever the pool already holds prior state.
        let full_rebuild = !is_reset && (scale_changed || self.surf_pool.has_objects());
        if is_reset || scale_changed || full_rebuild {
            self.flush_idle();
        }
        if full_rebuild {
            // SAFETY: `flush_idle` drained the graphics queue and reaped retired work.
            unsafe {
                self.surf_pool.destroy_all(&self.shared.dev);
                self.draw_engine.reset_surface_descriptors(true);
            }
            self.rt_id = 0;
            self.ds_id = 0;
            self.pending_clear = PendingClear::default();
            self.pending_zwrite = None;
            self.surf_pool.set_rscale(scale);
        } else if scale_changed {
            // SAFETY: `flush_idle` drained the graphics queue and reaped retired work.
            unsafe {
                self.surf_pool.destroy_surfs_only(&self.shared.dev);
                self.draw_engine.reset_surface_descriptors(false);
            }
            self.rt_id = 0;
            self.ds_id = 0;
            self.pending_clear = PendingClear::default();
            self.pending_zwrite = None;
            self.surf_pool.set_rscale(scale);
        }
        let count = (c.nsurf as usize).min(c.surf.len());
        for s in &c.surf[..count] {
            self.on_obj_create(s);
        }
        self.disp_w = c.disp_w.max(1);
        self.disp_h = c.disp_h.max(1);
        self.present_id = c.present_id;
        self.draw_engine.state_lost();
    }

    fn on_obj_create(&mut self, s: &HleSurfDesc) {
        self.draw_engine.forget_texture(s.id);
        let tex_after = if self.frames[self.cur_slot].recording {
            RETIRE_PARKED
        } else {
            self.shared.timeline.submitted().saturating_add(1)
        };
        self.surf_pool.destroy_tex_after(s.id, tex_after);
        let prev_img = self.surf_pool.get_surf(s.id).map(|old| old.image);
        let desc = SurfDesc {
            id: s.id,
            xfmt: s.xfmt,
            w: s.w,
            h: s.h,
            pa: s.pa,
            pitch: s.pitch,
            role: s.role,
            parent: s.parent,
            levels: s.levels,
            faces: s.faces,
            level: s.level,
            face: s.face,
            native: s.native,
        };
        self.surf_pool.define_surf(
            &desc,
            self.shared.dev.caps(),
            self.shared.dev.props().limits.max_image_dimension2_d,
        );
        if prev_img.is_some() && self.surf_pool.get_surf(s.id).map(|cur| cur.image) != prev_img {
            self.draw_engine.forget_surface(s.id);
        }
    }

    fn on_obj_destroy(&mut self, id: u32, after: u64) {
        if id == self.rt_id || id == self.ds_id {
            self.close_pass();
            if id == self.rt_id {
                self.rt_id = 0;
            }
            if id == self.ds_id {
                self.ds_id = 0;
            }
        }
        let retire_val = if self.frames[self.cur_slot].recording { RETIRE_PARKED } else { after };
        self.surf_pool.destroy_surf_after(id, retire_val);
        self.surf_pool.destroy_tex_after(id, retire_val);
        self.draw_engine.forget_texture(id);
        self.draw_engine.forget_surface(id);
    }

    fn on_set_rt(&mut self, c: &HleCmdSetRt) {
        if c.rt == self.rt_id && c.ds == self.ds_id {
            return;
        }
        self.close_pass();
        self.rt_id = c.rt;
        self.ds_id = c.ds;
        self.pending_clear = PendingClear::default();
    }

    fn on_viewport(&mut self, c: &HleCmdViewport) {
        self.flush_batch();
        self.viewport = *c;
    }

    fn color_of(&self, argb: u32) -> [f32; 4] {
        let r = ((argb >> 16) & 0xFF) as f32 / 255.0;
        let g = ((argb >> 8) & 0xFF) as f32 / 255.0;
        let b = (argb & 0xFF) as f32 / 255.0;
        let a = ((argb >> 24) & 0xFF) as f32 / 255.0;
        let bgra = self
            .surf_pool
            .get_surf(self.rt_id)
            .is_some_and(|s| crate::vk::surf::surf_out_bgra(s.vk_fmt));
        if bgra { [b, g, r, a] } else { [r, g, b, a] }
    }

    fn clear_masked(&mut self, c: &HleCmdClear, flags: u32) -> bool {
        let Some((rt_fmt, rt_w, rt_h, rt_scale)) = self
            .surf_pool
            .get_surf(self.rt_id)
            .map(|s| (s.vk_fmt, s.scaled_w.max(1), s.scaled_h.max(1), s.scale.max(1)))
        else {
            return false;
        };
        let (ds_fmt, has_stencil, w, h) = self.surf_pool.get_surf(self.ds_id).map_or(
            (vk::Format::UNDEFINED, false, rt_w, rt_h),
            |ds| {
                (
                    ds.vk_fmt,
                    ds.aspect.contains(vk::ImageAspectFlags::STENCIL),
                    rt_w.min(ds.scaled_w.max(1)),
                    rt_h.min(ds.scaled_h.max(1)),
                )
            },
        );
        let bgra = crate::vk::surf::surf_out_bgra(rt_fmt);
        let mut mask = 0u8;
        if (flags & 0x10) != 0 {
            mask |= if bgra {
                vk::ColorComponentFlags::B.as_raw() as u8
            } else {
                vk::ColorComponentFlags::R.as_raw() as u8
            };
        }
        if (flags & 0x20) != 0 {
            mask |= vk::ColorComponentFlags::G.as_raw() as u8;
        }
        if (flags & 0x40) != 0 {
            mask |= if bgra {
                vk::ColorComponentFlags::R.as_raw() as u8
            } else {
                vk::ColorComponentFlags::B.as_raw() as u8
            };
        }
        if (flags & 0x80) != 0 {
            mask |= vk::ColorComponentFlags::A.as_raw() as u8;
        }
        let pipe = self.masked_clear.get_or_create(
            &self.shared.dev,
            &self.shared.compat,
            self.shared.compiler.as_ref(),
            (rt_fmt, ds_fmt, has_stencil, mask, false),
        );
        if pipe == vk::Pipeline::null() {
            return false;
        }
        self.flush_batch();
        let cb = self.frames[self.cur_slot].cb;
        let d = self.shared.dev.device();
        let rgba = self.color_of(c.color);
        let mut pc = [0u8; 16];
        for (i, &f) in rgba.iter().enumerate() {
            pc[i * 4..i * 4 + 4].copy_from_slice(&f.to_ne_bytes());
        }
        // SAFETY: Render pass is open on `cb` and `pipe`/`layout` belong to `self.shared.dev`.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            self.draw_engine.state_lost();
            d.cmd_push_constants(
                cb,
                self.masked_clear.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &pc,
            );
            d.cmd_set_viewport(
                cb,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: w as f32,
                    height: h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            let n = c.nrects.max(1).min(c.rect.len() as u32) as usize;
            for i in 0..n {
                let sc = if c.nrects != 0 {
                    let r = c.rect[i];
                    let x1 = (r.x1.max(0) as u32).saturating_mul(rt_scale).min(w);
                    let y1 = (r.y1.max(0) as u32).saturating_mul(rt_scale).min(h);
                    let x2 = (r.x2.max(0) as u32).saturating_mul(rt_scale).min(w);
                    let y2 = (r.y2.max(0) as u32).saturating_mul(rt_scale).min(h);
                    if x2 <= x1 || y2 <= y1 {
                        continue;
                    }
                    vk::Rect2D {
                        offset: vk::Offset2D { x: x1 as i32, y: y1 as i32 },
                        extent: vk::Extent2D { width: x2 - x1, height: y2 - y1 },
                    }
                } else {
                    vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    }
                };
                d.cmd_set_scissor(cb, 0, &[sc]);
                d.cmd_draw(cb, 3, 1, 0, 0);
            }
        }
        true
    }

    fn on_clear(&mut self, c: &HleCmdClear) {
        let mut flags = c.flags;
        if self.rt_id == 0 || self.surf_pool.get_surf(self.rt_id).is_none() {
            flags &= !D3DCLEAR_TARGET;
        }
        match self.surf_pool.get_surf(self.ds_id) {
            None => {
                flags &= !(D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL);
            }
            Some(ds) if !ds.aspect.contains(vk::ImageAspectFlags::STENCIL) => {
                flags &= !D3DCLEAR_STENCIL;
            }
            Some(_) => {}
        }
        if flags == 0 {
            return;
        }
        if (flags & D3DCLEAR_TARGET) != 0 && (flags & D3DCLEAR_TARGET) != D3DCLEAR_TARGET {
            let rest = flags & !D3DCLEAR_TARGET;
            if !self.pass_open && !self.open_pass(true) {
                return;
            }
            if self.clear_masked(c, flags) {
                if rest == 0 {
                    self.stats.clears += 1;
                    return;
                }
                flags = rest;
            }
        }
        self.stats.clears += 1;
        let want_color = (flags & D3DCLEAR_TARGET) != 0;
        let want_depth = (flags & D3DCLEAR_ZBUFFER) != 0;
        let want_stencil = (flags & D3DCLEAR_STENCIL) != 0;
        if !want_color && !want_depth && !want_stencil {
            return;
        }

        let rgba = self.color_of(c.color);
        let z = c.z.clamp(0.0, 1.0);
        let st = c.stencil & 0xFF;

        if !self.pass_open && c.nrects == 0 {
            if want_color {
                self.pending_clear.color = true;
                self.pending_clear.rgba = rgba;
            }
            if want_depth {
                self.pending_clear.depth = true;
                self.pending_clear.z = z;
            }
            if want_stencil {
                self.pending_clear.stencil = true;
                self.pending_clear.s = st;
            }
            return;
        }

        if !self.open_pass(true) {
            return;
        }
        self.flush_batch();
        let cb = self.frames[self.cur_slot].cb;
        let (scale, target_w, target_h) = self
            .surf_pool
            .get_surf(self.rt_id)
            .or_else(|| self.surf_pool.get_surf(self.ds_id))
            .map_or((1u32, 1u32, 1u32), |s| (s.scale.max(1), s.scaled_w.max(1), s.scaled_h.max(1)));

        let mut atts = Vec::with_capacity(2);
        if want_color {
            atts.push(vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: rgba } },
            });
        }
        let mut ds_aspect = vk::ImageAspectFlags::empty();
        if want_depth {
            ds_aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if want_stencil {
            ds_aspect |= vk::ImageAspectFlags::STENCIL;
        }
        if !ds_aspect.is_empty() {
            atts.push(vk::ClearAttachment {
                aspect_mask: ds_aspect,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: z, stencil: st },
                },
            });
        }
        if atts.is_empty() {
            return;
        }

        let mut rects = Vec::new();
        if c.nrects == 0 {
            rects.push(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width: target_w, height: target_h },
                },
                base_array_layer: 0,
                layer_count: 1,
            });
        } else {
            let n = (c.nrects as usize).min(c.rect.len());
            for r in &c.rect[..n] {
                let x1 = (r.x1.max(0) as u32).saturating_mul(scale).min(target_w);
                let y1 = (r.y1.max(0) as u32).saturating_mul(scale).min(target_h);
                let x2 = (r.x2.max(0) as u32).saturating_mul(scale).min(target_w);
                let y2 = (r.y2.max(0) as u32).saturating_mul(scale).min(target_h);
                if x2 > x1 && y2 > y1 {
                    rects.push(vk::ClearRect {
                        rect: vk::Rect2D {
                            offset: vk::Offset2D { x: x1 as i32, y: y1 as i32 },
                            extent: vk::Extent2D { width: x2 - x1, height: y2 - y1 },
                        },
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                }
            }
        }
        if !rects.is_empty() {
            // SAFETY: Render pass is open on `cb` and attachments match bound targets.
            unsafe {
                self.shared.dev.device().cmd_clear_attachments(cb, &atts, &rects);
            }
            self.draw_engine.set0_lost();
            if self.ds_id != 0 && (want_depth || want_stencil) {
                let _ = self.surf_pool.mark_written(self.ds_id);
                if want_depth && let Some(ds) = self.surf_pool.get_surf_mut(self.ds_id) {
                    ds.lrz_old = true;
                }
            }
        }
    }

    fn on_copy(&mut self, c: &HleCmdCopy) {
        self.stats.copies += 1;
        self.close_pass();
        if self.surf_pool.ensure_surf(&self.shared.dev, c.src, &mut self.retire).is_err()
            || self.surf_pool.ensure_surf(&self.shared.dev, c.dst, &mut self.retire).is_err()
        {
            return;
        }
        if c.resolve == HLE_COPY_BYTES {
            let bytes = self.surf_pool.get_surf(c.src).map_or(0u64, |s| {
                u64::from(s.scaled_w) * u64::from(s.scaled_h) * u64::from(s.texel_bytes)
            });
            if let Some(off) = self.alloc_stage_or_flush(bytes.max(16), 16) {
                let cb = self.ensure_recording();
                let buf = self.stage_buf.buffer();
                // SAFETY: `cb` is recording outside a render pass and staging
                // holds at least `bytes` at `off`.
                unsafe {
                    let _ = self.surf_pool.cmd_byte_copy(
                        &self.shared.dev,
                        &self.shared.compat,
                        cb,
                        c.src,
                        c.dst,
                        (buf, off),
                    );
                }
            }
        } else if c.mix != 0 {
            let regions = self.surf_pool.copy_mix_regions(c);
            if !regions.is_empty() {
                let cb = self.ensure_recording();
                let req = MixPassReq {
                    slot: self.cur_slot,
                    submit_seq: self.submit_seq,
                    src_id: c.src,
                    dst_id: c.dst,
                    regions: &regions,
                    mix: c.mix,
                };
                // SAFETY: `cb` is recording outside a render pass.
                let ok = unsafe {
                    self.gamma_pass
                        .record_mix(
                            &self.shared.dev,
                            &self.shared.compat,
                            self.shared.compiler.as_ref(),
                            cb,
                            &mut self.surf_pool,
                            req,
                        )
                        .is_ok()
                };
                if ok {
                    let _ = self.surf_pool.mark_written(c.dst);
                    self.draw_engine.state_lost();
                }
            }
        } else {
            let cb = self.ensure_recording();
            // SAFETY: `cb` is recording outside a render pass.
            unsafe {
                let _ = self.surf_pool.cmd_copy_surf(&self.shared.dev, &self.shared.compat, cb, c);
            }
        }
        if let Some(dst) = self.surf_pool.get_surf_mut(c.dst) {
            dst.lrz_old = true;
        }
    }

    fn on_upload(&mut self, c: &HleCmdUpload) {
        self.close_pass();
        let pre_ok = self.surf_pool.get_surf(c.dst).is_some_and(|d| d.desc.parent == 0);
        if !pre_ok {
            return;
        }
        if self.surf_pool.ensure_surf(&self.shared.dev, c.dst, &mut self.retire).is_err() {
            return;
        }
        let (dst_img, dst_sw, dst_sh, dst_fmt, texel_bytes, dst_aspect, dst_scale) = match self
            .surf_pool
            .get_surf(c.dst)
        {
            Some(s) => {
                (s.image, s.scaled_w, s.scaled_h, s.vk_fmt, s.texel_bytes, s.aspect, s.scale.max(1))
            }
            None => return,
        };
        if dst_img == vk::Image::null()
            || !dst_aspect.contains(vk::ImageAspectFlags::COLOR)
            || texel_bytes == 0
            || c.pitch == 0
            || !c.pitch.is_multiple_of(texel_bytes)
        {
            return;
        }
        let k = dst_scale as i32;
        let dst_gw = (dst_sw / dst_scale) as i32;
        let dst_gh = (dst_sh / dst_scale) as i32;
        let row_texels = c.pitch / texel_bytes;
        let nrects = (c.nrects as usize).min(c.rect.len());
        let mut uploaded = 0u32;

        for i in 0..nrects {
            let r = c.rect[i];
            let dx = c.x[i];
            let dy = c.y[i];
            let w = (r.x2 - r.x1).min(dst_gw - dx);
            let h = (r.y2 - r.y1).min(dst_gh - dy);
            if r.x1 < 0 || r.y1 < 0 || dx < 0 || dy < 0 || w <= 0 || h <= 0 {
                continue;
            }
            let wu = w as u32;
            let hu = h as u32;
            let scratch_img =
                self.surf_pool.scratch_image(&self.shared.dev, dst_fmt, wu, hu, &mut self.retire);
            if scratch_img == vk::Image::null() {
                break;
            }
            let at =
                c.pa.wrapping_add((r.y1 as u32).wrapping_mul(c.pitch))
                    .wrapping_add((r.x1 as u32).wrapping_mul(texel_bytes));
            let span =
                u64::from(hu - 1) * u64::from(c.pitch) + u64::from(wu) * u64::from(texel_bytes);

            let (src_buf, src_off) = if c.arena == 0
                && let Some(ref gram_vk) = self.shared.guest_ram_vk
                && u64::from(at) + span <= gram_vk.size()
            {
                (gram_vk.buffer(), u64::from(at))
            } else if c.arena != 0
                && let Some(arena_buf) = self.arena.vk_buffer()
            {
                let arena_off = u64::from((c.arena - 1).wrapping_add(at.wrapping_sub(c.lo)));
                if arena_off + span > self.arena.len() as u64 {
                    continue;
                }
                self.arena.flush(arena_off, span);
                (arena_buf, arena_off)
            } else {
                let Some(stage_off) = self.alloc_stage_or_flush(span, 16) else {
                    break;
                };
                let span_u32 = span.min(u64::from(u32::MAX)) as u32;
                let ok = if c.arena != 0 {
                    let arena_off = (c.arena - 1).wrapping_add(at.wrapping_sub(c.lo));
                    // SAFETY: Producer keeps staged arena bytes live until completion.
                    if let Some(src) = unsafe { self.arena.read_slice(arena_off, span_u32) } {
                        // SAFETY: `stage_off..stage_off+span` lies within `stage_buf`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                self.stage_buf.as_mut_ptr().add(stage_off as usize),
                                src.len(),
                            );
                        }
                        self.stage_buf.flush(stage_off, span);
                        true
                    } else {
                        false
                    }
                } else {
                    // SAFETY: Guest physical RAM remains mapped across `VkBack`'s lifetime.
                    if let Some(src) = unsafe { self.shared.guest_ram.slice(at, span_u32) } {
                        // SAFETY: `stage_off..stage_off+span` lies within `stage_buf`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                self.stage_buf.as_mut_ptr().add(stage_off as usize),
                                src.len(),
                            );
                        }
                        self.stage_buf.flush(stage_off, span);
                        true
                    } else {
                        false
                    }
                };
                if !ok {
                    continue;
                }
                (self.stage_buf.buffer(), stage_off)
            };

            let cb = self.ensure_recording();
            // SAFETY: Recording outside a render pass on valid images and buffer.
            unsafe {
                cmd_transition_image(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    scratch_img,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                let bc = vk::BufferImageCopy {
                    buffer_offset: src_off,
                    buffer_row_length: row_texels,
                    buffer_image_height: hu,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::Extent3D { width: wu, height: hu, depth: 1 },
                };
                self.shared.dev.device().cmd_copy_buffer_to_image(
                    cb,
                    src_buf,
                    scratch_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[bc],
                );
                cmd_transition_image(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    scratch_img,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                self.surf_pool.transition_surf(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    c.dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                let dst_layout = self
                    .surf_pool
                    .get_surf(c.dst)
                    .map_or(vk::ImageLayout::TRANSFER_DST_OPTIMAL, |s| s.layout);
                let blit = vk::ImageBlit2::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D { x: w, y: h, z: 1 },
                    ])
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_offsets([
                        vk::Offset3D { x: dx * k, y: dy * k, z: 0 },
                        vk::Offset3D { x: (dx + w) * k, y: (dy + h) * k, z: 1 },
                    ]);
                let bi = vk::BlitImageInfo2::default()
                    .src_image(scratch_img)
                    .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .dst_image(dst_img)
                    .dst_image_layout(dst_layout)
                    .regions(std::slice::from_ref(&blit))
                    .filter(vk::Filter::NEAREST);
                self.shared.compat.blit_image2(&self.shared.dev, cb, &bi);
            }
            uploaded += 1;
        }
        if uploaded > 0 {
            let _ = self.surf_pool.mark_written(c.dst);
            self.stats.uploads += 1;
        }
    }

    fn on_tex(&mut self, c: &HleCmdTex) {
        self.close_pass();
        if c.faces != 1 && c.faces != 6 {
            return;
        }
        let cd = if c.faces == 1 && c.d > 1 { c.d } else { 1 };
        let desc = TexDesc {
            id: c.id,
            xfmt: c.xfmt,
            src_xfmt: c.src_xfmt,
            w: c.w.max(1),
            h: c.h.max(1),
            d: cd,
            levels: c.levels.max(1),
            faces: c.faces,
        };
        let prev_img = self.surf_pool.get_tex(c.id).map(|t| t.image);
        let Ok(tex) = self.surf_pool.create_tex(&self.shared.dev, &desc) else {
            return;
        };
        let new_img = tex.image;
        if prev_img.is_some_and(|old| old != new_img) {
            self.draw_engine.forget_texture(c.id);
        }
        let len = c.arena_len as usize;
        if len == 0 {
            return;
        }
        let (buf, base_off) = if let Some(arena_buf) = self.arena.vk_buffer() {
            let off = u64::from(c.arena_off);
            if off.saturating_add(len as u64) > self.arena.len() as u64 {
                return;
            }
            self.arena.flush(off, len as u64);
            (arena_buf, off)
        } else {
            let Some(stage_off) = self.alloc_stage_or_flush(len as u64, 16) else {
                return;
            };
            // SAFETY: Producer keeps staged texel bytes live until this command's
            // timeline completes.
            let Some(src) = (unsafe { self.arena.read_slice(c.arena_off, c.arena_len) }) else {
                return;
            };
            // SAFETY: `stage_off..stage_off+len` lies inside `stage_buf`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.stage_buf.as_mut_ptr().add(stage_off as usize),
                    len,
                );
            }
            self.stage_buf.flush(stage_off, len as u64);
            (self.stage_buf.buffer(), stage_off)
        };

        let vk_fmt_info = vk_format_for_xfmt(c.xfmt, self.shared.dev.caps(), false);
        let bpp = vk_fmt_info.map_or(4u32, |f| f.texel_bytes.max(1));
        let is_bc = vk_fmt_info.is_some_and(|f| f.compressed);
        let mut regions = [vk::BufferImageCopy::default(); 96];
        let mut nregions = 0usize;
        let mut cur_off = base_off;
        let end_off = base_off + (len as u64);
        for face in 0..desc.faces {
            for level in 0..desc.levels {
                let mw = (desc.w >> level).max(1);
                let mh = (desc.h >> level).max(1);
                let md = (desc.d >> level).max(1);
                let level_bytes = if is_bc {
                    let bw = u64::from(mw.div_ceil(4));
                    let bh = u64::from(mh.div_ceil(4));
                    bw * bh * u64::from(md) * u64::from(bpp)
                } else {
                    u64::from(mw) * u64::from(mh) * u64::from(md) * u64::from(bpp)
                };
                if cur_off + level_bytes > end_off {
                    break;
                }
                if level < 16 && nregions < regions.len() {
                    regions[nregions] = vk::BufferImageCopy {
                        buffer_offset: cur_off,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            base_array_layer: face,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        image_extent: vk::Extent3D { width: mw, height: mh, depth: md },
                    };
                    nregions += 1;
                }
                cur_off += level_bytes;
            }
        }
        if nregions > 0 {
            let cb = self.ensure_recording();
            // SAFETY: Recording outside a render pass; `regions` lie in `buf`.
            unsafe {
                let _ = self.surf_pool.cmd_upload_tex(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    c.id,
                    buf,
                    &regions[..nregions],
                );
            }
        }
    }

    fn on_draw(&mut self, c: &HleCmdDraw) {
        self.on_draw_inner(c, false, 0);
    }

    fn target_note(&mut self, id: u32, frame: u64) {
        if let Some(s) = self.surf_pool.get_surf_mut(id)
            && s.drawn_cur != frame
        {
            s.drawn_prev = s.drawn_cur;
            s.drawn_cur = frame;
        }
    }

    #[inline]
    fn on_draw_inner(&mut self, c: &HleCmdDraw, is_more: bool, more_delta: i32) {
        if !is_more {
            self.more_head = Some(*c);
            self.draw_engine.more_reset();
        }
        let new_aniso = self.shared.anisotropy.load(Ordering::Relaxed).clamp(1, 16);
        if new_aniso != self.draw_engine.anisotropy() {
            self.draw_engine.set_anisotropy(new_aniso);
        }

        let swap_count = self.shared.swap_count.load(Ordering::Relaxed);
        self.draw_engine.drain_async(&self.pipe_async, &self.shared.pcache, swap_count);
        self.draw_engine.set_vis_open(self.vis.active);

        // Enable local-read layout for framebuffer-fetch / signed-blend / zeq
        // draws before opening or continuing the render pass.
        let fb = self.draw_engine.fb_stages(&self.surf_pool, c, self.rt_id);
        if fb != 0
            && let Some(rt) = self.surf_pool.get_surf_mut(self.rt_id)
            && !rt.general
            && !rt.local_read
        {
            rt.local_read = true;
            self.close_pass();
        }
        let zeq = self.draw_engine.zeq_mode(&self.surf_pool, c, self.ds_id);
        if zeq != 0
            && let Some(ds) = self.surf_pool.get_surf_mut(self.ds_id)
            && !ds.general
            && !ds.local_read
        {
            ds.local_read = true;
            self.close_pass();
        }

        let zsnap = self.draw_engine.zsnap_needed(&self.surf_pool, c, self.ds_id);
        if zsnap == 2 {
            self.close_pass();
            let cb = self.ensure_recording();
            // SAFETY: Recording outside any render pass on `self.shared.dev`.
            unsafe {
                let _ = self.draw_engine.snap_z(
                    cb,
                    &self.shared.compat,
                    &mut self.surf_pool,
                    self.ds_id,
                );
            }
        } else if zsnap == 1 {
            self.draw_engine.reuse_zsnap(self.ds_id);
        }

        // Ensure sampled render-target surfaces exist and check if any sampled
        // surface needs layout transition or multi-tap downsampling, in one pass.
        let mut any_surf_tex = false;
        for &tid in c.tex.iter().take(HLE_TSS_STAGES) {
            if tid != 0
                && self.surf_pool.get_tex(tid).is_none()
                && let Some(s) = self.surf_pool.get_surf(tid)
            {
                any_surf_tex = true;
                if s.image == vk::Image::null() {
                    let _ = self.surf_pool.ensure_surf(&self.shared.dev, tid, &mut self.retire);
                }
            }
        }
        if (any_surf_tex || c.taps != 0)
            && self.draw_engine.tex_needs_prep(&self.surf_pool, c, self.rt_id)
        {
            self.close_pass();
            let cb = self.ensure_recording();
            let mut prep = TexPrepReq {
                compat: &self.shared.compat,
                compiler: self.shared.compiler.as_ref(),
                zread: &mut self.zread_pass,
                surf_pool: &mut self.surf_pool,
                retire: &mut self.retire,
                slot: self.cur_slot,
                submit_seq: self.submit_seq,
            };
            // SAFETY: Recording outside any active render pass.
            unsafe {
                self.draw_engine.tex_prep(&mut prep, cb, c, self.rt_id);
            }
        }
        // Transition any zero-upload textures still in UNDEFINED layout.
        if self.surf_pool.has_undef_tex() {
            for &tid in c.tex.iter().take(HLE_TSS_STAGES) {
                if tid == 0 {
                    continue;
                }
                if let Some((img, lay, levels, faces)) = self
                    .surf_pool
                    .get_tex(tid)
                    .filter(|t| {
                        t.layout == vk::ImageLayout::UNDEFINED && t.image != vk::Image::null()
                    })
                    .map(|t| (t.image, t.layout, t.levels, t.faces))
                {
                    self.close_pass();
                    let cb = self.ensure_recording();
                    // SAFETY: Recording outside a render pass on valid texture image.
                    unsafe {
                        crate::vk::surf::cmd_transition_subrange(
                            &self.shared.dev,
                            &self.shared.compat,
                            cb,
                            img,
                            lay,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            crate::vk::surf::ImageSubRange {
                                aspect: vk::ImageAspectFlags::COLOR,
                                base_level: 0,
                                level_count: levels,
                                base_layer: 0,
                                layer_count: faces,
                            },
                        );
                    }
                    self.surf_pool.set_tex_layout(tid, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                }
            }
        }

        let need_snap =
            self.rt_id != 0 && self.draw_engine.need_snap(&self.surf_pool, c, self.rt_id);
        if need_snap && self.rt_id != 0 {
            self.close_pass();
            let cb = self.ensure_recording();
            // SAFETY: Recording outside any render pass on `self.shared.dev`.
            unsafe {
                let _ = self.draw_engine.snap_rt(
                    cb,
                    &self.shared.compat,
                    &mut self.surf_pool,
                    self.rt_id,
                    c,
                );
            }
        }

        if !self.pass_open && !self.open_pass(self.draw_engine.lrz_off()) {
            if need_snap {
                self.draw_engine.end_snap();
            }
            if zsnap != 0 {
                self.draw_engine.end_zsnap();
            }
            self.stats.nopass += 1;
            return;
        }
        let cb = self.frames[self.cur_slot].cb;
        self.vis_draw(cb);

        let mut eff_zeq = 0u8;
        if fb != 0 || zeq != 0 {
            let rt_bind = if fb != 0 {
                self.surf_pool
                    .get_surf(self.rt_id)
                    .filter(|s| s.view != vk::ImageView::null())
                    .map(|s| (s.view, s.layout))
            } else {
                None
            };
            let (ds_bind, ds_wgen) = if zeq != 0 {
                let dv = self.surf_pool.zread_depth_view(&self.shared.dev, self.ds_id);
                let info = self.surf_pool.get_surf(self.ds_id).map(|s| (s.layout, s.written_gen));
                if dv != vk::ImageView::null()
                    && let Some((lay, wgen)) = info
                {
                    eff_zeq = zeq;
                    (Some((dv, lay)), wgen)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            };
            if rt_bind.is_some() || ds_bind.is_some() {
                let zbar = ds_bind.is_some() && ds_wgen != self.zeq_wgen;
                // SAFETY: Inside active dynamic render pass on `cb`.
                unsafe {
                    self.draw_engine.fb_bind(&self.shared.compat, cb, rt_bind, ds_bind, zbar);
                }
                if zbar {
                    self.zeq_wgen = ds_wgen;
                }
            }
        }
        let frame = swap_count + 1;
        if self.rt_id != 0 {
            self.target_note(self.rt_id, frame);
        }
        if self.ds_id != 0 {
            self.target_note(self.ds_id, frame);
        }

        self.draw_engine.set_active_zeq(eff_zeq);
        let mut ctx = DrawExecCtx {
            compat: &self.shared.compat,
            pcache: &self.shared.pcache,
            gpl: &self.shared.gpl,
            compiler: self.shared.compiler.as_ref(),
            pipe_async: &mut self.pipe_async,
            surf_pool: &mut self.surf_pool,
            retire: &mut self.retire,
            arena: &self.arena,
            guest_ram_vk: self.shared.guest_ram_vk.as_deref(),
            swap_count,
            submit_seq: self.submit_seq,
        };
        // SAFETY: Render pass is open on `cb` with active RT/DS surfaces.
        unsafe {
            self.draw_engine.cmd_draw(&mut ctx, cb, c, (self.rt_id, self.ds_id), &self.viewport);
        }
        if is_more {
            self.draw_engine.more_rebase(more_delta);
        }
        self.draw_engine.set_active_zeq(0);
        if need_snap {
            self.draw_engine.end_snap();
        }
        if zsnap != 0 {
            self.draw_engine.end_zsnap();
        }
        self.stats.draws += 1;
        if self.rt_id != 0 {
            let _ = self.surf_pool.mark_written(self.rt_id);
        }
        let ds_has_stencil = self
            .surf_pool
            .get_surf(self.ds_id)
            .is_some_and(|s| s.aspect.contains(vk::ImageAspectFlags::STENCIL));
        if self.ds_id != 0 && self.draw_engine.depth_or_stencil_written(ds_has_stencil) {
            let _ = self.surf_pool.mark_written(self.ds_id);
        }
    }

    fn on_draw_more(&mut self, c: &HleCmdDrawMore) {
        if self.pass_open && self.frames[self.cur_slot].recording {
            let cb = self.frames[self.cur_slot].cb;
            if self.draw_engine.signed_blend() != 0
                && let Some(rt_bind) = self
                    .surf_pool
                    .get_surf(self.rt_id)
                    .filter(|s| s.view != vk::ImageView::null())
                    .map(|s| (s.view, s.layout))
            {
                // SAFETY: Inside active dynamic render pass on `cb`.
                unsafe {
                    self.draw_engine.fb_bind(&self.shared.compat, cb, Some(rt_bind), None, false);
                }
            }
            // SAFETY: Render pass is open and previous draw state is bound.
            let handled = unsafe {
                self.draw_engine.try_cmd_draw_more(
                    &self.arena,
                    self.shared.guest_ram_vk.as_deref(),
                    cb,
                    c,
                )
            };
            if handled {
                self.stats.draws += 1;
                if self.rt_id != 0 {
                    let _ = self.surf_pool.mark_written(self.rt_id);
                }
                let ds_has_stencil = self
                    .surf_pool
                    .get_surf(self.ds_id)
                    .is_some_and(|s| s.aspect.contains(vk::ImageAspectFlags::STENCIL));
                if self.ds_id != 0 && self.draw_engine.depth_or_stencil_written(ds_has_stencil) {
                    let _ = self.surf_pool.mark_written(self.ds_id);
                }
                return;
            }
        }
        let Some(mut shifted) = self.more_head else {
            self.stats.nopass += 1;
            return;
        };
        let nb = (shifted.nbind as usize).min(HLE_DRAW_MAX_BIND);
        if nb > 0 {
            for i in 0..nb {
                shifted.bind_off[i] = shifted.bind_off[i]
                    .wrapping_add(shifted.bind_stride[i].wrapping_mul(c.delta as u32));
            }
        } else {
            shifted.vb_off =
                shifted.vb_off.wrapping_add(shifted.stride.wrapping_mul(c.delta as u32));
        }
        shifted.count = c.count;
        self.on_draw_inner(&shifted, true, c.delta);
    }

    fn on_swap(&mut self, c: &HleCmdSwap, another_swap: bool) {
        self.stats.swaps += 1;
        self.close_pass();
        self.poll_completions();
        self.shared.pcache.save_async(&self.shared.dev, false);

        let now = self.now_ns();
        if self.last_swap_written_ns != 0
            && now.saturating_sub(self.last_swap_written_ns) < SWAP_MIN_NS
            && another_swap
        {
            self.pend_boundary(c.value);
            self.shared.swap_count.fetch_add(1, Ordering::Relaxed);
            return;
        }
        self.last_swap_written_ns = now;

        let surf_id = if c.surf != 0 { c.surf } else { self.present_id };
        let has_surf = surf_id != 0
            && self.surf_pool.ensure_surf(&self.shared.dev, surf_id, &mut self.retire).is_ok()
            && self
                .surf_pool
                .get_surf(surf_id)
                .is_some_and(|s| s.aspect.contains(vk::ImageAspectFlags::COLOR));

        if !has_surf {
            let _ = self.submit_current(c.value);
            self.poll_completions();
            self.shared.swap_count.fetch_add(1, Ordering::Relaxed);
            return;
        }

        let (src_img, src_sw, src_sh, scale) = match self.surf_pool.get_surf(surf_id) {
            Some(s) => (s.image, s.scaled_w.max(1), s.scaled_h.max(1), s.scale.max(1)),
            None => {
                let _ = self.submit_current(c.value);
                self.shared.swap_count.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        let shown_w = if c.src_w > 0 { c.src_w.saturating_mul(scale).min(src_sw) } else { src_sw };
        let shown_h = if c.src_h > 0 { c.src_h.saturating_mul(scale).min(src_sh) } else { src_sh };

        let disp_w = if self.disp_w > 0 {
            self.disp_w.saturating_mul(self.surf_pool.rscale()).max(1)
        } else {
            shown_w
        };
        let disp_h = if self.disp_h > 0 {
            self.disp_h.saturating_mul(self.surf_pool.rscale()).max(1)
        } else {
            shown_h
        };
        let slot_info = match self.shared.display.acquire_write_slot_for(
            Some(&self.shared.dev),
            disp_w,
            disp_h,
            c.swap_id,
            c.pa,
            now,
            Some(&mut self.retire),
        ) {
            Ok(info) => info,
            Err(_) => {
                let _ = self.submit_current(c.value);
                self.poll_completions();
                self.shared.swap_count.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };

        if slot_info.prev_value > 0 && self.shared.timeline.completed() < slot_info.prev_value {
            let _ = self.shared.timeline.wait(
                Some(&self.shared.dev),
                slot_info.prev_value,
                1_000_000_000,
            );
        }

        let cb = self.ensure_recording();
        let dst_gen = self.shared.display.resize_gen();
        let use_gamma = self.gamma_active && !self.shared.display.gamma_by_consumer();

        let gamma_done = if use_gamma {
            let req = GammaPassReq {
                slot: self.cur_slot,
                ramp: &self.gamma_ramp,
                src_id: surf_id,
                shown_w,
                shown_h,
                dst_image: slot_info.image,
                dst_w: slot_info.width,
                dst_h: slot_info.height,
                dst_gen,
            };
            // SAFETY: Recording outside a render pass on valid display image.
            unsafe {
                self.gamma_pass.record_gamma(
                    &self.shared.dev,
                    &self.shared.compat,
                    self.shared.compiler.as_ref(),
                    cb,
                    &mut self.surf_pool,
                    req,
                )
            }
        } else {
            false
        };

        if !gamma_done {
            // SAFETY: Recording outside a render pass; blitting presented
            // surface into display slot image.
            unsafe {
                self.surf_pool.transition_surf(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    surf_id,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                let src_layout = self
                    .surf_pool
                    .get_surf(surf_id)
                    .map_or(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, |s| s.layout);
                cmd_transition_image(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    slot_info.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                let blit = vk::ImageBlit2::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D { x: shown_w as i32, y: shown_h as i32, z: 1 },
                    ])
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: slot_info.width as i32,
                            y: slot_info.height as i32,
                            z: 1,
                        },
                    ]);
                let bi = vk::BlitImageInfo2::default()
                    .src_image(src_img)
                    .src_image_layout(src_layout)
                    .dst_image(slot_info.image)
                    .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .regions(std::slice::from_ref(&blit))
                    .filter(vk::Filter::LINEAR);
                self.shared.compat.blit_image2(&self.shared.dev, cb, &bi);
                cmd_transition_image(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    slot_info.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }

        if self.overlay.on != 0 && self.overlay_tex.image != vk::Image::null() {
            let fb_w = self.overlay.fb_w.max(1);
            let fb_h = self.overlay.fb_h.max(1);
            let sx = slot_info.width as f64 / f64::from(fb_w);
            let sy = slot_info.height as f64 / f64::from(fb_h);
            let dst_rect = [
                ((f64::from(self.overlay.dst[0]) * sx).round() as i32)
                    .clamp(0, slot_info.width as i32),
                ((f64::from(self.overlay.dst[1]) * sy).round() as i32)
                    .clamp(0, slot_info.height as i32),
                ((f64::from(self.overlay.dst[2]) * sx).round() as i32)
                    .clamp(0, slot_info.width as i32),
                ((f64::from(self.overlay.dst[3]) * sy).round() as i32)
                    .clamp(0, slot_info.height as i32),
            ];
            let src_rect = [
                self.overlay.src[0].clamp(0, self.overlay_tex.width as i32),
                self.overlay.src[1].clamp(0, self.overlay_tex.height as i32),
                self.overlay.src[2].clamp(0, self.overlay_tex.width as i32),
                self.overlay.src[3].clamp(0, self.overlay_tex.height as i32),
            ];
            if dst_rect[2] > dst_rect[0]
                && dst_rect[3] != dst_rect[1]
                && src_rect[2] > src_rect[0]
                && src_rect[3] > src_rect[1]
            {
                let mut keyed_done = false;
                if self.overlay.ckey != 0 && self.overlay_tex.view != vk::ImageView::null() {
                    let oreq = OverlayKeyReq {
                        slot: self.cur_slot,
                        frame_id: surf_id,
                        shown_w,
                        shown_h,
                        overlay_view: self.overlay_tex.view,
                        src_rect,
                        dst_rect,
                        key: self.overlay.key,
                        tol: self.overlay.tol,
                        dst_image: slot_info.image,
                        dst_w: slot_info.width,
                        dst_h: slot_info.height,
                        dst_gen,
                    };
                    // SAFETY: Recording outside a render pass; overlay texture is in
                    // `SHADER_READ_ONLY_OPTIMAL`.
                    keyed_done = unsafe {
                        self.gamma_pass.record_overlay_key(
                            &self.shared.dev,
                            &self.shared.compat,
                            self.shared.compiler.as_ref(),
                            cb,
                            &mut self.surf_pool,
                            oreq,
                        )
                    };
                }
                if !keyed_done {
                    // Non-keyed PVIDEO overlay (or keyed pass fallback): direct blit.
                    // SAFETY: Recording outside a render pass on valid images.
                    unsafe {
                        cmd_transition_image(
                            &self.shared.dev,
                            &self.shared.compat,
                            cb,
                            self.overlay_tex.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        );
                        cmd_transition_image(
                            &self.shared.dev,
                            &self.shared.compat,
                            cb,
                            slot_info.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        );
                        let blit = vk::ImageBlit2::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .src_offsets([
                                vk::Offset3D { x: src_rect[0], y: src_rect[1], z: 0 },
                                vk::Offset3D { x: src_rect[2], y: src_rect[3], z: 1 },
                            ])
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_offsets([
                                vk::Offset3D { x: dst_rect[0], y: dst_rect[1], z: 0 },
                                vk::Offset3D { x: dst_rect[2], y: dst_rect[3], z: 1 },
                            ]);
                        let bi = vk::BlitImageInfo2::default()
                            .src_image(self.overlay_tex.image)
                            .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .dst_image(slot_info.image)
                            .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .regions(std::slice::from_ref(&blit))
                            .filter(vk::Filter::LINEAR);
                        self.shared.compat.blit_image2(&self.shared.dev, cb, &bi);
                        cmd_transition_image(
                            &self.shared.dev,
                            &self.shared.compat,
                            cb,
                            self.overlay_tex.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        );
                        cmd_transition_image(
                            &self.shared.dev,
                            &self.shared.compat,
                            cb,
                            slot_info.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        );
                    }
                }
            }
        }

        let val = self.submit_current(c.value);
        self.shared.display.submit_write_slot(slot_info.slot, val, c.swap_id, 0);
        self.shared.display.on_complete(self.shared.timeline.completed(), self.now_ns());
        self.poll_completions();
        self.shared.swap_count.fetch_add(1, Ordering::Relaxed);
        self.sync_shared_stats();
    }

    fn on_kick(&mut self, value: u64) {
        if value != 0 {
            self.pend_boundary(value);
        } else {
            self.close_pass();
        }
    }

    fn emit_copy_to_host_barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mb);
        // SAFETY: Recording outside any render pass.
        unsafe {
            self.shared.compat.pipeline_barrier2(&self.shared.dev, cb, &dep);
        }
    }

    fn readback_packed(&mut self, c: &HleCmdReadback, buf: vk::Buffer, at: u64) -> bool {
        if self.surf_pool.ensure_surf(&self.shared.dev, c.surf, &mut self.retire).is_err() {
            return false;
        }
        let Some((parent, s_level, s_face, is_color)) = self.surf_pool.get_surf(c.surf).map(|s| {
            (
                s.desc.parent,
                u32::from(s.desc.level),
                u32::from(s.desc.face),
                s.aspect.contains(vk::ImageAspectFlags::COLOR),
            )
        }) else {
            return false;
        };
        if !is_color {
            return false;
        }
        let owner_id = if parent != 0 { parent } else { c.surf };
        let mut level = if parent != 0 { s_level } else { c.level };
        let mut layer = if parent != 0 { s_face } else { c.face };
        let Some((o_img, o_layout, o_general, o_scale, o_nlevels, o_nfaces, o_dw, o_dh)) =
            self.surf_pool.get_surf(owner_id).map(|o| {
                (o.image, o.layout, o.general, o.scale, o.nlevels, o.nfaces, o.desc.w, o.desc.h)
            })
        else {
            return false;
        };
        if o_img == vk::Image::null()
            || o_layout == vk::ImageLayout::UNDEFINED
            || level >= o_nlevels
            || layer >= o_nfaces
            || (o_dw >> level).max(1) != c.w
            || (o_dh >> level).max(1) != c.h
        {
            return false;
        }
        let cb = self.ensure_recording();
        // SAFETY: Recording outside an active render pass.
        unsafe {
            self.surf_pool.transition_surf(
                &self.shared.dev,
                &self.shared.compat,
                cb,
                c.surf,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        }
        let mut img = o_img;
        let mut il = if o_general {
            vk::ImageLayout::GENERAL
        } else {
            self.surf_pool
                .get_surf(owner_id)
                .map_or(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, |o| o.layout)
        };
        if o_scale > 1 {
            let req = DownsampleReq {
                owner_id,
                level,
                layer,
                width: c.w,
                height: c.h,
                exact: c.exact != 0,
            };
            // SAFETY: Recording outside an active render pass.
            let down = unsafe {
                self.surf_pool.cmd_downsample_surf(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    req,
                    &mut self.retire,
                )
            };
            if down == vk::Image::null() {
                return false;
            }
            img = down;
            il = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            level = 0;
            layer = 0;
        }
        let region = vk::BufferImageCopy {
            buffer_offset: at,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level,
                base_array_layer: layer,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D { width: c.w, height: c.h, depth: 1 },
        };
        // SAFETY: Recording outside a render pass; destination buffer holds packed bytes.
        unsafe {
            self.shared.dev.device().cmd_copy_image_to_buffer(cb, img, il, buf, &[region]);
        }
        self.emit_copy_to_host_barrier(cb);
        true
    }

    fn on_readback(&mut self, c: &HleCmdReadback) {
        self.close_pass();
        if c.arena_off == HLE_RB_PACKED {
            let bpp = self.surf_pool.get_surf(c.surf).map_or(0u32, |s| s.texel_bytes);
            let packed_bytes = u64::from(c.w) * u64::from(c.h) * u64::from(bpp);
            let copied = if bpp > 0
                && packed_bytes > 0
                && let Some(land_off) = self.alloc_land(packed_bytes)
                && let Some(land_vk) = self.land_buf.as_deref().map(MappedBuffer::buffer)
                && self.readback_packed(c, land_vk, land_off)
            {
                self.stats.readbacks += 1;
                Some(land_off)
            } else {
                None
            };
            let val = self.shared.timeline.next_signal(c.value);
            if let Some(land_off) = copied {
                let _ = self.shared.timeline.land_swizzled_opts(
                    SwizzledLand {
                        value: val,
                        src_offset: land_off,
                        guest_addr: c.pa,
                        width: c.w,
                        height: c.h,
                        bpp,
                    },
                    c.keep_hot != 0,
                    c.need_pa,
                    c.need_len,
                );
            }
            let _ = self.submit_current_with_value(val);
            self.poll_completions();
            return;
        }
        if c.arena_off != HLE_RB_DIRECT {
            if c.value != 0 {
                let _ = self.submit_current(c.value);
                self.poll_completions();
            }
            return;
        }

        let Some((xfmt, desc_pitch, desc_w, desc_h, written, aspect, bpp, scale)) =
            self.surf_pool.get_surf(c.surf).map(|s| {
                (
                    s.desc.xfmt,
                    s.desc.pitch,
                    s.desc.w,
                    s.desc.h,
                    s.image != vk::Image::null() && s.layout != vk::ImageLayout::UNDEFINED,
                    s.aspect,
                    s.texel_bytes,
                    s.scale,
                )
            })
        else {
            if c.value != 0 {
                let _ = self.submit_current(c.value);
                self.poll_completions();
            }
            return;
        };
        let fi = fmt_info(xfmt);
        let linear = fi.is_some_and(|f| {
            (desc_pitch != 0 && f.is_linear()) || (c.view != 0 && !f.is_depth() && !f.is_dxt())
        });
        let w = if c.w > 0 { c.w } else { desc_w };
        let h = if c.h > 0 { c.h } else { desc_h };
        let rows = if c.rows > 0 && c.rows < h { c.rows } else { h };
        let row_bytes = u64::from(w) * u64::from(bpp);
        let span_bytes =
            if rows > 0 { u64::from(c.pitch) * u64::from(rows - 1) + row_bytes } else { 0 };
        let zero_copy = self.shared.guest_ram_vk.is_some() && c.keep_hot == 0;
        let in_ram = match self.shared.guest_ram_vk {
            Some(ref gram) => {
                bpp > 0 && rows > 0 && u64::from(c.pa).saturating_add(span_bytes) <= gram.size()
            }
            None => true,
        };
        let fits_fb = (c.fb != 0 && bpp > 0 && rows > 0 && span_bytes <= u64::from(c.fb_len))
            || (c.keep_hot != 0 && self.land_buf.is_some() && bpp > 0 && rows > 0);

        if linear
            && written
            && in_ram
            && (zero_copy || fits_fb)
            && self.surf_pool.ensure_surf(&self.shared.dev, c.surf, &mut self.retire).is_ok()
            && aspect.contains(vk::ImageAspectFlags::COLOR)
            && bpp > 0
            && c.pitch > 0
            && c.pitch.is_multiple_of(bpp)
        {
            let cb = self.ensure_recording();
            // SAFETY: Recording outside a render pass.
            unsafe {
                self.surf_pool.transition_surf(
                    &self.shared.dev,
                    &self.shared.compat,
                    cb,
                    c.surf,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
            }
            let (mut img, mut il) = match self.surf_pool.get_surf(c.surf) {
                Some(s) => (s.image, s.layout),
                None => (vk::Image::null(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            };
            if scale > 1 || w != desc_w || h != desc_h {
                let req = DownsampleReq {
                    owner_id: c.surf,
                    level: 0,
                    layer: 0,
                    width: w,
                    height: h,
                    exact: c.exact != 0 && w == desc_w && h == desc_h,
                };
                // SAFETY: Recording outside a render pass.
                img = unsafe {
                    self.surf_pool.cmd_downsample_surf(
                        &self.shared.dev,
                        &self.shared.compat,
                        cb,
                        req,
                        &mut self.retire,
                    )
                };
                il = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            }
            if img != vk::Image::null() {
                if c.keep_hot == 0
                    && let Some(ref gram_vk) = self.shared.guest_ram_vk
                {
                    let region = vk::BufferImageCopy {
                        buffer_offset: u64::from(c.pa),
                        buffer_row_length: c.pitch / bpp,
                        buffer_image_height: rows,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        image_extent: vk::Extent3D { width: w, height: rows, depth: 1 },
                    };
                    // SAFETY: Recording outside a render pass; range fits `gram_vk`.
                    unsafe {
                        self.shared.dev.device().cmd_copy_image_to_buffer(
                            cb,
                            img,
                            il,
                            gram_vk.buffer(),
                            &[region],
                        );
                    }
                    self.emit_copy_to_host_barrier(cb);
                    self.stats.readbacks += 1;
                    if c.value != 0 {
                        let _ = self.submit_current(c.value);
                        self.poll_completions();
                    }
                    return;
                }
                let packed_bytes = u64::from(w) * u64::from(rows) * u64::from(bpp);
                if let Some(land_off) = self.alloc_land(packed_bytes)
                    && let Some(ref land_buf) = self.land_buf
                {
                    let region = vk::BufferImageCopy {
                        buffer_offset: land_off,
                        buffer_row_length: w,
                        buffer_image_height: rows,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        image_extent: vk::Extent3D { width: w, height: rows, depth: 1 },
                    };
                    // SAFETY: Recording outside a render pass; `land_off..land_off+packed_bytes`
                    // lies within `land_buf`.
                    unsafe {
                        self.shared.dev.device().cmd_copy_image_to_buffer(
                            cb,
                            img,
                            il,
                            land_buf.buffer(),
                            &[region],
                        );
                    }
                    self.emit_copy_to_host_barrier(cb);
                    self.stats.readbacks += 1;
                    let val = if c.value != 0 {
                        self.shared.timeline.next_signal(c.value)
                    } else {
                        self.shared.timeline.submitted().saturating_add(1)
                    };
                    let _ = self.shared.timeline.land_linear_opts(
                        LinearLand {
                            value: val,
                            src_offset: land_off,
                            guest_addr: c.pa,
                            width: w,
                            height: rows,
                            bpp,
                            pitch: c.pitch,
                        },
                        c.keep_hot != 0,
                        c.need_pa,
                        c.need_len,
                    );
                    if c.value != 0 {
                        let _ = self.submit_current_with_value(val);
                        self.poll_completions();
                    }
                    return;
                }
            }
        }
        if c.value != 0 {
            let _ = self.submit_current(c.value);
            self.poll_completions();
        }
    }

    fn on_vis_begin(&mut self) {
        self.vis.active = true;
        self.vis.nparts = 0;
        self.vis.in_pass = -1;
    }

    fn on_vis_end(&mut self, c: &HleCmdVis) {
        if self.pass_open && self.frames[self.cur_slot].recording {
            self.flush_batch();
            let cb = self.frames[self.cur_slot].cb;
            self.vis_pass_end(cb);
        }
        self.vis.active = false;
        if c.index >= HLE_VIS_INDICES && c.report == 0 {
            return;
        }
        if self.vis.pend.len() >= VIS_PENDING {
            let completed = self.shared.timeline.completed();
            self.vis_reap(completed);
        }
        if self.vis.pend.len() >= VIS_PENDING {
            self.vis.nparts = 0;
            self.write_vis_report(c.report, 0);
            return;
        }
        let vsc =
            self.surf_pool.get_surf(self.rt_id).map_or(self.surf_pool.rscale(), |s| s.scale).max(1);
        let div = vsc.saturating_mul(vsc);
        self.vis.pend.push(PendingVis {
            index: c.index,
            div,
            nparts: self.vis.nparts,
            parts: self.vis.parts,
            report: c.report,
            after: RETIRE_PARKED,
            expect: c.expect,
        });
        self.shared.vis_pend_count.store(self.vis.pend.len() as u32, Ordering::Release);
        self.vis.nparts = 0;
    }

    fn on_gamma(&mut self, c: &HleCmdGamma) {
        // Bump sequence to odd while applying, then even once published.
        let prev = self.shared.gamma_seq.load(Ordering::Relaxed);
        let odd = if prev.is_multiple_of(2) { prev.wrapping_add(1) } else { prev };
        self.shared.gamma_seq.store(odd, Ordering::Release);

        self.gamma_ramp = c.rgb;
        let mut active = false;
        let mut lut = [[0u8; 3]; 256];
        for i in 0..256 {
            let r = c.rgb[0][i];
            let g = c.rgb[1][i];
            let b = c.rgb[2][i];
            lut[i] = [r, g, b];
            let id = i as u8;
            if r != id || g != id || b != id {
                active = true;
            }
        }
        self.gamma_active = active;
        self.shared.display.set_gamma(&lut, active);
        self.shared.gamma_seq.store(odd.wrapping_add(1), Ordering::Release);
    }

    fn on_overlay(&mut self, c: &HleCmdOverlay) {
        self.overlay = *c;
        if c.on == 0 || c.w == 0 || c.h == 0 {
            return;
        }
        self.close_pass();
        let bytes = (c.w as usize).saturating_mul(c.h as usize).saturating_mul(4);
        if self.overlay_tex.image == vk::Image::null()
            || self.overlay_tex.width != c.w
            || self.overlay_tex.height != c.h
        {
            self.recreate_overlay_tex(c.w, c.h);
        }
        if self.overlay_tex.image == vk::Image::null() {
            return;
        }
        let (stage_buf, stage_off) = if let Some(arena_buf) = self.arena.vk_buffer() {
            let off = u64::from(c.arena_off);
            if off.saturating_add(bytes as u64) > self.arena.len() as u64 {
                return;
            }
            self.arena.flush(off, bytes as u64);
            (arena_buf, off)
        } else {
            let Some(stage_off) = self.alloc_stage_or_flush(bytes as u64, 16) else {
                return;
            };
            // SAFETY: Producer keeps overlay arena bytes live until this command
            // completes.
            let Some(src) = (unsafe { self.arena.read_slice(c.arena_off, bytes as u32) }) else {
                return;
            };
            // SAFETY: `stage_off..stage_off+bytes` lies inside `stage_buf`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.stage_buf.as_mut_ptr().add(stage_off as usize),
                    bytes,
                );
            }
            self.stage_buf.flush(stage_off, bytes as u64);
            (self.stage_buf.buffer(), stage_off)
        };

        let cb = self.ensure_recording();
        let img = self.overlay_tex.image;
        let old_layout = self.overlay_tex.layout;
        // SAFETY: Recording outside a render pass on valid overlay image.
        unsafe {
            cmd_transition_image(
                &self.shared.dev,
                &self.shared.compat,
                cb,
                img,
                vk::ImageAspectFlags::COLOR,
                old_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let region = vk::BufferImageCopy {
                buffer_offset: stage_off,
                buffer_row_length: c.w,
                buffer_image_height: c.h,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D { width: c.w, height: c.h, depth: 1 },
            };
            self.shared.dev.device().cmd_copy_buffer_to_image(
                cb,
                stage_buf,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            cmd_transition_image(
                &self.shared.dev,
                &self.shared.compat,
                cb,
                img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        self.overlay_tex.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    }

    fn recreate_overlay_tex(&mut self, w: u32, h: u32) {
        if self.overlay_tex.image != vk::Image::null()
            || self.overlay_tex.view != vk::ImageView::null()
            || self.overlay_tex.memory != vk::DeviceMemory::null()
        {
            self.retire.retire_parked(
                0,
                RetiredResource::Image {
                    image: self.overlay_tex.image,
                    view: self.overlay_tex.view,
                    memory: self.overlay_tex.memory,
                },
            );
        }
        self.overlay_tex = OverlayTex::default();

        let d = self.shared.dev.device();
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::B8G8R8A8_UNORM)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid image create info on live device.
        let Ok(image) = (unsafe { d.create_image(&ici, None) }) else {
            return;
        };
        // SAFETY: `image` is a valid unbound image on `self.shared.dev`.
        let Ok(memory) =
            (unsafe { self.shared.dev.allocate_image_memory(image, "memory (overlay)") })
        else {
            // SAFETY: Cleaning up unbound image.
            unsafe { d.destroy_image(image, None) };
            return;
        };
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::B8G8R8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound and valid.
        let Ok(view) = (unsafe { d.create_image_view(&vci, None) }) else {
            // SAFETY: Cleaning up failed view creation.
            unsafe {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
            return;
        };
        self.overlay_tex = OverlayTex {
            image,
            view,
            memory,
            width: w,
            height: h,
            layout: vk::ImageLayout::UNDEFINED,
        };
    }

    fn on_zread(&mut self, c: &HleCmdZRead) {
        self.stats.zreads += 1;
        let src_gen = self.surf_pool.get_surf(c.src).map_or(0, |s| s.written_gen);
        if self.surf_pool.get_surf(c.dst).is_some_and(|d| {
            d.image != vk::Image::null()
                && d.zr_src == c.src
                && d.zr_gen == src_gen
                && d.zr_map == c.map
                && d.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        }) {
            return;
        }
        if self
            .surf_pool
            .get_surf(c.dst)
            .is_some_and(|d| d.image != vk::Image::null() && d.written_gen > src_gen)
        {
            return;
        }
        self.close_pass();
        if self.surf_pool.ensure_surf(&self.shared.dev, c.src, &mut self.retire).is_err()
            || self.surf_pool.ensure_surf(&self.shared.dev, c.dst, &mut self.retire).is_err()
        {
            return;
        }
        let src_ok = self.surf_pool.get_surf(c.src).is_some_and(|s| {
            s.layout != vk::ImageLayout::UNDEFINED
                && s.aspect.contains(vk::ImageAspectFlags::STENCIL)
        });
        let dst_ok = self
            .surf_pool
            .get_surf(c.dst)
            .is_some_and(|d| d.aspect.contains(vk::ImageAspectFlags::COLOR));
        if !src_ok || !dst_ok {
            return;
        }
        let cb = self.ensure_recording();
        let env = ZReadEnv {
            dev: &self.shared.dev,
            compat: &self.shared.compat,
            compiler: self.shared.compiler.as_ref(),
        };
        let req = ZReadReq {
            slot: self.cur_slot,
            submit_seq: self.submit_seq,
            src_id: c.src,
            dst_id: c.dst,
            map: c.map,
        };
        // SAFETY: Recording outside a render pass.
        unsafe {
            if self.zread_pass.record_zread(&env, cb, &mut self.surf_pool, req).is_ok()
                && let Some(dst) = self.surf_pool.get_surf_mut(c.dst)
            {
                dst.zr_src = c.src;
                dst.zr_gen = src_gen;
                dst.zr_map = c.map;
            }
        }
        self.draw_engine.state_lost();
    }

    fn on_zwrite(&mut self, c: &HleCmdZWrite) {
        self.pending_zwrite = Some(*c);
    }

    fn teardown(&mut self) {
        self.close_pass();
        if self.frames[self.cur_slot].recording {
            let _ = self.submit_current(0);
        }
        {
            let _q = self.shared.dev.lock_queue();
            // SAFETY: Waiting for all GPU submissions before destroying objects.
            unsafe {
                let _ = self.shared.dev.device().device_wait_idle();
            }
        }
        self.poll_completions();
        if let Some(h) = self.uber_warm.take() {
            let _ = h.join();
        }
        self.pipe_async.shutdown();
        let d = self.shared.dev.device();
        for done in self.pipe_async.drain_done() {
            if done.pipeline != vk::Pipeline::null() {
                // SAFETY: Worker threads have joined and device is idle.
                unsafe {
                    d.destroy_pipeline(done.pipeline, None);
                }
            }
        }
        self.shared.pcache.save_async(&self.shared.dev, true);
        let _ = self.shared.pcache.wait_writes(std::time::Duration::from_secs(5));

        // SAFETY: Device is idle and worker threads have exited.
        unsafe {
            self.draw_engine.destroy();
            self.masked_clear.destroy(&self.shared.dev);
            self.gamma_pass.destroy(&self.shared.dev, &self.shared.compat);
            self.zread_pass.destroy(&self.shared.dev);
            self.surf_pool.destroy_all(&self.shared.dev);
            if self.overlay_tex.view != vk::ImageView::null() {
                d.destroy_image_view(self.overlay_tex.view, None);
            }
            if self.overlay_tex.image != vk::Image::null() {
                d.destroy_image(self.overlay_tex.image, None);
            }
            if self.overlay_tex.memory != vk::DeviceMemory::null() {
                d.free_memory(self.overlay_tex.memory, None);
            }
            if self.vis.pool != vk::QueryPool::null() {
                d.destroy_query_pool(self.vis.pool, None);
            }
            for fr in &self.frames {
                if fr.fence != vk::Fence::null() {
                    d.destroy_fence(fr.fence, None);
                }
                if fr.pool != vk::CommandPool::null() {
                    d.destroy_command_pool(fr.pool, None);
                }
            }
            self.retire.drain_all(d);
        }
        self.sync_shared_stats();
    }
}

/// Top-level Vulkan rendering backend owning the render thread and shared
/// GPU resources.
pub struct VkBack {
    dev: Arc<VkDevice>,
    guest_ram_vk: Option<Arc<GuestRamVk>>,
    display: Arc<DisplayRing>,
    timeline: Arc<Timeline>,
    compat: Arc<CompatRender>,
    pcache: Arc<PipelineCache>,
    gpl: Arc<GplCache>,
    render_scale: Arc<AtomicU8>,
    anisotropy: Arc<AtomicU8>,
    swap_count: Arc<AtomicU64>,
    gamma_seq: Arc<AtomicU32>,
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    batch_stats: Arc<Mutex<BatchStats>>,
    back_stats: Arc<Mutex<VkBackStats>>,
    prebuild_progress: Arc<(AtomicU32, AtomicU32)>,
    cmd_waker: CmdWake,
    pend_urgent: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl VkBack {
    /// Initializes Vulkan, allocates a persistently mapped zero-copy upload
    /// [`Arena`] (`arena_bytes` bytes), builds/prebuilds pipeline
    /// infrastructure, and spawns the `hle.render` command consumer thread.
    pub fn start_with_arena(
        mut config: VkBackConfig,
        consumer: CmdConsumer,
        arena_bytes: u32,
    ) -> Result<(Self, Arena), VkInitError> {
        let dev_cfg = VkDeviceConfig {
            surface_extensions: Vec::new(),
            require_swapchain: false,
            gpu_index: config.gpu_index,
            caps_override: config.caps_override.take(),
            quirks_override: config.quirks_override.take(),
            crash_dir: config.cache_dir.clone(),
            on_lose: config.on_lose.take(),
        };
        let dev = Arc::new(VkDevice::new(dev_cfg)?);

        let arena_vk = Arc::new(
            MappedBuffer::new_arena(
                Arc::clone(&dev),
                u64::from(arena_bytes),
                vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .map_err(|e| VkInitError::DeviceCreateFailed(e, "upload arena init".to_owned()))?,
        );
        let flush: Option<Arc<dyn Fn(u64, u64) + Send + Sync>> = if arena_vk.is_coherent() {
            log::debug!(target: "gpu", "upload arena: coherent=true ({} MiB)", arena_bytes >> 20);
            None
        } else {
            log::debug!(target: "gpu", "upload arena: coherent=false ({} MiB)", arena_bytes >> 20);
            let fbuf = Arc::clone(&arena_vk);
            Some(Arc::new(move |off: u64, len: u64| fbuf.flush(off, len)))
        };
        // SAFETY: `arena_vk` owns the persistent host mapping and Vulkan buffer,
        // and is held alive by the `Arc<dyn Send + Sync>` stored inside `Arena`
        // and `ArenaReader`.
        let (arena, arena_reader) = unsafe {
            Arena::from_external(
                arena_bytes,
                arena_vk.as_mut_ptr(),
                arena_vk.buffer(),
                Arc::clone(&arena_vk) as Arc<dyn Send + Sync>,
                flush,
            )
        };
        let back = Self::start_with_device(dev, config, consumer, arena_reader)?;
        Ok((back, arena))
    }

    /// Initializes Vulkan, builds/prebuilds pipeline infrastructure, and spawns
    /// the `hle.render` command consumer thread with a caller-supplied arena.
    pub fn start(
        mut config: VkBackConfig,
        consumer: CmdConsumer,
        arena: ArenaReader,
    ) -> Result<Self, VkInitError> {
        let dev_cfg = VkDeviceConfig {
            surface_extensions: Vec::new(),
            require_swapchain: false,
            gpu_index: config.gpu_index,
            caps_override: config.caps_override.take(),
            quirks_override: config.quirks_override.take(),
            crash_dir: config.cache_dir.clone(),
            on_lose: config.on_lose.take(),
        };
        let dev = Arc::new(VkDevice::new(dev_cfg)?);
        Self::start_with_device(dev, config, consumer, arena)
    }

    fn start_with_device(
        dev: Arc<VkDevice>,
        config: VkBackConfig,
        consumer: CmdConsumer,
        arena: ArenaReader,
    ) -> Result<Self, VkInitError> {
        let guest_size = config.guest_ram.size().min(u64::from(u32::MAX)) as u32;
        let guest_ram_vk = if guest_size > 0
            && let Some(ptr) = config.guest_ram.ptr(0, guest_size)
        {
            // SAFETY: `config.guest_ram` outlives `VkBack` and its backing RAM
            // remains valid across GPU submissions.
            unsafe { GuestRamVk::try_import_host(Arc::clone(&dev), ptr, u64::from(guest_size)) }
                .map(Arc::new)
        } else {
            None
        };

        let display = Arc::new(DisplayRing::new());
        display.set_notify_front(config.on_front);
        display.set_gamma_by_consumer(config.gamma_by_consumer);

        let timeline = Arc::new(
            Timeline::new(&dev)
                .map_err(|e| VkInitError::DeviceCreateFailed(e, "timeline init".to_owned()))?,
        );
        let compat = Arc::new(CompatRender::new());
        let mut variant = String::new();
        if !dev.caps().vids {
            variant.push_str("-vi");
        }
        if !dev.caps().eds1 {
            variant.push_str("-e1");
        }
        if !dev.caps().eds2 {
            variant.push_str("-e2");
        }
        let pcache = Arc::new(PipelineCache::load(
            &dev,
            PipelineCacheConfig {
                base_dir: config.cache_dir,
                title_id: config.title_id,
                timedate: config.timedate,
                vk11: !dev.caps().vk13,
                variant,
            },
        ));
        let gpl = Arc::new(GplCache::new(&dev));
        let compiler = Arc::new(SpvCompiler::new(dev.caps().vk13));

        let scale = config.render_scale.clamp(1, 8);
        let aniso = config.anisotropy.clamp(1, 16);
        let mut draw_engine = DrawEngine::new(Arc::clone(&dev), aniso, arena.vk_buffer())
            .map_err(|e| VkInitError::DeviceCreateFailed(e, "draw engine init".to_owned()))?;

        let builder = draw_engine.pipe_builder();
        let b_compat = Arc::clone(&compat);
        let b_pcache = Arc::clone(&pcache);
        let b_gpl = Arc::clone(&gpl);
        let b_compiler = Arc::clone(&compiler);
        let build_fn = Arc::new(move |key_bytes: &[u8], vsh_tokens: &[u32], cache_only: bool| {
            let env = PipeBuildEnv {
                compat: &b_compat,
                pcache: &b_pcache,
                gpl: Some(&b_gpl),
                compiler: b_compiler.as_ref(),
            };
            builder.build_specialized(&env, key_bytes, vsh_tokens, cache_only)
        });
        let interpreters_ok = draw_engine.interpreters_available(&gpl);
        let pipe_async = PipeAsync::new(config.pipe_opts, interpreters_ok, build_fn);
        {
            let destroy_dev = Arc::clone(&dev);
            pipe_async.set_destroy_pipe(Some(Arc::new(move |pipe| {
                if pipe != vk::Pipeline::null() {
                    // SAFETY: Pipeline was never bound to any command buffer.
                    unsafe {
                        destroy_dev.device().destroy_pipeline(pipe, None);
                    }
                }
            })));
        }

        let stop = Arc::new(AtomicBool::new(false));
        let uber_warm = if pipe_async.mode() == crate::vk::pipeasync::PipeMode::Hybrid {
            let warm_builder = draw_engine.pipe_builder();
            let warm_compat = Arc::clone(&compat);
            let warm_pcache = Arc::clone(&pcache);
            let warm_gpl = Arc::clone(&gpl);
            let warm_compiler = Arc::clone(&compiler);
            let warm_stop = Arc::clone(&stop);
            std::thread::Builder::new()
                .name("hle.uberwarm".to_owned())
                .spawn(move || {
                    let env = PipeBuildEnv {
                        compat: &warm_compat,
                        pcache: &warm_pcache,
                        gpl: Some(&warm_gpl),
                        compiler: warm_compiler.as_ref(),
                    };
                    warm_builder.prewarm_uber(&env, &warm_stop);
                })
                .ok()
        } else {
            None
        };

        let prebuild_progress = Arc::new((AtomicU32::new(0), AtomicU32::new(0)));
        if pipe_async.is_prebuild() {
            let recipes = pcache.read_recipes();
            let total = recipes.len().min(MAX_PREBUILD_RECIPES) as u32;
            prebuild_progress.1.store(total, Ordering::Relaxed);
            if total > 0 {
                let built = pipe_async.prebuild(&recipes, MAX_PREBUILD_RECIPES);
                for (h, p) in built {
                    draw_engine.insert_prebuilt(h, p);
                }
                prebuild_progress.0.store(total, Ordering::Relaxed);
            }
        }

        let stage_bytes = if dev.caps().bc { STAGE_BUF_BYTES_BC } else { STAGE_BUF_BYTES_NOBC };
        let stage_buf = match MappedBuffer::new_arena(
            Arc::clone(&dev),
            stage_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        ) {
            Ok(b) => b,
            Err(e) => {
                stop.store(true, Ordering::Release);
                if let Some(h) = uber_warm {
                    let _ = h.join();
                }
                return Err(VkInitError::DeviceCreateFailed(e, "staging buffer init".to_owned()));
            }
        };
        let land_buf = MappedBuffer::new_landing(Arc::clone(&dev), LAND_BUF_BYTES).map(Arc::new);

        let frames = match create_frame_slots(&dev) {
            Ok(f) => f,
            Err(e) => {
                stop.store(true, Ordering::Release);
                if let Some(h) = uber_warm {
                    let _ = h.join();
                }
                return Err(VkInitError::DeviceCreateFailed(e, "command pool init".to_owned()));
            }
        };

        let query_pool = if dev.caps().host_query_reset {
            let qci = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::OCCLUSION)
                .query_count(VIS_SLOTS);
            // SAFETY: Valid occlusion query pool creation on live device.
            let pool = unsafe { dev.device().create_query_pool(&qci, None) }
                .unwrap_or(vk::QueryPool::null());
            if pool != vk::QueryPool::null() {
                // SAFETY: `host_query_reset` is enabled on `dev`.
                unsafe {
                    dev.device().reset_query_pool(pool, 0, VIS_SLOTS);
                }
            }
            pool
        } else {
            vk::QueryPool::null()
        };

        let render_scale = Arc::new(AtomicU8::new(scale));
        let anisotropy = Arc::new(AtomicU8::new(aniso));
        let swap_count = Arc::new(AtomicU64::new(0));
        let gamma_seq = Arc::new(AtomicU32::new(0));
        let running = Arc::new(AtomicBool::new(true));
        let batch_stats = Arc::new(Mutex::new(BatchStats::default()));
        let back_stats = Arc::new(Mutex::new(VkBackStats::default()));
        let vis_pend_count = Arc::new(AtomicU32::new(0));
        let pend_urgent = Arc::new(AtomicBool::new(false));
        let cmd_waker = consumer.waker();

        {
            let disp = Arc::clone(&display);
            let vis_pend = Arc::clone(&vis_pend_count);
            let waker = cmd_waker.clone();
            timeline.install_hooks(TimelineLandHooks {
                land_buf: land_buf.clone(),
                guest_ram: config.guest_ram,
                on_land_note: config.on_land_note,
                on_land_swizzled: config.on_land_swizzled,
                on_land_guest_copy: config.on_land_guest_copy,
                on_page_hot: config.on_page_hot,
                on_complete: Some(Arc::new(move |completed: u64| {
                    disp.on_complete(completed, crate::os::monotonic_ns());
                    if vis_pend.load(Ordering::Acquire) > 0 {
                        waker.wake();
                    }
                })),
            });
            timeline.start_watcher(Arc::clone(&dev));
        }

        let worker_shared = SharedState {
            dev: Arc::clone(&dev),
            guest_ram_vk: guest_ram_vk.clone(),
            guest_ram: config.guest_ram,
            display: Arc::clone(&display),
            timeline: Arc::clone(&timeline),
            compat: Arc::clone(&compat),
            pcache: Arc::clone(&pcache),
            gpl: Arc::clone(&gpl),
            compiler: Arc::clone(&compiler),
            render_scale: Arc::clone(&render_scale),
            anisotropy: Arc::clone(&anisotropy),
            swap_count: Arc::clone(&swap_count),
            gamma_seq: Arc::clone(&gamma_seq),
            running: Arc::clone(&running),
            stop: Arc::clone(&stop),
            batch_stats: Arc::clone(&batch_stats),
            back_stats: Arc::clone(&back_stats),
            vis_pend_count,
            pend_urgent: Arc::clone(&pend_urgent),
            on_vis_report: config.on_vis_report,
        };

        let worker = RenderWorker {
            shared: worker_shared,
            arena,
            surf_pool: SurfPool::new(u32::from(scale)),
            retire: RetireQueue::new(64),
            gamma_pass: GammaPass::new(vk::Format::B8G8R8A8_UNORM),
            zread_pass: ZReadPass::new(),
            masked_clear: MaskedClearPass::new(),
            draw_engine,
            pipe_async,
            frames,
            cur_slot: 0,
            submit_seq: 1,
            pend_value: 0,
            pend_count: 0,
            pend_since_ns: 0,
            stage_buf,
            stage_off: 0,
            land_buf,
            land_off: 0,
            vis: VisState::new(query_pool),
            rt_id: 0,
            ds_id: 0,
            present_id: 0,
            disp_w: 640,
            disp_h: 480,
            viewport: HleCmdViewport { w: 640, h: 480, maxz: 1.0, ..Default::default() },
            pass_open: false,
            zeq_wgen: 0,
            pending_clear: PendingClear::default(),
            pending_zwrite: None,
            more_head: None,
            last_swap_written_ns: 0,
            gamma_active: false,
            gamma_ramp: identity_gamma_ramp(),
            overlay: HleCmdOverlay::default(),
            overlay_tex: OverlayTex::default(),
            stats: VkBackStats::default(),
            epoch: Instant::now(),
            ahead: AheadCursor::default(),
            uber_warm,
        };

        let handle = thread::Builder::new()
            .name("hle.render".to_owned())
            .spawn(move || worker.run(consumer))
            .map_err(|_| {
                VkInitError::DeviceCreateFailed(
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                    "spawn hle.render".to_owned(),
                )
            })?;

        Ok(Self {
            dev,
            guest_ram_vk,
            display,
            timeline,
            compat,
            pcache,
            gpl,
            render_scale,
            anisotropy,
            swap_count,
            gamma_seq,
            running,
            stop,
            batch_stats,
            back_stats,
            prebuild_progress,
            cmd_waker,
            pend_urgent,
            thread: Mutex::new(Some(handle)),
        })
    }

    /// Wakes the render thread if it is sleeping (flushing lazily committed draws).
    #[inline]
    pub fn kick(&self) {
        self.cmd_waker.wake_if_sleeping();
    }

    /// Marks any pending coalesced kick boundary urgent and wakes the render
    /// thread immediately so blocked waiters do not pay the brief wait or
    /// coalescing delay.
    #[inline]
    pub fn urgent(&self) {
        self.pend_urgent.store(true, Ordering::Release);
        self.cmd_waker.wake();
    }

    /// Returns the owned Vulkan device.
    #[inline]
    #[must_use]
    pub fn device(&self) -> &Arc<VkDevice> {
        &self.dev
    }

    /// Returns the optional zero-copy guest RAM Vulkan buffer.
    #[inline]
    #[must_use]
    pub fn guest_ram_vk(&self) -> Option<&Arc<GuestRamVk>> {
        self.guest_ram_vk.as_ref()
    }

    /// Returns the display image ring.
    #[inline]
    #[must_use]
    pub fn display(&self) -> &Arc<DisplayRing> {
        &self.display
    }

    /// Returns the submission timeline tracker.
    #[inline]
    #[must_use]
    pub fn timeline(&self) -> &Arc<Timeline> {
        &self.timeline
    }

    /// Returns the Vulkan 1.1 compatibility render helper.
    #[inline]
    #[must_use]
    pub fn compat(&self) -> &Arc<CompatRender> {
        &self.compat
    }

    /// Returns the pipeline and SPIR-V disk cache.
    #[inline]
    #[must_use]
    pub fn pcache(&self) -> &Arc<PipelineCache> {
        &self.pcache
    }

    /// Returns the graphics pipeline library cache.
    #[inline]
    #[must_use]
    pub fn gpl(&self) -> &Arc<GplCache> {
        &self.gpl
    }

    /// Returns a snapshot of draw-batching counters.
    #[must_use]
    pub fn batch_stats(&self) -> BatchStats {
        match self.batch_stats.lock() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        }
    }

    /// Returns a snapshot of backend command and submission counters.
    #[must_use]
    pub fn stats(&self) -> VkBackStats {
        match self.back_stats.lock() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        }
    }

    /// Returns the total number of completed swaps.
    #[inline]
    #[must_use]
    pub fn swap_count(&self) -> u64 {
        self.swap_count.load(Ordering::Relaxed)
    }

    /// Returns `(completed, total)` startup recipe prebuild counts.
    #[inline]
    #[must_use]
    pub fn prebuild_progress(&self) -> (u32, u32) {
        (
            self.prebuild_progress.0.load(Ordering::Relaxed),
            self.prebuild_progress.1.load(Ordering::Relaxed),
        )
    }

    /// Returns `true` while the render thread is actively running.
    #[inline]
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Flushes `VkPipelineCache` and SPIR-V packs to disk immediately.
    pub fn save_caches(&self) {
        self.pcache.save_async(&self.dev, true);
        let _ = self.pcache.wait_writes(std::time::Duration::from_secs(5));
    }

    /// Updates the live internal resolution scale (`1..=8`, clamped).
    #[inline]
    pub fn set_render_scale(&self, scale: u8) {
        self.render_scale.store(scale.clamp(1, 8), Ordering::Relaxed);
    }

    /// Returns the configured internal resolution scale (`1..=8`).
    #[inline]
    #[must_use]
    pub fn render_scale(&self) -> u8 {
        self.render_scale.load(Ordering::Relaxed)
    }

    /// Updates the live anisotropic filtering cap (`1..=16`, clamped).
    #[inline]
    pub fn set_anisotropy(&self, aniso: u8) {
        self.anisotropy.store(aniso.clamp(1, 16), Ordering::Relaxed);
    }

    /// Returns the configured anisotropic filtering cap (`1..=16`).
    #[inline]
    #[must_use]
    pub fn anisotropy(&self) -> u8 {
        self.anisotropy.load(Ordering::Relaxed)
    }

    /// Returns the gamma update sequence counter (odd while applying, even once
    /// active on the display ring).
    #[inline]
    #[must_use]
    pub fn test_gamma_seq(&self) -> u32 {
        self.gamma_seq.load(Ordering::Acquire)
    }

    /// Uploads an RGBA8 test image into a [`DisplayRing`] slot and publishes it
    /// as the ready front frame (used by presentation and sharing tests).
    pub fn show_test_picture(&self, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("test picture dimensions must be non-zero".to_owned());
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "test picture dimensions overflow".to_owned())?;
        if rgba.len() < expected {
            return Err(format!("expected at least {expected} RGBA bytes, got {}", rgba.len()));
        }

        let slot = self
            .display
            .acquire_write_slot(Some(&self.dev), width, height, 0, None)
            .map_err(|e| format!("acquire display slot failed: {e:?}"))?;

        let stage = MappedBuffer::new_arena(
            Arc::clone(&self.dev),
            expected as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )
        .map_err(|e| format!("staging buffer failed: {e:?}"))?;

        // Convert RGBA8 input to display slot's B8G8R8A8_UNORM layout.
        // SAFETY: `stage` has at least `expected` mapped bytes.
        let dst_bytes = unsafe { std::slice::from_raw_parts_mut(stage.as_mut_ptr(), expected) };
        let (src_px, _) = rgba[..expected].as_chunks::<4>();
        let (dst_px, _) = dst_bytes.as_chunks_mut::<4>();
        for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
            *d = [s[2], s[1], s[0], s[3]];
        }
        stage.flush(0, expected as u64);

        let d = self.dev.device();
        let pci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.dev.queue_family());
        // SAFETY: Valid one-shot command pool creation.
        let pool = unsafe { d.create_command_pool(&pci, None) }
            .map_err(|e| format!("create_command_pool failed: {e:?}"))?;
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: Valid allocation from `pool`.
        let cb = match unsafe { d.allocate_command_buffers(&ai) } {
            Ok(mut v) => v.pop().unwrap_or(vk::CommandBuffer::null()),
            Err(e) => {
                // SAFETY: Cleaning up pool on failure.
                unsafe { d.destroy_command_pool(pool, None) };
                return Err(format!("allocate_command_buffers failed: {e:?}"));
            }
        };
        let fci = vk::FenceCreateInfo::default();
        // SAFETY: Valid fence creation.
        let fence = match unsafe { d.create_fence(&fci, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: Cleaning up pool on failure.
                unsafe { d.destroy_command_pool(pool, None) };
                return Err(format!("create_fence failed: {e:?}"));
            }
        };

        let bi = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: width,
            buffer_image_height: height,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D { width, height, depth: 1 },
        };

        // SAFETY: Recording one-shot transfer into acquired display slot image.
        let rec_res = unsafe {
            d.begin_command_buffer(cb, &bi).and_then(|()| {
                cmd_transition_image(
                    &self.dev,
                    &self.compat,
                    cb,
                    slot.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                d.cmd_copy_buffer_to_image(
                    cb,
                    stage.buffer(),
                    slot.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                cmd_transition_image(
                    &self.dev,
                    &self.compat,
                    cb,
                    slot.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                d.end_command_buffer(cb)
            })
        };
        if let Err(e) = rec_res {
            // SAFETY: Cleaning up one-shot pool and fence on error.
            unsafe {
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            return Err(format!("record test picture failed: {e:?}"));
        }

        let submit_res = {
            let _q = self.dev.lock_queue();
            let cbs = [cb];
            let si = vk::SubmitInfo::default().command_buffers(&cbs);
            // SAFETY: Queue lock held; `cb` and `fence` valid.
            unsafe { d.queue_submit(self.dev.queue(), &[si], fence) }
        };
        let wait_res = submit_res.and_then(|()| {
            // SAFETY: `fence` was submitted above.
            unsafe { d.wait_for_fences(&[fence], true, 5_000_000_000) }
        });

        // SAFETY: Wait completed (or submit failed); safe to destroy one-shot
        // pool and fence.
        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        wait_res.map_err(|e| format!("submit/wait test picture failed: {e:?}"))?;

        let val = self.timeline.next_signal(0);
        self.timeline.publish_host(&self.dev, val);
        let swap_id = (self.swap_count.fetch_add(1, Ordering::Relaxed) + 1) as u32;
        self.display.publish_front(slot.slot, val, swap_id, true);
        Ok(())
    }

    /// Signals the render thread to stop, joins it, and destroys shared Vulkan
    /// infrastructure (`GplCache`, `CompatRender`, `DisplayRing`, `Timeline`,
    /// `PipelineCache`). Safe to call more than once.
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.cmd_waker.wake();
        let handle = match self.thread.lock() {
            Ok(mut g) => g.take(),
            Err(p) => p.into_inner().take(),
        };
        if let Some(h) = handle {
            let _ = h.join();
            {
                let _q = self.dev.lock_queue();
                // SAFETY: Render thread has exited; wait idle before final teardown.
                unsafe {
                    let _ = self.dev.device().device_wait_idle();
                }
            }
            self.timeline.stop_watcher();
            // SAFETY: Render and timeline threads exited and device is idle.
            unsafe {
                self.gpl.destroy(&self.dev);
                self.compat.destroy(&self.dev);
                self.display.destroy(&self.dev);
                self.timeline.destroy(&self.dev);
                self.pcache.destroy_shared(&self.dev);
            }
        }
    }
}

impl Drop for VkBack {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn identity_gamma_ramp() -> [[u8; 256]; 3] {
    let mut ramp = [[0u8; 256]; 3];
    for i in 0..256 {
        let v = i as u8;
        ramp[0][i] = v;
        ramp[1][i] = v;
        ramp[2][i] = v;
    }
    ramp
}

fn create_frame_slots(dev: &VkDevice) -> Result<[FrameSlot; FRAMES_IN_FLIGHT], vk::Result> {
    let d = dev.device();
    let mut slots: Vec<FrameSlot> = Vec::with_capacity(FRAMES_IN_FLIGHT);
    for _ in 0..FRAMES_IN_FLIGHT {
        let pci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(dev.queue_family());
        // SAFETY: Valid command pool creation on live device.
        let pool = unsafe { d.create_command_pool(&pci, None) }?;
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: Valid primary command buffer allocation.
        let cb = match unsafe { d.allocate_command_buffers(&ai) } {
            Ok(mut v) => v.pop().unwrap_or(vk::CommandBuffer::null()),
            Err(e) => {
                // SAFETY: Cleaning up on error.
                unsafe {
                    d.destroy_command_pool(pool, None);
                    for s in &slots {
                        d.destroy_fence(s.fence, None);
                        d.destroy_command_pool(s.pool, None);
                    }
                }
                return Err(e);
            }
        };
        let fci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        // SAFETY: Valid fence creation.
        let fence = match unsafe { d.create_fence(&fci, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: Cleaning up on error.
                unsafe {
                    d.destroy_command_pool(pool, None);
                    for s in &slots {
                        d.destroy_fence(s.fence, None);
                        d.destroy_command_pool(s.pool, None);
                    }
                }
                return Err(e);
            }
        };
        slots.push(FrameSlot { pool, cb, fence, value: 0, recording: false });
    }
    Ok(slots.try_into().unwrap_or_else(|_| unreachable!()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::gamma::{GAMMA_FS_GLSL, GAMMA_VS_GLSL, MIX_FS_GLSL};
    use crate::vk::zread::{ZREAD_FS_GLSL, ZWRITE_FS_GLSL};

    #[test]
    fn spv_compiler_compiles_gamma_and_zread_for_vk11_and_vk13() {
        for vk13 in [false, true] {
            let compiler = SpvCompiler::new(vk13);
            let vs = compiler
                .compile(HleShaderStage::Vertex, GAMMA_VS_GLSL)
                .expect("GAMMA_VS_GLSL should compile");
            assert_eq!(vs.first().copied(), Some(0x0723_0203));

            let fs = compiler
                .compile(HleShaderStage::Fragment, GAMMA_FS_GLSL)
                .expect("GAMMA_FS_GLSL should compile");
            assert_eq!(fs.first().copied(), Some(0x0723_0203));

            let mix = compiler
                .compile(HleShaderStage::Fragment, MIX_FS_GLSL)
                .expect("MIX_FS_GLSL should compile");
            assert_eq!(mix.first().copied(), Some(0x0723_0203));

            let zr = compiler
                .compile(HleShaderStage::Fragment, ZREAD_FS_GLSL)
                .expect("ZREAD_FS_GLSL should compile");
            assert_eq!(zr.first().copied(), Some(0x0723_0203));

            let zw = compiler
                .compile(HleShaderStage::Fragment, ZWRITE_FS_GLSL)
                .expect("ZWRITE_FS_GLSL should compile");
            assert_eq!(zw.first().copied(), Some(0x0723_0203));
        }
    }

    #[test]
    fn identity_gamma_ramp_matches_indices() {
        let ramp = identity_gamma_ramp();
        for ch in &ramp {
            assert_eq!(ch[0], 0);
            assert_eq!(ch[127], 127);
            assert_eq!(ch[255], 255);
        }
    }
}

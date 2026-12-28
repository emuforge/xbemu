//! NV2A GPU: the register front end and the push-buffer Vulkan renderer, in
//! pure Rust.
//!
//! A title's Direct3D drives the NV2A directly: it writes registers in the
//! 16 MiB window at physical `0xFD00_0000` and fills a push buffer in guest
//! RAM. This crate is that device.
//!
//! * [`nv2a`] and [`timing`] are the registers as the guest sees them, the
//!   interrupt line, the vertical blank and flip pacing.
//! * `hle`, `pb`, `shader`, `tex`, `vsh_cpu`, and `vk` decode channel 0's
//!   push buffer, track render-target coherence, compile NV2A shaders to
//!   SPIR-V, and render with Vulkan (`ash`).
//! * [`present`] holds presentation settings, overlay validation, and
//!   frame-rate counters.
//! * [`share`] gives the picture to a front end that draws it itself: in
//!   buffers its OpenGL imports, or as pixels.
//!
//! # Use
//!
//! The machine creates one [`Gpu`] ([`Gpu::new`]), maps the register window
//! and forwards guest accesses to [`Gpu::mmio_read`] / [`Gpu::mmio_write`],
//! wires its write tracker to [`MemEvents`], and calls [`Gpu::title_start`]
//! once the XBE is mapped. The front end draws the picture itself via
//! [`Gpu::shared_picture`] or [`Gpu::read_picture`], woken by
//! [`Gpu::set_frame_waker`].
//!
//! # Threads
//!
//! | Thread | Created by | Does |
//! |---|---|---|
//! | guest CPU | the machine | `mmio_read`/`mmio_write`, `title_start`, the [`MemEvents`] callbacks from page faults |
//! | `nv2a-vblank` | [`Gpu::new`] | raises the vertical blank every frame of the video mode on the host clock |
//! | `nv2a-ptimer` | [`Gpu::new`] | PTIMER's alarm interrupt on the guest's clock |
//! | decode (`hle-pb`), render (`hle.render`), pipeline workers | the renderer, at `title_start` | the push buffer to Vulkan |
//!
//! Every method of [`Gpu`], [`Presenter`] and [`MemEvents`] may be called
//! from any thread unless its documentation names one.

mod engine;
pub mod headless;
#[expect(
    dead_code,
    reason = "internal HLE module exposes complete hardware/API surface and unit-tested helpers"
)]
mod hle;
pub mod host;
pub mod nv2a;
mod os;
#[expect(
    dead_code,
    reason = "internal push-buffer module exposes complete hardware/API surface and unit-tested helpers"
)]
mod pb;
pub mod present;
pub mod regs;
#[expect(
    dead_code,
    reason = "internal shader module exposes complete hardware/API surface and unit-tested helpers"
)]
mod shader;
pub mod share;
#[expect(
    dead_code,
    reason = "internal texture module exposes complete NV2A format table and unit-tested helpers"
)]
mod tex;
pub mod timing;
#[expect(
    dead_code,
    reason = "internal Vulkan module exposes complete backend API surface and unit-tested helpers"
)]
mod vk;
#[expect(
    dead_code,
    reason = "internal VSH CPU module exposes complete NV2A ISA surface and unit-tested helpers"
)]
mod vsh_cpu;

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use xb_types::irq::IrqHub;
use xb_types::settings::{Aspect, Settings};

#[cfg(target_os = "macos")]
pub use forge_gpu_picture::Frame as GpuPicture;
pub use headless::HeadlessSurface;
pub use host::{
    CpuRegs, DiscStats, GpuHost, StaleNeighbour, SurfaceProvider, VkInstance, VkSurfaceKHR,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use os::vulkan_libraries;
pub use present::{FrameStats, OverlayImage};
#[cfg(target_os = "android")]
pub use share::AhbPicture;
pub use share::SharedPicture;
#[cfg(unix)]
pub use share::{DmabufFrame, Shared, SharedBuffer};

use engine::EngineShared;
use hle::mem::StaleNeighbourKind;
use nv2a::lock;
use pb::pbstate::{FullPbState, PBD_STATE_TAG, PBD_STATE_VERSION};
use present::{PresentSettings, PresentShared};
use vk::pipeasync::{PipeMode, PipeOptions};

/// Physical address of the register window.
pub const NV2A_MMIO_BASE: u32 = 0xFD00_0000;
/// Size of the register window.
pub const NV2A_MMIO_SIZE: u32 = regs::NV2A_SIZE;

/// How the renderer builds the pipelines (shaders) a title needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShaderMode {
    /// Each new pipeline is compiled when first drawn with; the frame waits.
    Sync,
    /// New pipelines compile on worker threads; draws that need one are
    /// skipped until it is ready.
    Async,
    /// New pipelines compile on worker threads while interpreter pipelines
    /// draw in their place. The default.
    #[default]
    Hybrid,
}

/// Configuration of a [`Gpu`]. The fields marked "at run time" can be changed
/// later through the `set_*` methods.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuConfig {
    /// Rendering resolution as a multiple of the title's own, 1 to 4. At run
    /// time: takes effect when the title next creates or resets its Direct3D
    /// device.
    pub render_scale: u8,
    /// Forced anisotropic filtering: 0 (the title's own) or 2, 4, 8, 16. At
    /// run time: applies to samplers created afterwards.
    pub anisotropy: u8,
    /// Wait for the display's vertical sync when presenting. At run time.
    pub vsync: bool,
    /// Picture shape. At run time.
    pub aspect: Aspect,
    /// FXAA over each frame. At run time.
    pub fxaa: bool,
    /// Frame rate in the window's corner. At run time.
    pub show_fps: bool,
    /// How pipelines are built. Fixed at creation.
    pub shaders: ShaderMode,
    /// Build the pipelines recorded in earlier runs of the title before it
    /// starts. Fixed at creation.
    pub prebuild_shaders: bool,
    /// Where the renderer keeps its caches (`hle_pipeline_cache/`,
    /// `hle_pipelines/`, `hle_spirv/`, `gpu_precision.txt`). Created if
    /// missing.
    pub cache_dir: PathBuf,
}

impl GpuConfig {
    /// The configuration for the core's `settings`, caches under `cache_dir`.
    #[must_use]
    pub fn from_settings(settings: &Settings, cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            render_scale: settings.render_scale,
            anisotropy: settings.anisotropy,
            vsync: settings.vsync,
            aspect: settings.aspect,
            fxaa: settings.fxaa,
            show_fps: settings.show_fps,
            shaders: ShaderMode::default(),
            prebuild_shaders: settings.prebuild_shaders,
            cache_dir: cache_dir.into(),
        }
    }
}

/// Why a [`Gpu`] could not be created.
#[derive(Debug)]
pub enum GpuError {
    /// This process already has an active GPU.
    AlreadyCreated,
    /// The cache directory could not be created.
    CacheDir(std::io::Error),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyCreated => f.write_str("a GPU already exists in this process"),
            Self::CacheDir(e) => write!(f, "the GPU cache directory is unusable: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Whose fault a [`Fatal`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FatalKind {
    /// The Vulkan driver lacks what the renderer needs, or there is none.
    Driver,
    /// The title cannot be rendered (no usable XBE in memory).
    Title,
    /// The driver lost the device while the title ran.
    GpuLost,
}

/// Why nothing (more) can be drawn. The text is written for the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fatal {
    /// Whose fault.
    pub kind: FatalKind,
    /// What happened.
    pub text: String,
}

impl std::fmt::Display for Fatal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for Fatal {}

/// What the renderer read from the booted XBE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleInfo {
    /// The certificate's title id.
    pub title_id: u32,
    /// The XBE's time stamp (with the id it names the title's shader caches).
    pub timedate: u32,
}

/// Counters of a running [`Gpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuStats {
    /// Frames the render thread finished (the title's swaps).
    pub frames: u64,
    /// Frames that became the picture on screen.
    pub flips: u64,
    /// Frames replaced before they were shown.
    pub dropped: u64,
    /// Refreshes the presenter drew into the window.
    pub presents: u64,
    /// Vertical blanks raised.
    pub vblanks: u64,
    /// Frame rate figures from the presenter.
    pub frame: FrameStats,
    /// Pipelines the start-up prebuild has built, and how many it will
    /// (0 and 0 when none runs).
    pub prebuild: (u32, u32),
    /// What the title's draws cost the renderer.
    pub draws: DrawStats,
}

/// Counts of the title's draws since boot, for judging the cost per draw.
///
/// A draw is cheapest when it shares the previous draw's constants block
/// and is joined with its neighbours into one host draw; a title whose draws
/// do neither pays for each one on the decoder and the render thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawStats {
    /// Draws the decoder emitted.
    pub draws: u64,
    /// Of them, draws that reused the previous draw's constants block.
    pub shared_constants: u64,
    /// Draws the back end joined into batches.
    pub joined: u64,
    /// The batches they were joined into.
    pub batches: u64,
}

/// The NV2A. One active instance per process.
pub struct Gpu {
    shared: Arc<EngineShared>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Gpu {
    /// Creates the GPU: the register front end, its vblank and alarm
    /// threads, and the renderer's host side. No Vulkan yet; the device is
    /// created at [`Gpu::title_start`].
    ///
    /// `host` is the machine; `ram` and `ram_size` are the host's view of
    /// guest physical RAM (the mapping `xb_types::mem::PhysMem` reads).
    /// `irq` is the machine's interrupt hub; the GPU drives `Irq::Gpu`.
    /// `surface` is kept for API compatibility; front ends render through
    /// [`Gpu::shared_picture`] or [`Gpu::read_picture`].
    ///
    /// The vblank starts at once. Call [`Gpu::set_paused`] to hold it.
    ///
    /// # Errors
    ///
    /// [`GpuError::AlreadyCreated`] on a second active GPU in one process;
    /// [`GpuError::CacheDir`] if `config.cache_dir` cannot be created.
    ///
    /// # Safety
    ///
    /// `ram` must be valid for reads and writes of `ram_size` bytes from any
    /// thread until [`Gpu::shutdown`] completes (or `Gpu` is dropped). The
    /// mapping must tolerate those accesses racing with the guest's (a shared
    /// memory mapping does).
    pub unsafe fn new(
        host: Arc<dyn GpuHost>,
        ram: *mut u8,
        ram_size: u32,
        irq: Arc<IrqHub>,
        config: GpuConfig,
        _surface: Option<Arc<dyn SurfaceProvider>>,
    ) -> Result<Self, GpuError> {
        std::fs::create_dir_all(&config.cache_dir).map_err(GpuError::CacheDir)?;

        let present =
            PresentShared::new(PresentSettings::new(config.aspect, config.fxaa, config.show_fps));
        let pipe_opts = PipeOptions::from_mode(
            match config.shaders {
                ShaderMode::Sync => PipeMode::Sync,
                ShaderMode::Async => PipeMode::Async,
                ShaderMode::Hybrid => PipeMode::Hybrid,
            },
            config.prebuild_shaders,
        );
        // SAFETY: Caller's contract guarantees `ram` is valid for `ram_size`
        // bytes across all GPU threads until shutdown.
        let shared = unsafe {
            EngineShared::new(
                host,
                ram,
                ram_size,
                irq,
                config.cache_dir.clone(),
                clamp_scale(config.render_scale),
                clamp_anisotropy(config.anisotropy),
                config.vsync,
                pipe_opts,
                present,
            )?
        };
        log::debug!(
            target: "gpu",
            "nv2a: {} MiB, render scale {}x, caches in {}",
            ram_size >> 20,
            shared.render_scale.load(Ordering::Relaxed),
            config.cache_dir.display(),
        );

        let spawn = |name: &str, body: fn(&EngineShared)| {
            let s = Arc::clone(&shared);
            std::thread::Builder::new()
                .name(name.into())
                .spawn(move || {
                    xb_types::thread::pacing();
                    body(&s);
                })
                .expect("spawning a GPU timer thread")
        };
        let threads = vec![
            spawn("nv2a-vblank", |s| s.nv.run_vblank()),
            spawn("nv2a-ptimer", |s| s.nv.run_alarm()),
        ];
        Ok(Self { shared, threads: Mutex::new(threads) })
    }

    // ---- the guest's register accesses ----

    /// A guest read of `size` (1, 2 or 4) bytes at `offset` within the
    /// register window. Guest-CPU thread. Never blocks.
    #[inline]
    #[must_use]
    pub fn mmio_read(&self, offset: u32, size: u8) -> u32 {
        self.shared.nv.mmio_read(offset, size)
    }

    /// The parts of the register window a CPU backend may let the guest
    /// read directly: `(offset, length, host address)`; see
    /// `Nv2a::read_through`. The memory lives as long as the GPU.
    #[must_use]
    pub fn read_through(&self) -> Vec<(u32, u32, *const u8)> {
        self.shared.nv.read_through()
    }

    /// A guest write of the low `size` (1, 2 or 4) bytes of `value` at
    /// `offset` within the register window. Guest-CPU thread.
    ///
    /// A write to channel 0's DMA_PUT (`0x800040`) is the kick: the decoder
    /// takes the push buffer up to there. It can call
    /// [`GpuHost::frame_wait`] before it returns.
    #[inline]
    pub fn mmio_write(&self, offset: u32, size: u8, value: u32) {
        self.shared.nv.mmio_write(offset, size, value);
    }

    // ---- the title ----

    /// The title's XBE is mapped at `0x0001_0000` and its code is about to
    /// run: the renderer reads its headers through [`GpuHost::va_read`],
    /// creates the Vulkan device, builds the title's recorded pipelines (if
    /// configured; this can take seconds, [`Gpu::stats`] reports progress)
    /// and takes over channel 0's push buffer. Call on the guest-CPU thread
    /// before the first guest instruction.
    ///
    /// # Errors
    ///
    /// A [`Fatal`] when the title cannot be drawn: no Vulkan driver or one
    /// that lacks what the renderer needs ([`FatalKind::Driver`]), or no
    /// readable XBE ([`FatalKind::Title`]). The same value is kept for
    /// [`Gpu::fatal`].
    pub fn title_start(&self) -> Result<TitleInfo, Fatal> {
        let info = self.shared.title_start()?;
        log::debug!(target: "gpu", "title {:08x} in push-buffer mode", info.title_id);
        Ok(info)
    }

    /// The kernel's `AvSetDisplayMode(…, Mode, Format, Pitch, FrameBuffer)`:
    /// the video mode's refresh rate (bit 30 of `mode`: the 50 Hz modes)
    /// sets the vblank period, and the decoder's display takes its size from
    /// the frame buffer's pitch and format. A `mode` of 0 is ignored, as in
    /// the kernel.
    pub fn av_set_display_mode(&self, mode: u32, format: u32, pitch: u32, frame_buffer: u32) {
        if mode == 0 {
            return;
        }
        let hz = if mode & 0x4000_0000 != 0 { 50 } else { 60 };
        log::debug!(
            target: "gpu",
            "av: display mode {mode:08x} format {format:08x} pitch {pitch} fb {frame_buffer:08x} ({hz} Hz)"
        );
        self.shared.nv.set_refresh(hz);
        self.shared.nv.set_av_mode(mode);
        let width = self.shared.nv.av_mode_width();
        self.shared.set_display_mode(pitch, format, hz, width);
        if let Some(pm) = self.shared.pb_mode() {
            pm.display_mode(pitch, format, hz, width);
            if frame_buffer != 0 {
                pm.display_fb(frame_buffer);
            }
        }
    }

    /// The AV mode word last set by [`Gpu::av_set_display_mode`] (0: none).
    /// On a standard-definition output bit 28 says the title asked for
    /// widescreen signalling.
    #[must_use]
    pub fn av_mode(&self) -> u32 {
        self.shared.nv.av_mode()
    }

    /// Records the picture shape the title asked Direct3D for
    /// (`D3DPRESENTFLAG_WIDESCREEN`), when the kernel finds it: `Some(true)`
    /// 16:9, `Some(false)` 4:3. The core may use [`Gpu::title_wide`] to pick
    /// an aspect setting.
    pub fn set_title_wide(&self, wide: Option<bool>) {
        self.shared.nv.set_av_title(match wide {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
    }

    /// What [`Gpu::set_title_wide`] recorded.
    #[must_use]
    pub fn title_wide(&self) -> Option<bool> {
        match self.shared.nv.av_title() {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    // ---- settings at run time ----

    /// Render scale, 1 to 4: what the renderer sizes its images by when it
    /// next makes its device. [`Gpu::rescale`] makes that now.
    pub fn set_render_scale(&self, scale: u8) {
        let clamped = clamp_scale(scale);
        self.shared.render_scale.store(clamped, Ordering::Relaxed);
        if let Some(back) = self.shared.vk_back() {
            back.set_render_scale(clamped);
        }
    }

    /// Applies a changed render scale to a running title: the renderer
    /// writes what it drew back to guest memory, forgets its targets and
    /// textures and makes them again at the scale from that memory. Call with
    /// the guest CPU paused; it waits up to a second for the decoder. False
    /// when the decoder did not come round in that time or no title runs.
    pub fn rescale(&self) -> bool {
        let Some(pm) = self.shared.pb_mode() else {
            return false;
        };
        pm.active() && pm.rescale(1_000_000_000)
    }

    /// Stops the push-buffer decoder between two passes for a savestate:
    /// everything it took is with the GPU, the GPU is done, and what it drew
    /// is back in guest memory. Call with the guest CPU paused, and
    /// [`Gpu::unpark`] after. False if the decoder did not stop in two
    /// seconds (nothing is parked then).
    pub fn park(&self) -> bool {
        let Some(pm) = self.shared.pb_mode() else {
            return true;
        };
        let parked = pm.park(false, 2_000_000_000);
        if !parked {
            pm.unpark();
        }
        parked
    }

    /// Lets a parked decoder go on.
    pub fn unpark(&self) {
        if let Some(pm) = self.shared.pb_mode() {
            pm.unpark();
        }
    }

    /// Writes what the GPU drew back to guest memory, the last writer last,
    /// for the title that comes after this one: a console that restarts
    /// keeps RAM. Call with the guest CPU stopped, before
    /// [`Gpu::title_stop`]. False if the decoder did not come round in two
    /// seconds; memory is then as it stands.
    pub fn write_back(&self) -> bool {
        let Some(pm) = self.shared.pb_mode() else {
            return true;
        };
        if !pm.active() {
            return true;
        }
        pm.keep(0, self.shared.nv.ram_size());
        pm.keep_wait(2_000_000_000)
    }

    /// Ends the title for a restart: the decoder stops, the GPU finishes,
    /// and the registers are as at power-on. The Vulkan device stays, and so
    /// does the last picture until the next title shows one. Call with the
    /// guest CPU stopped, and [`Gpu::title_start`] once the next title is in
    /// memory. From then on nothing of this title lands in guest memory.
    /// False if the decoder or the GPU did not finish in two seconds: its
    /// work could still land there, and no other title can start.
    pub fn title_stop(&self) -> bool {
        if !self.park() {
            return false;
        }
        let ok = self.shared.nv.restart(|| {
            self.shared.stop_pb_mode();
            self.shared.drain()
        });
        let bh = self.shared.barrier_host();
        self.shared.barrier.clear_stale(&bh);
        self.shared.barrier.report_reset(&bh);
        ok
    }

    /// Writes the pipeline cache and the record of the pipelines made, as
    /// [`Gpu::shutdown`] does, for a title that has ended. Call after
    /// [`Gpu::title_stop`] returned `true`. False if there was nothing to
    /// write: the renderer never ran, or it lost its device.
    pub fn save_caches(&self) -> bool {
        if self.shared.fatal_set.load(Ordering::Acquire) {
            return false;
        }
        let Some(back) = self.shared.vk_back() else {
            return false;
        };
        if !back.is_running() {
            return false;
        }
        back.save_caches();
        log::debug!(target: "gpu", "shader caches saved");
        true
    }

    /// Saves the GPU's state, or replaces it with the stream's: the
    /// register front end (`NV2A` v1) and the push-buffer decoder (`PBD ` v2).
    /// The decoder must be parked ([`Gpu::park`]). Loading, the decoder
    /// forgets its targets and textures and makes them again from guest
    /// memory, which the caller has already replaced.
    pub fn state(&self, io: &mut xb_types::state::StateIo) {
        let loading = io.loading();
        io.section(*b"NV2A", 1, |io, _| self.shared.nv.state(io));
        io.section(PBD_STATE_TAG, PBD_STATE_VERSION, |io, version| {
            if loading && version != PBD_STATE_VERSION {
                io.fail("the state's renderer part is of another format");
                return;
            }
            let pm = self.shared.pb_mode();
            let mut full = if loading {
                FullPbState::default()
            } else {
                pm.as_ref().and_then(|p| p.state_save()).unwrap_or_default()
            };
            full.state_body(io, version);
            if loading && io.failed().is_none() && full.active {
                if let Some(p) = pm {
                    if !p.state_load(&full) {
                        io.fail("the renderer could not restore the saved decoder state");
                    }
                } else {
                    io.fail("no active renderer decoder to restore saved state into");
                }
            }
        });
    }

    /// Forced anisotropic filtering (0, 2, 4, 8, 16): applies to samplers
    /// the renderer creates from now on.
    pub fn set_anisotropy(&self, level: u8) {
        let clamped = clamp_anisotropy(level);
        self.shared.anisotropy.store(clamped, Ordering::Relaxed);
        if let Some(back) = self.shared.vk_back() {
            back.set_anisotropy(clamped.max(1));
        }
    }

    /// Vertical sync preference.
    pub fn set_vsync(&self, on: bool) {
        self.shared.vsync.store(on, Ordering::Relaxed);
    }

    /// Picture shape.
    pub fn set_aspect(&self, aspect: Aspect) {
        self.shared.present.settings.set_aspect(aspect);
    }

    /// FXAA over each frame.
    pub fn set_fxaa(&self, on: bool) {
        self.shared.present.settings.set_fxaa(on);
    }

    /// The frame rate in the window's corner.
    pub fn set_show_fps(&self, on: bool) {
        self.shared.present.settings.set_show_fps(on);
    }

    /// Applies the run-time GPU settings of `settings` (render scale,
    /// anisotropy, vsync, aspect, FXAA, show-FPS).
    pub fn apply_settings(&self, settings: &Settings) {
        self.set_render_scale(settings.render_scale);
        self.set_anisotropy(settings.anisotropy);
        self.set_vsync(settings.vsync);
        self.set_aspect(settings.aspect);
        self.set_fxaa(settings.fxaa);
        self.set_show_fps(settings.show_fps);
    }

    // ---- pause, status, shutdown ----

    /// The guest is paused (`true`) or runs again: while paused no vblank is
    /// raised and PTIMER's alarm does not fire.
    pub fn set_paused(&self, paused: bool) {
        self.shared.nv.set_paused(paused);
    }

    /// The host display refreshed at `ns` (`CLOCK_MONOTONIC`), as a
    /// compositor's frame callback reports it. Optional: with these reports
    /// and a display whose refresh a frame is a whole multiple of, the
    /// vblank locks to the display. See [`timing`].
    pub fn display_vsync(&self, ns: u64) {
        self.shared.nv.display_vsync(ns);
    }

    /// The display mode's nominal refresh period in nanoseconds (0: unknown).
    pub fn display_nominal(&self, period_ns: u64) {
        self.shared.nv.display_nominal(period_ns);
    }

    /// Vertical blanks since creation (the video encoder's field bit is its
    /// lowest bit).
    #[must_use]
    pub fn vblank_count(&self) -> u64 {
        self.shared.nv.vblank_count()
    }

    /// Why nothing more can be drawn, once that is so: the renderer could
    /// not start, or the driver lost the device. Cheap to poll.
    #[must_use]
    pub fn fatal(&self) -> Option<Fatal> {
        if !self.shared.fatal_set.load(Ordering::Acquire) {
            return None;
        }
        lock(&self.shared.fatal).clone()
    }

    /// Counters and frame rate.
    #[must_use]
    pub fn stats(&self) -> GpuStats {
        let s = &self.shared;
        let mut st = GpuStats {
            vblanks: s.nv.vblank_count(),
            frame: s.present.stats(),
            ..GpuStats::default()
        };
        if let Some(back) = s.vk_back() {
            if back.is_running() {
                let d = back.display().stats();
                let b = back.batch_stats();
                st.frames = back.swap_count();
                st.flips = d.swaps;
                st.dropped = d.drops;
                st.draws.batches = b.batches;
                st.draws.joined = b.joined;
            }
            st.prebuild = back.prebuild_progress();
        }
        if let Some(pbd) = s.pb_draw_shared() {
            let dc = pbd.draw_counts();
            st.draws.draws = dc.draws;
            st.draws.shared_constants = pbd.const_reuses();
        }
        st
    }

    /// The handle the front end presents with.
    #[must_use]
    pub fn presenter(&self) -> Presenter {
        Presenter { shared: Arc::clone(&self.shared) }
    }

    /// The renderer's write-tracking callbacks, for the machine's tracker.
    #[must_use]
    pub fn mem_events(&self) -> MemEvents {
        MemEvents { shared: Arc::clone(&self.shared) }
    }

    // ---- pictures for a front end that draws them itself (`share`) ----

    /// The UUIDs of the renderer's Vulkan device and of its driver
    /// (`VkPhysicalDeviceIDProperties`), when it can share pictures with
    /// another API on the same GPU: its buffers and binary semaphores can be
    /// exported as opaque file descriptors. `None` before
    /// [`Gpu::title_start`] made the device, and on a device that cannot
    /// (llvmpipe exports binary semaphores only as sync files). A front end
    /// shares only with an OpenGL whose UUIDs are the same.
    #[must_use]
    pub fn uuids(&self) -> Option<([u8; 16], [u8; 16])> {
        share::uuids(&self.shared)
    }

    /// Turns sharing on ([`Gpu::shared_picture`]) or off. On: the first
    /// shared picture comes with a set of buffers. Off: the buffers are
    /// freed, so the front end must have stopped using them.
    ///
    /// # Errors
    ///
    /// On: the renderer does not run yet, or its device cannot share (the
    /// text says why). The pixels ([`Gpu::read_picture`]) work regardless.
    #[cfg(unix)]
    pub fn share_pictures(&self, on: bool) -> Result<(), String> {
        share::share_pictures(&self.shared, on)
    }

    /// The newest frame the title flipped to, through FXAA when it is on
    /// and the display's gamma ramp, written into one of the shared buffers
    /// by one pass on the GPU. **Not late:** the picture is the frame that
    /// is front now; the front end waits for it on the GPU (`ready`).
    /// `picture: None` is "the same as before": no new frame, and the FXAA
    /// setting and the ramp as they were (or no frame yet). [`Shared`] says
    /// what the front end has to do. Never blocks on the GPU; takes the
    /// renderer's queue lock for one submission. Counts the frame for
    /// [`FrameStats`]. One thread at a time.
    ///
    /// # Errors
    ///
    /// Sharing is not on, or the pass failed (the device was lost, or no
    /// memory for the buffers). The front end then turns sharing off and
    /// reads pixels.
    #[cfg(unix)]
    pub fn shared_picture(&self) -> Result<Shared, String> {
        share::shared_picture(&self.shared)
    }

    /// Exports the newest front frame into a linear RGBA8 DMA-BUF on the GPU (zero CPU readback)
    /// and invokes `present` while the exported descriptor is valid. When `async_ring` is true,
    /// pipelines across a 3-slot DMA-BUF ring (1 frame late) and calls `wait_slot(id)` before
    /// reusing or resizing any slot. Returns `Ok(true)` when a new frame was delivered,
    /// `Ok(false)` when unchanged or priming the first pipelined frame.
    ///
    /// # Errors
    ///
    /// DMA-BUF export is unsupported on this device, or the GPU pass or `present` callback failed.
    #[cfg(unix)]
    pub fn dmabuf_picture(
        &self,
        async_ring: bool,
        wait_slot: impl FnMut(u32),
        present: impl FnOnce(DmabufFrame) -> Result<(), String>,
    ) -> Result<bool, String> {
        share::dmabuf_picture(&self.shared, async_ring, wait_slot, present)
    }

    /// The new picture, which macOS shows from where it is, or `None` when it is the same as
    /// before.
    ///
    /// # Errors
    ///
    /// The GPU shares no pictures, or failed.
    #[cfg(target_os = "macos")]
    pub fn picture(&self) -> Result<Option<GpuPicture>, String> {
        share::picture(&self.shared)
    }

    /// Exports the newest front frame into an Android `AHardwareBuffer` (`R8G8B8A8_UNORM`)
    /// directly on the GPU with native `SYNC_FD` fence synchronization, or returns `Ok(None)`
    /// when the frame is unchanged or no frame is ready yet.
    ///
    /// # Errors
    ///
    /// `AHardwareBuffer` export is unsupported on this device or the GPU pass failed.
    #[cfg(target_os = "android")]
    pub fn ahb_picture(&self) -> Result<Option<AhbPicture>, String> {
        share::ahb_picture(&self.shared)
    }

    /// The pixels of a picture, through the same pass into memory the host
    /// reads, copied into `into` (`width * height * 4` bytes, RGBA with
    /// alpha 255, the top row first, no gaps). **One call late:** each call
    /// starts the pass over a new front frame and gives the picture the call
    /// before started, so the pass is done when it is read and the caller
    /// does not wait for the GPU. `None`: the call before started none ("the
    /// same as before", or no frame yet), and `into` is unchanged. Counts the
    /// frame for [`FrameStats`]. For front ends that cannot share: another
    /// GPU, llvmpipe, macOS.
    ///
    /// # Errors
    ///
    /// The pass failed, or its memory could not be made.
    pub fn read_picture(&self, into: &mut Vec<u8>) -> Result<Option<(u32, u32)>, String> {
        share::read_picture(&self.shared, into)
    }

    /// The front frame as it is now, through the same pass, into `into` as
    /// [`Gpu::read_picture`] writes it; waits for the GPU (a frame that is
    /// front before its work is submitted is waited for too, up to a
    /// second). `None` when no frame was shown yet. For a caller that wants
    /// the current picture once, such as a lab's screenshot: it neither
    /// counts frames nor changes what the other two calls consider new.
    ///
    /// # Errors
    ///
    /// As [`Gpu::read_picture`].
    pub fn read_picture_now(&self, into: &mut Vec<u8>) -> Result<Option<(u32, u32)>, String> {
        share::read_picture_now(&self.shared, into)
    }

    /// Sets what is called, from any thread and with no lock of the GPU's
    /// held, when there may be a new picture: a frame became the front one,
    /// the front one's work completed on the GPU, or the gamma ramp changed.
    /// It must return at once and not call into the GPU. `None` removes it.
    pub fn set_frame_waker(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.shared.share.set_waker(wake);
    }

    /// For tests without a title: `rgba` (`width * height * 4` bytes, the top
    /// row first) becomes the front frame, as the render thread puts a
    /// title's frame there: the display is made at that size, the pixels are
    /// written into a free slot, and the slot is presented.
    ///
    /// # Errors
    ///
    /// The renderer does not run, `rgba` has another size, or the display or
    /// the upload failed.
    #[cfg(feature = "testing")]
    pub fn show_test_picture(&self, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        share::testing::show(&self.shared, width, height, rgba)
    }

    /// For tests: the display's gamma ramp's sequence number, which changes
    /// when the renderer takes a new ramp (odd while it writes one).
    #[cfg(feature = "testing")]
    #[must_use]
    pub fn test_gamma_seq(&self) -> u32 {
        share::testing::gamma_seq(&self.shared)
    }

    /// Stops the GPU: presentation, the vblank and alarm threads, the title's
    /// decoding, and the Vulkan backend; writes the pipeline cache and the
    /// record of the pipelines made. Call after the guest CPU has stopped for
    /// good. Idempotent; also run on drop.
    pub fn shutdown(&self) {
        let s = &self.shared;
        if s.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        s.present.wait_idle();
        share::shutdown(s);
        s.nv.stop();
        for t in lock(&self.threads).drain(..) {
            let _ = t.join();
        }
        s.shutdown_backend();
        log::debug!(target: "gpu", "nv2a: stopped");
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Handle to presentation status and settings. Cheap to clone.
#[derive(Clone)]
pub struct Presenter {
    shared: Arc<EngineShared>,
}

impl Presenter {
    /// Direct window swapchain presentation (unused by front ends that draw
    /// via [`Gpu::shared_picture`] / [`Gpu::read_picture`]); always returns
    /// `false`.
    pub fn present(&self, width: u32, height: u32) -> bool {
        present::present(&self.shared, width, height)
    }

    /// Validates an overlay RGBA image. Returns `false` if the image's size
    /// is 0 or over 8192 or `rgba` is shorter than `width * height * 4`.
    pub fn set_overlay(&self, image: Option<OverlayImage<'_>>) -> bool {
        self.shared.present.set_overlay(image)
    }

    /// No-op kept for API compatibility.
    pub fn reset_surface(&self) {}

    /// No-op kept for API compatibility (returns `false`).
    pub fn screenshot(&self, _path: &std::path::Path) -> bool {
        false
    }

    /// No-op kept for API compatibility (returns `None`).
    #[must_use]
    pub fn screenshot_result(&self, _path: &std::path::Path) -> Option<Result<(), String>> {
        None
    }

    /// Frame rate figures.
    #[must_use]
    pub fn frame_stats(&self) -> FrameStats {
        self.shared.present.stats()
    }

    /// Whether a frame of the title has been shown yet.
    #[must_use]
    pub fn shown(&self) -> bool {
        self.shared.present.shown()
    }
}

/// The renderer's side of write tracking: what the machine's tracker
/// (`xb-mem`) must call when the guest touches tracked memory, and when the
/// machine itself writes or frees guest RAM. Cheap to clone; every method is
/// a no-op before the renderer is initialized.
///
/// Several of them wait for the GPU on the calling thread (that is their
/// purpose: the guest's store must not overtake GPU work that reads the old
/// bytes). They call [`GpuHost::guest_hold`] around the wait.
#[derive(Clone)]
pub struct MemEvents {
    shared: Arc<EngineShared>,
}

impl MemEvents {
    #[inline]
    fn live(&self) -> bool {
        self.shared.started.load(Ordering::Acquire) && !self.shared.closed.load(Ordering::Acquire)
    }

    /// The guest is about to store `len` bytes at physical `pa` on a page
    /// tracking made clean ([`GpuHost::mem_test_and_clear`],
    /// [`GpuHost::mem_rearm`]). Call on the faulting (guest-CPU) thread
    /// before making the page writable; may wait for the GPU.
    #[inline]
    pub fn first_write(&self, pa: u32, len: u32) {
        if self.live() {
            let bh = self.shared.barrier_host();
            self.shared.barrier.first_write(&bh, u64::from(pa), len);
        }
    }

    /// The guest accessed a page without access ([`GpuHost::mem_noaccess`]):
    /// the image newer than the memory is written into it and the page given
    /// back (through [`GpuHost::mem_noaccess`] with `on = false`), then the
    /// access can run again. `write`: a store, or not known. May wait for the
    /// GPU.
    #[inline]
    pub fn stale_access(&self, pa: u32, write: bool) {
        if self.live() {
            let bh = self.shared.barrier_host();
            self.shared.barrier.stale_access_rw(&bh, pa, write);
        }
    }

    /// Whether guest bytes `[lo, hi)` (physical, on one page without access)
    /// are the guest's own beside a render target's. Ask before
    /// [`MemEvents::stale_access`] when the faulting access's span is known.
    #[inline]
    #[must_use]
    pub fn stale_neighbour(&self, lo: u32, hi: u32) -> StaleNeighbour {
        if !self.live() {
            return StaleNeighbour::No;
        }
        let bh = self.shared.barrier_host();
        match self.shared.barrier.stale_neighbour(&bh, lo, hi) {
            StaleNeighbourKind::None => StaleNeighbour::No,
            StaleNeighbourKind::Emulate => StaleNeighbour::Emulate,
            StaleNeighbourKind::Reopened => StaleNeighbour::Reopened,
        }
    }

    /// The host or a device wrote `[pa, pa + len)` through the RAM view: its
    /// CPU cache lines are cleaned before the GPU next reads the pages in
    /// place. The tracker calls this from [`GpuHost::mem_set_dirty`] and
    /// [`GpuHost::mem_landed`].
    #[inline]
    pub fn host_wrote(&self, pa: u32, len: u32) {
        if self.live() {
            self.shared.barrier.host_wrote(pa, len);
        }
    }

    /// Memory in `[pa, pa + len)` written by the host or a device is newer
    /// than any image guarded over it: the guards go. The tracker calls this
    /// from [`GpuHost::mem_set_dirty`] when a page of the range has no guest
    /// access.
    #[inline]
    pub fn unguard_range(&self, pa: u32, len: u32) {
        if self.live() {
            let bh = self.shared.barrier_host();
            self.shared.barrier.unguard_range(&bh, pa, len);
        }
    }

    /// The kernel freed the guest memory `[pa, pa + len)`: guards over it are
    /// dropped and nothing the GPU drew lands in it later.
    #[inline]
    pub fn freed(&self, pa: u32, len: u32) {
        if self.live() {
            let bh = self.shared.barrier_host();
            self.shared.barrier.freed(&bh, pa, len);
            if let Some(back) = self.shared.vk_back() {
                back.timeline().land_freed(pa, len);
            }
        }
    }

    /// Another thread will write `[pa, pa + len)` later (an overlapped file
    /// read): the GPU progress it must wait for first, or 0 for none. That
    /// thread calls [`MemEvents::wait_fence`] with it before writing and
    /// reports the write with [`GpuHost::mem_set_dirty`] after.
    #[inline]
    #[must_use]
    pub fn write_fence(&self, pa: u32, len: u32) -> u64 {
        if !self.live() {
            return 0;
        }
        let bh = self.shared.barrier_host();
        self.shared.barrier.write_fence(&bh, pa, len)
    }

    /// Waits for the GPU progress [`MemEvents::write_fence`] returned.
    #[inline]
    pub fn wait_fence(&self, value: u64) {
        if value != 0 && self.live() {
            let bh = self.shared.barrier_host();
            self.shared.barrier.wait_fence(&bh, value);
        }
    }
}

fn clamp_scale(scale: u8) -> u8 {
    scale.clamp(1, 4)
}

/// The level at or below `level` among 0, 2, 4, 8, 16.
fn clamp_anisotropy(level: u8) -> u8 {
    match level {
        16.. => 16,
        8.. => 8,
        4.. => 4,
        2.. => 2,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_handles_cross_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Gpu>();
        assert_send_sync::<Presenter>();
        assert_send_sync::<MemEvents>();
    }

    #[test]
    fn settings_are_clamped_to_what_the_renderer_takes() {
        assert_eq!(clamp_scale(0), 1);
        assert_eq!(clamp_scale(3), 3);
        assert_eq!(clamp_scale(9), 4);
        assert_eq!(
            [0u8, 1, 2, 3, 5, 8, 15, 16, 200].map(clamp_anisotropy),
            [0, 0, 2, 2, 4, 8, 8, 16, 16]
        );
    }

    #[test]
    fn the_configuration_follows_the_core_settings() {
        let s =
            Settings { render_scale: 2, fxaa: true, aspect: Aspect::Wide, ..Settings::default() };
        let c = GpuConfig::from_settings(&s, "/tmp/x");
        assert_eq!((c.render_scale, c.fxaa, c.aspect, c.vsync), (2, true, Aspect::Wide, s.vsync));
        assert_eq!(c.shaders, ShaderMode::Hybrid);
    }
}

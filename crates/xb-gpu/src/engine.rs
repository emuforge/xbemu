//! Pure-Rust GPU engine wiring together the NV2A register front end, the
//! push-buffer decoder (`pb`), the write barrier (`hle`), and the Vulkan
//! rendering backend (`vk`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, Weak};
use std::time::{Duration, Instant};

use xb_types::irq::IrqHub;

use crate::hle::mem::{Barrier, BarrierHost, GuestMem};
use crate::hle::ring::{Arena, CmdProducer, DEFAULT_RING_SLOTS, cmd_ring};
use crate::hle::title::XbeInfo;
use crate::host::GpuHost;
use crate::nv2a::{Clock, Decoder, Nv2a, lock};
use crate::os;
use crate::pb::kelvin::KvSavedState;
use crate::pb::pbdraw::{
    PbBlitDesc, PbCopyDesc, PbDraw, PbDrawBack, PbDrawCaps, PbDrawIo, PbDrawShared,
};
use crate::pb::pbmode::{BlitDst, BlitRect, CopySpan, PbDrawOps, PbMode, PbModeConfig, PbModeHost};
use crate::pb::pbres::PbResCaps;
use crate::pb::pbstate::PbdSavedState;
use crate::present::PresentShared;
use crate::vk::back::{VkBack, VkBackConfig};
use crate::vk::pipeasync::PipeOptions;
use crate::vk::quirks::GpuQuirks;
use crate::vk::timeline::GuestCopyLand;
use crate::{Fatal, FatalKind, GpuError, TitleInfo};

/// Upload staging arena size between the push-buffer decoder and Vulkan
/// backend (64 MiB).
const ARENA_BYTES: u32 = 64 << 20;

/// Bit 31 of a timeline `Note` tag distinguishes writeback (`1`) from
/// coherence landing (`0`).
const NOTE_WB_BIT: u32 = 1 << 31;

/// Process-wide guard ensuring at most one active [`crate::Gpu`] at a time.
/// Cleared when the GPU shuts down cleanly.
static GPU_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Clock implementation driving [`Nv2a`] from the host monotonic clock and the
/// machine's guest clock.
pub(crate) struct HostClock(pub(crate) Arc<dyn GpuHost>);

impl Clock for HostClock {
    fn now_ns(&self) -> u64 {
        os::monotonic_ns()
    }

    fn guest_ns(&self) -> u64 {
        self.0.guest_time_ns()
    }

    fn guest_to_host_ns(&self, guest_ns: u64) -> u64 {
        self.0.guest_to_host_ns(guest_ns)
    }

    fn sleep_until(&self, host_ns: u64) {
        os::sleep_until_ns(host_ns);
    }
}

/// Push-buffer decoder hook wired into [`Nv2a`]. Forwards register events to
/// the active [`PbMode`], if any, without holding any lock across calls.
pub(crate) struct RustDecoder {
    pb_mode: Arc<RwLock<Option<Arc<PbMode>>>>,
    engine: Arc<OnceLock<Weak<EngineShared>>>,
}

impl RustDecoder {
    fn active(&self) -> Option<Arc<PbMode>> {
        self.pb_mode.read().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl Decoder for RustDecoder {
    fn kick(&self) {
        if let Some(pm) = self.active() {
            pm.kick();
        }
    }

    fn put(&self) {
        if let Some(pm) = self.active() {
            pm.put();
        }
    }

    fn get(&self) {
        if let Some(pm) = self.active() {
            pm.get_written();
        }
    }

    fn pushed(&self, put: u32) {
        if let Some(pm) = self.active() {
            pm.pushed(put);
        }
    }

    fn subroutine_written(&self, value: u32) {
        if let Some(pm) = self.active() {
            pm.subroutine_written(value);
        }
    }

    fn gamma(&self, rgb: &[[u8; 256]; 3]) {
        if let Some(pm) = self.active() {
            pm.gamma(rgb);
        }
    }

    fn flip_read(&self) {
        if let Some(pm) = self.active() {
            pm.flip_read();
        }
    }

    fn flipped(&self, start: u32) {
        if let Some(eng) = self.engine.get().and_then(Weak::upgrade)
            && let Some(pbd) = eng.pb_draw_shared()
        {
            let back = EngineDrawBack { engine: &eng, back: None };
            pbd.flipped(start, &back);
            return;
        }
        if let Some(pm) = self.active() {
            pm.flipped(start);
        }
    }

    fn overlay_changed(&self, show: bool) {
        if let Some(pm) = self.active() {
            pm.overlay_changed(show);
        }
    }

    fn display_start(&self, pa: u32) {
        if let Some(pm) = self.active() {
            pm.display_start(pa);
        }
    }

    fn vblank(&self) {
        if let Some(pm) = self.active() {
            pm.vblank();
        }
    }
}

/// Shared state owned by one [`crate::Gpu`] instance and its handles.
pub(crate) struct EngineShared {
    pub(crate) nv: Nv2a<RustDecoder, HostClock>,
    pub(crate) host: Arc<dyn GpuHost>,
    pub(crate) guest_mem: Arc<GuestMem>,
    pub(crate) barrier: Arc<Barrier>,
    pub(crate) cache_dir: PathBuf,
    pub(crate) render_scale: AtomicU8,
    pub(crate) anisotropy: AtomicU8,
    pub(crate) vsync: AtomicBool,
    pub(crate) pipe_opts: PipeOptions,
    pub(crate) present: PresentShared,
    pub(crate) share: crate::share::State,
    pub(crate) started: AtomicBool,
    pub(crate) closed: AtomicBool,
    pub(crate) fatal_set: AtomicBool,
    pub(crate) fatal: Mutex<Option<Fatal>>,
    pub(crate) pb_mode: Arc<RwLock<Option<Arc<PbMode>>>>,
    pub(crate) pb_active: AtomicBool,
    pub(crate) disp_mode_pack: AtomicU64,
    pub(crate) disp_modes: AtomicU32,
    pub(crate) pb_draw_shared: RwLock<Option<Arc<PbDrawShared>>>,
    pub(crate) vk_back: RwLock<Option<Arc<VkBack>>>,
    producer: Mutex<Option<(Arena, CmdProducer)>>,
    singleton_held: AtomicBool,
}

impl EngineShared {
    /// Creates the engine's shared state and claims the process-wide GPU slot.
    ///
    /// # Safety
    ///
    /// `ram` must be valid for reads and writes of `ram_size` bytes from any
    /// thread while the GPU (and its background threads) are alive.
    #[expect(clippy::too_many_arguments, reason = "internal constructor from Gpu::new")]
    pub(crate) unsafe fn new(
        host: Arc<dyn GpuHost>,
        ram: *mut u8,
        ram_size: u32,
        irq: Arc<IrqHub>,
        cache_dir: PathBuf,
        render_scale: u8,
        anisotropy: u8,
        vsync: bool,
        pipe_opts: PipeOptions,
        present: PresentShared,
    ) -> Result<Arc<Self>, GpuError> {
        if GPU_ACTIVE.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return Err(GpuError::AlreadyCreated);
        }

        let pb_mode = Arc::new(RwLock::new(None));
        let engine_cell = Arc::new(OnceLock::new());
        let decoder =
            RustDecoder { pb_mode: Arc::clone(&pb_mode), engine: Arc::clone(&engine_cell) };
        let nv = Nv2a::new(irq, decoder, HostClock(Arc::clone(&host)), ram_size);

        // SAFETY: Caller's contract guarantees `ram` is valid for `ram_size`
        // bytes across all GPU threads for the GPU's lifetime.
        let guest_mem = Arc::new(unsafe { GuestMem::new(ram, ram_size as usize, 0) });
        let barrier = Arc::new(Barrier::new(u64::from(ram_size), 0, false));

        let shared = Arc::new(Self {
            nv,
            host,
            guest_mem,
            barrier,
            cache_dir,
            render_scale: AtomicU8::new(render_scale),
            anisotropy: AtomicU8::new(anisotropy),
            vsync: AtomicBool::new(vsync),
            pipe_opts,
            present,
            share: crate::share::State::default(),
            started: AtomicBool::new(true),
            closed: AtomicBool::new(false),
            fatal_set: AtomicBool::new(false),
            fatal: Mutex::new(None),
            pb_mode,
            pb_active: AtomicBool::new(false),
            disp_mode_pack: AtomicU64::new(0),
            disp_modes: AtomicU32::new(0),
            pb_draw_shared: RwLock::new(None),
            vk_back: RwLock::new(None),
            producer: Mutex::new(None),
            singleton_held: AtomicBool::new(true),
        });
        let _ = engine_cell.set(Arc::downgrade(&shared));
        Ok(shared)
    }

    /// Records the first fatal error; subsequent calls keep the first one.
    pub(crate) fn set_fatal(&self, kind: FatalKind, text: String) {
        let mut g = lock(&self.fatal);
        if g.is_none() {
            *g = Some(Fatal { kind, text });
            self.fatal_set.store(true, Ordering::Release);
        }
    }

    /// Returns the active [`VkBack`], if initialized.
    pub(crate) fn vk_back(&self) -> Option<Arc<VkBack>> {
        self.vk_back.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Records the display mode mirror for lock-free per-draw queries.
    pub(crate) fn set_display_mode(&self, pitch: u32, xfmt: u32, hz: u32, w: u32) {
        let packed = u64::from(pitch)
            | (u64::from(xfmt & 0xFFFF) << 32)
            | (u64::from(hz & 0xFF) << 48)
            | (u64::from((w / 8) & 0xFF) << 56);
        self.disp_mode_pack.store(packed, Ordering::Release);
        self.disp_modes.fetch_add(1, Ordering::Release);
    }

    /// Returns the active [`PbMode`], if a title is running.
    pub(crate) fn pb_mode(&self) -> Option<Arc<PbMode>> {
        self.pb_mode.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Returns the active [`PbDrawShared`], if a title is running.
    pub(crate) fn pb_draw_shared(&self) -> Option<Arc<PbDrawShared>> {
        self.pb_draw_shared.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Returns whether the Vulkan backend is currently running.
    pub(crate) fn back_running(&self) -> bool {
        self.vk_back().is_some_and(|b| b.is_running())
    }

    /// Returns whether push-buffer mode is currently active.
    #[inline]
    pub(crate) fn pb_active(&self) -> bool {
        self.pb_active.load(Ordering::Acquire)
    }

    /// Starts rendering for the booted XBE mapped at `0x0001_0000`.
    pub(crate) fn title_start(self: &Arc<Self>) -> Result<TitleInfo, Fatal> {
        // Parse XBE headers from guest virtual memory.
        let xbe = match XbeInfo::read_guest(|va, buf| self.host.va_read(va, buf)) {
            Ok(info) => info,
            Err(e) => {
                self.set_fatal(
                    FatalKind::Title,
                    format!("no usable XBE header at 0x00010000 ({e}): the renderer is idle"),
                );
                return Err(lock(&self.fatal).clone().expect("a fatal was just recorded"));
            }
        };
        let title_id = xbe.meta.title_id;
        let timedate = xbe.meta.timedate;

        // Kick the guest CPU so it exits any pre-start hold cleanly.
        self.host.kick();

        // Start Vulkan backend once (reused across title_stop / title_start).
        if self.vk_back().is_none() {
            let (fe_prod, fe_cons) = cmd_ring(DEFAULT_RING_SLOTS);

            let weak_lose = Arc::downgrade(self);
            let weak_front = Arc::downgrade(self);
            let weak_note = Arc::downgrade(self);
            let weak_swz = Arc::downgrade(self);
            let weak_gcopy = Arc::downgrade(self);
            let weak_hot = Arc::downgrade(self);
            let weak_vis = Arc::downgrade(self);

            let vk_cfg = VkBackConfig {
                cache_dir: Some(self.cache_dir.clone()),
                title_id,
                timedate,
                render_scale: self.render_scale.load(Ordering::Relaxed),
                anisotropy: self.anisotropy.load(Ordering::Relaxed).max(1),
                pipe_opts: self.pipe_opts,
                guest_ram: *self.guest_mem,
                gpu_index: None,
                caps_override: None,
                quirks_override: None,
                on_lose: Some(Arc::new(move |why: &str| {
                    if let Some(eng) = weak_lose.upgrade() {
                        eng.set_fatal(FatalKind::GpuLost, why.to_owned());
                    }
                })),
                on_front: Some(Arc::new(move || {
                    if let Some(eng) = weak_front.upgrade() {
                        eng.share.wake();
                    }
                })),
                gamma_by_consumer: true,
                on_land_note: Some(Arc::new(move |tag: u32, landed: bool| {
                    if let Some(eng) = weak_note.upgrade()
                        && let Some(pbd) = eng.pb_draw_shared()
                    {
                        let token = tag & !NOTE_WB_BIT;
                        if (tag & NOTE_WB_BIT) != 0 {
                            pbd.wb_landed(token, landed);
                        } else {
                            pbd.coh_landed(token, landed);
                        }
                    }
                })),
                on_land_swizzled: Some(Arc::new(move |pa: u32, len: u32| {
                    if let Some(eng) = weak_swz.upgrade() {
                        eng.barrier.mark_landed(&eng.barrier_host(), pa, len);
                    }
                })),
                on_land_guest_copy: Some(Arc::new(move |pa: u32, len: u32| {
                    if let Some(eng) = weak_gcopy.upgrade() {
                        eng.barrier.mark_written(&eng.barrier_host(), pa, len);
                    }
                })),
                on_page_hot: Some(Arc::new(move |pa: u32| {
                    weak_hot.upgrade().is_some_and(|eng| eng.barrier.page_hot(pa))
                })),
                on_vis_report: Some(Arc::new(move |pa: u32| {
                    if let Some(eng) = weak_vis.upgrade() {
                        eng.barrier.report_written(pa);
                    }
                })),
            };

            match VkBack::start_with_arena(vk_cfg, fe_cons, ARENA_BYTES) {
                Ok((back, arena)) => {
                    *lock(&self.producer) = Some((arena, fe_prod));
                    *self.vk_back.write().unwrap_or_else(PoisonError::into_inner) =
                        Some(Arc::new(back));
                }
                Err(e) => {
                    self.set_fatal(FatalKind::Driver, e.to_string());
                    return Err(lock(&self.fatal).clone().expect("a fatal was just recorded"));
                }
            }
        }

        if !self.back_running() {
            self.set_fatal(FatalKind::Driver, "the Vulkan back end did not start".to_owned());
            return Err(lock(&self.fatal).clone().expect("a fatal was just recorded"));
        }

        // Stop any previous push-buffer mode cleanly before starting anew.
        self.stop_pb_mode();

        // Start PbDraw + PbMode for this title.
        let pbd = PbDraw::new();
        let pbd_shared = pbd.shared();
        *self.pb_draw_shared.write().unwrap_or_else(PoisonError::into_inner) =
            Some(Arc::clone(&pbd_shared));

        let draw_ops =
            EngineDrawOps { engine: Arc::clone(self), pbd, arena: None, fe: None, back: None };
        let mode_host = Arc::new(EngineModeHost { engine: Arc::clone(self) });
        let mode_cfg = PbModeConfig::from_xbe(Some(&xbe));
        let pm = Arc::new(PbMode::start(
            mode_host,
            Arc::clone(&self.guest_mem) as Arc<dyn crate::pb::pbmode::PbGuestMem>,
            draw_ops,
            mode_cfg,
        ));
        let active = pm.active();
        *self.pb_mode.write().unwrap_or_else(PoisonError::into_inner) = Some(pm);
        self.pb_active.store(active, Ordering::Release);

        if !active {
            self.set_fatal(
                FatalKind::Title,
                "push-buffer mode did not start for this title".to_owned(),
            );
            return Err(lock(&self.fatal).clone().expect("a fatal was just recorded"));
        }

        Ok(TitleInfo { title_id, timedate })
    }

    /// Stops push-buffer decoding if active, returning the upload arena and
    /// command producer to [`Self::producer`] so [`VkBack`] stays alive.
    pub(crate) fn stop_pb_mode(&self) {
        self.pb_active.store(false, Ordering::Release);
        let pm = self.pb_mode.write().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(pm) = pm {
            pm.stop();
        }
        *self.pb_draw_shared.write().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Waits up to two seconds for the Vulkan backend to finish all submitted
    /// timeline work.
    pub(crate) fn drain(&self) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        while let Some(back) = self.vk_back() {
            if !back.is_running() {
                break;
            }
            let sub = back.timeline().submitted();
            if back.timeline().completed() >= sub {
                break;
            }
            if Instant::now() >= deadline {
                return false;
            }
            let _ = back.timeline().wait(Some(back.device()), sub, 2_000_000);
        }
        true
    }

    /// Releases the process-wide GPU singleton slot (called on shutdown/drop).
    pub(crate) fn release_singleton(&self) {
        if self.singleton_held.swap(false, Ordering::AcqRel) {
            GPU_ACTIVE.store(false, Ordering::Release);
        }
    }

    /// Drops the upload arena/producer and shuts down [`VkBack`] cleanly.
    pub(crate) fn shutdown_backend(&self) {
        self.stop_pb_mode();
        if let Some(back) = self.vk_back() {
            if back.is_running() && !self.fatal_set.load(Ordering::Acquire) {
                let _ = self.drain();
                back.save_caches();
                log::debug!(target: "gpu", "shader caches saved");
            }
            // Drop the producer so the render thread's consumer sees closed.
            let _ = lock(&self.producer).take();
            back.shutdown();
        } else {
            let _ = lock(&self.producer).take();
        }
        let _ = self.vk_back.write().unwrap_or_else(PoisonError::into_inner).take();
        self.release_singleton();
    }

    /// Creates a [`BarrierHost`] view for external barrier operations (such as
    /// [`crate::MemEvents`]).
    #[inline]
    pub(crate) fn barrier_host(&self) -> EngineBarrierHost<'_> {
        EngineBarrierHost { engine: self, back: None }
    }
}

impl Drop for EngineShared {
    fn drop(&mut self) {
        self.release_singleton();
    }
}

/// [`BarrierHost`] implementation connecting [`Barrier`] to [`GpuHost`],
/// [`VkBack`], [`PbMode`], and [`PbDrawShared`].
pub(crate) struct EngineBarrierHost<'a> {
    engine: &'a EngineShared,
    back: Option<&'a VkBack>,
}

impl EngineBarrierHost<'_> {
    #[inline]
    fn with_vk_back<R>(&self, f: impl FnOnce(&VkBack) -> R) -> Option<R> {
        if let Some(b) = self.back {
            return Some(f(b));
        }
        self.engine.vk_back().as_deref().map(f)
    }
}

impl BarrierHost for EngineBarrierHost<'_> {
    fn mem_test_and_clear(&self, ram_addr: u64, len: u64) -> bool {
        self.engine.host.mem_test_and_clear(ram_addr as u32, len as u32)
    }

    fn mem_set_dirty(&self, ram_addr: u64, len: u64) {
        self.engine.host.mem_set_dirty(ram_addr as u32, len as u32);
    }

    fn mem_landed(&self, ram_addr: u64, len: u64) {
        self.engine.host.mem_landed(ram_addr as u32, len as u32);
    }

    fn mem_rearm(&self, pa: u32, len: u32) {
        self.engine.host.mem_rearm(pa, len);
    }

    fn mem_noaccess(&self, pa: u32, len: u32, on: bool) {
        self.engine.host.mem_noaccess(pa, len, on);
    }

    fn guest_hold(&self, on: bool) {
        self.engine.host.guest_hold(on);
    }

    fn gpu_completed(&self) -> Option<u64> {
        self.with_vk_back(|b| b.timeline().completed())
    }

    fn gpu_wait(&self, value: u64) {
        let _ = self.with_vk_back(|b| {
            let _ = b.timeline().wait(Some(b.device()), value, 2_000_000_000);
        });
    }

    fn gpu_flush(&self, value: u64) {
        if let Some(pm) = self.engine.pb_mode() {
            pm.boundary_request(value);
        }
        let _ = self.with_vk_back(VkBack::urgent);
    }

    fn has_catch_up(&self) -> bool {
        self.engine.pb_active()
    }

    fn catch_up(&self) {
        if let Some(pm) = self.engine.pb_mode() {
            pm.catch_up();
        }
    }

    fn stale_fill(&self, pa: u32, len: u32) {
        if let Some(pbd) = self.engine.pb_draw_shared() {
            let back = EngineDrawBack { engine: self.engine, back: self.back };
            pbd.front_request(pa, len, &back);
        }
    }

    fn guard_fill(&self, pa: u32, len: u32, read: bool) -> u64 {
        if let Some(pbd) = self.engine.pb_draw_shared() {
            let back = EngineDrawBack { engine: self.engine, back: self.back };
            pbd.coh_fill(pa, len, read, &back)
        } else {
            0
        }
    }

    fn report_scout(&self) -> Option<u32> {
        self.engine.pb_mode().and_then(|pm| pm.scout())
    }

    fn report_decoder_held(&self) -> bool {
        self.engine.pb_mode().is_some_and(|pm| pm.decoder_held())
    }

    fn now_ns(&self) -> u64 {
        os::monotonic_ns()
    }
}

/// [`PbDrawBack`] implementation bridging [`PbDraw`] to [`VkBack`], [`Nv2a`],
/// [`GpuHost`], and [`PbMode`].
struct EngineDrawBack<'a> {
    engine: &'a EngineShared,
    back: Option<&'a VkBack>,
}

impl EngineDrawBack<'_> {
    #[inline]
    fn with_vk_back<R>(&self, f: impl FnOnce(&VkBack) -> R) -> Option<R> {
        if let Some(b) = self.back {
            return Some(f(b));
        }
        self.engine.vk_back().as_deref().map(f)
    }
}

impl PbDrawBack for EngineDrawBack<'_> {
    fn start_backend(&self) -> bool {
        self.with_vk_back(VkBack::is_running).unwrap_or(false)
    }

    fn stop_backend(&self) {
        // VkBack stays alive across title restarts and shuts down on Gpu::shutdown.
    }

    fn caps(&self) -> PbDrawCaps {
        let render_scale = self.engine.render_scale.load(Ordering::Relaxed).clamp(1, 4);
        let anisotropy = self.engine.anisotropy.load(Ordering::Relaxed);
        self.with_vk_back(|back| {
            let dev = back.device();
            let c = dev.caps();
            let q = dev.quirks();
            PbDrawCaps {
                res: PbResCaps {
                    bc: c.bc,
                    x4444: c.x4444,
                    zero_copy: back.guest_ram_vk().is_some(),
                    has_landing_buf: true,
                },
                fans_as_lists: q.contains(GpuQuirks::TRIANGLE_FANS_AS_LISTS),
                zclamp_hw: c.depth_clamp,
                d24s8: c.d24s8,
                vb_align_quirk: q.contains(GpuQuirks::VB_ALIGN),
                render_scale,
                anisotropy,
                is_intel_host_ram: false,
                restart_ok: c.eds2,
            }
        })
        .unwrap_or_else(|| PbDrawCaps {
            render_scale,
            anisotropy,
            ..PbDrawCaps::default()
        })
    }

    fn timeline_completed(&self) -> u64 {
        self.with_vk_back(|b| b.timeline().completed()).unwrap_or(0)
    }

    fn timeline_wait(&self, value: u64, timeout_ns: u64) -> bool {
        self.with_vk_back(|back| {
            back.timeline().wait(Some(back.device()), value, timeout_ns).unwrap_or(true)
        })
        .unwrap_or(true)
    }

    fn land_linear(
        &self,
        _value: u64,
        _arena_off: u32,
        _pa: u32,
        _len: u32,
        _pitch: u32,
        _rows: u32,
    ) -> bool {
        // VkBack::on_readback queues the linear landing transfer using its own
        // host-cached landing buffer offset when processing `HleCmd::Readback`.
        true
    }

    fn land_swizzled(
        &self,
        _value: u64,
        _arena_off: u32,
        _pa: u32,
        _w: u32,
        _h: u32,
        _bpp: u32,
    ) -> bool {
        // VkBack::on_readback queues the swizzled landing transfer using its
        // own host-cached landing buffer offset when processing `HleCmd::Readback`.
        true
    }

    fn land_copy(&self, value: u64, copy: &PbCopyDesc) -> bool {
        self.with_vk_back(|back| {
            back.timeline().land_guest_copy(GuestCopyLand {
                value,
                src_addr: copy.slo,
                src_pitch: copy.sp,
                dst_addr: copy.dlo,
                dst_pitch: copy.dp,
                row: copy.row,
                rows: copy.rows,
            })
        })
        .unwrap_or(false)
    }

    fn display_mode_get(&self) -> (u32, u32, u32, u32, u32) {
        let count = self.engine.disp_modes.load(Ordering::Acquire);
        if count == 0 {
            return (0, 0, 0, 60, 0);
        }
        let m = self.engine.disp_mode_pack.load(Ordering::Acquire);
        (
            count,
            m as u32,
            ((m >> 32) & 0xFFFF) as u32,
            ((m >> 48) & 0xFF) as u32,
            ((m >> 56) as u32) * 8,
        )
    }

    fn gpu_reg(&self, off: u32) -> u32 {
        self.engine.nv.gpu_reg(off)
    }

    fn flip_vblank_ns(&self) -> u64 {
        self.engine.nv.flip_vblank_ns()
    }

    fn frame_flipped(&self) {
        if let Some(pm) = self.engine.pb_mode() {
            pm.frame_flipped();
        } else {
            self.engine.host.frame_flipped();
        }
    }

    fn frame_shown(&self, frame: u32, swap_ns: i64) {
        if let Some(pm) = self.engine.pb_mode() {
            pm.frame_shown(frame, swap_ns);
        }
    }

    fn now_ns(&self) -> u64 {
        os::monotonic_ns()
    }

    fn host_va_read(&self, va: u32, out: &mut [u8]) -> bool {
        self.engine.host.va_read(va, out)
    }

    fn disp_present(&self, swap_id: u32) {
        let _ = self.with_vk_back(|back| back.display().present(swap_id));
    }

    fn disp_present_at(&self, swap_id: u32, due_ns: u64) {
        let _ = self.with_vk_back(|back| back.display().present_at(swap_id, due_ns));
    }

    fn disp_present_late(&self, on: bool) {
        let _ = self.with_vk_back(|back| back.display().set_present_late(on));
    }

    fn back_urgent(&self) {
        let _ = self.with_vk_back(VkBack::urgent);
    }

    fn pb_kick(&self) {
        if let Some(pm) = self.engine.pb_mode() {
            pm.kick();
        }
    }

    fn pb_boundary_request(&self, value: u64) {
        if let Some(pm) = self.engine.pb_mode() {
            pm.boundary_request(value);
        }
    }

    fn mem_dirty(&self, pa: u32) -> bool {
        self.engine.host.mem_dirty(pa)
    }

    fn mem_any_dirty(&self, pa: u32, len: u32) -> bool {
        self.engine.host.mem_any_dirty(pa, len)
    }

    fn mem_open(&self, pa: u32) -> bool {
        self.engine.host.mem_open(pa)
    }

    fn land_note(&self, value: u64, is_wb: bool, token: u32) -> bool {
        let tag = (token & !NOTE_WB_BIT) | if is_wb { NOTE_WB_BIT } else { 0 };
        self.with_vk_back(|back| back.timeline().land_note(value, tag)).unwrap_or(true)
    }

    fn land_room(&self, need: usize) -> bool {
        self.with_vk_back(|b| b.timeline().land_room() >= need).unwrap_or(true)
    }

    fn land_oldest(&self) -> u64 {
        self.with_vk_back(|b| b.timeline().land_oldest()).flatten().unwrap_or(0)
    }

    fn land_freed(&self, pa: u32, len: u32) {
        let _ = self.with_vk_back(|back| back.timeline().land_freed(pa, len));
    }

    fn guest_ram_size(&self) -> u64 {
        self.engine.guest_mem.size()
    }
}

/// [`PbModeHost`] implementation bridging [`PbMode`] to [`Nv2a`], [`GpuHost`],
/// and [`Barrier`].
struct EngineModeHost {
    engine: Arc<EngineShared>,
}

impl PbModeHost for EngineModeHost {
    fn gpu_reg(&self, addr: u32) -> u32 {
        self.engine.nv.gpu_reg(addr)
    }

    fn gpu_reg_set(&self, addr: u32, val: u32) {
        self.engine.nv.gpu_reg_set(addr, val);
    }

    fn gpu_reg_mask(&self, addr: u32, mask: u32, val: u32) {
        self.engine.nv.gpu_reg_mask(addr, mask, val);
    }

    fn gpu_irq_update(&self) {
        self.engine.nv.update_irq();
    }

    fn pb_mode(&self, on: bool) {
        self.engine.nv.set_pb_mode(on);
    }

    fn vblank_count(&self) -> u64 {
        self.engine.nv.vblank_count()
    }

    fn vblank_period_ns(&self) -> i64 {
        self.engine.nv.vblank_period_ns() as i64
    }

    fn vblank_ns(&self) -> i64 {
        self.engine.nv.vblank_ns() as i64
    }

    fn flip_vblank_ns(&self) -> i64 {
        self.engine.nv.flip_vblank_ns() as i64
    }

    fn flip_min_ns(&self) -> i64 {
        self.engine.nv.flip_min_ns()
    }

    fn flip_slot(&self, want: i64, every: i64) -> i64 {
        self.engine.nv.flip_slot(want, every)
    }

    fn frame_wait(&self) {
        self.engine.host.frame_wait();
    }

    fn frame_flipped(&self) {
        self.engine.host.frame_flipped();
    }

    fn frame_holds_timed_out(&self) -> u32 {
        self.engine.host.frame_holds_timed_out()
    }

    fn now_ns(&self) -> i64 {
        os::monotonic_ns() as i64
    }

    fn guest_hold(&self, on: bool) {
        self.engine.host.guest_hold(on);
    }

    fn mem_set_dirty(&self, pa: u32, len: u32) {
        self.engine.host.mem_set_dirty(pa, len);
    }

    fn mem_mark_written(&self, pa: u32, len: u32) {
        let bh = self.engine.barrier_host();
        self.engine.barrier.mark_written(&bh, pa, len);
    }

    fn back_kick(&self) {
        if let Some(back) = self.engine.vk_back() {
            back.kick();
        }
    }

    fn report_pushed(&self, pa: u32, frame: u32) {
        let bh = self.engine.barrier_host();
        self.engine.barrier.report_pushed(&bh, pa, frame);
    }

    fn report_decoded(&self, pa: u32) {
        self.engine.barrier.report_decoded(pa);
    }

    fn report_written(&self, pa: u32) {
        self.engine.barrier.report_written(pa);
    }

    fn report_reset(&self) {
        let bh = self.engine.barrier_host();
        self.engine.barrier.report_reset(&bh);
    }

    fn barrier_set_synced(&self, on: bool) {
        self.engine.barrier.set_synced(on);
    }

    fn pbd_rewritten(&self) -> u32 {
        self.engine
            .pb_draw_shared
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |s| s.rewritten())
    }
}

/// [`PbDrawOps`] implementation owned by the `hle-pb` decode thread, wrapping
/// [`PbDraw`] and borrowing the shared `(Arena, CmdProducer)` while active.
struct EngineDrawOps {
    engine: Arc<EngineShared>,
    pbd: PbDraw,
    arena: Option<Arena>,
    fe: Option<CmdProducer>,
    back: Option<Arc<VkBack>>,
}

impl EngineDrawOps {
    #[inline]
    fn with_io<R>(&mut self, f: impl FnOnce(&mut PbDraw, &mut PbDrawIo<'_>) -> R) -> Option<R> {
        let arena = self.arena.as_mut()?;
        let fe = self.fe.as_mut()?;
        let back_ref = self.back.as_deref();
        let bh = EngineBarrierHost { engine: &self.engine, back: back_ref };
        let back = EngineDrawBack { engine: &self.engine, back: back_ref };
        let mut io = PbDrawIo {
            arena,
            landing: None,
            fe,
            mem: &self.engine.guest_mem,
            barrier: &self.engine.barrier,
            barrier_host: &bh,
            back: &back,
        };
        Some(f(&mut self.pbd, &mut io))
    }
}

impl PbDrawOps for EngineDrawOps {
    fn start(&mut self) -> bool {
        if self.arena.is_none()
            && let Some((arena, fe)) = lock(&self.engine.producer).take()
        {
            self.arena = Some(arena);
            self.fe = Some(fe);
        }
        if self.back.is_none() {
            self.back = self.engine.vk_back();
        }
        self.with_io(|pbd, io| pbd.start(io)).unwrap_or(false)
    }

    fn stop(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.stop(io));
        self.back = None;
        if let (Some(arena), Some(fe)) = (self.arena.take(), self.fe.take()) {
            *lock(&self.engine.producer) = Some((arena, fe));
        }
    }

    fn method(&mut self, m: u32, v: u32) {
        let _ = self.with_io(|pbd, io| pbd.method(m, v, io));
    }

    fn run(&mut self, m: u32, noninc: bool, words: &[u32]) {
        let _ = self.with_io(|pbd, io| pbd.run(m, noninc, words, io));
    }

    fn display(&mut self, pa: u32, flip: bool) {
        let _ = self.with_io(|pbd, io| pbd.display(pa, flip, io));
    }

    fn flip_due(&self) -> bool {
        let back = EngineDrawBack { engine: &self.engine, back: self.back.as_deref() };
        self.pbd.shared().flip_due(&back)
    }

    fn overlay(&mut self, show: bool) {
        let _ = self.with_io(|pbd, io| pbd.overlay(show, io));
    }

    fn overlay_frame(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.overlay_frame(io));
    }

    fn boundary(&mut self, value: u64) {
        let _ = self.with_io(|pbd, io| pbd.boundary(value, io));
    }

    fn gamma(&mut self, rgb: &[[u8; 256]; 3]) {
        let _ = self.with_io(|pbd, io| pbd.gamma(rgb, true, io));
    }

    fn flipped(&mut self, start: u32) {
        let back = EngineDrawBack { engine: &self.engine, back: self.back.as_deref() };
        self.pbd.shared().flipped(start, &back);
    }

    fn trap(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.trap(io));
    }

    fn frames_taken(&self) -> u32 {
        self.pbd.shared().frames_taken()
    }

    fn frames_swapped(&self) -> u32 {
        self.pbd.shared().frames_swapped()
    }

    fn blit_images(&mut self, rect: &BlitRect) -> bool {
        let desc = PbBlitDesc {
            src_pa: rect.sbase,
            src_pitch: rect.sp,
            src_x: rect.ix as i32,
            src_y: rect.iy as i32,
            dst_pa: rect.dbase,
            dst_pitch: rect.dp,
            dst_x: rect.ox as i32,
            dst_y: rect.oy as i32,
            dst_w: rect.ox.saturating_add(rect.w),
            dst_h: rect.oy.saturating_add(rect.h),
            w: rect.w,
            h: rect.h,
            bpp: rect.bpp,
            resolve: false,
            mix: rect.mix,
        };
        self.with_io(|pbd, io| pbd.blit_images(&desc, io)).unwrap_or(false)
    }

    fn target_rows(&mut self, pa: u32, pitch: u32) -> u32 {
        self.pbd.target_rows(pa, pitch)
    }

    fn copy_begin(&mut self, span: &CopySpan) -> u64 {
        let desc = PbCopyDesc {
            slo: span.slo,
            sp: span.sp as i32,
            dlo: span.dlo,
            dp: span.dp as i32,
            row: span.row,
            rows: span.rows,
            dbase: span.dbase,
            mix: span.mix,
        };
        self.with_io(|pbd, io| pbd.copy_begin(&desc, io)).unwrap_or(0)
    }

    fn copy_done(&mut self, dlo: u32, dp: u32, row: u32, rows: u32, dep: u64) {
        let desc =
            PbCopyDesc { slo: 0, sp: 0, dlo, dp: dp as i32, row, rows, dbase: 0, mix: false };
        let _ = self.with_io(|pbd, io| pbd.copy_done(&desc, dep, io));
    }

    fn blit(&mut self, dst: &BlitDst) {
        let _ = self.with_io(|pbd, io| {
            pbd.blit_upload_bpp(
                dst.dbase,
                dst.dp,
                dst.bpp,
                (dst.ox, dst.oy, dst.w, dst.h),
                dst.dep,
                io,
            )
        });
    }

    fn fence(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.fence(io));
    }

    fn fence_target(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.fence_target(io));
    }

    fn vis_report(&mut self, pa: u32) -> bool {
        self.with_io(|pbd, io| pbd.vis_report(pa, io)).unwrap_or(false)
    }

    fn idle(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.idle(io));
    }

    fn idle_seen(&mut self) {
        self.pbd.shared().idle_seen();
    }

    fn run_break(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.run_break(io));
    }

    #[inline]
    fn same(&self, m: u32, v: u32, cload: &mut u32) -> bool {
        self.pbd.same(m, v, cload)
    }

    #[inline]
    fn join_active(&self) -> bool {
        self.pbd.join_active()
    }

    #[inline]
    fn join_to(&self) -> u32 {
        self.pbd.join_to()
    }

    #[inline]
    fn cload(&self) -> u32 {
        self.pbd.cload()
    }

    #[inline]
    fn in_draw(&self) -> bool {
        self.pbd.in_draw()
    }

    #[inline]
    fn can_join_next(&self) -> bool {
        self.pbd.can_join_next()
    }

    #[inline]
    fn set_next_begin(&mut self, next_prim: u32, to_get: u32) {
        self.pbd.set_next_begin(next_prim, to_get);
    }

    fn join_check(&mut self, m: u32, v: u32, kelvin: bool) {
        let _ = self.with_io(|pbd, io| pbd.join_check(m, v, kelvin, io));
    }

    fn join_flush(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.join_flush(io));
    }

    fn keep_stalled(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.keep_stalled(io));
    }

    fn front_serve(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.front_serve(io));
    }

    fn rescale(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.rescale(io));
    }

    fn park(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.park(io));
    }

    fn restored(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.restored(io));
    }

    fn scan_due(&self) -> bool {
        self.pbd.scan_due(os::monotonic_ns())
    }

    fn scanout(&mut self) {
        let _ = self.with_io(|pbd, io| pbd.scanout(io));
    }

    fn cpu_display(&mut self, pa: u32) {
        let _ = self.with_io(|pbd, io| pbd.cpu_display(pa, io));
    }

    fn keep(&mut self, pa: u32, len: u32) {
        let back = EngineDrawBack { engine: &self.engine, back: self.back.as_deref() };
        self.pbd.keep(pa, len, &back);
    }

    fn keep_wait(&mut self, timeout_ns: u64) -> bool {
        let back = EngineDrawBack { engine: &self.engine, back: self.back.as_deref() };
        self.pbd.keep_wait(timeout_ns, &back)
    }

    fn state_get(&self) -> PbdSavedState {
        self.pbd.state_get()
    }

    fn state_replace(&mut self, state: &PbdSavedState) -> bool {
        self.with_io(|pbd, io| pbd.state_replace(state, false, io)).is_some()
    }

    fn kelvin_state_get(&self) -> KvSavedState {
        self.pbd.kelvin_state_get()
    }

    fn kelvin_state_set(&mut self, state: &KvSavedState) {
        self.pbd.kelvin_state_set(state);
    }

    fn novis(&self) -> bool {
        self.pbd.shared().novis()
    }

    fn phase(&self) -> Option<&'static str> {
        match self.pbd.shared().phase() {
            1 => Some("arena"),
            2 => Some("ring"),
            _ => None,
        }
    }
}

//! Top-level MCPX APU device: MMIO routing, IRQ evaluation, frame thread
//! pacing, pause/stop/reset coordination, and savestate serialization.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use xb_types::irq::{Irq, IrqHub};
use xb_types::state::{StateIo, Stateful};

use crate::gp_ep::DspPair;
use crate::regs::{
    EP_FRAME_US, NUM_MIXBINS, NUM_SAMPLES_PER_FRAME, NV_PAPU_FECTL, NV_PAPU_FECTL_FEMETHMODE,
    NV_PAPU_FECTL_FEMETHMODE_FREE_RUNNING, NV_PAPU_FECTL_FEMETHMODE_HALTED,
    NV_PAPU_FECTL_FEMETHMODE_TRAPPED, NV_PAPU_FECV, NV_PAPU_FEDECMETH, NV_PAPU_FEDECPARAM,
    NV_PAPU_FEMEMADDR, NV_PAPU_FEMEMDATA, NV_PAPU_IEN, NV_PAPU_ISTS, NV_PAPU_ISTS_FENINTSTS,
    NV_PAPU_ISTS_FETINTSTS, NV_PAPU_ISTS_FEVINTSTS, NV_PAPU_ISTS_GINTSTS, NV_PAPU_SECTL,
    NV_PAPU_SECTL_XCNTMODE, NV_PAPU_SECTL_XCNTMODE_OFF, NV_PAPU_VPSSLADDR, NV_PAPU_VPVADDR,
    NV_PAPU_XGSCNT, get_mask,
};
use crate::shared::{ApuShared, with_mmio_retry};
use crate::sink::{AudioSink, BLOCK_FRAMES, Channels, DrainSignal, SAMPLE_RATE, StreamSpec};
use crate::vp::VoiceProcessor;
use crate::{ApuError, ApuHost, ApuOptions, MMIO_LEN};

/// One EP frame of real time in microseconds as `i64`.
const EP_FRAME_US_I64: i64 = EP_FRAME_US as i64;

/// One GP frame of real time in microseconds (32 samples at 48 kHz).
const GP_FRAME_US: i64 = EP_FRAME_US_I64 / 8;

/// Maximum time a deferred `VOICE_OFF` waits when frames are stopped (64 GP frames).
const OFF_WAIT_US: i64 = 64 * GP_FRAME_US;

/// Duration (in microseconds) that `mailbox_wait` boosts the GP to run frames
/// to completion.
const GP_BOOST_US: i64 = 3000;

/// How long a pause or stop waits for the frame thread to park.
const HALT_TIMEOUT: Duration = Duration::from_secs(2);

/// Default audio callback size in sample frames (10.7 ms at 48 kHz).
const APU_SAMPLES_DEFAULT: i32 = 512;

/// Folds requested 5.1 surround down to the APU's own stereo downmix when the
/// host playback device has 1 or 2 channels, avoiding host OS downmix
/// attenuation (Shenmue II's intro dropped 7 to 10 dB under host downmix).
fn fit_output_channels(requested: Channels, device_channels: Option<usize>) -> Channels {
    if requested == Channels::Surround51
        && let Some(dev_ch) = device_channels
        && (1..=2).contains(&dev_ch)
    {
        log::debug!(
            target: "apu",
            "5.1: the device has {dev_ch} channel{}, the six folded to stereo here",
            if dev_ch == 1 { "" } else { "s" },
        );
        return Channels::Stereo;
    }
    requested
}

/// Stuck-state diagnostic flags.
const STUCK_TRAP: u32 = 1;
const STUCK_IRQ: u32 = 2;

/// Process-wide singleton guard matching the crate contract (`ApuError::AlreadyExists`).
static ACTIVE: AtomicBool = AtomicBool::new(false);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn env_int_clamped(name: &str, min_val: i32, max_val: i32, fallback: i32) -> i32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .map_or(fallback, |v| v.clamp(min_val, max_val))
}

/// Gate controlling whether the frame thread runs, parks, or exits.
#[derive(Default)]
struct Gate {
    started: bool,
    paused: bool,
    resetting: bool,
    exiting: bool,
    parked: bool,
}

impl Gate {
    fn halted(&self) -> bool {
        !self.started || self.paused || self.resetting
    }
}

/// Output queue watermarks and frame sizing.
struct MonitorTiming {
    fifo_capacity_bytes: i32,
    device_buffer_bytes: i32,
    queued_bytes_low: i32,
    queued_bytes_high: i32,
}

impl MonitorTiming {
    fn fit(&mut self, drain_bytes: i32, frame_bytes: i32) {
        let max_high = (self.fifo_capacity_bytes - frame_bytes).max(frame_bytes);
        self.device_buffer_bytes = drain_bytes;
        self.queued_bytes_high = drain_bytes.saturating_mul(4).min(max_high);
        // Two thirds of what one callback leaves of the high mark: when a
        // device takes most of the ring at once (e.g. an 8192-frame period),
        // half of `high` sits above `high - drain`, making the frame thread
        // burst every period (Samurai Warriors' movies stalled for 80 ms).
        let after_drain = self.queued_bytes_high.saturating_sub(drain_bytes).max(0) as u64;
        self.queued_bytes_low = ((after_drain * 2) / 3) as i32;
    }
}

/// Diagnostic state for logging persistent guest stalls once per occurrence.
#[derive(Default)]
struct StuckState {
    at_ms: i64,
    ists_writes: u32,
    seen: u32,
    logged: u32,
}

/// Frame-thread and DSP state guarded by `inner_lock`.
struct ApuInner {
    dsps: DspPair,
    frame_buf: [[i16; 2]; BLOCK_FRAMES],
    frame6: [[i16; 6]; BLOCK_FRAMES],
    ep_frame_div: usize,
    sleep_acc_us: i64,
    frame_count: i32,
    frame_count_time_ms: i64,
    next_frame_time_us: i64,
    pace_gp: bool,
    snapshot_just_loaded: bool,
    monitor: MonitorTiming,
    stuck: StuckState,
    batch_gp: usize,
    trap_park: bool,
}

/// Per-instance tracking for `guest_time_held` adjustments to `XGSCNT`.
#[derive(Default)]
struct TimeHeld {
    held_ns: u64,
    counted: u32,
}

/// Pure-Rust MCPX APU device core.
pub(crate) struct McpxApu {
    shared: Arc<ApuShared>,
    vp: Arc<VoiceProcessor>,
    inner: Arc<Mutex<ApuInner>>,
    wake: Arc<Condvar>,
    irq_lock: Arc<Mutex<()>>,
    gate: Arc<(Mutex<Gate>, Condvar)>,
    halted: Arc<AtomicBool>,
    exiting: Arc<AtomicBool>,
    gain: Arc<AtomicU32>,
    blocks_pushed: Arc<AtomicU64>,
    time_held: Mutex<TimeHeld>,
    frame_thread: Mutex<Option<JoinHandle<()>>>,
}

impl McpxApu {
    /// Creates and initializes the pure-Rust MCPX APU, opens the audio sink,
    /// and starts the parked frame thread.
    pub(crate) fn new(
        ram: crate::GuestRam,
        irq: Arc<IrqHub>,
        host: Arc<dyn ApuHost>,
        sink: Arc<dyn AudioSink>,
        options: &ApuOptions,
    ) -> Result<Self, ApuError> {
        if ACTIVE.swap(true, Ordering::AcqRel) {
            return Err(ApuError::AlreadyExists);
        }

        let full_dsp = env_int_clamped("NC_APU_DSP", 0, 1, i32::from(options.full_dsp)) != 0;
        let hrtf = env_int_clamped("NC_APU_HRTF", 0, 1, i32::from(options.hrtf)) != 0;
        let trap_park = env_int_clamped("NC_APU_TRAP_PARK", 0, 1, 0) != 0;
        let batch_gp = env_int_clamped("XBEMU_APU_BATCH", 1, 8, 8) as usize;

        let channels = fit_output_channels(options.channels, sink.device_channels());
        let shared = Arc::new(ApuShared::new(ram, irq, host, sink, channels, hrtf, full_dsp));

        let wake = Arc::new(Condvar::new());
        let wake_for_sink = Arc::clone(&wake);
        let frame_bytes = (BLOCK_FRAMES * 2 * channels.count()) as i32;
        let fifo_frames = env_int_clamped("NC_APU_FIFO_FRAMES", 3, 128, 48);
        let audio_samples = env_int_clamped("NC_APU_SAMPLES", 256, 4096, APU_SAMPLES_DEFAULT);
        let fifo_capacity_bytes = fifo_frames * frame_bytes;
        let sample_frame_bytes = 2 * channels.count();

        let spec = StreamSpec {
            sample_rate: SAMPLE_RATE,
            channels,
            block_frames: BLOCK_FRAMES,
            capacity_frames: (fifo_capacity_bytes as usize) / sample_frame_bytes,
            period_frames: audio_samples as usize,
        };

        let period_frames = match shared.sink.open(
            &spec,
            DrainSignal::new(move || {
                wake_for_sink.notify_all();
            }),
        ) {
            Ok(0) => spec.period_frames,
            Ok(frames) => frames,
            Err(why) => {
                ACTIVE.store(false, Ordering::Release);
                return Err(ApuError::Sink(why));
            }
        };

        let drain_bytes = ((period_frames * sample_frame_bytes) as i32).max(frame_bytes);
        let mut monitor = MonitorTiming {
            fifo_capacity_bytes,
            device_buffer_bytes: 0,
            queued_bytes_low: 0,
            queued_bytes_high: 0,
        };
        monitor.fit(drain_bytes, frame_bytes);
        shared.device_buffer_bytes.store(monitor.device_buffer_bytes, Ordering::Relaxed);

        let vp = VoiceProcessor::new(Arc::clone(&shared), options.voice_workers);
        let dsps = DspPair::new(Arc::clone(&shared));

        let inner = Arc::new(Mutex::new(ApuInner {
            dsps,
            frame_buf: [[0; 2]; BLOCK_FRAMES],
            frame6: [[0; 6]; BLOCK_FRAMES],
            ep_frame_div: 0,
            sleep_acc_us: 0,
            frame_count: 0,
            frame_count_time_ms: 0,
            next_frame_time_us: 0,
            pace_gp: false,
            snapshot_just_loaded: false,
            monitor,
            stuck: StuckState::default(),
            batch_gp,
            trap_park,
        }));

        let irq_lock = Arc::new(Mutex::new(()));
        let gate = Arc::new((Mutex::new(Gate::default()), Condvar::new()));
        let halted = Arc::new(AtomicBool::new(true));
        let exiting = Arc::new(AtomicBool::new(false));
        let gain = Arc::new(AtomicU32::new(1.0f32.to_bits()));
        let blocks_pushed = Arc::new(AtomicU64::new(0));

        let apu = Self {
            shared,
            vp,
            inner,
            wake,
            irq_lock,
            gate,
            halted,
            exiting,
            gain,
            blocks_pushed,
            time_held: Mutex::new(TimeHeld::default()),
            frame_thread: Mutex::new(None),
        };
        apu.set_gain(options.volume, options.muted);
        apu.reset_locked();

        let shared_t = Arc::clone(&apu.shared);
        let vp_t = Arc::clone(&apu.vp);
        let inner_t = Arc::clone(&apu.inner);
        let wake_t = Arc::clone(&apu.wake);
        let irq_lock_t = Arc::clone(&apu.irq_lock);
        let gate_t = Arc::clone(&apu.gate);
        let halted_t = Arc::clone(&apu.halted);
        let exiting_t = Arc::clone(&apu.exiting);
        let gain_t = Arc::clone(&apu.gain);
        let blocks_t = Arc::clone(&apu.blocks_pushed);

        let handle = thread::Builder::new()
            .name("apu.frame".into())
            .stack_size(8 << 20)
            .spawn(move || {
                xb_types::thread::pacing();
                frame_thread_loop(
                    &shared_t,
                    &vp_t,
                    &inner_t,
                    &wake_t,
                    &irq_lock_t,
                    &gate_t,
                    &halted_t,
                    &exiting_t,
                    &gain_t,
                    &blocks_t,
                );
            })
            .map_err(|_| {
                apu.vp.shutdown();
                ACTIVE.store(false, Ordering::Release);
                ApuError::Init
            })?;

        *lock(&apu.frame_thread) = Some(handle);
        if !apu.wait_parked() {
            apu.shutdown();
            return Err(ApuError::Init);
        }
        Ok(apu)
    }

    /// Recomputes `ISTS.GINTSTS` and updates the `Irq::Apu` line under `irq_lock`.
    fn update_irq(&self) {
        update_irq_line(&self.shared, &self.irq_lock);
    }

    /// Current 48 kHz sample count derived from guest time.
    fn gscnt_now(&self) -> u32 {
        ((u128::from(self.shared.host.guest_time_ns()) * 6) / 125_000) as u32
    }

    /// Reads a register in the `0x80000`-byte APU window.
    pub(crate) fn mmio_read(&self, off: u32, size: u8) -> u32 {
        if !matches!(size, 1 | 2 | 4)
            || off.checked_add(u32::from(size)).is_none_or(|end| end > MMIO_LEN)
        {
            return 0;
        }
        let v = if (0x2_0000..0x3_0000).contains(&off) {
            self.vp.mmio_read(off - 0x2_0000, size)
        } else if (0x3_0000..0x4_0000).contains(&off) {
            lock(&self.inner).dsps.gp_read(off - 0x3_0000)
        } else if (0x5_0000..0x6_0000).contains(&off) {
            lock(&self.inner).dsps.ep_read(off - 0x5_0000)
        } else {
            self.main_read(off)
        };
        let mask = if size == 4 { u32::MAX } else { (1u32 << (8 * size)) - 1 };
        v & mask
    }

    /// Writes a register in the `0x80000`-byte APU window. Returns `false` if a
    /// retryable write timed out waiting on a voice spinlock.
    pub(crate) fn mmio_write(&self, off: u32, size: u8, value: u32, may_retry: bool) -> bool {
        if !matches!(size, 1 | 2 | 4)
            || off.checked_add(u32::from(size)).is_none_or(|end| end > MMIO_LEN)
        {
            return true;
        }
        let mask = if size == 4 { u32::MAX } else { (1u32 << (8 * size)) - 1 };
        let val = value & mask;
        with_mmio_retry(may_retry, || {
            if (0x2_0000..0x3_0000).contains(&off) {
                self.vp.mmio_write(off - 0x2_0000, val, size);
            } else if (0x3_0000..0x4_0000).contains(&off) {
                lock(&self.inner).dsps.gp_write(off - 0x3_0000, val);
            } else if (0x5_0000..0x6_0000).contains(&off) {
                let mut inner = lock(&self.inner);
                if inner.dsps.ep_write(off - 0x5_0000, val) {
                    inner.ep_frame_div = 0;
                }
            } else {
                self.main_write(off, val);
            }
        })
    }

    fn main_read(&self, addr: u32) -> u32 {
        match addr {
            NV_PAPU_XGSCNT => self.gscnt_now().wrapping_sub(self.shared.reg_load(NV_PAPU_XGSCNT)),
            _ => self.shared.reg_load(addr),
        }
    }

    fn main_write(&self, addr: u32, val: u32) {
        match addr {
            NV_PAPU_ISTS => {
                self.shared.reg_and(NV_PAPU_ISTS, !val);
                self.shared.ists_writes.fetch_add(1, Ordering::SeqCst);
                self.update_irq();
                self.wake.notify_all();
            }
            NV_PAPU_FECTL | NV_PAPU_SECTL => {
                self.shared.reg_store(addr, val);
                self.wake.notify_all();
            }
            NV_PAPU_FEMEMDATA => {
                let target = self.shared.reg_load(NV_PAPU_FEMEMADDR);
                self.shared.ram_st32(u64::from(target), val);
                self.shared.reg_store(NV_PAPU_FEMEMDATA, val);
            }
            NV_PAPU_XGSCNT => {
                self.shared.reg_store(NV_PAPU_XGSCNT, self.gscnt_now().wrapping_sub(val));
            }
            NV_PAPU_VPVADDR => {
                self.shared.reg_store(NV_PAPU_VPVADDR, val);
                self.vp.refresh_voice_cache(val);
            }
            NV_PAPU_VPSSLADDR => {
                self.shared.reg_store(NV_PAPU_VPSSLADDR, val);
                self.vp.refresh_ssl_cache(val);
            }
            _ => {
                self.shared.reg_store(addr, val);
            }
        }
    }

    /// Reads state needed by the kernel's wait-loop walk.
    pub(crate) fn walk_state(&self, key: u32) -> u64 {
        match key {
            0 => u64::from(self.shared.reg_load(NV_PAPU_FECV)),
            1 => u64::from(self.shared.reg_load(NV_PAPU_FEDECMETH)),
            2 => u64::from(self.shared.reg_load(NV_PAPU_FEDECPARAM)),
            3 => u64::from(self.shared.reg_load(NV_PAPU_FECTL)),
            k if k >= 0x1_0000 => self.vp.walk_voice_locked(k - 0x1_0000),
            _ => 0,
        }
    }

    pub(crate) fn set_started(&self, started: bool) -> bool {
        self.change_gate(|g| g.started = started)
    }

    pub(crate) fn set_paused(&self, paused: bool) -> bool {
        self.change_gate(|g| g.paused = paused)
    }

    pub(crate) fn set_resetting(&self, resetting: bool) -> bool {
        self.change_gate(|g| g.resetting = resetting)
    }

    pub(crate) fn running(&self) -> bool {
        !self.halted.load(Ordering::Acquire)
    }

    fn change_gate(&self, change: impl FnOnce(&mut Gate)) -> bool {
        let halted = {
            let mut gate = lock(&self.gate.0);
            change(&mut gate);
            let halted = gate.halted();
            if !halted {
                self.shared.sink.set_paused(false);
            }
            self.halted.store(halted, Ordering::Release);
            self.gate.1.notify_all();
            halted
        };
        if !halted {
            return true;
        }
        self.wake.notify_all();
        let parked = self.wait_parked();
        self.shared.sink.set_paused(true);
        parked
    }

    fn wait_parked(&self) -> bool {
        let gate = lock(&self.gate.0);
        let (gate, timeout) = self
            .gate
            .1
            .wait_timeout_while(gate, HALT_TIMEOUT, |g| !g.parked && !g.exiting)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        drop(gate);
        if timeout.timed_out() {
            log::warn!(target: "apu", "the frame thread did not stop within {HALT_TIMEOUT:?}");
        }
        !timeout.timed_out()
    }

    fn reset_locked(&self) {
        let mut inner = lock(&self.inner);
        self.shared.clear_regs();
        self.vp.reset();
        inner.dsps.reset_on_apu_reset();
        self.shared.set_irq.store(false, Ordering::Relaxed);
        inner.snapshot_just_loaded = false;
        inner.next_frame_time_us = 0;
        self.wake.notify_all();
    }

    /// Resets registers and voice state while the frame thread is parked.
    pub(crate) fn reset(&self) {
        self.reset_locked();
        self.shared.irq.lower(Irq::Apu);
    }

    /// Saves or loads the APU state through `forge-state` (`APU ` version 2).
    pub(crate) fn state(&self, io: &mut StateIo) {
        let loading = io.loading();
        io.section(*b"APU ", 2, |io, ver| {
            if loading && ver < 2 {
                io.fail("the state's audio processor part is from an older build");
                return;
            }
            if loading {
                self.reset_locked();
            }
            let mut inner = lock(&self.inner);
            for slot in &self.shared.regs {
                let mut val = slot.load(Ordering::Relaxed);
                val.state(io);
                if loading {
                    slot.store(val, Ordering::Relaxed);
                }
            }
            self.vp.state(io);
            inner.dsps.state(io);
            if loading && io.failed().is_none() {
                self.vp.refresh_voice_cache(self.shared.reg_load(NV_PAPU_VPVADDR));
                self.vp.refresh_ssl_cache(self.shared.reg_load(NV_PAPU_VPSSLADDR));
                self.vp.restore_hrtf();
                self.shared
                    .reg_and(NV_PAPU_ISTS, !(NV_PAPU_ISTS_FEVINTSTS | NV_PAPU_ISTS_FENINTSTS));
                self.shared.set_irq.store(false, Ordering::Relaxed);
                inner.snapshot_just_loaded = true;
                drop(inner);
                self.update_irq();
            }
            self.wake.notify_all();
        });
    }

    pub(crate) fn set_gain(&self, volume: f32, muted: bool) {
        let gain = if muted || volume.is_nan() { 0.0 } else { volume.clamp(0.0, 1.0) };
        self.gain.store(gain.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn set_hrtf(&self, on: bool) {
        self.shared.hrtf_enabled.store(on, Ordering::Relaxed);
    }

    /// Boosts GP execution and waits briefly for `*word_pa` in guest RAM to clear.
    pub(crate) fn mailbox_wait(&self, word_pa: u32) -> bool {
        if !word_pa.is_multiple_of(4)
            || word_pa.checked_add(4).is_none_or(|end| end > self.shared.ram.len())
        {
            return false;
        }
        self.shared.gp_boost_until_us.store(self.shared.host_us() + GP_BOOST_US, Ordering::Relaxed);
        // SAFETY: `word_pa` is checked to be 4-byte aligned and completely
        // inside `GuestRam`, which stays mapped for the lifetime of `Apu`.
        let word = unsafe { &*self.shared.ram.as_ptr().add(word_pa as usize).cast::<AtomicU32>() };
        if word.load(Ordering::Acquire) == 0 {
            return true;
        }
        let deadline = Instant::now() + Duration::from_millis(2);
        while Instant::now() < deadline {
            if word.load(Ordering::Acquire) == 0 {
                return true;
            }
            thread::sleep(Duration::from_micros(50));
        }
        word.load(Ordering::Acquire) == 0
    }

    pub(crate) fn time_held(&self, ns: u64) {
        let mut th = lock(&self.time_held);
        th.held_ns = th.held_ns.saturating_add(ns);
        let s = ((u128::from(th.held_ns) * 6) / 125_000) as u32;
        let delta = s.wrapping_sub(th.counted);
        if delta != 0 {
            let cur = self.shared.reg_load(NV_PAPU_XGSCNT);
            self.shared.reg_store(NV_PAPU_XGSCNT, cur.wrapping_sub(delta));
            th.counted = s;
        }
    }

    pub(crate) fn channels(&self) -> Channels {
        self.shared.channels
    }

    pub(crate) fn blocks_pushed(&self) -> u64 {
        self.blocks_pushed.load(Ordering::Relaxed)
    }

    /// Stops the frame thread, shuts down voice workers, lowers the IRQ line,
    /// and releases the process singleton guard.
    pub(crate) fn shutdown(&self) {
        if self.exiting.swap(true, Ordering::AcqRel) {
            return;
        }
        self.wake.notify_all();
        {
            let mut gate = lock(&self.gate.0);
            gate.exiting = true;
            self.gate.1.notify_all();
        }
        if let Some(handle) = lock(&self.frame_thread).take() {
            let _ = handle.join();
        }
        self.vp.shutdown();
        self.shared.irq.lower(Irq::Apu);
        ACTIVE.store(false, Ordering::Release);
    }
}

impl Drop for McpxApu {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn update_irq_line(shared: &ApuShared, irq_lock: &Mutex<()>) {
    let _guard = lock(irq_lock);
    if (shared.reg_load(NV_PAPU_FECTL) & NV_PAPU_FECTL_FEMETHMODE_TRAPPED) != 0 {
        shared.reg_or(NV_PAPU_ISTS, NV_PAPU_ISTS_FETINTSTS);
    }
    let ien = shared.reg_load(NV_PAPU_IEN);
    let ists = shared.reg_load(NV_PAPU_ISTS);
    if (ien & NV_PAPU_ISTS_GINTSTS) != 0 && ((ists & !NV_PAPU_ISTS_GINTSTS) & ien) != 0 {
        shared.reg_or(NV_PAPU_ISTS, NV_PAPU_ISTS_GINTSTS);
        shared.irq.set(Irq::Apu, true);
    } else {
        shared.reg_and(NV_PAPU_ISTS, !NV_PAPU_ISTS_GINTSTS);
        shared.irq.set(Irq::Apu, false);
    }
}

fn frames_stopped(shared: &ApuShared, trap_park: bool) -> bool {
    let mode = shared.reg_load(NV_PAPU_FECTL) & NV_PAPU_FECTL_FEMETHMODE;
    let xcnt_off = get_mask(shared.reg_load(NV_PAPU_SECTL), NV_PAPU_SECTL_XCNTMODE)
        == NV_PAPU_SECTL_XCNTMODE_OFF;
    xcnt_off
        || (mode != NV_PAPU_FECTL_FEMETHMODE_FREE_RUNNING
            && (mode != NV_PAPU_FECTL_FEMETHMODE_TRAPPED || trap_park))
}

fn stuck_check(shared: &ApuShared, vp: &VoiceProcessor, stuck: &mut StuckState, now_ms: i64) {
    if now_ms - stuck.at_ms < 1000 {
        return;
    }
    stuck.at_ms = now_ms;
    let fectl = shared.reg_load(NV_PAPU_FECTL);
    let ists = shared.reg_load(NV_PAPU_ISTS);
    let acks = shared.ists_writes.load(Ordering::Relaxed);
    let mut now = 0u32;
    if (fectl & NV_PAPU_FECTL_FEMETHMODE) == NV_PAPU_FECTL_FEMETHMODE_TRAPPED {
        now |= STUCK_TRAP;
    }
    if (ists & NV_PAPU_ISTS_GINTSTS) != 0 && acks == stuck.ists_writes {
        now |= STUCK_IRQ;
    }
    stuck.ists_writes = acks;
    let fresh = now & stuck.seen & !stuck.logged;
    stuck.seen = now;
    stuck.logged &= now;
    if fresh != 0 {
        stuck.logged |= fresh;
        let trap_msg = if (fresh & STUCK_TRAP) != 0 { "the FE trapped" } else { "" };
        let sep = if fresh == (STUCK_TRAP | STUCK_IRQ) { ", " } else { "" };
        let irq_msg =
            if (fresh & STUCK_IRQ) != 0 { "the interrupt up, not acknowledged" } else { "" };
        log::warn!(
            target: "apu",
            "stuck: {trap_msg}{sep}{irq_msg} for a second | FECTL {fectl:08x} (method {:04x} {:08x}) ISTS {ists:08x} IEN {:08x} SECTL {:08x}, VOICE_OFFs waiting: {}",
            shared.reg_load(NV_PAPU_FEDECMETH),
            shared.reg_load(NV_PAPU_FEDECPARAM),
            shared.reg_load(NV_PAPU_IEN),
            shared.reg_load(NV_PAPU_SECTL),
            if vp.off_pending() { "yes" } else { "no" },
        );
    }
}

fn sleep_until<'a>(
    shared: &ApuShared,
    exiting: &AtomicBool,
    halted: &AtomicBool,
    inner_mtx: &'a Mutex<ApuInner>,
    guard: MutexGuard<'a, ApuInner>,
    deadline_us: i64,
) -> MutexGuard<'a, ApuInner> {
    let mut g = guard;
    while !exiting.load(Ordering::Acquire) && !halted.load(Ordering::Acquire) {
        let remaining_us = deadline_us - shared.host_us();
        if remaining_us <= 50 {
            break;
        }
        drop(g);
        let sleep_us = remaining_us.min(EP_FRAME_US_I64) as u64;
        thread::sleep(Duration::from_micros(sleep_us));
        g = lock(inner_mtx);
    }
    g
}

fn push_output_frame(
    shared: &ApuShared,
    gain: &AtomicU32,
    blocks_pushed: &AtomicU64,
    frame_buf: &[[i16; 2]; BLOCK_FRAMES],
    frame6: &[[i16; 6]; BLOCK_FRAMES],
) {
    let gain_val = f32::from_bits(gain.load(Ordering::Relaxed));
    let samples: &[i16] = match shared.channels {
        Channels::Stereo => frame_buf.as_flattened(),
        Channels::Surround51 => frame6.as_flattened(),
    };
    if gain_val >= 1.0 {
        shared.sink.push(samples);
    } else {
        let mut scaled = [0i16; BLOCK_FRAMES * 6];
        for (dst, &src) in scaled.iter_mut().zip(samples.iter()) {
            *dst = (f32::from(src) * gain_val) as i16;
        }
        shared.sink.push(&scaled[..samples.len()]);
    }
    blocks_pushed.fetch_add(1, Ordering::Relaxed);
}

#[expect(
    clippy::too_many_arguments,
    reason = "frame thread entry receives the shared synchronization handles"
)]
fn frame_thread_loop(
    shared: &Arc<ApuShared>,
    vp: &Arc<VoiceProcessor>,
    inner_mtx: &Arc<Mutex<ApuInner>>,
    wake: &Arc<Condvar>,
    irq_lock: &Arc<Mutex<()>>,
    gate: &Arc<(Mutex<Gate>, Condvar)>,
    halted: &Arc<AtomicBool>,
    exiting: &Arc<AtomicBool>,
    gain: &Arc<AtomicU32>,
    blocks_pushed: &Arc<AtomicU64>,
) {
    let mut off_since_us: i64 = 0;
    let mut inner = lock(inner_mtx);
    let frame_bytes = (BLOCK_FRAMES * 2 * shared.channels.count()) as i32;

    while !exiting.load(Ordering::Acquire) {
        if halted.load(Ordering::Acquire) {
            drop(inner);
            {
                let mut g = lock(&gate.0);
                g.parked = true;
                gate.1.notify_all();
                while g.halted() && !g.exiting {
                    g = gate.1.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                g.parked = false;
            }
            inner = lock(inner_mtx);
            continue;
        }

        let xcntmode = get_mask(shared.reg_load(NV_PAPU_SECTL), NV_PAPU_SECTL_XCNTMODE);
        let fectl = shared.reg_load(NV_PAPU_FECTL);
        if xcntmode == NV_PAPU_SECTL_XCNTMODE_OFF
            || (fectl & NV_PAPU_FECTL_FEMETHMODE_TRAPPED) != 0
            || (fectl & NV_PAPU_FECTL_FEMETHMODE_HALTED) != 0
        {
            shared.set_irq.store(true, Ordering::Relaxed);
        }

        if shared.set_irq.swap(false, Ordering::SeqCst) {
            if inner.snapshot_just_loaded {
                shared.reg_and(NV_PAPU_ISTS, !(NV_PAPU_ISTS_FEVINTSTS | NV_PAPU_ISTS_FENINTSTS));
                inner.snapshot_just_loaded = false;
            } else {
                update_irq_line(shared, irq_lock);
            }
        }

        if frames_stopped(shared, inner.trap_park) {
            let (g, _) = wake
                .wait_timeout(inner, Duration::from_micros(EP_FRAME_US))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner = g;

            let now_us = shared.host_us();
            if !vp.off_pending() {
                off_since_us = 0;
            } else if off_since_us == 0 {
                off_since_us = now_us;
            } else if now_us - off_since_us >= OFF_WAIT_US {
                vp.off_notify_all();
                off_since_us = 0;
            }
            stuck_check(shared, vp, &mut inner.stuck, now_us / 1000);
            continue;
        }
        off_since_us = 0;

        // Throttle and pace GP/EP frames against the output sink.
        if !inner.ep_frame_div.is_multiple_of(8) {
            if inner.pace_gp && inner.monitor.fifo_capacity_bytes > 0 {
                let t0 = shared.host_us();
                let batch = inner.batch_gp;
                let boosted = shared.gp_boost_until_us.load(Ordering::Relaxed) > t0;
                let sub = inner.ep_frame_div % 8;
                if batch <= 1 || sub.is_multiple_of(batch) || boosted {
                    let deadline = inner.next_frame_time_us;
                    inner = sleep_until(shared, exiting, halted, inner_mtx, inner, deadline);
                }
                inner.next_frame_time_us += GP_FRAME_US;
                inner.sleep_acc_us += shared.host_us() - t0;
            }
        } else {
            inner.pace_gp = false;
            if inner.monitor.fifo_capacity_bytes > 0 {
                let takes = (shared.sink.largest_period_frames() * 2 * shared.channels.count())
                    .min(i32::MAX as usize) as i32;
                if takes > inner.monitor.device_buffer_bytes / 4 * 5 {
                    inner.monitor.fit(takes, frame_bytes);
                    shared
                        .device_buffer_bytes
                        .store(inner.monitor.device_buffer_bytes, Ordering::Relaxed);
                    let fsz = (2 * shared.channels.count()) as i32;
                    log::debug!(
                        target: "apu",
                        "the output takes {} frames at a time: {} to {} frames kept queued",
                        takes / fsz,
                        inner.monitor.queued_bytes_low / fsz,
                        inner.monitor.queued_bytes_high / fsz,
                    );
                }

                let start_us = shared.host_us();
                let mut queued_bytes = shared.out_queued_bytes();
                while !exiting.load(Ordering::Acquire)
                    && !halted.load(Ordering::Acquire)
                    && queued_bytes >= inner.monitor.queued_bytes_high
                {
                    let (g, _) = wake
                        .wait_timeout(inner, Duration::from_millis(EP_FRAME_US / 1000))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    inner = g;
                    if exiting.load(Ordering::Acquire) {
                        break;
                    }
                    queued_bytes = shared.out_queued_bytes();
                }

                if queued_bytes > inner.monitor.queued_bytes_low {
                    let now_us = shared.host_us();
                    if inner.next_frame_time_us == 0
                        || now_us - inner.next_frame_time_us > EP_FRAME_US_I64
                    {
                        inner.next_frame_time_us = now_us;
                    }
                    let deadline = inner.next_frame_time_us;
                    inner = sleep_until(shared, exiting, halted, inner_mtx, inner, deadline);
                    inner.next_frame_time_us += EP_FRAME_US_I64 - 7 * GP_FRAME_US;
                    inner.pace_gp = true;

                    let mid =
                        (inner.monitor.queued_bytes_low + inner.monitor.queued_bytes_high) / 2;
                    inner.next_frame_time_us +=
                        i64::from(queued_bytes > mid) - i64::from(queued_bytes < mid);
                } else {
                    inner.next_frame_time_us = start_us;
                }
                inner.sleep_acc_us += shared.host_us() - start_us;
            }
        }

        if halted.load(Ordering::Acquire) || exiting.load(Ordering::Acquire) {
            continue;
        }

        // Run one SE frame: VP voices followed by GP/EP DSPs.
        inner.dsps.update_preference();
        let now_ms = shared.host_ms();
        if now_ms - inner.frame_count_time_ms >= 1000 {
            stuck_check(shared, vp, &mut inner.stuck, now_ms);
            inner.frame_count_time_ms = now_ms;
            inner.frame_count = 0;
            inner.sleep_acc_us = 0;
        }
        inner.frame_count += 1;

        let mut mixbins = [[0.0f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS];
        let ep_div = inner.ep_frame_div;
        {
            let inner_ref = &mut *inner;
            vp.frame(&mut mixbins, &mut inner_ref.frame_buf, &mut inner_ref.frame6, ep_div);
            inner_ref.dsps.frame(&mixbins, &mut inner_ref.frame_buf, &mut inner_ref.frame6, ep_div);
        }

        if (inner.ep_frame_div + 1).is_multiple_of(8) {
            if inner.monitor.fifo_capacity_bytes > 0 {
                push_output_frame(shared, gain, blocks_pushed, &inner.frame_buf, &inner.frame6);
            }
            inner.frame_buf = [[0; 2]; BLOCK_FRAMES];
            inner.frame6 = [[0; 6]; BLOCK_FRAMES];
        }
        inner.ep_frame_div = inner.ep_frame_div.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_watermarks_use_two_thirds_of_post_drain_headroom() {
        let frame_bytes = (BLOCK_FRAMES * 4) as i32; // 1024 bytes stereo
        let fifo_capacity_bytes = 48 * frame_bytes; // 49152 bytes (12288 frames)
        let mut timing = MonitorTiming {
            fifo_capacity_bytes,
            device_buffer_bytes: 0,
            queued_bytes_low: 0,
            queued_bytes_high: 0,
        };

        // Typical 512-frame period (2048 bytes): high = 4 periods, low = 2 periods.
        timing.fit(512 * 4, frame_bytes);
        assert_eq!(timing.device_buffer_bytes, 2048);
        assert_eq!(timing.queued_bytes_high, 8192);
        assert_eq!(timing.queued_bytes_low, 4096);

        // Large 8192-frame period (32768 bytes) near ring capacity: high is
        // capped at max_high (48128), and low = ((48128 - 32768) * 2) / 3 = 10240
        // so a single callback leaves the ring above low (15360 > 10240).
        timing.fit(8192 * 4, frame_bytes);
        assert_eq!(timing.queued_bytes_high, 48_128);
        assert_eq!(timing.queued_bytes_low, 10_240);
        assert!(timing.queued_bytes_high - timing.device_buffer_bytes > timing.queued_bytes_low);

        // Period exceeding max_high saturates low cleanly at 0.
        timing.fit(fifo_capacity_bytes * 2, frame_bytes);
        assert_eq!(timing.queued_bytes_high, 48_128);
        assert_eq!(timing.queued_bytes_low, 0);
    }

    #[test]
    fn default_period_is_512_frames_and_51_folds_to_stereo_on_narrow_devices() {
        assert_eq!(APU_SAMPLES_DEFAULT, 512);
        assert_eq!(fit_output_channels(Channels::Surround51, Some(1)), Channels::Stereo);
        assert_eq!(fit_output_channels(Channels::Surround51, Some(2)), Channels::Stereo);
        assert_eq!(fit_output_channels(Channels::Surround51, Some(6)), Channels::Surround51);
        assert_eq!(fit_output_channels(Channels::Surround51, None), Channels::Surround51);
        assert_eq!(fit_output_channels(Channels::Stereo, Some(6)), Channels::Stereo);
    }
}

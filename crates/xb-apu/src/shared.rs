//! Shared state accessed across the APU's guest-CPU, frame, and voice-worker
//! threads: the register file, guest RAM view, host callbacks, and timing.

use std::cell::Cell;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU8, AtomicU32, Ordering};
use std::time::Instant;

use xb_types::irq::IrqHub;

use crate::regs::{self, MonitorPoint};
use crate::sink::{AudioSink, Channels};
use crate::{ApuHost, GuestRam};

/// Number of `u32` slots in the main APU register file (indexed by byte offset
/// below `0x20000`, matching the hardware register map).
pub const APU_REGS_LEN: usize = 0x2_0000;

thread_local! {
    /// Set while the guest-CPU thread is inside `try_mmio_write`.
    static RETRY_ALLOWED: Cell<bool> = const { Cell::new(false) };
    /// Set by `request_mmio_retry` when a voice spinlock wait times out.
    static RETRY_ASKED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with MMIO retry enabled when `may_retry` is true. Returns `true`
/// if the write completed, or `false` if a handler asked to retry it.
pub fn with_mmio_retry(may_retry: bool, f: impl FnOnce()) -> bool {
    RETRY_ALLOWED.set(may_retry);
    RETRY_ASKED.set(false);
    f();
    RETRY_ALLOWED.set(false);
    !RETRY_ASKED.replace(false)
}

/// Asks the current `try_mmio_write` caller to retry the guest store. Returns
/// `true` if the caller permits retrying.
pub fn request_mmio_retry() -> bool {
    let allowed = RETRY_ALLOWED.get();
    if allowed {
        RETRY_ASKED.set(true);
    }
    allowed
}

/// A lightweight spinlock for short critical sections (individual voices and
/// the front-end method trap gate).
pub struct SpinLock {
    locked: AtomicBool,
}

impl Default for SpinLock {
    fn default() -> Self {
        Self::new()
    }
}

impl SpinLock {
    /// Creates an unlocked spinlock.
    #[must_use]
    pub const fn new() -> Self {
        Self { locked: AtomicBool::new(false) }
    }

    /// Tries to acquire the lock without waiting. Returns `true` if acquired.
    #[inline]
    pub fn try_lock(&self) -> bool {
        !self.locked.swap(true, Ordering::Acquire)
    }

    /// Spins until the lock is acquired.
    #[inline]
    pub fn lock(&self) {
        while self.locked.swap(true, Ordering::Acquire) {
            while self.locked.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        }
    }

    /// Returns whether the lock is currently held (relaxed read for backoff).
    #[inline]
    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Relaxed)
    }

    /// Releases the lock.
    #[inline]
    pub fn unlock(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

/// State shared between the guest-CPU thread, the APU frame thread, and any
/// voice-mixing helper threads.
pub struct ApuShared {
    /// Main APU register file (byte offsets `< 0x20000`).
    pub regs: Box<[AtomicU32]>,
    /// Deferred interrupt evaluation request from VP / guest writes.
    pub set_irq: AtomicBool,
    /// Host view of guest physical RAM.
    pub ram: GuestRam,
    /// Machine callbacks (guest clock and dirty-RAM notifications).
    pub host: Arc<dyn ApuHost>,
    /// Interrupt hub for raising/lowering `Irq::Apu`.
    pub irq: Arc<IrqHub>,
    /// Audio output sink.
    pub sink: Arc<dyn AudioSink>,
    /// Output channel layout (stereo or 5.1).
    pub channels: Channels,
    /// Whether 3D voices apply HRTF convolution (modifiable at run time).
    pub hrtf_enabled: AtomicBool,
    /// Whether full GP+EP DSP execution is forced.
    pub full_dsp: AtomicBool,
    /// Active audio monitor point (`MonitorPoint as u8`).
    pub monitor_point: AtomicU8,
    /// Current audio device callback size in bytes (used by voice-lock waits).
    pub device_buffer_bytes: AtomicI32,
    /// Host microsecond deadline until which GP frames run to completion.
    pub gp_boost_until_us: AtomicI64,
    /// Count of guest writes to `NV_PAPU_ISTS` (for stuck-IRQ diagnostics).
    pub ists_writes: AtomicU32,
    /// Out-of-bounds VP RAM clamp counter.
    pub vp_oob_clamps: AtomicU32,
    /// Monotonic origin for `host_us` and `host_ms`.
    epoch: Instant,
}

impl ApuShared {
    /// Creates a new shared APU context with zeroed registers.
    #[must_use]
    pub fn new(
        ram: GuestRam,
        irq: Arc<IrqHub>,
        host: Arc<dyn ApuHost>,
        sink: Arc<dyn AudioSink>,
        channels: Channels,
        hrtf: bool,
        full_dsp: bool,
    ) -> Self {
        let mut regs = Vec::with_capacity(APU_REGS_LEN);
        regs.resize_with(APU_REGS_LEN, || AtomicU32::new(0));
        Self {
            regs: regs.into_boxed_slice(),
            set_irq: AtomicBool::new(false),
            ram,
            host,
            irq,
            sink,
            channels,
            hrtf_enabled: AtomicBool::new(hrtf),
            full_dsp: AtomicBool::new(full_dsp),
            monitor_point: AtomicU8::new(MonitorPoint::GpOrEp as u8),
            device_buffer_bytes: AtomicI32::new(0),
            gp_boost_until_us: AtomicI64::new(0),
            ists_writes: AtomicU32::new(0),
            vp_oob_clamps: AtomicU32::new(0),
            epoch: Instant::now(),
        }
    }

    /// Monotonic host time in microseconds since this APU was created.
    #[inline]
    #[must_use]
    pub fn host_us(&self) -> i64 {
        self.epoch.elapsed().as_micros() as i64
    }

    /// Monotonic host time in milliseconds since this APU was created.
    #[inline]
    #[must_use]
    pub fn host_ms(&self) -> i64 {
        self.epoch.elapsed().as_millis() as i64
    }

    /// Bytes currently queued in the audio sink.
    #[inline]
    #[must_use]
    pub fn out_queued_bytes(&self) -> i32 {
        let bytes = self.sink.queued_frames().saturating_mul(2 * self.channels.count());
        i32::try_from(bytes).unwrap_or(i32::MAX)
    }

    /// Reads the current monitor point.
    #[inline]
    #[must_use]
    pub fn monitor_point(&self) -> MonitorPoint {
        match self.monitor_point.load(Ordering::Relaxed) {
            0 => MonitorPoint::Ac97,
            1 => MonitorPoint::Vp,
            2 => MonitorPoint::Gp,
            3 => MonitorPoint::Ep,
            _ => MonitorPoint::GpOrEp,
        }
    }

    /// Stores the active monitor point.
    #[inline]
    pub fn set_monitor_point(&self, point: MonitorPoint) {
        self.monitor_point.store(point as u8, Ordering::Relaxed);
    }

    /// Reads register `off` (returns 0 if out of range).
    #[inline]
    #[must_use]
    pub fn reg_load(&self, off: u32) -> u32 {
        self.regs.get(off as usize).map_or(0, |r| r.load(Ordering::Relaxed))
    }

    /// Writes register `off` (ignored if out of range).
    #[inline]
    pub fn reg_store(&self, off: u32, val: u32) {
        if let Some(r) = self.regs.get(off as usize) {
            r.store(val, Ordering::Relaxed);
        }
    }

    /// Atomically ORs `bits` into register `off`.
    #[inline]
    pub fn reg_or(&self, off: u32, bits: u32) {
        if let Some(r) = self.regs.get(off as usize) {
            r.fetch_or(bits, Ordering::SeqCst);
        }
    }

    /// Atomically ANDs `mask` into register `off`.
    #[inline]
    pub fn reg_and(&self, off: u32, mask: u32) {
        if let Some(r) = self.regs.get(off as usize) {
            r.fetch_and(mask, Ordering::SeqCst);
        }
    }

    /// Updates a bitfield of register `off`.
    #[inline]
    pub fn reg_set_mask(&self, off: u32, mask: u32, val: u32) {
        if let Some(r) = self.regs.get(off as usize) {
            let mut cur = r.load(Ordering::Relaxed);
            regs::set_mask(&mut cur, mask, val);
            r.store(cur, Ordering::Relaxed);
        }
    }

    /// Clears all registers in the main file to zero.
    pub fn clear_regs(&self) {
        for r in &self.regs {
            r.store(0, Ordering::Relaxed);
        }
    }

    /// Reports a dirty guest RAM range `[pa, pa + len)` to the host.
    #[inline]
    pub fn ram_written(&self, pa: u32, len: u32) {
        self.host.ram_written(pa, len);
    }

    /// Returns whether `[pa, pa + len)` lies completely within guest RAM.
    #[inline]
    #[must_use]
    pub fn ram_in_bounds(&self, pa: u64, len: u64) -> bool {
        pa.checked_add(len).is_some_and(|end| end <= u64::from(self.ram.len()))
    }

    /// Clamps `[pa, pa + len)` into guest RAM, counting out-of-bounds accesses.
    #[inline]
    #[must_use]
    pub fn vp_clamp_addr(&self, pa: u64, len: u64) -> u64 {
        if self.ram_in_bounds(pa, len) {
            pa
        } else {
            self.vp_oob_clamps.fetch_add(1, Ordering::Relaxed);
            0
        }
    }

    /// Reads a little-endian `u32` from guest RAM at `pa`, returning 0 if out
    /// of bounds.
    #[inline]
    #[must_use]
    pub fn ram_ld32(&self, pa: u64) -> u32 {
        if !self.ram_in_bounds(pa, 4) {
            return 0;
        }
        let mut bytes = [0u8; 4];
        // SAFETY: `ram_in_bounds` verified `[pa, pa + 4)` lies inside the
        // mapping whose validity for cross-thread DMA reads the caller of
        // `GuestRam::new` guaranteed.
        unsafe {
            ptr::copy_nonoverlapping(self.ram.as_ptr().add(pa as usize), bytes.as_mut_ptr(), 4);
        }
        u32::from_le_bytes(bytes)
    }

    /// Reads a little-endian `u32` from guest RAM at `pa`, clamping out-of-bounds
    /// addresses to 0 as the voice processor does.
    #[inline]
    #[must_use]
    pub fn vp_ram_ld32(&self, pa: u64) -> u32 {
        let addr = self.vp_clamp_addr(pa, 4);
        self.ram_ld32(addr)
    }

    /// Writes a little-endian `u32` to guest RAM at `pa` and reports it dirty.
    #[inline]
    pub fn ram_st32(&self, pa: u64, val: u32) {
        if !self.ram_in_bounds(pa, 4) {
            return;
        }
        let bytes = val.to_le_bytes();
        // SAFETY: `ram_in_bounds` verified `[pa, pa + 4)` lies inside `GuestRam`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ram.as_ptr().add(pa as usize), 4);
        }
        self.host.ram_written(pa as u32, 4);
    }

    /// Writes a little-endian `u32` to guest RAM at `pa` without reporting it
    /// dirty immediately (used for batched voice table updates).
    #[inline]
    pub fn ram_st32_deferred(&self, pa: u64, val: u32) {
        if !self.ram_in_bounds(pa, 4) {
            return;
        }
        let bytes = val.to_le_bytes();
        // SAFETY: `ram_in_bounds` verified `[pa, pa + 4)` lies inside `GuestRam`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ram.as_ptr().add(pa as usize), 4);
        }
    }

    /// Writes a single byte to guest RAM at `pa` and reports it dirty.
    #[inline]
    pub fn ram_st8(&self, pa: u64, val: u8) {
        if !self.ram_in_bounds(pa, 1) {
            return;
        }
        // SAFETY: `ram_in_bounds` verified `pa` lies inside `GuestRam`.
        unsafe {
            self.ram.as_ptr().add(pa as usize).write(val);
        }
        self.host.ram_written(pa as u32, 1);
    }

    /// Copies bytes from guest RAM `[pa, pa + out.len())` into `out`. Returns
    /// `false` without copying if out of bounds.
    #[inline]
    pub fn ram_read_slice(&self, pa: u64, out: &mut [u8]) -> bool {
        if !self.ram_in_bounds(pa, out.len() as u64) {
            return false;
        }
        if !out.is_empty() {
            // SAFETY: `ram_in_bounds` verified the full slice lies in `GuestRam`.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.ram.as_ptr().add(pa as usize),
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
        }
        true
    }

    /// Copies bytes from guest RAM `[pa, pa + out.len())` into `out`, clamping
    /// out-of-bounds addresses to 0 as the voice processor does.
    #[inline]
    pub fn vp_ram_read_slice(&self, pa: u64, out: &mut [u8]) {
        let addr = self.vp_clamp_addr(pa, out.len() as u64);
        if !self.ram_read_slice(addr, out) {
            out.fill(0);
        }
    }

    /// Copies `data` into guest RAM `[pa, pa + data.len())` and reports it
    /// dirty. Returns `false` if out of bounds.
    #[inline]
    pub fn ram_write_slice(&self, pa: u64, data: &[u8]) -> bool {
        if !self.ram_write_slice_deferred(pa, data) {
            return false;
        }
        if !data.is_empty() {
            self.host.ram_written(pa as u32, data.len() as u32);
        }
        true
    }

    /// Copies `data` into guest RAM `[pa, pa + data.len())` without reporting
    /// dirty pages yet; the caller must call `host.ram_written` for every
    /// written page before the frame ends.
    #[inline]
    pub fn ram_write_slice_deferred(&self, pa: u64, data: &[u8]) -> bool {
        if !self.ram_in_bounds(pa, data.len() as u64) {
            return false;
        }
        if !data.is_empty() {
            // SAFETY: `ram_in_bounds` verified the full slice lies in `GuestRam`.
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.ram.as_ptr().add(pa as usize),
                    data.len(),
                );
            }
        }
        true
    }
}

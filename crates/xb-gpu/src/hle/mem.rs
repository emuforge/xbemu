//! Guest physical memory access, per-page GPU use/free tables, and write
//! barriers.
//!
//! Provides:
//! - [`GuestMem`]: checked access wrapper around the host mapping of Xbox
//!   physical RAM.
//! - [`PageUse`] and [`PageFree`]: thread-safe per-page (4 KiB) GPU timeline
//!   high-water marks and free counters.
//! - [`Barrier`] and [`BarrierHost`]: first-write synchronization, render
//!   target access guards, stale-frame fault handling, neighbour-page hot
//!   tracking, write-sequence counters, and visibility-report gating with zero
//!   global callbacks.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Log2 of the Xbox small page size (4 KiB).
pub const PAGE_SHIFT: u32 = 12;

/// Xbox small page size in bytes (4 KiB).
pub const PAGE_SIZE: u32 = 1u32 << PAGE_SHIFT;

/// Bitmask clearing the in-page offset bits of a guest physical address.
pub const PAGE_MASK: u32 = !(PAGE_SIZE - 1);

const WBLOCK_SHIFT: u32 = 6;
const STALE_RANGES: usize = 4;
const GUARD_RANGES: usize = 512;
const NBR_HOT: u16 = 256;
const NBR_MS: u32 = 100;
const RPT_PAGES: usize = 8;
const RPT_PENDING: usize = 256;
const RPT_WAIT_NS: u64 = 30_000_000;
const RPT_AHEAD_NS: u64 = 4_000_000;

/// Returns `true` when `[alo, alo + alen)` and `[blo, blo + blen)` share at
/// least one byte. Uses 64-bit arithmetic so ranges ending near 4 GiB never
/// wrap.
#[inline]
#[must_use]
pub const fn ranges_overlap(alo: u32, alen: u64, blo: u32, blen: u64) -> bool {
    let a = alo as u64;
    let b = blo as u64;
    alen != 0 && blen != 0 && a < b + blen && b < a + alen
}

/// Checked view over the host mapping of guest physical RAM.
///
/// Mirrors the device-DMA safety contract of `Gpu::new`: the backing mapping
/// must remain valid across all GPU threads and tolerate concurrent guest CPU
/// reads and writes.
#[derive(Clone, Copy, Debug)]
pub struct GuestMem {
    base: *mut u8,
    size: usize,
    ram_addr_base: u64,
}

// SAFETY: `GuestMem` carries a raw pointer to shared guest RAM whose lifetime
// and concurrent-access contract are established by `GuestMem::new`.
unsafe impl Send for GuestMem {}
// SAFETY: Same shared-memory DMA contract as `Send`.
unsafe impl Sync for GuestMem {}

impl GuestMem {
    /// Wraps a raw guest RAM mapping of `size` bytes at `base`, with dirty
    /// tracking address base `ram_addr_base`.
    ///
    /// # Safety
    ///
    /// If `size > 0`, `base` must be non-null and valid for reads and writes
    /// of `size` bytes from any thread for the entire lifetime of this
    /// `GuestMem` (and any clones of it), tolerating concurrent guest accesses.
    #[must_use]
    pub const unsafe fn new(base: *mut u8, size: usize, ram_addr_base: u64) -> Self {
        Self { base, size, ram_addr_base }
    }

    /// Creates an empty guest memory handle with zero bytes.
    #[must_use]
    pub const fn empty() -> Self {
        Self { base: std::ptr::null_mut(), size: 0, ram_addr_base: 0 }
    }

    /// Total size of guest RAM in bytes.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size as u64
    }

    /// Host dirty-bitmap base address corresponding to guest PA `0`.
    #[inline]
    #[must_use]
    pub const fn ram_addr_base(&self) -> u64 {
        self.ram_addr_base
    }

    /// Returns `true` if `[pa, pa + len)` lies completely within guest RAM.
    #[inline]
    #[must_use]
    pub const fn contains(&self, pa: u32, len: u32) -> bool {
        !self.base.is_null() && (pa as u64) + (len as u64) <= (self.size as u64)
    }

    /// Returns a host pointer to `[pa, pa + len)` or `None` if out of range.
    #[inline]
    #[must_use]
    pub fn ptr(&self, pa: u32, len: u32) -> Option<*mut u8> {
        if !self.contains(pa, len) {
            return None;
        }
        // SAFETY: `self.contains(pa, len)` verified `pa + len <= self.size`
        // and `self.base` is non-null.
        Some(unsafe { self.base.add(pa as usize) })
    }

    /// Copies bytes from guest physical address `pa` into `dst`.
    ///
    /// Returns `false` (leaving `dst` unmodified) if `[pa, pa + dst.len())`
    /// leaves guest RAM.
    pub fn read_bytes(&self, pa: u32, dst: &mut [u8]) -> bool {
        let Ok(len) = u32::try_from(dst.len()) else {
            return false;
        };
        let Some(src) = self.ptr(pa, len) else {
            return false;
        };
        if !dst.is_empty() {
            // SAFETY: `self.ptr(pa, len)` proved `src..src+len` is within the
            // valid guest RAM mapping, and `dst` is a disjoint caller buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(src.cast_const(), dst.as_mut_ptr(), dst.len());
            }
        }
        true
    }

    /// Copies `src` into guest physical address `pa`.
    ///
    /// Returns `false` if `[pa, pa + src.len())` leaves guest RAM.
    pub fn write_bytes(&self, pa: u32, src: &[u8]) -> bool {
        let Ok(len) = u32::try_from(src.len()) else {
            return false;
        };
        let Some(dst) = self.ptr(pa, len) else {
            return false;
        };
        if !src.is_empty() {
            // SAFETY: `self.ptr(pa, len)` proved `dst..dst+len` is within the
            // valid guest RAM mapping, and `src` is a disjoint caller buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            }
        }
        true
    }

    /// Reads a single byte at `pa`, or `None` if out of range.
    #[inline]
    #[must_use]
    pub fn read_u8(&self, pa: u32) -> Option<u8> {
        let mut b = [0u8; 1];
        self.read_bytes(pa, &mut b).then_some(b[0])
    }

    /// Reads a little-endian `u16` at `pa`, or `None` if out of range.
    #[inline]
    #[must_use]
    pub fn read_u16(&self, pa: u32) -> Option<u16> {
        let mut b = [0u8; 2];
        self.read_bytes(pa, &mut b).then(|| u16::from_le_bytes(b))
    }

    /// Reads a little-endian `u32` at `pa`, or `None` if out of range.
    #[inline]
    #[must_use]
    pub fn read_u32(&self, pa: u32) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_bytes(pa, &mut b).then(|| u32::from_le_bytes(b))
    }

    /// Writes a single byte at `pa`.
    #[inline]
    pub fn write_u8(&self, pa: u32, v: u8) -> bool {
        self.write_bytes(pa, &[v])
    }

    /// Writes a little-endian `u16` at `pa`.
    #[inline]
    pub fn write_u16(&self, pa: u32, v: u16) -> bool {
        self.write_bytes(pa, &v.to_le_bytes())
    }

    /// Writes a little-endian `u32` at `pa`.
    #[inline]
    pub fn write_u32(&self, pa: u32, v: u32) -> bool {
        self.write_bytes(pa, &v.to_le_bytes())
    }

    /// Copies `dst.len()` contiguous little-endian `u32` words starting at
    /// `pa` into `dst`.
    pub fn read_words(&self, pa: u32, dst: &mut [u32]) -> bool {
        let Some(bytes_len) = dst.len().checked_mul(4) else {
            return false;
        };
        let Ok(len) = u32::try_from(bytes_len) else {
            return false;
        };
        let Some(src) = self.ptr(pa, len) else {
            return false;
        };
        for (i, slot) in dst.iter_mut().enumerate() {
            let mut b = [0u8; 4];
            // SAFETY: `self.ptr(pa, len)` proved `src..(src + 4*dst.len())` is
            // within the guest RAM mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(i * 4).cast_const(), b.as_mut_ptr(), 4);
            }
            *slot = u32::from_le_bytes(b);
        }
        true
    }

    /// Borrows `[pa, pa + len)` directly as a byte slice.
    ///
    /// # Safety
    ///
    /// The caller must ensure no concurrent mutable Rust references alias this
    /// range and tolerate any concurrent guest-RAM DMA semantics.
    #[must_use]
    pub unsafe fn slice(&self, pa: u32, len: u32) -> Option<&[u8]> {
        let p = self.ptr(pa, len)?;
        // SAFETY: `self.ptr` verified bounds; aliasing is upheld by caller.
        Some(unsafe { std::slice::from_raw_parts(p.cast_const(), len as usize) })
    }

    /// Borrows `[pa, pa + len)` directly as a mutable byte slice.
    ///
    /// # Safety
    ///
    /// The caller must ensure exclusive access to `[pa, pa + len)` for the
    /// lifetime of the returned slice.
    #[must_use]
    pub unsafe fn slice_mut(&mut self, pa: u32, len: u32) -> Option<&mut [u8]> {
        let p = self.ptr(pa, len)?;
        // SAFETY: `self.ptr` verified bounds; exclusivity is upheld by caller.
        Some(unsafe { std::slice::from_raw_parts_mut(p, len as usize) })
    }
}

/// Per-page (4 KiB) high-water mark of the last GPU timeline submission that
/// reads or writes each guest RAM page.
pub struct PageUse {
    v: Box<[AtomicU64]>,
    max: AtomicU64,
}

impl PageUse {
    /// Allocates a zeroed table covering `ram_bytes` of guest RAM.
    #[must_use]
    pub fn new(ram_bytes: u64) -> Self {
        let npages = ((ram_bytes >> PAGE_SHIFT) as usize).max(1);
        let mut v = Vec::with_capacity(npages);
        v.resize_with(npages, || AtomicU64::new(0));
        Self { v: v.into_boxed_slice(), max: AtomicU64::new(0) }
    }

    /// Number of 4 KiB pages tracked.
    #[inline]
    #[must_use]
    pub fn npages(&self) -> usize {
        self.v.len()
    }

    /// Highest timeline value ever recorded across all pages.
    #[inline]
    #[must_use]
    pub fn max(&self) -> u64 {
        self.max.load(Ordering::Acquire)
    }

    /// Records that GPU submission `value` uses `[pa, pa + len)`.
    pub fn mark(&self, pa: u32, len: u32, value: u64) {
        if len == 0 {
            return;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let limit = self.v.len();
        let mut i = first;
        while i <= last && i < limit {
            self.v[i].fetch_max(value, Ordering::Release);
            i += 1;
        }
        self.max.fetch_max(value, Ordering::Release);
    }

    /// Returns the highest GPU timeline value recorded on any page of
    /// `[pa, pa + len)`.
    #[must_use]
    pub fn get(&self, pa: u32, len: u32) -> u64 {
        if len == 0 {
            return 0;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let limit = self.v.len();
        let mut best = 0u64;
        let mut i = first;
        while i <= last && i < limit {
            let cur = self.v[i].load(Ordering::Acquire);
            if cur > best {
                best = cur;
            }
            i += 1;
        }
        best
    }
}

/// Per-page (4 KiB) counter of guest memory frees, used to detect when a
/// physical range has been reclaimed and reallocated to a new owner.
pub struct PageFree {
    n: Box<[AtomicU32]>,
}

impl PageFree {
    /// Allocates a zeroed free-count table covering `ram_bytes` of guest RAM.
    #[must_use]
    pub fn new(ram_bytes: u64) -> Self {
        let npages = ((ram_bytes >> PAGE_SHIFT) as usize).max(1);
        let mut n = Vec::with_capacity(npages);
        n.resize_with(npages, || AtomicU32::new(0));
        Self { n: n.into_boxed_slice() }
    }

    /// Number of 4 KiB pages tracked.
    #[inline]
    #[must_use]
    pub fn npages(&self) -> usize {
        self.n.len()
    }

    /// Increments the free count of every page overlapping `[pa, pa + len)`.
    pub fn mark(&self, pa: u32, len: u32) {
        if len == 0 {
            return;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let limit = self.n.len();
        let mut i = first;
        while i <= last && i < limit {
            self.n[i].fetch_add(1, Ordering::Release);
            i += 1;
        }
    }

    /// Returns the wrapping sum of free counts across `[pa, pa + len)`.
    #[must_use]
    pub fn count(&self, pa: u32, len: u32) -> u32 {
        if len == 0 {
            return 0;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let limit = self.n.len();
        let mut sum = 0u32;
        let mut i = first;
        while i <= last && i < limit {
            sum = sum.wrapping_add(self.n[i].load(Ordering::Acquire));
            i += 1;
        }
        sum
    }
}

/// Lifecycle state of a render-target memory guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardState {
    /// No guard exists for the queried range.
    None,
    /// Guard is closed and waiting for first access or an explicit landing.
    Armed,
    /// Guard is closed and a landing timeline value has already been requested.
    Landing,
    /// Guard was re-armed while the guest waited; pages remain open until the
    /// next arming.
    Open,
}

/// Classification of a guest access on a page closed by a guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaleNeighbourKind {
    /// Access touches a guarded target's own bytes, a frame buffer, or a
    /// report page; handle as a full stale access.
    None,
    /// Access touches only the guest's neighbour bytes beside a guarded
    /// target; emulate through the RAM view and keep the page closed.
    Emulate,
    /// Neighbour accesses on this edge page are hot; the page was reopened and
    /// the guest access can retry directly.
    Reopened,
}

/// First-write barrier counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarrierStats {
    /// First-write faults handled.
    pub traps: u64,
    /// First-write faults that had to wait for GPU completion.
    pub waits: u64,
    /// Cumulative nanoseconds spent waiting in first-write faults.
    pub wait_ns: u64,
    /// First-write faults hitting a page armed for GPU use.
    pub armed: u64,
    /// Unexpected traps when nothing had ever been armed or watched.
    pub unarmed: u64,
    /// Pages whose CPU cache lines were cleaned for GPU zero-copy reads.
    pub cleaned: u64,
}

/// Neighbour-access guard statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardStats {
    /// Neighbour accesses emulated on guard edge pages.
    pub neighbours: u64,
    /// Edge pages promoted to hot (left unguarded on edge overlap).
    pub hot: u64,
}

/// Visibility-report gate statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReportStats {
    /// Guest accesses that waited for pending visibility reports.
    pub waits: u64,
    /// Total nanoseconds spent waiting in the report gate.
    pub ns: u64,
    /// Report waits that timed out before the report was reached or written.
    pub timeouts: u64,
    /// Report waits released immediately because the decoder was held on the
    /// guest thread.
    pub held: u64,
    /// Pushed reports not gated because the pending table was full.
    pub lost: u64,
}

fn default_now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let origin = START.get_or_init(Instant::now);
    origin.elapsed().as_nanos() as u64
}

/// Host services required by [`Barrier`].
///
/// Replaces global C function pointers with an explicit trait so the barrier
/// can be driven by `GpuHost` in production and by mock hosts in unit tests.
pub trait BarrierHost: Send + Sync {
    /// Returns whether any page in `[ram_addr, ram_addr + len)` was written
    /// since the last call, and arms write tracking on those pages again.
    fn mem_test_and_clear(&self, ram_addr: u64, len: u64) -> bool;

    /// Marks `[ram_addr, ram_addr + len)` written by host/device DMA.
    fn mem_set_dirty(&self, ram_addr: u64, len: u64);

    /// Marks `[ram_addr, ram_addr + len)` landed from a render target while
    /// keeping existing protection.
    fn mem_landed(&self, ram_addr: u64, len: u64);

    /// Re-arms write tracking on `[pa, pa + len)` while preserving dirty bits.
    fn mem_rearm(&self, pa: u32, len: u32);

    /// Removes (`on = true`) or restores (`on = false`) all guest access on
    /// `[pa, pa + len)`.
    fn mem_noaccess(&self, pa: u32, len: u32, on: bool);

    /// Freezes (`on = true`) or resumes (`on = false`) guest clocks while the
    /// guest CPU thread waits on the GPU.
    fn guest_hold(&self, _on: bool) {}

    /// Latest GPU timeline value completed, or `None` if no waiter is active.
    fn gpu_completed(&self) -> Option<u64> {
        None
    }

    /// Waits until GPU timeline value `value` has completed.
    fn gpu_wait(&self, _value: u64) {}

    /// Flushes any open producer submission holding `value` before waiting.
    fn gpu_flush(&self, _value: u64) {}

    /// Returns `true` if a decoder catch-up callback is active (controlling
    /// whether [`Barrier::arm_copied`] arms spans).
    fn has_catch_up(&self) -> bool {
        false
    }

    /// Waits for the decoder to consume everything pushed before a guest store
    /// overwrites copied vertex/index data.
    fn catch_up(&self) {}

    /// Requests the image of stale frame `[pa, pa + len)` to be landed into
    /// guest RAM.
    fn stale_fill(&self, _pa: u32, _len: u32) {}

    /// Requests the image of guarded render target `[pa, pa + len)` to land
    /// (`read = true` when the guest is reading), returning the landing
    /// timeline value or `0` if nothing needs to land.
    fn guard_fill(&self, _pa: u32, _len: u32, _read: bool) -> u64 {
        0
    }

    /// Scans the guest push buffer up to PUT and returns the current frame
    /// counter, or `None` if report gating is disabled.
    fn report_scout(&self) -> Option<u32> {
        None
    }

    /// Returns `true` if the decoder is currently stalled waiting on the guest
    /// CPU thread itself.
    fn report_decoder_held(&self) -> bool {
        false
    }

    /// Cleans (and optionally invalidates) CPU data cache lines covering
    /// `[pa, pa + len)` on non-coherent UMA hosts.
    fn cache_clean(&self, _pa: u32, _len: u32, _invalidate: bool) {}

    /// Monotonic clock in nanoseconds.
    fn now_ns(&self) -> u64 {
        default_now_ns()
    }
}

#[derive(Clone, Copy, Debug)]
struct NoAccessRange {
    pa: u32,
    len: u32,
    guard: bool,
    open: bool,
    generation: u32,
    v: u64,
}

impl NoAccessRange {
    #[inline]
    const fn closed(&self) -> bool {
        !self.guard || !self.open
    }

    #[inline]
    const fn page_lo(&self) -> u32 {
        self.pa >> PAGE_SHIFT
    }

    #[inline]
    const fn page_hi(&self) -> u32 {
        (((self.pa as u64) + (self.len as u64) - 1) >> PAGE_SHIFT) as u32
    }
}

struct StaleTable {
    na: Vec<NoAccessRange>,
    guard_gen: u32,
    hot: Box<[u8]>,
    nbr_n: Box<[u16]>,
    nbr_t: Box<[u32]>,
    nbr_served: u64,
    nbr_hot: u64,
}

impl StaleTable {
    fn new(npages: usize) -> Self {
        Self {
            na: Vec::with_capacity(STALE_RANGES + GUARD_RANGES),
            guard_gen: 0,
            hot: vec![0; npages].into_boxed_slice(),
            nbr_n: vec![0; npages].into_boxed_slice(),
            nbr_t: vec![0; npages].into_boxed_slice(),
            nbr_served: 0,
            nbr_hot: 0,
        }
    }

    fn find_kind(&self, pa: u32, len: u32, guard: bool) -> Option<usize> {
        self.na.iter().position(|e| e.pa == pa && e.len == len && e.guard == guard)
    }

    fn find_closed(&self, pa: u32) -> Option<usize> {
        if let Some(i) = self.na.iter().position(|e| e.closed() && pa.wrapping_sub(e.pa) < e.len) {
            return Some(i);
        }
        let pg = pa >> PAGE_SHIFT;
        self.na.iter().position(|e| e.closed() && e.guard && pg >= e.page_lo() && pg <= e.page_hi())
    }

    fn page_covered(&self, p: u32, except: Option<usize>) -> bool {
        self.na
            .iter()
            .enumerate()
            .any(|(i, e)| Some(i) != except && e.closed() && p >= e.page_lo() && p <= e.page_hi())
    }

    fn count_kind(&self, guards: bool) -> (usize, Option<usize>) {
        let mut n = 0usize;
        let mut first = None;
        for (i, e) in self.na.iter().enumerate() {
            if e.guard == guards {
                if first.is_none() {
                    first = Some(i);
                }
                n += 1;
            }
        }
        (n, first)
    }

    fn close_guard_pages(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        let p0 = pa >> PAGE_SHIFT;
        let p1 = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as u32;
        let e0 = (pa & (PAGE_SIZE - 1)) != 0;
        let e1 = ((u64::from(pa) + u64::from(len)) & u64::from(PAGE_SIZE - 1)) != 0;
        let mut run = 0u32;
        let mut n = 0u32;
        for p in p0..=p1 + 1 {
            let hot_edge = p <= p1
                && (p as usize) < self.hot.len()
                && self.hot[p as usize] != 0
                && ((p == p0 && e0) || (p == p1 && e1));
            if p <= p1 && !hot_edge {
                if n == 0 {
                    run = p;
                }
                n += 1;
                continue;
            }
            if n > 0 {
                host.mem_noaccess(run << PAGE_SHIFT, n << PAGE_SHIFT, true);
                n = 0;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ReportEntry {
    pa: u32,
    frame: u32,
    seq: u32,
    decoded: bool,
}

struct ReportTable {
    page: [u32; RPT_PAGES],
    shut: [bool; RPT_PAGES],
    npages: usize,
    entries: Box<[ReportEntry; RPT_PENDING]>,
    seq: u32,
    waits: u64,
    ns: u64,
    timeouts: u64,
    held: u64,
    lost: u64,
}

impl ReportTable {
    fn new() -> Self {
        Self {
            page: [0; RPT_PAGES],
            shut: [false; RPT_PAGES],
            npages: 0,
            entries: Box::new([ReportEntry::default(); RPT_PENDING]),
            seq: 0,
            waits: 0,
            ns: 0,
            timeouts: 0,
            held: 0,
            lost: 0,
        }
    }

    fn find_page(&self, pa: u32) -> Option<usize> {
        let pg = pa >> PAGE_SHIFT;
        (0..self.npages).find(|&i| self.page[i] == pg)
    }

    fn late(&self, pg: usize, frame: u32) -> (bool, bool) {
        let mut is_late = false;
        let mut ahead = false;
        let target_page = self.page[pg];
        for e in self.entries.iter() {
            if e.seq != 0
                && (e.pa >> PAGE_SHIFT) == target_page
                && (e.frame.wrapping_sub(frame) as i32) < 0
            {
                is_late = true;
                ahead |= !e.decoded;
            }
        }
        (is_late, ahead)
    }
}

#[derive(Default)]
struct WaitPageRing {
    pages: [u32; 8],
    count: usize,
}

/// First-write barrier, render-target guard table, write-sequence tracker, and
/// visibility-report gate.
pub struct Barrier {
    ram_size: u64,
    ram_addr_base: u64,
    pu: PageUse,
    pf: PageFree,
    contended: Box<[AtomicU32]>,
    cspan: Box<[AtomicU32]>,
    hot_atomic: Box<[AtomicU8]>,
    inner_pages: Box<[AtomicU8]>,
    wseq: Option<Box<[AtomicU32]>>,
    cseq: Option<Box<[AtomicU32]>>,
    wepoch: AtomicU32,
    host_marks: AtomicU32,
    watch: AtomicBool,
    stale_pack: AtomicU64,
    guard_drops: AtomicU32,
    stale: Mutex<StaleTable>,
    rpt: Mutex<ReportTable>,
    rpt_cv: Condvar,
    rpt_waiting: AtomicBool,
    synced: AtomicBool,
    traps: AtomicU64,
    waits: AtomicU64,
    wait_ns: AtomicU64,
    armed: AtomicU64,
    unarmed: AtomicU64,
    cleaned: AtomicU64,
    wait_pages: Mutex<WaitPageRing>,
}

impl Barrier {
    /// Initializes a barrier for `ram_size` bytes of guest RAM at dirty-bitmap
    /// base `ram_addr_base`. Set `clean_enabled = true` to track write
    /// sequences and drive cache cleaning.
    #[must_use]
    pub fn new(ram_size: u64, ram_addr_base: u64, clean_enabled: bool) -> Self {
        let npages = ((ram_size >> PAGE_SHIFT) as usize).max(1);
        let contended_words = npages / 32 + 1;
        let mut contended = Vec::with_capacity(contended_words);
        contended.resize_with(contended_words, || AtomicU32::new(0));

        let mut cspan = Vec::with_capacity(npages);
        cspan.resize_with(npages, || AtomicU32::new(0));
        let mut hot_atomic = Vec::with_capacity(npages);
        hot_atomic.resize_with(npages, || AtomicU8::new(0));
        let mut inner_pages = Vec::with_capacity(npages);
        inner_pages.resize_with(npages, || AtomicU8::new(0));

        let (wseq, cseq) = if clean_enabled {
            let mut w = Vec::with_capacity(npages);
            w.resize_with(npages, || AtomicU32::new(0));
            let mut c = Vec::with_capacity(npages);
            c.resize_with(npages, || AtomicU32::new(0));
            (Some(w.into_boxed_slice()), Some(c.into_boxed_slice()))
        } else {
            (None, None)
        };

        Self {
            ram_size,
            ram_addr_base,
            pu: PageUse::new(ram_size),
            pf: PageFree::new(ram_size),
            contended: contended.into_boxed_slice(),
            cspan: cspan.into_boxed_slice(),
            hot_atomic: hot_atomic.into_boxed_slice(),
            inner_pages: inner_pages.into_boxed_slice(),
            wseq,
            cseq,
            wepoch: AtomicU32::new(0),
            host_marks: AtomicU32::new(0),
            watch: AtomicBool::new(false),
            stale_pack: AtomicU64::new(0),
            guard_drops: AtomicU32::new(1),
            stale: Mutex::new(StaleTable::new(npages)),
            rpt: Mutex::new(ReportTable::new()),
            rpt_cv: Condvar::new(),
            rpt_waiting: AtomicBool::new(false),
            synced: AtomicBool::new(false),
            traps: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            armed: AtomicU64::new(0),
            unarmed: AtomicU64::new(0),
            cleaned: AtomicU64::new(0),
            wait_pages: Mutex::new(WaitPageRing::default()),
        }
    }

    #[inline]
    fn in_ram(&self, pa: u32, len: u32) -> bool {
        len != 0 && u64::from(pa) + u64::from(len) <= self.ram_size
    }

    #[inline]
    fn wseq_bump_pages(&self, pa: u32, len: u32) -> bool {
        let Some(wseq) = &self.wseq else {
            return false;
        };
        if !self.in_ram(pa, len) {
            return false;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        for slot in &wseq[first..=last] {
            slot.fetch_add(1, Ordering::Release);
        }
        true
    }

    fn wseq_bump(&self, pa: u32, len: u32) {
        if self.wseq_bump_pages(pa, len) {
            self.wepoch.fetch_add(1, Ordering::Release);
        }
    }

    fn stale_pages(&self, pa: u32, len: u32) -> Option<(u32, u32)> {
        let (Some(wseq), Some(cseq)) = (&self.wseq, &self.cseq) else {
            return None;
        };
        let first = (u64::from(pa) >> PAGE_SHIFT) as u32;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as u32;
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for p in first..=last {
            let idx = p as usize;
            let w = wseq[idx].load(Ordering::Relaxed).wrapping_add(1);
            if cseq[idx].load(Ordering::Relaxed) != w {
                cseq[idx].store(w, Ordering::Relaxed);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        (lo <= hi).then_some((lo, hi))
    }

    fn rpt_page_shut(&self, pa: u32) -> bool {
        let rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        rpt.find_page(pa).is_some_and(|pg| rpt.shut[pg])
    }

    fn open_pages(
        &self,
        table: &StaleTable,
        host: &dyn BarrierHost,
        pa: u32,
        len: u32,
        except: Option<usize>,
        rearm: bool,
    ) {
        let p0 = pa >> PAGE_SHIFT;
        let p1 = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as u32;
        let mut run = 0u32;
        let mut n = 0u32;
        for p in p0..=p1 + 1 {
            if p <= p1 && !table.page_covered(p, except) && !self.rpt_page_shut(p << PAGE_SHIFT) {
                if n == 0 {
                    run = p;
                }
                n += 1;
                continue;
            }
            if n > 0 {
                let start = run << PAGE_SHIFT;
                let bytes = n << PAGE_SHIFT;
                if rearm {
                    host.mem_rearm(start, bytes);
                }
                host.mem_noaccess(start, bytes, false);
                n = 0;
            }
        }
    }

    fn drop_na_entry(&self, table: &mut StaleTable, host: &dyn BarrierHost, i: usize) {
        let entry = table.na.swap_remove(i);
        if entry.guard {
            self.guard_drops.fetch_add(1, Ordering::Release);
        }
        if entry.closed() {
            self.open_pages(table, host, entry.pa, entry.len, None, entry.guard);
        }
    }

    /// Arms `[pa, pa + len)` for GPU submission `value`: first guest store
    /// waits for `value`, and dirty CPU cache lines are cleaned.
    pub fn arm(&self, host: &dyn BarrierHost, pa: u32, len: u32, value: u64) {
        if !self.in_ram(pa, len) {
            return;
        }
        let dirty_span = self.stale_pages(pa, len);
        self.pu.mark(pa, len, value);
        let lo = u64::from(pa & PAGE_MASK);
        let hi =
            (u64::from(pa) + u64::from(len) + u64::from(PAGE_SIZE - 1)) & !u64::from(PAGE_SIZE - 1);
        let _ = host.mem_test_and_clear(self.ram_addr_base + lo, hi - lo);
        if let Some((p0, p1)) = dirty_span {
            let pages = p1 - p0 + 1;
            host.cache_clean(p0 << PAGE_SHIFT, pages << PAGE_SHIFT, false);
            self.cleaned.fetch_add(u64::from(pages), Ordering::Relaxed);
        }
    }

    /// Arms `[pa, pa + len)` for an in-place GPU write (readback landing),
    /// cleaning and invalidating CPU cache lines covering the range.
    pub fn arm_landing(&self, host: &dyn BarrierHost, pa: u32, len: u32, value: u64) {
        self.arm(host, pa, len, value);
        if self.wseq.is_some() && self.in_ram(pa, len) {
            host.cache_clean(pa, len, true);
        }
    }

    /// Arms only pages wholly inside `[pa, pa + len)` for GPU submission
    /// `value` while preserving existing dirty bits; optionally invalidates
    /// CPU cache lines when `gpu` is `true`.
    pub fn arm_keep(&self, host: &dyn BarrierHost, pa: u32, len: u32, value: u64, gpu: bool) {
        if !self.in_ram(pa, len) {
            return;
        }
        let lo = ((u64::from(pa) + u64::from(PAGE_SIZE - 1)) & !u64::from(PAGE_SIZE - 1)) as u32;
        let hi = ((u64::from(pa) + u64::from(len)) & !u64::from(PAGE_SIZE - 1)) as u32;
        if hi > lo {
            self.pu.mark(lo, hi - lo, value);
            host.mem_rearm(lo, hi - lo);
        }
        if gpu && self.wseq.is_some() {
            host.cache_clean(pa, len, true);
        }
    }

    /// Arms every page overlapping copy source `[pa, pa + len)` while
    /// preserving dirty bits.
    pub fn arm_src(&self, host: &dyn BarrierHost, pa: u32, len: u32, value: u64) {
        if !self.in_ram(pa, len) {
            return;
        }
        let lo = pa & PAGE_MASK;
        let hi = ((u64::from(pa) + u64::from(len) + u64::from(PAGE_SIZE - 1))
            & !u64::from(PAGE_SIZE - 1)) as u32;
        self.pu.mark(lo, hi - lo, value);
        host.mem_rearm(lo, hi - lo);
    }

    /// Cleans and invalidates CPU cache lines for `[pa, pa + len)`.
    pub fn cache_inval(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        if self.wseq.is_some() && self.in_ram(pa, len) {
            host.cache_clean(pa, len, true);
        }
    }

    /// Marks `[pa, pa + len)` as the stale frame currently on screen and
    /// removes guest access until the guest reads or writes it.
    pub fn set_stale(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        let nst = if len != 0 { (u64::from(pa) << 32) | u64::from(len) } else { 0 };
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        if nst != 0 && table.find_kind(pa, len, false).is_none() {
            let (count, first) = table.count_kind(false);
            if count == STALE_RANGES
                && let Some(idx) = first
            {
                self.drop_na_entry(&mut table, host, idx);
            }
            host.mem_noaccess(pa, len, true);
            table.na.push(NoAccessRange {
                pa,
                len,
                guard: false,
                open: false,
                generation: 0,
                v: 0,
            });
        }
        self.stale_pack.store(nst, Ordering::Release);
    }

    /// Drops all stale frame ranges and render-target guards, restores guest
    /// access to their pages, and clears hot-page flags (title stop / reset).
    pub fn clear_stale(&self, host: &dyn BarrierHost) {
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        while !table.na.is_empty() {
            let last = table.na.len() - 1;
            self.drop_na_entry(&mut table, host, last);
        }
        table.hot.fill(0);
        for slot in &self.hot_atomic {
            slot.store(0, Ordering::Relaxed);
        }
        for slot in &self.inner_pages {
            slot.store(0, Ordering::Relaxed);
        }
        self.stale_pack.store(0, Ordering::Release);
    }

    /// Closes guest access on render target `[pa, pa + len)` (or re-arms an
    /// existing guard).
    pub fn guard(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        if !self.in_ram(pa, len) {
            return;
        }
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = table.find_kind(pa, len, true) {
            table.guard_gen = table.guard_gen.wrapping_add(1);
            let generation = table.guard_gen;
            table.na[i].generation = generation;
            table.na[i].v = 0;
            if table.na[i].open {
                table.na[i].open = false;
                table.close_guard_pages(host, pa, len);
            }
        } else {
            let (count, first) = table.count_kind(true);
            if count == GUARD_RANGES
                && let Some(idx) = first
            {
                self.drop_na_entry(&mut table, host, idx);
            }
            table.close_guard_pages(host, pa, len);
            table.guard_gen = table.guard_gen.wrapping_add(1);
            let generation = table.guard_gen;
            table.na.push(NoAccessRange { pa, len, guard: true, open: false, generation, v: 0 });
        }
    }

    /// Associates a pending landing timeline value `v` with guard `[pa, pa + len)`.
    pub fn guard_landing(&self, pa: u32, len: u32, v: u64) {
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = table.find_kind(pa, len, true) {
            table.na[i].v = v;
        }
    }

    /// Returns the current [`GuardState`] and landing timeline value for
    /// `[pa, pa + len)`.
    #[must_use]
    pub fn guard_state(&self, pa: u32, len: u32) -> (GuardState, u64) {
        let table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = table.find_kind(pa, len, true) else {
            return (GuardState::None, 0);
        };
        let e = table.na[i];
        let state = if e.open {
            GuardState::Open
        } else if e.v != 0 {
            GuardState::Landing
        } else {
            GuardState::Armed
        };
        (state, e.v)
    }

    /// Removes the guard matching `[pa, pa + len)` exactly and reopens its
    /// uncovered pages.
    pub fn unguard(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = table.find_kind(pa, len, true) {
            self.drop_na_entry(&mut table, host, i);
        }
    }

    /// Removes every guard overlapping `[pa, pa + len)`.
    pub fn unguard_range(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = table.na.len();
        while i > 0 {
            i -= 1;
            let e = table.na[i];
            if e.guard && ranges_overlap(e.pa, u64::from(e.len), pa, u64::from(len)) {
                self.drop_na_entry(&mut table, host, i);
            }
        }
    }

    /// Monotonic counter incremented whenever a guard is dropped or reopened.
    #[inline]
    #[must_use]
    pub fn guard_drops(&self) -> u32 {
        self.guard_drops.load(Ordering::Acquire)
    }

    /// Classifies a guest access to `[lo, hi)` (within one page) on a page
    /// without guest access.
    pub fn stale_neighbour(&self, host: &dyn BarrierHost, lo: u32, hi: u32) -> StaleNeighbourKind {
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        let page = lo >> PAGE_SHIFT;
        let mut guarded = false;
        let mut other = false;
        let len = u64::from(hi.saturating_sub(lo));
        for e in &table.na {
            if !e.closed() || page < e.page_lo() || page > e.page_hi() {
                continue;
            }
            if !e.guard || ranges_overlap(e.pa, u64::from(e.len), lo, len) {
                other = true;
                break;
            }
            guarded = true;
        }
        if guarded && !other && !self.rpt_page_shut(lo) {
            let p = page as usize;
            let now_ms = (host.now_ns() / 1_000_000) as u32;
            if now_ms.wrapping_sub(table.nbr_t[p]) > NBR_MS {
                table.nbr_t[p] = now_ms;
                table.nbr_n[p] = 0;
            }
            table.nbr_served += 1;
            table.nbr_n[p] = table.nbr_n[p].saturating_add(1);
            if table.nbr_n[p] > NBR_HOT {
                table.hot[p] = 1;
                if let Some(slot) = self.hot_atomic.get(p) {
                    slot.store(1, Ordering::Relaxed);
                }
                table.nbr_hot += 1;
                host.mem_noaccess(page << PAGE_SHIFT, PAGE_SIZE, false);
                return StaleNeighbourKind::Reopened;
            }
            return StaleNeighbourKind::Emulate;
        }
        StaleNeighbourKind::None
    }

    /// Returns neighbour-access guard statistics.
    #[must_use]
    pub fn guard_stats(&self) -> GuardStats {
        let table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        GuardStats { neighbours: table.nbr_served, hot: table.nbr_hot }
    }

    /// Returns `true` when the 4 KiB page containing `pa` has been promoted
    /// to hot beside a target guard (lock-free, callable from any thread).
    #[inline]
    #[must_use]
    pub fn page_hot(&self, pa: u32) -> bool {
        u64::from(pa) < self.ram_size
            && self
                .hot_atomic
                .get((pa >> PAGE_SHIFT) as usize)
                .is_some_and(|s| s.load(Ordering::Relaxed) != 0)
    }

    /// Marks or clears the interior 4 KiB pages of `[pa, pa + len)` (strictly
    /// between its first and last page) for targets whose image may be newer
    /// than guest RAM without an access guard. On hosts with page sizes larger
    /// than 4 KiB, stores to neighbouring 4 KiB pages inside the same host
    /// page must not dirty these interior pages.
    pub fn set_inner_pages(&self, pa: u32, len: u32, on: bool) {
        if !self.in_ram(pa, len) {
            return;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let val = u8::from(on);
        for p in first.saturating_add(1)..last {
            if let Some(slot) = self.inner_pages.get(p) {
                slot.store(val, Ordering::Relaxed);
            }
        }
    }

    /// Returns `true` when the 4 KiB page containing `pa` is marked as an
    /// unguarded interior target page (lock-free, callable from any thread).
    #[inline]
    #[must_use]
    pub fn is_inner_page(&self, pa: u32) -> bool {
        u64::from(pa) < self.ram_size
            && self
                .inner_pages
                .get((pa >> PAGE_SHIFT) as usize)
                .is_some_and(|s| s.load(Ordering::Relaxed) != 0)
    }

    /// Records that guest memory `[pa, pa + len)` was freed: increments free
    /// counts, drops overlapping guards, and clears hot-page and inner-page
    /// flags.
    pub fn freed(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        self.pf.mark(pa, len);
        if !self.in_ram(pa, len) {
            return;
        }
        self.unguard_range(host, pa, len);
        let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        for p in first..=last {
            table.hot[p] = 0;
            table.nbr_n[p] = 0;
            if let Some(slot) = self.hot_atomic.get(p) {
                slot.store(0, Ordering::Relaxed);
            }
            if let Some(slot) = self.inner_pages.get(p) {
                slot.store(0, Ordering::Relaxed);
            }
        }
    }

    /// Returns the cumulative free count across `[pa, pa + len)`.
    #[inline]
    #[must_use]
    pub fn frees(&self, pa: u32, len: u32) -> u32 {
        self.pf.count(pa, len)
    }

    /// Handles a guest write or unknown-direction access to a page without
    /// guest access.
    pub fn stale_access(&self, host: &dyn BarrierHost, pa: u32) {
        self.stale_access_rw(host, pa, true);
    }

    /// Handles a guest access to a page without guest access (`write = true`
    /// for a store, `false` for a read).
    ///
    /// A read of a guarded target or any protected frame buffer (even one no
    /// longer on screen) lands the GPU image first; a store into a frame no
    /// longer on screen only restores guest access.
    pub fn stale_access_rw(&self, host: &dyn BarrierHost, pa: u32, write: bool) {
        if self.rpt_access(host, pa) {
            let table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
            let covered = table.page_covered(pa >> PAGE_SHIFT, None);
            drop(table);
            if !covered {
                return;
            }
        }

        let action = {
            let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
            let Some(i) = table.find_closed(pa) else {
                if !self.rpt_page_shut(pa) {
                    host.mem_noaccess(pa & PAGE_MASK, PAGE_SIZE, false);
                }
                return;
            };
            let entry = table.na[i];
            if entry.guard {
                StaleAction::Guard {
                    lo: entry.pa,
                    len: entry.len,
                    generation: entry.generation,
                    v: entry.v,
                }
            } else {
                self.drop_na_entry(&mut table, host, i);
                let pack = (u64::from(entry.pa) << 32) | u64::from(entry.len);
                if self.stale_pack.load(Ordering::Acquire) == pack {
                    self.stale_pack.store(0, Ordering::Release);
                }
                StaleAction::Frame { lo: entry.pa, len: entry.len }
            }
        };

        match action {
            StaleAction::Guard { lo, len, generation, mut v } => {
                host.guest_hold(true);
                if v == 0 {
                    v = host.guard_fill(lo, len, !write);
                }
                if v != 0 && host.gpu_completed().is_some_and(|done| v > done) {
                    host.gpu_flush(v);
                    host.gpu_wait(v);
                }
                host.guest_hold(false);

                let mut table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(j) = table.find_kind(lo, len, true) {
                    if table.na[j].generation == generation {
                        self.drop_na_entry(&mut table, host, j);
                    } else if !table.na[j].open {
                        table.na[j].open = true;
                        self.guard_drops.fetch_add(1, Ordering::Release);
                        self.open_pages(&table, host, lo, len, Some(j), true);
                    }
                }
            }
            StaleAction::Frame { lo, len } => {
                host.guest_hold(true);
                host.stale_fill(lo, len);
                let v = self.pu.get(lo, len);
                if host.gpu_completed().is_some_and(|done| v > done) {
                    host.gpu_flush(v);
                    host.gpu_wait(v);
                }
                host.guest_hold(false);
            }
        }
    }

    /// Records that host/device code wrote `[pa, pa + len)` through the RAM
    /// view so cache lines and write sequences are updated.
    #[inline]
    pub fn host_wrote(&self, pa: u32, len: u32) {
        self.wseq_bump_pages(pa, len);
    }

    /// Returns whether `[pa, pa + len)` was written by the CPU since the last
    /// call and re-arms write tracking on those pages.
    pub fn mem_written(&self, host: &dyn BarrierHost, pa: u32, len: u32) -> bool {
        if !self.in_ram(pa, len) {
            return true;
        }
        self.watch.store(true, Ordering::Release);
        let lo = u64::from(pa & PAGE_MASK);
        let hi =
            (u64::from(pa) + u64::from(len) + u64::from(PAGE_SIZE - 1)) & !u64::from(PAGE_SIZE - 1);
        host.mem_test_and_clear(self.ram_addr_base + lo, hi - lo)
    }

    /// Marks `[pa, pa + len)` written by the renderer and bumps the host-marks
    /// counter.
    pub fn mark_written(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        if !self.in_ram(pa, len) {
            return;
        }
        self.host_marks.fetch_add(1, Ordering::Release);
        host.mem_set_dirty(self.ram_addr_base + u64::from(pa), u64::from(len));
    }

    /// Marks `[pa, pa + len)` landed by a render target while preserving
    /// guards, and bumps the host-marks counter.
    pub fn mark_landed(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        if !self.in_ram(pa, len) {
            return;
        }
        self.host_marks.fetch_add(1, Ordering::Release);
        host.mem_landed(self.ram_addr_base + u64::from(pa), u64::from(len));
    }

    /// Count of [`Self::mark_written`] and [`Self::mark_landed`] calls, used
    /// by texture unchanged-pass stamps.
    #[inline]
    #[must_use]
    pub fn host_marks(&self) -> u32 {
        self.host_marks.load(Ordering::Acquire)
    }

    /// Returns `(sum, first_page_wseq, last_page_wseq)` of write counts over
    /// `[pa, pa + len)`.
    #[must_use]
    pub fn wseq_sum(&self, pa: u32, len: u32) -> (u64, u32, u32) {
        let Some(wseq) = &self.wseq else {
            return (0, 0, 0);
        };
        if !self.in_ram(pa, len) {
            return (0, 0, 0);
        }
        let p0 = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let p1 = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let mut sum = 0u64;
        let mut first = 0u32;
        let mut last = 0u32;
        for (idx, p) in (p0..=p1).enumerate() {
            let w = wseq[p].load(Ordering::Acquire);
            sum += u64::from(w);
            if idx == 0 {
                first = w;
            }
            last = w;
        }
        (sum, first, last)
    }

    /// Coarse write-sequence sum in 64-page blocks over `[pa, pa + len)`.
    #[must_use]
    pub fn wseq_blocks(&self, pa: u32, len: u32) -> u64 {
        let Some(wseq) = &self.wseq else {
            return 0;
        };
        if !self.in_ram(pa, len) {
            return 0;
        }
        let b0 = (u64::from(pa) >> (PAGE_SHIFT + WBLOCK_SHIFT)) as usize;
        let b1 = ((u64::from(pa) + u64::from(len) - 1) >> (PAGE_SHIFT + WBLOCK_SHIFT)) as usize;
        let p0 = b0 << WBLOCK_SHIFT;
        let p1 = (((b1 + 1) << WBLOCK_SHIFT) - 1).min(wseq.len() - 1);
        let mut sum = 0u64;
        for slot in &wseq[p0..=p1] {
            sum += u64::from(slot.load(Ordering::Acquire));
        }
        sum
    }

    /// Global write-sequence epoch incremented on every reported write.
    #[inline]
    #[must_use]
    pub fn write_epoch(&self) -> u32 {
        self.wepoch.load(Ordering::Acquire)
    }

    /// Returns `true` if a first-write fault on any page of `[pa, pa + len)`
    /// has had to wait for the GPU.
    #[must_use]
    pub fn contended(&self, pa: u32, len: u32) -> bool {
        if !self.in_ram(pa, len) {
            return true;
        }
        let first = (u64::from(pa) >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        for p in first..=last {
            if (self.contended[p >> 5].load(Ordering::Relaxed) & (1u32 << (p & 31))) != 0 {
                return true;
            }
        }
        false
    }

    /// Enables or disables push-synchronized mode: when `on` is `true`, the
    /// guest already catches up with the decoder at each `DMA_PUT` push, so
    /// [`Self::arm_copied`] skips page-protection overhead on reused vertex
    /// buffers.
    #[inline]
    pub fn set_synced(&self, on: bool) {
        self.synced.store(on, Ordering::Release);
    }

    /// Returns `true` when push-synchronized mode is currently enabled.
    #[inline]
    #[must_use]
    pub fn is_synced(&self) -> bool {
        self.synced.load(Ordering::Acquire)
    }

    /// Arms `[pa, pa + len)` as copied vertex/index data so a subsequent guest
    /// store into those bytes triggers `host.catch_up()`.
    pub fn arm_copied(&self, host: &dyn BarrierHost, pa: u32, len: u32) {
        if self.synced.load(Ordering::Acquire) || !host.has_catch_up() || !self.in_ram(pa, len) {
            return;
        }
        let end = u64::from(pa) + u64::from(len);
        let mut a = u64::from(pa);
        while a < end {
            let lo = (a & u64::from(PAGE_SIZE - 1)) as u32;
            let page_base = a & !u64::from(PAGE_SIZE - 1);
            let hi = if end - page_base < u64::from(PAGE_SIZE) {
                (end & u64::from(PAGE_SIZE - 1)) as u32
            } else {
                PAGE_SIZE
            };
            let slot = &self.cspan[(a >> PAGE_SHIFT) as usize];
            let mut old = slot.load(Ordering::Relaxed);
            loop {
                let next = if old != 0 {
                    (old & 0xFFFF).min(lo) | ((old >> 16).max(hi) << 16)
                } else {
                    lo | (hi << 16)
                };
                match slot.compare_exchange_weak(old, next, Ordering::Release, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(v) => old = v,
                }
            }
            a = (a | u64::from(PAGE_SIZE - 1)) + 1;
        }
        let lo = u64::from(pa & PAGE_MASK);
        let hi = (end + u64::from(PAGE_SIZE - 1)) & !u64::from(PAGE_SIZE - 1);
        let _ = host.mem_test_and_clear(self.ram_addr_base + lo, hi - lo);
    }

    /// Records a visibility report pushed by the guest at physical address
    /// `pa` during `frame`, closing guest access to its page until completed.
    pub fn report_pushed(&self, host: &dyn BarrierHost, pa: u32, frame: u32) {
        let mut rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        let pg = match rpt.find_page(pa) {
            Some(i) => Some(i),
            None if rpt.npages < RPT_PAGES => {
                let i = rpt.npages;
                rpt.npages += 1;
                rpt.page[i] = pa >> PAGE_SHIFT;
                rpt.shut[i] = false;
                Some(i)
            }
            None => None,
        };
        let slot = (0..RPT_PENDING).find(|&k| rpt.entries[k].seq == 0);
        let (Some(pg), Some(k)) = (pg, slot) else {
            rpt.lost += 1;
            return;
        };
        rpt.seq = rpt.seq.wrapping_add(1);
        if rpt.seq == 0 {
            rpt.seq = 1;
        }
        let seq = rpt.seq;
        rpt.entries[k] = ReportEntry { pa, frame, seq, decoded: false };
        if !rpt.shut[pg] {
            rpt.shut[pg] = true;
            host.mem_noaccess(pa & PAGE_MASK, PAGE_SIZE, true);
        }
    }

    /// Marks the oldest undecoded report at `pa` as reached by the decoder.
    pub fn report_decoded(&self, pa: u32) {
        let mut rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<usize> = None;
        for k in 0..RPT_PENDING {
            let e = rpt.entries[k];
            if e.seq != 0
                && !e.decoded
                && e.pa == pa
                && best.is_none_or(|b| (e.seq.wrapping_sub(rpt.entries[b].seq) as i32) < 0)
            {
                best = Some(k);
            }
        }
        if let Some(b) = best {
            rpt.entries[b].decoded = true;
        }
    }

    /// Marks the oldest pending report at `pa` as written by the GPU and wakes
    /// any waiting guest thread.
    pub fn report_written(&self, pa: u32) {
        let mut rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<usize> = None;
        for k in 0..RPT_PENDING {
            let e = rpt.entries[k];
            if e.seq != 0
                && e.pa == pa
                && best.is_none_or(|b| (e.seq.wrapping_sub(rpt.entries[b].seq) as i32) < 0)
            {
                best = Some(k);
            }
        }
        if let Some(b) = best {
            rpt.entries[b].seq = 0;
        }
        drop(rpt);
        if best.is_some() && self.rpt_waiting.load(Ordering::Acquire) {
            self.rpt_cv.notify_all();
        }
    }

    /// Reopens every shut report page and clears the report table.
    pub fn report_reset(&self, host: &dyn BarrierHost) {
        let mut rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..rpt.npages {
            if rpt.shut[i] {
                host.mem_noaccess(rpt.page[i] << PAGE_SHIFT, PAGE_SIZE, false);
            }
        }
        *rpt = ReportTable::new();
    }

    /// Returns visibility-report gate statistics.
    #[must_use]
    pub fn report_stats(&self) -> ReportStats {
        let rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        ReportStats {
            waits: rpt.waits,
            ns: rpt.ns,
            timeouts: rpt.timeouts,
            held: rpt.held,
            lost: rpt.lost,
        }
    }

    fn rpt_access(&self, host: &dyn BarrierHost, pa: u32) -> bool {
        let Some(frame) = host.report_scout() else {
            return false;
        };
        let pg = {
            let rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
            rpt.find_page(pa)
        };
        let Some(pg) = pg else {
            return false;
        };

        let is_late = {
            let rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
            rpt.late(pg, frame).0
        };

        if is_late {
            let t0 = host.now_ns();
            host.guest_hold(true);
            self.rpt_waiting.store(true, Ordering::Release);
            let mut rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let (late, ahead) = rpt.late(pg, frame);
                if !late {
                    break;
                }
                let stuck = ahead && host.report_decoder_held();
                let limit_ns = if ahead { RPT_AHEAD_NS } else { RPT_WAIT_NS };
                if stuck || host.now_ns().saturating_sub(t0) > limit_ns {
                    let target_page = rpt.page[pg];
                    for e in rpt.entries.iter_mut() {
                        if e.seq != 0
                            && (e.pa >> PAGE_SHIFT) == target_page
                            && (e.frame.wrapping_sub(frame) as i32) < 0
                        {
                            e.seq = 0;
                        }
                    }
                    if stuck {
                        rpt.held += 1;
                    } else {
                        rpt.timeouts += 1;
                    }
                    break;
                }
                let (guard, _) = self
                    .rpt_cv
                    .wait_timeout(rpt, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                rpt = guard;
            }
            rpt.waits += 1;
            rpt.ns += host.now_ns().saturating_sub(t0);
            drop(rpt);
            self.rpt_waiting.store(false, Ordering::Release);
            host.guest_hold(false);
        }

        // Lock ordering: stale before rpt.
        let covered = {
            let table = self.stale.lock().unwrap_or_else(|e| e.into_inner());
            table.page_covered(pa >> PAGE_SHIFT, None)
        };
        let mut rpt = self.rpt.lock().unwrap_or_else(|e| e.into_inner());
        if rpt.shut[pg] {
            rpt.shut[pg] = false;
            if !covered {
                host.mem_noaccess(rpt.page[pg] << PAGE_SHIFT, PAGE_SIZE, false);
            }
        }
        true
    }

    /// Handles the guest's first store to a write-tracked page.
    pub fn first_write(&self, host: &dyn BarrierHost, ram_addr: u64, size: u32) {
        if ram_addr < self.ram_addr_base || ram_addr - self.ram_addr_base >= self.ram_size {
            return;
        }
        let pa = (ram_addr - self.ram_addr_base) as u32;
        let len = size.max(1);
        self.wseq_bump(pa, len);

        let first = (pa >> PAGE_SHIFT) as usize;
        let last = ((u64::from(pa) + u64::from(len) - 1) >> PAGE_SHIFT) as usize;
        let mut any_span = false;
        let mut need_catch_up = false;
        for p in first..=last {
            if self.cspan[p].load(Ordering::Relaxed) != 0 {
                let span = self.cspan[p].swap(0, Ordering::AcqRel);
                if span != 0 {
                    any_span = true;
                    if last > first {
                        need_catch_up = true;
                    } else {
                        let off = pa & (PAGE_SIZE - 1);
                        if off >= (span & 0xFFFF) && off < (span >> 16) {
                            need_catch_up = true;
                        }
                    }
                }
            }
        }
        if need_catch_up && host.has_catch_up() {
            host.catch_up();
        }

        if self.pu.max() == 0 && !self.watch.load(Ordering::Acquire) {
            if any_span {
                return;
            }
            self.unarmed.fetch_add(1, Ordering::Relaxed);
            return;
        }

        self.traps.fetch_add(1, Ordering::Relaxed);
        let v = self.pu.get(pa, len);
        if v != 0 {
            self.armed.fetch_add(1, Ordering::Relaxed);
        }
        if host.gpu_completed().is_some_and(|done| v > done) {
            let t0 = host.now_ns();
            self.waits.fetch_add(1, Ordering::Relaxed);
            {
                let mut ring = self.wait_pages.lock().unwrap_or_else(|e| e.into_inner());
                let idx = ring.count % 8;
                ring.pages[idx] = pa >> PAGE_SHIFT;
                ring.count += 1;
            }
            host.guest_hold(true);
            host.gpu_flush(v);
            host.gpu_wait(v);
            host.guest_hold(false);
            self.wait_ns.fetch_add(host.now_ns().saturating_sub(t0), Ordering::Relaxed);
            for p in first..=last {
                self.contended[p >> 5].fetch_or(1u32 << (p & 31), Ordering::Relaxed);
            }
            self.wseq_bump(pa, len);
        }
    }

    /// Returns the GPU timeline value a background device write to
    /// `[pa, pa + len)` must wait for (`0` if none), flushing the producer if
    /// needed.
    pub fn write_fence(&self, host: &dyn BarrierHost, pa: u32, len: u32) -> u64 {
        let Some(completed) = host.gpu_completed() else {
            return 0;
        };
        if (self.pu.max() == 0 && !self.watch.load(Ordering::Acquire)) || !self.in_ram(pa, len) {
            return 0;
        }
        let v = self.pu.get(pa, len);
        if v == 0 || v <= completed {
            return 0;
        }
        host.gpu_flush(v);
        v
    }

    /// Waits on `value` returned by [`Self::write_fence`], holding guest time
    /// while waiting.
    pub fn wait_fence(&self, host: &dyn BarrierHost, value: u64) {
        if value != 0 {
            host.guest_hold(true);
            host.gpu_wait(value);
            host.guest_hold(false);
        }
    }

    /// Snapshot of barrier statistics.
    #[must_use]
    pub fn stats(&self) -> BarrierStats {
        BarrierStats {
            traps: self.traps.load(Ordering::Relaxed),
            waits: self.waits.load(Ordering::Relaxed),
            wait_ns: self.wait_ns.load(Ordering::Relaxed),
            armed: self.armed.load(Ordering::Relaxed),
            unarmed: self.unarmed.load(Ordering::Relaxed),
            cleaned: self.cleaned.load(Ordering::Relaxed),
        }
    }

    /// Returns up to `max` (at most 8) most recent guest page indices whose
    /// first write waited on the GPU, newest first.
    #[must_use]
    pub fn wait_pages(&self, max: usize) -> Vec<u32> {
        let ring = self.wait_pages.lock().unwrap_or_else(|e| e.into_inner());
        let n = max.min(8).min(ring.count);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(ring.pages[(ring.count - 1 - i) % 8]);
        }
        out
    }
}

enum StaleAction {
    Guard { lo: u32, len: u32, generation: u32, v: u64 },
    Frame { lo: u32, len: u32 },
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockHost {
        completed: AtomicU64,
        waited: Mutex<Vec<u64>>,
        flushed: Mutex<Vec<u64>>,
        noaccess: Mutex<Vec<(u32, u32, bool)>>,
        rearmed: Mutex<Vec<(u32, u32)>>,
        stale_fills: Mutex<Vec<(u32, u32)>>,
        guard_fills: Mutex<Vec<(u32, u32, bool)>>,
        dirty_set: Mutex<Vec<(u64, u64)>>,
        landed: Mutex<Vec<(u64, u64)>>,
        next_guard_v: AtomicU64,
        clock_ns: AtomicU64,
        scout_frame: Mutex<Option<u32>>,
    }

    impl MockHost {
        fn new(completed: u64) -> Self {
            Self {
                completed: AtomicU64::new(completed),
                waited: Mutex::new(Vec::new()),
                flushed: Mutex::new(Vec::new()),
                noaccess: Mutex::new(Vec::new()),
                rearmed: Mutex::new(Vec::new()),
                stale_fills: Mutex::new(Vec::new()),
                guard_fills: Mutex::new(Vec::new()),
                dirty_set: Mutex::new(Vec::new()),
                landed: Mutex::new(Vec::new()),
                next_guard_v: AtomicU64::new(0),
                clock_ns: AtomicU64::new(1_000_000),
                scout_frame: Mutex::new(None),
            }
        }
    }

    impl BarrierHost for MockHost {
        fn mem_test_and_clear(&self, _ram_addr: u64, _len: u64) -> bool {
            true
        }
        fn mem_set_dirty(&self, ram_addr: u64, len: u64) {
            self.dirty_set.lock().expect("lock").push((ram_addr, len));
        }
        fn mem_landed(&self, ram_addr: u64, len: u64) {
            self.landed.lock().expect("lock").push((ram_addr, len));
        }
        fn mem_rearm(&self, pa: u32, len: u32) {
            self.rearmed.lock().expect("lock").push((pa, len));
        }
        fn mem_noaccess(&self, pa: u32, len: u32, on: bool) {
            self.noaccess.lock().expect("lock").push((pa, len, on));
        }
        fn gpu_completed(&self) -> Option<u64> {
            Some(self.completed.load(Ordering::Acquire))
        }
        fn gpu_wait(&self, value: u64) {
            self.waited.lock().expect("lock").push(value);
            self.completed.fetch_max(value, Ordering::Release);
        }
        fn gpu_flush(&self, value: u64) {
            self.flushed.lock().expect("lock").push(value);
        }
        fn stale_fill(&self, pa: u32, len: u32) {
            self.stale_fills.lock().expect("lock").push((pa, len));
        }
        fn guard_fill(&self, pa: u32, len: u32, read: bool) -> u64 {
            self.guard_fills.lock().expect("lock").push((pa, len, read));
            self.next_guard_v.load(Ordering::Acquire)
        }
        fn report_scout(&self) -> Option<u32> {
            *self.scout_frame.lock().expect("lock")
        }
        fn now_ns(&self) -> u64 {
            self.clock_ns.load(Ordering::Acquire)
        }
    }

    #[test]
    fn guest_mem_reads_writes_and_bounds_checks() {
        let mut ram = vec![0u8; 4096];
        // SAFETY: `ram` lives for the entire test and is not aliased concurrently.
        let mem = unsafe { GuestMem::new(ram.as_mut_ptr(), ram.len(), 0x1000) };
        assert_eq!(mem.size(), 4096);
        assert_eq!(mem.ram_addr_base(), 0x1000);
        assert!(mem.write_u32(16, 0xDEAD_BEEF));
        assert_eq!(mem.read_u32(16), Some(0xDEAD_BEEF));
        assert_eq!(mem.read_u16(16), Some(0xBEEF));
        assert_eq!(mem.read_u8(19), Some(0xDE));

        let mut words = [0u32; 2];
        assert!(mem.write_u32(20, 0x1234_5678));
        assert!(mem.read_words(16, &mut words));
        assert_eq!(words, [0xDEAD_BEEF, 0x1234_5678]);

        // Out of range fails cleanly.
        assert!(!mem.write_u32(4094, 1));
        assert_eq!(mem.read_u32(4094), None);
    }

    #[test]
    fn page_use_and_page_free_track_ranges_and_monotonic_max() {
        let pu = PageUse::new(64 * 1024);
        pu.mark(0x1800, 0x1000, 5); // pages 1 and 2
        pu.mark(0x2000, 0x1000, 3); // lower value must not decrease page 2
        assert_eq!(pu.get(0x0000, 0x1000), 0);
        assert_eq!(pu.get(0x1000, 0x1000), 5);
        assert_eq!(pu.get(0x2000, 0x1000), 5);
        assert_eq!(pu.max(), 5);

        let pf = PageFree::new(64 * 1024);
        pf.mark(0x1000, 0x2000);
        pf.mark(0x2000, 0x1000);
        assert_eq!(pf.count(0x1000, 0x1000), 1);
        assert_eq!(pf.count(0x2000, 0x1000), 2);
        assert_eq!(pf.count(0x1000, 0x2000), 3);
    }

    #[test]
    fn barrier_first_write_waits_and_marks_contended() {
        let b = Barrier::new(1024 * 1024, 0, true);
        let host = MockHost::new(2);

        b.arm(&host, 0x2000, 0x2000, 5);
        assert!(!b.contended(0x2000, 0x2000));

        b.first_write(&host, 0x2100, 4);
        assert_eq!(*host.flushed.lock().expect("lock"), vec![5]);
        assert_eq!(*host.waited.lock().expect("lock"), vec![5]);
        assert!(b.contended(0x2000, 0x1000));
        assert!(!b.contended(0x3000, 0x1000));
        assert_eq!(b.wait_pages(4), vec![2]);

        let st = b.stats();
        assert_eq!(st.traps, 1);
        assert_eq!(st.armed, 1);
        assert_eq!(st.waits, 1);
        assert!(b.write_epoch() >= 2);
    }

    #[test]
    fn barrier_guards_stale_frames_and_host_marks() {
        let b = Barrier::new(1024 * 1024, 0, true);
        let host = MockHost::new(1);
        host.next_guard_v.store(4, Ordering::Release);

        // Guard a render target and simulate a guest read fault.
        b.guard(&host, 0x10000, 0x2000);
        assert_eq!(b.guard_state(0x10000, 0x2000), (GuardState::Armed, 0));
        let drops0 = b.guard_drops();

        b.stale_access_rw(&host, 0x10400, false);
        assert_eq!(*host.guard_fills.lock().expect("lock"), vec![(0x10000, 0x2000, true)]);
        assert_eq!(*host.waited.lock().expect("lock"), vec![4]);
        assert_eq!(b.guard_state(0x10000, 0x2000), (GuardState::None, 0));
        assert_eq!(b.guard_drops(), drops0 + 1);

        // Unshown frame: both reads and stores land its GPU image first so
        // partial CPU writes see the frame the GPU rendered there.
        b.set_stale(&host, 0x20000, 0x4000);
        b.set_stale(&host, 0x30000, 0x4000); // 0x20000 is now unshown
        b.stale_access_rw(&host, 0x20000, false); // read -> must fill
        assert_eq!(*host.stale_fills.lock().expect("lock"), vec![(0x20000, 0x4000)]);

        b.set_stale(&host, 0x40000, 0x4000); // 0x30000 is now unshown
        b.stale_access_rw(&host, 0x30000, true); // store -> also fills
        assert_eq!(host.stale_fills.lock().expect("lock").len(), 2);

        // Host marks increment on both mark_written and mark_landed.
        assert_eq!(b.host_marks(), 0);
        b.mark_written(&host, 0x1000, 0x1000);
        b.mark_landed(&host, 0x2000, 0x1000);
        assert_eq!(b.host_marks(), 2);
    }

    #[test]
    fn barrier_tracks_neighbours_freed_ranges_and_visibility_reports() {
        let b = Barrier::new(1024 * 1024, 0, true);
        let host = MockHost::new(0);

        // Guard starting mid-page at 0x10800..0x11000: bytes 0x10000..0x10800 are neighbour bytes.
        b.guard(&host, 0x10800, 0x800);
        assert_eq!(b.stale_neighbour(&host, 0x10000, 0x10004), StaleNeighbourKind::Emulate);
        assert_eq!(b.stale_neighbour(&host, 0x10800, 0x10804), StaleNeighbourKind::None);

        // Exceed NBR_HOT accesses on the edge page to promote it to hot.
        let mut reopened = false;
        for _ in 0..=NBR_HOT {
            if b.stale_neighbour(&host, 0x10000, 0x10004) == StaleNeighbourKind::Reopened {
                reopened = true;
                break;
            }
        }
        assert!(reopened);
        assert_eq!(b.guard_stats().hot, 1);
        assert!(b.page_hot(0x10000));
        assert!(!b.page_hot(0x11000));

        // Inner-page marking for large host pages clears on `freed`.
        b.set_inner_pages(0x10000, 0x3000, true);
        assert!(!b.is_inner_page(0x10000)); // first page is an edge
        assert!(b.is_inner_page(0x11000)); // strictly inside
        assert!(!b.is_inner_page(0x12000)); // last page is an edge

        // Freeing the range drops guards, clears hot/inner flags, and increments free count.
        b.freed(&host, 0x10000, 0x3000);
        assert_eq!(b.frees(0x10000, 0x2000), 2);
        assert_eq!(b.guard_state(0x10800, 0x800), (GuardState::None, 0));
        assert!(!b.page_hot(0x10000));
        assert!(!b.is_inner_page(0x11000));

        // Visibility report gate: push, decode, write, then access reopens page.
        *host.scout_frame.lock().expect("lock") = Some(2);
        b.report_pushed(&host, 0x50000, 1);
        b.report_decoded(0x50000);
        b.report_written(0x50000);
        b.stale_access_rw(&host, 0x50000, false);
        assert_eq!(b.report_stats().waits, 0);
        b.report_reset(&host);
    }
}

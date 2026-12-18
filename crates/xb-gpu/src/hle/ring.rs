//! Upload staging arena and SPSC command ring between decoder and renderer.
//!
//! Provides:
//! - [`ArenaAlloc`]: pure, safe timeline-tagged ring allocator for upload and
//!   landing buffers, supporting block marks, retagging, coalescing, and
//!   retirement.
//! - [`Arena`] / [`ArenaReader`]: staging byte buffer paired with
//!   [`ArenaAlloc`] for zero-copy slice handoff between the decode thread and
//!   the render thread.
//! - [`cmd_ring`] ([`CmdProducer`] / [`CmdConsumer`]): lock-free bounded SPSC
//!   queue of typed [`HleCmd`] records with lookahead inspection, submission
//!   timeline counter, and lazy draw-batch wake semantics.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::cmd::{HleCmd, HleCmdState, HleOp, diff_state};

const SLEEP_AWAKE: u8 = 0;
const SLEEP_INF: u8 = 1;
const SLEEP_LAZY: u8 = 2;

/// Brief low-power wait on the cache line holding `head` until its value
/// differs from `seen` or ~20 us elapses. Uses user-mode `MONITORX`/`MWAITX`
/// on AMD Zen, `UMONITOR`/`UMWAIT` on Intel WAITPKG, `LDAXR`/`WFE` on
/// AArch64, and falls back to 64x `spin_loop` elsewhere.
#[inline]
fn wait_line_brief(head: &AtomicU32, seen: u32, ext_wake: &AtomicBool, closed: &AtomicBool) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count, _rdtsc};
        static KIND: AtomicU8 = AtomicU8::new(0);
        // 0 = uninitialized, 1 = PAUSE, 2 = MWAITX, 3 = UMWAIT
        let mut kind = KIND.load(Ordering::Relaxed);
        if kind == 0 {
            let max_ext = __cpuid(0x8000_0000).eax;
            let has_mwaitx = max_ext >= 0x8000_0001 && (__cpuid(0x8000_0001).ecx & (1 << 29)) != 0;
            let max_std = __cpuid(0).eax;
            let has_waitpkg = max_std >= 7 && (__cpuid_count(7, 0).ecx & (1 << 5)) != 0;
            kind = if has_mwaitx {
                2
            } else if has_waitpkg {
                3
            } else {
                1
            };
            KIND.store(kind, Ordering::Relaxed);
            log::debug!(
                target: "gpu",
                "render thread brief wait: {}",
                match kind {
                    2 => "MWAITX",
                    3 => "UMWAIT",
                    _ => "PAUSE",
                }
            );
        }
        let ptr = head.as_ptr();
        if kind == 2 {
            // SAFETY: CPUID 0x80000001 ECX[29] confirmed MWAITX support; `ptr`
            // points to a live, properly aligned `AtomicU32` in `CmdRingShared`.
            // `monitorx` arms the address monitor; `mwaitx` waits in C1 with
            // timer enabled (ECX=2, EAX=0xF0, EBX=60_000 cycles ~20 us).
            unsafe {
                std::arch::asm!(
                    ".byte 0x0f, 0x01, 0xfa",
                    in("rax") ptr,
                    in("ecx") 0u32,
                    in("edx") 0u32,
                    options(nostack, preserves_flags),
                );
                if head.load(Ordering::Acquire) == seen
                    && !ext_wake.load(Ordering::Acquire)
                    && !closed.load(Ordering::Acquire)
                {
                    std::arch::asm!(
                        "xchg rbx, {t}",
                        ".byte 0x0f, 0x01, 0xfb",
                        "xchg rbx, {t}",
                        t = inout(reg) 60_000u64 => _,
                        in("eax") 0xF0u32,
                        in("ecx") 0x2u32,
                        options(nostack, preserves_flags),
                    );
                }
            }
            return;
        }
        if kind == 3 {
            // SAFETY: CPUID 7:0 ECX[5] confirmed WAITPKG support; `ptr` points
            // to a live `AtomicU32`. `umonitor rax` arms the address monitor;
            // `umwait ecx` sleeps in C0.2 (ECX=0) until a store or TSC deadline.
            unsafe {
                std::arch::asm!(
                    ".byte 0xf3, 0x0f, 0xae, 0xf0",
                    in("rax") ptr,
                    options(nostack, preserves_flags),
                );
                if head.load(Ordering::Acquire) == seen
                    && !ext_wake.load(Ordering::Acquire)
                    && !closed.load(Ordering::Acquire)
                {
                    let deadline = _rdtsc().wrapping_add(60_000);
                    let lo = deadline as u32;
                    let hi = (deadline >> 32) as u32;
                    std::arch::asm!(
                        ".byte 0xf2, 0x0f, 0xae, 0xf1",
                        in("ecx") 0u32,
                        in("eax") lo,
                        in("edx") hi,
                        options(nostack),
                    );
                }
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let ptr = head.as_ptr();
        let val: u32;
        // SAFETY: `ptr` points to a live, 4-byte aligned `AtomicU32`.
        // `ldaxr` arms the exclusive monitor and `wfe` enters a low-power wait
        // until a store clears the monitor or the event stream fires.
        unsafe {
            std::arch::asm!(
                "ldaxr {v:w}, [{p}]",
                p = in(reg) ptr,
                v = out(reg) val,
                options(nostack, preserves_flags),
            );
            if val == seen && !ext_wake.load(Ordering::Acquire) && !closed.load(Ordering::Acquire) {
                std::arch::asm!("wfe", options(nostack, preserves_flags));
            }
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    for _ in 0..64 {
        if head.load(Ordering::Acquire) != seen
            || ext_wake.load(Ordering::Acquire)
            || closed.load(Ordering::Acquire)
        {
            return;
        }
        std::hint::spin_loop();
    }
}

/// Sentinel offset returned when an arena allocation cannot fit.
pub const HLE_ARENA_FULL: u32 = 0xFFFF_FFFF;

/// Maximum number of live coalesced blocks tracked by [`ArenaAlloc`].
pub const HLE_ARENA_MAX_BLK: usize = 1024;

/// Default capacity of [`cmd_ring`] in command slots (must be a power of two).
pub const DEFAULT_RING_SLOTS: usize = 16_384;

/// Default queued wire-byte threshold before a draw commit wakes a sleeping
/// render thread (32 KiB).
pub const DEFAULT_LAZY_BYTES: usize = 32 * 1024;

/// Default brief spin-wait duration in microseconds before the render thread
/// sleeps on its condition variable.
pub const DEFAULT_BRIEF_WAIT_US: u64 = 20;

/// Default timed-sleep duration in milliseconds after a render pass that had
/// work, bounding latency when draws are committed lazily.
pub const DEFAULT_LAZY_SLEEP_MS: u64 = 1;

/// Contiguous byte range allocated inside an [`Arena`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ArenaSlice {
    /// Byte offset from the start of the arena buffer.
    pub off: u32,
    /// Byte length of the allocation.
    pub len: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct ArenaBlk {
    start: u32,
    end: u32,
    bytes: u32,
    value: u64,
    made: u64,
}

/// Pure ring allocator tagging each live block with the GPU timeline value
/// that reads it and reclaiming blocks once the GPU passes that value.
#[derive(Clone, Debug)]
pub struct ArenaAlloc {
    size: u32,
    head: u32,
    used: u32,
    blk: Box<[ArenaBlk; HLE_ARENA_MAX_BLK]>,
    b0: usize,
    nb: usize,
    made: u64,
    split: bool,
}

impl ArenaAlloc {
    /// Creates an empty ring allocator over `size` bytes.
    #[must_use]
    pub fn new(size: u32) -> Self {
        Self {
            size,
            head: 0,
            used: 0,
            blk: Box::new([ArenaBlk::default(); HLE_ARENA_MAX_BLK]),
            b0: 0,
            nb: 0,
            made: 0,
            split: false,
        }
    }

    #[inline]
    fn last_idx(&self) -> usize {
        (self.b0 + self.nb - 1) % HLE_ARENA_MAX_BLK
    }

    /// Allocates `len` bytes aligned to `align` tagged with timeline `value`,
    /// returning the byte offset or `None` when the ring is full.
    pub fn alloc(&mut self, len: u32, align: u32, value: u64) -> Option<u32> {
        if len == 0 || len > self.size || align == 0 {
            return None;
        }
        if self.nb == 0 {
            self.head = 0;
            self.used = 0;
        }
        let tail = if self.nb > 0 { self.blk[self.b0].start } else { 0 };
        let start = self.head;
        let align64 = u64::from(align);
        let start64 = u64::from(start);
        let len64 = u64::from(len);
        let off64 = if (align & (align - 1)) != 0 {
            start64.div_ceil(align64) * align64
        } else {
            (start64 + align64 - 1) & !(align64 - 1)
        };

        let mut wrapped = false;
        if self.nb > 0 && start == tail {
            return None;
        }
        let off = if self.nb == 0 || start > tail {
            if off64 + len64 > u64::from(self.size) {
                if len > tail {
                    return None;
                }
                wrapped = true;
                0u32
            } else {
                off64 as u32
            }
        } else if off64 + len64 > u64::from(tail) {
            return None;
        } else {
            off64 as u32
        };

        let end = off + len;
        let bytes = if wrapped { (self.size - start) + end } else { end - start };

        let can_merge = if self.nb > 0 && !wrapped && !self.split {
            let lb = &self.blk[self.last_idx()];
            lb.value == value && lb.end == start
        } else {
            false
        };

        if can_merge {
            let idx = self.last_idx();
            self.blk[idx].end = end;
            self.blk[idx].bytes += bytes;
        } else {
            if self.nb == HLE_ARENA_MAX_BLK {
                return None;
            }
            self.nb += 1;
            let idx = self.last_idx();
            let made = self.made;
            self.made += 1;
            self.blk[idx] = ArenaBlk { start, end, bytes, value, made };
        }

        self.split = false;
        self.used += bytes;
        self.head = end;
        Some(off)
    }

    /// Raises the timeline value of every live block made at or after `since`
    /// to at least `value`.
    pub fn retag(&mut self, since: u64, value: u64) {
        const MASK: usize = HLE_ARENA_MAX_BLK - 1;
        const _: () = assert!(HLE_ARENA_MAX_BLK.is_power_of_two());
        let mut i = self.nb;
        while i > 0 {
            i -= 1;
            let idx = (self.b0 + i) & MASK;
            if self.blk[idx].made < since {
                break;
            }
            if self.blk[idx].value < value {
                self.blk[idx].value = value;
            }
        }
    }

    /// Re-joins trailing adjacent blocks that share the same timeline value
    /// (undoing splits introduced by [`Self::mark`]).
    pub fn coalesce(&mut self) {
        const MASK: usize = HLE_ARENA_MAX_BLK - 1;
        while self.nb >= 2 {
            let l_idx = self.last_idx();
            let p_idx = (self.b0 + self.nb - 2) & MASK;
            let l = self.blk[l_idx];
            let p = self.blk[p_idx];
            if p.value != l.value || p.end != l.start || p.end < p.start || l.end < l.start {
                break;
            }
            self.blk[p_idx].end = l.end;
            self.blk[p_idx].bytes += l.bytes;
            self.nb -= 1;
        }
    }

    /// Retires every live block whose timeline value is `<= completed`.
    pub fn retire(&mut self, completed: u64) {
        const MASK: usize = HLE_ARENA_MAX_BLK - 1;
        while self.nb > 0 && self.blk[self.b0].value <= completed {
            self.used -= self.blk[self.b0].bytes;
            self.b0 = (self.b0 + 1) & MASK;
            self.nb -= 1;
        }
        if self.nb == 0 {
            self.head = 0;
            self.used = 0;
        }
    }

    /// Forces the next allocation into a separate block and returns the block
    /// serial number for a subsequent [`Self::retag`].
    pub fn mark(&mut self) -> u64 {
        self.split = true;
        self.made
    }

    /// Total capacity in bytes.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.size
    }

    /// Bytes currently occupied (including alignment and wrap waste).
    #[inline]
    #[must_use]
    pub const fn used(&self) -> u32 {
        self.used
    }

    /// Timeline value of the oldest live block, or `0` if empty.
    #[inline]
    #[must_use]
    pub const fn oldest(&self) -> u64 {
        if self.nb > 0 { self.blk[self.b0].value } else { 0 }
    }

    /// Number of live blocks currently tracked.
    #[inline]
    #[must_use]
    pub const fn live_blocks(&self) -> usize {
        self.nb
    }
}

/// Shared staging byte storage backing an [`Arena`] and its [`ArenaReader`]s.
enum ArenaBacking {
    Heap(Box<[UnsafeCell<u8>]>),
    External {
        ptr: *mut u8,
        len: usize,
        vk_buf: ash::vk::Buffer,
        _owner: Arc<dyn Send + Sync>,
        flush: Option<Arc<dyn Fn(u64, u64) + Send + Sync>>,
    },
}

struct ArenaBuf {
    backing: ArenaBacking,
}

// SAFETY: Concurrent access is partitioned by the timeline-tagged ring
// discipline: the single producer (`Arena`) writes only into newly allocated
// ranges before publishing commands referencing them, and readers
// (`ArenaReader`) read only published ranges before the timeline advances to
// retire them.
unsafe impl Send for ArenaBuf {}
// SAFETY: Same disjoint producer/consumer timeline discipline as `Send`.
unsafe impl Sync for ArenaBuf {}

impl ArenaBuf {
    fn new(size: u32) -> Self {
        let len = size as usize;
        let mut vec = Vec::with_capacity(len);
        vec.resize_with(len, || UnsafeCell::new(0u8));
        Self { backing: ArenaBacking::Heap(vec.into_boxed_slice()) }
    }

    fn from_external(
        size: u32,
        ptr: *mut u8,
        vk_buf: ash::vk::Buffer,
        owner: Arc<dyn Send + Sync>,
        flush: Option<Arc<dyn Fn(u64, u64) + Send + Sync>>,
    ) -> Self {
        Self {
            backing: ArenaBacking::External {
                ptr,
                len: size as usize,
                vk_buf,
                _owner: owner,
                flush,
            },
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match &self.backing {
            ArenaBacking::Heap(b) => b.len(),
            ArenaBacking::External { len, .. } => *len,
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match &self.backing {
            ArenaBacking::Heap(b) => b.as_ptr().cast::<u8>(),
            ArenaBacking::External { ptr, .. } => (*ptr).cast_const(),
        }
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        match &self.backing {
            ArenaBacking::Heap(b) => b.as_ptr().cast::<u8>().cast_mut(),
            ArenaBacking::External { ptr, .. } => *ptr,
        }
    }

    #[inline]
    fn vk_buffer(&self) -> Option<ash::vk::Buffer> {
        match &self.backing {
            ArenaBacking::Heap(_) => None,
            ArenaBacking::External { vk_buf, .. } => {
                (*vk_buf != ash::vk::Buffer::null()).then_some(*vk_buf)
            }
        }
    }

    #[inline]
    fn needs_flush(&self) -> bool {
        matches!(self.backing, ArenaBacking::External { flush: Some(_), .. })
    }

    #[inline]
    fn flush(&self, off: u64, len: u64) {
        if let ArenaBacking::External { flush: Some(f), .. } = &self.backing {
            f(off, len);
        }
    }
}

/// Producer-side staging arena owning the [`ArenaAlloc`] ring state and a
/// handle to the shared byte buffer.
pub struct Arena {
    buf: Arc<ArenaBuf>,
    alloc: ArenaAlloc,
    last_alloc: Option<ArenaSlice>,
}

impl Arena {
    /// Creates a new staging arena of `size` bytes, returning the producer
    /// [`Arena`] and a shareable [`ArenaReader`] for the render thread.
    #[must_use]
    pub fn new(size: u32) -> (Self, ArenaReader) {
        let buf = Arc::new(ArenaBuf::new(size));
        let reader = ArenaReader { buf: Arc::clone(&buf) };
        let arena = Self { buf, alloc: ArenaAlloc::new(size), last_alloc: None };
        (arena, reader)
    }

    /// Creates a zero-copy staging arena backed by an externally mapped
    /// host-visible Vulkan buffer (`vk_buf` mapped at `ptr` for `size` bytes).
    ///
    /// # Safety
    ///
    /// `ptr` must remain valid for reads and writes of `size` bytes for as long
    /// as `owner` is alive, and `vk_buf` must be backed by the same memory.
    #[must_use]
    pub unsafe fn from_external(
        size: u32,
        ptr: *mut u8,
        vk_buf: ash::vk::Buffer,
        owner: Arc<dyn Send + Sync>,
        flush: Option<Arc<dyn Fn(u64, u64) + Send + Sync>>,
    ) -> (Self, ArenaReader) {
        let buf = Arc::new(ArenaBuf::from_external(size, ptr, vk_buf, owner, flush));
        let reader = ArenaReader { buf: Arc::clone(&buf) };
        let arena = Self { buf, alloc: ArenaAlloc::new(size), last_alloc: None };
        (arena, reader)
    }

    /// Creates another [`ArenaReader`] pointing at this arena's staging buffer.
    #[must_use]
    pub fn reader(&self) -> ArenaReader {
        ArenaReader { buf: Arc::clone(&self.buf) }
    }

    /// Allocates `len` bytes aligned to `align` tagged with timeline `value`.
    pub fn alloc(&mut self, len: u32, align: u32, value: u64) -> Option<ArenaSlice> {
        let off = self.alloc.alloc(len, align, value)?;
        let slice = ArenaSlice { off, len };
        self.last_alloc = Some(slice);
        Some(slice)
    }

    /// Allocates `len` bytes aligned to `align` tagged with timeline `value`
    /// and immediately returns the offset and a mutable slice over the region.
    pub fn alloc_slice_mut(
        &mut self,
        len: u32,
        align: u32,
        value: u64,
    ) -> Option<(u32, &mut [u8])> {
        let slice = self.alloc(len, align, value)?;
        let off = slice.off as usize;
        let len_sz = slice.len as usize;
        // SAFETY: `ArenaAlloc::alloc` returned a range strictly within
        // `0..self.buf.len()` that does not overlap any live block readable by
        // `ArenaReader`. `&mut self` guarantees exclusive producer access for
        // the lifetime of the returned mutable slice.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().add(off), len_sz) };
        Some((slice.off, dst))
    }

    /// Returns a mutable slice for the most recently allocated [`ArenaSlice`]
    /// (or a sub-range of it), or `None` if `slice` is not within it.
    pub fn slice_mut(&mut self, slice: ArenaSlice) -> Option<&mut [u8]> {
        let last = self.last_alloc?;
        let end = u64::from(slice.off) + u64::from(slice.len);
        let last_end = u64::from(last.off) + u64::from(last.len);
        if slice.off < last.off || end > last_end {
            return None;
        }
        // SAFETY: `slice` is contained in `self.last_alloc`, which has not
        // been published to the consumer or retired yet, and `&mut self`
        // prevents overlapping mutable borrows.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().add(slice.off as usize),
                slice.len as usize,
            )
        };
        Some(dst)
    }

    /// Copies `data` into `slice` (which must be within the most recent
    /// allocation and have length `>= data.len()`).
    pub fn write_slice(&mut self, slice: ArenaSlice, data: &[u8]) -> bool {
        if data.len() > slice.len as usize {
            return false;
        }
        let Some(dst) = self.slice_mut(slice) else {
            return false;
        };
        dst[..data.len()].copy_from_slice(data);
        true
    }

    /// Retires all blocks whose timeline value is `<= completed`.
    pub fn retire(&mut self, completed: u64) {
        self.last_alloc = None;
        self.alloc.retire(completed);
    }

    /// Raises the timeline value of live blocks made at or after `since` to at
    /// least `value`.
    pub fn retag(&mut self, since: u64, value: u64) {
        self.alloc.retag(since, value);
    }

    /// Coalesces trailing adjacent blocks with identical timeline values.
    pub fn coalesce(&mut self) {
        self.alloc.coalesce();
    }

    /// Marks the start of a retaggable allocation group.
    pub fn mark(&mut self) -> u64 {
        self.alloc.mark()
    }

    /// Total byte capacity of the arena.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.alloc.size()
    }

    /// Bytes currently occupied in the arena.
    #[inline]
    #[must_use]
    pub const fn used(&self) -> u32 {
        self.alloc.used()
    }

    /// Timeline value of the oldest live block, or `0` if empty.
    #[inline]
    #[must_use]
    pub const fn oldest(&self) -> u64 {
        self.alloc.oldest()
    }

    /// Read-only access to the underlying [`ArenaAlloc`] state.
    #[inline]
    #[must_use]
    pub const fn allocator(&self) -> &ArenaAlloc {
        &self.alloc
    }

    /// Mutable access to the underlying [`ArenaAlloc`] state (invalidates any
    /// cached last-allocation handle).
    #[inline]
    pub fn allocator_mut(&mut self) -> &mut ArenaAlloc {
        self.last_alloc = None;
        &mut self.alloc
    }
}

/// Consumer-side read handle into an [`Arena`]'s staging byte buffer.
#[derive(Clone)]
pub struct ArenaReader {
    buf: Arc<ArenaBuf>,
}

impl ArenaReader {
    /// Total byte length of the staging buffer.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if the buffer has zero length.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.len() == 0
    }

    /// Raw base pointer of the staging buffer.
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    /// Underlying Vulkan buffer handle when backed by a persistently mapped GPU
    /// arena (enabling zero-copy binds and transfers), or `None` for heap RAM.
    #[inline]
    #[must_use]
    pub fn vk_buffer(&self) -> Option<ash::vk::Buffer> {
        self.buf.vk_buffer()
    }

    /// Returns `true` when backed by non-coherent Vulkan memory that requires
    /// explicit [`Self::flush`] calls before GPU reads.
    #[inline]
    #[must_use]
    pub fn needs_flush(&self) -> bool {
        self.buf.needs_flush()
    }

    /// Flushes host writes in `[off, off + len)` when backed by non-coherent
    /// Vulkan memory; no-op for coherent or heap buffers.
    #[inline]
    pub fn flush(&self, off: u64, len: u64) {
        self.buf.flush(off, len);
    }

    /// Reads `[off, off + len)` from the staging buffer.
    ///
    /// Returns `None` if the range exceeds the buffer length.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that the producer finished writing the range
    /// `[off, off + len)` before a release-acquire synchronization edge (such
    /// as consuming a command from [`CmdConsumer`]) and will not retire and
    /// reuse this range until the returned slice is no longer used.
    #[must_use]
    pub unsafe fn read_slice(&self, off: u32, len: u32) -> Option<&[u8]> {
        let start = off as usize;
        let count = len as usize;
        if start.checked_add(count)? > self.buf.len() {
            return None;
        }
        // SAFETY: Bounds were checked above; the caller guarantees no
        // concurrent producer writes overlap `[start, start + count)`.
        Some(unsafe { std::slice::from_raw_parts(self.buf.as_ptr().add(start), count) })
    }
}

/// Wake and sleep counters for [`CmdConsumer`] / [`CmdProducer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingWakeStats {
    /// Brief spin waits completed before sleeping.
    pub short_waits: u64,
    /// Condition-variable sleeps entered.
    pub sleeps: u64,
    /// Timed sleeps that expired without an explicit wake.
    pub timeouts: u64,
    /// Explicit wakes signalled by the producer.
    pub wakes: u64,
}

#[repr(align(64))]
struct CachePadded<T>(T);

#[derive(Default)]
struct WakeState {
    woken: bool,
    closed: bool,
}

struct CmdRingShared {
    slots: Box<[UnsafeCell<MaybeUninit<HleCmd>>]>,
    cap: u32,
    mask: u32,
    head: CachePadded<AtomicU32>,
    tail: CachePadded<AtomicU32>,
    produced_bytes: CachePadded<AtomicUsize>,
    consumed_bytes: CachePadded<AtomicUsize>,
    sleeping: AtomicU8,
    ext_wake: AtomicBool,
    closed: AtomicBool,
    lazy_bytes: AtomicUsize,
    brief_wait_us: AtomicU64,
    timeline_value: AtomicU64,
    short_waits: AtomicU64,
    sleeps: AtomicU64,
    timeouts: AtomicU64,
    wakes: AtomicU64,
    wake_mu: Mutex<WakeState>,
    wake_cv: Condvar,
}

// SAFETY: `CmdRingShared` is an SPSC queue: only `CmdProducer` writes to slots
// in `[head, tail + cap)` and updates `head`, and only `CmdConsumer` reads and
// drops slots in `[tail, head)` and updates `tail`, synchronized via
// Release/Acquire ordering on `head` and `tail`.
unsafe impl Send for CmdRingShared {}
// SAFETY: Same SPSC ownership invariant as `Send`.
unsafe impl Sync for CmdRingShared {}

impl CmdRingShared {
    fn new(cap: usize) -> Self {
        assert!(cap >= 2 && cap.is_power_of_two(), "ring capacity must be a power of two >= 2");
        assert!(cap <= (u32::MAX as usize) / 2, "ring capacity exceeds u32 index range");
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || UnsafeCell::new(MaybeUninit::uninit()));
        Self {
            slots: slots.into_boxed_slice(),
            cap: cap as u32,
            mask: (cap as u32) - 1,
            head: CachePadded(AtomicU32::new(0)),
            tail: CachePadded(AtomicU32::new(0)),
            produced_bytes: CachePadded(AtomicUsize::new(0)),
            consumed_bytes: CachePadded(AtomicUsize::new(0)),
            sleeping: AtomicU8::new(SLEEP_AWAKE),
            ext_wake: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            lazy_bytes: AtomicUsize::new(DEFAULT_LAZY_BYTES),
            brief_wait_us: AtomicU64::new(DEFAULT_BRIEF_WAIT_US),
            timeline_value: AtomicU64::new(0),
            short_waits: AtomicU64::new(0),
            sleeps: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            wakes: AtomicU64::new(0),
            wake_mu: Mutex::new(WakeState::default()),
            wake_cv: Condvar::new(),
        }
    }

    fn wake_consumer(&self) {
        if self.sleeping.load(Ordering::SeqCst) == SLEEP_AWAKE {
            return;
        }
        let mut st = self.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.woken = true;
        self.wakes.fetch_add(1, Ordering::Relaxed);
        self.wake_cv.notify_one();
    }

    #[inline]
    fn queued_bytes_approx(&self) -> usize {
        self.produced_bytes
            .0
            .load(Ordering::Acquire)
            .wrapping_sub(self.consumed_bytes.0.load(Ordering::Acquire))
    }

    fn wake_consumer_lazy(&self) {
        let mode = self.sleeping.load(Ordering::SeqCst);
        if mode == SLEEP_AWAKE {
            return;
        }
        let threshold = self.lazy_bytes.load(Ordering::Relaxed);
        if mode == SLEEP_INF || threshold == 0 || self.queued_bytes_approx() >= threshold {
            let mut st = self.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            st.woken = true;
            self.wakes.fetch_add(1, Ordering::Relaxed);
            self.wake_cv.notify_one();
        }
    }

    fn wake_stats(&self) -> RingWakeStats {
        RingWakeStats {
            short_waits: self.short_waits.load(Ordering::Relaxed),
            sleeps: self.sleeps.load(Ordering::Relaxed),
            timeouts: self.timeouts.load(Ordering::Relaxed),
            wakes: self.wakes.load(Ordering::Relaxed),
        }
    }
}

impl Drop for CmdRingShared {
    fn drop(&mut self) {
        let mut tail = *self.tail.0.get_mut();
        let head = *self.head.0.get_mut();
        while tail != head {
            let idx = (tail & self.mask) as usize;
            // SAFETY: Both `CmdProducer` and `CmdConsumer` have been dropped,
            // so we have exclusive access; every slot in `[tail, head)` was
            // initialized by the producer and never consumed.
            unsafe {
                (*self.slots[idx].get()).assume_init_drop();
            }
            tail = tail.wrapping_add(1);
        }
    }
}

/// Creates a bounded SPSC command ring with `cap` slots (must be a power of
/// two `>= 2`), returning its [`CmdProducer`] and [`CmdConsumer`] halves.
#[must_use]
pub fn cmd_ring(cap: usize) -> (CmdProducer, CmdConsumer) {
    let shared = Arc::new(CmdRingShared::new(cap));
    let producer = CmdProducer {
        shared: Arc::clone(&shared),
        wpos: 0,
        tail_seen: 0,
        pending_bytes: 0,
        last_op: HleOp::Pad,
    };
    let consumer = CmdConsumer { shared };
    (producer, consumer)
}

/// Single-producer handle for the HLE command ring.
pub struct CmdProducer {
    shared: Arc<CmdRingShared>,
    wpos: u32,
    tail_seen: u32,
    pending_bytes: usize,
    last_op: HleOp,
}

impl CmdProducer {
    /// Attempts to reserve a slot and store `cmd` without blocking or
    /// publishing. Returns `Err(Box::new(cmd))` if the ring is full.
    pub fn try_reserve(&mut self, cmd: HleCmd) -> Result<(), Box<HleCmd>> {
        let used = self.wpos.wrapping_sub(self.tail_seen);
        if used >= self.shared.cap {
            self.tail_seen = self.shared.tail.0.load(Ordering::Acquire);
            if self.wpos.wrapping_sub(self.tail_seen) >= self.shared.cap {
                return Err(Box::new(cmd));
            }
        }
        let op = cmd.op();
        let weight = cmd.wire_bytes();
        let idx = (self.wpos & self.shared.mask) as usize;
        // SAFETY: `wpos - tail_seen < cap`, so slot `idx` is outside the
        // consumer's `[tail, head)` range and exclusively owned by this
        // single producer.
        unsafe {
            (*self.shared.slots[idx].get()).write(cmd);
        }
        self.wpos = self.wpos.wrapping_add(1);
        self.pending_bytes += weight;
        self.last_op = op;
        Ok(())
    }

    /// Reserves a slot for `cmd`, publishing and waking the consumer if the
    /// ring is temporarily full. Returns `false` if the ring was closed before
    /// space became available.
    pub fn reserve(&mut self, mut cmd: HleCmd) -> bool {
        loop {
            match self.try_reserve(cmd) {
                Ok(()) => return true,
                Err(returned) => {
                    if self.shared.closed.load(Ordering::Acquire) {
                        return false;
                    }
                    self.publish();
                    self.shared.wake_consumer();
                    std::thread::sleep(Duration::from_micros(100));
                    cmd = *returned;
                }
            }
        }
    }

    /// Publishes all commands reserved so far without waking the render thread.
    pub fn publish(&mut self) {
        if self.pending_bytes > 0 {
            let next = self
                .shared
                .produced_bytes
                .0
                .load(Ordering::Relaxed)
                .wrapping_add(self.pending_bytes);
            self.shared.produced_bytes.0.store(next, Ordering::Release);
            self.pending_bytes = 0;
        }
        self.shared.head.0.store(self.wpos, Ordering::SeqCst);
    }

    /// Publishes all reserved commands and wakes the render thread.
    ///
    /// Draw and draw-more records wake lazily (only once queued bytes reach
    /// the batch threshold) so the render thread batches draws; every other
    /// command wakes immediately.
    #[inline]
    pub fn commit(&mut self) {
        self.publish();
        if matches!(self.last_op, HleOp::Draw | HleOp::DrawMore) {
            self.shared.wake_consumer_lazy();
        } else {
            self.shared.wake_consumer();
        }
    }

    /// Wakes the render thread immediately if it is sleeping.
    pub fn kick(&self) {
        self.shared.wake_consumer();
    }

    /// Wakes the render thread only if queued bytes meet the lazy threshold.
    pub fn kick_lazy(&self) {
        self.shared.wake_consumer_lazy();
    }

    /// Diffs `st` against `last` and reserves full or partial state commands
    /// without committing them (matching `hle_fe_state`).
    pub fn push_state(&mut self, st: &HleCmdState, last: &mut HleCmdState, sent: &mut bool) -> u32 {
        diff_state(st, last, sent, |cmd| {
            let _ = self.reserve(cmd);
        })
    }

    /// Opcode of the command most recently reserved.
    #[inline]
    #[must_use]
    pub const fn last_op(&self) -> HleOp {
        self.last_op
    }

    /// Allocates and returns the next monotonic GPU timeline submission value.
    #[inline]
    pub fn next_value(&self) -> u64 {
        self.shared.timeline_value.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Returns the most recently allocated GPU timeline submission value.
    #[inline]
    #[must_use]
    pub fn last_value(&self) -> u64 {
        self.shared.timeline_value.load(Ordering::Acquire)
    }

    /// Number of published commands currently queued in the ring.
    #[inline]
    #[must_use]
    pub fn used(&self) -> u32 {
        self.shared
            .head
            .0
            .load(Ordering::Acquire)
            .wrapping_sub(self.shared.tail.0.load(Ordering::Acquire))
    }

    /// Approximate queued wire bytes currently published for the consumer.
    #[inline]
    #[must_use]
    pub fn queued_bytes(&self) -> usize {
        self.shared.queued_bytes_approx()
    }

    /// Sets the queued byte threshold for lazy draw wakes (`0` wakes on every
    /// draw).
    pub fn set_lazy_bytes(&self, bytes: usize) {
        self.shared.lazy_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Sets the brief spin-wait duration in microseconds before the consumer
    /// sleeps.
    pub fn set_brief_wait_us(&self, us: u64) {
        self.shared.brief_wait_us.store(us, Ordering::Relaxed);
    }

    /// Closes the ring and wakes the consumer so it can exit after draining.
    pub fn close(&mut self) {
        self.publish();
        self.shared.closed.store(true, Ordering::Release);
        let mut st = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.woken = true;
        self.shared.wake_cv.notify_all();
    }

    /// Snapshot of wake and sleep statistics.
    #[must_use]
    pub fn wake_stats(&self) -> RingWakeStats {
        self.shared.wake_stats()
    }
}

impl Drop for CmdProducer {
    fn drop(&mut self) {
        // Drop any unpublished reservations before signalling close so
        // `CmdRingShared::drop` only needs to clean `[tail, head)`.
        let mut head = self.shared.head.0.load(Ordering::Relaxed);
        while head != self.wpos {
            let idx = (head & self.shared.mask) as usize;
            // SAFETY: `[head, wpos)` was initialized by this producer and
            // never published to the consumer.
            unsafe {
                (*self.shared.slots[idx].get()).assume_init_drop();
            }
            head = head.wrapping_add(1);
        }
        self.wpos = self.shared.head.0.load(Ordering::Relaxed);
        self.pending_bytes = 0;
        self.shared.closed.store(true, Ordering::Release);
        let mut st = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.woken = true;
        self.shared.wake_cv.notify_all();
    }
}

/// Cloneable handle that wakes a sleeping [`CmdConsumer`] from another thread
/// (e.g., when GPU visibility queries complete or on shutdown).
#[derive(Clone)]
pub struct CmdWake {
    shared: Arc<CmdRingShared>,
}

impl CmdWake {
    /// Wakes the consumer out of [`CmdConsumer::wait_for_work_or_wake`] or
    /// [`CmdConsumer::wait_sleep_or_wake`], also aborting any brief spin-wait.
    pub fn wake(&self) {
        self.shared.ext_wake.store(true, Ordering::SeqCst);
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `sev` is an unprivileged hint waking any core in `wfe`.
        unsafe {
            std::arch::asm!("sev", options(nostack, preserves_flags));
        }
        if self.shared.sleeping.load(Ordering::SeqCst) == SLEEP_AWAKE {
            return;
        }
        let mut st = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.woken = true;
        self.shared.wakes.fetch_add(1, Ordering::Relaxed);
        self.shared.wake_cv.notify_all();
    }

    /// Wakes the consumer only if it is currently sleeping on its condition
    /// variable (e.g. flushing lazily committed draws when the producer idles).
    pub fn wake_if_sleeping(&self) {
        self.shared.wake_consumer();
    }
}

/// Single-consumer handle for the HLE command ring.
pub struct CmdConsumer {
    shared: Arc<CmdRingShared>,
}

impl CmdConsumer {
    /// Returns a cloneable [`CmdWake`] handle for waking this consumer from
    /// completion watcher or shutdown threads.
    #[must_use]
    pub fn waker(&self) -> CmdWake {
        CmdWake { shared: Arc::clone(&self.shared) }
    }
    /// Returns a shared reference to the oldest unread command, or `None` if
    /// the ring is empty.
    #[must_use]
    pub fn peek(&self) -> Option<&HleCmd> {
        let head = self.shared.head.0.load(Ordering::Acquire);
        let tail = self.shared.tail.0.load(Ordering::Relaxed);
        if tail == head {
            return None;
        }
        let idx = (tail & self.shared.mask) as usize;
        // SAFETY: `tail != head` after an Acquire load of `head`, so slot
        // `idx` is initialized and immutable until this consumer advances
        // `tail`.
        Some(unsafe { (*self.shared.slots[idx].get()).assume_init_ref() })
    }

    /// Consumes and drops the command currently at the front of the ring.
    pub fn consume(&mut self) {
        let head = self.shared.head.0.load(Ordering::Acquire);
        let tail = self.shared.tail.0.load(Ordering::Relaxed);
        if tail == head {
            return;
        }
        let idx = (tail & self.shared.mask) as usize;
        // SAFETY: Slot `idx` is initialized and exclusively owned by this
        // single consumer prior to advancing `tail`.
        let weight = unsafe {
            let slot = &mut *self.shared.slots[idx].get();
            let w = slot.assume_init_ref().wire_bytes();
            slot.assume_init_drop();
            w
        };
        let next = self.shared.consumed_bytes.0.load(Ordering::Relaxed).wrapping_add(weight);
        self.shared.consumed_bytes.0.store(next, Ordering::Release);
        self.shared.tail.0.store(tail.wrapping_add(1), Ordering::Release);
    }

    /// Removes and returns the oldest unread command, or `None` if empty.
    pub fn pop(&mut self) -> Option<HleCmd> {
        let head = self.shared.head.0.load(Ordering::Acquire);
        let tail = self.shared.tail.0.load(Ordering::Relaxed);
        if tail == head {
            return None;
        }
        let idx = (tail & self.shared.mask) as usize;
        // SAFETY: Slot `idx` is initialized and exclusively owned by this
        // consumer; moving it out and advancing `tail` prevents double-drop.
        let cmd = unsafe { (*self.shared.slots[idx].get()).assume_init_read() };
        let next =
            self.shared.consumed_bytes.0.load(Ordering::Relaxed).wrapping_add(cmd.wire_bytes());
        self.shared.consumed_bytes.0.store(next, Ordering::Release);
        self.shared.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(cmd)
    }

    /// Checks whether a command with opcode `op` appears among the next `max`
    /// published commands *after* the current one at the front of the ring.
    #[must_use]
    pub fn ahead(&self, op: HleOp, max: usize) -> bool {
        self.ahead_iter().take(max).any(|cmd| cmd.op() == op)
    }

    /// Iterates over published commands strictly after the current front
    /// command without consuming them.
    #[must_use]
    pub fn ahead_iter(&self) -> AheadIter<'_> {
        let (pos, head) = self.ahead_range();
        AheadIter { shared: &self.shared, pos, head }
    }

    /// Returns `(start, head)` ring sequence positions for published commands
    /// strictly after the current front command.
    #[must_use]
    pub fn ahead_range(&self) -> (u32, u32) {
        let head = self.shared.head.0.load(Ordering::Acquire);
        let tail = self.shared.tail.0.load(Ordering::Relaxed);
        let start = if tail != head { tail.wrapping_add(1) } else { tail };
        (start, head)
    }

    /// Iterates over published commands from ring position `pos` up to `head`
    /// without consuming them. Caller must ensure `pos` lies within the
    /// range returned by [`Self::ahead_range`].
    #[must_use]
    pub fn ahead_iter_from(&self, pos: u32, head: u32) -> AheadIter<'_> {
        AheadIter { shared: &self.shared, pos, head }
    }

    /// Waits until at least one command is published or the ring is closed.
    ///
    /// Performs a brief spin wait (default 20 us), then sleeps on the
    /// condition variable (with a 1 ms timeout when `had_work` is `true` to
    /// flush lazily committed draws). Returns `true` if a command is ready or
    /// `false` if the ring is closed and empty.
    pub fn wait_for_work(&self, had_work: bool) -> bool {
        if self.peek().is_some() {
            return true;
        }
        if self.shared.closed.load(Ordering::Acquire) {
            return self.peek().is_some();
        }

        let brief_us = self.shared.brief_wait_us.load(Ordering::Relaxed);
        if brief_us > 0 {
            self.shared.short_waits.fetch_add(1, Ordering::Relaxed);
            let seen = self.shared.head.0.load(Ordering::Acquire);
            if seen != self.shared.tail.0.load(Ordering::Relaxed) {
                return true;
            }
            let deadline = Instant::now() + Duration::from_micros(brief_us);
            loop {
                if self.shared.head.0.load(Ordering::Acquire) != seen {
                    return true;
                }
                if self.shared.closed.load(Ordering::Acquire) {
                    return self.peek().is_some();
                }
                wait_line_brief(
                    &self.shared.head.0,
                    seen,
                    &self.shared.ext_wake,
                    &self.shared.closed,
                );
                if self.shared.head.0.load(Ordering::Acquire) != seen {
                    return true;
                }
                if Instant::now() >= deadline {
                    break;
                }
            }
        }

        let sleep_mode = if had_work && self.shared.lazy_bytes.load(Ordering::Relaxed) > 0 {
            SLEEP_LAZY
        } else {
            SLEEP_INF
        };
        loop {
            let mut st = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.sleeping.store(sleep_mode, Ordering::SeqCst);
            if self.peek().is_some() {
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                return true;
            }
            if st.closed || self.shared.closed.load(Ordering::Acquire) {
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                return self.peek().is_some();
            }
            st.woken = false;
            self.shared.sleeps.fetch_add(1, Ordering::Relaxed);
            if sleep_mode == SLEEP_LAZY {
                let (guard, timeout) = self
                    .shared
                    .wake_cv
                    .wait_timeout(st, Duration::from_millis(DEFAULT_LAZY_SLEEP_MS))
                    .unwrap_or_else(|e| e.into_inner());
                drop(guard);
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                if timeout.timed_out() {
                    self.shared.timeouts.fetch_add(1, Ordering::Relaxed);
                    return self.peek().is_some();
                }
            } else {
                let guard = self.shared.wake_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                drop(guard);
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
            }
            if self.peek().is_some() {
                return true;
            }
            if self.shared.closed.load(Ordering::Acquire) {
                return self.peek().is_some();
            }
        }
    }

    /// Performs only the brief low-power wait phase before flushing deferred
    /// work and sleeping. Returns `true` if a command arrived within
    /// `brief_wait_us`, or `false` if the wait timed out, an external wake
    /// arrived, or the ring closed.
    pub fn wait_brief(&self) -> bool {
        if self.peek().is_some() {
            return true;
        }
        if self.shared.ext_wake.load(Ordering::Acquire)
            || self.shared.closed.load(Ordering::Acquire)
        {
            return false;
        }
        let brief_us = self.shared.brief_wait_us.load(Ordering::Relaxed);
        if brief_us == 0 {
            return false;
        }
        let seen = self.shared.head.0.load(Ordering::Acquire);
        if seen != self.shared.tail.0.load(Ordering::Relaxed) {
            return true;
        }
        self.shared.short_waits.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_micros(brief_us);
        loop {
            if self.shared.head.0.load(Ordering::Acquire) != seen {
                return true;
            }
            if self.shared.ext_wake.load(Ordering::Acquire)
                || self.shared.closed.load(Ordering::Acquire)
            {
                return false;
            }
            wait_line_brief(&self.shared.head.0, seen, &self.shared.ext_wake, &self.shared.closed);
            if self.shared.head.0.load(Ordering::Acquire) != seen {
                return true;
            }
            if self.shared.ext_wake.load(Ordering::Acquire)
                || self.shared.closed.load(Ordering::Acquire)
            {
                return false;
            }
            if Instant::now() >= deadline {
                return false;
            }
        }
    }

    /// Sleeps on the condition variable until a command arrives,
    /// [`CmdWake::wake`] is signaled, the ring closes, or the lazy-work
    /// timeout elapses (without doing another brief spin-wait).
    pub fn wait_sleep_or_wake(&self, had_work: bool) -> bool {
        if self.peek().is_some() {
            return true;
        }
        if self.shared.ext_wake.swap(false, Ordering::SeqCst) {
            return self.peek().is_some();
        }
        if self.shared.closed.load(Ordering::Acquire) {
            return self.peek().is_some();
        }

        let sleep_mode = if had_work && self.shared.lazy_bytes.load(Ordering::Relaxed) > 0 {
            SLEEP_LAZY
        } else {
            SLEEP_INF
        };
        loop {
            let mut st = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.sleeping.store(sleep_mode, Ordering::SeqCst);
            if self.peek().is_some() {
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                return true;
            }
            if self.shared.ext_wake.swap(false, Ordering::SeqCst) {
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                return self.peek().is_some();
            }
            if st.closed || self.shared.closed.load(Ordering::Acquire) {
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                return self.peek().is_some();
            }
            st.woken = false;
            self.shared.sleeps.fetch_add(1, Ordering::Relaxed);
            if sleep_mode == SLEEP_LAZY {
                let (guard, timeout) = self
                    .shared
                    .wake_cv
                    .wait_timeout(st, Duration::from_millis(DEFAULT_LAZY_SLEEP_MS))
                    .unwrap_or_else(|e| e.into_inner());
                drop(guard);
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
                if timeout.timed_out() {
                    self.shared.timeouts.fetch_add(1, Ordering::Relaxed);
                    return self.peek().is_some();
                }
            } else {
                let guard = self.shared.wake_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                drop(guard);
                self.shared.sleeping.store(SLEEP_AWAKE, Ordering::Relaxed);
            }
            if self.peek().is_some() {
                return true;
            }
            if self.shared.ext_wake.swap(false, Ordering::SeqCst) {
                return false;
            }
            if self.shared.closed.load(Ordering::Acquire) {
                return self.peek().is_some();
            }
        }
    }

    /// Waits until a command arrives, [`CmdWake::wake`] is signaled, the ring
    /// closes, or the lazy-work timeout elapses.
    ///
    /// Returns `true` if a command is ready to pop, or `false` if woken for
    /// external completion reaping, timeout, or ring closure.
    pub fn wait_for_work_or_wake(&self, had_work: bool) -> bool {
        if self.wait_brief() {
            return true;
        }
        self.wait_sleep_or_wake(had_work)
    }

    /// Number of published commands waiting to be consumed.
    #[inline]
    #[must_use]
    pub fn used(&self) -> u32 {
        self.shared
            .head
            .0
            .load(Ordering::Acquire)
            .wrapping_sub(self.shared.tail.0.load(Ordering::Acquire))
    }

    /// Returns `true` if the producer has closed the ring.
    #[inline]
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::Acquire)
    }

    /// Snapshot of wake and sleep statistics.
    #[must_use]
    pub fn wake_stats(&self) -> RingWakeStats {
        self.shared.wake_stats()
    }
}

/// Lookahead iterator returned by [`CmdConsumer::ahead_iter`].
pub struct AheadIter<'a> {
    shared: &'a CmdRingShared,
    pos: u32,
    head: u32,
}

impl AheadIter<'_> {
    /// Current ring sequence position of the iterator.
    #[inline]
    #[must_use]
    pub const fn pos(&self) -> u32 {
        self.pos
    }
}

impl<'a> Iterator for AheadIter<'a> {
    type Item = &'a HleCmd;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos == self.head {
            return None;
        }
        let idx = (self.pos & self.shared.mask) as usize;
        self.pos = self.pos.wrapping_add(1);
        // SAFETY: `pos` is strictly inside `(tail, head)` captured under
        // Acquire ordering, and `&'a CmdConsumer` prevents `tail` from
        // advancing while this iterator exists.
        Some(unsafe { (*self.shared.slots[idx].get()).assume_init_ref() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::cmd::{HleCmdDraw, HleCmdFence, HleCmdSetRt};

    #[test]
    fn arena_alloc_wraps_coalesces_retags_and_retires() {
        let mut a = ArenaAlloc::new(1024);
        let o0 = a.alloc(200, 16, 1).expect("first alloc");
        assert_eq!(o0, 0);
        let o1 = a.alloc(200, 16, 1).expect("second alloc coalesces");
        assert_eq!(o1, 208);
        assert_eq!(a.live_blocks(), 1);
        assert_eq!(a.oldest(), 1);

        let mark = a.mark();
        let o2 = a.alloc(300, 256, 1).expect("marked block");
        assert_eq!(o2, 512);
        assert_eq!(a.live_blocks(), 2);

        // Retag marked block to value 3.
        a.retag(mark, 3);
        a.retire(1);
        assert_eq!(a.live_blocks(), 1);
        assert_eq!(a.oldest(), 3);

        // Allocate 400 bytes: must wrap to offset 0 because 812 + 400 > 1024 and tail = 408? Wait: block 2 starts at 408.
        let o3 = a.alloc(400, 16, 4).expect("wrapped alloc");
        assert_eq!(o3, 0);
        assert!(a.alloc(200, 16, 4).is_none());

        a.retire(4);
        assert_eq!(a.live_blocks(), 0);
        assert_eq!(a.used(), 0);
    }

    #[test]
    fn arena_staging_writes_and_reads_across_threads() {
        let (mut arena, reader) = Arena::new(4096);
        let (off, dst) = arena.alloc_slice_mut(64, 64, 1).expect("alloc");
        assert_eq!(off, 0);
        for (i, b) in dst.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3);
        }

        let handle = std::thread::spawn(move || {
            // SAFETY: Producer finished writing and will not retire value 1
            // until this thread returns.
            let data = unsafe { reader.read_slice(off, 64) }.expect("slice");
            for (i, &b) in data.iter().enumerate() {
                assert_eq!(b, (i as u8).wrapping_mul(3));
            }
        });
        handle.join().expect("reader thread");
        arena.retire(1);
        assert_eq!(arena.used(), 0);
    }

    #[test]
    fn cmd_ring_producer_consumer_preserves_order_and_lookahead() {
        let (mut prod, mut cons) = cmd_ring(16);
        prod.set_brief_wait_us(5);

        assert!(prod.reserve(HleCmd::SetRt(HleCmdSetRt { rt: 1, ds: 2 })));
        assert!(prod.reserve(HleCmd::Draw(HleCmdDraw { count: 3, ..Default::default() })));
        assert!(prod.reserve(HleCmd::Kick(HleCmdFence { value: prod.next_value() })));
        prod.commit();

        assert_eq!(cons.used(), 3);
        assert_eq!(cons.peek().expect("first").op(), HleOp::SetRt);
        assert!(cons.ahead(HleOp::Kick, 4));
        assert!(!cons.ahead(HleOp::Swap, 4));
        let ahead_ops: Vec<HleOp> = cons.ahead_iter().map(HleCmd::op).collect();
        assert_eq!(ahead_ops, vec![HleOp::Draw, HleOp::Kick]);

        cons.consume();
        assert_eq!(cons.pop().expect("draw").op(), HleOp::Draw);
        assert_eq!(cons.pop().expect("kick").op(), HleOp::Kick);
        assert!(cons.peek().is_none());
    }

    #[test]
    fn cmd_ring_streams_across_threads_with_lazy_and_immediate_wakes() {
        let (mut prod, mut cons) = cmd_ring(64);
        prod.set_brief_wait_us(5);
        prod.set_lazy_bytes(4096);

        const N: u32 = 500;
        let producer = std::thread::spawn(move || {
            for i in 0..N {
                if i % 50 == 49 {
                    assert!(prod.reserve(HleCmd::Kick(HleCmdFence { value: u64::from(i) })));
                } else {
                    assert!(
                        prod.reserve(HleCmd::Draw(HleCmdDraw { count: i, ..Default::default() }))
                    );
                }
                prod.commit();
            }
            prod.close();
        });

        let mut received = 0u32;
        while cons.wait_for_work(received > 0) {
            while let Some(cmd) = cons.pop() {
                match cmd {
                    HleCmd::Draw(d) => assert_eq!(d.count, received),
                    HleCmd::Kick(f) => assert_eq!(f.value, u64::from(received)),
                    other => panic!("unexpected cmd {:?}", other.op()),
                }
                received += 1;
            }
        }
        producer.join().expect("producer");
        assert_eq!(received, N);
    }
}

//! GPU submission timeline tracking and asynchronous readback landing queue.
//!
//! Wraps a Vulkan timeline semaphore (with automatic `vk::Fence` fallback on
//! Vulkan 1.1 drivers without timeline semaphores and counter-polling fallback
//! under [`GpuQuirks::NO_SEM_WAIT`]) and manages a FIFO queue of pending GPU
//! readbacks that copy linear, swizzled, or raw byte ranges into guest RAM once
//! their associated timeline value completes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ash::vk;

use crate::hle::mem::GuestMem;
use crate::tex::swizzle_rect;
use crate::vk::dev::VkDevice;
use crate::vk::guest_ram::MappedBuffer;
use crate::vk::quirks::GpuQuirks;

/// Maximum number of queued asynchronous readback landings.
pub const LAND_MAX: usize = 256;

/// Kind of guest-RAM copy performed when a queued readback completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandKind {
    /// Linear 2D surface copied row by row with destination `pitch`.
    Linear {
        /// Destination guest physical address.
        guest_addr: u32,
        /// Surface width in pixels.
        width: u32,
        /// Surface height in pixels.
        height: u32,
        /// Bytes per pixel.
        bpp: u32,
        /// Destination row stride in bytes.
        pitch: u32,
    },
    /// Swizzled 2D surface encoded into Morton order in guest RAM.
    Swizzled {
        /// Destination guest physical address.
        guest_addr: u32,
        /// Surface width in pixels (power of two).
        width: u32,
        /// Surface height in pixels (power of two).
        height: u32,
        /// Bytes per pixel.
        bpp: u32,
    },
    /// Contiguous raw byte copy into guest RAM.
    Copy {
        /// Destination guest physical address.
        guest_addr: u32,
        /// Number of bytes to copy.
        len: usize,
    },
    /// 2D guest-RAM-to-guest-RAM copy deferred until `value` completes.
    GuestCopy {
        /// Source starting guest physical address.
        src_addr: u32,
        /// Source row stride in bytes (signed).
        src_pitch: i32,
        /// Destination starting guest physical address.
        dst_addr: u32,
        /// Destination row stride in bytes (signed).
        dst_pitch: i32,
        /// Bytes copied per row.
        row: u32,
        /// Number of rows to copy.
        rows: u32,
    },
    /// Marker entry with no guest-RAM copy (notifies caller of completion).
    Note {
        /// Caller-defined tag.
        tag: u32,
    },
}

/// Parameters for queuing a linear 2D surface readback via
/// [`Timeline::land_linear`].
#[derive(Clone, Copy, Debug)]
pub struct LinearLand {
    /// Timeline value at which the GPU copy into the landing buffer finishes.
    pub value: u64,
    /// Byte offset inside the readback landing buffer.
    pub src_offset: u64,
    /// Destination guest physical address.
    pub guest_addr: u32,
    /// Surface width in pixels.
    pub width: u32,
    /// Surface height in pixels.
    pub height: u32,
    /// Bytes per pixel.
    pub bpp: u32,
    /// Destination row pitch in bytes.
    pub pitch: u32,
}

/// Parameters for queuing a swizzled 2D surface readback via
/// [`Timeline::land_swizzled`].
#[derive(Clone, Copy, Debug)]
pub struct SwizzledLand {
    /// Timeline value at which the GPU copy into the landing buffer finishes.
    pub value: u64,
    /// Byte offset inside the readback landing buffer.
    pub src_offset: u64,
    /// Destination guest physical address.
    pub guest_addr: u32,
    /// Surface width in pixels.
    pub width: u32,
    /// Surface height in pixels.
    pub height: u32,
    /// Bytes per pixel.
    pub bpp: u32,
}

/// Parameters for queuing a 2D guest-RAM-to-guest-RAM copy via
/// [`Timeline::land_guest_copy`].
#[derive(Clone, Copy, Debug)]
pub struct GuestCopyLand {
    /// Timeline value at which the copy may execute.
    pub value: u64,
    /// Source starting guest physical address.
    pub src_addr: u32,
    /// Source row stride in bytes (signed).
    pub src_pitch: i32,
    /// Destination starting guest physical address.
    pub dst_addr: u32,
    /// Destination row stride in bytes (signed).
    pub dst_pitch: i32,
    /// Bytes copied per row.
    pub row: u32,
    /// Number of rows to copy.
    pub rows: u32,
}

/// Completed readback item returned by [`Timeline::poll_landings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandDone {
    /// Timeline value that triggered completion.
    pub value: u64,
    /// Byte offset in the readback landing buffer (for allocator reclamation).
    pub src_offset: u64,
    /// Byte length in the readback landing buffer.
    pub src_len: u64,
    /// Copy descriptor.
    pub kind: LandKind,
    /// `true` when guest RAM was updated (or `Note` fired); `false` if skipped
    /// due to out-of-bounds range.
    pub copied: bool,
}

/// Non-clobbering byte span within a readback landing range that may be
/// written to guest RAM when hot edge pages are preserved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LandPiece {
    /// Byte offset from the start of the landing range.
    pub off: u32,
    /// Byte length of this writable span.
    pub len: u32,
}

/// Computes the up-to-3 contiguous pieces of `[pa, pa + len)` that a landing
/// writes into guest RAM when the guest keeps its first `head` and last `tail`
/// bytes (on hot edge pages), except for the overlapping bytes covered by
/// `[need_pa, need_pa + need_len)`.
#[must_use]
pub fn land_pieces(
    pa: u32,
    len: u32,
    head: u32,
    tail: u32,
    need_pa: u32,
    need_len: u32,
) -> ([LandPiece; 3], usize) {
    let h = head.min(len);
    let t = tail.min(len - h);
    let end = u64::from(pa) + u64::from(len);
    let nlo = u64::from(need_pa);
    let nhi = u64::from(need_pa) + u64::from(need_len);
    let cut = [u64::from(pa), u64::from(pa) + u64::from(h), end - u64::from(t), end];
    let mut out = [LandPiece::default(); 3];
    let mut n = 0usize;
    for k in 0..3 {
        let mut lo = cut[k];
        let mut hi = cut[k + 1];
        if k != 1 {
            lo = lo.max(nlo);
            hi = hi.min(nhi);
        }
        if lo >= hi {
            continue;
        }
        let off = (lo - u64::from(pa)) as u32;
        let plen = (hi - lo) as u32;
        if n > 0 && out[n - 1].off + out[n - 1].len == off {
            out[n - 1].len += plen;
        } else {
            out[n] = LandPiece { off, len: plen };
            n += 1;
        }
    }
    (out, n)
}

/// Copies `[off, off + len)` from `src` into `dst` restricted strictly to the
/// spans listed in `pieces` (never touching bytes outside `pieces`).
pub fn land_copy_pieces(dst: &mut [u8], src: &[u8], off: usize, len: usize, pieces: &[LandPiece]) {
    let end = off.saturating_add(len);
    for p in pieces {
        let p_lo = p.off as usize;
        let p_hi = p_lo.saturating_add(p.len as usize);
        let lo = off.max(p_lo);
        let hi = end.min(p_hi);
        if lo < hi {
            dst[lo..hi].copy_from_slice(&src[lo..hi]);
        }
    }
}

/// Computes the `(head, tail)` byte counts of `[pa, pa + len)` that fall on
/// partial hot edge pages (queried via `is_hot(page_pa)`).
#[must_use]
pub fn land_hot_edges<F>(pa: u32, len: u32, is_hot: F) -> (u32, u32)
where
    F: Fn(u32) -> bool,
{
    if len == 0 {
        return (0, 0);
    }
    let end = pa.saturating_add(len);
    let p0 = pa & !4095u32;
    let pl = end.saturating_sub(1) & !4095u32;
    let mut head = 0u32;
    let mut tail = 0u32;
    if ((pa & 4095) != 0 || (p0 == pl && (end & 4095) != 0)) && is_hot(p0) {
        head = end.min(p0.saturating_add(4096)).saturating_sub(pa);
    }
    if pl != p0 && (end & 4095) != 0 && is_hot(pl) {
        tail = end.saturating_sub(pl);
    }
    (head, tail)
}

#[derive(Clone, Copy, Debug)]
struct LandItem {
    value: u64,
    src_offset: u64,
    src_len: u64,
    kind: LandKind,
    keep_hot: bool,
    need_pa: u32,
    need_len: u32,
}

/// Runtime buffers and callbacks used by [`Timeline`] to apply completed
/// readback landings synchronously before advancing [`Timeline::completed`]
/// and to notify observers from the `hle.timeline` watcher thread.
pub struct TimelineLandHooks {
    /// Host-cached readback landing buffer, if allocated.
    pub land_buf: Option<Arc<MappedBuffer>>,
    /// Shared guest physical RAM view.
    pub guest_ram: GuestMem,
    /// Callback invoked when a `Note` landing completes `(tag, copied)`.
    pub on_land_note: Option<Arc<dyn Fn(u32, bool) + Send + Sync>>,
    /// Callback invoked after a `Swizzled` landing writes `[pa, pa + len)`.
    pub on_land_swizzled: Option<Arc<dyn Fn(u32, u32) + Send + Sync>>,
    /// Callback invoked after a `GuestCopy` landing writes `[pa, pa + len)`.
    pub on_land_guest_copy: Option<Arc<dyn Fn(u32, u32) + Send + Sync>>,
    /// Callback invoked whenever [`Timeline::completed`] advances.
    pub on_complete: Option<Arc<dyn Fn(u64) + Send + Sync>>,
    /// Optional predicate returning `true` when the 4 KiB page containing `pa`
    /// is hot beside a target guard and partial edge bytes must not be
    /// overwritten by landings.
    pub on_page_hot: Option<Arc<dyn Fn(u32) -> bool + Send + Sync>>,
}

/// Submission timeline and readback landing coordinator.
pub struct Timeline {
    sem: vk::Semaphore,
    fence_fallback: bool,
    fences: Mutex<VecDeque<(u64, vk::Fence)>>,
    next_val: AtomicU64,
    submitted: AtomicU64,
    completed: AtomicU64,
    landed: AtomicU64,
    lost: AtomicBool,
    gap_req: AtomicBool,
    busy_ns: AtomicU64,
    cv_mu: Mutex<()>,
    cv: Condvar,
    land_apply_mu: Mutex<()>,
    landings: Mutex<VecDeque<LandItem>>,
    hooks: OnceLock<TimelineLandHooks>,
    watch_mu: Mutex<()>,
    watch_cv: Condvar,
    stop_watch: AtomicBool,
    watcher: Mutex<Option<JoinHandle<()>>>,
}

impl Timeline {
    /// Creates a timeline bound to `dev`.
    ///
    /// Allocates a Vulkan timeline semaphore when `dev.caps().timeline_semaphore`
    /// is enabled, otherwise starts in fence-fallback mode.
    pub fn new(dev: &VkDevice) -> Result<Self, vk::Result> {
        if !dev.caps().timeline_semaphore {
            return Ok(Self::new_fence_fallback());
        }
        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);
        // SAFETY: `sem_ci` and `type_ci` remain live across `create_semaphore`.
        let sem = unsafe { dev.device().create_semaphore(&sem_ci, None) }?;
        Ok(Self {
            sem,
            fence_fallback: false,
            fences: Mutex::new(VecDeque::new()),
            next_val: AtomicU64::new(1),
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            landed: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            gap_req: AtomicBool::new(false),
            busy_ns: AtomicU64::new(0),
            cv_mu: Mutex::new(()),
            cv: Condvar::new(),
            land_apply_mu: Mutex::new(()),
            landings: Mutex::new(VecDeque::with_capacity(LAND_MAX)),
            hooks: OnceLock::new(),
            watch_mu: Mutex::new(()),
            watch_cv: Condvar::new(),
            stop_watch: AtomicBool::new(false),
            watcher: Mutex::new(None),
        })
    }

    /// Creates a fence-fallback timeline (no Vulkan timeline semaphore).
    #[must_use]
    pub fn new_fence_fallback() -> Self {
        Self {
            sem: vk::Semaphore::null(),
            fence_fallback: true,
            fences: Mutex::new(VecDeque::new()),
            next_val: AtomicU64::new(1),
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            landed: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            gap_req: AtomicBool::new(false),
            busy_ns: AtomicU64::new(0),
            cv_mu: Mutex::new(()),
            cv: Condvar::new(),
            land_apply_mu: Mutex::new(()),
            landings: Mutex::new(VecDeque::with_capacity(LAND_MAX)),
            hooks: OnceLock::new(),
            watch_mu: Mutex::new(()),
            watch_cv: Condvar::new(),
            stop_watch: AtomicBool::new(false),
            watcher: Mutex::new(None),
        }
    }

    /// Installs runtime landing buffers and completion callbacks.
    ///
    /// Once installed, [`Self::publish`] drains completed landings into guest
    /// RAM before advancing [`Self::completed`] and invokes `on_complete`.
    pub fn install_hooks(&self, hooks: TimelineLandHooks) {
        let _ = self.hooks.set(hooks);
    }

    /// Starts the dedicated `hle.timeline` completion watcher thread that
    /// blocks on GPU timeline progress and publishes completions immediately.
    pub fn start_watcher(self: &Arc<Self>, dev: Arc<VkDevice>) {
        let mut slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return;
        }
        self.stop_watch.store(false, Ordering::Release);
        let tl = Arc::clone(self);
        if let Ok(handle) = thread::Builder::new()
            .name("hle.timeline".to_owned())
            .spawn(move || tl.watch_loop(&dev))
        {
            *slot = Some(handle);
        }
    }

    /// Stops and joins the `hle.timeline` watcher thread, if running.
    pub fn stop_watcher(&self) {
        self.stop_watch.store(true, Ordering::Release);
        {
            let _g = self.watch_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.watch_cv.notify_all();
        }
        let handle = self.watcher.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    fn watch_loop(&self, dev: &VkDevice) {
        let mut done = self.completed();
        while !self.stop_watch.load(Ordering::Acquire) && !self.is_lost() && !dev.is_lost() {
            let sub = self.submitted();
            if done >= sub {
                let guard = self.watch_mu.lock().unwrap_or_else(|e| e.into_inner());
                if self.stop_watch.load(Ordering::Acquire) || self.is_lost() || dev.is_lost() {
                    break;
                }
                if self.submitted() <= done {
                    let _ = self.watch_cv.wait_timeout(guard, Duration::from_millis(100));
                }
                done = done.max(self.completed());
                continue;
            }
            let want = done.saturating_add(1);
            match self.sem_wait(dev, want, 100_000_000) {
                Ok(true) => {
                    done = self.completed().max(want);
                }
                Ok(false) => {
                    done = done.max(self.completed());
                }
                Err(_) => {
                    done = done.max(self.completed());
                    if self.is_lost() || dev.is_lost() {
                        break;
                    }
                }
            }
        }
    }

    /// Returns the underlying Vulkan timeline semaphore (`vk::Semaphore::null()`
    /// in fence-fallback mode).
    #[inline]
    #[must_use]
    pub const fn semaphore(&self) -> vk::Semaphore {
        self.sem
    }

    /// Returns `true` when operating in fence-fallback mode without a Vulkan
    /// timeline semaphore.
    #[inline]
    #[must_use]
    pub const fn is_fence_fallback(&self) -> bool {
        self.fence_fallback
    }

    /// Allocates and returns the next monotonically increasing timeline value
    /// (starting from `1`).
    #[inline]
    pub fn next_value(&self) -> u64 {
        self.next_val.fetch_add(1, Ordering::AcqRel)
    }

    /// Allocates and returns a strictly monotonically increasing timeline value
    /// that is at least `min_value` (guaranteeing Vulkan timeline semaphore
    /// monotonicity even when producers supply explicit target values).
    pub fn next_signal(&self, min_value: u64) -> u64 {
        let mut cur = self.next_val.load(Ordering::Acquire);
        loop {
            let chosen = cur.max(min_value).max(1);
            let next = chosen.saturating_add(1);
            match self.next_val.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return chosen,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Records that GPU work signaling `value` has been submitted to the queue.
    #[inline]
    pub fn note_submitted(&self, value: u64) {
        let prev = self.submitted.fetch_max(value, Ordering::AcqRel);
        if value > prev {
            let _g = self.watch_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.watch_cv.notify_one();
        }
    }

    /// Records a `(value, fence)` submission pair for fence-fallback mode and
    /// advances [`Self::submitted`].
    ///
    /// The caller retains ownership of `fence` and must keep it alive until
    /// `value` completes.
    pub fn note_submitted_fence(&self, value: u64, fence: vk::Fence) {
        if let Ok(mut q) = self.fences.lock() {
            q.push_back((value, fence));
        }
        self.note_submitted(value);
    }

    /// Returns the highest timeline value submitted to the queue so far.
    #[inline]
    #[must_use]
    pub fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::Acquire)
    }

    /// Returns the highest timeline value known to have completed on the GPU.
    #[inline]
    #[must_use]
    pub fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    /// Drains completed readback landings up to `value` (when hooks are
    /// installed), monotonically advances the observed completed value, wakes
    /// any waiting threads, and notifies the completion observer.
    pub fn publish(&self, value: u64) {
        self.land(value);
        let prev = self.completed.fetch_max(value, Ordering::AcqRel);
        if value > prev {
            {
                let _guard = self.cv_mu.lock();
                self.cv.notify_all();
            }
            if let Some(hooks) = self.hooks.get()
                && let Some(ref on_complete) = hooks.on_complete
            {
                on_complete(self.completed());
            }
        }
    }

    /// Signals the underlying Vulkan timeline semaphore from the host to at
    /// least `value` (so any thread blocked in `vkWaitSemaphores` wakes up
    /// immediately) and publishes `value` as completed.
    pub fn publish_host(&self, dev: &VkDevice, value: u64) {
        if !self.fence_fallback && self.sem != vk::Semaphore::null() && !dev.is_lost() {
            let cur = get_sem_counter(dev, self.sem).unwrap_or(0);
            if value > cur {
                let si = vk::SemaphoreSignalInfo::default().semaphore(self.sem).value(value);
                let _ = if dev.caps().vk13 {
                    // SAFETY: `self.sem` is a valid timeline semaphore on `dev`
                    // and `value > cur`.
                    unsafe { dev.device().signal_semaphore(&si) }
                } else if let Some(khr) = dev.khr_timeline_semaphore() {
                    // SAFETY: `VK_KHR_timeline_semaphore` enabled on `dev`.
                    unsafe { khr.signal_semaphore(&si) }
                } else {
                    // SAFETY: Core 1.2 timeline semaphore signal.
                    unsafe { dev.device().signal_semaphore(&si) }
                };
            }
        }
        self.note_submitted(value);
        self.publish(value);
    }

    /// Marks the timeline lost and wakes all waiting threads immediately.
    pub fn lose(&self) {
        self.lost.store(true, Ordering::Release);
        self.publish(u64::MAX);
        {
            let _guard = self.cv_mu.lock();
            self.cv.notify_all();
        }
        {
            let _guard = self.watch_mu.lock();
            self.watch_cv.notify_all();
        }
    }

    /// Returns `true` after [`Self::lose`] has been called.
    #[inline]
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Requests a submission gap (flush boundary) from the GPU thread.
    #[inline]
    pub fn request_gap(&self) {
        self.gap_req.store(true, Ordering::Release);
    }

    /// Returns and clears any pending gap request.
    #[inline]
    pub fn take_gap(&self) -> bool {
        self.gap_req.swap(false, Ordering::AcqRel)
    }

    /// Returns and resets accumulated nanoseconds spent waiting on the GPU.
    #[inline]
    pub fn take_busy_ns(&self) -> u64 {
        self.busy_ns.swap(0, Ordering::Relaxed)
    }

    /// Queries the latest completed GPU timeline value non-blockingly and
    /// publishes it.
    pub fn query_completed(&self, dev: &VkDevice) -> Result<u64, vk::Result> {
        if self.is_lost() || dev.is_lost() {
            return Ok(self.completed());
        }
        if self.fence_fallback {
            let mut max_done = self.completed();
            if let Ok(mut q) = self.fences.lock() {
                while let Some(&(val, fence)) = q.front() {
                    if fence == vk::Fence::null() {
                        q.pop_front();
                        max_done = max_done.max(val);
                        continue;
                    }
                    // SAFETY: Caller keeps registered fences alive until complete.
                    match unsafe { dev.device().get_fence_status(fence) } {
                        Ok(true) => {
                            q.pop_front();
                            max_done = max_done.max(val);
                        }
                        Ok(false) => break,
                        Err(e) => {
                            let _ = dev.vk_check(e, "get_fence_status");
                            return Err(e);
                        }
                    }
                }
            }
            self.publish(max_done);
            return Ok(self.completed());
        }

        let val = get_sem_counter(dev, self.sem)?;
        self.publish(val);
        Ok(self.completed())
    }

    /// Waits on the GPU semaphore (or fallback fences) until `value` is
    /// signaled or `timeout_ns` elapses.
    ///
    /// Returns `Ok(true)` if `value` completed (or the device is lost),
    /// `Ok(false)` on timeout.
    pub fn sem_wait(
        &self,
        dev: &VkDevice,
        value: u64,
        timeout_ns: u64,
    ) -> Result<bool, vk::Result> {
        if value == 0 || self.completed() >= value || self.is_lost() || dev.is_lost() {
            return Ok(true);
        }

        let t0 = Instant::now();
        let res = if self.fence_fallback {
            self.wait_fences(dev, value, timeout_ns)
        } else if dev.quirks().contains(GpuQuirks::NO_SEM_WAIT) {
            self.poll_sem_counter(dev, value, timeout_ns)
        } else {
            let sems = [self.sem];
            let vals = [value];
            let wi = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
            let wait_res = if dev.caps().vk13 {
                // SAFETY: `self.sem` is a valid timeline semaphore on `dev`.
                unsafe { dev.device().wait_semaphores(&wi, timeout_ns) }
            } else if let Some(khr) = dev.khr_timeline_semaphore() {
                // SAFETY: `VK_KHR_timeline_semaphore` enabled on `dev`.
                unsafe { khr.wait_semaphores(&wi, timeout_ns) }
            } else {
                // SAFETY: Fallback to core 1.2 wait entry point.
                unsafe { dev.device().wait_semaphores(&wi, timeout_ns) }
            };
            match wait_res {
                Ok(()) => {
                    let actual = get_sem_counter(dev, self.sem).unwrap_or(value).max(value);
                    self.publish(actual);
                    Ok(true)
                }
                Err(vk::Result::TIMEOUT) => Ok(false),
                Err(e) => {
                    let _ = dev.vk_check(e, "wait_semaphores");
                    Err(e)
                }
            }
        };

        let dt = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.busy_ns.fetch_add(dt, Ordering::Relaxed);
        res
    }

    /// Waits until the timeline reaches `value`, the timeline is marked lost,
    /// or `timeout_ns` elapses.
    ///
    /// When `dev` is `Some`, delegates to [`Self::sem_wait`]; when `dev` is
    /// `None`, waits on the internal condvar for [`Self::publish`].
    pub fn wait(
        &self,
        dev: Option<&VkDevice>,
        value: u64,
        timeout_ns: u64,
    ) -> Result<bool, vk::Result> {
        if value == 0 || self.completed() >= value || self.is_lost() {
            return Ok(true);
        }
        if let Some(d) = dev {
            return self.sem_wait(d, value, timeout_ns);
        }

        let deadline = Instant::now()
            .checked_add(Duration::from_nanos(timeout_ns))
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
        let mut guard = match self.cv_mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        while self.completed() < value && !self.is_lost() {
            let now = Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            let rem = deadline.saturating_duration_since(now);
            let (g, _) = match self.cv.wait_timeout(guard, rem) {
                Ok(r) => r,
                Err(p) => p.into_inner(),
            };
            guard = g;
        }
        Ok(true)
    }

    /// Returns the number of free slots remaining in the readback landing
    /// queue.
    #[must_use]
    pub fn land_room(&self) -> usize {
        self.landings.lock().map_or(0, |q| LAND_MAX.saturating_sub(q.len()))
    }

    /// Returns the timeline value of the oldest queued readback landing, if
    /// any.
    #[must_use]
    pub fn land_oldest(&self) -> Option<u64> {
        self.landings.lock().ok().and_then(|q| q.iter().map(|item| item.value).min())
    }

    /// Queues a linear 2D surface readback into guest RAM. Returns `false` if
    /// the queue is full.
    pub fn land_linear(&self, item: LinearLand) -> bool {
        self.land_linear_opts(item, false, 0, 0)
    }

    /// Queues a linear 2D surface readback with hot-edge-page preservation
    /// options (`keep_hot`, `need_pa`, `need_len`).
    pub fn land_linear_opts(
        &self,
        item: LinearLand,
        keep_hot: bool,
        need_pa: u32,
        need_len: u32,
    ) -> bool {
        let src_len = u64::from(item.width)
            .saturating_mul(u64::from(item.height))
            .saturating_mul(u64::from(item.bpp));
        self.push_landing(LandItem {
            value: item.value,
            src_offset: item.src_offset,
            src_len,
            kind: LandKind::Linear {
                guest_addr: item.guest_addr,
                width: item.width,
                height: item.height,
                bpp: item.bpp,
                pitch: item.pitch,
            },
            keep_hot,
            need_pa,
            need_len,
        })
    }

    /// Queues a swizzled 2D surface readback into guest RAM. Returns `false` if
    /// the queue is full.
    pub fn land_swizzled(&self, item: SwizzledLand) -> bool {
        self.land_swizzled_opts(item, false, 0, 0)
    }

    /// Queues a swizzled 2D surface readback with hot-edge-page preservation
    /// options (`keep_hot`, `need_pa`, `need_len`).
    pub fn land_swizzled_opts(
        &self,
        item: SwizzledLand,
        keep_hot: bool,
        need_pa: u32,
        need_len: u32,
    ) -> bool {
        let src_len = u64::from(item.width)
            .saturating_mul(u64::from(item.height))
            .saturating_mul(u64::from(item.bpp));
        self.push_landing(LandItem {
            value: item.value,
            src_offset: item.src_offset,
            src_len,
            kind: LandKind::Swizzled {
                guest_addr: item.guest_addr,
                width: item.width,
                height: item.height,
                bpp: item.bpp,
            },
            keep_hot,
            need_pa,
            need_len,
        })
    }

    /// Queues a raw byte readback into guest RAM. Returns `false` if the queue
    /// is full.
    pub fn land_copy(&self, value: u64, src_offset: u64, guest_addr: u32, len: usize) -> bool {
        self.land_copy_opts(value, src_offset, guest_addr, len, false, 0, 0)
    }

    /// Queues a raw byte readback with hot-edge-page preservation options.
    #[expect(clippy::too_many_arguments, reason = "matches land_copy with keep_hot/need span")]
    pub fn land_copy_opts(
        &self,
        value: u64,
        src_offset: u64,
        guest_addr: u32,
        len: usize,
        keep_hot: bool,
        need_pa: u32,
        need_len: u32,
    ) -> bool {
        self.push_landing(LandItem {
            value,
            src_offset,
            src_len: len as u64,
            kind: LandKind::Copy { guest_addr, len },
            keep_hot,
            need_pa,
            need_len,
        })
    }

    /// Queues a completion marker with no guest-RAM copy. Returns `false` if
    /// the queue is full.
    pub fn land_note(&self, value: u64, tag: u32) -> bool {
        self.push_landing(LandItem {
            value,
            src_offset: 0,
            src_len: 0,
            kind: LandKind::Note { tag },
            keep_hot: false,
            need_pa: 0,
            need_len: 0,
        })
    }

    /// Queues a 2D guest-RAM-to-guest-RAM row copy to run once `item.value`
    /// completes. Returns `false` if the queue is full.
    pub fn land_guest_copy(&self, item: GuestCopyLand) -> bool {
        self.push_landing(LandItem {
            value: item.value,
            src_offset: 0,
            src_len: 0,
            kind: LandKind::GuestCopy {
                src_addr: item.src_addr,
                src_pitch: item.src_pitch,
                dst_addr: item.dst_addr,
                dst_pitch: item.dst_pitch,
                row: item.row,
                rows: item.rows,
            },
            keep_hot: false,
            need_pa: 0,
            need_len: 0,
        })
    }

    /// Drops any queued landing whose destination guest-RAM range overlaps
    /// `[pa, pa + len)` so freed memory is never overwritten by a late copy.
    pub fn land_freed(&self, pa: u32, len: u32) {
        if len == 0 {
            return;
        }
        let f_lo = u64::from(pa);
        let f_hi = f_lo.saturating_add(u64::from(len));
        if let Ok(mut q) = self.landings.lock() {
            q.retain(|item| {
                let Some((d_lo, d_len)) = landing_dst_range(&item.kind) else {
                    return true;
                };
                let d_hi = d_lo.saturating_add(d_len);
                d_hi <= f_lo || f_hi <= d_lo
            });
        }
    }

    /// Drains all queued readbacks whose timeline value is `<= self.completed()`,
    /// copying completed data from `landing_buf` (or `landing_slice` for
    /// CPU-only tests) into `guest_ram`, and returns every completed entry.
    pub fn poll_landings(
        &self,
        landing_buf: Option<&MappedBuffer>,
        landing_slice: Option<&[u8]>,
        guest_ram: &mut [u8],
    ) -> Vec<LandDone> {
        let done_val = self.completed();
        let mut ready = Vec::new();
        if let Ok(mut q) = self.landings.lock() {
            let mut kept = VecDeque::with_capacity(q.len());
            while let Some(item) = q.pop_front() {
                if item.value <= done_val {
                    ready.push(item);
                } else {
                    kept.push_back(item);
                }
            }
            *q = kept;
        }

        let mut scratch = Vec::new();
        let mut out = Vec::with_capacity(ready.len());
        // Pass 1: apply data copies before completion notes.
        for item in &ready {
            if !matches!(item.kind, LandKind::Note { .. }) {
                let copied =
                    apply_landing(item, landing_buf, landing_slice, &mut scratch, guest_ram, None);
                out.push(LandDone {
                    value: item.value,
                    src_offset: item.src_offset,
                    src_len: item.src_len,
                    kind: item.kind,
                    copied,
                });
            }
        }
        // Pass 2: emit Note completions after all data for this timeline value landed.
        for item in &ready {
            if matches!(item.kind, LandKind::Note { .. }) {
                out.push(LandDone {
                    value: item.value,
                    src_offset: item.src_offset,
                    src_len: item.src_len,
                    kind: item.kind,
                    copied: true,
                });
            }
        }
        out
    }

    fn land(&self, value: u64) {
        let Some(hooks) = self.hooks.get() else {
            return;
        };
        let _apply_guard = self.land_apply_mu.lock().unwrap_or_else(|e| e.into_inner());
        let mut ready = Vec::new();
        {
            let mut q = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut kept = VecDeque::with_capacity(q.len());
            while let Some(item) = q.pop_front() {
                if item.value <= value {
                    ready.push(item);
                } else {
                    kept.push_back(item);
                }
            }
            *q = kept;
            self.landed.fetch_max(value, Ordering::AcqRel);
        }
        if ready.is_empty() {
            return;
        }
        let mut scratch = Vec::new();
        // Pass 1: data landings before completion notes.
        for item in &ready {
            if !matches!(item.kind, LandKind::Note { .. }) {
                apply_one_with_hooks(item, hooks, &mut scratch);
            }
        }
        // Pass 2: completion notes after data landings finish.
        for item in &ready {
            if matches!(item.kind, LandKind::Note { .. }) {
                apply_one_with_hooks(item, hooks, &mut scratch);
            }
        }
    }

    /// Destroys the Vulkan timeline semaphore owned by this timeline.
    ///
    /// # Safety
    ///
    /// No in-flight GPU submission may still signal or wait on this timeline
    /// semaphore.
    pub unsafe fn destroy(&self, dev: &VkDevice) {
        if self.sem != vk::Semaphore::null() {
            // SAFETY: Caller guarantees no pending GPU submissions reference
            // `self.sem`.
            unsafe {
                dev.device().destroy_semaphore(self.sem, None);
            }
        }
        if let Ok(mut q) = self.fences.lock() {
            q.clear();
        }
        if let Ok(mut q) = self.landings.lock() {
            q.clear();
        }
    }

    fn push_landing(&self, item: LandItem) -> bool {
        let already_landed = {
            let mut q = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            if self.hooks.get().is_some() && item.value <= self.landed.load(Ordering::Acquire) {
                true
            } else {
                if q.len() >= LAND_MAX {
                    return false;
                }
                q.push_back(item);
                false
            }
        };
        if already_landed && let Some(hooks) = self.hooks.get() {
            let _apply_guard = self.land_apply_mu.lock().unwrap_or_else(|e| e.into_inner());
            let mut scratch = Vec::new();
            apply_one_with_hooks(&item, hooks, &mut scratch);
        }
        true
    }

    fn wait_fences(&self, dev: &VkDevice, value: u64, timeout_ns: u64) -> Result<bool, vk::Result> {
        let deadline = Instant::now()
            .checked_add(Duration::from_nanos(timeout_ns))
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));

        loop {
            let next = if let Ok(q) = self.fences.lock() { q.front().copied() } else { None };
            let Some((fval, fence)) = next else {
                return Ok(self.completed() >= value);
            };
            if self.completed() >= value {
                return Ok(true);
            }
            if fence != vk::Fence::null() {
                let rem_ns =
                    u64::try_from(deadline.saturating_duration_since(Instant::now()).as_nanos())
                        .unwrap_or(u64::MAX);
                // SAFETY: Caller keeps registered fences alive until complete.
                match unsafe { dev.device().wait_for_fences(&[fence], true, rem_ns) } {
                    Ok(()) => {}
                    Err(vk::Result::TIMEOUT) => return Ok(false),
                    Err(e) => {
                        let _ = dev.vk_check(e, "wait_for_fences");
                        return Err(e);
                    }
                }
            }
            if let Ok(mut q) = self.fences.lock()
                && q.front().is_some_and(|&(v, _)| v == fval)
            {
                q.pop_front();
            }
            self.publish(fval);
            if self.completed() >= value {
                return Ok(true);
            }
        }
    }

    fn poll_sem_counter(
        &self,
        dev: &VkDevice,
        value: u64,
        timeout_ns: u64,
    ) -> Result<bool, vk::Result> {
        let deadline = Instant::now()
            .checked_add(Duration::from_nanos(timeout_ns))
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
        let mut sleep_us = 100u64;
        loop {
            let cur = get_sem_counter(dev, self.sem)?;
            self.publish(cur);
            if cur >= value || self.is_lost() || dev.is_lost() {
                return Ok(true);
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            let rem = deadline.saturating_duration_since(now);
            std::thread::sleep(rem.min(Duration::from_micros(sleep_us)));
            sleep_us = (sleep_us * 2).min(2000);
        }
    }
}

fn get_sem_counter(dev: &VkDevice, sem: vk::Semaphore) -> Result<u64, vk::Result> {
    let res = if dev.caps().vk13 {
        // SAFETY: `sem` is a valid timeline semaphore on `dev`.
        unsafe { dev.device().get_semaphore_counter_value(sem) }
    } else if let Some(khr) = dev.khr_timeline_semaphore() {
        // SAFETY: `VK_KHR_timeline_semaphore` enabled on `dev`.
        unsafe { khr.get_semaphore_counter_value(sem) }
    } else {
        // SAFETY: Core 1.2 timeline semaphore query.
        unsafe { dev.device().get_semaphore_counter_value(sem) }
    };
    if let Err(e) = res {
        let _ = dev.vk_check(e, "get_semaphore_counter_value");
    }
    res
}

fn read_source_bytes<'a>(
    item: &LandItem,
    landing_buf: Option<&MappedBuffer>,
    landing_slice: Option<&'a [u8]>,
    scratch: &'a mut Vec<u8>,
) -> Option<&'a [u8]> {
    let offset = usize::try_from(item.src_offset).ok()?;
    let len = usize::try_from(item.src_len).ok()?;
    if let Some(buf) = landing_buf {
        if item.src_offset.checked_add(item.src_len)? > buf.size() {
            return None;
        }
        buf.invalidate(item.src_offset, item.src_len);
        scratch.resize(len, 0);
        // SAFETY: `item.value <= completed`, so GPU writes to this landing
        // range have completed and non-coherent caches were invalidated above.
        unsafe {
            buf.read_bytes(offset, scratch);
        }
        return Some(scratch.as_slice());
    }
    let slice = landing_slice?;
    let end = offset.checked_add(len)?;
    slice.get(offset..end)
}

fn apply_landing(
    item: &LandItem,
    landing_buf: Option<&MappedBuffer>,
    landing_slice: Option<&[u8]>,
    scratch: &mut Vec<u8>,
    guest_ram: &mut [u8],
    page_hot: Option<&(dyn Fn(u32) -> bool + Send + Sync)>,
) -> bool {
    let hot_pieces = |pa: u32, total_len: u32| -> Option<([LandPiece; 3], usize)> {
        if !item.keep_hot {
            return None;
        }
        let pred = page_hot?;
        let (head, tail) = land_hot_edges(pa, total_len, pred);
        if head == 0 && tail == 0 {
            return None;
        }
        Some(land_pieces(pa, total_len, head, tail, item.need_pa, item.need_len))
    };

    match item.kind {
        LandKind::Note { .. } => true,
        LandKind::Copy { guest_addr, len } => {
            let Some(src) = read_source_bytes(item, landing_buf, landing_slice, scratch) else {
                return false;
            };
            let dst_off = guest_addr as usize;
            let Some(dst) = guest_ram.get_mut(dst_off..dst_off.saturating_add(len)) else {
                return false;
            };
            if src.len() < len {
                return false;
            }
            if let Some((pieces, n)) = hot_pieces(guest_addr, len as u32) {
                land_copy_pieces(dst, &src[..len], 0, len, &pieces[..n]);
            } else {
                dst.copy_from_slice(&src[..len]);
            }
            true
        }
        LandKind::Linear { guest_addr, width, height, bpp, pitch } => {
            let Some(src) = read_source_bytes(item, landing_buf, landing_slice, scratch) else {
                return false;
            };
            let row_bytes = (width as usize).saturating_mul(bpp as usize);
            let dst_pitch = (pitch as usize).max(row_bytes);
            let base = guest_addr as usize;
            let total_len = if height == 0 {
                0usize
            } else {
                dst_pitch.saturating_mul(height as usize - 1).saturating_add(row_bytes)
            };
            let hp = hot_pieces(guest_addr, total_len as u32);
            for y in 0..height as usize {
                let src_off = y.saturating_mul(row_bytes);
                let rel_off = y.saturating_mul(dst_pitch);
                let dst_off = base.saturating_add(rel_off);
                let Some(srow) = src.get(src_off..src_off.saturating_add(row_bytes)) else {
                    return false;
                };
                let Some(drow) = guest_ram.get_mut(dst_off..dst_off.saturating_add(row_bytes))
                else {
                    return false;
                };
                if let Some((ref pieces, n)) = hp {
                    for p in &pieces[..n] {
                        let p_lo = p.off as usize;
                        let p_hi = p_lo.saturating_add(p.len as usize);
                        let lo = rel_off.max(p_lo);
                        let hi = rel_off.saturating_add(row_bytes).min(p_hi);
                        if lo < hi {
                            let r_lo = lo - rel_off;
                            let r_hi = hi - rel_off;
                            drow[r_lo..r_hi].copy_from_slice(&srow[r_lo..r_hi]);
                        }
                    }
                } else {
                    drow.copy_from_slice(srow);
                }
            }
            true
        }
        LandKind::Swizzled { guest_addr, width, height, bpp } => {
            let Some(src) = read_source_bytes(item, landing_buf, landing_slice, scratch) else {
                return false;
            };
            let row_pitch = width.saturating_mul(bpp);
            let total_bytes = (row_pitch as usize).saturating_mul(height as usize);
            let base = guest_addr as usize;
            let Some(dst) = guest_ram.get_mut(base..base.saturating_add(total_bytes)) else {
                return false;
            };
            if let Some((pieces, n)) = hot_pieces(guest_addr, total_bytes as u32) {
                let mut tmp = vec![0u8; total_bytes];
                swizzle_rect(src, row_pitch, None, &mut tmp, (width, height), (0, 0), bpp);
                land_copy_pieces(dst, &tmp, 0, total_bytes, &pieces[..n]);
            } else {
                swizzle_rect(src, row_pitch, None, dst, (width, height), (0, 0), bpp);
            }
            true
        }
        LandKind::GuestCopy { src_addr, src_pitch, dst_addr, dst_pitch, row, rows } => {
            let row_len = row as usize;
            if row_len == 0 || rows == 0 {
                return true;
            }
            scratch.resize(row_len, 0);
            let mut s = i64::from(src_addr);
            let mut d = i64::from(dst_addr);
            for _ in 0..rows {
                let (Ok(so), Ok(doff)) = (usize::try_from(s), usize::try_from(d)) else {
                    return false;
                };
                let Some(srow) = guest_ram.get(so..so.saturating_add(row_len)) else {
                    return false;
                };
                scratch.copy_from_slice(srow);
                let Some(drow) = guest_ram.get_mut(doff..doff.saturating_add(row_len)) else {
                    return false;
                };
                drow.copy_from_slice(scratch);
                s = s.saturating_add(i64::from(src_pitch));
                d = d.saturating_add(i64::from(dst_pitch));
            }
            true
        }
    }
}

fn apply_one_with_hooks(item: &LandItem, hooks: &TimelineLandHooks, scratch: &mut Vec<u8>) {
    if let LandKind::Note { tag } = item.kind {
        if let Some(ref cb) = hooks.on_land_note {
            cb(tag, true);
        }
        return;
    }
    let guest_size = hooks.guest_ram.size().min(u64::from(u32::MAX)) as u32;
    let copied = if guest_size > 0
        && let Some(guest_ptr) = hooks.guest_ram.ptr(0, guest_size)
    {
        // SAFETY: `hooks.guest_ram` backs guest physical RAM for the lifetime
        // of the timeline and its watcher thread.
        let guest_slice = unsafe { std::slice::from_raw_parts_mut(guest_ptr, guest_size as usize) };
        apply_landing(
            item,
            hooks.land_buf.as_deref(),
            None,
            scratch,
            guest_slice,
            hooks.on_page_hot.as_deref(),
        )
    } else {
        false
    };
    if !copied {
        return;
    }
    match item.kind {
        LandKind::Swizzled { guest_addr, width, height, bpp } => {
            if let Some(ref cb) = hooks.on_land_swizzled {
                let len = width.saturating_mul(height).saturating_mul(bpp);
                if len > 0 {
                    cb(guest_addr, len);
                }
            }
        }
        LandKind::GuestCopy { .. } => {
            if let Some(ref cb) = hooks.on_land_guest_copy
                && let Some((lo, span)) = landing_dst_range(&item.kind)
                && span > 0
            {
                cb(lo as u32, span.min(u64::from(u32::MAX)) as u32);
            }
        }
        _ => {}
    }
}

fn landing_dst_range(kind: &LandKind) -> Option<(u64, u64)> {
    match *kind {
        LandKind::Note { .. } => None,
        LandKind::Copy { guest_addr, len } => Some((u64::from(guest_addr), len as u64)),
        LandKind::Linear { guest_addr, width, height, bpp, pitch } => {
            let row = u64::from(width).saturating_mul(u64::from(bpp));
            let stride = u64::from(pitch).max(row);
            let len = if height == 0 {
                0
            } else {
                stride.saturating_mul(u64::from(height - 1)).saturating_add(row)
            };
            Some((u64::from(guest_addr), len))
        }
        LandKind::Swizzled { guest_addr, width, height, bpp } => {
            let len =
                u64::from(width).saturating_mul(u64::from(height)).saturating_mul(u64::from(bpp));
            Some((u64::from(guest_addr), len))
        }
        LandKind::GuestCopy { dst_addr, dst_pitch, row, rows, .. } => {
            if rows == 0 || row == 0 {
                return None;
            }
            let stride = u64::from(dst_pitch.unsigned_abs()).max(u64::from(row));
            let span = stride.saturating_mul(u64::from(rows - 1)).saturating_add(u64::from(row));
            let lo = if dst_pitch < 0 {
                u64::from(dst_addr).saturating_sub(stride.saturating_mul(u64::from(rows - 1)))
            } else {
                u64::from(dst_addr)
            };
            Some((lo, span))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tex::unswizzle_rect;

    #[test]
    fn timeline_progression_gap_and_landings_roundtrip() {
        let tl = Timeline::new_fence_fallback();
        assert!(tl.is_fence_fallback());
        assert_eq!(tl.semaphore(), vk::Semaphore::null());
        assert_eq!(tl.land_room(), LAND_MAX);

        let v1 = tl.next_value();
        let v2 = tl.next_value();
        let v3 = tl.next_value();
        assert_eq!((v1, v2, v3), (1, 2, 3));
        tl.note_submitted(v3);
        assert_eq!(tl.submitted(), 3);

        tl.request_gap();
        assert!(tl.take_gap());
        assert!(!tl.take_gap());

        // Prepare landing bytes:
        // [0..16): 2x2 RGBA8 linear (row_bytes=8, pitch=16)
        // [16..80): 4x4 RGBA8 to swizzle
        // [80..84): raw copy
        let mut landing = vec![0u8; 96];
        for (i, b) in landing[0..16].iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(1);
        }
        for (i, b) in landing[16..80].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3);
        }
        landing[80..84].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

        assert!(tl.land_linear(LinearLand {
            value: v1,
            src_offset: 0,
            guest_addr: 0,
            width: 2,
            height: 2,
            bpp: 4,
            pitch: 16,
        }));
        assert!(tl.land_swizzled(SwizzledLand {
            value: v2,
            src_offset: 16,
            guest_addr: 64,
            width: 4,
            height: 4,
            bpp: 4,
        }));
        assert!(tl.land_copy(v3, 80, 128, 4));
        assert!(tl.land_note(v3, 99));
        assert_eq!(tl.land_oldest(), Some(1));

        let mut guest_ram = vec![0u8; 256];

        // Only v1 completed -> only linear landing drains.
        tl.publish(v1);
        let done1 = tl.poll_landings(None, Some(&landing), &mut guest_ram);
        assert_eq!(done1.len(), 1);
        assert!(done1[0].copied);
        assert_eq!(&guest_ram[0..8], &landing[0..8]);
        assert_eq!(&guest_ram[16..24], &landing[8..16]);
        assert_eq!(tl.land_oldest(), Some(2));

        // Complete through v3 -> swizzled, copy, and note drain.
        tl.publish(v3);
        assert!(tl.wait(None, v3, 1_000_000).unwrap());
        let done2 = tl.poll_landings(None, Some(&landing), &mut guest_ram);
        assert_eq!(done2.len(), 3);
        assert!(done2.iter().all(|d| d.copied));
        assert_eq!(&guest_ram[128..132], &[0xDE, 0xAD, 0xBE, 0xEF]);

        // Unswizzling guest_ram[64..128] recovers landing[16..80].
        let mut recovered = vec![0u8; 64];
        unswizzle_rect(&guest_ram[64..128], (4, 4), None, &mut recovered, 16, (0, 0), 4);
        assert_eq!(&recovered[..], &landing[16..80]);
        assert_eq!(tl.land_room(), LAND_MAX);
    }

    #[test]
    fn timeline_hooks_drain_data_before_notes_and_apply_late_items() {
        let mut ram = vec![0u8; 128];
        ram[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // SAFETY: `ram` outlives `tl` and its hooks in this test.
        let guest_ram = unsafe { GuestMem::new(ram.as_mut_ptr(), ram.len(), 0) };

        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_note = Arc::clone(&events);
        let ev_swz = Arc::clone(&events);
        let ev_copy = Arc::clone(&events);
        let ev_done = Arc::clone(&events);

        let tl = Timeline::new_fence_fallback();
        tl.install_hooks(TimelineLandHooks {
            land_buf: None,
            guest_ram,
            on_land_note: Some(Arc::new(move |tag, copied| {
                ev_note.lock().unwrap().push(format!("note:{tag}:{copied}"));
            })),
            on_land_swizzled: Some(Arc::new(move |pa, len| {
                ev_swz.lock().unwrap().push(format!("swz:{pa}:{len}"));
            })),
            on_land_guest_copy: Some(Arc::new(move |pa, len| {
                ev_copy.lock().unwrap().push(format!("gcopy:{pa}:{len}"));
            })),
            on_page_hot: None,
            on_complete: Some(Arc::new(move |v| {
                ev_done.lock().unwrap().push(format!("complete:{v}"));
            })),
        });

        let v1 = tl.next_value();
        // Queue Note BEFORE GuestCopy at the same value; Pass 1 must still run
        // GuestCopy before Pass 2 emits Note, and both before on_complete.
        assert!(tl.land_note(v1, 7));
        assert!(tl.land_guest_copy(GuestCopyLand {
            value: v1,
            src_addr: 0,
            src_pitch: 4,
            dst_addr: 32,
            dst_pitch: 4,
            row: 4,
            rows: 2,
        }));

        tl.publish(v1);
        assert_eq!(&ram[32..40], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(*events.lock().unwrap(), vec!["gcopy:32:8", "note:7:true", "complete:1"]);

        // Late-queued landing with value <= landed executes immediately.
        assert!(tl.land_guest_copy(GuestCopyLand {
            value: v1,
            src_addr: 0,
            src_pitch: 4,
            dst_addr: 64,
            dst_pitch: 4,
            row: 4,
            rows: 2,
        }));
        assert_eq!(&ram[64..72], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(tl.land_room(), LAND_MAX);
    }

    #[test]
    fn land_pieces_and_hot_edge_linear_landing_preserve_guest_bytes() {
        // Range [0x0F00, 0x3100) (len 0x2200): head hot page = 0x100 bytes,
        // tail hot page = 0x100 bytes. Without a `need` subrange, only the
        // middle [0x100, 0x2100) lands.
        let (pieces, n) = land_pieces(0x0F00, 0x2200, 0x100, 0x100, 0, 0);
        assert_eq!(n, 1);
        assert_eq!(pieces[0], LandPiece { off: 0x100, len: 0x2000 });

        // With a `need` subrange overlapping the head hot edge [0x0F80, 0x1080),
        // [0x80, 0x100) coalesces with the middle [0x100, 0x2100).
        let (pieces2, n2) = land_pieces(0x0F00, 0x2200, 0x100, 0x100, 0x0F80, 0x100);
        assert_eq!(n2, 1);
        assert_eq!(pieces2[0], LandPiece { off: 0x80, len: 0x2080 });

        // End-to-end linear landing through TimelineLandHooks with page 0 hot:
        // range starts at 0x0FC0 (64 bytes on hot page 0, 64 bytes on cold page 1).
        let mut ram = vec![0xAAu8; 0x2000];
        let mut src = vec![0x55u8; 128];
        src[0..64].fill(0x11);
        src[64..128].fill(0x22);
        // SAFETY: `ram` outlives `tl` in this test.
        let guest_ram = unsafe { GuestMem::new(ram.as_mut_ptr(), ram.len(), 0) };

        let tl = Timeline::new_fence_fallback();
        let v1 = tl.next_value();
        assert!(tl.land_linear_opts(
            LinearLand {
                value: v1,
                src_offset: 0,
                guest_addr: 0x0FC0,
                width: 16,
                height: 2,
                bpp: 4,
                pitch: 64,
            },
            true,
            0x0FE0,
            0x20,
        ));
        let item = {
            let mut q = tl.landings.lock().unwrap();
            q.pop_front().unwrap()
        };
        let mut scratch = Vec::new();
        let hot_cb = |pa: u32| (pa & !4095) == 0;
        let _ = guest_ram;
        assert!(apply_landing(&item, None, Some(&src), &mut scratch, &mut ram, Some(&hot_cb)));
        // Bytes [0x0FC0..0x0FE0) on hot page 0 outside `need` stay untouched (0xAA).
        assert!(ram[0x0FC0..0x0FE0].iter().all(|&b| b == 0xAA));
        // Bytes [0x0FE0..0x1000) on hot page 0 inside `need` receive row 0 (0x11).
        assert!(ram[0x0FE0..0x1000].iter().all(|&b| b == 0x11));
        // Bytes [0x1000..0x1040) on cold page 1 receive row 1 (0x22).
        assert!(ram[0x1000..0x1040].iter().all(|&b| b == 0x22));
    }
}

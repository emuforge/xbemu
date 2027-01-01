//! Quad-buffered display image ring and front-frame publication state machine.
//!
//! Manages up to [`DISP_SLOTS`] swap images rendered by the GPU backend and
//! consumed asynchronously by the presentation frontend or cross-API sharing
//! layer. Supports paced vs immediate (`present_late`) promotion, oldest-frame
//! dropping under backpressure, consumer pinning (`acquire_front` /
//! `release_front`), gamma ramp sequence tracking, and lock-free front-frame
//! notifications.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ash::vk;

use crate::vk::dev::VkDevice;
use crate::vk::retire::{RetireQueue, RetiredResource};

/// Number of display ring slots.
pub const DISP_SLOTS: usize = 4;

/// Maximum wait time before forcing write-slot reclamation when the consumer is
/// stalled (milliseconds).
pub const DISP_WAIT_MS: u64 = 300;

/// Age threshold (nanoseconds) after which an older unshown ready slot is
/// dropped to make room for a newer frame.
pub const DISP_DROP_NS: u64 = 100_000_000;

/// Callback invoked whenever a new front frame is published, an in-flight front
/// frame completes on the GPU, or the gamma ramp changes.
///
/// Always invoked with no [`DisplayRing`] mutex held so listeners may call
/// [`DisplayRing::acquire_front`] directly.
pub type NotifyFrontFn = Arc<dyn Fn() + Send + Sync>;

/// Lifecycle state of a single slot in [`DisplayRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DispSlotState {
    /// Available for the renderer to acquire and render into.
    #[default]
    Free,
    /// Currently being recorded or executing on the GPU.
    Pending,
    /// GPU work finished; waiting for promotion to front.
    Ready,
    /// Current front image visible to the display consumer.
    Front,
}

/// Snapshot of a pinned front frame returned by [`DisplayRing::acquire_front`].
#[derive(Clone, Copy, Debug)]
pub struct DispFrame {
    /// Slot index to pass back to [`DisplayRing::release_front`].
    pub slot: usize,
    /// Display `VkImage` handle.
    pub image: vk::Image,
    /// Display `VkImageView` handle.
    pub view: vk::ImageView,
    /// Backing `VkDeviceMemory` handle (exportable when `can_export_fd`).
    pub memory: vk::DeviceMemory,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Timeline value signaled when GPU rendering into this slot completes.
    pub value: u64,
    /// `true` when GPU rendering into this slot has already completed.
    pub ready: bool,
    /// Monotonic front-frame generation counter.
    pub generation: u64,
    /// Guest swap identifier.
    pub swap_id: u32,
    /// Earliest host timestamp (nanoseconds) at which this frame is due.
    pub due_ns: u64,
    /// Active gamma ramp sequence number at acquire time.
    pub gamma_seq: u32,
    /// `true` when a non-identity gamma ramp is active.
    pub has_gamma: bool,
}

/// Writable slot returned by [`DisplayRing::acquire_write_slot`].
#[derive(Clone, Copy, Debug)]
pub struct DispSlotInfo {
    /// Acquired slot index in `0..DISP_SLOTS`.
    pub slot: usize,
    /// Target `VkImage` handle.
    pub image: vk::Image,
    /// Target `VkImageView` handle.
    pub view: vk::ImageView,
    /// Backing `VkDeviceMemory` handle.
    pub memory: vk::DeviceMemory,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Timeline value of the previous GPU work that used this slot (`0` if none).
    pub prev_value: u64,
}

/// Telemetry counters for [`DisplayRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispStats {
    /// Total frames published to front.
    pub swaps: u64,
    /// Total ready frames superseded/dropped before display.
    pub drops: u64,
    /// Number of times [`DisplayRing::acquire_write_slot`] had to wait.
    pub waits: u64,
    /// Total nanoseconds spent waiting for a free write slot.
    pub wait_ns: u64,
    /// Latest front-frame generation counter.
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct DispSlot {
    state: DispSlotState,
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    width: u32,
    height: u32,
    value: u64,
    ready: bool,
    generation: u64,
    swap_id: u32,
    pa: u32,
    due_ns: u64,
    queued_ns: u64,
    held: u32,
}

#[derive(Default)]
struct DispInner {
    slots: [DispSlot; DISP_SLOTS],
    front: Option<usize>,
    next_gen: u64,
    resize_gen: u64,
    want: u32,
    want_due: u64,
    stats: DispStats,
}

struct GammaState {
    seq: u32,
    active: bool,
    lut: [[u8; 3]; 256],
}

impl Default for GammaState {
    fn default() -> Self {
        let mut lut = [[0u8; 3]; 256];
        for (i, entry) in lut.iter_mut().enumerate() {
            let v = i as u8;
            *entry = [v, v, v];
        }
        Self { seq: 0, active: false, lut }
    }
}

/// Thread-safe quad-buffered display image ring.
pub struct DisplayRing {
    inner: Mutex<DispInner>,
    cv: Condvar,
    use_lock: Mutex<()>,
    gamma: Mutex<GammaState>,
    notify_front: Mutex<Option<NotifyFrontFn>>,
    present_late: AtomicBool,
    gamma_by_consumer: AtomicBool,
}

impl Default for DisplayRing {
    fn default() -> Self {
        Self::new()
    }
}

impl DisplayRing {
    /// Creates an empty display ring with no allocated images yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(DispInner::default()),
            cv: Condvar::new(),
            use_lock: Mutex::new(()),
            gamma: Mutex::new(GammaState::default()),
            notify_front: Mutex::new(None),
            present_late: AtomicBool::new(false),
            gamma_by_consumer: AtomicBool::new(false),
        }
    }

    /// Enables or disables immediate ("present late") promotion where a
    /// submitted slot becomes front before its GPU timeline value completes.
    pub fn set_present_late(&self, enabled: bool) {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        self.present_late.store(enabled, Ordering::Release);
        inner.want = 0;
        inner.want_due = 0;
    }

    /// Returns whether immediate ("present late") promotion is enabled.
    #[must_use]
    pub fn present_late(&self) -> bool {
        self.present_late.load(Ordering::Acquire)
    }

    /// Records whether the consumer applies the gamma ramp itself (avoiding a
    /// redundant GPU gamma pass in the backend).
    pub fn set_gamma_by_consumer(&self, enabled: bool) {
        self.gamma_by_consumer.store(enabled, Ordering::Release);
    }

    /// Returns whether the consumer applies the gamma ramp itself.
    #[must_use]
    pub fn gamma_by_consumer(&self) -> bool {
        self.gamma_by_consumer.load(Ordering::Acquire)
    }

    /// Installs or clears the callback invoked whenever front-frame state
    /// changes.
    pub fn set_notify_front(&self, cb: Option<NotifyFrontFn>) {
        if let Ok(mut slot) = self.notify_front.lock() {
            *slot = cb;
        }
    }

    /// Returns the display resize generation counter, which increments only
    /// when display slot images are allocated or resized (not on every swap).
    #[must_use]
    pub fn resize_gen(&self) -> u64 {
        self.inner.lock().map_or(0, |g| g.resize_gen)
    }

    /// Requests presentation of the swap identified by `swap_id` immediately.
    pub fn present(&self, swap_id: u32) {
        self.present_at(swap_id, 0);
    }

    /// Requests presentation of the swap identified by `swap_id` at host
    /// monotonic timestamp `due_ns` (or `0` for immediate).
    pub fn present_at(&self, swap_id: u32, due_ns: u64) {
        if swap_id == 0 {
            return;
        }
        let late = self.present_late.load(Ordering::Acquire);
        let notify = {
            let mut inner = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let found = (0..DISP_SLOTS).find(|&i| {
                let s = &inner.slots[i];
                s.state != DispSlotState::Free && s.swap_id == swap_id
            });
            if let Some(chosen) = found {
                inner.slots[chosen].due_ns = due_ns;
                let ready = inner.slots[chosen].ready;
                to_front_locked(&mut inner, chosen, swap_id, ready);
                self.cv.notify_all();
                true
            } else {
                if late && swap_id > inner.want {
                    inner.want = swap_id;
                    inner.want_due = due_ns;
                }
                self.cv.notify_all();
                false
            }
        };
        if notify {
            self.fire_notify_front();
        }
    }

    /// Updates the stored 256-entry RGB gamma LUT, bumps the gamma sequence
    /// number, and notifies the front-frame listener outside any lock.
    pub fn set_gamma(&self, lut: &[[u8; 3]; 256], active: bool) {
        let changed = if let Ok(mut g) = self.gamma.lock() {
            let diff = g.active != active || g.lut != *lut;
            if diff {
                g.lut = *lut;
                g.active = active;
                g.seq = g.seq.wrapping_add(1);
            }
            diff
        } else {
            false
        };
        if changed {
            self.fire_notify_front();
        }
    }

    /// Returns a snapshot of `(gamma_seq, active, lut)`.
    #[must_use]
    pub fn gamma_snapshot(&self) -> (u32, bool, [[u8; 3]; 256]) {
        self.gamma.lock().map_or_else(
            |_| {
                let d = GammaState::default();
                (d.seq, d.active, d.lut)
            },
            |g| (g.seq, g.active, g.lut),
        )
    }

    /// Locks consumer image usage against resize or teardown.
    pub fn lock_use(&self) -> MutexGuard<'_, ()> {
        match self.use_lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    /// Acquires a writable display slot for `(width, height)`, allocating or
    /// resizing its backing `VkImage` when `dev` is `Some`.
    ///
    /// If all slots are busy, waits up to [`DISP_WAIT_MS`] on the ring condvar
    /// and reclaims the oldest unheld ready slot when necessary.
    pub fn acquire_write_slot(
        &self,
        dev: Option<&VkDevice>,
        width: u32,
        height: u32,
        now_ns: u64,
        retire: Option<&mut RetireQueue>,
    ) -> Result<DispSlotInfo, vk::Result> {
        self.acquire_write_slot_for(dev, width, height, 0, 0, now_ns, retire)
    }

    /// Acquires a writable display slot for a swap targeting guest memory `pa`
    /// with monotonic `swap_id`. When all slots are occupied, immediately drops
    /// an unheld waiting frame whose guest memory is overwritten by `pa` (or
    /// already superseded by a flip in `present_late` mode) instead of stalling
    /// the render thread.
    #[expect(clippy::too_many_arguments, reason = "display slot acquisition parameters")]
    pub fn acquire_write_slot_for(
        &self,
        dev: Option<&VkDevice>,
        width: u32,
        height: u32,
        swap_id: u32,
        pa: u32,
        now_ns: u64,
        retire: Option<&mut RetireQueue>,
    ) -> Result<DispSlotInfo, vk::Result> {
        let w = width.max(1);
        let h = height.max(1);
        let present_late = self.present_late.load(Ordering::Acquire);

        let (slot_idx, old_img, old_view, old_mem, old_w, old_h, prev_val) = {
            let mut inner = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let t0 = Instant::now();
            let mut waited = false;
            let deadline = t0 + Duration::from_millis(DISP_WAIT_MS);

            let idx = loop {
                let waited_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if let Some(i) = pick_free_or_reclaimable_slot(&mut inner, now_ns, waited_ns) {
                    break i;
                }
                // Drop a waiting slot whose guest memory is overwritten by this
                // frame (`pa`), or any waiting slot when `present_late` already
                // flipped past `swap_id`.
                let flipped = present_late && swap_id != 0 && swap_id <= inner.want;
                if (pa != 0 || flipped)
                    && let Some(i) = slot_waiting_locked(&inner, if flipped { 0 } else { pa })
                {
                    inner.stats.drops += 1;
                    break i;
                }
                waited = true;
                let now = Instant::now();
                if now >= deadline {
                    // Force-reclaim any unheld non-front slot (or slot 0 as last resort).
                    let forced = (0..DISP_SLOTS)
                        .find(|&i| inner.slots[i].held == 0 && inner.front != Some(i))
                        .or_else(|| (0..DISP_SLOTS).find(|&i| inner.slots[i].held == 0))
                        .unwrap_or(0);
                    if matches!(
                        inner.slots[forced].state,
                        DispSlotState::Pending | DispSlotState::Ready
                    ) {
                        inner.stats.drops += 1;
                    }
                    if inner.front == Some(forced) {
                        inner.front = None;
                    }
                    break forced;
                }
                let rem = deadline.saturating_duration_since(now).min(Duration::from_millis(50));
                let (guard, _) = match self.cv.wait_timeout(inner, rem) {
                    Ok(res) => res,
                    Err(p) => p.into_inner(),
                };
                inner = guard;
            };

            if waited {
                inner.stats.waits += 1;
                inner.stats.wait_ns = inner
                    .stats
                    .wait_ns
                    .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }

            let s = &mut inner.slots[idx];
            s.state = DispSlotState::Pending;
            s.ready = false;
            s.swap_id = swap_id;
            s.pa = pa;
            s.queued_ns = now_ns;
            (idx, s.image, s.view, s.memory, s.width, s.height, s.value)
        };

        let need_alloc =
            old_w != w || old_h != h || (dev.is_some() && old_img == vk::Image::null());
        let (image, view, memory) = if need_alloc {
            if let Some(d) = dev {
                let _use_guard = self.lock_use();
                if old_view != vk::ImageView::null() || old_img != vk::Image::null() {
                    if let Some(rq) = retire {
                        rq.retire_after(
                            prev_val,
                            0,
                            RetiredResource::Image {
                                image: old_img,
                                view: old_view,
                                memory: old_mem,
                            },
                        );
                    } else {
                        // SAFETY: Caller omitted a retire queue, signaling that
                        // prior GPU use of this slot has already completed.
                        unsafe {
                            if old_view != vk::ImageView::null() {
                                d.device().destroy_image_view(old_view, None);
                            }
                            if old_img != vk::Image::null() {
                                d.device().destroy_image(old_img, None);
                            }
                            if old_mem != vk::DeviceMemory::null() {
                                d.device().free_memory(old_mem, None);
                            }
                        }
                    }
                }
                alloc_disp_image(d, w, h)?
            } else {
                (old_img, old_view, old_mem)
            }
        } else {
            (old_img, old_view, old_mem)
        };

        if let Ok(mut inner) = self.inner.lock() {
            let s = &mut inner.slots[slot_idx];
            s.image = image;
            s.view = view;
            s.memory = memory;
            s.width = w;
            s.height = h;
            if need_alloc {
                inner.resize_gen = inner.resize_gen.wrapping_add(1).max(1);
            }
        }

        Ok(DispSlotInfo {
            slot: slot_idx,
            image,
            view,
            memory,
            width: w,
            height: h,
            prev_value: prev_val,
        })
    }

    /// Records the GPU timeline `value`, guest `swap_id`, and presentation
    /// deadline `due_ns` for a previously acquired write slot.
    ///
    /// When [`Self::present_late`] is enabled, immediately promotes the slot to
    /// front (with `ready = false`) and invokes the front-frame callback
    /// outside the mutex.
    pub fn submit_write_slot(&self, slot: usize, value: u64, swap_id: u32, due_ns: u64) {
        if slot >= DISP_SLOTS {
            return;
        }
        let notify = {
            let mut inner = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            inner.slots[slot].value = value;
            inner.slots[slot].swap_id = swap_id;
            inner.slots[slot].due_ns = due_ns;
            let late = self.present_late.load(Ordering::Acquire);
            if late && swap_id != 0 && swap_id <= inner.want {
                inner.slots[slot].due_ns = if swap_id == inner.want { inner.want_due } else { 0 };
                to_front_locked(&mut inner, slot, swap_id, false);
                self.cv.notify_all();
                true
            } else {
                false
            }
        };
        if notify {
            self.fire_notify_front();
        }
    }

    /// Advances slot states when GPU timeline progress reaches `completed_val`
    /// at host time `now_ns`.
    ///
    /// Marks completed `Pending` slots `Ready`, marks an in-flight `Front` slot
    /// ready once its GPU timeline value lands, and (when ungated) promotes the
    /// newest due `Ready` slot to `Front`.
    pub fn on_complete(&self, completed_val: u64, now_ns: u64) {
        let notify = {
            let mut inner = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let mut front_became_ready = false;
            for s in &mut inner.slots {
                if s.value > 0 && s.value <= completed_val {
                    if s.state == DispSlotState::Pending {
                        s.state = DispSlotState::Ready;
                        s.ready = true;
                    } else if s.state == DispSlotState::Front && !s.ready {
                        s.ready = true;
                        front_became_ready = true;
                    }
                }
            }

            let gated = self.present_late.load(Ordering::Acquire);
            let promoted =
                if gated { false } else { promote_newest_due_locked(&mut inner, now_ns) };
            if promoted || front_became_ready {
                self.cv.notify_all();
                true
            } else {
                false
            }
        };
        if notify {
            self.fire_notify_front();
        }
    }

    /// Immediately publishes `slot` as the front display image with `due_ns = 0`.
    pub fn publish_front(&self, slot: usize, value: u64, swap_id: u32, ready: bool) {
        self.publish_front_at(slot, value, swap_id, 0, ready);
    }

    /// Immediately publishes `slot` as the front display image with explicit
    /// `due_ns` timestamp and invokes the front-frame callback outside the lock.
    pub fn publish_front_at(
        &self,
        slot: usize,
        value: u64,
        swap_id: u32,
        due_ns: u64,
        ready: bool,
    ) {
        if slot >= DISP_SLOTS {
            return;
        }
        {
            let mut inner = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            inner.slots[slot].value = value;
            inner.slots[slot].swap_id = swap_id;
            inner.slots[slot].due_ns = due_ns;
            promote_to_front_locked(&mut inner, slot, ready);
            self.cv.notify_all();
        }
        self.fire_notify_front();
    }

    /// Pins and returns the current front display frame for reading or
    /// presentation.
    ///
    /// Callers MUST pair every `Some(frame)` return with
    /// [`Self::release_front`] using `frame.slot`.
    #[must_use]
    pub fn acquire_front(&self) -> Option<DispFrame> {
        let (gamma_seq, has_gamma) = self.gamma.lock().map_or((0, false), |g| (g.seq, g.active));

        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        let idx = inner.front?;
        let s = &mut inner.slots[idx];
        s.held = s.held.saturating_add(1);
        Some(DispFrame {
            slot: idx,
            image: s.image,
            view: s.view,
            memory: s.memory,
            width: s.width,
            height: s.height,
            value: s.value,
            ready: s.ready,
            generation: s.generation,
            swap_id: s.swap_id,
            due_ns: s.due_ns,
            gamma_seq,
            has_gamma,
        })
    }

    /// Releases a front-frame pin acquired via [`Self::acquire_front`].
    ///
    /// If the slot was superseded by a newer front frame while pinned, it
    /// returns to [`DispSlotState::Free`] once its hold count drops to zero.
    pub fn release_front(&self, slot: usize) {
        if slot >= DISP_SLOTS {
            return;
        }
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let is_front = inner.front == Some(slot);
        let s = &mut inner.slots[slot];
        s.held = s.held.saturating_sub(1);
        if s.held == 0 && !is_front && s.state == DispSlotState::Front {
            s.state = DispSlotState::Free;
            self.cv.notify_all();
        } else if s.held == 0 && s.state == DispSlotState::Free {
            self.cv.notify_all();
        }
    }

    /// Returns a snapshot of ring statistics.
    #[must_use]
    pub fn stats(&self) -> DispStats {
        match self.inner.lock() {
            Ok(g) => g.stats,
            Err(p) => p.into_inner().stats,
        }
    }

    /// Destroys all Vulkan images, views, and device memory owned by the ring
    /// and resets every slot to [`DispSlotState::Free`].
    ///
    /// # Safety
    ///
    /// No GPU work or display consumer may still reference any slot image.
    pub unsafe fn destroy(&self, dev: &VkDevice) {
        let _use_guard = self.lock_use();
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        for s in &mut inner.slots {
            // SAFETY: Caller guarantees device idle and no active consumers.
            unsafe {
                if s.view != vk::ImageView::null() {
                    dev.device().destroy_image_view(s.view, None);
                }
                if s.image != vk::Image::null() {
                    dev.device().destroy_image(s.image, None);
                }
                if s.memory != vk::DeviceMemory::null() {
                    dev.device().free_memory(s.memory, None);
                }
            }
            *s = DispSlot::default();
        }
        inner.front = None;
        self.cv.notify_all();
    }

    fn fire_notify_front(&self) {
        let cb = self.notify_front.lock().ok().and_then(|g| g.clone());
        if let Some(f) = cb {
            f();
        }
    }
}

fn pick_free_or_reclaimable_slot(
    inner: &mut DispInner,
    now_ns: u64,
    waited_ns: u64,
) -> Option<usize> {
    // 1. Prefer an unheld `Free` slot.
    if let Some(i) = (0..DISP_SLOTS)
        .find(|&i| inner.slots[i].state == DispSlotState::Free && inner.slots[i].held == 0)
    {
        return Some(i);
    }

    // 2. Only drop an unpresented slot after waiting DISP_DROP_NS (100 ms) so
    // triple-buffered titles waiting for their next flip never lose a queued frame.
    if waited_ns >= DISP_DROP_NS {
        let mut best: Option<usize> = None;
        for (i, s) in inner.slots.iter().enumerate() {
            if matches!(s.state, DispSlotState::Pending | DispSlotState::Ready)
                && s.held == 0
                && best.is_none_or(|b| {
                    (s.swap_id, s.value) < (inner.slots[b].swap_id, inner.slots[b].value)
                })
            {
                best = Some(i);
            }
        }
        if let Some(oldest) = best {
            inner.stats.drops += 1;
            return Some(oldest);
        }
    } else {
        // Also reclaim a stale unheld Ready slot whose queued timestamp aged past DISP_DROP_NS.
        let mut best: Option<usize> = None;
        for (i, s) in inner.slots.iter().enumerate() {
            if s.state == DispSlotState::Ready
                && s.held == 0
                && now_ns.saturating_sub(s.queued_ns) >= DISP_DROP_NS
                && best.is_none_or(|b| {
                    (s.value, s.queued_ns) < (inner.slots[b].value, inner.slots[b].queued_ns)
                })
            {
                best = Some(i);
            }
        }
        if let Some(oldest) = best {
            inner.stats.drops += 1;
            return Some(oldest);
        }
    }
    None
}

fn slot_waiting_locked(inner: &DispInner, pa: u32) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, s) in inner.slots.iter().enumerate() {
        if matches!(s.state, DispSlotState::Pending | DispSlotState::Ready)
            && s.held == 0
            && (pa == 0 || (s.pa == pa && inner.front != Some(i)))
            && best.is_none_or(|b| s.swap_id < inner.slots[b].swap_id)
        {
            best = Some(i);
        }
    }
    best
}

fn to_front_locked(inner: &mut DispInner, slot: usize, swap_id: u32, ready: bool) {
    for j in 0..DISP_SLOTS {
        if j == slot {
            continue;
        }
        let o = &mut inner.slots[j];
        let superseded = o.state == DispSlotState::Front
            || (o.state != DispSlotState::Free && swap_id != 0 && o.swap_id < swap_id);
        if superseded {
            if o.state != DispSlotState::Front {
                inner.stats.drops += 1;
            }
            o.state = DispSlotState::Free;
        }
    }
    inner.next_gen = inner.next_gen.wrapping_add(1).max(1);
    let generation = inner.next_gen;
    let s = &mut inner.slots[slot];
    s.state = DispSlotState::Front;
    s.ready = ready;
    s.generation = generation;
    inner.front = Some(slot);
    inner.stats.swaps += 1;
    inner.stats.generation = generation;
}

fn promote_to_front_locked(inner: &mut DispInner, slot: usize, ready: bool) {
    if let Some(prev) = inner.front
        && prev != slot
        && inner.slots[prev].held == 0
    {
        inner.slots[prev].state = DispSlotState::Free;
    }
    inner.next_gen = inner.next_gen.wrapping_add(1).max(1);
    let generation = inner.next_gen;
    let s = &mut inner.slots[slot];
    s.state = DispSlotState::Front;
    s.ready = ready;
    s.generation = generation;
    inner.front = Some(slot);
    inner.stats.swaps += 1;
    inner.stats.generation = generation;
}

fn promote_newest_due_locked(inner: &mut DispInner, now_ns: u64) -> bool {
    let front_val = inner.front.map_or(0, |f| inner.slots[f].value);
    let mut newest: Option<usize> = None;
    for i in 0..DISP_SLOTS {
        let s = &inner.slots[i];
        if s.state == DispSlotState::Ready && s.due_ns <= now_ns && s.value >= front_val {
            let take = match newest {
                None => true,
                Some(best) => s.value >= inner.slots[best].value,
            };
            if take {
                newest = Some(i);
            }
        }
    }
    let Some(chosen) = newest else {
        return false;
    };

    // Drop any older due ready slots that were superseded by `chosen`.
    let chosen_val = inner.slots[chosen].value;
    for i in 0..DISP_SLOTS {
        if i != chosen
            && inner.slots[i].state == DispSlotState::Ready
            && inner.slots[i].value <= chosen_val
            && inner.slots[i].held == 0
        {
            inner.slots[i].state = DispSlotState::Free;
            inner.stats.drops += 1;
        }
    }

    promote_to_front_locked(inner, chosen, true);
    true
}

fn alloc_disp_image(
    dev: &VkDevice,
    width: u32,
    height: u32,
) -> Result<(vk::Image, vk::ImageView, vk::DeviceMemory), vk::Result> {
    let format = vk::Format::B8G8R8A8_UNORM;
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED;

    let img_ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    // SAFETY: `img_ci` remains live across `create_image`.
    let image = unsafe { dev.device().create_image(&img_ci, None) }?;
    // SAFETY: `image` belongs to `dev`.
    let req = unsafe { dev.device().get_image_memory_requirements(image) };
    let mem_type = dev
        .find_mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|| dev.find_mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()));
    let Some(mem_type_index) = mem_type else {
        // SAFETY: Cleaning up unbound image.
        unsafe { dev.device().destroy_image(image, None) };
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    };

    let alloc_ci = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type_index);

    // SAFETY: `alloc_ci` satisfies `req` for `image`.
    let memory = match unsafe { dev.device().allocate_memory(&alloc_ci, None) } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: Cleaning up unbound image.
            unsafe { dev.device().destroy_image(image, None) };
            return Err(e);
        }
    };

    // SAFETY: Binding compatible device memory to `image`.
    if let Err(e) = unsafe { dev.device().bind_image_memory(image, memory, 0) } {
        // SAFETY: Cleaning up failed bind.
        unsafe {
            dev.device().destroy_image(image, None);
            dev.device().free_memory(memory, None);
        }
        return Err(e);
    }

    let view_ci = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` is bound and valid on `dev`.
    let view = match unsafe { dev.device().create_image_view(&view_ci, None) } {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: Cleaning up failed view creation.
            unsafe {
                dev.device().destroy_image(image, None);
                dev.device().free_memory(memory, None);
            }
            return Err(e);
        }
    };

    Ok((image, view, memory))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[test]
    fn display_ring_lifecycle_pinning_drops_and_reentrant_notify() {
        let ring = Arc::new(DisplayRing::new());
        let notify_count = Arc::new(AtomicUsize::new(0));
        let last_gen = Arc::new(AtomicUsize::new(0));

        // Verify `notify_front` is called with NO lock held by acquiring and
        // releasing the front frame right inside the callback.
        let ring_cb = Arc::clone(&ring);
        let cnt_cb = Arc::clone(&notify_count);
        let gen_cb = Arc::clone(&last_gen);
        ring.set_notify_front(Some(Arc::new(move || {
            cnt_cb.fetch_add(1, Ordering::Relaxed);
            if let Some(f) = ring_cb.acquire_front() {
                gen_cb.store(f.generation as usize, Ordering::Relaxed);
                ring_cb.release_front(f.slot);
            }
        })));

        // Acquire two write slots, submit both, complete both -> newest wins,
        // older is dropped.
        let s0 = ring.acquire_write_slot(None, 640, 480, 10, None).unwrap();
        let s1 = ring.acquire_write_slot(None, 640, 480, 20, None).unwrap();
        assert_ne!(s0.slot, s1.slot);

        ring.submit_write_slot(s0.slot, 1, 100, 15);
        ring.submit_write_slot(s1.slot, 2, 101, 25);
        ring.on_complete(2, 30);

        let f1 = ring.acquire_front().expect("front frame should exist");
        assert_eq!(f1.slot, s1.slot);
        assert_eq!(f1.swap_id, 101);
        assert!(f1.ready);
        assert_eq!(f1.generation, 1);
        assert_eq!(ring.stats().drops, 1);
        assert_eq!(notify_count.load(Ordering::Relaxed), 1);
        assert_eq!(last_gen.load(Ordering::Relaxed), 1);

        // Publish a new front while `f1` is still pinned; `f1` stays pinned
        // until released, and new front takes over immediately.
        let s2 = ring.acquire_write_slot(None, 640, 480, 40, None).unwrap();
        assert_ne!(s2.slot, f1.slot);
        ring.publish_front(s2.slot, 3, 102, true);
        let f2 = ring.acquire_front().unwrap();
        assert_eq!(f2.slot, s2.slot);
        assert_eq!(f2.generation, 2);

        ring.release_front(f1.slot);
        ring.release_front(f2.slot);

        // Gamma update bumps gamma_seq and notifies without deadlocking.
        let mut lut = [[0u8; 3]; 256];
        for (i, e) in lut.iter_mut().enumerate() {
            let v = (255 - i) as u8;
            *e = [v, v, v];
        }
        ring.set_gamma(&lut, true);
        let f3 = ring.acquire_front().unwrap();
        assert_eq!(f3.gamma_seq, 1);
        assert!(f3.has_gamma);
        ring.release_front(f3.slot);
        assert_eq!(notify_count.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn present_late_promotes_before_completion_and_notifies_on_complete() {
        let ring = DisplayRing::new();
        ring.set_present_late(true);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        ring.set_notify_front(Some(Arc::new(move || {
            hits_cb.fetch_add(1, Ordering::Relaxed);
        })));

        let s = ring.acquire_write_slot(None, 1280, 720, 1, None).unwrap();
        ring.submit_write_slot(s.slot, 7, 42, 0);
        // Must not auto-promote an unflipped swap before `present(42)`.
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        ring.present(42);
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        let f = ring.acquire_front().unwrap();
        assert_eq!(f.slot, s.slot);
        assert_eq!(f.value, 7);
        assert!(!f.ready);
        ring.release_front(f.slot);

        ring.on_complete(7, 5);
        assert_eq!(hits.load(Ordering::Relaxed), 2);
        let f_done = ring.acquire_front().unwrap();
        assert!(f_done.ready);
        ring.release_front(f_done.slot);
    }

    #[test]
    fn present_late_never_reverts_front_to_older_ready_swap() {
        let ring = DisplayRing::new();
        ring.set_present_late(true);

        // Swap 100 completes first and sits Ready; swap 101 is still Pending.
        let s0 = ring.acquire_write_slot(None, 640, 480, 10, None).unwrap();
        ring.submit_write_slot(s0.slot, 1, 100, 0);
        ring.on_complete(1, 12);

        let s1 = ring.acquire_write_slot(None, 640, 480, 20, None).unwrap();
        ring.submit_write_slot(s1.slot, 2, 101, 0);

        // Guest flips directly to swap 101 while 101 is still Pending: 101 must
        // become Front (never the older Ready swap 100), and 100 must be dropped.
        ring.present_at(101, 50);
        let f1 = ring.acquire_front().unwrap();
        assert_eq!(f1.swap_id, 101);
        assert_eq!(f1.due_ns, 50);
        assert!(!f1.ready);
        ring.release_front(f1.slot);

        // Completing 101 marks it ready without reverting or dropping.
        ring.on_complete(2, 30);
        let f2 = ring.acquire_front().unwrap();
        assert_eq!(f2.swap_id, 101);
        assert!(f2.ready);
        ring.release_front(f2.slot);
    }

    #[test]
    fn acquire_write_slot_for_drops_overwritten_waiting_slot_with_matching_pa() {
        let ring = DisplayRing::new();
        ring.set_present_late(true);

        // Fill all 4 slots with unflipped swaps at distinct PAs (slot 1 = PA 0x2000).
        let s0 = ring.acquire_write_slot_for(None, 640, 480, 10, 0x1000, 1, None).unwrap();
        ring.submit_write_slot(s0.slot, 1, 10, 0);
        ring.on_complete(1, 10);

        let s1 = ring.acquire_write_slot_for(None, 640, 480, 11, 0x2000, 2, None).unwrap();
        ring.submit_write_slot(s1.slot, 2, 11, 0);
        ring.on_complete(2, 20);

        let s2 = ring.acquire_write_slot_for(None, 640, 480, 12, 0x3000, 3, None).unwrap();
        ring.submit_write_slot(s2.slot, 3, 12, 0);
        ring.on_complete(3, 30);

        let s3 = ring.acquire_write_slot_for(None, 640, 480, 13, 0x4000, 4, None).unwrap();
        ring.submit_write_slot(s3.slot, 4, 13, 0);
        ring.on_complete(4, 40);

        // A new swap to PA 0x2000 reclaims slot 1 (matching overwritten PA 0x2000).
        let s4 = ring.acquire_write_slot_for(None, 640, 480, 14, 0x2000, 5, None).unwrap();
        assert_eq!(s4.slot, s1.slot);
    }
}

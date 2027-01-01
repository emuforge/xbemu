//! Timeline-keyed deferred destruction queue for Vulkan resources.
//!
//! Resources still referenced by an open recording are parked with
//! [`RETIRE_PARKED`], stamped with the submission's timeline value once that
//! recording is submitted, and destroyed once the GPU timeline reaches or
//! passes that value.

use ash::vk;

/// Sentinel timeline value marking a resource still referenced by an open,
/// unsubmitted command buffer recording.
pub const RETIRE_PARKED: u64 = u64::MAX;

/// A Vulkan resource awaiting safe destruction after GPU work completes.
pub enum RetiredResource {
    /// Image with optional view and device memory (destroyed view -> image ->
    /// memory).
    Image {
        /// Vulkan image handle (`vk::Image::null()` if already absent).
        image: vk::Image,
        /// Optional primary image view.
        view: vk::ImageView,
        /// Backing device memory.
        memory: vk::DeviceMemory,
    },
    /// Standalone image view.
    ImageView(vk::ImageView),
    /// Buffer with optional device memory (destroyed buffer -> memory).
    Buffer {
        /// Vulkan buffer handle.
        buffer: vk::Buffer,
        /// Backing device memory.
        memory: vk::DeviceMemory,
    },
    /// Standalone framebuffer.
    Framebuffer(vk::Framebuffer),
    /// Standalone sampler.
    Sampler(vk::Sampler),
    /// Standalone descriptor pool.
    DescriptorPool(vk::DescriptorPool),
    /// Standalone graphics or compute pipeline.
    Pipeline(vk::Pipeline),
    /// Arbitrary deferred cleanup action (for multi-view surfaces or custom
    /// handles).
    Custom(Box<dyn FnOnce(&ash::Device) + Send>),
    /// Opaque handle marker without Vulkan teardown (useful for slot tracking
    /// and unit tests).
    Noop,
}

impl RetiredResource {
    /// Destroys the underlying Vulkan handles on `device`.
    ///
    /// # Safety
    ///
    /// All handles inside `self` must belong to `device`, must not have been
    /// destroyed already, and must no longer be in use by any pending GPU work.
    pub unsafe fn destroy(self, device: &ash::Device) {
        match self {
            Self::Image { image, view, memory } => {
                // SAFETY: caller guarantees handles belong to `device` and GPU
                // work using them has completed; destroyed in dependency order.
                unsafe {
                    if view != vk::ImageView::null() {
                        device.destroy_image_view(view, None);
                    }
                    if image != vk::Image::null() {
                        device.destroy_image(image, None);
                    }
                    if memory != vk::DeviceMemory::null() {
                        device.free_memory(memory, None);
                    }
                }
            }
            Self::ImageView(view) => {
                if view != vk::ImageView::null() {
                    // SAFETY: caller's contract.
                    unsafe { device.destroy_image_view(view, None) };
                }
            }
            Self::Buffer { buffer, memory } => {
                // SAFETY: caller's contract; buffer destroyed before its memory.
                unsafe {
                    if buffer != vk::Buffer::null() {
                        device.destroy_buffer(buffer, None);
                    }
                    if memory != vk::DeviceMemory::null() {
                        device.free_memory(memory, None);
                    }
                }
            }
            Self::Framebuffer(fb) => {
                if fb != vk::Framebuffer::null() {
                    // SAFETY: caller's contract.
                    unsafe { device.destroy_framebuffer(fb, None) };
                }
            }
            Self::Sampler(sampler) => {
                if sampler != vk::Sampler::null() {
                    // SAFETY: caller's contract.
                    unsafe { device.destroy_sampler(sampler, None) };
                }
            }
            Self::DescriptorPool(pool) => {
                if pool != vk::DescriptorPool::null() {
                    // SAFETY: caller's contract.
                    unsafe { device.destroy_descriptor_pool(pool, None) };
                }
            }
            Self::Pipeline(pipe) => {
                if pipe != vk::Pipeline::null() {
                    // SAFETY: caller's contract.
                    unsafe { device.destroy_pipeline(pipe, None) };
                }
            }
            Self::Custom(f) => f(device),
            Self::Noop => {}
        }
    }
}

/// One queued retirement entry in a [`RetireQueue`].
pub struct RetireEntry {
    /// Timeline value after which `resource` may be destroyed, or
    /// [`RETIRE_PARKED`] if still referenced by the current open recording.
    pub after: u64,
    /// Optional owner slot identifier (`0` if none), returned when reaped so
    /// descriptor/texture slots can be recycled.
    pub slot: u32,
    /// Resource payload to destroy.
    pub resource: RetiredResource,
}

/// Deferred destruction queue keyed by GPU timeline completion values.
pub struct RetireQueue {
    entries: Vec<RetireEntry>,
    max_before_flush: usize,
}

impl RetireQueue {
    /// Creates an empty queue that signals [`Self::needs_flush`] once
    /// `max_before_flush` entries are pending.
    #[must_use]
    pub fn new(max_before_flush: usize) -> Self {
        let cap = max_before_flush.max(1);
        Self { entries: Vec::with_capacity(cap), max_before_flush: cap }
    }

    /// Returns the number of queued entries (parked and stamped combined).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are queued.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` when the queue has reached its flush threshold and the
    /// owner should wait/reap completed GPU work before queuing more entries.
    #[inline]
    #[must_use]
    pub fn needs_flush(&self) -> bool {
        self.entries.len() >= self.max_before_flush
    }

    /// Parks `resource` (with optional owner `slot`) until the current open
    /// recording is submitted and stamped via [`Self::stamp_parked`].
    pub fn retire_parked(&mut self, slot: u32, resource: RetiredResource) {
        self.entries.push(RetireEntry { after: RETIRE_PARKED, slot, resource });
    }

    /// Schedules `resource` (with optional owner `slot`) for destruction once
    /// the GPU timeline reaches `value`.
    pub fn retire_after(&mut self, value: u64, slot: u32, resource: RetiredResource) {
        self.entries.push(RetireEntry { after: value, slot, resource });
    }

    /// Assigns timeline `value` to every entry currently marked
    /// [`RETIRE_PARKED`].
    pub fn stamp_parked(&mut self, value: u64) {
        for e in &mut self.entries {
            if e.after == RETIRE_PARKED {
                e.after = value;
            }
        }
    }

    /// Removes up to `max` entries whose timeline value is `<= completed`
    /// (oldest first, leaving parked, later, and remaining completed entries in
    /// their original order) and passes each removed entry to `on_gone`.
    ///
    /// Returns the number of completed entries still left in the queue for a
    /// subsequent call.
    pub fn reap_with_limit<F: FnMut(RetireEntry)>(
        &mut self,
        completed: u64,
        mut max: usize,
        mut on_gone: F,
    ) -> usize {
        let mut keep = Vec::with_capacity(self.entries.len());
        let mut left = 0usize;
        for entry in self.entries.drain(..) {
            let done = entry.after != RETIRE_PARKED && entry.after <= completed;
            if !done || max == 0 {
                if done {
                    left += 1;
                }
                keep.push(entry);
            } else {
                on_gone(entry);
                max -= 1;
            }
        }
        self.entries = keep;
        left
    }

    /// Removes every entry whose timeline value is `<= completed` (leaving
    /// parked and later entries in their original order) and passes each
    /// removed entry to `on_gone`.
    pub fn reap_with<F: FnMut(RetireEntry)>(&mut self, completed: u64, on_gone: F) {
        let _ = self.reap_with_limit(completed, usize::MAX, on_gone);
    }

    /// Destroys up to `max` entries whose timeline value is `<= completed` on
    /// `device`, returning `(freed_slots, remaining_completed)`.
    ///
    /// # Safety
    ///
    /// `completed` must reflect a timeline value actually completed by `device`
    /// so no reaped resource is still in use by the GPU.
    pub unsafe fn reap_n(
        &mut self,
        completed: u64,
        max: usize,
        device: &ash::Device,
    ) -> (Vec<u32>, usize) {
        let mut freed_slots = Vec::new();
        let left = self.reap_with_limit(completed, max, |entry| {
            if entry.slot != 0 {
                freed_slots.push(entry.slot);
            }
            // SAFETY: caller guarantees `completed` has finished on `device`.
            unsafe { entry.resource.destroy(device) };
        });
        (freed_slots, left)
    }

    /// Destroys all entries whose timeline value is `<= completed` on `device`
    /// and returns the non-zero owner slots freed.
    ///
    /// # Safety
    ///
    /// `completed` must reflect a timeline value actually completed by `device`
    /// so no reaped resource is still in use by the GPU.
    pub unsafe fn reap(&mut self, completed: u64, device: &ash::Device) -> Vec<u32> {
        // SAFETY: Caller contract matches `reap_n`.
        unsafe { self.reap_n(completed, usize::MAX, device).0 }
    }

    /// Destroys every queued entry unconditionally (parked and stamped alike).
    ///
    /// # Safety
    ///
    /// The caller must guarantee the GPU is idle (`device_wait_idle`) and no
    /// open command buffer references any queued resource.
    pub unsafe fn drain_all(&mut self, device: &ash::Device) {
        for entry in self.entries.drain(..) {
            // SAFETY: caller guarantees `device` is idle.
            unsafe { entry.resource.destroy(device) };
        }
    }
}

/// Token-bucket budget pacing gradual destruction of retired Vulkan textures.
///
/// Accumulates an eighth of elapsed wall time up to a 2 ms burst cap, sizing
/// each reaping step from an exponentially smoothed per-texture destruction
/// cost so hundreds of simultaneously evicted textures (as in Forza Motorsport)
/// drain across frames without stalling the render thread.
#[derive(Clone, Copy, Debug)]
pub struct ReapBucket {
    tokens_ns: i64,
    last_at_ns: i64,
    gone_ns: i64,
    due: usize,
}

impl Default for ReapBucket {
    fn default() -> Self {
        Self::new()
    }
}

impl ReapBucket {
    /// Maximum accumulated burst budget in nanoseconds (2 ms).
    pub const MAX_TOKENS_NS: i64 = 2_000_000;
    /// Initial per-object destruction cost estimate in nanoseconds (200 us).
    pub const INIT_GONE_NS: i64 = 200_000;
    /// Floor for the EWMA per-object destruction cost estimate (1 us).
    pub const MIN_GONE_NS: i64 = 1_000;

    /// Creates a fresh [`ReapBucket`] with default cost estimates.
    #[must_use]
    pub const fn new() -> Self {
        Self { tokens_ns: 0, last_at_ns: 0, gone_ns: Self::INIT_GONE_NS, due: 0 }
    }

    /// Resets bucket timing and clears the pending due count.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` when completed retired objects remain from the last
    /// budgeted reap.
    #[inline]
    #[must_use]
    pub const fn has_due(&self) -> bool {
        self.due != 0
    }

    /// Returns the number of completed objects still due after the last
    /// budgeted reap.
    #[inline]
    #[must_use]
    pub const fn due_count(&self) -> usize {
        self.due
    }

    /// Clears the due counter after an on-demand full reap.
    #[inline]
    pub fn clear_due(&mut self) {
        self.due = 0;
    }

    /// Refills tokens for monotonic timestamp `now_ns` and returns the maximum
    /// number of retired objects to destroy during this pass.
    pub fn begin_step(&mut self, now_ns: i64) -> usize {
        if self.last_at_ns != 0 {
            let dt = now_ns.saturating_sub(self.last_at_ns).max(0);
            self.tokens_ns = self.tokens_ns.saturating_add(dt / 8).min(Self::MAX_TOKENS_NS);
        } else {
            self.tokens_ns = Self::MAX_TOKENS_NS;
        }
        self.last_at_ns = now_ns;
        if self.tokens_ns <= 0 {
            return 0;
        }
        let step = (self.tokens_ns / self.gone_ns) as usize;
        step.max(1)
    }

    /// Records the result of a budgeted reap pass: `freed` objects destroyed in
    /// `spent_ns` nanoseconds, with `left` completed objects still pending.
    pub fn end_step(&mut self, freed: usize, spent_ns: i64, left: usize) {
        self.due = left;
        if freed > 0 {
            let spent = spent_ns.max(0);
            self.tokens_ns = self.tokens_ns.saturating_sub(spent);
            let per = spent / (freed as i64);
            self.gone_ns = ((3 * self.gone_ns + per) / 4).max(Self::MIN_GONE_NS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parked_entries_survive_reap_until_stamped_and_completed() {
        let mut q = RetireQueue::new(4);
        q.retire_after(5, 1, RetiredResource::Noop);
        q.retire_parked(2, RetiredResource::Noop);
        q.retire_after(10, 3, RetiredResource::Noop);
        q.retire_parked(4, RetiredResource::Noop);

        assert!(q.needs_flush());

        let mut reaped = Vec::new();
        q.reap_with(5, |e| reaped.push(e.slot));
        assert_eq!(reaped, vec![1]);
        assert_eq!(q.len(), 3);

        // Parked entries still stay even if completed reaches u64::MAX - 1.
        reaped.clear();
        q.reap_with(u64::MAX - 1, |e| reaped.push(e.slot));
        assert_eq!(reaped, vec![3]);
        assert_eq!(q.len(), 2);

        // Stamp parked entries with value 20 and verify ordered release.
        q.stamp_parked(20);
        reaped.clear();
        q.reap_with(19, |e| reaped.push(e.slot));
        assert!(reaped.is_empty());

        q.reap_with(20, |e| reaped.push(e.slot));
        assert_eq!(reaped, vec![2, 4]);
        assert!(q.is_empty());
    }

    #[test]
    fn reap_with_limit_and_token_bucket_pace_large_retire_bursts() {
        let mut q = RetireQueue::new(16);
        for slot in 1..=25u32 {
            q.retire_after(10, slot, RetiredResource::Noop);
        }
        q.retire_after(20, 99, RetiredResource::Noop);

        let mut bucket = ReapBucket::new();
        // First pass gets full 2ms burst -> 2_000_000 / 200_000 = 10 items.
        let step1 = bucket.begin_step(10_000_000);
        assert_eq!(step1, 10);
        let mut freed_slots = Vec::new();
        let left1 = q.reap_with_limit(10, step1, |e| freed_slots.push(e.slot));
        assert_eq!(freed_slots.len(), 10);
        assert_eq!(freed_slots[0], 1);
        assert_eq!(freed_slots[9], 10);
        assert_eq!(left1, 15);
        // Simulate 2.5ms spent -> tokens go negative (-0.5ms), next immediate call yields 0.
        bucket.end_step(10, 2_500_000, left1);
        assert!(bucket.has_due());
        assert_eq!(bucket.due_count(), 15);
        assert_eq!(bucket.begin_step(10_100_000), 0);

        // After 16ms (one 60 Hz frame), +2ms tokens refill -> net +1.5ms -> drains more.
        let step2 = bucket.begin_step(26_100_000);
        assert!(step2 > 0);
        let mut freed2 = 0usize;
        let left2 = q.reap_with_limit(10, step2, |_| freed2 += 1);
        bucket.end_step(freed2, 100_000, left2);
        assert_eq!(freed2, step2.min(15));
        assert_eq!(left2, 15 - freed2);

        // On-demand full drain clears remaining completed items while keeping future slot 99.
        let mut rest = 0usize;
        q.reap_with(10, |_| rest += 1);
        bucket.clear_due();
        assert_eq!(rest, left2);
        assert!(!bucket.has_due());
        assert_eq!(q.len(), 1);
    }
}

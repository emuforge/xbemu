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

    /// Removes every entry whose timeline value is `<= completed` (leaving
    /// parked and later entries in their original order) and passes each
    /// removed entry to `on_gone`.
    pub fn reap_with<F: FnMut(RetireEntry)>(&mut self, completed: u64, mut on_gone: F) {
        let mut keep = Vec::with_capacity(self.entries.len());
        for entry in self.entries.drain(..) {
            if entry.after == RETIRE_PARKED || entry.after > completed {
                keep.push(entry);
            } else {
                on_gone(entry);
            }
        }
        self.entries = keep;
    }

    /// Destroys all entries whose timeline value is `<= completed` on `device`
    /// and returns the non-zero owner slots freed.
    ///
    /// # Safety
    ///
    /// `completed` must reflect a timeline value actually completed by `device`
    /// so no reaped resource is still in use by the GPU.
    pub unsafe fn reap(&mut self, completed: u64, device: &ash::Device) -> Vec<u32> {
        let mut freed_slots = Vec::new();
        self.reap_with(completed, |entry| {
            if entry.slot != 0 {
                freed_slots.push(entry.slot);
            }
            // SAFETY: caller guarantees `completed` has finished on `device`.
            unsafe { entry.resource.destroy(device) };
        });
        freed_slots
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
}

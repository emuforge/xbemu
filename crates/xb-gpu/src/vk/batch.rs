//! Primitive-restart strip draw batcher.
//!
//! Coalesces consecutive non-indexed triangle/line strip draws that share
//! identical pipeline and dynamic state into a single 32-bit indexed draw
//! separated by `0xFFFF_FFFF` primitive-restart indices, preserving each
//! vertex's original `gl_VertexIndex` through `vertexOffset`.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::pb::strips::strips_gap;
use crate::vk::dev::VkDevice;
use crate::vk::quirks::FRAMES_IN_FLIGHT;

/// Maximum 32-bit indices stored per frame-in-flight slot (4 MiB per slot).
pub const BATCH_SLOT_INDICES: u32 = 1 << 20;

/// 32-bit primitive-restart sentinel written between joined strips.
pub const BATCH_RESTART_INDEX: u32 = 0xFFFF_FFFF;

/// Cumulative draw-batching statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchStats {
    /// Number of merged indexed draws emitted.
    pub batches: u64,
    /// Total individual source draws replaced by merged batches.
    pub joined: u64,
}

/// Per-frame-slot primitive-restart strip draw batcher.
pub struct StripBatcher {
    enabled: bool,
    sew: bool,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    map: *mut u32,
    slot_cap: u32,
    slot_base: u32,
    pos: u32,
    active_cb: vk::CommandBuffer,
    active_prim: vk::PrimitiveTopology,
    first: u32,
    count: u32,
    base: u32,
    istart: u32,
    index_count: u32,
    last_idx: u32,
    draws: u32,
    batches: AtomicU64,
    joined: AtomicU64,
}

// SAFETY: `StripBatcher` is owned exclusively by the render thread; its stats
// counters are atomic and its mapped index buffer is only accessed via `&mut self`.
unsafe impl Send for StripBatcher {}

impl StripBatcher {
    /// Initializes the strip batcher on `dev`.
    ///
    /// Automatically disables itself when `XBASED_HLE_BATCH=0` or if buffer
    /// allocation fails. When `extendedDynamicState2` (dynamic primitive
    /// restart) is absent, falls back to sewing triangle strips with
    /// degenerate bridge triangles.
    #[must_use]
    pub fn new(dev: &VkDevice) -> Self {
        let wanted = std::env::var("XBASED_HLE_BATCH").ok().is_none_or(|v| v.trim() != "0");
        if !wanted {
            return Self::new_disabled();
        }
        let sew = !dev.caps().eds2;

        let total_indices = (FRAMES_IN_FLIGHT as u64) * u64::from(BATCH_SLOT_INDICES);
        let size = total_indices * 4;
        let bci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::INDEX_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `bci` is valid on `dev`.
        let Ok(buf) = (unsafe { dev.device().create_buffer(&bci, None) }) else {
            return Self::new_disabled();
        };
        // SAFETY: `buf` belongs to `dev`.
        let req = unsafe { dev.device().get_buffer_memory_requirements(buf) };
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // Prefer CPU-cached host-coherent system memory so per-strip index
        // writes hit L1 cache rather than stalling on uncached PCIe BAR writes.
        let mt = dev
            .find_mem_type(req.memory_type_bits, hv | vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|| {
                dev.find_mem_type(req.memory_type_bits, hv | vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .or_else(|| dev.find_mem_type(req.memory_type_bits, hv));
        let Some(mt_idx) = mt else {
            // SAFETY: Cleaning up unbound buffer.
            unsafe { dev.device().destroy_buffer(buf, None) };
            return Self::new_disabled();
        };
        let mai =
            vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt_idx);
        // SAFETY: `mai` matches `req` on `dev`.
        let Ok(mem) = (unsafe { dev.device().allocate_memory(&mai, None) }) else {
            // SAFETY: Cleaning up unbound buffer.
            unsafe { dev.device().destroy_buffer(buf, None) };
            return Self::new_disabled();
        };
        // SAFETY: Binding and persistently mapping host-coherent index memory.
        if unsafe { dev.device().bind_buffer_memory(buf, mem, 0) }.is_err() {
            // SAFETY: Cleaning up failed bind.
            unsafe {
                dev.device().destroy_buffer(buf, None);
                dev.device().free_memory(mem, None);
            }
            return Self::new_disabled();
        }
        // SAFETY: `mem` is host-visible and spans `size` bytes.
        let Ok(ptr) =
            (unsafe { dev.device().map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) })
        else {
            // SAFETY: Cleaning up failed map.
            unsafe {
                dev.device().destroy_buffer(buf, None);
                dev.device().free_memory(mem, None);
            }
            return Self::new_disabled();
        };

        Self {
            enabled: true,
            sew,
            buf,
            mem,
            map: ptr.cast::<u32>(),
            slot_cap: BATCH_SLOT_INDICES,
            slot_base: 0,
            pos: 0,
            active_cb: vk::CommandBuffer::null(),
            active_prim: vk::PrimitiveTopology::TRIANGLE_STRIP,
            first: 0,
            count: 0,
            base: 0,
            istart: 0,
            index_count: 0,
            last_idx: 0,
            draws: 0,
            batches: AtomicU64::new(0),
            joined: AtomicU64::new(0),
        }
    }

    /// Creates a disabled [`StripBatcher`] that passes draws through unchanged.
    #[must_use]
    pub const fn new_disabled() -> Self {
        Self {
            enabled: false,
            sew: false,
            buf: vk::Buffer::null(),
            mem: vk::DeviceMemory::null(),
            map: std::ptr::null_mut(),
            slot_cap: 0,
            slot_base: 0,
            pos: 0,
            active_cb: vk::CommandBuffer::null(),
            active_prim: vk::PrimitiveTopology::TRIANGLE_STRIP,
            first: 0,
            count: 0,
            base: 0,
            istart: 0,
            index_count: 0,
            last_idx: 0,
            draws: 0,
            batches: AtomicU64::new(0),
            joined: AtomicU64::new(0),
        }
    }

    /// Returns `true` when strip batching is active.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns `true` when batching stitches triangle strips via degenerate
    /// bridge indices instead of dynamic primitive restart.
    #[inline]
    #[must_use]
    pub const fn is_sewing(&self) -> bool {
        self.sew
    }

    /// Returns `true` when a held draw run is waiting to be flushed on `cmd`.
    #[inline]
    #[must_use]
    pub fn has_pending(&self, cmd: vk::CommandBuffer) -> bool {
        self.active_cb == cmd && cmd != vk::CommandBuffer::null()
    }

    /// Resets the write cursor to the start of frame-in-flight `slot`.
    pub fn begin_slot(&mut self, slot: usize) {
        self.slot_base = ((slot % FRAMES_IN_FLIGHT) as u32) * self.slot_cap;
        self.pos = 0;
        self.active_cb = vk::CommandBuffer::null();
        self.draws = 0;
        self.index_count = 0;
    }

    /// Attempts to hold or join a non-indexed strip/fan draw on `cmd`.
    ///
    /// Returns `true` if the batcher took ownership of the draw (the caller
    /// must not emit `cmd_draw` itself), or `false` if batching is disabled or
    /// `count == 0`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording inside an active render pass on `dev`, and any
    /// prior submission using the active frame slot must have completed.
    pub unsafe fn try_join(
        &mut self,
        dev: &VkDevice,
        cmd: vk::CommandBuffer,
        prim: vk::PrimitiveTopology,
        first: u32,
        count: u32,
    ) -> bool {
        if !self.enabled
            || count == 0
            || !is_batchable_topology(prim)
            || (self.sew && prim != vk::PrimitiveTopology::TRIANGLE_STRIP)
        {
            return false;
        }
        if self.active_cb == cmd && self.active_prim == prim {
            if self.draws == 1 {
                self.istart = self.slot_base + self.pos;
                self.index_count = 0;
                if !self.write_strip(self.first, self.count, false) {
                    // SAFETY: Flushing the prior single draw on `cmd`.
                    unsafe {
                        let _ = self.flush_active(dev);
                    }
                    self.start_run(cmd, prim, first, count);
                    return true;
                }
            }
            let saved_pos = self.pos;
            let saved_n = self.index_count;
            if self.write_strip(first, count, true) {
                self.draws += 1;
                return true;
            }
            self.pos = saved_pos;
            self.index_count = saved_n;
            // SAFETY: Flushing the full run on `cmd` before starting a new one.
            unsafe {
                let _ = self.flush_active(dev);
            }
        } else if self.active_cb != vk::CommandBuffer::null() {
            // SAFETY: Flushing a pending run on another topology/command buffer.
            unsafe {
                let _ = self.flush_active(dev);
            }
        }
        self.start_run(cmd, prim, first, count);
        true
    }

    /// Flushes any held draw run on `cmd`.
    ///
    /// Returns `true` if a merged indexed draw was recorded (meaning the
    /// command buffer's bound index buffer was replaced by the batcher's own).
    ///
    /// # Safety
    ///
    /// `cmd` must still be inside the same render pass where the held draws
    /// were queued.
    pub unsafe fn flush(&mut self, dev: &VkDevice, cmd: vk::CommandBuffer) -> bool {
        if self.active_cb == cmd && cmd != vk::CommandBuffer::null() {
            // SAFETY: `self.active_cb == cmd`, validated by caller.
            unsafe { self.flush_active(dev) }
        } else {
            false
        }
    }

    /// Returns cumulative batching statistics.
    #[must_use]
    pub fn stats(&self) -> BatchStats {
        BatchStats {
            batches: self.batches.load(Ordering::Relaxed),
            joined: self.joined.load(Ordering::Relaxed),
        }
    }

    /// Destroys the mapped index buffer owned by the batcher.
    ///
    /// # Safety
    ///
    /// No in-flight GPU work may still read the batcher's index buffer.
    pub unsafe fn destroy(&mut self, dev: &VkDevice) {
        let d = dev.device();
        // SAFETY: Device is idle per caller contract.
        unsafe {
            if !self.map.is_null() && self.mem != vk::DeviceMemory::null() {
                d.unmap_memory(self.mem);
            }
            if self.buf != vk::Buffer::null() {
                d.destroy_buffer(self.buf, None);
            }
            if self.mem != vk::DeviceMemory::null() {
                d.free_memory(self.mem, None);
            }
        }
        *self = Self::new_disabled();
    }

    fn start_run(
        &mut self,
        cmd: vk::CommandBuffer,
        prim: vk::PrimitiveTopology,
        first: u32,
        count: u32,
    ) {
        self.active_cb = cmd;
        self.active_prim = prim;
        self.first = first;
        self.count = count;
        self.base = first;
        self.draws = 1;
        self.index_count = 0;
    }

    fn write_strip(&mut self, first: u32, count: u32, next: bool) -> bool {
        let gap = if !next {
            0
        } else if self.sew {
            strips_gap(self.index_count as usize) as u32
        } else {
            1
        };
        let need = count.saturating_add(gap);
        if self.pos.saturating_add(need) > self.slot_cap || first < self.base || self.map.is_null()
        {
            return false;
        }
        let mut idx = (self.slot_base + self.pos) as usize;
        let rel = first - self.base;
        // SAFETY: `self.slot_base + self.pos + need <= FRAMES_IN_FLIGHT * slot_cap`
        // and `self.map` is mapped for the full buffer size.
        unsafe {
            for g in 0..gap {
                let w = if !self.sew {
                    BATCH_RESTART_INDEX
                } else if g == 0 {
                    self.last_idx
                } else {
                    rel
                };
                self.map.add(idx).write(w);
                idx += 1;
            }
            for i in 0..count {
                self.map.add(idx + i as usize).write(rel + i);
            }
        }
        self.last_idx = rel + count - 1;
        self.pos += need;
        self.index_count += need;
        true
    }

    /// # Safety
    /// `self.active_cb` must be recording inside an active render pass on `dev`.
    unsafe fn flush_active(&mut self, dev: &VkDevice) -> bool {
        let cb = self.active_cb;
        self.active_cb = vk::CommandBuffer::null();
        if cb == vk::CommandBuffer::null() || self.draws == 0 {
            return false;
        }
        if self.draws == 1 {
            // SAFETY: Single held draw recorded directly on `cb`.
            unsafe {
                dev.device().cmd_draw(cb, self.count, 1, self.first, 0);
            }
            return false;
        }

        let d = dev.device();
        // SAFETY: `self.buf` holds `self.index_count` valid 32-bit indices at
        // `self.istart * 4`; dynamic primitive restart is only toggled when
        // `!self.sew` (which implies `dev.caps().eds2`).
        unsafe {
            d.cmd_bind_index_buffer(
                cb,
                self.buf,
                u64::from(self.istart) * 4,
                vk::IndexType::UINT32,
            );
            if !self.sew {
                set_primitive_restart(dev, cb, true);
            }
            d.cmd_draw_indexed(cb, self.index_count, 1, 0, self.base as i32, 0);
            if !self.sew {
                set_primitive_restart(dev, cb, false);
            }
        }
        self.batches.fetch_add(1, Ordering::Relaxed);
        self.joined.fetch_add(u64::from(self.draws), Ordering::Relaxed);
        true
    }
}

/// Returns `true` for topologies eligible for primitive-restart strip batching.
#[inline]
#[must_use]
pub const fn is_batchable_topology(prim: vk::PrimitiveTopology) -> bool {
    matches!(
        prim,
        vk::PrimitiveTopology::TRIANGLE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_FAN
            | vk::PrimitiveTopology::LINE_STRIP
    )
}

/// # Safety
/// `cmd` must be recording on `dev`, and `dev.caps().eds2` must be `true`.
unsafe fn set_primitive_restart(dev: &VkDevice, cmd: vk::CommandBuffer, enable: bool) {
    if dev.caps().vk13 {
        // SAFETY: Core 1.3 `cmd_set_primitive_restart_enable`.
        unsafe {
            dev.device().cmd_set_primitive_restart_enable(cmd, enable);
        }
    } else if let Some(eds2) = dev.ext_extended_dynamic_state2() {
        // SAFETY: `VK_EXT_extended_dynamic_state2` enabled on `dev`.
        unsafe {
            eds2.cmd_set_primitive_restart_enable(cmd, enable);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_batcher_writes_expected_indices_and_restart_sentinels() {
        let mut backing = vec![0u32; 64];
        let mut b = StripBatcher {
            enabled: true,
            sew: false,
            buf: vk::Buffer::null(),
            mem: vk::DeviceMemory::null(),
            map: backing.as_mut_ptr(),
            slot_cap: 16,
            slot_base: 0,
            pos: 0,
            active_cb: vk::CommandBuffer::null(),
            active_prim: vk::PrimitiveTopology::TRIANGLE_STRIP,
            first: 0,
            count: 0,
            base: 10,
            istart: 0,
            index_count: 0,
            last_idx: 0,
            draws: 0,
            batches: AtomicU64::new(0),
            joined: AtomicU64::new(0),
        };

        assert!(b.write_strip(10, 4, false));
        assert!(b.write_strip(14, 3, true));
        assert_eq!(b.index_count, 8);
        assert_eq!(&backing[..8], &[0, 1, 2, 3, BATCH_RESTART_INDEX, 4, 5, 6]);
        // Rejects vertex index below base or exceeding slot capacity.
        assert!(!b.write_strip(5, 2, true));
        assert!(!b.write_strip(20, 10, true));

        assert!(is_batchable_topology(vk::PrimitiveTopology::TRIANGLE_STRIP));
        assert!(is_batchable_topology(vk::PrimitiveTopology::TRIANGLE_FAN));
        assert!(!is_batchable_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
    }

    #[test]
    fn strip_batcher_sew_mode_inserts_even_aligned_degenerate_bridges() {
        let mut backing = vec![0u32; 64];
        let mut b = StripBatcher {
            enabled: true,
            sew: true,
            buf: vk::Buffer::null(),
            mem: vk::DeviceMemory::null(),
            map: backing.as_mut_ptr(),
            slot_cap: 32,
            slot_base: 0,
            pos: 0,
            active_cb: vk::CommandBuffer::null(),
            active_prim: vk::PrimitiveTopology::TRIANGLE_STRIP,
            first: 0,
            count: 0,
            base: 10,
            istart: 0,
            index_count: 0,
            last_idx: 0,
            draws: 0,
            batches: AtomicU64::new(0),
            joined: AtomicU64::new(0),
        };

        // Odd length 3 -> gap 3 (last, next, next) -> next strip starts at 6 (even).
        assert!(b.write_strip(10, 3, false));
        assert!(b.write_strip(20, 4, true));
        // Total now 10 (even) -> gap 2 (last, next) -> next strip starts at 12 (even).
        assert!(b.write_strip(30, 3, true));
        assert_eq!(b.index_count, 15);
        assert_eq!(&backing[..15], &[0, 1, 2, 2, 10, 10, 10, 11, 12, 13, 13, 20, 20, 21, 22]);
    }
}

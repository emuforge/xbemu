//! Zero-copy guest RAM import (`VK_EXT_external_memory_host`) and host-mapped
//! staging/readback buffers.
//!
//! [`GuestRamVk`] imports the emulator's guest physical RAM directly as a
//! `VkBuffer` on integrated GPUs that expose `VK_EXT_external_memory_host`,
//! returning `None` cleanly on unsupported hardware or when disabled via
//! `XBEMU_GPU_RAM_COPY`. [`MappedBuffer`] wraps persistently mapped arena and
//! readback landing buffers with `nonCoherentAtomSize`-aligned flush and
//! invalidate helpers.

use std::ffi::c_void;
use std::sync::Arc;

use ash::vk;

use crate::vk::dev::VkDevice;

/// Guest physical RAM imported directly into Vulkan via
/// `VK_EXT_external_memory_host`.
pub struct GuestRamVk {
    dev: Arc<VkDevice>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    bda: vk::DeviceAddress,
    size: u64,
}

impl GuestRamVk {
    /// Attempts to import the host allocation `[host_ptr, host_ptr + size)` as
    /// a zero-copy Vulkan buffer.
    ///
    /// Returns `None` cleanly when the device is not an integrated GPU with
    /// `VK_EXT_external_memory_host`, when `host_ptr` or `size` does not meet
    /// `minImportedHostPointerAlignment`, or if the driver refuses the import.
    ///
    /// # Safety
    ///
    /// `host_ptr` must point to a valid host allocation of at least `size`
    /// bytes that outlives the returned [`GuestRamVk`] (including any GPU work
    /// referencing its `VkBuffer`).
    #[must_use]
    pub unsafe fn try_import_host(
        dev: Arc<VkDevice>,
        host_ptr: *mut u8,
        size: u64,
    ) -> Option<Self> {
        if !dev.caps().host_ptr || host_ptr.is_null() || size == 0 {
            return None;
        }
        let ext = dev.ext_external_memory_host()?;
        let align = dev.min_imported_host_pointer_alignment().max(1);
        let addr = host_ptr as usize as u64;
        if !addr.is_multiple_of(align) || !size.is_multiple_of(align) {
            log::debug!(
                target: "gpu",
                "guest_ram: host pointer/size not aligned to {align} bytes; using copy path"
            );
            return None;
        }

        let mut hp_props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `ext` is loaded for `dev`, and `host_ptr` is a valid host
        // allocation per caller contract.
        let prop_res = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                ext.device(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr.cast::<c_void>(),
                &mut hp_props,
            )
            .result()
        };
        if let Err(e) = prop_res {
            log::debug!(target: "gpu", "guest_ram: get_memory_host_pointer_properties failed: {e:?}");
            return None;
        }

        let base_usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER;

        let try_bda_first = dev.caps().bda;
        let attempts: &[bool] = if try_bda_first { &[true, false] } else { &[false] };

        for &with_bda in attempts {
            let usage = if with_bda {
                base_usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            } else {
                base_usage
            };

            let mut ext_buf_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let buf_ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext_buf_ci);

            // SAFETY: `buf_ci` and `ext_buf_ci` remain live across the call.
            let buf = match unsafe { dev.device().create_buffer(&buf_ci, None) } {
                Ok(b) => b,
                Err(_) => continue,
            };

            // SAFETY: `buf` is a valid buffer created on `dev`.
            let req = unsafe { dev.device().get_buffer_memory_requirements(buf) };
            let type_bits = req.memory_type_bits & hp_props.memory_type_bits;
            let mem_idx = dev
                .find_mem_type(
                    type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .or_else(|| dev.find_mem_type(type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE))
                .or_else(|| dev.find_mem_type(type_bits, vk::MemoryPropertyFlags::empty()));

            let Some(mem_type_index) = mem_idx else {
                // SAFETY: `buf` has not been bound or used.
                unsafe { dev.device().destroy_buffer(buf, None) };
                continue;
            };

            let alloc_size = req.size.max(size);
            let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(host_ptr.cast::<c_void>());
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(mem_type_index)
                .push_next(&mut import_info);
            if with_bda {
                alloc_info = alloc_info.push_next(&mut flags_info);
            }

            // SAFETY: `host_ptr` is aligned to `minImportedHostPointerAlignment`
            // and outlives the returned `GuestRamVk` per caller contract.
            let mem = match unsafe { dev.device().allocate_memory(&alloc_info, None) } {
                Ok(m) => m,
                Err(_) => {
                    // SAFETY: `buf` was created on `dev` and is unbound.
                    unsafe { dev.device().destroy_buffer(buf, None) };
                    continue;
                }
            };

            // SAFETY: `buf` and `mem` belong to `dev` and have compatible memory
            // type and size.
            if unsafe { dev.device().bind_buffer_memory(buf, mem, 0) }.is_err() {
                // SAFETY: Cleaning up failed bind on `dev`.
                unsafe {
                    dev.device().destroy_buffer(buf, None);
                    dev.device().free_memory(mem, None);
                }
                continue;
            }

            let bda = if with_bda {
                let info = vk::BufferDeviceAddressInfo::default().buffer(buf);
                // SAFETY: `buf` was created with `SHADER_DEVICE_ADDRESS` and is
                // bound to memory allocated with `DEVICE_ADDRESS`.
                unsafe { dev.device().get_buffer_device_address(&info) }
            } else {
                0
            };

            log::info!(
                target: "gpu",
                "guest_ram: zero-copy host pointer import active ({} MiB, bda={})",
                size / (1024 * 1024),
                bda != 0
            );
            return Some(Self { dev, buf, mem, bda, size });
        }

        None
    }

    /// Returns the Vulkan buffer handle backed by guest RAM.
    #[inline]
    #[must_use]
    pub const fn buffer(&self) -> vk::Buffer {
        self.buf
    }

    /// Returns the imported `VkDeviceMemory` handle.
    #[inline]
    #[must_use]
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.mem
    }

    /// Returns the buffer device address (`0` when BDA is disabled).
    #[inline]
    #[must_use]
    pub const fn bda(&self) -> vk::DeviceAddress {
        self.bda
    }

    /// Returns the imported byte size.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }
}

impl Drop for GuestRamVk {
    fn drop(&mut self) {
        // SAFETY: `GuestRamVk` exclusively owns `buf` and `mem`, and holds an
        // `Arc<VkDevice>` keeping the logical device alive.
        unsafe {
            self.dev.device().destroy_buffer(self.buf, None);
            self.dev.device().free_memory(self.mem, None);
        }
    }
}

/// Persistently mapped host-visible Vulkan buffer (upload arena or readback
/// landing buffer).
pub struct MappedBuffer {
    dev: Arc<VkDevice>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    map: *mut u8,
    size: u64,
    coherent: bool,
}

// SAFETY: `MappedBuffer` exclusively owns its host mapping pointer; callers
// synchronize concurrent range accesses externally.
unsafe impl Send for MappedBuffer {}
// SAFETY: Shared references only expose raw pointers or synchronized Vulkan
// flush/invalidate calls on the owned `VkDeviceMemory`.
unsafe impl Sync for MappedBuffer {}

impl MappedBuffer {
    /// Creates a persistently mapped upload/staging arena buffer.
    ///
    /// Respects `XBASED_HLE_ARENA=cached|vram|sys` for memory-type preference,
    /// defaulting to host-cached system memory.
    pub fn new_arena(
        dev: Arc<VkDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, vk::Result> {
        let mode = std::env::var("XBASED_HLE_ARENA").unwrap_or_else(|_| "cached".to_owned());
        let prefs: &[vk::MemoryPropertyFlags] = match mode.as_str() {
            "vram" => &[
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
            ],
            "sys" => &[
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
            ],
            _ => &[
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_CACHED
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
            ],
        };
        Self::create_with_prefs(dev, size, usage, prefs)
    }

    /// Creates a persistently mapped `TRANSFER_DST` readback landing buffer,
    /// preferring `HOST_CACHED` memory for fast CPU reads.
    #[must_use]
    pub fn new_landing(dev: Arc<VkDevice>, size: u64) -> Option<Self> {
        let prefs = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_CACHED
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        ];
        Self::create_with_prefs(dev, size, vk::BufferUsageFlags::TRANSFER_DST, &prefs).ok()
    }

    fn create_with_prefs(
        dev: Arc<VkDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
        prefs: &[vk::MemoryPropertyFlags],
    ) -> Result<Self, vk::Result> {
        let buf_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buf_ci` is valid and `dev` is live.
        let buf = unsafe { dev.device().create_buffer(&buf_ci, None) }?;
        // SAFETY: `buf` belongs to `dev`.
        let req = unsafe { dev.device().get_buffer_memory_requirements(buf) };

        let chosen = prefs.iter().find_map(|&flags| dev.find_mem_type(req.memory_type_bits, flags));
        let Some(mem_type_index) = chosen else {
            // SAFETY: Cleaning up unbound buffer.
            unsafe { dev.device().destroy_buffer(buf, None) };
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        };

        let coherent = dev.mem_props().memory_types[mem_type_index as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type_index);
        // SAFETY: `alloc_info` matches `req` for `buf`.
        let mem = match unsafe { dev.device().allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Cleaning up unbound buffer.
                unsafe { dev.device().destroy_buffer(buf, None) };
                return Err(e);
            }
        };

        // SAFETY: `buf` and `mem` belong to `dev` with compatible requirements.
        if let Err(e) = unsafe { dev.device().bind_buffer_memory(buf, mem, 0) } {
            // SAFETY: Cleaning up failed bind.
            unsafe {
                dev.device().destroy_buffer(buf, None);
                dev.device().free_memory(mem, None);
            }
            return Err(e);
        }

        // SAFETY: `mem` is host-visible and spans at least `size` bytes.
        let map = match unsafe {
            dev.device().map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => ptr.cast::<u8>(),
            Err(e) => {
                // SAFETY: Cleaning up failed map.
                unsafe {
                    dev.device().destroy_buffer(buf, None);
                    dev.device().free_memory(mem, None);
                }
                return Err(e);
            }
        };

        Ok(Self { dev, buf, mem, map, size, coherent })
    }

    /// Returns the Vulkan buffer handle.
    #[inline]
    #[must_use]
    pub const fn buffer(&self) -> vk::Buffer {
        self.buf
    }

    /// Returns the backing `VkDeviceMemory` handle.
    #[inline]
    #[must_use]
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.mem
    }

    /// Returns the requested buffer size in bytes.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Returns `true` when the backing memory type is `HOST_COHERENT`.
    #[inline]
    #[must_use]
    pub const fn is_coherent(&self) -> bool {
        self.coherent
    }

    /// Returns a const pointer to the start of the persistent host mapping.
    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.map
    }

    /// Returns a mutable pointer to the start of the persistent host mapping.
    #[inline]
    #[must_use]
    pub const fn as_mut_ptr(&self) -> *mut u8 {
        self.map
    }

    /// Flushes host writes in `[offset, offset + len)` to the GPU when the
    /// backing memory is non-coherent.
    pub fn flush(&self, offset: u64, len: u64) {
        if self.coherent || len == 0 {
            return;
        }
        let range = self.aligned_range(offset, len);
        // SAFETY: `self.mem` is mapped and `range` is aligned to
        // `nonCoherentAtomSize`.
        unsafe {
            let _ = self.dev.device().flush_mapped_memory_ranges(&[range]);
        }
    }

    /// Invalidates host caches for `[offset, offset + len)` before CPU reads
    /// when the backing memory is non-coherent.
    pub fn invalidate(&self, offset: u64, len: u64) {
        if self.coherent || len == 0 {
            return;
        }
        let range = self.aligned_range(offset, len);
        // SAFETY: `self.mem` is mapped and `range` is aligned to
        // `nonCoherentAtomSize`.
        unsafe {
            let _ = self.dev.device().invalidate_mapped_memory_ranges(&[range]);
        }
    }

    /// Copies `src` into the mapped buffer starting at `offset`.
    ///
    /// # Safety
    ///
    /// No concurrent GPU reads or writes may race with `[offset, offset + src.len())`.
    /// Panics if the range exceeds `self.size()`.
    pub unsafe fn write_bytes(&self, offset: usize, src: &[u8]) {
        let end = offset.checked_add(src.len()).expect("mapped write overflow");
        assert!(end as u64 <= self.size, "mapped write out of bounds");
        // SAFETY: Bounds checked above; caller guarantees no concurrent GPU
        // access to this range.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.map.add(offset), src.len());
        }
    }

    /// Copies `dst.len()` bytes from the mapped buffer starting at `offset`
    /// into `dst`.
    ///
    /// # Safety
    ///
    /// No concurrent GPU writes may race with `[offset, offset + dst.len())`,
    /// and [`Self::invalidate`] must have been called if the buffer is
    /// non-coherent. Panics if the range exceeds `self.size()`.
    pub unsafe fn read_bytes(&self, offset: usize, dst: &mut [u8]) {
        let end = offset.checked_add(dst.len()).expect("mapped read overflow");
        assert!(end as u64 <= self.size, "mapped read out of bounds");
        // SAFETY: Bounds checked above; caller guarantees GPU writes have
        // completed and been invalidated.
        unsafe {
            std::ptr::copy_nonoverlapping(self.map.add(offset), dst.as_mut_ptr(), dst.len());
        }
    }

    fn aligned_range(&self, offset: u64, len: u64) -> vk::MappedMemoryRange<'static> {
        let atom = self.dev.props().limits.non_coherent_atom_size.max(1);
        let start = (offset / atom) * atom;
        let end_raw = offset.saturating_add(len);
        let end = end_raw.div_ceil(atom).saturating_mul(atom);
        let range_size = if end >= self.size { vk::WHOLE_SIZE } else { end - start };
        vk::MappedMemoryRange::default().memory(self.mem).offset(start).size(range_size)
    }
}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        // SAFETY: `MappedBuffer` exclusively owns `buf`, `mem`, and the mapping,
        // and holds `Arc<VkDevice>` keeping the device alive.
        unsafe {
            self.dev.device().unmap_memory(self.mem);
            self.dev.device().destroy_buffer(self.buf, None);
            self.dev.device().free_memory(self.mem, None);
        }
    }
}

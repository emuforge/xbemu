//! Windows: a pagefile-backed shared memory object (`CreateFileMappingW`)
//! mapped read-write with `MapViewOfFile`.
#![expect(unsafe_code, reason = "Win32 memory-mapping calls and the mapping's lifetime")]

use std::ffi::c_void;
use std::io;
use std::ptr::{self, NonNull};

const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
const PAGE_READWRITE: u32 = 0x04;
const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        hfile: *mut c_void,
        attrs: *const c_void,
        protect: u32,
        max_size_high: u32,
        max_size_low: u32,
        name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        mapping: *mut c_void,
        desired_access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes_to_map: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(base: *const c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

/// A pagefile-backed memory object of fixed length and one read-write shared
/// mapping of all of it, unmapped and closed on drop.
pub(crate) struct SharedMem {
    handle: *mut c_void,
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is plain shared memory with no thread affinity; the
// pointer is only ever used for bounds-checked raw copies (`ram.rs`).
unsafe impl Send for SharedMem {}
// SAFETY: as above; concurrent access is by raw copies, never references.
unsafe impl Sync for SharedMem {}

impl SharedMem {
    /// Creates a zero-filled memory object of `len` bytes and maps it.
    pub(crate) fn new(len: usize) -> io::Result<Self> {
        let size = len as u64;
        let high = (size >> 32) as u32;
        let low = size as u32;
        // SAFETY: anonymous pagefile-backed mapping with null security attrs and null name.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                high,
                low,
                ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `handle` is a valid file-mapping handle of `len` bytes.
        let p = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len) };
        if p.is_null() {
            let err = io::Error::last_os_error();
            // SAFETY: `handle` is valid and nothing else owns it.
            unsafe {
                CloseHandle(handle);
            }
            return Err(err);
        }
        let ptr = NonNull::new(p.cast::<u8>())
            .ok_or_else(|| io::Error::other("MapViewOfFile gave null"))?;
        Ok(Self { handle, ptr, len })
    }

    /// Host address of byte 0.
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Length in bytes.
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl Drop for SharedMem {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `MapViewOfFile` and `handle` from `CreateFileMappingW` in `new`,
        // and no pointer into the mapping outlives `self`.
        unsafe {
            UnmapViewOfFile(self.ptr.as_ptr().cast());
            CloseHandle(self.handle);
        }
    }
}

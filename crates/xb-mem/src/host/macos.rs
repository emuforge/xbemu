//! macOS: a POSIX shared memory object (`shm_open`), unlinked as soon as it
//! is open so it has no name and lives as long as its descriptors and
//! mappings, then mapped shared.
//!
//! macOS has no `memfd_create`. A shared memory object can be sized once
//! with `ftruncate` and mapped any number of times, which is all a CPU
//! backend asks of the descriptor; it cannot be read or written with
//! `pread`/`pwrite`.
#![expect(unsafe_code, reason = "system calls and the mapping's lifetime")]

#[cfg(target_os = "macos")]
use std::ffi::CString;
use std::fs::File;
#[cfg(target_os = "ios")]
use std::fs::OpenOptions;
use std::io;
#[cfg(target_os = "macos")]
use std::os::fd::FromRawFd;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering};

/// A memory object of fixed length and one read-write shared mapping of all
/// of it, unmapped on drop.
pub(crate) struct SharedMem {
    file: File,
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is plain shared memory with no thread affinity; the
// pointer is only ever used for bounds-checked raw copies (`ram.rs`).
unsafe impl Send for SharedMem {}
// SAFETY: as above; concurrent access is by raw copies, never references.
unsafe impl Sync for SharedMem {}

/// Makes each object's short-lived name unique within the process.
static NEXT: AtomicU32 = AtomicU32::new(0);

impl SharedMem {
    /// Creates a zero-filled memory object of `len` bytes and maps it.
    pub(crate) fn new(len: usize) -> io::Result<Self> {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        #[cfg(target_os = "macos")]
        let file = {
            // Names are limited to 31 bytes (PSHMNAMLEN); the object is unlinked
            // before anything else can open it by name.
            let name = CString::new(format!("/xbemu.{}.{n}", std::process::id()))
                .map_err(io::Error::other)?;
            // SAFETY: `name` is a NUL-terminated string that outlives the call;
            // the mode is passed as the variadic `mode_t` argument. macOS's
            // `shm_open` rejects `O_CLOEXEC` with EINVAL, so `FD_CLOEXEC` is set
            // with `fcntl` immediately after.
            let fd = unsafe {
                libc::shm_open(
                    name.as_ptr(),
                    libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                    0o600 as libc::c_uint,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` was just returned by the kernel and nothing else owns it.
            let file = unsafe { File::from_raw_fd(fd) };
            // SAFETY: `name` is still a valid NUL-terminated string.
            if unsafe { libc::shm_unlink(name.as_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            file
        };
        #[cfg(target_os = "ios")]
        let file = {
            // iOS App Sandbox blocks `shm_open`; an immediately-unlinked file in
            // `$TMPDIR` provides the same anonymous shared mapping descriptor.
            let path = std::env::temp_dir().join(format!("xbemu.{}.{n}", std::process::id()));
            let file = OpenOptions::new().read(true).write(true).create_new(true).open(&path)?;
            let _ = std::fs::remove_file(&path);
            file
        };
        // SAFETY: `file` owns a valid file descriptor; `F_SETFD` takes an `int`.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
        file.set_len(len as u64)?;
        // SAFETY: a fresh mapping at an address the kernel picks; it aliases
        // no Rust object. `file` is a valid descriptor of at least `len` bytes.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| io::Error::other("mmap gave null"))?;
        Ok(Self { file, ptr, len })
    }

    /// Host address of byte 0.
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Length in bytes.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The memory object, for mapping further views.
    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }
}

impl Drop for SharedMem {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` are exactly the mapping made in `new`, and no
        // pointer into it outlives `self` (`Ram` hands them out under that
        // contract).
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

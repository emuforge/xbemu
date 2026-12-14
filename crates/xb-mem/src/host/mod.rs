//! The host operating system's part: one shared memory object and its
//! mapping. Each host has a module exporting `SharedMem` with the same
//! methods (`new`, `as_ptr`, `len`, and the handle other mappings are made
//! from): `memfd_create` on Linux, `shm_open` on macOS; Windows gets `windows.rs` over `CreateFileMappingW`.

#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) use linux::SharedMem;

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod macos;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) use macos::SharedMem;

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
pub(crate) use windows::SharedMem;

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
)))]
compile_error!("xb-mem has no shared-memory implementation for this host yet (see src/host)");

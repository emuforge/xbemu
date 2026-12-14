//! A Vulkan surface with no window, for automated sessions.
//!
//! Without a surface the presenter draws nothing, so a session has no
//! pictures. `VK_EXT_headless_surface` gives it one to present to: the
//! swapchain, the presenter and its screenshots work as in a window, and
//! nothing appears on the host's display.

use std::ffi::CStr;

use ash::vk::{self, Handle};

use crate::host::{SurfaceProvider, VkInstance, VkSurfaceKHR};

/// A [`SurfaceProvider`] that needs no window system. A driver without
/// `VK_EXT_headless_surface` presents nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeadlessSurface;

impl SurfaceProvider for HeadlessSurface {
    fn instance_extensions(&self) -> Vec<&'static CStr> {
        vec![ash::khr::surface::NAME, ash::ext::headless_surface::NAME]
    }

    unsafe fn create_surface(&self, instance: VkInstance) -> Option<VkSurfaceKHR> {
        // SAFETY: loads the Vulkan library the renderer's instance came
        // from; nothing else is initialized by it.
        let entry = match unsafe { load_entry() } {
            Ok(entry) => entry,
            Err(e) => {
                log::error!(target: "gpu", "headless surface: no Vulkan library: {e}");
                return None;
            }
        };
        // SAFETY: `instance` is the renderer's live instance (the trait's
        // contract); this only loads its function pointers.
        let instance = unsafe {
            ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(instance as u64))
        };
        let headless = ash::ext::headless_surface::Instance::new(&entry, &instance);
        let info = vk::HeadlessSurfaceCreateInfoEXT::default();
        // SAFETY: the instance was created with the extensions
        // `instance_extensions` returned, and `info` is valid.
        match unsafe { headless.create_headless_surface(&info, None) } {
            Ok(surface) => Some(surface.as_raw()),
            Err(e) => {
                log::error!(target: "gpu", "headless surface: {e}");
                None
            }
        }
    }
}

/// Loads the Vulkan library the renderer uses (on macOS the first of
/// `vulkan_libraries` that loads).
///
/// # Safety
/// As [`ash::Entry::load`]: the library's initialization must be sound.
pub(crate) unsafe fn load_entry() -> Result<ash::Entry, ash::LoadingError> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut last = None;
        for path in crate::vulkan_libraries() {
            if path.is_absolute() && !path.exists() {
                continue;
            }
            // SAFETY: the caller's contract.
            match unsafe { ash::Entry::load_from(&path) } {
                Ok(entry) => return Ok(entry),
                Err(e) => {
                    log::warn!(target: "gpu", "Vulkan load_from({}) failed: {e}", path.display());
                    last = Some(e);
                }
            }
        }
        #[cfg(target_os = "ios")]
        if let Some(e) = last {
            return Err(e);
        }
        let _ = last;
    }
    // SAFETY: the caller's contract.
    unsafe { ash::Entry::load() }
}

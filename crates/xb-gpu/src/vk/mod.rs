//! Safe-interface Vulkan backend built on `ash`.
//!
//! Organizes the Rust Vulkan renderer into layered subsystems:
//! - [`quirks`]: Hardware capability flags and per-driver workaround bitmasks.
//! - [`dev`]: Vulkan instance/device creation, queue locking, UUID/FD export
//!   handling, and driver-crash tracking.
//! - [`guest_ram`]: Zero-copy `VK_EXT_external_memory_host` guest RAM import
//!   and persistently mapped arena/landing buffers.
//! - [`compat`]: Vulkan 1.1 compatibility fallbacks for dynamic rendering,
//!   synchronization2, and copy/blit commands.
//! - [`retire`]: Timeline-keyed deferred destruction queue.
//! - [`display`]: Quad-buffered display image ring and front-frame state
//!   machine.
//! - [`timeline`]: Submission timeline semaphore (with fence fallback) and
//!   asynchronous guest-RAM readback landing queue.
//! - [`surf`]: NV2A-to-Vulkan format mapping, render-target and texture pools,
//!   layout transitions, and resolve/byte-copy helpers.
//! - [`pcache`]: `GlslCompiler` trait, `xxh64` hashing, SPIR-V disk packs,
//!   `VkPipelineCache` persistence, and title pipeline recipes.
//! - [`gpl`]: `VK_EXT_graphics_pipeline_library` sub-library cache and fast
//!   linker.
//! - [`gamma`]: Fullscreen display gamma-ramp and color-keyed video overlay
//!   passes.
//! - [`zread`]: Depth-as-color (`ZRead`), color-as-depth (`ZWrite`), and
//!   box-filter guest-resolution downsample passes.
//! - [`batch`]: Primitive-restart strip/fan draw batching.
//! - [`pipeasync`]: Asynchronous pipeline compilation workers and startup
//!   recipe prebuilder.
//! - [`draw`]: Descriptor layouts, sampler cache, pipeline specialization,
//!   uber-shader fallback, and draw call recording.
//! - [`back`]: Top-level [`VkBack`] render thread, command dispatch loop,
//!   occlusion visibility queries, and clean lifecycle teardown.

pub mod back;
pub mod batch;
pub mod compat;
pub mod dev;
pub mod display;
pub mod draw;
pub mod gamma;
pub mod gpl;
pub mod guest_ram;
pub mod pcache;
pub mod pipeasync;
pub mod quirks;
pub mod retire;
pub mod surf;
pub mod timeline;
pub mod zread;

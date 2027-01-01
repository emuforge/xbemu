//! Vulkan device initialization, capability probing, queue locking, and
//! driver-crash tracking.
//!
//! Creates and owns the Vulkan `Entry`, `Instance`, `PhysicalDevice`, logical
//! `Device`, and graphics `Queue` without global mutable state. Detects
//! [`GpuCaps`] and [`GpuQuirks`], supports `XBASED_GPU=N` selection, macOS
//! portability enumeration and MoltenVK workarounds, optional Unix external FD
//! export with automatic fallback, and clean `Drop` teardown.

use std::cell::Cell;
use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use ash::vk;

use crate::shader::spv_mark;
use crate::vk::pcache::xxh64;
use crate::vk::quirks::{
    GpuCaps, GpuQuirks, MAX_IMAGES, MAX_SAMPLERS, PUSH_BYTES, detect_quirks_with_override_for,
};

/// `VK_EXT_legacy_vertex_attributes` extension name (not yet in ash 0.38).
const VK_EXT_LEGACY_VERTEX_ATTRIBUTES_NAME: &CStr = c"VK_EXT_legacy_vertex_attributes";

/// Structure type for `VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT`.
const STRUCTURE_TYPE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT: vk::StructureType =
    vk::StructureType::from_raw(1_000_495_000);

/// `VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT` layout.
#[repr(C)]
struct PhysicalDeviceLegacyVertexAttributesFeaturesExt {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    legacy_vertex_attributes: vk::Bool32,
}

impl Default for PhysicalDeviceLegacyVertexAttributesFeaturesExt {
    fn default() -> Self {
        Self {
            s_type: STRUCTURE_TYPE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT,
            p_next: std::ptr::null_mut(),
            legacy_vertex_attributes: vk::FALSE,
        }
    }
}

/// Error returned when Vulkan device creation cannot complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VkInitError {
    /// Vulkan loader library could not be loaded or no compatible GPU exists.
    NoVulkan(String),
    /// A selected GPU failed mandatory capability floor requirements.
    FloorNotMet(String),
    /// Vulkan instance or logical device creation returned an error code.
    DeviceCreateFailed(vk::Result, String),
}

impl fmt::Display for VkInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoVulkan(msg) => write!(f, "no usable Vulkan device: {msg}"),
            Self::FloorNotMet(msg) => write!(f, "GPU does not meet floor requirements: {msg}"),
            Self::DeviceCreateFailed(code, msg) => {
                write!(f, "Vulkan device creation failed ({code:?}): {msg}")
            }
        }
    }
}

impl std::error::Error for VkInitError {}

/// Raw Vulkan handles exposed for cross-API sharing and presentation interop.
#[derive(Clone, Copy, Debug)]
pub struct RawVkHandles {
    /// Vulkan instance handle.
    pub instance: vk::Instance,
    /// Selected physical device handle.
    pub physical_device: vk::PhysicalDevice,
    /// Logical Vulkan device handle.
    pub device: vk::Device,
    /// Graphics queue handle.
    pub queue: vk::Queue,
    /// Queue family index of `queue`.
    pub queue_family: u32,
}

/// Owned copy of physical device driver identity properties.
#[derive(Clone, Debug, Default)]
pub struct DriverIdentity {
    /// Driver vendor identifier.
    pub driver_id: vk::DriverId,
    /// Human-readable driver name.
    pub driver_name: String,
    /// Human-readable driver version and build details.
    pub driver_info: String,
    /// Vulkan conformance version reported by the driver.
    pub conformance_version: vk::ConformanceVersion,
}

/// Callback invoked once when the Vulkan device latches a fatal device-lost
/// error.
pub type DeviceLostCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Configuration options for [`VkDevice::new`].
#[derive(Default)]
pub struct VkDeviceConfig {
    /// Additional instance extensions required by the host windowing surface.
    pub surface_extensions: Vec<CString>,
    /// Enable `VK_KHR_swapchain` when offered by the physical device.
    pub require_swapchain: bool,
    /// Explicit physical device index (overrides `XBASED_GPU`).
    pub gpu_index: Option<usize>,
    /// Capability disable list (overrides `XBASED_HLE_CAPS`).
    pub caps_override: Option<String>,
    /// Quirk override spec (overrides `XBASED_HLE_QUIRKS`).
    pub quirks_override: Option<String>,
    /// Optional directory where `gpu_precision.txt` crash verdicts are stored.
    pub crash_dir: Option<PathBuf>,
    /// Optional callback invoked once when device loss is latched.
    pub on_lose: Option<DeviceLostCallback>,
}

/// Persisted mitigation verdict recorded after a driver crash during pipeline
/// compilation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrvCrashVerdict {
    /// No mitigation active; all pipeline paths are permitted.
    #[default]
    None,
    /// Disable graphics pipeline library (GPL) compilation.
    NoGpl,
    /// Skip custom pipeline compilation and fall back to uber-shaders.
    NoPipes,
}

/// Current pipeline compilation stage tracked for driver-crash diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DrvCrashStage {
    /// Not currently compiling a pipeline.
    Idle = 0,
    /// Compiling an individual pipeline library stage.
    Build = 1,
    /// Linking graphics pipeline library stages.
    Link = 2,
    /// Compiling a full monolithic graphics pipeline.
    Pipe = 3,
}

impl DrvCrashStage {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Build,
            2 => Self::Link,
            3 => Self::Pipe,
            _ => Self::Idle,
        }
    }
}

/// Maximum distinct crashing shader texts recorded in [`DrvCrashTracker`].
const MAX_BAD_SHADERS: usize = 64;

thread_local! {
    static ACTIVE_SHADER_TEXT: Cell<u64> = const { Cell::new(0) };
}

/// Per-driver feature bans applied before logical device creation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriverBans {
    /// Disable `VK_EXT_vertex_input_dynamic_state`.
    pub vids: bool,
    /// Disable `VK_EXT_extended_dynamic_state` (EDS1).
    pub eds1: bool,
    /// Mark SPIR-V shader modules with an extension/feature hash so drivers
    /// whose external cache omits device state do not reuse stale code.
    pub vids_uncached: bool,
    /// Disable in-pass target reads (`VK_KHR_dynamic_rendering_local_read` and
    /// framebuffer fetch).
    pub inpass: bool,
    /// Disable 3-component 8- and 16-bit vertex formats (expand to 4-component).
    pub vfmt3: bool,
}

/// Determines per-driver feature bans from vendor ID, Vulkan driver version,
/// host OS flag, and an optional `XBASED_HLE_BANS` override string.
#[must_use]
pub fn detect_driver_bans(
    vendor_id: u32,
    driver_version: u32,
    is_windows: bool,
    override_spec: Option<&str>,
) -> DriverBans {
    let mut b = DriverBans::default();
    if is_windows {
        if vendor_id == 0x8086 {
            let rel = driver_version >> 14;
            let build = driver_version & 0x3FFF;
            b.vids = true;
            b.inpass = true;
            b.vfmt3 = true;
            b.eds1 = rel < 100 || (rel == 100 && build < 9684);
        }
        b.vids_uncached = vendor_id == 0x1002;
    }
    if let Some(spec) = override_spec
        && !spec.is_empty()
    {
        b.vids = spec.contains("vids");
        b.eds1 = spec.contains("eds1");
        b.vids_uncached = spec.contains("uncached");
        b.inpass = spec.contains("inpass");
        b.vfmt3 = spec.contains("v3");
    }
    b
}

/// Computes a non-zero 32-bit SPIR-V mark hashing the enabled device extension
/// names and core feature bits.
fn compute_shader_mark(exts: &[*const c_char], features: &vk::PhysicalDeviceFeatures) -> u32 {
    let mut names: Vec<&[u8]> = exts
        .iter()
        .map(|&p| {
            // SAFETY: Every pointer in `exts` is a valid NUL-terminated static C string.
            unsafe { CStr::from_ptr(p) }.to_bytes()
        })
        .collect();
    names.sort_unstable();
    let mut buf =
        Vec::with_capacity(names.len() * 32 + std::mem::size_of::<vk::PhysicalDeviceFeatures>());
    for name in names {
        buf.extend_from_slice(name);
        buf.push(0);
    }
    // SAFETY: `PhysicalDeviceFeatures` is a `#[repr(C)]` struct of `Bool32` (`u32`) fields
    // with no padding bytes.
    let feat_bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(features).cast::<u8>(),
            std::mem::size_of::<vk::PhysicalDeviceFeatures>(),
        )
    };
    buf.extend_from_slice(feat_bytes);
    let h = xxh64(&buf, 0x5350_564D);
    let m = (h ^ (h >> 32)) as u32;
    if m == 0 { 1 } else { m }
}

/// Per-driver pipeline crash verdict and blocklist tracker.
///
/// Persists driver-versioned verdicts to `gpu_precision.txt` when a crash
/// directory is configured, automatically resetting stored entries whenever the
/// GPU or driver version changes.
pub struct DrvCrashTracker {
    fingerprint: String,
    file_path: Option<PathBuf>,
    state: Mutex<DrvCrashState>,
    active_stage: AtomicU32,
    active_pipe_hash: AtomicU64,
}

#[derive(Default)]
struct DrvCrashState {
    verdict: DrvCrashVerdict,
    blocked_pipes: HashSet<u64>,
    blocked_shaders: HashSet<u64>,
}

impl DrvCrashTracker {
    /// Creates a new tracker for the given driver `fingerprint` and optional
    /// persistence directory, loading any matching verdict file on disk.
    #[must_use]
    pub fn new(crash_dir: Option<PathBuf>, fingerprint: String) -> Self {
        let file_path = crash_dir.map(|dir| dir.join("gpu_precision.txt"));
        let mut state = DrvCrashState::default();

        if let Some(ref path) = file_path
            && let Ok(text) = std::fs::read_to_string(path)
        {
            state = parse_crash_file(&text, &fingerprint);
        }

        Self {
            fingerprint,
            file_path,
            state: Mutex::new(state),
            active_stage: AtomicU32::new(DrvCrashStage::Idle as u32),
            active_pipe_hash: AtomicU64::new(0),
        }
    }

    /// Returns the driver fingerprint string bound to this tracker.
    #[must_use]
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Returns the current mitigation verdict.
    #[must_use]
    pub fn verdict(&self) -> DrvCrashVerdict {
        self.state.lock().map_or(DrvCrashVerdict::None, |s| s.verdict)
    }

    /// Returns `true` when GPL compilation should be bypassed for this driver.
    #[must_use]
    pub fn is_gpl_blocked(&self) -> bool {
        matches!(self.verdict(), DrvCrashVerdict::NoGpl | DrvCrashVerdict::NoPipes)
    }

    /// Returns `true` when the given pipeline key hash is blocked or all
    /// custom pipelines are disabled for this driver.
    #[must_use]
    pub fn is_pipe_blocked(&self, key_hash: u64) -> bool {
        self.state.lock().is_ok_and(|s| {
            s.verdict == DrvCrashVerdict::NoPipes || s.blocked_pipes.contains(&key_hash)
        })
    }

    /// Returns `true` when the given shader text hash has previously crashed
    /// or failed compilation on this driver.
    #[must_use]
    pub fn is_text_blocked(&self, text_hash: u64) -> bool {
        text_hash != 0 && self.state.lock().is_ok_and(|s| s.blocked_shaders.contains(&text_hash))
    }

    /// Sets the current thread's active shader text hash and returns the
    /// previous value (restored on exit).
    #[inline]
    pub fn set_active_text(text_hash: u64) -> u64 {
        ACTIVE_SHADER_TEXT.with(|c| c.replace(text_hash))
    }

    /// Returns the current thread's active shader text hash (`0` if none).
    #[inline]
    #[must_use]
    pub fn active_text() -> u64 {
        ACTIVE_SHADER_TEXT.with(Cell::get)
    }

    /// Records a failing or crashing shader text hash so subsequent draws fall
    /// back to uber rendering instead of re-invoking the driver compiler.
    pub fn record_text_crash(&self, text_hash: u64) {
        if text_hash == 0 {
            return;
        }
        if let Ok(mut s) = self.state.lock()
            && s.blocked_shaders.len() < MAX_BAD_SHADERS
            && s.blocked_shaders.insert(text_hash)
        {
            self.save_locked(&s);
        }
    }

    /// Returns the active compilation stage and pipeline hash (if any).
    #[must_use]
    pub fn active_stage(&self) -> (DrvCrashStage, u64) {
        (
            DrvCrashStage::from_u32(self.active_stage.load(Ordering::Acquire)),
            self.active_pipe_hash.load(Ordering::Acquire),
        )
    }

    /// Marks the beginning of a GPL stage build.
    pub fn begin_build(&self) {
        self.active_pipe_hash.store(0, Ordering::Release);
        self.active_stage.store(DrvCrashStage::Build as u32, Ordering::Release);
    }

    /// Marks the end of a GPL stage build.
    pub fn end_build(&self) {
        self.active_stage.store(DrvCrashStage::Idle as u32, Ordering::Release);
    }

    /// Marks the beginning of a GPL link operation.
    pub fn begin_link(&self) {
        self.active_pipe_hash.store(0, Ordering::Release);
        self.active_stage.store(DrvCrashStage::Link as u32, Ordering::Release);
    }

    /// Marks the end of a GPL link operation.
    pub fn end_link(&self) {
        self.active_stage.store(DrvCrashStage::Idle as u32, Ordering::Release);
    }

    /// Marks the beginning of a monolithic pipeline compile for `key_hash`.
    pub fn begin_pipe(&self, key_hash: u64) {
        self.active_pipe_hash.store(key_hash, Ordering::Release);
        self.active_stage.store(DrvCrashStage::Pipe as u32, Ordering::Release);
    }

    /// Marks the end of a monolithic pipeline compile.
    pub fn end_pipe(&self) {
        self.active_stage.store(DrvCrashStage::Idle as u32, Ordering::Release);
        self.active_pipe_hash.store(0, Ordering::Release);
    }

    /// Records a GPL failure, upgrading the verdict to at least
    /// [`DrvCrashVerdict::NoGpl`] and saving to disk if configured.
    pub fn record_gpl_crash(&self) {
        if let Ok(mut s) = self.state.lock() {
            if s.verdict == DrvCrashVerdict::None {
                s.verdict = DrvCrashVerdict::NoGpl;
            }
            self.save_locked(&s);
        }
    }

    /// Records a failing pipeline hash; once more than 4 distinct pipelines
    /// fail on this driver, escalates to [`DrvCrashVerdict::NoPipes`].
    pub fn record_pipe_crash(&self, key_hash: u64) {
        if let Ok(mut s) = self.state.lock() {
            s.blocked_pipes.insert(key_hash);
            if s.blocked_pipes.len() > 4 {
                s.verdict = DrvCrashVerdict::NoPipes;
            }
            self.save_locked(&s);
        }
    }

    fn save_locked(&self, state: &DrvCrashState) {
        let Some(ref path) = self.file_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut out = format!("driver={}\n", self.fingerprint);
        match state.verdict {
            DrvCrashVerdict::None => {}
            DrvCrashVerdict::NoGpl => out.push_str("verdict=no_gpl\n"),
            DrvCrashVerdict::NoPipes => out.push_str("verdict=no_pipes\n"),
        }
        let mut sorted: Vec<u64> = state.blocked_pipes.iter().copied().collect();
        sorted.sort_unstable();
        for h in sorted {
            out.push_str(&format!("block={h:016x}\n"));
        }
        let mut sorted_shaders: Vec<u64> = state.blocked_shaders.iter().copied().collect();
        sorted_shaders.sort_unstable();
        for h in sorted_shaders {
            out.push_str(&format!("shader={h:016x}\n"));
        }
        let _ = std::fs::write(path, out);
    }
}

fn parse_crash_file(text: &str, expected_fp: &str) -> DrvCrashState {
    let mut state = DrvCrashState::default();
    let mut matched = false;
    for line in text.lines() {
        let line = line.trim();
        if let Some(fp) = line.strip_prefix("driver=") {
            if fp == expected_fp {
                matched = true;
            } else {
                return DrvCrashState::default();
            }
        } else if !matched {
            continue;
        } else if let Some(v) = line.strip_prefix("verdict=") {
            match v {
                "no_gpl" => state.verdict = DrvCrashVerdict::NoGpl,
                "no_pipes" => state.verdict = DrvCrashVerdict::NoPipes,
                _ => {}
            }
        } else if let Some(hex) = line.strip_prefix("block=")
            && let Ok(hash) = u64::from_str_radix(hex, 16)
        {
            state.blocked_pipes.insert(hash);
        } else if let Some(hex) = line.strip_prefix("shader=")
            && let Ok(hash) = u64::from_str_radix(hex, 16)
            && state.blocked_shaders.len() < MAX_BAD_SHADERS
        {
            state.blocked_shaders.insert(hash);
        }
    }
    state
}

/// Owned Vulkan instance, physical device, logical device, graphics queue, and
/// capability/quirk state.
pub struct VkDevice {
    entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    queue_lock: Mutex<()>,
    queue_wait_ns: AtomicU64,
    props: vk::PhysicalDeviceProperties,
    driver_identity: DriverIdentity,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    min_host_ptr_align: u64,
    caps: GpuCaps,
    quirks: AtomicU32,
    default_quirks: GpuQuirks,
    lost: AtomicBool,
    lost_reason: Mutex<Option<String>>,
    on_lose: Option<DeviceLostCallback>,
    drv_crash: DrvCrashTracker,
    shader_mark: u32,
    vram_oom_logged: AtomicBool,
    khr_dynamic_rendering: Option<ash::khr::dynamic_rendering::Device>,
    khr_synchronization2: Option<ash::khr::synchronization2::Device>,
    khr_timeline_semaphore: Option<ash::khr::timeline_semaphore::Device>,
    ext_external_memory_host: Option<ash::ext::external_memory_host::Device>,
    khr_push_descriptor: Option<ash::khr::push_descriptor::Device>,
    ext_vertex_input_dynamic_state: Option<ash::ext::vertex_input_dynamic_state::Device>,
    ext_extended_dynamic_state: Option<ash::ext::extended_dynamic_state::Device>,
    ext_extended_dynamic_state2: Option<ash::ext::extended_dynamic_state2::Device>,
    ext_extended_dynamic_state3: Option<ash::ext::extended_dynamic_state3::Device>,
}

impl VkDevice {
    /// Initializes Vulkan, picks a physical device, probes capabilities and
    /// quirks, and creates the logical device and graphics queue.
    pub fn new(config: VkDeviceConfig) -> Result<Self, VkInitError> {
        let entry = load_vulkan_entry()?;

        let caps_spec =
            config.caps_override.clone().or_else(|| std::env::var("XBASED_HLE_CAPS").ok());
        let force11 = caps_spec.as_deref().is_some_and(spec_has_minus_vk13);

        let (instance, api_version) = create_instance(&entry, &config.surface_extensions, force11)?;

        init_device_on_instance(entry, instance, api_version, config, caps_spec, force11)
    }

    /// Returns a reference to the loaded Vulkan entry table.
    #[inline]
    #[must_use]
    pub fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    /// Returns a reference to the Vulkan instance.
    #[inline]
    #[must_use]
    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    /// Returns the selected physical device handle.
    #[inline]
    #[must_use]
    pub const fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// Returns a reference to the logical Vulkan device.
    #[inline]
    #[must_use]
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Returns the graphics queue handle.
    #[inline]
    #[must_use]
    pub const fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// Returns the graphics queue family index.
    #[inline]
    #[must_use]
    pub const fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Returns all raw Vulkan handles in a single bundle for cross-API interop.
    #[inline]
    #[must_use]
    pub fn handles_raw(&self) -> RawVkHandles {
        RawVkHandles {
            instance: self.instance.handle(),
            physical_device: self.physical,
            device: self.device.handle(),
            queue: self.queue,
            queue_family: self.queue_family,
        }
    }

    /// Acquires the mutex serializing access to the graphics queue, recording
    /// contention wait time.
    pub fn lock_queue(&self) -> MutexGuard<'_, ()> {
        let t0 = Instant::now();
        let guard = match self.queue_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let dt = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.queue_wait_ns.fetch_add(dt, Ordering::Relaxed);
        guard
    }

    /// Returns and resets accumulated nanoseconds spent waiting on
    /// [`Self::lock_queue`].
    #[inline]
    pub fn take_queue_wait_ns(&self) -> u64 {
        self.queue_wait_ns.swap(0, Ordering::Relaxed)
    }

    /// Returns the probed device capability flags.
    #[inline]
    #[must_use]
    pub const fn caps(&self) -> &GpuCaps {
        &self.caps
    }

    /// Returns the currently active driver quirk bitmask.
    #[inline]
    #[must_use]
    pub fn quirks(&self) -> GpuQuirks {
        GpuQuirks::from_bits(self.quirks.load(Ordering::Acquire))
    }

    /// Returns the default (pre-override) driver quirk bitmask.
    #[inline]
    #[must_use]
    pub const fn default_quirks(&self) -> GpuQuirks {
        self.default_quirks
    }

    /// Replaces the active driver quirk bitmask at runtime.
    #[inline]
    pub fn set_quirks(&self, quirks: GpuQuirks) {
        self.quirks.store(quirks.bits(), Ordering::Release);
    }

    /// Returns physical device properties.
    #[inline]
    #[must_use]
    pub const fn props(&self) -> &vk::PhysicalDeviceProperties {
        &self.props
    }

    /// Returns physical device driver identity properties.
    #[inline]
    #[must_use]
    pub const fn driver_identity(&self) -> &DriverIdentity {
        &self.driver_identity
    }

    /// Returns physical device memory heap and type properties.
    #[inline]
    #[must_use]
    pub const fn mem_props(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.mem_props
    }

    /// Returns the physical device UUID (`VkPhysicalDeviceIDProperties::deviceUUID`).
    #[inline]
    #[must_use]
    pub const fn device_uuid(&self) -> [u8; 16] {
        self.caps.device_uuid
    }

    /// Returns the driver UUID (`VkPhysicalDeviceIDProperties::driverUUID`).
    #[inline]
    #[must_use]
    pub const fn driver_uuid(&self) -> [u8; 16] {
        self.caps.driver_uuid
    }

    /// Returns `true` when Unix FD export extensions are enabled on this device.
    #[inline]
    #[must_use]
    pub const fn can_export_fd(&self) -> bool {
        self.caps.can_export_fd
    }

    /// Whether `VK_EXT_external_memory_dma_buf` was enabled on this device.
    pub const fn can_export_dmabuf(&self) -> bool {
        self.caps.can_export_dmabuf
    }

    /// Whether `VK_ANDROID_external_memory_android_hardware_buffer` (plus foreign queue family
    /// and sync-fd external semaphores) was enabled on this device.
    pub const fn can_export_ahb(&self) -> bool {
        self.caps.ahb
    }

    /// Returns the minimum host pointer alignment required by
    /// `VK_EXT_external_memory_host` (or `0` when unsupported).
    #[inline]
    #[must_use]
    pub const fn min_imported_host_pointer_alignment(&self) -> u64 {
        self.min_host_ptr_align
    }

    /// Finds the first memory type index matching `type_bits` and all bits in
    /// `required`.
    #[must_use]
    pub fn find_mem_type(&self, type_bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
        self.find_mem_type_avoid(type_bits, required, vk::MemoryPropertyFlags::empty())
    }

    /// Finds the first memory type index matching `type_bits`, containing all
    /// bits in `required`, and containing none of the bits in `avoid`.
    #[must_use]
    pub fn find_mem_type_avoid(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let count = self.mem_props.memory_type_count as usize;
        for (i, mt) in self.mem_props.memory_types[..count].iter().enumerate() {
            if (type_bits & (1u32 << i)) != 0
                && mt.property_flags.contains(required)
                && !mt.property_flags.intersects(avoid)
            {
                return u32::try_from(i).ok();
            }
        }
        None
    }

    /// Returns the non-zero SPIR-V device-state mark stamped into shader
    /// modules on drivers whose external cache omits extension/feature state
    /// (`0` when disabled).
    #[inline]
    #[must_use]
    pub const fn shader_mark(&self) -> u32 {
        self.shader_mark
    }

    /// Creates a `VkShaderModule` from SPIR-V words, stamping [`Self::shader_mark`]
    /// when active so driver caches distinguish device configurations.
    ///
    /// # Safety
    ///
    /// `spv` must contain valid SPIR-V bytecode accepted by this Vulkan device.
    pub unsafe fn create_shader_module(&self, spv: &[u32]) -> Result<vk::ShaderModule, vk::Result> {
        let marked = if self.shader_mark != 0 { spv_mark(spv, self.shader_mark) } else { None };
        let words = marked.as_deref().unwrap_or(spv);
        let ci = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: `words` points to valid SPIR-V bytecode for the duration of the call.
        unsafe { self.device.create_shader_module(&ci, None) }
    }

    /// Allocates and binds memory for `img`, preferring `DEVICE_LOCAL` VRAM
    /// and falling back to non-`DEVICE_LOCAL` system memory on
    /// `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
    ///
    /// # Safety
    ///
    /// `img` must be a valid unbound `VkImage` owned by `self`.
    pub unsafe fn allocate_image_memory(
        &self,
        img: vk::Image,
        what: &str,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        // SAFETY: `img` is valid per caller contract.
        let req = unsafe { self.device.get_image_memory_requirements(img) };
        let own = self.find_mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let sys = self.find_mem_type_avoid(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );

        let mut alloc_res = if let Some(mt) = own {
            let ai =
                vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt);
            // SAFETY: Valid allocation info for `img`.
            unsafe { self.device.allocate_memory(&ai, None) }
        } else {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
        };

        if alloc_res == Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            && let Some(mt) = sys
        {
            if own.is_some() && !self.vram_oom_logged.swap(true, Ordering::Relaxed) {
                log::warn!(
                    target: "gpu",
                    "GPU VRAM full: falling back to system memory for image allocations"
                );
            }
            let ai =
                vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt);
            // SAFETY: Valid fallback system-memory allocation info for `img`.
            alloc_res = unsafe { self.device.allocate_memory(&ai, None) };
        }

        match alloc_res {
            Ok(mem) => {
                // SAFETY: `mem` was allocated matching `img`'s requirements.
                match unsafe { self.device.bind_image_memory(img, mem, 0) } {
                    Ok(()) => Ok(mem),
                    Err(e) => {
                        // SAFETY: `mem` is unbound after failed bind.
                        unsafe {
                            self.device.free_memory(mem, None);
                        }
                        let _ = self.vk_check(e, what);
                        Err(e)
                    }
                }
            }
            Err(e) => {
                let _ = self.vk_check(e, what);
                Err(e)
            }
        }
    }

    /// Latches fatal device loss once, logging `why` and invoking the
    /// configured device-lost callback if present.
    pub fn vk_lose(&self, why: &str) {
        if self.lost.swap(true, Ordering::AcqRel) {
            return;
        }
        log::error!(target: "gpu", "Vulkan device lost: {why}");
        if let Ok(mut guard) = self.lost_reason.lock() {
            *guard = Some(why.to_owned());
        }
        if let Some(ref cb) = self.on_lose {
            cb(why);
        }
    }

    /// Returns `true` once fatal device loss has been latched.
    #[inline]
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Returns the recorded device-lost reason if [`Self::is_lost`] is true.
    #[must_use]
    pub fn lost_reason(&self) -> Option<String> {
        self.lost_reason.lock().ok().and_then(|g| g.clone())
    }

    /// Checks a Vulkan result code; latches device loss on fatal errors
    /// (`ERROR_DEVICE_LOST`, `ERROR_OUT_OF_DEVICE_MEMORY`,
    /// `ERROR_OUT_OF_HOST_MEMORY`, `ERROR_SURFACE_LOST_KHR`).
    pub fn vk_check(&self, result: vk::Result, what: &str) -> Result<(), vk::Result> {
        if result == vk::Result::SUCCESS {
            return Ok(());
        }
        if matches!(
            result,
            vk::Result::ERROR_DEVICE_LOST
                | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                | vk::Result::ERROR_SURFACE_LOST_KHR
        ) {
            let msg = format!("{what}: {}", Self::result_text(result));
            self.vk_lose(&msg);
        }
        Err(result)
    }

    /// Returns a human-readable string for common Vulkan result codes.
    #[must_use]
    pub const fn result_text(r: vk::Result) -> &'static str {
        match r {
            vk::Result::SUCCESS => "VK_SUCCESS",
            vk::Result::NOT_READY => "VK_NOT_READY",
            vk::Result::TIMEOUT => "VK_TIMEOUT",
            vk::Result::SUBOPTIMAL_KHR => "VK_SUBOPTIMAL_KHR",
            vk::Result::ERROR_OUT_OF_HOST_MEMORY => "VK_ERROR_OUT_OF_HOST_MEMORY",
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
            vk::Result::ERROR_INITIALIZATION_FAILED => "VK_ERROR_INITIALIZATION_FAILED",
            vk::Result::ERROR_DEVICE_LOST => "VK_ERROR_DEVICE_LOST",
            vk::Result::ERROR_MEMORY_MAP_FAILED => "VK_ERROR_MEMORY_MAP_FAILED",
            vk::Result::ERROR_EXTENSION_NOT_PRESENT => "VK_ERROR_EXTENSION_NOT_PRESENT",
            vk::Result::ERROR_FEATURE_NOT_PRESENT => "VK_ERROR_FEATURE_NOT_PRESENT",
            vk::Result::ERROR_INCOMPATIBLE_DRIVER => "VK_ERROR_INCOMPATIBLE_DRIVER",
            vk::Result::ERROR_SURFACE_LOST_KHR => "VK_ERROR_SURFACE_LOST_KHR",
            vk::Result::ERROR_OUT_OF_DATE_KHR => "VK_ERROR_OUT_OF_DATE_KHR",
            vk::Result::ERROR_INVALID_EXTERNAL_HANDLE => "VK_ERROR_INVALID_EXTERNAL_HANDLE",
            _ => "VK_ERROR_UNKNOWN",
        }
    }

    /// Returns the driver-crash tracker bound to this device.
    #[inline]
    #[must_use]
    pub const fn drv_crash(&self) -> &DrvCrashTracker {
        &self.drv_crash
    }

    /// Returns the `VK_KHR_dynamic_rendering` device function table when active
    /// on a Vulkan 1.1/1.2 device.
    #[inline]
    #[must_use]
    pub const fn khr_dynamic_rendering(&self) -> Option<&ash::khr::dynamic_rendering::Device> {
        self.khr_dynamic_rendering.as_ref()
    }

    /// Returns the `VK_KHR_synchronization2` device function table when active
    /// on a Vulkan 1.1/1.2 device.
    #[inline]
    #[must_use]
    pub const fn khr_synchronization2(&self) -> Option<&ash::khr::synchronization2::Device> {
        self.khr_synchronization2.as_ref()
    }

    /// Returns the `VK_KHR_timeline_semaphore` device function table when
    /// active on a Vulkan 1.1 device.
    #[inline]
    #[must_use]
    pub const fn khr_timeline_semaphore(&self) -> Option<&ash::khr::timeline_semaphore::Device> {
        self.khr_timeline_semaphore.as_ref()
    }

    /// Returns the `VK_EXT_external_memory_host` device function table when
    /// active.
    #[inline]
    #[must_use]
    pub const fn ext_external_memory_host(
        &self,
    ) -> Option<&ash::ext::external_memory_host::Device> {
        self.ext_external_memory_host.as_ref()
    }

    /// Returns the `VK_KHR_push_descriptor` device function table when active.
    #[inline]
    #[must_use]
    pub const fn khr_push_descriptor(&self) -> Option<&ash::khr::push_descriptor::Device> {
        self.khr_push_descriptor.as_ref()
    }

    /// Returns the `VK_EXT_vertex_input_dynamic_state` device function table
    /// when active.
    #[inline]
    #[must_use]
    pub const fn ext_vertex_input_dynamic_state(
        &self,
    ) -> Option<&ash::ext::vertex_input_dynamic_state::Device> {
        self.ext_vertex_input_dynamic_state.as_ref()
    }

    /// Returns the `VK_EXT_extended_dynamic_state` device function table when
    /// active.
    #[inline]
    #[must_use]
    pub const fn ext_extended_dynamic_state(
        &self,
    ) -> Option<&ash::ext::extended_dynamic_state::Device> {
        self.ext_extended_dynamic_state.as_ref()
    }

    /// Returns the `VK_EXT_extended_dynamic_state2` device function table when
    /// active.
    #[inline]
    #[must_use]
    pub const fn ext_extended_dynamic_state2(
        &self,
    ) -> Option<&ash::ext::extended_dynamic_state2::Device> {
        self.ext_extended_dynamic_state2.as_ref()
    }

    /// Returns the `VK_EXT_extended_dynamic_state3` device function table when
    /// active.
    #[inline]
    #[must_use]
    pub const fn ext_extended_dynamic_state3(
        &self,
    ) -> Option<&ash::ext::extended_dynamic_state3::Device> {
        self.ext_extended_dynamic_state3.as_ref()
    }
}

impl Drop for VkDevice {
    fn drop(&mut self) {
        if !self.is_lost() {
            let _guard = self.lock_queue();
            // SAFETY: The queue mutex is held and the device is still live;
            // callers drop child resources holding `Arc<VkDevice>` before this
            // `Drop` runs.
            unsafe {
                let _ = self.device.device_wait_idle();
            }
        }
        // SAFETY: `VkDevice` owns both `device` and `instance`, and every child
        // object keeping an `Arc<VkDevice>` has already been dropped.
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn load_vulkan_entry() -> Result<ash::Entry, VkInitError> {
    // SAFETY: Dynamically loading the platform Vulkan loader or bundled MoltenVK via `ash`.
    unsafe { crate::headless::load_entry() }
        .map_err(|e| VkInitError::NoVulkan(format!("loader: {e}")))
}

fn spec_has_minus_vk13(spec: &str) -> bool {
    spec.split([',', ' ']).any(|tok| tok == "-vk13")
}

fn has_ext(available: &[vk::ExtensionProperties], target: &CStr) -> bool {
    available.iter().any(|ext| ext.extension_name_as_c_str().is_ok_and(|name| name == target))
}

fn create_instance(
    entry: &ash::Entry,
    surface_exts: &[CString],
    force11: bool,
) -> Result<(ash::Instance, u32), VkInitError> {
    // SAFETY: `enumerate_instance_version` is a global loader query with no
    // preconditions beyond a valid `ash::Entry`.
    let loader_ver = unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .unwrap_or(vk::API_VERSION_1_0);

    let want_ver = if force11 || loader_ver < vk::API_VERSION_1_3 {
        vk::API_VERSION_1_1
    } else {
        vk::API_VERSION_1_3
    };

    // SAFETY: Global loader query for instance extensions.
    let avail_exts =
        unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();

    let mut ext_ptrs: Vec<*const c_char> = Vec::new();
    for s in surface_exts {
        if !ext_ptrs.iter().any(|&p| {
            // SAFETY: Every pointer in `ext_ptrs` is a valid NUL-terminated C string.
            unsafe { CStr::from_ptr(p) == s.as_c_str() }
        }) {
            ext_ptrs.push(s.as_ptr());
        }
    }

    let mut flags = vk::InstanceCreateFlags::empty();
    let port_enum = ash::khr::portability_enumeration::NAME;
    if has_ext(&avail_exts, port_enum) {
        ext_ptrs.push(port_enum.as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }

    // On macOS and iOS, disable MoltenVK fast math unless the user explicitly set
    // `MVK_CONFIG_FAST_MATH_ENABLED` in the environment.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let mvk_disable_fast_math = std::env::var_os("MVK_CONFIG_FAST_MATH_ENABLED").is_none()
        && has_ext(&avail_exts, ash::ext::layer_settings::NAME);
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    let mvk_disable_fast_math = false;

    if mvk_disable_fast_math {
        ext_ptrs.push(ash::ext::layer_settings::NAME.as_ptr());
    }

    let mvk_fast_math_val: u32 = 0;
    let mvk_layer_name = c"MoltenVK";
    let mvk_setting_name = c"MVK_CONFIG_FAST_MATH_ENABLED";
    let mvk_setting = [vk::LayerSettingEXT {
        p_layer_name: mvk_layer_name.as_ptr(),
        p_setting_name: mvk_setting_name.as_ptr(),
        ty: vk::LayerSettingTypeEXT::UINT32,
        value_count: 1,
        p_values: (&raw const mvk_fast_math_val).cast::<c_void>(),
        _marker: std::marker::PhantomData,
    }];
    let mut layer_settings_ci = vk::LayerSettingsCreateInfoEXT::default().settings(&mvk_setting);

    let app_name = c"xbemu";
    let engine_name = c"xb-gpu";

    let mut try_create = |api_ver: u32| -> Result<ash::Instance, vk::Result> {
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(api_ver);
        let mut ci = vk::InstanceCreateInfo::default()
            .flags(flags)
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs);
        if mvk_disable_fast_math {
            ci = ci.push_next(&mut layer_settings_ci);
        }
        // SAFETY: All pointers in `ci` remain valid for the duration of the call.
        unsafe { entry.create_instance(&ci, None) }
    };

    match try_create(want_ver) {
        Ok(inst) => Ok((inst, want_ver)),
        Err(err) if want_ver > vk::API_VERSION_1_1 => {
            log::warn!(
                target: "gpu",
                "Vulkan 1.3 instance creation failed ({err:?}); falling back to 1.1"
            );
            let inst = try_create(vk::API_VERSION_1_1).map_err(|e| {
                VkInitError::DeviceCreateFailed(e, "vkCreateInstance (1.1 fallback)".to_owned())
            })?;
            Ok((inst, vk::API_VERSION_1_1))
        }
        Err(err) => Err(VkInitError::DeviceCreateFailed(err, "vkCreateInstance".to_owned())),
    }
}

fn find_graphics_queue_family(instance: &ash::Instance, phys: vk::PhysicalDevice) -> Option<u32> {
    // SAFETY: `instance` and `phys` are valid Vulkan handles.
    let families = unsafe { instance.get_physical_device_queue_family_properties(phys) };
    let mut fallback = None;
    for (idx, qf) in families.iter().enumerate() {
        if qf.queue_count == 0 || !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
            continue;
        }
        let Ok(idx_u32) = u32::try_from(idx) else {
            continue;
        };
        if qf.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            return Some(idx_u32);
        }
        if fallback.is_none() {
            fallback = Some(idx_u32);
        }
    }
    fallback
}

fn pick_physical_device(
    instance: &ash::Instance,
    explicit_idx: Option<usize>,
) -> Result<(vk::PhysicalDevice, u32), VkInitError> {
    // SAFETY: `instance` is a valid Vulkan instance.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| VkInitError::NoVulkan(format!("enumerate_physical_devices: {e:?}")))?;
    if devices.is_empty() {
        return Err(VkInitError::NoVulkan("no physical devices found".to_owned()));
    }

    let chosen_idx = explicit_idx
        .or_else(|| std::env::var("XBASED_GPU").ok().and_then(|s| s.trim().parse::<usize>().ok()));
    if let Some(idx) = chosen_idx {
        let Some(&phys) = devices.get(idx) else {
            return Err(VkInitError::NoVulkan(format!(
                "requested GPU index {idx} out of range (found {})",
                devices.len()
            )));
        };
        let qf = find_graphics_queue_family(instance, phys).ok_or_else(|| {
            VkInitError::FloorNotMet(format!("GPU #{idx} has no graphics queue family"))
        })?;
        return Ok((phys, qf));
    }

    let mut best: Option<(u32, vk::PhysicalDevice, u32)> = None;
    for phys in devices {
        let Some(qf) = find_graphics_queue_family(instance, phys) else {
            continue;
        };
        // SAFETY: `instance` and `phys` are valid Vulkan handles.
        let props = unsafe { instance.get_physical_device_properties(phys) };
        let rank = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 4,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            _ => 1,
        };
        if best.is_none_or(|(best_rank, _, _)| rank > best_rank) {
            best = Some((rank, phys, qf));
        }
    }

    best.map(|(_, phys, qf)| (phys, qf))
        .ok_or_else(|| VkInitError::NoVulkan("no GPU with a graphics queue family".to_owned()))
}

struct ProbedDevice {
    props: vk::PhysicalDeviceProperties,
    driver_identity: DriverIdentity,
    driver_props_raw: vk::PhysicalDeviceDriverProperties<'static>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    min_host_ptr_align: u64,
    caps: GpuCaps,
    avail_exts: Vec<vk::ExtensionProperties>,
    port_subset_feat: vk::PhysicalDevicePortabilitySubsetFeaturesKHR<'static>,
    has_port_subset: bool,
    has_eds1_ext: bool,
    has_eds2_ext: bool,
    has_eds3_ext: bool,
    has_gpl_ext: bool,
    has_desc_buf_ext: bool,
    has_maint5_ext: bool,
    has_local_read_ext: bool,
    has_exec_props_ext: bool,
    has_vids_ext: bool,
    has_lva_ext: bool,
    has_cbc_ext: bool,
    has_push_desc_ext: bool,
    has_dyn_render_ext: bool,
    has_sync2_ext: bool,
    has_timeline_ext: bool,
    has_host_ptr_ext: bool,
    has_swapchain_ext: bool,
    has_export_fd_exts: bool,
    has_export_dmabuf_ext: bool,
    has_ahb_exts: bool,
    has_export_win32_exts: bool,
    feat_core: vk::PhysicalDeviceFeatures,
    feat_11_bda: bool,
    feat_11_desc_idx: vk::PhysicalDeviceDescriptorIndexingFeatures<'static>,
    feat_11_host_query_reset: bool,
    feat_11_timeline: bool,
    feat_12: vk::PhysicalDeviceVulkan12Features<'static>,
    vids_uncached: bool,
    has_border_two_samplers: bool,
}

fn format_supports(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    fmt: vk::Format,
    flags: vk::FormatFeatureFlags,
) -> bool {
    // SAFETY: `instance` and `phys` are valid Vulkan handles.
    let fp = unsafe { instance.get_physical_device_format_properties(phys, fmt) };
    fp.optimal_tiling_features.contains(flags)
}

fn probe_physical_device(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    inst_api_ver: u32,
    require_swapchain: bool,
    force11: bool,
) -> Result<ProbedDevice, VkInitError> {
    // SAFETY: `instance` and `phys` are valid Vulkan handles.
    let avail_exts =
        unsafe { instance.enumerate_device_extension_properties(phys) }.map_err(|e| {
            VkInitError::NoVulkan(format!("enumerate_device_extension_properties: {e:?}"))
        })?;

    let has_host_ptr_ext = has_ext(&avail_exts, ash::ext::external_memory_host::NAME);
    let has_port_subset = has_ext(&avail_exts, ash::khr::portability_subset::NAME);
    let has_eds1_ext = has_ext(&avail_exts, ash::ext::extended_dynamic_state::NAME);
    let has_eds2_ext = has_ext(&avail_exts, ash::ext::extended_dynamic_state2::NAME);
    let has_eds3_ext = has_ext(&avail_exts, ash::ext::extended_dynamic_state3::NAME);
    let has_gpl_ext = has_ext(&avail_exts, ash::ext::graphics_pipeline_library::NAME);
    let has_desc_buf_ext = has_ext(&avail_exts, ash::ext::descriptor_buffer::NAME);
    let has_maint5_ext = has_ext(&avail_exts, ash::khr::maintenance5::NAME);
    let has_local_read_ext = has_ext(&avail_exts, ash::khr::dynamic_rendering_local_read::NAME);
    let has_exec_props_ext = has_ext(&avail_exts, ash::khr::pipeline_executable_properties::NAME);
    let has_vids_ext = has_ext(&avail_exts, ash::ext::vertex_input_dynamic_state::NAME);
    let has_lva_ext = has_ext(&avail_exts, VK_EXT_LEGACY_VERTEX_ATTRIBUTES_NAME);
    let has_cbc_ext = has_ext(&avail_exts, ash::ext::custom_border_color::NAME);
    let has_push_desc_ext = has_ext(&avail_exts, ash::khr::push_descriptor::NAME);
    let has_dyn_render_ext = has_ext(&avail_exts, ash::khr::dynamic_rendering::NAME);
    let has_sync2_ext = has_ext(&avail_exts, ash::khr::synchronization2::NAME);
    let has_timeline_ext = has_ext(&avail_exts, ash::khr::timeline_semaphore::NAME);
    let has_swapchain_ext = has_ext(&avail_exts, ash::khr::swapchain::NAME);
    let has_export_fd_exts = cfg!(unix)
        && has_ext(&avail_exts, ash::khr::external_memory_fd::NAME)
        && has_ext(&avail_exts, ash::khr::external_semaphore_fd::NAME);
    let has_export_dmabuf_ext = cfg!(unix)
        && has_export_fd_exts
        && has_ext(&avail_exts, ash::ext::external_memory_dma_buf::NAME);
    let has_ahb_exts = cfg!(target_os = "android")
        && has_ext(&avail_exts, ash::android::external_memory_android_hardware_buffer::NAME)
        && has_ext(&avail_exts, ash::ext::queue_family_foreign::NAME)
        && has_ext(&avail_exts, ash::khr::external_semaphore_fd::NAME);
    let has_export_win32_exts = cfg!(windows)
        && has_ext(&avail_exts, ash::khr::external_memory_win32::NAME)
        && has_ext(&avail_exts, ash::khr::external_semaphore_win32::NAME);

    // Query physical device properties + ID + driver + host-pointer + bindless + CBC limits.
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut drv_props = vk::PhysicalDeviceDriverProperties::default();
    let mut host_ptr_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut cbc_props = vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
    let mut props_12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut props2 =
        vk::PhysicalDeviceProperties2::default().push_next(&mut id_props).push_next(&mut drv_props);
    if has_host_ptr_ext {
        props2 = props2.push_next(&mut host_ptr_props);
    }
    if has_cbc_ext {
        props2 = props2.push_next(&mut cbc_props);
    }
    if !force11 && inst_api_ver >= vk::API_VERSION_1_2 {
        props2 = props2.push_next(&mut props_12);
    } else if has_ext(&avail_exts, ash::ext::descriptor_indexing::NAME) {
        props2 = props2.push_next(&mut desc_idx_props);
    }
    // SAFETY: `props2` and its chained structures stay alive across the call.
    unsafe {
        instance.get_physical_device_properties2(phys, &mut props2);
    }

    let props = props2.properties;
    // SAFETY: `instance` and `phys` are valid Vulkan handles.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };

    let vk13 =
        !force11 && inst_api_ver >= vk::API_VERSION_1_3 && props.api_version >= vk::API_VERSION_1_3;

    // Query device features.
    let mut feat_12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut feat_13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut feat_desc_idx = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
    let mut feat_timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut feat_hqr = vk::PhysicalDeviceHostQueryResetFeatures::default();
    let mut feat_bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    let mut feat_dyn_render = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    let mut feat_sync2 = vk::PhysicalDeviceSynchronization2Features::default();
    let mut feat_vids = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
    let mut feat_lva = PhysicalDeviceLegacyVertexAttributesFeaturesExt::default();
    let mut feat_cbc = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
    let mut feat_eds1 = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
    let mut feat_eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    let mut feat_eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut feat_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
    let mut feat_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    let mut feat_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let mut feat_local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
    let mut feat_exec_props = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut feat_port_subset = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();

    let mut feat2 = vk::PhysicalDeviceFeatures2::default();
    if vk13 {
        feat2 = feat2.push_next(&mut feat_12).push_next(&mut feat_13);
    } else {
        if has_ext(&avail_exts, ash::ext::descriptor_indexing::NAME) {
            feat2 = feat2.push_next(&mut feat_desc_idx);
        }
        if has_timeline_ext {
            feat2 = feat2.push_next(&mut feat_timeline);
        }
        if has_ext(&avail_exts, ash::ext::host_query_reset::NAME) {
            feat2 = feat2.push_next(&mut feat_hqr);
        }
        if has_ext(&avail_exts, ash::khr::buffer_device_address::NAME) {
            feat2 = feat2.push_next(&mut feat_bda);
        }
        if has_dyn_render_ext {
            feat2 = feat2.push_next(&mut feat_dyn_render);
        }
        if has_sync2_ext {
            feat2 = feat2.push_next(&mut feat_sync2);
        }
        if has_eds1_ext {
            feat2 = feat2.push_next(&mut feat_eds1);
        }
        if has_eds2_ext {
            feat2 = feat2.push_next(&mut feat_eds2);
        }
    }
    if has_vids_ext {
        feat2 = feat2.push_next(&mut feat_vids);
    }
    if has_cbc_ext {
        feat2 = feat2.push_next(&mut feat_cbc);
    }
    if has_eds3_ext {
        feat2 = feat2.push_next(&mut feat_eds3);
    }
    if has_gpl_ext {
        feat2 = feat2.push_next(&mut feat_gpl);
    }
    if has_desc_buf_ext {
        feat2 = feat2.push_next(&mut feat_desc_buf);
    }
    if has_maint5_ext {
        feat2 = feat2.push_next(&mut feat_maint5);
    }
    if has_local_read_ext {
        feat2 = feat2.push_next(&mut feat_local_read);
    }
    if has_exec_props_ext {
        feat2 = feat2.push_next(&mut feat_exec_props);
    }
    if has_port_subset {
        feat2 = feat2.push_next(&mut feat_port_subset);
    }
    if has_lva_ext {
        feat_lva.p_next = feat2.p_next;
        feat2.p_next = (&raw mut feat_lva).cast::<c_void>();
    }

    // SAFETY: All chained feature structs stay alive across the query.
    unsafe {
        instance.get_physical_device_features2(phys, &mut feat2);
    }

    let core_f = feat2.features;
    let sampled_filter =
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    let bc_want = sampled_filter | vk::FormatFeatureFlags::TRANSFER_DST;
    let bc_ok = core_f.texture_compression_bc == vk::TRUE
        || (format_supports(instance, phys, vk::Format::BC1_RGBA_UNORM_BLOCK, bc_want)
            && format_supports(instance, phys, vk::Format::BC2_UNORM_BLOCK, bc_want)
            && format_supports(instance, phys, vk::Format::BC3_UNORM_BLOCK, bc_want));
    let x4444_ok =
        format_supports(instance, phys, vk::Format::A4R4G4B4_UNORM_PACK16, sampled_filter);
    let ds_want =
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    let ds_lin = ds_want | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    let d24s8_ok = format_supports(instance, phys, vk::Format::D24_UNORM_S8_UINT, ds_want)
        && (format_supports(instance, phys, vk::Format::D24_UNORM_S8_UINT, ds_lin)
            || !format_supports(instance, phys, vk::Format::D32_SFLOAT_S8_UINT, ds_lin));
    let r16_color_attach = format_supports(
        instance,
        phys,
        vk::Format::R16_UNORM,
        vk::FormatFeatureFlags::COLOR_ATTACHMENT,
    );
    // SAFETY: `instance` and `phys` are valid Vulkan handles.
    let sscaled_fp =
        unsafe { instance.get_physical_device_format_properties(phys, vk::Format::R16G16_SSCALED) };
    let sscaled_ok = sscaled_fp.buffer_features.contains(vk::FormatFeatureFlags::VERTEX_BUFFER);

    let lim = props.limits;
    let (l_img, l_set_img, l_smp, l_set_smp) = if vk13 {
        (
            props_12.max_per_stage_descriptor_update_after_bind_sampled_images,
            props_12.max_descriptor_set_update_after_bind_sampled_images,
            props_12.max_per_stage_descriptor_update_after_bind_samplers,
            props_12.max_descriptor_set_update_after_bind_samplers,
        )
    } else {
        (
            desc_idx_props.max_per_stage_descriptor_update_after_bind_sampled_images,
            desc_idx_props.max_descriptor_set_update_after_bind_sampled_images,
            desc_idx_props.max_per_stage_descriptor_update_after_bind_samplers,
            desc_idx_props.max_descriptor_set_update_after_bind_samplers,
        )
    };
    let bindless_limits_ok = l_img >= MAX_IMAGES * 3
        && l_set_img >= MAX_IMAGES * 3
        && l_smp >= MAX_SAMPLERS
        && l_set_smp >= MAX_SAMPLERS;

    let (bindless_feats_ok, timeline_ok, hqr_ok, bda_ok, dyn_render_ok, sync2_ok) = if vk13 {
        let di = feat_12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && feat_12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
            && feat_12.descriptor_binding_partially_bound == vk::TRUE
            && feat_12.runtime_descriptor_array == vk::TRUE;
        (
            di,
            feat_12.timeline_semaphore == vk::TRUE,
            feat_12.host_query_reset == vk::TRUE,
            feat_12.buffer_device_address == vk::TRUE,
            feat_13.dynamic_rendering == vk::TRUE,
            feat_13.synchronization2 == vk::TRUE,
        )
    } else {
        let di = feat_desc_idx.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && feat_desc_idx.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
            && feat_desc_idx.descriptor_binding_partially_bound == vk::TRUE
            && feat_desc_idx.runtime_descriptor_array == vk::TRUE;
        (
            di,
            feat_timeline.timeline_semaphore == vk::TRUE,
            feat_hqr.host_query_reset == vk::TRUE,
            feat_bda.buffer_device_address == vk::TRUE,
            feat_dyn_render.dynamic_rendering == vk::TRUE,
            feat_sync2.synchronization2 == vk::TRUE,
        )
    };

    let is_moltenvk = drv_props.driver_id == vk::DriverId::MOLTENVK;
    let lod_bias_ok =
        if has_port_subset { feat_port_subset.sampler_mip_lod_bias == vk::TRUE } else { true };
    let bindless_ok = bindless_limits_ok && bindless_feats_ok && !is_moltenvk && lod_bias_ok;
    let has_border_two_samplers = l_smp >= 2 * MAX_SAMPLERS && l_set_smp >= 2 * MAX_SAMPLERS;
    let zinv_ok = matches!(
        drv_props.driver_id,
        vk::DriverId::NVIDIA_PROPRIETARY
            | vk::DriverId::MESA_NVK
            | vk::DriverId::AMD_PROPRIETARY
            | vk::DriverId::AMD_OPEN_SOURCE
            | vk::DriverId::MESA_RADV
    );
    let logic_op_ok = core_f.logic_op == vk::TRUE;

    // Zero-copy guest RAM import via VK_EXT_external_memory_host assumes
    // hardware CPU/GPU cache coherence (as on x86_64 iGPUs). On AArch64 /
    // Android SoCs, imported host allocations are not cache-snooped by the GPU
    // and BarrierHost::cache_clean is not wired up, causing stale reads.
    let host_ptr_ok = has_host_ptr_ext
        && !cfg!(target_os = "android")
        && !cfg!(target_arch = "aarch64")
        && props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
        && std::env::var_os("XBEMU_GPU_RAM_COPY").is_none();

    let driver_name = drv_props
        .driver_name_as_c_str()
        .map(CStr::to_string_lossy)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default();
    let driver_info = drv_props
        .driver_info_as_c_str()
        .map(CStr::to_string_lossy)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default();

    let driver_identity = DriverIdentity {
        driver_id: drv_props.driver_id,
        driver_name,
        driver_info,
        conformance_version: drv_props.conformance_version,
    };

    let driver_props_raw = vk::PhysicalDeviceDriverProperties {
        driver_id: drv_props.driver_id,
        driver_name: drv_props.driver_name,
        driver_info: drv_props.driver_info,
        conformance_version: drv_props.conformance_version,
        ..Default::default()
    };

    let bans_env = std::env::var("XBASED_HLE_BANS").ok();
    let bans = detect_driver_bans(
        props.vendor_id,
        props.driver_version,
        cfg!(windows),
        bans_env.as_deref(),
    );
    if bans.vids {
        log::info!(target: "gpu", "vk: vertex_input_dynamic_state disabled by driver ban");
    }
    if bans.eds1 {
        log::info!(target: "gpu", "vk: extended_dynamic_state disabled by driver ban");
    }
    if bans.inpass {
        log::info!(target: "gpu", "vk: in-pass target reads disabled by driver ban");
    }
    if bans.vfmt3 {
        log::info!(target: "gpu", "vk: 3-component 8/16-bit vertex formats disabled by driver ban");
    }

    let vids_ok = !bans.vids && has_vids_ext && feat_vids.vertex_input_dynamic_state == vk::TRUE;
    let local_read_ok = !bans.inpass
        && vk13
        && has_local_read_ext
        && feat_local_read.dynamic_rendering_local_read == vk::TRUE;
    let cbc_any_ok = has_cbc_ext
        && feat_cbc.custom_border_colors == vk::TRUE
        && feat_cbc.custom_border_color_without_format == vk::TRUE
        && cbc_props.max_custom_border_color_samplers >= MAX_SAMPLERS;
    let mut caps = GpuCaps {
        floor_ok: true,
        missing: String::new(),
        bc: bc_ok,
        vids: vids_ok,
        legacy_vattr: vids_ok && has_lva_ext && feat_lva.legacy_vertex_attributes == vk::TRUE,
        push: lim.max_push_constants_size >= PUSH_BYTES,
        push_desc: has_push_desc_ext,
        cbc: has_cbc_ext && feat_cbc.custom_border_colors == vk::TRUE,
        cbc_any: cbc_any_ok,
        x4444: x4444_ok,
        bindless: bindless_ok,
        depth_clamp: core_f.depth_clamp == vk::TRUE,
        d24s8: d24s8_ok,
        vfmt3: !bans.vfmt3,
        bda: bda_ok,
        ahb: has_ahb_exts,
        host_ptr: host_ptr_ok,
        can_export_fd: has_export_fd_exts,
        can_export_dmabuf: has_export_dmabuf_ext,
        device_uuid: id_props.device_uuid,
        driver_uuid: id_props.driver_uuid,
        vk13,
        dyn_render: dyn_render_ok,
        sync2: sync2_ok,
        eds1: !bans.eds1
            && (vk13 || (has_eds1_ext && feat_eds1.extended_dynamic_state == vk::TRUE)),
        eds2: vk13 || (has_eds2_ext && feat_eds2.extended_dynamic_state2 == vk::TRUE),
        gpl: vk13 && has_gpl_ext && feat_gpl.graphics_pipeline_library == vk::TRUE,
        eds3: vk13
            && has_eds3_ext
            && feat_eds3.extended_dynamic_state3_color_blend_enable == vk::TRUE
            && feat_eds3.extended_dynamic_state3_color_blend_equation == vk::TRUE
            && feat_eds3.extended_dynamic_state3_color_write_mask == vk::TRUE
            && feat_eds3.extended_dynamic_state3_logic_op_enable == vk::TRUE,
        descriptor_buffer: has_desc_buf_ext && feat_desc_buf.descriptor_buffer == vk::TRUE,
        maint5: has_maint5_ext && feat_maint5.maintenance5 == vk::TRUE,
        sscaled: sscaled_ok,
        local_read: local_read_ok,
        fbfetch: !bans.inpass
            && dyn_render_ok
            && local_read_ok
            && std::env::var_os("XBASED_HLE_NO_FBFETCH").is_none(),
        exec_props: has_exec_props_ext && feat_exec_props.pipeline_executable_info == vk::TRUE,
        aniso: core_f.sampler_anisotropy == vk::TRUE,
        host_query_reset: hqr_ok,
        occl_precise: core_f.occlusion_query_precise == vk::TRUE,
        wide_lines: core_f.wide_lines == vk::TRUE,
        fill_lines: core_f.fill_mode_non_solid == vk::TRUE,
        cache_control: vk13 && feat_13.pipeline_creation_cache_control == vk::TRUE,
        swapchain: require_swapchain && has_swapchain_ext,
        share: has_export_win32_exts,
        portability_subset: has_port_subset,
        luid: id_props.device_luid,
        luid_valid: id_props.device_luid_valid == vk::TRUE,
        max_lod_bias: lim.max_sampler_lod_bias,
        max_aniso: if core_f.sampler_anisotropy == vk::TRUE {
            lim.max_sampler_anisotropy
        } else {
            0.0
        },
        r16_color_attach,
        timeline_semaphore: timeline_ok,
        zinv: zinv_ok,
        lod_bias: lod_bias_ok,
        border_two: !cbc_any_ok && bindless_ok && has_border_two_samplers,
        logic_op: logic_op_ok,
    };

    // Strip any `p_next` pointers on copied feature structs so they can safely
    // be re-chained at `vkCreateDevice` time.
    feat_port_subset.p_next = std::ptr::null_mut();
    feat_desc_idx.p_next = std::ptr::null_mut();
    feat_12.p_next = std::ptr::null_mut();

    // Check mandatory floor requirements.
    let mut missing = Vec::new();
    if lim.max_bound_descriptor_sets < 4 {
        missing.push("maxBoundDescriptorSets<4");
    }
    if core_f.large_points != vk::TRUE {
        missing.push("largePoints");
    }
    if !caps.bindless && core_f.shader_sampled_image_array_dynamic_indexing != vk::TRUE {
        missing.push("shaderSampledImageArrayDynamicIndexing");
    }
    if caps.vk13 {
        if !caps.sync2 {
            missing.push("synchronization2");
        }
        if !caps.dyn_render {
            missing.push("dynamicRendering");
        }
    }
    if !missing.is_empty() {
        caps.floor_ok = false;
        caps.missing = missing.join(", ");
    }

    Ok(ProbedDevice {
        props,
        driver_identity,
        driver_props_raw,
        mem_props,
        min_host_ptr_align: host_ptr_props.min_imported_host_pointer_alignment,
        caps,
        avail_exts,
        port_subset_feat: feat_port_subset,
        has_port_subset,
        has_eds1_ext,
        has_eds2_ext,
        has_eds3_ext,
        has_gpl_ext,
        has_desc_buf_ext,
        has_maint5_ext,
        has_local_read_ext,
        has_exec_props_ext,
        has_vids_ext,
        has_lva_ext,
        has_cbc_ext,
        has_push_desc_ext,
        has_dyn_render_ext,
        has_sync2_ext,
        has_timeline_ext,
        has_host_ptr_ext,
        has_swapchain_ext,
        has_export_fd_exts,
        has_export_dmabuf_ext,
        has_ahb_exts,
        has_export_win32_exts,
        feat_core: core_f,
        feat_11_bda: bda_ok,
        feat_11_desc_idx: feat_desc_idx,
        feat_11_host_query_reset: hqr_ok,
        feat_11_timeline: timeline_ok,
        feat_12,
        vids_uncached: bans.vids_uncached,
        has_border_two_samplers,
    })
}

struct InstanceCleanup(Option<ash::Instance>);

impl Drop for InstanceCleanup {
    fn drop(&mut self) {
        if let Some(inst) = self.0.take() {
            // SAFETY: No logical device remains alive on `inst` when this
            // cleanup guard drops on an initialization error path.
            unsafe {
                inst.destroy_instance(None);
            }
        }
    }
}

fn init_device_on_instance(
    entry: ash::Entry,
    instance: ash::Instance,
    api_version: u32,
    config: VkDeviceConfig,
    caps_spec: Option<String>,
    force11: bool,
) -> Result<VkDevice, VkInitError> {
    let mut inst_guard = InstanceCleanup(Some(instance));
    let instance_ref = inst_guard.0.as_ref().expect("instance present");

    let (phys, queue_family) = pick_physical_device(instance_ref, config.gpu_index)?;

    let mut probed =
        probe_physical_device(instance_ref, phys, api_version, config.require_swapchain, force11)?;

    if let Some(ref spec) = caps_spec {
        probed.caps.apply_caps_override(spec);
        probed.caps.border_two =
            !probed.caps.cbc_any && probed.caps.bindless && probed.has_border_two_samplers;
    }

    if !probed.caps.floor_ok {
        return Err(VkInitError::FloorNotMet(probed.caps.missing.clone()));
    }

    let quirks_spec =
        config.quirks_override.clone().or_else(|| std::env::var("XBASED_HLE_QUIRKS").ok());
    let (quirks, default_quirks) = detect_quirks_with_override_for(
        &probed.props,
        &probed.driver_props_raw,
        probed.caps.legacy_vattr,
        quirks_spec.as_deref(),
    );

    // Disable push descriptors on devices whose quirk forbids them.
    if quirks.contains(GpuQuirks::NO_PUSH_DESC) {
        probed.caps.push_desc = false;
    }

    // Build device extension list; keep optional Unix FD export extensions last
    // so we can drop them and retry cleanly if `vkCreateDevice` rejects them.
    let mut dev_exts: Vec<*const c_char> = Vec::new();
    let push_ext = |list: &mut Vec<*const c_char>, name: &CStr| {
        let ptr = name.as_ptr();
        if !list.iter().any(|&p| {
            // SAFETY: Every pointer in `list` is a static C string constant.
            unsafe { CStr::from_ptr(p) == name }
        }) {
            list.push(ptr);
        }
    };

    if probed.caps.swapchain && probed.has_swapchain_ext {
        push_ext(&mut dev_exts, ash::khr::swapchain::NAME);
    }
    if probed.has_port_subset {
        push_ext(&mut dev_exts, ash::khr::portability_subset::NAME);
    }
    if !probed.caps.vk13 {
        if probed.caps.dyn_render && probed.has_dyn_render_ext {
            push_ext(&mut dev_exts, ash::khr::dynamic_rendering::NAME);
        }
        if probed.caps.sync2 && probed.has_sync2_ext {
            push_ext(&mut dev_exts, ash::khr::synchronization2::NAME);
        }
        if probed.caps.timeline_semaphore && probed.has_timeline_ext {
            push_ext(&mut dev_exts, ash::khr::timeline_semaphore::NAME);
        }
        if probed.caps.bindless && has_ext(&probed.avail_exts, ash::ext::descriptor_indexing::NAME)
        {
            push_ext(&mut dev_exts, ash::ext::descriptor_indexing::NAME);
        }
        if probed.caps.host_query_reset
            && has_ext(&probed.avail_exts, ash::ext::host_query_reset::NAME)
        {
            push_ext(&mut dev_exts, ash::ext::host_query_reset::NAME);
        }
        if probed.caps.bda && has_ext(&probed.avail_exts, ash::khr::buffer_device_address::NAME) {
            push_ext(&mut dev_exts, ash::khr::buffer_device_address::NAME);
        }
        if probed.caps.eds1 && probed.has_eds1_ext {
            push_ext(&mut dev_exts, ash::ext::extended_dynamic_state::NAME);
        }
        if probed.caps.eds2 && probed.has_eds2_ext {
            push_ext(&mut dev_exts, ash::ext::extended_dynamic_state2::NAME);
        }
    }
    if probed.caps.vids && probed.has_vids_ext {
        push_ext(&mut dev_exts, ash::ext::vertex_input_dynamic_state::NAME);
    }
    if probed.caps.legacy_vattr && probed.has_lva_ext {
        push_ext(&mut dev_exts, VK_EXT_LEGACY_VERTEX_ATTRIBUTES_NAME);
    }
    if probed.caps.push_desc && probed.has_push_desc_ext {
        push_ext(&mut dev_exts, ash::khr::push_descriptor::NAME);
    }
    if probed.caps.cbc && probed.has_cbc_ext {
        push_ext(&mut dev_exts, ash::ext::custom_border_color::NAME);
    }
    if probed.caps.eds3 && probed.has_eds3_ext {
        push_ext(&mut dev_exts, ash::ext::extended_dynamic_state3::NAME);
    }
    if probed.caps.gpl && probed.has_gpl_ext {
        push_ext(&mut dev_exts, ash::ext::graphics_pipeline_library::NAME);
        if has_ext(&probed.avail_exts, ash::khr::pipeline_library::NAME) {
            push_ext(&mut dev_exts, ash::khr::pipeline_library::NAME);
        }
    }
    if probed.caps.descriptor_buffer && probed.has_desc_buf_ext {
        push_ext(&mut dev_exts, ash::ext::descriptor_buffer::NAME);
    }
    if probed.caps.maint5 && probed.has_maint5_ext {
        push_ext(&mut dev_exts, ash::khr::maintenance5::NAME);
    }
    if probed.caps.local_read && probed.has_local_read_ext {
        push_ext(&mut dev_exts, ash::khr::dynamic_rendering_local_read::NAME);
    }
    if probed.caps.exec_props && probed.has_exec_props_ext {
        push_ext(&mut dev_exts, ash::khr::pipeline_executable_properties::NAME);
    }
    if probed.caps.host_ptr && probed.has_host_ptr_ext {
        push_ext(&mut dev_exts, ash::ext::external_memory_host::NAME);
    }
    if probed.caps.share && probed.has_export_win32_exts {
        push_ext(&mut dev_exts, ash::khr::external_memory_win32::NAME);
        push_ext(&mut dev_exts, ash::khr::external_semaphore_win32::NAME);
    }

    let base_ext_count = dev_exts.len();
    let export_fd_appended = probed.caps.can_export_fd && probed.has_export_fd_exts;
    if export_fd_appended {
        push_ext(&mut dev_exts, ash::khr::external_memory_fd::NAME);
        push_ext(&mut dev_exts, ash::khr::external_semaphore_fd::NAME);
        if probed.caps.can_export_dmabuf && probed.has_export_dmabuf_ext {
            push_ext(&mut dev_exts, ash::ext::external_memory_dma_buf::NAME);
        }
    }
    #[cfg(target_os = "macos")]
    for name in
        forge_gpu_picture::extensions(|name| has_ext(&probed.avail_exts, name)).unwrap_or(&[])
    {
        push_ext(&mut dev_exts, name);
    }
    let ahb_appended = probed.caps.ahb && probed.has_ahb_exts;
    if ahb_appended {
        push_ext(&mut dev_exts, ash::android::external_memory_android_hardware_buffer::NAME);
        push_ext(&mut dev_exts, ash::ext::queue_family_foreign::NAME);
        push_ext(&mut dev_exts, ash::khr::external_semaphore_fd::NAME);
    }

    let enabled_core = vk::PhysicalDeviceFeatures {
        large_points: vk::TRUE,
        independent_blend: probed.feat_core.independent_blend,
        logic_op: vk::Bool32::from(probed.caps.logic_op),
        depth_clamp: vk::Bool32::from(probed.caps.depth_clamp),
        fill_mode_non_solid: vk::Bool32::from(probed.caps.fill_lines),
        wide_lines: vk::Bool32::from(probed.caps.wide_lines),
        sampler_anisotropy: vk::Bool32::from(probed.caps.aniso),
        texture_compression_bc: probed.feat_core.texture_compression_bc,
        occlusion_query_precise: vk::Bool32::from(probed.caps.occl_precise),
        shader_sampled_image_array_dynamic_indexing: probed
            .feat_core
            .shader_sampled_image_array_dynamic_indexing,
        fragment_stores_and_atomics: probed.feat_core.fragment_stores_and_atomics,
        shader_clip_distance: probed.feat_core.shader_clip_distance,
        ..Default::default()
    };

    let create_logical = |exts: &[*const c_char]| -> Result<ash::Device, vk::Result> {
        let queue_prio = [1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_prio)];

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_sampled_image_array_non_uniform_indexing(probed.caps.bindless)
            .descriptor_binding_sampled_image_update_after_bind(probed.caps.bindless)
            .descriptor_binding_partially_bound(probed.caps.bindless)
            .runtime_descriptor_array(probed.caps.bindless)
            .timeline_semaphore(probed.caps.timeline_semaphore)
            .host_query_reset(probed.caps.host_query_reset)
            .buffer_device_address(probed.caps.bda);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(probed.caps.dyn_render)
            .synchronization2(probed.caps.sync2)
            .pipeline_creation_cache_control(probed.caps.cache_control);

        let mut f_di = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .shader_sampled_image_array_non_uniform_indexing(probed.caps.bindless)
            .descriptor_binding_sampled_image_update_after_bind(probed.caps.bindless)
            .descriptor_binding_partially_bound(probed.caps.bindless)
            .runtime_descriptor_array(probed.caps.bindless);
        let mut f_tl = vk::PhysicalDeviceTimelineSemaphoreFeatures::default()
            .timeline_semaphore(probed.caps.timeline_semaphore);
        let mut f_hqr = vk::PhysicalDeviceHostQueryResetFeatures::default()
            .host_query_reset(probed.caps.host_query_reset);
        let mut f_bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
            .buffer_device_address(probed.caps.bda);
        let mut f_dr = vk::PhysicalDeviceDynamicRenderingFeatures::default()
            .dynamic_rendering(probed.caps.dyn_render);
        let mut f_s2 = vk::PhysicalDeviceSynchronization2Features::default()
            .synchronization2(probed.caps.sync2);
        let mut f_vids = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default()
            .vertex_input_dynamic_state(true);
        let mut f_lva = PhysicalDeviceLegacyVertexAttributesFeaturesExt {
            legacy_vertex_attributes: vk::TRUE,
            ..Default::default()
        };
        let mut f_cbc = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(true)
            .custom_border_color_without_format(probed.caps.cbc_any);
        let mut f_eds1 = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default()
            .extended_dynamic_state(true);
        let mut f_eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
            .extended_dynamic_state2(true);
        let mut f_eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_color_blend_enable(true)
            .extended_dynamic_state3_color_blend_equation(true)
            .extended_dynamic_state3_color_write_mask(true)
            .extended_dynamic_state3_logic_op_enable(true);
        let mut f_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(true);
        let mut f_db =
            vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut f_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut f_lr = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
            .dynamic_rendering_local_read(true);
        let mut f_ep = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
            .pipeline_executable_info(true);
        let mut f_port = probed.port_subset_feat;

        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_extension_names(exts)
            .enabled_features(&enabled_core);

        if probed.caps.vk13 {
            dci = dci.push_next(&mut f12).push_next(&mut f13);
        } else {
            if probed.caps.bindless && probed.feat_11_desc_idx.runtime_descriptor_array == vk::TRUE
            {
                dci = dci.push_next(&mut f_di);
            }
            if probed.caps.timeline_semaphore && probed.feat_11_timeline {
                dci = dci.push_next(&mut f_tl);
            }
            if probed.caps.host_query_reset && probed.feat_11_host_query_reset {
                dci = dci.push_next(&mut f_hqr);
            }
            if probed.caps.bda && probed.feat_11_bda {
                dci = dci.push_next(&mut f_bda);
            }
            if probed.caps.dyn_render && probed.has_dyn_render_ext {
                dci = dci.push_next(&mut f_dr);
            }
            if probed.caps.sync2 && probed.has_sync2_ext {
                dci = dci.push_next(&mut f_s2);
            }
            if probed.caps.eds1 && probed.has_eds1_ext {
                dci = dci.push_next(&mut f_eds1);
            }
            if probed.caps.eds2 && probed.has_eds2_ext {
                dci = dci.push_next(&mut f_eds2);
            }
        }
        if probed.caps.vids && probed.has_vids_ext {
            dci = dci.push_next(&mut f_vids);
        }
        if probed.caps.cbc && probed.has_cbc_ext {
            dci = dci.push_next(&mut f_cbc);
        }
        if probed.caps.eds3 && probed.has_eds3_ext {
            dci = dci.push_next(&mut f_eds3);
        }
        if probed.caps.gpl && probed.has_gpl_ext {
            dci = dci.push_next(&mut f_gpl);
        }
        if probed.caps.descriptor_buffer && probed.has_desc_buf_ext {
            dci = dci.push_next(&mut f_db);
        }
        if probed.caps.maint5 && probed.has_maint5_ext {
            dci = dci.push_next(&mut f_m5);
        }
        if probed.caps.local_read && probed.has_local_read_ext {
            dci = dci.push_next(&mut f_lr);
        }
        if probed.caps.exec_props && probed.has_exec_props_ext {
            dci = dci.push_next(&mut f_ep);
        }
        if probed.has_port_subset {
            dci = dci.push_next(&mut f_port);
        }
        if probed.caps.legacy_vattr && probed.has_lva_ext {
            f_lva.p_next = dci.p_next.cast_mut();
            dci.p_next = (&raw const f_lva).cast::<c_void>();
        }

        // SAFETY: All pointers in `dci` remain valid for the duration of the call.
        unsafe { instance_ref.create_device(phys, &dci, None) }
    };

    let mut final_exts_len = dev_exts.len();
    let device = match create_logical(&dev_exts) {
        Ok(d) => d,
        Err(err) if export_fd_appended || ahb_appended => {
            log::warn!(
                target: "gpu",
                "vkCreateDevice failed with external export extensions ({err:?}); retrying without external export"
            );
            probed.caps.can_export_fd = false;
            probed.caps.can_export_dmabuf = false;
            probed.caps.ahb = false;
            final_exts_len = base_ext_count;
            create_logical(&dev_exts[..base_ext_count]).map_err(|e2| {
                VkInitError::DeviceCreateFailed(
                    e2,
                    "vkCreateDevice (no external export)".to_owned(),
                )
            })?
        }
        Err(err) => {
            return Err(VkInitError::DeviceCreateFailed(err, "vkCreateDevice".to_owned()));
        }
    };
    let shader_mark = if probed.vids_uncached {
        compute_shader_mark(&dev_exts[..final_exts_len], &enabled_core)
    } else {
        0
    };

    // Device creation succeeded; transfer ownership of `instance` out of the
    // cleanup guard into `VkDevice`.
    let instance = inst_guard.0.take().expect("instance present");

    // SAFETY: `queue_family` was requested with count 1 in `DeviceCreateInfo`.
    let queue = unsafe { device.get_device_queue(queue_family, 0) };

    let khr_dynamic_rendering =
        (!probed.caps.vk13 && probed.caps.dyn_render && probed.has_dyn_render_ext)
            .then(|| ash::khr::dynamic_rendering::Device::new(&instance, &device));
    let khr_synchronization2 = (!probed.caps.vk13 && probed.caps.sync2 && probed.has_sync2_ext)
        .then(|| ash::khr::synchronization2::Device::new(&instance, &device));
    let khr_timeline_semaphore =
        (!probed.caps.vk13 && probed.caps.timeline_semaphore && probed.has_timeline_ext)
            .then(|| ash::khr::timeline_semaphore::Device::new(&instance, &device));
    let ext_external_memory_host = (probed.caps.host_ptr && probed.has_host_ptr_ext)
        .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
    let khr_push_descriptor = (probed.caps.push_desc && probed.has_push_desc_ext)
        .then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
    let ext_vertex_input_dynamic_state = (probed.caps.vids && probed.has_vids_ext)
        .then(|| ash::ext::vertex_input_dynamic_state::Device::new(&instance, &device));
    let ext_extended_dynamic_state = (!probed.caps.vk13 && probed.caps.eds1 && probed.has_eds1_ext)
        .then(|| ash::ext::extended_dynamic_state::Device::new(&instance, &device));
    let ext_extended_dynamic_state2 =
        (!probed.caps.vk13 && probed.caps.eds2 && probed.has_eds2_ext)
            .then(|| ash::ext::extended_dynamic_state2::Device::new(&instance, &device));
    let ext_extended_dynamic_state3 = (probed.caps.eds3 && probed.has_eds3_ext)
        .then(|| ash::ext::extended_dynamic_state3::Device::new(&instance, &device));

    let fp = format!(
        "{:04x}:{:04x}:{:08x}:{}:{}",
        probed.props.vendor_id,
        probed.props.device_id,
        probed.props.driver_version,
        probed.driver_identity.driver_name,
        probed.driver_identity.driver_info,
    );
    let drv_crash = DrvCrashTracker::new(config.crash_dir, fp);
    log::debug!(
        target: "gpu",
        "vk: {} ({:?}, {}) quirks={} bc={} vids={} lva={} eds1={} eds2={} bindless={} host_ptr={}",
        probed.driver_identity.driver_name,
        probed.driver_identity.driver_id,
        probed.driver_identity.driver_info,
        quirks.format_names(),
        probed.caps.bc,
        probed.caps.vids,
        probed.caps.legacy_vattr,
        probed.caps.eds1,
        probed.caps.eds2,
        probed.caps.bindless,
        probed.caps.host_ptr,
    );

    Ok(VkDevice {
        entry,
        instance,
        physical: phys,
        device,
        queue,
        queue_family,
        queue_lock: Mutex::new(()),
        queue_wait_ns: AtomicU64::new(0),
        props: probed.props,
        driver_identity: probed.driver_identity,
        mem_props: probed.mem_props,
        min_host_ptr_align: probed.min_host_ptr_align,
        caps: probed.caps,
        quirks: AtomicU32::new(quirks.bits()),
        default_quirks,
        lost: AtomicBool::new(false),
        lost_reason: Mutex::new(None),
        on_lose: config.on_lose,
        drv_crash,
        shader_mark,
        vram_oom_logged: AtomicBool::new(false),
        khr_dynamic_rendering,
        khr_synchronization2,
        khr_timeline_semaphore,
        ext_external_memory_host,
        khr_push_descriptor,
        ext_vertex_input_dynamic_state,
        ext_extended_dynamic_state,
        ext_extended_dynamic_state2,
        ext_extended_dynamic_state3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drv_crash_tracker_persists_verdict_and_resets_on_driver_change() {
        let dir = std::env::temp_dir().join(format!("xb_gpu_drvcrash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let t1 = DrvCrashTracker::new(Some(dir.clone()), "10de:2204:1:nvidia:550".to_owned());
        assert_eq!(t1.verdict(), DrvCrashVerdict::None);
        assert!(!t1.is_gpl_blocked());
        assert!(!t1.is_pipe_blocked(0x1234));

        t1.begin_pipe(0x1234);
        assert_eq!(t1.active_stage(), (DrvCrashStage::Pipe, 0x1234));
        t1.record_gpl_crash();
        t1.record_pipe_crash(0x1234);
        t1.end_pipe();
        assert_eq!(t1.active_stage(), (DrvCrashStage::Idle, 0));

        let t2 = DrvCrashTracker::new(Some(dir.clone()), "10de:2204:1:nvidia:550".to_owned());
        assert_eq!(t2.verdict(), DrvCrashVerdict::NoGpl);
        assert!(t2.is_gpl_blocked());
        assert!(t2.is_pipe_blocked(0x1234));
        assert!(!t2.is_pipe_blocked(0x9999));

        // Different driver version resets stored verdicts cleanly.
        let t3 = DrvCrashTracker::new(Some(dir.clone()), "10de:2204:2:nvidia:555".to_owned());
        assert_eq!(t3.verdict(), DrvCrashVerdict::None);
        assert!(!t3.is_pipe_blocked(0x1234));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn result_text_formats_common_vulkan_codes() {
        assert_eq!(VkDevice::result_text(vk::Result::SUCCESS), "VK_SUCCESS");
        assert_eq!(VkDevice::result_text(vk::Result::ERROR_DEVICE_LOST), "VK_ERROR_DEVICE_LOST");
    }

    #[test]
    fn detect_driver_bans_handles_windows_intel_amd_and_overrides() {
        // Windows Intel driver < 100.9684 (encoded as (100 << 14) | 9600).
        let old_ver = (100u32 << 14) | 9600;
        let b_old = detect_driver_bans(0x8086, old_ver, true, None);
        assert!(b_old.vids);
        assert!(b_old.inpass);
        assert!(b_old.vfmt3);
        assert!(b_old.eds1);

        // Windows Intel driver >= 100.9684 keeps eds1 enabled.
        let new_ver = (100u32 << 14) | 9684;
        let b_new = detect_driver_bans(0x8086, new_ver, true, None);
        assert!(b_new.vids);
        assert!(b_new.inpass);
        assert!(b_new.vfmt3);
        assert!(!b_new.eds1);

        // Linux Intel has no Windows Intel bans.
        let b_lin = detect_driver_bans(0x8086, old_ver, false, None);
        assert!(!b_lin.vids && !b_lin.inpass && !b_lin.vfmt3 && !b_lin.eds1);

        // Windows AMD sets vids_uncached.
        let b_amd = detect_driver_bans(0x1002, 1, true, None);
        assert!(b_amd.vids_uncached);
        assert!(!b_amd.vids);

        // Override spec can clear bans ("0").
        let b_off = detect_driver_bans(0x8086, old_ver, true, Some("0"));
        assert!(!b_off.vids && !b_off.inpass && !b_off.vfmt3 && !b_off.eds1);
    }

    #[test]
    fn drv_crash_tracker_persists_shader_text_hashes_and_tls() {
        let dir =
            std::env::temp_dir().join(format!("xb_gpu_drvcrash_text_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let t1 = DrvCrashTracker::new(Some(dir.clone()), "10de:2504:1:nvidia:580".to_owned());
        assert!(!t1.is_text_blocked(0xCAFE_BABE_1234_5678));
        DrvCrashTracker::set_active_text(0xCAFE_BABE_1234_5678);
        assert_eq!(DrvCrashTracker::active_text(), 0xCAFE_BABE_1234_5678);
        t1.record_text_crash(0xCAFE_BABE_1234_5678);
        DrvCrashTracker::set_active_text(0);
        assert!(t1.is_text_blocked(0xCAFE_BABE_1234_5678));

        // Reloading under the same driver identity preserves the blocked shader hash.
        let t2 = DrvCrashTracker::new(Some(dir.clone()), "10de:2504:1:nvidia:580".to_owned());
        assert!(t2.is_text_blocked(0xCAFE_BABE_1234_5678));
        assert!(!t2.is_text_blocked(0x1111_2222_3333_4444));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

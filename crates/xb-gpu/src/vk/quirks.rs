//! Vulkan device capability flags and per-driver quirk detection.
//!
//! Collects hardware capability flags ([`GpuCaps`]) and driver workaround bits
//! ([`GpuQuirks`]) determined from physical device properties and driver
//! identity at device creation time, plus runtime override parsing for
//! `XBASED_HLE_CAPS` and `XBASED_HLE_QUIRKS`.

use std::ffi::CStr;

use ash::vk;

use crate::shader::ShaderGenOpts;

/// Command buffers in flight in the render ring.
pub const FRAMES_IN_FLIGHT: usize = 3;
/// Maximum images per kind (2D, cube, 3D) in the bindless descriptor set.
pub const MAX_IMAGES: u32 = 4096;
/// Maximum samplers in the bindless descriptor set.
pub const MAX_SAMPLERS: u32 = 256;
/// Byte size of the shared push-constant block.
pub const PUSH_BYTES: u32 = 256;

/// Vulkan device capabilities probed during device initialization.
///
/// Tracks both floor requirements and optional features that have software or
/// shader substitutes when absent.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuCaps {
    /// `true` when every mandatory floor feature is satisfied.
    pub floor_ok: bool,
    /// Comma-separated list of missing floor features (empty when `floor_ok`).
    pub missing: String,
    /// BC1-3 compressed texture sampling supported natively; otherwise decoded
    /// to RGBA8 on upload.
    pub bc: bool,
    /// `VK_EXT_vertex_input_dynamic_state` supported; otherwise vertex layouts
    /// are baked into pipelines.
    pub vids: bool,
    /// `VK_EXT_legacy_vertex_attributes` enabled (unaligned vertex attribute
    /// offsets permitted).
    pub legacy_vattr: bool,
    /// Shared 256-byte push block fits in `maxPushConstantsSize`; otherwise
    /// stored in a `set = 3` storage buffer.
    pub push: bool,
    /// `VK_KHR_push_descriptor` supported for framebuffer-fetch set 2.
    pub push_desc: bool,
    /// `VK_EXT_custom_border_color` supported.
    pub cbc: bool,
    /// Formatless custom border colors supported for all samplers.
    pub cbc_any: bool,
    /// `A4R4G4B4` sampled texture format supported natively.
    pub x4444: bool,
    /// Descriptor indexing bindless arrays supported with required limits
    /// (disabled on MoltenVK).
    pub bindless: bool,
    /// Hardware `depthClamp` supported; otherwise emulated in vertex shaders.
    pub depth_clamp: bool,
    /// `D24_UNORM_S8_UINT` supported as a sampled/filtered depth attachment;
    /// otherwise `D32_SFLOAT_S8_UINT` is used.
    pub d24s8: bool,
    /// 3-component 8- and 16-bit vertex formats used directly where advertised.
    pub vfmt3: bool,
    /// `bufferDeviceAddress` enabled.
    pub bda: bool,
    /// Android Hardware Buffer guest-RAM zero-copy import available.
    pub ahb: bool,
    /// `VK_EXT_external_memory_host` enabled on an integrated GPU for zero-copy
    /// guest RAM import.
    pub host_ptr: bool,
    /// Unix external FD export (`VK_KHR_external_memory_fd` and
    /// `VK_KHR_external_semaphore_fd`) enabled for cross-API picture sharing.
    pub can_export_fd: bool,
    /// Unix DMA-BUF external memory export (`VK_EXT_external_memory_dma_buf`) enabled.
    pub can_export_dmabuf: bool,
    /// Physical device UUID (`VkPhysicalDeviceIDProperties::deviceUUID`).
    pub device_uuid: [u8; 16],
    /// Driver UUID (`VkPhysicalDeviceIDProperties::driverUUID`).
    pub driver_uuid: [u8; 16],
    /// Vulkan 1.3 core path active (`false` selects Vulkan 1.1 + extensions or
    /// compatibility fallbacks and SPIR-V 1.3).
    pub vk13: bool,
    /// Dynamic rendering (core 1.3 or `VK_KHR_dynamic_rendering`) available;
    /// otherwise emulated via cached render passes and framebuffers.
    pub dyn_render: bool,
    /// Synchronization2 (core 1.3 or `VK_KHR_synchronization2`) available;
    /// otherwise mapped to Vulkan 1.0 barriers and submits.
    pub sync2: bool,
    /// Extended dynamic state 1 available.
    pub eds1: bool,
    /// Extended dynamic state 2 available.
    pub eds2: bool,
    /// `VK_EXT_graphics_pipeline_library` available.
    pub gpl: bool,
    /// `VK_EXT_extended_dynamic_state3` blend/logic-op dynamic state available.
    pub eds3: bool,
    /// `VK_EXT_descriptor_buffer` available.
    pub descriptor_buffer: bool,
    /// `VK_KHR_maintenance5` available.
    pub maint5: bool,
    /// `R16G16_SSCALED` vertex buffer format supported.
    pub sscaled: bool,
    /// `VK_KHR_dynamic_rendering_local_read` available.
    pub local_read: bool,
    /// Framebuffer fetch via local read enabled.
    pub fbfetch: bool,
    /// `VK_KHR_pipeline_executable_properties` available.
    pub exec_props: bool,
    /// Anisotropic texture filtering enabled.
    pub aniso: bool,
    /// Host query reset enabled.
    pub host_query_reset: bool,
    /// Precise occlusion queries enabled.
    pub occl_precise: bool,
    /// Wide lines (`SET_LINE_WIDTH`) enabled.
    pub wide_lines: bool,
    /// Non-solid polygon fill modes (`LINE` / `POINT`) enabled.
    pub fill_lines: bool,
    /// Pipeline creation cache control enabled.
    pub cache_control: bool,
    /// Swapchain presentation supported on this device.
    pub swapchain: bool,
    /// Windows NT-handle external memory/semaphore sharing enabled.
    pub share: bool,
    /// `VK_KHR_portability_subset` enabled on this device.
    pub portability_subset: bool,
    /// Physical device LUID (valid when `luid_valid` is true).
    pub luid: [u8; 8],
    /// Whether `luid` holds a valid adapter LUID.
    pub luid_valid: bool,
    /// Maximum sampler LOD bias supported by the device.
    pub max_lod_bias: f32,
    /// Maximum sampler anisotropy (`0.0` when disabled).
    pub max_aniso: f32,
    /// `R16_UNORM` supported as a color attachment (for `L16` depth-half render targets).
    pub r16_color_attach: bool,
    /// Whether timeline semaphores are supported natively (always true when
    /// `floor_ok`; tracked explicitly for fence-fallback testing).
    pub timeline_semaphore: bool,
    /// Reversed-Z viewport (`minDepth = 1.0, maxDepth = 0.0`) supported
    /// accurately (NVIDIA, AMD).
    pub zinv: bool,
    /// Sampler `mipLodBias` supported natively (`false` on pre-M5 Apple
    /// Silicon / MoltenVK; applied in shaders instead).
    pub lod_bias: bool,
    /// Two-sampler border color fallback enabled (bindless devices without
    /// formatless custom border colors that have `>= 2 * MAX_SAMPLERS`
    /// samplers, e.g. Qualcomm).
    pub border_two: bool,
    /// Hardware Vulkan `logicOp` supported.
    pub logic_op: bool,
}

impl Default for GpuCaps {
    fn default() -> Self {
        Self {
            floor_ok: false,
            missing: String::new(),
            bc: false,
            vids: false,
            legacy_vattr: false,
            push: false,
            push_desc: false,
            cbc: false,
            cbc_any: false,
            x4444: false,
            bindless: false,
            depth_clamp: false,
            d24s8: false,
            vfmt3: true,
            bda: false,
            ahb: false,
            host_ptr: false,
            can_export_fd: false,
            can_export_dmabuf: false,
            device_uuid: [0; 16],
            driver_uuid: [0; 16],
            vk13: false,
            dyn_render: false,
            sync2: false,
            eds1: false,
            eds2: false,
            gpl: false,
            eds3: false,
            descriptor_buffer: false,
            maint5: false,
            sscaled: false,
            local_read: false,
            fbfetch: false,
            exec_props: false,
            aniso: false,
            host_query_reset: false,
            occl_precise: false,
            wide_lines: false,
            fill_lines: false,
            cache_control: false,
            swapchain: false,
            share: false,
            portability_subset: false,
            luid: [0; 8],
            luid_valid: false,
            max_lod_bias: 0.0,
            max_aniso: 0.0,
            r16_color_attach: true,
            timeline_semaphore: false,
            zinv: false,
            lod_bias: true,
            border_two: false,
            logic_op: false,
        }
    }
}

impl GpuCaps {
    /// Applies a comma/space-separated `-name` capability disable list (such as
    /// `XBASED_HLE_CAPS="-bc,-vids,-push"`) to exercise substitute paths.
    pub fn apply_caps_override(&mut self, spec: &str) {
        for tok in spec.split([',', ' ']).filter(|s| !s.is_empty()) {
            let Some(name) = tok.strip_prefix('-') else {
                log::debug!(target: "gpu", "caps: \"{tok}\" ignored (\"-name\" turns one off)");
                continue;
            };
            let matched = match name {
                "bc" => {
                    self.bc = false;
                    true
                }
                "vids" => {
                    self.vids = false;
                    true
                }
                "lva" => {
                    self.legacy_vattr = false;
                    true
                }
                "push" => {
                    self.push = false;
                    true
                }
                "pushdesc" => {
                    self.push_desc = false;
                    true
                }
                "cbc" => {
                    self.cbc = false;
                    true
                }
                "d24s8" => {
                    self.d24s8 = false;
                    true
                }
                "4444" => {
                    self.x4444 = false;
                    true
                }
                "bindless" => {
                    self.bindless = false;
                    true
                }
                "dclamp" => {
                    self.depth_clamp = false;
                    true
                }
                "v3" => {
                    self.vfmt3 = false;
                    true
                }
                "bda" => {
                    self.bda = false;
                    true
                }
                "ahb" => {
                    self.ahb = false;
                    true
                }
                "fbfetch" => {
                    self.fbfetch = false;
                    true
                }
                "vk13" => {
                    self.vk13 = false;
                    true
                }
                "dynrender" => {
                    self.dyn_render = false;
                    true
                }
                "sync2" => {
                    self.sync2 = false;
                    true
                }
                "eds1" => {
                    self.eds1 = false;
                    true
                }
                "eds2" => {
                    self.eds2 = false;
                    true
                }
                "eds3" => {
                    self.eds3 = false;
                    true
                }
                "gpl" => {
                    self.gpl = false;
                    true
                }
                "lodbias" => {
                    self.lod_bias = false;
                    true
                }
                "zinv" => {
                    self.zinv = false;
                    true
                }
                "logicop" => {
                    self.logic_op = false;
                    true
                }
                _ => false,
            };
            if matched {
                log::debug!(target: "gpu", "caps: {name} off (override)");
            } else {
                log::debug!(target: "gpu", "caps: \"{tok}\" ignored (unknown cap)");
            }
        }
        self.fbfetch = self.fbfetch && self.dyn_render;
        self.cbc_any = self.cbc_any && self.cbc;
        self.legacy_vattr = self.legacy_vattr && self.vids;
        self.bindless = self.bindless && self.lod_bias;
        self.border_two = self.border_two && !self.cbc_any && self.bindless;
    }

    /// Derives [`ShaderGenOpts`] for GLSL generation from these capabilities
    /// and active driver quirks.
    #[must_use]
    pub const fn shader_gen_opts(&self, quirks: GpuQuirks) -> ShaderGenOpts {
        ShaderGenOpts {
            push_ssbo: !self.push,
            zw_nudge: quirks.contains(GpuQuirks::Z_EQ_W),
            zclamp: !self.depth_clamp,
            fixed_slots: !self.bindless,
            mulz_min: quirks.contains(GpuQuirks::MULZ_MIN),
            zinv: self.zinv,
            fognan: quirks.contains(GpuQuirks::FOG_NAN),
            lod_bias: !self.lod_bias,
            border_two: self.border_two,
        }
    }
}

/// Bitmask of Vulkan driver workarounds active on the current device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuQuirks(u32);

impl GpuQuirks {
    /// No quirks active.
    pub const NONE: Self = Self(0);
    /// Re-bind dynamic vertex input after every pipeline bind (Qualcomm stock).
    pub const VI_AFTER_PIPELINE: Self = Self(1 << 0);
    /// Re-record all dynamic state after every pipeline bind (diagnostic).
    pub const STATE_AFTER_PIPELINE: Self = Self(1 << 1);
    /// EQUAL depth passes without writes test LESSEQUAL with a shader discard
    /// tolerance (Mesa Turnip).
    pub const EQ_DEPTH_STEP: Self = Self(1 << 2);
    /// Flush LRZ fast depth clear via a 1x1 clear pass when first draws disable
    /// depth testing (Mesa Turnip).
    pub const LRZ_CLEAR: Self = Self(1 << 3);
    /// Reset blend constants after depth-only pipelines (Mesa Turnip).
    pub const BLEND_CONST_RESET: Self = Self(1 << 4);
    /// Avoid `vkCmdPushDescriptorSetKHR` and allocate set 2 from pools (Arm
    /// Mali blob).
    pub const NO_PUSH_DESC: Self = Self(1 << 5);
    /// Keep packed depth/stencil load ops identical (Mali).
    pub const DS_SAME_LOAD: Self = Self(1 << 6);
    /// Nudge clip-space `z == w` slightly inside in vertex shaders (Mali).
    pub const Z_EQ_W: Self = Self(1 << 7);
    /// Clear freshly created color targets to zero on first use (non-Adreno
    /// compressed attachments).
    pub const FRESH_CLEAR: Self = Self(1 << 8);
    /// Round swapchain width down to a multiple of 32 pixels (old PowerVR).
    pub const SWAP_W32: Self = Self(1 << 9);
    /// Disable GPU timestamp queries where they never resolve (Mali-G615 /
    /// Mali-G52 Arm blob).
    pub const NO_TIMESTAMPS: Self = Self(1 << 10);
    /// Wait for present pass completion on CPU outside the queue lock.
    pub const PRESENT_CPU_WAIT: Self = Self(1 << 11);
    /// Re-pack misaligned vertex attributes into aligned arena copies
    /// (Mali-G57, AMD).
    pub const VB_ALIGN: Self = Self(1 << 12);
    /// Fall back from W-buffer `gl_FragDepth` to rasterizer depth (Mali-G57).
    pub const NO_WBUF: Self = Self(1 << 13);
    /// Poll timeline semaphore counter instead of `vkWaitSemaphores` (Arm
    /// blob before r40).
    pub const NO_SEM_WAIT: Self = Self(1 << 14);
    /// Convert triangle fans and polygons into triangle lists (MoltenVK / Apple
    /// Metal).
    pub const TRIANGLE_FANS_AS_LISTS: Self = Self(1 << 15);
    /// Build monolithic pipelines instead of linking `VK_EXT_graphics_pipeline_library`
    /// sub-libraries (AMD proprietary and AMDVLK).
    pub const NO_GPL: Self = Self(1 << 16);
    /// Disable uber-shader interpreter stand-ins where compiling their large
    /// SPIR-V blocks gameplay shaders (Arm proprietary Mali).
    pub const NO_INTERP: Self = Self(1 << 17);
    /// Use the smaller-factor threshold `mulz`/`madz` helper to avoid compiler
    /// crashes lowering `fmadz` (Mesa Turnip).
    pub const MULZ_MIN: Self = Self(1 << 18);
    /// Re-record depth and stencil dynamic state at the start of every render
    /// pass so low-resolution depth sees current tests (Qualcomm proprietary).
    pub const DEPTH_AFTER_PASS: Self = Self(1 << 19);
    /// Name concrete memory access flags alongside `MEMORY_READ`/`MEMORY_WRITE`
    /// on full pipeline barriers (Qualcomm proprietary).
    pub const NAME_ACCESSES: Self = Self(1 << 20);
    /// Emit a zero-pixel depth-write draw at the start of passes loading an
    /// outdated depth buffer to disable stale LRZ (Qualcomm proprietary).
    pub const LRZ_OLD: Self = Self(1 << 21);
    /// Replace `NaN`/infinite fog coordinates with a finite sentinel across
    /// vertex-to-fragment interpolation (MoltenVK / pre-M6 Apple GPUs).
    pub const FOG_NAN: Self = Self(1 << 22);

    /// Creates a quirk mask from raw bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw quirk bitmask.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `other` are set.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the union of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `self` with all bits of `other` cleared.
    #[inline]
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Applies an override specification of comma/space-separated `+name`,
    /// `name`, `-name`, `+all`, or `-all` tokens on top of `self`.
    #[must_use]
    pub fn apply_spec(self, spec: &str) -> Self {
        let mut mask = self.0;
        for tok in spec.split([',', ' ']).filter(|s| !s.is_empty()) {
            let (off, name) = if let Some(rest) = tok.strip_prefix('-') {
                (true, rest)
            } else if let Some(rest) = tok.strip_prefix('+') {
                (false, rest)
            } else {
                (false, tok)
            };
            let bits = if name == "all" {
                ALL_QUIRK_BITS
            } else {
                QUIRK_NAMES.iter().find(|&&(qname, _)| qname == name).map_or(0, |&(_, q)| q.0)
            };
            if bits == 0 {
                log::debug!(target: "gpu", "quirks: \"{name}\" is not a quirk (ignored)");
                continue;
            }
            if off {
                mask &= !bits;
            } else {
                mask |= bits;
            }
        }
        Self(mask)
    }

    /// Formats the active quirk names as a comma-separated list (`"-"` if
    /// empty).
    #[must_use]
    pub fn format_names(self) -> String {
        let mut out = String::new();
        for &(name, bit) in &QUIRK_NAMES {
            if self.contains(bit) {
                if !out.is_empty() {
                    out.push(',');
                }
                out.push_str(name);
            }
        }
        if out.is_empty() { "-".to_owned() } else { out }
    }
}

const QUIRK_NAMES: [(&str, GpuQuirks); 23] = [
    ("vi_after_pipeline", GpuQuirks::VI_AFTER_PIPELINE),
    ("state_after_pipeline", GpuQuirks::STATE_AFTER_PIPELINE),
    ("eq_depth_step", GpuQuirks::EQ_DEPTH_STEP),
    ("lrz_clear", GpuQuirks::LRZ_CLEAR),
    ("blend_const_reset", GpuQuirks::BLEND_CONST_RESET),
    ("no_push_desc", GpuQuirks::NO_PUSH_DESC),
    ("ds_same_load", GpuQuirks::DS_SAME_LOAD),
    ("z_eq_w", GpuQuirks::Z_EQ_W),
    ("fresh_clear", GpuQuirks::FRESH_CLEAR),
    ("swap_w32", GpuQuirks::SWAP_W32),
    ("no_timestamps", GpuQuirks::NO_TIMESTAMPS),
    ("present_cpu_wait", GpuQuirks::PRESENT_CPU_WAIT),
    ("vb_align", GpuQuirks::VB_ALIGN),
    ("no_wbuf", GpuQuirks::NO_WBUF),
    ("no_sem_wait", GpuQuirks::NO_SEM_WAIT),
    ("triangle_fans_as_lists", GpuQuirks::TRIANGLE_FANS_AS_LISTS),
    ("no_gpl", GpuQuirks::NO_GPL),
    ("no_interp", GpuQuirks::NO_INTERP),
    ("mulz_min", GpuQuirks::MULZ_MIN),
    ("depth_after_pass", GpuQuirks::DEPTH_AFTER_PASS),
    ("name_accesses", GpuQuirks::NAME_ACCESSES),
    ("lrz_old", GpuQuirks::LRZ_OLD),
    ("fog_nan", GpuQuirks::FOG_NAN),
];

const ALL_QUIRK_BITS: u32 = (1 << 23) - 1;

/// Returns the `srcAccessMask` / write access flags for a general pipeline
/// barrier, naming concrete write accesses when [`GpuQuirks::NAME_ACCESSES`]
/// is active.
#[inline]
#[must_use]
pub const fn any_write_access(quirks: GpuQuirks) -> vk::AccessFlags2 {
    let base = vk::AccessFlags2::MEMORY_WRITE;
    if quirks.contains(GpuQuirks::NAME_ACCESSES) {
        vk::AccessFlags2::from_raw(
            base.as_raw()
                | vk::AccessFlags2::SHADER_WRITE.as_raw()
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
                | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
        )
    } else {
        base
    }
}

/// Returns the `dstAccessMask` / read access flags for a general pipeline
/// barrier, naming concrete read accesses when [`GpuQuirks::NAME_ACCESSES`] is
/// active.
#[inline]
#[must_use]
pub const fn any_read_access(quirks: GpuQuirks) -> vk::AccessFlags2 {
    let base = vk::AccessFlags2::MEMORY_READ;
    if quirks.contains(GpuQuirks::NAME_ACCESSES) {
        vk::AccessFlags2::from_raw(
            base.as_raw()
                | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()
                | vk::AccessFlags2::INDEX_READ.as_raw()
                | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ.as_raw()
                | vk::AccessFlags2::UNIFORM_READ.as_raw()
                | vk::AccessFlags2::INPUT_ATTACHMENT_READ.as_raw()
                | vk::AccessFlags2::SHADER_READ.as_raw()
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                | vk::AccessFlags2::TRANSFER_READ.as_raw(),
        )
    } else {
        base
    }
}

fn device_name_str(props: &vk::PhysicalDeviceProperties) -> String {
    props
        .device_name_as_c_str()
        .map(CStr::to_string_lossy)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default()
}

fn driver_info_str(drv: &vk::PhysicalDeviceDriverProperties<'_>) -> String {
    drv.driver_info_as_c_str()
        .map(CStr::to_string_lossy)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default()
}

/// Parses Arm's Mali driver release number from `driverInfo` (e.g.
/// `"v1.r34p0-01eac0"` -> `Some(34)`).
fn parse_arm_release(info: &str) -> Option<u32> {
    let mut rest = info;
    while let Some(idx) = rest.find(".r") {
        let after = &rest[idx + 2..];
        let mut digits = 0u32;
        let mut consumed = 0usize;
        for b in after.bytes() {
            if b.is_ascii_digit() && digits < 1000 {
                digits = digits * 10 + u32::from(b - b'0');
                consumed += 1;
            } else {
                if digits > 0 && b == b'p' {
                    return Some(digits);
                }
                break;
            }
        }
        rest = &after[consumed..];
    }
    None
}

/// Determines the default driver quirks from physical device properties and
/// driver properties, taking `legacy_vattr` (`VK_EXT_legacy_vertex_attributes`)
/// into account.
#[must_use]
pub fn detect_quirks_for(
    props: &vk::PhysicalDeviceProperties,
    drv: &vk::PhysicalDeviceDriverProperties<'_>,
    legacy_vattr: bool,
) -> GpuQuirks {
    let dev_name = device_name_str(props);
    let drv_info = driver_info_str(drv);

    let qualcomm = drv.driver_id == vk::DriverId::QUALCOMM_PROPRIETARY;
    let turnip = drv.driver_id == vk::DriverId::MESA_TURNIP;
    let arm_prop = drv.driver_id == vk::DriverId::ARM_PROPRIETARY;
    let moltenvk = drv.driver_id == vk::DriverId::MOLTENVK;
    let amd_own = drv.driver_id == vk::DriverId::AMD_PROPRIETARY
        || drv.driver_id == vk::DriverId::AMD_OPEN_SOURCE;
    let radv = drv.driver_id == vk::DriverId::MESA_RADV;

    let mali = props.vendor_id == 0x13B5;
    let amd_or_xclipse = props.vendor_id == 0x1002 || props.vendor_id == 0x144D;
    let powervr_old = props.vendor_id == 0x1010 && props.driver_version < 0x0058_2558;
    let not_adreno = !qualcomm && !turnip;

    let malisx2 = mali && drv_info.contains("malisx2");
    let arm_blob = arm_prop && !malisx2;
    let mali_g615 = mali && dev_name.contains("Mali-G615");
    let mali_g57 = mali && dev_name.contains("Mali-G57");
    let mali_g52_arm = arm_blob && dev_name.contains("Mali-G52");
    let arm_before_r40 = arm_blob && parse_arm_release(&drv_info).is_some_and(|r| r < 40);

    let mut q = GpuQuirks::NONE;
    if qualcomm {
        q = q
            .union(GpuQuirks::VI_AFTER_PIPELINE)
            .union(GpuQuirks::DEPTH_AFTER_PASS)
            .union(GpuQuirks::NAME_ACCESSES)
            .union(GpuQuirks::LRZ_OLD);
    }
    if turnip {
        q = q
            .union(GpuQuirks::EQ_DEPTH_STEP)
            .union(GpuQuirks::LRZ_CLEAR)
            .union(GpuQuirks::BLEND_CONST_RESET)
            .union(GpuQuirks::MULZ_MIN);
    }
    if arm_blob {
        q = q.union(GpuQuirks::NO_PUSH_DESC);
    }
    if arm_prop {
        q = q.union(GpuQuirks::NO_INTERP);
    }
    if mali || qualcomm {
        q = q.union(GpuQuirks::DS_SAME_LOAD);
    }
    if mali {
        q = q.union(GpuQuirks::Z_EQ_W);
    }
    if not_adreno {
        q = q.union(GpuQuirks::FRESH_CLEAR);
    }
    if powervr_old {
        q = q.union(GpuQuirks::SWAP_W32);
    }
    if (mali_g615 && !malisx2) || mali_g52_arm {
        q = q.union(GpuQuirks::NO_TIMESTAMPS);
    }
    let present_cpu_wait =
        if cfg!(target_os = "android") { !turnip && !mali_g52_arm } else { qualcomm || moltenvk };
    if present_cpu_wait {
        q = q.union(GpuQuirks::PRESENT_CPU_WAIT);
    }
    if mali || (amd_or_xclipse && !(radv && legacy_vattr)) {
        q = q.union(GpuQuirks::VB_ALIGN);
    }
    if mali_g57 {
        q = q.union(GpuQuirks::NO_WBUF);
    }
    if arm_before_r40 {
        q = q.union(GpuQuirks::NO_SEM_WAIT);
    }
    if moltenvk || cfg!(any(target_os = "macos", target_os = "ios")) {
        q = q.union(GpuQuirks::TRIANGLE_FANS_AS_LISTS);
    }
    if moltenvk {
        q = q.union(GpuQuirks::FOG_NAN);
    }
    if amd_own {
        q = q.union(GpuQuirks::NO_GPL);
    }
    q
}

/// Determines the default driver quirks from physical device properties and
/// driver properties.
#[must_use]
pub fn detect_quirks(
    props: &vk::PhysicalDeviceProperties,
    drv: &vk::PhysicalDeviceDriverProperties<'_>,
) -> GpuQuirks {
    detect_quirks_for(props, drv, false)
}

/// Detects default driver quirks with `legacy_vattr` awareness and applies an
/// optional override spec (such as `XBASED_HLE_QUIRKS`), returning
/// `(effective_quirks, default_quirks)`.
#[must_use]
pub fn detect_quirks_with_override_for(
    props: &vk::PhysicalDeviceProperties,
    drv: &vk::PhysicalDeviceDriverProperties<'_>,
    legacy_vattr: bool,
    override_spec: Option<&str>,
) -> (GpuQuirks, GpuQuirks) {
    let defaults = detect_quirks_for(props, drv, legacy_vattr);
    let effective = match override_spec {
        Some(spec) if !spec.is_empty() => defaults.apply_spec(spec),
        _ => defaults,
    };
    (effective, defaults)
}

/// Detects default driver quirks and applies an optional override spec (such as
/// `XBASED_HLE_QUIRKS`), returning `(effective_quirks, default_quirks)`.
#[must_use]
pub fn detect_quirks_with_override(
    props: &vk::PhysicalDeviceProperties,
    drv: &vk::PhysicalDeviceDriverProperties<'_>,
    override_spec: Option<&str>,
) -> (GpuQuirks, GpuQuirks) {
    detect_quirks_with_override_for(props, drv, false, override_spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_c_chars<const N: usize>(dst: &mut [std::ffi::c_char; N], s: &str) {
        dst.fill(0);
        for (d, &b) in dst.iter_mut().zip(s.as_bytes()).take(N - 1) {
            *d = b as std::ffi::c_char;
        }
    }

    fn make_props(vendor: u32, driver_ver: u32, name: &str) -> vk::PhysicalDeviceProperties {
        let mut p = vk::PhysicalDeviceProperties {
            vendor_id: vendor,
            driver_version: driver_ver,
            ..Default::default()
        };
        set_c_chars(&mut p.device_name, name);
        p
    }

    fn make_drv(id: vk::DriverId, info: &str) -> vk::PhysicalDeviceDriverProperties<'static> {
        let mut d = vk::PhysicalDeviceDriverProperties::default().driver_id(id);
        set_c_chars(&mut d.driver_info, info);
        d
    }

    #[test]
    fn detects_turnip_and_qualcomm_quirks_distinctly() {
        let props = make_props(0x5143, 1, "Adreno 650");

        let turnip = detect_quirks(&props, &make_drv(vk::DriverId::MESA_TURNIP, "Mesa 26.3"));
        assert!(turnip.contains(GpuQuirks::EQ_DEPTH_STEP));
        assert!(turnip.contains(GpuQuirks::LRZ_CLEAR));
        assert!(turnip.contains(GpuQuirks::BLEND_CONST_RESET));
        assert!(!turnip.contains(GpuQuirks::FRESH_CLEAR));
        assert!(!turnip.contains(GpuQuirks::PRESENT_CPU_WAIT));

        let qcom = detect_quirks(&props, &make_drv(vk::DriverId::QUALCOMM_PROPRIETARY, "800"));
        assert!(qcom.contains(GpuQuirks::VI_AFTER_PIPELINE));
        assert!(qcom.contains(GpuQuirks::PRESENT_CPU_WAIT));
        assert!(!qcom.contains(GpuQuirks::FRESH_CLEAR));
    }

    #[test]
    fn detects_mali_release_and_variant_quirks() {
        let g52 = make_props(0x13B5, 1, "Mali-G52 MC2");
        let r34 = make_drv(vk::DriverId::ARM_PROPRIETARY, "v1.r34p0-01eac0");
        let q = detect_quirks(&g52, &r34);
        assert!(q.contains(GpuQuirks::NO_PUSH_DESC));
        assert!(q.contains(GpuQuirks::DS_SAME_LOAD));
        assert!(q.contains(GpuQuirks::Z_EQ_W));
        assert!(q.contains(GpuQuirks::NO_TIMESTAMPS));
        assert!(q.contains(GpuQuirks::NO_SEM_WAIT));
        assert!(!q.contains(GpuQuirks::PRESENT_CPU_WAIT));

        let g57 = make_props(0x13B5, 1, "Mali-G57 MC4");
        let r40 = make_drv(vk::DriverId::ARM_PROPRIETARY, "v1.r40p0-01eac0");
        let q57 = detect_quirks(&g57, &r40);
        assert!(q57.contains(GpuQuirks::VB_ALIGN));
        assert!(q57.contains(GpuQuirks::NO_WBUF));
        assert!(!q57.contains(GpuQuirks::NO_SEM_WAIT));

        // malisx2 is not Arm's proprietary blob, so blob-only quirks stay off.
        let g615 = make_props(0x13B5, 1, "Mali-G615");
        let msx = make_drv(vk::DriverId::ARM_PROPRIETARY, "malisx2 1.0");
        let qmsx = detect_quirks(&g615, &msx);
        assert!(!qmsx.contains(GpuQuirks::NO_PUSH_DESC));
        assert!(!qmsx.contains(GpuQuirks::NO_TIMESTAMPS));
    }

    #[test]
    fn detects_amd_moltenvk_powervr_and_applies_overrides() {
        let amd = make_props(0x1002, 1, "Radeon 890M");
        let q_amd = detect_quirks(&amd, &make_drv(vk::DriverId::MESA_RADV, "Mesa"));
        assert!(q_amd.contains(GpuQuirks::VB_ALIGN));
        assert!(q_amd.contains(GpuQuirks::FRESH_CLEAR));

        let mvk = make_props(0x106B, 1, "Apple M2");
        let q_mvk = detect_quirks(&mvk, &make_drv(vk::DriverId::MOLTENVK, "MoltenVK"));
        assert!(q_mvk.contains(GpuQuirks::TRIANGLE_FANS_AS_LISTS));

        let pvr_old = make_props(0x1010, 0x0050_0000, "PowerVR");
        let q_pvr = detect_quirks(&pvr_old, &make_drv(vk::DriverId::IMAGINATION_PROPRIETARY, ""));
        assert!(q_pvr.contains(GpuQuirks::SWAP_W32));

        let modified = q_amd.apply_spec("-vb_align,+lrz_clear");
        assert!(!modified.contains(GpuQuirks::VB_ALIGN));
        assert!(modified.contains(GpuQuirks::LRZ_CLEAR));
        assert_eq!(modified.apply_spec("-all"), GpuQuirks::NONE);
        assert_eq!(GpuQuirks::NONE.format_names(), "-");
    }

    #[test]
    fn caps_override_disables_requested_features_and_cascades_dependents() {
        let mut caps = GpuCaps {
            bc: true,
            vids: true,
            push: true,
            cbc: true,
            cbc_any: true,
            dyn_render: true,
            fbfetch: true,
            bindless: true,
            depth_clamp: true,
            ..GpuCaps::default()
        };
        caps.apply_caps_override("-cbc,-dynrender,-push,-bindless,-dclamp");
        assert!(!caps.cbc);
        assert!(!caps.cbc_any);
        assert!(!caps.dyn_render);
        assert!(!caps.fbfetch);
        assert!(caps.bc);

        let opts = caps.shader_gen_opts(GpuQuirks::Z_EQ_W);
        assert!(opts.push_ssbo);
        assert!(opts.zw_nudge);
        assert!(opts.zclamp);
        assert!(opts.fixed_slots);
        assert!(!opts.mulz_min);

        let opts_turnip = caps.shader_gen_opts(GpuQuirks::MULZ_MIN);
        assert!(opts_turnip.mulz_min);
    }

    #[test]
    fn detects_wave3_quirks_for_amd_mali_xclipse_turnip_and_qualcomm() {
        // AMD proprietary and AMDVLK set NO_GPL.
        let amd = make_props(0x1002, 1, "Radeon RX 7900");
        let q_amd_prop =
            detect_quirks_for(&amd, &make_drv(vk::DriverId::AMD_PROPRIETARY, ""), false);
        assert!(q_amd_prop.contains(GpuQuirks::NO_GPL));
        assert!(q_amd_prop.contains(GpuQuirks::VB_ALIGN));
        let q_amdvlk = detect_quirks_for(&amd, &make_drv(vk::DriverId::AMD_OPEN_SOURCE, ""), false);
        assert!(q_amdvlk.contains(GpuQuirks::NO_GPL));

        // RADV with legacy_vattr clears VB_ALIGN; without it keeps VB_ALIGN.
        let q_radv_lva = detect_quirks_for(&amd, &make_drv(vk::DriverId::MESA_RADV, "Mesa"), true);
        assert!(!q_radv_lva.contains(GpuQuirks::NO_GPL));
        assert!(!q_radv_lva.contains(GpuQuirks::VB_ALIGN));
        let q_radv_nolva =
            detect_quirks_for(&amd, &make_drv(vk::DriverId::MESA_RADV, "Mesa"), false);
        assert!(q_radv_nolva.contains(GpuQuirks::VB_ALIGN));

        // Samsung Xclipse (0x144D) sets VB_ALIGN.
        let xclipse = make_props(0x144D, 1, "Xclipse 940");
        let q_xcl =
            detect_quirks_for(&xclipse, &make_drv(vk::DriverId::SAMSUNG_PROPRIETARY, ""), false);
        assert!(q_xcl.contains(GpuQuirks::VB_ALIGN));

        // Arm proprietary Mali sets NO_INTERP and VB_ALIGN on all Mali devices.
        let mali = make_props(0x13B5, 1, "Mali-G715");
        let q_mali =
            detect_quirks_for(&mali, &make_drv(vk::DriverId::ARM_PROPRIETARY, "v1.r47p0"), false);
        assert!(q_mali.contains(GpuQuirks::NO_INTERP));
        assert!(q_mali.contains(GpuQuirks::VB_ALIGN));
        assert!(q_mali.contains(GpuQuirks::DS_SAME_LOAD));

        // Turnip sets MULZ_MIN; Qualcomm proprietary sets DEPTH_AFTER_PASS,
        // NAME_ACCESSES, LRZ_OLD, and DS_SAME_LOAD.
        let adreno = make_props(0x5143, 1, "Adreno 750");
        let q_turnip = detect_quirks_for(&adreno, &make_drv(vk::DriverId::MESA_TURNIP, ""), false);
        assert!(q_turnip.contains(GpuQuirks::MULZ_MIN));
        assert!(!q_turnip.contains(GpuQuirks::LRZ_OLD));

        let q_qcom =
            detect_quirks_for(&adreno, &make_drv(vk::DriverId::QUALCOMM_PROPRIETARY, ""), false);
        assert!(q_qcom.contains(GpuQuirks::DEPTH_AFTER_PASS));
        assert!(q_qcom.contains(GpuQuirks::NAME_ACCESSES));
        assert!(q_qcom.contains(GpuQuirks::LRZ_OLD));
        assert!(q_qcom.contains(GpuQuirks::DS_SAME_LOAD));

        // NAME_ACCESSES expands generic MEMORY_READ/WRITE access flags.
        assert_eq!(any_write_access(GpuQuirks::NONE), vk::AccessFlags2::MEMORY_WRITE);
        assert!(
            any_write_access(GpuQuirks::NAME_ACCESSES)
                .contains(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        );
        assert!(any_read_access(GpuQuirks::NAME_ACCESSES).contains(vk::AccessFlags2::SHADER_READ));
    }

    #[test]
    fn wave4a_moltenvk_fognan_and_shader_gen_opts_propagation() {
        let apple = make_props(0x106B, 1, "Apple M2");
        let mvk = detect_quirks(&apple, &make_drv(vk::DriverId::MOLTENVK, "MoltenVK"));
        assert!(mvk.contains(GpuQuirks::FOG_NAN));

        let caps = GpuCaps {
            push: true,
            depth_clamp: true,
            bindless: true,
            zinv: true,
            lod_bias: false,
            border_two: true,
            ..GpuCaps::default()
        };
        let opts = caps.shader_gen_opts(mvk);
        assert!(opts.zinv);
        assert!(opts.fognan);
        assert!(opts.lod_bias);
        assert!(opts.border_two);
        assert!(!opts.push_ssbo);
        assert!(!opts.fixed_slots);
    }

    #[test]
    fn desktop_nvidia_amd_intel_disable_present_cpu_wait() {
        let nv = make_props(0x10DE, 1, "NVIDIA GeForce RTX 4080");
        let q_nv = detect_quirks(&nv, &make_drv(vk::DriverId::NVIDIA_PROPRIETARY, "560.0"));
        let amd = make_props(0x1002, 1, "AMD Radeon 890M");
        let q_radv = detect_quirks(&amd, &make_drv(vk::DriverId::MESA_RADV, "Mesa"));
        let q_amd = detect_quirks(&amd, &make_drv(vk::DriverId::AMD_PROPRIETARY, "26.10"));
        let intel = make_props(0x8086, 1, "Intel UHD Graphics");
        let q_anv = detect_quirks(&intel, &make_drv(vk::DriverId::INTEL_OPEN_SOURCE_MESA, "Mesa"));
        let q_intel = detect_quirks(&intel, &make_drv(vk::DriverId::INTEL_PROPRIETARY_WINDOWS, ""));
        if !cfg!(target_os = "android") {
            assert!(!q_nv.contains(GpuQuirks::PRESENT_CPU_WAIT));
            assert!(!q_radv.contains(GpuQuirks::PRESENT_CPU_WAIT));
            assert!(!q_amd.contains(GpuQuirks::PRESENT_CPU_WAIT));
            assert!(!q_anv.contains(GpuQuirks::PRESENT_CPU_WAIT));
            assert!(!q_intel.contains(GpuQuirks::PRESENT_CPU_WAIT));
        }
        let apple = make_props(0x106B, 1, "Apple M2");
        let q_mvk = detect_quirks(&apple, &make_drv(vk::DriverId::MOLTENVK, "MoltenVK"));
        assert!(q_mvk.contains(GpuQuirks::PRESENT_CPU_WAIT));
    }
}

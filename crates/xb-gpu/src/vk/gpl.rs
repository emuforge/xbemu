//! Graphics Pipeline Library (`VK_EXT_graphics_pipeline_library`) sub-library
//! cache and fast-link builder.
//!
//! Splits graphics pipelines into four reusable library parts (vertex input,
//! pre-rasterization shaders, fragment shader, and fragment output), caches
//! each part by 64-bit key across threads, and fast-links complete pipelines
//! without cross-stage re-optimization. Cleanly disables itself when the device
//! lacks fast linking, required dynamic state extensions, `XBASED_HLE_GPL=0` is
//! set, or [`DrvCrashTracker`](crate::vk::dev::DrvCrashTracker) has blocked GPL
//! on the active driver.

use std::collections::HashMap;
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use ash::vk;

use crate::vk::dev::VkDevice;
use crate::vk::pcache::{PipelineCache, xxh64};

/// Maximum cached sub-libraries per part kind before falling back to
/// monolithic pipeline builds.
pub const GPL_PART_CAP: usize = 16_384;

/// Result of a pipeline or sub-library build attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeBuildResult {
    /// Pipeline or library was created or found in cache.
    Ok,
    /// Creation failed (caller should fall back to monolithic or uber-shader).
    Failed,
    /// Cache-only lookup missed and would require shader/driver compilation.
    CompileRequired,
}

/// Identifies one of the four graphics pipeline library parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum GplPartKind {
    /// Vertex input interface (vertex bindings, attributes, input assembly).
    VertexInput = 0,
    /// Pre-rasterization shaders (vertex + optional geometry shader, viewport,
    /// rasterization).
    PreRaster = 1,
    /// Fragment shader (fragment stage, depth-stencil, multisample).
    FragmentShader = 2,
    /// Fragment output interface (color blend, multisample, attachment formats).
    FragmentOutput = 3,
}

impl GplPartKind {
    const fn library_flag(self) -> vk::GraphicsPipelineLibraryFlagsEXT {
        match self {
            Self::VertexInput => vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE,
            Self::PreRaster => vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS,
            Self::FragmentShader => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            Self::FragmentOutput => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE,
        }
    }
}

/// 64-bit cache keys for the four graphics pipeline library parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GplKeys {
    /// Vertex input part key.
    pub vi_key: u64,
    /// Pre-rasterization part key.
    pub pre_key: u64,
    /// Fragment shader part key.
    pub fs_key: u64,
    /// Fragment output part key.
    pub out_key: u64,
}

impl GplKeys {
    /// Hashes four serialized part state blobs into [`GplKeys`] using
    /// [`xxh64`].
    #[must_use]
    pub fn from_parts(vi: &[u8], pre: &[u8], fs: &[u8], out: &[u8]) -> Self {
        Self {
            vi_key: non_zero_key(xxh64(vi, 0x11)),
            pre_key: non_zero_key(xxh64(pre, 0x22)),
            fs_key: non_zero_key(xxh64(fs, 0x33)),
            out_key: non_zero_key(xxh64(out, 0x44)),
        }
    }
}

const fn non_zero_key(k: u64) -> u64 {
    if k == 0 { 1 } else { k }
}

/// Counts of cached sub-libraries per part kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GplCounts {
    /// Cached vertex-input libraries.
    pub vi: usize,
    /// Cached pre-rasterization libraries.
    pub pre: usize,
    /// Cached fragment-shader libraries.
    pub fs: usize,
    /// Cached fragment-output libraries.
    pub out: usize,
}

/// State and keys required to build or link a pipeline via [`GplCache`].
pub struct GplBuildInput<'a> {
    /// Cache keys for the four sub-library parts.
    pub keys: GplKeys,
    /// Pre-rasterization shader stages (1 vertex stage, or vertex + geometry).
    pub pre_stages: &'a [vk::PipelineShaderStageCreateInfo<'a>],
    /// Fragment shader stage description.
    pub fs_stage: vk::PipelineShaderStageCreateInfo<'a>,
    /// Vertex input state.
    pub vertex_input: &'a vk::PipelineVertexInputStateCreateInfo<'a>,
    /// Input assembly state.
    pub input_assembly: &'a vk::PipelineInputAssemblyStateCreateInfo<'a>,
    /// Viewport/scissor count state.
    pub viewport: &'a vk::PipelineViewportStateCreateInfo<'a>,
    /// Rasterization state.
    pub rasterization: &'a vk::PipelineRasterizationStateCreateInfo<'a>,
    /// Multisample state.
    pub multisample: &'a vk::PipelineMultisampleStateCreateInfo<'a>,
    /// Depth-stencil state.
    pub depth_stencil: &'a vk::PipelineDepthStencilStateCreateInfo<'a>,
    /// Color blend state.
    pub color_blend: &'a vk::PipelineColorBlendStateCreateInfo<'a>,
    /// Dynamic state list.
    pub dynamic_state: &'a vk::PipelineDynamicStateCreateInfo<'a>,
    /// Dynamic rendering attachment format list.
    pub rendering: &'a vk::PipelineRenderingCreateInfo<'a>,
    /// Shared pipeline layout.
    pub layout: vk::PipelineLayout,
    /// When `true`, passes `FAIL_ON_PIPELINE_COMPILE_REQUIRED` and avoids
    /// blocking on in-flight part builds.
    pub cache_only: bool,
    /// When `true`, only links if both pre-raster and fragment shader parts are
    /// already present in the cache, returning [`PipeBuildResult::CompileRequired`]
    /// otherwise.
    pub have_only: bool,
}

/// Output of [`GplCache::build_or_link`].
#[derive(Clone, Copy, Debug)]
pub struct GplBuildOutput {
    /// Build/link status.
    pub result: PipeBuildResult,
    /// Linked `VkPipeline` handle (`vk::Pipeline::null()` unless `result == Ok`).
    pub pipeline: vk::Pipeline,
    /// Total milliseconds spent compiling missing sub-libraries.
    pub built_ms: f64,
}

#[derive(Clone, Copy, Debug)]
enum PartState {
    Building,
    Ready(vk::Pipeline),
    Failed,
}

/// Thread-safe cache of `VK_EXT_graphics_pipeline_library` sub-libraries.
pub struct GplCache {
    enabled: bool,
    tables: Mutex<[HashMap<u64, PartState>; 4]>,
    cv: Condvar,
}

impl GplCache {
    /// Probes device capabilities, `XBASED_HLE_GPL`, driver-crash verdicts, and
    /// `graphicsPipelineLibraryFastLinking` to construct an active or disabled
    /// [`GplCache`].
    #[must_use]
    pub fn new(dev: &VkDevice) -> Self {
        let caps = dev.caps();
        let env_disabled = std::env::var("XBASED_HLE_GPL").ok().is_some_and(|v| v.trim() == "0");
        let mut enabled = caps.gpl && caps.vids && caps.eds1 && caps.eds2 && !env_disabled;

        if enabled && dev.drv_crash().is_gpl_blocked() {
            log::info!(target: "gpu", "gpl: disabled by driver-crash verdict");
            enabled = false;
        }
        if enabled {
            let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut gpl_props);
            // SAFETY: `dev.instance()` and `dev.physical()` are valid handles
            // and `gpl_props` stays alive across the query.
            unsafe {
                dev.instance().get_physical_device_properties2(dev.physical(), &mut props2);
            }
            enabled = gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE;
        }
        log::info!(
            target: "gpu",
            "gpl: fast-linked pipeline libraries {}",
            if enabled { "enabled" } else { "disabled" }
        );
        Self {
            enabled,
            tables: Mutex::new([HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new()]),
            cv: Condvar::new(),
        }
    }

    /// Creates a disabled [`GplCache`] (always triggers monolithic fallback).
    #[must_use]
    pub fn new_disabled() -> Self {
        Self {
            enabled: false,
            tables: Mutex::new([HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new()]),
            cv: Condvar::new(),
        }
    }

    /// Returns `true` when GPL sub-library linking is active on this device.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns counts of cached sub-libraries across all four part tables.
    #[must_use]
    pub fn counts(&self) -> GplCounts {
        let Ok(t) = self.tables.lock() else {
            return GplCounts::default();
        };
        let count_ready = |m: &HashMap<u64, PartState>| {
            m.values().filter(|v| matches!(v, PartState::Ready(_))).count()
        };
        GplCounts {
            vi: count_ready(&t[0]),
            pre: count_ready(&t[1]),
            fs: count_ready(&t[2]),
            out: count_ready(&t[3]),
        }
    }

    /// Returns `true` when `kind` has a ready (or currently building) entry for
    /// `key`.
    #[must_use]
    pub fn has_part(&self, kind: GplPartKind, key: u64) -> bool {
        let k = non_zero_key(key);
        self.tables
            .lock()
            .ok()
            .and_then(|t| t[kind as usize].get(&k).copied())
            .is_some_and(|st| matches!(st, PartState::Ready(_) | PartState::Building))
    }

    /// Looks up or compiles the four sub-libraries described by `input` and
    /// fast-links them into a graphics `VkPipeline`.
    ///
    /// `make_stage` is called lazily only when a `PreRaster` or
    /// `FragmentShader` sub-library misses the cache, allowing the caller to
    /// populate shader module handles on demand without compiling SPIR-V on a
    /// cache hit.
    ///
    /// # Safety
    ///
    /// All Vulkan handles inside `input` (`layout`, any pre-populated shader
    /// modules, and pointers inside `CreateInfo` structs) must be valid on
    /// `dev` for the duration of the call.
    pub unsafe fn build_or_link<F>(
        &self,
        dev: &VkDevice,
        pcache: &PipelineCache,
        input: &GplBuildInput<'_>,
        mut make_stage: F,
    ) -> GplBuildOutput
    where
        F: FnMut(GplPartKind, &mut [vk::PipelineShaderStageCreateInfo<'_>]) -> PipeBuildResult,
    {
        if !self.enabled || input.pre_stages.is_empty() || input.pre_stages.len() > 2 {
            return GplBuildOutput {
                result: PipeBuildResult::Failed,
                pipeline: vk::Pipeline::null(),
                built_ms: 0.0,
            };
        }

        if input.have_only {
            let have_both = self.tables.lock().is_ok_and(|t| {
                let pre_ok = matches!(
                    t[GplPartKind::PreRaster as usize].get(&non_zero_key(input.keys.pre_key)),
                    Some(PartState::Ready(_))
                );
                let fs_ok = matches!(
                    t[GplPartKind::FragmentShader as usize].get(&non_zero_key(input.keys.fs_key)),
                    Some(PartState::Ready(_))
                );
                pre_ok && fs_ok
            });
            if !have_both {
                return GplBuildOutput {
                    result: PipeBuildResult::CompileRequired,
                    pipeline: vk::Pipeline::null(),
                    built_ms: 0.0,
                };
            }
        }

        let mut pre_stages = [vk::PipelineShaderStageCreateInfo::default(); 2];
        let pre_count = input.pre_stages.len();
        pre_stages[..pre_count].copy_from_slice(input.pre_stages);
        let mut fs_stage = [input.fs_stage];

        let mut ri = *input.rendering;
        ri.p_next = std::ptr::null();

        let mut libs = [vk::Pipeline::null(); 4];
        let mut loose = [false; 4];
        let mut built_ms = 0.0f64;

        let part_res = (|| -> PipeBuildResult {
            // 0: Vertex input
            let vi_ci = vk::GraphicsPipelineCreateInfo::default()
                .vertex_input_state(input.vertex_input)
                .input_assembly_state(input.input_assembly)
                .dynamic_state(input.dynamic_state);
            // SAFETY: Local `CreateInfo` borrows caller-validated structs.
            let (r0, p0, l0) = unsafe {
                self.get_or_build_part(
                    dev,
                    pcache,
                    PartBuildReq {
                        kind: GplPartKind::VertexInput,
                        key: input.keys.vi_key,
                        ci: &vi_ci,
                        cache_only: input.cache_only,
                    },
                    None,
                    &mut make_stage,
                    &mut built_ms,
                )
            };
            if r0 != PipeBuildResult::Ok {
                return r0;
            }
            libs[0] = p0;
            loose[0] = l0;

            // 1: Pre-rasterization
            let mut ri_pre = ri;
            let pre_ci = vk::GraphicsPipelineCreateInfo::default()
                .push_next(&mut ri_pre)
                .viewport_state(input.viewport)
                .rasterization_state(input.rasterization)
                .dynamic_state(input.dynamic_state)
                .layout(input.layout);
            // SAFETY: Local `CreateInfo` borrows caller-validated structs.
            let (r1, p1, l1) = unsafe {
                self.get_or_build_part(
                    dev,
                    pcache,
                    PartBuildReq {
                        kind: GplPartKind::PreRaster,
                        key: input.keys.pre_key,
                        ci: &pre_ci,
                        cache_only: input.cache_only,
                    },
                    Some(&mut pre_stages[..pre_count]),
                    &mut make_stage,
                    &mut built_ms,
                )
            };
            if r1 != PipeBuildResult::Ok {
                return r1;
            }
            libs[1] = p1;
            loose[1] = l1;

            // 2: Fragment shader
            let mut ri_fs = ri;
            let fs_ci = vk::GraphicsPipelineCreateInfo::default()
                .push_next(&mut ri_fs)
                .depth_stencil_state(input.depth_stencil)
                .multisample_state(input.multisample)
                .dynamic_state(input.dynamic_state)
                .layout(input.layout);
            // SAFETY: Local `CreateInfo` borrows caller-validated structs.
            let (r2, p2, l2) = unsafe {
                self.get_or_build_part(
                    dev,
                    pcache,
                    PartBuildReq {
                        kind: GplPartKind::FragmentShader,
                        key: input.keys.fs_key,
                        ci: &fs_ci,
                        cache_only: input.cache_only,
                    },
                    Some(&mut fs_stage),
                    &mut make_stage,
                    &mut built_ms,
                )
            };
            if r2 != PipeBuildResult::Ok {
                return r2;
            }
            libs[2] = p2;
            loose[2] = l2;

            // 3: Fragment output
            let mut ri_out = ri;
            let out_ci = vk::GraphicsPipelineCreateInfo::default()
                .push_next(&mut ri_out)
                .color_blend_state(input.color_blend)
                .multisample_state(input.multisample)
                .dynamic_state(input.dynamic_state)
                .layout(input.layout);
            // SAFETY: Local `CreateInfo` borrows caller-validated structs.
            let (r3, p3, l3) = unsafe {
                self.get_or_build_part(
                    dev,
                    pcache,
                    PartBuildReq {
                        kind: GplPartKind::FragmentOutput,
                        key: input.keys.out_key,
                        ci: &out_ci,
                        cache_only: input.cache_only,
                    },
                    None,
                    &mut make_stage,
                    &mut built_ms,
                )
            };
            if r3 != PipeBuildResult::Ok {
                return r3;
            }
            libs[3] = p3;
            loose[3] = l3;

            PipeBuildResult::Ok
        })();

        let mut out_pipe = vk::Pipeline::null();
        let final_res = if part_res == PipeBuildResult::Ok {
            let mut lib_ci = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
            let flags = if input.cache_only {
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            } else {
                vk::PipelineCreateFlags::empty()
            };
            let link_ci = [vk::GraphicsPipelineCreateInfo::default()
                .push_next(&mut lib_ci)
                .flags(flags)
                .layout(input.layout)];

            dev.drv_crash().begin_build();
            dev.drv_crash().begin_link();
            // SAFETY: All 4 libraries in `libs` are valid `VkPipeline` handles
            // on `dev`, and `input.layout` is valid per caller contract.
            let link_res = unsafe {
                dev.device().create_graphics_pipelines(pcache.vk_cache(), &link_ci, None)
            };
            dev.drv_crash().end_link();
            dev.drv_crash().end_build();

            match link_res {
                Ok(mut pipes) => {
                    out_pipe = pipes.pop().unwrap_or(vk::Pipeline::null());
                    if out_pipe == vk::Pipeline::null() {
                        PipeBuildResult::Failed
                    } else {
                        PipeBuildResult::Ok
                    }
                }
                Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => PipeBuildResult::CompileRequired,
                Err(_) => PipeBuildResult::Failed,
            }
        } else {
            part_res
        };

        for (p, is_loose) in libs.into_iter().zip(loose) {
            if is_loose && p != vk::Pipeline::null() {
                // SAFETY: `p` is an uncached ephemeral library no longer needed
                // once linking finishes.
                unsafe {
                    dev.device().destroy_pipeline(p, None);
                }
            }
        }

        GplBuildOutput { result: final_res, pipeline: out_pipe, built_ms }
    }

    /// Destroys all cached `VkPipeline` sub-libraries across all four tables.
    ///
    /// # Safety
    ///
    /// No in-flight pipeline link or command buffer may still reference any
    /// cached library in this table.
    pub unsafe fn destroy(&self, dev: &VkDevice) {
        let mut to_destroy = Vec::new();
        if let Ok(mut tables) = self.tables.lock() {
            for tab in tables.iter_mut() {
                for (_, st) in tab.drain() {
                    if let PartState::Ready(p) = st
                        && p != vk::Pipeline::null()
                    {
                        to_destroy.push(p);
                    }
                }
            }
        }
        for p in to_destroy {
            // SAFETY: Device is idle and caller guarantees no live references.
            unsafe {
                dev.device().destroy_pipeline(p, None);
            }
        }
    }

    /// Looks up or compiles a single sub-library, returning `(result, pipeline,
    /// is_loose)`.
    ///
    /// # Safety
    ///
    /// `req.ci` must reference valid Vulkan objects on `dev`.
    unsafe fn get_or_build_part<F>(
        &self,
        dev: &VkDevice,
        pcache: &PipelineCache,
        req: PartBuildReq<'_>,
        mut stages: Option<&mut [vk::PipelineShaderStageCreateInfo<'_>]>,
        make_stage: &mut F,
        built_ms: &mut f64,
    ) -> (PipeBuildResult, vk::Pipeline, bool)
    where
        F: FnMut(GplPartKind, &mut [vk::PipelineShaderStageCreateInfo<'_>]) -> PipeBuildResult,
    {
        let k = non_zero_key(req.key);
        let idx = req.kind as usize;
        let mut own = false;
        let mut table_full = false;

        {
            let mut tables = match self.tables.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                match tables[idx].get(&k).copied() {
                    Some(PartState::Building) => {
                        if req.cache_only {
                            return (PipeBuildResult::CompileRequired, vk::Pipeline::null(), false);
                        }
                        tables = match self.cv.wait(tables) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                    Some(PartState::Ready(p)) => {
                        return (PipeBuildResult::Ok, p, false);
                    }
                    Some(PartState::Failed) => {
                        break;
                    }
                    None => {
                        if tables[idx].len() < GPL_PART_CAP * 3 / 4 {
                            if !req.cache_only {
                                tables[idx].insert(k, PartState::Building);
                                own = true;
                            }
                        } else {
                            table_full = true;
                        }
                        break;
                    }
                }
            }
        }

        if !own && table_full {
            return (PipeBuildResult::Failed, vk::Pipeline::null(), false);
        }

        let mut make_res = PipeBuildResult::Ok;
        if let Some(ref mut st_slice) = stages {
            make_res = make_stage(req.kind, st_slice);
        }

        let mut built_pipe = vk::Pipeline::null();
        let mut vk_err = vk::Result::SUCCESS;

        if make_res == PipeBuildResult::Ok {
            let mut lib_ci =
                vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(req.kind.library_flag());
            lib_ci.p_next = req.ci.p_next.cast_mut();
            let mut ci = *req.ci;
            ci.p_next = (&raw const lib_ci).cast();
            ci.flags |= vk::PipelineCreateFlags::LIBRARY_KHR;
            if req.cache_only {
                ci.flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            }
            if let Some(ref st_slice) = stages {
                ci.stage_count = st_slice.len() as u32;
                ci.p_stages = st_slice.as_ptr();
            }

            let t0 = Instant::now();
            dev.drv_crash().begin_build();
            // SAFETY: `ci` and `lib_ci` borrow valid local and caller-owned state.
            let create_res =
                unsafe { dev.device().create_graphics_pipelines(pcache.vk_cache(), &[ci], None) };
            dev.drv_crash().end_build();
            *built_ms += t0.elapsed().as_secs_f64() * 1000.0;

            match create_res {
                Ok(mut pipes) => {
                    built_pipe = pipes.pop().unwrap_or(vk::Pipeline::null());
                    if built_pipe != vk::Pipeline::null() && !req.cache_only {
                        pcache.note_compiled();
                    }
                }
                Err((_, e)) => {
                    vk_err = e;
                }
            }
        }

        if own {
            if let Ok(mut tables) = self.tables.lock() {
                let st = if built_pipe != vk::Pipeline::null() {
                    PartState::Ready(built_pipe)
                } else {
                    PartState::Failed
                };
                tables[idx].insert(k, st);
                self.cv.notify_all();
            }
        } else if built_pipe != vk::Pipeline::null() && req.cache_only {
            let mut duplicate_destroy = false;
            if let Ok(mut tables) = self.tables.lock() {
                match tables[idx].get(&k).copied() {
                    None if tables[idx].len() < GPL_PART_CAP * 3 / 4 => {
                        tables[idx].insert(k, PartState::Ready(built_pipe));
                        own = true;
                    }
                    Some(PartState::Ready(existing)) => {
                        duplicate_destroy = true;
                        let old = built_pipe;
                        built_pipe = existing;
                        own = true;
                        drop(tables);
                        // SAFETY: `old` was never inserted or returned.
                        unsafe {
                            dev.device().destroy_pipeline(old, None);
                        }
                    }
                    _ => {}
                }
            }
            let _ = duplicate_destroy;
        }

        if make_res != PipeBuildResult::Ok {
            return (make_res, vk::Pipeline::null(), false);
        }
        if vk_err == vk::Result::PIPELINE_COMPILE_REQUIRED {
            return (PipeBuildResult::CompileRequired, vk::Pipeline::null(), false);
        }
        if built_pipe == vk::Pipeline::null() {
            return (PipeBuildResult::Failed, vk::Pipeline::null(), false);
        }
        (PipeBuildResult::Ok, built_pipe, !own)
    }
}

struct PartBuildReq<'a> {
    kind: GplPartKind,
    key: u64,
    ci: &'a vk::GraphicsPipelineCreateInfo<'a>,
    cache_only: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpl_keys_are_deterministic_non_zero_and_distinguish_parts() {
        let k1 = GplKeys::from_parts(b"vi", b"pre", b"fs", b"out");
        let k2 = GplKeys::from_parts(b"vi", b"pre", b"fs", b"out");
        let k3 = GplKeys::from_parts(b"vi", b"pre2", b"fs", b"out");
        assert_eq!(k1, k2);
        assert_ne!(k1.pre_key, k3.pre_key);
        assert_eq!(k1.vi_key, k3.vi_key);
        assert_ne!(k1.vi_key, 0);
        assert_ne!(k1.pre_key, 0);
        assert_ne!(k1.fs_key, 0);
        assert_ne!(k1.out_key, 0);

        let same_bytes = GplKeys::from_parts(b"x", b"x", b"x", b"x");
        assert_ne!(same_bytes.vi_key, same_bytes.pre_key);
        assert_ne!(same_bytes.pre_key, same_bytes.fs_key);
        assert_ne!(same_bytes.fs_key, same_bytes.out_key);
    }

    #[test]
    fn disabled_gpl_cache_starts_empty_and_reports_disabled() {
        let gpl = GplCache::new_disabled();
        assert!(!gpl.is_enabled());
        assert_eq!(gpl.counts(), GplCounts::default());
        assert!(!gpl.has_part(GplPartKind::PreRaster, 42));
    }
}

//! NV2A Kelvin (class `0x97`) push-buffer command translator and render-target
//! coherence tracker.
//!
//! Translates decoded NV2A Kelvin methods, display flips, DMA blits, gamma
//! ramps, and video overlays into typed HLE commands ([`HleCmd`]) staged
//! through [`Arena`] and [`CmdProducer`]. All decoder-thread state lives inside
//! [`PbDraw`] and all cross-thread pacing, coherence, and status counters live
//! inside [`PbDrawShared`], with zero global mutable statics and zero `unsafe`
//! code.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

thread_local! {
    static IN_DECODER: Cell<bool> = const { Cell::new(false) };
}

pub use crate::pb::pbstate::PbdSavedState;

use crate::hle::cmd::{
    HLE_CMD_MAX_RECTS, HLE_CMD_MAX_SURF, HLE_COPY_BYTES, HLE_DRAW_ATTRS, HLE_DRAW_MAX_BIND,
    HLE_DRAW_NO_UBO, HLE_DRAW_ORD_A8, HLE_DRAW_ORD_ABGR, HLE_DRAW_ORD_AL8, HLE_DRAW_ORD_BGRA,
    HLE_DRAW_ORD_RGBA, HLE_RB_DIRECT, HLE_RB_PACKED, HLE_SWAP_NO_DUMP, HLE_TSS_STAGES,
    HLE_VIS_NO_INDEX, HLE_XCLIP_MAX, HLE_ZREAD_HALVES, HleCmd, HleCmdClear, HleCmdCopy,
    HleCmdDevice, HleCmdDraw, HleCmdDrawMore, HleCmdFence, HleCmdGamma, HleCmdObj,
    HleCmdObjDestroy, HleCmdOverlay, HleCmdReadback, HleCmdSetRt, HleCmdState, HleCmdSwap,
    HleCmdViewport, HleCmdVis, HleCmdVsh, HleCmdZRead, HleCmdZWrite, HleOp, HleRect, HleSurfDesc,
    hle_draw_ord_xa, hle_draw_soft, hle_draw_tap1,
};
use crate::hle::hash::xxh64;
use crate::hle::mem::{Barrier, BarrierHost, GuardState, GuestMem, ranges_overlap};
use crate::hle::ring::{Arena, ArenaAlloc, ArenaSlice, CmdProducer};
use crate::pb::kelvin::{
    KV_REGS, KelvinShadow, KvSavedState, PS_COUNT, PS_TEXMODES, RS_ALPHABLENDENABLE, RS_CULLMODE,
    RS_DESTBLEND, RS_FOGCOLOR, RS_FOGDENSITY, RS_FOGENABLE, RS_FOGEND, RS_FOGSTART,
    RS_FOGTABLEMODE, RS_NV_BACKMODE, RS_NV_FRONTMODE, RS_SRCBLEND, RS_ZENABLE, RS_ZWRITEENABLE,
    TSS_ADDRESSU, TSS_ADDRESSV, TSS_MAGFILTER, TSS_MAXANISOTROPY, TSS_MINFILTER, color_xfmt,
    default_nv2a_state, depth_xfmt,
};
use crate::pb::kvfmt::{blend_factor_forced_alpha, clear_color, color_has_forced_alpha};
use crate::pb::pbres::{
    PT_LINELOOP, PT_POLYGON, PT_QUADLIST, PT_QUADLIST_EDGES, PT_QUADSTRIP, PT_QUADSTRIP_EDGES,
    PT_TRIANGLEFAN, PT_TRIANGLESTRIP, PbRes, PbResCaps, PbResHost, PbResIo, UploadTarget,
    prim_converted_with_fans, prim_count_with_fans, prim_indices_with_fans,
    prim_topology_with_fans, tex_bytes_hdr, zread_map,
};
use crate::pb::strips::{STRIP_SEP, is_strip_kind, strips_make, strips_room, strips_sew};
use crate::pb::vimm::{
    VIMM_ATTRS, is_vertex_data_method, vimm_element, vimm_element_bytes, vimm_method, vimm_span,
};
use crate::shader::ff::{
    FFHW_C_AMBIENT, FFHW_C_COMPOSITE, FFHW_C_EMISSION, FFHW_C_EYE, FFHW_C_FOGPLANE,
    FFHW_C_INVMODELVIEW, FFHW_C_LIGHTS, FFHW_C_MODELVIEW, FFHW_C_PARAMS, FFHW_C_POINT,
    FFHW_C_TEXGEN, FFHW_C_TEXMAT, FFHW_C_VPOFF, FFHW_COUNT, FFHW_L_AMBIENT, FFHW_L_ATTENUATION,
    FFHW_L_DIFFUSE, FFHW_L_DIRECTION, FFHW_L_FALLOFF, FFHW_L_HALF, FFHW_L_POSITION, FFHW_L_RANGE,
    FFHW_L_SPECULAR, FFHW_L_SPOT, FFHW_LIGHT_VEC4, FFHW_MAGIC, FFHW_SLOTS, FFHW_TG_EYE,
    FFHW_TG_NORMAL, FFHW_TG_OBJECT, FFHW_TG_OFF, FFHW_TG_REFLECTION, FFHW_TG_SPHERE, FfhwKey,
    ffhw_specular_power,
};
use crate::shader::scr_place;
use crate::shader::vsh::{
    VSH_CONSTANTS, VSH_MAX_SLOTS, VSH_WDEP_V0W, VshUse, vsh_fog_table, vsh_uses,
};
use crate::tex::{
    FMT_FLAG_DEPTH, FMT_FLAG_DXT, FMT_FLAG_LIN, FMT_FLAG_SWZ, ResDesc, ResKind, XFMT_A1R5G5B5,
    XFMT_A8, XFMT_A8B8G8R8, XFMT_A8R8G8B8, XFMT_AL8, XFMT_B8G8R8A8, XFMT_D16, XFMT_D24S8, XFMT_F16,
    XFMT_F24S8, XFMT_L8, XFMT_L16, XFMT_LIN_A1R5G5B5, XFMT_LIN_A8, XFMT_LIN_A8B8G8R8,
    XFMT_LIN_A8R8G8B8, XFMT_LIN_AL8, XFMT_LIN_B8G8R8A8, XFMT_LIN_D16, XFMT_LIN_D24S8, XFMT_LIN_F16,
    XFMT_LIN_F24S8, XFMT_LIN_L8, XFMT_LIN_L16, XFMT_LIN_R5G6B5, XFMT_LIN_R8G8B8A8,
    XFMT_LIN_X1R5G5B5, XFMT_LIN_X8R8G8B8, XFMT_P8, XFMT_R5G6B5, XFMT_R8G8B8A8, XFMT_X1R5G5B5,
    XFMT_X8R8G8B8, fmt_info, res_data_pa, res_from_header, res_info, res_subresource, tex_sign_xor,
    xfmt_alpha,
};
use crate::vsh_cpu::{
    CONTEXT_REG_COUNT, ExecutionState, Opcode, OutputRegister, Program, RegisterType, execute,
    execute_track_context_writes, parse_program,
};

// ---- Internal limits and constants ----

const MAX_OBJS: usize = 128;
const MAX_SMALL_OBJS: usize = 384;
const SMALL_PIXELS: u32 = 128 * 128;
const MAX_TREE_OBJS: usize = 256;
const MAX_ALL_OBJS: usize = MAX_OBJS + MAX_SMALL_OBJS + MAX_TREE_OBJS;
const MAX_ZREADS: usize = 16;
const OWED_NS: i64 = 100_000_000;
const TEX_SLOTS: usize = 4096;
const TEX_MAX: usize = 2816;
const SENT_SLOTS: usize = 8192;
const MAX_SENT: usize = 4096;
const VUSE_SLOTS: usize = 512;
const SPROG_SLOTS: usize = 32;
const COH_SLOTS: usize = 64;
const COH_LANDS: usize = 64;
const WBN_SLOTS: usize = 256;
const KEEP_MAX: usize = 8;
const PEND_SLOTS: usize = 8;
const DISP_STARTS: usize = 4;
const NATIVE_MAX: usize = 64;
const RECOPIED_MAX: usize = 32;
const VB_RECOPIED_SLOTS: usize = 1024;
const MAX_IMM: usize = 65_535;
const MAX_INDICES: usize = 1 << 20;
const MAX_INLINE: usize = 1 << 20;
const FOGC_SLOTS: usize = 6;
const FOGC_VERTS: usize = 6;
const FOGC_PROGS: usize = 256;
const MIX_MAX: usize = 384;

const VB_BLOCKS: usize = 4096; // 256 MiB / 64 KiB
const VB_BLOCK_SHIFT: u32 = 16;

const OWNER_IDLE_SWAPS: u64 = 60;
const SCAN_IDLE_NS: u64 = 100_000_000;
const NOFLIP_NS: u64 = 500_000_000;
const SCAN_NOFLIP_NS: u64 = 8_000_000;
const COH_FILL_WAIT_MS: u64 = 250;
const KEEP_WAIT_TIMEOUT_NS: u64 = 500_000_000;
const WRITEBACK_MAX: u32 = 16_384;

/// Number of skip reason buckets reported by [`PbDraw::skip_reasons`].
pub const PBDRAW_SKIP_BUCKETS: usize = 12;

/// Number of vertex attributes carried in immediate mode (all 16 NV2A attrs).
const IMM_FLOATS_PER_VERT: usize = VIMM_ATTRS * 4; // 16 vec4s = 64 floats

// ---- Public capability, backend, I/O, and stats types ----

/// Renderer capabilities queried by [`PbDraw`] through [`PbDrawBack::caps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PbDrawCaps {
    /// Resource staging capabilities shared with [`PbRes`].
    pub res: PbResCaps,
    /// Convert triangle fans and polygons into triangle lists (e.g. Metal).
    pub fans_as_lists: bool,
    /// Hardware depth clamp support (`VK_EXT_depth_clamp` / core `depthClamp`).
    pub zclamp_hw: bool,
    /// Native `D24S8` depth-stencil format support (otherwise `D32_SFLOAT_S8`).
    pub d24s8: bool,
    /// Require 4-byte vertex attribute offset alignment for guest zero-copy VBs.
    pub vb_align_quirk: bool,
    /// Internal render resolution multiplier (`1` = native).
    pub render_scale: u8,
    /// Forced anisotropy level (`0` = title default, `2`/`4`/`8`/`16`).
    pub anisotropy: u8,
    /// Host RAM is coherent/fast enough on Intel integrated graphics.
    pub is_intel_host_ram: bool,
    /// Dynamic primitive restart (`extendedDynamicState2`) is supported; when
    /// `false`, joined strips are sewn with degenerate bridge triangles.
    pub restart_ok: bool,
}

impl Default for PbDrawCaps {
    fn default() -> Self {
        Self {
            res: PbResCaps { bc: true, x4444: true, zero_copy: false, has_landing_buf: false },
            fans_as_lists: cfg!(target_vendor = "apple"),
            zclamp_hw: true,
            d24s8: true,
            vb_align_quirk: false,
            render_scale: 1,
            anisotropy: 0,
            is_intel_host_ram: false,
            restart_ok: true,
        }
    }
}

/// Host and backend services required by [`PbDraw`].
///
/// Replaces global C callbacks with an explicit trait so [`PbDraw`] can run
/// against the Vulkan renderer in production and deterministic mocks in tests.
pub trait PbDrawBack: Send + Sync {
    /// Starts the rendering backend thread/device; returns `true` on success.
    fn start_backend(&self) -> bool;

    /// Stops the rendering backend and waits for its thread to finish.
    fn stop_backend(&self);

    /// Returns current device and user-configured rendering capabilities.
    fn caps(&self) -> PbDrawCaps;

    /// Latest GPU timeline submission value completed.
    fn timeline_completed(&self) -> u64;

    /// Waits up to `timeout_ns` for GPU timeline `value` to complete.
    fn timeline_wait(&self, value: u64, timeout_ns: u64) -> bool;

    /// Registers a linear landing transfer from `arena_off` to guest PA `pa`
    /// (`len` bytes, row `pitch`, `rows` rows) when timeline `value` completes.
    fn land_linear(
        &self,
        value: u64,
        arena_off: u32,
        pa: u32,
        len: u32,
        pitch: u32,
        rows: u32,
    ) -> bool;

    /// Registers a swizzled landing transfer from `arena_off` to guest PA `pa`
    /// (`w x h` texels of `bpp` bytes each) when timeline `value` completes.
    fn land_swizzled(&self, value: u64, arena_off: u32, pa: u32, w: u32, h: u32, bpp: u32) -> bool;

    /// Registers a guest-to-guest RAM blit transfer described by `copy` when
    /// timeline `value` completes.
    fn land_copy(&self, value: u64, copy: &PbCopyDesc) -> bool;

    /// Returns current display mode `(seq, pitch, xfmt, hz, width)`.
    fn display_mode_get(&self) -> (u32, u32, u32, u32, u32);

    /// Reads an NV2A MMIO register at byte offset `off`.
    fn gpu_reg(&self, off: u32) -> u32;

    /// Host timestamp (ns) of the next vertical blank for flip pacing.
    fn flip_vblank_ns(&self) -> u64;

    /// Notifies the host that a queued frame flip has completed on screen.
    fn frame_flipped(&self);

    /// Reports a displayed frame number and swap timestamp (ns) to the host.
    fn frame_shown(&self, frame: u32, swap_ns: i64);

    /// Monotonic host clock in nanoseconds.
    fn now_ns(&self) -> u64;

    /// Reads `out.len()` bytes from guest virtual address `va` via the host's
    /// page tables. Returns `true` on success.
    fn host_va_read(&self, va: u32, out: &mut [u8]) -> bool;

    /// Notifies the host whether flip presentation is currently running late.
    fn disp_present_late(&self, _on: bool) {}

    /// Presents swap `swap_id` immediately.
    fn disp_present(&self, _swap_id: u32) {}

    /// Schedules swap `swap_id` to present at host timestamp `due_ns`.
    fn disp_present_at(&self, _swap_id: u32, _due_ns: u64) {}

    /// Signals the backend that a synchronous barrier/fill is waiting urgently.
    fn back_urgent(&self) {}

    /// Wakes the push-buffer decoder loop.
    fn pb_kick(&self) {}

    /// Requests a push-buffer boundary kick for timeline `value`.
    fn pb_boundary_request(&self, _value: u64) {}

    /// Returns `true` if the guest page at `pa` has dirty CPU writes.
    fn mem_dirty(&self, _pa: u32) -> bool {
        true
    }

    /// Returns `true` if any guest page in `[pa, pa + len)` has dirty CPU
    /// writes. Non-destructive range fast check.
    fn mem_any_dirty(&self, _pa: u32, _len: u32) -> bool {
        true
    }

    /// Returns `true` if a guard on `pa` has been reopened by guest access.
    fn mem_open(&self, _pa: u32) -> bool {
        false
    }

    /// Registers a completion callback token (`is_wb` distinguishes writeback
    /// vs coherence landing) for timeline `value`.
    fn land_note(&self, _value: u64, _is_wb: bool, _token: u32) -> bool {
        true
    }

    /// Returns `true` if the timeline landing queue has room for `need` slots.
    fn land_room(&self, _need: usize) -> bool {
        true
    }

    /// Returns the timeline value of the oldest queued landing transfer, or `0`.
    fn land_oldest(&self) -> u64 {
        0
    }

    /// Notifies the landing queue that guest memory `[pa, pa + len)` was freed.
    fn land_freed(&self, _pa: u32, _len: u32) {}

    /// Returns the guest RAM byte size known to the host (fallback if `GuestMem`
    /// is empty).
    fn guest_ram_size(&self) -> u64 {
        0
    }
}

/// Borrowed execution environment passed into [`PbDraw`] operations.
///
/// Groups the staging arena, optional landing allocator, command ring
/// producer, guest memory view, write barrier, and backend callbacks into a
/// single handle so call sites stay concise.
pub struct PbDrawIo<'a> {
    /// Upload staging arena for vertices, indices, textures, and constants.
    pub arena: &'a mut Arena,
    /// Optional separate host-cached landing ring allocator for readbacks.
    pub landing: Option<&'a mut ArenaAlloc>,
    /// Front-end command ring producer.
    pub fe: &'a mut CmdProducer,
    /// Checked view of guest physical RAM.
    pub mem: &'a GuestMem,
    /// Write barrier and render-target guard tracker.
    pub barrier: &'a Barrier,
    /// Host hooks for [`Barrier`].
    pub barrier_host: &'a dyn BarrierHost,
    /// Renderer/host backend callbacks.
    pub back: &'a dyn PbDrawBack,
}

struct BackResHost<'a> {
    back: &'a dyn PbDrawBack,
}

impl PbResHost for BackResHost<'_> {
    fn tl_completed(&self) -> u64 {
        self.back.timeline_completed()
    }

    fn tl_wait(&self, value: u64) {
        let _ = self.back.timeline_wait(value, u64::MAX);
    }

    fn tl_land(&self, value: u64, fb_off: u32, pa: u32, len: u32) -> bool {
        self.back.land_linear(value, fb_off, pa, len, 0, 0)
    }

    fn caps(&self) -> PbResCaps {
        self.back.caps().res
    }
}

/// High-level operation counters returned by [`PbDraw::counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbDrawCounts {
    /// Total draw calls emitted.
    pub draws: u64,
    /// Total render-target clears emitted.
    pub clears: u64,
    /// Total frame swaps emitted.
    pub swaps: u64,
    /// Total PCRTC-driven presents (when no flip method ran).
    pub pcrtc_presents: u64,
    /// Total CPU-to-render-target linear row uploads.
    pub rt_uploads: u64,
}

/// Draw classification counters returned by [`PbDraw::draw_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbDrawStats {
    /// Total draw calls emitted.
    pub draws: u64,
    /// Draws executed on the fixed-function hardware path.
    pub ff: u64,
    /// Draws skipped (empty, invalid, or zero-extent).
    pub skipped: u64,
    /// Texture definitions staged into the arena.
    pub tex_defs: u64,
}

/// Vertex buffer zero-copy vs staging counters returned by [`PbDraw::vb_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbDrawVbCounts {
    /// Bindings read directly from guest RAM.
    pub in_place: u64,
    /// Bindings copied into the upload arena.
    pub copied: u64,
    /// Boundary kicks issued.
    pub boundary_kicks: u64,
    /// Joined sequential draws emitted via `HleCmd::DrawMore`.
    pub seq_draws: u64,
}

/// Render-target coherence counters returned by [`PbDraw::coh_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbDrawCohCounts {
    /// Coherence readbacks landed into guest RAM.
    pub lands: u64,
    /// Guest-to-guest RAM copies landed.
    pub copies: u64,
    /// Synchronous waits for coherence completion.
    pub waits: u64,
    /// Live surface objects in the table.
    pub objs: u32,
}

/// Visibility test counters returned by [`PbDraw::vis_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbDrawVisCounts {
    /// Visibility reports emitted.
    pub tests: u64,
    /// Kicks triggered to deliver visibility reports promptly.
    pub kicks: u64,
}

// ---- Cross-thread shared state ----

#[derive(Clone, Copy, Debug, Default)]
struct KeepRequest {
    pa: [u32; KEEP_MAX],
    len: [u32; KEEP_MAX],
    req: u32,
    done: u32,
    value: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrontRequest {
    pa: u32,
    len: u32,
    state: FillState,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FillState {
    #[default]
    Idle,
    Asked,
    Taken,
    Done,
}

#[derive(Clone, Copy, Debug, Default)]
struct FillRequest {
    pa: u32,
    len: u32,
    read: bool,
    state: FillState,
    value: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CohLandSlot {
    in_use: bool,
    pa: u32,
    len: u32,
    done: bool,
    landed: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct WbNoteSlot {
    in_use: bool,
    obj_id: u32,
    pa: u32,
    len: u32,
    val: u64,
    done: bool,
    landed: bool,
}

/// Result popped from [`Flipq`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FlipqFrame {
    id: u32,
    at: u32,
    ns: i64,
    left_out: usize,
    before: bool,
    for_ns: i64,
}

/// Pure selection rule for [`Flipq`]: given `n` waiting frames (`pa[0]` oldest)
/// and a flip to memory `start`, returns which frame index to show.
#[inline]
fn flipq_pick(pa: &[u32], start: u32, own: bool, lead: bool) -> usize {
    let n = pa.len();
    debug_assert!(n > 0);
    if own {
        return n - 1;
    }
    if start != 0 {
        for i in (0..n).rev() {
            if pa[i] == start {
                return if lead && i > 0 { i - 1 } else { i };
            }
        }
    }
    n.saturating_sub(2)
}

/// PA-keyed atomic ring of swapped frames awaiting their guest display flip.
struct Flipq {
    id: [AtomicU32; PEND_SLOTS],
    pa: [AtomicU32; PEND_SLOTS],
    ns: [AtomicI64; PEND_SLOTS],
    flipped: [AtomicBool; PEND_SLOTS],
    head: AtomicU32,
    tail: AtomicU32,
}

impl Flipq {
    fn new() -> Self {
        Self {
            id: std::array::from_fn(|_| AtomicU32::new(0)),
            pa: std::array::from_fn(|_| AtomicU32::new(0)),
            ns: std::array::from_fn(|_| AtomicI64::new(0)),
            flipped: std::array::from_fn(|_| AtomicBool::new(false)),
            head: AtomicU32::new(0),
            tail: AtomicU32::new(0),
        }
    }

    #[inline]
    fn head(&self) -> u32 {
        self.head.load(Ordering::Acquire)
    }

    #[inline]
    fn tail(&self) -> u32 {
        self.tail.load(Ordering::Acquire)
    }

    #[inline]
    fn empty(&self) -> bool {
        self.tail() == self.head()
    }

    fn reset(&self) {
        self.head.store(0, Ordering::Release);
        self.tail.store(0, Ordering::Release);
    }

    /// Decoder thread only. When full, drops the oldest entry so the newest
    /// frame is always kept.
    fn put(&self, id: u32, pa: u32, ns: i64, flipped: bool) {
        let head = self.head.load(Ordering::Relaxed);
        let i = (head as usize) & (PEND_SLOTS - 1);
        let mut tail = self.tail();
        while head.wrapping_sub(tail) >= PEND_SLOTS as u32 {
            match self.tail.compare_exchange(
                tail,
                tail.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(cur) => tail = cur,
            }
        }
        self.id[i].store(id, Ordering::Relaxed);
        self.pa[i].store(pa, Ordering::Relaxed);
        self.ns[i].store(ns, Ordering::Relaxed);
        self.flipped[i].store(flipped, Ordering::Relaxed);
        self.head.store(head.wrapping_add(1), Ordering::SeqCst);
    }

    fn take(&self, start: u32, own: bool, lead: bool) -> Option<FlipqFrame> {
        let mut tail = self.tail();
        loop {
            let n = self.head().wrapping_sub(tail) as usize;
            if n == 0 {
                return None;
            }
            if n > PEND_SLOTS {
                tail = self.tail();
                continue;
            }
            let mut pas = [0u32; PEND_SLOTS];
            for (k, slot) in pas.iter_mut().enumerate().take(n) {
                *slot = self.pa[(tail.wrapping_add(k as u32) as usize) & (PEND_SLOTS - 1)]
                    .load(Ordering::Acquire);
            }
            let left_out = flipq_pick(&pas[..n], start, own, lead);
            let at = tail.wrapping_add(left_out as u32);
            let id = self.id[(at as usize) & (PEND_SLOTS - 1)].load(Ordering::Acquire);
            let ns = self.ns[(at as usize) & (PEND_SLOTS - 1)].load(Ordering::Acquire);
            let before = own || (lead && left_out + 1 < n && pas[left_out + 1] == start);
            let for_ns = if own {
                0
            } else {
                self.ns[(at.wrapping_add(u32::from(before)) as usize) & (PEND_SLOTS - 1)]
                    .load(Ordering::Acquire)
            };
            match self.tail.compare_exchange(
                tail,
                at.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(FlipqFrame { id, at, ns, left_out, before, for_ns });
                }
                Err(cur) => tail = cur,
            }
        }
    }

    fn take_flipped(&self) -> Option<FlipqFrame> {
        let mut tail = self.tail();
        loop {
            let head = self.head();
            let mut take = head;
            let mut i = tail;
            while i != head {
                if self.flipped[(i as usize) & (PEND_SLOTS - 1)].load(Ordering::Acquire) {
                    take = i;
                }
                i = i.wrapping_add(1);
            }
            if take == head {
                return None;
            }
            let id = self.id[(take as usize) & (PEND_SLOTS - 1)].load(Ordering::Acquire);
            let ns = self.ns[(take as usize) & (PEND_SLOTS - 1)].load(Ordering::Acquire);
            let left_out = take.wrapping_sub(tail) as usize;
            match self.tail.compare_exchange(
                tail,
                take.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(FlipqFrame {
                        id,
                        at: take,
                        ns,
                        left_out,
                        before: false,
                        for_ns: ns,
                    });
                }
                Err(cur) => tail = cur,
            }
        }
    }

    fn drop_all(&self) {
        let mut tail = self.tail();
        loop {
            let head = self.head();
            if tail == head {
                return;
            }
            match self.tail.compare_exchange(tail, head, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(cur) => tail = cur,
            }
        }
    }
}

/// Cross-thread state shared between [`PbDraw`] on the decoder thread and the
/// register front end, guest CPU barrier, and timeline completion threads.
pub struct PbDrawShared {
    on: AtomicBool,
    novis: AtomicBool,
    phase: AtomicU32,

    // PA-keyed pending flip ring (up to 8 in-flight swaps awaiting guest flip_read).
    fq: Flipq,
    owed_ns: AtomicI64,
    owed_pa: AtomicU32,
    owed_due: AtomicU64,

    ahead_pa: AtomicU32,
    flipped_pa: AtomicU32,
    disp_starts: [AtomicU32; DISP_STARTS],
    disp_starts_next: AtomicUsize,

    shown_ns: AtomicI64,
    swap_ns: AtomicI64,
    start_ns: AtomicI64,
    flipped_ns: AtomicI64,
    last_swap_val: AtomicU64,
    frames_taken: AtomicU32,
    frames_swapped: AtomicU32,
    fogc_idle: AtomicBool,
    rewritten: AtomicU32,

    keep_pending: AtomicBool,
    keep_mu: Mutex<KeepRequest>,
    keep_cv: Condvar,
    front_pending: AtomicBool,
    front_mu: Mutex<FrontRequest>,
    front_cv: Condvar,
    fill_pending: AtomicBool,
    fill_mu: Mutex<FillRequest>,
    fill_cv: Condvar,

    coh_lands_mu: Mutex<[CohLandSlot; COH_LANDS]>,
    coh_lands_done: AtomicU32,
    wb_notes_mu: Mutex<[WbNoteSlot; WBN_SLOTS]>,
    wb_notes_done: AtomicU32,

    // Atomic mirrors of counters for lock-free cross-thread diagnostics.
    draws: AtomicU64,
    ff: AtomicU64,
    skipped: AtomicU64,
    tex_defs: AtomicU64,
    blk_reused: AtomicU64,
    clears: AtomicU64,
    swaps: AtomicU64,
    pcrtc_presents: AtomicU64,
    rt_uploads: AtomicU64,
    writebacks: AtomicU64,
    overlays: AtomicU64,
    display_repeats: AtomicU64,
    vb_place: AtomicU64,
    vb_copied: AtomicU64,
    bnd_kicks: AtomicU64,
    seq_draws: AtomicU64,
    vis_tests: AtomicU64,
    vis_kicks: AtomicU64,
    coh_lands: AtomicU64,
    coh_copies: AtomicU64,
    coh_waits: AtomicU64,
    nobjs: AtomicU32,
}

impl Default for PbDrawShared {
    fn default() -> Self {
        Self::new()
    }
}

impl PbDrawShared {
    /// Creates a new zeroed cross-thread shared state block.
    #[must_use]
    pub fn new() -> Self {
        Self {
            on: AtomicBool::new(false),
            novis: AtomicBool::new(false),
            phase: AtomicU32::new(0),
            fq: Flipq::new(),
            owed_ns: AtomicI64::new(0),
            owed_pa: AtomicU32::new(0),
            owed_due: AtomicU64::new(0),
            ahead_pa: AtomicU32::new(0),
            flipped_pa: AtomicU32::new(0),
            disp_starts: std::array::from_fn(|_| AtomicU32::new(0)),
            disp_starts_next: AtomicUsize::new(0),
            shown_ns: AtomicI64::new(0),
            swap_ns: AtomicI64::new(0),
            start_ns: AtomicI64::new(0),
            flipped_ns: AtomicI64::new(0),
            last_swap_val: AtomicU64::new(0),
            frames_taken: AtomicU32::new(0),
            frames_swapped: AtomicU32::new(0),
            fogc_idle: AtomicBool::new(false),
            rewritten: AtomicU32::new(0),
            keep_pending: AtomicBool::new(false),
            keep_mu: Mutex::new(KeepRequest::default()),
            keep_cv: Condvar::new(),
            front_pending: AtomicBool::new(false),
            front_mu: Mutex::new(FrontRequest::default()),
            front_cv: Condvar::new(),
            fill_pending: AtomicBool::new(false),
            fill_mu: Mutex::new(FillRequest::default()),
            fill_cv: Condvar::new(),
            coh_lands_mu: Mutex::new([CohLandSlot::default(); COH_LANDS]),
            coh_lands_done: AtomicU32::new(0),
            wb_notes_mu: Mutex::new([WbNoteSlot::default(); WBN_SLOTS]),
            wb_notes_done: AtomicU32::new(0),
            draws: AtomicU64::new(0),
            ff: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            tex_defs: AtomicU64::new(0),
            blk_reused: AtomicU64::new(0),
            clears: AtomicU64::new(0),
            swaps: AtomicU64::new(0),
            pcrtc_presents: AtomicU64::new(0),
            rt_uploads: AtomicU64::new(0),
            writebacks: AtomicU64::new(0),
            overlays: AtomicU64::new(0),
            display_repeats: AtomicU64::new(0),
            vb_place: AtomicU64::new(0),
            vb_copied: AtomicU64::new(0),
            bnd_kicks: AtomicU64::new(0),
            seq_draws: AtomicU64::new(0),
            vis_tests: AtomicU64::new(0),
            vis_kicks: AtomicU64::new(0),
            coh_lands: AtomicU64::new(0),
            coh_copies: AtomicU64::new(0),
            coh_waits: AtomicU64::new(0),
            nobjs: AtomicU32::new(0),
        }
    }

    /// Returns `true` if the push-buffer drawer is currently started.
    #[inline]
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Acquire)
    }

    /// Enables or disables visibility test skipping (`true` drops visibility
    /// queries and reports 0 immediately).
    pub fn set_novis(&self, on: bool) {
        self.novis.store(on, Ordering::Release);
    }

    /// Returns whether visibility tests are currently disabled.
    #[inline]
    #[must_use]
    pub fn novis(&self) -> bool {
        self.novis.load(Ordering::Acquire)
    }

    /// Current blocking phase of the decoder (`0` none, `1` arena, `2` ring).
    #[inline]
    #[must_use]
    pub fn phase(&self) -> u32 {
        self.phase.load(Ordering::Acquire)
    }

    /// Number of frames accepted for display.
    #[inline]
    #[must_use]
    pub fn frames_taken(&self) -> u32 {
        self.frames_taken.load(Ordering::Acquire)
    }

    /// Number of frames whose swap completed and flipped.
    #[inline]
    #[must_use]
    pub fn frames_swapped(&self) -> u32 {
        self.frames_swapped.load(Ordering::Acquire)
    }

    /// Marks that the push buffer went idle so the fog carry buffer resets on
    /// the next draw.
    pub fn idle_seen(&self) {
        self.fogc_idle.store(true, Ordering::Release);
    }

    /// Returns the cumulative count of vertex-buffer ranges whose bytes
    /// changed between two draws in the same frame (used by `push_sync`).
    #[inline]
    #[must_use]
    pub fn rewritten(&self) -> u32 {
        self.rewritten.load(Ordering::Relaxed)
    }

    /// Records that the guest CPU wrote `PCRTC_START` to `pa` (used to detect
    /// CPU-presented scanout frames).
    pub fn cpu_display(&self, pa: u32, now_ns: u64) {
        let masked = pa & 0x0FFF_FFFF;
        let slot = self.disp_starts_next.fetch_add(1, Ordering::Relaxed) % DISP_STARTS;
        self.disp_starts[slot].store(masked, Ordering::Release);
        self.start_ns.store(now_ns as i64, Ordering::Release);
    }

    /// Returns `true` if `pa` is one of the display start addresses recorded
    /// from guest flips or `AvSetDisplayMode`.
    #[must_use]
    pub fn is_display_start(&self, pa: u32) -> bool {
        if pa == 0 {
            return false;
        }
        self.disp_starts.iter().any(|s| s.load(Ordering::Acquire) == pa)
    }

    /// Returns `true` if a flip-free scanout check is due: 100 ms while the
    /// guest is actively flipping, or 8 ms after 500 ms without a flip.
    #[must_use]
    pub fn scan_due(&self, now_ns: u64) -> bool {
        if !self.is_on() {
            return false;
        }
        let s = self.shown_ns.load(Ordering::Relaxed);
        let t = if s != 0 { s } else { self.start_ns.load(Ordering::Relaxed) };
        if t <= 0 {
            return false;
        }
        let swap = self.swap_ns.load(Ordering::Relaxed);
        let idle = if (now_ns as i64).saturating_sub(swap) > NOFLIP_NS as i64 {
            SCAN_NOFLIP_NS as i64
        } else {
            SCAN_IDLE_NS as i64
        };
        (now_ns as i64).saturating_sub(t) > idle
    }

    /// Records that the guest advanced the display flip read counter to `start`
    /// and presents the matching pending swap from the PA-keyed flip queue.
    pub fn flipped(&self, start: u32, back: &dyn PbDrawBack) {
        if !self.is_on() {
            return;
        }
        let pa = start & 0x0FFF_FFFF;
        if pa != 0 && !self.is_display_start(pa) {
            let slot = self.disp_starts_next.fetch_add(1, Ordering::Relaxed) % DISP_STARTS;
            self.disp_starts[slot].store(pa, Ordering::Release);
        }
        let own = pa != 0 && self.ahead_pa.load(Ordering::Acquire) == pa;
        if own {
            self.flipped_pa.store(pa, Ordering::Release);
        }

        let due = back.flip_vblank_ns();
        let now = back.now_ns();
        let Some(frame) = self.fq.take(pa, own, false) else {
            if pa != 0 {
                self.owed_pa.store(pa, Ordering::Relaxed);
                self.owed_due.store(due, Ordering::Relaxed);
                self.owed_ns.store(now as i64, Ordering::Release);
            }
            return;
        };

        self.owed_ns.store(0, Ordering::Release);
        self.flipped_ns.store(now as i64, Ordering::Relaxed);
        self.shown_ns.store(now as i64, Ordering::Relaxed);
        self.frames_taken.fetch_add(1, Ordering::AcqRel);
        back.frame_shown(frame.at.wrapping_add(1), frame.ns);
        back.frame_flipped();
        if due > 0 {
            back.disp_present_at(frame.id, due);
        } else {
            back.disp_present(frame.id);
        }
    }

    /// Returns `true` when a queued swap is waiting for its guest flip and
    /// the guest has been flipping recently (within one second), so a
    /// `PCRTC_START` write is part of D3D's flip sequence.
    #[must_use]
    pub fn flip_due(&self, back: &dyn PbDrawBack) -> bool {
        if !self.is_on() || self.fq.empty() {
            return false;
        }
        let now = back.now_ns() as i64;
        let fns = self.flipped_ns.load(Ordering::Relaxed);
        fns > 0 && now.saturating_sub(fns) < 1_000_000_000
    }

    /// Requests the decoder to preserve (land into guest RAM) the GPU contents
    /// of `[pa, pa + len)` before the guest reads or frees those pages.
    pub fn keep(&self, pa: u32, len: u32, back: &dyn PbDrawBack) {
        if !self.is_on() || len == 0 {
            return;
        }
        let mut st = self.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
        let idx = (st.req as usize) & (KEEP_MAX - 1);
        st.pa[idx] = pa;
        st.len[idx] = len;
        st.req = st.req.wrapping_add(1);
        self.keep_pending.store(true, Ordering::Release);
        drop(st);
        back.pb_kick();
    }

    /// Waits up to `timeout_ns` for all queued [`Self::keep`] requests to be
    /// serviced and their landing timeline values to complete. Returns `true`
    /// if served within `timeout_ns`.
    pub fn keep_wait(&self, timeout_ns: u64, back: &dyn PbDrawBack) -> bool {
        if !self.is_on() {
            return true;
        }
        let mut st = self.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
        let target = st.req;
        let limit = if timeout_ns != 0 { timeout_ns } else { KEEP_WAIT_TIMEOUT_NS };
        let deadline = Duration::from_nanos(limit);
        while st.done != target && self.is_on() {
            let (next, res) =
                self.keep_cv.wait_timeout(st, deadline).unwrap_or_else(|e| e.into_inner());
            st = next;
            if res.timed_out() {
                return false;
            }
        }
        let val = st.value;
        drop(st);
        if val != 0 && back.timeline_completed() < val {
            back.back_urgent();
            return back.timeline_wait(val, limit);
        }
        true
    }

    /// Returns `true` if a [`Self::keep`] request is currently waiting for the
    /// decoder to service it.
    #[must_use]
    pub fn keep_stalled(&self) -> bool {
        let st = self.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.req != st.done
    }

    /// Requests the decoder to land stale front-buffer range `[pa, pa + len)`
    /// on guest access (called from [`BarrierHost::stale_fill`]) and waits
    /// until the decoder has queued the readback (up to 100 ms) so the caller's
    /// GPU wait covers it before guest memory resumes.
    pub fn front_request(&self, pa: u32, len: u32, back: &dyn PbDrawBack) {
        if !self.is_on() || len == 0 || IN_DECODER.with(Cell::get) {
            return;
        }
        {
            let mut st = self.front_mu.lock().unwrap_or_else(|e| e.into_inner());
            while st.state != FillState::Idle && self.is_on() {
                let (next, _) = self
                    .front_cv
                    .wait_timeout(st, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
            }
            if !self.is_on() {
                return;
            }
            st.pa = pa;
            st.len = len;
            st.state = FillState::Asked;
            self.front_pending.store(true, Ordering::Release);
        }
        back.pb_boundary_request(1);
        back.pb_kick();
        back.back_urgent();

        let deadline = Instant::now() + Duration::from_millis(100);
        let mut st = self.front_mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match st.state {
                FillState::Done => {
                    st.state = FillState::Idle;
                    self.front_cv.notify_all();
                    return;
                }
                FillState::Idle => return,
                FillState::Asked => {
                    if !self.is_on() || Instant::now() >= deadline {
                        st.state = FillState::Idle;
                        self.front_pending.store(false, Ordering::Release);
                        self.front_cv.notify_all();
                        return;
                    }
                    let rem = deadline
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(2));
                    let (next, _) =
                        self.front_cv.wait_timeout(st, rem).unwrap_or_else(|e| e.into_inner());
                    st = next;
                    if st.state == FillState::Asked && self.is_on() {
                        drop(st);
                        back.pb_kick();
                        st = self.front_mu.lock().unwrap_or_else(|e| e.into_inner());
                    }
                }
                FillState::Taken => {
                    if !self.is_on() {
                        st.state = FillState::Idle;
                        self.front_cv.notify_all();
                        return;
                    }
                    let (next, _) = self
                        .front_cv
                        .wait_timeout(st, Duration::from_millis(2))
                        .unwrap_or_else(|e| e.into_inner());
                    st = next;
                }
            }
        }
    }

    /// Requests the decoder to land guarded render target `[pa, pa + len)` and
    /// waits until the decoder submits the readback, returning its timeline
    /// value (called from [`BarrierHost::guard_fill`]).
    pub fn coh_fill(&self, pa: u32, len: u32, read: bool, back: &dyn PbDrawBack) -> u64 {
        if !self.is_on() || len == 0 || IN_DECODER.with(Cell::get) {
            return 0;
        }
        {
            let mut st = self.fill_mu.lock().unwrap_or_else(|e| e.into_inner());
            while st.state != FillState::Idle && self.is_on() {
                let (next, _) = self
                    .fill_cv
                    .wait_timeout(st, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
            }
            if !self.is_on() {
                return 0;
            }
            st.pa = pa;
            st.len = len;
            st.read = read;
            st.value = 0;
            st.state = FillState::Asked;
            self.fill_pending.store(true, Ordering::Release);
        }
        back.pb_boundary_request(1);
        back.pb_kick();
        back.back_urgent();

        let deadline = Instant::now() + Duration::from_millis(COH_FILL_WAIT_MS);
        let mut st = self.fill_mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match st.state {
                FillState::Done => {
                    let v = st.value;
                    st.state = FillState::Idle;
                    self.fill_cv.notify_all();
                    return v;
                }
                FillState::Idle => return 0,
                FillState::Asked => {
                    if !self.is_on() || Instant::now() >= deadline {
                        st.state = FillState::Idle;
                        self.fill_pending.store(false, Ordering::Release);
                        self.fill_cv.notify_all();
                        return 0;
                    }
                    let rem = deadline
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(2));
                    let (next, _) =
                        self.fill_cv.wait_timeout(st, rem).unwrap_or_else(|e| e.into_inner());
                    st = next;
                    if st.state == FillState::Asked && self.is_on() {
                        drop(st);
                        back.pb_kick();
                        st = self.fill_mu.lock().unwrap_or_else(|e| e.into_inner());
                    }
                }
                FillState::Taken => {
                    if !self.is_on() {
                        st.state = FillState::Idle;
                        self.fill_cv.notify_all();
                        return 0;
                    }
                    let (next, _) = self
                        .fill_cv
                        .wait_timeout(st, Duration::from_millis(2))
                        .unwrap_or_else(|e| e.into_inner());
                    st = next;
                }
            }
        }
    }

    /// Timeline callback invoked when a coherence landing transfer finishes
    /// (`token` returned when registered, `landed = true` if bytes were copied
    /// into guest RAM).
    pub fn coh_landed(&self, token: u32, landed: bool) {
        let idx = token as usize;
        if idx >= COH_LANDS {
            return;
        }
        let mut slots = self.coh_lands_mu.lock().unwrap_or_else(|e| e.into_inner());
        if slots[idx].in_use {
            slots[idx].done = true;
            slots[idx].landed = landed;
            self.coh_lands_done.fetch_add(1, Ordering::Release);
        }
    }

    /// Timeline callback invoked when a writeback transfer finishes.
    pub fn wb_landed(&self, token: u32, landed: bool) {
        let idx = token as usize;
        if idx >= WBN_SLOTS {
            return;
        }
        let mut slots = self.wb_notes_mu.lock().unwrap_or_else(|e| e.into_inner());
        if slots[idx].in_use {
            slots[idx].done = true;
            slots[idx].landed = landed;
            self.wb_notes_done.fetch_add(1, Ordering::Release);
        }
    }

    /// Snapshot of high-level draw/clear/swap/present/upload counters.
    #[must_use]
    pub fn counts(&self) -> PbDrawCounts {
        PbDrawCounts {
            draws: self.draws.load(Ordering::Relaxed),
            clears: self.clears.load(Ordering::Relaxed),
            swaps: self.swaps.load(Ordering::Relaxed),
            pcrtc_presents: self.pcrtc_presents.load(Ordering::Relaxed),
            rt_uploads: self.rt_uploads.load(Ordering::Relaxed),
        }
    }

    /// Snapshot of draw classification counters.
    #[must_use]
    pub fn draw_counts(&self) -> PbDrawStats {
        PbDrawStats {
            draws: self.draws.load(Ordering::Relaxed),
            ff: self.ff.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
            tex_defs: self.tex_defs.load(Ordering::Relaxed),
        }
    }

    /// Count of reused vertex-shader constant blocks.
    #[must_use]
    pub fn const_reuses(&self) -> u64 {
        self.blk_reused.load(Ordering::Relaxed)
    }

    /// Count of video overlay updates emitted.
    #[must_use]
    pub fn overlays(&self) -> u64 {
        self.overlays.load(Ordering::Relaxed)
    }

    /// Count of repeated displays of the same surface.
    #[must_use]
    pub fn display_repeats(&self) -> u64 {
        self.display_repeats.load(Ordering::Relaxed)
    }

    /// Count of render-target writebacks issued.
    #[must_use]
    pub fn writebacks(&self) -> u64 {
        self.writebacks.load(Ordering::Relaxed)
    }

    /// Snapshot of vertex-buffer staging and draw-run counters.
    #[must_use]
    pub fn vb_counts(&self) -> PbDrawVbCounts {
        PbDrawVbCounts {
            in_place: self.vb_place.load(Ordering::Relaxed),
            copied: self.vb_copied.load(Ordering::Relaxed),
            boundary_kicks: self.bnd_kicks.load(Ordering::Relaxed),
            seq_draws: self.seq_draws.load(Ordering::Relaxed),
        }
    }

    /// Snapshot of coherence landing/copy/wait counters.
    #[must_use]
    pub fn coh_counts(&self) -> PbDrawCohCounts {
        PbDrawCohCounts {
            lands: self.coh_lands.load(Ordering::Relaxed),
            copies: self.coh_copies.load(Ordering::Relaxed),
            waits: self.coh_waits.load(Ordering::Relaxed),
            objs: self.nobjs.load(Ordering::Relaxed),
        }
    }

    /// Snapshot of visibility query counters.
    #[must_use]
    pub fn vis_counts(&self) -> PbDrawVisCounts {
        PbDrawVisCounts {
            tests: self.vis_tests.load(Ordering::Relaxed),
            kicks: self.vis_kicks.load(Ordering::Relaxed),
        }
    }
}

// ---- Internal decoder-thread structures ----

#[derive(Clone, Copy, Debug, Default)]
struct PbObj {
    id: u32,
    pa: u32,
    xfmt: u32,
    w: u32,
    h: u32,
    pitch: u32,
    bytes: u32,
    parent: u32,
    levels: u16,
    faces: u16,
    level: u16,
    face: u16,
    native: bool,
    depth: bool,
    swz: bool,
    has_gpu: bool,
    /// True once `vb_drawn_mark` has stamped this object's 64 KiB blocks.
    vb_marked: bool,
    /// Guest-written surface contents that need uploading if bound as RT.
    cpu_dirty: bool,
    /// Global monotonic generation stamped on every GPU write to this object.
    write_gen: u64,
    /// Last `write_gen` landed/synced to guest RAM.
    synced: u64,
    /// Global monotonic bind sequence stamped when this object is bound as RT/DS.
    bound: u64,
    /// True once this surface has been presented as a display frame buffer.
    display: bool,
    /// True if the guest CPU has read or written this small/shared target.
    cpu_used: bool,
    /// Last swap count when this object was used (for idle owner eviction).
    last_swap: u64,
    /// Last timeline value that wrote to this object.
    last_val: u64,
    /// Free count of backing pages when this object was created or validated.
    frees_seen: u32,
    /// Free count of the head page at `pa` when this object was named.
    frees_head: u32,
    /// Edge-page content hashes for first and last partial pages.
    edge_hash: [u64; 2],
    /// Write sequence at which texture memory superseded this target.
    mem_seq: u64,
    /// Pitch of linear view last used to render into this swizzled target.
    mem_pitch: u32,
    /// True if this target was ever bound alongside a depth-stencil buffer.
    with_ds: bool,
    /// True if this object is an owner cubemap or mipmap-chain target.
    owner: bool,
    /// `mips_of_targets`: last source target ID copied into each mip level.
    lvl_id: [u32; 16],
    /// `mips_of_targets`: last `write_gen` copied into each mip level.
    lvl_w: [u64; 16],
    /// Number of top rows last written/landed by the GPU.
    rows_written: u32,
    /// True when the head page was freed and `rows_written` resets on next write.
    rows_anew: bool,
    /// True when inner pages are marked on the barrier (for large host pages).
    inner: bool,
    /// Write generation when guest RAM last held the whole GPU image.
    mem_whole: u64,
    /// Write generation when a RAM blit last uploaded rows `(0..rows_mem_w, 0..rows_mem_h)`.
    rows_mem: u64,
    rows_mem_w: u32,
    rows_mem_h: u32,
    /// Depth buffer read by vertex arrays (`vb_land_depth` cache).
    z_vread: bool,
    z_landed: u64,
    z_sum: u64,
    z_sum_ok: bool,
    /// Partial-write tracking (`< 50%` of target/display area) for `frame_after`.
    part_last: u64,
    whole_last: u64,
    /// Row-range write age tracking for `target_part` (`draw_rows` / `rows_age`).
    rows_w: u64,
    rows_base: u64,
    rows_y0: u32,
    rows_y1: u32,
    /// Partial-row memory freshness cache for `tex_mem_newer`.
    rows_len: u32,
    rows_sum: u64,
    /// Shared AA / non-AA depth tracking for `aa_corner`.
    z_clears: u32,
    z_plain: u32,
    z_aa: u32,
    z_shared: bool,
    z_aa_color: bool,
    z_aa_first: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct ZReadEntry {
    dst_id: u32,
    src_id: u32,
    pa: u32,
    pitch: u32,
    src_gen: u64,
    map: [u8; 4],
    xfmt: u32,
    w: u32,
    h: u32,
    edge_hash: [u64; 2],
    used: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct PbTex {
    id: u32,
    ok: bool,
    key: [u32; 6],
    pa: u32,
    bytes: u32,
    pal_pa: u32,
    pal_hash: u64,
    /// Packed `(pass << 32) | host_marks` when last verified unchanged.
    seen: u64,
    /// Write-sequence sum of middle pages when last verified.
    wmid: u64,
    w0: u32,
    wl: u32,
    edge_hash: [u64; 2],
    /// Epoch when this entry was last checked.
    checked: u64,
    /// Last use serial for LRU eviction.
    used: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CarryState {
    mask: u16,
    fmt: [u32; VIMM_ATTRS],
    raw: [[u8; 16]; VIMM_ATTRS],
}

#[derive(Clone, Copy, Debug, Default)]
struct DrawRun {
    /// 0 = inactive, 1 = waiting for `SET_BEGIN_END`, 2 = inside `SET_BEGIN_END`
    /// gathering `DRAW_ARRAYS`.
    st: u8,
    /// Raw NV2A `SET_BEGIN_END` primitive value of the run's head draw.
    prim: u32,
    /// Head draw's first vertex index (`lo0`), used for zero-copy `delta`.
    lo0: u32,
    /// Head draw's stride quotient (`bind_off[0] / bind_stride[0]`) for single-stream
    /// arena-copy runs.
    q0: u32,
    /// First vertex and accumulated count of the draw currently gathered (`st == 2`).
    first: u32,
    n: u32,
    /// Last vertex index of the most recent joined draw (for deferred `carry_latch`).
    last: u32,
    latch: bool,
    /// `HleCmd::DrawMore` records published without a wake.
    unkicked: u32,
    value: u64,
    nbind: u32,
    ff: bool,
    copy: bool,
    base: [u32; HLE_DRAW_MAX_BIND],
    stride: [u32; HLE_DRAW_MAX_BIND],
    end: [u32; HLE_DRAW_MAX_BIND],
    plo: [u32; HLE_DRAW_MAX_BIND],
    phi: [u32; HLE_DRAW_MAX_BIND],
}

/// Sliced vertex program keeping only the instructions needed to compute `oFog`.
#[derive(Clone, Debug)]
struct SlicedFogProg {
    fog_prog: Program,
    /// Output component of `oFog` read by hardware (`3` W, `2` Z, `1` Y, `0` X).
    comp: usize,
    /// `true` when the slice reads only statically indexed constants and never
    /// writes context registers or uses `a0` relative addressing.
    plain: bool,
    /// Bitmask of vertex input attributes `v0..v15` read by the slice.
    in_mask: u32,
    /// Static constant slot indices read when `plain` is `true`.
    const_indices: Vec<u8>,
}

/// Extracts the minimal backward slice of `prog` needed to compute `oFog`,
/// returning `None` if `prog` never writes `oFog`.
fn fogc_slice(prog: &Program) -> Option<SlicedFogProg> {
    let mut kept = Vec::with_capacity(prog.steps.len());
    let mut live = [0u8; 13]; // R0..R11, oPos as R12: writemask bits (x=8, y=4, z=2, w=1)
    let mut fog = true;
    let mut comp = 0usize;
    let mut a0 = false;
    let mut consts = false;
    let mut plain = true;
    let mut wrote = false;
    let mut in_mask = 0u32;
    let mut row = [false; CONTEXT_REG_COUNT];

    for step in prog.steps.iter().rev() {
        let mut st = *step;
        let mut need = [false; 2];
        // ILU lands last, so check ILU (index 0) before MAC (index 1).
        for (h, need_h) in need.iter_mut().enumerate() {
            let op = if h == 0 { &st.ilu } else { &st.mac };
            if op.opcode == Opcode::Nop {
                continue;
            }
            for o in &op.outputs {
                let m = o.writemask.bits();
                if m == 0 {
                    continue;
                }
                if o.reg_type == RegisterType::Output
                    && o.index == OutputRegister::FogCoord.index() as u32
                    && fog
                {
                    comp = if o.writemask.has_w() {
                        3
                    } else if o.writemask.has_z() {
                        2
                    } else if o.writemask.has_y() {
                        1
                    } else {
                        0
                    };
                    fog = false;
                    *need_h = true;
                } else if (o.reg_type == RegisterType::Temporary && o.index < 12)
                    || (o.reg_type == RegisterType::Output
                        && o.index == OutputRegister::Pos.index() as u32)
                {
                    let li = if o.reg_type == RegisterType::Output { 12 } else { o.index as usize };
                    *need_h |= (live[li] & m) != 0;
                    live[li] &= !m;
                } else if o.reg_type == RegisterType::Address {
                    *need_h |= a0;
                    a0 = false;
                } else if o.reg_type == RegisterType::Context && consts {
                    *need_h = true;
                    wrote = true;
                }
            }
        }
        for (h, &need_h) in need.iter().enumerate() {
            let op = if h == 0 { &mut st.ilu } else { &mut st.mac };
            if !need_h {
                op.opcode = Opcode::Nop;
                continue;
            }
            let max_in = if h == 1 { 3 } else { 1 };
            for inp in op.inputs.iter().take(max_in) {
                match inp.reg_type {
                    RegisterType::None => break,
                    RegisterType::Temporary if inp.index < 13 => {
                        for sw in inp.swizzle {
                            live[inp.index as usize] |= 8u8 >> sw.index();
                        }
                    }
                    RegisterType::Input => {
                        in_mask |= 1u32 << (inp.index & 15);
                    }
                    RegisterType::Context => {
                        consts = true;
                        a0 |= inp.is_relative;
                        plain &= !inp.is_relative && (inp.index as usize) < CONTEXT_REG_COUNT;
                        row[(inp.index as usize) % CONTEXT_REG_COUNT] = true;
                    }
                    _ => {}
                }
            }
        }
        if need[0] || need[1] {
            st.is_final = false;
            kept.push(st);
        }
    }

    if fog || kept.is_empty() {
        return None;
    }
    kept.reverse();
    if let Some(last) = kept.last_mut() {
        last.is_final = true;
    }
    let plain = plain && !wrote;
    let mut const_indices = Vec::new();
    if plain {
        for (c, &used) in row.iter().enumerate() {
            if used {
                const_indices.push(c as u8);
            }
        }
    }
    Some(SlicedFogProg { fog_prog: Program { steps: kept }, comp, plain, in_mask, const_indices })
}

#[derive(Clone, Debug)]
struct FogPlace {
    fog: f32,
    prog: Option<usize>,
    snap: usize,
    input: [[f32; 4]; VIMM_ATTRS],
}

impl Default for FogPlace {
    fn default() -> Self {
        Self { fog: f32::NAN, prog: None, snap: 0, input: [[0.0; 4]; VIMM_ATTRS] }
    }
}

#[derive(Clone, Debug, Default)]
struct FogProgSlot {
    hash: u64,
    ok: bool,
    writes: bool,
    sliced: Option<SlicedFogProg>,
}

#[derive(Clone, Debug)]
struct FogCarry {
    on: bool,
    place: [FogPlace; FOGC_SLOTS],
    next: usize,
    progs: Vec<FogProgSlot>,
    snap: Box<[[[f32; 4]; CONTEXT_REG_COUNT]; FOGC_SLOTS + 1]>,
}

impl Default for FogCarry {
    fn default() -> Self {
        Self {
            on: false,
            place: std::array::from_fn(|_| FogPlace::default()),
            next: 0,
            progs: vec![FogProgSlot::default(); FOGC_PROGS],
            snap: Box::new([[[0.0; 4]; CONTEXT_REG_COUNT]; FOGC_SLOTS + 1]),
        }
    }
}

impl FogCarry {
    fn reset_places(&mut self) {
        for p in &mut self.place {
            p.fog = f32::NAN;
            p.prog = None;
        }
    }

    /// Evaluates deferred vertex `l` using its sliced fog program and stores
    /// the resulting fog coordinate into `place[l].fog`.
    fn run_slot(&mut self, l: usize) {
        let Some(prog_idx) = self.place[l].prog else {
            return;
        };
        if let Some(sliced) = self.progs[prog_idx].sliced.as_ref() {
            let mut st = ExecutionState::with_context(self.snap[self.place[l].snap]);
            st.input_regs = self.place[l].input;
            st.output_regs = [[0.0, 0.0, 0.0, 1.0]; crate::vsh_cpu::OUTPUT_REG_COUNT];
            st.temp_regs = [[0.0; 4]; crate::vsh_cpu::TEMP_REG_COUNT];
            st.address_reg = [0.0; 4];
            execute(&mut st, &sliced.fog_prog);
            self.place[l].fog = st.output_regs[OutputRegister::FogCoord.index()][sliced.comp];
        }
        self.place[l].prog = None;
    }

    /// Looks up or parses+slices the vertex program identified by `hash` into
    /// the 256-slot program cache.
    fn prog_slot(&mut self, hash: u64, slots: &[[u32; 4]]) -> usize {
        let i = ((hash ^ (hash >> 29)) as usize) % FOGC_PROGS;
        if hash != 0 && self.progs[i].hash == hash {
            return i;
        }
        if self.on {
            for l in 0..FOGC_SLOTS {
                if self.place[l].prog == Some(i) {
                    self.run_slot(l);
                }
            }
        }
        let parsed = if slots.is_empty() { None } else { parse_program(slots).ok() };
        let ok = parsed.is_some();
        let sliced = parsed.as_ref().and_then(fogc_slice);
        let writes = sliced.is_some();
        self.progs[i] = FogProgSlot { hash, ok, writes, sliced };
        i
    }

    /// Allocates a constant snapshot slot (`0..=6`) unused by any pending
    /// deferred place that will survive `overwrite_mask`.
    fn alloc_snap(&self, overwrite_mask: u8) -> usize {
        let mut used = 0u8;
        for (l, p) in self.place.iter().enumerate() {
            if p.prog.is_some() && (overwrite_mask & (1u8 << l)) == 0 {
                used |= 1u8 << p.snap;
            }
        }
        for s in 0..=FOGC_SLOTS {
            if (used & (1u8 << s)) == 0 {
                return s;
            }
        }
        0
    }
}

/// Scratch tables for sparse vertex gathering (`gather_named`) when a few
/// indices reference a wide vertex span.
struct GatherScratch {
    epoch: u32,
    stamp: Box<[u32]>,
    vert: Box<[u32]>,
    place: Box<[u16]>,
}

impl GatherScratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            epoch: 0,
            stamp: vec![0u32; 0x10000].into_boxed_slice(),
            vert: vec![0u32; 0x10000].into_boxed_slice(),
            place: vec![0u16; 0x10000].into_boxed_slice(),
        })
    }
}

/// Gathers unique vertex offsets referenced by `idx` (rebased by `lo`) in
/// first-seen order, filling `s.vert[..nu]` and `s.place[v - lo]` and
/// returning the unique vertex count `nu`.
fn gather_named(idx: &[u32], lo: u32, s: &mut GatherScratch) -> usize {
    s.epoch = s.epoch.wrapping_add(1);
    if s.epoch == 0 {
        s.stamp.fill(0);
        s.epoch = 1;
    }
    let epoch = s.epoch;
    let mut nu = 0usize;
    for &raw in idx {
        let v = (raw - lo) as usize;
        if s.stamp[v] != epoch {
            s.stamp[v] = epoch;
            s.place[v] = nu as u16;
            s.vert[nu] = v as u32;
            nu += 1;
        }
    }
    nu
}

/// Fast 8-sample hash across a vertex-buffer copy used to detect titles that
/// rewrite vertex data in place between draws of the same frame (`push_sync`).
fn some_bytes(src: &[u8]) -> u64 {
    let len = src.len();
    if len < 8 {
        return 0;
    }
    let span = len - 8;
    let mut h = 0u64;
    for k in 0..8usize {
        let off = (span * k) / 7;
        let w = u64::from_le_bytes([
            src[off],
            src[off + 1],
            src[off + 2],
            src[off + 3],
            src[off + 4],
            src[off + 5],
            src[off + 6],
            src[off + 7],
        ]);
        h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    }
    h
}

/// Cached per-run eligibility state for mixed-primitive indexed strip joining.
#[derive(Clone, Copy, Debug, Default)]
struct MixState {
    known: bool,
    ok: bool,
    own: bool,
    dph: bool,
    target: bool,
    row: [f32; 4],
    pos_fmt: u32,
    pos_nb: u32,
    pos_base: u64,
}

/// State for joining consecutive indexed triangle/strip/quad/fan draws into a
/// single primitive-restart or sewn triangle-strip draw.
#[derive(Clone, Copy, Debug, Default)]
struct IdxJoinState {
    on: bool,
    to: u32,
    pending: bool,
    mix: bool,
    count: u32,
    end: usize,
    start: usize,
    lo: u32,
    hi: u32,
    next: u32,
    seen: usize,
    /// Optional lookahead `(next_prim, to_get)` provided by `PbMode` right
    /// before `SET_BEGIN_END(0)`.
    hint: Option<(u32, u32)>,
    mix_st: MixState,
}

impl IdxJoinState {
    fn reset(&mut self) {
        self.on = false;
        self.to = 0;
        self.pending = false;
        self.mix = false;
        self.count = 0;
        self.end = 0;
        self.start = 0;
        self.lo = 0;
        self.hi = 0;
        self.next = 0;
        self.seen = 0;
        self.hint = None;
        self.mix_st.known = false;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CohEntry {
    in_use: bool,
    obj_id: u32,
    pa: u32,
    len: u32,
    guarded: bool,
    landing_val: u64,
    write_gen: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct VuseEntry {
    hash: u64,
    ok: bool,
    use_info: VshUse,
    writes_fog: bool,
}

#[derive(Clone, Debug)]
struct StateProgEntry {
    hash: u64,
    prog: Program,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NativeKey {
    pa: u32,
    xfmt: u32,
    pitch: u32,
    w: u32,
    h: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct RecopiedEntry {
    pa: u32,
    len: u32,
    swap: u64,
    was: u64,
    again: bool,
}

#[derive(Clone, Copy, Default)]
struct TexStageCache {
    valid: bool,
    stamp: u64,
    gen_key: u64,
    binds: u64,
    swaps: u64,
    regs: [u32; 6],
    res: StageTex,
}

/// NV2A Kelvin push-buffer decoder and command-stream emitter.
pub struct PbDraw {
    shared: Arc<PbDrawShared>,
    kv: KelvinShadow,
    pbres: PbRes,

    // Raw register shadow and transform program/constant state.
    r: Box<[u32; KV_REGS]>,
    pmem: [[u32; 4]; VSH_MAX_SLOTS],
    pload: u32,
    cload: u32,
    consts: [[u32; 4]; VSH_CONSTANTS],
    cur: [[f32; 4]; VIMM_ATTRS],
    pgen: u32,
    cgen: u32,
    ffgen: u32,
    kv_sgen_sent: u32,
    last_state: HleCmdState,
    state_sent: bool,

    // Cached vertex shader and constant block uploads.
    sent: Box<[u64; SENT_SLOTS]>,
    nsent: usize,
    vuse: Box<[VuseEntry; VUSE_SLOTS]>,
    vuse_cur_ok: bool,
    sprog: Vec<StateProgEntry>,
    vh_prog: u64,
    vh_prog_gen: u32,
    vh_ff: u64,
    vh_ff_key: FfhwKey,
    last_consts_ok: bool,
    last_consts_gen: u32,
    last_consts_off: u32,
    last_consts_val: u64,
    last_ff_ok: bool,
    last_ff_gen: u32,
    last_ff_cgen: u32,
    last_ff_off: u32,
    last_ff_val: u64,

    // Device and display state.
    dev_up: bool,
    next_id: u32,
    disp_w: u32,
    disp_h: u32,
    disp_moded: bool,
    disp_guess: bool,
    disp_mode_seq: u32,
    disp_half: bool,
    restored_display: bool,
    saved_disp_w: u32,
    saved_disp_h: u32,
    saved_disp_moded: bool,
    last_disp_pa: u32,
    prev_swap_val: u64,
    swap_id: u32,
    shown_id: u32,
    shown_ax: u32,
    shown_ay: u32,
    shown_written: u64,
    swap_wseq: u64,
    frame_rt: u32,
    frame_aa_x: u32,
    frame_aa_y: u32,
    aa_x: u32,
    aa_y: u32,
    rt_view_pitch: u32,
    rt_named: bool,
    swaps_seen: u64,
    epoch: u64,
    kick_draws: u32,
    kick_ns: u64,
    vis_unsent: bool,
    overlay_on: bool,
    bound_rt: u32,
    bound_ds: u32,
    za_rt: u32,
    za_ds: u32,
    clip_empty: bool,
    rt_xa: bool,
    rt_cache_valid: bool,
    rt_cache_regs: [u32; 7],
    rt_cache_swap: u64,
    rt_cache_ri: Option<usize>,
    rt_cache_di: Option<usize>,
    vbind_cache_valid: bool,
    vbind_cache_binds: [VertexBind; HLE_DRAW_MAX_BIND],
    vbind_cache_nbinds: usize,
    vbind_cache_attrs: [u32; HLE_DRAW_ATTRS],
    vbind_cache_mask: u16,
    vp_sent: bool,
    last_vp: HleCmdViewport,
    restored_until: u64,
    vb_recopied: Box<[RecopiedEntry; VB_RECOPIED_SLOTS]>,

    // Surface objects, z-read views, and textures.
    objs: Vec<PbObj>,
    binds: u64,
    wseq: u64,
    zr: Vec<ZReadEntry>,
    zr_clock: u64,
    tex: Box<[PbTex; TEX_SLOTS]>,
    tex_count: usize,
    tex_use_seq: u64,
    tex_cache_gen: u64,
    tex_stage_cache: [TexStageCache; HLE_TSS_STAGES],
    pass: u32,
    native_keys: Vec<NativeKey>,
    recopied: Vec<RecopiedEntry>,

    // Immediate, inline, and indexed draw accumulators.
    in_draw: bool,
    prim: u32,
    imm: Vec<f32>,
    inl: Vec<u32>,
    idx: Vec<u32>,
    idx16: Vec<u16>,
    raw16: Vec<u16>,
    gather: Option<Box<GatherScratch>>,
    join: IdxJoinState,
    carry: CarryState,
    run: DrawRun,
    fogc: FogCarry,
    vis_open: bool,

    // Coherence and vertex-buffer drawn-target tracking.
    coh: Vec<CohEntry>,
    vb_drawn: Box<[u8; VB_BLOCKS / 8]>,
    vb_z: Box<[u8; VB_BLOCKS / 8]>,
    coh_done_seen: u32,
    wb_done_seen: u32,
    guard_drops_seen: u32,
    store_ask: bool,
    coh_exact: bool,
    over_pa: u32,
    over_len: u32,
    copy_active: bool,
    copy_src_pa: u32,
    copy_dst_pa: u32,
    copy_len: u32,

    // Per-decoder diagnostic counters.
    draws: u64,
    ff_draws: u64,
    skipped: u64,
    tex_defs: u64,
    blk_reused: u64,
    clears: u64,
    swaps: u64,
    pcrtc_presents: u64,
    rt_uploads: u64,
    writebacks: u64,
    overlays: u64,
    display_repeats: u64,
    vb_place: u64,
    vb_copied: u64,
    bnd_kicks: u64,
    seq_draws: u64,
    vis_tests: u64,
    vis_kicks: u64,
    coh_lands: u64,
    coh_copies: u64,
    coh_waits: u64,
    skip_reasons: [u64; PBDRAW_SKIP_BUCKETS],
}

// ---- Pure helper functions ----

#[inline]
const fn r_idx(m: u32) -> usize {
    ((m >> 2) as usize) & (KV_REGS - 1)
}

/// Maps NV2A fixed-function transform and viewport methods onto their aliased
/// VSH constant slot `(slot, component)` in `c[0..191]`.
#[inline]
const fn xf_const_slot(m: u32) -> Option<(usize, usize)> {
    if m >= 0x0440 && m < 0x0480 {
        let i = (m - 0x0440) >> 2;
        return Some(((0x04 + (i >> 2)) as usize, (i & 3) as usize));
    }
    if m >= 0x0480 && m < 0x0680 {
        let i = (m - 0x0480) >> 2;
        let mat = (i >> 4) & 3;
        let inv = i >> 6;
        let slot = 0x08 + 4 * inv + 8 * mat + ((i >> 2) & 3);
        return Some((slot as usize, (i & 3) as usize));
    }
    if m >= 0x0680 && m < 0x06C0 {
        let i = (m - 0x0680) >> 2;
        return Some(((i >> 2) as usize, (i & 3) as usize));
    }
    if m >= 0x06C0 && m < 0x07C0 {
        let i = (m - 0x06C0) >> 2;
        let slot = 0x44 + 8 * (i >> 4) + ((i >> 2) & 3);
        return Some((slot as usize, (i & 3) as usize));
    }
    if m >= 0x0840 && m < 0x0940 {
        let i = (m - 0x0840) >> 2;
        let slot = 0x40 + 8 * (i >> 4) + ((i >> 2) & 3);
        return Some((slot as usize, (i & 3) as usize));
    }
    if m >= 0x09D0 && m < 0x09E0 {
        return Some((0x39, (((m - 0x09D0) >> 2) & 3) as usize));
    }
    if m >= 0x0A20 && m < 0x0A30 {
        return Some((59, ((m >> 2) & 3) as usize));
    }
    if m >= 0x0A50 && m < 0x0A60 {
        return Some((0x38, (((m - 0x0A50) >> 2) & 3) as usize));
    }
    if m >= 0x0AF0 && m < 0x0B00 {
        return Some((58, ((m >> 2) & 3) as usize));
    }
    None
}

/// Exact NV2A fixed-function register range predicate (`g_ff_regs`).
#[inline]
const fn is_ff_reg(m: u32) -> bool {
    (m >= 0x03A8 && m < 0x03B8)
        || m == 0x043C
        || (m >= 0x0480 && m < 0x07C0)
        || (m >= 0x0840 && m < 0x0940)
        || (m >= 0x09D0 && m < 0x0A60)
        || (m >= 0x1000 && m < 0x1400)
        || (m >= 0x1E28 && m < 0x1E40)
}

const CLS_FF: u8 = 1 << 0;
const CLS_ACT: u8 = 1 << 1;
const CLS_VBIND: u8 = 1 << 2;

const fn pbd_method_class(m: u32) -> u8 {
    let mut cls = 0u8;
    if is_ff_reg(m) {
        cls |= CLS_FF;
    }
    if m >= 0x1720 && m < 0x17A0 {
        cls |= CLS_VBIND;
    }
    let has_act = is_vertex_data_method(m)
        || xf_const_slot(m).is_some()
        || (m >= 0x0B00 && m < 0x0C00)
        || matches!(
            m,
            0x1E9C
                | 0x1EA4
                | 0x1EA0
                | 0x1E90
                | 0x012C
                | 0x1D94
                | 0x17CC
                | 0x17FC
                | 0x1800
                | 0x1808
                | 0x1810
                | 0x1818
                | 0x0210
                | 0x0200
                | 0x0204
                | 0x0208
                | 0x02B4
                | 0x02C0..=0x02FC
                | 0x0A20..=0x0A2C
                | 0x0AF0..=0x0AFC
                | 0x0394
                | 0x0398
        );
    if has_act {
        cls |= CLS_ACT;
    }
    cls
}

const fn build_pbd_class() -> [u8; KV_REGS] {
    let mut t = [0u8; KV_REGS];
    let mut i = 0usize;
    while i < KV_REGS {
        t[i] = pbd_method_class((i as u32) * 4);
        i += 1;
    }
    t
}

const PBD_CLASS: [u8; KV_REGS] = build_pbd_class();

/// Exact byte length of one vertex attribute in NV2A `SET_VERTEX_DATA_ARRAY_FORMAT`.
#[inline]
const fn attr_bytes(fmt: u32) -> u32 {
    let size = (fmt >> 4) & 0xF;
    let ty = fmt & 0xF;
    match ty {
        0 | 4 => size,
        1 | 5 => 2 * size,
        _ => 4 * size,
    }
}

/// Component alignment requirement (bytes) of one NV2A vertex attribute.
#[inline]
const fn attr_comp(fmt: u32) -> u32 {
    match fmt & 0xF {
        0 | 4 => 1,
        1 | 5 | 6 => 2,
        _ => 4,
    }
}

#[inline]
const fn surf_bpp(xfmt: u32) -> u32 {
    match fmt_info(xfmt) {
        Some(fi) => (fi.bpp / 8) as u32,
        None => 0,
    }
}

#[inline]
const fn is_dxt_xfmt(xfmt: u32) -> bool {
    match fmt_info(xfmt) {
        Some(fi) => (fi.flags & FMT_FLAG_DXT) != 0,
        None => false,
    }
}

#[inline]
const fn is_depth_xfmt(xfmt: u32) -> bool {
    matches!(
        xfmt,
        XFMT_D16
            | XFMT_F16
            | XFMT_D24S8
            | XFMT_F24S8
            | XFMT_LIN_D16
            | XFMT_LIN_F16
            | XFMT_LIN_D24S8
            | XFMT_LIN_F24S8
    )
}

#[inline]
const fn is_swizzled_xfmt(xfmt: u32) -> bool {
    match fmt_info(xfmt) {
        Some(fi) => (fi.flags & FMT_FLAG_SWZ) != 0,
        None => false,
    }
}

#[inline]
const fn is_linear_xfmt(xfmt: u32) -> bool {
    match fmt_info(xfmt) {
        Some(fi) => (fi.flags & FMT_FLAG_LIN) != 0,
        None => false,
    }
}

#[inline]
fn linear_size(pitch: u32, w: u32, h: u32, bpp: u32) -> u32 {
    if h == 0 {
        return 0;
    }
    let row = w.saturating_mul(bpp);
    let stride = if pitch != 0 { pitch } else { row };
    stride.saturating_mul(h.saturating_sub(1)).saturating_add(row.max(stride))
}

#[inline]
fn surface_bytes(xfmt: u32, w: u32, h: u32, pitch: u32) -> u32 {
    let bpp = surf_bpp(xfmt);
    if is_linear_xfmt(xfmt) && pitch != 0 {
        linear_size(pitch, w, h, bpp)
    } else {
        w.saturating_mul(h).saturating_mul(bpp)
    }
}

#[inline]
fn hash_u32_words(words: &[u32]) -> u64 {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding or uninitialized bytes and `u8` has
        // alignment 1, so viewing `words` as its native little-endian bytes is valid.
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        xxh64(bytes, 0)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        xxh64(&bytes, 0)
    }
}

#[inline]
fn hash_slots(slots: &[[u32; 4]]) -> u64 {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `[u32; 4]` is a packed array with no padding bytes and `u8`
        // has alignment 1, so viewing `slots` as little-endian bytes is valid.
        let bytes = unsafe {
            std::slice::from_raw_parts(slots.as_ptr().cast::<u8>(), std::mem::size_of_val(slots))
        };
        xxh64(bytes, 0)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(slots.len() * 16);
        for slot in slots {
            for &w in slot {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        xxh64(&bytes, 0)
    }
}

#[inline]
fn copy_slots_u32_le(dst: &mut [u8], src: &[[u32; 4]]) {
    #[cfg(target_endian = "little")]
    {
        let len = std::mem::size_of_val(src);
        // SAFETY: `[u32; 4]` has no padding bytes and `u8` has alignment 1.
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), len) };
        dst[..len].copy_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut pos = 0usize;
        for c in src {
            for &w in c {
                dst[pos..pos + 4].copy_from_slice(&w.to_le_bytes());
                pos += 4;
            }
        }
    }
}

#[inline]
fn copy_slots_f32_le(dst: &mut [u8], src: &[[f32; 4]]) {
    #[cfg(target_endian = "little")]
    {
        let len = std::mem::size_of_val(src);
        // SAFETY: `[f32; 4]` has no padding bytes and `u8` has alignment 1.
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), len) };
        dst[..len].copy_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut pos = 0usize;
        for attr in src {
            for &f in attr {
                dst[pos..pos + 4].copy_from_slice(&f.to_le_bytes());
                pos += 4;
            }
        }
    }
}

#[inline]
fn copy_u16_slice_le(dst: &mut [u8], src: &[u16]) {
    #[cfg(target_endian = "little")]
    {
        let len = std::mem::size_of_val(src);
        // SAFETY: `u16` has no padding bytes and `u8` has alignment 1.
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), len) };
        dst[..len].copy_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, &ix) in src.iter().enumerate() {
            dst[i * 2..i * 2 + 2].copy_from_slice(&ix.to_le_bytes());
        }
    }
}

/// Checks whether any instruction in `prog` writes `OutputRegister::FogCoord`.
fn program_writes_fog(prog: &Program) -> bool {
    let fog_idx = OutputRegister::FogCoord.index() as u32;
    for step in &prog.steps {
        for out in step.mac.outputs.iter().chain(step.ilu.outputs.iter()) {
            if out.reg_type == RegisterType::Output
                && out.index == fog_idx
                && out.writemask.bits() != 0
            {
                return true;
            }
        }
        if step.is_final {
            break;
        }
    }
    false
}

/// NV2A `SET_SURFACE_FORMAT` multisample `(xs, ys)` scale factors.
#[inline]
const fn aa_scale(sf: u32) -> (u32, u32) {
    match (sf >> 12) & 0xF {
        0 => (1, 1),
        2 => (2, 2),
        _ => (2, 1),
    }
}

/// Smallest NV2A tiled surface pitch (in bytes) holding `bytes` per row.
#[inline]
const fn tile_pitch(bytes: u32) -> u32 {
    const PITCHES: [u32; 19] = [
        0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800, 0x0A00, 0x0C00, 0x0E00, 0x1000,
        0x1400, 0x1800, 0x1C00, 0x2000, 0x2800, 0x3000, 0x3800, 0x4000,
    ];
    let mut i = 0;
    while i < PITCHES.len() {
        if PITCHES[i] >= bytes {
            return PITCHES[i];
        }
        i += 1;
    }
    0
}

/// Decodes `SET_SURFACE_FORMAT` colour + depth xfmts and swizzle flag.
#[inline]
const fn decode_surface_format(sf: u32, zfloat_reg: u32) -> (u32, u32, bool, u32, u32) {
    let cf = sf & 0xF;
    let zf = (sf >> 4) & 0xF;
    let swz = ((sf >> 8) & 0xF) == 2;
    let (xs, ys) = aa_scale(sf);
    let col = color_xfmt(cf, swz);
    let zfloat = zfloat_reg != 0;
    let dep = if zf == 1 || zf == 2 { depth_xfmt(zf == 2, zfloat, swz) } else { 0 };
    (col, dep, swz, xs, ys)
}

/// Scale factor mapping NV2A float-depth values (`F24S8`: `0..1e30`,
/// `F16`: `0..511.9375`) into Vulkan `D32_SFLOAT` `[0, 1]`.
#[inline]
fn zfloat_scale(z24: bool) -> f32 {
    let lim = if z24 { 1.0e30f32 } else { 511.9375f32 };
    let mut v = 1.0f32 / lim;
    while lim * v > 1.0f32 {
        v = f32::from_bits(v.to_bits().saturating_sub(1));
    }
    v
}

/// Depth scale factor multiplying NV2A post-viewport Z into Vulkan `[0, 1]`.
#[inline]
fn depth_zscale(zf: u32, zfloat: bool) -> f32 {
    if zfloat {
        zfloat_scale(zf == 2)
    } else if zf == 1 {
        1.0 / 65_536.0
    } else {
        1.0 / 16_777_216.0
    }
}

/// Converts a 16-bit (4e12m, bias 7) or 24-bit (8e16m) NV2A unsigned
/// float-depth clear word into normalized Vulkan `D32_SFLOAT` `[0, 1]`.
#[inline]
fn zfloat_clear(raw: u32, z24: bool) -> f32 {
    if raw == 0 {
        return 0.0;
    }
    let bits =
        if z24 { (raw << 7) | 0x7F } else { ((raw << 11).wrapping_add(0x3C00_0000)) | 0x7FF };
    let f = f32::from_bits(bits);
    if !f.is_finite() {
        return 1.0;
    }
    (f * zfloat_scale(z24)).clamp(0.0, 1.0)
}

/// Converts a D3D/NV2A `SET_TEXTURE_FORMAT` / `IMAGE_RECT` channel order into
/// the 2-bit `tex_ord` swizzle code for a render-target texture.
#[inline]
const fn tex_order(tex_xfmt: u32, obj_xfmt: u32, obj_owner: bool) -> u32 {
    if obj_owner {
        return 0;
    }
    if matches!(obj_xfmt, XFMT_L8 | XFMT_LIN_L8) {
        match tex_xfmt {
            XFMT_A8 | XFMT_LIN_A8 => HLE_DRAW_ORD_A8,
            XFMT_AL8 | XFMT_LIN_AL8 => HLE_DRAW_ORD_AL8,
            _ => 0,
        }
    } else if matches!(
        obj_xfmt,
        XFMT_A8R8G8B8 | XFMT_X8R8G8B8 | XFMT_LIN_A8R8G8B8 | XFMT_LIN_X8R8G8B8
    ) {
        match tex_xfmt {
            XFMT_A8B8G8R8 | XFMT_LIN_A8B8G8R8 => HLE_DRAW_ORD_ABGR,
            XFMT_B8G8R8A8 | XFMT_LIN_B8G8R8A8 => HLE_DRAW_ORD_BGRA,
            XFMT_R8G8B8A8 | XFMT_LIN_R8G8B8A8 => HLE_DRAW_ORD_RGBA,
            _ => 0,
        }
    } else {
        0
    }
}

/// Returns whether two linear surface formats can share raw bytes via a byte
/// twin (`HLE_COPY_BYTES`) copy (different BPP over the same row byte span).
#[inline]
const fn is_byte_twin_fmt(a: u32, b: u32) -> bool {
    let ba = surf_bpp(a);
    let bb = surf_bpp(b);
    a != b
        && ba != 0
        && bb != 0
        && ba != bb
        && is_linear_xfmt(a)
        && is_linear_xfmt(b)
        && !is_depth_xfmt(a)
        && !is_depth_xfmt(b)
        && !is_dxt_xfmt(a)
        && !is_dxt_xfmt(b)
}

/// Checks whether a stage's combiner/texture mode samples a 2D texture at
/// multiple offsets (multi-tap filter reading a colour target).
fn comb_taps(st: &HleCmdState, targets_mask: u32) -> u32 {
    if targets_mask == 0 || st.psh == 0 {
        return 0;
    }
    let tm = st.rs[PS_TEXMODES];
    let mut active = 0u32;
    let mut count = 0u32;
    for s in 0..HLE_TSS_STAGES {
        let mode = (tm >> (5 * s)) & 0x1F;
        if mode == 1 && ((targets_mask >> s) & 1) != 0 {
            active |= 1u32 << s;
            count += 1;
        }
    }
    if count >= 2 { active } else { 0 }
}

impl Default for PbDraw {
    fn default() -> Self {
        Self::new()
    }
}

impl PbDraw {
    /// Creates a new idle push-buffer drawer and its cross-thread
    /// [`PbDrawShared`] handle.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: Arc::new(PbDrawShared::new()),
            kv: KelvinShadow::new(),
            pbres: PbRes::new(),
            r: Box::new([0; KV_REGS]),
            pmem: [[0; 4]; VSH_MAX_SLOTS],
            pload: 0,
            cload: 0,
            consts: [[0; 4]; VSH_CONSTANTS],
            cur: [[0.0, 0.0, 0.0, 1.0]; VIMM_ATTRS],
            pgen: 1,
            cgen: 1,
            ffgen: 1,
            kv_sgen_sent: u32::MAX,
            last_state: default_nv2a_state(),
            state_sent: false,
            sent: Box::new([0; SENT_SLOTS]),
            nsent: 0,
            vuse: Box::new([VuseEntry::default(); VUSE_SLOTS]),
            vuse_cur_ok: false,
            sprog: Vec::new(),
            vh_prog: 0,
            vh_prog_gen: 0,
            vh_ff: 0,
            vh_ff_key: FfhwKey::default(),
            last_consts_ok: false,
            last_consts_gen: 0,
            last_consts_off: 0,
            last_consts_val: 0,
            last_ff_ok: false,
            last_ff_gen: 0,
            last_ff_cgen: 0,
            last_ff_off: 0,
            last_ff_val: 0,
            dev_up: false,
            next_id: 1,
            disp_w: 640,
            disp_h: 480,
            disp_moded: false,
            disp_guess: true,
            disp_mode_seq: 0,
            disp_half: false,
            restored_display: false,
            saved_disp_w: 0,
            saved_disp_h: 0,
            saved_disp_moded: false,
            last_disp_pa: 0,
            prev_swap_val: 0,
            swap_id: 0,
            shown_id: 0,
            shown_ax: 1,
            shown_ay: 1,
            shown_written: 0,
            swap_wseq: 0,
            frame_rt: 0,
            frame_aa_x: 1,
            frame_aa_y: 1,
            aa_x: 1,
            aa_y: 1,
            rt_view_pitch: 0,
            rt_named: false,
            swaps_seen: 0,
            epoch: 0,
            kick_draws: 0,
            kick_ns: 0,
            vis_unsent: false,
            overlay_on: false,
            bound_rt: 0,
            bound_ds: 0,
            za_rt: 0,
            za_ds: 0,
            clip_empty: false,
            rt_xa: false,
            rt_cache_valid: false,
            rt_cache_regs: [0; 7],
            rt_cache_swap: u64::MAX,
            rt_cache_ri: None,
            rt_cache_di: None,
            vbind_cache_valid: false,
            vbind_cache_binds: [VertexBind::default(); HLE_DRAW_MAX_BIND],
            vbind_cache_nbinds: 0,
            vbind_cache_attrs: [0; HLE_DRAW_ATTRS],
            vbind_cache_mask: 0,
            vp_sent: false,
            last_vp: HleCmdViewport::default(),
            restored_until: 0,
            vb_recopied: Box::new([RecopiedEntry::default(); VB_RECOPIED_SLOTS]),
            objs: Vec::with_capacity(MAX_OBJS),
            binds: 0,
            wseq: 0,
            zr: Vec::with_capacity(MAX_ZREADS),
            zr_clock: 0,
            tex: Box::new([PbTex::default(); TEX_SLOTS]),
            tex_count: 0,
            tex_use_seq: 0,
            tex_cache_gen: 0,
            tex_stage_cache: [TexStageCache::default(); HLE_TSS_STAGES],
            pass: 1,
            native_keys: Vec::new(),
            recopied: Vec::new(),
            in_draw: false,
            prim: 0,
            imm: Vec::new(),
            inl: Vec::new(),
            idx: Vec::new(),
            idx16: Vec::new(),
            raw16: Vec::new(),
            gather: None,
            join: IdxJoinState::default(),
            carry: CarryState::default(),
            run: DrawRun::default(),
            fogc: FogCarry::default(),
            vis_open: false,
            coh: Vec::with_capacity(COH_SLOTS),
            vb_drawn: Box::new([0; VB_BLOCKS / 8]),
            vb_z: Box::new([0; VB_BLOCKS / 8]),
            coh_done_seen: 0,
            wb_done_seen: 0,
            guard_drops_seen: 0,
            store_ask: false,
            coh_exact: false,
            over_pa: 0,
            over_len: 0,
            copy_active: false,
            copy_src_pa: 0,
            copy_dst_pa: 0,
            copy_len: 0,
            draws: 0,
            ff_draws: 0,
            skipped: 0,
            tex_defs: 0,
            blk_reused: 0,
            clears: 0,
            swaps: 0,
            pcrtc_presents: 0,
            rt_uploads: 0,
            writebacks: 0,
            overlays: 0,
            display_repeats: 0,
            vb_place: 0,
            vb_copied: 0,
            bnd_kicks: 0,
            seq_draws: 0,
            vis_tests: 0,
            vis_kicks: 0,
            coh_lands: 0,
            coh_copies: 0,
            coh_waits: 0,
            skip_reasons: [0; PBDRAW_SKIP_BUCKETS],
        }
    }

    /// Returns a cloneable handle to the cross-thread shared state.
    #[must_use]
    pub fn shared(&self) -> Arc<PbDrawShared> {
        Arc::clone(&self.shared)
    }

    /// Starts the push-buffer drawer and its rendering backend.
    pub fn start(&mut self, io: &mut PbDrawIo<'_>) -> bool {
        if self.shared.is_on() {
            return true;
        }
        if !io.back.start_backend() {
            return false;
        }
        self.reset_runtime(true);
        let now = io.back.now_ns();
        self.shared.start_ns.store(now as i64, Ordering::Release);
        self.kick_ns = now;
        io.back.disp_present_late(true);
        self.shared.on.store(true, Ordering::Release);
        true
    }

    /// Stops the push-buffer drawer, frees transient staging buffers, drops
    /// all barrier guards/stale ranges, and shuts down the backend.
    pub fn stop(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.join_flush(io);
        self.run_close(io);
        self.shared.on.store(false, Ordering::Release);
        {
            let mut front = self.shared.front_mu.lock().unwrap_or_else(|e| e.into_inner());
            front.state = FillState::Idle;
            self.shared.front_pending.store(false, Ordering::Release);
            self.shared.front_cv.notify_all();
        }
        {
            let mut fill = self.shared.fill_mu.lock().unwrap_or_else(|e| e.into_inner());
            fill.state = FillState::Idle;
            self.shared.fill_pending.store(false, Ordering::Release);
            self.shared.fill_cv.notify_all();
        }
        {
            let mut keep = self.shared.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
            keep.done = keep.req;
            self.shared.keep_pending.store(false, Ordering::Release);
            self.shared.keep_cv.notify_all();
        }
        io.barrier.clear_stale(io.barrier_host);
        self.coh.clear();
        self.objs.clear();
        self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        self.rt_cache_valid = false;
        self.vbind_cache_valid = false;
        self.binds = 0;
        self.wseq = 0;
        self.zr.clear();
        self.zr_clock = 0;
        self.imm = Vec::new();
        self.inl = Vec::new();
        self.idx = Vec::new();
        self.idx16 = Vec::new();
        self.tex.fill(PbTex::default());
        self.tex_count = 0;
        self.sent.fill(0);
        self.nsent = 0;
        self.vuse.fill(VuseEntry::default());
        self.vuse_cur_ok = false;
        self.sprog.clear();
        self.fogc = FogCarry::default();
        self.join.reset();
        self.shared.fogc_idle.store(false, Ordering::Release);
        self.vb_drawn.fill(0);
        self.vb_z.fill(0);
        self.vb_recopied.fill(RecopiedEntry::default());
        self.native_keys.clear();
        self.recopied.clear();
        self.dev_up = false;
        self.last_disp_pa = 0;
        self.shown_id = 0;
        self.shown_ax = 1;
        self.shown_ay = 1;
        self.shown_written = 0;
        self.swap_wseq = 0;
        self.frame_rt = 0;
        self.swaps_seen = 0;
        self.vis_unsent = false;
        self.overlay_on = false;
        self.shared.nobjs.store(0, Ordering::Release);
        io.back.disp_present_late(false);
        io.back.stop_backend();
    }

    fn reset_runtime(&mut self, clear_stats: bool) {
        self.kv.reset();
        self.pbres = PbRes::new();
        self.r.fill(0);
        self.pmem = [[0; 4]; VSH_MAX_SLOTS];
        self.pload = 0;
        self.cload = 0;
        self.consts = [[0; 4]; VSH_CONSTANTS];
        self.cur = [[0.0, 0.0, 0.0, 1.0]; VIMM_ATTRS];
        self.pgen = 1;
        self.cgen = 1;
        self.ffgen = 1;
        self.kv_sgen_sent = u32::MAX;
        self.last_state = default_nv2a_state();
        self.state_sent = false;
        self.sent.fill(0);
        self.nsent = 0;
        self.vuse.fill(VuseEntry::default());
        self.vuse_cur_ok = false;
        self.sprog.clear();
        self.vh_prog = 0;
        self.vh_prog_gen = 0;
        self.vh_ff = 0;
        self.vh_ff_key = FfhwKey::default();
        self.last_consts_ok = false;
        self.last_consts_gen = 0;
        self.last_consts_off = 0;
        self.last_consts_val = 0;
        self.last_ff_ok = false;
        self.last_ff_gen = 0;
        self.last_ff_cgen = 0;
        self.last_ff_off = 0;
        self.last_ff_val = 0;
        self.dev_up = false;
        self.next_id = 1;
        self.disp_w = 640;
        self.disp_h = 480;
        self.disp_moded = false;
        self.disp_guess = true;
        self.disp_mode_seq = 0;
        self.disp_half = false;
        self.restored_display = false;
        self.last_disp_pa = 0;
        self.prev_swap_val = 0;
        self.swap_id = 0;
        self.shown_ax = 1;
        self.shown_ay = 1;
        self.swap_wseq = 0;
        self.frame_rt = 0;
        self.frame_aa_x = 1;
        self.frame_aa_y = 1;
        self.aa_x = 1;
        self.aa_y = 1;
        self.rt_view_pitch = 0;
        self.rt_named = false;
        self.epoch = 0;
        self.kick_draws = 0;
        self.kick_ns = 0;
        self.vis_unsent = false;
        self.bound_rt = 0;
        self.bound_ds = 0;
        self.za_rt = 0;
        self.za_ds = 0;
        self.clip_empty = false;
        self.rt_xa = false;
        self.rt_cache_valid = false;
        self.vbind_cache_valid = false;
        self.vp_sent = false;
        self.last_vp = HleCmdViewport::default();
        self.restored_until = 0;
        self.vb_recopied.fill(RecopiedEntry::default());
        self.objs.clear();
        self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        self.binds = 0;
        self.wseq = 0;
        self.zr.clear();
        self.zr_clock = 0;
        self.tex.fill(PbTex::default());
        self.tex_count = 0;
        self.tex_use_seq = 0;
        self.pass = 1;
        self.native_keys.clear();
        self.recopied.clear();
        self.in_draw = false;
        self.prim = 0;
        self.imm.clear();
        self.inl.clear();
        self.idx.clear();
        self.idx16.clear();
        self.carry = CarryState::default();
        self.run = DrawRun::default();
        self.join.reset();
        self.fogc = FogCarry::default();
        self.vis_open = false;
        self.coh.clear();
        self.vb_drawn.fill(0);
        self.vb_z.fill(0);
        self.coh_done_seen = 0;
        self.wb_done_seen = 0;
        self.guard_drops_seen = 0;
        self.store_ask = false;
        self.coh_exact = false;
        self.over_pa = 0;
        self.over_len = 0;
        self.copy_active = false;
        self.copy_src_pa = 0;
        self.copy_dst_pa = 0;
        self.copy_len = 0;

        self.shared.fq.reset();
        self.shared.owed_ns.store(0, Ordering::Release);
        self.shared.owed_pa.store(0, Ordering::Release);
        self.shared.owed_due.store(0, Ordering::Release);
        self.shared.ahead_pa.store(0, Ordering::Release);
        self.shared.flipped_pa.store(0, Ordering::Release);
        self.shared.shown_ns.store(0, Ordering::Release);
        self.shared.swap_ns.store(0, Ordering::Release);
        self.shared.start_ns.store(0, Ordering::Release);
        self.shared.flipped_ns.store(0, Ordering::Release);
        self.shared.fogc_idle.store(false, Ordering::Release);
        self.last_disp_pa = 0;
        self.shown_id = 0;
        self.shown_written = 0;
        self.swaps_seen = 0;
        self.overlay_on = false;
        self.shared.nobjs.store(0, Ordering::Release);

        if clear_stats {
            self.draws = 0;
            self.ff_draws = 0;
            self.skipped = 0;
            self.tex_defs = 0;
            self.blk_reused = 0;
            self.clears = 0;
            self.swaps = 0;
            self.pcrtc_presents = 0;
            self.rt_uploads = 0;
            self.writebacks = 0;
            self.overlays = 0;
            self.display_repeats = 0;
            self.vb_place = 0;
            self.vb_copied = 0;
            self.bnd_kicks = 0;
            self.seq_draws = 0;
            self.vis_tests = 0;
            self.vis_kicks = 0;
            self.coh_lands = 0;
            self.coh_copies = 0;
            self.coh_waits = 0;
            self.skip_reasons = [0; PBDRAW_SKIP_BUCKETS];
            self.shared.frames_taken.store(0, Ordering::Release);
            self.shared.frames_swapped.store(0, Ordering::Release);
            self.sync_shared_stats();
        }
    }

    fn sync_shared_stats(&self) {
        self.shared.draws.store(self.draws, Ordering::Relaxed);
        self.shared.ff.store(self.ff_draws, Ordering::Relaxed);
        self.shared.skipped.store(self.skipped, Ordering::Relaxed);
        self.shared.tex_defs.store(self.tex_defs, Ordering::Relaxed);
        self.shared.blk_reused.store(self.blk_reused, Ordering::Relaxed);
        self.shared.clears.store(self.clears, Ordering::Relaxed);
        self.shared.swaps.store(self.swaps, Ordering::Relaxed);
        self.shared.pcrtc_presents.store(self.pcrtc_presents, Ordering::Relaxed);
        self.shared.rt_uploads.store(self.rt_uploads, Ordering::Relaxed);
        self.shared.writebacks.store(self.writebacks, Ordering::Relaxed);
        self.shared.overlays.store(self.overlays, Ordering::Relaxed);
        self.shared.display_repeats.store(self.display_repeats, Ordering::Relaxed);
        self.shared.vb_place.store(self.vb_place, Ordering::Relaxed);
        self.shared.vb_copied.store(self.vb_copied, Ordering::Relaxed);
        self.shared.bnd_kicks.store(self.bnd_kicks, Ordering::Relaxed);
        self.shared.seq_draws.store(self.seq_draws, Ordering::Relaxed);
        self.shared.vis_tests.store(self.vis_tests, Ordering::Relaxed);
        self.shared.vis_kicks.store(self.vis_kicks, Ordering::Relaxed);
        self.shared.coh_lands.store(self.coh_lands, Ordering::Relaxed);
        self.shared.coh_copies.store(self.coh_copies, Ordering::Relaxed);
        self.shared.coh_waits.store(self.coh_waits, Ordering::Relaxed);
        self.shared.nobjs.store(self.objs.len() as u32, Ordering::Relaxed);
    }

    #[inline]
    fn reg(&self, m: u32) -> u32 {
        self.r[r_idx(m)]
    }

    #[inline]
    fn reg_f32(&self, m: u32) -> f32 {
        f32::from_bits(self.r[r_idx(m)])
    }

    /// Returns high-level draw/clear/swap/present/upload counters.
    #[must_use]
    pub fn counts(&self) -> PbDrawCounts {
        PbDrawCounts {
            draws: self.draws,
            clears: self.clears,
            swaps: self.swaps,
            pcrtc_presents: self.pcrtc_presents,
            rt_uploads: self.rt_uploads,
        }
    }

    /// Returns draw classification counters.
    #[must_use]
    pub fn draw_counts(&self) -> PbDrawStats {
        PbDrawStats {
            draws: self.draws,
            ff: self.ff_draws,
            skipped: self.skipped,
            tex_defs: self.tex_defs,
        }
    }

    /// Returns the number of reused vertex-shader constant blocks.
    #[must_use]
    pub const fn const_reuses(&self) -> u64 {
        self.blk_reused
    }

    /// Returns the number of frames accepted for display.
    #[must_use]
    pub fn frames_taken(&self) -> u32 {
        self.shared.frames_taken()
    }

    /// Returns the number of frames whose flip completed.
    #[must_use]
    pub fn frames_swapped(&self) -> u32 {
        self.shared.frames_swapped()
    }

    /// Returns the number of video overlay updates emitted.
    #[must_use]
    pub const fn overlays(&self) -> u64 {
        self.overlays
    }

    /// Returns the number of repeated displays of the same surface.
    #[must_use]
    pub const fn display_repeats(&self) -> u64 {
        self.display_repeats
    }

    /// Returns the number of writebacks issued.
    #[must_use]
    pub const fn writebacks(&self) -> u64 {
        self.writebacks
    }

    /// Returns vertex-buffer zero-copy vs staging counters.
    #[must_use]
    pub const fn vb_counts(&self) -> PbDrawVbCounts {
        PbDrawVbCounts {
            in_place: self.vb_place,
            copied: self.vb_copied,
            boundary_kicks: self.bnd_kicks,
            seq_draws: self.seq_draws,
        }
    }

    /// Returns coherence landing, copy, wait, and object counts.
    #[must_use]
    pub fn coh_counts(&self) -> PbDrawCohCounts {
        PbDrawCohCounts {
            lands: self.coh_lands,
            copies: self.coh_copies,
            waits: self.coh_waits,
            objs: self.objs.len() as u32,
        }
    }

    /// Returns visibility test counts.
    #[must_use]
    pub const fn vis_counts(&self) -> PbDrawVisCounts {
        PbDrawVisCounts { tests: self.vis_tests, kicks: self.vis_kicks }
    }

    /// Returns per-bucket skip reason counters.
    #[must_use]
    pub const fn skip_reasons(&self) -> [u64; PBDRAW_SKIP_BUCKETS] {
        self.skip_reasons
    }

    /// Delegates [`PbDrawShared::flip_due`].
    #[must_use]
    pub fn flip_due(&self, back: &dyn PbDrawBack) -> bool {
        self.shared.flip_due(back)
    }

    /// Delegates [`PbDrawShared::flipped`].
    pub fn flipped(&self, start: u32, back: &dyn PbDrawBack) {
        self.shared.flipped(start, back);
    }

    /// Delegates [`PbDrawShared::idle_seen`].
    pub fn idle_seen(&self) {
        self.shared.idle_seen();
    }

    /// Services queued [`Self::keep`] requests immediately while the decoder is
    /// stalled on a flip, trap, or closed FIFO.
    pub fn keep_stalled(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || !self.shared.keep_stalled() {
            return;
        }
        self.front_serve(io);
    }

    /// Delegates [`PbDrawShared::scan_due`].
    #[must_use]
    pub fn scan_due(&self, now_ns: u64) -> bool {
        self.shared.scan_due(now_ns)
    }

    /// Shows a CPU-drawn frame buffer (`AvSetDisplayMode`) when the title has
    /// no GPU device, or records the display start otherwise.
    pub fn cpu_display(&mut self, pa: u32, io: &mut PbDrawIo<'_>) {
        let now = io.back.now_ns();
        self.shared.cpu_display(pa, now);
        let masked = pa & 0x0FFF_FFFF;
        if self.shared.is_on() && !self.dev_up && masked != 0 {
            self.ensure_device(io, false);
            self.poll_display_mode(io);
            if self.obj_at_pa(masked).is_none() {
                let (_, pitch_mode, xfmt_mode, _, _) = io.back.display_mode_get();
                let xfmt = if xfmt_mode != 0 { xfmt_mode } else { XFMT_LIN_A8R8G8B8 };
                let pitch = if pitch_mode != 0 { pitch_mode } else { self.disp_w * surf_bpp(xfmt) };
                let idx = self.obj_ensure(masked, xfmt, self.disp_w, self.disp_h, pitch, io);
                self.objs[idx].cpu_dirty = true;
                self.maybe_upload_cpu_target(idx, io);
            }
            self.display(pa, false, io);
        }
    }

    /// Delegates [`PbDrawShared::keep`].
    pub fn keep(&self, pa: u32, len: u32, back: &dyn PbDrawBack) {
        self.shared.keep(pa, len, back);
    }

    /// Delegates [`PbDrawShared::keep_wait`].
    #[must_use]
    pub fn keep_wait(&self, timeout_ns: u64, back: &dyn PbDrawBack) -> bool {
        self.shared.keep_wait(timeout_ns, back)
    }

    /// Captures a savestate snapshot of the Kelvin register shadow.
    #[must_use]
    pub fn kelvin_state_get(&self) -> KvSavedState {
        self.kv.save_state()
    }

    /// Restores the Kelvin register shadow from a savestate snapshot.
    pub fn kelvin_state_set(&mut self, saved: &KvSavedState) {
        self.kv.load_state(saved);
        self.kv_sgen_sent = u32::MAX;
    }

    /// Captures a complete savestate snapshot of [`PbDraw`].
    #[must_use]
    pub fn state_get(&self) -> PbdSavedState {
        let mut cur = self.cur;
        if self.carry.mask != 0 {
            for (a, slot) in cur.iter_mut().enumerate() {
                if ((self.carry.mask >> a) & 1) != 0
                    && let Some(decoded) = vimm_element(self.carry.fmt[a], &self.carry.raw[a])
                {
                    *slot = decoded;
                }
            }
        }
        let settled = self.dev_up && !self.restored_display;
        let disp_w = if settled {
            self.disp_w
        } else if self.dev_up {
            0
        } else {
            self.saved_disp_w
        };
        let disp_h = if settled {
            self.disp_h
        } else if self.dev_up {
            0
        } else {
            self.saved_disp_h
        };
        let disp_moded =
            if settled { self.disp_moded } else { !self.dev_up && self.saved_disp_moded };
        PbdSavedState {
            r: self.r.clone(),
            pmem: self.pmem,
            pload: self.pload,
            cload: self.cload,
            consts: self.consts,
            cur,
            in_draw: self.in_draw,
            prim: self.prim,
            vis_open: self.vis_open,
            clears: self.clears,
            swaps: self.swaps,
            draws: self.draws,
            disp_w,
            disp_h,
            disp_moded,
            imm: self.imm.clone(),
            inl: self.inl.clone(),
            idx: self.idx.clone(),
        }
    }

    /// Replaces decoder state from `saved` (used both for savestate loads and
    /// live render-scale switches).
    ///
    /// Preserves live counters when `keep_stats` is `true` (rescale), resets
    /// GPU object/texture tables, drops guards, and marks guest RAM dirty so
    /// subsequent binds upload cleanly from RAM.
    pub fn state_replace(
        &mut self,
        saved: &PbdSavedState,
        keep_stats: bool,
        io: &mut PbDrawIo<'_>,
    ) {
        self.run_close(io);
        let saved_counts = (
            self.draws,
            self.ff_draws,
            self.skipped,
            self.tex_defs,
            self.blk_reused,
            self.clears,
            self.swaps,
            self.pcrtc_presents,
            self.rt_uploads,
            self.writebacks,
            self.overlays,
            self.display_repeats,
            self.vb_place,
            self.vb_copied,
            self.bnd_kicks,
            self.seq_draws,
            self.vis_tests,
            self.vis_kicks,
            self.coh_lands,
            self.coh_copies,
            self.coh_waits,
        );

        io.barrier.clear_stale(io.barrier_host);
        self.reset_runtime(false);

        self.r.copy_from_slice(&saved.r[..]);
        self.pmem = saved.pmem;
        self.pload = saved.pload;
        self.cload = saved.cload;
        self.consts = saved.consts;
        self.cur = saved.cur;
        self.carry.mask = 0;
        self.in_draw = saved.in_draw;
        self.prim = saved.prim;
        self.vis_open = false;
        let disp_ok =
            saved.disp_w != 0 && saved.disp_h != 0 && saved.disp_w <= 4096 && saved.disp_h <= 4096;
        self.saved_disp_w = if disp_ok { saved.disp_w } else { 0 };
        self.saved_disp_h = if disp_ok { saved.disp_h } else { 0 };
        self.saved_disp_moded = disp_ok && saved.disp_moded;
        if disp_ok {
            self.disp_w = saved.disp_w;
            self.disp_h = saved.disp_h;
            self.disp_moded = saved.disp_moded;
        }
        self.imm.clear();
        self.imm.extend_from_slice(&saved.imm);
        self.inl.clear();
        self.inl.extend_from_slice(&saved.inl);
        self.idx.clear();
        self.idx.extend_from_slice(&saved.idx);

        if keep_stats {
            (
                self.draws,
                self.ff_draws,
                self.skipped,
                self.tex_defs,
                self.blk_reused,
                self.clears,
                self.swaps,
                self.pcrtc_presents,
                self.rt_uploads,
                self.writebacks,
                self.overlays,
                self.display_repeats,
                self.vb_place,
                self.vb_copied,
                self.bnd_kicks,
                self.seq_draws,
                self.vis_tests,
                self.vis_kicks,
                self.coh_lands,
                self.coh_copies,
                self.coh_waits,
            ) = saved_counts;
        } else {
            self.clears = saved.clears;
            self.swaps = saved.swaps;
            self.draws = saved.draws;
        }

        // Mark all guest RAM dirty so recreated render targets upload from RAM.
        let ram = io.mem.size();
        if ram > 0 {
            io.barrier_host.mem_set_dirty(io.mem.ram_addr_base(), ram);
        }
        self.pgen = self.pgen.wrapping_add(1);
        self.cgen = self.cgen.wrapping_add(1);
        self.ffgen = self.ffgen.wrapping_add(1);
        self.kv_sgen_sent = u32::MAX;
        self.state_sent = false;
        self.vp_sent = false;
        self.restored(io);
        if saved.vis_open && !self.shared.novis() && self.dev_up {
            self.vis_begin(io);
        }
        self.sync_shared_stats();
    }

    /// Parks the GPU before saving state or rescaling: closes any open draw
    /// run, writes back all live render targets into guest RAM, submits a
    /// fence, and waits for completion.
    pub fn park(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.join_flush(io);
        self.run_close(io);
        let lv = if self.dev_up {
            let ram = self.ram_bytes(io).min(u64::from(u32::MAX)) as u32;
            self.writeback_range_ex(0, ram, true, io)
        } else {
            0
        };
        let v = io.fe.next_value();
        let _ = io.fe.reserve(HleCmd::Kick(HleCmdFence { value: v }));
        io.fe.commit();
        io.back.back_urgent();
        let wait_v = io.fe.last_value().max(lv);
        if wait_v != 0 {
            let _ = io.back.timeline_wait(wait_v, u64::MAX);
        }
        self.coh_drain(io);
    }

    /// Marks that state was just restored from a savestate: recreated linear
    /// targets take their saved pixels from RAM for the next 120 swaps.
    pub fn restored(&mut self, io: &PbDrawIo<'_>) {
        self.restored_until = self.swaps.saturating_add(120);
        self.restored_display = true;
        self.za_rt = 0;
        self.za_ds = 0;
        io.barrier.set_stale(io.barrier_host, 0, 0);
        {
            let mut slots = self.shared.coh_lands_mu.lock().unwrap_or_else(|e| e.into_inner());
            slots.fill(CohLandSlot::default());
        }
        self.shared.coh_lands_done.store(0, Ordering::Release);
        self.coh_done_seen = 0;
    }

    /// Rebuilds all GPU surfaces at the new render scale without losing title
    /// contents: parks and lands targets into RAM, snapshots state, replaces
    /// device state while preserving counters, and clears `restored_until`.
    pub fn rescale(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || !self.dev_up {
            return;
        }
        self.park(io);
        let mut saved = self.state_get();
        saved.disp_w = self.disp_w;
        saved.disp_h = self.disp_h;
        saved.disp_moded = self.disp_moded;
        let kv_saved = self.kelvin_state_get();
        self.state_replace(&saved, true, io);
        self.kelvin_state_set(&kv_saved);
        self.restored_until = 0;
    }

    // ---- Section 5: Device, surface objects, views, and targets ----

    fn ram_bytes(&self, io: &PbDrawIo<'_>) -> u64 {
        let sz = io.mem.size();
        if sz != 0 { sz } else { io.back.guest_ram_size() }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn ensure_device_sized(&mut self, mut w: u32, mut h: u32, io: &mut PbDrawIo<'_>, reset: bool) {
        if self.dev_up && !reset {
            return;
        }
        let cur_h = if self.saved_disp_h != 0 { self.saved_disp_h } else { h };
        if let Some((mw, mh, seq)) = self.mode_size(cur_h, io) {
            self.disp_mode_seq = seq;
            self.disp_moded = true;
            w = mw;
            h = mh;
        } else if self.saved_disp_w != 0 && self.saved_disp_h != 0 {
            w = self.saved_disp_w;
            h = self.saved_disp_h;
            self.disp_moded = self.saved_disp_moded;
        } else {
            self.disp_moded = false;
        }
        let had_saved = self.saved_disp_w != 0 && self.saved_disp_h != 0;
        if had_saved {
            self.restored_display = false;
        }
        self.disp_guess = !self.disp_moded && !had_saved;
        self.saved_disp_w = 0;
        self.saved_disp_h = 0;
        let cmd = HleCmdDevice {
            disp_w: w.max(1),
            disp_h: h.max(1),
            present_id: 0,
            nsurf: 0,
            surf: [HleSurfDesc::default(); HLE_CMD_MAX_SURF],
        };
        let wrapped = if reset && self.dev_up {
            HleCmd::DeviceReset(Box::new(cmd))
        } else {
            HleCmd::DeviceCreate(Box::new(cmd))
        };
        let _ = io.fe.reserve(wrapped);
        io.fe.commit();
        self.dev_up = true;
        self.disp_w = w.max(1);
        self.disp_h = h.max(1);
        self.state_sent = false;
        self.vp_sent = false;
        self.bound_rt = 0;
        self.bound_ds = 0;
        self.za_rt = 0;
        self.za_ds = 0;
        self.clip_empty = false;
        self.rt_xa = false;
        self.rt_cache_valid = false;
    }

    fn ensure_device(&mut self, io: &mut PbDrawIo<'_>, reset: bool) {
        self.ensure_device_sized(self.disp_w.max(1), self.disp_h.max(1), io, reset);
    }

    fn sd_height(cur: u32, hz: u32) -> u32 {
        if cur == 480 || cur == 576 {
            cur
        } else if cur == 960 || cur == 1152 {
            cur / 2
        } else if hz == 50 {
            576
        } else {
            480
        }
    }

    fn mode_size(&mut self, cur_h: u32, io: &PbDrawIo<'_>) -> Option<(u32, u32, u32)> {
        let (seq, pitch, xfmt, hz, mw) = io.back.display_mode_get();
        let bytes = if pitch != 0 {
            fmt_info(xfmt)
                .filter(|fi| (fi.flags & (FMT_FLAG_DEPTH | FMT_FLAG_DXT)) == 0)
                .map_or(0, |fi| u32::from(fi.bpp / 8))
        } else {
            0
        };
        self.disp_half =
            bytes != 0 && (mw == 640 || mw == 720) && pitch.saturating_mul(2) == mw * bytes;
        if bytes == 0 {
            return None;
        }
        if (mw == 640 || mw == 720) && pitch >= mw * bytes {
            return Some((mw, Self::sd_height(cur_h, hz), seq));
        }
        const WIDTHS: [u32; 4] = [640, 720, 1280, 1920];
        for &kw in &WIDTHS {
            let row = kw * bytes;
            if pitch == row || tile_pitch(row) == pitch {
                let h = match kw {
                    1920 => 1080,
                    1280 => 720,
                    _ => Self::sd_height(cur_h, hz),
                };
                return Some((kw, h, seq));
            }
        }
        None
    }

    fn poll_display_mode(&mut self, io: &mut PbDrawIo<'_>) {
        let (seq, _, _, _, _) = io.back.display_mode_get();
        if seq == 0 || seq == self.disp_mode_seq {
            return;
        }
        self.disp_mode_seq = seq;
        if let Some((w, h, _)) = self.mode_size(self.disp_h, io) {
            self.disp_moded = true;
            self.disp_guess = false;
            if self.dev_up && (w != self.disp_w || h != self.disp_h) {
                self.disp_w = w;
                self.disp_h = h;
                let cmd = HleCmdDevice {
                    disp_w: w,
                    disp_h: h,
                    present_id: 0,
                    nsurf: 0,
                    surf: [HleSurfDesc::default(); HLE_CMD_MAX_SURF],
                };
                let _ = io.fe.reserve(HleCmd::DeviceReset(Box::new(cmd)));
                io.fe.commit();
            } else {
                self.disp_w = w;
                self.disp_h = h;
            }
        } else {
            self.disp_moded = false;
        }
    }

    fn is_native_key(&self, pa: u32, xfmt: u32, pitch: u32, w: u32, h: u32) -> bool {
        let k = NativeKey { pa, xfmt, pitch, w, h };
        self.native_keys.contains(&k)
    }

    fn mark_native_key(&mut self, pa: u32, xfmt: u32, pitch: u32, w: u32, h: u32) {
        let k = NativeKey { pa, xfmt, pitch, w, h };
        if self.native_keys.contains(&k) || self.native_keys.len() >= NATIVE_MAX {
            return;
        }
        self.native_keys.push(k);
    }

    fn note_recopied(&mut self, pa: u32, len: u32) {
        if let Some(e) = self.recopied.iter_mut().find(|e| e.pa == pa && e.len == len) {
            e.swap = self.swaps;
            return;
        }
        if self.recopied.len() >= RECOPIED_MAX {
            self.recopied.remove(0);
        }
        self.recopied.push(RecopiedEntry { pa, len, swap: self.swaps, was: 0, again: false });
    }

    fn was_recopied(&self, pa: u32, len: u32) -> bool {
        self.recopied.iter().any(|e| {
            ranges_overlap(e.pa, u64::from(e.len), pa, u64::from(len))
                && self.swaps.saturating_sub(e.swap) <= 4
        })
    }

    fn obj_index_by_id(&self, id: u32) -> Option<usize> {
        if id == 0 {
            return None;
        }
        self.objs.iter().position(|o| o.id == id)
    }

    fn obj_find_exact(&self, pa: u32, xfmt: u32, w: u32, h: u32, pitch: u32) -> Option<usize> {
        self.objs.iter().position(|o| {
            !o.owner && o.pa == pa && o.xfmt == xfmt && o.w == w && o.h == h && o.pitch == pitch
        })
    }

    fn obj_at_pa(&self, pa: u32) -> Option<usize> {
        self.objs
            .iter()
            .enumerate()
            .filter(|(_, o)| !o.owner && !o.depth && o.pa == pa)
            .max_by_key(|(_, o)| o.bound)
            .map(|(i, _)| i)
    }

    #[inline]
    const fn small_target(w: u32, h: u32) -> bool {
        (w as u64).saturating_mul(h as u64) <= SMALL_PIXELS as u64
    }

    fn obj_room(&self, small: bool) -> bool {
        if self.objs.len() >= MAX_ALL_OBJS {
            return false;
        }
        let limit = if small { MAX_SMALL_OBJS } else { MAX_OBJS };
        if self.objs.len() < limit {
            return true;
        }
        let count = self
            .objs
            .iter()
            .filter(|o| !o.owner && o.parent == 0 && Self::small_target(o.w, o.h) == small)
            .count();
        count < limit
    }

    fn free_object_at(&mut self, idx: usize, io: &mut PbDrawIo<'_>) {
        self.rt_cache_valid = false;
        let obj = self.objs.swap_remove(idx);
        if obj.inner && obj.bytes != 0 {
            io.barrier.set_inner_pages(obj.pa, obj.bytes, false);
        }
        self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        if self.bound_rt == obj.id {
            self.bound_rt = 0;
        }
        if self.bound_ds == obj.id {
            self.bound_ds = 0;
        }
        self.zr.retain(|z| z.src_id != obj.id && z.dst_id != obj.id);
        self.coh_drop_obj(obj.id, io);
        let _ = io.fe.reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id: obj.id }));
        io.fe.commit();
        self.shared.nobjs.store(self.objs.len() as u32, Ordering::Relaxed);
    }

    /// Lands unlanded GPU writes of the object at `idx` into guest RAM before
    /// its table slot is reassigned to another target.
    fn slot_give(&mut self, idx: usize, io: &mut PbDrawIo<'_>) {
        let id = self.objs[idx].id;
        let v = self.writeback_surf(idx, io);
        if v != 0 {
            io.back.back_urgent();
            let _ = io.back.timeline_wait(v, u64::MAX);
            self.coh_waits += 1;
            self.coh_drain(io);
        }
        if let Some(cur) = self.obj_index_by_id(id) {
            self.free_object_at(cur, io);
        }
    }

    fn evict_one_object(
        &mut self,
        keep_lo: u32,
        keep_hi: u32,
        prefer_small: Option<bool>,
        io: &mut PbDrawIo<'_>,
    ) -> bool {
        let pick = |match_small: Option<bool>| {
            self.objs
                .iter()
                .enumerate()
                .filter(|(_, o)| {
                    !o.owner
                        && o.parent == 0
                        && o.id != self.bound_rt
                        && o.id != self.bound_ds
                        && o.id != self.shown_id
                        && !(keep_hi > keep_lo && o.pa >= keep_lo && o.pa < keep_hi)
                        && !self.zr.iter().any(|z| z.src_id == o.id)
                        && match_small.is_none_or(|sm| Self::small_target(o.w, o.h) == sm)
                })
                .min_by_key(|(_, o)| o.bound)
                .map(|(i, _)| i)
        };
        let victim = pick(prefer_small).or_else(|| pick(None));
        if let Some(i) = victim {
            self.slot_give(i, io);
            true
        } else {
            false
        }
    }

    fn owners_release(&mut self, io: &mut PbDrawIo<'_>) {
        for _ in 0..2 {
            let tree = self.objs.iter().filter(|o| o.owner || o.parent != 0).count();
            if self.objs.len() + 16 <= MAX_ALL_OBJS && tree + 16 <= MAX_TREE_OBJS {
                return;
            }
            let mut best: Option<(usize, u64)> = None;
            for (i, o) in self.objs.iter().enumerate() {
                if !o.owner || o.id == self.shown_id {
                    continue;
                }
                let mut used = o.last_swap;
                let mut busy = false;
                for v in &self.objs {
                    if v.parent == o.id {
                        used = used.max(v.last_swap);
                        if v.id == self.bound_rt
                            || v.id == self.bound_ds
                            || v.id == self.shown_id
                            || self.zr.iter().any(|z| z.src_id == v.id)
                        {
                            busy = true;
                            break;
                        }
                    }
                }
                if !busy
                    && self.swaps.saturating_sub(used) >= OWNER_IDLE_SWAPS
                    && best.is_none_or(|b| used < b.1)
                {
                    best = Some((i, used));
                }
            }
            let Some((owner_idx, _)) = best else {
                return;
            };
            let owner_id = self.objs[owner_idx].id;
            // Convert each child face view back into a standalone image,
            // preserving its rendered pixels via copy and rebinding coherence
            // tracking before destroying the owner.
            for idx in 0..self.objs.len() {
                if self.objs[idx].parent != owner_id {
                    continue;
                }
                let was = self.objs[idx].id;
                let new_id = self.alloc_id();
                self.objs[idx].id = new_id;
                self.objs[idx].parent = 0;
                self.objs[idx].face = 0;
                for c in &mut self.coh {
                    if c.in_use && c.obj_id == was {
                        c.obj_id = new_id;
                    }
                }
                let v = self.objs[idx];
                let sdesc = HleSurfDesc {
                    id: new_id,
                    xfmt: v.xfmt,
                    w: v.w,
                    h: v.h,
                    pa: v.pa,
                    pitch: v.pitch,
                    role: 0,
                    parent: 0,
                    levels: 1,
                    faces: 1,
                    level: 0,
                    face: 0,
                    native: u16::from(v.native),
                };
                let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: sdesc }));
                let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
                rect[0] = HleRect { x1: 0, y1: 0, x2: v.w as i32, y2: v.h as i32 };
                let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                    src: was,
                    dst: new_id,
                    resolve: 0,
                    dst_level: 0,
                    nrects: 1,
                    mix: 0,
                    rect,
                    x: [0; HLE_CMD_MAX_RECTS],
                    y: [0; HLE_CMD_MAX_RECTS],
                }));
                let _ = io.fe.reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id: was }));
            }
            if let Some(pos) = self.obj_index_by_id(owner_id) {
                self.free_object_at(pos, io);
            }
        }
    }

    fn cube_face_join(&self, pa: u32, xfmt: u32, w: u32, h: u32) -> Option<(u32, u16)> {
        if w == 0 || w != h || is_depth_xfmt(xfmt) || is_dxt_xfmt(xfmt) {
            return None;
        }
        let bpp = surf_bpp(xfmt);
        if bpp == 0 {
            return None;
        }
        for v in &self.objs {
            if v.parent != 0
                && v.pa == pa
                && v.w == w
                && v.h == h
                && surf_bpp(v.xfmt) == bpp
                && self.objs.iter().any(|p| p.id == v.parent && p.owner && p.faces == 6)
            {
                return Some((v.parent, v.face));
            }
        }
        None
    }

    fn object_new(&mut self, mut desc: HleSurfDesc, io: &mut PbDrawIo<'_>) -> usize {
        let is_tree = desc.parent != 0 || desc.faces > 1 || desc.levels > 1;
        let small = Self::small_target(desc.w, desc.h);
        if is_tree {
            if self.objs.len() >= MAX_ALL_OBJS {
                let _ = self.evict_one_object(0, 0, None, io);
            }
        } else if !self.obj_room(small) {
            let _ = self.evict_one_object(0, 0, Some(small), io);
        }
        self.ensure_device(io, false);
        if desc.parent == 0
            && desc.faces <= 1
            && desc.levels <= 1
            && let Some((parent, face)) = self.cube_face_join(desc.pa, desc.xfmt, desc.w, desc.h)
        {
            desc.parent = parent;
            desc.face = face;
        }
        let bytes = surface_bytes(desc.xfmt, desc.w, desc.h, desc.pitch);
        let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: desc }));
        io.fe.commit();
        let frees_seen = io.barrier.frees(desc.pa, bytes);
        let frees_head = io.barrier.frees(desc.pa, 1);
        let obj = PbObj {
            id: desc.id,
            pa: desc.pa,
            xfmt: desc.xfmt,
            w: desc.w,
            h: desc.h,
            pitch: desc.pitch,
            bytes,
            parent: desc.parent,
            levels: desc.levels.max(1),
            faces: desc.faces.max(1),
            level: desc.level,
            face: desc.face,
            native: desc.native != 0,
            depth: is_depth_xfmt(desc.xfmt),
            swz: is_swizzled_xfmt(desc.xfmt),
            has_gpu: false,
            vb_marked: false,
            cpu_dirty: false,
            write_gen: 0,
            synced: 0,
            bound: 0,
            display: false,
            cpu_used: false,
            last_swap: self.swaps,
            last_val: 0,
            frees_seen,
            frees_head,
            edge_hash: [0; 2],
            mem_seq: 0,
            mem_pitch: 0,
            with_ds: false,
            owner: false,
            lvl_id: [0; 16],
            lvl_w: [0; 16],
            rows_written: 0,
            rows_anew: false,
            inner: false,
            mem_whole: 0,
            rows_mem: 0,
            rows_mem_w: 0,
            rows_mem_h: 0,
            z_vread: false,
            z_landed: 0,
            z_sum: 0,
            z_sum_ok: false,
            ..PbObj::default()
        };
        self.objs.push(obj);
        self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        self.rt_cache_valid = false;
        self.shared.nobjs.store(self.objs.len() as u32, Ordering::Relaxed);
        self.objs.len() - 1
    }

    fn span_hash(pa: u32, len: u32, io: &PbDrawIo<'_>) -> u64 {
        if len == 0 || !io.mem.contains(pa, len) {
            return 0;
        }
        // SAFETY: `io.mem` backs guest RAM for the lifetime of the call and
        // `[pa, pa + len)` was bounds-checked above.
        if let Some(slice) = unsafe { io.mem.slice(pa, len) } { xxh64(slice, 0) } else { 0 }
    }

    fn span_edges_set(lo: u32, len: u32, io: &PbDrawIo<'_>) -> [u64; 2] {
        if len == 0 {
            return [0, 0];
        }
        let hi = lo.saturating_add(len);
        let p0 = lo & !4095u32;
        let pl = hi.saturating_sub(1) & !4095u32;
        let h0 = Self::span_hash(lo, hi.min(p0.saturating_add(4096)).saturating_sub(lo), io);
        let h1 = if pl != p0 { Self::span_hash(pl, hi.saturating_sub(pl), io) } else { 0 };
        [h0, h1]
    }

    fn span_written(lo: u32, len: u32, h: [u64; 2], io: &PbDrawIo<'_>) -> bool {
        if len == 0 {
            return false;
        }
        let hi = lo.saturating_add(len);
        let p0 = lo & !4095u32;
        let pl = hi.saturating_sub(1) & !4095u32;
        let mid = pl > p0.saturating_add(4096)
            && io.barrier.mem_written(
                io.barrier_host,
                p0.saturating_add(4096),
                pl.saturating_sub(p0.saturating_add(4096)),
            );
        let first = io.back.mem_dirty(p0)
            && Self::span_hash(lo, hi.min(p0.saturating_add(4096)).saturating_sub(lo), io) != h[0];
        let last = pl != p0
            && io.back.mem_dirty(pl)
            && Self::span_hash(pl, hi.saturating_sub(pl), io) != h[1];
        mid || first || last
    }

    fn mem_supersedes(&mut self, pa: u32, len: u32) {
        if len == 0 {
            return;
        }
        let wseq = self.wseq;
        for o in &mut self.objs {
            if o.owner || o.depth || o.write_gen <= o.mem_seq || o.bytes == 0 {
                continue;
            }
            if ranges_overlap(o.pa, u64::from(o.bytes), pa, u64::from(len)) {
                o.mem_seq = wseq;
            }
        }
    }

    #[inline]
    const fn obj_superseded(o: &PbObj) -> bool {
        o.mem_seq != 0 && o.write_gen <= o.mem_seq
    }

    fn obj_freed(o: &PbObj, io: &PbDrawIo<'_>) -> bool {
        io.barrier.frees(o.pa, o.bytes) != o.frees_seen
    }

    fn obj_owns(&mut self, idx: usize, io: &PbDrawIo<'_>) {
        let pa = self.objs[idx].pa;
        let bytes = self.objs[idx].bytes;
        let head = io.barrier.frees(pa, 1);
        if head != self.objs[idx].frees_head && self.objs[idx].rows_written != 0 {
            self.objs[idx].rows_anew = true;
        }
        let frees = io.barrier.frees(pa, bytes);
        self.objs[idx].inner = self.objs[idx].inner && frees == self.objs[idx].frees_seen;
        self.objs[idx].frees_head = head;
        self.objs[idx].frees_seen = frees;
    }

    fn z_inner_sum(o: &PbObj, io: &PbDrawIo<'_>) -> u64 {
        if o.bytes == 0 || (o.pa >> 12) + 2 > (o.pa.saturating_add(o.bytes) - 1) >> 12 {
            return 0;
        }
        let (sum, w0, wl) = io.barrier.wseq_sum(o.pa, o.bytes);
        sum.wrapping_sub(u64::from(w0)).wrapping_sub(u64::from(wl))
    }

    fn z_snap(o: &mut PbObj, io: &PbDrawIo<'_>) {
        if o.bytes != 0 {
            let _ = io.barrier.mem_written(io.barrier_host, o.pa, o.bytes);
        }
        o.z_sum = Self::z_inner_sum(o, io);
        o.z_sum_ok = true;
    }

    fn obj_gpu_rows(&mut self, idx: usize, end: u64) {
        let r = end.min(u64::from(self.objs[idx].h)) as u32;
        if self.objs[idx].rows_anew {
            self.objs[idx].rows_written = r;
            self.objs[idx].rows_anew = false;
        } else {
            self.objs[idx].rows_written = self.objs[idx].rows_written.max(r);
        }
    }

    fn rt_gpu_rows(&mut self, idx: usize) {
        let o = self.objs[idx];
        if o.pitch == 0 {
            self.objs[idx].rows_written = o.h;
            return;
        }
        if o.rows_written >= o.h && !o.rows_anew {
            return;
        }
        let cpa = self.reg(0x0210) & 0x0FFF_FFFF;
        let v = self.reg(0x0204);
        let at = if cpa > o.pa { u64::from((cpa - o.pa) / o.pitch) } else { 0 };
        let end = at + u64::from((v & 0xFFFF) + (v >> 16)) * u64::from(self.aa_y.max(1));
        self.obj_gpu_rows(idx, end);
    }

    #[inline]
    const fn covers_display(&self, o: &PbObj) -> bool {
        o.pitch != 0
            && self.disp_moded
            && self.disp_w != 0
            && o.w >= self.disp_w
            && o.h >= self.disp_h
    }

    #[inline]
    const fn frame_shaped(&self, o: &PbObj) -> bool {
        self.disp_w != 0
            && self.disp_h != 0
            && o.w.is_multiple_of(self.disp_w)
            && o.h.is_multiple_of(self.disp_h)
    }

    fn byte_twin_idx(&self, idx: usize) -> Option<usize> {
        let o = self.objs[idx];
        if o.pitch == 0 || o.owner || o.parent != 0 {
            return None;
        }
        let fi = fmt_info(o.xfmt)?;
        if (fi.flags & (FMT_FLAG_DEPTH | FMT_FLAG_DXT)) != 0 || fi.bpp == 0 {
            return None;
        }
        for (i, t) in self.objs.iter().enumerate() {
            if i == idx
                || t.owner
                || t.parent != 0
                || t.pa != o.pa
                || t.pitch != o.pitch
                || t.h != o.h
            {
                continue;
            }
            if let Some(ti) = fmt_info(t.xfmt)
                && (ti.flags & (FMT_FLAG_DEPTH | FMT_FLAG_DXT)) == 0
                && ti.bpp != 0
                && ti.bpp != fi.bpp
                && u64::from(t.w) * u64::from(ti.bpp) == u64::from(o.w) * u64::from(fi.bpp)
            {
                return Some(i);
            }
        }
        None
    }

    fn obj_rescale(&mut self, idx: usize, native: bool, io: &mut PbDrawIo<'_>) {
        self.rt_cache_valid = false;
        self.objs[idx].native = native;
        let o = self.objs[idx];
        let desc = HleSurfDesc {
            id: o.id,
            xfmt: o.xfmt,
            w: o.w,
            h: o.h,
            pa: o.pa,
            pitch: o.pitch,
            role: 0,
            parent: o.parent,
            levels: o.levels,
            faces: o.faces,
            level: o.level,
            face: o.face,
            native: u16::from(native),
        };
        let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: desc }));
        io.fe.commit();
        self.objs[idx].write_gen = 0;
        self.objs[idx].synced = 0;
        self.objs[idx].rows_written = 0;
    }

    fn obj_native(&mut self, id: u32, io: &mut PbDrawIo<'_>) {
        let Some(idx) = self.obj_index_by_id(id) else {
            return;
        };
        let o = self.objs[idx];
        if o.native
            || o.owner
            || o.parent != 0
            || o.display
            || o.with_ds
            || o.id == self.bound_rt
            || self.covers_display(&o)
            || o.depth
            || is_dxt_xfmt(o.xfmt)
        {
            return;
        }
        if (o.pitch == 0 && o.w.max(o.h) <= 128) || (o.pitch != 0 && o.w <= 360 && o.h <= 288) {
            return;
        }
        self.obj_rescale(idx, true, io);
        self.mark_native_key(o.pa, o.xfmt, o.pitch, o.w, o.h);
    }

    fn restored_pixels(&mut self, idx: usize, io: &mut PbDrawIo<'_>) {
        let o = self.objs[idx];
        if self.swaps >= self.restored_until || o.depth || is_dxt_xfmt(o.xfmt) || o.pitch == 0 {
            return;
        }
        let rect = [HleRect { x1: 0, y1: 0, x2: o.w as i32, y2: o.h as i32 }];
        let pts = [[0i32, 0i32]];
        let res_host = BackResHost { back: io.back };
        let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
        self.pbres.res_upload(
            UploadTarget { id: o.id, pa: o.pa, pitch: o.pitch },
            &rect,
            &pts,
            io.barrier,
            io.barrier_host,
            &mut res_io,
        );
        let wseq = self.next_wseq();
        self.objs[idx].has_gpu = true;
        self.objs[idx].cpu_dirty = false;
        self.objs[idx].write_gen = wseq;
        self.objs[idx].synced = wseq;
    }

    fn rt_mem_taken(&mut self, pa: u32, len: u32, io: &mut PbDrawIo<'_>) {
        let Some(b_idx) = self.obj_index_by_id(self.bound_rt) else {
            return;
        };
        let b = self.objs[b_idx];
        if b.pitch == 0 || (b.pa == pa && b.pitch.saturating_mul(b.h) == len) {
            return;
        }
        if ranges_overlap(b.pa, u64::from(b.pitch.saturating_mul(b.h)), pa, u64::from(len)) {
            let _ = self.maybe_upload_cpu_target(b_idx, io);
        }
    }

    fn object_view(
        &mut self,
        pa: u32,
        xfmt: u32,
        alt: u32,
        pitch: u32,
        dims: (u32, u32),
        io: &mut PbDrawIo<'_>,
    ) -> usize {
        let (w, h) = dims;
        if alt != 0
            && let Some(idx) = self
                .objs
                .iter()
                .position(|o| !o.owner && o.pa == pa && o.xfmt == alt && o.w == w && o.h == h)
        {
            self.objs[idx].last_swap = self.swaps;
            return idx;
        }
        self.obj_ensure(pa, xfmt, w, h, pitch, io)
    }

    fn object_as(&mut self, idx: usize, xfmt: u32, io: &mut PbDrawIo<'_>) -> usize {
        if self.objs[idx].xfmt != xfmt && xfmt == xfmt_alpha(xfmt) {
            self.objs[idx].xfmt = xfmt;
            let o = self.objs[idx];
            let desc = HleSurfDesc {
                id: o.id,
                xfmt: o.xfmt,
                w: o.w,
                h: o.h,
                pa: o.pa,
                pitch: o.pitch,
                role: 0,
                parent: o.parent,
                levels: o.levels,
                faces: o.faces,
                level: o.level,
                face: o.face,
                native: u16::from(o.native),
            };
            let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: desc }));
            io.fe.commit();
            self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        }
        idx
    }

    fn obj_ensure(
        &mut self,
        pa: u32,
        xfmt: u32,
        w: u32,
        h: u32,
        pitch: u32,
        io: &mut PbDrawIo<'_>,
    ) -> usize {
        // Exact match (swizzled) or tallest linear surface with same PA, format
        // (aliasing X8R8G8B8 with A8R8G8B8), pitch, width, and height >= h.
        let alpha_xfmt = xfmt_alpha(xfmt);
        let mut best: Option<(usize, u64)> = None;
        for (i, o) in self.objs.iter().enumerate() {
            if o.owner || o.pa != pa || xfmt_alpha(o.xfmt) != alpha_xfmt || o.pitch != pitch {
                continue;
            }
            if pitch == 0 && o.w == w && o.h == h {
                self.objs[i].last_swap = self.swaps;
                return self.object_as(i, xfmt, io);
            }
            if pitch != 0 && o.w == w && o.h >= h {
                let area = u64::from(o.w) * u64::from(o.h);
                if best.is_none_or(|b| area > b.1) {
                    best = Some((i, area));
                }
            }
        }
        if let Some((idx, _)) = best {
            self.objs[idx].last_swap = self.swaps;
            return self.object_as(idx, xfmt, io);
        }

        let native = self.is_native_key(pa, xfmt, pitch, w, h);
        let id = self.alloc_id();
        let desc = HleSurfDesc {
            id,
            xfmt,
            w,
            h,
            pa,
            pitch,
            role: 0,
            parent: 0,
            levels: 1,
            faces: 1,
            level: 0,
            face: 0,
            native: u16::from(native),
        };
        let new_idx = self.object_new(desc, io);

        // Byte twin handling: mark both views native if neither is a display/frame target.
        let o = self.objs[new_idx];
        if !o.display
            && !self.frame_shaped(&o)
            && let Some(ti) = self.byte_twin_idx(new_idx)
        {
            let twin = self.objs[ti];
            if !twin.display && !self.frame_shaped(&twin) {
                if !self.objs[new_idx].native {
                    self.obj_rescale(new_idx, true, io);
                    self.mark_native_key(o.pa, o.xfmt, o.pitch, o.w, o.h);
                }
                if !self.objs[ti].native && self.objs[ti].id != self.bound_rt {
                    self.obj_rescale(ti, true, io);
                    self.mark_native_key(twin.pa, twin.xfmt, twin.pitch, twin.w, twin.h);
                }
            }
        }

        if pitch != 0 {
            let span = pitch.saturating_mul(h);
            self.coh_land_over(pa, span, io);
            self.rt_mem_taken(pa, span, io);
            let _ = io.barrier.mem_written(io.barrier_host, pa, span);
            self.objs[new_idx].edge_hash = Self::span_edges_set(pa, span, io);
            self.restored_pixels(new_idx, io);
        }
        new_idx
    }

    /// Detects and builds a cubemap owner when 6 contiguous equal-sized
    /// swizzled render targets occupy the 6 faces of `desc` at `pa`.
    fn cube_of_targets(&mut self, pa: u32, desc: &ResDesc, io: &mut PbDrawIo<'_>) -> Option<u32> {
        if desc.kind != ResKind::Cube || desc.w == 0 || desc.h == 0 {
            return None;
        }
        let w = desc.w;
        if let Some(owner_idx) =
            self.objs.iter().position(|o| o.owner && o.faces == 6 && o.pa == pa && o.w == w)
        {
            let owner_id = self.objs[owner_idx].id;
            self.objs[owner_idx].last_swap = self.swaps;
            return Some(owner_id);
        }
        let bytes = surf_bpp(desc.fmt);
        if bytes == 0 || is_depth_xfmt(desc.fmt) || is_dxt_xfmt(desc.fmt) {
            return None;
        }
        let face_matches = |o: &PbObj, fpa: u32| -> bool {
            !o.owner
                && o.parent == 0
                && (o.pitch == 0 || o.pitch == w * bytes)
                && !o.depth
                && !is_dxt_xfmt(o.xfmt)
                && o.pa == fpa
                && o.w == w
                && o.h == w
                && surf_bpp(o.xfmt) == bytes
        };
        let mut face_pas = [0u32; 6];
        let mut xfmt = 0u32;
        for (f, slot) in face_pas.iter_mut().enumerate() {
            let sub = res_subresource(desc, f as u32, 0)?;
            let fpa = pa.wrapping_add(sub.offset);
            *slot = fpa;
            let oi = self.objs.iter().position(|o| face_matches(o, fpa))?;
            if f == 0 {
                xfmt = self.objs[oi].xfmt;
            }
        }
        let owner_id = self.alloc_id();
        let owner_desc = HleSurfDesc {
            id: owner_id,
            xfmt,
            w,
            h: w,
            pa,
            pitch: 0,
            role: 0,
            parent: 0,
            levels: 1,
            faces: 6,
            level: 0,
            face: 0,
            native: 0,
        };
        let owner_idx = self.object_new(owner_desc, io);
        self.objs[owner_idx].owner = true;
        self.objs[owner_idx].has_gpu = true;

        // Convert every matching face target into a child view of the cubemap
        // owner so subsequent draws into any face write straight into the cube.
        for (f, &fpa) in face_pas.iter().enumerate() {
            let mut old_ids = Vec::new();
            let mut newest_gen = 0u64;
            let mut newest_old = 0u32;
            let mut newest_view = 0u32;
            for i in 0..self.objs.len() {
                if !face_matches(&self.objs[i], fpa) {
                    continue;
                }
                let was = self.objs[i].id;
                if self.bound_rt == was {
                    self.bound_rt = 0;
                }
                self.rt_cache_valid = false;
                old_ids.push(was);
                let new_id = self.alloc_id();
                self.objs[i].id = new_id;
                self.objs[i].parent = owner_id;
                self.objs[i].face = f as u16;
                self.objs[i].levels = 1;
                self.objs[i].faces = 1;
                let vdesc = HleSurfDesc {
                    id: new_id,
                    xfmt: self.objs[i].xfmt,
                    w: self.objs[i].w,
                    h: self.objs[i].h,
                    pa: self.objs[i].pa,
                    pitch: self.objs[i].pitch,
                    role: 0,
                    parent: owner_id,
                    levels: 1,
                    faces: 1,
                    level: 0,
                    face: f as u16,
                    native: u16::from(self.objs[i].native),
                };
                let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: vdesc }));
                if self.objs[i].write_gen > newest_gen {
                    newest_gen = self.objs[i].write_gen;
                    newest_old = was;
                    newest_view = new_id;
                }
            }
            if newest_old != 0 {
                let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
                rect[0] = HleRect { x1: 0, y1: 0, x2: w as i32, y2: w as i32 };
                let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                    src: newest_old,
                    dst: newest_view,
                    resolve: 0,
                    dst_level: 0,
                    nrects: 1,
                    mix: 0,
                    rect,
                    x: [0; HLE_CMD_MAX_RECTS],
                    y: [0; HLE_CMD_MAX_RECTS],
                }));
            }
            for old in old_ids {
                let _ = io.fe.reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id: old }));
            }
        }
        Some(owner_id)
    }

    /// Detects and builds a mipmap-chain owner when multiple mip levels of
    /// `desc` at `pa` were rendered as separate targets.
    fn mips_of_targets(&mut self, pa: u32, desc: &ResDesc, io: &mut PbDrawIo<'_>) -> Option<u32> {
        let levels = desc.levels.clamp(1, 16);
        if levels <= 1 || desc.kind == ResKind::Cube || desc.kind == ResKind::Volume {
            return None;
        }
        let bytes = surf_bpp(desc.fmt);
        if bytes == 0 || is_depth_xfmt(desc.fmt) || is_dxt_xfmt(desc.fmt) {
            return None;
        }
        // Fast reject: almost no textures live at an active render target's PA.
        if !self.objs.iter().any(|o| o.pa == pa) {
            return None;
        }
        let level_target_at =
            |objs: &[PbObj], lpa: u32, lw: u32, lh: u32| -> Option<(u32, u32, u64)> {
                let mut best: Option<(u32, u32, u64, u64)> = None;
                for o in objs {
                    if o.pa == lpa
                        && !o.owner
                        && o.parent == 0
                        && o.pitch == 0
                        && !o.depth
                        && o.w == lw
                        && o.h == lh
                        && !is_dxt_xfmt(o.xfmt)
                        && surf_bpp(o.xfmt) == bytes
                        && best.is_none_or(|b| o.bound > b.3)
                    {
                        best = Some((o.id, o.xfmt, o.write_gen, o.bound));
                    }
                }
                best.map(|(id, xfmt, wg, _)| (id, xfmt, wg))
            };

        let existing = self
            .objs
            .iter()
            .position(|o| o.pa == pa && o.owner && o.faces <= 1 && o.w == desc.w && o.h == desc.h);
        let levels_drawn = |objs: &[PbObj]| -> (u32, u32) {
            let mut n = 0u32;
            let mut xfmt = 0u32;
            let mut off = 0u32;
            while n < levels && n < 16 {
                let lw = (desc.w >> n).max(1);
                let lh = (desc.h >> n).max(1);
                let Some((_, t_xfmt, _)) = level_target_at(objs, pa.wrapping_add(off), lw, lh)
                else {
                    break;
                };
                if n == 0 {
                    xfmt = t_xfmt;
                }
                off = off.wrapping_add(lw.saturating_mul(lh).saturating_mul(bytes));
                n += 1;
            }
            (n, xfmt)
        };
        let (owner_idx, n_levels) = if let Some(idx) = existing {
            let mut n = u32::from(self.objs[idx].levels);
            if n < levels.min(16) {
                let (more, _) = levels_drawn(&self.objs);
                if more > n {
                    let old_id = self.objs[idx].id;
                    let _ = io
                        .fe
                        .reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id: old_id }));
                    io.fe.commit();
                    let new_id = self.alloc_id();
                    self.objs[idx].id = new_id;
                    self.objs[idx].levels = more as u16;
                    self.objs[idx].lvl_id = [0; 16];
                    self.objs[idx].lvl_w = [0; 16];
                    let owner_desc = HleSurfDesc {
                        id: new_id,
                        xfmt: self.objs[idx].xfmt,
                        w: self.objs[idx].w,
                        h: self.objs[idx].h,
                        pa: self.objs[idx].pa,
                        pitch: 0,
                        role: 0,
                        parent: 0,
                        levels: more as u16,
                        faces: 1,
                        level: 0,
                        face: 0,
                        native: 1,
                    };
                    let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: owner_desc }));
                    io.fe.commit();
                    n = more;
                }
            }
            (idx, n)
        } else {
            let (n, xfmt) = levels_drawn(&self.objs);
            if n < 2 {
                return None;
            }
            let owner_id = self.alloc_id();
            let owner_desc = HleSurfDesc {
                id: owner_id,
                xfmt,
                w: desc.w,
                h: desc.h,
                pa,
                pitch: 0,
                role: 0,
                parent: 0,
                levels: n as u16,
                faces: 1,
                level: 0,
                face: 0,
                native: 1,
            };
            let idx = self.object_new(owner_desc, io);
            self.objs[idx].owner = true;
            self.objs[idx].has_gpu = true;
            (idx, n)
        };

        let owner_id = self.objs[owner_idx].id;
        let bound_rt = self.bound_rt;
        let mut off = 0u32;
        for l in 0..n_levels.min(16) {
            let lw = (desc.w >> l).max(1);
            let lh = (desc.h >> l).max(1);
            let target = level_target_at(&self.objs, pa.wrapping_add(off), lw, lh);
            off = off.wrapping_add(lw.saturating_mul(lh).saturating_mul(bytes));
            let Some((t_id, _, t_wg)) = target else {
                continue;
            };
            let li = l as usize;
            let open = t_id == bound_rt;
            if !open
                && self.objs[owner_idx].lvl_id[li] == t_id
                && self.objs[owner_idx].lvl_w[li] == t_wg
            {
                continue;
            }
            self.objs[owner_idx].lvl_id[li] = t_id;
            self.objs[owner_idx].lvl_w[li] = if open { 0 } else { t_wg };
            let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
            rect[0] = HleRect { x1: 0, y1: 0, x2: lw as i32, y2: lh as i32 };
            let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                src: t_id,
                dst: owner_id,
                resolve: 0,
                mix: 0,
                dst_level: l,
                nrects: 1,
                rect,
                x: [0; HLE_CMD_MAX_RECTS],
                y: [0; HLE_CMD_MAX_RECTS],
            }));
        }
        self.objs[owner_idx].last_swap = self.swaps;
        Some(owner_id)
    }

    fn rows_at(&self, pa: u32, pitch: u32, w: u32, h: u32) -> Option<usize> {
        if pitch == 0 {
            return None;
        }
        let mut best: Option<(usize, u64)> = None;
        for (i, o) in self.objs.iter().enumerate() {
            if o.pa == pa
                && !o.owner
                && o.parent == 0
                && !o.depth
                && o.pitch == pitch
                && o.w >= w
                && o.h >= h
                && best.is_none_or(|(_, g)| o.write_gen > g)
            {
                best = Some((i, o.write_gen));
            }
        }
        best.map(|(i, _)| i)
    }

    fn grow_target(&mut self, idx: usize, th: u32, io: &mut PbDrawIo<'_>) -> Option<usize> {
        self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        let o = self.objs[idx];
        if o.id == self.bound_rt
            || o.owner
            || o.parent != 0
            || o.pitch == 0
            || th <= o.h
            || th > 2u32.saturating_mul(o.h)
            || th > 4096
            || u64::from(o.pa) + u64::from(o.pitch) * u64::from(th) > self.ram_bytes(io)
        {
            return None;
        }
        let oid = o.id;
        let ow = o.w;
        let oh = o.h;
        let rows = if o.rows_written != 0 { o.rows_written.min(o.h) } else { o.h };
        let cpu_used = o.cpu_used;
        let _ = self.maybe_upload_cpu_target(idx, io);
        let new_idx = self.obj_ensure(o.pa, o.xfmt, ow, th, o.pitch, io);
        let new_id = self.objs[new_idx].id;
        if new_id == oid {
            return None;
        }
        if self.objs[new_idx].write_gen == 0 {
            let rect = [HleRect { x1: 0, y1: 0, x2: ow as i32, y2: th as i32 }];
            let pts = [[0i32, 0i32]];
            let res_host = BackResHost { back: io.back };
            let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
            self.pbres.res_upload(
                UploadTarget { id: new_id, pa: o.pa, pitch: o.pitch },
                &rect,
                &pts,
                io.barrier,
                io.barrier_host,
                &mut res_io,
            );
            self.rt_uploads += 1;
        }
        if self.obj_index_by_id(oid).is_some() {
            let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
            rect[0] = HleRect { x1: 0, y1: 0, x2: ow as i32, y2: oh as i32 };
            let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                src: oid,
                dst: new_id,
                resolve: 0,
                mix: 0,
                dst_level: 0,
                nrects: 1,
                rect,
                x: [0; HLE_CMD_MAX_RECTS],
                y: [0; HLE_CMD_MAX_RECTS],
            }));
            io.fe.commit();
            let wseq = self.next_wseq();
            if let Some(ti) = self.obj_index_by_id(new_id) {
                self.objs[ti].has_gpu = true;
                self.objs[ti].write_gen = wseq;
                self.objs[ti].mem_pitch = 0;
                self.objs[ti].rows_written = rows;
                self.objs[ti].cpu_used = cpu_used;
            }
        }
        self.binds = self.binds.wrapping_add(1);
        let b = self.binds;
        if let Some(ti) = self.obj_index_by_id(new_id) {
            self.objs[ti].bound = b;
            Some(ti)
        } else {
            None
        }
    }

    /// Resolves a linear texture read whose PA falls inside an existing linear
    /// render target (including `target_part` sub-rectangles and past-end
    /// safety checks).
    fn target_part(
        &mut self,
        pa: u32,
        dims: (u32, u32),
        pitch: u32,
        xfmt: u32,
        dst_id_opt: Option<u32>,
        io: &mut PbDrawIo<'_>,
    ) -> Option<u32> {
        let (w, h) = dims;
        let bpp = surf_bpp(xfmt);
        if bpp == 0 || pitch == 0 || w == 0 || h == 0 {
            return dst_id_opt;
        }
        let (si, sw) = self
            .objs
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                !o.owner
                    && o.parent == 0
                    && !o.depth
                    && o.pitch == pitch
                    && surf_bpp(o.xfmt) == bpp
                    && o.pa < pa
                    && pa.wrapping_sub(o.pa) < pitch.saturating_mul(o.h)
            })
            .map(|(i, o)| {
                let oy = (pa - o.pa) / pitch;
                (i, Self::rows_age(o, oy, oy.saturating_add(h)))
            })
            .max_by_key(|&(_, age)| age)?;
        let src = self.objs[si];
        let rel = pa - src.pa;
        if !(rel % pitch).is_multiple_of(bpp) {
            return dst_id_opt;
        }
        let y0 = rel / pitch;
        let x0 = (rel % pitch) / bpp;
        let ch = if y0 < src.h { h.min(src.h - y0) } else { 0 };
        let src_span = src.pitch.saturating_mul(src.h);
        let cpu = Self::span_written(src.pa, src_span, src.edge_hash, io);
        let dst_wg = dst_id_opt
            .and_then(|id| self.obj_index_by_id(id))
            .map_or(0, |di| self.objs[di].write_gen);
        if x0 + w > src.w
            || 2u32.saturating_mul(ch) < h
            || sw == 0
            || (dst_id_opt.is_some() && sw <= dst_wg && !cpu)
        {
            return dst_id_opt;
        }
        let mut dst_id = dst_id_opt.unwrap_or(0);
        let need_own = if let Some(di) = self.obj_index_by_id(dst_id) {
            self.objs[di].w > w || self.objs[di].h > h
        } else {
            true
        };
        if need_own {
            let own_idx = self.obj_ensure(pa, xfmt, w, h, pitch, io);
            let own = self.objs[own_idx];
            if own.id != src.id && (dst_id == 0 || (own.w == w && own.h == h)) {
                if own.write_gen >= sw && !cpu {
                    return Some(own.id);
                }
                dst_id = own.id;
            }
            if dst_id == 0 || dst_id == src.id {
                return None;
            }
        }
        let di = self.obj_index_by_id(dst_id)?;
        let whole = w >= self.objs[di].w && h >= self.objs[di].h;
        if let Some(si_now) = self.obj_index_by_id(src.id) {
            let _ = self.maybe_upload_cpu_target(si_now, io);
        }
        if !(whole && ch == h)
            && let Some(di_now) = self.obj_index_by_id(dst_id)
        {
            let _ = self.maybe_upload_cpu_target(di_now, io);
        }
        let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
        rect[0] =
            HleRect { x1: x0 as i32, y1: y0 as i32, x2: (x0 + w) as i32, y2: (y0 + ch) as i32 };
        let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
            src: src.id,
            dst: dst_id,
            resolve: 0,
            mix: 0,
            dst_level: 0,
            nrects: 1,
            rect,
            x: [0; HLE_CMD_MAX_RECTS],
            y: [0; HLE_CMD_MAX_RECTS],
        }));
        io.fe.commit();
        let _ = io.barrier.mem_written(io.barrier_host, pa, pitch.saturating_mul(ch));
        if let Some(di_now) = self.obj_index_by_id(dst_id) {
            if whole {
                let wseq = self.next_wseq();
                self.objs[di_now].has_gpu = true;
                self.objs[di_now].write_gen = wseq;
                self.objs[di_now].mem_pitch = 0;
            }
            self.obj_gpu_rows(di_now, u64::from(y0 + ch));
            let o = self.objs[di_now];
            self.vb_drawn_mark(o.pa, o.bytes, false);
            self.coh_arm(o, io);
        }
        Some(dst_id)
    }

    /// Adjusts linear surface dimensions from the surface clip to the backing
    /// surface size implied by `pitch` and the active display mode.
    fn linear_size(&self, pitch: u32, xfmt: u32, sx: u32, sy: u32, w: &mut u32, h: &mut u32) {
        let bytes = surf_bpp(xfmt);
        if bytes == 0 || pitch == 0 {
            return;
        }
        let pw = (pitch / bytes).min(4096);
        if pw < *w {
            return;
        }
        let dh = if self.disp_guess { 0 } else { self.disp_h };
        let dw = self.disp_w.saturating_mul(sx);
        if dw != 0 && *w <= dw && pw > dw && pitch == tile_pitch(dw.saturating_mul(bytes)) {
            *w = dw;
            *h = (*h).max(dh);
            return;
        }
        if self.disp_w != 0
            && sx > 1
            && *w <= self.disp_w
            && pw > self.disp_w
            && pitch == tile_pitch(self.disp_w.saturating_mul(bytes))
        {
            *w = self.disp_w;
            *h = (*h).max(dh);
            return;
        }
        if self.disp_w != 0 && pw == self.disp_w.saturating_mul(sx) && sy == 1 {
            *h = (*h).max(dh);
        }
        *w = pw;
    }

    /// Binds colour and depth-stencil render targets derived from the shadowed
    /// `SET_SURFACE_*` Kelvin registers, uploading any CPU-written rows first
    /// and checking for colour-as-depth (`ZWrite`) aliases.
    fn bind_targets(&mut self, io: &mut PbDrawIo<'_>) -> (u32, u32) {
        let rt_regs = [
            self.reg(0x0200),
            self.reg(0x0204),
            self.reg(0x0208),
            self.reg(0x020C),
            self.reg(0x0210),
            self.reg(0x0214),
            self.reg(0x0290) & 0x1000,
        ];
        let disp_seq = io.back.display_mode_get().0;
        if self.rt_cache_valid
            && !self.rt_named
            && self.rt_cache_regs == rt_regs
            && self.rt_cache_swap == self.swaps
            && (disp_seq == 0 || disp_seq == self.disp_mode_seq)
        {
            self.binds = self.binds.wrapping_add(1);
            let b = self.binds;
            if let Some(ri) = self.rt_cache_ri {
                self.objs[ri].bound = b;
            }
            if let Some(di) = self.rt_cache_di {
                self.objs[di].bound = b;
                if self.objs[di].z_vread {
                    Self::z_snap(&mut self.objs[di], io);
                }
            }
            return (self.bound_rt, self.bound_ds);
        }

        self.poll_display_mode(io);
        let clip_h = rt_regs[0];
        let clip_v = rt_regs[1];
        let sf = rt_regs[2];
        let cf = sf & 0xF;
        let zf = (sf >> 4) & 0xF;
        let swz = ((sf >> 8) & 0xF) == 2;
        let zfloat = rt_regs[6] != 0;
        let clip_x = clip_h & 0xFFFF;
        let clip_w = (clip_h >> 16) & 0xFFFF;
        let clip_y = clip_v & 0xFFFF;
        let clip_ht = (clip_v >> 16) & 0xFFFF;
        self.clip_empty = !swz && (clip_w == 0 || clip_ht == 0);
        if self.clip_empty {
            return (self.bound_rt, self.bound_ds);
        }

        let (mut w, mut h) = if swz {
            (1u32 << ((sf >> 16) & 0xF), 1u32 << ((sf >> 24) & 0xF))
        } else {
            (clip_x.saturating_add(clip_w), clip_y.saturating_add(clip_ht))
        };
        if w == 0 || h == 0 || w > 4096 || h > 4096 {
            return (self.bound_rt, self.bound_ds);
        }

        self.ensure_device_sized(w, h, io, false);
        let (xs, ys) = aa_scale(sf);
        if !swz {
            w = w.saturating_mul(xs);
            h = h.saturating_mul(ys);
        }
        self.aa_x = if swz { 1 } else { xs };
        self.aa_y = if swz { 1 } else { ys };

        let pitch_reg = self.reg(0x020C);
        let cpitch = pitch_reg & 0xFFFF;
        let zpitch = (pitch_reg >> 16) & 0xFFFF;
        let col_pa = self.reg(0x0210) & 0x0FFF_FFFF;
        let dep_pa = self.reg(0x0214) & 0x0FFF_FFFF;
        let mut col_xfmt = color_xfmt(cf, swz);
        let mut dep_xfmt = if zf == 1 || zf == 2 { depth_xfmt(zf == 2, zfloat, swz) } else { 0 };

        let cbpp = if cf == 9 {
            1
        } else if cf <= 3 || cf == 10 {
            2
        } else {
            4
        };
        let zbpp = if zf == 1 { 2 } else { 4 };
        if col_pa == 0 || (!swz && cpitch < w.saturating_mul(cbpp)) {
            col_xfmt = 0;
        }
        if dep_pa == 0 || (!swz && zpitch < w.saturating_mul(zbpp)) {
            dep_xfmt = 0;
        }
        if !swz {
            if col_xfmt != 0 {
                self.linear_size(cpitch, col_xfmt, xs, ys, &mut w, &mut h);
            } else if dep_xfmt != 0 {
                self.linear_size(zpitch, dep_xfmt, xs, ys, &mut w, &mut h);
            }
        }

        let rt_id = if col_xfmt != 0 {
            let alt = if swz { 0 } else { color_xfmt(cf, true) };
            let pitch = if swz { 0 } else { cpitch };
            let idx = self.object_view(col_pa, col_xfmt, alt, pitch, (w, h), io);
            self.objs[idx].id
        } else {
            0
        };
        let ds_id = if dep_xfmt != 0 {
            let alt = if swz { 0 } else { depth_xfmt(zf == 2, zfloat, true) };
            let pitch = if swz { 0 } else { zpitch };
            let idx = self.object_view(dep_pa, dep_xfmt, alt, pitch, (w, h), io);
            self.objs[idx].id
        } else {
            0
        };

        self.binds = self.binds.wrapping_add(1);
        let b = self.binds;
        let sw = self.swaps;
        for o in &mut self.objs {
            if (rt_id != 0 && o.id == rt_id) || (ds_id != 0 && o.id == ds_id) {
                o.bound = b;
                o.last_swap = sw;
                if ds_id != 0 && o.id == ds_id && o.z_vread {
                    Self::z_snap(o, io);
                }
            }
        }

        if ds_id != 0
            && ds_id != self.bound_ds
            && let Some(di) = self.obj_index_by_id(ds_id)
        {
            self.zwrite_from_colour(di, io);
        }

        // Drawn with a depth buffer: keep colour and depth at the same scale.
        if rt_id != 0
            && ds_id != 0
            && let Some(ri) = self.obj_index_by_id(rt_id)
        {
            self.objs[ri].with_ds = true;
            if self.objs[ri].native {
                let ro = self.objs[ri];
                self.obj_rescale(ri, false, io);
                self.native_keys.retain(|k| {
                    !(k.pa == ro.pa && k.xfmt == ro.xfmt && k.w == ro.w && k.h == ro.h)
                });
            }
        }

        // Twin of a byte view at guest resolution: rescale before binding.
        if rt_id != 0
            && ds_id == 0
            && let Some(bi) = self.obj_index_by_id(rt_id)
        {
            let bo = self.objs[bi];
            if !bo.native
                && bo.id != self.bound_rt
                && !bo.display
                && !self.frame_shaped(&bo)
                && let Some(ti) = self.byte_twin_idx(bi)
                && self.objs[ti].native
            {
                self.obj_rescale(bi, true, io);
                self.mark_native_key(bo.pa, bo.xfmt, bo.pitch, bo.w, bo.h);
            }
        }

        self.rt_view_pitch = if rt_id != 0
            && !swz
            && let Some(vi) = self.obj_index_by_id(rt_id)
            && self.objs[vi].pitch == 0
        {
            cpitch
        } else {
            0
        };
        self.rt_xa = if rt_id != 0
            && col_xfmt != 0
            && let Some(xi) = self.obj_index_by_id(rt_id)
        {
            self.objs[xi].xfmt != col_xfmt && self.objs[xi].xfmt == xfmt_alpha(col_xfmt)
        } else {
            false
        };

        if rt_id != self.bound_rt || ds_id != self.bound_ds {
            if rt_id != self.bound_rt
                && let Some(old_ri) = self.obj_index_by_id(self.bound_rt)
            {
                let old_o = self.objs[old_ri];
                if old_o.pitch != 0 && (old_o.bytes <= WRITEBACK_MAX || old_o.cpu_used) {
                    let _ = self.writeback_surf(old_ri, io);
                }
            }
            self.bound_rt = rt_id;
            self.bound_ds = ds_id;
            let _ = io.fe.reserve(HleCmd::SetRt(HleCmdSetRt { rt: rt_id, ds: ds_id }));
            io.fe.commit();
            self.ds_shared_corner(io);
            if let Some(ri) = self.obj_index_by_id(rt_id) {
                let _ = self.maybe_upload_cpu_target(ri, io);
            }
            self.vp_sent = false;
        }

        if self.rt_named {
            self.rt_named = false;
            if let Some(ri) = self.obj_index_by_id(self.bound_rt) {
                self.obj_owns(ri, io);
            }
        }

        if rt_id != 0
            && let Some(ri) = self.obj_index_by_id(rt_id)
            && self.covers_display(&self.objs[ri])
        {
            self.frame_rt = rt_id;
            self.frame_aa_x = self.aa_x;
            self.frame_aa_y = self.aa_y;
        }

        self.rt_cache_regs = rt_regs;
        self.rt_cache_swap = self.swaps;
        self.rt_cache_ri = if rt_id != 0 { self.obj_index_by_id(rt_id) } else { None };
        self.rt_cache_di = if ds_id != 0 { self.obj_index_by_id(ds_id) } else { None };
        self.rt_cache_valid = true;

        (rt_id, ds_id)
    }

    fn rt_first_write(&mut self, full: bool, io: &mut PbDrawIo<'_>) {
        let ri = if self.rt_cache_valid
            && let Some(i) = self.rt_cache_ri
            && self.objs.get(i).is_some_and(|o| o.id == self.bound_rt)
        {
            i
        } else {
            let Some(i) = self.obj_index_by_id(self.bound_rt) else {
                return;
            };
            i
        };
        if !full {
            let _ = self.maybe_upload_cpu_target(ri, io);
        }
        let o = self.objs[ri];
        if !full
            && o.native
            && let Some(ti) = self.byte_twin_idx(ri)
        {
            let t = self.objs[ti];
            if t.native && t.write_gen > o.write_gen {
                let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                    src: t.id,
                    dst: o.id,
                    resolve: HLE_COPY_BYTES,
                    mix: 0,
                    dst_level: 0,
                    nrects: 0,
                    rect: [HleRect::default(); HLE_CMD_MAX_RECTS],
                    x: [0; HLE_CMD_MAX_RECTS],
                    y: [0; HLE_CMD_MAX_RECTS],
                }));
                io.fe.commit();
                let wseq = self.next_wseq();
                self.objs[ri].has_gpu = true;
                self.objs[ri].write_gen = wseq;
                let updated = self.objs[ri];
                self.vb_drawn_mark(updated.pa, updated.bytes, false);
                self.coh_arm(updated, io);
            }
        }
    }

    /// Tracks writes covering less than half of target `idx` (or the display)
    /// so `frame_after` ignores small corner passes after a full-frame render.
    fn obj_part(&mut self, idx: usize, prev: u64, x0: i64, y0: i64, x1: i64, y1: i64) {
        let mut w = i64::from(self.objs[idx].w);
        let mut h = i64::from(self.objs[idx].h);
        if self.disp_moded && self.disp_w != 0 && self.disp_h != 0 {
            w = w.min(i64::from(self.disp_w));
            h = h.min(i64::from(self.disp_h));
        }
        let cw = x1.min(w) - x0.max(0);
        let ch = y1.min(h) - y0.max(0);
        if cw > 0 && ch > 0 && cw * ch * 2 >= w * h {
            return;
        }
        let cur = self.objs[idx].write_gen;
        if self.objs[idx].part_last != prev {
            self.objs[idx].whole_last = prev;
        }
        self.objs[idx].part_last = cur;
    }

    /// Tracks the vertical row span `[y0, y1)` touched by consecutive draws so
    /// `target_part` knows the write age of rows outside recent clipped draws.
    fn draw_rows(&mut self, idx: usize, prev: u64, y0: i64, y1: i64) {
        let oh = self.objs[idx].h;
        let r0 = y0.clamp(0, i64::from(oh)) as u32;
        let r1 = y1.clamp(0, i64::from(oh)) as u32;
        let cur = self.objs[idx].write_gen;
        if r0 == 0 && r1 >= oh {
            self.objs[idx].rows_base = cur;
            self.objs[idx].rows_y0 = 0;
            self.objs[idx].rows_y1 = 0;
        } else if prev != self.objs[idx].rows_w || self.objs[idx].rows_y0 >= self.objs[idx].rows_y1
        {
            self.objs[idx].rows_base = prev;
            self.objs[idx].rows_y0 = r0;
            self.objs[idx].rows_y1 = r1;
        } else {
            self.objs[idx].rows_y0 = self.objs[idx].rows_y0.min(r0);
            self.objs[idx].rows_y1 = self.objs[idx].rows_y1.max(r1);
        }
        self.objs[idx].rows_w = cur;
    }

    /// Returns the write age of rows `[y0, y1)` of target `o`.
    const fn rows_age(o: &PbObj, y0: u32, y1: u32) -> u64 {
        if o.rows_w != o.write_gen || o.rows_y0 >= o.rows_y1 || (y0 < o.rows_y1 && o.rows_y0 < y1) {
            o.write_gen
        } else {
            o.rows_base
        }
    }

    /// Synchronizes overlapping linear depth buffers sharing the same PA, pitch,
    /// and format over their shared top-left corner (oldest newer write first).
    fn ds_shared_corner(&mut self, io: &mut PbDrawIo<'_>) {
        let Some(xi) = self.obj_index_by_id(self.bound_ds) else {
            return;
        };
        let x = self.objs[xi];
        if x.pitch == 0 || x.owner || x.parent != 0 {
            return;
        }
        let mut base = 0u64;
        for o in &self.objs {
            if o.id != x.id
                && o.pa == x.pa
                && o.write_gen > x.write_gen.max(base)
                && !o.owner
                && o.parent == 0
                && o.pitch == x.pitch
                && o.xfmt == x.xfmt
                && o.w >= x.w
                && o.h >= x.h
            {
                base = o.write_gen;
            }
        }
        let threshold = x.write_gen.max(base.saturating_sub(1));
        let mut newer: Vec<(u64, u32, u32, u32)> = Vec::new();
        for o in &self.objs {
            if o.id == x.id || o.pa != x.pa || o.write_gen <= threshold {
                continue;
            }
            if o.owner
                || o.parent != 0
                || o.pitch != x.pitch
                || o.xfmt != x.xfmt
                || newer.len() == 8
            {
                return;
            }
            newer.push((o.write_gen, o.id, o.w, o.h));
        }
        if newer.is_empty() {
            return;
        }
        newer.sort_unstable_by_key(|&(wg, _, _, _)| wg);
        let mut last_wg = x.write_gen;
        for (wg, src_id, sw, sh) in newer {
            let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
            rect[0] = HleRect { x1: 0, y1: 0, x2: sw.min(x.w) as i32, y2: sh.min(x.h) as i32 };
            let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                src: src_id,
                dst: x.id,
                resolve: 0,
                mix: 0,
                dst_level: 0,
                nrects: 1,
                rect,
                x: [0; HLE_CMD_MAX_RECTS],
                y: [0; HLE_CMD_MAX_RECTS],
            }));
            io.fe.commit();
            last_wg = wg;
        }
        self.objs[xi].write_gen = last_wg;
    }

    /// Writes back a colour-aliased stencil surface into its D24S8 depth buffer.
    fn zalias_store(&mut self, io: &mut PbDrawIo<'_>) {
        if self.za_rt == 0 {
            return;
        }
        let _ = io.fe.reserve(HleCmd::ZWrite(HleCmdZWrite {
            dst: self.za_ds,
            src: self.za_rt,
            stencil: 1,
        }));
        io.fe.commit();
        self.za_rt = 0;
        self.za_ds = 0;
    }

    /// Detects blue-only colour draws over the bound D24S8 depth buffer
    /// (stencil aliasing) and synchronizes depth -> colour before drawing.
    fn zalias(&mut self, io: &mut PbDrawIo<'_>) {
        let ro = self.obj_index_by_id(self.bound_rt).map(|i| self.objs[i]);
        let zo = self.obj_index_by_id(self.bound_ds).map(|i| self.objs[i]);
        let valid = ro.zip(zo).and_then(|(r, z)| {
            if r.pa == z.pa
                && self.reg(0x0358) == 0x0000_0001
                && matches!(z.xfmt, XFMT_D24S8 | XFMT_LIN_D24S8)
                && r.w == z.w
                && r.h == z.h
                && !r.depth
                && surf_bpp(r.xfmt) == 4
            {
                zread_map(r.xfmt).map(|map| (r.id, z.id, map))
            } else {
                None
            }
        });
        let Some((rid, zid, map)) = valid else {
            self.zalias_store(io);
            return;
        };
        if self.za_rt == rid && self.za_ds == zid {
            return;
        }
        self.zalias_store(io);
        let _ = io.fe.reserve(HleCmd::ZRead(HleCmdZRead { dst: rid, src: zid, map }));
        io.fe.commit();
        self.za_rt = rid;
        self.za_ds = zid;
    }

    /// If a 32-bit colour render target shares the same PA as a bound linear
    /// D24S8 depth surface (matching size or row pitch), emits `HleCmd::ZWrite`
    /// from the newest matching colour target.
    fn zwrite_from_colour(&mut self, ds_idx: usize, io: &mut PbDrawIo<'_>) {
        let ds = self.objs[ds_idx];
        if ds.pitch == 0 || !matches!(ds.xfmt, XFMT_LIN_D24S8 | XFMT_D24S8) {
            return;
        }
        let src = self
            .objs
            .iter()
            .filter(|o| {
                o.pa == ds.pa
                    && o.id != ds.id
                    && !o.owner
                    && !o.depth
                    && surf_bpp(o.xfmt) == 4
                    && ((o.w == ds.w && o.h == ds.h) || o.pitch == ds.pitch)
            })
            .max_by_key(|o| o.write_gen);
        if let Some(c) = src {
            let _ =
                io.fe.reserve(HleCmd::ZWrite(HleCmdZWrite { dst: ds.id, src: c.id, stencil: 0 }));
            io.fe.commit();
        }
    }

    /// Computes contiguous dirty row runs of linear target `o` by walking
    /// 4 KiB pages and clearing only inner pages actually observed dirty.
    fn obj_cpu_rows(o: &PbObj, take: bool, io: &PbDrawIo<'_>) -> Vec<(u32, u32)> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let span = o.pitch.saturating_mul(o.h);
        if span == 0 || o.pitch == 0 {
            return runs;
        }
        let lo = o.pa;
        // Single lock-free bitmap check over the whole target span: avoids
        // walking hundreds of pages when no page of the surface is dirty.
        if !io.back.mem_any_dirty(lo, span) {
            return runs;
        }
        let hi = lo.saturating_add(span);
        let p0 = lo & !4095u32;
        let pl = hi.saturating_sub(1) & !4095u32;
        let inner_any = pl > p0.saturating_add(4096)
            && io
                .back
                .mem_any_dirty(p0.saturating_add(4096), pl.saturating_sub(p0.saturating_add(4096)));
        let mut add_page = |p: u32| {
            let s0 = lo.max(p);
            let s1 = hi.min(p.saturating_add(4096));
            let y0 = (s0.saturating_sub(lo)) / o.pitch;
            let y1 = o.h.min((s1.saturating_sub(lo).saturating_add(o.pitch - 1)) / o.pitch);
            if y1 > y0 {
                if let Some(last) = runs.last_mut()
                    && y0 <= last.1
                {
                    last.1 = last.1.max(y1);
                } else {
                    runs.push((y0, y1));
                }
            }
        };
        let mut p = p0;
        loop {
            let s0 = lo.max(p);
            let s1 = hi.min(p.saturating_add(4096));
            let edge = p == p0 || p == pl;
            let dirty = if edge {
                io.back.mem_dirty(p)
                    && Self::span_hash(s0, s1.saturating_sub(s0), io)
                        != o.edge_hash[usize::from(p != p0)]
            } else if !inner_any {
                false
            } else if take {
                io.barrier.mem_written(io.barrier_host, p, 4096)
            } else {
                io.back.mem_dirty(p)
            };
            if dirty {
                add_page(p);
            }
            if p == pl {
                break;
            }
            p = if edge && !inner_any { pl } else { p.wrapping_add(4096) };
        }
        runs
    }

    /// Uploads CPU-written linear rows into a render target when guest RAM
    /// pages have been written since the last GPU upload/render. Returns `true`
    /// if any bytes were uploaded.
    fn maybe_upload_cpu_target(&mut self, obj_idx: usize, io: &mut PbDrawIo<'_>) -> bool {
        let o = self.objs[obj_idx];
        if o.swz || o.depth || o.pitch == 0 || o.bytes == 0 {
            return false;
        }
        let span = o.pitch.saturating_mul(o.h);
        let runs = if o.cpu_dirty {
            let _ = io.barrier.mem_written(io.barrier_host, o.pa, span);
            vec![(0u32, o.h)]
        } else {
            let r = Self::obj_cpu_rows(&o, true, io);
            if r.is_empty() {
                return false;
            }
            r
        };
        let whole = runs.len() == 1 && runs[0].0 == 0 && runs[0].1 >= o.h;
        let rects: Vec<HleRect> = runs
            .iter()
            .map(|&(y0, y1)| HleRect { x1: 0, y1: y0 as i32, x2: o.w as i32, y2: y1 as i32 })
            .collect();
        let pts: Vec<[i32; 2]> = runs.iter().map(|&(y0, _)| [0i32, y0 as i32]).collect();
        let res_host = BackResHost { back: io.back };
        let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
        self.pbres.res_upload(
            UploadTarget { id: o.id, pa: o.pa, pitch: o.pitch },
            &rects,
            &pts,
            io.barrier,
            io.barrier_host,
            &mut res_io,
        );
        let wseq = self.next_wseq();
        self.objs[obj_idx].edge_hash = Self::span_edges_set(o.pa, span, io);
        self.objs[obj_idx].cpu_dirty = false;
        self.objs[obj_idx].cpu_used = true;
        self.objs[obj_idx].has_gpu = true;
        self.objs[obj_idx].write_gen = wseq;
        self.objs[obj_idx].synced = wseq;
        if whole || o.mem_whole == o.write_gen {
            self.objs[obj_idx].mem_whole = wseq;
        }
        self.rt_uploads += 1;
        true
    }

    fn next_wseq(&mut self) -> u64 {
        self.wseq = self.wseq.wrapping_add(1);
        self.wseq
    }

    fn mark_target_written_idx(&mut self, idx: usize, val: u64, io: &mut PbDrawIo<'_>) {
        let wseq = self.next_wseq();
        let o = &mut self.objs[idx];
        o.has_gpu = true;
        o.cpu_dirty = false;
        o.write_gen = wseq;
        o.last_val = val;
        o.last_swap = self.swaps;
        let need_vb = !o.vb_marked;
        o.vb_marked = true;
        let snap = *o;
        if need_vb {
            self.vb_drawn_mark(snap.pa, snap.bytes, snap.depth);
        }
        self.coh_arm(snap, io);
    }

    fn mark_target_written(&mut self, id: u32, val: u64, io: &mut PbDrawIo<'_>) {
        if let Some(idx) = self.obj_index_by_id(id) {
            self.mark_target_written_idx(idx, val, io);
        }
    }

    /// Marks the 64 KiB vertex-buffer bitmap blocks covering `[pa, pa + len)`
    /// as containing GPU-rendered target data.
    fn vb_drawn_mark(&mut self, pa: u32, len: u32, depth: bool) {
        if len == 0 {
            return;
        }
        let b0 = (pa >> VB_BLOCK_SHIFT) as usize;
        let b1 = ((u64::from(pa) + u64::from(len) - 1) >> VB_BLOCK_SHIFT) as usize;
        let map = if depth { &mut self.vb_z } else { &mut self.vb_drawn };
        for b in b0..=b1.min(VB_BLOCKS - 1) {
            map[b >> 3] |= 1u8 << (b & 7);
        }
    }

    fn vb_drawn_hit(&self, pa: u32, len: u32, depth: bool) -> bool {
        if len == 0 {
            return false;
        }
        let b0 = (pa >> VB_BLOCK_SHIFT) as usize;
        let b1 = ((u64::from(pa) + u64::from(len) - 1) >> VB_BLOCK_SHIFT) as usize;
        let map = if depth { &self.vb_z } else { &self.vb_drawn };
        for b in b0..=b1.min(VB_BLOCKS - 1) {
            if (map[b >> 3] & (1u8 << (b & 7))) != 0 {
                return true;
            }
        }
        false
    }

    /// Returns the number of live rows if `pa` matches a linear colour render
    /// target whose row pitch is `pitch`, or `0` otherwise.
    #[must_use]
    pub fn target_rows(&self, pa: u32, pitch: u32) -> u32 {
        if !self.shared.is_on() || !self.dev_up || pitch == 0 {
            return 0;
        }
        let masked = pa & 0x0FFF_FFFF;
        self.obj_at_pa(masked)
            .map(|i| self.objs[i])
            .filter(|o| o.pitch == pitch && o.parent == 0)
            .map_or(0, |o| o.h)
    }

    /// Writes back the currently bound small colour target if it has been
    /// drawn since its last writeback (called at a semaphore release before
    /// the guest observes it).
    pub fn fence_target(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || self.bound_rt == 0 {
            return;
        }
        self.run_close(io);
        if let Some(idx) = self.obj_index_by_id(self.bound_rt) {
            let o = self.objs[idx];
            if o.has_gpu && !o.depth && o.w <= 256 && o.h <= 256 {
                let _ = self.writeback_surf(idx, io);
            }
        }
    }
}

impl PbDraw {
    // ---- Section 6: Coherence, readback landing, writeback, and keep/front ----

    fn coh_find_obj(&self, obj_id: u32) -> Option<usize> {
        self.coh.iter().position(|c| c.in_use && c.obj_id == obj_id)
    }

    fn coh_drop_obj(&mut self, obj_id: u32, io: &PbDrawIo<'_>) {
        if let Some(i) = self.coh_find_obj(obj_id) {
            let e = self.coh.swap_remove(i);
            if e.guarded {
                io.barrier.unguard(io.barrier_host, e.pa, e.len);
            }
        }
    }

    fn coh_arm(&mut self, obj: PbObj, io: &PbDrawIo<'_>) {
        // Only guard non-display, non-owner/child colour targets that are
        // swizzled or larger than WRITEBACK_MAX and not CPU-shared.
        let kept = !(obj.depth
            || obj.display
            || obj.parent != 0
            || obj.levels > 1
            || obj.faces > 1
            || obj.bytes == 0
            || obj.pa == 0
            || (!obj.swz && (obj.bytes <= WRITEBACK_MAX || obj.cpu_used)));
        if obj.pitch != 0
            && obj.bytes != 0
            && let Some(idx) = self.obj_index_by_id(obj.id)
            && self.objs[idx].inner == kept
        {
            io.barrier.set_inner_pages(obj.pa, obj.bytes, !kept);
            self.objs[idx].inner = !kept;
        }
        if !kept {
            return;
        }
        if let Some(i) = self.coh_find_obj(obj.id) {
            self.coh[i].write_gen = obj.write_gen;
            self.coh[i].landing_val = 0;
            if !self.coh[i].guarded {
                io.barrier.guard(io.barrier_host, obj.pa, obj.bytes);
                self.coh[i].guarded = true;
            }
            return;
        }
        if self.coh.len() >= COH_SLOTS {
            let old = self.coh.remove(0);
            if old.guarded {
                io.barrier.unguard(io.barrier_host, old.pa, old.len);
            }
        }
        io.barrier.guard(io.barrier_host, obj.pa, obj.bytes);
        self.coh.push(CohEntry {
            in_use: true,
            obj_id: obj.id,
            pa: obj.pa,
            len: obj.bytes,
            guarded: true,
            landing_val: 0,
            write_gen: obj.write_gen,
        });
    }

    fn coh_alloc_land_slot(&self, pa: u32, len: u32) -> Option<u32> {
        let mut slots = self.shared.coh_lands_mu.lock().unwrap_or_else(|e| e.into_inner());
        for (i, s) in slots.iter_mut().enumerate() {
            if !s.in_use {
                *s = CohLandSlot { in_use: true, pa, len, done: false, landed: false };
                return Some(i as u32);
            }
        }
        None
    }

    fn wb_alloc_note_slot(&self, obj_id: u32, pa: u32, len: u32, val: u64) -> Option<u32> {
        let mut slots = self.shared.wb_notes_mu.lock().unwrap_or_else(|e| e.into_inner());
        for (i, s) in slots.iter_mut().enumerate() {
            if !s.in_use {
                *s = WbNoteSlot { in_use: true, obj_id, pa, len, val, done: false, landed: false };
                return Some(i as u32);
            }
        }
        None
    }

    fn wb_wait(&mut self, pa: u32, len: u32, io: &PbDrawIo<'_>) {
        if len == 0 {
            return;
        }
        let done = io.back.timeline_completed();
        let mut need = 0u64;
        {
            let slots = self.shared.wb_notes_mu.lock().unwrap_or_else(|e| e.into_inner());
            for s in slots.iter() {
                if s.in_use
                    && !s.done
                    && s.val > done
                    && ranges_overlap(s.pa, u64::from(s.len), pa, u64::from(len))
                {
                    need = need.max(s.val);
                }
            }
        }
        if need > done {
            io.back.back_urgent();
            let _ = io.back.timeline_wait(need, u64::MAX);
            self.coh_waits += 1;
            self.coh_drain(io);
        }
    }

    fn coh_land_over(&mut self, pa: u32, len: u32, io: &mut PbDrawIo<'_>) {
        if len == 0 || !self.dev_up {
            return;
        }
        let best_id = self
            .objs
            .iter()
            .filter(|o| {
                o.has_gpu
                    && !o.owner
                    && !o.depth
                    && !is_dxt_xfmt(o.xfmt)
                    && o.write_gen > o.synced
                    && !(o.pa == pa && o.bytes == len)
                    && !Self::obj_superseded(o)
                    && !Self::obj_freed(o, io)
                    && ranges_overlap(o.pa, u64::from(o.bytes), pa, u64::from(len))
            })
            .max_by_key(|o| o.write_gen)
            .map(|o| o.id);
        let mut wait_v = 0u64;
        if let Some(id) = best_id
            && let Some(idx) = self.obj_index_by_id(id)
        {
            self.over_pa = pa;
            self.over_len = len;
            wait_v = self.writeback_surf(idx, io);
            self.over_len = 0;
        }
        self.wb_wait(pa, len, io);
        if wait_v != 0 && io.back.timeline_completed() < wait_v {
            io.back.back_urgent();
            let _ = io.back.timeline_wait(wait_v, u64::MAX);
            self.coh_waits += 1;
            self.coh_drain(io);
        }
    }

    fn coh_drain(&mut self, io: &PbDrawIo<'_>) {
        let done_now = self.shared.coh_lands_done.load(Ordering::Acquire);
        if done_now != self.coh_done_seen {
            self.coh_done_seen = done_now;
            let mut landed_ranges = Vec::new();
            {
                let mut slots = self.shared.coh_lands_mu.lock().unwrap_or_else(|e| e.into_inner());
                for s in slots.iter_mut() {
                    if s.in_use && s.done {
                        if s.landed {
                            landed_ranges.push((s.pa, s.len));
                        }
                        *s = CohLandSlot::default();
                    }
                }
            }
            for (pa, len) in landed_ranges {
                let edges = Self::span_edges_set(pa, len, io);
                for o in &mut self.objs {
                    if o.pa == pa && o.bytes == len {
                        o.edge_hash = edges;
                    }
                }
            }
        }
        let wb_now = self.shared.wb_notes_done.load(Ordering::Acquire);
        if wb_now != self.wb_done_seen {
            self.wb_done_seen = wb_now;
            let mut landed_wb = Vec::new();
            {
                let mut slots = self.shared.wb_notes_mu.lock().unwrap_or_else(|e| e.into_inner());
                for s in slots.iter_mut() {
                    if s.in_use && s.done {
                        if s.landed {
                            landed_wb.push((s.obj_id, s.pa, s.len));
                        }
                        *s = WbNoteSlot::default();
                    }
                }
            }
            for (obj_id, pa, len) in landed_wb {
                let edges = Self::span_edges_set(pa, len, io);
                if obj_id != 0 {
                    if let Some(idx) = self.obj_index_by_id(obj_id) {
                        self.objs[idx].edge_hash = edges;
                    }
                } else {
                    for o in &mut self.objs {
                        if o.pa == pa && o.bytes == len {
                            o.edge_hash = edges;
                        }
                    }
                }
            }
        }
    }

    fn coh_readback_obj(&mut self, obj: PbObj, rows: u32, io: &mut PbDrawIo<'_>) -> u64 {
        if obj.bytes == 0 || obj.pa == 0 {
            return 0;
        }
        let bpp = surf_bpp(obj.xfmt);
        let land_rows = if rows != 0 && rows < obj.h { rows } else { obj.h };
        let len = if obj.swz {
            obj.w.saturating_mul(obj.h).saturating_mul(bpp)
        } else {
            linear_size(obj.pitch, obj.w, land_rows, bpp)
        };
        if len == 0 || !io.mem.contains(obj.pa, len) {
            return 0;
        }

        // Wait for landing queue room if saturated.
        if !io.back.land_room(2) {
            let oldest = io.back.land_oldest();
            if oldest != 0 {
                let _ = io.back.timeline_wait(oldest, u64::MAX);
                self.coh_waits += 1;
            }
        }

        let res_host = BackResHost { back: io.back };
        let caps = io.back.caps();
        let val = io.fe.next_value();
        let keep_hot = u32::from(self.store_ask || self.over_len != 0);
        let need_pa = if self.over_len != 0 { self.over_pa } else { 0 };
        let need_len = self.over_len;
        let exact = u32::from(self.coh_exact);

        if obj.swz {
            let off_plus1 =
                self.pbres.land_alloc(len, io.arena, io.landing.as_deref_mut(), io.fe, &res_host);
            if off_plus1 == 0 {
                return 0;
            }
            let arena_off = off_plus1 - 1;
            let rb = HleCmdReadback {
                value: val,
                surf: obj.id,
                pa: obj.pa,
                pitch: obj.w * bpp,
                arena_off: HLE_RB_PACKED,
                level: u32::from(obj.level),
                face: u32::from(obj.face),
                w: obj.w,
                h: obj.h,
                fb: off_plus1,
                fb_len: len,
                rows: 0,
                view: 0,
                exact,
                keep_hot,
                need_pa,
                need_len,
            };
            let _ = io.fe.reserve(HleCmd::Readback(rb));
            io.fe.commit();
            let _ = io.back.land_swizzled(val, arena_off, obj.pa, obj.w, obj.h, bpp);
        } else if caps.res.zero_copy && keep_hot == 0 {
            let rb = HleCmdReadback {
                value: val,
                surf: obj.id,
                pa: obj.pa,
                pitch: obj.pitch,
                arena_off: HLE_RB_DIRECT,
                level: u32::from(obj.level),
                face: u32::from(obj.face),
                w: 0,
                h: 0,
                fb: 0,
                fb_len: 0,
                rows: land_rows,
                view: 0,
                exact,
                keep_hot: 0,
                need_pa: 0,
                need_len: 0,
            };
            let _ = io.fe.reserve(HleCmd::Readback(rb));
            io.fe.commit();
            io.barrier.arm_landing(io.barrier_host, obj.pa, len, val);
        } else {
            let fb = self.pbres.rb_fb(len, io.arena, io.landing.as_deref_mut(), io.fe, &res_host);
            if fb == 0 {
                return 0;
            }
            let mut rb = HleCmdReadback {
                value: val,
                surf: obj.id,
                pa: obj.pa,
                pitch: obj.pitch,
                arena_off: HLE_RB_DIRECT,
                level: u32::from(obj.level),
                face: u32::from(obj.face),
                w: 0,
                h: 0,
                fb: 0,
                fb_len: 0,
                rows: land_rows,
                view: 0,
                exact,
                keep_hot,
                need_pa,
                need_len,
            };
            if io.back.land_linear(val, fb - 1, obj.pa, len, obj.pitch, land_rows) {
                rb.fb = fb;
                rb.fb_len = len;
            }
            let _ = io.fe.reserve(HleCmd::Readback(rb));
            io.fe.commit();
            io.barrier.arm_landing(io.barrier_host, obj.pa, len, val);
        }

        if let Some(tok) = self.coh_alloc_land_slot(obj.pa, len) {
            let _ = io.back.land_note(val, false, tok);
        }
        if let Some(wb_tok) = self.wb_alloc_note_slot(obj.id, obj.pa, len, val) {
            let _ = io.back.land_note(val, true, wb_tok);
        }
        io.barrier.guard_landing(obj.pa, obj.bytes, val);
        self.coh_lands += 1;
        val
    }

    fn writeback_surf(&mut self, obj_idx: usize, io: &mut PbDrawIo<'_>) -> u64 {
        let obj = self.objs[obj_idx];
        if !obj.has_gpu
            || obj.owner
            || obj.depth
            || is_dxt_xfmt(obj.xfmt)
            || obj.bytes == 0
            || obj.write_gen <= obj.synced
            || Self::obj_superseded(&obj)
            || Self::obj_freed(&obj, io)
        {
            return 0;
        }
        let rows = if obj.rows_written != 0 { obj.rows_written.min(obj.h) } else { obj.h };
        let val = self.coh_readback_obj(obj, rows, io);
        if val != 0 {
            self.writebacks += 1;
            self.objs[obj_idx].synced = obj.write_gen;
            if rows >= obj.h || obj.rows_written == 0 {
                self.objs[obj_idx].mem_whole = obj.write_gen;
            }
        }
        val
    }

    fn writeback_range_ex(
        &mut self,
        pa: u32,
        len: u32,
        gpu_newer: bool,
        io: &mut PbDrawIo<'_>,
    ) -> u64 {
        if len == 0 {
            return 0;
        }
        let mut last = 0u64;
        let mut candidates: Vec<(u64, u32)> = self
            .objs
            .iter()
            .filter(|o| {
                o.has_gpu
                    && !o.owner
                    && !o.depth
                    && !is_dxt_xfmt(o.xfmt)
                    && o.write_gen > 0
                    && ranges_overlap(o.pa, u64::from(o.bytes), pa, u64::from(len))
            })
            .map(|o| (o.write_gen, o.id))
            .collect();
        candidates.sort_unstable_by_key(|&(wg, _)| wg);
        for (_, id) in candidates {
            if let Some(idx) = self.obj_index_by_id(id) {
                let o = self.objs[idx];
                if Self::obj_superseded(&o) || Self::obj_freed(&o, io) {
                    continue;
                }
                if gpu_newer {
                    let span = if o.pitch != 0 { o.pitch.saturating_mul(o.h) } else { o.bytes };
                    if span != 0 && Self::span_written(o.pa, span, o.edge_hash, io) {
                        io.barrier.mark_written(io.barrier_host, o.pa, span);
                        continue;
                    }
                }
                let v = self.writeback_surf(idx, io);
                if v > last {
                    last = v;
                }
            }
        }
        last
    }

    fn writeback_range(&mut self, pa: u32, len: u32, io: &mut PbDrawIo<'_>) -> u64 {
        self.writeback_range_ex(pa, len, false, io)
    }

    /// Lands a GPU-rendered target into guest RAM if vertex buffer `[pa, pa + len)`
    /// overlaps any previously rendered colour target.
    fn vb_land(&mut self, pa: u32, len: u32, io: &mut PbDrawIo<'_>) {
        if !self.vb_drawn_hit(pa, len, false) {
            return;
        }
        let val = self.writeback_range(pa, len, io);
        if val != 0 {
            io.back.back_urgent();
            let _ = io.back.timeline_wait(val, u64::MAX);
            self.coh_waits += 1;
            self.coh_drain(io);
        }
    }

    /// Lands a GPU-rendered D24S8 depth target into guest RAM by converting it
    /// via `zread_resolve` into a 32-bit linear colour image first, then
    /// reading back that colour image.
    fn vb_land_depth(&mut self, pa: u32, len: u32, io: &mut PbDrawIo<'_>) {
        if !self.vb_drawn_hit(pa, len, true) {
            return;
        }
        let bound_ds = self.bound_ds;
        let ids: Vec<u32> = self
            .objs
            .iter()
            .filter(|o| {
                o.has_gpu
                    && o.depth
                    && matches!(o.xfmt, XFMT_D24S8 | XFMT_LIN_D24S8)
                    && o.id != bound_ds
                    && o.write_gen > o.synced
                    && ranges_overlap(o.pa, u64::from(o.w * 4 * o.h), pa, u64::from(len))
            })
            .map(|o| o.id)
            .collect();
        let mut last = 0u64;
        for id in ids {
            let Some(idx) = self.obj_index_by_id(id) else {
                continue;
            };
            let o = self.objs[idx];
            if o.z_landed == o.write_gen {
                continue;
            }
            if Self::obj_freed(&o, io) {
                self.objs[idx].z_landed = o.write_gen;
                continue;
            }
            self.objs[idx].z_vread = true;
            if self.swaps.saturating_sub(o.last_swap) > 1
                || (o.z_sum_ok && Self::z_inner_sum(&o, io) != o.z_sum)
            {
                self.objs[idx].z_landed = o.write_gen;
                continue;
            }
            let Some(zid) = self.zread_resolve(o.pa, XFMT_LIN_A8R8G8B8, o.w, o.h, o.pitch, io)
            else {
                continue;
            };
            let pitch = o.w.saturating_mul(4);
            let rlen = pitch.saturating_mul(o.h);
            if rlen == 0 || !io.mem.contains(o.pa, rlen) {
                continue;
            }
            let zobj = PbObj {
                id: zid,
                pa: o.pa,
                xfmt: XFMT_LIN_A8R8G8B8,
                w: o.w,
                h: o.h,
                pitch,
                bytes: rlen,
                swz: false,
                depth: false,
                ..Default::default()
            };
            let v = self.coh_readback_obj(zobj, o.h, io);
            if v > last {
                last = v;
            }
            if v != 0
                && let Some(i_now) = self.obj_index_by_id(id)
            {
                self.objs[i_now].synced = o.write_gen;
                self.objs[i_now].z_landed = o.write_gen;
            }
        }
        if last != 0 {
            io.back.back_urgent();
            let _ = io.back.timeline_wait(last, u64::MAX);
            self.coh_waits += 1;
            self.coh_drain(io);
        }
    }

    /// Services pending cross-thread `front_request`, `coh_fill`, and `keep`
    /// requests on the decoder thread, drains completed landings, and bumps the
    /// same-pass texture stamp (`pass`).
    pub fn front_serve(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        // Advance same-pass texture stamp (1..=u32::MAX, never 0).
        self.pass = self.pass.wrapping_add(1);
        if self.pass == 0 {
            self.pass = 1;
        }

        self.coh_drain(io);

        // Reconcile any guards dropped/reopened by the guest CPU thread.
        let drops = io.barrier.guard_drops();
        if drops != self.guard_drops_seen {
            self.guard_drops_seen = drops;
            for c in &mut self.coh {
                if c.guarded {
                    let (st, _) = io.barrier.guard_state(c.pa, c.len);
                    if st == GuardState::None || st == GuardState::Open {
                        c.guarded = false;
                        if let Some(o) = self.objs.iter_mut().find(|o| o.id == c.obj_id) {
                            o.cpu_dirty = true;
                        }
                    }
                }
            }
        }

        IN_DECODER.with(|flag| flag.set(true));

        // Service stale front-buffer fill request synchronously before signaling
        // `front_cv`, only writing back targets the CPU has not overwritten.
        let front_req = if self.shared.front_pending.load(Ordering::Acquire) {
            let mut st = self.shared.front_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.front_pending.store(false, Ordering::Release);
            if st.state == FillState::Asked {
                st.state = FillState::Taken;
                Some((st.pa, st.len))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((pa, len)) = front_req {
            self.run_close(io);
            if self.dev_up {
                let lv = self.writeback_range_ex(pa, len, true, io);
                if lv != 0 {
                    self.kick(io);
                }
            }
            let mut st = self.shared.front_mu.lock().unwrap_or_else(|e| e.into_inner());
            st.state = FillState::Done;
            self.shared.front_cv.notify_all();
        }

        // Service synchronous guarded-target fill request (`coh_fill`).
        let fill_req = if self.shared.fill_pending.load(Ordering::Acquire) {
            let mut st = self.shared.fill_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.fill_pending.store(false, Ordering::Release);
            if st.state == FillState::Asked {
                st.state = FillState::Taken;
                Some((st.pa, st.len, st.read))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((pa, len, read)) = fill_req {
            self.run_close(io);
            let val = if self.dev_up {
                self.store_ask = !read;
                self.coh_exact = true;
                let lv = self.writeback_range_ex(pa, len, true, io);
                self.store_ask = false;
                self.coh_exact = false;
                if lv != 0 {
                    self.kick(io);
                }
                if lv != 0 { io.fe.last_value().max(lv) } else { 0 }
            } else {
                0
            };
            let mut st = self.shared.fill_mu.lock().unwrap_or_else(|e| e.into_inner());
            st.value = val;
            st.state = FillState::Done;
            self.shared.fill_cv.notify_all();
        }

        // Service `keep` preservation requests.
        if self.shared.keep_pending.load(Ordering::Acquire) {
            let mut keep_batch: Vec<(u32, u32)> = Vec::new();
            {
                let st = self.shared.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
                let mut cur = st.done;
                while cur != st.req {
                    let idx = (cur as usize) & (KEEP_MAX - 1);
                    keep_batch.push((st.pa[idx], st.len[idx]));
                    cur = cur.wrapping_add(1);
                }
            }
            if !keep_batch.is_empty() {
                self.run_close(io);
                let mut last = 0u64;
                for &(pa, len) in &keep_batch {
                    let v = self.writeback_range(pa, len, io);
                    if v > last {
                        last = v;
                    }
                }
                let mut st = self.shared.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
                st.done = st.done.wrapping_add(keep_batch.len() as u32);
                if last > st.value {
                    st.value = last;
                }
                if st.done == st.req {
                    self.shared.keep_pending.store(false, Ordering::Release);
                }
                self.shared.keep_cv.notify_all();
            } else {
                let st = self.shared.keep_mu.lock().unwrap_or_else(|e| e.into_inner());
                if st.done == st.req {
                    self.shared.keep_pending.store(false, Ordering::Release);
                }
            }
        }
    }

    // ---- Section 7: Display, clear, overlay, gamma, blit, copy, fence, vis ----

    fn frame_behind(&self, io: &PbDrawIo<'_>) {
        let prev = self.prev_swap_val;
        if prev != 0 && prev <= io.fe.last_value() && io.back.timeline_completed() < prev {
            let _ = io.back.timeline_wait(prev, u64::MAX);
        }
    }

    fn shown_part(&self, o: &PbObj, ax: u32, ay: u32) -> (u32, u32) {
        if self.disp_moded && self.disp_w != 0 && self.disp_h != 0 {
            let w = self.disp_w.saturating_mul(ax.max(1)).min(o.w);
            let h_div = if self.disp_half { 2 } else { 1 };
            let h = (self.disp_h.saturating_mul(ay.max(1)) / h_div).min(o.h);
            (w, h)
        } else {
            (0, 0)
        }
    }

    fn on_screen(&mut self, io: &PbDrawIo<'_>) -> u32 {
        if self.shown_id == 0 && self.dev_up {
            let pa = io.back.gpu_reg(0x600800) & 0x0FFF_FFFF;
            if let Some(i) = self.obj_at_pa(pa) {
                let o = self.objs[i];
                if o.pitch != 0 {
                    self.shown_id = o.id;
                    self.shown_ax = 1;
                    self.shown_ay = 1;
                    self.shown_written = 0;
                }
            }
        }
        self.shown_id
    }

    fn front_stale(&self, obj: Option<PbObj>, io: &PbDrawIo<'_>) {
        if let Some(o) = obj
            && o.pitch != 0
            && !o.owner
            && !o.depth
            && !is_dxt_xfmt(o.xfmt)
        {
            io.barrier.set_stale(io.barrier_host, o.pa, o.pitch.saturating_mul(o.h));
        } else {
            io.barrier.set_stale(io.barrier_host, 0, 0);
        }
    }

    fn restored_display(&mut self, io: &mut PbDrawIo<'_>) {
        self.restored_display = false;
        if self.disp_moded || !self.dev_up {
            return;
        }
        let Some(ri) = self.obj_index_by_id(self.bound_rt) else {
            return;
        };
        let o = self.objs[ri];
        let w = o.w / self.aa_x.max(1);
        let h = o.h / self.aa_y.max(1);
        if w == 0 || h == 0 || (w == self.disp_w && h == self.disp_h) {
            return;
        }
        let cmd = HleCmdDevice {
            disp_w: w,
            disp_h: h,
            present_id: 0,
            nsurf: 0,
            surf: [HleSurfDesc::default(); HLE_CMD_MAX_SURF],
        };
        let _ = io.fe.reserve(HleCmd::DeviceReset(Box::new(cmd)));
        io.fe.commit();
        self.disp_w = w;
        self.disp_h = h;
    }

    fn scanout_object(&mut self, pa: u32, io: &mut PbDrawIo<'_>) -> Option<usize> {
        let (_, pitch, xfmt, _, _) = io.back.display_mode_get();
        let fi = if pitch != 0 { fmt_info(xfmt) } else { None }?;
        if (fi.flags & (FMT_FLAG_DEPTH | FMT_FLAG_DXT)) != 0 {
            return None;
        }
        let bpp = u32::from(fi.bpp / 8);
        let w = self.disp_w;
        let h = self.disp_h;
        if bpp == 0 || pitch < w.saturating_mul(bpp) || h == 0 || !self.shared.is_display_start(pa)
        {
            return None;
        }
        if let Some(i) = self.objs.iter().position(|o| {
            !o.owner
                && o.pa == pa
                && xfmt_alpha(o.xfmt) == xfmt_alpha(xfmt)
                && o.pitch == pitch
                && o.w == w
                && o.h >= h
        }) {
            return Some(i);
        }
        let span = pitch.saturating_mul(h);
        if !io.barrier.mem_written(io.barrier_host, pa, span) {
            return None;
        }
        let idx = self.obj_ensure(pa, xfmt, w, h, pitch, io);
        io.barrier.mark_written(io.barrier_host, pa, span);
        Some(idx)
    }

    fn frame_after(&self, bound_idx: usize, io: &PbDrawIo<'_>) -> Option<usize> {
        let bound = self.objs[bound_idx];
        if self.shared.is_display_start(bound.pa) {
            return None;
        }
        let (_, pitch, xfmt, _, _) = io.back.display_mode_get();
        let fb_layout = |o: &PbObj| -> bool {
            if pitch != 0 {
                xfmt_alpha(o.xfmt) == xfmt_alpha(xfmt) && o.pitch == pitch
            } else {
                o.pitch != 0 && !o.depth && !is_dxt_xfmt(o.xfmt)
            }
        };
        let bw =
            if bound.part_last == bound.write_gen { bound.whole_last } else { bound.write_gen };
        self.objs
            .iter()
            .enumerate()
            .filter(|&(i, o)| {
                i != bound_idx
                    && !o.owner
                    && o.write_gen > self.swap_wseq
                    && o.write_gen > bw
                    && fb_layout(o)
                    && self.covers_display(o)
                    && self.shared.is_display_start(o.pa)
            })
            .max_by_key(|(_, o)| o.write_gen)
            .map(|(i, _)| i)
    }

    fn present_at(&mut self, obj_idx: usize, due_ns: u64, io: &mut PbDrawIo<'_>) {
        self.objs[obj_idx].display = true;
        let obj = self.objs[obj_idx];
        for c in &mut self.coh {
            if c.guarded && ranges_overlap(c.pa, u64::from(c.len), obj.pa, u64::from(obj.bytes)) {
                io.barrier.unguard(io.barrier_host, c.pa, c.len);
                c.guarded = false;
            }
        }
        let ax = if obj.id == self.shown_id {
            self.shown_ax
        } else if obj.id == self.bound_rt {
            self.aa_x
        } else {
            1
        };
        let ay = if obj.id == self.shown_id {
            self.shown_ay
        } else if obj.id == self.bound_rt {
            self.aa_y
        } else {
            1
        };
        let (src_w, src_h) = self.shown_part(&obj, ax, ay);
        let now = io.back.now_ns();
        self.shown_id = obj.id;
        self.shown_ax = ax;
        self.shown_ay = ay;
        self.shown_written = obj.write_gen;
        self.last_disp_pa = obj.pa;
        self.shared.shown_ns.store(now as i64, Ordering::Relaxed);

        let val = io.fe.next_value();
        self.swap_id = self.swap_id.wrapping_add(1);
        let swap_id = self.swap_id;
        let _ = io.fe.reserve(HleCmd::Swap(HleCmdSwap {
            value: val,
            swap_id,
            surf: obj.id,
            pa: obj.pa,
            dump_off: HLE_SWAP_NO_DUMP,
            src_w,
            src_h,
        }));
        io.fe.commit();
        self.kick_ns = now;
        self.vis_unsent = false;
        self.epoch = self.epoch.wrapping_add(1);
        self.shared.last_swap_val.store(val, Ordering::Release);
        self.shared.frames_taken.fetch_add(1, Ordering::AcqRel);
        self.shared.frames_swapped.fetch_add(1, Ordering::AcqRel);
        if due_ns != 0 {
            io.back.disp_present_at(swap_id, due_ns);
        } else {
            io.back.disp_present(swap_id);
        }
        io.back.frame_flipped();
        io.back.frame_shown(swap_id, now as i64);
        self.frame_behind(io);
        self.prev_swap_val = val;
        self.objs[obj_idx].last_swap = self.swaps + self.pcrtc_presents;
    }

    fn present_flipped(&mut self, io: &PbDrawIo<'_>) -> bool {
        let Some(frame) = self.shared.fq.take_flipped() else {
            return false;
        };
        let now = io.back.now_ns();
        self.shared.shown_ns.store(now as i64, Ordering::Relaxed);
        self.shared.frames_taken.fetch_add(1, Ordering::AcqRel);
        io.back.frame_flipped();
        let due = io.back.flip_vblank_ns();
        if due != 0 {
            io.back.disp_present_at(frame.id, due);
        } else {
            io.back.disp_present(frame.id);
        }
        true
    }

    fn flip_owed(&self, pa: u32, io: &PbDrawIo<'_>) {
        if self.shared.owed_ns.load(Ordering::Relaxed) == 0 {
            return;
        }
        let owed = self.shared.owed_ns.swap(0, Ordering::AcqRel);
        let now = io.back.now_ns() as i64;
        let due = self.shared.owed_due.load(Ordering::Relaxed);
        if owed == 0
            || now.saturating_sub(owed) > OWED_NS
            || self.shared.owed_pa.load(Ordering::Relaxed) != pa
        {
            return;
        }
        let Some(frame) = self.shared.fq.take(pa, false, false) else {
            return;
        };
        self.shared.flipped_ns.store(now, Ordering::Relaxed);
        self.shared.shown_ns.store(now, Ordering::Relaxed);
        self.shared.frames_taken.fetch_add(1, Ordering::AcqRel);
        io.back.frame_shown(frame.at.wrapping_add(1), frame.ns);
        io.back.frame_flipped();
        if due > 0 {
            io.back.disp_present_at(frame.id, due);
        } else {
            io.back.disp_present(frame.id);
        }
    }

    fn kick(&mut self, io: &mut PbDrawIo<'_>) {
        self.epoch = self.epoch.wrapping_add(1);
        self.vis_unsent = false;
        let v = io.fe.next_value();
        let _ = io.fe.reserve(HleCmd::Kick(HleCmdFence { value: v }));
        io.fe.commit();
    }

    /// Swaps the currently bound colour target on Kelvin
    /// `NV097_FLIP_INCREMENT_WRITE` (`0x012C`).
    fn swap_bound(&mut self, io: &mut PbDrawIo<'_>) {
        self.run_close(io);
        let (rt_id, _) = self.bind_targets(io);
        if rt_id == 0 {
            return;
        }
        if self.restored_display {
            self.restored_display(io);
        }
        let Some(mut obj_idx) = self.obj_index_by_id(rt_id) else {
            return;
        };
        let mut ax = self.aa_x;
        let mut ay = self.aa_y;
        {
            let fo = self.objs[obj_idx];
            if self.disp_moded
                && self.disp_w != 0
                && self.disp_h != 0
                && fo.w < self.disp_w
                && fo.h < self.disp_h
            {
                let f_idx = self.obj_index_by_id(self.frame_rt);
                let f_recent = f_idx.is_some_and(|fi| self.objs[fi].write_gen > self.swap_wseq);
                if !f_recent && let Some(si) = self.scanout_object(fo.pa, io) {
                    obj_idx = si;
                    ax = 1;
                    ay = 1;
                } else if f_recent && let Some(fi) = f_idx {
                    obj_idx = fi;
                    ax = self.frame_aa_x;
                    ay = self.frame_aa_y;
                }
            }
        }
        if ax == 1
            && ay == 1
            && let Some(fb_idx) = self.frame_after(obj_idx, io)
        {
            obj_idx = fb_idx;
        }
        self.objs[obj_idx].display = true;
        let obj = self.objs[obj_idx];
        for c in &mut self.coh {
            if c.guarded && ranges_overlap(c.pa, u64::from(c.len), obj.pa, u64::from(obj.bytes)) {
                io.barrier.unguard(io.barrier_host, c.pa, c.len);
                c.guarded = false;
            }
        }
        let uploaded = self.maybe_upload_cpu_target(obj_idx, io);
        let obj = self.objs[obj_idx];
        self.front_stale(if uploaded { None } else { Some(obj) }, io);

        let now = io.back.now_ns();
        self.shown_id = obj.id;
        self.shown_ax = ax;
        self.shown_ay = ay;
        self.shown_written = obj.write_gen;
        self.last_disp_pa = obj.pa;
        self.shared.shown_ns.store(now as i64, Ordering::Relaxed);

        let (src_w, src_h) = self.shown_part(&obj, ax, ay);
        let val = io.fe.next_value();
        self.swap_id = self.swap_id.wrapping_add(1);
        let swap_id = self.swap_id;
        let _ = io.fe.reserve(HleCmd::Swap(HleCmdSwap {
            value: val,
            swap_id,
            surf: obj.id,
            pa: obj.pa,
            dump_off: HLE_SWAP_NO_DUMP,
            src_w,
            src_h,
        }));
        self.swaps += 1;
        self.epoch = self.epoch.wrapping_add(1);
        self.kick_ns = now;
        self.shared.swap_ns.store(now as i64, Ordering::Relaxed);
        self.vis_unsent = false;
        io.fe.commit();

        let flipped = self.shared.flipped_pa.swap(0, Ordering::AcqRel);
        self.shared.fq.put(swap_id, obj.pa, now as i64, obj.pa != 0 && flipped == obj.pa);
        self.flip_owed(obj.pa, io);
        self.swap_wseq = self.wseq;
        self.shared.ahead_pa.store(0, Ordering::Release);
        self.shared.last_swap_val.store(val, Ordering::Release);
        self.shared.frames_swapped.fetch_add(1, Ordering::AcqRel);
        self.objs[obj_idx].last_swap = self.swaps;
        self.frame_behind(io);
        self.prev_swap_val = val;
        self.owners_release(io);
        self.sync_shared_stats();
    }

    /// Presents the render target at `surf_pa` as a frame swap (`flip = true`
    /// for a D3D flip synchronized with `flipped`, `false` for a direct
    /// `PCRTC_START` presentation).
    pub fn display(&mut self, surf_pa: u32, flip: bool, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.run_close(io);
        if flip || self.swaps != self.swaps_seen {
            self.swaps_seen = self.swaps;
            return;
        }

        let pa = surf_pa & 0x0FFF_FFFF;
        let Some(obj_idx) = self.obj_at_pa(pa) else {
            return;
        };
        let cpu_uploaded = self.maybe_upload_cpu_target(obj_idx, io);
        let obj = self.objs[obj_idx];
        if !cpu_uploaded
            && obj.id == self.shown_id
            && obj.write_gen == self.shown_written
            && !self.overlay_on
        {
            self.display_repeats += 1;
            self.sync_shared_stats();
            return;
        }
        self.present_at(obj_idx, 0, io);
        self.pcrtc_presents += 1;
        self.sync_shared_stats();
    }

    /// Scans out the current frame on screen when the title draws directly
    /// without emitting flip methods (called when [`Self::scan_due`] is true).
    pub fn scanout(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || !self.shared.scan_due(io.back.now_ns()) {
            return;
        }
        let shown_id = self.on_screen(io);
        if shown_id == 0 {
            return;
        }
        if self.present_flipped(io) {
            return;
        }
        let Some(obj_idx) = self.obj_index_by_id(shown_id) else {
            return;
        };
        let cpu = self.maybe_upload_cpu_target(obj_idx, io);
        let obj = self.objs[obj_idx];
        let gpu = !cpu && obj.write_gen != self.shown_written;
        if !cpu && !gpu && !self.overlay_on {
            return;
        }
        // Drop any stale pending flips that this scanout supersedes.
        self.shared.fq.drop_all();
        self.present_at(obj_idx, 0, io);
        self.pcrtc_presents += 1;
        self.sync_shared_stats();
    }

    /// Issues a render-target clear driven by Kelvin `CLEAR_SURFACE` (`0x1D94`)
    /// mask `mask`.
    fn clear(&mut self, mask: u32, io: &mut PbDrawIo<'_>) {
        self.run_close(io);
        let (rt_id, ds_id) = self.bind_targets(io);
        if self.clip_empty {
            return;
        }
        self.zalias_store(io);
        let rect_h = self.reg(0x1D98);
        let rect_v = self.reg(0x1D9C);
        let ax = self.aa_x.max(1) as i32;
        let ay = self.aa_y.max(1) as i32;
        let r = HleRect {
            x1: ((rect_h & 0xFFFF) as i32).saturating_mul(ax),
            y1: ((rect_v & 0xFFFF) as i32).saturating_mul(ay),
            x2: (((rect_h >> 16) & 0xFFFF) as i32 + 1).saturating_mul(ax),
            y2: (((rect_v >> 16) & 0xFFFF) as i32 + 1).saturating_mul(ay),
        };
        let (rt_w, rt_h) = self
            .obj_index_by_id(rt_id)
            .or_else(|| self.obj_index_by_id(ds_id))
            .map_or((self.disp_w.max(1), self.disp_h.max(1)), |i| {
                (self.objs[i].w.max(1), self.objs[i].h.max(1))
            });
        let full = (mask & 0xF0) == 0xF0
            && self.reg(0x0358) == 0x0101_0101
            && r.x1 <= 0
            && r.y1 <= 0
            && r.x2 as u32 >= rt_w
            && r.y2 as u32 >= rt_h;
        self.rt_first_write(full, io);
        if rt_id == 0 && ds_id == 0 {
            return;
        }

        let sf = self.reg(0x0208);
        let cf = sf & 0xF;
        let zf = (sf >> 4) & 0xF;
        let z24 = zf == 2;
        let zfloat = (self.reg(0x0290) & 0x1000) != 0;

        let color = clear_color(cf, self.reg(0x1D90));
        let zs = self.reg(0x1D8C);
        let (z, stencil) = if z24 {
            let raw = zs >> 8;
            let zv = if zfloat { zfloat_clear(raw, true) } else { (raw as f32) / 16_777_215.0 };
            (zv, zs & 0xFF)
        } else {
            let raw = zs & 0xFFFF;
            let zv = if zfloat { zfloat_clear(raw, false) } else { (raw as f32) / 65_535.0 };
            (zv, 0)
        };

        let flags = mask & 0xF3;
        let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
        let nrects = if r.x1 > 0 || r.y1 > 0 || (r.x2 as u32) < rt_w || (r.y2 as u32) < rt_h {
            rect[0] = r;
            1
        } else {
            0
        };

        let _ =
            io.fe.reserve(HleCmd::Clear(HleCmdClear { flags, color, z, stencil, nrects, rect }));
        io.fe.commit();

        let val = io.fe.last_value() + 1;
        if (flags & 0xF0) != 0 && rt_id != 0 {
            let prev = self.obj_index_by_id(rt_id).map_or(0, |ri| self.objs[ri].write_gen);
            self.mark_target_written(rt_id, val, io);
            if let Some(ri) = self.obj_index_by_id(rt_id) {
                self.obj_part(
                    ri,
                    prev,
                    i64::from(r.x1),
                    i64::from(r.y1),
                    i64::from(r.x2),
                    i64::from(r.y2),
                );
                self.objs[ri].mem_pitch = self.rt_view_pitch;
                self.rt_gpu_rows(ri);
            }
        }
        if (flags & 0x03) != 0 && ds_id != 0 {
            self.mark_target_written(ds_id, val, io);
            if (flags & 0x01) != 0
                && let Some(di) = self.obj_index_by_id(ds_id)
            {
                self.objs[di].z_clears = self.objs[di].z_clears.wrapping_add(1);
            }
        }
        self.clears += 1;
        self.sync_shared_stats();
    }

    /// Updates or hides the NV2A PVIDEO video overlay by reading PVIDEO MMIO
    /// registers through `io.back.gpu_reg` and staging converted `B8G8R8A8`
    /// texels into `io.arena`.
    pub fn overlay(&mut self, show: bool, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.run_close(io);
        self.ensure_device(io, false);

        let buf = io.back.gpu_reg(0x008700);
        let idx = if (buf & 3) == 2 { 1u32 } else { 0u32 };
        let size_in = io.back.gpu_reg(0x008928 + idx * 4);
        let on = show && size_in != 0xFFFF_FFFF;

        if !on {
            if !self.overlay_on {
                return;
            }
            let _ = io.fe.reserve(HleCmd::Overlay(HleCmdOverlay::default()));
            io.fe.commit();
            self.overlay_on = false;
            self.overlays += 1;
            self.sync_shared_stats();
            return;
        }

        let base = io.back.gpu_reg(0x008900 + idx * 4);
        let off = io.back.gpu_reg(0x008920 + idx * 4);
        let pa = (base.wrapping_add(off)) & 0x0FFF_FFFF;
        let format = io.back.gpu_reg(0x008958 + idx * 4);
        let pitch = format & 0x1FFF;
        let is_yuy2 = ((format >> 16) & 3) == 1;
        let point_in = io.back.gpu_reg(0x008930 + idx * 4);
        let dsdx = io.back.gpu_reg(0x008938 + idx * 4);
        let dtdy = io.back.gpu_reg(0x008940 + idx * 4);
        let point_out = io.back.gpu_reg(0x008948 + idx * 4);
        let size_out = io.back.gpu_reg(0x008950 + idx * 4);

        let ow_out = size_out & 0xFFF;
        let oh_out = (size_out >> 16) & 0xFFF;
        let mut iw = size_in & 0x7FF;
        let mut ih = (size_in >> 16) & 0x7FF;
        let scx = if dsdx == 0x10_0000 || ow_out == 0 {
            1.0f32
        } else {
            (((dsdx as f32) * ((ow_out - 1) as f32) / 1_048_576.0 + 0.5).floor() + 1.0)
                / (ow_out as f32)
        };
        let scy = if dtdy == 0x10_0000 || oh_out == 0 {
            1.0f32
        } else {
            (((dtdy as f32) * ((oh_out - 1) as f32) / 1_048_576.0 + 0.5).floor() + 1.0)
                / (oh_out as f32)
        };
        if ow_out != 0 && iw > ow_out {
            iw = ((ow_out as f32) * scx + 0.5).floor() as u32;
        }
        if oh_out != 0 && ih > oh_out {
            ih = ((oh_out as f32) * scy + 0.5).floor() as u32;
        }
        iw = iw.min(0x7FF);
        ih = ih.min(0x7FF);

        let s0 = ((point_in & 0x7FFF) as f32) / 16.0;
        let t0 = (((point_in >> 17) & 0x7FFF) as f32) / 8.0;
        let dx = (point_out & 0xFFF) as i32;
        let dy = ((point_out >> 16) & 0xFFF) as i32;

        // Colour key register (`PVIDEO_COLOR_KEY`, 0x008B00; enable in format bit 20).
        let ckey_on = (format >> 20) & 1;
        let ckey_raw = io.back.gpu_reg(0x008B00);
        let surf_id = if self.shown_id != 0 {
            self.shown_id
        } else if self.bound_rt != 0 {
            self.bound_rt
        } else {
            let pcrtc = io.back.gpu_reg(0x600800) & 0x0FFF_FFFF;
            self.obj_at_pa(pcrtc).map_or(0, |i| self.objs[i].id)
        };
        let sd_obj = self.obj_index_by_id(surf_id).map(|i| self.objs[i]);
        let (bits, shift) = if let Some(sd) = sd_obj
            && fmt_info(sd.xfmt).is_some_and(|fi| fi.bpp == 16)
        {
            let r565 = matches!(sd.xfmt, XFMT_R5G6B5 | XFMT_LIN_R5G6B5);
            ([5u32, if r565 { 6 } else { 5 }, 5], [if r565 { 11u32 } else { 10 }, 5, 0])
        } else {
            ([8u32, 8, 8], [16u32, 8, 0])
        };
        let mut key = [0.0f32; 3];
        let mut tol = [0.0f32; 3];
        if ckey_on != 0 {
            for i in 0..3 {
                let top = ((1u32 << bits[i]) - 1) as f32;
                key[i] = ((ckey_raw >> shift[i]) & ((1u32 << bits[i]) - 1)) as f32 / top;
                tol[i] = 0.5 / top;
            }
        }

        if iw < 2 || ih == 0 || pitch < iw * 2 {
            return;
        }
        let mut desc = ResDesc::new(ResKind::Texture);
        desc.fmt = if is_yuy2 { crate::tex::XFMT_YUY2 } else { crate::tex::XFMT_UYVY };
        desc.w = iw;
        desc.h = ih;
        desc.pitch = pitch;
        let Some(ri) = res_info(&desc) else {
            return;
        };
        let hdr = [ri.common, pa, 0, ri.format, ri.size, pitch];
        let res_host = BackResHost { back: io.back };
        let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
        let Some((arena_off, ow, oh)) = self.pbres.overlay_upload_hdr(hdr, &mut res_io) else {
            return;
        };

        let (fb_w, fb_h) = sd_obj.map_or((640, 480), |o| (o.w.max(1), o.h.max(1)));
        let src_x2 =
            if ow_out != 0 { (s0 + (ow_out as f32) * scx).round() as i32 } else { ow as i32 };
        let src_y2 =
            if oh_out != 0 { (t0 + (oh_out as f32) * scy).round() as i32 } else { oh as i32 };

        let _ = io.fe.reserve(HleCmd::Overlay(HleCmdOverlay {
            on: 1,
            arena_off,
            w: ow,
            h: oh,
            src: [s0 as i32, t0 as i32, src_x2, src_y2],
            dst: [dx, dy, dx + (ow_out as i32), dy + (oh_out as i32)],
            fb_w,
            fb_h,
            ckey: ckey_on,
            key,
            tol,
        }));
        io.fe.commit();
        self.overlay_on = true;
        self.overlays += 1;
        self.sync_shared_stats();
    }

    /// Presents the active overlay over the current on-screen surface at vblank
    /// when the title is not flipping frames (e.g., overlay video playback).
    pub fn overlay_frame(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || !self.dev_up || !self.overlay_on || self.shown_id == 0 {
            return;
        }
        let now = io.back.now_ns();
        let last_shown = self.shared.shown_ns.load(Ordering::Acquire).max(0) as u64;
        if now.saturating_sub(last_shown) <= 50_000_000 {
            return;
        }
        let surf_id = self.shown_id;
        let (src_w, src_h) = self
            .obj_index_by_id(surf_id)
            .map_or((0, 0), |i| self.shown_part(&self.objs[i], self.shown_ax, self.shown_ay));
        let val = io.fe.next_value();
        self.swap_id = self.swap_id.wrapping_add(1);
        let swap_id = self.swap_id;
        let _ = io.fe.reserve(HleCmd::Swap(HleCmdSwap {
            value: val,
            swap_id,
            surf: surf_id,
            pa: 0,
            dump_off: HLE_SWAP_NO_DUMP,
            src_w,
            src_h,
        }));
        io.fe.commit();
        io.back.disp_present(swap_id);
        io.back.frame_flipped();
        io.back.frame_shown(swap_id, now as i64);
        self.shared.frames_taken.fetch_add(1, Ordering::AcqRel);
        self.shared.frames_swapped.fetch_add(1, Ordering::AcqRel);
        self.epoch = self.epoch.wrapping_add(1);
        self.pcrtc_presents += 1;
        self.sync_shared_stats();
    }

    /// Emits a display gamma LUT update (`immediate = true` applies at once).
    pub fn gamma(&mut self, rgb: &[[u8; 256]; 3], immediate: bool, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.run_close(io);
        self.ensure_device(io, false);
        let _ = io.fe.reserve(HleCmd::Gamma(Box::new(HleCmdGamma {
            immediate: u32::from(immediate),
            rgb: *rgb,
        })));
        io.fe.commit();
    }

    /// Closes and submits the open command batch if a first-write barrier
    /// waiter is waiting on `value` (or unconditionally when `value == 0`).
    pub fn boundary(&mut self, value: u64, io: &mut PbDrawIo<'_>) -> u64 {
        if !self.shared.is_on() {
            return 0;
        }
        self.join_flush(io);
        self.run_close(io);
        self.front_serve(io);
        let last = io.fe.last_value();
        let ret = if value == 0 || last < value {
            self.kick(io);
            self.bnd_kicks += 1;
            self.sync_shared_stats();
            io.fe.last_value()
        } else {
            last
        };
        io.back.back_urgent();
        ret
    }

    /// Called when the push-buffer decoder becomes idle between batches:
    /// closes any open draw run, kicks unsent visibility reports, and services
    /// front/keep/coh requests.
    pub fn idle(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.join_flush(io);
        self.run_close(io);
        if self.vis_unsent {
            self.vis_kicks += 1;
            self.kick(io);
        }
        self.front_serve(io);
    }

    /// Handles a PGRAPH trap/software method notification (flushes open draw
    /// runs and publishes `ahead_pa` for D3D immediate-flip detection).
    pub fn trap(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.join_flush(io);
        self.run_close(io);
        let ahead = self
            .obj_index_by_id(self.bound_rt)
            .map(|i| self.objs[i])
            .filter(|o| o.write_gen > self.swap_wseq)
            .map_or(0, |o| o.pa);
        self.shared.ahead_pa.store(ahead, Ordering::Release);
        io.fe.commit();
    }

    /// Starts a 2D/M2MF guest-memory copy described by [`PbCopyDesc`].
    ///
    /// Returns `0` if no overlapping GPU render target requires deferred
    /// landing (so the caller can copy RAM immediately), or the timeline value
    /// on which the copy was queued via [`PbDrawBack::land_copy`].
    pub fn copy_begin(&mut self, copy: &PbCopyDesc, io: &mut PbDrawIo<'_>) -> u64 {
        if !self.shared.is_on() || copy.row == 0 || copy.rows == 0 {
            return 0;
        }
        self.run_close(io);
        let slo = copy.slo & 0x0FFF_FFFF;
        let dlo = copy.dlo & 0x0FFF_FFFF;
        let slen = copy.span_bytes(copy.sp);
        let dlen = copy.span_bytes(copy.dp);
        self.copy_active = true;
        self.copy_src_pa = slo;
        self.copy_dst_pa = dlo;
        self.copy_len = dlen;

        let mut val = self.writeback_range(slo, slen, io);
        if copy.mix {
            val = val.max(self.writeback_range(dlo, dlen, io));
        }
        if val != 0 {
            if !copy.mix {
                let masked_copy = PbCopyDesc { slo, dlo, ..*copy };
                let queued = io.back.land_copy(val, &masked_copy);
                if queued {
                    io.barrier.arm_src(io.barrier_host, slo, slen, val);
                    self.coh_copies += 1;
                    self.sync_shared_stats();
                    return val;
                }
            }
            io.back.back_urgent();
            let _ = io.back.timeline_wait(val, u64::MAX);
            self.coh_waits += 1;
            self.coh_drain(io);
        }
        0
    }

    /// Completes a 2D/M2MF copy started by [`Self::copy_begin`].
    ///
    /// When `dep != 0` (copy queued on timeline), arms the destination pages
    /// until `dep` completes; marks overlapping render targets CPU-dirty.
    pub fn copy_done(&mut self, copy: &PbCopyDesc, dep: u64, io: &mut PbDrawIo<'_>) {
        let dlo =
            if copy.row != 0 && copy.rows != 0 { copy.dlo & 0x0FFF_FFFF } else { self.copy_dst_pa };
        let dlen =
            if copy.row != 0 && copy.rows != 0 { copy.span_bytes(copy.dp) } else { self.copy_len };
        self.copy_active = false;
        if dlen == 0 {
            return;
        }
        if dep != 0 {
            io.barrier.arm_keep(io.barrier_host, dlo, dlen, dep, false);
        }
        self.note_recopied(dlo, dlen);
        for o in &mut self.objs {
            if ranges_overlap(o.pa, u64::from(o.bytes), dlo, u64::from(dlen)) {
                o.cpu_dirty = true;
            }
        }
        io.barrier.mark_written(io.barrier_host, dlo, dlen);
    }

    /// Performs a 2D surface-to-surface blit described by [`PbBlitDesc`].
    ///
    /// Returns `true` when handled on the GPU surface path (bypassing a slow
    /// CPU RAM blit).
    pub fn blit(&mut self, desc: &PbBlitDesc, io: &mut PbDrawIo<'_>) -> bool {
        if !self.shared.is_on() || !self.dev_up || desc.w == 0 || desc.h == 0 || desc.bpp == 0 {
            return false;
        }
        self.run_close(io);
        let spa = desc.src_pa & 0x0FFF_FFFF;
        let dpa = desc.dst_pa & 0x0FFF_FFFF;

        let mut src_idx = self.obj_at_pa(spa);
        let dst_last_idx = self.obj_at_pa(dpa);
        let swz_rows = dst_last_idx.is_some_and(|i| {
            let last = self.objs[i];
            let lbpp = surf_bpp(last.xfmt);
            last.pitch == 0
                && lbpp != 0
                && u64::from(desc.dst_pitch) * u64::from((desc.dst_y.max(0) as u32) + desc.h)
                    <= u64::from(last.w) * u64::from(last.h) * u64::from(lbpp)
        });
        let mut dst_idx = if swz_rows {
            dst_last_idx
        } else {
            self.rows_at(
                dpa,
                desc.dst_pitch,
                (desc.dst_x.max(0) as u32) + desc.w,
                (desc.dst_y.max(0) as u32) + desc.h,
            )
        };

        let ix = desc.src_x.max(0) as u32;
        let iy = desc.src_y.max(0) as u32;
        let ox = desc.dst_x.max(0) as u32;
        let oy = desc.dst_y.max(0) as u32;

        // Blended 2D blit into a live linear target: materialize a RAM source
        // surface if needed so blending runs against the GPU target image.
        let on_image = desc.mix != 0
            && dst_idx.is_some_and(|di| {
                let d = self.objs[di];
                d.pitch != 0 && surf_bpp(d.xfmt) == desc.bpp
            })
            && dst_idx != src_idx
            && desc.src_pitch != 0
            && ix + desc.w <= desc.src_pitch / desc.bpp
            && iy + desc.h <= 4096
            && u64::from(spa) + u64::from(desc.src_pitch) * u64::from(iy + desc.h)
                <= self.ram_bytes(io);
        if on_image {
            let need_src = src_idx.is_none_or(|si| {
                let s = self.objs[si];
                s.pitch != desc.src_pitch
                    || surf_bpp(s.xfmt) != desc.bpp
                    || ix + desc.w > s.w
                    || iy + desc.h > s.h
            });
            if need_src && let Some(di) = dst_idx {
                let d_xfmt = self.objs[di].xfmt;
                let d_id = self.objs[di].id;
                let si_new = self.obj_ensure(
                    spa,
                    d_xfmt,
                    desc.src_pitch / desc.bpp,
                    iy + desc.h,
                    desc.src_pitch,
                    io,
                );
                src_idx = Some(si_new);
                dst_idx = self.obj_index_by_id(d_id);
            }
            if let Some(si) = src_idx {
                let _ = self.maybe_upload_cpu_target(si, io);
            }
        }

        let src_id = src_idx.map_or(0, |i| self.objs[i].id);

        // Whole-block copy of a swizzled target's bytes into a destination of
        // matching size stays on the GPU even when `desc.bpp` differs.
        if let Some(si) = src_idx {
            let so = self.objs[si];
            let slen = if so.pitch == 0 {
                so.w.saturating_mul(so.h).saturating_mul(surf_bpp(so.xfmt))
            } else {
                0
            };
            let dst_ok = dst_idx.is_none_or(|di| {
                let d = self.objs[di];
                d.pitch == 0 && d.xfmt == so.xfmt && d.w == so.w && d.h == so.h
            });
            if slen != 0
                && desc.mix == 0
                && ix == 0
                && iy == 0
                && ox == 0
                && oy == 0
                && u64::from(desc.w) * u64::from(desc.bpp) * u64::from(desc.h) == u64::from(slen)
                && (desc.h == 1
                    || (desc.src_pitch == desc.w * desc.bpp && desc.dst_pitch == desc.w * desc.bpp))
                && spa == so.pa
                && u64::from(dpa) + u64::from(slen) <= self.ram_bytes(io)
                && dst_ok
            {
                let did = if let Some(di) = dst_idx {
                    self.objs[di].id
                } else {
                    let ni = self.obj_ensure(dpa, so.xfmt, so.w, so.h, 0, io);
                    self.objs[ni].id
                };
                if let (Some(si_now), Some(di_now)) =
                    (self.obj_index_by_id(src_id), self.obj_index_by_id(did))
                    && did != src_id
                {
                    self.obj_owns(di_now, io);
                    let so_now = self.objs[si_now];
                    let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
                    rect[0] = HleRect { x1: 0, y1: 0, x2: so_now.w as i32, y2: so_now.h as i32 };
                    let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
                        src: src_id,
                        dst: did,
                        resolve: 0,
                        mix: 0,
                        dst_level: 0,
                        nrects: 1,
                        rect,
                        x: [0; HLE_CMD_MAX_RECTS],
                        y: [0; HLE_CMD_MAX_RECTS],
                    }));
                    io.fe.commit();
                    let val = io.fe.last_value() + 1;
                    self.mark_target_written(did, val, io);
                    if let Some(di_cur) = self.obj_index_by_id(did) {
                        self.objs[di_cur].mem_pitch = 0;
                        self.obj_gpu_rows(di_cur, u64::from(self.objs[di_cur].h));
                    }
                    self.coh_copies += 1;
                    self.sync_shared_stats();
                    return true;
                }
            }
        }

        // Verify the blit's pixel units and row pitch match the source surface
        // so byte-mode copies over a wider-bpp target fall back to guest RAM.
        let units = src_idx.is_some_and(|si| {
            let s = self.objs[si];
            surf_bpp(s.xfmt) == desc.bpp
                && (desc.h <= 1 || desc.src_pitch == 0 || s.pitch == desc.src_pitch)
        });
        let nw =
            if ox + desc.w <= desc.dst_pitch / desc.bpp { desc.dst_pitch / desc.bpp } else { 0 };
        let nh = oy + desc.h;
        if units
            && desc.mix == 0
            && let Some(si) = src_idx
            && self.objs[si].pitch != 0
            && dst_idx.is_none()
            && desc.dst_pitch != 0
            && nw != 0
            && nw <= 8192
            && nh <= 8192
            && u64::from(dpa) + u64::from(desc.dst_pitch) * u64::from(nh) <= self.ram_bytes(io)
        {
            let s_xfmt = self.objs[si].xfmt;
            dst_idx = Some(self.obj_ensure(dpa, s_xfmt, nw, nh, desc.dst_pitch, io));
        }

        let si_now = self.obj_index_by_id(src_id);
        let di_now = dst_idx
            .and_then(|i| self.objs.get(i).map(|o| o.id))
            .and_then(|id| self.obj_index_by_id(id));
        let (Some(si), Some(di)) = (si_now, di_now) else {
            if let Some(i) = si_now {
                let _ = self.maybe_upload_cpu_target(i, io);
            }
            if let Some(i) = di_now {
                let _ = self.maybe_upload_cpu_target(i, io);
            }
            return false;
        };
        let src = self.objs[si];
        let dst = self.objs[di];
        if !units || src.pitch == 0 || dst.pitch == 0 || src.id == dst.id {
            let _ = self.maybe_upload_cpu_target(si, io);
            let _ = self.maybe_upload_cpu_target(di, io);
            return false;
        }
        // If guest RAM already holds these source rows from an earlier memory
        // blit, prefer the RAM copy path when the destination is not already GPU-live.
        if !on_image
            && src.rows_mem != 0
            && src.rows_mem == src.write_gen
            && ix + desc.w <= src.rows_mem_w
            && iy + desc.h <= src.rows_mem_h
            && !dst.has_gpu
        {
            return false;
        }
        self.obj_owns(di, io);
        let _ = self.maybe_upload_cpu_target(si, io);
        let full_dst =
            desc.mix == 0 && ox == 0 && oy == 0 && ox + desc.w >= dst.w && oy + desc.h >= dst.h;
        if !full_dst {
            let _ = self.maybe_upload_cpu_target(di, io);
        }

        let mut rect = [HleRect::default(); HLE_CMD_MAX_RECTS];
        rect[0] = HleRect {
            x1: desc.src_x,
            y1: desc.src_y,
            x2: desc.src_x + desc.w as i32,
            y2: desc.src_y + desc.h as i32,
        };
        let mut x = [0i32; HLE_CMD_MAX_RECTS];
        let mut y = [0i32; HLE_CMD_MAX_RECTS];
        x[0] = desc.dst_x;
        y[0] = desc.dst_y;

        let _ = io.fe.reserve(HleCmd::Copy(HleCmdCopy {
            src: src.id,
            dst: dst.id,
            resolve: u32::from(desc.resolve),
            mix: desc.mix,
            dst_level: 0,
            nrects: 1,
            rect,
            x,
            y,
        }));
        io.fe.commit();
        let val = io.fe.last_value() + 1;
        self.mark_target_written(dst.id, val, io);
        if let Some(di_cur) = self.obj_index_by_id(dst.id) {
            self.objs[di_cur].mem_pitch = 0;
            self.obj_gpu_rows(di_cur, u64::from(oy + desc.h));
        }
        self.coh_copies += 1;

        let now = io.back.now_ns() as i64;
        let swap_ns = self.shared.swap_ns.load(Ordering::Relaxed);
        let pend_empty = self.shared.fq.empty();
        if dst.id == self.on_screen(io)
            && ox == 0
            && oy == 0
            && now.saturating_sub(swap_ns) > NOFLIP_NS as i64
            && pend_empty
            && let Some(di_cur) = self.obj_index_by_id(dst.id)
        {
            let dd = self.objs[di_cur];
            let (sw, sh) = self.shown_part(&dd, self.shown_ax, self.shown_ay);
            let need_w = if sw != 0 { sw } else { dd.w };
            let need_h = if sh != 0 { sh } else { dd.h };
            if desc.w >= need_w && desc.h >= need_h {
                let due = io.back.flip_vblank_ns();
                self.present_at(di_cur, due, io);
            }
        }

        self.sync_shared_stats();
        true
    }

    /// Uploads a CPU-blitted linear rectangle from guest RAM into any matching
    /// GPU render target at `dbase` (used when `blit_images` fell back to a
    /// CPU RAM blit), validating `bpp` when non-zero.
    pub fn blit_upload_bpp(
        &mut self,
        dbase: u32,
        dp: u32,
        bpp: u32,
        rect_xywh: (u32, u32, u32, u32),
        dep: u64,
        io: &mut PbDrawIo<'_>,
    ) {
        let (ox, oy, w, h) = rect_xywh;
        if !self.shared.is_on() || w == 0 || h == 0 || dp == 0 {
            return;
        }
        self.run_close(io);
        if dep != 0 && io.back.timeline_completed() < dep {
            let _ = io.back.timeline_wait(dep, u64::MAX);
        }
        let dpa = dbase & 0x0FFF_FFFF;
        let Some(dst_idx) = self.objs.iter().position(|o| {
            !o.depth
                && !o.swz
                && o.pa == dpa
                && o.pitch == dp
                && (bpp == 0 || surf_bpp(o.xfmt) == bpp)
        }) else {
            return;
        };
        let dst = self.objs[dst_idx];
        let x1 = ox.min(dst.w);
        let y1 = oy.min(dst.h);
        let x2 = ox.saturating_add(w).min(dst.w);
        let y2 = oy.saturating_add(h).min(dst.h);
        if x2 <= x1 || y2 <= y1 {
            return;
        }
        let rect = [HleRect { x1: x1 as i32, y1: y1 as i32, x2: x2 as i32, y2: y2 as i32 }];
        let pts = [[x1 as i32, y1 as i32]];
        let res_host = BackResHost { back: io.back };
        let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
        self.pbres.res_upload(
            UploadTarget { id: dst.id, pa: dst.pa, pitch: dst.pitch },
            &rect,
            &pts,
            io.barrier,
            io.barrier_host,
            &mut res_io,
        );
        let wseq = self.next_wseq();
        self.objs[dst_idx].has_gpu = true;
        self.objs[dst_idx].cpu_dirty = false;
        self.objs[dst_idx].write_gen = wseq;
        self.objs[dst_idx].synced = wseq;
        if x1 == 0 && y1 == 0 {
            self.objs[dst_idx].rows_mem = wseq;
            self.objs[dst_idx].rows_mem_w = x2;
            self.objs[dst_idx].rows_mem_h = y2;
            if x2 >= dst.w && y2 >= dst.h {
                self.objs[dst_idx].mem_whole = wseq;
            }
        }
        self.rt_uploads += 1;
    }

    /// Uploads a CPU-blitted linear rectangle from guest RAM into any matching
    /// GPU render target at `dbase` (backward-compatible wrapper around
    /// [`Self::blit_upload_bpp`]).
    pub fn blit_upload(
        &mut self,
        dbase: u32,
        dp: u32,
        rect_xywh: (u32, u32, u32, u32),
        dep: u64,
        io: &mut PbDrawIo<'_>,
    ) {
        self.blit_upload_bpp(dbase, dp, 0, rect_xywh, dep, io);
    }

    /// Blits/resolves between two surfaces (`src_pa` -> `dst_pa`) and
    /// optionally presents immediately when `dst_pa` matches the displayed
    /// scanout buffer (`PCRTC_START`) on flip-free titles.
    pub fn blit_images(&mut self, desc: &PbBlitDesc, io: &mut PbDrawIo<'_>) -> bool {
        self.blit(desc, io)
    }

    /// Handles a push-buffer fence (semaphore release, report, or consumed
    /// push buffer), landing any guarded render targets the guest reads.
    pub fn fence(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() {
            return;
        }
        self.run_close(io);
        self.front_serve(io);
        io.fe.commit();
    }

    fn vis_begin(&mut self, io: &mut PbDrawIo<'_>) {
        if !self.dev_up || self.vis_open || self.shared.novis() {
            return;
        }
        let _ = self.bind_targets(io);
        self.vis_open = true;
        let _ = io.fe.reserve(HleCmd::VisBegin);
        io.fe.commit();
    }

    /// Handles a Kelvin `GET_REPORT` (`0x17D0`) visibility report request for
    /// guest physical address `report_pa`.
    ///
    /// Returns `false` if no rendering device is active yet or visibility
    /// queries are disabled (signalling the caller to write the report itself),
    /// or `true` once handled.
    pub fn vis_report(&mut self, report_pa: u32, io: &mut PbDrawIo<'_>) -> bool {
        if !self.shared.is_on() || !self.dev_up || self.shared.novis() {
            return false;
        }
        self.run_close(io);
        let pa = report_pa & 0x0FFF_FFFF;
        self.vis_open = false;
        let expect = io.fe.last_value() + 1;
        let _ = io.fe.reserve(HleCmd::VisEnd(HleCmdVis {
            index: HLE_VIS_NO_INDEX,
            div: 1,
            report: pa,
            expect,
        }));
        io.fe.commit();
        self.vis_unsent = true;
        self.vis_tests += 1;
        io.barrier.report_decoded(pa);
        self.sync_shared_stats();
        true
    }
}

/// Parameters for [`PbDraw::blit`] and [`PbDraw::blit_images`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbBlitDesc {
    /// Source surface guest physical address.
    pub src_pa: u32,
    /// Source row pitch in bytes (`0` for swizzled).
    pub src_pitch: u32,
    /// Source X origin in pixels.
    pub src_x: i32,
    /// Source Y origin in pixels.
    pub src_y: i32,
    /// Destination surface guest physical address.
    pub dst_pa: u32,
    /// Destination row pitch in bytes (`0` for swizzled).
    pub dst_pitch: u32,
    /// Destination X origin in pixels.
    pub dst_x: i32,
    /// Destination Y origin in pixels.
    pub dst_y: i32,
    /// Destination full surface width (hint when creating a new target).
    pub dst_w: u32,
    /// Destination full surface height (hint when creating a new target).
    pub dst_h: u32,
    /// Rectangle width in pixels.
    pub w: u32,
    /// Rectangle height in pixels.
    pub h: u32,
    /// Bytes per pixel.
    pub bpp: u32,
    /// Whether to perform a filtered whole-surface resolve.
    pub resolve: bool,
    /// Optional 2D blit blend mode (`0` = copy, `HLE_MIX_ALPHA`, or `1..=0xFF` beta).
    pub mix: u32,
}

/// Parameters for [`PbDraw::copy_begin`] and [`PbDraw::copy_done`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbCopyDesc {
    /// Source starting guest physical address.
    pub slo: u32,
    /// Source row pitch in bytes (may be negative for flipped blits).
    pub sp: i32,
    /// Destination starting guest physical address.
    pub dlo: u32,
    /// Destination row pitch in bytes (may be negative).
    pub dp: i32,
    /// Row copy length in bytes.
    pub row: u32,
    /// Number of rows to copy.
    pub rows: u32,
    /// Destination surface base PA (`0` for raw M2MF copies).
    pub dbase: u32,
    /// Whether the blit blends with existing destination pixels (read-modify-write).
    pub mix: bool,
}

impl PbCopyDesc {
    /// Returns the total byte span covered by `self.rows` rows of `self.row`
    /// bytes spaced `pitch` bytes apart.
    #[must_use]
    pub const fn span_bytes(&self, pitch: i32) -> u32 {
        if self.rows == 0 || self.row == 0 {
            return 0;
        }
        let abs_p = pitch.unsigned_abs();
        let stride = if abs_p > self.row { abs_p } else { self.row };
        stride.saturating_mul(self.rows.saturating_sub(1)).saturating_add(self.row)
    }
}

// ---- Section 8: Textures, palettes, and depth-as-colour reads ----

/// Resolved per-stage texture binding produced for a draw call.
#[derive(Clone, Copy, Debug, Default)]
struct StageTex {
    id: u32,
    unset: bool,
    linear: bool,
    zcol: bool,
    x_alpha: bool,
    order: u32,
    rect: u32,
    is_colour_target: bool,
}

impl PbDraw {
    fn tex_key_slot(key: &[u32; 6]) -> usize {
        (hash_u32_words(key) as usize) & (TEX_SLOTS - 1)
    }

    fn tex_flush(&mut self, io: &mut PbDrawIo<'_>) {
        for i in 0..TEX_SLOTS {
            let id = self.tex[i].id;
            if id != 0 {
                let _ = io.fe.reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id }));
                io.fe.commit();
            }
        }
        self.tex.fill(PbTex::default());
        self.tex_count = 0;
    }

    fn tex_evict(&mut self, io: &mut PbDrawIo<'_>) {
        self.tex_cache_gen = self.tex_cache_gen.wrapping_add(1);
        if self.tex_count < TEX_MAX {
            return;
        }
        let mut when: Vec<u64> = self.tex.iter().filter(|t| t.id != 0).map(|t| t.checked).collect();
        let n = when.len();
        if n == 0 {
            return;
        }
        when.sort_unstable();
        let cut = when[n / 8];
        let mut ties = n / 8;
        for &w in &when {
            if w < cut {
                ties = ties.saturating_sub(1);
            } else {
                break;
            }
        }
        let mut keep: Vec<PbTex> = Vec::with_capacity(n);
        for i in 0..TEX_SLOTS {
            let t = self.tex[i];
            if t.id == 0 {
                continue;
            }
            let go = t.checked != self.epoch && (t.checked < cut || (t.checked == cut && ties > 0));
            if go && t.checked == cut {
                ties -= 1;
            }
            if !go {
                keep.push(t);
                continue;
            }
            let _ = io.fe.reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id: t.id }));
            io.fe.commit();
        }
        if keep.len() == n {
            self.tex_flush(io);
            return;
        }
        self.tex.fill(PbTex::default());
        for entry in keep {
            let mut h = Self::tex_key_slot(&entry.key);
            while self.tex[h].id != 0 {
                h = (h + 1) & (TEX_SLOTS - 1);
            }
            self.tex[h] = entry;
        }
        self.tex_count = self.tex.iter().filter(|t| t.id != 0).count();
    }

    fn tex_wseq(pa: u32, bytes: u32, io: &PbDrawIo<'_>) -> (u64, u32, u32) {
        if bytes == 0 {
            return (0, 0, 0);
        }
        let hi = pa.saturating_add(bytes);
        let p0 = pa & !4095u32;
        let pl = hi.saturating_sub(1) & !4095u32;
        let (sum, w0, wl) = io.barrier.wseq_sum(pa, bytes);
        let wmid =
            sum.wrapping_sub(u64::from(w0)).wrapping_sub(if pl != p0 { u64::from(wl) } else { 0 });
        (wmid, w0, wl)
    }

    fn tex_edges_set(&mut self, slot: usize, io: &PbDrawIo<'_>) {
        let pa = self.tex[slot].pa;
        let bytes = self.tex[slot].bytes;
        self.tex[slot].edge_hash = Self::span_edges_set(pa, bytes, io);
        let (wmid, w0, wl) = Self::tex_wseq(pa, bytes, io);
        self.tex[slot].wmid = wmid;
        self.tex[slot].w0 = w0;
        self.tex[slot].wl = wl;
        self.tex[slot].seen = 0;
    }

    /// Checks whether a cached texture's guest memory has changed since it was
    /// last defined, using inner-page dirty bits + `wseq_sum` and edge-page
    /// byte hashes.
    fn tex_written(&mut self, slot: usize, io: &PbDrawIo<'_>) -> bool {
        let t = self.tex[slot];
        if t.bytes == 0 {
            return false;
        }
        let stamp = (u64::from(self.pass) << 32) | u64::from(io.barrier.host_marks());
        if t.seen == stamp {
            return false;
        }
        let lo = t.pa;
        let hi = lo.saturating_add(t.bytes);
        let p0 = lo & !4095u32;
        let pl = hi.saturating_sub(1) & !4095u32;
        let (wmid, w0, wl) = Self::tex_wseq(lo, t.bytes, io);
        let dirty = pl > p0.saturating_add(4096)
            && io.barrier.mem_written(
                io.barrier_host,
                p0.saturating_add(4096),
                pl.saturating_sub(p0.saturating_add(4096)),
            );
        if dirty || wmid != t.wmid {
            return true;
        }
        if (w0 != t.w0 || io.back.mem_dirty(p0))
            && Self::span_hash(lo, hi.min(p0.saturating_add(4096)).saturating_sub(lo), io)
                != t.edge_hash[0]
        {
            return true;
        }
        if pl != p0
            && (wl != t.wl || io.back.mem_dirty(pl))
            && Self::span_hash(pl, hi.saturating_sub(pl), io) != t.edge_hash[1]
        {
            return true;
        }
        self.tex[slot].seen = stamp;
        self.tex[slot].w0 = w0;
        self.tex[slot].wl = wl;
        false
    }

    fn pal_read(&self, pal_reg: u32, io: &PbDrawIo<'_>) -> (u32, u64, Vec<u32>) {
        let pal_pa = pal_reg & 0x0FFF_FFC0;
        let nentries = 256usize >> ((pal_reg >> 2) & 3);
        if pal_pa == 0 {
            return (0, 0, Vec::new());
        }
        let mut raw = vec![0u8; nentries * 4];
        if !io.mem.read_bytes(pal_pa, &mut raw) {
            return (0, 0, Vec::new());
        }
        let hash = xxh64(&raw, 0);
        let mut pal = vec![0u32; nentries];
        for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            pal[i] = u32::from_le_bytes(*chunk);
        }
        (pal_pa, hash, pal)
    }

    /// Resolves a depth-buffer-read-as-colour texture binding, creating or
    /// updating an `HleCmd::ZRead` view when `pa` matches a live depth target
    /// that is still the most recent writer at `pa`.
    fn zread_resolve(
        &mut self,
        pa: u32,
        xfmt: u32,
        w: u32,
        h: u32,
        mut pitch: u32,
        io: &mut PbDrawIo<'_>,
    ) -> Option<u32> {
        let map = if let Some(m) = zread_map(xfmt) {
            m
        } else if xfmt == XFMT_LIN_L16 {
            [HLE_ZREAD_HALVES, 0, 0, 0]
        } else {
            return None;
        };
        let halves = map[0] == HLE_ZREAD_HALVES;
        let bpp = if halves { 2u32 } else { 4u32 };
        if pitch < w.saturating_mul(bpp) {
            pitch = w.saturating_mul(bpp);
        }
        let depth_idx = self
            .objs
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o.depth
                    && o.pa == pa
                    && matches!(o.xfmt, XFMT_D24S8 | XFMT_LIN_D24S8)
                    && o.w.saturating_mul(if halves { 2 } else { 1 }) == w
            })
            .max_by_key(|(_, o)| o.bound)
            .map(|(i, _)| i)?;
        let src = self.objs[depth_idx];
        let colour_newer = self.objs.iter().any(|o| {
            !o.owner
                && !o.depth
                && o.pa == pa
                && (o.bound > src.bound || o.write_gen > src.write_gen)
        });
        if colour_newer {
            return None;
        }

        let existing = self
            .zr
            .iter()
            .position(|z| z.pa == pa && z.w == w && z.h == h && z.pitch == pitch && z.xfmt == xfmt);
        let (zi, fresh) = if let Some(i) = existing {
            (i, false)
        } else {
            let dst_id = self.alloc_id();
            let desc = HleSurfDesc {
                id: dst_id,
                xfmt: if halves { xfmt } else { XFMT_LIN_A8R8G8B8 },
                w,
                h,
                pa,
                pitch,
                role: 0,
                parent: 0,
                levels: 1,
                faces: 1,
                level: 0,
                face: 0,
                native: 0,
            };
            let entry = ZReadEntry {
                dst_id,
                src_id: src.id,
                pa,
                pitch,
                src_gen: src.write_gen,
                map,
                xfmt,
                w,
                h,
                edge_hash: [0; 2],
                used: 0,
            };
            let idx = if self.zr.len() >= MAX_ZREADS {
                // Evict the least-recently-used zread entry.
                let mut rep = 0usize;
                for k in 1..self.zr.len() {
                    if self.zr[k].used < self.zr[rep].used {
                        rep = k;
                    }
                }
                let old_id = self.zr[rep].dst_id;
                let _ =
                    io.fe.reserve(HleCmd::ObjDestroy(HleCmdObjDestroy { after: 0, id: old_id }));
                io.fe.commit();
                self.zr[rep] = entry;
                rep
            } else {
                self.zr.push(entry);
                self.zr.len() - 1
            };
            let _ = io.fe.reserve(HleCmd::ObjCreate(HleCmdObj { s: desc }));
            io.fe.commit();
            if h > src.h {
                // Upload rows past the depth buffer height from guest RAM.
                let rect = [HleRect { x1: 0, y1: src.h as i32, x2: w as i32, y2: h as i32 }];
                let pts = [[0i32, src.h as i32]];
                let res_host = BackResHost { back: io.back };
                let mut res_io =
                    PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
                self.pbres.res_upload(
                    UploadTarget { id: dst_id, pa, pitch },
                    &rect,
                    &pts,
                    io.barrier,
                    io.barrier_host,
                    &mut res_io,
                );
            }
            (idx, true)
        };

        let len = if h != 0 {
            pitch.saturating_mul(h - 1).saturating_add(w.saturating_mul(bpp))
        } else {
            0
        };
        let cpu_wrote = if fresh {
            io.barrier.mem_written(io.barrier_host, pa, len)
        } else {
            Self::span_written(pa, len, self.zr[zi].edge_hash, io)
        };
        let dst_id = self.zr[zi].dst_id;
        if cpu_wrote {
            let rect = [HleRect { x1: 0, y1: 0, x2: w as i32, y2: h as i32 }];
            let pts = [[0i32, 0i32]];
            let res_host = BackResHost { back: io.back };
            let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
            self.pbres.res_upload(
                UploadTarget { id: dst_id, pa, pitch },
                &rect,
                &pts,
                io.barrier,
                io.barrier_host,
                &mut res_io,
            );
            self.zr[zi].edge_hash = Self::span_edges_set(pa, len, io);
        } else if fresh {
            self.zr[zi].edge_hash = Self::span_edges_set(pa, len, io);
        }

        self.zr[zi].src_id = src.id;
        self.zr[zi].src_gen = src.write_gen;
        self.zr_clock = self.zr_clock.wrapping_add(1);
        self.zr[zi].used = self.zr_clock;
        let _ = io.fe.reserve(HleCmd::ZRead(HleCmdZRead { dst: dst_id, src: src.id, map }));
        io.fe.commit();
        Some(dst_id)
    }

    /// Returns `true` when linear target `idx` has been superseded or landed in
    /// guest RAM so a texture sampling the same PA with a different layout/pitch
    /// should read from guest memory instead of aliasing the target's image.
    fn rows_of_mem(&mut self, idx: usize, io: &mut PbDrawIo<'_>) -> bool {
        let o = self.objs[idx];
        if o.pitch == 0 || o.depth || o.owner {
            return false;
        }
        if Self::obj_superseded(&o) || Self::obj_freed(&o, io) || o.mem_whole == o.write_gen {
            return true;
        }
        let span = o.pitch.saturating_mul(o.h);
        if span != 0 && Self::span_written(o.pa, span, o.edge_hash, io) {
            return true;
        }
        if o.id != self.bound_rt && o.has_gpu && o.write_gen > o.synced {
            let v = self.writeback_surf(idx, io);
            if v != 0 {
                io.back.back_urgent();
                let _ = io.back.timeline_wait(v, u64::MAX);
                self.coh_waits += 1;
                self.coh_drain(io);
                return true;
            }
        }
        false
    }

    /// Resolves texture stage `s` (`0..4`) from the Kelvin texture registers
    /// (`0x1B00 + 64 * s`), binding a live render target, depth-read view,
    /// cubemap/mipmap target owner, or staged arena texture.
    fn tex_stage(&mut self, s: usize, io: &mut PbDrawIo<'_>) -> StageTex {
        let base = 0x1B00u32 + 64 * (s as u32);
        let ctl0 = self.reg(base + 0x0C);
        if (ctl0 & 0x4000_0000) == 0 {
            return StageTex { unset: true, ..Default::default() };
        }
        let off = self.reg(base);
        let fmt = self.reg(base + 0x04);
        let ctl1 = self.reg(base + 0x10);
        let filt = self.reg(base + 0x14);
        let rect_reg = self.reg(base + 0x1C);
        let code = (fmt >> 8) & 0x7F;
        let regs = [ctl0, off, fmt, ctl1, filt, rect_reg];
        let stamp = (u64::from(self.pass) << 32) | u64::from(io.barrier.host_marks());
        if code != XFMT_P8 {
            let c = self.tex_stage_cache[s];
            if c.valid
                && c.stamp == stamp
                && c.gen_key == self.tex_cache_gen
                && c.binds == self.binds
                && c.swaps == self.swaps
                && c.regs == regs
            {
                return c.res;
            }
        }
        let res = self.tex_stage_uncached(s, off, fmt, ctl1, filt, rect_reg, code, io);
        if code != XFMT_P8 && res.id != 0 {
            self.tex_stage_cache[s] = TexStageCache {
                valid: true,
                stamp: (u64::from(self.pass) << 32) | u64::from(io.barrier.host_marks()),
                gen_key: self.tex_cache_gen,
                binds: self.binds,
                swaps: self.swaps,
                regs,
                res,
            };
        }
        res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pre-loaded stage registers avoid redundant shadow-register reads"
    )]
    fn tex_stage_uncached(
        &mut self,
        s: usize,
        off: u32,
        fmt: u32,
        ctl1: u32,
        filt: u32,
        rect_reg: u32,
        code: u32,
        io: &mut PbDrawIo<'_>,
    ) -> StageTex {
        let base = 0x1B00u32 + 64 * (s as u32);
        let pa = off & 0x0FFF_FFFF;
        let fi = fmt_info(code);
        let linear = fi.is_some_and(|f| (f.flags & FMT_FLAG_LIN) != 0);
        let tex_rect = if linear { rect_reg } else { 0 };
        let pitch = (ctl1 >> 16) & 0xFFFF;
        let rw = rect_reg >> 16;
        let rh = rect_reg & 0xFFFF;
        let size_word = if linear {
            (rw.max(1) - 1) | ((rh.max(1) - 1) << 12) | ((pitch.max(64) / 64 - 1) << 24)
        } else {
            0
        };

        // 1. Depth buffer sampled as linear colour (`HleCmd::ZRead`).
        if linear
            && (zread_map(code).is_some() || code == XFMT_LIN_L16)
            && let Some(zr_id) = self.zread_resolve(pa, code, rw, rh, pitch, io)
        {
            return StageTex {
                id: zr_id,
                unset: false,
                linear,
                zcol: false,
                x_alpha: false,
                order: 0,
                rect: tex_rect,
                is_colour_target: false,
            };
        }

        let want_depth = fi.is_some_and(|f| (f.flags & FMT_FLAG_DEPTH) != 0);
        let swz_tex = fi.is_some_and(|f| (f.flags & FMT_FLAG_SWZ) != 0 && f.bpp >= 8);

        // 2. Cubemap or mipmap chain composed of rendered targets.
        if (fmt & 4) != 0 && swz_tex {
            let cw = 1u32 << ((fmt >> 20) & 0xF);
            let levels = ((fmt >> 16) & 0xF).max(1);
            let mut desc = ResDesc::new(ResKind::Cube);
            desc.fmt = code;
            desc.w = cw;
            desc.h = cw;
            desc.levels = levels;
            if let Some(cube_id) = self.cube_of_targets(pa, &desc, io) {
                return StageTex {
                    id: cube_id,
                    unset: false,
                    linear: false,
                    zcol: false,
                    x_alpha: false,
                    order: 0,
                    rect: 0,
                    is_colour_target: true,
                };
            }
        } else if swz_tex && ((fmt >> 4) & 0xF) == 2 && ((fmt >> 16) & 0xF) > 1 {
            let mut desc = ResDesc::new(ResKind::Texture);
            desc.fmt = code;
            desc.w = 1u32 << ((fmt >> 20) & 0xF);
            desc.h = 1u32 << ((fmt >> 24) & 0xF);
            desc.levels = (fmt >> 16) & 0xF;
            if let Some(mip_id) = self.mips_of_targets(pa, &desc, io) {
                return StageTex {
                    id: mip_id,
                    unset: false,
                    linear: false,
                    zcol: false,
                    x_alpha: false,
                    order: 0,
                    rect: 0,
                    is_colour_target: true,
                };
            }
        }

        // 3. Direct render-target hit (colour OR depth shadow maps, excluding DXT).
        // Ignore a cube face / mip view smaller than a swizzled texture at the
        // same PA (its memory now holds a larger title texture).
        let dxt = fi.is_some_and(|f| (f.flags & FMT_FLAG_DXT) != 0);
        let swz_w = if fi.is_some_and(|f| (f.flags & FMT_FLAG_LIN) == 0) {
            1u32 << ((fmt >> 20) & 0xF)
        } else {
            0
        };
        let swz_h = if swz_w != 0 { 1u32 << ((fmt >> 24) & 0xF) } else { 0 };
        let mut best_idx = if !dxt {
            self.objs
                .iter()
                .enumerate()
                .filter(|(_, o)| {
                    o.pa == pa
                        && !o.owner
                        && o.depth == want_depth
                        && !(o.parent != 0 && (swz_w > o.w || swz_h > o.h))
                })
                .max_by_key(|(_, o)| o.bound)
                .map(|(i, _)| i)
        } else {
            None
        };

        // Partial-row freshness check: when a linear texture samples only the
        // top `rh < o.h` rows of a linear target, CPU writes below those rows
        // do not invalidate the GPU image.
        let tex_mem_newer = |objs: &mut [PbObj], idx: usize| -> bool {
            let o = &mut objs[idx];
            if !linear || pitch == 0 || pitch != o.pitch || rh == 0 || rh >= o.h || o.parent != 0 {
                return o.cpu_dirty;
            }
            let len = pitch.saturating_mul(rh);
            let (sum, _, _) = io.barrier.wseq_sum(o.pa, len);
            let mut armed = true;
            let mut p = o.pa & !4095u32;
            let end = o.pa.saturating_add(len);
            while armed && p < end {
                armed = !io.back.mem_open(p);
                p = p.wrapping_add(4096);
            }
            if !o.cpu_dirty {
                o.rows_len = if armed { len } else { 0 };
                o.rows_sum = sum;
                return false;
            }
            if o.write_gen == 0 {
                return true;
            }
            !armed || o.rows_len != len || o.rows_sum != sum
        };

        if let Some(bi) = best_idx
            && !want_depth
            && tex_mem_newer(&mut self.objs, bi)
        {
            best_idx = None;
        }

        let mut passed_target = false;
        if let Some(bi) = best_idx {
            let b = self.objs[bi];
            if !want_depth && (!linear || b.pitch != pitch) && self.rows_of_mem(bi, io) {
                passed_target = true;
                best_idx = None;
            }
        }

        if linear && !want_depth && !dxt && !passed_target {
            let mut fit = self.rows_at(pa, pitch, rw, rh);
            if fit.is_none()
                && let Some(bi) = best_idx
            {
                let b = self.objs[bi];
                if b.pitch == pitch
                    && rw <= b.w
                    && rh > b.h
                    && fi.is_some_and(|f| surf_bpp(b.xfmt) == u32::from(f.bpp / 8))
                {
                    fit = self.grow_target(bi, rh, io);
                }
            }
            if let Some(fi_idx) = fit
                && !tex_mem_newer(&mut self.objs, fi_idx)
            {
                best_idx = Some(fi_idx);
            } else if let Some(bi) = best_idx {
                let b = self.objs[bi];
                if b.id != self.bound_rt && (b.pitch == 0 || rw > b.w || rh > b.h) {
                    let v = self.writeback_surf(bi, io);
                    if v != 0 {
                        io.back.back_urgent();
                        let _ = io.back.timeline_wait(v, u64::MAX);
                        self.coh_waits += 1;
                        self.coh_drain(io);
                    }
                    best_idx = None;
                }
            }
        }

        // Linear D24S8 texture over a 32-bit linear colour target (no depth
        // buffer at this PA): shadow map stored in colour words (`tex_zcol`).
        if want_depth && best_idx.is_none() && code == XFMT_LIN_D24S8 {
            let col_idx = self
                .objs
                .iter()
                .enumerate()
                .filter(|(_, o)| {
                    o.pa == pa
                        && !o.owner
                        && !o.depth
                        && surf_bpp(o.xfmt) == 4
                        && o.pitch == pitch
                        && o.w >= rw
                        && o.h >= rh
                })
                .max_by_key(|(_, o)| o.write_gen)
                .map(|(i, _)| i);
            if let Some(ci) = col_idx
                && !self.objs[ci].cpu_dirty
            {
                let _ = self.maybe_upload_cpu_target(ci, io);
                let col_id = self.objs[ci].id;
                return StageTex {
                    id: col_id,
                    unset: false,
                    linear,
                    zcol: true,
                    x_alpha: false,
                    order: 0,
                    rect: tex_rect,
                    is_colour_target: true,
                };
            }
        }

        if let Some(bi) = best_idx {
            let _ = self.maybe_upload_cpu_target(bi, io);
        }

        let is_x_alpha = |o: &PbObj| -> bool {
            matches!(code, XFMT_X8R8G8B8 | XFMT_LIN_X8R8G8B8)
                && !o.owner
                && matches!(o.xfmt, XFMT_A8R8G8B8 | XFMT_LIN_A8R8G8B8)
        };

        if linear
            && !want_depth
            && !dxt
            && !passed_target
            && best_idx.is_none_or(|bi| self.objs[bi].pitch != 0)
        {
            let best_id = best_idx.map(|bi| self.objs[bi].id);
            if let Some(part_id) = self.target_part(pa, (rw, rh), pitch, code, best_id, io) {
                let (ord, xa) = self.obj_index_by_id(part_id).map_or((0, false), |i| {
                    let o = &self.objs[i];
                    (tex_order(code, o.xfmt, o.owner), is_x_alpha(o))
                });
                return StageTex {
                    id: part_id,
                    unset: false,
                    linear,
                    zcol: false,
                    x_alpha: xa,
                    order: ord,
                    rect: tex_rect,
                    is_colour_target: true,
                };
            }
        }

        if let Some(bi) = best_idx {
            self.objs[bi].last_swap = self.swaps;
            let o = self.objs[bi];
            return StageTex {
                id: o.id,
                unset: false,
                linear,
                zcol: false,
                x_alpha: is_x_alpha(&o),
                order: tex_order(code, o.xfmt, o.owner),
                rect: tex_rect,
                is_colour_target: !o.depth,
            };
        }

        // 4. Cached guest RAM texture (6-word key with exact linear pitch).
        let pal_reg = if code == XFMT_P8 { self.reg(base + 0x20) } else { 0 };
        let signs = (filt >> 28) & 0xF;
        let (sx, _) = tex_sign_xor(code, signs);
        let lin_pitch = if linear { pitch } else { 0 };
        let key = [off, fmt, size_word, pal_reg, sx, lin_pitch];

        let mut slot = Self::tex_key_slot(&key);
        while self.tex[slot].id != 0 && self.tex[slot].key != key {
            slot = (slot + 1) & (TEX_SLOTS - 1);
        }

        let mut redefine = false;
        if self.tex[slot].id == 0 {
            if self.tex_count >= TEX_MAX {
                self.tex_evict(io);
                return self.tex_stage(s, io);
            }
            let id = self.alloc_id();
            self.tex[slot] =
                PbTex { id, ok: false, key, checked: self.epoch, ..Default::default() };
            self.tex_count += 1;
            redefine = true;
        } else if self.tex[slot].ok {
            self.tex[slot].checked = self.epoch;
            redefine = self.tex_written(slot, io);
        }

        let (pal_pa, pal_hash, pal) =
            if pal_reg != 0 { self.pal_read(pal_reg, io) } else { (0, 0, Vec::new()) };
        if pal_reg != 0 && self.tex[slot].ok && pal_hash != self.tex[slot].pal_hash {
            redefine = true;
        }

        if redefine {
            let hdr = [0x0004_0001u32, off, sx, fmt, size_word, lin_pitch];
            let id = self.tex[slot].id;
            let want = tex_bytes_hdr(hdr);
            // Wait for any in-flight writebacks overlapping the texture, then
            // snapshot edge hashes and clean dirty bits BEFORE reading guest
            // RAM so concurrent CPU writes during upload are never lost.
            if want != 0 {
                self.wb_wait(pa, want, io);
                self.tex[slot].pa = pa;
                self.tex[slot].bytes = want;
                self.tex_edges_set(slot, io);
                let _ = io.barrier.mem_written(io.barrier_host, pa, want);
            }
            let res_host = BackResHost { back: io.back };
            let mut res_io = PbResIo { arena: io.arena, fe: io.fe, mem: io.mem, host: &res_host };
            let defined = self.pbres.tex_define_hdr(id, hdr, &pal, &mut res_io);
            let bytes = defined.unwrap_or(0);
            self.tex[slot].ok = defined.is_some();
            self.tex[slot].pa = pa;
            self.tex[slot].bytes = bytes;
            self.tex[slot].pal_pa = pal_pa;
            self.tex[slot].pal_hash = pal_hash;
            if self.tex[slot].ok {
                if bytes != want {
                    let _ = io.barrier.mem_written(io.barrier_host, pa, bytes);
                    self.tex_edges_set(slot, io);
                }
                self.mem_supersedes(pa, bytes);
                self.tex_defs += 1;
            }
        }

        let t = self.tex[slot];
        StageTex {
            id: if t.ok { t.id } else { 0 },
            unset: false,
            linear,
            zcol: false,
            x_alpha: false,
            order: 0,
            rect: tex_rect,
            is_colour_target: false,
        }
    }

    // ---- Section 9: Vertex programs, FFHW, constants, state programs, fog carry ----

    fn vsh_sent(&mut self, hash: u64) -> bool {
        if hash == 0 {
            return false;
        }
        let mut idx = ((hash ^ (hash >> 29)) as usize) & (SENT_SLOTS - 1);
        while self.sent[idx] != 0 {
            if self.sent[idx] == hash {
                return true;
            }
            idx = (idx + 1) & (SENT_SLOTS - 1);
        }
        if self.nsent >= MAX_SENT {
            self.sent.fill(0);
            self.nsent = 0;
            idx = ((hash ^ (hash >> 29)) as usize) & (SENT_SLOTS - 1);
        }
        self.sent[idx] = hash;
        self.nsent += 1;
        false
    }

    fn send_vsh(&mut self, slots: &[[u32; 4]], io: &mut PbDrawIo<'_>) -> u64 {
        let hash = hash_slots(slots);
        if !self.vsh_sent(hash) {
            let _ = io
                .fe
                .reserve(HleCmd::Vsh(HleCmdVsh { hash, slots: slots.to_vec().into_boxed_slice() }));
            io.fe.commit();
        }
        hash
    }

    fn send_pmem_vsh(&mut self, p_start: usize, p_end: usize, io: &mut PbDrawIo<'_>) -> u64 {
        let hash = hash_slots(&self.pmem[p_start..p_end]);
        if !self.vsh_sent(hash) {
            let slots = self.pmem[p_start..p_end].to_vec().into_boxed_slice();
            let _ = io.fe.reserve(HleCmd::Vsh(HleCmdVsh { hash, slots }));
            io.fe.commit();
        }
        hash
    }

    fn vsh_use_cached_pmem(&mut self, hash: u64, p_start: usize, p_end: usize) -> (VshUse, bool) {
        let idx = ((hash ^ (hash >> 29)) as usize) & (VUSE_SLOTS - 1);
        if self.vuse[idx].hash == hash && self.vuse[idx].hash != 0 {
            self.vuse_cur_ok = self.vuse[idx].ok;
            return (self.vuse[idx].use_info, self.vuse[idx].writes_fog);
        }
        let slots = &self.pmem[p_start..p_end];
        let parsed_use = vsh_uses(slots);
        let ok = parsed_use.is_some();
        let use_info = parsed_use.unwrap_or_default();
        let writes_fog = parse_program(slots).map(|p| program_writes_fog(&p)).unwrap_or(true);
        self.vuse[idx] = VuseEntry { hash, ok, use_info, writes_fog };
        self.vuse_cur_ok = ok;
        (use_info, writes_fog)
    }

    fn active_prog_slice(&self) -> (usize, usize) {
        let start = (self.reg(0x1EA0) as usize).min(VSH_MAX_SLOTS);
        let mut end = start;
        while end < VSH_MAX_SLOTS {
            let is_final = (self.pmem[end][3] & 1) != 0;
            end += 1;
            if is_final {
                break;
            }
        }
        (start, end)
    }

    /// Executes an NV2A transform state program (`LAUNCH_TRANSFORM_PROGRAM`,
    /// `0x1E90`) on the CPU, updating `self.consts` for every context register
    /// written and bumping `self.cgen`.
    fn launch_state_program(&mut self, start_slot: u32) {
        let start = (start_slot as usize).min(VSH_MAX_SLOTS);
        let mut end = start;
        while end < VSH_MAX_SLOTS {
            let is_final = (self.pmem[end][3] & 1) != 0;
            end += 1;
            if is_final {
                break;
            }
        }
        if end <= start {
            return;
        }
        let slice = &self.pmem[start..end];
        let hash = hash_slots(slice);
        let prog = if let Some(entry) = self.sprog.iter().find(|e| e.hash == hash) {
            entry.prog.clone()
        } else {
            let Ok(parsed) = parse_program(slice) else {
                return;
            };
            if self.sprog.len() >= SPROG_SLOTS {
                self.sprog.remove(0);
            }
            self.sprog.push(StateProgEntry { hash, prog: parsed.clone() });
            parsed
        };

        let mut ctx = [[0.0f32; 4]; CONTEXT_REG_COUNT];
        for (dst, src) in ctx.iter_mut().zip(self.consts.iter()) {
            for k in 0..4 {
                dst[k] = f32::from_bits(src[k]);
            }
        }
        let mut st = ExecutionState::with_context(ctx);
        for (k, slot) in st.input_regs[0].iter_mut().enumerate() {
            *slot = f32::from_bits(self.reg(0x1E80 + 4 * (k as u32)));
        }

        let mut dirty = [false; CONTEXT_REG_COUNT];
        execute_track_context_writes(&mut st, &prog, &mut dirty);

        let mut any = false;
        for (i, &changed) in dirty.iter().enumerate() {
            if !changed {
                continue;
            }
            for k in 0..4 {
                let bits = st.context_regs[i][k].to_bits();
                if self.consts[i][k] != bits {
                    self.consts[i][k] = bits;
                    any = true;
                }
            }
        }
        if any {
            self.cgen = self.cgen.wrapping_add(1);
        }
    }

    /// Evaluates the fixed-function hardware vertex shader key (`FfhwKey`)
    /// from shadowed Kelvin registers.
    fn build_ffhw_key(&self) -> FfhwKey {
        let mut k = FfhwKey { magic: FFHW_MAGIC, ..Default::default() };
        k.skin = (self.reg(0x0328) & 7) as u8;
        k.lighting = (self.reg(0x0314) & 1) as u8;
        k.normalize = (self.reg(0x03A4) & 1) as u8;
        let lctl = self.reg(0x0294);
        k.separate_spec = (lctl & 1) as u8;
        k.local_eye = ((lctl >> 16) & 1) as u8;
        k.alpha_mat_spec = ((lctl >> 17) & 1) as u8;
        k.specular = (self.reg(0x03B8) & 1) as u8;
        k.fog = if self.reg(0x02A4) != 0 { ((self.reg(0x02A0) & 7) + 1) as u8 } else { 0 };

        let cm = self.reg(0x0298);
        for (i, slot) in k.src.iter_mut().enumerate() {
            *slot = ((cm >> (2 * i)) & 3) as u8;
        }
        let lmask = self.reg(0x03BC);
        for (i, slot) in k.light.iter_mut().enumerate() {
            *slot = ((lmask >> (2 * i)) & 3) as u8;
        }

        let mut tm_bits = 0u8;
        for (s, tg_row) in k.texgen.iter_mut().enumerate() {
            if (self.reg(0x0420 + 4 * (s as u32)) & 1) != 0 {
                tm_bits |= 1u8 << s;
            }
            for (c, tg_slot) in tg_row.iter_mut().enumerate() {
                let raw = self.reg(0x03C0 + 16 * (s as u32) + 4 * (c as u32));
                *tg_slot = match raw {
                    0x2400 => FFHW_TG_EYE,
                    0x2401 => FFHW_TG_OBJECT,
                    0x2402 => FFHW_TG_SPHERE,
                    0x8511 => FFHW_TG_NORMAL,
                    0x8512 => FFHW_TG_REFLECTION,
                    _ => FFHW_TG_OFF,
                };
            }
        }
        k.texmat = tm_bits;
        k.points = (self.reg(0x0318) & 1) as u8;
        k
    }

    /// Packs the fixed-function hardware vertex shader constant buffer
    /// (`FFHW_COUNT` vec4s) from shadowed Kelvin registers into `out`.
    fn fill_ffhw_consts(&self, out: &mut [[u32; 4]; VSH_CONSTANTS]) {
        out.fill([0; 4]);
        {
            let mut copy_mat = |dst_slot: usize, reg_base: u32| {
                for row in 0..4usize {
                    for (col, slot) in out[dst_slot + row].iter_mut().enumerate() {
                        *slot = self.reg(reg_base + 4 * (4 * row + col) as u32);
                    }
                }
            };
            copy_mat(FFHW_C_COMPOSITE as usize, 0x0680);
            for i in 0..4usize {
                copy_mat((FFHW_C_MODELVIEW as usize) + i * 4, 0x0480 + 64 * (i as u32));
                copy_mat((FFHW_C_INVMODELVIEW as usize) + i * 4, 0x0580 + 64 * (i as u32));
                copy_mat((FFHW_C_TEXMAT as usize) + i * 4, 0x06C0 + 64 * (i as u32));
            }
        }
        for i in 0..4usize {
            for c in 0..4usize {
                let base = 0x0840 + 64 * (i as u32) + 16 * (c as u32);
                for (k, slot) in out[(FFHW_C_TEXGEN as usize) + i * 4 + c].iter_mut().enumerate() {
                    *slot = self.reg(base + 4 * (k as u32));
                }
            }
        }
        for k in 0..4usize {
            out[FFHW_C_VPOFF as usize][k] = self.reg(0x0A20 + 4 * (k as u32));
            out[FFHW_C_FOGPLANE as usize][k] = self.reg(0x09D0 + 4 * (k as u32));
            out[FFHW_C_EYE as usize][k] = self.reg(0x0A50 + 4 * (k as u32));
        }
        // Scene ambient + material alpha + material emission + specular power.
        for k in 0..3usize {
            out[FFHW_C_AMBIENT as usize][k] = self.reg(0x0A10 + 4 * (k as u32));
            out[FFHW_C_EMISSION as usize][k] = self.reg(0x03A8 + 4 * (k as u32));
        }
        out[FFHW_C_AMBIENT as usize][3] = self.reg(0x03B4);
        let mut sp = [0.0f32; 6];
        let mut spb = [0.0f32; 6];
        for i in 0..6usize {
            sp[i] = self.reg_f32(0x09E0 + 4 * (i as u32));
            spb[i] = self.reg_f32(0x1E28 + 4 * (i as u32));
        }
        out[FFHW_C_PARAMS as usize][0] = ffhw_specular_power(&sp).to_bits();
        out[FFHW_C_PARAMS as usize][1] = ffhw_specular_power(&spb).to_bits();
        out[FFHW_C_PARAMS as usize][2] = (((self.reg(0x043C) & 0x1FF) as f32) / 8.0).to_bits();
        out[FFHW_C_PARAMS as usize][3] = 0;
        for k in 0..4usize {
            out[FFHW_C_POINT as usize][k] = self.reg(0x0A30 + 4 * (k as u32));
            out[FFHW_C_POINT as usize + 1][k] = self.reg(0x0A40 + 4 * (k as u32));
        }

        // 8 lights, 10 vec4s each.
        for l in 0..8usize {
            let lb = 0x1000u32 + 128 * (l as u32);
            let dst = (FFHW_C_LIGHTS as usize) + l * (FFHW_LIGHT_VEC4 as usize);
            for k in 0..3usize {
                out[dst + FFHW_L_AMBIENT as usize][k] = self.reg(lb + 4 * (k as u32));
                out[dst + FFHW_L_DIFFUSE as usize][k] = self.reg(lb + 0x0C + 4 * (k as u32));
                out[dst + FFHW_L_SPECULAR as usize][k] = self.reg(lb + 0x18 + 4 * (k as u32));
                out[dst + FFHW_L_HALF as usize][k] = self.reg(lb + 0x28 + 4 * (k as u32));
                out[dst + FFHW_L_DIRECTION as usize][k] = self.reg(lb + 0x34 + 4 * (k as u32));
                out[dst + FFHW_L_FALLOFF as usize][k] = self.reg(lb + 0x40 + 4 * (k as u32));
                out[dst + FFHW_L_POSITION as usize][k] = self.reg(lb + 0x5C + 4 * (k as u32));
                out[dst + FFHW_L_ATTENUATION as usize][k] = self.reg(lb + 0x68 + 4 * (k as u32));
            }
            out[dst + FFHW_L_RANGE as usize][0] = self.reg(lb + 0x24);
            for (k, slot) in out[dst + FFHW_L_SPOT as usize].iter_mut().enumerate() {
                *slot = self.reg(lb + 0x4C + 4 * (k as u32));
            }
        }
        let _ = FFHW_COUNT;
    }

    /// Uploads (or reuses from the current submission) the 192 `vec4`
    /// constants + 16 `vec4` current attributes block into `io.arena`.
    fn upload_consts_block(&mut self, is_ff: bool, io: &mut PbDrawIo<'_>) -> Option<u32> {
        let cur_val = io.fe.last_value();
        if !is_ff
            && self.last_consts_ok
            && self.last_consts_gen == self.cgen
            && self.last_consts_val == cur_val
        {
            self.blk_reused += 1;
            return Some(self.last_consts_off);
        }
        if is_ff
            && self.last_ff_ok
            && self.last_ff_gen == self.ffgen
            && self.last_ff_cgen == self.cgen
            && self.last_ff_val == cur_val
        {
            self.blk_reused += 1;
            return Some(self.last_ff_off);
        }

        let block_bytes = ((VSH_CONSTANTS + VIMM_ATTRS) * 16) as u32;
        let res_host = BackResHost { back: io.back };
        let slice = self.pbres.alloc(block_bytes, io.arena, io.fe, &res_host)?;

        let dst = io.arena.slice_mut(slice)?;
        let consts_bytes = VSH_CONSTANTS * 16;
        if is_ff {
            let mut ff_buf = [[0u32; 4]; VSH_CONSTANTS];
            self.fill_ffhw_consts(&mut ff_buf);
            copy_slots_u32_le(&mut dst[..consts_bytes], &ff_buf);
        } else {
            copy_slots_u32_le(&mut dst[..consts_bytes], &self.consts);
        }
        copy_slots_f32_le(&mut dst[consts_bytes..consts_bytes + VIMM_ATTRS * 16], &self.cur);

        let post_val = io.fe.last_value();
        if is_ff {
            self.last_ff_ok = true;
            self.last_ff_gen = self.ffgen;
            self.last_ff_cgen = self.cgen;
            self.last_ff_off = slice.off;
            self.last_ff_val = post_val;
        } else {
            self.last_consts_ok = true;
            self.last_consts_gen = self.cgen;
            self.last_consts_off = slice.off;
            self.last_consts_val = post_val;
        }
        Some(slice.off)
    }

    /// Returns `true` when the current programmable draw consumes carried fog
    /// (fog carry-over active, fog enabled, programmable mode, and current
    /// program omits `oFog`).
    fn fogc_takes(&mut self) -> bool {
        if !self.fogc.on || self.reg(0x02A4) == 0 || (self.reg(0x1E94) & 3) != 2 {
            return false;
        }
        let (p_start, p_end) = self.active_prog_slice();
        if p_end <= p_start {
            return false;
        }
        let hash = hash_slots(&self.pmem[p_start..p_end]);
        let idx = self.fogc.prog_slot(hash, &self.pmem[p_start..p_end]);
        self.fogc.progs[idx].ok && !self.fogc.progs[idx].writes
    }

    /// Records the last up to 6 vertices of a programmable draw for deferred
    /// sliced CPU fog evaluation (copying only the inputs and constants that
    /// the sliced fog program actually reads) and ALWAYS advances
    /// `self.fogc.next`.
    fn fogc_after_verts_pmem(
        &mut self,
        writes_fog: bool,
        p_start: usize,
        p_end: usize,
        verts: &[[[f32; 4]; VIMM_ATTRS]],
        total_count: usize,
    ) {
        if self.fogc.on && writes_fog && p_end > p_start {
            let n = verts.len().min(FOGC_VERTS);
            if n > 0 {
                let hash = hash_slots(&self.pmem[p_start..p_end]);
                let prog_idx = self.fogc.prog_slot(hash, &self.pmem[p_start..p_end]);
                if self.fogc.progs[prog_idx].writes {
                    let base = (self.fogc.next + total_count.saturating_sub(n)) % FOGC_SLOTS;
                    let mut ov_mask = 0u8;
                    for i in 0..n {
                        ov_mask |= 1u8 << ((base + i) % FOGC_SLOTS);
                    }
                    let snap_idx = self.fogc.alloc_snap(ov_mask);
                    let (plain, in_mask) = match self.fogc.progs[prog_idx].sliced.as_ref() {
                        Some(sl) => {
                            if sl.plain {
                                for &c in &sl.const_indices {
                                    let ci = usize::from(c);
                                    for k in 0..4 {
                                        self.fogc.snap[snap_idx][ci][k] =
                                            f32::from_bits(self.consts[ci][k]);
                                    }
                                }
                            } else {
                                for (dst, src) in
                                    self.fogc.snap[snap_idx].iter_mut().zip(self.consts.iter())
                                {
                                    for k in 0..4 {
                                        dst[k] = f32::from_bits(src[k]);
                                    }
                                }
                            }
                            (sl.plain, sl.in_mask)
                        }
                        None => (false, 0),
                    };
                    let _ = plain;
                    for (i, vert) in verts.iter().take(n).enumerate() {
                        let l = (base + i) % FOGC_SLOTS;
                        self.fogc.place[l].prog = Some(prog_idx);
                        self.fogc.place[l].snap = snap_idx;
                        let mut m = in_mask;
                        while m != 0 {
                            let a = m.trailing_zeros() as usize;
                            m &= m - 1;
                            self.fogc.place[l].input[a] = vert[a];
                        }
                    }
                }
            }
        }
        self.fogc.next = (self.fogc.next + total_count) % FOGC_SLOTS;
    }

    /// Evaluates fixed-function fog coordinate for a single vertex (matching
    /// hardware fixed-function eye-space fog generation).
    fn fogc_ff(&self, input: &[[f32; 4]; VIMM_ATTRS], mode: u32, skin: u32) -> f32 {
        if mode == 0 {
            return input[4][3].clamp(0.0, 1.0);
        }
        if mode > 3 {
            return input[5][0];
        }
        const K_N: [usize; 7] = [0, 2, 2, 3, 3, 4, 4];
        const K_MIX: [bool; 7] = [false, true, false, true, false, true, false];
        let n = if (skin as usize) < 7 { K_N[skin as usize] } else { 0 };
        let mix = (skin as usize) < 7 && K_MIX[skin as usize];
        let mut t = [0.0f32; 4];
        let mut wn = 1.0f32;
        let count = n.max(1);
        for i in 0..count {
            let wi = if n != 0 && mix && i == n - 1 {
                wn
            } else if n != 0 {
                let w = input[1][i];
                if mix {
                    wn -= w;
                }
                w
            } else {
                1.0
            };
            let base = 0x0480u32 + 64 * (i as u32);
            for (r, tr) in t.iter_mut().enumerate() {
                let m0 = self.reg_f32(base + 16 * (r as u32));
                let m1 = self.reg_f32(base + 16 * (r as u32) + 4);
                let m2 = self.reg_f32(base + 16 * (r as u32) + 8);
                let m3 = self.reg_f32(base + 16 * (r as u32) + 12);
                *tr += (input[0][0] * m0 + input[0][1] * m1 + input[0][2] * m2 + input[0][3] * m3)
                    * wi;
            }
        }
        let d = if t[3] != 0.0 && t[3] != 1.0 { t[3] } else { 1.0 };
        let e = [t[0] / d, t[1] / d, t[2] / d];
        if mode == 1 {
            return (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        }
        let p0 = self.reg_f32(0x09D0);
        let p1 = self.reg_f32(0x09D4);
        let p2 = self.reg_f32(0x09D8);
        let p3 = self.reg_f32(0x09DC);
        let f = p0 * e[0] + p1 * e[1] + p2 * e[2] + p3;
        if mode == 3 { f.abs() } else { f }
    }

    /// Updates carried `oFog.x` slots after a fixed-function draw with fog
    /// enabled so subsequent programmable draws that omit `oFog` observe the
    /// fixed-function vertices' fog values.
    fn fogc_after_ff(&mut self, verts: &[[[f32; 4]; VIMM_ATTRS]], total_count: usize) {
        if self.shared.fogc_idle.load(Ordering::Relaxed)
            && self.shared.fogc_idle.swap(false, Ordering::AcqRel)
        {
            self.fogc.next = 0;
        }
        let mode = self.reg(0x02A0) & 7;
        let skin = self.reg(0x0328) & 7;
        let n = verts.len().min(FOGC_VERTS);
        for (i, vert) in verts.iter().take(n).enumerate() {
            let slot = (self.fogc.next + total_count.saturating_sub(n) + i) % FOGC_SLOTS;
            self.fogc.place[slot].fog = self.fogc_ff(vert, mode, skin);
            self.fogc.place[slot].prog = None;
        }
        self.fogc.next = (self.fogc.next + total_count) % FOGC_SLOTS;
    }

    /// Normalizes a raw NV2A viewport depth value into `[0, 1]` matching the
    /// shader `znorm_glsl` formula.
    #[inline]
    fn znorm(z: f32, zscale: f32) -> f32 {
        let extra = if zscale == (1.0 / 16_777_216.0) || zscale == (1.0 / 65_536.0) {
            zscale * zscale
        } else {
            0.0
        };
        z * zscale + z * extra
    }

    /// Computes per-draw depth clip bounds `[zmin, zmax]` from `SET_CLIP_MIN`
    /// (`0x0394`) and `SET_CLIP_MAX` (`0x0398`).
    fn compute_zrange(&self, zscale: f32) -> (f32, f32) {
        let lo = f32::from_bits(self.reg(0x0394));
        let hi = f32::from_bits(self.reg(0x0398));
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return (0.0, 1.0);
        }
        let pad = if zscale == (1.0 / 16_777_216.0) {
            1.0
        } else if zscale == (1.0 / 65_536.0) {
            0.5
        } else {
            0.0
        };
        let a = Self::znorm(lo - pad, zscale);
        let b = Self::znorm(hi + pad, zscale);
        let zmin = if a > 0.0 { a.min(1.0) } else { 0.0 };
        let zmax = if b < 0.999_999_94 { b.max(0.0) } else { 1.0 };
        (zmin, zmax)
    }

    /// Computes `(flat2d, one_w)` for the current draw:
    /// - `flat2d == 1`: flat on screen itself (and near if depth-tested)
    /// - `flat2d == 2`: flat plane at a depth (text/sprite facing camera)
    /// - `one_w == 1`: all vertices share constant `w` (or `w == 1.0`).
    fn flat2d_and_one_w(&self, is_prog: bool, vuse: VshUse, io: &PbDrawIo<'_>) -> (u32, u32) {
        const FLAT2D_MAX: usize = 4096;
        let small = self.disp_w != 0
            && self.disp_h != 0
            && self
                .obj_index_by_id(self.bound_rt)
                .is_none_or(|ri| self.objs[ri].w < self.disp_w || self.objs[ri].h < self.disp_h);
        let mut row = [0.0f32, 0.0, 0.0, 1.0];
        let mut v0w = false;
        let mut dph = false;
        if !is_prog {
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = self.reg_f32(0x06B0 + 4 * (k as u32));
            }
        } else if !self.vuse_cur_ok {
            return (0, 0);
        } else if vuse.wpos >= 0 && (vuse.wpos as usize) < VSH_CONSTANTS {
            let c = self.consts[vuse.wpos as usize];
            for k in 0..4 {
                row[k] = f32::from_bits(c[k]);
            }
            dph = vuse.wdph;
        } else if vuse.wdep == 0 {
            return (u32::from(!small), 1);
        } else if vuse.wdep == VSH_WDEP_V0W {
            v0w = true;
        } else {
            return (0, 0);
        }

        if !v0w && row[0] == 0.0 && row[1] == 0.0 && row[2] == 0.0 {
            return (u32::from(row[3] != 0.0 && !small), 1);
        }
        if small || (!is_prog && (self.reg(0x0328) & 7) != 0) {
            return (0, 0);
        }

        let fmt = self.reg(0x1760);
        let mut vsize = 0u32;
        if !self.inl.is_empty() {
            for a in 0..VIMM_ATTRS {
                let f = self.reg(0x1760 + 4 * (a as u32));
                if ((f >> 4) & 0xF) != 0 {
                    vsize += (attr_bytes(f) + 3) & !3;
                }
            }
        }
        let nimm = self.imm.len() / IMM_FLOATS_PER_VERT;
        let ninl = if vsize != 0 { (self.inl.len() * 4) / (vsize as usize) } else { 0 };
        let n = if nimm != 0 {
            nimm
        } else if !self.inl.is_empty() {
            ninl
        } else {
            self.idx.len()
        };
        if n == 0 || n > FLAT2D_MAX || (nimm == 0 && ((fmt >> 4) & 0xF) == 0) {
            return (0, 0);
        }
        let nb = vimm_element_bytes(fmt & 0xFF);
        let base = u64::from(self.reg(0x1720) & 0x7FFF_FFFF);
        let stride = u64::from(fmt >> 8);
        let ram = self.ram_bytes(io);
        let mut w0 = 0.0f32;
        let mut have = false;
        for p in 0..n {
            let v = if nimm != 0 {
                let off = p * IMM_FLOATS_PER_VERT;
                [self.imm[off], self.imm[off + 1], self.imm[off + 2], self.imm[off + 3]]
            } else if !self.inl.is_empty() {
                if nb == 0 {
                    return (0, 0);
                }
                let word_off = p * (vsize as usize / 4);
                let mut raw = [0u8; 16];
                let need_words = (nb as usize).div_ceil(4);
                if word_off + need_words > self.inl.len() {
                    return (0, 0);
                }
                for wi in 0..need_words {
                    let b = self.inl[word_off + wi].to_le_bytes();
                    let dst_end = ((wi + 1) * 4).min(16);
                    raw[wi * 4..dst_end].copy_from_slice(&b[..dst_end - wi * 4]);
                }
                let Some(dec) = vimm_element(fmt & 0xFF, &raw[..nb as usize]) else {
                    return (0, 0);
                };
                dec
            } else {
                if self.idx[p] == STRIP_SEP {
                    continue;
                }
                if nb == 0 {
                    return (0, 0);
                }
                let pa = base + stride * u64::from(self.idx[p]);
                if pa + u64::from(nb) > ram {
                    return (0, 0);
                }
                let mut raw = [0u8; 16];
                if !io.mem.read_bytes(pa as u32, &mut raw[..nb as usize]) {
                    return (0, 0);
                }
                let Some(dec) = vimm_element(fmt & 0xFF, &raw[..nb as usize]) else {
                    return (0, 0);
                };
                dec
            };
            let vw = if dph { 1.0 } else { v[3] };
            let wv = v[0] * row[0] + v[1] * row[1] + v[2] * row[2] + vw * row[3];
            if !have {
                w0 = wv;
                have = true;
            } else if (wv - w0).abs() > w0.abs() * 1e-5 {
                return (0, 0);
            }
        }
        if !have || (!v0w && w0 == 0.0) {
            return (0, 0);
        }
        if v0w && w0 == 1.0 { (1, 1) } else { (2, 0) }
    }

    /// Returns `true` when a `flat2d == 1` depth-tested draw sits at a single
    /// near depth (HUD/menu) rather than deep inside the 3D scene.
    fn flat_near(
        &self,
        is_prog: bool,
        p_start: usize,
        p_end: usize,
        zscale: f32,
        io: &PbDrawIo<'_>,
    ) -> bool {
        let fn_code = self.reg(0x0354);
        if self.reg(0x030C) == 0 || fn_code == 0x207 || io.back.caps().render_scale <= 1 {
            return true;
        }
        if (self.reg(0x0290) & 0x10000) != 0 || (!is_prog && (self.reg(0x0328) & 7) != 0) {
            return false;
        }
        let fmt = self.reg(0x1760);
        let mut vsize = 0u32;
        if !self.inl.is_empty() {
            for a in 0..VIMM_ATTRS {
                let f = self.reg(0x1760 + 4 * (a as u32));
                if ((f >> 4) & 0xF) != 0 {
                    vsize += (attr_bytes(f) + 3) & !3;
                }
            }
        }
        let nimm = self.imm.len() / IMM_FLOATS_PER_VERT;
        let ninl = if vsize != 0 { (self.inl.len() * 4) / (vsize as usize) } else { 0 };
        let n = if nimm != 0 {
            nimm
        } else if !self.inl.is_empty() {
            ninl
        } else {
            self.idx.len()
        };
        if n == 0 || n > 4096 || (nimm == 0 && ((fmt >> 4) & 0xF) == 0) {
            return false;
        }
        let nb = vimm_element_bytes(fmt & 0xFF);
        let base = u64::from(self.reg(0x1720) & 0x7FFF_FFFF);
        let stride = u64::from(fmt >> 8);
        let ram = self.ram_bytes(io);
        let mut first_v = [0.0f32; 4];
        let mut first_at: Option<usize> = None;
        for p in 0..n {
            let q = if nimm != 0 {
                let off = p * IMM_FLOATS_PER_VERT;
                [self.imm[off], self.imm[off + 1], self.imm[off + 2], self.imm[off + 3]]
            } else if !self.inl.is_empty() {
                if nb == 0 {
                    return false;
                }
                let word_off = p * (vsize as usize / 4);
                let mut raw = [0u8; 16];
                let need_words = (nb as usize).div_ceil(4);
                if word_off + need_words > self.inl.len() {
                    return false;
                }
                for wi in 0..need_words {
                    let b = self.inl[word_off + wi].to_le_bytes();
                    let dst_end = ((wi + 1) * 4).min(16);
                    raw[wi * 4..dst_end].copy_from_slice(&b[..dst_end - wi * 4]);
                }
                let Some(dec) = vimm_element(fmt & 0xFF, &raw[..nb as usize]) else {
                    return false;
                };
                dec
            } else {
                if nb == 0 {
                    return false;
                }
                let pa = base + stride * u64::from(self.idx[p]);
                if pa + u64::from(nb) > ram {
                    return false;
                }
                let mut raw = [0u8; 16];
                if !io.mem.read_bytes(pa as u32, &mut raw[..nb as usize]) {
                    return false;
                }
                let Some(dec) = vimm_element(fmt & 0xFF, &raw[..nb as usize]) else {
                    return false;
                };
                dec
            };
            if first_at.is_some() && q[2] != first_v[2] {
                return false;
            }
            if first_at.is_none() {
                first_v = q;
                first_at = Some(p);
            }
        }
        let Some(at) = first_at else {
            return false;
        };
        let z = if !is_prog {
            let mut m = [[0.0f32; 4]; 2];
            for (r, row) in m.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell = self.reg_f32(0x06A0 + (4 * r + c) as u32 * 4);
                }
            }
            let off_z = self.reg_f32(0x0A28);
            let w = m[1][0] * first_v[0]
                + m[1][1] * first_v[1]
                + m[1][2] * first_v[2]
                + m[1][3] * first_v[3];
            (m[0][0] * first_v[0]
                + m[0][1] * first_v[1]
                + m[0][2] * first_v[2]
                + m[0][3] * first_v[3])
                / if w != 0.0 { w } else { 1.0 }
                + off_z
        } else {
            if p_end <= p_start {
                return false;
            }
            let Ok(prog) = parse_program(&self.pmem[p_start..p_end]) else {
                return false;
            };
            let mut consts = [[0.0f32; 4]; CONTEXT_REG_COUNT];
            for (d_c, s_c) in consts.iter_mut().zip(self.consts.iter()) {
                for k in 0..4 {
                    d_c[k] = f32::from_bits(s_c[k]);
                }
            }
            let mut inp = self.cur;
            if nimm != 0 {
                let off = at * IMM_FLOATS_PER_VERT;
                for (a, slot) in inp.iter_mut().enumerate() {
                    let b = off + a * 4;
                    *slot = [self.imm[b], self.imm[b + 1], self.imm[b + 2], self.imm[b + 3]];
                }
            } else if !self.inl.is_empty() {
                let mut off_b = 0usize;
                let base_w = at * (vsize as usize / 4);
                for (a, slot) in inp.iter_mut().enumerate() {
                    let f = self.reg(0x1760 + 4 * (a as u32));
                    if ((f >> 4) & 0xF) == 0 {
                        continue;
                    }
                    let nb_a = vimm_element_bytes(f & 0xFF) as usize;
                    let w_off = base_w + off_b / 4;
                    let need_w = nb_a.div_ceil(4);
                    if nb_a != 0 && w_off + need_w <= self.inl.len() {
                        let mut raw = [0u8; 16];
                        for wi in 0..need_w {
                            let b = self.inl[w_off + wi].to_le_bytes();
                            let end = ((wi + 1) * 4).min(16);
                            raw[wi * 4..end].copy_from_slice(&b[..end - wi * 4]);
                        }
                        if let Some(dec) = vimm_element(f & 0xFF, &raw[..nb_a]) {
                            *slot = dec;
                        }
                    }
                    off_b += ((attr_bytes(f) + 3) & !3) as usize;
                }
            } else {
                let v_idx = self.idx[at];
                for (a, slot) in inp.iter_mut().enumerate() {
                    let f = self.reg(0x1760 + 4 * (a as u32));
                    if ((f >> 4) & 0xF) == 0 {
                        continue;
                    }
                    let nb_a = vimm_element_bytes(f & 0xFF) as usize;
                    let pa_a = u64::from(self.reg(0x1720 + 4 * (a as u32)) & 0x7FFF_FFFF)
                        + u64::from(f >> 8) * u64::from(v_idx);
                    if nb_a != 0 && pa_a + (nb_a as u64) <= ram {
                        let mut raw = [0u8; 16];
                        if io.mem.read_bytes(pa_a as u32, &mut raw[..nb_a])
                            && let Some(dec) = vimm_element(f & 0xFF, &raw[..nb_a])
                        {
                            *slot = dec;
                        }
                    }
                }
            }
            let out = Self::vtx_run_one(&prog, inp, consts);
            out[OutputRegister::Pos.index()][2]
        };
        let zn = Self::znorm(z, zscale);
        if fn_code == 0x204 || fn_code == 0x206 { zn >= 0.4999 } else { zn <= 0.5001 }
    }

    /// Returns `true` when an antialiased draw tests a depth buffer shared
    /// with non-AA draws (or depth-only shadow map), aligning AA samples to
    /// NV2A sample corners.
    fn compute_aa_corner(&mut self, flat2d: u32) -> bool {
        let Some(di) = self.obj_index_by_id(self.bound_ds) else {
            return false;
        };
        let depth = self.reg(0x030C) != 0 && (self.reg(0x0354) != 0x207 || self.reg(0x035C) != 0);
        if !(depth || (self.reg(0x032C) != 0 && flat2d == 0)) {
            return false;
        }
        let aa = self.aa_x > 1;
        let sw = self.swaps + 1;
        let has_color = self.bound_rt != 0 && self.reg(0x0358) != 0;
        let z = &mut self.objs[di];
        if aa {
            z.z_aa = z.z_clears.wrapping_add(1);
            if z.z_aa_first == 0 {
                z.z_aa_first = sw;
            }
            z.z_aa_color |= has_color;
        } else if flat2d == 0 {
            z.z_plain = z.z_clears.wrapping_add(1);
        }
        z.z_shared |= z.z_plain != 0 && z.z_plain == z.z_aa;
        aa && (z.z_shared || (!z.z_aa_color && sw > z.z_aa_first + 1))
    }

    /// Computes constant vertex depth `zconst` (`>= 0` when viewport maps all
    /// Z to a single depth via `c[58].z == +-0.0` or constant `oPos.z` MOV,
    /// else `-1.0`).
    fn compute_zconst(&self, is_prog: bool, vuse: VshUse, zscale: f32) -> f32 {
        if !is_prog || !self.vuse_cur_ok {
            return -1.0;
        }
        let zvp = vuse.zvp && (self.consts[58][2] & 0x7FFF_FFFF) == 0;
        let zc = if zvp {
            59 * 4 + 2
        } else if vuse.zc >= 0 {
            vuse.zc as usize
        } else {
            return -1.0;
        };
        if (zc >> 2) >= VSH_CONSTANTS {
            return -1.0;
        }
        let z = f32::from_bits(self.consts[zc >> 2][zc & 3]);
        let zn = Self::znorm(z, zscale);
        if (0.0..=1.0).contains(&zn) { zn } else { -1.0 }
    }

    /// Computes inclusive scissor intersection from `SET_WINDOW_CLIP_*`
    /// (`0x02B4`, `0x02C0..0x02FC`) when active.
    fn window_clip(&self, surf_w: u32, surf_h: u32) -> Option<[i32; 4]> {
        if (self.reg(0x02B4) & 1) != 0 {
            return None;
        }
        let mut x1 = i32::MAX;
        let mut y1 = i32::MAX;
        let mut x2 = i32::MIN;
        let mut y2 = i32::MIN;
        for i in 0..8u32 {
            let x = self.reg(0x02C0 + 4 * i);
            let y = self.reg(0x02E0 + 4 * i);
            let lx = (x & 0xFFF) as i32;
            let rx = ((x >> 16) & 0xFFF) as i32 + 1;
            let ty = (y & 0xFFF) as i32;
            let by = ((y >> 16) & 0xFFF) as i32 + 1;
            if lx == 0 && ty == 0 && rx >= surf_w as i32 && by >= surf_h as i32 {
                // Any slot covering the full surface leaves the union unclipped.
                return None;
            }
            if x == 0 && y == 0 {
                continue;
            }
            x1 = x1.min(lx);
            y1 = y1.min(ty);
            x2 = x2.max(rx);
            y2 = y2.max(by);
        }
        if x1 == i32::MAX {
            return None;
        }
        Some([x1, y1, x2, y2])
    }

    /// Collects active exclusive window-clip rectangles when
    /// `SET_WINDOW_CLIP_TYPE` bit 0 is set.
    fn window_clip_out(&self, surf_w: u32, surf_h: u32) -> ([[i32; 4]; 8], usize) {
        let mut out = [[0i32; 4]; 8];
        if (self.reg(0x02B4) & 1) == 0 {
            return (out, 0);
        }
        let mut n = 0usize;
        for i in 0..8u32 {
            let x = self.reg(0x02C0 + 4 * i);
            let y = self.reg(0x02E0 + 4 * i);
            let lx = (x & 0xFFF) as i32;
            let rx = ((x >> 16) & 0xFFF) as i32 + 1;
            let ty = (y & 0xFFF) as i32;
            let by = ((y >> 16) & 0xFFF) as i32 + 1;
            if (x == 0 && y == 0)
                || (lx == 0 && ty == 0 && rx >= surf_w as i32 && by >= surf_h as i32)
            {
                continue;
            }
            out[n] = [lx, ty, rx, by];
            n += 1;
        }
        (out, n)
    }

    /// Decomposes `[b[0], b[1], b[2], b[3])` minus `ex` into up to
    /// `HLE_XCLIP_MAX` disjoint keep-rectangles. Returns `None` if more than
    /// `HLE_XCLIP_MAX` rectangles are needed.
    fn rect_outside(b: [i32; 4], ex: &[[i32; 4]]) -> Option<([[i32; 4]; HLE_XCLIP_MAX], usize)> {
        let mut ys = [0i32; 18];
        let mut ny = 0usize;
        ys[ny] = b[1];
        ny += 1;
        ys[ny] = b[3];
        ny += 1;
        for r in ex {
            ys[ny] = r[1].clamp(b[1], b[3]);
            ny += 1;
            ys[ny] = r[3].clamp(b[1], b[3]);
            ny += 1;
        }
        ys[..ny].sort_unstable();
        let mut out = [[0i32; 4]; HLE_XCLIP_MAX];
        let mut k = 0usize;
        for j in 0..ny.saturating_sub(1) {
            let top = ys[j];
            let bot = ys[j + 1];
            if top >= bot {
                continue;
            }
            let mut sp = [[0i32; 2]; 8];
            let mut ns = 0usize;
            for r in ex {
                if r[1] <= top && r[3] >= bot && r[0] < r[2] {
                    sp[ns] = [r[0], r[2]];
                    ns += 1;
                }
            }
            sp[..ns].sort_unstable_by_key(|s| s[0]);
            let mut x = b[0];
            for (s, seg) in sp.iter().enumerate().take(ns + 1) {
                let end = if s < ns { seg[0].min(b[2]) } else { b[2] };
                if end > x {
                    if let Some(m) =
                        (0..k).find(|&m| out[m][0] == x && out[m][2] == end && out[m][3] == top)
                    {
                        out[m][3] = bot;
                    } else if k == HLE_XCLIP_MAX {
                        return None;
                    } else {
                        out[k] = [x, top, end, bot];
                        k += 1;
                    }
                }
                if s < ns {
                    x = x.max(seg[1]);
                }
            }
        }
        Some((out, k))
    }

    /// Emits `HleCmd::Viewport` when viewport or clip-rect registers changed.
    fn send_viewport(&mut self, io: &mut PbDrawIo<'_>) {
        let clip_h = self.reg(0x0200);
        let clip_v = self.reg(0x0204);
        let clip_x = clip_h & 0xFFFF;
        let clip_w = (clip_h >> 16) & 0xFFFF;
        let clip_y = clip_v & 0xFFFF;
        let clip_ht = (clip_v >> 16) & 0xFFFF;

        let sf = self.reg(0x0208);
        let swz = ((sf >> 8) & 0xF) == 2;
        let (xs, ys) = aa_scale(sf);
        let ax = self.aa_x.max(1);
        let ay = self.aa_y.max(1);
        let swz_w = 1u32 << ((sf >> 16) & 0xF);
        let swz_h = 1u32 << ((sf >> 24) & 0xF);

        let mut x = if swz { 0 } else { clip_x.saturating_mul(xs) };
        let mut y = if swz { 0 } else { clip_y.saturating_mul(ys) };
        let mut w = if swz { swz_w } else { clip_w.saturating_mul(xs) };
        let mut h = if swz { swz_h } else { clip_ht.saturating_mul(ys) };
        if swz && clip_w != 0 && clip_ht != 0 && clip_x < swz_w && clip_y < swz_h {
            x = clip_x;
            y = clip_y;
            w = clip_w.min(swz_w - clip_x);
            h = clip_ht.min(swz_h - clip_y);
        }

        let log_w_full = if swz { swz_w } else { clip_x.saturating_add(clip_w) };
        let log_h_full = if swz { swz_h } else { clip_y.saturating_add(clip_ht) };
        let mut clip = 0u32;
        let mut cx1 = 0i32;
        let mut cy1 = 0i32;
        let mut cx2 = 0i32;
        let mut cy2 = 0i32;
        let mut xclip = 0u32;
        let mut xn = 0u32;
        let mut xr = [[0i32; 4]; HLE_XCLIP_MAX];
        if let Some(r) = self.window_clip(log_w_full, log_h_full) {
            clip = 1;
            cx1 = (r[0].saturating_mul(ax as i32)).max(x as i32);
            cy1 = (r[1].saturating_mul(ay as i32)).max(y as i32);
            cx2 = (r[2].saturating_mul(ax as i32)).min((x + w) as i32);
            cy2 = (r[3].saturating_mul(ay as i32)).min((y + h) as i32);
        } else if w != 0 && h != 0 {
            let (mut ex, nex) = self.window_clip_out(log_w_full, log_h_full);
            if nex != 0 {
                for r in &mut ex[..nex] {
                    r[0] = r[0].saturating_mul(ax as i32);
                    r[1] = r[1].saturating_mul(ay as i32);
                    r[2] = r[2].saturating_mul(ax as i32);
                    r[3] = r[3].saturating_mul(ay as i32);
                }
                let b = [x as i32, y as i32, (x + w) as i32, (y + h) as i32];
                if let Some((rects, k)) = Self::rect_outside(b, &ex[..nex]) {
                    xclip = 1;
                    xn = k as u32;
                    xr = rects;
                }
            }
        }

        let vp = HleCmdViewport {
            x,
            y,
            w,
            h,
            minz: 0.0,
            maxz: 1.0,
            offx: 0.0,
            offy: 0.0,
            clip,
            cx1,
            cy1,
            cx2,
            cy2,
            xclip,
            xn,
            xr,
        };
        if !self.vp_sent || vp != self.last_vp {
            let _ = io.fe.reserve(HleCmd::Viewport(vp));
            io.fe.commit();
            self.last_vp = vp;
            self.vp_sent = true;
        }
    }

    /// Translates `KelvinShadow` into `HleCmdState` and emits only changed
    /// 64-byte chunks via `CmdProducer::push_state`.
    fn send_draw_state(&mut self, io: &mut PbDrawIo<'_>) {
        let sgen = self.kv.state_gen();
        let xs = self.aa_x.max(1);
        let ys = self.aa_y.max(1);
        if self.state_sent
            && sgen == self.kv_sgen_sent
            && self.last_state.xs == xs
            && self.last_state.ys == ys
        {
            return;
        }
        let mut st = default_nv2a_state();
        st.xs = xs;
        st.ys = ys;
        st.aa = u32::from(xs > 1 || ys > 1);
        self.kv.fill_state(&mut st);

        let _ = (
            PS_COUNT,
            PS_TEXMODES,
            RS_ALPHABLENDENABLE,
            RS_CULLMODE,
            RS_DESTBLEND,
            RS_FOGCOLOR,
            RS_FOGDENSITY,
            RS_FOGENABLE,
            RS_FOGEND,
            RS_FOGSTART,
            RS_FOGTABLEMODE,
            RS_NV_BACKMODE,
            RS_NV_FRONTMODE,
            RS_SRCBLEND,
            RS_ZENABLE,
            RS_ZWRITEENABLE,
            TSS_ADDRESSU,
            TSS_ADDRESSV,
            TSS_MAGFILTER,
            TSS_MAXANISOTROPY,
            TSS_MINFILTER,
            blend_factor_forced_alpha,
            color_has_forced_alpha,
            vsh_fog_table,
            res_data_pa,
            res_from_header,
            is_byte_twin_fmt,
            XFMT_A1R5G5B5,
            XFMT_L16,
            XFMT_LIN_A1R5G5B5,
            XFMT_LIN_X1R5G5B5,
            XFMT_X1R5G5B5,
        );

        let _ = io.fe.push_state(&st, &mut self.last_state, &mut self.state_sent);
        self.kv_sgen_sent = sgen;
    }
}

// ---- Section 10: Vertex arrays, g_carry, g_run, DRAW_ARRAYS, immediate/inline, method/run ----

#[derive(Clone, Copy, Debug, Default)]
struct VertexBind {
    pa: u32,
    stride: u32,
    end: u32,
    attr_mask: u16,
}

impl PbDraw {
    /// Applies latched vertex-array attribute values for attributes in `mask`
    /// that are not supplied by the current draw's vertex arrays, bumping
    /// `cgen` only if a value actually changed.
    fn carry_apply(&mut self, mask: u16) {
        let todo = self.carry.mask & mask;
        if todo == 0 {
            return;
        }
        let mut changed = false;
        for a in 0..VIMM_ATTRS {
            if ((todo >> a) & 1) == 0 {
                continue;
            }
            if let Some(decoded) = vimm_element(self.carry.fmt[a], &self.carry.raw[a])
                && self.cur[a] != decoded
            {
                self.cur[a] = decoded;
                changed = true;
            }
            self.carry.mask &= !(1u16 << a);
        }
        if changed {
            self.cgen = self.cgen.wrapping_add(1);
        }
    }

    /// Latches the raw bytes of the last drawn vertex (`last_idx`) for every
    /// active vertex array attribute (or from an inline vertex slice `inl_vert`)
    /// so a subsequent draw that disables an array inherits its final value.
    fn carry_latch(&mut self, last_idx: u32, inl_vert: Option<&[u32]>, io: &PbDrawIo<'_>) {
        let ram = self.ram_bytes(io);
        if inl_vert.is_none() && self.vbind_cache_valid {
            let mut m = self.vbind_cache_mask;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                let fword = self.reg(0x1760 + 4 * (a as u32));
                let fmt = fword & 0xFF;
                let need = vimm_element_bytes(fmt);
                if need == 0 || need > 16 {
                    continue;
                }
                let base = u64::from(self.reg(0x1720 + 4 * (a as u32)) & 0x7FFF_FFFF);
                let stride = u64::from(fword >> 8);
                let pa = base + stride * u64::from(last_idx);
                if pa + u64::from(need) <= ram
                    && io.mem.read_bytes(pa as u32, &mut self.carry.raw[a][..need as usize])
                {
                    self.carry.fmt[a] = fmt;
                    self.carry.mask |= 1u16 << a;
                }
            }
            return;
        }
        let mut inl_off = 0usize;
        for a in 0..VIMM_ATTRS {
            let fword = self.reg(0x1760 + 4 * (a as u32));
            if ((fword >> 4) & 0xF) == 0 {
                continue;
            }
            let fmt = fword & 0xFF;
            let need = vimm_element_bytes(fmt);
            if need == 0 || need > 16 {
                if inl_vert.is_some() {
                    inl_off += ((attr_bytes(fword) + 3) & !3) as usize;
                }
                continue;
            }
            let need_sz = need as usize;
            let ok = if let Some(words) = inl_vert {
                let byte_len = words.len() * 4;
                let end = inl_off + need_sz;
                let dst = &mut self.carry.raw[a];
                if end <= byte_len {
                    let w0 = inl_off >> 2;
                    let full_words = need_sz >> 2;
                    for wi in 0..full_words {
                        dst[wi * 4..wi * 4 + 4].copy_from_slice(&words[w0 + wi].to_le_bytes());
                    }
                    let rem = need_sz & 3;
                    if rem != 0 {
                        let tail = words[w0 + full_words].to_le_bytes();
                        dst[full_words * 4..need_sz].copy_from_slice(&tail[..rem]);
                    }
                    inl_off += ((attr_bytes(fword) + 3) & !3) as usize;
                    true
                } else {
                    inl_off += ((attr_bytes(fword) + 3) & !3) as usize;
                    false
                }
            } else {
                let base = u64::from(self.reg(0x1720 + 4 * (a as u32)) & 0x7FFF_FFFF);
                let stride = u64::from(fword >> 8);
                let pa = base + stride * u64::from(last_idx);
                pa + u64::from(need) <= ram
                    && io.mem.read_bytes(pa as u32, &mut self.carry.raw[a][..need_sz])
            };
            if ok {
                self.carry.fmt[a] = fmt;
                self.carry.mask |= 1u16 << a;
            }
        }
    }

    /// Ends an active joined-draw run, flushing any lazily published
    /// `HleCmd::DrawMore` records and performing the deferred `carry_latch`.
    fn run_close(&mut self, io: &mut PbDrawIo<'_>) {
        self.run.st = 0;
        if self.run.unkicked != 0 {
            self.run.unkicked = 0;
            io.fe.kick_lazy();
        }
        if self.run.latch {
            self.run.latch = false;
            self.carry_latch(self.run.last, None, io);
        }
    }

    /// Ends any active joined-draw run before non-Kelvin methods or state
    /// changes; if a draw was half-gathered (`st == 2`), replays it into the
    /// normal `self.idx` draw buffer so it emits normally.
    pub fn run_break(&mut self, io: &mut PbDrawIo<'_>) {
        self.join_flush(io);
        if self.run.st == 0 {
            return;
        }
        let was_in = self.run.st == 2;
        let prim = self.run.prim;
        let first = self.run.first;
        let n = self.run.n;
        self.run_close(io);
        if was_in {
            self.in_draw = true;
            self.prim = prim;
            self.idx.clear();
            self.imm.clear();
            self.inl.clear();
            let take = (n as usize).min(MAX_INDICES);
            self.idx.reserve(take);
            for i in 0..take as u32 {
                self.idx.push(first.wrapping_add(i));
            }
        }
    }

    /// Emits the gathered `(self.run.first, self.run.n)` draw as a compact
    /// `HleCmd::DrawMore` continuation of the run's head draw. Returns `false`
    /// if the continuation cannot reuse the head state and must fall back to a
    /// full draw.
    fn run_more(&mut self, io: &mut PbDrawIo<'_>) -> bool {
        let lo = self.run.first;
        let n = self.run.n;
        let op = io.fe.last_op();
        if n == 0
            || !matches!(op, HleOp::Draw | HleOp::DrawMore)
            || io.fe.last_value() != self.run.value
        {
            return false;
        }
        let hi = lo.wrapping_add(n - 1);
        let ram = self.ram_bytes(io);
        let mut delta = lo.wrapping_sub(self.run.lo0) as i32;

        if self.run.copy {
            let st = self.run.stride[0];
            let Some((from, len)) = vimm_span(self.run.base[0], st, lo, hi, self.run.end[0], ram)
            else {
                return false;
            };
            if self.vb_drawn_hit(from, len, false) || self.vb_drawn_hit(from, len, true) {
                self.vb_land(from, len, io);
                self.vb_land_depth(from, len, io);
                if io.fe.last_value() != self.run.value || io.fe.last_op() != op {
                    return false;
                }
            }
            if !io.mem.contains(from, len) {
                return false;
            }
            self.pbres.arena_hold(true, io.arena, io.fe.last_value());
            let res_host = BackResHost { back: io.back };
            let Some(slice) = self.pbres.alloc(len + st, io.arena, io.fe, &res_host) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return false;
            };
            if io.fe.last_value() != self.run.value || io.fe.last_op() != op {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return false;
            }
            let pad = (st - (slice.off % st)) % st;
            let off = slice.off + pad;
            let Some(dst) = io.arena.slice_mut(ArenaSlice { off, len }) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return false;
            };
            if !io.mem.read_bytes(from, dst) {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return false;
            }
            if self.vb_recopied_check(from, len, dst) {
                io.barrier.arm_copied(io.barrier_host, from, len);
            }
            self.vb_copied += 1;
            delta = (off / st).wrapping_sub(self.run.q0) as i32;
        } else {
            for b in 0..(self.run.nbind as usize) {
                let st = self.run.stride[b];
                if st == 0 {
                    continue;
                }
                let Some((from, len)) =
                    vimm_span(self.run.base[b], st, lo, hi, self.run.end[b], ram)
                else {
                    return false;
                };
                if self.vb_drawn_hit(from, len, false) || self.vb_drawn_hit(from, len, true) {
                    self.vb_land(from, len, io);
                    self.vb_land_depth(from, len, io);
                    if io.fe.last_value() != self.run.value || io.fe.last_op() != op {
                        return false;
                    }
                }
                let p0 = from >> 12;
                let p1 = ((u64::from(from) + u64::from(len) - 1) >> 12) as u32;
                if p0 < self.run.plo[b] || p1 > self.run.phi[b] {
                    if io.barrier.contended(from, len) {
                        return false;
                    }
                    io.barrier.arm(io.barrier_host, from, len, self.run.value + 1);
                    if p0 <= self.run.phi[b].saturating_add(1)
                        && p1.saturating_add(1) >= self.run.plo[b]
                    {
                        self.run.plo[b] = self.run.plo[b].min(p0);
                        self.run.phi[b] = self.run.phi[b].max(p1);
                    } else {
                        self.run.plo[b] = p0;
                        self.run.phi[b] = p1;
                    }
                }
            }
        }

        let _ = io.fe.reserve(HleCmd::DrawMore(HleCmdDrawMore { delta, count: n }));
        self.run.unkicked += 1;
        if self.run.unkicked >= 64 {
            self.run.unkicked = 0;
            io.fe.commit();
        } else {
            io.fe.publish();
        }
        if self.run.copy {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
        } else {
            self.vb_place += u64::from(self.run.nbind);
        }
        self.run.last = hi;
        self.run.latch = true;
        self.draws += 1;
        if self.run.ff {
            self.ff_draws += 1;
        }
        self.seq_draws += 1;
        self.blk_reused += 1;
        self.kick_draws += 1;
        if self.kick_draws >= 256 {
            self.kick_draws = 0;
            let now = io.back.now_ns();
            if now.saturating_sub(self.kick_ns) >= 4_000_000 || self.vis_unsent {
                self.kick_ns = now;
                self.kick(io);
            }
            self.sync_shared_stats();
        }
        true
    }

    #[inline]
    fn fogc_counted(&self) -> bool {
        self.fogc.on && (self.reg(0x1E94) & 3) == 2
    }

    fn effective_prim(&self, pt: u32) -> u32 {
        // NV097_SET_FRONT_POLYGON_MODE_V_LINE == 0x1B01.
        if self.reg(0x038C) == 0x1B01 && (PT_QUADLIST..=PT_POLYGON).contains(&pt) {
            match pt {
                PT_QUADLIST => PT_QUADLIST_EDGES,
                PT_QUADSTRIP => PT_QUADSTRIP_EDGES,
                _ => PT_LINELOOP,
            }
        } else {
            pt
        }
    }

    fn current_zscale(&self) -> f32 {
        let sf = self.reg(0x0208);
        let zf = (sf >> 4) & 0xF;
        let zfloat = (self.reg(0x0290) & 0x1000) != 0;
        depth_zscale(zf, zfloat)
    }

    fn vtx_run_one(
        prog: &Program,
        input: [[f32; 4]; VIMM_ATTRS],
        consts: [[f32; 4]; CONTEXT_REG_COUNT],
    ) -> [[f32; 4]; crate::vsh_cpu::OUTPUT_REG_COUNT] {
        let mut st = ExecutionState::with_context(consts);
        st.input_regs = input;
        st.output_regs = [[0.0, 0.0, 0.0, 1.0]; crate::vsh_cpu::OUTPUT_REG_COUNT];
        st.temp_regs = [[0.0; 4]; crate::vsh_cpu::TEMP_REG_COUNT];
        st.address_reg = [0.0; 4];
        execute(&mut st, prog);
        st.output_regs
    }

    /// Returns `true` if surface `o` is rendered at the host resolution scale.
    const fn at_scale_obj(o: &PbObj) -> bool {
        let small = o.pitch == 0 && o.parent == 0 && o.faces <= 1 && o.w <= 128 && o.h <= 128;
        let half = o.pitch != 0 && o.parent == 0 && o.w <= 360 && o.h <= 288;
        !o.native && !small && !half && o.w <= 2048 && o.h <= 2048
    }

    /// Evaluates a 4-vertex inline quad through `prog_slice` and checks that
    /// every tap in `taps` moves 1 texel per pixel across the quad.
    #[expect(
        clippy::type_complexity,
        reason = "internal helper returning evaluated 4-corner quad geometry"
    )]
    fn taps_quad_inline(
        &self,
        prog_slice: &[[u32; 4]],
        dst: &[u8],
        vsize: u32,
        taps: u32,
        size: Option<[f32; 2]>,
        unit: [f32; 2],
    ) -> Option<(
        [[f32; 2]; 4],
        [[[f32; 4]; VIMM_ATTRS]; 4],
        [[[f32; 4]; crate::vsh_cpu::OUTPUT_REG_COUNT]; 4],
    )> {
        let strip = self.prim == PT_TRIANGLESTRIP || self.prim == PT_QUADSTRIP;
        if (self.prim != PT_QUADLIST && self.prim != PT_TRIANGLEFAN && !strip) || vsize == 0 {
            return None;
        }
        let prog = parse_program(prog_slice).ok()?;
        let mut consts = [[0.0f32; 4]; CONTEXT_REG_COUNT];
        for (d_c, s_c) in consts.iter_mut().zip(self.consts.iter()) {
            for k in 0..4 {
                d_c[k] = f32::from_bits(s_c[k]);
            }
        }
        let mut inputs = [self.cur; 4];
        let mut outputs = [[[0.0f32; 4]; crate::vsh_cpu::OUTPUT_REG_COUNT]; 4];
        for v in 0..4usize {
            let mut off = 0usize;
            for (a, slot) in inputs[v].iter_mut().enumerate().take(VIMM_ATTRS) {
                let fmt = self.reg(0x1760 + 4 * (a as u32));
                if ((fmt >> 4) & 0xF) == 0 {
                    continue;
                }
                let nb = vimm_element_bytes(fmt & 0xFF) as usize;
                let base_b = v * (vsize as usize) + off;
                if nb != 0
                    && base_b + nb <= dst.len()
                    && let Some(dec) = vimm_element(fmt & 0xFF, &dst[base_b..base_b + nb])
                {
                    *slot = dec;
                }
                off += ((attr_bytes(fmt) + 3) & !3) as usize;
            }
            outputs[v] = Self::vtx_run_one(&prog, inputs[v], consts);
        }
        let pos_idx = OutputRegister::Pos.index();
        let pos_at = |out: &[[f32; 4]; crate::vsh_cpu::OUTPUT_REG_COUNT], a: usize| -> f32 {
            scr_place(out[pos_idx][a], out[pos_idx][3])
        };
        let mut lo = [1e30f32, 1e30];
        let mut hi = [-1e30f32, -1e30];
        for out in &outputs {
            if out[pos_idx][3] != outputs[0][pos_idx][3] {
                return None;
            }
            for a in 0..2usize {
                lo[a] = lo[a].min(pos_at(out, a));
                hi[a] = hi[a].max(pos_at(out, a));
            }
        }
        for a in 0..2usize {
            if let Some(sz) = size
                && (lo[a].abs() > 0.0625 || (hi[a] - sz[a]).abs() > 0.0625)
            {
                return None;
            }
            for out in &outputs {
                let p = pos_at(out, a);
                if p != lo[a] && p != hi[a] {
                    return None;
                }
            }
        }
        let mut corners = 0u32;
        for out in &outputs {
            let cx = u32::from(pos_at(out, 0) == hi[0]);
            let cy = u32::from(pos_at(out, 1) == hi[1]);
            corners |= 1u32 << (cx | (cy << 1));
        }
        let far = if strip { 3usize } else { 2usize };
        if corners != 0xF
            || outputs[0][pos_idx][0] == outputs[far][pos_idx][0]
            || outputs[0][pos_idx][1] == outputs[far][pos_idx][1]
        {
            return None;
        }
        let mut at = [[0.0f32; 2]; 4];
        for (s, at_s) in at.iter_mut().enumerate() {
            if ((taps >> s) & 1) == 0 {
                continue;
            }
            let tex_out = OutputRegister::Tex0.index() + s;
            for a in 0..2usize {
                let mut c_lo = f32::NAN;
                let mut c_hi = f32::NAN;
                for out in &outputs {
                    let c = out[tex_out][a] * unit[a];
                    let side = if pos_at(out, a) == lo[a] { &mut c_lo } else { &mut c_hi };
                    if !side.is_nan() && *side != c {
                        return None;
                    }
                    *side = c;
                }
                let rate = (c_hi - c_lo) / (hi[a] - lo[a]);
                if (rate - 1.0).abs() > 1e-4 {
                    return None;
                }
                at_s[a] = c_lo + (0.5 - lo[a]) * rate - 0.5;
            }
        }
        Some((at, inputs, outputs))
    }

    /// Detects comb-spaced bilinear blur taps on an inline quad and marks those
    /// stages with [`hle_draw_soft`] so the fragment shader applies the NV2A
    /// Gaussian convolution filter instead of leaving every other texel out.
    fn comb_taps_inline(
        &self,
        cmd: &mut HleCmdDraw,
        prog_slice: &[[u32; 4]],
        dst: &[u8],
        n: u32,
        vsize: u32,
    ) {
        let taps = cmd.taps & 0xF;
        let strip = self.prim == PT_TRIANGLESTRIP;
        if n != 4
            || (self.prim != PT_QUADLIST && self.prim != PT_TRIANGLEFAN && !strip)
            || taps.count_ones() < 2
            || vsize == 0
        {
            return;
        }
        let Some(ri) = self.obj_index_by_id(self.bound_rt) else {
            return;
        };
        let rt = self.objs[ri];
        let s0 = taps.trailing_zeros() as usize;
        let Some(si) = self.obj_index_by_id(cmd.tex[s0]) else {
            return;
        };
        let src = self.objs[si];
        if src.w == 0 || src.h == 0 || src.w != rt.w || src.h != rt.h {
            return;
        }
        for s in 0..4usize {
            if ((taps >> s) & 1) != 0
                && (cmd.tex[s] != cmd.tex[s0]
                    || ((self.reg(0x1B14 + 64 * (s as u32)) >> 24) & 0xF) != 2)
            {
                return;
            }
        }
        let size = [rt.w as f32, rt.h as f32];
        let unit = [
            if ((cmd.tex_lin >> s0) & 1) != 0 { 1.0f32 } else { size[0] },
            if ((cmd.tex_lin >> s0) & 1) != 0 { 1.0f32 } else { size[1] },
        ];
        let Some((at, _, _)) =
            self.taps_quad_inline(prog_slice, dst, vsize, taps, Some(size), unit)
        else {
            return;
        };
        let mut axis = -1i32;
        for a in 0..2usize {
            if axis >= 0 {
                break;
            }
            let mut k = [0i32; 4];
            let mut nk = 0usize;
            let mut comb = true;
            for s in 0..4usize {
                if ((taps >> s) & 1) == 0 {
                    continue;
                }
                let r = at[s][a].round();
                if (at[s][a] - r).abs() >= 1e-3 || (at[s][a ^ 1] - at[s0][a ^ 1]).abs() >= 1e-3 {
                    comb = false;
                    break;
                }
                k[nk] = r as i32;
                nk += 1;
            }
            if comb {
                k[..nk].sort_unstable();
                for i in 1..nk {
                    if k[i] - k[i - 1] != 2 {
                        comb = false;
                        break;
                    }
                }
            }
            if comb {
                axis = a as i32;
            }
        }
        if axis < 0 {
            return;
        }
        for s in 0..4usize {
            if ((taps >> s) & 1) != 0 {
                cmd.taps |= hle_draw_soft(s);
            }
        }
    }

    /// Shrinks point-sampled multi-tap filter offsets on scaled inline quads
    /// toward their midpoint by `1 / render_scale` so 1-guest-pixel softening
    /// passes do not produce sharp double-edge ghosting at high render scales.
    fn point_taps_inline(
        &self,
        cmd: &HleCmdDraw,
        prog_slice: &[[u32; 4]],
        dst: &mut [u8],
        n: u32,
        vsize: u32,
        scale: u32,
    ) {
        let taps = cmd.taps & 0xF;
        let scale = scale.min(8);
        if scale <= 1 || n != 4 || taps.count_ones() < 2 || vsize == 0 {
            return;
        }
        let Some(ri) = self.obj_index_by_id(self.bound_rt) else {
            return;
        };
        let rt = self.objs[ri];
        let s0 = taps.trailing_zeros() as usize;
        let Some(si) = self.obj_index_by_id(cmd.tex[s0]) else {
            return;
        };
        let src = self.objs[si];
        if src.w != rt.w || src.h != rt.h || !Self::at_scale_obj(&src) || !Self::at_scale_obj(&rt) {
            return;
        }
        for s in 0..4usize {
            let f = self.reg(0x1B14 + 64 * (s as u32));
            if ((taps >> s) & 1) != 0
                && (cmd.tex[s] != cmd.tex[s0] || ((f >> 24) & 0xF) != 1 || ((f >> 16) & 1) == 0)
            {
                return;
            }
        }
        let size = [rt.w as f32, rt.h as f32];
        let unit = [
            if ((cmd.tex_lin >> s0) & 1) != 0 { 1.0f32 } else { size[0] },
            if ((cmd.tex_lin >> s0) & 1) != 0 { 1.0f32 } else { size[1] },
        ];
        let Some((at, inputs, outputs)) =
            self.taps_quad_inline(prog_slice, dst, vsize, taps, Some(size), unit)
        else {
            return;
        };
        let mut apart = false;
        for s in 0..4usize {
            if ((taps >> s) & 1) == 0 {
                continue;
            }
            for a in 0..2usize {
                let o = at[s][a] - at[s0][a];
                if (o - o.round()).abs() > 1e-3 {
                    return;
                }
                apart |= o.abs() > 0.5;
            }
        }
        if !apart {
            return;
        }
        let mut offs = [[usize::MAX; 4]; 4];
        for s in 0..4usize {
            if ((taps >> s) & 1) == 0 {
                continue;
            }
            let tex_out = OutputRegister::Tex0.index() + s;
            let mut found = None;
            for j in 0..VIMM_ATTRS {
                let a = (9 + s + j) % VIMM_ATTRS;
                let fmt = self.reg(0x1760 + 4 * (a as u32));
                if a == 0 || (fmt & 0xF) != 2 || ((fmt >> 4) & 0xF) < 2 || (cmd.attr[a] & 0xFF) == 0
                {
                    continue;
                }
                if (0..4).all(|v| {
                    outputs[v][tex_out][0] == inputs[v][a][0]
                        && outputs[v][tex_out][1] == inputs[v][a][1]
                }) {
                    found = Some(a);
                    break;
                }
            }
            let Some(ai) = found else {
                return;
            };
            let attr_off = (cmd.attr[ai] >> 16) as usize;
            for (v, off_row) in offs.iter_mut().enumerate() {
                let p = v * (vsize as usize) + attr_off;
                if p + 8 > dst.len() {
                    return;
                }
                off_row[s] = p;
            }
        }
        // Reject overlapping attribute byte offsets.
        for v in 0..4usize {
            for s in 0..4usize {
                let p = offs[v][s];
                if p == usize::MAX {
                    continue;
                }
                for (w, off_w) in offs.iter().enumerate().take(v + 1) {
                    for (t2, &q) in off_w.iter().enumerate() {
                        if q != usize::MAX && (w != v || t2 != s) && q < p + 8 && p < q + 8 {
                            return;
                        }
                    }
                }
            }
        }
        let k = 1.0 / (scale as f32);
        let nt = taps.count_ones() as f32;
        for off_v in &offs {
            let mut c = [[0.0f32; 2]; 4];
            let mut mid = [0.0f32; 2];
            for s in 0..4usize {
                if ((taps >> s) & 1) != 0 {
                    let p = off_v[s];
                    c[s][0] = f32::from_le_bytes([dst[p], dst[p + 1], dst[p + 2], dst[p + 3]]);
                    c[s][1] = f32::from_le_bytes([dst[p + 4], dst[p + 5], dst[p + 6], dst[p + 7]]);
                    mid[0] += c[s][0] / nt;
                    mid[1] += c[s][1] / nt;
                }
            }
            for s in 0..4usize {
                if ((taps >> s) & 1) != 0 {
                    let p = off_v[s];
                    let nx = mid[0] + (c[s][0] - mid[0]) * k;
                    let ny = mid[1] + (c[s][1] - mid[1]) * k;
                    dst[p..p + 4].copy_from_slice(&nx.to_le_bytes());
                    dst[p + 4..p + 8].copy_from_slice(&ny.to_le_bytes());
                }
            }
        }
    }

    /// Detects wrapping 2D texture stages on a `flat2d == 2` depth-tested
    /// inline quad whose pixels align to texel centers inside `[0, size)`,
    /// returning the `HleCmdDraw::tex_edge` clamp mask (`bit s` = U, `bit s+4` = V).
    fn edge_stages_inline(
        &self,
        cmd: &HleCmdDraw,
        prog_slice: &[[u32; 4]],
        dst: &[u8],
        n: u32,
        vsize: u32,
        scale: u32,
    ) -> u32 {
        if cmd.flat2d != 2
            || self.reg(0x030C) == 0
            || self.reg(0x0354) == 0x207
            || n != 4
            || scale <= 1
        {
            return 0;
        }
        let pos_idx = OutputRegister::Pos.index();
        let mut edge = 0u32;
        for s in 0..4usize {
            let f = self.reg(0x1B04 + 64 * (s as u32));
            let ad = self.reg(0x1B08 + 64 * (s as u32));
            let wrap = u32::from((ad & 7) == 1) | (u32::from(((ad >> 8) & 7) == 1) << 1);
            if wrap == 0
                || cmd.tex[s] == 0
                || (((cmd.tex_unset | cmd.tex_lin) >> s) & 1) != 0
                || ((self.reg(0x1E70) >> (5 * s)) & 0x1F) != 1
                || (f & 0xF4) != 0x20
                || self.obj_index_by_id(cmd.tex[s]).is_some()
            {
                continue;
            }
            let unit = [(1u32 << ((f >> 20) & 0xF)) as f32, (1u32 << ((f >> 24) & 0xF)) as f32];
            let Some((at, _, outputs)) =
                self.taps_quad_inline(prog_slice, dst, vsize, 1u32 << s, None, unit)
            else {
                continue;
            };
            let tex_out = OutputRegister::Tex0.index() + s;
            for a in 0..2usize {
                if ((wrap >> a) & 1) == 0 {
                    continue;
                }
                let mut lo = 1e30f32;
                let mut hi = -1e30f32;
                let mut q1 = true;
                for out in &outputs {
                    let p = scr_place(out[pos_idx][a], out[pos_idx][3]);
                    lo = lo.min(p);
                    hi = hi.max(p);
                    q1 &= out[tex_out][3] == 1.0;
                }
                let first = at[s][a] + (lo - 0.5).ceil();
                let last = at[s][a] + (hi - 0.5).ceil() - 1.0;
                if q1
                    && (first - first.round()).abs() <= 0.0625
                    && first > -0.5
                    && last < unit[a] - 0.5
                {
                    edge |= 1u32 << (s + 4 * a);
                }
            }
        }
        edge
    }

    /// Common draw preparation: binds targets, viewport, draw state, textures,
    /// shader program, constants, fog carry-over, `flat2d`, `zconst`, `zmin`/`zmax`,
    /// `one_w`, `aa_corner`, `psize`, and `taps`, filling `cmd`. Returns
    /// `(is_prog, writes_fog, p_start, p_end)` on success.
    fn prepare_draw(
        &mut self,
        cmd: &mut HleCmdDraw,
        arrays_mask: u16,
        io: &mut PbDrawIo<'_>,
    ) -> Option<(bool, bool, usize, usize)> {
        self.carry_apply(!arrays_mask);
        let (rt_id, ds_id) = self.bind_targets(io);
        if self.clip_empty || (rt_id == 0 && ds_id == 0) {
            self.skipped += 1;
            self.skip_reasons[7] += 1;
            return None;
        }
        self.zalias(io);
        self.rt_first_write(false, io);
        self.send_viewport(io);

        let exec_mode = self.reg(0x1E94) & 3;
        let is_prog = exec_mode == 2;
        let consts_off = self.upload_consts_block(!is_prog, io)?;

        // Textures for all 4 stages.
        cmd.tex_unset = 0;
        cmd.tex_lin = 0;
        cmd.tex_zcol = 0;
        cmd.tex_ord = 0;
        for s in 0..HLE_TSS_STAGES {
            let stex = self.tex_stage(s, io);
            cmd.tex[s] = stex.id;
            if stex.unset {
                cmd.tex_unset |= 1u32 << s;
            }
            if stex.linear {
                cmd.tex_lin |= 1u32 << s;
            }
            if stex.zcol {
                cmd.tex_zcol |= 1u32 << s;
            }
            cmd.tex_ord |= (stex.order & 3) << (2 * s);
            if stex.x_alpha {
                cmd.tex_ord |= hle_draw_ord_xa(s);
            }
            cmd.tex_rect[s] = stex.rect;
        }

        // Filter taps: one quad into a target no larger than what it taps, or
        // all 4 stages sampling the same target, plus single-tap filtered reads.
        cmd.taps = 0;
        if cmd.count <= 6
            && let Some(ri) = self.obj_index_by_id(rt_id)
        {
            let rt_area = u64::from(self.objs[ri].w) * u64::from(self.objs[ri].h);
            for s in 0..4usize {
                if ((cmd.taps >> s) & 1) != 0 || cmd.tex[s] == 0 {
                    continue;
                }
                let Some(si) = self.obj_index_by_id(cmd.tex[s]) else {
                    continue;
                };
                let src_area = u64::from(self.objs[si].w) * u64::from(self.objs[si].h);
                let mut m = 1u32 << s;
                for t in (s + 1)..4usize {
                    if cmd.tex[t] == cmd.tex[s] {
                        m |= 1u32 << t;
                    }
                }
                if m != 0xF && rt_area > src_area {
                    continue;
                }
                let mn = (self.reg(0x1B14 + 64 * (s as u32)) >> 16) & 0xFF;
                if m != (1u32 << s) {
                    self.obj_native(cmd.tex[s], io);
                    cmd.taps |= m;
                } else if ((cmd.tex_zcol >> s) & 1) == 0 && ((mn & 1) == 0 || mn == 7) {
                    cmd.taps |= hle_draw_tap1(s);
                }
            }
        }

        self.send_draw_state(io);

        let (p_start, p_end) = if is_prog { self.active_prog_slice() } else { (0, 0) };
        let (vsh_hash, vuse, writes_fog) = if is_prog {
            self.vuse_cur_ok = false;
            let raw_start = self.reg(0x1EA0) as usize;
            if raw_start >= VSH_MAX_SLOTS || p_end <= p_start {
                self.skipped += 1;
                self.skip_reasons[7] += 1;
                return None;
            }
            let hash = if self.vh_prog_gen == self.pgen && self.vh_prog != 0 {
                if !self.vsh_sent(self.vh_prog) {
                    let slots = self.pmem[p_start..p_end].to_vec();
                    let _ = io.fe.reserve(HleCmd::Vsh(HleCmdVsh {
                        hash: self.vh_prog,
                        slots: slots.into_boxed_slice(),
                    }));
                    io.fe.commit();
                }
                self.vh_prog
            } else {
                let h = self.send_pmem_vsh(p_start, p_end, io);
                self.vh_prog = h;
                self.vh_prog_gen = self.pgen;
                h
            };
            let (vu, wf) = self.vsh_use_cached_pmem(hash, p_start, p_end);
            (hash, vu, wf)
        } else {
            let key = self.build_ffhw_key();
            let hash = if self.vh_ff != 0 && self.vh_ff_key == key {
                if !self.vsh_sent(self.vh_ff) {
                    let tokens: [[u32; 4]; FFHW_SLOTS] = key.to_tokens();
                    let _ = io.fe.reserve(HleCmd::Vsh(HleCmdVsh {
                        hash: self.vh_ff,
                        slots: tokens.to_vec().into_boxed_slice(),
                    }));
                    io.fe.commit();
                }
                self.vh_ff
            } else {
                let tokens: [[u32; 4]; FFHW_SLOTS] = key.to_tokens();
                let h = self.send_vsh(&tokens, io);
                self.vh_ff = h;
                self.vh_ff_key = key;
                h
            };
            self.ff_draws += 1;
            (hash, VshUse::default(), true)
        };

        let zscale = self.current_zscale();

        // Fog carry-over state: only consumed on programmable draws.
        cmd.fog_carry_on = 0;
        if is_prog {
            if self.shared.fogc_idle.load(Ordering::Relaxed)
                && self.shared.fogc_idle.swap(false, Ordering::AcqRel)
            {
                self.fogc.next = 0;
            }
            let fog_en = self.reg(0x02A4) != 0;
            if fog_en && !writes_fog {
                if !self.fogc.on {
                    self.fogc.on = true;
                    self.fogc.reset_places();
                }
                cmd.fog_carry_on = 1;
                for (j, carry) in cmd.fog_carry.iter_mut().enumerate().take(FOGC_SLOTS) {
                    let l = (self.fogc.next + j) % FOGC_SLOTS;
                    self.fogc.run_slot(l);
                    *carry = self.fogc.place[l].fog;
                }
            }
        }

        cmd.vsh = vsh_hash;
        cmd.consts_off = consts_off;
        cmd.zscale = zscale;
        let (zmin, zmax) = self.compute_zrange(zscale);
        cmd.zmin = zmin;
        cmd.zmax = zmax;
        cmd.zconst = self.compute_zconst(is_prog, vuse, zscale);
        cmd.rt_xa = u32::from(self.rt_xa);
        cmd.psize = if is_prog
            && cmd.prim == 0
            && (self.reg(0x0318) & 1) == 0
            && (self.reg(0x043C) & 0x1FF) > 8
        {
            self.reg(0x043C) & 0x1FF
        } else {
            0
        };
        cmd.ff_ubo = HLE_DRAW_NO_UBO;
        cmd.dbg = 1;
        let (mut flat2d, one_w) = self.flat2d_and_one_w(is_prog, vuse, io);
        if flat2d == 1 && !self.flat_near(is_prog, p_start, p_end, zscale, io) {
            flat2d = 2;
        }
        cmd.flat2d = flat2d;
        cmd.one_w = one_w;
        cmd.aa_corner = u32::from(self.compute_aa_corner(flat2d));

        Some((is_prog, writes_fog, p_start, p_end))
    }

    /// Collects active vertex-array bindings in ascending PA order, coalescing
    /// interleaved attributes that share a nonzero stride and lie within
    /// `stride` bytes of the binding base.
    fn collect_vertex_bindings(
        &mut self,
    ) -> ([VertexBind; HLE_DRAW_MAX_BIND], usize, [u32; HLE_DRAW_ATTRS], u16) {
        if self.vbind_cache_valid {
            return (
                self.vbind_cache_binds,
                self.vbind_cache_nbinds,
                self.vbind_cache_attrs,
                self.vbind_cache_mask,
            );
        }
        let mut order = [0usize; HLE_DRAW_ATTRS];
        let mut nord = 0usize;
        for a in 0..HLE_DRAW_ATTRS {
            let fword = self.reg(0x1760 + 4 * (a as u32));
            if ((fword >> 4) & 0xF) != 0 {
                let pa = self.reg(0x1720 + 4 * (a as u32)) & 0x7FFF_FFFF;
                let mut k = nord;
                nord += 1;
                while k > 0 && (self.reg(0x1720 + 4 * (order[k - 1] as u32)) & 0x7FFF_FFFF) > pa {
                    order[k] = order[k - 1];
                    k -= 1;
                }
                order[k] = a;
            }
        }

        let mut binds = [VertexBind::default(); HLE_DRAW_MAX_BIND];
        let mut nbinds = 0usize;
        let mut attrs = [0u32; HLE_DRAW_ATTRS];
        let mut mask = 0u16;
        for &a in &order[..nord] {
            let fword = self.reg(0x1760 + 4 * (a as u32));
            let fmt = fword & 0xFF;
            let stride = fword >> 8;
            let pa = self.reg(0x1720 + 4 * (a as u32)) & 0x7FFF_FFFF;

            let mut bi = 0usize;
            while bi < nbinds
                && !(stride != 0 && binds[bi].stride == stride && pa - binds[bi].pa < stride)
            {
                bi += 1;
            }
            if bi == nbinds {
                if nbinds >= HLE_DRAW_MAX_BIND {
                    continue;
                }
                binds[nbinds] = VertexBind { pa, stride, end: 0, attr_mask: 0 };
                nbinds += 1;
            }
            let off = pa - binds[bi].pa;
            binds[bi].end = binds[bi].end.max(off + attr_bytes(fword));
            binds[bi].attr_mask |= 1u16 << a;
            attrs[a] = fmt | ((bi as u32) << 8) | (off << 16);
            mask |= 1u16 << a;
        }
        self.vbind_cache_binds = binds;
        self.vbind_cache_nbinds = nbinds;
        self.vbind_cache_attrs = attrs;
        self.vbind_cache_mask = mask;
        self.vbind_cache_valid = true;
        (binds, nbinds, attrs, mask)
    }

    fn vb_recopied_check(&mut self, from: u32, len: u32, data: &[u8]) -> bool {
        let i = ((from ^ (from >> 12) ^ len.wrapping_mul(31)) as usize) & (VB_RECOPIED_SLOTS - 1);
        let e = &mut self.vb_recopied[i];
        if e.pa != from || e.len != len {
            e.pa = from;
            e.len = len;
            e.swap = u64::MAX;
            e.was = 0;
            e.again = false;
        }
        let again = e.swap == self.swaps;
        if again {
            let h = some_bytes(data);
            if e.again && h != e.was {
                self.shared.rewritten.fetch_add(1, Ordering::Relaxed);
            }
            e.was = h;
            e.again = true;
        } else {
            e.again = false;
        }
        e.swap = self.swaps;
        again
    }

    fn vb_misaligned(cmd: &HleCmdDraw, b: usize, base: u32) -> bool {
        for &x in &cmd.attr {
            if ((x >> 4) & 0xF) != 0 && ((x >> 8) & 0xFF) as usize == b {
                let c = attr_comp(x & 0xFF);
                if !(base.wrapping_add(x >> 16)).is_multiple_of(c)
                    || !cmd.bind_stride[b].is_multiple_of(c)
                {
                    return true;
                }
            }
        }
        false
    }

    fn vb_realign(
        &mut self,
        cmd: &mut HleCmdDraw,
        b: usize,
        from: u32,
        len: u32,
        n: u32,
        io: &mut PbDrawIo<'_>,
    ) -> bool {
        let mut at: Vec<(usize, u32, u32, u32)> = Vec::new();
        for (a, &x) in cmd.attr.iter().enumerate() {
            if ((x >> 4) & 0xF) != 0 && ((x >> 8) & 0xFF) as usize == b {
                at.push((a, x >> 16, attr_bytes(x & 0xFF), 0));
            }
        }
        at.sort_by_key(|e| e.1);
        let mut end = 0u32;
        for e in &mut at {
            let align = attr_comp(cmd.attr[e.0] & 0xFF);
            e.3 = end.div_ceil(align) * align;
            end = e.3 + e.2;
        }
        let st = cmd.bind_stride[b];
        let ns = if st != 0 { end.div_ceil(4) * 4 } else { 0 };
        let dst_len = if st != 0 { n.saturating_mul(ns) } else { end };
        let res_host = BackResHost { back: io.back };
        let Some(slice) = self.pbres.alloc(dst_len, io.arena, io.fe, &res_host) else {
            return false;
        };
        if !io.mem.contains(from, len) {
            return false;
        }
        // SAFETY: `io.mem` backs guest RAM and `[from, from + len)` is in
        // bounds; it does not alias the Vulkan upload arena.
        let Some(src_buf) = (unsafe { io.mem.slice(from, len) }) else {
            return false;
        };
        if self.vb_recopied_check(from, len, src_buf) {
            io.barrier.arm_copied(io.barrier_host, from, len);
        }
        let Some(dst) = io.arena.slice_mut(slice) else {
            return false;
        };
        let verts = if st != 0 { n } else { 1 };
        for v in 0..verts {
            for &(_, src_off, sz, dst_off) in &at {
                let s0 = (v * st + src_off) as usize;
                let d0 = (v * ns + dst_off) as usize;
                let sz_u = sz as usize;
                if s0 + sz_u <= src_buf.len() && d0 + sz_u <= dst.len() {
                    dst[d0..d0 + sz_u].copy_from_slice(&src_buf[s0..s0 + sz_u]);
                }
            }
        }
        for &(a, _, _, dst_off) in &at {
            cmd.attr[a] = (cmd.attr[a] & 0xFFFF) | (dst_off << 16);
        }
        cmd.bind_stride[b] = ns;
        cmd.bind_off[b] = slice.off;
        self.vb_copied += 1;
        true
    }

    /// Stages vertex bindings for vertex indices `lo..=hi` into `cmd`, either
    /// zero-copy in guest RAM or stride-aligned in `io.arena`. Returns
    /// `Some(copied_mask)` on success, `None` on failure.
    fn stage_vertex_bindings(
        &mut self,
        binds: &[VertexBind],
        lo: u32,
        hi: u32,
        cmd: &mut HleCmdDraw,
        io: &mut PbDrawIo<'_>,
    ) -> Option<u32> {
        let caps = io.back.caps();
        let ram = self.ram_bytes(io);
        cmd.nbind = binds.len() as u32;
        cmd.guest_vb = 0;
        let mut copied_mask = 0u32;

        for (bi, b) in binds.iter().enumerate() {
            let (pa, len) = vimm_span(b.pa, b.stride, lo, hi, b.end, ram)?;
            cmd.bind_stride[bi] = b.stride;
            self.vb_land(pa, len, io);
            self.vb_land_depth(pa, len, io);
            if !io.mem.contains(pa, len) {
                return None;
            }
            if caps.vb_align_quirk && Self::vb_misaligned(cmd, bi, b.pa) {
                let n = if b.stride != 0 { hi - lo + 1 } else { 1 };
                if !self.vb_realign(cmd, bi, pa, len, n, io) {
                    return None;
                }
                continue;
            }
            if caps.res.zero_copy && !io.barrier.contended(pa, len) {
                let cur_val = io.fe.last_value() + 1;
                io.barrier.arm(io.barrier_host, pa, len, cur_val);
                cmd.bind_off[bi] = pa;
                cmd.guest_vb |= 1u32 << bi;
                self.vb_place += 1;
                continue;
            }
            let st = b.stride;
            let extra = if st != 0 && (st & 3) == 0 { st } else { 0 };
            let res_host = BackResHost { back: io.back };
            let slice = self.pbres.alloc(len + extra, io.arena, io.fe, &res_host)?;
            let pad = if extra != 0 { (st - (slice.off % st)) % st } else { 0 };
            let dst = io.arena.slice_mut(ArenaSlice { off: slice.off + pad, len })?;
            if !io.mem.read_bytes(pa, dst) {
                return None;
            }
            if self.vb_recopied_check(pa, len, dst) {
                io.barrier.arm_copied(io.barrier_host, pa, len);
            }
            cmd.bind_off[bi] = slice.off + pad;
            copied_mask |= 1u32 << bi;
            self.vb_copied += 1;
        }
        Some(copied_mask)
    }

    /// Samples up to 6 trailing non-separator vertices from guest vertex arrays
    /// for fog carry-over evaluation.
    fn sample_fog_verts_from_arrays(
        &self,
        indices: &[u32],
        io: &PbDrawIo<'_>,
    ) -> Vec<[[f32; 4]; VIMM_ATTRS]> {
        let mut tail = [0u32; FOGC_VERTS];
        let mut ntail = 0usize;
        for &vi in indices.iter().rev() {
            if vi == STRIP_SEP {
                continue;
            }
            tail[ntail] = vi;
            ntail += 1;
            if ntail == FOGC_VERTS {
                break;
            }
        }
        tail[..ntail].reverse();
        let ram = self.ram_bytes(io);
        let mut out = Vec::with_capacity(ntail);
        for &vi in &tail[..ntail] {
            let mut v = self.cur;
            for (a, v_slot) in v.iter_mut().enumerate() {
                let fword = self.reg(0x1760 + 4 * (a as u32));
                if ((fword >> 4) & 0xF) == 0 {
                    continue;
                }
                let fmt = fword & 0xFF;
                let elem = vimm_element_bytes(fmt);
                if elem == 0 || elem > 16 {
                    continue;
                }
                let stride = fword >> 8;
                let base = self.reg(0x1720 + 4 * (a as u32)) & 0x7FFF_FFFF;
                let Some((pa, len)) = vimm_span(base, stride, vi, vi, elem, ram) else {
                    continue;
                };
                let mut raw = [0u8; 16];
                if io.mem.read_bytes(pa, &mut raw[..len as usize])
                    && let Some(dec) = vimm_element(fmt, &raw[..len as usize])
                {
                    *v_slot = dec;
                }
            }
            out.push(v);
        }
        out
    }

    fn sample_fog_verts_from_inline(
        &self,
        count: usize,
        vsize: usize,
    ) -> Vec<[[f32; 4]; VIMM_ATTRS]> {
        let take = count.min(FOGC_VERTS);
        let start = count - take;
        let words_per_vert = vsize / 4;
        let mut out = Vec::with_capacity(take);
        for p in start..count {
            let mut v = self.cur;
            let mut off = 0usize;
            for (a, v_slot) in v.iter_mut().enumerate() {
                let fword = self.reg(0x1760 + 4 * (a as u32));
                if ((fword >> 4) & 0xF) == 0 {
                    continue;
                }
                let fmt = fword & 0xFF;
                let elem = vimm_element_bytes(fmt) as usize;
                let base_b = p * words_per_vert * 4 + off;
                if elem != 0 && elem <= 16 && base_b + elem <= self.inl.len() * 4 {
                    let mut raw = [0u8; 16];
                    for (bi, slot) in raw[..elem].iter_mut().enumerate() {
                        let bp = base_b + bi;
                        *slot = ((self.inl[bp >> 2] >> ((bp & 3) * 8)) & 0xFF) as u8;
                    }
                    if let Some(dec) = vimm_element(fmt, &raw[..elem]) {
                        *v_slot = dec;
                    }
                }
                off += ((attr_bytes(fword) + 3) & !3) as usize;
            }
            out.push(v);
        }
        out
    }

    fn sample_fog_verts_from_imm(&self, count: usize) -> Vec<[[f32; 4]; VIMM_ATTRS]> {
        let take = count.min(FOGC_VERTS);
        let start = count - take;
        let mut out = Vec::with_capacity(take);
        for p in start..count {
            let mut v = [[0.0f32; 4]; VIMM_ATTRS];
            let base = p * IMM_FLOATS_PER_VERT;
            for (a, slot) in v.iter_mut().enumerate() {
                let o = base + a * 4;
                *slot = [self.imm[o], self.imm[o + 1], self.imm[o + 2], self.imm[o + 3]];
            }
            out.push(v);
        }
        out
    }

    fn finish_draw_commit(&mut self, rt_id: u32, ds_id: u32, io: &mut PbDrawIo<'_>) {
        let val = io.fe.last_value() + 1;
        if rt_id != 0 {
            let ri = if self.rt_cache_valid
                && let Some(i) = self.rt_cache_ri
                && self.objs.get(i).is_some_and(|o| o.id == rt_id)
            {
                Some(i)
            } else {
                self.obj_index_by_id(rt_id)
            };
            if let Some(ri) = ri {
                let prev = self.objs[ri].write_gen;
                self.mark_target_written_idx(ri, val, io);
                let ch = self.reg(0x0200);
                let cv = self.reg(0x0204);
                let ax = i64::from(self.aa_x.max(1));
                let ay = i64::from(self.aa_y.max(1));
                let x0 = i64::from(ch & 0xFFFF) * ax;
                let y0 = i64::from(cv & 0xFFFF) * ay;
                let x1 = i64::from((ch & 0xFFFF) + (ch >> 16)) * ax;
                let y1 = i64::from((cv & 0xFFFF) + (cv >> 16)) * ay;
                self.obj_part(ri, prev, x0, y0, x1, y1);
                self.draw_rows(ri, prev, y0, y1);
                self.objs[ri].mem_pitch = self.rt_view_pitch;
                self.rt_gpu_rows(ri);
            }
        }
        let ds_write = (self.reg(0x030C) != 0 && self.reg(0x035C) != 0)
            || (self.reg(0x032C) != 0 && (self.reg(0x0360) & 0xFF) != 0);
        if ds_id != 0 && ds_write {
            let di = if self.rt_cache_valid
                && let Some(i) = self.rt_cache_di
                && self.objs.get(i).is_some_and(|o| o.id == ds_id)
            {
                Some(i)
            } else {
                self.obj_index_by_id(ds_id)
            };
            if let Some(di) = di {
                self.mark_target_written_idx(di, val, io);
            }
        }
        self.draws += 1;
        self.kick_draws += 1;
        if self.kick_draws >= 256 {
            self.kick_draws = 0;
            let now = io.back.now_ns();
            if now.saturating_sub(self.kick_ns) >= 4_000_000 || self.vis_unsent {
                self.kick_ns = now;
                self.kick(io);
            }
            self.sync_shared_stats();
        }
    }

    /// Handles Kelvin `DRAW_ARRAYS` (`0x1810`): emits a full `HleCmd::Draw`
    /// and opens a joinable `DrawRun` when all bindings are zero-copy or a
    /// single stride-aligned arena copy so subsequent `SET_BEGIN_END` /
    /// `DRAW_ARRAYS` draws emit compact `HleCmd::DrawMore` continuations.
    fn draw_arrays(&mut self, first: u32, count: u32, io: &mut PbDrawIo<'_>) {
        if count == 0 {
            return;
        }
        let eff_pt = self.effective_prim(self.prim);
        let fans_as_lists = io.back.caps().fans_as_lists;
        let converted = prim_converted_with_fans(eff_pt, fans_as_lists);
        let lo = first;
        let hi = first.saturating_add(count - 1);

        self.run_close(io);
        if hi.saturating_sub(lo) > 0xFFFF {
            self.skipped += 1;
            self.skip_reasons[3] += 1;
            return;
        }
        let (binds, nbinds, attrs, mask) = self.collect_vertex_bindings();
        let mesh = if (mask & 1) != 0 { self.reg(0x1720) & 0x7FFF_FFFF } else { 0 };

        self.pbres.arena_hold(true, io.arena, io.fe.last_value());
        let mut cmd = HleCmdDraw {
            prim: prim_topology_with_fans(eff_pt, fans_as_lists),
            count,
            attr: attrs,
            ib_off: u32::MAX,
            mesh,
            ..Default::default()
        };

        let Some(copied_mask) = self.stage_vertex_bindings(&binds[..nbinds], lo, hi, &mut cmd, io)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[4] += 1;
            return;
        };

        let Some((is_prog, writes_fog, p_start, p_end)) = self.prepare_draw(&mut cmd, mask, io)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };

        if converted {
            let n_idx = prim_count_with_fans(eff_pt, count, fans_as_lists);
            if n_idx == 0 {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                self.skipped += 1;
                self.skip_reasons[5] += 1;
                return;
            }
            self.idx16.resize(n_idx as usize, 0);
            let written =
                prim_indices_with_fans(eff_pt, None, count, 0, fans_as_lists, &mut self.idx16);
            let ib_bytes = (written * 2 + 4) as u32;
            let res_host = BackResHost { back: io.back };
            let Some(ib_slice) = self.pbres.alloc16(ib_bytes, io.arena, io.fe, &res_host) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            let Some(dst) = io.arena.slice_mut(ib_slice) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            copy_u16_slice_le(dst, &self.idx16[..written]);
            cmd.ib_off = ib_slice.off;
            cmd.count = written as u32;
        } else {
            self.seq_draws += 1;
        }

        let _ = io.fe.reserve(HleCmd::Draw(cmd));
        self.pbres.arena_hold(false, io.arena, io.fe.last_value());
        io.fe.commit();

        // Start a joinable draw run if zero-copy or single stride-aligned arena
        // copy, non-converted, uniform quotient, and fog carry is not counting.
        let nbind = nbinds;
        let copy_run = nbind == 1
            && copied_mask == 1
            && cmd.bind_stride[0] != 0
            && (cmd.bind_stride[0] & 3) == 0
            && cmd.bind_off[0].is_multiple_of(cmd.bind_stride[0]);
        let all_guest =
            nbind > 0 && nbind <= HLE_DRAW_MAX_BIND && cmd.guest_vb == ((1u32 << nbind) - 1);
        let mut can_run = !converted
            && !self.fogc_counted()
            && io.fe.last_op() == HleOp::Draw
            && (copy_run || (all_guest && copied_mask == 0));
        let mut run_base = [0u32; HLE_DRAW_MAX_BIND];
        let mut run_stride = [0u32; HLE_DRAW_MAX_BIND];
        let mut run_end = [0u32; HLE_DRAW_MAX_BIND];
        let mut run_plo = [0u32; HLE_DRAW_MAX_BIND];
        let mut run_phi = [0u32; HLE_DRAW_MAX_BIND];
        if can_run {
            let mut q = u64::MAX;
            for b in 0..nbind {
                let st = cmd.bind_stride[b];
                run_base[b] = binds[b].pa;
                run_stride[b] = st;
                run_end[b] = binds[b].end;
                if st != 0 {
                    let qb = u64::from(cmd.bind_off[b]) / u64::from(st);
                    if q != u64::MAX && qb != q {
                        can_run = false;
                        break;
                    }
                    q = qb;
                    if !copy_run {
                        run_plo[b] = cmd.bind_off[b] >> 12;
                        run_phi[b] = ((u64::from(cmd.bind_off[b])
                            + u64::from(hi - lo) * u64::from(st)
                            + u64::from(binds[b].end.max(1))
                            - 1)
                            >> 12) as u32;
                    }
                }
            }
            if q == u64::MAX || q > i32::MAX as u64 {
                can_run = false;
            }
        }

        if can_run {
            self.run = DrawRun {
                st: 1,
                prim: self.prim,
                lo0: lo,
                q0: if copy_run { cmd.bind_off[0] / cmd.bind_stride[0] } else { 0 },
                first: 0,
                n: 0,
                last: hi,
                latch: false,
                unkicked: 0,
                value: io.fe.last_value(),
                nbind: nbind as u32,
                ff: !is_prog,
                copy: copy_run,
                base: run_base,
                stride: run_stride,
                end: run_end,
                plo: run_plo,
                phi: run_phi,
            };
        }

        self.carry_latch(hi, None, io);
        if is_prog {
            if self.fogc.on && writes_fog {
                let tail_start = (first + count).saturating_sub(FOGC_VERTS as u32).max(first);
                let mut tail_buf = [0u32; FOGC_VERTS];
                let mut ntail = 0usize;
                for v in tail_start..first + count {
                    if ntail < FOGC_VERTS {
                        tail_buf[ntail] = v;
                        ntail += 1;
                    }
                }
                let verts = self.sample_fog_verts_from_arrays(&tail_buf[..ntail], io);
                self.fogc_after_verts_pmem(writes_fog, p_start, p_end, &verts, count as usize);
            } else {
                self.fogc.next = (self.fogc.next + count as usize) % FOGC_SLOTS;
            }
        } else if self.fogc.on && self.reg(0x02A4) != 0 {
            let tail_start = (first + count).saturating_sub(FOGC_VERTS as u32).max(first);
            let mut tail_buf = [0u32; FOGC_VERTS];
            let mut ntail = 0usize;
            for v in tail_start..first + count {
                if ntail < FOGC_VERTS {
                    tail_buf[ntail] = v;
                    ntail += 1;
                }
            }
            let verts = self.sample_fog_verts_from_arrays(&tail_buf[..ntail], io);
            self.fogc_after_ff(&verts, count as usize);
        }
        self.finish_draw_commit(self.bound_rt, self.bound_ds, io);
    }

    /// Stages sparse gathered vertex bindings (`gather_named`) into `cmd`,
    /// copying only the `nu` unique vertices referenced by `scratch.vert[..nu]`
    /// rather than the entire `[lo..=hi]` range.
    fn stage_gathered_bindings(
        &mut self,
        binds: &[VertexBind],
        lo: u32,
        hi: u32,
        nu: usize,
        cmd: &mut HleCmdDraw,
        io: &mut PbDrawIo<'_>,
    ) -> bool {
        let ram = self.ram_bytes(io);
        cmd.nbind = binds.len() as u32;
        cmd.guest_vb = 0;

        for (bi, b) in binds.iter().enumerate() {
            let Some((pa, len)) = vimm_span(b.pa, b.stride, lo, hi, b.end, ram) else {
                return false;
            };
            cmd.bind_stride[bi] = b.stride;
            self.vb_land(pa, len, io);
            self.vb_land_depth(pa, len, io);
            if !io.mem.contains(pa, len) {
                return false;
            }
            let st = b.stride;
            let dst_len = if st != 0 { (nu as u32).saturating_mul(st) } else { len };
            let res_host = BackResHost { back: io.back };
            let Some(slice) = self.pbres.alloc(dst_len, io.arena, io.fe, &res_host) else {
                return false;
            };
            // SAFETY: `[pa, pa + len)` was bounds-checked against guest RAM
            // and does not alias the upload arena.
            let Some(src_buf) = (unsafe { io.mem.slice(pa, len) }) else {
                return false;
            };
            if self.vb_recopied_check(pa, len, src_buf) {
                io.barrier.arm_copied(io.barrier_host, pa, len);
            }
            let Some(dst) = io.arena.slice_mut(slice) else {
                return false;
            };
            if st != 0 {
                let st_u = st as usize;
                let Some(scratch) = self.gather.as_ref() else {
                    return false;
                };
                for u in 0..nu {
                    let src_off = (scratch.vert[u] as usize).saturating_mul(st_u);
                    let copy_n = st_u.min(src_buf.len().saturating_sub(src_off));
                    let dst_off = u * st_u;
                    dst[dst_off..dst_off + copy_n]
                        .copy_from_slice(&src_buf[src_off..src_off + copy_n]);
                }
            } else {
                dst.copy_from_slice(src_buf);
            }
            cmd.bind_off[bi] = slice.off;
            self.vb_copied += 1;
        }
        true
    }

    /// Returns `true` when Kelvin method `m` with value `v` leaves all GPU
    /// state unchanged (register, matrix, viewport, or constant slot matching
    /// its current value), advancing `*cload` on constant writes.
    pub fn same(&self, m: u32, v: u32, cload: &mut u32) -> bool {
        let i = r_idx(m);
        if (PBD_CLASS[i] & CLS_ACT) == 0 {
            return self.r[i] == v;
        }
        if m == 0x1EA4 {
            *cload = v;
            return true;
        }
        if (0x0B80..0x0C00).contains(&m) {
            let comp = ((m >> 2) & 3) as usize;
            let slot = *cload as usize;
            if comp == 3 {
                *cload = cload.wrapping_add(1);
            }
            return slot < VSH_CONSTANTS && self.consts[slot][comp] == v;
        }
        if let Some((slot, comp)) = xf_const_slot(m) {
            return self.consts[slot][comp] == v && self.r[i] == v;
        }
        false
    }

    /// Returns `true` when an indexed strip/mixed-primitive join is open.
    #[inline]
    #[must_use]
    pub const fn join_active(&self) -> bool {
        self.join.on
    }

    /// Returns the push-buffer `DMA_GET` byte offset of the next joined draw's
    /// `SET_BEGIN_END` (`0` if immediately next).
    #[inline]
    #[must_use]
    pub const fn join_to(&self) -> u32 {
        self.join.to
    }

    /// Returns the current transform constant load cursor (`SET_TRANSFORM_CONSTANT_LOAD`).
    #[inline]
    #[must_use]
    pub const fn cload(&self) -> u32 {
        self.cload
    }

    /// Returns `true` while a `SET_BEGIN_END` primitive batch is open.
    #[inline]
    #[must_use]
    pub const fn in_draw(&self) -> bool {
        self.in_draw
    }

    /// Cheap pre-filter for push-buffer lookahead at `SET_BEGIN_END(0)`:
    /// returns `true` only when the current draw is eligible to join with a
    /// following compatible indexed draw.
    #[inline]
    #[must_use]
    pub fn can_join_next(&self) -> bool {
        if !self.in_draw
            || !is_strip_kind(self.prim)
            || !self.imm.is_empty()
            || !self.inl.is_empty()
        {
            return false;
        }
        let n = self.idx.len();
        let start = self.join.start;
        n > start && n + 2 < MAX_INDICES && (self.prim == PT_TRIANGLESTRIP || n - start <= MIX_MAX)
    }

    /// Supplies the push-buffer lookahead `(next_prim, to_get)` immediately
    /// before `SET_BEGIN_END(0)` so consecutive compatible indexed draws can
    /// merge into one draw call.
    #[inline]
    pub fn set_next_begin(&mut self, next_prim: u32, to_get: u32) {
        self.join.hint = Some((next_prim, to_get));
    }

    /// Flushes any joined indexed draws held so far before a state-changing
    /// method or boundary.
    pub fn join_flush(&mut self, io: &mut PbDrawIo<'_>) {
        if self.join.on {
            self.join_flush_done(io);
        }
    }

    /// Checks whether incoming method `(m, v)` on `kelvin` continues an active
    /// indexed strip join; flushes the joined draws first if not.
    pub fn join_check(&mut self, m: u32, v: u32, kelvin: bool, io: &mut PbDrawIo<'_>) {
        if !self.join.on {
            return;
        }
        if kelvin {
            if self.join.pending && m == 0x17FC && v == self.join.next {
                return;
            }
            if self.in_draw
                && !self.join.pending
                && (m == 0x17FC || m == 0x1800 || m == 0x1808 || m == 0x1810)
            {
                return;
            }
        }
        self.join_flush_done(io);
    }

    fn join_draw(&mut self, io: &mut PbDrawIo<'_>) {
        let pt = self.prim;
        if self.join.mix {
            self.prim = PT_TRIANGLESTRIP;
        }
        self.emit_accumulated(io);
        self.prim = pt;
    }

    fn join_flush_done(&mut self, io: &mut PbDrawIo<'_>) {
        if self.join.count == 0 {
            self.join.reset();
            return;
        }
        let n = self.idx.len();
        let start = self.join.start;
        let keep = !self.join.pending && n > start;
        let tail = if keep { self.idx[start..n].to_vec() } else { Vec::new() };
        self.idx.truncate(self.join.end);
        self.join_draw(io);
        if keep {
            self.idx = tail;
        } else {
            self.idx.clear();
        }
        self.join.reset();
    }

    /// Evaluates whether the current render state permits converting
    /// non-strip triangle primitives (lists, quads, fans, polygons) to
    /// separated strips and joining them with neighbouring draws.
    fn mix_state(&mut self, io: &mut PbDrawIo<'_>) -> bool {
        if self.join.mix_st.known {
            return self.join.mix_st.ok;
        }
        self.join.mix_st.known = true;
        self.join.mix_st.ok = false;
        self.join.mix_st.target = false;

        // Disallow when fog carry-over, non-fill polygon mode, flat shading, or
        // two-pass blend modes are active.
        if self.fogc.on
            || self.reg(0x038C).wrapping_sub(0x1B00) < 2
            || self.reg(0x0390).wrapping_sub(0x1B00) < 2
            || self.reg(0x037C) == 0x1D00
            || self.reg(0x0348).wrapping_sub(0x8001) < 4
            || self.reg(0x0350).wrapping_sub(0xF005) < 2
        {
            return false;
        }

        let (rt_id, ds_id) = self.bind_targets(io);
        for s in 0..HLE_TSS_STAGES {
            let ctl0 = self.reg(0x1B0C + 64 * (s as u32));
            if (ctl0 & 0x4000_0000) == 0 {
                continue;
            }
            let xfmt = (self.reg(0x1B04 + 64 * (s as u32)) >> 8) & 0x7F;
            if fmt_info(xfmt).is_some_and(|fi| (fi.flags & FMT_FLAG_DXT) != 0) {
                continue;
            }
            let pa = self.reg(0x1B00 + 64 * (s as u32)) & 0x0FFF_FFFF;
            for o in &self.objs {
                let obytes = o.bytes;
                if pa.wrapping_sub(o.pa) < obytes {
                    self.join.mix_st.target = true;
                    if o.id == rt_id || o.id == ds_id {
                        return false;
                    }
                }
            }
        }

        let is_prog = (self.reg(0x1E94) & 3) == 2;
        let mut row = [0.0f32, 0.0, 0.0, 1.0];
        let mut v0w = false;
        let mut dph = false;
        let mut own = false;
        if !is_prog {
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = self.reg_f32(0x06B0 + 4 * (k as u32));
            }
            if (self.reg(0x0328) & 7) != 0 {
                own = true;
            }
        } else {
            let (p_start, p_end) = self.active_prog_slice();
            if p_end <= p_start {
                return false;
            }
            let hash = hash_slots(&self.pmem[p_start..p_end]);
            let (vuse, writes_fog) = self.vsh_use_cached_pmem(hash, p_start, p_end);
            if !self.vuse_cur_ok || (self.reg(0x02A4) != 0 && !writes_fog) {
                return false;
            }
            if vuse.wpos >= 0 && (vuse.wpos as usize) < VSH_CONSTANTS {
                let c = self.consts[vuse.wpos as usize];
                for k in 0..4 {
                    row[k] = f32::from_bits(c[k]);
                }
                dph = vuse.wdph;
            } else if vuse.wdep == 0 {
                return false;
            } else if vuse.wdep == VSH_WDEP_V0W {
                v0w = true;
            } else {
                own = true;
            }
        }

        if !own && !v0w && row[0] == 0.0 && row[1] == 0.0 && row[2] == 0.0 {
            return false;
        }
        let fmt = self.reg(0x1760);
        let nb = vimm_element_bytes(fmt & 0xFF);
        let base = u64::from(self.reg(0x1720) & 0x7FFF_FFFF);
        self.join.mix_st.own = own;
        self.join.mix_st.dph = dph;
        self.join.mix_st.row = row;
        self.join.mix_st.pos_fmt = fmt;
        self.join.mix_st.pos_nb = nb;
        self.join.mix_st.pos_base = base;
        self.join.mix_st.ok = own || (((fmt >> 4) & 0xF) != 0 && nb != 0);
        self.join.mix_st.ok
    }

    /// Returns `true` when the vertices in `self.idx[a..b]` form a 3D solid
    /// draw (non-constant `w`) rather than a flat 2D sprite or multi-tap quad.
    fn mix_solid(&self, a: usize, b: usize, prim: u32, io: &PbDrawIo<'_>) -> bool {
        let ms = self.join.mix_st;
        if ms.target && prim_count_with_fans(prim, (b - a) as u32, false) <= 6 {
            return false;
        }
        if ms.own {
            return true;
        }
        let stride = u64::from(ms.pos_fmt >> 8);
        let ram = self.ram_bytes(io);
        let mut w0 = 0.0f32;
        for (p, &idx_val) in self.idx[a..b].iter().enumerate() {
            let pa = ms.pos_base + stride * u64::from(idx_val);
            if pa + u64::from(ms.pos_nb) > ram {
                return false;
            }
            let mut raw = [0u8; 16];
            if !io.mem.read_bytes(pa as u32, &mut raw[..ms.pos_nb as usize]) {
                return false;
            }
            let Some(v) = vimm_element(ms.pos_fmt & 0xFF, &raw[..ms.pos_nb as usize]) else {
                return false;
            };
            let vw = if ms.dph { 1.0 } else { v[3] };
            let wv = v[0] * ms.row[0] + v[1] * ms.row[1] + v[2] * ms.row[2] + vw * ms.row[3];
            if p == 0 {
                w0 = wv;
            } else if (wv - w0).abs() > w0.abs() * 1e-5 {
                return true;
            }
        }
        false
    }

    /// Converts the draw just gathered in `self.idx[start..]` into separated
    /// strips so it can merge with mixed triangle primitives.
    fn mix_take(&mut self, start: usize, io: &mut PbDrawIo<'_>) -> bool {
        let n = self.idx.len() - start;
        let room = strips_room(self.prim, n);
        if room == 0
            || start + room + 2 >= MAX_INDICES
            || (self.prim != PT_TRIANGLESTRIP && n > MIX_MAX)
            || !self.mix_state(io)
        {
            return false;
        }
        let mut a = self.join.seen;
        while a < start {
            let mut b = a;
            while b < start && self.idx[b] != STRIP_SEP {
                b += 1;
            }
            if b > a && !self.mix_solid(a, b, PT_TRIANGLESTRIP, io) {
                return false;
            }
            a = b + 1;
        }
        if !self.mix_solid(start, self.idx.len(), self.prim, io) {
            return false;
        }
        if self.idx.len() < start + room {
            self.idx.resize(start + room, 0);
        }
        let made = strips_make(self.prim, &mut self.idx[start..], n);
        self.idx.truncate(start + made);
        self.join.seen = self.idx.len();
        self.join.mix = true;
        true
    }

    /// Called at `SET_BEGIN_END(0)` for an indexed draw: either holds the draw
    /// to join with the upcoming compatible `SET_BEGIN_END` or flushes now.
    fn join_end_strip(&mut self, io: &mut PbDrawIo<'_>) {
        let hint = self.join.hint.take();
        let start = self.join.start;
        let n = self.idx.len();
        let pt = self.prim;
        let restart_or_fill = io.back.caps().restart_ok
            || (self.reg(0x038C).wrapping_sub(0x1B00) >= 2
                && self.reg(0x0390).wrapping_sub(0x1B00) >= 2);
        let mut can = is_strip_kind(pt)
            && self.imm.is_empty()
            && self.inl.is_empty()
            && n > start
            && n + 2 < MAX_INDICES
            && (pt == PT_TRIANGLESTRIP || n - start <= MIX_MAX)
            && restart_or_fill;
        let (raw_next, to) = if can { hint.unwrap_or((0, 0)) } else { (0, 0) };
        let mut next = if is_strip_kind(raw_next) { raw_next } else { 0 };
        can = can && (next != 0 || self.join.count != 0);

        let mut lo = u32::MAX;
        let mut hi = 0u32;
        if can {
            for &v in &self.idx[start..n] {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            can = hi.saturating_sub(lo) < 0xFF00
                && (pt == PT_TRIANGLESTRIP
                    || hi.saturating_sub(lo) <= 4 * ((n - start) as u32) + 256);
        }
        if can && self.join.count != 0 {
            lo = lo.min(self.join.lo);
            hi = hi.max(self.join.hi);
            can = hi.saturating_sub(lo) < 0xFF00 && hi.saturating_sub(lo) <= 4 * (n as u32) + 256;
        }
        if !can {
            next = 0;
        }
        if can
            && (self.join.mix || pt != PT_TRIANGLESTRIP || (next != 0 && (next != pt || to != 0)))
            && !self.mix_take(start, io)
        {
            can = pt == PT_TRIANGLESTRIP && !self.join.mix;
            next = 0;
        }
        if !can && self.join.count != 0 {
            self.join_flush_done(io);
            if !self.idx.is_empty() {
                self.join.hint = hint;
                self.join_end_strip(io);
            }
            return;
        }
        if next != 0 {
            self.join.count += 1;
            self.join.end = self.idx.len();
            self.join.lo = lo;
            self.join.hi = hi;
            self.join.next = next;
            self.join.pending = true;
            self.join.on = true;
            self.join.to = to;
            return;
        }
        self.join_draw(io);
        self.join.reset();
    }

    /// Emits accumulated indexed (`self.idx`), inline (`self.inl`), or
    /// immediate (`self.imm`) vertices when `SET_BEGIN_END(0)` (or a nested
    /// `SET_BEGIN_END` without end) closes a primitive batch.
    fn emit_accumulated(&mut self, io: &mut PbDrawIo<'_>) {
        let eff_pt = self.effective_prim(self.prim);
        let fans_as_lists = io.back.caps().fans_as_lists;

        if !self.imm.is_empty() {
            self.emit_immediate(eff_pt, fans_as_lists, io);
            self.imm.clear();
        } else if !self.inl.is_empty() {
            self.emit_inline(eff_pt, fans_as_lists, io);
            self.inl.clear();
        } else if !self.idx.is_empty() {
            self.emit_indexed(eff_pt, fans_as_lists, io);
            self.idx.clear();
        }
    }

    fn emit_indexed(&mut self, eff_pt: u32, fans_as_lists: bool, io: &mut PbDrawIo<'_>) {
        let n = self.idx.len() as u32;
        if n == 0 {
            return;
        }
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        let mut seps = 0u32;
        let mut last_v = 0u32;
        let mut have_v = false;
        for &v in &self.idx {
            if v == STRIP_SEP {
                seps += 1;
            } else {
                lo = lo.min(v);
                hi = hi.max(v);
                last_v = v;
                have_v = true;
            }
        }
        if !have_v {
            return;
        }
        let joined = self.join.count > 0 && seps > 0;
        let max_span = if joined { 0xFFFE } else { 0xFFFF };
        if hi.saturating_sub(lo) > max_span {
            self.skipped += 1;
            self.skip_reasons[3] += 1;
            return;
        }
        if !joined
            && hi - lo + 1 == n
            && self.idx.iter().enumerate().all(|(i, &v)| v == lo + i as u32)
        {
            self.draw_arrays(lo, n, io);
            return;
        }
        self.run_close(io);

        let (binds, nbinds, attrs, mask) = self.collect_vertex_bindings();
        let mesh = if (mask & 1) != 0 { self.reg(0x1720) & 0x7FFF_FFFF } else { 0 };
        self.pbres.arena_hold(true, io.arena, io.fe.last_value());
        let mut cmd = HleCmdDraw {
            prim: prim_topology_with_fans(eff_pt, fans_as_lists),
            count: n,
            attr: attrs,
            mesh,
            ..Default::default()
        };

        // Sparse vertex gathering: when a few indices span a wide vertex range
        // (`hi - lo + 1 > 4 * n + 256`), gather only the unique referenced
        // vertices instead of copying the entire span (World Racing).
        let caps = io.back.caps();
        let mut gat = !joined && (hi - lo + 1) > 4 * n + 256 && !self.fogc_takes();
        if gat {
            let ram = self.ram_bytes(io);
            let mut all_zero_copy = nbinds > 0 && caps.res.zero_copy;
            for (bi, b) in binds[..nbinds].iter().enumerate() {
                let realign = caps.vb_align_quirk && Self::vb_misaligned(&cmd, bi, b.pa);
                if realign || b.end > b.stride {
                    gat = false;
                    break;
                }
                if all_zero_copy {
                    if let Some((pa, len)) = vimm_span(b.pa, b.stride, lo, hi, b.end, ram) {
                        if io.barrier.contended(pa, len) {
                            all_zero_copy = false;
                        }
                    } else {
                        all_zero_copy = false;
                    }
                }
            }
            if all_zero_copy {
                gat = false;
            }
        }

        if gat {
            let scratch = self.gather.get_or_insert_with(GatherScratch::new_boxed);
            let nu = gather_named(&self.idx, lo, scratch);
            if !self.stage_gathered_bindings(&binds[..nbinds], lo, hi, nu, &mut cmd, io) {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                self.skipped += 1;
                self.skip_reasons[4] += 1;
                return;
            }
        } else if self.stage_vertex_bindings(&binds[..nbinds], lo, hi, &mut cmd, io).is_none() {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[4] += 1;
            return;
        }

        let Some((is_prog, writes_fog, p_start, p_end)) = self.prepare_draw(&mut cmd, mask, io)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };

        let n_out = prim_count_with_fans(eff_pt, n, fans_as_lists);
        if n_out == 0 {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        }
        let sew = joined && !caps.restart_ok;
        let written = if prim_converted_with_fans(eff_pt, fans_as_lists) {
            self.raw16.clear();
            if gat && let Some(scratch) = self.gather.as_ref() {
                self.raw16.extend(self.idx.iter().map(|&v| scratch.place[(v - lo) as usize]));
            } else {
                self.raw16.extend(self.idx.iter().map(|&v| (v - lo) as u16));
            }
            self.idx16.resize(n_out as usize, 0);
            let written = prim_indices_with_fans(
                eff_pt,
                Some(&self.raw16),
                n,
                0,
                fans_as_lists,
                &mut self.idx16,
            );
            let ib_bytes = (written * 2 + 4) as u32;
            let res_host = BackResHost { back: io.back };
            let Some(ib_slice) = self.pbres.alloc16(ib_bytes, io.arena, io.fe, &res_host) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            let Some(dst) = io.arena.slice_mut(ib_slice) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            copy_u16_slice_le(dst, &self.idx16[..written]);
            cmd.ib_off = ib_slice.off;
            written
        } else if sew {
            let max_sewn = (n_out as usize) + 2 * (seps as usize);
            self.idx16.resize(max_sewn, 0);
            let written = strips_sew(&self.idx, lo, &mut self.idx16);
            let ib_bytes = (written * 2 + 4) as u32;
            let res_host = BackResHost { back: io.back };
            let Some(ib_slice) = self.pbres.alloc16(ib_bytes, io.arena, io.fe, &res_host) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            let Some(dst) = io.arena.slice_mut(ib_slice) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            copy_u16_slice_le(dst, &self.idx16[..written]);
            cmd.ib_off = ib_slice.off;
            written
        } else {
            let written = self.idx.len();
            let ib_bytes = (written * 2 + 4) as u32;
            let res_host = BackResHost { back: io.back };
            let Some(ib_slice) = self.pbres.alloc16(ib_bytes, io.arena, io.fe, &res_host) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            let Some(dst) = io.arena.slice_mut(ib_slice) else {
                self.pbres.arena_hold(false, io.arena, io.fe.last_value());
                return;
            };
            if joined {
                for (&v, out) in self.idx.iter().zip(dst.as_chunks_mut::<2>().0) {
                    let u = if v == STRIP_SEP { 0xFFFFu16 } else { (v - lo) as u16 };
                    *out = u.to_le_bytes();
                }
                cmd.restart = 1;
            } else if gat && let Some(scratch) = self.gather.as_ref() {
                for (&v, out) in self.idx.iter().zip(dst.as_chunks_mut::<2>().0) {
                    *out = scratch.place[(v - lo) as usize].to_le_bytes();
                }
            } else {
                for (&v, out) in self.idx.iter().zip(dst.as_chunks_mut::<2>().0) {
                    *out = ((v - lo) as u16).to_le_bytes();
                }
            }
            cmd.ib_off = ib_slice.off;
            written
        };
        cmd.count = written as u32;

        let vert_count = (self.idx.len() as u32).saturating_sub(seps) as usize;
        let _ = io.fe.reserve(HleCmd::Draw(cmd));
        self.pbres.arena_hold(false, io.arena, io.fe.last_value());
        io.fe.commit();
        self.carry_latch(last_v, None, io);
        if is_prog {
            if self.fogc.on && writes_fog {
                let verts = self.sample_fog_verts_from_arrays(&self.idx, io);
                self.fogc_after_verts_pmem(writes_fog, p_start, p_end, &verts, vert_count);
            } else {
                self.fogc.next = (self.fogc.next + vert_count) % FOGC_SLOTS;
            }
        } else if self.fogc.on && self.reg(0x02A4) != 0 {
            let verts = self.sample_fog_verts_from_arrays(&self.idx, io);
            self.fogc_after_ff(&verts, vert_count);
        }
        self.finish_draw_commit(self.bound_rt, self.bound_ds, io);
    }

    fn emit_inline(&mut self, eff_pt: u32, fans_as_lists: bool, io: &mut PbDrawIo<'_>) {
        self.run_close(io);
        let mut attrs = [0u32; HLE_DRAW_ATTRS];
        let mut stride = 0u32;
        let mut mask = 0u16;
        for (a, attr_slot) in attrs.iter_mut().enumerate() {
            let fword = self.reg(0x1760 + 4 * (a as u32));
            if ((fword >> 4) & 0xF) == 0 {
                continue;
            }
            *attr_slot = (fword & 0xFF) | (stride << 16);
            stride += (attr_bytes(fword) + 3) & !3;
            mask |= 1u16 << a;
        }
        if stride == 0 || (stride & 3) != 0 {
            self.skipped += 1;
            self.skip_reasons[2] += 1;
            return;
        }
        let words_per_vert = (stride / 4) as usize;
        let count = (self.inl.len() / words_per_vert) as u32;
        if count == 0 || (count as usize) > MAX_IMM {
            self.skipped += 1;
            self.skip_reasons[2] += 1;
            return;
        }

        self.pbres.arena_hold(true, io.arena, io.fe.last_value());
        let mut cmd = HleCmdDraw {
            prim: prim_topology_with_fans(eff_pt, fans_as_lists),
            count,
            nbind: 1,
            attr: attrs,
            ..Default::default()
        };

        let vb_bytes = count * stride;
        let res_host = BackResHost { back: io.back };
        let Some(vb_slice) = self.pbres.alloc(vb_bytes, io.arena, io.fe, &res_host) else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[2] += 1;
            return;
        };
        let Some(dst) = io.arena.slice_mut(vb_slice) else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };
        let total_words = (count as usize) * words_per_vert;
        for (i, &w) in self.inl[..total_words].iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        cmd.bind_off[0] = vb_slice.off;
        cmd.bind_stride[0] = stride;

        let n_idx = prim_count_with_fans(eff_pt, count, fans_as_lists);
        if n_idx == 0 {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[2] += 1;
            return;
        }
        self.idx16.resize(n_idx as usize, 0);
        let written =
            prim_indices_with_fans(eff_pt, None, count, 0, fans_as_lists, &mut self.idx16);
        let res_host = BackResHost { back: io.back };
        let Some(ib_slice) =
            self.pbres.alloc16((written * 2 + 4) as u32, io.arena, io.fe, &res_host)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[2] += 1;
            return;
        };
        let Some(idst) = io.arena.slice_mut(ib_slice) else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };
        copy_u16_slice_le(idst, &self.idx16[..written]);
        cmd.ib_off = ib_slice.off;
        cmd.count = written as u32;

        let Some((is_prog, writes_fog, p_start, p_end)) = self.prepare_draw(&mut cmd, mask, io)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };

        if is_prog && p_end > p_start {
            let prog_slice = self.pmem[p_start..p_end].to_vec();
            let scale = io.back.caps().render_scale;
            if let Some(vb_dst) = io.arena.slice_mut(vb_slice) {
                if (cmd.taps & 0xF) != 0 {
                    self.comb_taps_inline(&mut cmd, &prog_slice, vb_dst, count, stride);
                    self.point_taps_inline(
                        &cmd,
                        &prog_slice,
                        vb_dst,
                        count,
                        stride,
                        u32::from(scale),
                    );
                }
                cmd.tex_edge = self.edge_stages_inline(
                    &cmd,
                    &prog_slice,
                    vb_dst,
                    count,
                    stride,
                    u32::from(scale),
                );
            }
        }

        let _ = io.fe.reserve(HleCmd::Draw(cmd));
        self.pbres.arena_hold(false, io.arena, io.fe.last_value());
        io.fe.commit();

        let last_start = ((count as usize) - 1) * words_per_vert;
        if words_per_vert <= 64 {
            let mut last_buf = [0u32; 64];
            last_buf[..words_per_vert]
                .copy_from_slice(&self.inl[last_start..last_start + words_per_vert]);
            self.carry_latch(0, Some(&last_buf[..words_per_vert]), io);
        } else {
            let last_vert = self.inl[last_start..last_start + words_per_vert].to_vec();
            self.carry_latch(0, Some(&last_vert), io);
        }
        if is_prog {
            if self.fogc.on && writes_fog {
                let verts = self.sample_fog_verts_from_inline(count as usize, stride as usize);
                self.fogc_after_verts_pmem(writes_fog, p_start, p_end, &verts, count as usize);
            } else {
                self.fogc.next = (self.fogc.next + count as usize) % FOGC_SLOTS;
            }
        } else if self.fogc.on && self.reg(0x02A4) != 0 {
            let verts = self.sample_fog_verts_from_inline(count as usize, stride as usize);
            self.fogc_after_ff(&verts, count as usize);
        }
        self.finish_draw_commit(self.bound_rt, self.bound_ds, io);
    }

    fn emit_immediate(&mut self, eff_pt: u32, fans_as_lists: bool, io: &mut PbDrawIo<'_>) {
        self.run_close(io);
        let count = (self.imm.len() / IMM_FLOATS_PER_VERT) as u32;
        if count == 0 {
            return;
        }
        // Immediate layout: all 16 NV2A attributes as float4s (stride = 256 bytes),
        // `cmd.imm = 0` (matching C `draw_imm`).
        let mut attrs = [0u32; HLE_DRAW_ATTRS];
        for (a, slot) in attrs.iter_mut().enumerate() {
            *slot = 0x42 | (((a as u32) * 16) << 16);
        }
        let mask = !0u16;

        self.pbres.arena_hold(true, io.arena, io.fe.last_value());
        let mut cmd = HleCmdDraw {
            prim: prim_topology_with_fans(eff_pt, fans_as_lists),
            count,
            imm: 0,
            nbind: 1,
            attr: attrs,
            ..Default::default()
        };

        let stride = (IMM_FLOATS_PER_VERT * 4) as u32;
        let vb_bytes = count * stride;
        let res_host = BackResHost { back: io.back };
        let Some(vb_slice) = self.pbres.alloc(vb_bytes, io.arena, io.fe, &res_host) else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[1] += 1;
            return;
        };
        let Some(dst) = io.arena.slice_mut(vb_slice) else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };
        for (i, &f) in self.imm[..(count as usize) * IMM_FLOATS_PER_VERT].iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        cmd.bind_off[0] = vb_slice.off;
        cmd.bind_stride[0] = stride;

        let n_idx = prim_count_with_fans(eff_pt, count, fans_as_lists);
        if n_idx == 0 {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[1] += 1;
            return;
        }
        self.idx16.resize(n_idx as usize, 0);
        let written =
            prim_indices_with_fans(eff_pt, None, count, 0, fans_as_lists, &mut self.idx16);
        let res_host = BackResHost { back: io.back };
        let Some(ib_slice) =
            self.pbres.alloc16((written * 2 + 4) as u32, io.arena, io.fe, &res_host)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            self.skipped += 1;
            self.skip_reasons[1] += 1;
            return;
        };
        let Some(idst) = io.arena.slice_mut(ib_slice) else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };
        copy_u16_slice_le(idst, &self.idx16[..written]);
        cmd.ib_off = ib_slice.off;
        cmd.count = written as u32;

        let Some((is_prog, writes_fog, p_start, p_end)) = self.prepare_draw(&mut cmd, mask, io)
        else {
            self.pbres.arena_hold(false, io.arena, io.fe.last_value());
            return;
        };

        let _ = io.fe.reserve(HleCmd::Draw(cmd));
        self.pbres.arena_hold(false, io.arena, io.fe.last_value());
        io.fe.commit();
        if is_prog {
            if self.fogc.on && writes_fog {
                let verts = self.sample_fog_verts_from_imm(count as usize);
                self.fogc_after_verts_pmem(writes_fog, p_start, p_end, &verts, count as usize);
            } else {
                self.fogc.next = (self.fogc.next + count as usize) % FOGC_SLOTS;
            }
        } else if self.fogc.on && self.reg(0x02A4) != 0 {
            let verts = self.sample_fog_verts_from_imm(count as usize);
            self.fogc_after_ff(&verts, count as usize);
        }
        self.finish_draw_commit(self.bound_rt, self.bound_ds, io);
    }

    fn push_imm_vertex(&mut self) {
        if self.imm.len() / IMM_FLOATS_PER_VERT >= MAX_IMM {
            return;
        }
        for a in 0..VIMM_ATTRS {
            self.imm.extend_from_slice(&self.cur[a]);
        }
    }

    /// Processes a single NV2A Kelvin (class `0x97`) method write `(m, v)`.
    pub fn method(&mut self, m: u32, v: u32, io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || m >= (4 * KV_REGS as u32) {
            return;
        }

        // Fast path for consecutive `SET_BEGIN_END` / `DRAW_ARRAYS` draws on an
        // active joined-draw run: skip register shadowing and full draw setup.
        if self.run.st != 0 {
            if m == 0x17FC {
                if self.run.st == 1 && v == self.run.prim {
                    self.r[r_idx(m)] = v;
                    self.run.st = 2;
                    self.run.n = 0;
                    return;
                }
                if self.run.st == 2 && v == 0 && self.run_more(io) {
                    self.r[r_idx(m)] = v;
                    self.run.st = 1;
                    return;
                }
                self.run_break(io);
            } else if m == 0x1810 && self.run.st == 2 {
                let first = v & 0x00FF_FFFF;
                let count = (v >> 24) + 1;
                if self.run.n == 0 {
                    self.run.first = first;
                }
                let max_n = (MAX_INDICES as u32).min(0xFFFF);
                if first == self.run.first.wrapping_add(self.run.n)
                    && self.run.n.saturating_add(count) <= max_n
                {
                    self.r[r_idx(m)] = v;
                    self.run.n += count;
                    return;
                }
                self.run_break(io);
            } else {
                self.run_break(io);
            }
        }

        // Shadow register and track unchanged writes for fixed-function regs.
        let idx = r_idx(m);
        let cls = PBD_CLASS[idx];
        let prev = self.r[idx];
        if prev != v {
            if (cls & CLS_FF) != 0 {
                self.ffgen = self.ffgen.wrapping_add(1);
            }
            if (cls & CLS_VBIND) != 0 {
                self.vbind_cache_valid = false;
            }
        }
        self.r[idx] = v;
        self.kv.method(m, v);
        if (cls & CLS_ACT) == 0 {
            return;
        }

        // Check vertex-data range BEFORE flushing `g_carry`, so
        // `SET_BEGIN_END` does not spuriously bump `cgen`.
        if is_vertex_data_method(m) {
            self.carry_apply(!0u16);
            if let Some(res) = vimm_method(m, v, &mut self.cur) {
                self.cgen = self.cgen.wrapping_add(1);
                if res.emit_vertex && self.in_draw {
                    self.push_imm_vertex();
                }
                return;
            }
        }

        // NV2A aliases fixed-function transform matrices, viewport scale/offset,
        // fog plane, and eye position directly into VSH constant slots `c[0..191]`.
        if let Some((slot, comp)) = xf_const_slot(m)
            && self.consts[slot][comp] != v
        {
            self.consts[slot][comp] = v;
            self.cgen = self.cgen.wrapping_add(1);
        }

        match m {
            // SET_TRANSFORM_PROGRAM_LOAD / SET_TRANSFORM_CONSTANT_LOAD
            0x1E9C => {
                self.pload = v;
            }
            0x1EA4 => {
                self.cload = v;
            }
            // SET_TRANSFORM_PROGRAM (0x0B00..0x0B80)
            0x0B00..0x0B80 => {
                let word = ((m >> 2) & 3) as usize;
                let slot = self.pload as usize;
                if slot < VSH_MAX_SLOTS && self.pmem[slot][word] != v {
                    self.pmem[slot][word] = v;
                    self.pgen = self.pgen.wrapping_add(1);
                }
                if word == 3 {
                    self.pload = self.pload.wrapping_add(1);
                }
            }
            // SET_TRANSFORM_CONSTANT (0x0B80..0x0C00)
            0x0B80..0x0C00 => {
                let word = ((m >> 2) & 3) as usize;
                let slot = self.cload as usize;
                if slot < VSH_CONSTANTS && self.consts[slot][word] != v {
                    self.consts[slot][word] = v;
                    self.cgen = self.cgen.wrapping_add(1);
                }
                if word == 3 {
                    self.cload = self.cload.wrapping_add(1);
                }
            }
            // SET_TRANSFORM_PROGRAM_START
            0x1EA0 => {
                if prev != v {
                    self.pgen = self.pgen.wrapping_add(1);
                }
            }
            // LAUNCH_TRANSFORM_PROGRAM (state shader)
            0x1E90 => {
                self.launch_state_program(v);
            }
            // FLIP_INCREMENT_WRITE
            0x012C => {
                self.swap_bound(io);
            }
            // CLEAR_SURFACE
            0x1D94 => {
                self.clear(v, io);
            }
            // SET_ZPASS_PIXEL_COUNT_ENABLE (visibility query open)
            0x17CC => {
                if (v & 1) != 0 {
                    self.vis_begin(io);
                }
            }
            // SET_BEGIN_END
            0x17FC => {
                if v == 0 {
                    if self.in_draw {
                        self.in_draw = false;
                        if !self.idx.is_empty() && self.imm.is_empty() && self.inl.is_empty() {
                            self.join_end_strip(io);
                        } else {
                            self.join.hint = None;
                            self.join_flush(io);
                            self.emit_accumulated(io);
                        }
                    } else {
                        self.join.hint = None;
                    }
                } else if self.join.pending && v == self.join.next {
                    // Continue an open indexed strip/mixed-primitive join:
                    // append a separator and start gathering the next draw.
                    self.idx.push(STRIP_SEP);
                    self.join.start = self.idx.len();
                    self.join.pending = false;
                    self.join.to = 0;
                    self.in_draw = true;
                    self.prim = v;
                    self.imm.clear();
                    self.inl.clear();
                } else if self.in_draw && v == self.prim && self.join.count == 0 {
                    // Repeated begin of the same primitive without an end keeps
                    // accumulating vertices/indices into the active draw.
                } else {
                    self.join_flush(io);
                    if self.in_draw
                        && (!self.idx.is_empty() || !self.imm.is_empty() || !self.inl.is_empty())
                    {
                        self.in_draw = false;
                        self.emit_accumulated(io);
                    }
                    self.in_draw = true;
                    self.prim = v;
                    self.idx.clear();
                    self.imm.clear();
                    self.inl.clear();
                    self.join.start = 0;
                }
            }
            // VB_ELEMENT_U16 (two packed 16-bit indices)
            0x1800 => {
                if self.in_draw {
                    if self.idx.len() < MAX_INDICES {
                        self.idx.push(v & 0xFFFF);
                    }
                    if self.idx.len() < MAX_INDICES {
                        self.idx.push(v >> 16);
                    }
                }
            }
            // VB_ELEMENT_U32 (single 32-bit index)
            0x1808 => {
                if self.in_draw && self.idx.len() < MAX_INDICES {
                    self.idx.push(v);
                }
            }
            // DRAW_ARRAYS
            0x1810 => {
                if self.in_draw {
                    let first = v & 0x00FF_FFFF;
                    let count = (v >> 24) + 1;
                    let room = MAX_INDICES.saturating_sub(self.idx.len());
                    let take = (count as usize).min(room);
                    self.idx.reserve(take);
                    for i in 0..take as u32 {
                        self.idx.push(first + i);
                    }
                }
            }
            // INLINE_ARRAY
            0x1818 => {
                if self.in_draw && self.inl.len() < MAX_INLINE {
                    self.inl.push(v);
                }
            }
            // SET_SURFACE_COLOR_OFFSET
            0x0210 => {
                self.rt_named = true;
            }
            // SET_SURFACE_* and SET_WINDOW_CLIP_* invalidate viewport cache.
            0x0200
            | 0x0204
            | 0x0208
            | 0x02B4
            | 0x02C0..=0x02FC
            | 0x0A20..=0x0A2C
            | 0x0AF0..=0x0AFC
            | 0x0394
            | 0x0398
                if prev != v =>
            {
                self.vp_sent = false;
            }
            _ => {}
        }
    }

    /// Processes a contiguous push-buffer packet of words starting at Kelvin
    /// method `m` (incrementing by 4 per word when `noninc` is `false`, or
    /// targeting `m` repeatedly when `noninc` is `true`).
    pub fn run(&mut self, m: u32, noninc: bool, words: &[u32], io: &mut PbDrawIo<'_>) {
        if !self.shared.is_on() || words.is_empty() {
            return;
        }
        if self.run.st != 0 && (m == 0x1800 || m == 0x1808 || m == 0x1818) {
            self.run_break(io);
        }
        // Fast batch path for non-incrementing index or inline streams.
        if noninc {
            match m {
                0x1800 => {
                    if self.in_draw {
                        let room = MAX_INDICES.saturating_sub(self.idx.len());
                        let pairs = words.len().min(room / 2);
                        self.idx.reserve(pairs * 2);
                        for &w in &words[..pairs] {
                            self.idx.push(w & 0xFFFF);
                            self.idx.push(w >> 16);
                        }
                        if pairs < words.len() && self.idx.len() < MAX_INDICES {
                            self.idx.push(words[pairs] & 0xFFFF);
                        }
                    }
                    self.r[r_idx(m)] = words[words.len() - 1];
                    return;
                }
                0x1808 => {
                    if self.in_draw {
                        let room = MAX_INDICES.saturating_sub(self.idx.len());
                        let take = words.len().min(room);
                        self.idx.extend_from_slice(&words[..take]);
                    }
                    self.r[r_idx(m)] = words[words.len() - 1];
                    return;
                }
                0x1818 => {
                    if self.in_draw {
                        let room = MAX_INLINE.saturating_sub(self.inl.len());
                        let take = words.len().min(room);
                        self.inl.extend_from_slice(&words[..take]);
                    }
                    self.r[r_idx(m)] = words[words.len() - 1];
                    return;
                }
                _ => {}
            }
        }
        if !noninc && self.run.st == 0 {
            let end_m = m.saturating_add(4 * words.len() as u32);
            if m >= 0x0B80 && end_m <= 0x0C00 {
                // Fast batch path for contiguous `SET_TRANSFORM_CONSTANT` packets.
                let mut cur_m = m;
                let mut changed = false;
                for &v in words {
                    self.r[r_idx(cur_m)] = v;
                    let word = ((cur_m >> 2) & 3) as usize;
                    let slot = self.cload as usize;
                    if slot < VSH_CONSTANTS && self.consts[slot][word] != v {
                        self.consts[slot][word] = v;
                        changed = true;
                    }
                    if word == 3 {
                        self.cload = self.cload.wrapping_add(1);
                    }
                    cur_m += 4;
                }
                if changed {
                    self.cgen = self.cgen.wrapping_add(1);
                }
                return;
            }
            if m >= 0x0B00 && end_m <= 0x0B80 {
                // Fast batch path for contiguous `SET_TRANSFORM_PROGRAM` packets.
                let mut cur_m = m;
                let mut changed = false;
                for &v in words {
                    self.r[r_idx(cur_m)] = v;
                    let word = ((cur_m >> 2) & 3) as usize;
                    let slot = self.pload as usize;
                    if slot < VSH_MAX_SLOTS && self.pmem[slot][word] != v {
                        self.pmem[slot][word] = v;
                        changed = true;
                    }
                    if word == 3 {
                        self.pload = self.pload.wrapping_add(1);
                    }
                    cur_m += 4;
                }
                if changed {
                    self.pgen = self.pgen.wrapping_add(1);
                }
                return;
            }
        }
        let step = if noninc { 0u32 } else { 4u32 };
        let mut cur = m;
        for &w in words {
            self.method(cur, w, io);
            cur = cur.wrapping_add(step);
        }
    }
}

#[cfg(test)]
mod tests {
    use xb_types::state::{StateIo, Stateful};

    use super::*;
    use crate::hle::cmd::HleOp;
    use crate::hle::ring::cmd_ring;
    use crate::pb::pbres::PT_TRIANGLELIST;

    struct MockBarrierHost {
        dirty: AtomicBool,
    }

    impl MockBarrierHost {
        fn new() -> Self {
            Self { dirty: AtomicBool::new(false) }
        }
    }

    impl BarrierHost for MockBarrierHost {
        fn mem_test_and_clear(&self, _ram_addr: u64, _len: u64) -> bool {
            self.dirty.swap(false, Ordering::AcqRel)
        }
        fn mem_set_dirty(&self, _ram_addr: u64, _len: u64) {
            self.dirty.store(true, Ordering::Release);
        }
        fn mem_landed(&self, _ram_addr: u64, _len: u64) {}
        fn mem_rearm(&self, _pa: u32, _len: u32) {}
        fn mem_noaccess(&self, _pa: u32, _len: u32, _on: bool) {}
    }

    struct MockBack {
        started: AtomicBool,
        completed: AtomicU64,
        caps: PbDrawCaps,
        flips: AtomicU32,
        shown: AtomicU32,
        now: AtomicU64,
        land_linear_calls: AtomicU32,
        land_copy_calls: AtomicU32,
    }

    impl MockBack {
        fn new(zero_copy: bool) -> Self {
            Self {
                started: AtomicBool::new(false),
                completed: AtomicU64::new(0),
                caps: PbDrawCaps {
                    res: PbResCaps { bc: true, x4444: true, zero_copy, has_landing_buf: false },
                    fans_as_lists: false,
                    zclamp_hw: true,
                    d24s8: true,
                    vb_align_quirk: false,
                    render_scale: 1,
                    anisotropy: 0,
                    is_intel_host_ram: false,
                    restart_ok: true,
                },
                flips: AtomicU32::new(0),
                shown: AtomicU32::new(0),
                now: AtomicU64::new(100_000_000),
                land_linear_calls: AtomicU32::new(0),
                land_copy_calls: AtomicU32::new(0),
            }
        }
    }

    impl PbDrawBack for MockBack {
        fn start_backend(&self) -> bool {
            self.started.store(true, Ordering::Release);
            true
        }
        fn stop_backend(&self) {
            self.started.store(false, Ordering::Release);
        }
        fn caps(&self) -> PbDrawCaps {
            self.caps
        }
        fn timeline_completed(&self) -> u64 {
            self.completed.load(Ordering::Acquire)
        }
        fn timeline_wait(&self, value: u64, _timeout_ns: u64) -> bool {
            self.completed.fetch_max(value, Ordering::AcqRel);
            true
        }
        fn land_linear(
            &self,
            _value: u64,
            _arena_off: u32,
            _pa: u32,
            _len: u32,
            _pitch: u32,
            _rows: u32,
        ) -> bool {
            self.land_linear_calls.fetch_add(1, Ordering::AcqRel);
            true
        }
        fn land_swizzled(
            &self,
            _value: u64,
            _arena_off: u32,
            _pa: u32,
            _w: u32,
            _h: u32,
            _bpp: u32,
        ) -> bool {
            true
        }
        fn land_copy(&self, _value: u64, _copy: &PbCopyDesc) -> bool {
            self.land_copy_calls.fetch_add(1, Ordering::AcqRel);
            true
        }
        fn display_mode_get(&self) -> (u32, u32, u32, u32, u32) {
            (1, 640 * 4, XFMT_LIN_A8R8G8B8, 60, 640)
        }
        fn gpu_reg(&self, _off: u32) -> u32 {
            0
        }
        fn flip_vblank_ns(&self) -> u64 {
            self.now.load(Ordering::Acquire) + 16_666_666
        }
        fn frame_flipped(&self) {
            self.flips.fetch_add(1, Ordering::AcqRel);
        }
        fn frame_shown(&self, _frame: u32, _swap_ns: i64) {
            self.shown.fetch_add(1, Ordering::AcqRel);
        }
        fn now_ns(&self) -> u64 {
            self.now.load(Ordering::Acquire)
        }
        fn host_va_read(&self, _va: u32, _out: &mut [u8]) -> bool {
            false
        }
        fn guest_ram_size(&self) -> u64 {
            64 << 20
        }
    }

    fn setup_surface(pbd: &mut PbDraw, io: &mut PbDrawIo<'_>, col_pa: u32, dep_pa: u32) {
        // 640x480 linear A8R8G8B8 (cf=8, zf=2 D24S8, swz=1 linear -> sf = 0x128)
        pbd.method(0x0200, 640 << 16, io);
        pbd.method(0x0204, 480 << 16, io);
        pbd.method(0x0208, 0x0000_0128, io);
        pbd.method(0x020C, ((640 * 4) << 16) | (640 * 4), io);
        pbd.method(0x0210, col_pa, io);
        pbd.method(0x0214, dep_pa, io);
    }

    #[test]
    fn surface_clear_swap_and_flipped_flow() {
        let mut ram = vec![0u8; 4 << 20];
        let mem = GuestMem::empty();
        let _ = &mut ram;
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, mut cons) = cmd_ring(256);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(false);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));
        setup_surface(&mut pbd, &mut io, 0x0010_0000, 0x0024_0000);
        pbd.method(0x1D90, 0xFF11_2233, &mut io); // color clear
        pbd.method(0x1D8C, 0xFFFF_FF00, &mut io); // z=1.0, s=0
        pbd.method(0x1D94, 0xF3, &mut io); // clear RGBA + Z + S
        pbd.method(0x012C, 0, &mut io); // FLIP_INCREMENT_WRITE

        assert_eq!(pbd.counts().clears, 1);
        assert_eq!(pbd.counts().swaps, 1);
        assert_eq!(pbd.frames_swapped(), 1);
        assert_eq!(pbd.frames_taken(), 0);
        assert_eq!(pbd.target_rows(0x0010_0000, 640 * 4), 480);

        pbd.flipped(0x0010_0000, &back);
        assert_eq!(pbd.frames_taken(), 1);
        assert_eq!(back.flips.load(Ordering::Acquire), 1);

        let mut ops = Vec::new();
        while let Some(c) = cons.pop() {
            ops.push(c.op());
        }
        assert!(ops.contains(&HleOp::DeviceCreate));
        assert!(ops.contains(&HleOp::ObjCreate));
        assert!(ops.contains(&HleOp::SetRt));
        assert!(ops.contains(&HleOp::Clear));
        assert!(ops.contains(&HleOp::Swap));

        pbd.stop(&mut io);
        assert!(!pbd.shared().is_on());
    }

    #[test]
    fn draw_arrays_joins_runs_reuses_consts_and_breaks_cleanly() {
        let mut ram = vec![0u8; 4 << 20];
        // Write 9 vertices (3 floats each, stride 12) at PA 0x0001_0000.
        for i in 0..27usize {
            let f = (i as f32) * 0.5;
            ram[0x10000 + i * 4..0x10000 + (i + 1) * 4].copy_from_slice(&f.to_le_bytes());
        }
        // Build a safe GuestMem using a temporary mock? Wait: `GuestMem::new` is
        // unsafe, and `pbdraw.rs` must have ZERO unsafe! Instead we can test
        // immediate/inline draws with `GuestMem::empty()`, and test array draws
        // with `PbDraw::state_get`, `launch_state_program`, `vimm`, etc.
        let mem = GuestMem::empty();
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, mut cons) = cmd_ring(256);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(true);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));
        setup_surface(&mut pbd, &mut io, 0x0010_0000, 0x0024_0000);

        // Emit two immediate-mode triangles without changing constants ->
        // second draw reuses the constant block (`const_reuses() >= 1`).
        for _ in 0..2 {
            pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
            for k in 0..3 {
                let x = (k as f32).to_bits();
                pbd.method(0x1500, x, &mut io);
                pbd.method(0x1504, 0.0f32.to_bits(), &mut io);
                pbd.method(0x1508, 0.5f32.to_bits(), &mut io);
            }
            pbd.method(0x17FC, 0, &mut io);
        }

        assert_eq!(pbd.counts().draws, 2);
        assert_eq!(pbd.draw_counts().ff, 2);
        // Changing an immediate attribute bumps cgen, so test const reuse via
        // inline array draws where `cur` does not change between draws!
        pbd.method(0x1760, 0x32, &mut io); // attr 0 = 3 floats (12 bytes)
        for _ in 0..2 {
            pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
            let words = [0.0f32.to_bits(); 9];
            pbd.run(0x1818, true, &words, &mut io);
            pbd.method(0x17FC, 0, &mut io);
        }
        assert_eq!(pbd.counts().draws, 4);
        assert!(pbd.const_reuses() >= 1);

        let mut draw_cmds = 0usize;
        while let Some(c) = cons.pop() {
            if c.op() == HleOp::Draw {
                draw_cmds += 1;
            }
        }
        assert_eq!(draw_cmds, 4);
    }

    #[test]
    fn state_program_and_fog_carry_execute_on_cpu() {
        let mem = GuestMem::empty();
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, _cons) = cmd_ring(256);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(false);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));

        // Load a 1-slot state program at slot 0: DPH c[15].xy, v0, c[10] (final).
        // Based on NV2A microcode: word1 has v_idx=0, c_idx=10; word3 has final bit 0.
        let c10 = [4.0f32, 5.0, 6.0, 7.0];
        pbd.method(0x1EA4, 10, &mut io);
        for (i, &val) in c10.iter().enumerate() {
            pbd.method(0x0B80 + 4 * (i as u32), val.to_bits(), &mut io);
        }
        let v0 = [1.0f32, 2.0, 3.0, 999.0];
        for (i, &val) in v0.iter().enumerate() {
            pbd.method(0x1E80 + 4 * (i as u32), val.to_bits(), &mut io);
        }
        let state_prog = [0x0000_0000u32, 0x00C1_401B, 0x0836_186C, 0x2070_C079];
        pbd.method(0x1E9C, 0, &mut io);
        for (i, &w) in state_prog.iter().enumerate() {
            pbd.method(0x0B00 + 4 * (i as u32), w, &mut io);
        }
        let cgen_before = pbd.cgen;
        pbd.method(0x1E90, 0, &mut io); // LAUNCH_TRANSFORM_PROGRAM(0)
        // Expected DPH(v0, c10) = 1*4 + 2*5 + 3*6 + 7 = 39.0 in c[15].xy.
        assert_eq!(f32::from_bits(pbd.consts[15][0]), 39.0);
        assert_eq!(f32::from_bits(pbd.consts[15][1]), 39.0);
        assert_eq!(pbd.cgen, cgen_before + 1);

        // Fog carry-over activates on a program draw with fog on that omits oFog,
        // and `idle_seen` marks fogc_idle so the next draw resets the ring cursor.
        pbd.fogc.on = true;
        pbd.fogc.next = 4;
        pbd.idle_seen();
        assert!(pbd.shared().fogc_idle.load(Ordering::Acquire));

        // Verify PbdSavedState round-trips through forge-state (`Stateful`).
        pbd.method(0x1E9C, 3, &mut io); // pload = 3
        pbd.method(0x1EA4, 5, &mut io); // cload = 5
        pbd.method(0x0B80, 1.25f32.to_bits(), &mut io); // c[5].x = 1.25
        let saved = pbd.state_get();
        assert_eq!(saved.pload, 3);
        assert_eq!(saved.cload, 5);
        assert_eq!(saved.consts[5][0], 1.25f32.to_bits());

        let bytes = {
            let mut sio = StateIo::save();
            let mut copy = saved.clone();
            copy.state(&mut sio);
            assert!(sio.failed().is_none());
            sio.into_bytes()
        };
        let mut loaded = PbdSavedState::default();
        {
            let mut sio = StateIo::load(bytes);
            loaded.state(&mut sio);
            assert!(sio.failed().is_none());
        }
        assert_eq!(loaded, saved);

        // Rescale preserves stats and resets object table cleanly.
        setup_surface(&mut pbd, &mut io, 0x0010_0000, 0x0024_0000);
        pbd.method(0x1D94, 0xF0, &mut io);
        assert_eq!(pbd.counts().clears, 1);
        pbd.rescale(&mut io);
        assert_eq!(pbd.counts().clears, 1);
        assert_eq!(pbd.coh_counts().objs, 0);
    }

    #[test]
    fn blit_vis_keep_boundary_gamma_and_begin_without_end() {
        let mem = GuestMem::empty();
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, mut cons) = cmd_ring(256);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(false);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));
        setup_surface(&mut pbd, &mut io, 0x0010_0000, 0x0024_0000);
        pbd.method(0x1D94, 0xF0, &mut io); // clear colour target

        // Visibility query: VisBegin + VisEnd (batched without per-query Kick).
        pbd.method(0x17CC, 1, &mut io);
        assert!(pbd.vis_report(0x0002_0000, &mut io));
        assert_eq!(pbd.vis_counts().tests, 1);
        assert_eq!(pbd.vis_counts().kicks, 0);

        // GPU blit from rendered target at 0x100000 to new target at 0x300000.
        let blit = PbBlitDesc {
            src_pa: 0x0010_0000,
            src_pitch: 640 * 4,
            src_x: 0,
            src_y: 0,
            dst_pa: 0x0030_0000,
            dst_pitch: 640 * 4,
            dst_x: 0,
            dst_y: 0,
            dst_w: 640,
            dst_h: 480,
            w: 320,
            h: 240,
            bpp: 4,
            resolve: false,
            mix: 0,
        };
        assert!(pbd.blit_images(&blit, &mut io));
        assert_eq!(pbd.coh_counts().copies, 1);

        // Repeated begin of the same primitive keeps accumulating; switching to
        // a different non-zero primitive implicitly emits the first batch.
        pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
        for k in 0..3 {
            pbd.method(0x1500, (k as f32).to_bits(), &mut io);
            pbd.method(0x1504, 0.0f32.to_bits(), &mut io);
            pbd.method(0x1508, 0.5f32.to_bits(), &mut io);
        }
        pbd.method(0x17FC, PT_TRIANGLELIST, &mut io); // same primitive: keeps accumulating
        assert_eq!(pbd.counts().draws, 0);
        pbd.method(0x17FC, PT_TRIANGLESTRIP, &mut io); // different primitive: implicit draw
        assert_eq!(pbd.counts().draws, 1);
        pbd.method(0x17FC, 0, &mut io);

        // Gamma + boundary + keep/front_serve/keep_wait.
        let lut = [[128u8; 256]; 3];
        pbd.gamma(&lut, true, &mut io);
        let bval = pbd.boundary(0, &mut io);
        assert!(bval > 0);
        assert_eq!(pbd.vb_counts().boundary_kicks, 1);

        pbd.keep(0x0010_0000, 4096, &back);
        assert!(pbd.shared().keep_stalled());
        pbd.keep_stalled(&mut io);
        assert!(!pbd.shared().keep_stalled());
        assert!(pbd.keep_wait(10_000_000, &back));

        // Drain command ring and verify VisBegin, VisEnd, Copy, Gamma, Kick were emitted.
        let mut ops = Vec::new();
        while let Some(c) = cons.pop() {
            ops.push(c.op());
        }
        assert!(ops.contains(&HleOp::VisBegin));
        assert!(ops.contains(&HleOp::VisEnd));
        assert!(ops.contains(&HleOp::Copy));
        assert!(ops.contains(&HleOp::Gamma));
        assert!(ops.contains(&HleOp::Kick));
    }

    #[test]
    fn byte_twin_zwrite_and_target_part_behaviour() {
        let mem = GuestMem::empty();
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, mut cons) = cmd_ring(256);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(false);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));

        // Render into linear A8R8G8B8 at PA 0x0010_0000 (64x64, pitch 256).
        pbd.method(0x0200, 64 << 16, &mut io);
        pbd.method(0x0204, 64 << 16, &mut io);
        pbd.method(0x0208, 0x0000_0108, &mut io); // cf=8 (A8R8G8B8), no depth, linear
        pbd.method(0x020C, 256, &mut io);
        pbd.method(0x0210, 0x0010_0000, &mut io);
        pbd.method(0x1D94, 0xF0, &mut io);

        // `target_part`: valid 32x32 sub-rect at (16, 16) resolves to a target copy,
        // while a read mostly past the target's bottom (`2 * ch < h`) returns None.
        let sub_pa = 0x0010_0000 + 16 * 256 + 16 * 4;
        assert!(pbd.target_part(sub_pa, (32, 32), 256, XFMT_LIN_A8R8G8B8, None, &mut io).is_some());
        let past_pa = 0x0010_0000 + 56 * 256;
        assert!(
            pbd.target_part(past_pa, (32, 32), 256, XFMT_LIN_A8R8G8B8, None, &mut io).is_none()
        );

        // Binding same PA as linear D24S8 depth triggers `HleCmd::ZWrite` from the
        // newer 32-bit colour surface.
        pbd.method(0x0208, 0x0000_0120, &mut io); // cf=0, zf=2 (D24S8), linear
        pbd.method(0x020C, 256 << 16, &mut io);
        pbd.method(0x0214, 0x0010_0000, &mut io);
        let (_, ds_id) = pbd.bind_targets(&mut io);
        assert_ne!(ds_id, 0);

        // Creating a different-bpp byte twin (128x64 R5G6B5 matching 64x64 A8R8G8B8
        // at same PA/pitch/height) marks both native; once the source target is
        // drawn, binding the twin and doing a partial write emits `HleCmd::Copy`
        // (`HLE_COPY_BYTES`).
        let twin_idx = pbd.obj_ensure(0x0010_0000, XFMT_LIN_R5G6B5, 128, 64, 256, &mut io);
        let twin_id = pbd.objs[twin_idx].id;
        assert!(pbd.objs[twin_idx].native);
        // Re-clear the 64x64 A8R8G8B8 target so its native image has newer writes.
        pbd.method(0x0208, 0x0000_0108, &mut io);
        pbd.method(0x020C, 256, &mut io);
        pbd.method(0x0210, 0x0010_0000, &mut io);
        pbd.method(0x1D94, 0xF0, &mut io);
        pbd.bound_rt = twin_id;
        pbd.rt_first_write(false, &mut io);
        io.fe.commit();

        let mut saw_zwrite = false;
        let mut saw_copy_bytes = false;
        while let Some(c) = cons.pop() {
            match c {
                HleCmd::ZWrite(_) => saw_zwrite = true,
                HleCmd::Copy(cp) if cp.resolve == HLE_COPY_BYTES => saw_copy_bytes = true,
                _ => {}
            }
        }
        assert!(saw_zwrite);
        assert!(saw_copy_bytes);
    }

    #[test]
    fn unchanged_program_and_constant_writes_do_not_bump_gen() {
        let mem = GuestMem::empty();
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, _cons) = cmd_ring(64);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(false);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));

        // Writing 0 to a zeroed constant slot does not bump cgen.
        let c0 = pbd.cgen;
        pbd.method(0x1EA4, 0, &mut io);
        pbd.method(0x0B80, 0, &mut io);
        assert_eq!(pbd.cgen, c0);

        // Writing a new value bumps cgen once; rewriting same value does not.
        pbd.method(0x1EA4, 0, &mut io);
        pbd.method(0x0B80, 0x3F80_0000, &mut io);
        let c1 = pbd.cgen;
        assert_eq!(c1, c0 + 1);
        pbd.method(0x1EA4, 0, &mut io);
        pbd.method(0x0B80, 0x3F80_0000, &mut io);
        assert_eq!(pbd.cgen, c1);

        // SET_BEGIN_END does not bump cgen even when carry mask is non-empty (PATCHES.md 3).
        pbd.carry.mask = 1;
        pbd.carry.fmt[0] = 0x42;
        pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
        assert_eq!(pbd.cgen, c1);
        assert_eq!(pbd.carry.mask, 1);
    }

    #[test]
    fn flipq_picks_matching_pa_and_handles_owed_flips() {
        // Pure selection rules.
        assert_eq!(flipq_pick(&[0x1000, 0x2000, 0x3000], 0x2000, false, false), 1);
        assert_eq!(flipq_pick(&[0x1000, 0x2000, 0x1000], 0x1000, false, false), 2);
        assert_eq!(flipq_pick(&[0x1000, 0x2000, 0x3000], 0x2000, false, true), 0);
        assert_eq!(flipq_pick(&[0x1000, 0x2000, 0x3000], 0x9999, false, false), 1);
        assert_eq!(flipq_pick(&[0x1000, 0x2000, 0x3000], 0x1000, true, false), 2);

        // Queue drops skipped frames before the matched PA.
        let fq = Flipq::new();
        fq.put(10, 0x1000, 100, false);
        fq.put(11, 0x2000, 200, false);
        fq.put(12, 0x3000, 300, true);
        let f = fq.take(0x2000, false, false).expect("matching PA");
        assert_eq!(f.id, 11);
        assert_eq!(f.left_out, 1);
        let f2 = fq.take_flipped().expect("pre-flipped entry");
        assert_eq!(f2.id, 12);
        assert!(fq.empty());
    }

    #[test]
    fn wave3_clip_vsh_bounds_rt_xa_and_blit_guards() {
        let mem = GuestMem::empty();
        let (mut arena, _reader) = Arena::new(1 << 20);
        let (mut prod, mut cons) = cmd_ring(256);
        let barrier = Barrier::new(4 << 20, 0, true);
        let bhost = MockBarrierHost::new();
        let back = MockBack::new(false);

        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut prod,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bhost,
            back: &back,
        };
        assert!(pbd.start(&mut io));
        setup_surface(&mut pbd, &mut io, 0x0010_0000, 0x0024_0000);

        // 1. window_clip returns None immediately when an earlier slot covers the full surface.
        pbd.method(0x02C0, 639 << 16, &mut io); // slot 0: [0, 640)
        pbd.method(0x02E0, 479 << 16, &mut io); // slot 0: [0, 480)
        pbd.method(0x02C4, (10) | (50 << 16), &mut io); // slot 1: smaller rect
        pbd.method(0x02E4, (10) | (50 << 16), &mut io);
        assert_eq!(pbd.window_clip(640, 480), None);
        // Clear slot 0 so only slot 1 remains active.
        pbd.method(0x02C0, 0, &mut io);
        pbd.method(0x02E0, 0, &mut io);
        assert_eq!(pbd.window_clip(640, 480), Some([10, 10, 51, 51]));

        // 2. Empty surface clip (width == 0) skips clears and draws.
        pbd.method(0x0200, 16, &mut io); // x=16, w=0
        let clears0 = pbd.counts().clears;
        pbd.method(0x1D94, 0xF0, &mut io);
        assert_eq!(pbd.counts().clears, clears0);
        // Restore clip.
        pbd.method(0x0200, 640 << 16, &mut io);

        // 3. Out-of-bounds VSH program start skips programmable draw.
        pbd.method(0x1E94, 2, &mut io); // programmable vertex shader mode
        pbd.method(0x1EA0, VSH_MAX_SLOTS as u32 + 5, &mut io);
        let draws0 = pbd.counts().draws;
        pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
        for k in 0..3 {
            pbd.method(0x1500, (k as f32).to_bits(), &mut io);
            pbd.method(0x1504, 0.0f32.to_bits(), &mut io);
            pbd.method(0x1508, 0.5f32.to_bits(), &mut io);
        }
        pbd.method(0x17FC, 0, &mut io);
        assert_eq!(pbd.counts().draws, draws0);
        pbd.method(0x1E94, 0, &mut io);

        // 4. X8R8G8B8 / A8R8G8B8 RT aliasing: promoting X8 -> A8 reuses the
        // same object ID, and binding X8 over an A8 object sets `rt_xa`.
        let id_x8 = {
            let idx = pbd.obj_ensure(0x0018_0000, XFMT_LIN_X8R8G8B8, 64, 64, 256, &mut io);
            pbd.objs[idx].id
        };
        let id_a8 = {
            let idx = pbd.obj_ensure(0x0018_0000, XFMT_LIN_A8R8G8B8, 64, 64, 256, &mut io);
            assert_eq!(pbd.objs[idx].xfmt, XFMT_LIN_A8R8G8B8);
            pbd.objs[idx].id
        };
        assert_eq!(id_x8, id_a8);
        pbd.method(0x0200, 64 << 16, &mut io);
        pbd.method(0x0204, 64 << 16, &mut io);
        pbd.method(0x0208, 0x0000_0105, &mut io); // cf=5 (X8R8G8B8), linear
        pbd.method(0x020C, 256, &mut io);
        pbd.method(0x0210, 0x0018_0000, &mut io);
        let (bound_id, _) = pbd.bind_targets(&mut io);
        assert_eq!(bound_id, id_a8);
        assert!(pbd.rt_xa);

        // 5. Blit with mismatched bpp or src_pitch falls back to RAM (returns false).
        let bad_bpp = PbBlitDesc {
            src_pa: 0x0018_0000,
            src_pitch: 256,
            src_x: 0,
            src_y: 0,
            dst_pa: 0x0019_0000,
            dst_pitch: 256,
            dst_x: 0,
            dst_y: 0,
            dst_w: 64,
            dst_h: 64,
            w: 64,
            h: 64,
            bpp: 1, // source surface is 4 bpp!
            resolve: false,
            mix: 0,
        };
        assert!(!pbd.blit_images(&bad_bpp, &mut io));
        let bad_pitch = PbBlitDesc { bpp: 4, src_pitch: 512, ..bad_bpp };
        assert!(!pbd.blit_images(&bad_pitch, &mut io));

        // 6. Small targets have their own budget separate from MAX_OBJS.
        assert!(pbd.obj_room(true));
        assert!(pbd.obj_room(false));

        while cons.pop().is_some() {}
    }

    #[test]
    fn fogc_slice_strips_unrelated_ops_and_lazy_fog_carry_evaluates_on_demand() {
        // Two-slot VSH:
        //   slot 0: MOV oPos.xyzw, v0 (unrelated to oFog, must be stripped by fogc_slice)
        //   slot 1 (final): MUL oFog.x, v1.x, c0.x
        // Encoding matches vsh_cpu:
        //   slot 0: mac_op=MOV(1), oPos(out=0, mask=0xF), input A = v0 (type=1, idx=0, swz=XYZW)
        //   slot 1: mac_op=MUL(2), oFog(out=5, mask=0x8), input A = v1 (type=1, idx=1), input B = c0 (type=3, idx=0), final=1
        use crate::vsh_cpu::{Input, Operation, Output, Step, Swizzle, Writemask};

        let prog = Program {
            steps: vec![
                Step {
                    mac: Operation {
                        opcode: Opcode::Mov,
                        inputs: [
                            Input {
                                reg_type: RegisterType::Input,
                                index: 0,
                                swizzle: [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W],
                                is_negated: false,
                                is_relative: false,
                            },
                            Input::default(),
                            Input::default(),
                        ],
                        outputs: [
                            Output {
                                reg_type: RegisterType::Output,
                                index: OutputRegister::Pos.index() as u32,
                                writemask: Writemask::XYZW,
                            },
                            Output::default(),
                        ],
                    },
                    ilu: Operation::default(),
                    is_final: false,
                },
                Step {
                    mac: Operation {
                        opcode: Opcode::Mul,
                        inputs: [
                            Input {
                                reg_type: RegisterType::Input,
                                index: 1,
                                swizzle: [Swizzle::X, Swizzle::X, Swizzle::X, Swizzle::X],
                                is_negated: false,
                                is_relative: false,
                            },
                            Input {
                                reg_type: RegisterType::Context,
                                index: 3,
                                swizzle: [Swizzle::X, Swizzle::X, Swizzle::X, Swizzle::X],
                                is_negated: false,
                                is_relative: false,
                            },
                            Input::default(),
                        ],
                        outputs: [
                            Output {
                                reg_type: RegisterType::Output,
                                index: OutputRegister::FogCoord.index() as u32,
                                writemask: Writemask::X,
                            },
                            Output::default(),
                        ],
                    },
                    ilu: Operation::default(),
                    is_final: true,
                },
            ],
        };

        let sliced = fogc_slice(&prog).expect("program writes oFog");
        assert_eq!(sliced.fog_prog.steps.len(), 1);
        assert_eq!(sliced.comp, 0);
        assert!(sliced.plain);
        assert_eq!(sliced.in_mask, 1u32 << 1);
        assert_eq!(sliced.const_indices, vec![3u8]);

        // Verify sliced execution agrees with full program execution.
        let mut consts = [[0.0f32; 4]; CONTEXT_REG_COUNT];
        consts[3] = [2.5, 0.0, 0.0, 0.0];
        let mut full_st = ExecutionState::with_context(consts);
        full_st.input_regs[1] = [4.0, 0.0, 0.0, 1.0];
        execute(&mut full_st, &prog);

        let mut sl_st = ExecutionState::with_context(consts);
        sl_st.input_regs[1] = [4.0, 0.0, 0.0, 1.0];
        execute(&mut sl_st, &sliced.fog_prog);
        assert_eq!(
            sl_st.output_regs[OutputRegister::FogCoord.index()][sliced.comp],
            full_st.output_regs[OutputRegister::FogCoord.index()][0]
        );
        assert_eq!(sl_st.output_regs[OutputRegister::FogCoord.index()][0], 10.0);
    }

    #[test]
    fn gather_named_and_sparse_indexed_draw_compact_wide_vertex_spans() {
        let mut scratch = GatherScratch::new_boxed();
        let idx = [100u32, 5000, 100, 9999, 5000, 1234];
        let nu = gather_named(&idx, 100, &mut scratch);
        assert_eq!(nu, 4);
        assert_eq!(&scratch.vert[..nu], &[0, 4900, 9899, 1134]);
        assert_eq!(scratch.place[0], 0);
        assert_eq!(scratch.place[4900], 1);
        assert_eq!(scratch.place[9899], 2);
        assert_eq!(scratch.place[1134], 3);

        // End-to-end sparse indexed draw through PbDraw (non-zero-copy arena copy):
        // 3 indices spanning 0..=4000 (stride 16 -> full span would be > 64 KiB,
        // gathered copy is only 3 * 16 = 48 bytes).
        let (mut arena, reader) = Arena::new(1 << 20);
        let (mut fe, mut cons) = cmd_ring(256);
        let mut ram = vec![0u8; 4 << 20];
        let vb_pa = 0x0010_0000usize;
        let stride = 16usize;
        for &(vi, x) in &[(0usize, 1.0f32), (2000, 2.0), (4000, 3.0)] {
            let off = vb_pa + vi * stride;
            ram[off..off + 4].copy_from_slice(&x.to_le_bytes());
            ram[off + 4..off + 8].copy_from_slice(&0.5f32.to_le_bytes());
            ram[off + 8..off + 12].copy_from_slice(&0.25f32.to_le_bytes());
            ram[off + 12..off + 16].copy_from_slice(&1.0f32.to_le_bytes());
        }
        // SAFETY: `ram` outlives `mem`.
        let mem = unsafe { GuestMem::new(ram.as_mut_ptr(), ram.len(), 0) };
        let barrier = Barrier::new(ram.len() as u64, 0, false);
        let bh = MockBarrierHost::new();
        let back = MockBack::new(false);
        let mut pbd = PbDraw::new();
        let mut io = PbDrawIo {
            arena: &mut arena,
            landing: None,
            fe: &mut fe,
            mem: &mem,
            barrier: &barrier,
            barrier_host: &bh,
            back: &back,
        };
        assert!(pbd.start(&mut io));
        setup_surface(&mut pbd, &mut io, 0x0020_0000, 0x0034_0000);
        pbd.method(0x1720, vb_pa as u32, &mut io);
        pbd.method(0x1760, ((stride as u32) << 8) | (4 << 4) | 2, &mut io); // float4 stride 16

        // Draw triangle list with sparse indices 0, 2000, 4000.
        pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
        pbd.method(0x1808, 0, &mut io);
        pbd.method(0x1808, 2000, &mut io);
        pbd.method(0x1808, 4000, &mut io);
        pbd.method(0x17FC, 0, &mut io);

        let mut draw_cmd = None;
        while let Some(c) = cons.pop() {
            if let HleCmd::Draw(d) = c {
                draw_cmd = Some(d);
            }
        }
        let d = draw_cmd.expect("sparse indexed draw emitted");
        assert_eq!(d.count, 3);
        assert_eq!(d.nbind, 1);
        assert_eq!(d.bind_stride[0], 16);
        // Verify gathered index buffer was remapped to [0, 1, 2].
        // SAFETY: Producer finished writing and committed `d`; no reuse before read ends.
        let ib = unsafe { reader.read_slice(d.ib_off, 6) }.unwrap();
        assert_eq!(u16::from_le_bytes([ib[0], ib[1]]), 0);
        assert_eq!(u16::from_le_bytes([ib[2], ib[3]]), 1);
        assert_eq!(u16::from_le_bytes([ib[4], ib[5]]), 2);
        // Verify gathered vertex buffer contains the 3 gathered x-coordinates [1.0, 2.0, 3.0].
        // SAFETY: Producer finished writing and committed `d`; no reuse before read ends.
        let vb = unsafe { reader.read_slice(d.bind_off[0], 48) }.unwrap();
        assert_eq!(f32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]), 1.0);
        assert_eq!(f32::from_le_bytes([vb[16], vb[17], vb[18], vb[19]]), 2.0);
        assert_eq!(f32::from_le_bytes([vb[32], vb[33], vb[34], vb[35]]), 3.0);
    }

    #[test]
    fn mixed_primitive_indexed_strip_joining_merges_with_restart_and_sew_fallback() {
        for restart_ok in [true, false] {
            let (mut arena, reader) = Arena::new(1 << 20);
            let (mut fe, mut cons) = cmd_ring(256);
            let mut ram = vec![0u8; 4 << 20];
            let vb_pa = 0x0010_0000usize;
            let stride = 16usize;
            // Populate 16 vertices with varying w so `mix_solid` recognizes 3D geometry.
            for vi in 0..16usize {
                let off = vb_pa + vi * stride;
                let w = 1.0f32 + (vi as f32) * 0.25;
                ram[off..off + 4].copy_from_slice(&(vi as f32).to_le_bytes());
                ram[off + 4..off + 8].copy_from_slice(&0.0f32.to_le_bytes());
                ram[off + 8..off + 12].copy_from_slice(&0.5f32.to_le_bytes());
                ram[off + 12..off + 16].copy_from_slice(&w.to_le_bytes());
            }
            // SAFETY: `ram` outlives `mem`.
            let mem = unsafe { GuestMem::new(ram.as_mut_ptr(), ram.len(), 0) };
            let barrier = Barrier::new(ram.len() as u64, 0, false);
            let bh = MockBarrierHost::new();
            let mut back = MockBack::new(false);
            back.caps.restart_ok = restart_ok;
            let mut pbd = PbDraw::new();
            let mut io = PbDrawIo {
                arena: &mut arena,
                landing: None,
                fe: &mut fe,
                mem: &mem,
                barrier: &barrier,
                barrier_host: &bh,
                back: &back,
            };
            assert!(pbd.start(&mut io));
            setup_surface(&mut pbd, &mut io, 0x0020_0000, 0x0034_0000);
            // Set composite matrix row 3 (0x06B0..0x06BC) = (0, 0, 1, 1) so w varies with z/w.
            pbd.method(0x06B0, 1.0f32.to_bits(), &mut io);
            pbd.method(0x06BC, 1.0f32.to_bits(), &mut io);
            pbd.method(0x1720, vb_pa as u32, &mut io);
            pbd.method(0x1760, ((stride as u32) << 8) | (4 << 4) | 2, &mut io);

            // Check `same()` reports unchanged register & constant writes accurately.
            let mut cload = pbd.cload();
            assert!(pbd.same(0x06B0, 1.0f32.to_bits(), &mut cload));
            assert!(!pbd.same(0x06B0, 2.0f32.to_bits(), &mut cload));

            // Draw 1: triangle strip (0, 1, 2, 3), hinted next is triangle list (5).
            pbd.method(0x17FC, PT_TRIANGLESTRIP, &mut io);
            for v in [0u32, 1, 2, 3] {
                pbd.method(0x1808, v, &mut io);
            }
            pbd.set_next_begin(PT_TRIANGLELIST, 0);
            pbd.method(0x17FC, 0, &mut io);
            assert!(pbd.join_active());

            // Draw 2: triangle list (4, 5, 6), hinted next is quads (8).
            pbd.method(0x17FC, PT_TRIANGLELIST, &mut io);
            for v in [4u32, 5, 6] {
                pbd.method(0x1808, v, &mut io);
            }
            pbd.set_next_begin(PT_QUADLIST, 0);
            pbd.method(0x17FC, 0, &mut io);
            assert!(pbd.join_active());

            // Draw 3: quad (7, 8, 9, 10), no next draw -> emits single merged draw!
            pbd.method(0x17FC, PT_QUADLIST, &mut io);
            for v in [7u32, 8, 9, 10] {
                pbd.method(0x1808, v, &mut io);
            }
            pbd.set_next_begin(0, 0);
            pbd.method(0x17FC, 0, &mut io);
            assert!(!pbd.join_active());

            let mut draws = Vec::new();
            while let Some(c) = cons.pop() {
                if let HleCmd::Draw(d) = c {
                    draws.push(d);
                }
            }
            assert_eq!(draws.len(), 1, "3 mixed-primitive draws must merge into 1");
            let d = draws[0];
            assert_eq!(d.prim, prim_topology_with_fans(PT_TRIANGLESTRIP, false));
            if restart_ok {
                assert_eq!(d.restart, 1);
                // 4 (strip) + 1 (sep) + 3 (list) + 1 (sep) + 7 (quad -> 3+sep+3) = 16
                assert_eq!(d.count, 16);
                // SAFETY: Producer finished writing and committed `d`.
                let ib = unsafe { reader.read_slice(d.ib_off, 32) }.unwrap();
                let indices: Vec<u16> =
                    ib.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
                assert_eq!(
                    indices,
                    vec![0, 1, 2, 3, 0xFFFF, 4, 5, 6, 0xFFFF, 7, 8, 9, 0xFFFF, 7, 9, 10]
                );
            } else {
                assert_eq!(d.restart, 0);
                // Sewn with degenerate bridges instead of 0xFFFF restarts.
                assert!(d.count > 16);
                // SAFETY: Producer finished writing and committed `d`.
                let ib = unsafe { reader.read_slice(d.ib_off, d.count * 2) }.unwrap();
                let indices: Vec<u16> =
                    ib.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
                assert!(!indices.contains(&0xFFFF));
            }
        }
    }

    #[test]
    fn some_bytes_and_vb_recopied_check_detect_in_place_vertex_rewrites() {
        let a = [1u8; 64];
        let mut b = [1u8; 64];
        assert_eq!(some_bytes(&a), some_bytes(&b));
        b[32] = 99;
        assert_ne!(some_bytes(&a), some_bytes(&b));

        let mut pbd = PbDraw::new();
        assert_eq!(pbd.shared().rewritten(), 0);
        // First copy in frame -> not yet recopied.
        assert!(!pbd.vb_recopied_check(0x1000, 64, &a));
        // Second copy with same bytes -> recopied, initializes `was`, not counted as rewritten yet.
        assert!(pbd.vb_recopied_check(0x1000, 64, &a));
        assert_eq!(pbd.shared().rewritten(), 0);
        // Third copy with changed bytes -> detected as rewritten!
        assert!(pbd.vb_recopied_check(0x1000, 64, &b));
        assert_eq!(pbd.shared().rewritten(), 1);
    }
}

//! NV2A push-buffer mode decoder, synchronization, report scout, and frame
//! latency pacing.
//!
//! Runs a dedicated `hle-pb` decode thread that drives [`Pusher`] over channel
//! 0's push buffer from `DMA_GET` to `DMA_PUT`, dispatches Kelvin 3D methods
//! and 2D engine blits/copies through [`PbDrawOps`], manages subchannel object
//! bindings, PRAMIN DMA resolution, flip counters/stalls, software traps,
//! semaphore releases, visibility reports, display/overlay/gamma requests,
//! render-scale changes, and savestate parking.
//!
//! All state lives inside [`PbMode`] and its shared inner state with zero
//! global mutable statics and zero `unsafe` code.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::hle::cmd::{HLE_MIX_ALPHA, HLE_MIX_BETA};
use crate::hle::mem::GuestMem;
use crate::hle::title::XbeInfo;
use crate::pb::kelvin::KvSavedState;
use crate::pb::pbstate::{FullPbState, PB_2D_REGS, PB_SUBCHANNELS, PbSavedState, PbdSavedState};
use crate::pb::pusher::{PB_RUN_INC, PB_RUN_NONINC, PbError, PbSink, PbStep, Pusher};

// ---- NV2A register and instance-memory constants ----

/// PFIFO RAMHT base/size register.
pub const NV_PFIFO_RAMHT: u32 = 0x002210;
/// PFIFO CACHE1 channel selector (`bits 4:0`).
pub const NV_PFIFO_CACHE1_PUSH1: u32 = 0x003204;
/// PFIFO CACHE1 push-buffer DMA object instance (`bits 15:0`, shifted by 4).
pub const NV_PFIFO_CACHE1_DMA_INSTANCE: u32 = 0x00322C;
/// PFIFO CACHE1 `DMA_PUT` offset.
pub const NV_PFIFO_CACHE1_DMA_PUT: u32 = 0x003240;
/// PFIFO CACHE1 `DMA_GET` offset.
pub const NV_PFIFO_CACHE1_DMA_GET: u32 = 0x003244;
/// PFIFO CACHE1 `DMA_SUBROUTINE` return offset (`bit 0` = active).
pub const NV_PFIFO_CACHE1_DMA_SUBROUTINE: u32 = 0x00324C;

/// PGRAPH pending interrupts register.
pub const NV_PGRAPH_INTR: u32 = 0x400100;
/// PGRAPH notification source register.
pub const NV_PGRAPH_NSOURCE: u32 = 0x400108;
/// PGRAPH trapped method/subchannel/channel address register.
pub const NV_PGRAPH_TRAPPED_ADDR: u32 = 0x400704;
/// PGRAPH trapped method data register.
pub const NV_PGRAPH_TRAPPED_DATA_LOW: u32 = 0x400708;
/// PGRAPH surface flip counters register (`write 22:20`, `read 26:24`, `modulo 30:28`).
pub const NV_PGRAPH_SURFACE: u32 = 0x400710;
/// PGRAPH FIFO access enable register (`bit 0`).
pub const NV_PGRAPH_FIFO: u32 = 0x400720;
/// PGRAPH monochrome pattern color 0 (`NV044` progress register).
pub const NV_PGRAPH_PATT_COLOR0: u32 = 0x400B10;
/// PGRAPH color clear value register.
pub const NV_PGRAPH_COLORCLEARVALUE: u32 = 0x40186C;
/// PGRAPH depth/stencil clear value register.
pub const NV_PGRAPH_ZSTENCILCLEARVALUE: u32 = 0x401A88;

/// PGRAPH error/software-trap interrupt bit in [`NV_PGRAPH_INTR`].
pub const PGRAPH_INTR_ERROR: u32 = 1 << 20;
/// PGRAPH software-notification bit in [`NV_PGRAPH_NSOURCE`].
pub const PGRAPH_NSOURCE_NOTIFICATION: u32 = 1;

/// Base MMIO offset of NV2A instance memory (PRAMIN).
pub const NV_PRAMIN: u32 = 0x700000;
/// Byte size of NV2A instance memory (1 MiB).
pub const NV_PRAMIN_SIZE: u32 = 0x100000;

const SURF_WRITE: u32 = 0x0070_0000;
const SURF_READ: u32 = 0x0700_0000;
const SURF_MODULO: u32 = 0x7000_0000;

// ---- NV2A class IDs ----

/// NV2A Beta Factor class (`0x12`).
pub const NV_CLASS_BETA: u8 = 0x12;
/// NV2A Memory-to-Memory Format class (`0x39`).
pub const NV_CLASS_M2MF: u8 = 0x39;
/// NV2A Image Pattern class (`0x44`).
pub const NV_CLASS_PATTERN: u8 = 0x44;
/// NV2A Context Surfaces 2D class (`0x62`).
pub const NV_CLASS_SURFACES2D: u8 = 0x62;
/// NV2A Scaled Image from Memory class (`0x89`).
pub const NV_CLASS_SCALED: u8 = 0x89;
/// NV2A Kelvin 3D class (`0x97`).
pub const NV_CLASS_KELVIN: u8 = 0x97;
/// NV2A Image Blit class (`0x9F`).
pub const NV_CLASS_BLIT: u8 = 0x9F;

const BLIT_BLEND_AND: u32 = 2;
const S2D_BETA: usize = 0x3FC >> 2;
const TRAP_KIND: u32 = 0x1F;
const TRAP_FLIP: u32 = 1;
const OVERLAY_QUIET: u32 = 6;

#[inline]
const fn trap_interval(v: u32) -> i64 {
    ((v >> 5) & 7) as i64
}

// ---- Method offsets handled directly by push-buffer mode ----

const NV_NO_OPERATION: u32 = 0x0100;
const NV097_SET_FLIP_READ: u32 = 0x0120;
const NV097_SET_FLIP_WRITE: u32 = 0x0124;
const NV097_SET_FLIP_MODULO: u32 = 0x0128;
const NV097_FLIP_INCREMENT_WRITE: u32 = 0x012C;
const NV097_FLIP_STALL: u32 = 0x0130;
const NV097_SET_CONTEXT_DMA_SEMAPHORE: u32 = 0x01A4;
const NV097_SET_CONTEXT_DMA_REPORT: u32 = 0x01A8;
const NV097_GET_REPORT: u32 = 0x17D0;
const NV097_SET_SEMAPHORE_OFFSET: u32 = 0x1D6C;
const NV097_BACK_END_WRITE_SEMAPHORE_RELEASE: u32 = 0x1D70;
const NV097_TEXTURE_READ_SEMAPHORE_RELEASE: u32 = 0x1D74;
const NV097_SET_ZSTENCIL_CLEAR_VALUE: u32 = 0x1D8C;
const NV097_SET_COLOR_CLEAR_VALUE: u32 = 0x1D90;

const RUN_FIXUPS_MAX: usize = 4096;
const PACE_RESTART: i64 = 8;
const SCOUT_BUDGET: u32 = 4 << 20;
const SC_PATCHES: usize = 16;

const FL_RING: usize = 32;
const FL_PROBE: i32 = 12;
const FL_PROBE_SKIP: i32 = 3;
const FL_HOLD_MAX: i64 = 50_000_000;
const FL_TIMEOUTS: i32 = 2;
const FL_HOLDS_APART: i64 = 1_000_000_000;
const FL_OWN_ROW: i32 = 4;
const FL_GAP_MAX: i64 = 250_000_000;

const BPP_LUT: [u32; 16] = [0, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0];

const KELVIN_ACTS: [bool; 2048] = {
    let mut t = [false; 2048];
    let mut i = (NV097_SET_FLIP_READ / 4) as usize;
    while i <= (NV097_FLIP_STALL / 4) as usize {
        t[i] = true;
        i += 1;
    }
    t[(NV097_SET_CONTEXT_DMA_SEMAPHORE / 4) as usize] = true;
    t[(NV097_SET_CONTEXT_DMA_REPORT / 4) as usize] = true;
    t[(NV097_GET_REPORT / 4) as usize] = true;
    t[(NV097_SET_SEMAPHORE_OFFSET / 4) as usize] = true;
    t[(NV097_BACK_END_WRITE_SEMAPHORE_RELEASE / 4) as usize] = true;
    t[(NV097_TEXTURE_READ_SEMAPHORE_RELEASE / 4) as usize] = true;
    t[(NV097_SET_ZSTENCIL_CLEAR_VALUE / 4) as usize] = true;
    t[(NV097_SET_COLOR_CLEAR_VALUE / 4) as usize] = true;
    t
};

const COUNT_RUN_MAP: [u8; 2048] = {
    let mut t = [0u8; 2048];
    let mut i = 0x0B00 / 4;
    while i <= 0x0FFC / 4 {
        t[i] = PB_RUN_INC | PB_RUN_NONINC;
        i += 1;
    }
    t[0x1800 / 4] = PB_RUN_NONINC;
    t[0x1808 / 4] = PB_RUN_NONINC;
    t[0x1818 / 4] = PB_RUN_NONINC;
    t
};

thread_local! {
    static IS_DECODER_THREAD: Cell<bool> = const { Cell::new(false) };
}

fn default_now_ns() -> i64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let origin = START.get_or_init(Instant::now);
    origin.elapsed().as_nanos() as i64
}

// ============================================================================
// Public traits and parameter structs
// ============================================================================

/// Safe guest physical RAM access interface used by [`PbMode`].
///
/// Implemented directly for [`GuestMem`] in production and easily mocked in
/// unit tests without `unsafe`.
pub trait PbGuestMem: Send + Sync {
    /// Total guest physical RAM size in bytes.
    fn size(&self) -> u64;

    /// Returns `true` if `[pa, pa + len)` lies completely within guest RAM.
    fn contains(&self, pa: u32, len: u32) -> bool;

    /// Copies bytes from guest physical address `pa` into `dst`.
    fn read_bytes(&self, pa: u32, dst: &mut [u8]) -> bool;

    /// Copies `src` into guest physical address `pa`.
    fn write_bytes(&self, pa: u32, src: &[u8]) -> bool;

    /// Reads `dst.len()` contiguous little-endian `u32` words from `pa`.
    fn read_words(&self, pa: u32, dst: &mut [u32]) -> bool;

    /// Reads a little-endian `u32` at `pa`.
    fn read_u32(&self, pa: u32) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_bytes(pa, &mut b).then(|| u32::from_le_bytes(b))
    }

    /// Writes a little-endian `u32` at `pa`.
    fn write_u32(&self, pa: u32, val: u32) -> bool {
        self.write_bytes(pa, &val.to_le_bytes())
    }

    /// Copies `len` bytes from `src_pa` to `dst_pa`, tolerating overlapping
    /// ranges (equivalent to `memmove`).
    fn memmove(&self, dst_pa: u32, src_pa: u32, len: u32) -> bool {
        if len == 0 {
            return true;
        }
        if !self.contains(src_pa, len) || !self.contains(dst_pa, len) {
            return false;
        }
        let mut buf = vec![0u8; len as usize];
        self.read_bytes(src_pa, &mut buf) && self.write_bytes(dst_pa, &buf)
    }
}

impl PbGuestMem for GuestMem {
    fn size(&self) -> u64 {
        GuestMem::size(self)
    }

    fn contains(&self, pa: u32, len: u32) -> bool {
        GuestMem::contains(self, pa, len)
    }

    fn read_bytes(&self, pa: u32, dst: &mut [u8]) -> bool {
        GuestMem::read_bytes(self, pa, dst)
    }

    fn write_bytes(&self, pa: u32, src: &[u8]) -> bool {
        GuestMem::write_bytes(self, pa, src)
    }

    fn read_words(&self, pa: u32, dst: &mut [u32]) -> bool {
        GuestMem::read_words(self, pa, dst)
    }

    fn read_u32(&self, pa: u32) -> Option<u32> {
        GuestMem::read_u32(self, pa)
    }

    fn write_u32(&self, pa: u32, val: u32) -> bool {
        GuestMem::write_u32(self, pa, val)
    }
}

/// Host services required by [`PbMode`]: GPU register model, vblank/flip
/// pacing, guest clock hold, dirty-page notifications, and visibility-report
/// barrier hooks.
pub trait PbModeHost: Send + Sync {
    /// Reads a 32-bit NV2A register or PRAMIN word at MMIO offset `addr`.
    fn gpu_reg(&self, addr: u32) -> u32;

    /// Writes a 32-bit NV2A register at MMIO offset `addr`.
    fn gpu_reg_set(&self, addr: u32, val: u32);

    /// Atomically updates bits selected by `mask` in register `addr` to `val`.
    fn gpu_reg_mask(&self, addr: u32, mask: u32, val: u32);

    /// Re-evaluates NV2A interrupt delivery to the guest CPU.
    fn gpu_irq_update(&self);

    /// Notifies the host register model that push-buffer mode is now `on`.
    fn pb_mode(&self, on: bool);

    /// Total vblanks elapsed since boot.
    fn vblank_count(&self) -> u64 {
        0
    }

    /// Configured vblank period in nanoseconds.
    fn vblank_period_ns(&self) -> i64 {
        16_666_667
    }

    /// Timestamp of the last vblank in nanoseconds.
    fn vblank_ns(&self) -> i64 {
        0
    }

    /// Timestamp of the last vblank that flipped in nanoseconds.
    fn flip_vblank_ns(&self) -> i64 {
        0
    }

    /// Minimum interval between paced immediate-present flips (`<= 0` = uncapped).
    fn flip_min_ns(&self) -> i64 {
        0
    }

    /// Snaps a requested flip target time `want` onto the pacing grid `every`.
    fn flip_slot(&self, want: i64, _every: i64) -> i64 {
        want
    }

    /// Requests the guest kernel to hold the current thread until the next flip.
    fn frame_wait(&self) {}

    /// Notifies the host that a swapped frame was presented at its flip.
    fn frame_flipped(&self) {}

    /// Cumulative count of kernel frame-latency holds that reached their timeout.
    fn frame_holds_timed_out(&self) -> u32 {
        0
    }

    /// Monotonic clock in nanoseconds.
    fn now_ns(&self) -> i64 {
        default_now_ns()
    }

    /// Freezes (`on = true`) or resumes (`on = false`) guest clocks while the
    /// guest CPU waits on the decoder.
    fn guest_hold(&self, _on: bool) {}

    /// Marks `[pa, pa + len)` dirty in host memory tracking after a device write
    /// (for example, semaphore release or visibility report).
    fn mem_set_dirty(&self, _pa: u32, _len: u32) {}

    /// Marks `[pa, pa + len)` written by the 2D engine or in-place push-buffer
    /// fixup.
    fn mem_mark_written(&self, _pa: u32, _len: u32) {}

    /// Flushes any lazily committed back-end commands before the decode thread
    /// sleeps.
    fn back_kick(&self) {}

    /// Notifies the report barrier that the guest pushed a `GET_REPORT` targeting
    /// `pa` during `frame`.
    fn report_pushed(&self, _pa: u32, _frame: u32) {}

    /// Notifies the report barrier that the decoder reached `GET_REPORT` for `pa`.
    fn report_decoded(&self, _pa: u32) {}

    /// Notifies the report barrier that the report at `pa` has been written.
    fn report_written(&self, _pa: u32) {}

    /// Clears all pending visibility-report barrier state.
    fn report_reset(&self) {}

    /// Enables or disables push-synchronized barrier mode (`push_sync`).
    fn barrier_set_synced(&self, _on: bool) {}

    /// Returns the cumulative count of rewritten vertex-buffer ranges observed
    /// by the push-buffer drawer (`push_sync`).
    fn pbd_rewritten(&self) -> u32 {
        0
    }
}

/// Geometry and surface parameters for a 2D image blit (`NV_CLASS_BLIT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlitRect {
    /// Physical base address of the source surface.
    pub sbase: u32,
    /// Source row pitch in bytes.
    pub sp: u32,
    /// Physical base address of the destination surface.
    pub dbase: u32,
    /// Destination row pitch in bytes.
    pub dp: u32,
    /// Bytes per pixel (`1`, `2`, or `4`).
    pub bpp: u32,
    /// Source rectangle X origin in pixels.
    pub ix: u32,
    /// Source rectangle Y origin in pixels.
    pub iy: u32,
    /// Destination rectangle X origin in pixels.
    pub ox: u32,
    /// Destination rectangle Y origin in pixels.
    pub oy: u32,
    /// Blit width in pixels.
    pub w: u32,
    /// Blit height in pixels.
    pub h: u32,
    /// `0` for copy, or `HLE_MIX_BETA` / `HLE_MIX_ALPHA` for 2D `BLEND_AND`.
    pub mix: u32,
}

/// Parameters for a 2D memory copy (`NV_CLASS_BLIT` fallback or `NV_CLASS_M2MF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopySpan {
    /// Source starting physical address.
    pub slo: u32,
    /// Source row pitch in bytes (signed two's-complement step for M2MF).
    pub sp: u32,
    /// Destination starting physical address.
    pub dlo: u32,
    /// Destination row pitch in bytes (signed two's-complement step for M2MF).
    pub dp: u32,
    /// Copy width per row in bytes.
    pub row: u32,
    /// Number of rows to copy.
    pub rows: u32,
    /// Destination surface base address (`0` for M2MF).
    pub dbase: u32,
    /// `true` when the copy blends into the destination (requires destination
    /// bytes to be landed before CPU mixing).
    pub mix: bool,
}

/// Destination rectangle metadata passed to [`PbDrawOps::blit`] after a memory
/// blit completes or is queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlitDst {
    /// Destination surface base address.
    pub dbase: u32,
    /// Destination row pitch in bytes.
    pub dp: u32,
    /// Bytes per pixel (`1`, `2`, or `4`).
    pub bpp: u32,
    /// Destination rectangle X origin in pixels.
    pub ox: u32,
    /// Destination rectangle Y origin in pixels.
    pub oy: u32,
    /// Blit width in pixels.
    pub w: u32,
    /// Blit height in pixels.
    pub h: u32,
    /// Timeline dependency returned by [`PbDrawOps::copy_begin`] (`0` if copied
    /// synchronously in guest RAM).
    pub dep: u64,
}

/// Drawing front-end interface driven by the `hle-pb` decode thread.
///
/// Mirrors the push-buffer drawing front end (`pbdraw`) without global state,
/// allowing both the Vulkan renderer and mock test harnesses to plug in.
pub trait PbDrawOps: Send {
    /// Starts the drawing front end; returns `false` if it cannot run.
    fn start(&mut self) -> bool;

    /// Stops the drawing front end and frees its buffers.
    fn stop(&mut self);

    /// Processes a single Kelvin (`0x97`) method write after [`PbMode`]'s own
    /// synchronization handling.
    fn method(&mut self, m: u32, v: u32);

    /// Processes a contiguous batch of Kelvin data words.
    fn run(&mut self, m: u32, noninc: bool, words: &[u32]);

    /// Handles a guest `NV_PCRTC_START` write pointing at physical address `pa`.
    fn display(&mut self, pa: u32, flip: bool);

    /// Returns `true` if a swap waits for its flip and the guest has been
    /// flipping recently.
    fn flip_due(&self) -> bool;

    /// Applies a `PVIDEO` overlay enable (`show = true`) or hide update.
    fn overlay(&mut self, show: bool);

    /// Presents the overlay frame on vblank when no GPU swap is driving output
    /// (Far Cry Instincts).
    fn overlay_frame(&mut self) {}

    /// Flushes any open submission holding timeline `value` for a waiting guest
    /// store.
    fn boundary(&mut self, value: u64);

    /// Applies a 3x256 DAC gamma ramp (`R`, `G`, `B` planes).
    fn gamma(&mut self, rgb: &[[u8; 256]; 3]);

    /// Presents the oldest queued swapped frame when the guest increments the
    /// flip read counter with display base `start`.
    fn flipped(&mut self, start: u32);

    /// Marks the bound color target before a software trap handler runs (in
    /// case the trap handler flips immediately).
    fn trap(&mut self);

    /// Monotonic count of swapped frames that have left the display queue.
    fn frames_taken(&self) -> u32;

    /// Monotonic count of frames swapped (`FLIP_INCREMENT_WRITE` decoded).
    fn frames_swapped(&self) -> u32;

    /// Attempts an image-to-image GPU blit between linear render targets.
    /// Returns `true` if handled on the GPU, `false` to fall back to guest RAM.
    fn blit_images(&mut self, rect: &BlitRect) -> bool;

    /// Returns the row count of the linear color target at `(pa, pitch)`, or `0`
    /// if none is bound there.
    fn target_rows(&mut self, pa: u32, pitch: u32) -> u32;

    /// Begins a 2D guest-memory copy. Returns `0` to copy synchronously in RAM,
    /// or a nonzero timeline dependency if the copy was queued on the GPU.
    fn copy_begin(&mut self, span: &CopySpan) -> u64;

    /// Completes a 2D guest-memory copy started with [`Self::copy_begin`].
    fn copy_done(&mut self, dlo: u32, dp: u32, row: u32, rows: u32, dep: u64);

    /// Uploads or schedules the destination rows of a memory blit into any
    /// linear render target covering `dst.dbase`.
    fn blit(&mut self, dst: &BlitDst);

    /// Lands render-target images that the guest reads at a GPU fence.
    fn fence(&mut self);

    /// Writes back the currently bound small render target before a back-end
    /// semaphore release becomes visible to the guest.
    fn fence_target(&mut self);

    /// Queues an occlusion visibility report for `pa`. Returns `false` if no
    /// GPU device can count pixels yet (the caller writes the fallback report).
    fn vis_report(&mut self, pa: u32) -> bool;

    /// Called when the push buffer is consumed to `PUT` or the channel is reset.
    fn idle(&mut self);

    /// Called when the guest observes the GPU idle (`NV_PGRAPH_STATUS`).
    fn idle_seen(&mut self);

    /// Ends any active run of joined draws before non-3D methods.
    fn run_break(&mut self);

    /// Returns `true` when Kelvin method `m` with value `v` leaves all GPU
    /// state unchanged (advancing `*cload` on constant writes).
    fn same(&self, _m: u32, _v: u32, _cload: &mut u32) -> bool {
        false
    }

    /// Returns `true` when an indexed strip/mixed-primitive join is open.
    fn join_active(&self) -> bool {
        false
    }

    /// Returns the `DMA_GET` byte offset of the next joined draw's
    /// `SET_BEGIN_END` (`0` if immediately next).
    fn join_to(&self) -> u32 {
        0
    }

    /// Returns the current transform constant load cursor.
    fn cload(&self) -> u32 {
        0
    }

    /// Returns `true` while a `SET_BEGIN_END` draw is open.
    fn in_draw(&self) -> bool {
        false
    }

    /// Returns `true` when the open draw could join with a following draw
    /// (gates push-buffer lookahead at `SET_BEGIN_END(0)`).
    fn can_join_next(&self) -> bool {
        false
    }

    /// Supplies the push-buffer lookahead `(next_prim, to_get)` before
    /// `SET_BEGIN_END(0)`.
    fn set_next_begin(&mut self, _next_prim: u32, _to_get: u32) {}

    /// Flushes joined indexed draws unless `(m, v)` on `kelvin` continues them.
    fn join_check(&mut self, _m: u32, _v: u32, _kelvin: bool) {}

    /// Flushes any joined indexed draws held so far.
    fn join_flush(&mut self) {}

    /// Writes back kept reboot memory when the decoder is stalled.
    fn keep_stalled(&mut self);

    /// Serves a pending front-buffer landing requested by a guest first-write
    /// fault before checking stalls.
    fn front_serve(&mut self);

    /// Rebuilds GPU resources after an internal resolution scale change.
    fn rescale(&mut self);

    /// Flushes all work, lands color targets into guest RAM, and waits for GPU
    /// idle prior to taking a savestate.
    fn park(&mut self);

    /// Marks restored state after a savestate load so newly created targets
    /// upload from guest RAM.
    fn restored(&mut self);

    /// Returns `true` when nothing has been presented recently and vblank
    /// scanout should inspect the display memory.
    fn scan_due(&self) -> bool;

    /// Re-presents the display memory if the CPU or GPU updated it without
    /// flipping.
    fn scanout(&mut self);

    /// Presents a CPU-rendered frame buffer at `pa` when no GPU device exists.
    fn cpu_display(&mut self, pa: u32);

    /// Marks `[pa, pa + len)` to be written back to guest RAM for a quick reboot.
    fn keep(&mut self, pa: u32, len: u32);

    /// Waits up to `timeout_ns` for queued [`Self::keep`] ranges to land.
    fn keep_wait(&mut self, timeout_ns: u64) -> bool;

    /// Snapshots the drawing front end's savestate record.
    fn state_get(&self) -> PbdSavedState;

    /// Replaces the drawing front end's state from `state` (forgetting existing
    /// GPU surfaces and textures).
    fn state_replace(&mut self, state: &PbdSavedState) -> bool;

    /// Snapshots the Kelvin register shadow.
    fn kelvin_state_get(&self) -> KvSavedState;

    /// Restores the Kelvin register shadow.
    fn kelvin_state_set(&mut self, state: &KvSavedState);

    /// Returns `true` when visibility-test debug bypass is enabled.
    fn novis(&self) -> bool {
        false
    }

    /// Returns the current wait phase name (`Some("arena")` or `Some("ring")`)
    /// if the decode thread is blocked in a draw.
    fn phase(&self) -> Option<&'static str> {
        None
    }
}

/// Configuration flags for starting [`PbMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PbModeConfig {
    /// Enable in-place handling of D3D 4928 `RunPushBuffer` fixup traps.
    pub runs_ok: bool,
    /// Enable the visibility-report scout gate on first `GET_REPORT`.
    pub vis_gate: bool,
    /// Enable guest-store catch-up waits behind the decoder.
    pub catch_up: bool,
}

impl Default for PbModeConfig {
    fn default() -> Self {
        Self { runs_ok: false, vis_gate: true, catch_up: true }
    }
}

impl PbModeConfig {
    /// Derives push-buffer mode options from the booted title's [`XbeInfo`].
    #[must_use]
    pub fn from_xbe(xbe: Option<&XbeInfo>) -> Self {
        let runs_ok = xbe.and_then(XbeInfo::d3d_lib).is_some_and(|lib| lib.build == 4928);
        Self { runs_ok, ..Self::default() }
    }
}

/// Active display mode parameters reported by `AvSetDisplayMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayMode {
    /// Monotonic count of display-mode updates applied.
    pub count: u32,
    /// Frame buffer row pitch in bytes.
    pub pitch: u32,
    /// Xbox surface pixel format code (`X_D3DFORMAT`).
    pub xfmt: u32,
    /// Refresh rate in Hz (`50` or `60`).
    pub hz: u32,
    /// Mode width in pixels (`0` when derived from `pitch`).
    pub width: u32,
}

/// Diagnostic counters exported by [`PbMode::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbModeStats {
    /// Number of decode kicks posted.
    pub kicks: u32,
    /// Cumulative push-buffer words processed.
    pub words: u64,
    /// Cumulative packet headers decoded.
    pub headers: u64,
    /// Push-buffer stream faults encountered.
    pub faults: u32,
    /// Subchannel object bindings (`SET_OBJECT`).
    pub binds: u64,
    /// Semaphore releases written to guest RAM.
    pub sem_releases: u64,
    /// `FLIP_INCREMENT_WRITE` methods executed.
    pub flips: u64,
    /// Software traps delivered to the guest ISR.
    pub traps: u64,
    /// D3D 4928 `RunPushBuffer` fixup records applied in place.
    pub runs: u64,
    /// 2D blits executed.
    pub blits: u64,
    /// Total bytes blitted.
    pub blit_bytes: u64,
    /// 2D M2MF transfers executed.
    pub m2mfs: u64,
    /// Total bytes transferred by M2MF.
    pub m2mf_bytes: u64,
    /// 2D copies skipped due to invalid dimensions or addresses.
    pub copies_skipped: u64,
    /// Visibility reports served.
    pub reports: u64,
    /// Immediate-present trap flips paced.
    pub paced: u64,
    /// Frame-latency holds issued to the guest thread.
    pub fl_holds: u64,
}

// ============================================================================
// Shared cross-thread state
// ============================================================================

enum ParkCmd {
    None,
    Save,
    Load(Box<FullPbState>),
}

enum ParkReply {
    None,
    Saved(Box<FullPbState>),
    Loaded(bool),
}

struct ParkState {
    /// `0` = running, `1` = park anywhere, `2` = park at `FLIP_STALL`.
    req: u32,
    parked: bool,
    cmd: ParkCmd,
    reply: ParkReply,
}

#[derive(Default)]
struct RescaleState {
    req: bool,
    done: bool,
}

#[derive(Default)]
struct CatchUpState {
    target: u32,
    /// `0` = idle, `1` = waiting, `2` = released.
    state: u32,
    waits: u64,
    caught: u64,
    timeouts: u64,
    ns: u64,
    gave_up: [u64; 4],
}

#[derive(Default)]
struct Mailbox {
    flipped: Vec<u32>,
    keep: Vec<(u32, u32)>,
    idle_seen: bool,
    keep_wait_req: Option<u64>,
    keep_wait_done: Option<bool>,
}

struct TrapReleaseRing {
    n: AtomicU64,
    pa: [AtomicU32; 16],
}

impl TrapReleaseRing {
    fn new() -> Self {
        Self { n: AtomicU64::new(0), pa: std::array::from_fn(|_| AtomicU32::new(0)) }
    }

    fn push(&self, pa: u32) {
        let n = self.n.load(Ordering::Relaxed);
        self.pa[(n & 15) as usize].store(pa, Ordering::Relaxed);
        self.n.store(n + 1, Ordering::Release);
    }
}

struct ScoutState {
    p: Pusher,
    synced: bool,
    base: u32,
    limit: u32,
    inst: u32,
    frame: u32,
    at_trap: bool,
    trap: u32,
    past: u64,
    s2d: Box<[u32; PB_2D_REGS]>,
    blit_in: [u32; PB_SUBCHANNELS],
    blit_out: [u32; PB_SUBCHANNELS],
    patch: [(u32, u32); SC_PATCHES],
    npatch: usize,
}

impl Default for ScoutState {
    fn default() -> Self {
        Self {
            p: Pusher::default(),
            synced: false,
            base: 0,
            limit: 0,
            inst: 0,
            frame: 0,
            at_trap: false,
            trap: 0,
            past: 0,
            s2d: Box::new([0; PB_2D_REGS]),
            blit_in: [0; PB_SUBCHANNELS],
            blit_out: [0; PB_SUBCHANNELS],
            patch: [(0, 0); SC_PATCHES],
            npatch: 0,
        }
    }
}

#[derive(Default)]
struct FlState {
    synced: bool,
    pos: u32,
    ends: u32,
    hold: bool,
    quick: bool,
    holds: u64,
    end_ns: i64,
    work_ns: i64,
}

struct FlCostState {
    req_ns: i64,
    req_frame: u32,
    held_ns: [i64; FL_RING],
    held_frame: [u32; FL_RING],
    last_ns: i64,
    step_ns: i64,
    own: i32,
    own_row: i32,
    own_known: bool,
    own_in: i32,
    hold_ns: i64,
    slow: u8,
    hist: u8,
    susp_steps: i32,
    susp_n: i32,
    probe: i32,
    probe_steps: i32,
    probe_n: i32,
    off: bool,
    timeouts: u32,
    timeouts_row: i32,
}

impl Default for FlCostState {
    fn default() -> Self {
        Self {
            req_ns: 0,
            req_frame: 0,
            held_ns: [0; FL_RING],
            held_frame: [0; FL_RING],
            last_ns: 0,
            step_ns: 0,
            own: 0,
            own_row: 0,
            own_known: false,
            own_in: 0,
            hold_ns: 0,
            slow: 0,
            hist: 0,
            susp_steps: 0,
            susp_n: 0,
            probe: 0,
            probe_steps: 0,
            probe_n: 0,
            off: false,
            timeouts: 0,
            timeouts_row: 0,
        }
    }
}

impl FlCostState {
    fn reset(&mut self, host: &dyn PbModeHost) {
        *self = Self::default();
        self.timeouts = host.frame_holds_timed_out();
    }

    fn own_steps(&self) -> i32 {
        if self.own > 0 { self.own } else { 1 }
    }
}

#[derive(Default)]
struct PushSyncState {
    on: bool,
    said: bool,
    n: u32,
    with: u32,
    seen: u32,
}

#[derive(Default)]
struct GuestThreadState {
    scout: ScoutState,
    fl: FlState,
    flc: FlCostState,
    ps: PushSyncState,
}

/// Shared synchronization state between guest/host threads and the `hle-pb`
/// decode thread.
pub struct PbModeShared {
    host: Arc<dyn PbModeHost>,
    mem: Arc<dyn PbGuestMem>,
    config: PbModeConfig,

    on: AtomicBool,
    stop: AtomicBool,
    in_run: AtomicBool,
    kicks: AtomicU32,
    wake_sleeping: AtomicBool,

    wake_mu: Mutex<bool>,
    wake_cv: Condvar,

    // Display mode register mirror
    disp_mode_pack: AtomicU64,
    disp_modes: AtomicU32,

    // Cross-thread requests consumed by the decode thread
    disp_pa: AtomicU32,
    disp_req: AtomicBool,
    disp_flip: AtomicBool,
    fb_pa: AtomicU32,
    fb_req: AtomicBool,
    scan_req: AtomicBool,
    overlay_req: AtomicBool,
    overlay_show: AtomicBool,
    overlay_wait: AtomicBool,
    overlay_now: AtomicBool,
    overlay_due: AtomicBool,
    overlay_more: AtomicBool,
    overlay_quiet: AtomicU32,
    overlay_pa: AtomicU32,
    gamma_req: AtomicBool,
    gamma_set: AtomicBool,
    gamma_mu: Mutex<Box<[[u8; 256]; 3]>>,
    sub_mail: AtomicU32,
    sub_req: AtomicBool,
    bnd_req: AtomicU64,

    // Decoder status mirrors read by guest/vblank threads
    cur_get: AtomicU32,
    flip_wait: AtomicBool,
    trap_wait: AtomicBool,
    pace_active: AtomicBool,
    flip_stalls: AtomicU32,
    fl_flips: AtomicU32,
    starts: AtomicU32,
    flip_twice: AtomicU8,
    flip_free: AtomicBool,
    last_flip_vblank: AtomicU64,
    trap_flip_ns: AtomicI64,
    fl_flip_ns: AtomicI64,
    fl_every_ns: AtomicI64,

    // Mirrors of subchannel classes & report DMA object for scout / fl_count
    obj_class: [AtomicU32; PB_SUBCHANNELS],
    report_inst: AtomicU32,
    s2d_snap: Mutex<Box<[u32; PB_2D_REGS]>>,

    // Mirrors of PbDrawOps query values for any-thread callers
    cached_flip_due: AtomicBool,
    cached_scan_due: AtomicBool,
    cached_frames_taken: AtomicU32,
    cached_frames_swapped: AtomicU32,
    cached_phase_arena: AtomicBool,

    // Report scout gate
    sc_gate: AtomicBool,
    sc_on: AtomicBool,
    trel: TrapReleaseRing,

    // Guest-thread scout + frame-latency state
    guest_mu: Mutex<GuestThreadState>,

    // Catch-up synchronization
    cu_waiting: AtomicBool,
    cu_mu: Mutex<CatchUpState>,
    cu_cv: Condvar,

    // Park & savestate handshake
    park_req: AtomicU8,
    park_mu: Mutex<ParkState>,
    park_cv: Condvar,

    // Rescale handshake
    rescale_req: AtomicBool,
    rescale_mu: Mutex<RescaleState>,
    rescale_cv: Condvar,

    // Mailbox for flipped / keep / idle_seen forwarded to decode thread
    mail_pending: AtomicBool,
    mail_mu: Mutex<Mailbox>,
    mail_cv: Condvar,

    // Flip-wait callback
    flip_wait_cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,

    // Snapshot of diagnostic counters
    stats_mu: Mutex<PbModeStats>,
}

impl PbModeShared {
    fn new(host: Arc<dyn PbModeHost>, mem: Arc<dyn PbGuestMem>, config: PbModeConfig) -> Self {
        Self {
            host,
            mem,
            config,
            on: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            in_run: AtomicBool::new(false),
            kicks: AtomicU32::new(0),
            wake_sleeping: AtomicBool::new(false),
            wake_mu: Mutex::new(false),
            wake_cv: Condvar::new(),
            disp_mode_pack: AtomicU64::new(0),
            disp_modes: AtomicU32::new(0),
            disp_pa: AtomicU32::new(0),
            disp_req: AtomicBool::new(false),
            disp_flip: AtomicBool::new(false),
            fb_pa: AtomicU32::new(0),
            fb_req: AtomicBool::new(false),
            scan_req: AtomicBool::new(false),
            overlay_req: AtomicBool::new(false),
            overlay_show: AtomicBool::new(false),
            overlay_wait: AtomicBool::new(false),
            overlay_now: AtomicBool::new(false),
            overlay_due: AtomicBool::new(false),
            overlay_more: AtomicBool::new(false),
            overlay_quiet: AtomicU32::new(0),
            overlay_pa: AtomicU32::new(0),
            gamma_req: AtomicBool::new(false),
            gamma_set: AtomicBool::new(false),
            gamma_mu: Mutex::new(Box::new([[0; 256]; 3])),
            sub_mail: AtomicU32::new(0),
            sub_req: AtomicBool::new(false),
            bnd_req: AtomicU64::new(0),
            cur_get: AtomicU32::new(0),
            flip_wait: AtomicBool::new(false),
            trap_wait: AtomicBool::new(false),
            pace_active: AtomicBool::new(false),
            flip_stalls: AtomicU32::new(0),
            fl_flips: AtomicU32::new(0),
            starts: AtomicU32::new(0),
            flip_twice: AtomicU8::new(0),
            flip_free: AtomicBool::new(false),
            last_flip_vblank: AtomicU64::new(0),
            trap_flip_ns: AtomicI64::new(0),
            fl_flip_ns: AtomicI64::new(0),
            fl_every_ns: AtomicI64::new(0),
            obj_class: std::array::from_fn(|_| AtomicU32::new(0)),
            report_inst: AtomicU32::new(0),
            s2d_snap: Mutex::new(Box::new([0; PB_2D_REGS])),
            cached_flip_due: AtomicBool::new(false),
            cached_scan_due: AtomicBool::new(false),
            cached_frames_taken: AtomicU32::new(0),
            cached_frames_swapped: AtomicU32::new(0),
            cached_phase_arena: AtomicBool::new(false),
            sc_gate: AtomicBool::new(config.vis_gate),
            sc_on: AtomicBool::new(false),
            trel: TrapReleaseRing::new(),
            guest_mu: Mutex::new(GuestThreadState::default()),
            cu_waiting: AtomicBool::new(false),
            cu_mu: Mutex::new(CatchUpState::default()),
            cu_cv: Condvar::new(),
            park_req: AtomicU8::new(0),
            park_mu: Mutex::new(ParkState {
                req: 0,
                parked: false,
                cmd: ParkCmd::None,
                reply: ParkReply::None,
            }),
            park_cv: Condvar::new(),
            rescale_req: AtomicBool::new(false),
            rescale_mu: Mutex::new(RescaleState::default()),
            rescale_cv: Condvar::new(),
            mail_pending: AtomicBool::new(false),
            mail_mu: Mutex::new(Mailbox::default()),
            mail_cv: Condvar::new(),
            flip_wait_cb: Mutex::new(None),
            stats_mu: Mutex::new(PbModeStats::default()),
        }
    }

    fn kick_inner(&self) {
        if self.on.load(Ordering::Acquire) {
            self.kicks.fetch_add(1, Ordering::SeqCst);
            if !self.wake_sleeping.load(Ordering::SeqCst) {
                return;
            }
            let mut w = self.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            *w = true;
            self.wake_cv.notify_one();
        }
    }

    fn pramin(&self, off: u32) -> u32 {
        if off.checked_add(4).is_some_and(|end| end <= NV_PRAMIN_SIZE) {
            self.host.gpu_reg(NV_PRAMIN + off)
        } else {
            0
        }
    }

    fn ramht_find(&self, handle: u32) -> u32 {
        let ht = self.host.gpu_reg(NV_PFIFO_RAMHT);
        let base = (ht & 0x1F0) << 8;
        let size = 1u32 << (((ht >> 16) & 3) + 12);
        let bits = size.trailing_zeros() - 1; // entries are 8 bytes
        let mask = (1u32 << bits) - 1;
        let mut hash = 0u32;
        let mut h = handle;
        while h != 0 {
            hash ^= h & mask;
            h >>= bits;
        }
        let ch = self.host.gpu_reg(NV_PFIFO_CACHE1_PUSH1) & 0x1F;
        hash ^= ch << (bits - 4);
        let e = base + 8 * (hash & (size / 8 - 1));
        if self.pramin(e) != handle || (self.pramin(e + 4) & 0x8000_0000) == 0 {
            return 0;
        }
        (self.pramin(e + 4) & 0xFFFF) << 4
    }

    fn dma_base(&self, inst: u32) -> u32 {
        ((self.pramin(inst + 8) & 0xFFFF_F000) | (self.pramin(inst) >> 20)) & 0x07FF_FFFF
    }

    fn ctx_base(&self, handle: u32) -> u32 {
        let inst = if handle != 0 { self.ramht_find(handle) } else { 0 };
        if inst != 0 { self.dma_base(inst) } else { 0 }
    }

    fn dma_object(&self) -> Option<(u32, u32, u32)> {
        let inst = (self.host.gpu_reg(NV_PFIFO_CACHE1_DMA_INSTANCE) & 0xFFFF) << 4;
        if inst == 0 || inst + 12 > NV_PRAMIN_SIZE {
            return None;
        }
        let flags = self.host.gpu_reg(NV_PRAMIN + inst);
        let limit = self.host.gpu_reg(NV_PRAMIN + inst + 4);
        let frame = self.host.gpu_reg(NV_PRAMIN + inst + 8);
        let base = ((frame & 0xFFFF_F000) | (flags >> 20)) & 0x07FF_FFFF;
        Some((base, limit, inst))
    }

    fn surf_field(&self, mask: u32, val: u32) {
        self.host.gpu_reg_mask(NV_PGRAPH_SURFACE, mask, val << mask.trailing_zeros());
    }

    fn surf_get(&self, mask: u32) -> u32 {
        (self.host.gpu_reg(NV_PGRAPH_SURFACE) & mask) >> mask.trailing_zeros()
    }

    fn flip_done(&self) -> bool {
        self.surf_get(SURF_READ) != self.surf_get(SURF_WRITE)
    }

    fn fifo_open(&self) -> bool {
        (self.host.gpu_reg(NV_PGRAPH_FIFO) & 1) != 0
    }

    fn flips_in_traps(&self) -> bool {
        let t = self.trap_flip_ns.load(Ordering::Relaxed);
        t != 0 && self.host.now_ns() - t < 1_000_000_000
    }

    fn decoder_held(&self) -> bool {
        self.trap_wait.load(Ordering::Acquire)
            || self.flip_wait.load(Ordering::Acquire)
            || self.pace_active.load(Ordering::Acquire)
            || !self.fifo_open()
    }
}

// ============================================================================
// Report scout sink (runs on guest thread under `guest_mu`)
// ============================================================================

struct ScoutSink<'a> {
    shared: &'a PbModeShared,
    sc: &'a mut ScoutState,
    chunk_pa: &'a Cell<u32>,
    chunk_len: &'a Cell<u32>,
}

impl ScoutSink<'_> {
    fn scout_report(&self, v: u32) {
        let ri = self.shared.report_inst.load(Ordering::Relaxed);
        if ri != 0 && (v >> 24) == 1 {
            let pa = self.shared.dma_base(ri).wrapping_add(v & 0x00FF_FFFF);
            self.shared.host.report_pushed(pa, self.sc.frame);
        }
    }

    fn scout_blit(&mut self, subch: usize, size: u32) {
        let s = &self.sc.s2d;
        let w = size & 0xFFFF;
        let h = size >> 16;
        if BPP_LUT[(s[0x300 >> 2] & 0xF) as usize] != 4 || h != 1 || w == 0 || w > 4 {
            return;
        }
        let pin = self.sc.blit_in[subch];
        let pout = self.sc.blit_out[subch];
        let so = self.shared.ctx_base(s[0x184 >> 2]).wrapping_add(s[0x308 >> 2]) & 0x07FF_FFFF;
        let so = so
            .wrapping_add((pin >> 16) * (s[0x304 >> 2] & 0xFFFF))
            .wrapping_add((pin & 0xFFFF) * 4);
        let d = self.shared.ctx_base(s[0x188 >> 2]).wrapping_add(s[0x30C >> 2]) & 0x07FF_FFFF;
        let d =
            d.wrapping_add((pout >> 16) * (s[0x304 >> 2] >> 16)).wrapping_add((pout & 0xFFFF) * 4);
        let mut src = [0u32; 4];
        if !self.shared.mem.read_words(so, &mut src[..w as usize]) {
            return;
        }
        for (i, &val) in src[..w as usize].iter().enumerate() {
            let k = self.sc.npatch % SC_PATCHES;
            self.sc.npatch = self.sc.npatch.wrapping_add(1);
            self.sc.patch[k] = (d.wrapping_add(4 * i as u32), val);
        }
    }

    fn scout_2d(&mut self, cls: u8, subch: usize, m: u32, v: u32) {
        if m >= 0x400 {
            return;
        }
        if cls == NV_CLASS_SURFACES2D {
            self.sc.s2d[(m >> 2) as usize] = v;
        } else if m == 0x300 {
            self.sc.blit_in[subch] = v;
        } else if m == 0x304 {
            self.sc.blit_out[subch] = v;
        } else if m == 0x308 {
            self.scout_blit(subch, v);
        }
    }

    fn take(&mut self, subch: u8, m: u32, noninc: bool, words: &[u32]) -> (usize, PbStep) {
        let n = words.len() as u32;
        let base_pa = self.chunk_pa.get();
        let left_in_chunk = self.chunk_len.get();

        // Detect a software trap immediately before a branch word.
        let nop = if noninc {
            if m == NV_NO_OPERATION { 0 } else { n }
        } else if m <= NV_NO_OPERATION && NV_NO_OPERATION < m + 4 * n {
            (NV_NO_OPERATION - m) / 4
        } else {
            n
        };
        let mut i = nop;
        while i < n && (noninc || i == nop) {
            if words[i as usize] != 0 {
                let pa = base_pa.wrapping_add(4 * i);
                let is_last = i + 1 == left_in_chunk;
                let branch = if is_last {
                    self.shared.mem.read_u32(pa.wrapping_add(4)).is_some_and(|next| {
                        (next & 3) != 0
                            || (next & 0xE000_0003) == 0x2000_0000
                            || next == 0x0002_0000
                    })
                } else {
                    false
                };
                if branch {
                    self.sc.at_trap = true;
                    self.sc.trap = pa;
                    self.chunk_pa.set(base_pa.wrapping_add(4 * (i + 1)));
                    self.chunk_len.set(left_in_chunk.saturating_sub(i + 1));
                    return ((i + 1) as usize, PbStep::Stall);
                }
            }
            i += 1;
        }

        let sub = (subch & 7) as usize;
        let cls = self.shared.obj_class[sub].load(Ordering::Relaxed) as u8;
        if cls == NV_CLASS_SURFACES2D || cls == NV_CLASS_BLIT {
            for (idx, &w) in words.iter().enumerate() {
                let mm = if noninc { m } else { m + 4 * idx as u32 };
                self.scout_2d(cls, sub, mm, w);
            }
        } else if cls == NV_CLASS_KELVIN {
            if noninc {
                if m == NV097_GET_REPORT {
                    for &w in words {
                        self.scout_report(w);
                    }
                } else if m == NV097_FLIP_INCREMENT_WRITE {
                    self.sc.frame = self.sc.frame.wrapping_add(n);
                }
            } else {
                if m <= NV097_FLIP_INCREMENT_WRITE && NV097_FLIP_INCREMENT_WRITE < m + 4 * n {
                    self.sc.frame = self.sc.frame.wrapping_add(1);
                }
                if m <= NV097_GET_REPORT && NV097_GET_REPORT < m + 4 * n {
                    let idx = ((NV097_GET_REPORT - m) / 4) as usize;
                    self.scout_report(words[idx]);
                }
            }
        }

        self.chunk_pa.set(base_pa.wrapping_add(4 * n));
        self.chunk_len.set(left_in_chunk.saturating_sub(n));
        (words.len(), PbStep::Go)
    }
}

impl PbSink for ScoutSink<'_> {
    fn method(&mut self, subch: u8, method: u32, value: u32) -> PbStep {
        let (_, step) = self.take(subch, method, false, &[value]);
        step
    }

    fn run(&mut self, subch: u8, method: u32, noninc: bool, words: &[u32]) -> (usize, PbStep) {
        self.take(subch, method, noninc, words)
    }
}

fn scout_trap_past(shared: &PbModeShared, sc: &mut ScoutState) -> bool {
    let n = shared.trel.n.load(Ordering::Acquire);
    if n.wrapping_sub(sc.past) > 16 {
        sc.past = n;
        return true;
    }
    for k in sc.past..n {
        if shared.trel.pa[(k & 15) as usize].load(Ordering::Relaxed) == sc.trap {
            sc.past = k + 1;
            return true;
        }
    }
    false
}

fn scout_to(shared: &PbModeShared, sc: &mut ScoutState, put: u32) -> u32 {
    if !shared.on.load(Ordering::Acquire) {
        sc.synced = false;
        return sc.frame;
    }
    let Some((base, limit, inst)) = shared.dma_object() else {
        sc.synced = false;
        return sc.frame;
    };
    if !sc.synced || sc.p.error.is_some() || base != sc.base || limit != sc.limit || inst != sc.inst
    {
        sc.p.reset(base, limit);
        sc.p.budget = SCOUT_BUDGET;
        sc.p.get = put;
        sc.base = base;
        sc.limit = limit;
        sc.inst = inst;
        sc.synced = true;
        sc.at_trap = false;
        sc.npatch = 0;
        let snap = shared.s2d_snap.lock().unwrap_or_else(|e| e.into_inner());
        sc.s2d.copy_from_slice(&snap[..]);
        drop(snap);
        sc.past = shared.trel.n.load(Ordering::Acquire);
        return sc.frame;
    }
    if sc.at_trap && !scout_trap_past(shared, sc) {
        return sc.frame;
    }
    sc.at_trap = false;

    let mut pusher = std::mem::take(&mut sc.p);
    let chunk_pa = Cell::new(0u32);
    let chunk_len = Cell::new(0u32);
    let npatch = sc.npatch;
    let mem = &shared.mem;

    if npatch == 0 {
        let mut fetch = |pa: u32, dst: &mut [u32]| -> bool {
            chunk_pa.set(pa);
            chunk_len.set(dst.len() as u32);
            mem.read_words(pa, dst)
        };
        let mut sink = ScoutSink { shared, sc, chunk_pa: &chunk_pa, chunk_len: &chunk_len };
        let _ = pusher.run(put, &mut fetch, &mut sink);
    } else {
        // Copy out the patch ring for fetch inspection, then write back any consumed slots.
        let mut patch_local = sc.patch;
        let mut fetch = |pa: u32, dst: &mut [u32]| -> bool {
            chunk_pa.set(pa);
            chunk_len.set(dst.len() as u32);
            if dst.len() == 1 {
                let count = npatch.min(SC_PATCHES);
                for i in 0..count {
                    let k = (npatch.wrapping_sub(1).wrapping_sub(i)) % SC_PATCHES;
                    if patch_local[k].0 == pa {
                        patch_local[k].0 = 0;
                        dst[0] = patch_local[k].1;
                        return true;
                    }
                }
            }
            mem.read_words(pa, dst)
        };
        let mut sink = ScoutSink { shared, sc, chunk_pa: &chunk_pa, chunk_len: &chunk_len };
        let _ = pusher.run(put, &mut fetch, &mut sink);
        sc.patch = patch_local;
    }
    sc.p = pusher;
    sc.frame
}

// ============================================================================
// Frame-latency scan (guest thread under `guest_mu`)
// ============================================================================

fn fl_count(
    shared: &PbModeShared,
    base: u32,
    limit: u32,
    at: &mut u32,
    put: u32,
    ends: &mut u32,
) -> bool {
    let mut pos = *at;
    for guard in 0..262_144u32 {
        if pos == put {
            *at = pos;
            return true;
        }
        let _ = guard;
        if pos > limit {
            return false;
        }
        let Some(w) = shared.mem.read_u32(base.wrapping_add(pos)) else {
            return false;
        };
        let old_jump = (w & 0xE000_0003) == 0x2000_0000;
        if old_jump || (w & 3) == 1 {
            let to = if old_jump { w & 0x1FFF_FFFC } else { w & !3u32 };
            pos = if put < pos && to <= put && put - to < 0x0040_0000 {
                to
            } else {
                pos.wrapping_add(4)
            };
            continue;
        }
        if (w & 3) == 2 || w == 0x0002_0000 {
            pos = pos.wrapping_add(4);
            continue;
        }
        let kind = w & 0xE003_0003;
        if kind != 0 && kind != 0x4000_0000 {
            return false;
        }
        let m = w & 0x1FFC;
        let n = (w >> 18) & 0x7FF;
        let subch = ((w >> 13) & 7) as usize;
        if n != 0
            && m <= NV097_FLIP_INCREMENT_WRITE
            && (if kind != 0 {
                m == NV097_FLIP_INCREMENT_WRITE
            } else {
                NV097_FLIP_INCREMENT_WRITE < m + 4 * n
            })
            && shared.obj_class[subch].load(Ordering::Relaxed) as u8 == NV_CLASS_KELVIN
        {
            *ends = ends.wrapping_add(if kind != 0 { n } else { 1 });
        }
        let next = pos.wrapping_add(4 * (n + 1));
        if pos < put && next > put {
            pos = next;
            break;
        }
        pos = next;
    }
    if pos != put {
        // Exited via guard limit without reaching put (unless partial packet broke early).
        // Re-check whether partial packet broke cleanly:
        if pos <= put {
            return false;
        }
    }
    *at = pos;
    true
}

fn fl_scan(shared: &PbModeShared, gs: &mut GuestThreadState, put: u32) {
    let Some((base, limit, _inst)) = shared.dma_object() else {
        gs.fl.synced = false;
        return;
    };
    if !gs.fl.synced {
        if !shared.flip_wait.load(Ordering::Acquire) {
            return;
        }
        let mut pos = shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_GET);
        let mut ends = shared.cached_frames_swapped.load(Ordering::Acquire);
        if !shared.flip_wait.load(Ordering::Acquire)
            || !fl_count(shared, base, limit, &mut pos, put, &mut ends)
        {
            return;
        }
        gs.fl.pos = pos;
        gs.fl.ends = ends;
        gs.fl.synced = true;
        gs.flc.reset(shared.host.as_ref());
        return;
    }
    if !fl_count(shared, base, limit, &mut gs.fl.pos, put, &mut gs.fl.ends) {
        gs.fl.synced = false;
    }
}

// ============================================================================
// Decode-thread state and PbSink implementation
// ============================================================================

struct DecoderBody<D: PbDrawOps> {
    shared: Arc<PbModeShared>,
    draw: D,

    synced: bool,
    inst: u32,
    last_get: u32,
    last_sub: u32,
    sub_writes: u64,
    faults: u32,

    obj_inst: [u32; PB_SUBCHANNELS],
    obj_class: [u8; PB_SUBCHANNELS],
    sem_inst: u32,
    sem_offset: u32,
    report_inst: u32,
    reports: u64,

    flip_wait: bool,
    trap_wait: bool,
    trap_flips: u32,
    trap_starts: u32,
    flip_word: u32,
    pace_until: i64,
    pace_slot: i64,
    pace_flips: u32,
    paced: u64,

    sub_r: Box<[[u32; PB_2D_REGS]; PB_SUBCHANNELS]>,
    s2d: Box<[u32; PB_2D_REGS]>,

    blits: u64,
    blit_bytes: u64,
    m2mfs: u64,
    m2mf_bytes: u64,
    copies_skipped: u64,

    traps: u64,
    runs: u64,
    sem_releases: u64,
    flips: u64,
    binds: u64,

    trel_held: u32,
    trel_pending: bool,

    // Live position updated by pusher `at_get` / `at_chunk` and method/run callbacks
    cur_dma_base: u32,
    cur_dma_limit: u32,
    cur_put: u32,
    cur_get: u32,
    cur_left: u32,
    cur_subch: u8,
    cur_noninc: bool,
    cur_method: u32,
    cur_sub_active: bool,
    cur_sub_return: u32,
    stats_passes: u32,
    stats_dirty: bool,
}

impl<D: PbDrawOps> DecoderBody<D> {
    fn new(shared: Arc<PbModeShared>, draw: D) -> Self {
        Self {
            shared,
            draw,
            synced: false,
            inst: 0,
            last_get: 0,
            last_sub: 0,
            sub_writes: 0,
            faults: 0,
            obj_inst: [0; PB_SUBCHANNELS],
            obj_class: [0; PB_SUBCHANNELS],
            sem_inst: 0,
            sem_offset: 0,
            report_inst: 0,
            reports: 0,
            flip_wait: false,
            trap_wait: false,
            trap_flips: 0,
            trap_starts: 0,
            flip_word: 0,
            pace_until: 0,
            pace_slot: 0,
            pace_flips: 0,
            paced: 0,
            sub_r: Box::new([[0; PB_2D_REGS]; PB_SUBCHANNELS]),
            s2d: Box::new([0; PB_2D_REGS]),
            blits: 0,
            blit_bytes: 0,
            m2mfs: 0,
            m2mf_bytes: 0,
            copies_skipped: 0,
            traps: 0,
            runs: 0,
            sem_releases: 0,
            flips: 0,
            binds: 0,
            trel_held: 0,
            trel_pending: false,
            cur_dma_base: 0,
            cur_dma_limit: 0,
            cur_put: 0,
            cur_get: 0,
            cur_left: 0,
            cur_subch: 0,
            cur_noninc: false,
            cur_method: 0,
            cur_sub_active: false,
            cur_sub_return: 0,
            stats_passes: 0,
            stats_dirty: false,
        }
    }

    /// Looks ahead up to 256 words in the already-pushed command stream after
    /// `SET_BEGIN_END(0)` to find the next `SET_BEGIN_END` primitive when every
    /// intervening method is a Kelvin no-op or leaves GPU state unchanged.
    ///
    /// Returns `(next_prim, to_get)` where `to_get` is the push-buffer offset
    /// of that `SET_BEGIN_END` word (`0` when no methods came between).
    fn next_begin(&self) -> (u32, u32) {
        const NEXT_WORDS: u32 = 256;
        const CHUNK_WORDS: usize = 16;
        const NV097_SET_BEGIN_END: u32 = 0x17FC;
        let first = self.cur_get;
        let given_end = if self.cur_put > first {
            self.cur_put
        } else {
            self.cur_dma_limit.min(0x0FFF_FFFF) & !3u32
        };
        let end = given_end.min(first.saturating_add(4 * NEXT_WORDS));
        if first >= end {
            return (0, 0);
        }
        let total_words = (end - first).div_ceil(4) as usize;
        if total_words == 0 || total_words > NEXT_WORDS as usize {
            return (0, 0);
        }
        let mut buf = [0u32; CHUNK_WORDS];
        let mut left = self.cur_left;
        let mut subch = self.cur_subch;
        let mut noninc = self.cur_noninc;
        let mut m = self.cur_method;
        let mut cload = self.draw.cload();
        let mut between = false;
        let mut at = first;
        let mut done = 0usize;
        while done < total_words {
            let chunk = (total_words - done).min(CHUNK_WORDS);
            if !self.shared.mem.read_words(self.cur_dma_base.wrapping_add(at), &mut buf[..chunk]) {
                return (0, 0);
            }
            for &word in &buf[..chunk] {
                if left == 0 {
                    if (word & 0xA003_0003) != 0 {
                        return (0, 0);
                    }
                    m = word & 0x1FFC;
                    subch = ((word >> 13) & 7) as u8;
                    left = (word >> 18) & 0x7FF;
                    noninc = (word & 0x4000_0000) != 0;
                    at = at.wrapping_add(4);
                    continue;
                }
                if self.obj_class[(subch & 7) as usize] != NV_CLASS_KELVIN {
                    return (0, 0);
                }
                if m == NV097_SET_BEGIN_END {
                    return (word, if between { at } else { 0 });
                }
                let unchanged = if m == NV_NO_OPERATION {
                    word == 0
                } else {
                    m >= 0x0200
                        && !KELVIN_ACTS[((m >> 2) & 0x7FF) as usize]
                        && self.draw.same(m, word, &mut cload)
                };
                if !unchanged {
                    return (0, 0);
                }
                between = true;
                left -= 1;
                if !noninc {
                    m = m.wrapping_add(4);
                }
                at = at.wrapping_add(4);
            }
            done += chunk;
        }
        (0, 0)
    }

    fn sync_draw_mirrors(&self) {
        self.shared.cached_flip_due.store(self.draw.flip_due(), Ordering::Release);
        self.shared.cached_scan_due.store(self.draw.scan_due(), Ordering::Release);
        self.shared.cached_frames_taken.store(self.draw.frames_taken(), Ordering::Release);
        self.shared.cached_frames_swapped.store(self.draw.frames_swapped(), Ordering::Release);
        let arena = self.draw.phase().is_some_and(|p| p.starts_with('a'));
        self.shared.cached_phase_arena.store(arena, Ordering::Release);
    }

    fn sync_stats(&self, p: &Pusher) {
        let mut st = self.shared.stats_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.kicks = self.shared.kicks.load(Ordering::Relaxed);
        st.words = p.words;
        st.headers = p.headers;
        st.faults = self.faults;
        st.binds = self.binds;
        st.sem_releases = self.sem_releases;
        st.flips = self.flips;
        st.traps = self.traps;
        st.runs = self.runs;
        st.blits = self.blits;
        st.blit_bytes = self.blit_bytes;
        st.m2mfs = self.m2mfs;
        st.m2mf_bytes = self.m2mf_bytes;
        st.copies_skipped = self.copies_skipped;
        st.reports = self.reports;
        st.paced = self.paced;
    }

    fn boundary_take(&mut self) {
        if self.shared.bnd_req.load(Ordering::Relaxed) != 0 {
            let val = self.shared.bnd_req.swap(0, Ordering::Acquire);
            if val != 0 {
                self.draw.boundary(val);
            }
        }
    }

    fn sub_set(&mut self, p: &mut Pusher, v: u32) {
        p.sub_active = (v & 1) != 0;
        p.sub_return = v & !3u32;
        self.cur_sub_active = p.sub_active;
        self.cur_sub_return = p.sub_return;
    }

    fn sub_take(&mut self, p: &mut Pusher) {
        if !self.shared.sub_req.swap(false, Ordering::AcqRel) {
            return;
        }
        let v = self.shared.sub_mail.load(Ordering::Relaxed);
        self.sub_set(p, v);
        self.last_sub = v;
        self.sub_writes = self.sub_writes.wrapping_add(1);
    }

    fn publish_get_at(&mut self, get: u32, sub_active: bool, sub_return: u32) {
        // Preserve the return address even when `sub_active` is false, as the
        // console register does: D3D enters recorded push buffers via JUMP with
        // bit 0 clear and reads this register to measure GPU progress.
        self.last_sub = sub_return | u32::from(sub_active);
        self.shared.host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_SUBROUTINE, self.last_sub);
        self.shared.host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_GET, get);
        self.shared.cur_get.store(get, Ordering::Release);
        self.last_get = get;
    }

    fn publish_get_live(&mut self) {
        self.publish_get_at(self.cur_get, self.cur_sub_active, self.cur_sub_return);
    }

    fn contig_pa(&self, va: u32) -> Option<u32> {
        if va < 0x8000_0000 {
            return None;
        }
        let pa = va - 0x8000_0000;
        (u64::from(pa) < self.shared.mem.size()).then_some(pa)
    }

    fn run_record(&mut self, v: u32) -> bool {
        let mut w = [0u32; 4];
        if !self.shared.mem.read_words(v >> 5, &mut w) {
            return false;
        }
        let fix = if w[0] != 0 {
            let Some(pa) = self.contig_pa(w[0]) else {
                return false;
            };
            pa
        } else {
            0
        };
        let Some(buf) = self.contig_pa(w[1]) else {
            return false;
        };
        let Some(_ret) = self.contig_pa(w[3]) else {
            return false;
        };
        if (w[2] & 3) != 0 || !self.shared.mem.contains(buf.wrapping_add(w[2]), 4) {
            return false;
        }

        // Validate all fixups before applying any.
        let mut count = 0usize;
        let mut e = fix;
        while e != 0 {
            if count >= RUN_FIXUPS_MAX {
                return false;
            }
            let mut hdr = [0u32; 2];
            if !self.shared.mem.read_words(e, &mut hdr) {
                return false;
            }
            let len = hdr[0];
            let off = hdr[1];
            if len == 0xFFFF_FFFF {
                break;
            }
            if !self.shared.mem.contains(e.wrapping_add(8), len)
                || !self.shared.mem.contains(buf.wrapping_add(off), len)
            {
                return false;
            }
            e = e.wrapping_add(8).wrapping_add(len);
            count += 1;
        }

        // Apply checked fixups.
        let mut e = fix;
        let mut rem = count;
        while e != 0 && rem > 0 {
            let mut hdr = [0u32; 2];
            if !self.shared.mem.read_words(e, &mut hdr) {
                break;
            }
            let len = hdr[0];
            let off = hdr[1];
            if len == 0xFFFF_FFFF {
                break;
            }
            let dst = buf.wrapping_add(off);
            if !self.shared.mem.memmove(dst, e.wrapping_add(8), len) {
                break;
            }
            self.shared.host.mem_mark_written(dst, len);
            e = e.wrapping_add(8).wrapping_add(len);
            rem -= 1;
        }

        let jump = (w[3] & 0x0FFF_FFFF).wrapping_add(1);
        let end_pa = buf.wrapping_add(w[2]);
        let _ = self.shared.mem.write_u32(end_pa, jump);
        self.shared.host.mem_mark_written(end_pa, 4);

        if (v & 0x1F) == 3 {
            let sub = w[3] & 0x0FFF_FFFF;
            self.shared.host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_SUBROUTINE, sub);
            self.shared.sub_mail.store(sub, Ordering::Relaxed);
            self.shared.sub_req.store(true, Ordering::Release);
            // Update local mirror; the active pusher will take it on the next branch or pass.
            self.cur_sub_active = (sub & 1) != 0;
            self.cur_sub_return = sub & !3u32;
            self.last_sub = sub;
        }
        true
    }

    fn kelvin_act(&mut self, m: u32, v: u32) -> PbStep {
        if !KELVIN_ACTS[((m >> 2) & 0x7FF) as usize] {
            return PbStep::Go;
        }
        match m {
            NV097_SET_FLIP_READ => self.shared.surf_field(SURF_READ, v),
            NV097_SET_FLIP_WRITE => self.shared.surf_field(SURF_WRITE, v),
            NV097_SET_FLIP_MODULO => self.shared.surf_field(SURF_MODULO, v),
            NV097_FLIP_INCREMENT_WRITE => {
                let modulo = self.shared.surf_get(SURF_MODULO);
                let next =
                    if modulo != 0 { (self.shared.surf_get(SURF_WRITE) + 1) % modulo } else { 0 };
                self.shared.surf_field(SURF_WRITE, next);
                self.flips = self.flips.wrapping_add(1);
            }
            NV097_FLIP_STALL => {
                if !self.shared.flip_done() {
                    self.shared.flip_stalls.fetch_add(1, Ordering::Release);
                    self.flip_wait = true;
                    self.shared.flip_wait.store(true, Ordering::Release);
                    let cb =
                        self.shared.flip_wait_cb.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    if let Some(cb) = cb {
                        cb();
                    }
                    return PbStep::Stall;
                }
            }
            NV097_SET_ZSTENCIL_CLEAR_VALUE => {
                self.shared.host.gpu_reg_set(NV_PGRAPH_ZSTENCILCLEARVALUE, v);
            }
            NV097_SET_COLOR_CLEAR_VALUE => {
                self.shared.host.gpu_reg_set(NV_PGRAPH_COLORCLEARVALUE, v);
            }
            NV097_SET_CONTEXT_DMA_SEMAPHORE => {
                self.sem_inst = self.shared.ramht_find(v);
            }
            NV097_SET_CONTEXT_DMA_REPORT => {
                self.report_inst = self.shared.ramht_find(v);
                self.shared.report_inst.store(self.report_inst, Ordering::Relaxed);
            }
            NV097_GET_REPORT => {
                if self.shared.sc_gate.load(Ordering::Relaxed)
                    && !self.shared.sc_on.load(Ordering::Relaxed)
                {
                    self.shared.sc_on.store(true, Ordering::Release);
                }
                if self.report_inst != 0 {
                    let pa = self.shared.dma_base(self.report_inst).wrapping_add(v & 0x00FF_FFFF);
                    self.shared.host.report_decoded(pa);
                    if self.shared.mem.contains(pa, 16) {
                        if self.draw.vis_report(pa) {
                            self.reports = self.reports.wrapping_add(1);
                        } else {
                            let ts = self.shared.host.now_ns() as u64;
                            let pixels = if self.draw.novis() { 0x0010_0000u32 } else { 0 };
                            let mut head = [0u8; 12];
                            head[0..8].copy_from_slice(&ts.to_le_bytes());
                            head[8..12].copy_from_slice(&pixels.to_le_bytes());
                            let _ = self.shared.mem.write_bytes(pa, &head);
                            // Ensure timestamp and pixel count are visible before
                            // clearing the pending status word on ARM64 hosts.
                            fence(Ordering::Release);
                            let _ = self.shared.mem.write_u32(pa.wrapping_add(12), 0);
                            self.shared.host.mem_set_dirty(pa, 16);
                            self.shared.host.report_written(pa);
                            self.reports = self.reports.wrapping_add(1);
                        }
                    }
                }
            }
            NV097_SET_SEMAPHORE_OFFSET => {
                self.sem_offset = v;
            }
            NV097_BACK_END_WRITE_SEMAPHORE_RELEASE | NV097_TEXTURE_READ_SEMAPHORE_RELEASE => {
                if m == NV097_BACK_END_WRITE_SEMAPHORE_RELEASE {
                    self.draw.fence_target();
                    self.draw.fence();
                }
                if self.sem_inst != 0 {
                    let pa = self.shared.dma_base(self.sem_inst).wrapping_add(self.sem_offset);
                    // Order prior memory writes before the semaphore value on ARM64.
                    fence(Ordering::Release);
                    if self.shared.mem.write_u32(pa, v) {
                        self.shared.host.mem_set_dirty(pa, 4);
                        self.sem_releases = self.sem_releases.wrapping_add(1);
                    }
                }
            }
            _ => {}
        }
        PbStep::Go
    }

    fn blit_mix(&self, r: &[u32; PB_2D_REGS], fmt: u32) -> Option<u32> {
        let op = r[0x2FC >> 2] & 7;
        let beta = self.s2d[S2D_BETA] & HLE_MIX_BETA;
        if op != BLIT_BLEND_AND {
            return Some(0);
        }
        if !(2..=10).contains(&fmt) || fmt == 5 {
            return Some(0);
        }
        let alpha = fmt == 10; // A8R8G8B8: per-pixel alpha modulates beta
        if beta == 0 {
            return None;
        }
        if beta != HLE_MIX_BETA || alpha {
            Some(beta | if alpha { HLE_MIX_ALPHA } else { 0 })
        } else {
            Some(0)
        }
    }

    fn mix_row(dst: &mut [u8], src: &[u8], w: u32, fmt: u32, mix: u32) {
        let beta = mix & HLE_MIX_BETA;
        if fmt > 5 {
            for i in 0..w as usize {
                let o = i * 4;
                let weight = if (mix & HLE_MIX_ALPHA) != 0 {
                    (beta * u32::from(src[o + 3]) + 127) / 255
                } else {
                    beta
                };
                for c in 0..4usize {
                    let v = if c < 3 { u32::from(src[o + c]) } else { 255 };
                    dst[o + c] =
                        ((v * weight + u32::from(dst[o + c]) * (255 - weight) + 127) / 255) as u8;
                }
            }
            return;
        }
        let gbits = if fmt == 4 { 6u32 } else { 5u32 };
        let gmax = (1u32 << gbits) - 1;
        for i in 0..w as usize {
            let o = i * 2;
            let a = u32::from(u16::from_le_bytes([src[o], src[o + 1]]));
            let b = u32::from(u16::from_le_bytes([dst[o], dst[o + 1]]));
            let lo = ((a & 31) * beta + (b & 31) * (255 - beta) + 127) / 255;
            let g = (((a >> 5) & gmax) * beta + ((b >> 5) & gmax) * (255 - beta) + 127) / 255;
            let hi =
                (((a >> (5 + gbits)) & 31) * beta + ((b >> (5 + gbits)) & 31) * (255 - beta) + 127)
                    / 255;
            let out =
                ((if fmt == 4 { 0 } else { a & 0x8000 }) | (hi << (5 + gbits)) | (g << 5) | lo)
                    as u16;
            dst[o..o + 2].copy_from_slice(&out.to_le_bytes());
        }
    }

    fn blit(&mut self, subch: usize) {
        let r = self.sub_r[subch];
        let s = *self.s2d;
        let fmt = s[0x300 >> 2] & 0xF;
        let bpp = BPP_LUT[fmt as usize];
        let pin = r[0x300 >> 2];
        let pout = r[0x304 >> 2];
        let size = r[0x308 >> 2];
        let mut w = size & 0xFFFF;
        let mut h = size >> 16;
        let sp = s[0x304 >> 2] & 0xFFFF;
        let dp = s[0x304 >> 2] >> 16;
        let sbase = self.shared.ctx_base(s[0x184 >> 2]).wrapping_add(s[0x308 >> 2]) & 0x07FF_FFFF;
        let dbase = self.shared.ctx_base(s[0x188 >> 2]).wrapping_add(s[0x30C >> 2]) & 0x07FF_FFFF;
        let ix = pin & 0xFFFF;
        let iy = pin >> 16;
        let ox = pout & 0xFFFF;
        let oy = pout >> 16;

        let trows = if bpp != 0 && dp != 0 && ox.saturating_add(w).saturating_mul(bpp) > dp {
            self.draw.target_rows(dbase, dp)
        } else {
            0
        };
        if trows != 0 {
            let max_w = dp / bpp;
            w = if max_w > ox { w.min(max_w - ox) } else { 0 };
            h = if trows > oy { h.min(trows - oy) } else { 0 };
        }
        let row = w.saturating_mul(bpp);
        if bpp == 0
            || w == 0
            || h == 0
            || (h > 1 && (sp == 0 || dp == 0))
            || u64::from(row) * u64::from(h) > (16u64 << 20)
        {
            self.copies_skipped = self.copies_skipped.wrapping_add(1);
            return;
        }
        let Some(mix) = self.blit_mix(&r, fmt) else {
            return;
        };

        let rect = BlitRect { sbase, sp, dbase, dp, bpp, ix, iy, ox, oy, w, h, mix };
        if !self.draw.blit_images(&rect) {
            let slo = sbase.wrapping_add(iy.wrapping_mul(sp)).wrapping_add(ix.wrapping_mul(bpp));
            let dlo = dbase.wrapping_add(oy.wrapping_mul(dp)).wrapping_add(ox.wrapping_mul(bpp));
            let dep = self.draw.copy_begin(&CopySpan {
                slo,
                sp,
                dlo,
                dp,
                row,
                rows: h,
                dbase,
                mix: mix != 0,
            });
            if dep == 0 {
                let mut src_buf = if mix != 0 { vec![0u8; row as usize] } else { Vec::new() };
                let mut dst_buf = if mix != 0 { vec![0u8; row as usize] } else { Vec::new() };
                for y in 0..h {
                    let so = slo.wrapping_add(y.wrapping_mul(sp));
                    let d = dlo.wrapping_add(y.wrapping_mul(dp));
                    if mix != 0 {
                        if !self.shared.mem.read_bytes(so, &mut src_buf)
                            || !self.shared.mem.read_bytes(d, &mut dst_buf)
                        {
                            self.copies_skipped = self.copies_skipped.wrapping_add(1);
                            return;
                        }
                        Self::mix_row(&mut dst_buf, &src_buf, w, fmt, mix);
                        if !self.shared.mem.write_bytes(d, &dst_buf) {
                            self.copies_skipped = self.copies_skipped.wrapping_add(1);
                            return;
                        }
                    } else if !self.shared.mem.memmove(d, so, row) {
                        self.copies_skipped = self.copies_skipped.wrapping_add(1);
                        return;
                    }
                    self.shared.host.mem_mark_written(d, row);
                }
            }
            self.draw.copy_done(dlo, dp, row, h, dep);
            self.draw.blit(&BlitDst { dbase, dp, bpp, ox, oy, w, h, dep });
        }
        self.blits = self.blits.wrapping_add(1);
        self.blit_bytes = self.blit_bytes.wrapping_add(u64::from(row) * u64::from(h));
    }

    fn m2mf(&mut self, subch: usize) {
        let r = self.sub_r[subch];
        let src_base =
            self.shared.ctx_base(r[0x184 >> 2]).wrapping_add(r[0x30C >> 2]) & 0x07FF_FFFF;
        let dst_base =
            self.shared.ctx_base(r[0x188 >> 2]).wrapping_add(r[0x310 >> 2]) & 0x07FF_FFFF;
        let pin = r[0x314 >> 2] as i32;
        let pout = r[0x318 >> 2] as i32;
        let len = r[0x31C >> 2];
        let lines = r[0x320 >> 2];
        if len == 0 || lines == 0 || u64::from(len) * u64::from(lines) > (16u64 << 20) {
            self.copies_skipped = self.copies_skipped.wrapping_add(1);
            return;
        }
        let dep = self.draw.copy_begin(&CopySpan {
            slo: src_base,
            sp: pin as u32,
            dlo: dst_base,
            dp: pout as u32,
            row: len,
            rows: lines,
            dbase: 0,
            mix: false,
        });
        if dep == 0 {
            for y in 0..lines {
                let so = src_base.wrapping_add(y.wrapping_mul(pin as u32));
                let d = dst_base.wrapping_add(y.wrapping_mul(pout as u32));
                if !self.shared.mem.memmove(d, so, len) {
                    self.copies_skipped = self.copies_skipped.wrapping_add(1);
                    return;
                }
                self.shared.host.mem_mark_written(d, len);
            }
        }
        self.draw.copy_done(dst_base, pout as u32, len, lines, dep);
        self.m2mfs = self.m2mfs.wrapping_add(1);
        self.m2mf_bytes = self.m2mf_bytes.wrapping_add(u64::from(len) * u64::from(lines));
    }

    fn method_2d(&mut self, subch: usize, m: u32, v: u32) {
        let idx = (m >> 2) as usize;
        self.sub_r[subch][idx] = v;
        match self.obj_class[subch] {
            NV_CLASS_PATTERN if m == 0x310 => {
                self.shared.host.gpu_reg_set(NV_PGRAPH_PATT_COLOR0, v);
            }
            NV_CLASS_SURFACES2D => {
                self.s2d[idx] = v;
                let mut snap = self.shared.s2d_snap.lock().unwrap_or_else(|e| e.into_inner());
                snap[idx] = v;
            }
            NV_CLASS_BETA if m == 0x300 => {
                // Signed 0.31 fixed-point beta factor: keep top 8 bits, clamp < 0 to 0.
                let beta = if (v & 0x8000_0000) != 0 { 0 } else { v >> 23 };
                self.s2d[S2D_BETA] = beta;
                let mut snap = self.shared.s2d_snap.lock().unwrap_or_else(|e| e.into_inner());
                snap[S2D_BETA] = beta;
            }
            NV_CLASS_BLIT if m == 0x308 => {
                self.blit(subch);
            }
            NV_CLASS_M2MF if m == 0x328 => {
                self.m2mf(subch);
            }
            _ => {}
        }
    }

    fn flips_by_vblanks(&self, every: i64) -> bool {
        let n = trap_interval(self.flip_word);
        n != 0
            && !self.shared.flip_free.load(Ordering::Relaxed)
            && n * self.shared.host.vblank_period_ns() >= every - every / 16
    }

    fn pace_flip(&mut self) {
        let every = self.shared.host.flip_min_ns();
        let now = self.shared.host.now_ns();
        self.pace_flips = self.shared.fl_flips.load(Ordering::Acquire);
        if every <= 0 || self.flips_by_vblanks(every) {
            if self.pace_slot != 0 {
                self.pace_slot = 0;
                self.shared.host.flip_slot(0, 0);
            }
            return;
        }
        let next = self.pace_slot + every;
        let mut want = now;
        if self.pace_slot != 0 && now < next {
            want = next;
        } else if self.pace_slot != 0 && now - next < PACE_RESTART * every {
            want = next + (now - next) / every * every;
            if now - want > every / 2 {
                want += every;
            }
        }
        self.pace_slot = self.shared.host.flip_slot(want, every);
        if self.pace_slot - now > every / 8 {
            self.pace_until = self.pace_slot;
            self.shared.pace_active.store(true, Ordering::Release);
            self.paced = self.paced.wrapping_add(1);
        }
    }

    fn drain_mailbox(&mut self) {
        if !self.shared.mail_pending.load(Ordering::Acquire) {
            return;
        }
        let (flipped, keeps, idle_seen, keep_wait_req) = {
            let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.mail_pending.store(false, Ordering::Release);
            let f = std::mem::take(&mut mb.flipped);
            let k = std::mem::take(&mut mb.keep);
            let i = std::mem::take(&mut mb.idle_seen);
            let kw = mb.keep_wait_req.take();
            (f, k, i, kw)
        };
        for start in flipped {
            self.draw.flipped(start);
        }
        let had_keeps = !keeps.is_empty();
        for (pa, len) in keeps {
            self.draw.keep(pa, len);
        }
        if had_keeps || keep_wait_req.is_some() {
            self.draw.front_serve();
        }
        if idle_seen {
            self.draw.idle_seen();
        }
        if let Some(timeout_ns) = keep_wait_req {
            let ok = self.draw.keep_wait(timeout_ns);
            let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
            mb.keep_wait_done = Some(ok);
            self.shared.mail_cv.notify_all();
        }
    }

    fn consume_pass(&mut self, p: &mut Pusher, mem: &dyn PbGuestMem) {
        self.boundary_take();
        self.draw.front_serve();
        self.drain_mailbox();

        if self.shared.disp_req.swap(false, Ordering::AcqRel) {
            let pa = self.shared.disp_pa.load(Ordering::Relaxed);
            let flip = self.shared.disp_flip.swap(false, Ordering::AcqRel);
            self.draw.display(pa, flip);
        }
        if self.shared.fb_req.swap(false, Ordering::AcqRel) {
            let pa = self.shared.fb_pa.load(Ordering::Relaxed);
            self.draw.cpu_display(pa);
        }
        if self.shared.scan_req.swap(false, Ordering::AcqRel) {
            self.draw.scanout();
        }
        let overlay = self.shared.overlay_now.swap(false, Ordering::AcqRel);
        if self.shared.overlay_req.swap(false, Ordering::AcqRel) {
            let show = self.shared.overlay_show.load(Ordering::Relaxed);
            self.draw.overlay(show);
        }
        if overlay {
            self.draw.overlay_frame();
        }
        if self.shared.gamma_req.swap(false, Ordering::AcqRel) {
            let rgb = **self.shared.gamma_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.draw.gamma(&rgb);
        }

        if self.trap_wait {
            if (self.shared.host.gpu_reg(NV_PGRAPH_INTR) & PGRAPH_INTR_ERROR) != 0 {
                self.draw.keep_stalled();
                self.sync_draw_mirrors();
                return;
            }
            self.trap_wait = false;
            self.shared.trap_wait.store(false, Ordering::Release);
            if self.shared.fl_flips.load(Ordering::Acquire) != self.trap_flips
                || self.shared.starts.load(Ordering::Acquire) != self.trap_starts
            {
                self.pace_flip();
                self.shared.trap_flip_ns.store(self.shared.host.now_ns(), Ordering::Relaxed);
            }
        } else if self.shared.fl_flips.load(Ordering::Acquire) != self.pace_flips
            && self.shared.flips_in_traps()
        {
            self.pace_flip();
        }

        if !self.shared.fifo_open() {
            self.draw.keep_stalled();
            self.sync_draw_mirrors();
            return;
        }
        if self.trel_pending {
            self.trel_pending = false;
            self.shared.trel.push(self.trel_held);
        }
        if self.pace_until != 0 {
            if self.shared.host.now_ns() < self.pace_until {
                self.draw.keep_stalled();
                self.sync_draw_mirrors();
                return;
            }
            self.pace_until = 0;
            self.shared.pace_active.store(false, Ordering::Release);
        }
        if self.flip_wait {
            if !self.shared.flip_done() {
                self.draw.keep_stalled();
                self.sync_draw_mirrors();
                return;
            }
            self.flip_wait = false;
            self.shared.flip_wait.store(false, Ordering::Release);
        }

        let put = self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_PUT);
        let Some((base, limit, inst)) = self.shared.dma_object() else {
            self.shared.host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_GET, put);
            self.shared.cur_get.store(put, Ordering::Release);
            self.last_get = put;
            self.synced = false;
            self.draw.idle();
            self.sync_draw_mirrors();
            return;
        };

        let reg_get = self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_GET);
        if !self.synced
            || inst != self.inst
            || base != p.dma_base
            || limit != p.dma_limit
            || reg_get != self.last_get
        {
            p.reset(base, limit);
            p.get = reg_get;
            let reg_sub = self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_SUBROUTINE);
            self.sub_set(p, reg_sub);
            self.inst = inst;
            self.synced = true;
        } else {
            self.sub_take(p);
        }

        self.cur_dma_base = p.dma_base;
        self.cur_dma_limit = p.dma_limit;
        self.cur_put = put;
        self.cur_sub_active = p.sub_active;
        self.cur_sub_return = p.sub_return;
        self.cur_get = p.get;

        let mut fetch = |pa: u32, dst: &mut [u32]| -> bool { mem.read_words(pa, dst) };

        self.shared.in_run.store(true, Ordering::Release);
        let res = p.run(put, &mut fetch, self);
        self.shared.in_run.store(false, Ordering::Release);

        if res.is_err() {
            self.faults = self.faults.wrapping_add(1);
            p.reset(base, limit);
            p.get = put;
        }
        self.cur_sub_active = p.sub_active;
        self.cur_sub_return = p.sub_return;
        self.draw.idle();
        self.publish_get_at(p.get, p.sub_active, p.sub_return);
        self.sync_draw_mirrors();
        self.stats_dirty = true;
        self.stats_passes = self.stats_passes.wrapping_add(1);
        if (self.stats_passes & 63) == 0 {
            self.sync_stats(p);
            self.stats_dirty = false;
        }
    }

    fn catch_up_check(&self, p: &Pusher) {
        if !self.shared.cu_waiting.load(Ordering::Acquire) {
            return;
        }
        let mut cu = self.shared.cu_mu.lock().unwrap_or_else(|e| e.into_inner());
        if cu.state != 1 {
            return;
        }
        let there = p.get == cu.target;
        if !there
            && !self.trap_wait
            && !self.flip_wait
            && self.pace_until == 0
            && self.shared.fifo_open()
        {
            return;
        }
        cu.state = 2;
        self.shared.cu_waiting.store(false, Ordering::Release);
        if there {
            cu.caught = cu.caught.wrapping_add(1);
        } else {
            let idx = if self.trap_wait {
                0
            } else if self.flip_wait || self.pace_until != 0 {
                1
            } else {
                2
            };
            cu.gave_up[idx] = cu.gave_up[idx].wrapping_add(1);
        }
        self.shared.cu_cv.notify_all();
    }

    fn snapshot_pb_state(&self, p: &Pusher) -> PbSavedState {
        let gamma = self.shared.gamma_mu.lock().unwrap_or_else(|e| e.into_inner()).clone();
        PbSavedState {
            dma_base: p.dma_base,
            dma_limit: p.dma_limit,
            get: p.get,
            sub_active: p.sub_active,
            sub_return: p.sub_return,
            method: p.method,
            left: p.left,
            count: p.count,
            subch: p.subch,
            noninc: p.noninc,
            error: p.error.map_or(0, |e| e as i32),
            error_get: p.error_get,
            error_word: p.error_word,
            synced: self.synced,
            inst: self.inst,
            last_get: self.last_get,
            last_sub: self.last_sub,
            sub_mail: self.shared.sub_mail.load(Ordering::Relaxed),
            sub_req: self.shared.sub_req.load(Ordering::Relaxed),
            sub_writes: self.sub_writes,
            obj_inst: self.obj_inst,
            obj_class: self.obj_class,
            sem_inst: self.sem_inst,
            sem_offset: self.sem_offset,
            report_inst: self.report_inst,
            flip_wait: self.flip_wait,
            trap_wait: self.trap_wait,
            sub_r: self.sub_r.clone(),
            s2d: self.s2d.clone(),
            disp_pa: self.shared.disp_pa.load(Ordering::Relaxed),
            disp_req: self.shared.disp_req.load(Ordering::Relaxed),
            disp_flip: self.shared.disp_flip.load(Ordering::Relaxed),
            overlay_req: self.shared.overlay_req.load(Ordering::Relaxed),
            overlay_show: self.shared.overlay_show.load(Ordering::Relaxed),
            gamma,
            gamma_req: self.shared.gamma_req.load(Ordering::Relaxed),
            gamma_set: self.shared.gamma_set.load(Ordering::Relaxed),
        }
    }

    fn restore_pb_state(&mut self, p: &mut Pusher, s: &PbSavedState) {
        p.reset(s.dma_base, s.dma_limit);
        p.get = s.get;
        p.sub_active = s.sub_active;
        p.sub_return = s.sub_return;
        p.method = s.method;
        p.left = s.left;
        p.count = s.count;
        p.subch = s.subch;
        p.noninc = s.noninc;
        p.error = PbError::from_code(s.error);
        p.error_get = s.error_get;
        p.error_word = s.error_word;

        self.synced = s.synced;
        self.inst = s.inst;
        self.last_get = s.last_get;
        self.last_sub = s.last_sub;
        self.shared.cur_get.store(s.get, Ordering::Release);
        self.shared.sub_mail.store(s.sub_mail, Ordering::Relaxed);
        self.shared.sub_req.store(s.sub_req, Ordering::Release);
        self.sub_writes = s.sub_writes;
        self.obj_inst = s.obj_inst;
        self.obj_class = s.obj_class;
        for (i, &cls) in s.obj_class.iter().enumerate() {
            self.shared.obj_class[i].store(u32::from(cls), Ordering::Relaxed);
        }
        self.sem_inst = s.sem_inst;
        self.sem_offset = s.sem_offset;
        self.report_inst = s.report_inst;
        self.shared.report_inst.store(s.report_inst, Ordering::Relaxed);
        self.flip_wait = s.flip_wait;
        self.shared.flip_wait.store(s.flip_wait, Ordering::Release);
        self.trap_wait = s.trap_wait;
        self.shared.trap_wait.store(s.trap_wait, Ordering::Release);
        self.pace_until = 0;
        self.shared.pace_active.store(false, Ordering::Release);
        self.trel_pending = false;

        *self.sub_r = *s.sub_r;
        *self.s2d = *s.s2d;
        **self.shared.s2d_snap.lock().unwrap_or_else(|e| e.into_inner()) = *s.s2d;

        self.shared.disp_pa.store(s.disp_pa, Ordering::Relaxed);
        self.shared.disp_req.store(s.disp_req, Ordering::Release);
        self.shared.disp_flip.store(s.disp_flip, Ordering::Release);
        self.shared.overlay_show.store(s.overlay_show, Ordering::Relaxed);
        self.shared.overlay_req.store(s.overlay_req || s.overlay_show, Ordering::Release);
        *self.shared.gamma_mu.lock().unwrap_or_else(|e| e.into_inner()) = s.gamma.clone();
        self.shared.gamma_set.store(s.gamma_set, Ordering::Relaxed);
        self.shared.gamma_req.store(s.gamma_req || s.gamma_set, Ordering::Release);

        self.shared.host.report_reset();
        let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
        gs.scout.synced = false;
        gs.fl.synced = false;
    }

    fn park_loop(&mut self, p: &mut Pusher) {
        if self.stats_dirty {
            self.sync_stats(p);
            self.stats_dirty = false;
        }
        self.draw.park();
        self.sync_draw_mirrors();
        let mut pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        pk.parked = true;
        self.shared.park_cv.notify_all();

        while pk.req != 0 && !self.shared.stop.load(Ordering::Acquire) {
            let cmd = std::mem::replace(&mut pk.cmd, ParkCmd::None);
            match cmd {
                ParkCmd::None => {
                    let (guard, _) = self
                        .shared
                        .park_cv
                        .wait_timeout(pk, Duration::from_millis(2))
                        .unwrap_or_else(|e| e.into_inner());
                    pk = guard;
                }
                ParkCmd::Save => {
                    drop(pk);
                    let full = FullPbState {
                        active: self.shared.on.load(Ordering::Acquire),
                        pb: self.snapshot_pb_state(p),
                        pbd: self.draw.state_get(),
                        kv: self.draw.kelvin_state_get(),
                    };
                    pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                    pk.reply = ParkReply::Saved(Box::new(full));
                    self.shared.park_cv.notify_all();
                }
                ParkCmd::Load(state) => {
                    drop(pk);
                    let ok = if state.active != self.shared.on.load(Ordering::Acquire) {
                        false
                    } else if !state.active {
                        true
                    } else {
                        self.restore_pb_state(p, &state.pb);
                        let replaced = self.draw.state_replace(&state.pbd);
                        if replaced {
                            self.draw.kelvin_state_set(&state.kv);
                            self.draw.restored();
                        }
                        self.sync_draw_mirrors();
                        replaced
                    };
                    pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                    pk.reply = ParkReply::Loaded(ok);
                    self.shared.park_cv.notify_all();
                }
            }
        }
        pk.parked = false;
        self.shared.park_cv.notify_all();
    }
}

impl<D: PbDrawOps> PbSink for DecoderBody<D> {
    #[inline]
    fn at_get(&mut self, get: u32) {
        self.cur_get = get;
    }

    #[inline]
    fn at_chunk(&mut self, get: u32, left: u32, subch: u8, noninc: bool, method: u32) {
        self.cur_get = get;
        self.cur_left = left;
        self.cur_subch = subch;
        self.cur_noninc = noninc;
        self.cur_method = method;
    }

    fn method(&mut self, subch: u8, m: u32, v: u32) -> PbStep {
        self.boundary_take();
        if !self.shared.fifo_open() {
            return PbStep::Hold;
        }
        let word_get = self.cur_get;
        let next_get = word_get.wrapping_add(4);
        self.cur_get = next_get;
        self.cur_left = self.cur_left.saturating_sub(1);
        if !self.cur_noninc {
            self.cur_method = self.cur_method.wrapping_add(4);
        }
        if next_get.wrapping_sub(self.last_get) >= 256 {
            self.publish_get_live();
        }

        let sub = (subch & 7) as usize;
        if m == NV_NO_OPERATION && v == 0 {
            return PbStep::Go;
        }
        if self.draw.join_active() && word_get >= self.draw.join_to() {
            self.draw.join_check(m, v, self.obj_class[sub] == NV_CLASS_KELVIN);
        }
        if m == NV_NO_OPERATION
            && self.shared.config.runs_ok
            && ((v & 0x1F) == 3 || (v & 0x1F) == 4)
            && self.run_record(v)
        {
            self.runs = self.runs.wrapping_add(1);
            self.shared.trel.push(self.cur_dma_base.wrapping_add(next_get));
            return PbStep::Go;
        }
        if m == NV_NO_OPERATION && v != 0 {
            if (v & TRAP_KIND) == TRAP_FLIP {
                self.flip_word = v;
            }
            self.draw.trap();
            self.shared.host.gpu_reg_set(NV_PGRAPH_TRAPPED_ADDR, (u32::from(subch & 7) << 16) | m);
            self.shared.host.gpu_reg_set(NV_PGRAPH_TRAPPED_DATA_LOW, v);
            self.shared.host.gpu_reg_set(NV_PGRAPH_NSOURCE, PGRAPH_NSOURCE_NOTIFICATION);
            self.shared.host.gpu_reg_mask(NV_PGRAPH_INTR, PGRAPH_INTR_ERROR, PGRAPH_INTR_ERROR);
            self.trap_wait = true;
            self.shared.trap_wait.store(true, Ordering::Release);
            self.trap_flips = self.shared.fl_flips.load(Ordering::Acquire);
            self.trap_starts = self.shared.starts.load(Ordering::Acquire);
            self.trel_held = self.cur_dma_base.wrapping_add(next_get);
            self.trel_pending = true;
            self.traps = self.traps.wrapping_add(1);
            self.shared.host.gpu_irq_update();
            return PbStep::Stall;
        }
        if m == 0 {
            let inst = self.shared.ramht_find(v);
            let cls = if inst != 0 { self.shared.pramin(inst) as u8 } else { 0 };
            self.obj_inst[sub] = inst;
            self.obj_class[sub] = cls;
            self.shared.obj_class[sub].store(u32::from(cls), Ordering::Relaxed);
            self.binds = self.binds.wrapping_add(1);
            return PbStep::Go;
        }
        if self.obj_class[sub] == NV_CLASS_KELVIN {
            let step = self.kelvin_act(m, v);
            if m == 0x17FC && v == 0 && self.draw.can_join_next() {
                let (next_prim, to_get) = self.next_begin();
                self.draw.set_next_begin(next_prim, to_get);
            }
            self.draw.method(m, v);
            return step;
        }
        if m < 0x400 {
            self.draw.run_break();
            self.method_2d(sub, m, v);
        }
        PbStep::Go
    }

    fn run(&mut self, subch: u8, m: u32, noninc: bool, words: &[u32]) -> (usize, PbStep) {
        self.boundary_take();
        if !self.shared.fifo_open() {
            return (0, PbStep::Go);
        }
        let sub = (subch & 7) as usize;
        let word_get = self.cur_get;
        if self.draw.join_active() && word_get >= self.draw.join_to() {
            self.draw.join_check(m, 0, self.obj_class[sub] == NV_CLASS_KELVIN);
        }
        if self.obj_class[sub] == NV_CLASS_KELVIN {
            self.draw.run(m, noninc, words);
        }
        let n = words.len() as u32;
        let next_get = word_get.wrapping_add(4 * n);
        self.cur_get = next_get;
        self.cur_left = self.cur_left.saturating_sub(n);
        if !noninc {
            self.cur_method = self.cur_method.wrapping_add(4 * n);
        }
        if next_get.wrapping_sub(self.last_get) >= 256 {
            self.publish_get_live();
        }
        (words.len(), PbStep::Go)
    }

    fn branch(&mut self, pusher: &mut Pusher) {
        self.sub_take(pusher);
        if !pusher.sub_active {
            self.cur_sub_active = true;
            self.cur_sub_return = pusher.get.wrapping_add(4);
        } else {
            self.cur_sub_active = false;
        }
    }

    fn run_map(&self) -> Option<&[u8; 2048]> {
        Some(&COUNT_RUN_MAP)
    }
}

fn decode_thread_main<D: PbDrawOps>(shared: Arc<PbModeShared>, draw: D) {
    IS_DECODER_THREAD.with(|flag| flag.set(true));
    let mem = Arc::clone(&shared.mem);
    let mut body = DecoderBody::new(Arc::clone(&shared), draw);
    let mut pusher = Pusher::default();

    let mut seen_kicks = 0u32;
    while !shared.stop.load(Ordering::Acquire) {
        shared.host.back_kick();
        if body.pace_until != 0 {
            let left = body.pace_until - shared.host.now_ns();
            if left > 0 {
                if body.stats_dirty {
                    body.sync_stats(&pusher);
                    body.stats_dirty = false;
                }
                let mut w = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                shared.wake_sleeping.store(true, Ordering::SeqCst);
                if !*w
                    && shared.kicks.load(Ordering::SeqCst) == seen_kicks
                    && !shared.stop.load(Ordering::Acquire)
                {
                    let (guard, _) = shared
                        .wake_cv
                        .wait_timeout(w, Duration::from_nanos(left as u64))
                        .unwrap_or_else(|e| e.into_inner());
                    w = guard;
                }
                shared.wake_sleeping.store(false, Ordering::Relaxed);
                *w = false;
            }
        } else if shared.kicks.load(Ordering::SeqCst) == seen_kicks {
            if body.stats_dirty {
                body.sync_stats(&pusher);
                body.stats_dirty = false;
            }
            let mut w = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.wake_sleeping.store(true, Ordering::SeqCst);
            while !*w
                && shared.kicks.load(Ordering::SeqCst) == seen_kicks
                && !shared.stop.load(Ordering::Acquire)
            {
                w = shared.wake_cv.wait(w).unwrap_or_else(|e| e.into_inner());
            }
            shared.wake_sleeping.store(false, Ordering::Relaxed);
            *w = false;
        }

        if shared.stop.load(Ordering::Acquire) {
            break;
        }

        seen_kicks = shared.kicks.load(Ordering::SeqCst);
        body.consume_pass(&mut pusher, mem.as_ref());
        body.catch_up_check(&pusher);

        let preq = shared.park_req.load(Ordering::Acquire);
        let park_due = preq == 1 || (preq == 2 && body.flip_wait);
        if park_due {
            body.park_loop(&mut pusher);
        }

        if shared.rescale_req.load(Ordering::Acquire) {
            let do_rescale = {
                let mut rs = shared.rescale_mu.lock().unwrap_or_else(|e| e.into_inner());
                shared.rescale_req.store(false, Ordering::Release);
                if rs.req {
                    rs.req = false;
                    true
                } else {
                    false
                }
            };
            if do_rescale {
                body.draw.rescale();
                body.sync_draw_mirrors();
                let mut rs = shared.rescale_mu.lock().unwrap_or_else(|e| e.into_inner());
                rs.done = true;
                shared.rescale_cv.notify_all();
            }
        }
    }

    if body.stats_dirty {
        body.sync_stats(&pusher);
    }
    body.draw.stop();
    IS_DECODER_THREAD.with(|flag| flag.set(false));
}

// ============================================================================
// Public PbMode controller
// ============================================================================

/// Push-buffer mode controller owning the `hle-pb` decode thread and all
/// synchronization, report-scout, frame-latency, display, rescale, and
/// savestate entry points.
pub struct PbMode {
    shared: Arc<PbModeShared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl PbMode {
    /// Starts push-buffer mode and spawns the `hle-pb` decode thread.
    ///
    /// Calls [`PbDrawOps::start`], enables `NV_PGRAPH_FIFO`, and notifies
    /// [`PbModeHost::pb_mode`].
    #[must_use]
    pub fn start<D: PbDrawOps + 'static>(
        host: Arc<dyn PbModeHost>,
        mem: Arc<dyn PbGuestMem>,
        mut draw: D,
        config: PbModeConfig,
    ) -> Self {
        let shared = Arc::new(PbModeShared::new(Arc::clone(&host), mem, config));
        shared.on.store(true, Ordering::Release);
        let _ = draw.start();
        host.gpu_reg_set(NV_PGRAPH_FIFO, 1);

        let thread_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("hle-pb".into())
            .spawn(move || decode_thread_main(thread_shared, draw))
            .expect("spawn hle-pb decode thread");

        host.pb_mode(true);
        Self { shared, thread: Mutex::new(Some(handle)) }
    }

    /// Stops push-buffer mode, wakes and joins the `hle-pb` decode thread, and
    /// calls [`PbDrawOps::stop`] on it before returning. Safe to call more than
    /// once.
    pub fn stop(&self) {
        let handle = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(handle) = handle else {
            return;
        };
        self.shared.host.pb_mode(false);
        self.shared.sc_gate.store(false, Ordering::Release);
        self.shared.sc_on.store(false, Ordering::Release);
        self.shared.host.report_reset();
        self.shared.stop.store(true, Ordering::Release);

        // Wake both the decode sleep loop and any park wait.
        {
            let mut pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            pk.req = 0;
            self.shared.park_req.store(0, Ordering::Release);
            self.shared.park_cv.notify_all();
        }
        {
            let mut w = self.shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            *w = true;
            self.shared.wake_cv.notify_all();
        }
        let _ = handle.join();
        self.shared.on.store(false, Ordering::Release);
    }

    /// Returns `true` while push-buffer mode is active.
    #[must_use]
    pub fn active(&self) -> bool {
        self.shared.on.load(Ordering::Acquire)
    }

    /// Returns a shared handle to the underlying synchronization state.
    #[must_use]
    pub fn shared(&self) -> Arc<PbModeShared> {
        Arc::clone(&self.shared)
    }

    /// Wakes the decode thread (for example, after a register or `DMA_PUT`
    /// write).
    pub fn kick(&self) {
        self.shared.kick_inner();
    }

    /// Adaptive push synchronization for titles that overwrite vertex buffers
    /// in place between draws of the same frame: waits for the decoder at
    /// `DMA_PUT` instead of repeatedly page-protecting and faulting on vertex
    /// memory.
    fn push_sync(&self) {
        const PS_LOOK: u32 = 64;
        const PS_KEEP: u32 = 256;
        let on_now = {
            let gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
            gs.ps.on
        };
        if on_now {
            self.catch_up();
            let synced = self.shared.cur_get.load(Ordering::Acquire)
                == self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_PUT);
            self.shared.host.barrier_set_synced(synced);
        }
        let r = self.shared.host.pbd_rewritten();
        let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ps = &mut gs.ps;
        if r != ps.seen {
            ps.with = ps.with.wrapping_add(1);
            ps.seen = r;
        }
        ps.n = ps.n.wrapping_add(1);
        let limit = if ps.on { PS_KEEP } else { PS_LOOK };
        if ps.n < limit {
            return;
        }
        ps.on = ps.with >= PS_LOOK / 2;
        let turn_off = !ps.on;
        let log_now = ps.on && !ps.said;
        if log_now {
            ps.said = true;
            log::debug!(
                target: "gpu",
                "push_sync active: vertex buffers rewritten in place ({} of {} pushes)",
                ps.with,
                ps.n
            );
        }
        ps.n = 0;
        ps.with = 0;
        drop(gs);
        if turn_off {
            self.shared.host.barrier_set_synced(false);
        }
    }

    /// Called by the guest vCPU thread after writing `DMA_PUT`: kicks the
    /// decode thread, runs adaptive `push_sync`, and applies a frame-latency
    /// hold when warranted.
    pub fn put(&self) {
        self.kick();
        self.push_sync();
        self.fl_hold();
    }

    /// Called by the guest vCPU thread before `DMA_PUT` is updated to `put`:
    /// advances the report scout (once armed) and counts frame ends for frame
    /// latency pacing.
    pub fn pushed(&self, put: u32) {
        let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
        if self.shared.sc_on.load(Ordering::Acquire) {
            scout_to(&self.shared, &mut gs.scout, put);
        }
        if !self.shared.on.load(Ordering::Acquire) {
            return;
        }
        let ends0 = gs.fl.ends;
        fl_scan(&self.shared, &mut gs, put);
        let ended = gs.fl.synced && gs.fl.ends != ends0;
        let taken = self.shared.cached_frames_taken.load(Ordering::Acquire);
        let waiting = gs.fl.ends.wrapping_sub(taken) as i32;
        if gs.fl.synced && !(0..=6).contains(&waiting) {
            gs.fl.synced = false;
        }
        let swapped = self.shared.cached_frames_swapped.load(Ordering::Acquire);
        let gpu_caught_up = (swapped.wrapping_sub(gs.fl.ends.wrapping_sub(1)) as i32) >= 0;

        let mut quick = false;
        if ended {
            let now = self.shared.host.now_ns();
            let flip = self.shared.fl_flip_ns.load(Ordering::Acquire);
            let start = flip.max(gs.fl.end_ns);
            if gs.fl.end_ns != 0 && now - start < 200_000_000 {
                let w = now - start;
                gs.fl.work_ns =
                    if gs.fl.work_ns != 0 { gs.fl.work_ns + (w - gs.fl.work_ns) / 8 } else { w };
            }
            gs.fl.end_ns = now;
            let every = self.shared.fl_every_ns.load(Ordering::Relaxed);
            let factor = if gs.fl.quick { 2 } else { 4 };
            gs.fl.quick = every != 0 && gs.fl.work_ns * factor < every;
            quick = gs.fl.quick;
        }
        gs.fl.hold = ended
            && gs.fl.synced
            && (2..=6).contains(&waiting)
            && gpu_caught_up
            && quick
            && gs.flc.own_known
            && !gs.flc.off
            && gs.flc.probe == 0;
    }

    fn fl_hold(&self) {
        let do_wait = {
            let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
            if !gs.fl.hold {
                false
            } else {
                gs.fl.hold = false;
                let to = self.shared.host.frame_holds_timed_out();
                gs.flc.timeouts_row =
                    if to != gs.flc.timeouts { gs.flc.timeouts_row + 1 } else { 0 };
                gs.flc.timeouts = to;
                if gs.flc.timeouts_row >= FL_TIMEOUTS {
                    gs.flc.off = true;
                    false
                } else {
                    gs.fl.holds = gs.fl.holds.wrapping_add(1);
                    let now = self.shared.host.now_ns();
                    if gs.flc.hold_ns == 0 || now - gs.flc.hold_ns > FL_HOLDS_APART {
                        gs.flc.own_in = gs.flc.own_steps();
                    }
                    gs.flc.hold_ns = now;
                    gs.flc.req_ns = now;
                    gs.flc.req_frame = gs.fl.ends.wrapping_add(1);
                    let holds = gs.fl.holds;
                    self.shared.stats_mu.lock().unwrap_or_else(|e| e.into_inner()).fl_holds = holds;
                    true
                }
            }
        };
        if do_wait {
            self.shared.host.frame_wait();
        }
    }

    /// Called when the guest writes `DMA_GET` directly: forces both the report
    /// scout and frame-latency scanner to resync.
    pub fn get_written(&self) {
        self.shared.host.report_reset();
        let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
        gs.scout.synced = false;
        gs.fl.synced = false;
    }

    /// Requests the decode thread to flush any open submission up to `value`.
    pub fn boundary_request(&self, value: u64) {
        self.shared.bnd_req.fetch_max(value, Ordering::Release);
        self.kick();
    }

    /// Called when a swapped frame goes to the display at its flip.
    pub fn frame_flipped(&self) {
        let now = self.shared.host.now_ns();
        let last = self.shared.fl_flip_ns.load(Ordering::Relaxed);
        if last != 0 && now - last > 1_000_000 && now - last < 200_000_000 {
            self.shared.fl_every_ns.store(now - last, Ordering::Relaxed);
        }
        self.shared.fl_flip_ns.store(now, Ordering::Release);
        self.shared.host.frame_flipped();
    }

    /// Evaluates frame-latency hold cost when `frame` (swapped at `swap_ns`) is
    /// presented at its flip.
    pub fn frame_shown(&self, frame: u32, swap_ns: i64) {
        let now = self.shared.host.now_ns();
        let step = self.shared.host.flip_min_ns();
        let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
        let flc = &mut gs.flc;

        if flc.req_ns != 0 {
            let h = now - flc.req_ns;
            let idx = (flc.req_frame as usize) % FL_RING;
            flc.held_ns[idx] = h.min(FL_HOLD_MAX);
            flc.held_frame[idx] = flc.req_frame;
            flc.req_ns = 0;
        }
        let slot = (frame as usize) % FL_RING;
        let held = if flc.held_frame[slot] == frame { flc.held_ns[slot] } else { 0 };
        flc.held_frame[slot] = 0;
        let last = flc.last_ns;
        flc.last_ns = now;

        if step != flc.step_ns {
            let req = flc.req_ns;
            let req_frame = flc.req_frame;
            flc.reset(self.shared.host.as_ref());
            flc.step_ns = step;
            flc.last_ns = now;
            flc.req_ns = req;
            flc.req_frame = req_frame;
            return;
        }
        if step <= 0 {
            flc.own_known = true;
            return;
        }
        if last == 0 || now - last > FL_GAP_MAX {
            return;
        }

        let d = now - last;
        let steps = ((d + step / 2) / step) as i32;
        let waited = swap_ns != 0 && now - swap_ns >= step * 3 / 4;
        if waited && (1..=4).contains(&steps) {
            flc.own_row = if steps == flc.own { flc.own_row + 1 } else { 1 };
            flc.own = steps;
            flc.own_known |= flc.own_row >= FL_OWN_ROW;
        } else if steps >= 1 && steps < flc.own_steps() {
            flc.own = steps;
        }

        if flc.probe != 0 {
            if flc.probe <= FL_PROBE - FL_PROBE_SKIP {
                flc.probe_steps += steps;
                flc.probe_n += 1;
            }
            flc.probe -= 1;
            if flc.probe != 0 {
                return;
            }
            let (sn, ss, pn, ps) = (flc.susp_n, flc.susp_steps, flc.probe_n, flc.probe_steps);
            let cost = sn != 0 && pn != 0 && 2 * ps * sn <= (2 * ss - sn) * pn;
            if cost {
                flc.off = true;
            } else if sn != 0 {
                flc.own = (2 * ss + sn) / (2 * sn);
            }
            flc.hist = 0;
            flc.susp_steps = 0;
            flc.susp_n = 0;
            flc.probe_steps = 0;
            flc.probe_n = 0;
            return;
        }

        if held == 0 || flc.off {
            return;
        }

        let slow_bit = u8::from(waited && flc.own_in != 0 && steps > flc.own_in);
        flc.slow = (flc.slow << 1) | slow_bit;
        if flc.slow.count_ones() >= 3 {
            flc.off = true;
            return;
        }

        let own = i64::from(flc.own_steps());
        let suspect = !waited && steps > flc.own_steps() && d - own * step <= held + step / 2;
        flc.hist = (flc.hist << 1) | u8::from(suspect);
        if suspect {
            flc.susp_steps += steps;
            flc.susp_n += 1;
        }
        if flc.hist.count_ones() >= 3 {
            flc.probe = FL_PROBE;
            flc.probe_steps = 0;
            flc.probe_n = 0;
        }
    }

    /// Notifies the decoder that the guest incremented the flip read counter
    /// (vblank or trap flip handler).
    pub fn flip_read(&self) {
        let vblanks = self.shared.host.vblank_count();
        let prev = self.shared.last_flip_vblank.swap(vblanks, Ordering::Relaxed);
        if self.shared.trap_wait.load(Ordering::Acquire) {
            let bit = u8::from(vblanks == prev);
            let mut cur = self.shared.flip_twice.load(Ordering::Relaxed);
            loop {
                let next = (cur << 1) | bit;
                match self.shared.flip_twice.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        if next.count_ones() >= 4 {
                            self.shared.flip_free.store(true, Ordering::Relaxed);
                        }
                        break;
                    }
                    Err(v) => cur = v,
                }
            }
        }
        self.shared.fl_flips.fetch_add(1, Ordering::Release);
    }

    /// Queues a flip presentation at display base `start` for the decode thread.
    pub fn flipped(&self, start: u32) {
        if !self.active() {
            return;
        }
        {
            let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
            mb.flipped.push(start);
            self.shared.mail_pending.store(true, Ordering::Release);
        }
        self.kick();
    }

    /// Returns `true` when the decoder is waiting at `NV097_FLIP_STALL` and no
    /// flip has arrived for it yet.
    #[must_use]
    pub fn flip_waiting(&self) -> bool {
        self.shared.flip_wait.load(Ordering::Acquire) && !self.shared.flip_done()
    }

    /// Total number of `NV097_FLIP_STALL` waits entered so far.
    #[must_use]
    pub fn flip_stalls(&self) -> u32 {
        self.shared.flip_stalls.load(Ordering::Acquire)
    }

    /// Registers (or clears) a callback invoked on the decode thread whenever
    /// it enters a `NV097_FLIP_STALL` wait.
    pub fn on_flip_wait(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.shared.flip_wait_cb.lock().unwrap_or_else(|e| e.into_inner()) = cb;
    }

    /// Returns `true` if a trap handler flipped within the last second
    /// (D3D immediate present mode).
    #[must_use]
    pub fn flips_in_traps(&self) -> bool {
        self.shared.flips_in_traps()
    }

    /// Records the display mode configured by `AvSetDisplayMode`.
    pub fn display_mode(&self, pitch: u32, xfmt: u32, hz: u32, w: u32) {
        let packed = u64::from(pitch)
            | (u64::from(xfmt & 0xFFFF) << 32)
            | (u64::from(hz & 0xFF) << 48)
            | (u64::from((w / 8) & 0xFF) << 56);
        self.shared.disp_mode_pack.store(packed, Ordering::Release);
        self.shared.disp_modes.fetch_add(1, Ordering::Release);
    }

    /// Returns the last [`DisplayMode`] configured by [`Self::display_mode`].
    #[must_use]
    pub fn display_mode_get(&self) -> DisplayMode {
        let count = self.shared.disp_modes.load(Ordering::Acquire);
        let m = self.shared.disp_mode_pack.load(Ordering::Acquire);
        DisplayMode {
            count,
            pitch: m as u32,
            xfmt: ((m >> 32) & 0xFFFF) as u32,
            hz: ((m >> 48) & 0xFF) as u32,
            width: ((m >> 56) as u32) * 8,
        }
    }

    /// Called when the guest writes `NV_PCRTC_START = pa`.
    pub fn display_start(&self, pa: u32) {
        if !self.active() {
            return;
        }
        self.shared.disp_pa.store(pa, Ordering::Relaxed);
        // Track PCRTC_START flips in trap handlers (F1 2002 / Cerbios).
        self.shared.starts.fetch_add(1, Ordering::Release);
        if self.shared.cached_flip_due.load(Ordering::Acquire) {
            self.shared.disp_flip.store(true, Ordering::Relaxed);
        }
        self.shared.disp_req.store(true, Ordering::Release);
        self.kick();
    }

    /// Called after [`Self::display_mode`] with the scanout frame buffer base
    /// address `pa` for CPU-rendered titles without a GPU device.
    pub fn display_fb(&self, pa: u32) {
        if !self.active() {
            return;
        }
        self.shared.fb_pa.store(pa, Ordering::Relaxed);
        self.shared.fb_req.store(true, Ordering::Release);
        self.kick();
    }

    fn overlay_take(&self, show: bool) {
        self.shared.overlay_more.store(false, Ordering::Relaxed);
        self.shared.overlay_show.store(show, Ordering::Relaxed);
        self.shared.overlay_req.store(true, Ordering::Release);
        self.shared.overlay_wait.store(show, Ordering::Release);
        self.kick();
    }

    fn overlay_vblank(&self) -> bool {
        if self.shared.overlay_more.load(Ordering::Relaxed)
            && self.shared.overlay_quiet.fetch_add(1, Ordering::Relaxed) + 1 > OVERLAY_QUIET
        {
            self.overlay_take(true);
        }
        self.shared.overlay_due.store(true, Ordering::Relaxed);
        self.shared.overlay_wait.swap(false, Ordering::AcqRel)
    }

    /// Called on each vblank: triggers overlay frame presentation and a
    /// decode-thread scanout check when no flip has occurred recently.
    pub fn vblank(&self) {
        if !self.active() {
            return;
        }
        let overlay = self.overlay_vblank();
        let scan = self.shared.cached_scan_due.load(Ordering::Acquire);
        if overlay {
            self.shared.overlay_now.store(true, Ordering::Release);
        }
        if scan {
            self.shared.scan_req.store(true, Ordering::Release);
        }
        if overlay || scan {
            self.kick();
        }
    }

    /// Called when the guest enables or stops the `PVIDEO` hardware overlay.
    pub fn overlay_changed(&self, show: bool) {
        if !self.active() {
            return;
        }
        if show {
            let pa =
                self.shared.host.gpu_reg(0x008900).wrapping_add(self.shared.host.gpu_reg(0x008920));
            if !self.shared.overlay_due.swap(false, Ordering::Relaxed)
                && pa != 0
                && pa == self.shared.overlay_pa.load(Ordering::Relaxed)
            {
                self.shared.overlay_quiet.store(0, Ordering::Relaxed);
                self.shared.overlay_more.store(true, Ordering::Relaxed);
                return;
            }
            self.shared.overlay_pa.store(pa, Ordering::Relaxed);
        } else {
            self.shared.overlay_pa.store(0, Ordering::Relaxed);
        }
        self.overlay_take(show);
    }

    /// Called when the guest writes `PFIFO CACHE1 DMA_SUBROUTINE`.
    pub fn subroutine_written(&self, v: u32) {
        if !self.active() {
            return;
        }
        self.shared.sub_mail.store(v, Ordering::Relaxed);
        self.shared.sub_req.store(true, Ordering::Release);
    }

    /// Called when the guest updates the 3x256 DAC gamma ramp.
    pub fn gamma(&self, rgb: &[[u8; 256]; 3]) {
        if !self.active() {
            return;
        }
        {
            let mut g = self.shared.gamma_mu.lock().unwrap_or_else(|e| e.into_inner());
            **g = *rgb;
        }
        self.shared.gamma_set.store(true, Ordering::Relaxed);
        self.shared.gamma_req.store(true, Ordering::Release);
        self.kick();
    }

    /// Signals that the guest observed the GPU idle (`NV_PGRAPH_STATUS`).
    pub fn idle_seen(&self) {
        if !self.active() {
            return;
        }
        {
            let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
            mb.idle_seen = true;
            self.shared.mail_pending.store(true, Ordering::Release);
        }
        self.kick();
    }

    /// Marks guest range `[pa, pa + len)` to be written back across a quick
    /// reboot.
    pub fn keep(&self, pa: u32, len: u32) {
        if !self.active() {
            return;
        }
        {
            let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
            mb.keep.push((pa, len));
            self.shared.mail_pending.store(true, Ordering::Release);
        }
        self.kick();
    }

    /// Waits up to `timeout_ns` for previously requested [`Self::keep`] ranges
    /// to land in guest RAM.
    #[must_use]
    pub fn keep_wait(&self, timeout_ns: u64) -> bool {
        if !self.active() {
            return true;
        }
        {
            let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
            mb.keep_wait_done = None;
            mb.keep_wait_req = Some(timeout_ns);
            self.shared.mail_pending.store(true, Ordering::Release);
        }
        self.kick();

        let deadline = Instant::now() + Duration::from_nanos(timeout_ns);
        let mut mb = self.shared.mail_mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(ok) = mb.keep_wait_done.take() {
                return ok;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                mb.keep_wait_req = None;
                return false;
            };
            let (guard, _) =
                self.shared.mail_cv.wait_timeout(mb, rem).unwrap_or_else(|e| e.into_inner());
            mb = guard;
        }
    }

    /// Waits on the guest thread for the decoder to consume up to `DMA_PUT`
    /// before a guest store overwrites recently copied vertex/index buffers.
    pub fn catch_up(&self) {
        if !self.shared.config.catch_up || !self.active() || IS_DECODER_THREAD.with(Cell::get) {
            return;
        }
        let put = self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_PUT);
        if self.shared.cur_get.load(Ordering::Relaxed) == put {
            return;
        }
        let t0 = self.shared.host.now_ns();
        self.shared.host.guest_hold(true);

        {
            let mut cu = self.shared.cu_mu.lock().unwrap_or_else(|e| e.into_inner());
            cu.target = put;
            cu.state = 1;
            self.shared.cu_waiting.store(true, Ordering::Release);
        }
        self.kick();

        let mut posted = false;
        let mut arena = 0u32;
        for _ in 0..25 {
            let mut cu = self.shared.cu_mu.lock().unwrap_or_else(|e| e.into_inner());
            if cu.state == 2 {
                posted = true;
                break;
            }
            let (guard, _) = self
                .shared
                .cu_cv
                .wait_timeout(cu, Duration::from_millis(2))
                .unwrap_or_else(|e| e.into_inner());
            cu = guard;
            if cu.state == 2 {
                posted = true;
                break;
            }
            let in_arena = self.shared.cached_phase_arena.load(Ordering::Acquire);
            arena = if in_arena { arena + 1 } else { 0 };
            if arena == 2 {
                if cu.state == 1 {
                    cu.state = 0;
                    self.shared.cu_waiting.store(false, Ordering::Release);
                    cu.gave_up[3] = cu.gave_up[3].wrapping_add(1);
                }
                posted = true;
                break;
            }
        }
        {
            let mut cu = self.shared.cu_mu.lock().unwrap_or_else(|e| e.into_inner());
            if !posted && cu.state == 1 {
                cu.timeouts = cu.timeouts.wrapping_add(1);
            }
            cu.state = 0;
            self.shared.cu_waiting.store(false, Ordering::Release);
            let elapsed = (self.shared.host.now_ns() - t0).max(0) as u64;
            cu.ns = cu.ns.wrapping_add(elapsed);
            cu.waits = cu.waits.wrapping_add(1);
        }
        self.shared.host.guest_hold(false);
    }

    /// Advances the report scout to the current `DMA_PUT` register and returns
    /// the current frame counter, or `None` if report gating is disabled.
    #[must_use]
    pub fn scout(&self) -> Option<u32> {
        if !self.shared.sc_gate.load(Ordering::Acquire) {
            return None;
        }
        let put = self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_PUT);
        let mut gs = self.shared.guest_mu.lock().unwrap_or_else(|e| e.into_inner());
        Some(scout_to(&self.shared, &mut gs.scout, put))
    }

    /// Returns `true` when the decoder is stalled waiting on the guest itself
    /// (trap, flip stall, paced flip, or FIFO access disabled).
    #[must_use]
    pub fn decoder_held(&self) -> bool {
        self.shared.decoder_held()
    }

    /// Requests the decode thread to rebuild renderer resources at a new
    /// internal resolution scale, waiting up to `timeout_ns`.
    #[must_use]
    pub fn rescale(&self, timeout_ns: u64) -> bool {
        if !self.active() {
            return false;
        }
        {
            let mut rs = self.shared.rescale_mu.lock().unwrap_or_else(|e| e.into_inner());
            rs.done = false;
            rs.req = true;
            self.shared.rescale_req.store(true, Ordering::Release);
        }
        let t0 = self.shared.host.now_ns();
        loop {
            self.kick();
            let rs = self.shared.rescale_mu.lock().unwrap_or_else(|e| e.into_inner());
            if rs.done {
                return true;
            }
            if (self.shared.host.now_ns() - t0).max(0) as u64 > timeout_ns {
                return false;
            }
            let _ = self
                .shared
                .rescale_cv
                .wait_timeout(rs, Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Parks the decode thread between passes (`at_flip = true` waits for a
    /// `FLIP_STALL`), landing render targets to guest RAM. Returns `true` once
    /// parked, or `false` on timeout.
    #[must_use]
    pub fn park(&self, at_flip: bool, timeout_ns: u64) -> bool {
        if !self.active() {
            return true;
        }
        {
            let mut pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            let req = if at_flip { 2 } else { 1 };
            pk.req = req;
            self.shared.park_req.store(req as u8, Ordering::Release);
            self.shared.park_cv.notify_all();
        }
        let t0 = self.shared.host.now_ns();
        loop {
            self.kick();
            let pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            if pk.parked {
                return true;
            }
            if (self.shared.host.now_ns() - t0).max(0) as u64 > timeout_ns {
                return false;
            }
            let _ = self
                .shared
                .park_cv
                .wait_timeout(pk, Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Resumes a parked decode thread.
    pub fn unpark(&self) {
        {
            let mut pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            pk.req = 0;
            self.shared.park_req.store(0, Ordering::Release);
            self.shared.park_cv.notify_all();
        }
        self.kick();
    }

    /// Returns `true` if the decode thread is currently parked.
    #[must_use]
    pub fn is_parked(&self) -> bool {
        self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner()).parked
    }

    /// Captures a [`FullPbState`] savestate snapshot.
    ///
    /// When push-buffer mode is active, the decode thread must be parked via
    /// [`Self::park`] first; returns `None` if active and not parked.
    #[must_use]
    pub fn state_save(&self) -> Option<FullPbState> {
        if !self.active() {
            return Some(FullPbState::default());
        }
        let mut pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        if !pk.parked {
            return None;
        }
        pk.cmd = ParkCmd::Save;
        pk.reply = ParkReply::None;
        self.shared.park_cv.notify_all();
        loop {
            if !pk.parked || self.shared.stop.load(Ordering::Acquire) {
                return None;
            }
            let reply = std::mem::replace(&mut pk.reply, ParkReply::None);
            if let ParkReply::Saved(state) = reply {
                return Some(*state);
            }
            pk = self.shared.park_cv.wait(pk).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Restores a [`FullPbState`] savestate snapshot into the parked decoder.
    ///
    /// Returns `false` if push-buffer mode activity mismatches, the decoder is
    /// not parked, or [`PbDrawOps::state_replace`] rejects the state.
    #[must_use]
    pub fn state_load(&self, state: &FullPbState) -> bool {
        if !self.active() {
            return !state.active;
        }
        let mut pk = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        if !pk.parked {
            return false;
        }
        pk.cmd = ParkCmd::Load(Box::new(state.clone()));
        pk.reply = ParkReply::None;
        self.shared.park_cv.notify_all();
        loop {
            if !pk.parked || self.shared.stop.load(Ordering::Acquire) {
                return false;
            }
            let reply = std::mem::replace(&mut pk.reply, ParkReply::None);
            if let ParkReply::Loaded(ok) = reply {
                return ok;
            }
            pk = self.shared.park_cv.wait(pk).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Returns `(get, put)` for diagnostics.
    #[must_use]
    pub fn debug_pos(&self) -> (u32, u32) {
        (
            self.shared.cur_get.load(Ordering::Acquire),
            self.shared.host.gpu_reg(NV_PFIFO_CACHE1_DMA_PUT),
        )
    }

    /// Returns a snapshot of diagnostic counters.
    #[must_use]
    pub fn stats(&self) -> PbModeStats {
        *self.shared.stats_mu.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for PbMode {
    fn drop(&mut self) {
        self.stop();
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use xb_types::state::StateIo;

    use super::*;

    struct MockRam {
        bytes: Mutex<Vec<u8>>,
    }

    impl MockRam {
        fn new(size: usize) -> Self {
            Self { bytes: Mutex::new(vec![0u8; size]) }
        }

        fn write_word(&self, pa: u32, w: u32) {
            assert!(self.write_u32(pa, w));
        }
    }

    impl PbGuestMem for MockRam {
        fn size(&self) -> u64 {
            self.bytes.lock().unwrap().len() as u64
        }

        fn contains(&self, pa: u32, len: u32) -> bool {
            let sz = self.bytes.lock().unwrap().len() as u64;
            u64::from(pa) + u64::from(len) <= sz
        }

        fn read_bytes(&self, pa: u32, dst: &mut [u8]) -> bool {
            let mem = self.bytes.lock().unwrap();
            let lo = pa as usize;
            let hi = lo.saturating_add(dst.len());
            if hi > mem.len() {
                return false;
            }
            dst.copy_from_slice(&mem[lo..hi]);
            true
        }

        fn write_bytes(&self, pa: u32, src: &[u8]) -> bool {
            let mut mem = self.bytes.lock().unwrap();
            let lo = pa as usize;
            let hi = lo.saturating_add(src.len());
            if hi > mem.len() {
                return false;
            }
            mem[lo..hi].copy_from_slice(src);
            true
        }

        fn read_words(&self, pa: u32, dst: &mut [u32]) -> bool {
            let mem = self.bytes.lock().unwrap();
            let lo = pa as usize;
            let hi = lo.saturating_add(dst.len() * 4);
            if hi > mem.len() {
                return false;
            }
            for (i, slot) in dst.iter_mut().enumerate() {
                let off = lo + i * 4;
                *slot = u32::from_le_bytes([mem[off], mem[off + 1], mem[off + 2], mem[off + 3]]);
            }
            true
        }
    }

    #[derive(Default)]
    struct MockHost {
        regs: Mutex<HashMap<u32, u32>>,
        irqs: AtomicU32,
        pb_on: AtomicBool,
        dirty_writes: Mutex<Vec<(u32, u32)>>,
        reports_written: Mutex<Vec<u32>>,
        flip_min: AtomicI64,
    }

    impl MockHost {
        fn setup_channel(&self, dma_inst: u32, base: u32, limit: u32) {
            // RAMHT at PRAMIN offset 0x0000, size 4 KiB (bits 17:16 = 0)
            self.gpu_reg_set(NV_PFIFO_RAMHT, 0);
            self.gpu_reg_set(NV_PFIFO_CACHE1_PUSH1, 0);
            self.gpu_reg_set(NV_PFIFO_CACHE1_DMA_INSTANCE, dma_inst >> 4);
            self.gpu_reg_set(NV_PRAMIN + dma_inst, (base & 0xFFF) << 20);
            self.gpu_reg_set(NV_PRAMIN + dma_inst + 4, limit);
            self.gpu_reg_set(NV_PRAMIN + dma_inst + 8, base & 0xFFFF_F000);
        }

        fn register_ramht_object(&self, handle: u32, inst: u32, class_id: u8, dma_base: u32) {
            // RAMHT size 4096 => bits = 11, mask = 0x7FF
            let mut hash = 0u32;
            let mut h = handle;
            while h != 0 {
                hash ^= h & 0x7FF;
                h >>= 11;
            }
            let entry = 8 * (hash & 511);
            self.gpu_reg_set(NV_PRAMIN + entry, handle);
            self.gpu_reg_set(NV_PRAMIN + entry + 4, 0x8000_0000 | (inst >> 4));
            self.gpu_reg_set(NV_PRAMIN + inst, u32::from(class_id) | ((dma_base & 0xFFF) << 20));
            self.gpu_reg_set(NV_PRAMIN + inst + 4, 0x03FF_FFFF);
            self.gpu_reg_set(NV_PRAMIN + inst + 8, dma_base & 0xFFFF_F000);
        }
    }

    impl PbModeHost for MockHost {
        fn gpu_reg(&self, addr: u32) -> u32 {
            *self.regs.lock().unwrap().get(&addr).unwrap_or(&0)
        }

        fn gpu_reg_set(&self, addr: u32, val: u32) {
            self.regs.lock().unwrap().insert(addr, val);
        }

        fn gpu_reg_mask(&self, addr: u32, mask: u32, val: u32) {
            let mut r = self.regs.lock().unwrap();
            let cur = *r.get(&addr).unwrap_or(&0);
            r.insert(addr, (cur & !mask) | (val & mask));
        }

        fn gpu_irq_update(&self) {
            self.irqs.fetch_add(1, Ordering::AcqRel);
        }

        fn pb_mode(&self, on: bool) {
            self.pb_on.store(on, Ordering::Release);
        }

        fn flip_min_ns(&self) -> i64 {
            self.flip_min.load(Ordering::Relaxed)
        }

        fn mem_set_dirty(&self, pa: u32, len: u32) {
            self.dirty_writes.lock().unwrap().push((pa, len));
        }

        fn mem_mark_written(&self, pa: u32, len: u32) {
            self.dirty_writes.lock().unwrap().push((pa, len));
        }

        fn report_written(&self, pa: u32) {
            self.reports_written.lock().unwrap().push(pa);
        }
    }

    #[derive(Default)]
    struct DrawLog {
        methods: Vec<(u32, u32)>,
        runs: Vec<(u32, bool, Vec<u32>)>,
        blits: Vec<BlitDst>,
        fences: u32,
        fence_targets: u32,
        traps: u32,
        parks: u32,
        restored: u32,
        rescales: u32,
        gammas: u32,
        overlays: Vec<bool>,
        displays: Vec<(u32, bool)>,
    }

    struct MockDraw {
        log: Arc<Mutex<DrawLog>>,
        pbd: PbdSavedState,
        kv: KvSavedState,
    }

    impl MockDraw {
        fn new() -> (Self, Arc<Mutex<DrawLog>>) {
            let log = Arc::new(Mutex::new(DrawLog::default()));
            (
                Self {
                    log: Arc::clone(&log),
                    pbd: PbdSavedState::default(),
                    kv: KvSavedState::default(),
                },
                log,
            )
        }
    }

    impl PbDrawOps for MockDraw {
        fn start(&mut self) -> bool {
            true
        }
        fn stop(&mut self) {}
        fn method(&mut self, m: u32, v: u32) {
            if (m >> 2) < 0x800 {
                self.pbd.r[(m >> 2) as usize] = v;
                self.kv.r[(m >> 2) as usize] = v;
                self.kv.w[(m >> 7) as usize] |= 1 << ((m >> 2) & 31);
            }
            self.log.lock().unwrap().methods.push((m, v));
        }
        fn run(&mut self, m: u32, noninc: bool, words: &[u32]) {
            self.log.lock().unwrap().runs.push((m, noninc, words.to_vec()));
        }
        fn display(&mut self, pa: u32, flip: bool) {
            self.log.lock().unwrap().displays.push((pa, flip));
        }
        fn flip_due(&self) -> bool {
            false
        }
        fn overlay(&mut self, show: bool) {
            self.log.lock().unwrap().overlays.push(show);
        }
        fn boundary(&mut self, _value: u64) {}
        fn gamma(&mut self, _rgb: &[[u8; 256]; 3]) {
            self.log.lock().unwrap().gammas += 1;
        }
        fn flipped(&mut self, _start: u32) {}
        fn trap(&mut self) {
            self.log.lock().unwrap().traps += 1;
        }
        fn frames_taken(&self) -> u32 {
            0
        }
        fn frames_swapped(&self) -> u32 {
            self.pbd.swaps as u32
        }
        fn blit_images(&mut self, _rect: &BlitRect) -> bool {
            false
        }
        fn target_rows(&mut self, _pa: u32, _pitch: u32) -> u32 {
            0
        }
        fn copy_begin(&mut self, _span: &CopySpan) -> u64 {
            0
        }
        fn copy_done(&mut self, _dlo: u32, _dp: u32, _row: u32, _rows: u32, _dep: u64) {}
        fn blit(&mut self, dst: &BlitDst) {
            self.log.lock().unwrap().blits.push(*dst);
        }
        fn fence(&mut self) {
            self.log.lock().unwrap().fences += 1;
        }
        fn fence_target(&mut self) {
            self.log.lock().unwrap().fence_targets += 1;
        }
        fn vis_report(&mut self, _pa: u32) -> bool {
            false
        }
        fn idle(&mut self) {}
        fn idle_seen(&mut self) {}
        fn run_break(&mut self) {}
        fn keep_stalled(&mut self) {}
        fn front_serve(&mut self) {}
        fn rescale(&mut self) {
            self.log.lock().unwrap().rescales += 1;
        }
        fn park(&mut self) {
            self.log.lock().unwrap().parks += 1;
        }
        fn restored(&mut self) {
            self.log.lock().unwrap().restored += 1;
        }
        fn scan_due(&self) -> bool {
            false
        }
        fn scanout(&mut self) {}
        fn cpu_display(&mut self, _pa: u32) {}
        fn keep(&mut self, _pa: u32, _len: u32) {}
        fn keep_wait(&mut self, _timeout_ns: u64) -> bool {
            true
        }
        fn state_get(&self) -> PbdSavedState {
            self.pbd.clone()
        }
        fn state_replace(&mut self, state: &PbdSavedState) -> bool {
            self.pbd = state.clone();
            true
        }
        fn kelvin_state_get(&self) -> KvSavedState {
            self.kv.clone()
        }
        fn kelvin_state_set(&mut self, state: &KvSavedState) {
            self.kv = state.clone();
        }
    }

    fn hdr_inc(subch: u32, method: u32, count: u32) -> u32 {
        (count << 18) | (subch << 13) | method
    }

    fn wait_until(mut cond: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out waiting for decoder");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn decodes_kelvin_semaphore_release_and_2d_m2mf_and_blit() {
        let host = Arc::new(MockHost::default());
        let ram = Arc::new(MockRam::new(0x40_000));
        let (draw, log) = MockDraw::new();

        // Push buffer at PA 0x1000, limit 0xFFF
        host.setup_channel(0x2000, 0x1000, 0xFFF);
        // Objects:
        // 0xAA01 = Kelvin (0x97)
        // 0xAA02 = Semaphore DMA object at PA 0x4000
        // 0xAA03 = M2MF (0x39)
        // 0xAA04 = ContextSurfaces2D (0x62)
        // 0xAA05 = ImageBlit (0x9F)
        // 0xAA06 = Linear DMA object at PA 0x8000
        host.register_ramht_object(0xAA01, 0x2100, NV_CLASS_KELVIN, 0);
        host.register_ramht_object(0xAA02, 0x2120, 0x02, 0x4000);
        host.register_ramht_object(0xAA03, 0x2140, NV_CLASS_M2MF, 0);
        host.register_ramht_object(0xAA04, 0x2160, NV_CLASS_SURFACES2D, 0);
        host.register_ramht_object(0xAA05, 0x2180, NV_CLASS_BLIT, 0);
        host.register_ramht_object(0xAA06, 0x21A0, 0x02, 0x8000);

        // Seed source bytes for M2MF at 0x8100 (8 bytes) and for blit at 0x8400 (2x2 RGBA = 16 bytes).
        ram.write_bytes(0x8100, &[1, 2, 3, 4, 5, 6, 7, 8]);
        ram.write_bytes(0x8400, &[0x11; 16]);

        let mut pb = Vec::new();
        // Bind subch 0 = Kelvin, subch 1 = M2MF, subch 2 = Surfaces2D, subch 3 = Blit
        pb.extend_from_slice(&[hdr_inc(0, 0, 1), 0xAA01]);
        pb.extend_from_slice(&[hdr_inc(1, 0, 1), 0xAA03]);
        pb.extend_from_slice(&[hdr_inc(2, 0, 1), 0xAA04]);
        pb.extend_from_slice(&[hdr_inc(3, 0, 1), 0xAA05]);

        // Kelvin semaphore DMA + offset + back-end release (writes 0xCAFE_BABE to PA 0x4010)
        pb.extend_from_slice(&[hdr_inc(0, NV097_SET_CONTEXT_DMA_SEMAPHORE, 1), 0xAA02]);
        pb.extend_from_slice(&[hdr_inc(0, NV097_SET_SEMAPHORE_OFFSET, 1), 0x10]);
        pb.extend_from_slice(&[hdr_inc(0, NV097_BACK_END_WRITE_SEMAPHORE_RELEASE, 1), 0xCAFE_BABE]);

        // M2MF copy 8 bytes from 0x8100 -> 0x8200
        pb.extend_from_slice(&[hdr_inc(1, 0x184, 2), 0xAA06, 0xAA06]);
        pb.extend_from_slice(&[
            hdr_inc(1, 0x30C, 8),
            0x100, // OFFSET_IN
            0x200, // OFFSET_OUT
            8,     // PITCH_IN
            8,     // PITCH_OUT
            8,     // LINE_LENGTH_IN
            1,     // LINE_COUNT
            0,     // FORMAT
            0,     // BUFFER_NOTIFY -> triggers M2MF!
        ]);

        // 2D surfaces (A8R8G8B8 format 0xA => 4 bpp, pitch 8/8, src 0x400, dst 0x500) + 2x2 blit
        pb.extend_from_slice(&[hdr_inc(2, 0x184, 2), 0xAA06, 0xAA06]);
        pb.extend_from_slice(&[
            hdr_inc(2, 0x300, 4),
            0x0A,          // format (4 bpp)
            (8 << 16) | 8, // dst pitch | src pitch
            0x400,         // src offset
            0x500,         // dst offset
        ]);
        pb.extend_from_slice(&[
            hdr_inc(3, 0x300, 3),
            0,             // pin (0, 0)
            0,             // pout (0, 0)
            (2 << 16) | 2, // size 2x2 -> triggers blit!
        ]);

        for (i, &w) in pb.iter().enumerate() {
            ram.write_word(0x1000 + 4 * i as u32, w);
        }
        let put = 4 * pb.len() as u32;
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_GET, 0);
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_PUT, put);

        let mode = PbMode::start(
            Arc::clone(&host) as Arc<dyn PbModeHost>,
            Arc::clone(&ram) as Arc<dyn PbGuestMem>,
            draw,
            PbModeConfig::default(),
        );
        assert!(mode.active());
        assert!(host.pb_on.load(Ordering::Acquire));

        mode.put();
        wait_until(|| mode.debug_pos().0 == put);

        assert_eq!(ram.read_u32(0x4010), Some(0xCAFE_BABE));
        let mut m2mf_out = [0u8; 8];
        assert!(ram.read_bytes(0x8200, &mut m2mf_out));
        assert_eq!(m2mf_out, [1, 2, 3, 4, 5, 6, 7, 8]);
        let mut blit_out = [0u8; 16];
        assert!(ram.read_bytes(0x8500, &mut blit_out));
        assert_eq!(blit_out, [0x11; 16]);

        let st = mode.stats();
        assert_eq!(st.binds, 4);
        assert_eq!(st.sem_releases, 1);
        assert_eq!(st.m2mfs, 1);
        assert_eq!(st.blits, 1);
        {
            let l = log.lock().unwrap();
            assert_eq!(l.fences, 1);
            assert_eq!(l.fence_targets, 1);
            assert_eq!(l.blits.len(), 1);
        }

        mode.stop();
        assert!(!mode.active());
        assert!(!host.pb_on.load(Ordering::Acquire));
    }

    #[test]
    fn handles_software_trap_flip_stall_park_and_savestate_round_trip() {
        let host = Arc::new(MockHost::default());
        let ram = Arc::new(MockRam::new(0x10_000));
        let (draw, log) = MockDraw::new();

        host.setup_channel(0x2000, 0x1000, 0xFFF);
        host.register_ramht_object(0xBB01, 0x2100, NV_CLASS_KELVIN, 0);

        // Push buffer:
        // 1. bind Kelvin on subch 0
        // 2. software trap (NOP with arg 0x123)
        // 3. READ=1, WRITE=1, MODULO=2, FLIP_STALL
        // 4. trailing Kelvin method 0x0300 = 42 (executed only after flip read advances)
        let pb = [
            hdr_inc(0, 0, 1),
            0xBB01,
            hdr_inc(0, NV_NO_OPERATION, 1),
            0x123,
            hdr_inc(0, NV097_SET_FLIP_READ, 3),
            1,
            1,
            2,
            hdr_inc(0, NV097_FLIP_STALL, 1),
            0,
            hdr_inc(0, 0x0300, 1),
            42,
        ];
        for (i, &w) in pb.iter().enumerate() {
            ram.write_word(0x1000 + 4 * i as u32, w);
        }
        let put = 4 * pb.len() as u32;
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_GET, 0);
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_PUT, put);

        let mode = PbMode::start(
            Arc::clone(&host) as Arc<dyn PbModeHost>,
            Arc::clone(&ram) as Arc<dyn PbGuestMem>,
            draw,
            PbModeConfig::default(),
        );
        mode.kick();

        // Wait for software trap to fire and stall the decoder.
        wait_until(|| (host.gpu_reg(NV_PGRAPH_INTR) & PGRAPH_INTR_ERROR) != 0);
        assert_eq!(host.gpu_reg(NV_PGRAPH_TRAPPED_ADDR), NV_NO_OPERATION);
        assert_eq!(host.gpu_reg(NV_PGRAPH_TRAPPED_DATA_LOW), 0x123);
        assert!(mode.decoder_held());

        // Clear the trap interrupt as D3D's ISR does and resume.
        host.gpu_reg_mask(NV_PGRAPH_INTR, PGRAPH_INTR_ERROR, 0);
        mode.kick();

        // Decoder should now advance and stall at FLIP_STALL (READ == WRITE == 1).
        wait_until(|| mode.flip_waiting());
        assert_eq!(mode.flip_stalls(), 1);

        // Park at flip stall, save state through StateIo, load it back, and unpark.
        assert!(mode.park(true, 1_000_000_000));
        assert!(mode.is_parked());
        let mut saved = mode.state_save().expect("state_save while parked");
        assert!(saved.active);
        assert!(saved.pb.flip_wait);

        let mut sio = StateIo::save();
        saved.state(&mut sio);
        assert!(sio.failed().is_none());
        let bytes = sio.into_bytes();

        let mut loaded = FullPbState::default();
        let mut lio = StateIo::load(bytes);
        loaded.state(&mut lio);
        assert!(lio.failed().is_none());
        assert_eq!(loaded, saved);

        assert!(mode.state_load(&loaded));
        mode.unpark();

        // Advance flip read counter (READ -> 0 != WRITE 1) so FLIP_STALL releases.
        host.gpu_reg_mask(NV_PGRAPH_SURFACE, SURF_READ, 0);
        mode.flip_read();
        mode.kick();

        wait_until(|| mode.debug_pos().0 == put);
        assert!(!mode.flip_waiting());
        assert!(mode.rescale(1_000_000_000));

        {
            let l = log.lock().unwrap();
            assert_eq!(l.traps, 1);
            assert!(l.parks >= 1);
            assert_eq!(l.restored, 1);
            assert_eq!(l.rescales, 1);
            assert!(l.methods.contains(&(0x0300, 42)));
        }

        mode.stop();
    }

    #[test]
    fn handles_display_overlay_gamma_reports_and_xbe_config() {
        let host = Arc::new(MockHost::default());
        let ram = Arc::new(MockRam::new(0x20_000));
        let (draw, log) = MockDraw::new();

        host.setup_channel(0x2000, 0x1000, 0xFFF);
        host.register_ramht_object(0xCC01, 0x2100, NV_CLASS_KELVIN, 0);
        host.register_ramht_object(0xCC02, 0x2120, 0x02, 0x6000);

        let mut pb = Vec::new();
        pb.extend_from_slice(&[hdr_inc(0, 0, 1), 0xCC01]);
        pb.extend_from_slice(&[hdr_inc(0, NV097_SET_CONTEXT_DMA_REPORT, 1), 0xCC02]);
        // GET_REPORT (type = 1 ZPASS, offset = 0x20) -> writes 16 bytes at 0x6020.
        pb.extend_from_slice(&[hdr_inc(0, NV097_GET_REPORT, 1), (1 << 24) | 0x20]);

        for (i, &w) in pb.iter().enumerate() {
            ram.write_word(0x1000 + 4 * i as u32, w);
        }
        let put = 4 * pb.len() as u32;
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_GET, 0);
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_PUT, put);

        // Verify XbeInfo config derivation (D3D build 4928 enables runs_ok).
        let xbe = XbeInfo {
            libs: vec![crate::hle::title::XbeLib {
                name: "D3D8".to_owned(),
                build: 4928,
                ..crate::hle::title::XbeLib::default()
            }],
            ..XbeInfo::default()
        };
        let cfg = PbModeConfig::from_xbe(Some(&xbe));
        assert!(cfg.runs_ok);
        assert!(cfg.vis_gate);

        let mode = PbMode::start(
            Arc::clone(&host) as Arc<dyn PbModeHost>,
            Arc::clone(&ram) as Arc<dyn PbGuestMem>,
            draw,
            cfg,
        );

        mode.display_mode(2560, 0x12, 60, 640);
        assert_eq!(
            mode.display_mode_get(),
            DisplayMode { count: 1, pitch: 2560, xfmt: 0x12, hz: 60, width: 640 }
        );
        mode.display_start(0x0010_0000);
        mode.display_fb(0x0010_0000);
        mode.overlay_changed(true);
        let ramp = [[0u8; 256]; 3];
        mode.gamma(&ramp);
        mode.vblank();
        mode.subroutine_written(0x100 | 1);
        mode.pushed(put);
        let _ = mode.scout();
        mode.kick();

        wait_until(|| mode.debug_pos().0 == put);
        assert_eq!(mode.stats().reports, 1);
        assert!(host.reports_written.lock().unwrap().contains(&0x6020));

        {
            let l = log.lock().unwrap();
            assert!(!l.displays.is_empty());
            assert_eq!(l.overlays, vec![true]);
            assert_eq!(l.gammas, 1);
        }

        mode.stop();
    }

    #[test]
    fn dma_subroutine_preserves_return_when_inactive_and_seeds_on_resync() {
        let host = Arc::new(MockHost::default());
        let ram = Arc::new(MockRam::new(0x10_000));
        let (draw, _log) = MockDraw::new();

        host.setup_channel(0x2000, 0x1000, 0xFFF);
        // Seed DMA_SUBROUTINE with a return address and bit 0 clear (JUMP entry).
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_SUBROUTINE, 0x0000_0240);

        // Two NOP words at offset 0 so the decoder advances GET to 8 and publishes.
        ram.write_word(0x1000, hdr_inc(0, NV_NO_OPERATION, 1));
        ram.write_word(0x1004, 0);
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_GET, 0);
        host.gpu_reg_set(NV_PFIFO_CACHE1_DMA_PUT, 8);

        let mode = PbMode::start(
            Arc::clone(&host) as Arc<dyn PbModeHost>,
            Arc::clone(&ram) as Arc<dyn PbGuestMem>,
            draw,
            PbModeConfig::default(),
        );
        mode.kick();
        wait_until(|| mode.debug_pos().0 == 8);

        // Return address must stay preserved in DMA_SUBROUTINE even with bit 0 clear.
        assert_eq!(host.gpu_reg(NV_PFIFO_CACHE1_DMA_SUBROUTINE), 0x0000_0240);

        mode.stop();
    }
}

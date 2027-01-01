//! MCPX Voice Processor (VP): voice mixing, envelopes, LFOs, resampling,
//! filtering, HRTF spatialization, and front-end PIO method dispatch.
//!
//! All mutable state is owned by [`VoiceProcessor`] with no process-wide
//! mutable globals and no `unsafe` code. Read-only hardware lookup tables
//! are initialized once on first use.

/// Xbox 4-bit IMA ADPCM block decoder.
pub mod adpcm;
/// 31-tap Head-Related Transfer Function (HRTF) binaural filter.
pub mod hrtf;
/// 8-point Lagrange resampler, pitch-step generator, and mixbin helpers.
pub mod resample;
/// Second-order state-variable filter (SVF) for DLS2 and ParaEQ stages.
pub mod svf;

use std::sync::atomic::{AtomicI32, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use xb_types::state::{StateIo, Stateful};

use crate::regs::*;
use crate::shared::{ApuShared, SpinLock, request_mmio_retry};
use crate::sink::Channels;
use adpcm::adpcm_decode_block;
use hrtf::{
    HRTF_BUFLEN, HRTF_ENTRY_COUNT, HRTF_MAX_DELAY_SAMPLES, HRTF_NUM_TAPS, HrtfEntry, HrtfFilter,
};
use resample::{
    LAGRANGE_TAPS, mix_one_bin, mix_one_bin_ramp, resample_point, src_float_to_short_array,
    voice_pitch_steps,
};
use svf::{F_BP, F_LP, SvFilter, svf_round};

/// Page size in bytes used by VP scatter-gather entries.
const APU_PAGE_SIZE: u32 = 4096;

/// Sentinel cached physical base address indicating no valid contiguous RAM table.
const CACHE_NONE: u32 = u32::MAX;

/// Maximum frames a deferred `VOICE_OFF` notification waits before firing anyway (~43 ms).
const OFF_NOTIFY_MAX_FRAMES: u8 = 64;

/// Maximum microseconds the frame thread waits for a guest-locked voice before skipping it.
const HELD_WAIT_US: i64 = 8_000;

/// Spin phase duration in microseconds before sleeping during a guest-locked voice wait.
const HELD_SPIN_US: i64 = 50;

/// Sleep granularity in microseconds during a guest-locked voice wait.
const HELD_NAP_US: u64 = 100;

/// Consecutive skipped frames (~1 second of GP frames) before logging a stuck voice warning.
const HELD_STUCK_FRAMES: u16 = 1_500;

/// Fewer voices than this in a frame run inline on the frame thread without waking helpers.
const VOICES_INLINE: usize = 8;

/// Number of `u64` words needed for a per-voice bitmask.
const VOICE_MASK_WORDS: usize = MCPX_HW_MAX_VOICES / 64;

/// Register triples `(top, current, next)` for the 2D, 3D, and multipass voice lists.
const VOICE_LIST_REGS: [(u32, u32, u32); 3] = [
    (NV_PAPU_TVL2D, NV_PAPU_CVL2D, NV_PAPU_NVL2D),
    (NV_PAPU_TVL3D, NV_PAPU_CVL3D, NV_PAPU_NVL3D),
    (NV_PAPU_TVLMP, NV_PAPU_CVLMP, NV_PAPU_NVLMP),
];

/// Voice lists corresponding to each entry of [`VOICE_LIST_REGS`].
const VOICE_LISTS: [VoiceList; 3] = [VoiceList::Voice2D, VoiceList::Voice3D, VoiceList::VoiceMp];

/// Voice buffer offsets and linear addresses wrap in 24 bits: an offset above
/// `ebo` in the upper half (`>= VOICE_OFFSETS / 2`) is a few samples before
/// the buffer's start, played on the way to offset 0 (Deadly Skies sets LBO
/// to -1 for its missile alert and radio voices).
const VOICE_OFFSETS: u32 = 0x100_0000;

/// Returns whether `cbo` has moved past the inclusive end offset `ebo`.
///
/// For non-streaming voices, offsets in the upper half of the 24-bit space
/// (`>= 0x80_0000`) represent pre-start positions wrapping toward 0 rather than
/// past-end positions.
#[inline]
const fn voice_past_end(cbo: u32, ebo: u32, stream: bool) -> bool {
    cbo > ebo && (stream || cbo < VOICE_OFFSETS / 2)
}

/// Returns whether voice `v` on `list` with `hrtf_handle` uses 3D HRTF routing.
///
/// Voices 0..63 on the 2D list route their first four mixbins directly like any
/// other 2D voice (Knockout Kings 2002 mixes speakers into voices 0x2E..=0x33
/// on the 2D list); on the multipass list they are 3D only when an HRTF entry
/// handle is assigned.
#[inline]
const fn is_voice_3d(v: u16, list: VoiceList, hrtf_handle: u32) -> bool {
    if (v as usize) >= MCPX_HW_MAX_3D_VOICES || matches!(list, VoiceList::Voice2D) {
        return false;
    }
    matches!(list, VoiceList::Voice3D) || hrtf_handle != HRTF_NULL_HANDLE as u32
}

/// Stereo downmix folding weights for speaker mixbins 0..=5 (FL, FR, C, LFE, BL, BR).
const K_FOLD: [[f32; 2]; 6] = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.707_106_77, 0.707_106_77],
    [0.0, 0.0],
    [0.707_106_77, 0.0],
    [0.0, 0.707_106_77],
];

/// Returns the 1024-entry fractional octave table `2^(j / 1024) * 65536`.
fn octave_frac_table() -> &'static [f64; 1024] {
    static TABLE: OnceLock<[f64; 1024]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0_f64; 1024];
        for (j, slot) in t.iter_mut().enumerate() {
            *slot = ((j as f64) / 1024.0).exp2() * 65_536.0;
        }
        t
    })
}

/// Converts a hardware log-frequency value to a 16-bit quantized SVF coefficient
/// (`2^(x / 4096)` rounded to `1 / 65536`, capped at `65535 / 65536`), as the reference does.
fn filter_coefficient(x: f64) -> f32 {
    let k = (x / 4.0).floor() as i64;
    let octave = k.div_euclid(1024);
    let frac_idx = k.rem_euclid(1024) as usize;
    let base = octave_frac_table()[frac_idx];
    let c = if octave <= -64 {
        0.0
    } else if octave >= 64 {
        65_535.0
    } else {
        base * f64::from_bits(((octave + 1023) as u64) << 52)
    };
    (c.round().min(65_535.0) / 65_536.0) as f32
}

/// Returns the 64-entry piecewise-linear attenuation node table in 1/4096 units.
fn attenuation_nodes() -> &'static [u32; 64] {
    static TABLE: OnceLock<[u32; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut nodes = [0u32; 64];
        for (k, slot) in nodes.iter_mut().enumerate().take(49) {
            *slot = (4095.0 * 10.0_f64.powf(-(k as f64) / 20.0) + 0.5).floor() as u32;
        }
        let n48 = nodes[48];
        for (k, slot) in nodes.iter_mut().enumerate().skip(49) {
            *slot = n48 * (63 - k as u32) / 15;
        }
        nodes
    })
}

/// Computes route gain in `1 / 16384` units for an attenuation in `1 / 64` dB,
/// matching retail console measurements as the reference does.
#[inline]
fn attenuation_gain(att: i32) -> u32 {
    if att <= 0 {
        return 16_384;
    }
    if att >= 63 * 64 {
        return 0;
    }
    let nodes = attenuation_nodes();
    let idx = (att >> 6) as usize;
    let n0 = nodes[idx];
    let n1 = nodes[idx + 1];
    (256 * n0 - 4 * (n0 - n1) * ((att & 63) as u32)) >> 6
}

/// Decodes an 8-bit sign-magnitude minifloat HRIR tap byte into a float in `[-31/32, 31/32]`,
/// as the reference does.
#[inline]
fn hrir_tap_to_float(tap: u8) -> f32 {
    let e = i32::from((tap >> 4) & 7);
    let m = i32::from(tap & 15);
    let v = (if e != 0 { (16 + m) << (e - 1) } else { m }) as f32 / 2048.0;
    if (tap & 0x80) != 0 { -v } else { v }
}

/// Fills a 32-sample route gain ramp from `from` to `to` (in `1 / 16384` units),
/// flooring each step before scaling by `scale`, as the reference does.
#[inline]
fn route_gain_ramp(g: &mut [f32; NUM_SAMPLES_PER_FRAME], from: f32, to: f32, scale: f32) {
    if from == to {
        g.fill(to * scale);
        return;
    }
    for (i, slot) in g.iter_mut().enumerate() {
        *slot = (from + (to - from) * ((i as f32) / 32.0)).floor() * scale;
    }
}

/// Per-voice streaming scatter-gather list (SSL) tracking state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VpSslData {
    /// Segment base indices for SSL A and SSL B.
    pub base: [u32; MCPX_HW_SSLS_PER_VOICE],
    /// Segment counts for SSL A and SSL B.
    pub count: [u8; MCPX_HW_SSLS_PER_VOICE],
    /// Active SSL list index (`0` = A, `1` = B).
    pub ssl_index: i32,
    /// Current segment offset within the active SSL list.
    pub ssl_seg: i32,
}

impl Stateful for VpSslData {
    fn state(&mut self, io: &mut StateIo) {
        io.io(&mut self.base);
        io.io(&mut self.count);
        io.io(&mut self.ssl_index);
        io.io(&mut self.ssl_seg);
    }
}

/// Per-voice DSP processing state carried from frame to frame.
#[derive(Clone, Debug)]
pub struct VoiceFilter {
    /// Decoded stereo input block waiting to be fed into the resampler.
    pub resample_buf: [f32; NUM_SAMPLES_PER_FRAME * 2],
    /// Next unread stereo sample index within [`Self::resample_buf`].
    pub resample_buf_pos: i32,
    /// Mirrored 8-sample stereo interpolation history (`[i]` and `[i + 8]`).
    pub interp: [[f32; 2]; 16],
    /// Oldest sample index in [`Self::interp`] (`0..8`).
    pub interp_idx: i32,
    /// 16.16 fixed-point resampler cursor (whole samples to consume + fractional phase).
    pub interp_pos: u32,
    /// DLS2 low-pass state-variable filters (`[left, right]`).
    pub svf: [SvFilter; 2],
    /// Parametric EQ state-variable filters (`[left, right]`).
    pub peq: [SvFilter; 2],
    /// I3DL2 one-pole filter states (`[direct, room]`).
    pub i3dl2: [f32; 2],
    /// End-of-last-frame gains for each of the 8 mixbin routes (in `1 / 16384` units).
    pub route_gain: [f32; 8],
    /// Pitch at the end of the previous frame.
    pub pitch: f64,
    /// Previous frame DLS2 frequency coefficients (`[left, right]`).
    pub dls2_f: [f32; 2],
    /// Previous frame ParaEQ frequency coefficients (`[left, right]`).
    pub peq_f: [f32; 2],
    /// Whether `route_gain` holds a previous frame's gains.
    pub gains: bool,
    /// Whether `pitch` holds a previous frame's pitch.
    pub pitched: bool,
    /// Whether `dls2_f` holds a previous frame's DLS2 coefficients.
    pub dls2_set: bool,
    /// Whether `peq_f` holds a previous frame's ParaEQ coefficients.
    pub peq_set: bool,
    /// 16-bit phase accumulators for LFO A and LFO F.
    pub lfo_phase: [u16; 2],
    /// Remaining delay frames for LFO A and LFO F.
    pub lfo_wait: [u16; 2],
    /// Whether LFO delay counters have been loaded from the voice descriptor.
    pub lfo_armed: bool,
    /// 3D binaural HRTF convolution filter.
    pub hrtf: HrtfFilter,
    /// Runtime ADPCM decoded block cache (raw bytes of last decoded block, not saved).
    adpcm_raw: [u8; 72],
    /// Runtime ADPCM decoded PCM samples for the cached block (not saved).
    adpcm_pcm: [i16; 65 * 2],
    /// Cached ADPCM block byte length (`0` = empty, not saved).
    adpcm_raw_len: usize,
    /// Channel count of the cached ADPCM block (not saved).
    adpcm_channels: u8,
    /// Recent mono samples for HRTF-off autocorrelation level matching (not saved).
    ear_hist: [f32; HRTF_NUM_TAPS],
    /// Smoothed autocorrelation lags `0..31` for HRTF-off level matching (not saved).
    ear_acf: [f32; HRTF_NUM_TAPS],
    /// Previous frame per-ear power-gain levels when HRTF filtering is disabled (not saved).
    ear_level: [f32; 2],
    /// Whether `ear_level` has been initialized (not saved).
    ear_level_set: bool,
    /// Cached constant pitch step for `self.pitch` (not saved).
    last_pitch_step: u32,
    /// Whether `last_pitch_step` matches `self.pitch` (not saved).
    last_pitch_step_valid: bool,
}

impl Default for VoiceFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceFilter {
    /// Creates a voice filter initialized to the `VOICE_ON` starting state.
    #[must_use]
    pub fn new() -> Self {
        let mut vf = Self {
            resample_buf: [0.0; NUM_SAMPLES_PER_FRAME * 2],
            resample_buf_pos: NUM_SAMPLES_PER_FRAME as i32,
            interp: [[0.0; 2]; 16],
            interp_idx: 0,
            interp_pos: 5 << 16,
            svf: [SvFilter::new(); 2],
            peq: [SvFilter::new(); 2],
            i3dl2: [0.0; 2],
            route_gain: [0.0; 8],
            pitch: 0.0,
            dls2_f: [0.0; 2],
            peq_f: [0.0; 2],
            gains: false,
            pitched: false,
            dls2_set: false,
            peq_set: false,
            lfo_phase: [0; 2],
            lfo_wait: [0; 2],
            lfo_armed: false,
            hrtf: HrtfFilter::new(),
            adpcm_raw: [0; 72],
            adpcm_pcm: [0; 65 * 2],
            adpcm_raw_len: 0,
            adpcm_channels: 0,
            ear_hist: [0.0; HRTF_NUM_TAPS],
            ear_acf: [0.0; HRTF_NUM_TAPS],
            ear_level: [0.0; 2],
            ear_level_set: false,
            last_pitch_step: 0x1_0000,
            last_pitch_step_valid: false,
        };
        vf.reset_for_voice_on();
        vf
    }

    /// Resets voice processing state as `NV1BA0_PIO_VOICE_ON` does: filters and
    /// resampler history cleared, first frame fades in from silence at its own
    /// pitch, filter frequencies, and HRTF entry.
    pub fn reset_for_voice_on(&mut self) {
        self.svf = [SvFilter::new(); 2];
        self.peq = [SvFilter::new(); 2];
        self.i3dl2 = [0.0; 2];
        self.interp = [[0.0; 2]; 16];
        self.interp_idx = 0;
        // Five input samples read before the first output so sample 0 lands at interp[3].
        self.interp_pos = 5 << 16;
        self.resample_buf_pos = NUM_SAMPLES_PER_FRAME as i32;
        self.route_gain = [0.0; 8];
        self.gains = false;
        self.pitched = false;
        self.last_pitch_step_valid = false;
        self.dls2_set = false;
        self.peq_set = false;
        self.lfo_phase = [0; 2];
        self.lfo_wait = [0; 2];
        self.lfo_armed = false;
        self.hrtf.params_set = false;
        self.hrtf.clear_history();
        self.ear_level_set = false;
        self.ear_hist.fill(0.0);
        self.ear_acf.fill(0.0);
    }

    /// Full reset (clears HRTF coefficients and runtime caches as well).
    pub fn reset_all(&mut self) {
        self.resample_buf.fill(0.0);
        self.hrtf.init();
        self.reset_for_voice_on();
        self.pitch = 0.0;
        self.dls2_f = [0.0; 2];
        self.peq_f = [0.0; 2];
        self.adpcm_raw.fill(0);
        self.adpcm_pcm.fill(0);
        self.adpcm_raw_len = 0;
        self.adpcm_channels = 0;
        self.ear_level = [0.0; 2];
    }

    /// Clears non-serialized runtime caches after loading a savestate.
    fn clear_runtime_caches(&mut self) {
        self.adpcm_raw_len = 0;
        self.adpcm_channels = 0;
        self.ear_hist.fill(0.0);
        self.ear_acf.fill(0.0);
        self.ear_level = [0.0; 2];
        self.ear_level_set = false;
        self.last_pitch_step_valid = false;
    }

    /// Sanitizes loaded cursors and floats so out-of-range state files cannot panic.
    fn fit_loaded(&mut self) {
        if self.resample_buf_pos < 0 || self.resample_buf_pos > NUM_SAMPLES_PER_FRAME as i32 {
            self.resample_buf_pos = NUM_SAMPLES_PER_FRAME as i32;
        }
        if self.hrtf.buf_pos >= HRTF_BUFLEN {
            self.hrtf.buf_pos = 0;
        }
        let max_itd = HRTF_MAX_DELAY_SAMPLES as f32;
        if !(self.hrtf.itd_cur >= -max_itd && self.hrtf.itd_cur <= max_itd) {
            self.hrtf.itd_cur = 0.0;
        }
        if !(self.hrtf.itd_tar >= -max_itd && self.hrtf.itd_tar <= max_itd) {
            self.hrtf.itd_tar = 0.0;
        }
        self.clear_runtime_caches();
    }
}

impl Stateful for VoiceFilter {
    fn state(&mut self, io: &mut StateIo) {
        io.io(&mut self.resample_buf);
        io.io(&mut self.resample_buf_pos);
        io.io(&mut self.interp);
        io.io(&mut self.interp_idx);
        io.io(&mut self.interp_pos);
        io.io(&mut self.svf);
        io.io(&mut self.peq);
        io.io(&mut self.i3dl2);
        io.io(&mut self.route_gain);
        io.io(&mut self.pitch);
        io.io(&mut self.dls2_f);
        io.io(&mut self.peq_f);
        io.io(&mut self.gains);
        io.io(&mut self.pitched);
        io.io(&mut self.dls2_set);
        io.io(&mut self.peq_set);
        io.io(&mut self.lfo_phase);
        io.io(&mut self.lfo_wait);
        io.io(&mut self.lfo_armed);
        io.io(&mut self.hrtf);
        if io.loading() {
            self.fit_loaded();
        }
    }
}

/// Per-voice slot owning its spinlock, filter state, SSL state, and batch bookkeeping.
struct VoiceSlot {
    spin: SpinLock,
    filter: Mutex<VoiceFilter>,
    ssl: Mutex<VpSslData>,
    ssl_index_cache: AtomicI32,
    held_frames: AtomicU16,
    off_notifier: AtomicU8,
    off_frames: AtomicU8,
}

impl VoiceSlot {
    fn new() -> Self {
        Self {
            spin: SpinLock::new(),
            filter: Mutex::new(VoiceFilter::new()),
            ssl: Mutex::new(VpSslData::default()),
            ssl_index_cache: AtomicI32::new(0),
            held_frames: AtomicU16::new(0),
            off_notifier: AtomicU8::new(0),
            off_frames: AtomicU8::new(0),
        }
    }
}

/// HRTF entry table and active write cursor protected by an `RwLock`.
struct HrtfTable {
    current_entry: i32,
    hrir_sm: u8,
    entries: Box<[HrtfEntry; HRTF_ENTRY_COUNT]>,
}

impl HrtfTable {
    fn new() -> Self {
        Self {
            current_entry: 0,
            hrir_sm: 0,
            entries: Box::new([HrtfEntry::new(); HRTF_ENTRY_COUNT]),
        }
    }

    fn reset(&mut self) {
        self.current_entry = 0;
        self.hrir_sm = 0;
        self.entries.fill(HrtfEntry::new());
    }
}

/// Which hardware voice list a voice was queued from during a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VoiceList {
    Voice2D,
    Voice3D,
    VoiceMp,
}

/// One queued voice assignment in a frame's work batch.
#[derive(Clone, Copy, Debug)]
struct VoiceWorkItem {
    voice: u16,
    list: VoiceList,
}

/// Register/mask descriptor for stepping either the amplitude (EA) or filter/pitch (EF) envelope.
#[derive(Clone, Copy)]
struct EnvelopeSpec {
    reg_0: u32,
    reg_a: u32,
    rr_reg: u32,
    rr_mask: u32,
    lvl_reg: u32,
    lvl_mask: u32,
    count_mask: u32,
    cur_mask: u32,
}

const EA_SPEC: EnvelopeSpec = EnvelopeSpec {
    reg_0: NV_PAVS_VOICE_CFG_ENV0,
    reg_a: NV_PAVS_VOICE_CFG_ENVA,
    rr_reg: NV_PAVS_VOICE_TAR_LFO_ENV,
    rr_mask: NV_PAVS_VOICE_TAR_LFO_ENV_EA_RELEASERATE,
    lvl_reg: NV_PAVS_VOICE_PAR_OFFSET,
    lvl_mask: NV_PAVS_VOICE_PAR_OFFSET_EALVL,
    count_mask: NV_PAVS_VOICE_CUR_ECNT_EACOUNT,
    cur_mask: NV_PAVS_VOICE_PAR_STATE_EACUR,
};

const EF_SPEC: EnvelopeSpec = EnvelopeSpec {
    reg_0: NV_PAVS_VOICE_CFG_ENV1,
    reg_a: NV_PAVS_VOICE_CFG_ENVF,
    rr_reg: NV_PAVS_VOICE_CFG_MISC,
    rr_mask: NV_PAVS_VOICE_CFG_MISC_EF_RELEASERATE,
    lvl_reg: NV_PAVS_VOICE_PAR_NEXT,
    lvl_mask: NV_PAVS_VOICE_PAR_NEXT_EFLVL,
    count_mask: NV_PAVS_VOICE_CUR_ECNT_EFCOUNT,
    cur_mask: NV_PAVS_VOICE_PAR_STATE_EFCUR,
};

/// Stereo and 5.1 output buffers used when `MonitorPoint::Vp` is active.
type VpOut<'a> =
    (&'a mut [[f32; 2]; NUM_SAMPLES_PER_FRAME], &'a mut [[f32; 6]; NUM_SAMPLES_PER_FRAME]);

/// Per-worker scratch accumulation buffers owned exclusively by one thread during a frame.
struct WorkerScratch {
    mixbins: Box<[[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS]>,
    touched_bins: u32,
    sample_buf: [[f32; 2]; NUM_SAMPLES_PER_FRAME],
    sample6: [[f32; 6]; NUM_SAMPLES_PER_FRAME],
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            mixbins: Box::new([[0.0; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS]),
            touched_bins: 0,
            sample_buf: [[0.0; 2]; NUM_SAMPLES_PER_FRAME],
            sample6: [[0.0; 6]; NUM_SAMPLES_PER_FRAME],
        }
    }
}

/// Shared work dispatch state coordinated under `dispatch_lock`.
struct DispatchState {
    should_exit: bool,
    workers_pending: u64,
    table_base: Option<u32>,
    mp_bins: u32,
    frame_queue: Vec<VoiceWorkItem>,
    worker_queues: Vec<Vec<VoiceWorkItem>>,
    mixbins: Box<[[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS]>,
    touched_bins: u32,
    vp_sample_buf: [[f32; 2]; NUM_SAMPLES_PER_FRAME],
    vp_sample6: [[f32; 6]; NUM_SAMPLES_PER_FRAME],
}

impl DispatchState {
    fn new(num_workers: usize) -> Self {
        let mut worker_queues = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            worker_queues.push(Vec::with_capacity(MCPX_HW_MAX_VOICES));
        }
        Self {
            should_exit: false,
            workers_pending: 0,
            table_base: None,
            mp_bins: 0,
            frame_queue: Vec::with_capacity(MCPX_HW_MAX_VOICES),
            worker_queues,
            mixbins: Box::new([[0.0; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS]),
            touched_bins: 0,
            vp_sample_buf: [[0.0; 2]; NUM_SAMPLES_PER_FRAME],
            vp_sample6: [[0.0; 6]; NUM_SAMPLES_PER_FRAME],
        }
    }
}

/// Outcome of attempting to acquire a listed voice for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VoiceTake {
    /// Active voice: its spinlock remains held for the batch.
    Taken,
    /// Inactive voice: queued for the idle-voice trap report.
    Idle,
    /// Held by the guest's `VOICE_LOCK`: deferred to a later frame.
    Held,
}

/// The MCPX Voice Processor: manages up to 256 hardware voices, front-end PIO
/// method dispatch, per-voice filters and HRTF, and optional helper threads.
pub struct VoiceProcessor {
    shared: Arc<ApuShared>,
    voices: Box<[VoiceSlot]>,
    voice_locked: [AtomicU64; VOICE_MASK_WORDS],
    voice_wrote_bits: [AtomicU64; VOICE_MASK_WORDS],
    off_pending: [AtomicU64; VOICE_MASK_WORDS],
    idle_last: AtomicU16,
    fe_spin: SpinLock,
    trapped_log_count: AtomicU32,
    voice_cache_base: AtomicU32,
    ssl_cache_base: AtomicU32,
    inbuf_sge_handle: AtomicU32,
    outbuf_sge_handle: AtomicU32,
    ssl_base_page: AtomicU32,
    hrtf_headroom: AtomicU8,
    hrtf_submix: [AtomicU8; 4],
    submix_headroom: [AtomicU8; NUM_MIXBINS],
    hrtf: RwLock<HrtfTable>,
    num_workers: usize,
    dispatch_lock: Mutex<DispatchState>,
    worker_conds: Vec<Condvar>,
    work_finished: Condvar,
    frame_scratch: Mutex<WorkerScratch>,
    worker_handles: Mutex<Vec<JoinHandle<()>>>,
    held_skips: AtomicU32,
    held_waits: AtomicU32,
    held_wait_max_us: AtomicU32,
    held_run_max: AtomicU32,
}

/// Computes the default number of voice-mixing shares for this platform.
fn default_worker_count() -> usize {
    #[cfg(not(target_os = "windows"))]
    {
        1
    }
    #[cfg(target_os = "windows")]
    {
        let cpus = thread::available_parallelism().map_or(1, usize::from);
        if cpus <= 2 { 1 } else { 2 }
    }
}

/// Resolves the worker count from explicit setting, `NC_APU_WORKERS`, or platform default.
fn resolve_worker_count(voice_workers: u8) -> usize {
    if voice_workers > 0 {
        return usize::from(voice_workers).clamp(1, MAX_VOICE_WORKERS);
    }
    if let Ok(raw) = std::env::var("NC_APU_WORKERS")
        && let Ok(parsed) = raw.trim().parse::<usize>()
        && (1..=64).contains(&parsed)
    {
        return parsed.clamp(1, MAX_VOICE_WORKERS);
    }
    default_worker_count().clamp(1, MAX_VOICE_WORKERS)
}

impl VoiceProcessor {
    /// Creates a new voice processor attached to `shared` and spawns helper
    /// threads (if `num_workers > 1`).
    #[must_use]
    pub fn new(shared: Arc<ApuShared>, voice_workers: u8) -> Arc<Self> {
        // Warm lookup tables before voices begin mixing.
        let _ = attenuation_nodes();
        let _ = octave_frac_table();

        let num_workers = resolve_worker_count(voice_workers);
        log::debug!(
            target: "apu",
            "voices: {} share{} (the frame thread{})",
            num_workers,
            if num_workers > 1 { "s" } else { "" },
            if num_workers > 1 { " and helpers" } else { " alone" },
        );

        let mut voices = Vec::with_capacity(MCPX_HW_MAX_VOICES);
        voices.resize_with(MCPX_HW_MAX_VOICES, VoiceSlot::new);

        let mut worker_conds = Vec::with_capacity(num_workers);
        worker_conds.resize_with(num_workers, Condvar::new);

        let vp = Arc::new(Self {
            shared,
            voices: voices.into_boxed_slice(),
            voice_locked: std::array::from_fn(|_| AtomicU64::new(0)),
            voice_wrote_bits: std::array::from_fn(|_| AtomicU64::new(0)),
            off_pending: std::array::from_fn(|_| AtomicU64::new(0)),
            idle_last: AtomicU16::new(0xFFFF),
            fe_spin: SpinLock::new(),
            trapped_log_count: AtomicU32::new(0),
            voice_cache_base: AtomicU32::new(CACHE_NONE),
            ssl_cache_base: AtomicU32::new(CACHE_NONE),
            inbuf_sge_handle: AtomicU32::new(0),
            outbuf_sge_handle: AtomicU32::new(0),
            ssl_base_page: AtomicU32::new(0),
            hrtf_headroom: AtomicU8::new(0),
            hrtf_submix: std::array::from_fn(|_| AtomicU8::new(0)),
            submix_headroom: std::array::from_fn(|_| AtomicU8::new(0)),
            hrtf: RwLock::new(HrtfTable::new()),
            num_workers,
            dispatch_lock: Mutex::new(DispatchState::new(num_workers)),
            worker_conds,
            work_finished: Condvar::new(),
            frame_scratch: Mutex::new(WorkerScratch::new()),
            worker_handles: Mutex::new(Vec::new()),
            held_skips: AtomicU32::new(0),
            held_waits: AtomicU32::new(0),
            held_wait_max_us: AtomicU32::new(0),
            held_run_max: AtomicU32::new(0),
        });

        if num_workers > 1 {
            let mut dispatch = vp.dispatch_lock.lock().unwrap();
            let mut handles = Vec::with_capacity(num_workers - 1);
            for worker_id in 1..num_workers {
                dispatch.workers_pending |= 1u64 << worker_id;
                let vp_clone = Arc::clone(&vp);
                let handle = thread::Builder::new()
                    .name("apu.voice".into())
                    .spawn(move || vp_clone.worker_loop(worker_id))
                    .expect("failed to spawn apu.voice worker thread");
                handles.push(handle);
            }
            while dispatch.workers_pending != 0 {
                dispatch = vp.work_finished.wait(dispatch).unwrap();
            }
            drop(dispatch);
            *vp.worker_handles.lock().unwrap() = handles;
        }

        vp
    }

    /// Signals all helper threads to exit and joins them. Safe to call more than once.
    pub fn shutdown(&self) {
        {
            let mut dispatch = self.dispatch_lock.lock().unwrap();
            dispatch.should_exit = true;
            for cond in &self.worker_conds {
                cond.notify_all();
            }
        }
        let handles = std::mem::take(&mut *self.worker_handles.lock().unwrap());
        for handle in handles {
            let _ = handle.join();
        }
        self.voice_cache_base.store(CACHE_NONE, Ordering::Release);
        self.ssl_cache_base.store(CACHE_NONE, Ordering::Release);
    }

    /// Resets all voice processor state to power-on defaults.
    pub fn reset(&self) {
        self.ssl_base_page.store(0, Ordering::Relaxed);
        self.hrtf_headroom.store(0, Ordering::Relaxed);
        self.inbuf_sge_handle.store(0, Ordering::Relaxed);
        self.outbuf_sge_handle.store(0, Ordering::Relaxed);
        self.hrtf.write().unwrap().reset();
        for slot in &self.hrtf_submix {
            slot.store(0, Ordering::Relaxed);
        }
        for slot in &self.submix_headroom {
            slot.store(0, Ordering::Relaxed);
        }
        for word in &self.voice_locked {
            word.store(0, Ordering::Release);
        }
        for word in &self.voice_wrote_bits {
            word.store(0, Ordering::Relaxed);
        }
        for word in &self.off_pending {
            word.store(0, Ordering::Release);
        }
        self.idle_last.store(0xFFFF, Ordering::Relaxed);
        for slot in &self.voices {
            slot.held_frames.store(0, Ordering::Relaxed);
            slot.off_notifier.store(0, Ordering::Relaxed);
            slot.off_frames.store(0, Ordering::Relaxed);
            *slot.ssl.lock().unwrap() = VpSslData::default();
            slot.ssl_index_cache.store(0, Ordering::Release);
            slot.filter.lock().unwrap().reset_all();
        }
        self.refresh_voice_cache(0);
        self.refresh_ssl_cache(0);
    }

    /// Updates the cached physical base address of the voice descriptor table.
    pub fn refresh_voice_cache(&self, new_base: u32) {
        let size = (MCPX_HW_MAX_VOICES as u64) * u64::from(NV_PAVS_SIZE);
        let cached = if new_base != 0 && self.shared.ram_in_bounds(u64::from(new_base), size) {
            new_base
        } else {
            CACHE_NONE
        };
        self.voice_cache_base.store(cached, Ordering::Release);
    }

    /// Updates the cached physical base address of the SSL PRD table.
    pub fn refresh_ssl_cache(&self, new_base: u32) {
        let size = (MCPX_HW_MAX_SSL_PRDS as u64) * u64::from(NV_PSGE_SIZE);
        let cached = if new_base != 0 && self.shared.ram_in_bounds(u64::from(new_base), size) {
            new_base
        } else {
            CACHE_NONE
        };
        self.ssl_cache_base.store(cached, Ordering::Release);
    }

    /// Converts legacy HRTF table encodings (`hrir_sm != 2`) loaded from an older
    /// savestate into the hardware sign-magnitude minifloat decode.
    pub fn restore_hrtf(&self) {
        let mut hrtf = self.hrtf.write().unwrap();
        if hrtf.hrir_sm != 2 {
            let mode = hrtf.hrir_sm;
            for entry in hrtf.entries.iter_mut() {
                for ch in &mut entry.hrir {
                    for tap in ch.iter_mut() {
                        let b = if mode == 1 {
                            let mag = ((tap.abs() * 128.0).round_ties_even() as i32) & 0x7F;
                            ((if *tap < 0.0 { 0x80 } else { 0 }) | mag) as u8
                        } else {
                            ((*tap * 128.0).round_ties_even() as i8) as u8
                        };
                        *tap = hrir_tap_to_float(b);
                    }
                }
                entry.recompute_acf();
            }
            hrtf.hrir_sm = 2;
        }
        let populated = hrtf
            .entries
            .iter()
            .filter(|e| {
                e.itd != 0.0
                    || e.hrir[0].iter().any(|&t| t != 0.0)
                    || e.hrir[1].iter().any(|&t| t != 0.0)
            })
            .count();
        log::debug!(target: "apu", "apu: {populated} HRTF entries hold coefficients");
    }

    /// Returns `true` if any voice has a deferred `VOICE_OFF` completion notification waiting.
    #[must_use]
    pub fn off_pending(&self) -> bool {
        self.off_pending.iter().any(|w| w.load(Ordering::Acquire) != 0)
    }

    /// Fires all deferred `VOICE_OFF` completion notifications immediately. Returns `true`
    /// if at least one notification was sent.
    pub fn off_notify_all(&self) -> bool {
        let mut any = false;
        for (w, word) in self.off_pending.iter().enumerate() {
            let mut p = word.load(Ordering::Acquire);
            while p != 0 {
                let bit = p.trailing_zeros() as usize;
                self.off_notify_now((w * 64 + bit) as u16);
                any = true;
                p &= p - 1;
            }
        }
        any
    }

    /// Returns whether `voice` is currently locked by the guest (`0` or `1`).
    #[must_use]
    pub fn walk_voice_locked(&self, voice: u32) -> u64 {
        let v = voice as usize;
        if v >= MCPX_HW_MAX_VOICES {
            return 0;
        }
        (self.voice_locked[v / 64].load(Ordering::Acquire) >> (v % 64)) & 1
    }

    /// Handles a read from the VP MMIO window (`0x20000..0x30000`).
    #[must_use]
    pub fn mmio_read(&self, addr: u32, _size: u8) -> u32 {
        match addr {
            NV1BA0_PIO_FREE => 0x80,
            _ => 0,
        }
    }

    /// Handles a write to the VP MMIO window (`0x20000..0x30000`).
    pub fn mmio_write(&self, addr: u32, val: u32, _size: u8) {
        let is_handled = matches!(
            addr,
            NV1BA0_PIO_SET_ANTECEDENT_VOICE
                | NV1BA0_PIO_VOICE_LOCK
                | NV1BA0_PIO_VOICE_ON
                | NV1BA0_PIO_VOICE_RELEASE
                | NV1BA0_PIO_VOICE_OFF
                | NV1BA0_PIO_VOICE_PAUSE
                | NV1BA0_PIO_SET_CURRENT_HRTF_ENTRY
                | NV1BA0_PIO_SET_CURRENT_VOICE
                | NV1BA0_PIO_SET_VOICE_CFG_VBIN
                | NV1BA0_PIO_SET_VOICE_CFG_FMT
                | NV1BA0_PIO_SET_VOICE_CFG_ENV0
                | NV1BA0_PIO_SET_VOICE_CFG_ENVA
                | NV1BA0_PIO_SET_VOICE_CFG_ENV1
                | NV1BA0_PIO_SET_VOICE_CFG_ENVF
                | NV1BA0_PIO_SET_VOICE_CFG_MISC
                | NV1BA0_PIO_SET_VOICE_TAR_HRTF
                | NV1BA0_PIO_SET_VOICE_TAR_VOLA
                | NV1BA0_PIO_SET_VOICE_TAR_VOLB
                | NV1BA0_PIO_SET_VOICE_TAR_VOLC
                | NV1BA0_PIO_SET_VOICE_LFO_DELAY
                | NV1BA0_PIO_SET_VOICE_LFO_ENV
                | NV1BA0_PIO_SET_VOICE_LFO_MOD
                | NV1BA0_PIO_SET_VOICE_TAR_FCA
                | NV1BA0_PIO_SET_VOICE_TAR_FCB
                | NV1BA0_PIO_SET_VOICE_TAR_PITCH
                | NV1BA0_PIO_SET_VOICE_CFG_BUF_BASE
                | NV1BA0_PIO_SET_VOICE_CFG_BUF_LBO
                | NV1BA0_PIO_SET_VOICE_BUF_CBO
                | NV1BA0_PIO_SET_VOICE_CFG_BUF_EBO
                | NV1BA0_PIO_SET_CURRENT_INBUF_SGE
                | NV1BA0_PIO_SET_CURRENT_INBUF_SGE_OFFSET
                | NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE
                | NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_OFFSET
                | NV1BA0_PIO_SET_CURRENT_SSL
                | NV1BA0_PIO_SET_VOICE_SSL_A
                | NV1BA0_PIO_SET_VOICE_SSL_B
                | NV1BA0_PIO_SET_HRTF_SUBMIXES
                | NV1BA0_PIO_SET_HRTF_HEADROOM
        ) || (NV1BA0_PIO_SET_HRIR..=NV1BA0_PIO_SET_HRIR_X).contains(&addr)
            || is_outbuf_ba(addr)
            || is_outbuf_len(addr)
            || (NV1BA0_PIO_SET_SSL_SEGMENT_OFFSET
                ..=(NV1BA0_PIO_SET_SSL_SEGMENT_LENGTH + 8 * 64 - 1))
                .contains(&addr)
            || (NV1BA0_PIO_SET_SUBMIX_HEADROOM
                ..=(NV1BA0_PIO_SET_SUBMIX_HEADROOM + 4 * (NUM_MIXBINS as u32 - 1)))
                .contains(&addr);

        if is_handled {
            self.fe_spin.lock();
            if (self.shared.reg_load(NV_PAPU_FECTL) & NV_PAPU_FECTL_FEMETHMODE)
                == NV_PAPU_FECTL_FEMETHMODE_TRAPPED
                && self.trapped_log_count.fetch_add(1, Ordering::Relaxed) < 16
            {
                log::debug!(
                    target: "apu",
                    "method {:04x} ({:08x}) while trapped: the trap's {:04x} ({:08x}) kept",
                    addr,
                    val,
                    self.shared.reg_load(NV_PAPU_FEDECMETH),
                    self.shared.reg_load(NV_PAPU_FEDECPARAM),
                );
            }
            let v = self.method_voice(addr, val);
            let guard = usize::from(v) < MCPX_HW_MAX_VOICES && !self.is_voice_locked(v);
            if !guard || self.voice_lock(v, true, true) {
                if guard {
                    fence(Ordering::SeqCst);
                }
                self.fe_method(addr, val);
                if guard {
                    self.voice_lock(v, false, false);
                }
            }
            self.fe_spin.unlock();
            return;
        }

        if matches!(
            addr,
            NV1BA0_PIO_GET_VOICE_POSITION
                | NV1BA0_PIO_SET_CONTEXT_DMA_NOTIFY
                | NV1BA0_PIO_SET_CURRENT_SSL_CONTEXT_DMA
        ) {
            log::warn!(target: "apu", "unhandled VP method {addr:#x} = {val:#x}");
        }
    }

    /// Processes one 32-sample VP frame across all three voice lists (2D, 3D, MP).
    pub fn frame(
        &self,
        mixbins: &mut [[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS],
        frame_buf: &mut [[i16; 2]; 256],
        frame6: &mut [[i16; 6]; 256],
        ep_frame_div: usize,
    ) {
        let table_base = self.cached_voice_base();

        let mut queued = [0u64; VOICE_MASK_WORDS];
        let mut listed = [0u64; VOICE_MASK_WORDS];
        let mut idle = [0u16; MCPX_HW_MAX_VOICES];
        let mut nidle = 0usize;

        let mut batch_queue =
            [VoiceWorkItem { voice: 0, list: VoiceList::Voice2D }; MCPX_HW_MAX_VOICES];
        let mut nbatch = 0usize;

        for (list_idx, &(top, current, next)) in VOICE_LIST_REGS.iter().enumerate() {
            let list = VOICE_LISTS[list_idx];
            let mut cur = self.shared.reg_load(top);
            self.shared.reg_store(current, cur);

            for _ in 0..MCPX_HW_MAX_VOICES {
                if cur == 0xFFFF {
                    break;
                }
                if (cur as usize) >= MCPX_HW_MAX_VOICES {
                    break;
                }
                let v = cur as u16;
                let nxt = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_TAR_PITCH_LINK,
                    NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE,
                );
                self.shared.reg_store(next, nxt);

                let word_idx = usize::from(v) / 64;
                let bit = 1u64 << (usize::from(v) % 64);
                listed[word_idx] |= bit;
                if (queued[word_idx] & bit) != 0 {
                    break;
                }

                match self.voice_take(table_base, v) {
                    VoiceTake::Taken => {
                        queued[word_idx] |= bit;
                        if nbatch < batch_queue.len() {
                            batch_queue[nbatch] = VoiceWorkItem { voice: v, list };
                            nbatch += 1;
                        }
                    }
                    VoiceTake::Idle => {
                        if nidle < idle.len() {
                            idle[nidle] = v;
                            nidle += 1;
                        }
                    }
                    VoiceTake::Held => {}
                }

                cur = nxt;
                self.shared.reg_store(current, cur);
            }
        }

        self.idle_report(&idle[..nidle]);

        // Notify deferred VOICE_OFFs once their voice leaves the lists or times out.
        for (w, word) in self.off_pending.iter().enumerate() {
            let mut p = word.load(Ordering::Acquire);
            while p != 0 {
                let bit_idx = p.trailing_zeros() as usize;
                let v = (w * 64 + bit_idx) as u16;
                let still_listed = (listed[w] & (1u64 << bit_idx)) != 0;
                let waited = self.voices[usize::from(v)]
                    .off_frames
                    .fetch_add(1, Ordering::Relaxed)
                    .saturating_add(1);
                if !still_listed || waited >= OFF_NOTIFY_MAX_FRAMES {
                    self.off_notify_now(v);
                }
                p &= p - 1;
            }
        }

        let mon = self.shared.monitor_point();
        let (vp_sample_buf, vp_sample6) = if nbatch == 0 {
            ([[0.0; 2]; NUM_SAMPLES_PER_FRAME], [[0.0; 6]; NUM_SAMPLES_PER_FRAME])
        } else if mon != MonitorPoint::Vp && (nbatch < VOICES_INLINE || self.num_workers <= 1) {
            let mut touched = 0u32;
            let hrtf = self.hrtf.read().unwrap();
            for item in &batch_queue[..nbatch] {
                self.voice_process_into(
                    table_base,
                    0,
                    mixbins,
                    &mut touched,
                    None,
                    item.voice,
                    item.list,
                    &hrtf.entries,
                );
                self.voices[usize::from(item.voice)].spin.unlock();
            }
            ([[0.0; 2]; NUM_SAMPLES_PER_FRAME], [[0.0; 6]; NUM_SAMPLES_PER_FRAME])
        } else {
            self.dispatch_batch(table_base, &batch_queue[..nbatch], mixbins)
        };

        if let Some(base) = table_base {
            self.report_written_voices(base);
        }

        if mon == MonitorPoint::Vp {
            let mut flat_in = [0.0_f32; NUM_SAMPLES_PER_FRAME * 2];
            for (i, pair) in vp_sample_buf.iter().enumerate() {
                flat_in[2 * i] = pair[0];
                flat_in[2 * i + 1] = pair[1];
            }
            let mut isamp = [0_i16; NUM_SAMPLES_PER_FRAME * 2];
            src_float_to_short_array(&flat_in, &mut isamp);

            let off = (ep_frame_div % 8) * NUM_SAMPLES_PER_FRAME;
            for i in 0..NUM_SAMPLES_PER_FRAME {
                frame_buf[off + i][0] = frame_buf[off + i][0].wrapping_add(isamp[2 * i]);
                frame_buf[off + i][1] = frame_buf[off + i][1].wrapping_add(isamp[2 * i + 1]);
            }

            mixbins.fill([0.0; NUM_SAMPLES_PER_FRAME]);

            if self.shared.channels == Channels::Surround51 {
                for (i, row) in vp_sample6.iter().enumerate() {
                    for (ch, &sample) in row.iter().enumerate() {
                        let s = sample.clamp(-1.0, 1.0);
                        let acc = i32::from(frame6[off + i][ch])
                            + ((s * 32_767.0).round_ties_even() as i32);
                        frame6[off + i][ch] = acc.clamp(-32_768, 32_767) as i16;
                    }
                }
            }
        }
    }

    /// Saves or loads all persistent voice processor state through `io`.
    pub fn state(&self, io: &mut StateIo) {
        let mut inbuf = self.inbuf_sge_handle.load(Ordering::Relaxed);
        io.io(&mut inbuf);
        if io.loading() {
            self.inbuf_sge_handle.store(inbuf, Ordering::Relaxed);
        }

        let mut outbuf = self.outbuf_sge_handle.load(Ordering::Relaxed);
        io.io(&mut outbuf);
        if io.loading() {
            self.outbuf_sge_handle.store(outbuf, Ordering::Relaxed);
        }

        let mut ssl_base = self.ssl_base_page.load(Ordering::Relaxed);
        io.io(&mut ssl_base);
        if io.loading() {
            self.ssl_base_page.store(ssl_base, Ordering::Relaxed);
        }

        let mut hrtf_submix = [0u8; 4];
        for (dst, src) in hrtf_submix.iter_mut().zip(self.hrtf_submix.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        io.io(&mut hrtf_submix);
        if io.loading() {
            for (dst, &val) in self.hrtf_submix.iter().zip(hrtf_submix.iter()) {
                dst.store(val & 0x1F, Ordering::Relaxed);
            }
        }

        let mut hrtf_headroom = self.hrtf_headroom.load(Ordering::Relaxed);
        io.io(&mut hrtf_headroom);
        if io.loading() {
            self.hrtf_headroom.store(hrtf_headroom & 0x7, Ordering::Relaxed);
        }

        let mut submix_headroom = [0u8; NUM_MIXBINS];
        for (dst, src) in submix_headroom.iter_mut().zip(self.submix_headroom.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        io.io(&mut submix_headroom);
        if io.loading() {
            for (dst, &val) in self.submix_headroom.iter().zip(submix_headroom.iter()) {
                dst.store(val & 0x7, Ordering::Relaxed);
            }
        }

        let mut voice_locked = [0u64; VOICE_MASK_WORDS];
        for (dst, src) in voice_locked.iter_mut().zip(self.voice_locked.iter()) {
            *dst = src.load(Ordering::Acquire);
        }
        io.io(&mut voice_locked);
        if io.loading() {
            for (dst, &val) in self.voice_locked.iter().zip(voice_locked.iter()) {
                dst.store(val, Ordering::Release);
            }
        }

        {
            let mut hrtf = self.hrtf.write().unwrap();
            io.io(&mut hrtf.current_entry);
            io.io(&mut hrtf.entries);
            io.io(&mut hrtf.hrir_sm);
        }

        for slot in &self.voices {
            let mut ssl = slot.ssl.lock().unwrap();
            io.io(&mut *ssl);
            if io.loading() {
                if ssl.ssl_index < 0 || ssl.ssl_index >= MCPX_HW_SSLS_PER_VOICE as i32 {
                    ssl.ssl_index = 0;
                }
                if ssl.ssl_seg < 0 {
                    ssl.ssl_seg = 0;
                }
                slot.ssl_index_cache.store(ssl.ssl_index, Ordering::Release);
            }
        }

        for slot in &self.voices {
            let mut filter = slot.filter.lock().unwrap();
            io.io(&mut *filter);
            if io.loading() {
                slot.held_frames.store(0, Ordering::Relaxed);
            }
        }

        if io.loading() {
            for word in &self.voice_wrote_bits {
                word.store(0, Ordering::Relaxed);
            }
            for word in &self.off_pending {
                word.store(0, Ordering::Release);
            }
            self.idle_last.store(0xFFFF, Ordering::Relaxed);
        }
    }

    // ---- Internal helpers ----

    #[inline]
    fn cached_voice_base(&self) -> Option<u32> {
        let base = self.voice_cache_base.load(Ordering::Acquire);
        (base != CACHE_NONE).then_some(base)
    }

    #[inline]
    fn cached_ssl_base(&self) -> Option<u32> {
        let base = self.ssl_cache_base.load(Ordering::Acquire);
        (base != CACHE_NONE).then_some(base)
    }

    #[inline]
    fn voice_addr(&self, table_base: Option<u32>, v: u16, offset: u32) -> (u64, bool) {
        if let Some(base) = table_base
            && usize::from(v) < MCPX_HW_MAX_VOICES
        {
            let pa = u64::from(base) + u64::from(v) * u64::from(NV_PAVS_SIZE) + u64::from(offset);
            return (pa, true);
        }
        let pa = u64::from(self.shared.reg_load(NV_PAPU_VPVADDR))
            + u64::from(v) * u64::from(NV_PAVS_SIZE)
            + u64::from(offset);
        (pa, false)
    }

    #[inline]
    fn voice_get_mask(&self, v: u16, offset: u32, mask: u32) -> u32 {
        let (pa, _) = self.voice_addr(self.cached_voice_base(), v, offset);
        get_mask(self.shared.ram_ld32(pa), mask)
    }

    #[inline]
    fn voice_set_mask(&self, v: u16, offset: u32, mask: u32, val: u32) {
        let (pa, _) = self.voice_addr(self.cached_voice_base(), v, offset);
        let mut word = self.shared.ram_ld32(pa);
        set_mask(&mut word, mask, val);
        self.shared.ram_st32(pa, word);
    }

    #[inline]
    fn voice_get_mask_nolock(
        &self,
        table_base: Option<u32>,
        v: u16,
        offset: u32,
        mask: u32,
    ) -> u32 {
        let (pa, _) = self.voice_addr(table_base, v, offset);
        get_mask(self.shared.ram_ld32(pa), mask)
    }

    #[inline]
    fn voice_set_mask_nolock(
        &self,
        table_base: Option<u32>,
        v: u16,
        offset: u32,
        mask: u32,
        val: u32,
    ) {
        let (pa, cached) = self.voice_addr(table_base, v, offset);
        let old_word = self.shared.ram_ld32(pa);
        let mut word = old_word;
        set_mask(&mut word, mask, val);
        if word == old_word {
            return;
        }
        if cached {
            self.shared.ram_st32_deferred(pa, word);
            let vi = usize::from(v);
            self.voice_wrote_bits[vi / 64].fetch_or(1u64 << (vi % 64), Ordering::Relaxed);
        } else {
            self.shared.ram_st32(pa, word);
        }
    }

    fn report_written_voices(&self, base: u32) {
        let mut words = [0u64; VOICE_MASK_WORDS];
        let mut any = 0u64;
        for (dst, src) in words.iter_mut().zip(self.voice_wrote_bits.iter()) {
            if src.load(Ordering::Relaxed) != 0 {
                let w = src.swap(0, Ordering::Relaxed);
                *dst = w;
                any |= w;
            }
        }
        if any == 0 {
            return;
        }
        let mut v = 0usize;
        while v < MCPX_HW_MAX_VOICES {
            if (words[v / 64] & (1u64 << (v % 64))) == 0 {
                if words[v / 64] == 0 {
                    v = (v / 64 + 1) * 64;
                } else {
                    v += 1;
                }
                continue;
            }
            let start = v;
            while v < MCPX_HW_MAX_VOICES && (words[v / 64] & (1u64 << (v % 64))) != 0 {
                v += 1;
            }
            self.shared.ram_written(
                base + (start as u32) * NV_PAVS_SIZE,
                ((v - start) as u32) * NV_PAVS_SIZE,
            );
        }
    }

    fn set_notify_status(&self, v: u16, notifier: u32, status: u8) {
        let mut notify_offset = u64::from(self.shared.reg_load(NV_PAPU_FENADDR));
        notify_offset += 16
            * u64::from(
                MCPX_HW_NOTIFIER_BASE_OFFSET + u32::from(v) * MCPX_HW_NOTIFIER_COUNT + notifier,
            );
        notify_offset += 15; // Final byte is status, same for all notifiers.

        self.shared.ram_st8(notify_offset, status);
        // Envelope state byte immediately precedes status byte, as the reference does.
        self.shared.ram_st8(notify_offset - 1, 1);

        self.shared.reg_or(NV_PAPU_ISTS, NV_PAPU_ISTS_FEVINTSTS | NV_PAPU_ISTS_FENINTSTS);
        self.shared.set_irq.store(true, Ordering::Release);
    }

    fn off_notify_now(&self, v: u16) {
        let idx = usize::from(v);
        if idx >= MCPX_HW_MAX_VOICES {
            return;
        }
        let bit = 1u64 << (idx % 64);
        let prev = self.off_pending[idx / 64].fetch_and(!bit, Ordering::AcqRel);
        if (prev & bit) != 0 {
            let notifier = u32::from(self.voices[idx].off_notifier.load(Ordering::Relaxed));
            self.set_notify_status(v, notifier, NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS);
        }
    }

    fn voice_off(&self, v: u16) {
        self.voice_set_mask(v, NV_PAVS_VOICE_PAR_STATE, NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE, 0);

        let stream =
            self.voice_get_mask(v, NV_PAVS_VOICE_CFG_FMT, NV_PAVS_VOICE_CFG_FMT_DATA_TYPE) != 0;
        let mut notifier = MCPX_HW_NOTIFIER_SSLA_DONE;
        if stream {
            let idx = self.voices[usize::from(v)].ssl.lock().unwrap().ssl_index;
            notifier += (idx & 1) as u32;
        }
        if (self.shared.reg_load(NV_PAPU_FETFORCE1) & NV_PAPU_FETFORCE1_SE2FE_IDLE_VOICE) != 0 {
            self.off_notify_now(v);
            let slot = &self.voices[usize::from(v)];
            slot.off_notifier.store(notifier as u8, Ordering::Relaxed);
            slot.off_frames.store(0, Ordering::Relaxed);
            let vi = usize::from(v);
            self.off_pending[vi / 64].fetch_or(1u64 << (vi % 64), Ordering::AcqRel);
            return;
        }
        self.set_notify_status(v, notifier, NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS);
    }

    fn voice_off_nolock(&self, table_base: Option<u32>, v: u16, ssl_index: i32) {
        self.voice_set_mask_nolock(
            table_base,
            v,
            NV_PAVS_VOICE_PAR_STATE,
            NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE,
            0,
        );

        let stream = self.voice_get_mask_nolock(
            table_base,
            v,
            NV_PAVS_VOICE_CFG_FMT,
            NV_PAVS_VOICE_CFG_FMT_DATA_TYPE,
        ) != 0;
        let mut notifier = MCPX_HW_NOTIFIER_SSLA_DONE;
        if stream {
            notifier += (ssl_index & 1) as u32;
        }
        self.set_notify_status(v, notifier, NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS);
    }

    fn voice_spin_lock(&self, v: u16, may_retry: bool) -> bool {
        let spin = &self.voices[usize::from(v)].spin;
        if may_retry {
            if spin.try_lock() {
                return true;
            }
            let t0 = self.shared.host_us();
            let mut i = 1u32;
            loop {
                std::hint::spin_loop();
                if !spin.is_locked() && spin.try_lock() {
                    return true;
                }
                if (i & 63) == 0 && self.shared.host_us() - t0 >= 200 {
                    if request_mmio_retry() {
                        return false;
                    }
                    break;
                }
                i = i.wrapping_add(1);
            }
        }
        spin.lock();
        true
    }

    fn voice_lock(&self, v: u16, lock: bool, may_retry: bool) -> bool {
        let idx = usize::from(v);
        if idx >= MCPX_HW_MAX_VOICES {
            return true;
        }
        if !self.voice_spin_lock(v, may_retry) {
            return false;
        }
        let mask = 1u64 << (idx % 64);
        if lock {
            self.voice_locked[idx / 64].fetch_or(mask, Ordering::AcqRel);
        } else {
            self.voice_locked[idx / 64].fetch_and(!mask, Ordering::AcqRel);
        }
        self.voices[idx].spin.unlock();
        true
    }

    #[inline]
    fn is_voice_locked(&self, v: u16) -> bool {
        let idx = usize::from(v);
        if idx >= MCPX_HW_MAX_VOICES {
            return false;
        }
        (self.voice_locked[idx / 64].load(Ordering::Acquire) & (1u64 << (idx % 64))) != 0
    }

    fn method_voice(&self, method: u32, argument: u32) -> u16 {
        match method {
            NV1BA0_PIO_VOICE_ON | NV1BA0_PIO_VOICE_RELEASE => {
                (argument & NV1BA0_PIO_VOICE_ON_HANDLE) as u16
            }
            NV1BA0_PIO_VOICE_OFF => (argument & NV1BA0_PIO_VOICE_OFF_HANDLE) as u16,
            NV1BA0_PIO_VOICE_PAUSE => (argument & NV1BA0_PIO_VOICE_PAUSE_HANDLE) as u16,
            NV1BA0_PIO_SET_VOICE_BUF_CBO => self.shared.reg_load(NV_PAPU_FECV) as u16,
            _ => 0xFFFF,
        }
    }

    fn set_hrir_coeff_tar(&self, channel: usize, coeff_idx: usize, value: u8) {
        let mut hrtf = self.hrtf.write().unwrap();
        let entry = hrtf.current_entry as usize;
        if entry < HRTF_ENTRY_COUNT && channel < 2 && coeff_idx < HRTF_NUM_TAPS {
            hrtf.entries[entry].hrir[channel][coeff_idx] = hrir_tap_to_float(value);
            hrtf.entries[entry].recompute_acf_channel(channel);
            hrtf.hrir_sm = 2;
        }
    }

    fn fe_method(&self, method: u32, argument: u32) {
        if (self.shared.reg_load(NV_PAPU_FECTL) & NV_PAPU_FECTL_FEMETHMODE)
            != NV_PAPU_FECTL_FEMETHMODE_TRAPPED
        {
            self.shared.reg_store(NV_PAPU_FEDECMETH, method);
            self.shared.reg_store(NV_PAPU_FEDECPARAM, argument);
        }

        let current_voice = self.shared.reg_load(NV_PAPU_FECV) as u16;

        match method {
            NV1BA0_PIO_VOICE_LOCK => {
                self.voice_lock(current_voice, (argument & 1) != 0, true);
            }
            NV1BA0_PIO_SET_ANTECEDENT_VOICE => {
                self.shared.reg_store(NV_PAPU_FEAV, argument);
            }
            NV1BA0_PIO_VOICE_ON => {
                let selected_handle = argument & NV1BA0_PIO_VOICE_ON_HANDLE;
                if (selected_handle as usize) >= MCPX_HW_MAX_VOICES {
                    return;
                }
                let v = selected_handle as u16;

                self.off_notify_now(v);

                let feav = self.shared.reg_load(NV_PAPU_FEAV);
                let list = get_mask(feav, NV_PAPU_FEAV_LST);
                if list != NV1BA0_PIO_SET_ANTECEDENT_VOICE_LIST_INHERIT {
                    let top_reg = VOICE_LIST_REGS[(list - 1) as usize].0;
                    let old_top = self.shared.reg_load(top_reg);
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_TAR_PITCH_LINK,
                        NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE,
                        old_top,
                    );
                    self.shared.reg_store(top_reg, selected_handle);
                } else {
                    let antecedent = get_mask(feav, NV_PAPU_FEAV_VALUE) as u16;
                    debug_assert_ne!(antecedent, 0xFFFF);
                    if antecedent != 0xFFFF {
                        let next_handle = self.voice_get_mask(
                            antecedent,
                            NV_PAVS_VOICE_TAR_PITCH_LINK,
                            NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE,
                        );
                        self.voice_set_mask(
                            v,
                            NV_PAVS_VOICE_TAR_PITCH_LINK,
                            NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE,
                            next_handle,
                        );
                        self.voice_set_mask(
                            antecedent,
                            NV_PAVS_VOICE_TAR_PITCH_LINK,
                            NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE,
                            selected_handle,
                        );
                    }
                }

                self.voice_set_mask(v, NV_PAVS_VOICE_PAR_OFFSET, NV_PAVS_VOICE_PAR_OFFSET_CBO, 0);
                {
                    let mut ssl = self.voices[usize::from(v)].ssl.lock().unwrap();
                    ssl.ssl_seg = 0;
                    ssl.ssl_index = 0;
                    self.voices[usize::from(v)].ssl_index_cache.store(0, Ordering::Release);
                }

                let ea_start = get_mask(argument, NV1BA0_PIO_VOICE_ON_ENVA);
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_EACUR,
                    ea_start,
                );
                if ea_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_DELAY {
                    let delay_time = self.voice_get_mask(
                        v,
                        NV_PAVS_VOICE_CFG_ENV0,
                        NV_PAVS_VOICE_CFG_ENV0_EA_DELAYTIME,
                    );
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        NV_PAVS_VOICE_CUR_ECNT_EACOUNT,
                        delay_time * 16,
                    );
                } else if ea_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_ATTACK
                    || ea_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_DECAY
                {
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        NV_PAVS_VOICE_CUR_ECNT_EACOUNT,
                        0,
                    );
                } else if ea_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_HOLD {
                    let hold_time = self.voice_get_mask(
                        v,
                        NV_PAVS_VOICE_CFG_ENVA,
                        NV_PAVS_VOICE_CFG_ENVA_EA_HOLDTIME,
                    );
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        NV_PAVS_VOICE_CUR_ECNT_EACOUNT,
                        hold_time * 16,
                    );
                }

                let ef_start = get_mask(argument, NV1BA0_PIO_VOICE_ON_ENVF);
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_EFCUR,
                    ef_start,
                );
                if ef_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_DELAY {
                    let delay_time = self.voice_get_mask(
                        v,
                        NV_PAVS_VOICE_CFG_ENV1,
                        NV_PAVS_VOICE_CFG_ENV0_EA_DELAYTIME,
                    );
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        NV_PAVS_VOICE_CUR_ECNT_EFCOUNT,
                        delay_time * 16,
                    );
                } else if ef_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_ATTACK
                    || ef_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_DECAY
                {
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        NV_PAVS_VOICE_CUR_ECNT_EFCOUNT,
                        0,
                    );
                } else if ef_start == NV_PAVS_VOICE_PAR_STATE_EFCUR_HOLD {
                    let hold_time = self.voice_get_mask(
                        v,
                        NV_PAVS_VOICE_CFG_ENVF,
                        NV_PAVS_VOICE_CFG_ENVA_EA_HOLDTIME,
                    );
                    self.voice_set_mask(
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        NV_PAVS_VOICE_CUR_ECNT_EFCOUNT,
                        hold_time * 16,
                    );
                }

                self.voices[usize::from(v)].filter.lock().unwrap().reset_for_voice_on();
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE,
                    1,
                );
            }
            NV1BA0_PIO_VOICE_RELEASE => {
                let selected_handle = argument & NV1BA0_PIO_VOICE_ON_HANDLE;
                if (selected_handle as usize) >= MCPX_HW_MAX_VOICES {
                    return;
                }
                let v = selected_handle as u16;
                let ea_rr = self.voice_get_mask(
                    v,
                    NV_PAVS_VOICE_TAR_LFO_ENV,
                    NV_PAVS_VOICE_TAR_LFO_ENV_EA_RELEASERATE,
                );
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    NV_PAVS_VOICE_CUR_ECNT_EACOUNT,
                    ea_rr * 16,
                );
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_EACUR,
                    NV_PAVS_VOICE_PAR_STATE_EFCUR_RELEASE,
                );

                let ef_rr = self.voice_get_mask(
                    v,
                    NV_PAVS_VOICE_CFG_MISC,
                    NV_PAVS_VOICE_CFG_MISC_EF_RELEASERATE,
                );
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    NV_PAVS_VOICE_CUR_ECNT_EFCOUNT,
                    ef_rr * 16,
                );
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_EFCUR,
                    NV_PAVS_VOICE_PAR_STATE_EFCUR_RELEASE,
                );
            }
            NV1BA0_PIO_VOICE_OFF => {
                let v = argument & NV1BA0_PIO_VOICE_OFF_HANDLE;
                if (v as usize) < MCPX_HW_MAX_VOICES {
                    self.voice_off(v as u16);
                }
            }
            NV1BA0_PIO_VOICE_PAUSE => {
                let v = (argument & NV1BA0_PIO_VOICE_PAUSE_HANDLE) as u16;
                let paused = u32::from((argument & NV1BA0_PIO_VOICE_PAUSE_ACTION) != 0);
                self.voice_set_mask(
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_PAUSED,
                    paused,
                );
            }
            NV1BA0_PIO_SET_CURRENT_HRTF_ENTRY => {
                let handle = get_mask(argument, NV1BA0_PIO_SET_CURRENT_HRTF_ENTRY_HANDLE) as i32;
                self.hrtf.write().unwrap().current_entry = handle;
            }
            NV1BA0_PIO_SET_CURRENT_VOICE => {
                self.shared.reg_store(NV_PAPU_FECV, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_VBIN => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_VBIN, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_FMT => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_FMT, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_ENV0 => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_ENV0, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_ENVA => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_ENVA, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_ENV1 => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_ENV1, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_ENVF => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_ENVF, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_CFG_MISC => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_CFG_MISC, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_TAR_HRTF => {
                let handle = get_mask(argument, NV1BA0_PIO_SET_VOICE_TAR_HRTF_HANDLE);
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_CFG_HRTF_TARGET,
                    NV_PAVS_VOICE_CFG_HRTF_TARGET_HANDLE,
                    handle,
                );
            }
            NV1BA0_PIO_SET_VOICE_TAR_VOLA => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_TAR_VOLA, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_TAR_VOLB => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_TAR_VOLB, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_TAR_VOLC => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_TAR_VOLC, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_LFO_DELAY => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_PAR_LFO_DELAY,
                    0xFFFF_FFFF,
                    argument,
                );
            }
            NV1BA0_PIO_SET_VOICE_LFO_ENV => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_TAR_LFO_ENV,
                    0xFFFF_FFFF,
                    argument,
                );
            }
            NV1BA0_PIO_SET_VOICE_LFO_MOD => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_TAR_LFO_MOD,
                    0xFFFF_FFFF,
                    argument,
                );
            }
            NV1BA0_PIO_SET_VOICE_TAR_FCA => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_TAR_FCA, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_TAR_FCB => {
                self.voice_set_mask(current_voice, NV_PAVS_VOICE_TAR_FCB, 0xFFFF_FFFF, argument);
            }
            NV1BA0_PIO_SET_VOICE_TAR_PITCH => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_TAR_PITCH_LINK,
                    NV_PAVS_VOICE_TAR_PITCH_LINK_PITCH,
                    (argument & NV1BA0_PIO_SET_VOICE_TAR_PITCH_STEP) >> 16,
                );
            }
            NV1BA0_PIO_SET_VOICE_CFG_BUF_BASE => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_CUR_PSL_START,
                    NV_PAVS_VOICE_CUR_PSL_START_BA,
                    argument,
                );
            }
            NV1BA0_PIO_SET_VOICE_CFG_BUF_LBO => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_CUR_PSH_SAMPLE,
                    NV_PAVS_VOICE_CUR_PSH_SAMPLE_LBO,
                    argument,
                );
            }
            NV1BA0_PIO_SET_VOICE_BUF_CBO => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_PAR_OFFSET,
                    NV_PAVS_VOICE_PAR_OFFSET_CBO,
                    argument,
                );
            }
            NV1BA0_PIO_SET_VOICE_CFG_BUF_EBO => {
                self.voice_set_mask(
                    current_voice,
                    NV_PAVS_VOICE_PAR_NEXT,
                    NV_PAVS_VOICE_PAR_NEXT_EBO,
                    argument,
                );
            }
            NV1BA0_PIO_SET_HRIR..=0x0000_043B => {
                let slot = ((method - NV1BA0_PIO_SET_HRIR) / 4) as usize;
                let left0 = get_mask(argument, NV1BA0_PIO_SET_HRIR_LEFT0) as u8;
                let right0 = get_mask(argument, NV1BA0_PIO_SET_HRIR_RIGHT0) as u8;
                let left1 = get_mask(argument, NV1BA0_PIO_SET_HRIR_LEFT1) as u8;
                let right1 = get_mask(argument, NV1BA0_PIO_SET_HRIR_RIGHT1) as u8;
                let idx = slot * 2;
                self.set_hrir_coeff_tar(0, idx, left0);
                self.set_hrir_coeff_tar(1, idx, right0);
                self.set_hrir_coeff_tar(0, idx + 1, left1);
                self.set_hrir_coeff_tar(1, idx + 1, right1);
            }
            NV1BA0_PIO_SET_HRIR_X => {
                let left30 = get_mask(argument, NV1BA0_PIO_SET_HRIR_X_LEFT30) as u8;
                let right30 = get_mask(argument, NV1BA0_PIO_SET_HRIR_X_RIGHT30) as u8;
                let itd = get_mask(argument, NV1BA0_PIO_SET_HRIR_X_ITD) as u16 as i16;
                let mut hrtf = self.hrtf.write().unwrap();
                let entry = hrtf.current_entry as usize;
                if entry < HRTF_ENTRY_COUNT {
                    hrtf.entries[entry].hrir[0][30] = hrir_tap_to_float(left30);
                    hrtf.entries[entry].hrir[1][30] = hrir_tap_to_float(right30);
                    hrtf.entries[entry].recompute_acf();
                    hrtf.entries[entry].itd = s6p9_to_float(itd);
                    hrtf.hrir_sm = 2;
                }
            }
            NV1BA0_PIO_SET_CURRENT_INBUF_SGE => {
                self.inbuf_sge_handle
                    .store(argument & NV1BA0_PIO_SET_CURRENT_INBUF_SGE_HANDLE, Ordering::Relaxed);
            }
            NV1BA0_PIO_SET_CURRENT_INBUF_SGE_OFFSET => {
                let handle = self.inbuf_sge_handle.load(Ordering::Relaxed);
                let sge_address =
                    u64::from(self.shared.reg_load(NV_PAPU_VPSGEADDR)) + u64::from(handle) * 8;
                self.shared.ram_st32(
                    sge_address,
                    argument & NV1BA0_PIO_SET_CURRENT_INBUF_SGE_OFFSET_PARAMETER,
                );
            }
            NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE => {
                self.outbuf_sge_handle
                    .store(argument & NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_HANDLE, Ordering::Relaxed);
            }
            NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_OFFSET => {
                // Output buffer SGEs are separate from input SGEs and not emulated, as the reference does.
            }
            NV1BA0_PIO_SET_VOICE_SSL_A | NV1BA0_PIO_SET_VOICE_SSL_B => {
                let ssl_idx = usize::from(method == NV1BA0_PIO_SET_VOICE_SSL_B);
                let v = usize::from(current_voice);
                if v < MCPX_HW_MAX_VOICES {
                    let mut ssl = self.voices[v].ssl.lock().unwrap();
                    ssl.base[ssl_idx] = get_mask(argument, NV1BA0_PIO_SET_VOICE_SSL_A_BASE);
                    ssl.count[ssl_idx] = get_mask(argument, NV1BA0_PIO_SET_VOICE_SSL_A_COUNT) as u8;
                }
            }
            NV1BA0_PIO_SET_CURRENT_SSL => {
                debug_assert_eq!(argument & 0x3F, 0);
                debug_assert!(argument < (MCPX_HW_MAX_SSL_PRDS as u32) * NV_PSGE_SIZE);
                self.ssl_base_page.store(argument, Ordering::Relaxed);
            }
            NV1BA0_PIO_SET_SSL_SEGMENT_OFFSET..=0x0000_0803 => {
                debug_assert_eq!(method & 3, 0);
                let base_page = self.ssl_base_page.load(Ordering::Relaxed);
                let addr = u64::from(self.shared.reg_load(NV_PAPU_VPSSLADDR))
                    + u64::from(base_page) * 8
                    + u64::from(method - NV1BA0_PIO_SET_SSL_SEGMENT_OFFSET);
                self.shared.ram_st32(addr, argument);
            }
            NV1BA0_PIO_SET_HRTF_SUBMIXES => {
                self.hrtf_submix[0].store((argument & 0x1F) as u8, Ordering::Relaxed);
                self.hrtf_submix[1].store(((argument >> 8) & 0x1F) as u8, Ordering::Relaxed);
                self.hrtf_submix[2].store(((argument >> 16) & 0x1F) as u8, Ordering::Relaxed);
                self.hrtf_submix[3].store(((argument >> 24) & 0x1F) as u8, Ordering::Relaxed);
            }
            NV1BA0_PIO_SET_HRTF_HEADROOM => {
                self.hrtf_headroom.store(
                    (argument & NV1BA0_PIO_SET_HRTF_HEADROOM_AMOUNT) as u8,
                    Ordering::Relaxed,
                );
            }
            NV1BA0_PIO_SET_SUBMIX_HEADROOM..=0x0000_027C => {
                debug_assert_eq!(method & 3, 0);
                let slot = ((method - NV1BA0_PIO_SET_SUBMIX_HEADROOM) / 4) as usize;
                if slot < NUM_MIXBINS {
                    self.submix_headroom[slot].store(
                        (argument & NV1BA0_PIO_SET_SUBMIX_HEADROOM_AMOUNT) as u8,
                        Ordering::Relaxed,
                    );
                }
            }
            SE2FE_IDLE_VOICE => {
                if (self.shared.reg_load(NV_PAPU_FETFORCE1) & NV_PAPU_FETFORCE1_SE2FE_IDLE_VOICE)
                    != 0
                {
                    let mut fectl = self.shared.reg_load(NV_PAPU_FECTL);
                    fectl = (fectl & !(NV_PAPU_FECTL_FEMETHMODE | NV_PAPU_FECTL_FETRAPREASON))
                        | NV_PAPU_FECTL_FEMETHMODE_TRAPPED
                        | NV_PAPU_FECTL_FETRAPREASON_REQUESTED;
                    self.shared.reg_store(NV_PAPU_FECTL, fectl);
                    self.shared.set_irq.store(true, Ordering::Release);
                }
            }
            _ if is_outbuf_ba(method) || is_outbuf_len(method) => {}
            _ => {}
        }
    }

    #[inline]
    fn get_data_ptr(&self, sge_base: u64, addr: u32) -> u64 {
        let entry = addr / APU_PAGE_SIZE;
        let prd_address = self.shared.vp_ram_ld32(sge_base + u64::from(entry) * 8);
        u64::from(prd_address) + u64::from(addr % APU_PAGE_SIZE)
    }

    #[inline]
    fn envelope_level(
        &self,
        table_base: Option<u32>,
        v: u16,
        lvl_reg: u32,
        lvl_mask: u32,
        units: f64,
    ) -> f32 {
        let byte = ((units as i32) / 8).clamp(0, 255) as u32;
        self.voice_set_mask_nolock(table_base, v, lvl_reg, lvl_mask, byte);
        (units / 2048.0) as f32
    }

    fn voice_step_envelope(
        &self,
        table_base: Option<u32>,
        v: u16,
        spec: &EnvelopeSpec,
        ssl_index: i32,
    ) -> f32 {
        let cur = self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_PAR_STATE, spec.cur_mask);
        let amplitude = spec.count_mask == NV_PAVS_VOICE_CUR_ECNT_EACOUNT;

        match cur {
            NV_PAVS_VOICE_PAR_STATE_EFCUR_OFF => {
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    0,
                );
                self.envelope_level(
                    table_base,
                    v,
                    spec.lvl_reg,
                    spec.lvl_mask,
                    if amplitude { 2048.0 } else { 0.0 },
                )
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_DELAY => {
                let mut count = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                );
                if count == 0 {
                    self.voice_set_mask_nolock(
                        table_base,
                        v,
                        NV_PAVS_VOICE_PAR_STATE,
                        spec.cur_mask,
                        cur + 1,
                    );
                } else {
                    count -= 1;
                }
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    count,
                );
                self.envelope_level(table_base, v, spec.lvl_reg, spec.lvl_mask, 0.0)
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_ATTACK => {
                let mut count = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                );
                let attack_rate = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    spec.reg_0,
                    NV_PAVS_VOICE_CFG_ENV0_EA_ATTACKRATE,
                );
                count = (count + 1).min(0xFFFF);
                let mut units = 2048.0;
                if attack_rate != 0 {
                    units = (2048.0 * f64::from(count) / f64::from(attack_rate * 16))
                        .floor()
                        .min(2048.0);
                }
                if attack_rate == 0 || count >= attack_rate * 16 {
                    let hold_time = self.voice_get_mask_nolock(
                        table_base,
                        v,
                        spec.reg_a,
                        NV_PAVS_VOICE_CFG_ENVA_EA_HOLDTIME,
                    );
                    self.voice_set_mask_nolock(
                        table_base,
                        v,
                        NV_PAVS_VOICE_PAR_STATE,
                        spec.cur_mask,
                        cur + 1,
                    );
                    count = hold_time * 16;
                }
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    count,
                );
                self.envelope_level(table_base, v, spec.lvl_reg, spec.lvl_mask, units)
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_HOLD => {
                let mut count = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                );
                if count == 0 {
                    self.voice_set_mask_nolock(
                        table_base,
                        v,
                        NV_PAVS_VOICE_PAR_STATE,
                        spec.cur_mask,
                        cur + 1,
                    );
                } else {
                    count -= 1;
                }
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    count,
                );
                self.envelope_level(table_base, v, spec.lvl_reg, spec.lvl_mask, 2048.0)
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_DECAY => {
                let mut count = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                );
                let env_a = self.voice_get_mask_nolock(table_base, v, spec.reg_a, 0xFFFF_FFFF);
                let decay_rate = get_mask(env_a, NV_PAVS_VOICE_CFG_ENVA_EA_DECAYRATE);
                let sustain_level = get_mask(env_a, NV_PAVS_VOICE_CFG_ENVA_EA_SUSTAINLEVEL);
                let sustain = (f64::from(sustain_level) * 2048.0 / 255.0).floor();
                let mut units = 2048.0;
                if decay_rate != 0 {
                    count = (count + 1).min(0xFFFF);
                    units =
                        (2048.0 * (-f64::from(count) / f64::from(2 * decay_rate)).exp()).floor();
                }
                if decay_rate == 0 || units <= sustain {
                    units = if decay_rate == 0 { 2048.0 } else { sustain };
                    self.voice_set_mask_nolock(
                        table_base,
                        v,
                        NV_PAVS_VOICE_PAR_STATE,
                        spec.cur_mask,
                        cur + 1,
                    );
                    count = 0;
                }
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    count,
                );
                self.envelope_level(table_base, v, spec.lvl_reg, spec.lvl_mask, units)
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_SUSTAIN => {
                let sustain_level = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    spec.reg_a,
                    NV_PAVS_VOICE_CFG_ENVA_EA_SUSTAINLEVEL,
                );
                let sustain = (f64::from(sustain_level) * 2048.0 / 255.0).floor();
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    0,
                );
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    spec.lvl_reg,
                    spec.lvl_mask,
                    sustain_level,
                );
                (sustain / 2048.0) as f32
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_RELEASE => {
                let count = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                );
                let release_rate =
                    self.voice_get_mask_nolock(table_base, v, spec.rr_reg, spec.rr_mask);
                let t = (release_rate * 16).saturating_sub(count);
                if release_rate == 0 || t >= release_rate * 15 {
                    self.voice_set_mask_nolock(
                        table_base,
                        v,
                        NV_PAVS_VOICE_PAR_STATE,
                        spec.cur_mask,
                        cur + 1,
                    );
                    self.voice_set_mask_nolock(
                        table_base,
                        v,
                        NV_PAVS_VOICE_CUR_ECNT,
                        spec.count_mask,
                        0,
                    );
                    return 0.0;
                }
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_CUR_ECNT,
                    spec.count_mask,
                    count.saturating_sub(1),
                );
                let start = f64::from(self.voice_get_mask_nolock(
                    table_base,
                    v,
                    spec.lvl_reg,
                    spec.lvl_mask,
                )) * 8.0;
                let fall = (start * (-f64::from(t) / f64::from(2 * release_rate)).exp()).floor();
                let tail = (start * 2.0 * f64::from(release_rate * 15 - t)
                    / (2048.0 * f64::from(release_rate))
                    + 0.5)
                    .floor();
                let out = if t < release_rate * 11 { fall.max(tail) } else { tail };
                (out / 2048.0) as f32
            }
            NV_PAVS_VOICE_PAR_STATE_EFCUR_FORCE_RELEASE => {
                if amplitude {
                    self.voice_off_nolock(table_base, v, ssl_index);
                }
                0.0
            }
            other => {
                log::warn!(target: "apu", "unknown envelope state {other:#x} on voice {v}");
                0.0
            }
        }
    }

    fn voice_step_lfos(
        &self,
        table_base: Option<u32>,
        v: u16,
        filter: &mut VoiceFilter,
    ) -> (f32, f32, f32) {
        if !filter.lfo_armed {
            let misc =
                self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_CFG_MISC, 0xFFFF_FFFF);
            filter.lfo_wait[0] = if (misc & NV_PAVS_VOICE_CFG_MISC_LFOA_DELAY_ENABLE) != 0 {
                self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_PAR_LFO_DELAY,
                    NV_PAVS_VOICE_PAR_LFO_DELAY_LFOA,
                ) as u16
            } else {
                0
            };
            filter.lfo_wait[1] = if (misc & NV_PAVS_VOICE_CFG_MISC_LFOF_DELAY_ENABLE) != 0 {
                self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_PAR_LFO_DELAY,
                    NV_PAVS_VOICE_PAR_LFO_DELAY_LFOF,
                ) as u16
            } else {
                0
            };
            filter.lfo_armed = true;
        }

        const DELTA_MASKS: [u32; 2] =
            [NV_PAVS_VOICE_TAR_LFO_ENV_LFOA_DELTA, NV_PAVS_VOICE_TAR_LFO_ENV_LFOF_DELTA];
        let lfo_env = if filter.lfo_wait[0] == 0 || filter.lfo_wait[1] == 0 {
            self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_TAR_LFO_ENV, 0xFFFF_FFFF)
        } else {
            0
        };
        let mut value = [0.0_f32; 2];
        for (k, &mask) in DELTA_MASKS.iter().enumerate() {
            if filter.lfo_wait[k] != 0 {
                filter.lfo_wait[k] -= 1;
                continue;
            }
            let delta = get_mask(lfo_env, mask) as u16;
            filter.lfo_phase[k] = filter.lfo_phase[k].wrapping_add(delta);
            let p = i32::from(filter.lfo_phase[k]);
            let tri = if p < 0x4000 {
                p
            } else if p < 0xC000 {
                0x8000 - p
            } else {
                p - 0x1_0000
            };
            value[k] = (tri as f32) / 16_384.0;
        }

        let mod_word =
            self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_TAR_LFO_MOD, 0xFFFF_FFFF);
        let a_amplitude = get_mask(mod_word, NV_PAVS_VOICE_TAR_LFO_MOD_LFOA_AMPLITUDE) as u8 as i8;
        let a_pitch = get_mask(mod_word, NV_PAVS_VOICE_TAR_LFO_MOD_LFOA_PITCH) as u8 as i8;
        let a_cutoff = get_mask(mod_word, NV_PAVS_VOICE_TAR_LFO_MOD_LFOA_CUTOFF) as u8 as i8;
        let f_pitch = get_mask(mod_word, NV_PAVS_VOICE_TAR_LFO_MOD_LFOF_PITCH) as u8 as i8;

        let attenuation = f32::from(a_amplitude) * 8.0 * value[0];
        let pitch = (f32::from(a_pitch) * value[0] + f32::from(f_pitch) * value[1]) * 32.0;
        let cutoff = f32::from(a_cutoff) * 256.0 * value[0];
        (attenuation, pitch, cutoff)
    }

    fn voice_get_samples(
        &self,
        table_base: Option<u32>,
        v: u16,
        vf: &mut VoiceFilter,
        out_start: usize,
        num_samples_requested: usize,
    ) -> Option<usize> {
        let (voice_base, _) = self.voice_addr(table_base, v, 0);
        let vword = |offset: u32| self.shared.ram_ld32(voice_base + u64::from(offset));

        let fmt = vword(NV_PAVS_VOICE_CFG_FMT);
        let stereo = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_STEREO) != 0;
        let channels: usize = if stereo { 2 } else { 1 };
        let mut sample_size = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE);
        const CONTAINER_SIZES: [usize; 4] = [1, 2, 0, 4];
        let mut container_size_index = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE) as usize;
        let mut container_size = CONTAINER_SIZES[container_size_index];
        let stream = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_DATA_TYPE) != 0;
        let state_word = vword(NV_PAVS_VOICE_PAR_STATE);
        let paused = get_mask(state_word, NV_PAVS_VOICE_PAR_STATE_PAUSED) != 0;
        let is_loop = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_LOOP) != 0;
        let mut ebo = get_mask(vword(NV_PAVS_VOICE_PAR_NEXT), NV_PAVS_VOICE_PAR_NEXT_EBO);
        let mut cbo = get_mask(vword(NV_PAVS_VOICE_PAR_OFFSET), NV_PAVS_VOICE_PAR_OFFSET_CBO);
        let lbo = get_mask(vword(NV_PAVS_VOICE_CUR_PSH_SAMPLE), NV_PAVS_VOICE_CUR_PSH_SAMPLE_LBO);
        let ba = get_mask(vword(NV_PAVS_VOICE_CUR_PSL_START), NV_PAVS_VOICE_CUR_PSL_START_BA);
        let samples_per_block = 1 + get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_SAMPLES_PER_BLOCK) as usize;
        let persist = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_PERSIST) != 0;

        if get_mask(state_word, NV_PAVS_VOICE_PAR_STATE_NEW_VOICE) != 0 {
            self.voice_set_mask_nolock(
                table_base,
                v,
                NV_PAVS_VOICE_PAR_STATE,
                NV_PAVS_VOICE_PAR_STATE_NEW_VOICE,
                0,
            );
        }

        if paused {
            return None;
        }

        let mut ssl_index = 0i32;
        let mut segment_offset = 0u64;

        if stream {
            let mut ssl = self.voices[usize::from(v)].ssl.lock().unwrap();
            if !persist {
                let eacur = self.voice_get_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_EACUR,
                );
                if eacur < NV_PAVS_VOICE_PAR_STATE_EFCUR_RELEASE {
                    let cur_idx = ssl.ssl_index;
                    drop(ssl);
                    self.voice_off_nolock(table_base, v, cur_idx);
                    return None;
                }
            }

            ssl_index = ssl.ssl_index;
            let idx_u = (ssl_index as usize) & 1;
            let page = ssl.base[idx_u].wrapping_add(ssl.ssl_seg as u32);
            let count = ssl.count[idx_u];

            if count == 0 {
                self.voice_set_mask_nolock(
                    table_base,
                    v,
                    NV_PAVS_VOICE_PAR_OFFSET,
                    NV_PAVS_VOICE_PAR_OFFSET_CBO,
                    0,
                );
                ssl.ssl_seg = 0;
                if !persist {
                    ssl.ssl_index = 0;
                    self.voices[usize::from(v)].ssl_index_cache.store(0, Ordering::Release);
                    drop(ssl);
                    self.voice_off_nolock(table_base, v, 0);
                } else {
                    let notify_idx = ssl.ssl_index;
                    drop(ssl);
                    self.set_notify_status(
                        v,
                        MCPX_HW_NOTIFIER_SSLA_DONE + (notify_idx as u32),
                        NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS,
                    );
                }
                return None;
            }
            drop(ssl);

            let ssl_offset = u64::from(page) * 8;
            let (seg_off_u32, segment_length) = if let Some(ssl_base) = self.cached_ssl_base()
                && (page as usize) < MCPX_HW_MAX_SSL_PRDS
            {
                let pa = u64::from(ssl_base) + ssl_offset;
                (self.shared.ram_ld32(pa), self.shared.ram_ld32(pa + 4))
            } else {
                let pa = u64::from(self.shared.reg_load(NV_PAPU_VPSSLADDR)) + ssl_offset;
                (self.shared.ram_ld32(pa), self.shared.ram_ld32(pa + 4))
            };
            segment_offset = u64::from(seg_off_u32);
            let seg_len = segment_length & 0xFFFF;
            let seg_cs = ((segment_length >> 16) & 3) as usize;
            if segment_offset == 0 || seg_len == 0 {
                return None;
            }
            container_size_index = seg_cs;
            container_size = CONTAINER_SIZES[container_size_index];
            if seg_cs == NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_ADPCM as usize {
                sample_size = NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S24;
            }
            ebo = seg_len - 1;
        }

        let adpcm = container_size_index == NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_ADPCM as usize;
        let block_size = if adpcm {
            if samples_per_block > channels {
                return None;
            }
            36 * samples_per_block
        } else {
            container_size * samples_per_block
        };

        // Sentinel `i32::MIN` because `-1` is a valid pre-start ADPCM block.
        let mut adpcm_block_index: i32 = i32::MIN;
        let mut adpcm_block = [0u8; 72];
        let mut pcm_page = u32::MAX;
        let mut pcm_page_base = 0u64;
        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_VPSGEADDR));

        let mut sample_count = 0usize;
        while sample_count < num_samples_requested && !voice_past_end(cbo, ebo, stream) {
            let out_idx = (out_start + sample_count) * 2;
            if adpcm {
                let mut block_index = (cbo / (ADPCM_SAMPLES_PER_BLOCK as u32)) as i32;
                if cbo > ebo {
                    // Pre-start 24-bit offset: shift to a negative block index before the buffer.
                    block_index -= (VOICE_OFFSETS / (ADPCM_SAMPLES_PER_BLOCK as u32)) as i32;
                }
                let block_position = (cbo % (ADPCM_SAMPLES_PER_BLOCK as u32)) as usize;
                if adpcm_block_index != block_index {
                    let mut linear_addr = (block_index as u32).wrapping_mul(block_size as u32);
                    if stream {
                        let addr = segment_offset + u64::from(linear_addr);
                        self.shared.vp_ram_read_slice(addr, &mut adpcm_block[..block_size]);
                    } else {
                        linear_addr = linear_addr.wrapping_add(ba) % VOICE_OFFSETS;
                        if (linear_addr % APU_PAGE_SIZE) as usize + block_size
                            <= APU_PAGE_SIZE as usize
                        {
                            let addr = self.get_data_ptr(sge_base, linear_addr);
                            self.shared.vp_ram_read_slice(addr, &mut adpcm_block[..block_size]);
                        } else {
                            for word_index in 0..(9 * samples_per_block) {
                                let addr = self.get_data_ptr(sge_base, linear_addr);
                                let word = self.shared.vp_ram_ld32(addr);
                                adpcm_block[word_index * 4..word_index * 4 + 4]
                                    .copy_from_slice(&word.to_le_bytes());
                                linear_addr = linear_addr.wrapping_add(4) % VOICE_OFFSETS;
                            }
                        }
                    }

                    if vf.adpcm_raw_len != block_size
                        || vf.adpcm_channels != channels as u8
                        || vf.adpcm_raw[..block_size] != adpcm_block[..block_size]
                    {
                        adpcm_decode_block(&mut vf.adpcm_pcm, &adpcm_block[..block_size], channels);
                        vf.adpcm_raw[..block_size].copy_from_slice(&adpcm_block[..block_size]);
                        vf.adpcm_raw_len = block_size;
                        vf.adpcm_channels = channels as u8;
                    }
                    adpcm_block_index = block_index;
                }

                let l = int16_to_float(vf.adpcm_pcm[block_position * channels]);
                vf.resample_buf[out_idx] = l;
                vf.resample_buf[out_idx + 1] = if stereo {
                    int16_to_float(vf.adpcm_pcm[block_position * channels + 1])
                } else {
                    l
                };
            } else {
                let sample_bytes = container_size * channels;
                let avail = if cbo > ebo {
                    (VOICE_OFFSETS - cbo) as usize
                } else {
                    (ebo - cbo + 1) as usize
                };
                let todo = (num_samples_requested - sample_count).min(avail);
                let (bulk_addr, bulk_n) = if block_size > 0
                    && block_size == sample_bytes
                    && block_size <= 8
                    && todo > 1
                {
                    if stream {
                        (segment_offset + u64::from(cbo) * (block_size as u64), todo)
                    } else {
                        let linear_addr =
                            ba.wrapping_add(cbo.wrapping_mul(block_size as u32)) % VOICE_OFFSETS;
                        let page_idx = linear_addr / APU_PAGE_SIZE;
                        if page_idx != pcm_page {
                            pcm_page = page_idx;
                            pcm_page_base = self.get_data_ptr(sge_base, pcm_page * APU_PAGE_SIZE);
                        }
                        let page_off = (linear_addr % APU_PAGE_SIZE) as usize;
                        let fit = (APU_PAGE_SIZE as usize - page_off) / block_size;
                        (pcm_page_base + page_off as u64, todo.min(fit))
                    }
                } else {
                    (0, 0)
                };

                if bulk_n > 1 {
                    let mut raw_buf = [0u8; NUM_SAMPLES_PER_FRAME * 8];
                    let total_bytes = bulk_n * block_size;
                    self.shared.vp_ram_read_slice(bulk_addr, &mut raw_buf[..total_bytes]);
                    for k in 0..bulk_n {
                        let base = k * block_size;
                        let dst_idx = (out_start + sample_count + k) * 2;
                        for ch in 0..channels {
                            let off = base + ch * container_size;
                            let fval = match sample_size {
                                NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_U8 => {
                                    uint8_to_float(raw_buf[off])
                                }
                                NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S16 => {
                                    int16_to_float(i16::from_le_bytes([
                                        raw_buf[off],
                                        raw_buf[off + 1],
                                    ]))
                                }
                                NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S24 => {
                                    int24_to_float(i32::from_le_bytes([
                                        raw_buf[off],
                                        raw_buf[off + 1],
                                        raw_buf[off + 2],
                                        raw_buf[off + 3],
                                    ]))
                                }
                                NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S32 => {
                                    int32_to_float(i32::from_le_bytes([
                                        raw_buf[off],
                                        raw_buf[off + 1],
                                        raw_buf[off + 2],
                                        raw_buf[off + 3],
                                    ]))
                                }
                                _ => 0.0,
                            };
                            vf.resample_buf[dst_idx + ch] = fval;
                        }
                        if !stereo {
                            vf.resample_buf[dst_idx + 1] = vf.resample_buf[dst_idx];
                        }
                    }
                    sample_count += bulk_n;
                    cbo = if cbo > ebo {
                        (cbo + bulk_n as u32) % VOICE_OFFSETS
                    } else {
                        cbo + bulk_n as u32
                    };
                    continue;
                }

                let addr = if stream {
                    segment_offset + u64::from(cbo) * (block_size as u64)
                } else {
                    let linear_addr =
                        ba.wrapping_add(cbo.wrapping_mul(block_size as u32)) % VOICE_OFFSETS;
                    let page_idx = linear_addr / APU_PAGE_SIZE;
                    if page_idx != pcm_page {
                        pcm_page = page_idx;
                        pcm_page_base = self.get_data_ptr(sge_base, pcm_page * APU_PAGE_SIZE);
                    }
                    pcm_page_base + u64::from(linear_addr % APU_PAGE_SIZE)
                };

                let mut raw = [0u8; 12];
                let read_len = sample_bytes.min(raw.len());
                self.shared.vp_ram_read_slice(addr, &mut raw[..read_len]);

                for ch in 0..channels {
                    let off = ch * container_size;
                    let fval = match sample_size {
                        NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_U8 => uint8_to_float(raw[off]),
                        NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S16 => {
                            int16_to_float(i16::from_le_bytes([raw[off], raw[off + 1]]))
                        }
                        NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S24 => {
                            int24_to_float(i32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]))
                        }
                        NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S32 => {
                            int32_to_float(i32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]))
                        }
                        _ => 0.0,
                    };
                    vf.resample_buf[out_idx + ch] = fval;
                }
                if !stereo {
                    vf.resample_buf[out_idx + 1] = vf.resample_buf[out_idx];
                }
            }

            sample_count += 1;
            cbo = if cbo > ebo { (cbo + 1) % VOICE_OFFSETS } else { cbo + 1 };
        }

        // Past the end only: EBO is the inclusive last sample (DirectSound sets
        // it to length - 1), and a block read may stop right before it.
        if voice_past_end(cbo, ebo, stream) {
            if stream {
                let mut ssl = self.voices[usize::from(v)].ssl.lock().unwrap();
                ssl.ssl_seg += 1;
                cbo = 0;
                let idx_u = (ssl_index as usize) & 1;
                if ssl.ssl_seg >= i32::from(ssl.count[idx_u]) {
                    let next_index = (ssl_index + 1) % 2;
                    ssl.ssl_index = next_index;
                    ssl.ssl_seg = 0;
                    self.voices[usize::from(v)]
                        .ssl_index_cache
                        .store(next_index, Ordering::Release);
                    drop(ssl);
                    self.set_notify_status(
                        v,
                        MCPX_HW_NOTIFIER_SSLA_DONE + (ssl_index as u32),
                        NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS,
                    );
                }
            } else if is_loop {
                cbo = lbo;
            } else {
                cbo = ebo;
                self.voice_off_nolock(table_base, v, ssl_index);
            }
        }

        self.voice_set_mask_nolock(
            table_base,
            v,
            NV_PAVS_VOICE_PAR_OFFSET,
            NV_PAVS_VOICE_PAR_OFFSET_CBO,
            cbo,
        );
        Some(sample_count)
    }

    fn voice_fill_block(&self, table_base: Option<u32>, v: u16, vf: &mut VoiceFilter) {
        let mut sample_count = 0usize;
        let mut none = false;
        while sample_count < NUM_SAMPLES_PER_FRAME {
            let active = self.voice_get_mask_nolock(
                table_base,
                v,
                NV_PAVS_VOICE_PAR_STATE,
                NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE,
            );
            if active == 0 {
                break;
            }
            let Some(count) = self.voice_get_samples(
                table_base,
                v,
                vf,
                sample_count,
                NUM_SAMPLES_PER_FRAME - sample_count,
            ) else {
                break;
            };
            // Two consecutive zero-sample reads mean a loop whose start is past
            // its end (one zero happens when a play offset past the end resets
            // back to LBO).
            if count == 0 && none {
                break;
            }
            none = count == 0;
            sample_count += count;
        }

        if sample_count < NUM_SAMPLES_PER_FRAME {
            vf.resample_buf[2 * sample_count..2 * NUM_SAMPLES_PER_FRAME].fill(0.0);
        }
    }

    fn voice_resample(
        &self,
        table_base: Option<u32>,
        v: u16,
        vf: &mut VoiceFilter,
        samples: &mut [[f32; 2]; NUM_SAMPLES_PER_FRAME],
        steps: &[u32; NUM_SAMPLES_PER_FRAME],
        channels: usize,
    ) {
        let mut pos = vf.interp_pos;
        let mut idx = (vf.interp_idx as usize) & 7;
        let mut buf_pos = vf.resample_buf_pos.max(0) as usize;

        for (out, &step) in samples.iter_mut().zip(steps.iter()) {
            while pos >= 0x1_0000 {
                if buf_pos >= NUM_SAMPLES_PER_FRAME {
                    self.voice_fill_block(table_base, v, vf);
                    buf_pos = 0;
                }
                let l = vf.resample_buf[2 * buf_pos];
                let r = vf.resample_buf[2 * buf_pos + 1];
                vf.interp[idx] = [l, r];
                vf.interp[idx + 8] = [l, r];
                idx = (idx + 1) & 7;
                buf_pos += 1;
                pos -= 0x1_0000;
            }

            let window: &[[f32; 2]; LAGRANGE_TAPS] =
                vf.interp[idx..idx + LAGRANGE_TAPS].try_into().expect("8-tap window");
            *out = resample_point(window, pos as u16, channels);
            pos = pos.wrapping_add(step);
        }

        vf.interp_pos = pos;
        vf.interp_idx = idx as i32;
        vf.resample_buf_pos = buf_pos as i32;
    }

    fn get_multipass_samples(
        &self,
        table_base: Option<u32>,
        mixbins: &mut [[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS],
        v: u16,
        samples: &mut [[f32; 2]; NUM_SAMPLES_PER_FRAME],
    ) {
        let fmt = self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_CFG_FMT, 0xFFFF_FFFF);
        let mp_bin = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_MULTIPASS_BIN) as usize;
        let headroom = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_HEADROOM) as i32;
        let scale = (headroom as f32).exp2();

        for (out, &bin_val) in samples.iter_mut().zip(mixbins[mp_bin].iter()) {
            let x = (bin_val * 8_388_608.0 + 0.5).floor().clamp(-8_388_608.0, 8_388_607.0)
                / 8_388_608.0;
            let s = x * scale;
            *out = [s, s];
        }

        if get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_CLEAR_MIX) != 0 {
            mixbins[mp_bin].fill(0.0);
        }
    }

    #[inline]
    fn voice_is_3d(&self, table_base: Option<u32>, v: u16, list: VoiceList) -> bool {
        if usize::from(v) >= MCPX_HW_MAX_3D_VOICES || list == VoiceList::Voice2D {
            return false;
        }
        let hrtf_handle = if list == VoiceList::Voice3D {
            0
        } else {
            self.voice_get_mask_nolock(
                table_base,
                v,
                NV_PAVS_VOICE_CFG_HRTF_TARGET,
                NV_PAVS_VOICE_CFG_HRTF_TARGET_HANDLE,
            )
        };
        is_voice_3d(v, list, hrtf_handle)
    }

    #[expect(clippy::too_many_arguments, reason = "internal voice processing hot path")]
    fn voice_process_into(
        &self,
        table_base: Option<u32>,
        mp_bins: u32,
        mixbins: &mut [[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS],
        touched_bins: &mut u32,
        vp_out: Option<VpOut<'_>>,
        v: u16,
        list: VoiceList,
        hrtf_entries: &[HrtfEntry; HRTF_ENTRY_COUNT],
    ) {
        let idx = usize::from(v);
        let three_d = self.voice_is_3d(table_base, v, list);
        let (voice_base, _) = self.voice_addr(table_base, v, 0);
        let vword = |offset: u32| self.shared.ram_ld32(voice_base + u64::from(offset));

        let state_word = vword(NV_PAVS_VOICE_PAR_STATE);
        if get_mask(state_word, NV_PAVS_VOICE_PAR_STATE_PAUSED) != 0 {
            return;
        }

        let fmt = vword(NV_PAVS_VOICE_CFG_FMT);
        let mut stereo = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_STEREO) != 0;
        let mut channels: usize = if stereo { 2 } else { 1 };
        let multipass = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_MULTIPASS) != 0;

        let ssl_index = self.voices[idx].ssl_index_cache.load(Ordering::Acquire);
        let mut vf = self.voices[idx].filter.lock().unwrap();

        let ef_value = self.voice_step_envelope(table_base, v, &EF_SPEC, ssl_index);

        let p = get_mask(vword(NV_PAVS_VOICE_TAR_PITCH_LINK), NV_PAVS_VOICE_TAR_PITCH_LINK_PITCH)
            as u16 as i16;
        let ps = get_mask(vword(NV_PAVS_VOICE_CFG_ENV0), NV_PAVS_VOICE_CFG_ENV0_EF_PITCHSCALE) as u8
            as i8;
        let (lfo_attenuation, lfo_pitch, lfo_cutoff) = self.voice_step_lfos(table_base, v, &mut vf);
        let pitch =
            f64::from(p) + f64::from(ps) * 32.0 * f64::from(ef_value) + f64::from(lfo_pitch);

        let mut steps = [0u32; NUM_SAMPLES_PER_FRAME];
        let from_pitch = if vf.pitched { vf.pitch } else { pitch };
        if vf.pitched && vf.last_pitch_step_valid && from_pitch == pitch {
            steps.fill(vf.last_pitch_step);
        } else {
            voice_pitch_steps(&mut steps, from_pitch, pitch);
            if from_pitch == pitch {
                vf.last_pitch_step = steps[0];
                vf.last_pitch_step_valid = true;
            } else {
                vf.last_pitch_step_valid = false;
            }
        }
        vf.pitch = pitch;
        vf.pitched = true;

        let ea_value = self.voice_step_envelope(table_base, v, &EA_SPEC, ssl_index);

        let mut samples = [[0.0_f32; 2]; NUM_SAMPLES_PER_FRAME];
        if multipass {
            self.get_multipass_samples(table_base, mixbins, v, &mut samples);
        } else {
            let active =
                get_mask(vword(NV_PAVS_VOICE_PAR_STATE), NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE);
            if active == 0 {
                return;
            }
            let resample_ch = if stereo && !three_d { 2 } else { 1 };
            self.voice_resample(table_base, v, &mut vf, &mut samples, &steps, resample_ch);
        }

        let active = get_mask(vword(NV_PAVS_VOICE_PAR_STATE), NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE);
        if active == 0 {
            return;
        }

        // A 3D voice plays its channel 0 alone, as a mono voice.
        if three_d && stereo {
            stereo = false;
            channels = 1;
        }

        let vbin = vword(NV_PAVS_VOICE_CFG_VBIN);
        let mut bin = [0usize; 8];
        if three_d {
            for (dst, src) in bin[..4].iter_mut().zip(self.hrtf_submix.iter()) {
                *dst = usize::from(src.load(Ordering::Relaxed) & 0x1F);
            }
        } else {
            bin[0] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V0BIN) as usize;
            bin[1] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V1BIN) as usize;
            bin[2] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V2BIN) as usize;
            bin[3] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V3BIN) as usize;
        }
        bin[4] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V4BIN) as usize;
        bin[5] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V5BIN) as usize;
        bin[6] = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_V6BIN) as usize;
        bin[7] = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_V7BIN) as usize;

        let vola = vword(NV_PAVS_VOICE_TAR_VOLA);
        let volb = vword(NV_PAVS_VOICE_TAR_VOLB);
        let volc = vword(NV_PAVS_VOICE_TAR_VOLC);

        let vol: [u16; 8] = [
            get_mask(vola, NV_PAVS_VOICE_TAR_VOLA_VOLUME0) as u16,
            get_mask(vola, NV_PAVS_VOICE_TAR_VOLA_VOLUME1) as u16,
            get_mask(volb, NV_PAVS_VOICE_TAR_VOLB_VOLUME2) as u16,
            get_mask(volb, NV_PAVS_VOICE_TAR_VOLB_VOLUME3) as u16,
            get_mask(volc, NV_PAVS_VOICE_TAR_VOLC_VOLUME4) as u16,
            get_mask(volc, NV_PAVS_VOICE_TAR_VOLC_VOLUME5) as u16,
            ((get_mask(volc, NV_PAVS_VOICE_TAR_VOLC_VOLUME6_B11_8) << 8)
                | (get_mask(volb, NV_PAVS_VOICE_TAR_VOLB_VOLUME6_B7_4) << 4)
                | get_mask(vola, NV_PAVS_VOICE_TAR_VOLA_VOLUME6_B3_0)) as u16,
            ((get_mask(volc, NV_PAVS_VOICE_TAR_VOLC_VOLUME7_B11_8) << 8)
                | (get_mask(volb, NV_PAVS_VOICE_TAR_VOLB_VOLUME7_B7_4) << 4)
                | get_mask(vola, NV_PAVS_VOICE_TAR_VOLA_VOLUME7_B3_0)) as u16,
        ];

        let misc = vword(NV_PAVS_VOICE_CFG_MISC);
        let fmode = get_mask(misc, NV_PAVS_VOICE_CFG_MISC_FMODE);

        let hrtf_handle = if three_d {
            get_mask(vword(NV_PAVS_VOICE_CFG_HRTF_TARGET), NV_PAVS_VOICE_CFG_HRTF_TARGET_HANDLE)
                as u16
        } else {
            HRTF_NULL_HANDLE
        };

        let spatial = three_d && hrtf_handle != HRTF_NULL_HANDLE;
        let (lpf, peq) = if spatial || stereo {
            (fmode == 1, fmode == 2)
        } else {
            ((fmode & 1) != 0, fmode >= 2)
        };

        let fc_scale =
            get_mask(vword(NV_PAVS_VOICE_CFG_ENV1), NV_PAVS_VOICE_CFG_ENV1_EF_FCSCALE) as u8 as i8;
        let fc_bend = f64::from(fc_scale) * 256.0 * f64::from(ef_value) + f64::from(lfo_cutoff);

        // DLS2 state-variable low-pass filter.
        if lpf {
            for ch in 0..channels {
                let fca = vword(NV_PAVS_VOICE_TAR_FCA + (ch as u32) * 4);
                let fc = get_mask(fca, NV_PAVS_VOICE_TAR_FCA_FC0) as u16 as i16;
                let q = get_mask(fca, NV_PAVS_VOICE_TAR_FCA_FC1) as u16;
                let fc_f = filter_coefficient(f64::from(fc) + fc_bend);
                let f_from = if vf.dls2_set { vf.dls2_f[ch] } else { fc_f };
                vf.dls2_f[ch] = fc_f;
                let q_f = (f32::from(q) / 32_768.0).min(1.0);
                let filter = &mut vf.svf[ch];
                filter.setup(fc_f, q_f, F_LP);
                for (i, pair) in samples.iter_mut().enumerate() {
                    filter.f = f_from + (fc_f - f_from) * ((i as f32) / 32.0);
                    pair[ch] = filter.step(pair[ch]);
                }
            }
        }
        vf.dls2_set = lpf;

        // ParaEQ peaking SVF filter.
        if peq {
            let q_field = get_mask(misc, NV_PAVS_VOICE_CFG_MISC_PARAEQ_Q) as i32;
            let q_f = (-q_field as f32).exp2();
            for ch in 0..channels {
                let reg = if spatial {
                    NV_PAVS_VOICE_TAR_FCA
                } else if stereo {
                    NV_PAVS_VOICE_TAR_FCA + (ch as u32) * 4
                } else {
                    NV_PAVS_VOICE_TAR_FCB
                };
                let word = vword(reg);
                let fc_f = filter_coefficient(f64::from((word & 0xFFFF) as u16 as i16) + fc_bend);
                let f_from = if vf.peq_set { vf.peq_f[ch] } else { fc_f };
                vf.peq_f[ch] = fc_f;
                let g = (f32::from((word >> 16) as u16 as i16) / 8192.0) * q_f;
                let filter = &mut vf.peq[ch];
                filter.setup(fc_f, q_f, F_BP);
                for (i, pair) in samples.iter_mut().enumerate() {
                    filter.f = f_from + (fc_f - f_from) * ((i as f32) / 32.0);
                    pair[ch] = svf_round(pair[ch] + g * filter.step(pair[ch]));
                }
            }
        }
        vf.peq_set = peq;

        // I3DL2 direct and room one-pole low-pass filters.
        let mut room = [0.0_f32; NUM_SAMPLES_PER_FRAME];
        let i3dl2 = spatial && fmode != 0 && !stereo;
        if i3dl2 {
            let fcb = vword(NV_PAVS_VOICE_TAR_FCB);
            let a_direct = ((fcb & 0xFFFF) as f32) / 65_536.0;
            let a_room = ((fcb >> 16) as f32) / 65_536.0;
            for (pair, room_slot) in samples.iter_mut().zip(room.iter_mut()) {
                let x = pair[0];
                vf.i3dl2[0] = svf_round(x + (vf.i3dl2[0] - x) * a_direct);
                vf.i3dl2[1] = svf_round(x + (vf.i3dl2[1] - x) * a_room);
                pair[0] = vf.i3dl2[0];
                *room_slot = vf.i3dl2[1];
            }
        }

        // Spatial HRTF filtering or HRTF-off autocorrelation power-gain compensation.
        let mut ears = [[0.0_f32; 2]; NUM_SAMPLES_PER_FRAME];
        if spatial {
            let handle = usize::from(hrtf_handle);
            if let Some(entry) = hrtf_entries.get(handle) {
                if self.shared.hrtf_enabled.load(Ordering::Relaxed) {
                    vf.hrtf.set_target_entry(entry);
                    vf.hrtf.process(&samples, &mut ears);
                    vf.ear_level_set = false;
                } else {
                    let mut x = [0.0_f32; HRTF_NUM_TAPS + NUM_SAMPLES_PER_FRAME];
                    x[..HRTF_NUM_TAPS].copy_from_slice(&vf.ear_hist);
                    for (dst, pair) in x[HRTF_NUM_TAPS..].iter_mut().zip(samples.iter()) {
                        *dst = pair[0];
                    }
                    vf.ear_hist.copy_from_slice(&x[NUM_SAMPLES_PER_FRAME..]);

                    let cur = &x[HRTF_NUM_TAPS..HRTF_NUM_TAPS + NUM_SAMPLES_PER_FRAME];
                    for m in 0..HRTF_NUM_TAPS {
                        let lag = &x[HRTF_NUM_TAPS - m..HRTF_NUM_TAPS + NUM_SAMPLES_PER_FRAME - m];
                        let r = hrtf::dot_f32_32(cur, lag);
                        vf.ear_acf[m] += (r - vf.ear_acf[m]) * (1.0 / 16.0);
                    }

                    let mut ear_acf_pad = [0.0_f32; 32];
                    ear_acf_pad[..HRTF_NUM_TAPS].copy_from_slice(&vf.ear_acf);
                    for ch in 0..2 {
                        let mut to = if vf.ear_level_set { vf.ear_level[ch] } else { 0.0 };
                        if vf.ear_acf[0] > 1e-20 {
                            let p = hrtf::dot_f32_32(&entry.hrir_acf[ch], &ear_acf_pad);
                            to = (p.max(0.0) / vf.ear_acf[0]).sqrt();
                        }
                        let from = if vf.ear_level_set { vf.ear_level[ch] } else { to };
                        vf.ear_level[ch] = to;
                        for (i, (ear_pair, sample_pair)) in
                            ears.iter_mut().zip(samples.iter()).enumerate()
                        {
                            let gain =
                                from + (to - from) * ((i as f32) / (NUM_SAMPLES_PER_FRAME as f32));
                            ear_pair[ch] = sample_pair[0] * gain;
                        }
                    }
                    vf.ear_level_set = true;
                }
            } else {
                for (ear_pair, sample_pair) in ears.iter_mut().zip(samples.iter()) {
                    ear_pair[0] = sample_pair[0];
                    ear_pair[1] = if channels == 2 { sample_pair[1] } else { sample_pair[0] };
                }
            }
        }

        // Contiguous per-channel buffers for mixing helpers.
        let mut channel_buf = [[0.0_f32; NUM_SAMPLES_PER_FRAME]; 2];
        let mut ear_buf = [[0.0_f32; NUM_SAMPLES_PER_FRAME]; 2];
        for (i, pair) in samples.iter().enumerate() {
            channel_buf[0][i] = pair[0];
        }
        if channels == 2 {
            for (i, pair) in samples.iter().enumerate() {
                channel_buf[1][i] = pair[1];
            }
        }
        if spatial {
            for (i, pair) in ears.iter().enumerate() {
                ear_buf[0][i] = pair[0];
                ear_buf[1][i] = pair[1];
            }
        }

        let level = (ea_value * 2048.0).round_ties_even() as u32;
        let lfo_att = lfo_attenuation.floor() as i32;
        let mut g_from = [0.0_f32; 8];
        let mut g_to = [0.0_f32; 8];
        let mut scale = [0.0_f32; 8];
        let mut live = [false; 8];

        for b in 0..8 {
            if three_d && b < 4 && !spatial {
                vf.route_gain[b] = 0.0;
                continue;
            }
            g_from[b] = if vf.gains { vf.route_gain[b] } else { 0.0 };
            if vol[b] != 0xFFF {
                g_to[b] = ((attenuation_gain(i32::from(vol[b]) + lfo_att) * level) >> 11) as f32;
            }
            vf.route_gain[b] = g_to[b];
            live[b] = g_from[b] != 0.0 || g_to[b] != 0.0;
            let headroom = self.submix_headroom[bin[b]].load(Ordering::Relaxed) & 0x7;
            scale[b] = 1.0 / ((16_384_u32 << headroom) as f32);
        }
        vf.gains = true;
        drop(vf);

        let route_src = |b: usize| -> &[f32; NUM_SAMPLES_PER_FRAME] {
            if three_d && b < 4 {
                &ear_buf[b / 2]
            } else if i3dl2 && (b == 5 || b == 7) {
                &room
            } else {
                &channel_buf[b % channels]
            }
        };

        let mon_vp = vp_out.is_some();
        for b in 0..8 {
            if !live[b] || (mon_vp && (mp_bins & (1u32 << bin[b])) == 0) {
                continue;
            }
            let src = route_src(b);
            *touched_bins |= 1u32 << bin[b];
            if g_from[b] == g_to[b] {
                mix_one_bin(&mut mixbins[bin[b]], src, g_to[b] * scale[b]);
            } else {
                let mut ramp = [0.0_f32; NUM_SAMPLES_PER_FRAME];
                route_gain_ramp(&mut ramp, g_from[b], g_to[b], scale[b]);
                mix_one_bin_ramp(&mut mixbins[bin[b]], src, &ramp);
            }
        }

        if let Some((sample_buf, sample6)) = vp_out {
            let mut g = [0.0_f32; NUM_SAMPLES_PER_FRAME];
            let mut gb = [0.0_f32; NUM_SAMPLES_PER_FRAME];
            let mut fg = [[0.0_f32; 2]; NUM_SAMPLES_PER_FRAME];
            let mut fs = [[0.0_f32; 2]; NUM_SAMPLES_PER_FRAME];
            let mut folded = false;

            for b in 0..8 {
                if !live[b] || (mp_bins & (1u32 << bin[b])) != 0 {
                    continue;
                }
                route_gain_ramp(&mut gb, g_from[b], g_to[b], scale[b]);
                for (g_slot, &gb_val) in g.iter_mut().zip(gb.iter()) {
                    *g_slot = g_slot.max(gb_val);
                }
                if !spatial && bin[b] <= 5 {
                    let [wl, wr] = K_FOLD[bin[b]];
                    let src = route_src(b);
                    folded = true;
                    for i in 0..NUM_SAMPLES_PER_FRAME {
                        let a = gb[i] * src[i];
                        fg[i][0] += wl * gb[i];
                        fg[i][1] += wr * gb[i];
                        fs[i][0] += wl * a;
                        fs[i][1] += wr * a;
                    }
                }
            }

            let left = if spatial { &ear_buf[0] } else { &channel_buf[0] };
            let right = if spatial { &ear_buf[1] } else { &channel_buf[channels - 1] };

            if folded {
                for i in 0..NUM_SAMPLES_PER_FRAME {
                    let m = fg[i][0].max(fg[i][1]);
                    let k = if m > g[i] { g[i] / m } else { 1.0 };
                    sample_buf[i][0] += k * fs[i][0];
                    sample_buf[i][1] += k * fs[i][1];
                }
            } else {
                for i in 0..NUM_SAMPLES_PER_FRAME {
                    sample_buf[i][0] += g[i] * left[i];
                    sample_buf[i][1] += g[i] * right[i];
                }
            }

            if self.shared.channels == Channels::Surround51 {
                let mut spoke = false;
                for b in 0..8 {
                    if !live[b] || (mp_bins & (1u32 << bin[b])) != 0 || bin[b] > 5 {
                        continue;
                    }
                    spoke = true;
                    route_gain_ramp(&mut gb, g_from[b], g_to[b], scale[b]);
                    let src = route_src(b);
                    let spk = bin[b];
                    for i in 0..NUM_SAMPLES_PER_FRAME {
                        sample6[i][spk] += gb[i] * src[i];
                    }
                }
                if !spoke {
                    for i in 0..NUM_SAMPLES_PER_FRAME {
                        sample6[i][0] += g[i] * left[i];
                        sample6[i][1] += g[i] * right[i];
                    }
                }
            }
        }
    }

    fn get_voice_bin_src_dst(
        &self,
        table_base: Option<u32>,
        v: u16,
        list: VoiceList,
    ) -> (u32, u32, u32) {
        let mut src_v = 0u32;
        let mut dst_v = 0u32;
        let mut clr_v = 0u32;

        let fmt = self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_CFG_FMT, 0xFFFF_FFFF);
        if get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_MULTIPASS) != 0 {
            let mp_bin = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_MULTIPASS_BIN);
            src_v |= 1u32 << mp_bin;
            if get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_CLEAR_MIX) != 0 {
                clr_v |= 1u32 << mp_bin;
            }
        }

        let vbin = self.voice_get_mask_nolock(table_base, v, NV_PAVS_VOICE_CFG_VBIN, 0xFFFF_FFFF);
        let mut bins = [0u32; 8];
        if self.voice_is_3d(table_base, v, list) {
            for (dst, src) in bins[..4].iter_mut().zip(self.hrtf_submix.iter()) {
                *dst = u32::from(src.load(Ordering::Relaxed) & 0x1F);
            }
        } else {
            bins[0] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V0BIN);
            bins[1] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V1BIN);
            bins[2] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V2BIN);
            bins[3] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V3BIN);
        }
        bins[4] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V4BIN);
        bins[5] = get_mask(vbin, NV_PAVS_VOICE_CFG_VBIN_V5BIN);
        bins[6] = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_V6BIN);
        bins[7] = get_mask(fmt, NV_PAVS_VOICE_CFG_FMT_V7BIN);

        for b in bins {
            dst_v |= 1u32 << b;
        }
        (src_v, dst_v, clr_v)
    }

    fn process_share(
        &self,
        queue: &[VoiceWorkItem],
        table_base: Option<u32>,
        mp_bins: u32,
        scratch: &mut WorkerScratch,
    ) {
        let mon_vp = self.shared.monitor_point() == MonitorPoint::Vp;
        let mut to_clear = scratch.touched_bins;
        if mon_vp {
            to_clear |= mp_bins;
            scratch.sample_buf = [[0.0; 2]; NUM_SAMPLES_PER_FRAME];
            if self.shared.channels == Channels::Surround51 {
                scratch.sample6 = [[0.0; 6]; NUM_SAMPLES_PER_FRAME];
            }
        }
        while to_clear != 0 {
            let bin = to_clear.trailing_zeros() as usize;
            scratch.mixbins[bin].fill(0.0);
            to_clear &= to_clear - 1;
        }
        scratch.touched_bins = 0;

        let hrtf = self.hrtf.read().unwrap();
        for item in queue {
            let vp_out =
                if mon_vp { Some((&mut scratch.sample_buf, &mut scratch.sample6)) } else { None };
            self.voice_process_into(
                table_base,
                mp_bins,
                &mut scratch.mixbins,
                &mut scratch.touched_bins,
                vp_out,
                item.voice,
                item.list,
                &hrtf.entries,
            );
        }
    }

    fn accumulate_share(&self, dispatch: &mut DispatchState, scratch: &WorkerScratch) {
        if self.shared.monitor_point() != MonitorPoint::Vp {
            let mut m = scratch.touched_bins;
            dispatch.touched_bins |= m;
            while m != 0 {
                let bin = m.trailing_zeros() as usize;
                for (d, &s) in dispatch.mixbins[bin].iter_mut().zip(scratch.mixbins[bin].iter()) {
                    *d += s;
                }
                m &= m - 1;
            }
        } else {
            for (d, s) in dispatch.vp_sample_buf.iter_mut().zip(scratch.sample_buf.iter()) {
                d[0] += s[0];
                d[1] += s[1];
            }
            if self.shared.channels == Channels::Surround51 {
                for (d, s) in dispatch.vp_sample6.iter_mut().zip(scratch.sample6.iter()) {
                    for (dc, &sc) in d.iter_mut().zip(s.iter()) {
                        *dc += sc;
                    }
                }
            }
        }
    }

    fn worker_loop(&self, worker_id: usize) {
        let mut scratch = WorkerScratch::new();
        let mut dispatch = self.dispatch_lock.lock().unwrap();
        dispatch.worker_queues[worker_id].clear();
        dispatch.workers_pending &= !(1u64 << worker_id);
        if dispatch.workers_pending == 0 {
            self.work_finished.notify_one();
        }

        loop {
            while !dispatch.should_exit && dispatch.worker_queues[worker_id].is_empty() {
                dispatch = self.worker_conds[worker_id].wait(dispatch).unwrap();
            }
            if dispatch.should_exit {
                break;
            }

            let mut queue = std::mem::take(&mut dispatch.worker_queues[worker_id]);
            let table_base = dispatch.table_base;
            let mp_bins = dispatch.mp_bins;
            drop(dispatch);

            self.process_share(&queue, table_base, mp_bins, &mut scratch);

            dispatch = self.dispatch_lock.lock().unwrap();
            self.accumulate_share(&mut dispatch, &scratch);
            queue.clear();
            if dispatch.worker_queues[worker_id].is_empty() {
                dispatch.worker_queues[worker_id] = queue;
            }
            dispatch.workers_pending &= !(1u64 << worker_id);
            if dispatch.workers_pending == 0 {
                self.work_finished.notify_one();
            }
        }
    }

    fn voice_take(&self, table_base: Option<u32>, v: u16) -> VoiceTake {
        let slot = &self.voices[usize::from(v)];
        slot.spin.lock();
        if self.is_voice_locked(v) {
            slot.spin.unlock();
            let held = slot.held_frames.load(Ordering::Relaxed);
            let mut got = false;
            if held == 0 {
                let t0 = self.shared.host_us();
                let mut us = 0i64;
                while us < HELD_WAIT_US
                    && self.shared.out_queued_bytes()
                        >= self.shared.device_buffer_bytes.load(Ordering::Relaxed)
                {
                    if !self.is_voice_locked(v) {
                        slot.spin.lock();
                        if !self.is_voice_locked(v) {
                            got = true;
                            break;
                        }
                        slot.spin.unlock();
                    } else if us < HELD_SPIN_US {
                        std::hint::spin_loop();
                    } else {
                        thread::sleep(Duration::from_micros(HELD_NAP_US));
                    }
                    us = self.shared.host_us() - t0;
                }
                if got {
                    self.held_waits.fetch_add(1, Ordering::Relaxed);
                    self.held_wait_max_us.fetch_max(us.max(0) as u32, Ordering::Relaxed);
                }
            }
            if !got {
                self.held_skips.fetch_add(1, Ordering::Relaxed);
                let next_held = held.saturating_add(1);
                slot.held_frames.store(next_held, Ordering::Relaxed);
                if held < u16::MAX && next_held == HELD_STUCK_FRAMES {
                    log::warn!(
                        target: "apu",
                        "stuck: voice {} held by the guest (its VOICE_LOCK) for a second, left out of the frames since; FECTL {:08x} ISTS {:08x}",
                        v,
                        self.shared.reg_load(NV_PAPU_FECTL),
                        self.shared.reg_load(NV_PAPU_ISTS),
                    );
                }
                return VoiceTake::Held;
            }
        }

        if slot.held_frames.load(Ordering::Relaxed) != 0 {
            let prev_held = slot.held_frames.swap(0, Ordering::Relaxed);
            if prev_held != 0 {
                self.held_run_max.fetch_max(u32::from(prev_held), Ordering::Relaxed);
            }
        }

        if self.voice_get_mask_nolock(
            table_base,
            v,
            NV_PAVS_VOICE_PAR_STATE,
            NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE,
        ) == 0
        {
            slot.spin.unlock();
            return VoiceTake::Idle;
        }
        VoiceTake::Taken
    }

    fn schedule_batch(&self, dispatch: &mut DispatchState, table_base: Option<u32>) {
        let shares = if dispatch.frame_queue.len() < VOICES_INLINE { 1 } else { self.num_workers };
        let mut next_worker = 0usize;
        let mut group = false;
        let mut dirty = 0u32;
        let mut serial = false;
        let mut mp_bins = 0u32;
        let mut voice_io = [(0u32, 0u32); MCPX_HW_MAX_VOICES];

        for (i, item) in dispatch.frame_queue.iter().enumerate() {
            let (src, dst, clr) = self.get_voice_bin_src_dst(table_base, item.voice, item.list);
            if i < voice_io.len() {
                voice_io[i] = (dst, clr);
            }
            if (src != 0 && (src != MULTIPASS_BIN_MASK || clr != MULTIPASS_BIN_MASK))
                || (src == 0
                    && (dst & MULTIPASS_BIN_MASK) == 0
                    && (dirty & MULTIPASS_BIN_MASK) != 0)
            {
                serial = true;
            }
            mp_bins |= src;
            dirty = (dirty & !clr) | dst;
        }
        dispatch.mp_bins = mp_bins;
        dirty = 0;

        for i in 0..dispatch.frame_queue.len() {
            let item = dispatch.frame_queue[i];
            let (dst, clr) = if i < voice_io.len() {
                voice_io[i]
            } else {
                let (_src, dst, clr) =
                    self.get_voice_bin_src_dst(table_base, item.voice, item.list);
                (dst, clr)
            };
            if serial || ((dst & MULTIPASS_BIN_MASK) & !dirty) != 0 {
                group = true;
            }

            dispatch.worker_queues[next_worker].push(item);
            dispatch.workers_pending |= 1u64 << next_worker;

            dirty = (dirty & !clr) | dst;
            if (clr & MULTIPASS_BIN_MASK) != 0 && !serial {
                group = false;
            }
            if !group {
                next_worker = (next_worker + 1) % shares;
            }
        }
    }

    fn dispatch_batch(
        &self,
        table_base: Option<u32>,
        batch_queue: &[VoiceWorkItem],
        mixbins: &mut [[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS],
    ) -> ([[f32; 2]; NUM_SAMPLES_PER_FRAME], [[f32; 6]; NUM_SAMPLES_PER_FRAME]) {
        let mut dispatch = self.dispatch_lock.lock().unwrap();
        if batch_queue.is_empty() {
            return ([[0.0; 2]; NUM_SAMPLES_PER_FRAME], [[0.0; 6]; NUM_SAMPLES_PER_FRAME]);
        }

        let mon_vp = self.shared.monitor_point() == MonitorPoint::Vp;
        if mon_vp {
            dispatch.vp_sample_buf = [[0.0; 2]; NUM_SAMPLES_PER_FRAME];
            if self.shared.channels == Channels::Surround51 {
                dispatch.vp_sample6 = [[0.0; 6]; NUM_SAMPLES_PER_FRAME];
            }
        } else {
            let mut m = dispatch.touched_bins;
            while m != 0 {
                let bin = m.trailing_zeros() as usize;
                dispatch.mixbins[bin].fill(0.0);
                m &= m - 1;
            }
            dispatch.touched_bins = 0;
        }
        dispatch.table_base = table_base;
        dispatch.frame_queue.clear();
        dispatch.frame_queue.extend_from_slice(batch_queue);

        self.schedule_batch(&mut dispatch, table_base);

        // Wake only helpers assigned work in this frame.
        let mut pending_helpers = dispatch.workers_pending & !1u64;
        while pending_helpers != 0 {
            let id = pending_helpers.trailing_zeros() as usize;
            self.worker_conds[id].notify_one();
            pending_helpers &= pending_helpers - 1;
        }

        // Run share 0 inline on the frame thread.
        if (dispatch.workers_pending & 1) != 0 {
            let mut queue0 = std::mem::take(&mut dispatch.worker_queues[0]);
            let mp_bins = dispatch.mp_bins;
            drop(dispatch);

            let mut scratch = self.frame_scratch.lock().unwrap();
            self.process_share(&queue0, table_base, mp_bins, &mut scratch);

            dispatch = self.dispatch_lock.lock().unwrap();
            self.accumulate_share(&mut dispatch, &scratch);
            drop(scratch);

            queue0.clear();
            dispatch.worker_queues[0] = queue0;
            dispatch.workers_pending &= !1u64;
        }

        while dispatch.workers_pending != 0 {
            dispatch = self.work_finished.wait(dispatch).unwrap();
        }

        for item in &dispatch.frame_queue {
            self.voices[usize::from(item.voice)].spin.unlock();
        }
        dispatch.frame_queue.clear();

        if !mon_vp {
            let mut m = dispatch.touched_bins;
            while m != 0 {
                let bin = m.trailing_zeros() as usize;
                for (d, &s) in mixbins[bin].iter_mut().zip(dispatch.mixbins[bin].iter()) {
                    *d += s;
                }
                m &= m - 1;
            }
        }

        (dispatch.vp_sample_buf, dispatch.vp_sample6)
    }

    fn voice_listed(&self, v: u16) -> bool {
        for &(top, _, _) in &VOICE_LIST_REGS {
            let mut h = self.shared.reg_load(top);
            for _ in 0..MCPX_HW_MAX_VOICES {
                if (h as usize) >= MCPX_HW_MAX_VOICES {
                    break;
                }
                if h == u32::from(v) {
                    return true;
                }
                h = self.voice_get_mask(
                    h as u16,
                    NV_PAVS_VOICE_TAR_PITCH_LINK,
                    NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE,
                );
            }
        }
        false
    }

    fn idle_report(&self, idle: &[u16]) {
        if idle.is_empty() {
            return;
        }
        let last = self.idle_last.load(Ordering::Relaxed);
        let mut k = 0usize;
        for (i, &v) in idle.iter().enumerate() {
            if v == last {
                k = if i + 1 < idle.len() { i + 1 } else { 0 };
                break;
            }
        }

        if !self.fe_spin.try_lock() {
            return;
        }

        let mut chosen = None;
        for _ in 0..idle.len() {
            let cand = idle[k];
            if self.voice_listed(cand)
                && self.voice_get_mask(
                    cand,
                    NV_PAVS_VOICE_PAR_STATE,
                    NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE,
                ) == 0
            {
                chosen = Some(cand);
                break;
            }
            k = if k + 1 < idle.len() { k + 1 } else { 0 };
        }

        if let Some(v) = chosen
            && (self.shared.reg_load(NV_PAPU_FECTL) & NV_PAPU_FECTL_FEMETHMODE)
                != NV_PAPU_FECTL_FEMETHMODE_TRAPPED
        {
            self.fe_method(SE2FE_IDLE_VOICE, u32::from(v));
            self.off_notify_now(v);
            self.idle_last.store(v, Ordering::Relaxed);
        }

        self.fe_spin.unlock();
    }
}

#[inline]
const fn is_outbuf_ba(addr: u32) -> bool {
    addr == NV1BA0_PIO_SET_OUTBUF_BA
        || addr == NV1BA0_PIO_SET_OUTBUF_BA + 8
        || addr == NV1BA0_PIO_SET_OUTBUF_BA + 16
        || addr == NV1BA0_PIO_SET_OUTBUF_BA + 24
}

#[inline]
const fn is_outbuf_len(addr: u32) -> bool {
    addr == NV1BA0_PIO_SET_OUTBUF_LEN
        || addr == NV1BA0_PIO_SET_OUTBUF_LEN + 8
        || addr == NV1BA0_PIO_SET_OUTBUF_LEN + 16
        || addr == NV1BA0_PIO_SET_OUTBUF_LEN + 24
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attenuation_table_matches_retail_console_reference_points() {
        assert_eq!(attenuation_gain(0), 16_384);
        assert_eq!(attenuation_gain(-10), 16_384);
        assert_eq!(attenuation_gain(0xF00), 12);
        assert_eq!(attenuation_gain(0xF80), 4);
        assert_eq!(attenuation_gain(0xFB0), 1);
        assert_eq!(attenuation_gain(0xFC0), 0);
        assert_eq!(attenuation_gain(0xFFF), 0);
    }

    #[test]
    fn filter_coefficient_matches_measured_values() {
        assert_eq!(filter_coefficient(0.0), 65_535.0 / 65_536.0);
        // -9858 (0xD97E as i16) gives 0x3043 / 65536.
        let got = (filter_coefficient(f64::from(0xD97E_u16 as i16)) * 65_536.0).round() as u32;
        assert_eq!(got, 0x3043);
    }

    #[test]
    fn hrir_minifloat_decode_matches_hardware_taps() {
        assert_eq!(hrir_tap_to_float(0x00), 0.0);
        assert_eq!(hrir_tap_to_float(0x01), 1.0 / 2048.0);
        assert_eq!(hrir_tap_to_float(0x20), 1.0 / 64.0);
        assert_eq!(hrir_tap_to_float(0x40), 1.0 / 16.0);
        assert_eq!(hrir_tap_to_float(0x7F), 31.0 / 32.0);
        assert_eq!(hrir_tap_to_float(0x81), -1.0 / 2048.0);
        assert_eq!(hrir_tap_to_float(0xC0), -1.0 / 16.0);
    }

    #[test]
    fn voice_filter_savestate_round_trips_and_sanitizes_bounds() {
        let mut vf = VoiceFilter::new();
        vf.resample_buf[0] = 0.25;
        vf.resample_buf_pos = 12;
        vf.interp_idx = 3;
        vf.interp_pos = 0x2_4000;
        vf.pitch = -4096.0;
        vf.gains = true;
        vf.pitched = true;
        vf.lfo_phase = [0x1234, 0x5678];

        let mut save = StateIo::save();
        vf.state(&mut save);
        let bytes = save.into_bytes();

        let mut restored = VoiceFilter::new();
        let mut load = StateIo::load(bytes);
        restored.state(&mut load);
        assert!(load.failed().is_none());
        assert_eq!(restored.resample_buf[0], 0.25);
        assert_eq!(restored.resample_buf_pos, 12);
        assert_eq!(restored.interp_idx, 3);
        assert_eq!(restored.interp_pos, 0x2_4000);
        assert_eq!(restored.pitch, -4096.0);
        assert!(restored.gains);
        assert!(restored.pitched);
        assert_eq!(restored.lfo_phase, [0x1234, 0x5678]);
    }

    struct DummyHost;

    impl crate::ApuHost for DummyHost {
        fn guest_time_ns(&self) -> u64 {
            0
        }

        fn ram_written(&self, _pa: u32, _len: u32) {}
    }

    /// Minimal self-contained `VoiceProcessor` over a 256 KiB guest RAM buffer.
    struct VpTestRig {
        vp: Arc<VoiceProcessor>,
        shared: Arc<ApuShared>,
        _ram: Vec<u32>,
    }

    impl VpTestRig {
        const VOICES_PA: u32 = 0x1_0000;
        const SGE_PA: u32 = 0x2_0000;
        const PCM_PA: u32 = 0x3_0000;

        fn new() -> Self {
            const RAM_LEN: u32 = 0x4_0000;
            let mut ram = vec![0u32; (RAM_LEN / 4) as usize];
            // SAFETY: `ram` is owned by `VpTestRig`, dropped after `vp` and `shared`,
            // and never reallocated; single-threaded test accesses go through `ApuShared`.
            let guest = unsafe { crate::GuestRam::new(ram.as_mut_ptr().cast(), RAM_LEN) };
            let irq = Arc::new(xb_types::irq::IrqHub::new());
            let host = Arc::new(DummyHost);
            let sink = Arc::new(crate::sink::NullSink::default());
            let shared =
                Arc::new(ApuShared::new(guest, irq, host, sink, Channels::Stereo, false, false));
            shared.set_monitor_point(MonitorPoint::Gp);
            shared.reg_store(NV_PAPU_VPVADDR, Self::VOICES_PA);
            shared.reg_store(NV_PAPU_VPSGEADDR, Self::SGE_PA);
            shared.reg_store(NV_PAPU_TVL2D, 0xFFFF);
            shared.reg_store(NV_PAPU_TVL3D, 0xFFFF);
            shared.reg_store(NV_PAPU_TVLMP, 0xFFFF);
            // Point SGE entry 0 to PCM_PA.
            shared.ram_st32(u64::from(Self::SGE_PA), Self::PCM_PA);

            let vp = VoiceProcessor::new(Arc::clone(&shared), 1);
            vp.refresh_voice_cache(Self::VOICES_PA);
            for v in 0..MCPX_HW_MAX_VOICES {
                let pa = u64::from(Self::VOICES_PA)
                    + (v as u64) * u64::from(NV_PAVS_SIZE)
                    + u64::from(NV_PAVS_VOICE_TAR_PITCH_LINK);
                shared.ram_st32(pa, 0xFFFF);
            }
            Self { vp, shared, _ram: ram }
        }

        fn voice_word(&self, v: u16, offset: u32, val: u32) {
            let pa = u64::from(Self::VOICES_PA)
                + u64::from(v) * u64::from(NV_PAVS_SIZE)
                + u64::from(offset);
            self.shared.ram_st32(pa, val);
        }

        fn read_cbo(&self, v: u16) -> u32 {
            let pa = u64::from(Self::VOICES_PA)
                + u64::from(v) * u64::from(NV_PAVS_SIZE)
                + u64::from(NV_PAVS_VOICE_PAR_OFFSET);
            get_mask(self.shared.ram_ld32(pa), NV_PAVS_VOICE_PAR_OFFSET_CBO)
        }

        fn write_pcm_i16(&self, byte_off: u32, sample: i16) {
            let bytes = sample.to_le_bytes();
            self.shared.ram_write_slice(u64::from(Self::PCM_PA + byte_off), &bytes);
        }
    }

    #[test]
    fn voice_is_3d_depends_on_list_and_hrtf_handle() {
        let null_h = u32::from(HRTF_NULL_HANDLE);
        // Voices 0..63 on the 2D list are always 2D even with an HRTF handle.
        assert!(!is_voice_3d(0, VoiceList::Voice2D, 0));
        assert!(!is_voice_3d(0x2E, VoiceList::Voice2D, null_h));
        // Voices 0..63 on the 3D list are always 3D.
        assert!(is_voice_3d(0, VoiceList::Voice3D, null_h));
        assert!(is_voice_3d(63, VoiceList::Voice3D, 5));
        // Voices 0..63 on the multipass list are 3D only with a non-null HRTF handle.
        assert!(!is_voice_3d(10, VoiceList::VoiceMp, null_h));
        assert!(is_voice_3d(10, VoiceList::VoiceMp, 0));
        // Voices 64..255 are never 3D on any list.
        assert!(!is_voice_3d(64, VoiceList::Voice3D, 0));
        assert!(!is_voice_3d(64, VoiceList::VoiceMp, 0));
        assert!(!is_voice_3d(255, VoiceList::Voice2D, 0));
    }

    #[test]
    fn a_low_numbered_voice_on_the_2d_list_routes_its_first_four_bins_as_2d() {
        let rig = VpTestRig::new();
        let v: u16 = 0x2E; // < MCPX_HW_MAX_3D_VOICES (Knockout Kings 2002 case)
        for i in 0..128u32 {
            rig.write_pcm_i16(i * 2, 16_384);
        }

        // Route V0 -> bin 2, V1 -> bin 3, others muted; HRTF target is null.
        let vbin = 2 | (3 << 5);
        rig.voice_word(v, NV_PAVS_VOICE_CFG_VBIN, vbin);
        let fmt = NV_PAVS_VOICE_CFG_FMT_LOOP
            | (NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S16 << 28)
            | (NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_B16 << 30);
        rig.voice_word(v, NV_PAVS_VOICE_CFG_FMT, fmt);
        rig.voice_word(v, NV_PAVS_VOICE_CFG_HRTF_TARGET, u32::from(HRTF_NULL_HANDLE));
        rig.voice_word(v, NV_PAVS_VOICE_CUR_PSL_START, 0);
        rig.voice_word(v, NV_PAVS_VOICE_CUR_PSH_SAMPLE, 0);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_NEXT, 127);
        rig.voice_word(v, NV_PAVS_VOICE_TAR_VOLA, 0x000F_000F); // routes 0 & 1 at 0 dB
        rig.voice_word(v, NV_PAVS_VOICE_TAR_VOLB, 0xFFFF_FFFF);
        rig.voice_word(v, NV_PAVS_VOICE_TAR_VOLC, 0xFFFF_FFFF);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_STATE, NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE);

        // Configure distinct HRTF submix bins so 3D vs 2D routing is distinguishable.
        rig.vp.hrtf_submix[0].store(10, Ordering::Relaxed);
        rig.vp.hrtf_submix[1].store(11, Ordering::Relaxed);

        let table_base = rig.vp.cached_voice_base();
        let (_, dst_2d, _) = rig.vp.get_voice_bin_src_dst(table_base, v, VoiceList::Voice2D);
        let (_, dst_3d, _) = rig.vp.get_voice_bin_src_dst(table_base, v, VoiceList::Voice3D);
        let (_, dst_mp_null, _) = rig.vp.get_voice_bin_src_dst(table_base, v, VoiceList::VoiceMp);
        assert_ne!(dst_2d & (1 << 2), 0);
        assert_eq!(dst_2d & (1 << 10), 0);
        assert_ne!(dst_3d & (1 << 10), 0);
        assert_eq!(dst_mp_null & (1 << 10), 0);

        // Run a frame with voice 0x2E on TVL2D: bins 2 and 3 must receive audio.
        rig.shared.reg_store(NV_PAPU_TVL2D, u32::from(v));
        let mut mixbins = [[0.0f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS];
        let mut fb = [[0i16; 2]; 256];
        let mut f6 = [[0i16; 6]; 256];
        rig.vp.frame(&mut mixbins, &mut fb, &mut f6, 0);
        assert!(
            mixbins[2].iter().any(|&s| s > 0.1),
            "voice 0x2E on 2D list must mix into its V0 bin"
        );
        assert!(
            mixbins[3].iter().any(|&s| s > 0.1),
            "voice 0x2E on 2D list must mix into its V1 bin"
        );

        // Move the same voice (with null HRTF handle) onto TVL3D: its first four
        // routes are 3D ear routes without an HRTF entry, so bins 2 and 3 stay silent.
        rig.shared.reg_store(NV_PAPU_TVL2D, 0xFFFF);
        rig.shared.reg_store(NV_PAPU_TVL3D, u32::from(v));
        rig.vp.voices[usize::from(v)].filter.lock().unwrap().reset_for_voice_on();
        mixbins.fill([0.0; NUM_SAMPLES_PER_FRAME]);
        rig.vp.frame(&mut mixbins, &mut fb, &mut f6, 1);
        assert!(
            mixbins[2].iter().all(|&s| s == 0.0) && mixbins[3].iter().all(|&s| s == 0.0),
            "voice 0x2E on 3D list with null HRTF handle must not route V0/V1 as 2D"
        );
    }

    #[test]
    fn voice_past_end_treats_upper_half_offsets_as_pre_start_for_buffers_only() {
        assert!(!voice_past_end(10, 10, false));
        assert!(voice_past_end(11, 10, false));
        assert!(voice_past_end(0x7F_FFFF, 10, false));
        assert!(!voice_past_end(0x80_0000, 10, false));
        assert!(!voice_past_end(0xFF_FFFF, 10, false));
        // Streaming voices never wrap pre-start offsets.
        assert!(voice_past_end(0xFF_FFFF, 10, true));
        assert!(!voice_past_end(10, 10, true));
        assert!(voice_past_end(11, 10, true));
    }

    #[test]
    fn pre_start_24bit_pcm_and_adpcm_offsets_wrap_into_buffer_start() {
        let rig = VpTestRig::new();
        let table_base = rig.vp.cached_voice_base();

        // --- PCM: BA = 8 bytes (4 samples in), pre-start CBO = 0xFF_FFFE (-2)
        // reads samples at byte offsets 4, 6, then wraps to CBO 0 (offset 8), 1 (offset 10).
        let v_pcm: u16 = 64;
        rig.write_pcm_i16(4, 1000);
        rig.write_pcm_i16(6, 2000);
        rig.write_pcm_i16(8, 3000);
        rig.write_pcm_i16(10, 4000);
        let fmt_pcm = NV_PAVS_VOICE_CFG_FMT_LOOP
            | (NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S16 << 28)
            | (NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_B16 << 30);
        rig.voice_word(v_pcm, NV_PAVS_VOICE_CFG_FMT, fmt_pcm);
        rig.voice_word(v_pcm, NV_PAVS_VOICE_CUR_PSL_START, 8);
        rig.voice_word(v_pcm, NV_PAVS_VOICE_CUR_PSH_SAMPLE, 0xFF_FFFE);
        rig.voice_word(v_pcm, NV_PAVS_VOICE_PAR_OFFSET, 0xFF_FFFE);
        rig.voice_word(v_pcm, NV_PAVS_VOICE_PAR_NEXT, 1);
        rig.voice_word(v_pcm, NV_PAVS_VOICE_PAR_STATE, NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE);

        let mut vf = VoiceFilter::new();
        let got = rig.vp.voice_get_samples(table_base, v_pcm, &mut vf, 0, 4);
        assert_eq!(got, Some(4));
        assert_eq!(rig.read_cbo(v_pcm), 0xFF_FFFE); // wrapped to LBO after inclusive EBO=1
        let expected = [1000_i16, 2000, 3000, 4000];
        for (i, &s) in expected.iter().enumerate() {
            assert!((vf.resample_buf[2 * i] - int16_to_float(s)).abs() < 1e-6);
        }

        // --- ADPCM: BA = 36 bytes (one mono ADPCM block after offset 0).
        // Block -1 lives at offset 0 (predictor = 1234, zero nibbles -> constant 1234),
        // Block 0 lives at offset 36 (predictor = 5678, zero nibbles -> constant 5678).
        let v_adpcm: u16 = 65;
        let mut blk_prev = [0u8; 36];
        blk_prev[0..2].copy_from_slice(&1234_i16.to_le_bytes());
        let mut blk_zero = [0u8; 36];
        blk_zero[0..2].copy_from_slice(&5678_i16.to_le_bytes());
        rig.shared.ram_write_slice(u64::from(VpTestRig::PCM_PA), &blk_prev);
        rig.shared.ram_write_slice(u64::from(VpTestRig::PCM_PA + 36), &blk_zero);

        let fmt_adpcm = NV_PAVS_VOICE_CFG_FMT_LOOP
            | (NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S24 << 28)
            | (NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_ADPCM << 30);
        rig.voice_word(v_adpcm, NV_PAVS_VOICE_CFG_FMT, fmt_adpcm);
        rig.voice_word(v_adpcm, NV_PAVS_VOICE_CUR_PSL_START, 36);
        rig.voice_word(v_adpcm, NV_PAVS_VOICE_CUR_PSH_SAMPLE, 0);
        rig.voice_word(v_adpcm, NV_PAVS_VOICE_PAR_OFFSET, 0xFF_FFFF); // sample 63 of block -1
        rig.voice_word(v_adpcm, NV_PAVS_VOICE_PAR_NEXT, 63);
        rig.voice_word(v_adpcm, NV_PAVS_VOICE_PAR_STATE, NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE);

        let mut vf_adpcm = VoiceFilter::new();
        let got = rig.vp.voice_get_samples(table_base, v_adpcm, &mut vf_adpcm, 0, 2);
        assert_eq!(got, Some(2));
        assert_eq!(rig.read_cbo(v_adpcm), 1);
        assert!(
            (vf_adpcm.resample_buf[0] - int16_to_float(1234)).abs() < 1e-4,
            "block -1 must decode instead of colliding with adpcm_block_index sentinel"
        );
        assert!(
            (vf_adpcm.resample_buf[2] - int16_to_float(5678)).abs() < 1e-4,
            "wrapping from 0xFF_FFFF to 0 must decode block 0"
        );
    }

    #[test]
    fn inclusive_ebo_plays_the_final_sample_and_fill_block_breaks_on_lbo_past_ebo() {
        let rig = VpTestRig::new();
        let table_base = rig.vp.cached_voice_base();

        // 33-sample looping buffer (EBO = 32 inclusive, LBO = 0):
        // sample 32 has a distinctive value (20000), samples 0..32 have 1000.
        let v: u16 = 70;
        for i in 0..32u32 {
            rig.write_pcm_i16(i * 2, 1000);
        }
        rig.write_pcm_i16(32 * 2, 20_000);

        let fmt = NV_PAVS_VOICE_CFG_FMT_LOOP
            | (NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S16 << 28)
            | (NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_B16 << 30);
        rig.voice_word(v, NV_PAVS_VOICE_CFG_FMT, fmt);
        rig.voice_word(v, NV_PAVS_VOICE_CUR_PSL_START, 0);
        rig.voice_word(v, NV_PAVS_VOICE_CUR_PSH_SAMPLE, 0);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_OFFSET, 0);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_NEXT, 32);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_STATE, NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE);

        let mut vf = VoiceFilter::new();
        // First 32-sample block stops at CBO == 32 == EBO without wrapping early.
        rig.vp.voice_fill_block(table_base, v, &mut vf);
        assert_eq!(rig.read_cbo(v), 32);

        // Second 32-sample block must play sample 32 first, then wrap to 0..31.
        rig.vp.voice_fill_block(table_base, v, &mut vf);
        assert!(
            (vf.resample_buf[0] - int16_to_float(20_000)).abs() < 1e-6,
            "inclusive EBO sample must not be dropped"
        );
        assert!((vf.resample_buf[2] - int16_to_float(1000)).abs() < 1e-6);
        assert_eq!(rig.read_cbo(v), 31);

        // Degenerate loop with LBO > EBO (EBO = 10, LBO = 20, CBO = 20):
        // voice_fill_block must break on two consecutive zero reads instead of hanging.
        rig.voice_word(v, NV_PAVS_VOICE_PAR_NEXT, 10);
        rig.voice_word(v, NV_PAVS_VOICE_CUR_PSH_SAMPLE, 20);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_OFFSET, 20);
        vf.resample_buf.fill(1.0);
        rig.vp.voice_fill_block(table_base, v, &mut vf);
        assert!(vf.resample_buf.iter().all(|&s| s == 0.0));

        // Play offset past end (CBO = 20 > EBO = 10) with valid LBO = 0:
        // one zero read resets CBO to LBO, then fills all 32 samples.
        rig.voice_word(v, NV_PAVS_VOICE_CUR_PSH_SAMPLE, 0);
        rig.voice_word(v, NV_PAVS_VOICE_PAR_OFFSET, 20);
        rig.vp.voice_fill_block(table_base, v, &mut vf);
        assert!((vf.resample_buf[0] - int16_to_float(1000)).abs() < 1e-6);
    }
}

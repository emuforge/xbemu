//! Push-buffer decoder savestate records and serialization.
//!
//! Captures the fixed-width state of the push-buffer mode decoder
//! ([`PbSavedState`]), the Kelvin drawing front end ([`PbdSavedState`]), and
//! the Kelvin register shadow ([`KvSavedState`]) into [`FullPbState`], and
//! serializes them through [`xb_types::state::StateIo`] under section tag
//! [`PBD_STATE_TAG`] (`b"PBD "`) at version [`PBD_STATE_VERSION`] (`2`).

use xb_types::state::{StateIo, Stateful};

use crate::pb::kelvin::KvSavedState;

/// Four-byte savestate section tag for the push-buffer decoder.
pub const PBD_STATE_TAG: [u8; 4] = *b"PBD ";

/// Current savestate format version for [`PBD_STATE_TAG`].
pub const PBD_STATE_VERSION: u32 = 2;

/// Number of NV2A channel subchannels (`0..8`).
pub const PB_SUBCHANNELS: usize = 8;

/// Number of 32-bit 2D class registers tracked per subchannel (`0x000..0x400`).
pub const PB_2D_REGS: usize = 0x400 / 4;

/// Number of 32-bit Kelvin method registers shadowed by the draw decoder.
pub const PBD_REGS: usize = 0x800;

/// Number of 4-word NV2A vertex program instruction slots.
pub const PBD_PMEM_SLOTS: usize = 136;

/// Number of 4-word NV2A vertex program constant slots.
pub const PBD_CONST_SLOTS: usize = 192;

/// Number of immediate vertex attribute registers (`0..16`).
pub const PBD_CUR_ATTRS: usize = 16;

/// Saved state of the push-buffer stream decoder, subchannel bindings,
/// synchronization waits, 2D register shadows, and pending display/overlay/gamma
/// requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PbSavedState {
    /// Physical base address of the push-buffer DMA object.
    pub dma_base: u32,
    /// Inclusive byte limit of the push-buffer DMA object.
    pub dma_limit: u32,
    /// Current `DMA_GET` offset within the push-buffer DMA object.
    pub get: u32,
    /// Whether a single-level subroutine call is currently active.
    pub sub_active: bool,
    /// Saved return `DMA_GET` offset for the active subroutine call.
    pub sub_return: u32,
    /// Current packet method byte offset.
    pub method: u32,
    /// Remaining data words in the current packet.
    pub left: u32,
    /// Total data words declared by the current packet header.
    pub count: u32,
    /// Active packet subchannel index (`0..8`).
    pub subch: u8,
    /// Whether the active packet is non-increasing.
    pub noninc: bool,
    /// Sticky pusher error code (`0` = none, `1..=6` = [`crate::pb::PbError`]).
    pub error: i32,
    /// `DMA_GET` offset where `error` occurred.
    pub error_get: u32,
    /// Raw command word that caused `error`.
    pub error_word: u32,
    /// Whether the pusher is currently synced to the channel's DMA object and `GET`.
    pub synced: bool,
    /// PRAMIN offset of the synced push-buffer DMA instance.
    pub inst: u32,
    /// Last `DMA_GET` value published back to the host register model.
    pub last_get: u32,
    /// Last `DMA_SUBROUTINE` value published back to the host register model.
    pub last_sub: u32,
    /// Pending guest write to `DMA_SUBROUTINE`.
    pub sub_mail: u32,
    /// Whether `sub_mail` has not yet been consumed by the decoder.
    pub sub_req: bool,
    /// Count of guest `DMA_SUBROUTINE` writes consumed.
    pub sub_writes: u64,
    /// Bound object PRAMIN instance offsets per subchannel.
    pub obj_inst: [u32; PB_SUBCHANNELS],
    /// Bound NV2A class IDs per subchannel.
    pub obj_class: [u8; PB_SUBCHANNELS],
    /// PRAMIN instance offset of Kelvin's semaphore DMA object.
    pub sem_inst: u32,
    /// Byte offset set by `NV097_SET_SEMAPHORE_OFFSET`.
    pub sem_offset: u32,
    /// PRAMIN instance offset of Kelvin's visibility-report DMA object.
    pub report_inst: u32,
    /// Whether the decoder is stalled at `NV097_FLIP_STALL`.
    pub flip_wait: bool,
    /// Whether the decoder is stalled waiting for a PGRAPH trap ISR.
    pub trap_wait: bool,
    /// Shadowed 2D class method registers (`0x000..0x400`) per subchannel.
    pub sub_r: Box<[[u32; PB_2D_REGS]; PB_SUBCHANNELS]>,
    /// Shadowed `NV_CLASS_SURFACES2D` (`0x62`) registers.
    pub s2d: Box<[u32; PB_2D_REGS]>,
    /// Last physical address written to `NV_PCRTC_START`.
    pub disp_pa: u32,
    /// Whether a display-start update is pending for the decode thread.
    pub disp_req: bool,
    /// Whether the pending display-start write belongs to a D3D flip.
    pub disp_flip: bool,
    /// Whether a video overlay update is pending.
    pub overlay_req: bool,
    /// Whether the video overlay is enabled.
    pub overlay_show: bool,
    /// Last programmed 3x256 DAC gamma ramp (R, G, B planes).
    pub gamma: Box<[[u8; 256]; 3]>,
    /// Whether a gamma ramp update is pending.
    pub gamma_req: bool,
    /// Whether a gamma ramp has been programmed at least once.
    pub gamma_set: bool,
}

impl Default for PbSavedState {
    fn default() -> Self {
        Self {
            dma_base: 0,
            dma_limit: 0,
            get: 0,
            sub_active: false,
            sub_return: 0,
            method: 0,
            left: 0,
            count: 0,
            subch: 0,
            noninc: false,
            error: 0,
            error_get: 0,
            error_word: 0,
            synced: false,
            inst: 0,
            last_get: 0,
            last_sub: 0,
            sub_mail: 0,
            sub_req: false,
            sub_writes: 0,
            obj_inst: [0; PB_SUBCHANNELS],
            obj_class: [0; PB_SUBCHANNELS],
            sem_inst: 0,
            sem_offset: 0,
            report_inst: 0,
            flip_wait: false,
            trap_wait: false,
            sub_r: Box::new([[0; PB_2D_REGS]; PB_SUBCHANNELS]),
            s2d: Box::new([0; PB_2D_REGS]),
            disp_pa: 0,
            disp_req: false,
            disp_flip: false,
            overlay_req: false,
            overlay_show: false,
            gamma: Box::new([[0; 256]; 3]),
            gamma_req: false,
            gamma_set: false,
        }
    }
}

impl Stateful for PbSavedState {
    fn state(&mut self, io: &mut StateIo) {
        self.dma_base.state(io);
        self.dma_limit.state(io);
        self.get.state(io);
        self.sub_active.state(io);
        self.sub_return.state(io);
        self.method.state(io);
        self.left.state(io);
        self.count.state(io);
        self.subch.state(io);
        self.noninc.state(io);
        self.error.state(io);
        self.error_get.state(io);
        self.error_word.state(io);
        self.synced.state(io);
        self.inst.state(io);
        self.last_get.state(io);
        self.last_sub.state(io);
        self.sub_mail.state(io);
        self.sub_req.state(io);
        self.sub_writes.state(io);
        self.obj_inst.state(io);
        self.obj_class.state(io);
        self.sem_inst.state(io);
        self.sem_offset.state(io);
        self.report_inst.state(io);
        self.flip_wait.state(io);
        self.trap_wait.state(io);
        self.sub_r.state(io);
        self.s2d.state(io);
        self.disp_pa.state(io);
        self.disp_req.state(io);
        self.disp_flip.state(io);
        self.overlay_req.state(io);
        self.overlay_show.state(io);
        self.gamma.state(io);
        self.gamma_req.state(io);
        self.gamma_set.state(io);
    }
}

/// Saved state of the Kelvin drawing front end, transform unit, and in-progress
/// primitive assembly buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct PbdSavedState {
    /// Raw Kelvin method registers (`0x0000..=0x1FFC`).
    pub r: Box<[u32; PBD_REGS]>,
    /// Loaded vertex program instruction memory (136 slots x 4 words).
    pub pmem: [[u32; 4]; PBD_PMEM_SLOTS],
    /// Current vertex program load cursor.
    pub pload: u32,
    /// Current vertex constant load cursor.
    pub cload: u32,
    /// Loaded vertex program constant memory (192 slots x 4 words).
    pub consts: [[u32; 4]; PBD_CONST_SLOTS],
    /// Current persistent vertex attribute values (`0..16`).
    pub cur: [[f32; 4]; PBD_CUR_ATTRS],
    /// Whether a `SET_BEGIN_END` draw is currently open.
    pub in_draw: bool,
    /// Primitive topology of the open draw.
    pub prim: u32,
    /// Whether a Z-pass visibility test is currently open.
    pub vis_open: bool,
    /// Cumulative surface clears decoded.
    pub clears: u64,
    /// Cumulative frame swaps decoded.
    pub swaps: u64,
    /// Cumulative draws decoded.
    pub draws: u64,
    /// Display width (`0` if not yet established; section version 2+).
    pub disp_w: u32,
    /// Display height (`0` if not yet established; section version 2+).
    pub disp_h: u32,
    /// Whether display dimensions came from an explicit video mode (version 2+).
    pub disp_moded: bool,
    /// In-progress immediate-mode vertex buffer (`nimm * 16 * 4` floats).
    pub imm: Vec<f32>,
    /// In-progress inline vertex array words.
    pub inl: Vec<u32>,
    /// In-progress index words.
    pub idx: Vec<u32>,
}

impl Default for PbdSavedState {
    fn default() -> Self {
        Self {
            r: Box::new([0; PBD_REGS]),
            pmem: [[0; 4]; PBD_PMEM_SLOTS],
            pload: 0,
            cload: 0,
            consts: [[0; 4]; PBD_CONST_SLOTS],
            cur: [[0.0; 4]; PBD_CUR_ATTRS],
            in_draw: false,
            prim: 0,
            vis_open: false,
            clears: 0,
            swaps: 0,
            draws: 0,
            disp_w: 0,
            disp_h: 0,
            disp_moded: false,
            imm: Vec::new(),
            inl: Vec::new(),
            idx: Vec::new(),
        }
    }
}

impl PbdSavedState {
    /// Serializes or deserializes all fields for savestate section `version`.
    pub fn state_versioned(&mut self, io: &mut StateIo, version: u32) {
        self.r.state(io);
        self.pmem.state(io);
        self.pload.state(io);
        self.cload.state(io);
        self.consts.state(io);
        self.cur.state(io);
        self.in_draw.state(io);
        self.prim.state(io);
        self.vis_open.state(io);
        self.clears.state(io);
        self.swaps.state(io);
        self.draws.state(io);
        if version >= 2 {
            self.disp_w.state(io);
            self.disp_h.state(io);
            self.disp_moded.state(io);
        } else if io.loading() {
            self.disp_w = 0;
            self.disp_h = 0;
            self.disp_moded = false;
        }
        self.imm.state(io);
        self.inl.state(io);
        self.idx.state(io);
    }
}

impl Stateful for PbdSavedState {
    fn state(&mut self, io: &mut StateIo) {
        self.state_versioned(io, PBD_STATE_VERSION);
    }
}

/// Complete push-buffer decoder savestate bundle (`PBD ` section version 2).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FullPbState {
    /// Whether push-buffer mode was active when the state was taken.
    pub active: bool,
    /// Push-buffer stream decoder, subchannel, 2D, and wait state.
    pub pb: PbSavedState,
    /// Kelvin draw-front-end and transform-unit state.
    pub pbd: PbdSavedState,
    /// Kelvin register shadow and written-register bitmap.
    pub kv: KvSavedState,
}

fn kv_state(kv: &mut KvSavedState, io: &mut StateIo) {
    kv.r.state(io);
    kv.w.state(io);
}

impl FullPbState {
    /// Saves or loads the `PBD ` savestate section (version [`PBD_STATE_VERSION`])
    /// through `io`.
    pub fn state(&mut self, io: &mut StateIo) {
        io.section(PBD_STATE_TAG, PBD_STATE_VERSION, |io, version| {
            self.state_body(io, version);
        });
    }

    /// Saves or loads the body of a `PBD ` section at `version` without
    /// wrapping it in an outer `io.section(...)` envelope.
    pub fn state_body(&mut self, io: &mut StateIo, version: u32) {
        if !(1..=PBD_STATE_VERSION).contains(&version) {
            io.fail(format!(
                "unsupported PBD savestate section version {version} (expected 1..={PBD_STATE_VERSION})"
            ));
            return;
        }
        self.active.state(io);
        self.pb.state(io);
        self.pbd.state_versioned(io, version);
        kv_state(&mut self.kv, io);
    }
}

impl Stateful for FullPbState {
    fn state(&mut self, io: &mut StateIo) {
        FullPbState::state(self, io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_pb_state_round_trips_through_state_io() {
        let mut orig = FullPbState { active: true, ..FullPbState::default() };
        orig.pb.dma_base = 0x0010_0000;
        orig.pb.dma_limit = 0x0007_FFFF;
        orig.pb.get = 0x0000_1234;
        orig.pb.sub_active = true;
        orig.pb.sub_return = 0x0000_0400;
        orig.pb.obj_inst[0] = 0x0001_0000;
        orig.pb.obj_class[0] = 0x97;
        orig.pb.sub_r[3][0x308 >> 2] = 0x01E0_0280;
        orig.pb.s2d[0x300 >> 2] = 0x0000_000A;
        orig.pb.gamma[1][128] = 0xAB;
        orig.pb.gamma_set = true;

        orig.pbd.r[0x100] = 0xDEAD_BEEF;
        orig.pbd.pmem[5] = [1, 2, 3, 4];
        orig.pbd.consts[42] = [0x3F80_0000, 0, 0, 0x3F80_0000];
        orig.pbd.cur[0] = [1.0, 2.0, 3.0, 4.0];
        orig.pbd.in_draw = true;
        orig.pbd.prim = 5;
        orig.pbd.vis_open = true;
        orig.pbd.clears = 11;
        orig.pbd.swaps = 22;
        orig.pbd.draws = 333;
        orig.pbd.disp_w = 640;
        orig.pbd.disp_h = 480;
        orig.pbd.disp_moded = true;
        orig.pbd.imm = vec![0.25, 0.5, 0.75, 1.0];
        orig.pbd.inl = vec![10, 20, 30];
        orig.pbd.idx = vec![0, 1, 2, 2, 1, 3];

        orig.kv.r[0x300 >> 2] = 1;
        orig.kv.w[0x300 >> 7] = 1 << ((0x300 >> 2) & 31);

        let mut save = StateIo::save();
        orig.state(&mut save);
        assert!(save.failed().is_none(), "save failed: {:?}", save.failed());
        let bytes = save.into_bytes();

        let mut loaded = FullPbState::default();
        let mut load = StateIo::load(bytes);
        loaded.state(&mut load);
        assert!(load.failed().is_none(), "load failed: {:?}", load.failed());
        assert_eq!(loaded, orig);
    }

    #[test]
    fn full_pb_state_probe_is_deterministic() {
        let mut a = StateIo::probe();
        FullPbState::default().state(&mut a);
        let mut b = StateIo::probe();
        FullPbState::default().state(&mut b);
        assert_eq!(a.shape_hash(), b.shape_hash());
        assert!(!a.shape().is_empty());
    }
}

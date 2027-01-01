//! NV2A Kelvin (class `0x97`) register shadow and draw-state translation.
//!
//! Shadows all 2048 Kelvin method registers (`0x0000..=0x1FFC`) along with a
//! written-bit bitmap, tracks a state-change generation counter ignoring
//! per-draw transforms/lights/bindings, and translates written registers into
//! the canonical render-state, texture-stage-state, and pixel-combiner block
//! of [`HleCmdState`].

use crate::hle::cmd::{HLE_TSS_STAGES, HleCmdState};
use crate::tex::{
    XFMT_A8R8G8B8, XFMT_D16, XFMT_D24S8, XFMT_F16, XFMT_F24S8, XFMT_G8B8, XFMT_L8,
    XFMT_LIN_A8R8G8B8, XFMT_LIN_D16, XFMT_LIN_D24S8, XFMT_LIN_F16, XFMT_LIN_F24S8, XFMT_LIN_G8B8,
    XFMT_LIN_L8, XFMT_LIN_R5G6B5, XFMT_LIN_X1R5G5B5, XFMT_LIN_X8R8G8B8, XFMT_R5G6B5, XFMT_X1R5G5B5,
    XFMT_X8R8G8B8,
};

/// Number of 32-bit Kelvin method registers (`0x0000..=0x1FFC`).
pub const KV_REGS: usize = 0x800;

/// Number of 32-bit bitmap words tracking written Kelvin registers.
pub const KV_WRITTEN_WORDS: usize = KV_REGS / 32;

// ---- Pixel-shader combiner render-state indices (5659 block 0..57) ----

/// Base render-state index for combiner alpha inputs (`[8]`).
pub const PS_ALPHA_IN: usize = 0;
/// Render-state index for final combiner inputs A..D.
pub const PS_FINAL_ABCD: usize = 8;
/// Render-state index for final combiner inputs E..G and flags.
pub const PS_FINAL_EFG: usize = 9;
/// Base render-state index for combiner C0 constants (`[8]`).
pub const PS_C0: usize = 10;
/// Base render-state index for combiner C1 constants (`[8]`).
pub const PS_C1: usize = 18;
/// Base render-state index for combiner alpha outputs (`[8]`).
pub const PS_ALPHA_OUT: usize = 26;
/// Base render-state index for combiner RGB inputs (`[8]`).
pub const PS_RGB_IN: usize = 34;
/// Render-state index for texture shader compare mode.
pub const PS_COMPARE: usize = 42;
/// Render-state index for final combiner C0 constant.
pub const PS_FINAL_C0: usize = 43;
/// Render-state index for final combiner C1 constant.
pub const PS_FINAL_C1: usize = 44;
/// Base render-state index for combiner RGB outputs (`[8]`).
pub const PS_RGB_OUT: usize = 45;
/// Render-state index for combiner stage count and flags.
pub const PS_COUNT: usize = 53;
/// Render-state index for texture shader addressing modes.
pub const PS_TEXMODES: usize = 54;
/// Render-state index for texture shader dot-product mapping.
pub const PS_DOTMAP: usize = 55;
/// Render-state index for texture shader input stage selection.
pub const PS_INPUTTEX: usize = 56;

// ---- Canonical 5659 render-state indices ----

/// Depth comparison function (`D3DRS_ZFUNC`).
pub const RS_ZFUNC: usize = 57;
/// Alpha test comparison function (`D3DRS_ALPHAFUNC`).
pub const RS_ALPHAFUNC: usize = 58;
/// Alpha blending enable (`D3DRS_ALPHABLENDENABLE`).
pub const RS_ALPHABLENDENABLE: usize = 59;
/// Alpha test enable (`D3DRS_ALPHATESTENABLE`).
pub const RS_ALPHATESTENABLE: usize = 60;
/// Alpha test reference value (`D3DRS_ALPHAREF`).
pub const RS_ALPHAREF: usize = 61;
/// Source blend factor (`D3DRS_SRCBLEND`).
pub const RS_SRCBLEND: usize = 62;
/// Destination blend factor (`D3DRS_DESTBLEND`).
pub const RS_DESTBLEND: usize = 63;
/// Depth write enable (`D3DRS_ZWRITEENABLE`).
pub const RS_ZWRITEENABLE: usize = 64;
/// Dithering enable (`D3DRS_DITHERENABLE`).
pub const RS_DITHERENABLE: usize = 65;
/// Shading mode (`D3DRS_SHADEMODE`).
pub const RS_SHADEMODE: usize = 66;
/// Colour channel write mask (`D3DRS_COLORWRITEENABLE`).
pub const RS_COLORWRITEENABLE: usize = 67;
/// Stencil depth-fail operation (`D3DRS_STENCILZFAIL`).
pub const RS_STENCILZFAIL: usize = 68;
/// Stencil pass operation (`D3DRS_STENCILPASS`).
pub const RS_STENCILPASS: usize = 69;
/// Stencil comparison function (`D3DRS_STENCILFUNC`).
pub const RS_STENCILFUNC: usize = 70;
/// Stencil reference value (`D3DRS_STENCILREF`).
pub const RS_STENCILREF: usize = 71;
/// Stencil read mask (`D3DRS_STENCILMASK`).
pub const RS_STENCILMASK: usize = 72;
/// Stencil write mask (`D3DRS_STENCILWRITEMASK`).
pub const RS_STENCILWRITEMASK: usize = 73;
/// Blend equation (`D3DRS_BLENDOP`).
pub const RS_BLENDOP: usize = 74;
/// Constant blend colour (`D3DRS_BLENDCOLOR`).
pub const RS_BLENDCOLOR: usize = 75;
/// Depth slope-scale bias (`D3DRS_POLYGONOFFSETZSLOPESCALE`).
pub const RS_ZSLOPESCALE: usize = 77;
/// Constant depth bias (`D3DRS_POLYGONOFFSETZOFFSET`).
pub const RS_ZOFFSET: usize = 78;
/// Point polygon offset enable (`D3DRS_POINTOFFSETENABLE`).
pub const RS_POINTOFFSETENABLE: usize = 79;
/// Wireframe polygon offset enable (`D3DRS_WIREFRAMEOFFSETENABLE`).
pub const RS_WIREFRAMEOFFSETENABLE: usize = 80;
/// Solid polygon offset enable (`D3DRS_SOLIDOFFSETENABLE`).
pub const RS_SOLIDOFFSETENABLE: usize = 81;
/// Fog enable (`D3DRS_FOGENABLE`).
pub const RS_FOGENABLE: usize = 92;
/// Fog table mode (`D3DRS_FOGTABLEMODE`, bit 8 set for `_ABS` variants).
pub const RS_FOGTABLEMODE: usize = 93;
/// Linear fog start (`D3DRS_FOGSTART`, `f32` bits).
pub const RS_FOGSTART: usize = 94;
/// Linear fog end (`D3DRS_FOGEND`, `f32` bits).
pub const RS_FOGEND: usize = 95;
/// Exponential fog density (`D3DRS_FOGDENSITY`, `f32` bits).
pub const RS_FOGDENSITY: usize = 96;
/// Specular colour enable (`D3DRS_SPECULARENABLE`).
pub const RS_SPECULARENABLE: usize = 103;
/// Point sprite enable (`D3DRS_POINTSPRITEENABLE`).
pub const RS_POINTSPRITEENABLE: usize = 118;
/// Fog colour in `D3DCOLOR` `A8R8G8B8` format (`D3DRS_FOGCOLOR`).
pub const RS_FOGCOLOR: usize = 138;
/// Two-sided lighting enable (`SET_LIGHT_TWO_SIDE_ENABLE`, `0x17C4`).
pub const RS_TWOSIDEDLIGHTING: usize = 141;
/// Depth enable (`0` off, `1` Z-buffer, `2` W-buffer; `D3DRS_ZENABLE`).
pub const RS_ZENABLE: usize = 143;
/// Stencil enable (`D3DRS_STENCILENABLE`).
pub const RS_STENCILENABLE: usize = 144;
/// Stencil fail operation (`D3DRS_STENCILFAIL`).
pub const RS_STENCILFAIL: usize = 145;
/// Front-face winding (`D3DRS_FRONTFACE`).
pub const RS_FRONTFACE: usize = 146;
/// Culled face winding (`D3DRS_CULLMODE`).
pub const RS_CULLMODE: usize = 147;
/// Shadow-map comparison function (`D3DRS_SHADOWFUNC`).
pub const RS_SHADOWFUNC: usize = 156;
/// NV2A front-face polygon fill mode (`SET_FRONT_POLYGON_MODE`).
pub const RS_NV_FRONTMODE: usize = 160;
/// NV2A back-face polygon fill mode (`SET_BACK_POLYGON_MODE`).
pub const RS_NV_BACKMODE: usize = 161;
/// NV2A line width (`SET_LINE_WIDTH`).
pub const RS_NV_LINEWIDTH: usize = 162;
/// NV2A YCbCr colour-space conversion (`SET_CONTROL0` bits 31:28, bit 4 active,
/// bits 0..=3 per-stage YUY2/UYVY flag).
pub const RS_NV_YUV: usize = 163;
/// NV2A hardware logic op (`SET_LOGIC_OP` GL enum `0x1500..=0x150F`, `0` = off).
pub const RS_NV_LOGICOP: usize = 164;

// ---- Canonical texture-stage-state indices ----

/// U texture addressing mode.
pub const TSS_ADDRESSU: usize = 0;
/// V texture addressing mode.
pub const TSS_ADDRESSV: usize = 1;
/// W texture addressing mode.
pub const TSS_ADDRESSW: usize = 2;
/// Magnification filter.
pub const TSS_MAGFILTER: usize = 3;
/// Minification filter (with convolution kernel packed in bits `6:4`).
pub const TSS_MINFILTER: usize = 4;
/// Mipmap filter.
pub const TSS_MIPFILTER: usize = 5;
/// Mipmap LOD bias (`f32` bits).
pub const TSS_MIPMAPLODBIAS: usize = 6;
/// Minimum LOD clamp / max mipmap level.
pub const TSS_MAXMIPLEVEL: usize = 7;
/// Maximum anisotropy (`1`, `2`, `4`, or `8`).
pub const TSS_MAXANISOTROPY: usize = 8;
/// Colour-key operation (`0..=3`).
pub const TSS_COLORKEYOP: usize = 9;
/// Signed channel bits (`SET_TEXTURE_FILTER` bits `31:28`).
pub const TSS_COLORSIGN: usize = 10;
/// Alpha-kill enable bit.
pub const TSS_ALPHAKILL: usize = 11;
/// Base index of bump-environment matrix (`00, 01, 10, 11`), luma scale, and
/// luma offset (`22..=27`).
pub const TSS_BUMPENVMAT00: usize = 22;
/// Texture border colour.
pub const TSS_BORDERCOLOR: usize = 29;
/// Texture colour-key reference colour.
pub const TSS_COLORKEYCOLOR: usize = 30;
/// NV2A cylinder wrap flags from `SET_TEXTURE_ADDRESS` (bit 0 U, 1 V, 2 P, 3 Q).
pub const TSS_NV_CYLWRAP: usize = 31;

/// Returns an [`HleCmdState`] initialized to NV2A / Xbox D3D8 hardware
/// defaults before any Kelvin state method is written.
#[must_use]
pub fn default_nv2a_state() -> HleCmdState {
    let mut st = HleCmdState::default();
    st.rs[RS_ZFUNC] = 0x0203; // GL_LEQUAL
    st.rs[RS_ALPHAFUNC] = 0x0207; // GL_ALWAYS
    st.rs[RS_SRCBLEND] = 1; // GL_ONE
    st.rs[RS_DESTBLEND] = 0; // GL_ZERO
    st.rs[RS_ZWRITEENABLE] = 1;
    st.rs[RS_SHADEMODE] = 0x1D01; // GL_SMOOTH
    st.rs[RS_COLORWRITEENABLE] = 0x0101_0101; // RGBA all enabled
    st.rs[RS_STENCILZFAIL] = 0x1E00; // GL_KEEP
    st.rs[RS_STENCILPASS] = 0x1E00; // GL_KEEP
    st.rs[RS_STENCILFUNC] = 0x0207; // GL_ALWAYS
    st.rs[RS_STENCILMASK] = 0xFF;
    st.rs[RS_STENCILWRITEMASK] = 0xFF;
    st.rs[RS_BLENDOP] = 0x8006; // GL_FUNC_ADD
    st.rs[RS_FOGEND] = 1.0_f32.to_bits();
    st.rs[RS_FOGDENSITY] = 1.0_f32.to_bits();
    st.rs[RS_STENCILFAIL] = 0x1E00; // GL_KEEP
    st.rs[RS_FRONTFACE] = 0x0900; // GL_CW
    st.rs[RS_NV_FRONTMODE] = 0x1B02; // GL_FILL
    st.rs[RS_NV_BACKMODE] = 0x1B02; // GL_FILL
    for tss in &mut st.tss {
        tss[TSS_ADDRESSU] = 1;
        tss[TSS_ADDRESSV] = 1;
        tss[TSS_ADDRESSW] = 1;
        tss[TSS_MAGFILTER] = 1;
        tss[TSS_MINFILTER] = 1;
        tss[TSS_MAXANISOTROPY] = 1;
    }
    st
}

const fn is_state_method(m: u32) -> bool {
    !(m >= 0x0B00 && m < 0x0C00)
        && !(m >= 0x1500 && m < 0x1720)
        && !(m >= 0x17C8 && m <= 0x17D0)
        && !(m >= 0x17FC && m < 0x1B00)
        && !(m >= 0x1D6C && m <= 0x1D74)
        && !(m >= 0x1D8C && m <= 0x1D9C)
        && !(m >= 0x1E80 && m <= 0x1EA4)
        && m != 0x0100
        && m != 0x0110
}

const fn is_state_unread(m: u32) -> bool {
    (m >= 0x0440 && m < 0x09C0)
        || (m >= 0x09D0 && m < 0x0A60)
        || (m >= 0x0C00 && m < 0x1500)
        || (m >= 0x1720 && m < 0x17A0)
        || (m >= 0x1B00 && m < 0x1C00 && (((0x1D3u32 >> ((m >> 2) & 15)) & 1) != 0))
}

const fn build_state_read_mask() -> [u32; KV_WRITTEN_WORDS] {
    let mut mask = [0u32; KV_WRITTEN_WORDS];
    let mut i = 0usize;
    while i < KV_REGS {
        let m = (i as u32) * 4;
        if is_state_method(m) && !is_state_unread(m) {
            mask[i >> 5] |= 1u32 << (i & 31);
        }
        i += 1;
    }
    mask
}

const STATE_READ_MASK: [u32; KV_WRITTEN_WORDS] = build_state_read_mask();

const SURF_COLOR_XFMT: [[u32; 2]; 16] = [
    [0, 0],
    [XFMT_LIN_X1R5G5B5, XFMT_X1R5G5B5],
    [XFMT_LIN_X1R5G5B5, XFMT_X1R5G5B5],
    [XFMT_LIN_R5G6B5, XFMT_R5G6B5],
    [XFMT_LIN_X8R8G8B8, XFMT_X8R8G8B8],
    [XFMT_LIN_X8R8G8B8, XFMT_X8R8G8B8],
    [XFMT_LIN_A8R8G8B8, XFMT_A8R8G8B8],
    [XFMT_LIN_A8R8G8B8, XFMT_A8R8G8B8],
    [XFMT_LIN_A8R8G8B8, XFMT_A8R8G8B8],
    [XFMT_LIN_L8, XFMT_L8],
    [XFMT_LIN_G8B8, XFMT_G8B8],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
];

/// Converts an NV2A `SET_SURFACE_FORMAT` colour format field (`0..16`) and
/// swizzle flag into the corresponding Xbox `X_D3DFORMAT` code, or `0` if none.
#[inline]
#[must_use]
pub const fn color_xfmt(cf: u32, swz: bool) -> u32 {
    if cf < 16 { SURF_COLOR_XFMT[cf as usize][swz as usize] } else { 0 }
}

/// Converts NV2A depth-surface parameters (`z24` for 24-bit vs 16-bit,
/// `zfloat` for float vs fixed-point, `swz` for swizzled vs linear) into the
/// corresponding Xbox `X_D3DFORMAT` code.
#[inline]
#[must_use]
pub const fn depth_xfmt(z24: bool, zfloat: bool, swz: bool) -> u32 {
    const TABLE: [[[u32; 2]; 2]; 2] = [
        [[XFMT_LIN_D16, XFMT_D16], [XFMT_LIN_F16, XFMT_F16]],
        [[XFMT_LIN_D24S8, XFMT_D24S8], [XFMT_LIN_F24S8, XFMT_F24S8]],
    ];
    TABLE[z24 as usize][zfloat as usize][swz as usize]
}

const RS_MAP: [(u32, usize); 34] = [
    (0x0300, RS_ALPHATESTENABLE),
    (0x0304, RS_ALPHABLENDENABLE),
    (0x033C, RS_ALPHAFUNC),
    (0x0340, RS_ALPHAREF),
    (0x0344, RS_SRCBLEND),
    (0x0348, RS_DESTBLEND),
    (0x034C, RS_BLENDCOLOR),
    (0x0350, RS_BLENDOP),
    (0x0354, RS_ZFUNC),
    (0x0358, RS_COLORWRITEENABLE),
    (0x035C, RS_ZWRITEENABLE),
    (0x037C, RS_SHADEMODE),
    (0x032C, RS_STENCILENABLE),
    (0x0360, RS_STENCILWRITEMASK),
    (0x0364, RS_STENCILFUNC),
    (0x0368, RS_STENCILREF),
    (0x036C, RS_STENCILMASK),
    (0x0370, RS_STENCILFAIL),
    (0x0374, RS_STENCILZFAIL),
    (0x0378, RS_STENCILPASS),
    (0x0330, RS_POINTOFFSETENABLE),
    (0x0334, RS_WIREFRAMEOFFSETENABLE),
    (0x0338, RS_SOLIDOFFSETENABLE),
    (0x0384, RS_ZSLOPESCALE),
    (0x0388, RS_ZOFFSET),
    (0x02A4, RS_FOGENABLE),
    (0x038C, RS_NV_FRONTMODE),
    (0x0390, RS_NV_BACKMODE),
    (0x0380, RS_NV_LINEWIDTH),
    (0x03B8, RS_SPECULARENABLE),
    (0x1E6C, RS_SHADOWFUNC),
    (0x031C, RS_POINTSPRITEENABLE),
    (0x0310, RS_DITHERENABLE),
    (0x17C4, RS_TWOSIDEDLIGHTING),
];

/// Returns `true` when NV2A hardware rejects `v` for Kelvin method `m` and
/// keeps the previously stored value (Rolling sets depth func to `0`).
const fn refused(m: u32, v: u32) -> bool {
    match m {
        0x033C | 0x0354 | 0x0364 => v.wrapping_sub(0x0200) > 7,
        0x0344 | 0x0348 => !(v <= 1 || v.wrapping_sub(0x0300) <= 8 || v.wrapping_sub(0x8001) <= 3),
        0x0350 => {
            !(v.wrapping_sub(0x8006) <= 2
                || v.wrapping_sub(0x800A) <= 1
                || v.wrapping_sub(0xF005) <= 1)
        }
        0x0370 | 0x0374 | 0x0378 => {
            !(v == 0 || v == 0x150A || v.wrapping_sub(0x1E00) <= 3 || v.wrapping_sub(0x8507) <= 1)
        }
        0x037C => v.wrapping_sub(0x1D00) > 1,
        0x038C | 0x0390 => v.wrapping_sub(0x1B00) > 2,
        0x039C => v != 0x0404 && v != 0x0405 && v != 0x0408,
        0x03A0 => v.wrapping_sub(0x0900) > 1,
        0x17C0 => v.wrapping_sub(0x1500) > 15,
        _ => false,
    }
}

/// Savestate snapshot of [`KelvinShadow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSavedState {
    /// Shadowed Kelvin method register values.
    pub r: Box<[u32; KV_REGS]>,
    /// Written-register bitmask (`1` bit per register).
    pub w: [u32; KV_WRITTEN_WORDS],
}

impl Default for KvSavedState {
    fn default() -> Self {
        Self { r: Box::new([0; KV_REGS]), w: [0; KV_WRITTEN_WORDS] }
    }
}

/// Shadow of NV2A Kelvin (class `0x97`) registers for push-buffer decoding.
#[derive(Clone, Debug)]
pub struct KelvinShadow {
    r: Box<[u32; KV_REGS]>,
    w: [u32; KV_WRITTEN_WORDS],
    sgen: u32,
}

impl Default for KelvinShadow {
    fn default() -> Self {
        Self::new()
    }
}

impl KelvinShadow {
    /// Creates a zeroed Kelvin register shadow with no registers written.
    #[must_use]
    pub fn new() -> Self {
        Self { r: Box::new([0; KV_REGS]), w: [0; KV_WRITTEN_WORDS], sgen: 0 }
    }

    /// Resets all registers and written bits to zero and advances the state
    /// generation counter.
    pub fn reset(&mut self) {
        self.r.fill(0);
        self.w.fill(0);
        self.sgen = self.sgen.wrapping_add(1);
    }

    /// Records a write of `v` to Kelvin method offset `m`.
    #[inline]
    pub fn method(&mut self, m: u32, v: u32) {
        if m >= (4 * KV_REGS as u32) {
            return;
        }
        if refused(m, v) {
            log::debug!(
                target: "gpu",
                "kelvin: {m:04x} = {v:08x} refused, {:08x} kept",
                self.r[(m >> 2) as usize]
            );
            return;
        }
        let i = (m >> 2) as usize;
        let bit = 1u32 << (i & 31);
        let was_written = (self.w[i >> 5] & bit) != 0;
        if (self.r[i] != v || !was_written) && (STATE_READ_MASK[i >> 5] & bit) != 0 {
            self.sgen = self.sgen.wrapping_add(1);
        }
        self.r[i] = v;
        self.w[i >> 5] |= bit;
    }

    /// Returns the shadowed value of Kelvin method offset `m`, or `0` if out
    /// of range.
    #[inline]
    #[must_use]
    pub fn reg(&self, m: u32) -> u32 {
        let i = (m >> 2) as usize;
        if i < KV_REGS { self.r[i] } else { 0 }
    }

    /// Returns `true` if Kelvin method offset `m` has been written since reset.
    #[inline]
    #[must_use]
    pub fn written(&self, m: u32) -> bool {
        let i = (m >> 2) as usize;
        i < KV_REGS && ((self.w[i >> 5] >> (i & 31)) & 1) != 0
    }

    /// Generation counter incremented whenever a register read by
    /// [`Self::fill_state`] changes or is written for the first time.
    #[inline]
    #[must_use]
    pub const fn state_gen(&self) -> u32 {
        self.sgen
    }

    fn fill_tss(&self, t: &mut [u32; 32], stage: usize) {
        let b = 0x1B00u32 + 64 * (stage as u32);
        let addr = self.reg(b + 0x08);
        let ctl0 = self.reg(b + 0x0C);
        let filt = self.reg(b + 0x14);

        t[TSS_ADDRESSU] = addr & 0xF;
        t[TSS_ADDRESSV] = (addr >> 8) & 0xF;
        t[TSS_ADDRESSW] = (addr >> 16) & 0xF;
        t[TSS_NV_CYLWRAP] = u32::from(((addr >> 4) & 0xF) != 0)
            | (u32::from(((addr >> 12) & 0xF) != 0) << 1)
            | (u32::from(((addr >> 20) & 0xF) != 0) << 2)
            | (u32::from(((addr >> 24) & 0xF) != 0) << 3);

        const MIN_LUT: [[u32; 2]; 8] =
            [[1, 0], [1, 0], [2, 0], [1, 1], [2, 1], [1, 2], [2, 2], [2, 0]];
        let min = ((filt >> 16) & 7) as usize;
        let aniso = (ctl0 >> 4) & 3;
        let mag = (filt >> 24) & 0xF;
        t[TSS_MAGFILTER] = mag;
        t[TSS_MINFILTER] = if aniso != 0 && MIN_LUT[min][0] == 2 { 3 } else { MIN_LUT[min][0] };
        if min == 7 || mag == 4 {
            let base = if min == 7 { 7 } else { t[TSS_MINFILTER] };
            t[TSS_MINFILTER] = base | (((filt >> 13) & 7) << 4);
        }
        t[TSS_MIPFILTER] = MIN_LUT[min][1];
        t[TSS_MAXANISOTROPY] = 1u32 << aniso;

        // Signed 5.8 fixed-point LOD bias.
        let lod = ((filt << 19) as i32) >> 19;
        let bias = (lod as f32) / 256.0;
        t[TSS_MIPMAPLODBIAS] = bias.to_bits();
        t[TSS_MAXMIPLEVEL] = (ctl0 >> 26) & 0xF;
        t[TSS_COLORKEYOP] = ctl0 & 3;
        t[TSS_ALPHAKILL] = (ctl0 >> 2) & 1;
        t[TSS_COLORSIGN] = filt & 0xF000_0000;
        t[TSS_BORDERCOLOR] = self.reg(b + 0x24);
        t[TSS_COLORKEYCOLOR] = self.reg(0x0AE0 + 4 * (stage as u32));

        // NV2A order is 00, 01, 11, 10, scale, offset; canonical TSS stores 00, 01, 10, 11.
        const SLOT: [usize; 6] = [0, 1, 3, 2, 4, 5];
        for (i, &dst) in SLOT.iter().enumerate() {
            let m = b + 0x28 + 4 * (i as u32);
            if self.written(m) {
                t[TSS_BUMPENVMAT00 + dst] = self.reg(m);
            }
        }
    }

    /// Translates all written Kelvin registers into `st`, leaving fields whose
    /// registers were never written at their existing defaults.
    pub fn fill_state(&self, st: &mut HleCmdState) {
        let rs = &mut st.rs;
        for &(m, idx) in &RS_MAP {
            if self.written(m) {
                rs[idx] = self.reg(m);
            }
        }

        if self.written(0x030C) {
            rs[RS_ZENABLE] = if self.reg(0x030C) != 0 {
                if (self.reg(0x0290) & 0x10000) != 0 { 2 } else { 1 }
            } else {
                0
            };
        }

        // SET_CONTROL0 31:28 (D3DRS_YUVENABLE): pixel stages operate in YCbCr
        // and convert their final output to RGB (WWF Raw Titantron).
        let mut yuv = 0u32;
        if (self.reg(0x0290) >> 28) != 0 {
            yuv = 0x10;
            for s in 0..4u32 {
                let f = (self.reg(0x1B04 + 0x40 * s) >> 8) & 0xFF;
                if ((self.reg(0x1B0C + 0x40 * s) >> 30) & 1) != 0 && (f == 0x24 || f == 0x25) {
                    yuv |= 1u32 << s;
                }
            }
        }
        rs[RS_NV_YUV] = yuv;

        // SET_LOGIC_OP (0x17BC enable, 0x17C0 op): replaces blending (Sonic
        // Riders shadow volumes use NOOP to mask colour writes while keeping
        // depth/stencil).
        rs[RS_NV_LOGICOP] = 0;
        if self.reg(0x17BC) != 0 {
            let op = 0x1500 | (self.reg(0x17C0) & 15);
            rs[RS_ALPHABLENDENABLE] = 0;
            if op == 0x1505 {
                rs[RS_COLORWRITEENABLE] = 0;
            } else if op != 0x1503 {
                rs[RS_NV_LOGICOP] = op;
            }
        }

        if self.written(0x0308) || self.written(0x039C) || self.written(0x03A0) {
            let ff = if self.written(0x03A0) && self.reg(0x03A0) != 0 {
                self.reg(0x03A0)
            } else {
                0x900
            };
            rs[RS_FRONTFACE] = ff;
            rs[RS_CULLMODE] = if self.reg(0x0308) == 0 {
                0
            } else if self.reg(0x039C) == 0x404 {
                ff
            } else {
                ff ^ 1
            };
        }

        if self.written(0x029C) || self.written(0x09C0) || self.written(0x09C4) {
            // Default to linear (0x2601) when fog params are pushed without
            // explicitly writing the mode register (Whiplash sky).
            let m = if self.written(0x029C) { self.reg(0x029C) } else { 0x2601 };
            let mode = if m == 0x2601 || m == 0x0804 {
                3
            } else if m == 0x0801 || m == 0x0803 {
                2
            } else {
                1
            };
            let abs_bit = if (0x0802..=0x0804).contains(&m) { 0x100 } else { 0 };
            rs[RS_FOGTABLEMODE] = mode | abs_bit;
        }

        if self.written(0x09C0) || self.written(0x09C4) {
            let p0 = f32::from_bits(self.reg(0x09C0));
            let p1 = f32::from_bits(self.reg(0x09C4));
            if (rs[RS_FOGTABLEMODE] & 3) == 3 {
                let (start, end) = if p1.abs() > 1.0e-30 {
                    let en = (1.0 - p0) / p1;
                    (en + 1.0 / p1, en)
                } else {
                    let en = (p0 - 1.0) * 1.0e30;
                    (en - 1.0e30, en)
                };
                rs[RS_FOGSTART] = start.to_bits();
                rs[RS_FOGEND] = end.to_bits();
            } else {
                let scale = if (rs[RS_FOGTABLEMODE] & 3) == 2 {
                    256.0_f32.ln().sqrt()
                } else {
                    256.0_f32.ln()
                };
                let dens = -p1 * 2.0 * scale;
                rs[RS_FOGDENSITY] = dens.to_bits();
            }
        }

        if self.written(0x02A8) {
            let c = self.reg(0x02A8);
            rs[RS_FOGCOLOR] = (c & 0xFF00_FF00) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
        }

        if self.written(0x1E60) {
            for i in 0..8usize {
                let off = 4 * (i as u32);
                rs[PS_ALPHA_IN + i] = self.reg(0x0260 + off);
                rs[PS_C0 + i] = self.reg(0x0A60 + off);
                rs[PS_C1 + i] = self.reg(0x0A80 + off);
                rs[PS_ALPHA_OUT + i] = self.reg(0x0AA0 + off);
                rs[PS_RGB_IN + i] = self.reg(0x0AC0 + off);
                rs[PS_RGB_OUT + i] = self.reg(0x1E40 + off);
            }
            rs[PS_FINAL_ABCD] = self.reg(0x0288);
            rs[PS_FINAL_EFG] = self.reg(0x028C);
            rs[PS_COMPARE] = self.reg(0x17F8);
            rs[PS_FINAL_C0] = self.reg(0x1E20);
            rs[PS_FINAL_C1] = self.reg(0x1E24);
            rs[PS_COUNT] = self.reg(0x1E60);
            if self.written(0x1E70) {
                rs[PS_TEXMODES] = self.reg(0x1E70);
            }
            rs[PS_DOTMAP] = self.reg(0x1E74);
            rs[PS_INPUTTEX] = self.reg(0x1E78);
            st.psh = 1;
        }

        for (s, tss_row) in st.tss.iter_mut().enumerate().take(HLE_TSS_STAGES) {
            if self.written(0x1B0C + 64 * (s as u32)) {
                self.fill_tss(tss_row, s);
            } else if self.written(0x0AE0 + 4 * (s as u32)) {
                tss_row[TSS_COLORKEYCOLOR] = self.reg(0x0AE0 + 4 * (s as u32));
            }
        }

        if self.written(0x03B8) {
            st.spec = u32::from(self.reg(0x03B8) != 0);
        }
        if self.written(0x1D78) {
            st.zclamp = u32::from(((self.reg(0x1D78) >> 4) & 0xF) == 1);
        }
    }

    /// Captures the register shadow for a savestate.
    #[must_use]
    pub fn save_state(&self) -> KvSavedState {
        KvSavedState { r: self.r.clone(), w: self.w }
    }

    /// Restores the register shadow from a savestate and bumps the state
    /// generation.
    pub fn load_state(&mut self, saved: &KvSavedState) {
        self.r.copy_from_slice(&saved.r[..]);
        self.w = saved.w;
        // Sanitize any refused values stored by earlier savestates (Rolling).
        const DEFAULTS: [(u32, u32); 14] = [
            (0x033C, 0x0207),
            (0x0344, 1),
            (0x0348, 0),
            (0x0350, 0x8006),
            (0x0354, 0x0203),
            (0x0364, 0x0207),
            (0x0370, 0x1E00),
            (0x0374, 0x1E00),
            (0x0378, 0x1E00),
            (0x037C, 0x1D01),
            (0x038C, 0x1B02),
            (0x0390, 0x1B02),
            (0x039C, 0x0405),
            (0x03A0, 0x0900),
        ];
        for &(m, def) in &DEFAULTS {
            if self.written(m) && refused(m, self.reg(m)) {
                self.r[(m >> 2) as usize] = def;
            }
        }
        self.sgen = self.sgen.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kelvin_surface_format_tables_match_linear_and_swizzled() {
        assert_eq!(color_xfmt(3, false), XFMT_LIN_R5G6B5);
        assert_eq!(color_xfmt(3, true), XFMT_R5G6B5);
        assert_eq!(color_xfmt(8, false), XFMT_LIN_A8R8G8B8);
        assert_eq!(color_xfmt(8, true), XFMT_A8R8G8B8);
        assert_eq!(color_xfmt(15, false), 0);

        assert_eq!(depth_xfmt(true, false, true), XFMT_D24S8);
        assert_eq!(depth_xfmt(true, true, false), XFMT_LIN_F24S8);
        assert_eq!(depth_xfmt(false, false, false), XFMT_LIN_D16);
        assert_eq!(depth_xfmt(false, true, true), XFMT_F16);
    }

    #[test]
    fn kelvin_shadow_tracks_generation_and_builds_draw_state() {
        let mut kv = KelvinShadow::new();
        assert_eq!(kv.state_gen(), 0);

        // Unread matrix register does not bump sgen.
        kv.method(0x0480, 0x3F80_0000);
        assert_eq!(kv.state_gen(), 0);

        // Blend enable bumps sgen on first write, not on identical repeat.
        kv.method(0x0304, 1);
        assert_eq!(kv.state_gen(), 1);
        kv.method(0x0304, 1);
        assert_eq!(kv.state_gen(), 1);

        // Fog colour ABGR -> ARGB, W-buffering, bump-env mat order swap.
        kv.method(0x02A8, 0xAA_33_22_11);
        kv.method(0x0290, 0x10000);
        kv.method(0x030C, 1);
        kv.method(0x1B0C, 0x0000_0010); // stage 0 ctl0 (aniso=1)
        kv.method(0x1B14, 0x0002_0000); // stage 0 filter (min=2 linear)
        kv.method(0x1B28, 10); // mat 00
        kv.method(0x1B2C, 20); // mat 01
        kv.method(0x1B30, 30); // mat 11 (NV2A slot 2 -> TSS slot 3)
        kv.method(0x1B34, 40); // mat 10 (NV2A slot 3 -> TSS slot 2)
        kv.method(0x1D78, 0x10); // ZCLAMP_EN = 1

        let mut st = HleCmdState::default();
        kv.fill_state(&mut st);
        assert_eq!(st.rs[RS_ALPHABLENDENABLE], 1);
        assert_eq!(st.rs[RS_ZENABLE], 2);
        assert_eq!(st.rs[RS_FOGCOLOR], 0xAA_11_22_33);
        assert_eq!(st.tss[0][TSS_MINFILTER], 3); // aniso promoted linear -> aniso
        assert_eq!(st.tss[0][TSS_MAXANISOTROPY], 2);
        assert_eq!(st.tss[0][TSS_BUMPENVMAT00], 10);
        assert_eq!(st.tss[0][TSS_BUMPENVMAT00 + 1], 20);
        assert_eq!(st.tss[0][TSS_BUMPENVMAT00 + 2], 40);
        assert_eq!(st.tss[0][TSS_BUMPENVMAT00 + 3], 30);
        assert_eq!(st.zclamp, 1);

        // Linear fog params and combiner block + savestate round-trip.
        kv.method(0x029C, 0x2601); // GL_LINEAR
        kv.method(0x09C0, 2.0f32.to_bits());
        kv.method(0x09C4, (-0.1f32).to_bits());
        kv.method(0x1E60, 0x0001_0001); // combiner count
        kv.method(0x0288, 0x1234_5678); // final ABCD
        kv.fill_state(&mut st);
        assert_eq!(st.psh, 1);
        assert_eq!(st.rs[PS_FINAL_ABCD], 0x1234_5678);
        assert!((f32::from_bits(st.rs[RS_FOGEND]) - 10.0).abs() < 1e-4);
        assert!((f32::from_bits(st.rs[RS_FOGSTART]) - 0.0).abs() < 1e-4);

        let saved = kv.save_state();
        let mut kv2 = KelvinShadow::new();
        kv2.load_state(&saved);
        let mut st2 = HleCmdState::default();
        kv2.fill_state(&mut st2);
        assert_eq!(st2, st);
    }

    #[test]
    fn wave4a_kelvin_rejects_invalid_enums_defaults_fog_linear_and_tracks_new_state() {
        let mut kv = KelvinShadow::new();
        let mut st = HleCmdState::default();

        // Fog params written without a fog mode default to linear (D3DFOG_LINEAR = 3).
        kv.method(0x09C0, 2.0f32.to_bits());
        kv.method(0x09C4, (-0.1f32).to_bits());
        kv.fill_state(&mut st);
        assert_eq!(st.rs[RS_FOGTABLEMODE], 3);

        // Two-sided lighting, YUV enable (SET_CONTROL0 bits 31:28 + YUY2 stages 0 & 2),
        // logic op, and cylinder wrap (U in bits 7:4, V in bits 15:12).
        kv.method(0x17C4, 1); // SET_TWO_SIDE_LIGHT_EN
        kv.method(0x0290, 0x1000_0000); // SET_CONTROL0 YUV bit
        kv.method(0x1B04, 0x24 << 8); // stage 0 format = YUY2 (0x24)
        kv.method(0x1B0C, 1 << 30); // stage 0 enable
        kv.method(0x1B04 + 0x80, 0x25 << 8); // stage 2 format = UYVY (0x25)
        kv.method(0x1B0C + 0x80, 1 << 30); // stage 2 enable
        kv.method(0x17BC, 1); // SET_LOGIC_OP_ENABLE
        kv.method(0x17C0, 0x150A); // SET_LOGIC_OP (INVERT)
        kv.method(0x1B08, 0x0000_1010); // stage 0 addr: cylwrap U+V
        kv.fill_state(&mut st);
        assert_eq!(st.rs[RS_TWOSIDEDLIGHTING], 1);
        assert_eq!(st.rs[RS_NV_YUV], 0x15);
        assert_eq!(st.rs[RS_NV_LOGICOP], 0x150A);
        assert_eq!(st.tss[0][TSS_NV_CYLWRAP], 3);

        // Invalid enum values are refused and do not corrupt prior valid state.
        kv.method(0x0354, 0x0203); // valid ZFUNC = LESSEQUAL
        kv.method(0x0354, 0xDEAD_BEEF); // invalid -> refused
        kv.method(0x0344, 0x0302); // valid SRCBLEND = SRC_ALPHA
        kv.method(0x0344, 0x9999); // invalid -> refused
        kv.fill_state(&mut st);
        assert_eq!(st.rs[RS_ZFUNC], 0x0203);
        assert_eq!(st.rs[RS_SRCBLEND], 0x0302);
    }
}

//! Xbox D3D8 (XDK) resource headers, texture formats, and NV2A swizzling.
//!
//! Encodes and decodes the resource header words shared by Xbox D3D8 and the
//! NV2A texture unit (`Common`, `Format`, and `Size`), computes mipmap chain
//! layouts and subresource offsets (including texture borders and cubemap
//! alignment), expands `R6G5B5` (`L6V5U5`) and signed-channel formats, and
//! performs 2D and 3D Morton-order swizzling and unswizzling.

// ---- D3DResource.Common ----

/// Mask extracting the resource type bits from `D3DResource.Common`.
pub const COMMON_TYPE_MASK: u32 = 0x0007_0000;
/// `Common` type tag for a vertex buffer.
pub const COMMON_TYPE_VERTEXBUFFER: u32 = 0x0000_0000;
/// `Common` type tag for an index buffer.
pub const COMMON_TYPE_INDEXBUFFER: u32 = 0x0001_0000;
/// `Common` type tag for a push buffer.
pub const COMMON_TYPE_PUSHBUFFER: u32 = 0x0002_0000;
/// `Common` type tag for a color palette.
pub const COMMON_TYPE_PALETTE: u32 = 0x0003_0000;
/// `Common` type tag for a texture (2D, cube, or volume).
pub const COMMON_TYPE_TEXTURE: u32 = 0x0004_0000;
/// `Common` type tag for a standalone surface.
pub const COMMON_TYPE_SURFACE: u32 = 0x0005_0000;
/// `Common` type tag for a push-buffer fixup.
pub const COMMON_TYPE_FIXUP: u32 = 0x0006_0000;
/// Flag set on resources allocated by Direct3D.
pub const COMMON_D3DCREATED: u32 = 0x0100_0000;
/// Bit shift of the 2-bit palette size code in `Common` (`0=256`, `1=128`,
/// `2=64`, `3=32` entries).
pub const COMMON_PALETTE_SHIFT: u32 = 30;

// ---- D3DPixelContainer.Format (NV2A SET_TEXTURE_FORMAT) ----

/// DMA context A selector bit in `Format`.
pub const FMT_DMA_A: u32 = 0x0000_0001;
/// Cubemap bit in `Format`.
pub const FMT_CUBEMAP: u32 = 0x0000_0004;
/// Border source bit in `Format` (set = border color, clear = texture border).
pub const FMT_BORDER_COLOR: u32 = 0x0000_0008;
/// Bit shift of the 4-bit texture dimensionality field (`2` or `3`) in `Format`.
pub const FMT_DIM_SHIFT: u32 = 4;
/// Bit shift of the 8-bit `X_D3DFORMAT` code in `Format`.
pub const FMT_FORMAT_SHIFT: u32 = 8;
/// Bit shift of the 4-bit mipmap level count in `Format`.
pub const FMT_MIPMAP_SHIFT: u32 = 16;
/// Bit shift of the 4-bit `log2(width)` field in `Format`.
pub const FMT_USIZE_SHIFT: u32 = 20;
/// Bit shift of the 4-bit `log2(height)` field in `Format`.
pub const FMT_VSIZE_SHIFT: u32 = 24;
/// Bit shift of the 4-bit `log2(depth)` field in `Format`.
pub const FMT_PSIZE_SHIFT: u32 = 28;

/// Extracts a 4-bit field at `shift` from a `D3DPixelContainer.Format` word.
#[inline]
#[must_use]
pub const fn fmt_get(format: u32, shift: u32) -> u32 {
    (format >> shift) & 0xF
}

/// Extracts the 8-bit `X_D3DFORMAT` code from a `D3DPixelContainer.Format` word.
#[inline]
#[must_use]
pub const fn fmt_code(format: u32) -> u32 {
    (format >> FMT_FORMAT_SHIFT) & 0xFF
}

// ---- D3DPixelContainer.Size (linear textures/surfaces only) ----

/// Bit mask for `(width - 1)` in `D3DPixelContainer.Size`.
pub const SIZE_WIDTH_MASK: u32 = 0x0000_0FFF;
/// Bit shift for `(height - 1)` in `D3DPixelContainer.Size`.
pub const SIZE_HEIGHT_SHIFT: u32 = 12;
/// Bit shift for `(pitch / 64 - 1)` in `D3DPixelContainer.Size`.
pub const SIZE_PITCH_SHIFT: u32 = 24;

// ---- D3DCLEAR (NV2A CLEAR_SURFACE bits) ----

/// Clear the depth buffer.
pub const CLEAR_ZBUFFER: u32 = 0x0000_0001;
/// Clear the stencil buffer.
pub const CLEAR_STENCIL: u32 = 0x0000_0002;
/// Clear all four color channels of the render target.
pub const CLEAR_TARGET: u32 = 0x0000_00F0;

// ---- X_D3DFORMAT codes ----

/// Swizzled 8-bit luminance (`L8`).
pub const XFMT_L8: u32 = 0x00;
/// Swizzled 8-bit alpha-luminance (`AL8`).
pub const XFMT_AL8: u32 = 0x01;
/// Swizzled 16-bit `A1R5G5B5`.
pub const XFMT_A1R5G5B5: u32 = 0x02;
/// Swizzled 16-bit `X1R5G5B5`.
pub const XFMT_X1R5G5B5: u32 = 0x03;
/// Swizzled 16-bit `A4R4G4B4`.
pub const XFMT_A4R4G4B4: u32 = 0x04;
/// Swizzled 16-bit `R5G6B5`.
pub const XFMT_R5G6B5: u32 = 0x05;
/// Swizzled 32-bit `A8R8G8B8`.
pub const XFMT_A8R8G8B8: u32 = 0x06;
/// Swizzled 32-bit `X8R8G8B8`.
pub const XFMT_X8R8G8B8: u32 = 0x07;
/// Swizzled 8-bit paletted (`P8`).
pub const XFMT_P8: u32 = 0x0B;
/// Block-compressed `DXT1` (4 bits per texel).
pub const XFMT_DXT1: u32 = 0x0C;
/// Block-compressed `DXT3` (8 bits per texel).
pub const XFMT_DXT3: u32 = 0x0E;
/// Block-compressed `DXT5` (8 bits per texel).
pub const XFMT_DXT5: u32 = 0x0F;
/// Linear 16-bit `A1R5G5B5`.
pub const XFMT_LIN_A1R5G5B5: u32 = 0x10;
/// Linear 16-bit `R5G6B5`.
pub const XFMT_LIN_R5G6B5: u32 = 0x11;
/// Linear 32-bit `A8R8G8B8`.
pub const XFMT_LIN_A8R8G8B8: u32 = 0x12;
/// Linear 8-bit luminance (`L8`).
pub const XFMT_LIN_L8: u32 = 0x13;
/// Linear 16-bit `R8B8`.
pub const XFMT_LIN_R8B8: u32 = 0x16;
/// Linear 16-bit `G8B8` (`V8U8`).
pub const XFMT_LIN_G8B8: u32 = 0x17;
/// Swizzled 8-bit alpha (`A8`).
pub const XFMT_A8: u32 = 0x19;
/// Swizzled 16-bit `A8L8`.
pub const XFMT_A8L8: u32 = 0x1A;
/// Linear 8-bit alpha-luminance (`AL8`).
pub const XFMT_LIN_AL8: u32 = 0x1B;
/// Linear 16-bit `X1R5G5B5`.
pub const XFMT_LIN_X1R5G5B5: u32 = 0x1C;
/// Linear 16-bit `A4R4G4B4`.
pub const XFMT_LIN_A4R4G4B4: u32 = 0x1D;
/// Linear 32-bit `X8R8G8B8`.
pub const XFMT_LIN_X8R8G8B8: u32 = 0x1E;
/// Linear 8-bit alpha (`A8`).
pub const XFMT_LIN_A8: u32 = 0x1F;
/// Linear 16-bit `A8L8`.
pub const XFMT_LIN_A8L8: u32 = 0x20;
/// Linear 16-bit `YUY2` packed YUV.
pub const XFMT_YUY2: u32 = 0x24;
/// Linear 16-bit `UYVY` packed YUV.
pub const XFMT_UYVY: u32 = 0x25;
/// Swizzled 16-bit `R6G5B5` (`L6V5U5`).
pub const XFMT_R6G5B5: u32 = 0x27;
/// Swizzled 16-bit `G8B8` (`V8U8`).
pub const XFMT_G8B8: u32 = 0x28;
/// Swizzled 16-bit `R8B8`.
pub const XFMT_R8B8: u32 = 0x29;
/// Swizzled 32-bit fixed-point `D24S8` depth-stencil.
pub const XFMT_D24S8: u32 = 0x2A;
/// Swizzled 32-bit float `F24S8` depth-stencil.
pub const XFMT_F24S8: u32 = 0x2B;
/// Swizzled 16-bit fixed-point `D16` depth.
pub const XFMT_D16: u32 = 0x2C;
/// Swizzled 16-bit float `F16` depth.
pub const XFMT_F16: u32 = 0x2D;
/// Linear 32-bit fixed-point `D24S8` depth-stencil.
pub const XFMT_LIN_D24S8: u32 = 0x2E;
/// Linear 32-bit float `F24S8` depth-stencil.
pub const XFMT_LIN_F24S8: u32 = 0x2F;
/// Linear 16-bit fixed-point `D16` depth.
pub const XFMT_LIN_D16: u32 = 0x30;
/// Linear 16-bit float `F16` depth.
pub const XFMT_LIN_F16: u32 = 0x31;
/// Swizzled 16-bit luminance (`L16`).
pub const XFMT_L16: u32 = 0x32;
/// Swizzled 32-bit `V16U16`.
pub const XFMT_V16U16: u32 = 0x33;
/// Linear 16-bit luminance (`L16`).
pub const XFMT_LIN_L16: u32 = 0x35;
/// Linear 32-bit `V16U16`.
pub const XFMT_LIN_V16U16: u32 = 0x36;
/// Linear 16-bit `R6G5B5` (`L6V5U5`).
pub const XFMT_LIN_R6G5B5: u32 = 0x37;
/// Swizzled 16-bit `R5G5B5A1`.
pub const XFMT_R5G5B5A1: u32 = 0x38;
/// Swizzled 16-bit `R4G4B4A4`.
pub const XFMT_R4G4B4A4: u32 = 0x39;
/// Swizzled 32-bit `A8B8G8R8`.
pub const XFMT_A8B8G8R8: u32 = 0x3A;
/// Swizzled 32-bit `B8G8R8A8`.
pub const XFMT_B8G8R8A8: u32 = 0x3B;
/// Swizzled 32-bit `R8G8B8A8`.
pub const XFMT_R8G8B8A8: u32 = 0x3C;
/// Linear 16-bit `R5G5B5A1`.
pub const XFMT_LIN_R5G5B5A1: u32 = 0x3D;
/// Linear 16-bit `R4G4B4A4`.
pub const XFMT_LIN_R4G4B4A4: u32 = 0x3E;
/// Linear 32-bit `A8B8G8R8`.
pub const XFMT_LIN_A8B8G8R8: u32 = 0x3F;
/// Linear 32-bit `B8G8R8A8`.
pub const XFMT_LIN_B8G8R8A8: u32 = 0x40;
/// Linear 32-bit `R8G8B8A8`.
pub const XFMT_LIN_R8G8B8A8: u32 = 0x41;

// ---- Format descriptor flags & resource limits ----

/// Format flag: linear layout using `Size`, pitch aligned to 64 bytes.
pub const FMT_FLAG_LIN: u8 = 0x01;
/// Format flag: swizzled Morton layout with power-of-two dimensions in `Format`.
pub const FMT_FLAG_SWZ: u8 = 0x02;
/// Format flag: 4x4 block-compressed DXT format (`bpp` is bits per texel).
pub const FMT_FLAG_DXT: u8 = 0x04;
/// Format flag: depth or depth-stencil format.
pub const FMT_FLAG_DEPTH: u8 = 0x08;
/// Format flag: packed YUV format (`YUY2` or `UYVY`).
pub const FMT_FLAG_YUV: u8 = 0x10;

/// Maximum data allocation allowed for a single texture resource (128 MiB, the
/// full RAM of a debug kit).
pub const RES_BYTES_MAX: u32 = 128 << 20;

/// Required row-pitch alignment in bytes for linear textures and surfaces.
pub const LIN_PITCH_ALIGN: u32 = 64;

/// Maximum row pitch representable in `D3DPixelContainer.Size[31:24]`.
pub const LIN_PITCH_MAX: u32 = 256 * LIN_PITCH_ALIGN;

/// Row-order texel offsets within a contiguous 4x4 swizzled Morton block.
///
/// For row `y` (`0..4`) and column `x` (`0..4`), `SWIZZLE_BLOCK_4X4_LUT[y * 4 + x]`
/// gives the texel index inside the 16-texel swizzled block.
pub const SWIZZLE_BLOCK_4X4_LUT: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// Static metadata for an `X_D3DFORMAT` pixel format code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FmtInfo {
    /// Raw 8-bit `X_D3DFORMAT` code.
    pub code: u8,
    /// Bits per texel (4 or 8 for DXT formats; 8, 16, or 32 otherwise).
    pub bpp: u8,
    /// Bitmask of `FMT_FLAG_*` flags.
    pub flags: u8,
}

impl FmtInfo {
    /// Returns `true` if the format uses linear layout (`FMT_FLAG_LIN`).
    #[inline]
    #[must_use]
    pub const fn is_linear(self) -> bool {
        (self.flags & FMT_FLAG_LIN) != 0
    }

    /// Returns `true` if the format uses Morton swizzled layout (`FMT_FLAG_SWZ`).
    #[inline]
    #[must_use]
    pub const fn is_swizzled(self) -> bool {
        (self.flags & FMT_FLAG_SWZ) != 0
    }

    /// Returns `true` if the format is 4x4 block-compressed DXT (`FMT_FLAG_DXT`).
    #[inline]
    #[must_use]
    pub const fn is_dxt(self) -> bool {
        (self.flags & FMT_FLAG_DXT) != 0
    }

    /// Returns `true` if the format is a depth or depth-stencil format.
    #[inline]
    #[must_use]
    pub const fn is_depth(self) -> bool {
        (self.flags & FMT_FLAG_DEPTH) != 0
    }

    /// Returns `true` if the format is packed YUV (`YUY2` or `UYVY`).
    #[inline]
    #[must_use]
    pub const fn is_yuv(self) -> bool {
        (self.flags & FMT_FLAG_YUV) != 0
    }

    /// Computes the byte size of a single mip level with dimensions `w x h x d`.
    #[inline]
    #[must_use]
    pub const fn level_bytes(self, w: u32, h: u32, d: u32) -> u64 {
        if self.is_dxt() {
            ((w as u64).div_ceil(4)) * ((h as u64).div_ceil(4)) * (self.bpp as u64) * 2 * (d as u64)
        } else {
            (w as u64) * (h as u64) * (d as u64) * (self.bpp as u64) / 8
        }
    }

    /// Computes the tightly packed row pitch (or 4-row block pitch for DXT) in
    /// bytes for width `w`.
    #[inline]
    #[must_use]
    pub const fn level_pitch(self, w: u32) -> u32 {
        if self.is_dxt() {
            w.div_ceil(4) * (self.bpp as u32) * 2
        } else {
            w * (self.bpp as u32) / 8
        }
    }
}

const FMT_TABLE: [FmtInfo; 54] = [
    FmtInfo { code: 0x00, bpp: 8, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x01, bpp: 8, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x02, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x03, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x04, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x05, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x06, bpp: 32, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x07, bpp: 32, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x0B, bpp: 8, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x0C, bpp: 4, flags: FMT_FLAG_DXT },
    FmtInfo { code: 0x0E, bpp: 8, flags: FMT_FLAG_DXT },
    FmtInfo { code: 0x0F, bpp: 8, flags: FMT_FLAG_DXT },
    FmtInfo { code: 0x10, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x11, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x12, bpp: 32, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x13, bpp: 8, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x16, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x17, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x19, bpp: 8, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x1A, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x1B, bpp: 8, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x1C, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x1D, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x1E, bpp: 32, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x1F, bpp: 8, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x20, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x24, bpp: 16, flags: FMT_FLAG_LIN | FMT_FLAG_YUV },
    FmtInfo { code: 0x25, bpp: 16, flags: FMT_FLAG_LIN | FMT_FLAG_YUV },
    FmtInfo { code: 0x27, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x28, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x29, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x2A, bpp: 32, flags: FMT_FLAG_SWZ | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x2B, bpp: 32, flags: FMT_FLAG_SWZ | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x2C, bpp: 16, flags: FMT_FLAG_SWZ | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x2D, bpp: 16, flags: FMT_FLAG_SWZ | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x2E, bpp: 32, flags: FMT_FLAG_LIN | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x2F, bpp: 32, flags: FMT_FLAG_LIN | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x30, bpp: 16, flags: FMT_FLAG_LIN | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x31, bpp: 16, flags: FMT_FLAG_LIN | FMT_FLAG_DEPTH },
    FmtInfo { code: 0x32, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x33, bpp: 32, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x35, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x36, bpp: 32, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x37, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x38, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x39, bpp: 16, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x3A, bpp: 32, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x3B, bpp: 32, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x3C, bpp: 32, flags: FMT_FLAG_SWZ },
    FmtInfo { code: 0x3D, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x3E, bpp: 16, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x3F, bpp: 32, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x40, bpp: 32, flags: FMT_FLAG_LIN },
    FmtInfo { code: 0x41, bpp: 32, flags: FMT_FLAG_LIN },
];

const FMT_LUT: [Option<FmtInfo>; 0x42] = {
    let mut lut = [None; 0x42];
    let mut i = 0;
    while i < FMT_TABLE.len() {
        let info = FMT_TABLE[i];
        lut[info.code as usize] = Some(info);
        i += 1;
    }
    lut
};

/// Maps `X8R8G8B8` / `LIN_X8R8G8B8` to `A8R8G8B8` / `LIN_A8R8G8B8`, leaving
/// all other formats unchanged.
///
/// As render targets the two formats share identical pixel bytes and layout;
/// only alpha write/blend semantics differ.
#[inline]
#[must_use]
pub const fn xfmt_alpha(xfmt: u32) -> u32 {
    match xfmt {
        XFMT_X8R8G8B8 => XFMT_A8R8G8B8,
        XFMT_LIN_X8R8G8B8 => XFMT_LIN_A8R8G8B8,
        _ => xfmt,
    }
}

/// Looks up format metadata for an `X_D3DFORMAT` code.
#[inline]
#[must_use]
pub const fn fmt_info(code: u32) -> Option<FmtInfo> {
    if code < FMT_LUT.len() as u32 { FMT_LUT[code as usize] } else { None }
}

/// Computes the byte-flip XOR mask for signed texture channels.
///
/// `signs` holds the 4 channel-sign bits from `SET_TEXTURE_FILTER[31:28]`
/// (bit 0 = A, bit 1 = R, bit 2 = G, bit 3 = B). For 8-bit-per-channel formats
/// (and `R6G5B5` after expansion to `A8R8G8B8`), returns `(xor_mask, eff)` where
/// `xor_mask` has `0x80` in each texel byte to flip so a host sampler filters
/// and mipmaps signed bytes centred on `0x80`, and `eff` reports the effective
/// channel mask (a byte shared by two channels flips both). Returns `(0, 0)`
/// for unsupported formats.
#[must_use]
pub const fn tex_sign_xor(xfmt: u32, signs: u32) -> (u32, u32) {
    // Each channel's byte index in memory (A, R, G, B), or -1 if absent.
    let byte: [i32; 4] = match xfmt {
        // A8R8G8B8 / X8R8G8B8: B G R A
        XFMT_A8R8G8B8 | XFMT_X8R8G8B8 | XFMT_LIN_A8R8G8B8 | XFMT_LIN_X8R8G8B8 => [3, 2, 1, 0],
        // A8B8G8R8: R G B A
        XFMT_A8B8G8R8 | XFMT_LIN_A8B8G8R8 => [3, 0, 1, 2],
        // B8G8R8A8: A R G B
        XFMT_B8G8R8A8 | XFMT_LIN_B8G8R8A8 => [0, 1, 2, 3],
        // R8G8B8A8: A B G R
        XFMT_R8G8B8A8 | XFMT_LIN_R8G8B8A8 => [0, 3, 2, 1],
        // G8B8 (V8U8): B G, with R reading B and A reading G
        XFMT_G8B8 | XFMT_LIN_G8B8 => [1, 0, 1, 0],
        // R6G5B5: laid out as the A8R8G8B8 output of tex_expand_r6g5b5, no alpha
        XFMT_R6G5B5 | XFMT_LIN_R6G5B5 => [-1, 2, 1, 0],
        _ => return (0, 0),
    };

    let mut xor_mask = 0u32;
    let mut c = 0u32;
    while c < 4 {
        let b = byte[c as usize];
        if ((signs >> c) & 1) != 0 && b >= 0 {
            xor_mask |= 0x80u32 << (8 * (b as u32));
        }
        c += 1;
    }

    let mut eff = 0u32;
    let mut c = 0u32;
    while c < 4 {
        let b = byte[c as usize];
        if b >= 0 && ((xor_mask >> (8 * (b as u32))) & 0x80) != 0 {
            eff |= 1u32 << c;
        }
        c += 1;
    }

    (xor_mask, eff)
}

#[inline]
fn r655_byte(v: u32, bits: u32, flip: bool) -> u32 {
    if !flip {
        return ((v << (8 - bits)) | (v >> (2 * bits - 8))) & 0xFF;
    }
    let max = (1i32 << (bits - 1)) - 1;
    let vi = v as i32;
    let sv = if vi > max { vi - (1i32 << bits) } else { vi };
    let rounding = if sv < 0 { -max } else { max };
    let b = 128 + (sv * 127 * 2 + rounding) / (2 * max);
    b.clamp(0, 255) as u32
}

/// Expands `R6G5B5` (`L6V5U5`) 16-bit texels into `A8R8G8B8` 32-bit words with
/// alpha `0xFF`.
///
/// Unsigned channels are widened by repeating their top bits (`0x3F` and `0x1F`
/// map to `0xFF`), matching NV2A hardware. Channels marked signed in `sign_xor`
/// (from [`tex_sign_xor`]) are decoded as two's-complement fields over their
/// positive range (31 for 6-bit R, 15 for 5-bit G/B) and biased around `0x80`.
///
/// # Panics
///
/// Panics if `out.len() < src.len()`.
pub fn tex_expand_r6g5b5(src: &[u16], sign_xor: u32, out: &mut [u32]) {
    assert!(out.len() >= src.len(), "output slice shorter than R6G5B5 input");
    let fr = (sign_xor & 0x0080_0000) != 0;
    let fg = (sign_xor & 0x0000_8000) != 0;
    let fb = (sign_xor & 0x0000_0080) != 0;
    for (dst, &texel) in out.iter_mut().zip(src.iter()) {
        let c = u32::from(texel);
        *dst = 0xFF00_0000
            | (r655_byte(c >> 10, 6, fr) << 16)
            | (r655_byte((c >> 5) & 0x1F, 5, fg) << 8)
            | r655_byte(c & 0x1F, 5, fb);
    }
}

// ---- XDK resource model ----

/// Kind of Xbox Direct3D8 resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ResKind {
    /// Vertex buffer.
    VertexBuffer = 1,
    /// Index buffer.
    IndexBuffer = 2,
    /// Push buffer.
    PushBuffer = 3,
    /// Push-buffer fixup buffer.
    Fixup = 4,
    /// Color lookup palette (32, 64, 128, or 256 entries).
    Palette = 5,
    /// 2D texture.
    Texture = 6,
    /// 6-face cubemap texture.
    Cube = 7,
    /// 3D volume texture.
    Volume = 8,
    /// Standalone 2D surface (render target, depth-stencil, or back buffer).
    Surface = 9,
}

/// High-level description of an XDK resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResDesc {
    /// Resource kind.
    pub kind: ResKind,
    /// `X_D3DFORMAT` pixel format code (pixel containers only).
    pub fmt: u32,
    /// Width in texels.
    pub w: u32,
    /// Height in texels.
    pub h: u32,
    /// Depth in texels (`1` except for volume textures).
    pub d: u32,
    /// Mipmap count (`0` selects the full mipmap chain).
    pub levels: u32,
    /// Byte length for buffers, or entry count for palettes.
    pub length: u32,
    /// Row pitch in bytes for linear formats (`0` uses the 64-byte-aligned
    /// XDK minimum; otherwise a multiple of 64 in `[minimum, LIN_PITCH_MAX]`).
    /// Ignored for non-linear formats.
    pub pitch: u32,
    /// Whether texels include the NV2A texture border (`FMT_BORDER_COLOR`
    /// clear on swizzled 2D and cube textures).
    pub border: bool,
}

impl ResDesc {
    /// Creates a minimal resource description of `kind` with zeroed fields.
    #[must_use]
    pub const fn new(kind: ResKind) -> Self {
        Self { kind, fmt: 0, w: 0, h: 0, d: 0, levels: 0, length: 0, pitch: 0, border: false }
    }
}

/// Encoded XDK header words and allocation metrics produced by [`res_info`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResInfo {
    /// `D3DResource.Common` word (`refcount 1 | type | D3DCREATED`).
    pub common: u32,
    /// `D3DPixelContainer.Format` word.
    pub format: u32,
    /// `D3DPixelContainer.Size` word (linear pixel containers only).
    pub size: u32,
    /// Resolved mipmap level count.
    pub levels: u32,
    /// Data allocation size in bytes.
    pub bytes: u32,
    /// XDK header allocation size in bytes.
    pub hdr_bytes: u32,
    /// Level-0 row pitch in bytes.
    pub pitch: u32,
    /// `true` if `Data` holds a contiguous physical address; `false` if pool VA.
    pub contiguous: bool,
}

/// Stored dimensions and image origin of one mipmap level returned by
/// [`res_level`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LevelLayout {
    /// Stored width in texels (includes border padding when `border` is set).
    pub width: u32,
    /// Stored height in texels (includes border padding when `border` is set).
    pub height: u32,
    /// Origin `(ofs, ofs)` of the unbordered image inside the stored level.
    pub border_offset: u32,
}

/// Byte offset and row pitch of one subresource `(face, level)` returned by
/// [`res_subresource`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SubresourceLayout {
    /// Byte offset from the start of the resource's data allocation.
    pub offset: u32,
    /// Row pitch (or 4-row DXT block pitch) in bytes for this level.
    pub pitch: u32,
}

#[inline]
const fn log2_exact(v: u32) -> Option<u32> {
    if v == 0 || (v & (v - 1)) != 0 { None } else { Some(v.trailing_zeros()) }
}

#[inline]
const fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

#[inline]
const fn lin_min_pitch(fi: FmtInfo, w: u32) -> u32 {
    align_up(w * (fi.bpp as u32) / 8, LIN_PITCH_ALIGN)
}

#[inline]
const fn common_of(ty: u32) -> u32 {
    1 | ty | COMMON_D3DCREATED
}

/// Computes the stored dimensions and border offset of mip level `level`.
///
/// Without a texture border, the stored image is `max(w >> level, 1)` by
/// `max(h >> level, 1)` at offset `0`. With a border, the NV2A addresses a
/// surface twice the image size (at least `16`) with the image starting at
/// `(4, 4)` at level 0, halving at each subsequent level.
#[must_use]
pub const fn res_level(desc: &ResDesc, level: u32) -> LevelLayout {
    if !desc.border {
        let w = match desc.w.checked_shr(level) {
            Some(v) if v > 0 => v,
            _ => 1,
        };
        let h = match desc.h.checked_shr(level) {
            Some(v) if v > 0 => v,
            _ => 1,
        };
        return LevelLayout { width: w, height: h, border_offset: 0 };
    }
    let bw = {
        let doubled = desc.w.saturating_mul(2);
        let base = if doubled > 16 { doubled } else { 16 };
        match base.checked_shr(level) {
            Some(v) if v > 0 => v,
            _ => 1,
        }
    };
    let bh = {
        let doubled = desc.h.saturating_mul(2);
        let base = if doubled > 16 { doubled } else { 16 };
        match base.checked_shr(level) {
            Some(v) if v > 0 => v,
            _ => 1,
        }
    };
    let ofs = match 4u32.checked_shr(level) {
        Some(v) => v,
        None => 0,
    };
    LevelLayout { width: bw, height: bh, border_offset: ofs }
}

fn buffer_info(desc: &ResDesc) -> Option<ResInfo> {
    let mut info = ResInfo::default();
    match desc.kind {
        ResKind::VertexBuffer => {
            info.common = common_of(COMMON_TYPE_VERTEXBUFFER);
            info.hdr_bytes = 12;
            info.contiguous = true;
        }
        ResKind::IndexBuffer => {
            info.common = common_of(COMMON_TYPE_INDEXBUFFER);
            info.hdr_bytes = 12;
            info.contiguous = false;
        }
        ResKind::PushBuffer => {
            info.common = common_of(COMMON_TYPE_PUSHBUFFER);
            info.hdr_bytes = 20;
            info.contiguous = true;
        }
        ResKind::Fixup => {
            info.common = common_of(COMMON_TYPE_FIXUP);
            info.hdr_bytes = 28;
            info.contiguous = false;
        }
        ResKind::Palette => {
            let code = match desc.length {
                256 => 0u32,
                128 => 1,
                64 => 2,
                32 => 3,
                _ => return None,
            };
            info.common = common_of(COMMON_TYPE_PALETTE) | (code << COMMON_PALETTE_SHIFT);
            info.hdr_bytes = 12;
            info.contiguous = true;
            info.bytes = desc.length * 4;
            return Some(info);
        }
        _ => return None,
    }
    if desc.length == 0 {
        return None;
    }
    info.bytes = desc.length;
    Some(info)
}

/// Computes XDK header words, mip count, row pitch, and allocation size for
/// `desc`.
///
/// Returns `None` if `desc` specifies an unknown format, invalid dimensions,
/// out-of-range linear pitch, or an allocation exceeding [`RES_BYTES_MAX`].
#[must_use]
pub fn res_info(desc: &ResDesc) -> Option<ResInfo> {
    match desc.kind {
        ResKind::VertexBuffer
        | ResKind::IndexBuffer
        | ResKind::PushBuffer
        | ResKind::Fixup
        | ResKind::Palette => return buffer_info(desc),
        ResKind::Texture | ResKind::Cube | ResKind::Volume | ResKind::Surface => {}
    }

    let fi = fmt_info(desc.fmt)?;
    if desc.w == 0 || desc.h == 0 {
        return None;
    }

    let cube = desc.kind == ResKind::Cube;
    let vol = desc.kind == ResKind::Volume;
    let surf = desc.kind == ResKind::Surface;
    let depth = if vol { desc.d } else { 1 };

    let mut info = ResInfo {
        common: common_of(if surf { COMMON_TYPE_SURFACE } else { COMMON_TYPE_TEXTURE }),
        hdr_bytes: if surf { 24 } else { 20 },
        contiguous: true,
        ..ResInfo::default()
    };

    let base = FMT_DMA_A | if desc.border { 0 } else { FMT_BORDER_COLOR };

    if fi.is_linear() {
        if cube || vol || desc.w > 4096 || desc.h > 4096 {
            return None;
        }
        // The texture unit accepts any byte row pitch (not only 64-byte header
        // multiples). Rows shorter than `w * bpp / 8` overlap in memory.
        let pitch = if desc.pitch != 0 { desc.pitch } else { lin_min_pitch(fi, desc.w) };
        let row_bytes = desc.w.saturating_mul(u32::from(fi.bpp)) / 8;
        let bytes = u64::from(pitch)
            .saturating_mul(u64::from(desc.h - 1))
            .saturating_add(u64::from(pitch.max(row_bytes)));
        if bytes > u64::from(RES_BYTES_MAX) {
            return None;
        }
        info.levels = 1;
        info.pitch = pitch;
        info.bytes = bytes as u32;
        info.format =
            base | (2 << FMT_DIM_SHIFT) | (desc.fmt << FMT_FORMAT_SHIFT) | (1 << FMT_MIPMAP_SHIFT);
        info.size = (desc.w - 1)
            | ((desc.h - 1) << SIZE_HEIGHT_SHIFT)
            | (((pitch / LIN_PITCH_ALIGN).max(1) - 1) << SIZE_PITCH_SHIFT);
        return Some(info);
    }

    let lw = log2_exact(desc.w)?;
    let lh = log2_exact(desc.h)?;
    let ld = log2_exact(depth)?;
    if lw > 12 || lh > 12 || ld > 9 {
        return None;
    }

    let max_levels = lw.max(lh).max(ld) + 1;
    let levels = if surf {
        1
    } else if desc.levels != 0 && desc.levels < max_levels {
        desc.levels
    } else {
        max_levels
    };

    let mut chain = 0u64;
    for l in 0..levels {
        let lvl = res_level(desc, l);
        let ld_at = depth.checked_shr(l).unwrap_or(0).max(1);
        chain += fi.level_bytes(lvl.width, lvl.height, ld_at);
    }

    let total_check = chain * if cube { 6 } else { 1 };
    if total_check > u64::from(RES_BYTES_MAX) {
        return None;
    }

    let lvl0 = res_level(desc, 0);
    info.levels = levels;
    info.bytes = if cube { 6 * align_up(chain as u32, 128) } else { chain as u32 };
    info.pitch = fi.level_pitch(lvl0.width);
    info.format = base
        | if cube { FMT_CUBEMAP } else { 0 }
        | ((if vol { 3 } else { 2 }) << FMT_DIM_SHIFT)
        | (desc.fmt << FMT_FORMAT_SHIFT)
        | (levels << FMT_MIPMAP_SHIFT)
        | (lw << FMT_USIZE_SHIFT)
        | (lh << FMT_VSIZE_SHIFT)
        | (ld << FMT_PSIZE_SHIFT);
    Some(info)
}

/// Computes the byte offset and row pitch of `(face, level)` inside `desc`'s
/// data allocation.
///
/// Returns `None` if `desc` is not a valid pixel container according to
/// [`res_info`].
#[must_use]
pub fn res_subresource(desc: &ResDesc, face: u32, level: u32) -> Option<SubresourceLayout> {
    let fi = fmt_info(desc.fmt)?;
    let ri = res_info(desc)?;
    if fi.is_linear() {
        return Some(SubresourceLayout { offset: 0, pitch: ri.pitch });
    }
    let depth = if desc.kind == ResKind::Volume { desc.d } else { 1 };
    let mut off = 0u32;
    let mut chain = 0u32;
    for l in 0..ri.levels {
        let lvl = res_level(desc, l);
        let ld_at = depth.checked_shr(l).unwrap_or(0).max(1);
        let b = fi.level_bytes(lvl.width, lvl.height, ld_at) as u32;
        if l < level {
            off += b;
        }
        chain += b;
    }
    if desc.kind == ResKind::Cube {
        off += face * align_up(chain, 128);
    }
    let lvl = res_level(desc, level);
    Some(SubresourceLayout { offset: off, pitch: fi.level_pitch(lvl.width) })
}

/// Decodes XDK resource header words `(common, format, size)` back into a
/// [`ResDesc`].
///
/// Linear headers preserve their `Size` row pitch and are rejected when that
/// pitch is below the row's 64-byte-aligned minimum.
#[must_use]
pub fn res_from_header(common: u32, format: u32, size: u32) -> Option<ResDesc> {
    match common & COMMON_TYPE_MASK {
        COMMON_TYPE_VERTEXBUFFER => return Some(ResDesc::new(ResKind::VertexBuffer)),
        COMMON_TYPE_INDEXBUFFER => return Some(ResDesc::new(ResKind::IndexBuffer)),
        COMMON_TYPE_PUSHBUFFER => return Some(ResDesc::new(ResKind::PushBuffer)),
        COMMON_TYPE_FIXUP => return Some(ResDesc::new(ResKind::Fixup)),
        COMMON_TYPE_PALETTE => {
            let mut d = ResDesc::new(ResKind::Palette);
            d.length = 256u32 >> (common >> COMMON_PALETTE_SHIFT);
            return Some(d);
        }
        COMMON_TYPE_TEXTURE | COMMON_TYPE_SURFACE => {}
        _ => return None,
    }

    let surf = (common & COMMON_TYPE_MASK) == COMMON_TYPE_SURFACE;
    let fmt = fmt_code(format);
    let fi = fmt_info(fmt)?;

    if fi.is_linear() {
        let w = (size & SIZE_WIDTH_MASK) + 1;
        let h = ((size >> SIZE_HEIGHT_SHIFT) & 0xFFF) + 1;
        let pitch = ((size >> SIZE_PITCH_SHIFT) + 1) * LIN_PITCH_ALIGN;
        return Some(ResDesc {
            kind: if surf { ResKind::Surface } else { ResKind::Texture },
            fmt,
            w,
            h,
            d: 1,
            levels: 1,
            length: 0,
            pitch,
            border: false,
        });
    }

    let w = 1u32 << fmt_get(format, FMT_USIZE_SHIFT);
    let h = 1u32 << fmt_get(format, FMT_VSIZE_SHIFT);
    let mut d = 1u32 << fmt_get(format, FMT_PSIZE_SHIFT);
    let levels = fmt_get(format, FMT_MIPMAP_SHIFT);
    let kind = if surf {
        ResKind::Surface
    } else if (format & FMT_CUBEMAP) != 0 {
        ResKind::Cube
    } else if fmt_get(format, FMT_DIM_SHIFT) == 3 {
        ResKind::Volume
    } else {
        ResKind::Texture
    };
    if kind != ResKind::Volume {
        d = 1;
    }

    let border = (format & FMT_BORDER_COLOR) == 0
        && fi.flags == FMT_FLAG_SWZ
        && matches!(kind, ResKind::Texture | ResKind::Cube);

    Some(ResDesc { kind, fmt, w, h, d, levels, length: 0, pitch: 0, border })
}

/// Converts a resource's `Data` field into a kernel physical-window virtual
/// address (`0x8000_0000 | data`).
#[inline]
#[must_use]
pub const fn res_data_va(data: u32) -> u32 {
    if data >= 0x8000_0000 { data } else { data | 0x8000_0000 }
}

/// Converts a resource's `Data` field into a guest physical address
/// (`data & 0x0FFF_FFFF`).
#[inline]
#[must_use]
pub const fn res_data_pa(data: u32) -> u32 {
    data & 0x0FFF_FFFF
}

// ---- NV2A Morton-order swizzle / unswizzle ----

/// 2D sub-rectangle in texels for [`swizzle_rect`], [`unswizzle_rect`], and
/// [`unswizzle_rect_p8`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct XgRect {
    /// Left X coordinate in texels.
    pub x: u32,
    /// Top Y coordinate in texels.
    pub y: u32,
    /// Width in texels.
    pub w: u32,
    /// Height in texels.
    pub h: u32,
}

/// 3D sub-box in texels for [`swizzle_box`] and [`unswizzle_box`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct XgBox {
    /// Left X coordinate in texels.
    pub x: u32,
    /// Top Y coordinate in texels.
    pub y: u32,
    /// Front Z coordinate in texels.
    pub z: u32,
    /// Width in texels.
    pub w: u32,
    /// Height in texels.
    pub h: u32,
    /// Depth in texels.
    pub d: u32,
}

/// Computes the interleaved bit masks `(mx, my, mz)` for a `w x h x d` NV2A
/// swizzled texture.
#[must_use]
pub const fn swizzle_masks(w: u32, h: u32, d: u32) -> (u32, u32, u32) {
    let mut x = 0u32;
    let mut y = 0u32;
    let mut z = 0u32;
    let mut bit = 1u32;
    let mut m = 1u32;
    loop {
        let mut more = false;
        if bit < w {
            x |= m;
            m <<= 1;
            more = true;
        }
        if bit < h {
            y |= m;
            m <<= 1;
            more = true;
        }
        if bit < d {
            z |= m;
            m <<= 1;
            more = true;
        }
        bit <<= 1;
        if !more || bit == 0 {
            break;
        }
    }
    (x, y, z)
}

#[inline]
const fn deposit(mut mask: u32, mut v: u32) -> u32 {
    let mut r = 0u32;
    while mask != 0 && v != 0 {
        let low = 1u32 << mask.trailing_zeros();
        if (v & 1) != 0 {
            r |= low;
        }
        v >>= 1;
        mask &= mask - 1;
    }
    r
}

#[inline]
const fn next_in(s: u32, mask: u32) -> u32 {
    (s | !mask).wrapping_add(1) & mask
}

#[inline]
fn copy_texel(dst: &mut [u8], dst_off: usize, src: &[u8], src_off: usize, bpp: usize) {
    match bpp {
        1 => dst[dst_off] = src[src_off],
        2 => dst[dst_off..dst_off + 2].copy_from_slice(&src[src_off..src_off + 2]),
        4 => dst[dst_off..dst_off + 4].copy_from_slice(&src[src_off..src_off + 4]),
        8 => dst[dst_off..dst_off + 8].copy_from_slice(&src[src_off..src_off + 8]),
        16 => dst[dst_off..dst_off + 16].copy_from_slice(&src[src_off..src_off + 16]),
        n => dst[dst_off..dst_off + n].copy_from_slice(&src[src_off..src_off + n]),
    }
}

#[inline]
const fn blocks_ok(mx: u32, my: u32, r: XgRect, px: u32, py: u32) -> bool {
    (mx & 0xF) == 0x5 && (my & 0xF) == 0xA && ((r.x | r.y | r.w | r.h | px | py) & 3) == 0
}

/// Computes the swizzled texel index of `(x, y, z)` in a `w x h x d` texture.
#[inline]
#[must_use]
pub const fn swizzle_offset(w: u32, h: u32, d: u32, x: u32, y: u32, z: u32) -> u32 {
    let (mx, my, mz) = swizzle_masks(w, h, d);
    deposit(mx, x) | deposit(my, y) | deposit(mz, z)
}

/// Per-texel reference 2D swizzle: copies `rect` (or the whole `size`) from
/// linear `src` (row stride `pitch`) into swizzled `dst` (`size = (w, h)`) at
/// `dst_pos = (px, py)`, with `bpp` bytes per texel.
pub fn swizzle_rect_ref(
    src: &[u8],
    pitch: u32,
    rect: Option<XgRect>,
    dst: &mut [u8],
    size: (u32, u32),
    dst_pos: (u32, u32),
    bpp: u32,
) {
    let (w, h) = size;
    let (px, py) = dst_pos;
    let r = rect.unwrap_or(XgRect { x: 0, y: 0, w, h });
    let bpp_sz = bpp as usize;
    let pitch_sz = pitch as usize;

    for j in 0..r.h {
        let src_row = (r.y + j) as usize * pitch_sz;
        for i in 0..r.w {
            let o = swizzle_offset(w, h, 1, px + i, py + j, 0) as usize;
            let src_off = src_row + (r.x + i) as usize * bpp_sz;
            copy_texel(dst, o * bpp_sz, src, src_off, bpp_sz);
        }
    }
}

/// Swizzles a 2D rectangle from linear `src` (row stride `pitch`) into
/// swizzled `dst` of dimensions `size = (w, h)` at `dst_pos = (px, py)`.
///
/// `rect = None` selects the full `(0, 0, w, h)` region. `bpp` is bytes per
/// texel (for example `1`, `2`, `4`, `8`, or `16`).
pub fn swizzle_rect(
    src: &[u8],
    pitch: u32,
    rect: Option<XgRect>,
    dst: &mut [u8],
    size: (u32, u32),
    dst_pos: (u32, u32),
    bpp: u32,
) {
    let (w, h) = size;
    let (px, py) = dst_pos;
    let r = rect.unwrap_or(XgRect { x: 0, y: 0, w, h });
    let (mx, my, _) = swizzle_masks(w, h, 1);
    let bpp_sz = bpp as usize;
    let pitch_sz = pitch as usize;

    if blocks_ok(mx, my, r, px, py) && matches!(bpp, 1 | 2 | 4) {
        let mxh = mx & !0x5u32;
        let myh = my & !0xAu32;
        let mut sy = deposit(my, py);
        let mut j = 0u32;
        while j < r.h {
            let row0 = (r.y + j) as usize * pitch_sz + r.x as usize * bpp_sz;
            let mut sx = deposit(mx, px);
            let mut i = 0u32;
            while i < r.w {
                let block_base = (sx | sy) as usize * bpp_sz;
                let col_off = i as usize * bpp_sz;
                for y in 0..4usize {
                    let src_row = row0 + y * pitch_sz + col_off;
                    let lut = &SWIZZLE_BLOCK_4X4_LUT[y * 4..y * 4 + 4];
                    for (x, &at) in lut.iter().enumerate() {
                        copy_texel(
                            dst,
                            block_base + usize::from(at) * bpp_sz,
                            src,
                            src_row + x * bpp_sz,
                            bpp_sz,
                        );
                    }
                }
                sx = next_in(sx, mxh);
                i += 4;
            }
            sy = next_in(sy, myh);
            j += 4;
        }
        return;
    }

    let mut sy = deposit(my, py);
    for j in 0..r.h {
        let src_row = (r.y + j) as usize * pitch_sz + r.x as usize * bpp_sz;
        let mut sx = deposit(mx, px);
        for i in 0..r.w {
            let dst_off = (sx | sy) as usize * bpp_sz;
            copy_texel(dst, dst_off, src, src_row + i as usize * bpp_sz, bpp_sz);
            sx = next_in(sx, mx);
        }
        sy = next_in(sy, my);
    }
}

/// Unswizzles a 2D rectangle from swizzled `src` of dimensions `size = (w, h)`
/// into linear `dst` (row stride `pitch`) at `dst_pos = (px, py)`.
///
/// `rect = None` selects the full `(0, 0, w, h)` region. `bpp` is bytes per
/// texel (for example `1`, `2`, `4`, `8`, or `16`).
pub fn unswizzle_rect(
    src: &[u8],
    size: (u32, u32),
    rect: Option<XgRect>,
    dst: &mut [u8],
    pitch: u32,
    dst_pos: (u32, u32),
    bpp: u32,
) {
    let (w, h) = size;
    let (px, py) = dst_pos;
    let r = rect.unwrap_or(XgRect { x: 0, y: 0, w, h });
    let (mx, my, _) = swizzle_masks(w, h, 1);
    let bpp_sz = bpp as usize;
    let pitch_sz = pitch as usize;

    if blocks_ok(mx, my, r, px, py) && matches!(bpp, 1 | 2 | 4) {
        let mxh = mx & !0x5u32;
        let myh = my & !0xAu32;
        let mut sy = deposit(my, r.y);
        let mut j = 0u32;
        match bpp {
            4 => {
                while j < r.h {
                    let dst_row0 = (py + j) as usize * pitch_sz + px as usize * 4;
                    let mut sx = deposit(mx, r.x);
                    let mut i = 0u32;
                    while i < r.w {
                        let b = &src[(sx | sy) as usize * 4..][..64];
                        let col_off = i as usize * 4;
                        let r0 = &mut dst[dst_row0 + col_off..][..16];
                        r0[0..8].copy_from_slice(&b[0..8]);
                        r0[8..16].copy_from_slice(&b[16..24]);
                        let r1 = &mut dst[dst_row0 + pitch_sz + col_off..][..16];
                        r1[0..8].copy_from_slice(&b[8..16]);
                        r1[8..16].copy_from_slice(&b[24..32]);
                        let r2 = &mut dst[dst_row0 + 2 * pitch_sz + col_off..][..16];
                        r2[0..8].copy_from_slice(&b[32..40]);
                        r2[8..16].copy_from_slice(&b[48..56]);
                        let r3 = &mut dst[dst_row0 + 3 * pitch_sz + col_off..][..16];
                        r3[0..8].copy_from_slice(&b[40..48]);
                        r3[8..16].copy_from_slice(&b[56..64]);
                        sx = next_in(sx, mxh);
                        i += 4;
                    }
                    sy = next_in(sy, myh);
                    j += 4;
                }
            }
            2 => {
                while j < r.h {
                    let dst_row0 = (py + j) as usize * pitch_sz + px as usize * 2;
                    let mut sx = deposit(mx, r.x);
                    let mut i = 0u32;
                    while i < r.w {
                        let b = &src[(sx | sy) as usize * 2..][..32];
                        let col_off = i as usize * 2;
                        let r0 = &mut dst[dst_row0 + col_off..][..8];
                        r0[0..4].copy_from_slice(&b[0..4]);
                        r0[4..8].copy_from_slice(&b[8..12]);
                        let r1 = &mut dst[dst_row0 + pitch_sz + col_off..][..8];
                        r1[0..4].copy_from_slice(&b[4..8]);
                        r1[4..8].copy_from_slice(&b[12..16]);
                        let r2 = &mut dst[dst_row0 + 2 * pitch_sz + col_off..][..8];
                        r2[0..4].copy_from_slice(&b[16..20]);
                        r2[4..8].copy_from_slice(&b[24..28]);
                        let r3 = &mut dst[dst_row0 + 3 * pitch_sz + col_off..][..8];
                        r3[0..4].copy_from_slice(&b[20..24]);
                        r3[4..8].copy_from_slice(&b[28..32]);
                        sx = next_in(sx, mxh);
                        i += 4;
                    }
                    sy = next_in(sy, myh);
                    j += 4;
                }
            }
            _ => {
                while j < r.h {
                    let dst_row0 = (py + j) as usize * pitch_sz + px as usize;
                    let mut sx = deposit(mx, r.x);
                    let mut i = 0u32;
                    while i < r.w {
                        let b = &src[(sx | sy) as usize..][..16];
                        let col_off = i as usize;
                        dst[dst_row0 + col_off..][..4].copy_from_slice(&[b[0], b[1], b[4], b[5]]);
                        dst[dst_row0 + pitch_sz + col_off..][..4]
                            .copy_from_slice(&[b[2], b[3], b[6], b[7]]);
                        dst[dst_row0 + 2 * pitch_sz + col_off..][..4]
                            .copy_from_slice(&[b[8], b[9], b[12], b[13]]);
                        dst[dst_row0 + 3 * pitch_sz + col_off..][..4]
                            .copy_from_slice(&[b[10], b[11], b[14], b[15]]);
                        sx = next_in(sx, mxh);
                        i += 4;
                    }
                    sy = next_in(sy, myh);
                    j += 4;
                }
            }
        }
        return;
    }

    let mut sy = deposit(my, r.y);
    for j in 0..r.h {
        let dst_row = (py + j) as usize * pitch_sz + px as usize * bpp_sz;
        let mut sx = deposit(mx, r.x);
        for i in 0..r.w {
            let src_off = (sx | sy) as usize * bpp_sz;
            copy_texel(dst, dst_row + i as usize * bpp_sz, src, src_off, bpp_sz);
            sx = next_in(sx, mx);
        }
        sy = next_in(sy, my);
    }
}

/// Unswizzles an 8-bit paletted (`P8`) 2D rectangle from swizzled `src` into
/// linear 32-bit texels in `dst` (row stride `pitch`) at `dst_pos = (px, py)`,
/// looking up each byte index in `pal`.
///
/// `rect = None` selects the full `(0, 0, w, h)` region. Out-of-range palette
/// indices resolve to `0`.
pub fn unswizzle_rect_p8(
    src: &[u8],
    size: (u32, u32),
    rect: Option<XgRect>,
    pal: &[u32],
    dst: &mut [u8],
    pitch: u32,
    dst_pos: (u32, u32),
) {
    let (w, h) = size;
    let (px, py) = dst_pos;
    let r = rect.unwrap_or(XgRect { x: 0, y: 0, w, h });
    let (mx, my, _) = swizzle_masks(w, h, 1);
    let pitch_sz = pitch as usize;

    let lookup =
        |idx: u8| -> [u8; 4] { pal.get(usize::from(idx)).copied().unwrap_or(0).to_le_bytes() };

    if blocks_ok(mx, my, r, px, py) {
        let mxh = mx & !0x5u32;
        let myh = my & !0xAu32;
        let mut sy = deposit(my, r.y);
        let mut j = 0u32;
        while j < r.h {
            let dst_row0 = (py + j) as usize * pitch_sz + px as usize * 4;
            let mut sx = deposit(mx, r.x);
            let mut i = 0u32;
            while i < r.w {
                let s = &src[(sx | sy) as usize..(sx | sy) as usize + 16];
                let col_off = i as usize * 4;
                for y in 0..4usize {
                    let lut = &SWIZZLE_BLOCK_4X4_LUT[y * 4..y * 4 + 4];
                    let out_off = dst_row0 + y * pitch_sz + col_off;
                    let mut row_bytes = [0u8; 16];
                    for (x, &at) in lut.iter().enumerate() {
                        row_bytes[x * 4..x * 4 + 4].copy_from_slice(&lookup(s[usize::from(at)]));
                    }
                    dst[out_off..out_off + 16].copy_from_slice(&row_bytes);
                }
                sx = next_in(sx, mxh);
                i += 4;
            }
            sy = next_in(sy, myh);
            j += 4;
        }
        return;
    }

    let mut sy = deposit(my, r.y);
    for j in 0..r.h {
        let dst_row = (py + j) as usize * pitch_sz + px as usize * 4;
        let mut sx = deposit(mx, r.x);
        for i in 0..r.w {
            let off = dst_row + i as usize * 4;
            dst[off..off + 4].copy_from_slice(&lookup(src[(sx | sy) as usize]));
            sx = next_in(sx, mx);
        }
        sy = next_in(sy, my);
    }
}

/// Swizzles a 3D box from linear `src` (`pitches = (row_pitch, slice_pitch)`)
/// into swizzled `dst` of dimensions `size = (w, h, d)` at
/// `dst_pos = (px, py, pz)`.
///
/// `region = None` selects the full `(0, 0, 0, w, h, d)` volume. `bpp` is bytes
/// per texel (for example `1`, `2`, `4`, `8`, or `16`).
pub fn swizzle_box(
    src: &[u8],
    pitches: (u32, u32),
    region: Option<XgBox>,
    dst: &mut [u8],
    size: (u32, u32, u32),
    dst_pos: (u32, u32, u32),
    bpp: u32,
) {
    let (row_pitch, slice_pitch) = pitches;
    let (w, h, d) = size;
    let (px, py, pz) = dst_pos;
    let b = region.unwrap_or(XgBox { x: 0, y: 0, z: 0, w, h, d });
    let (mx, my, mz) = swizzle_masks(w, h, d);
    let bpp_sz = bpp as usize;
    let row_sz = row_pitch as usize;
    let slice_sz = slice_pitch as usize;

    let mut sz = deposit(mz, pz);
    for k in 0..b.d {
        let src_slice = (b.z + k) as usize * slice_sz;
        let mut sy = deposit(my, py);
        for j in 0..b.h {
            let src_row = src_slice + (b.y + j) as usize * row_sz + b.x as usize * bpp_sz;
            let mut sx = deposit(mx, px);
            for i in 0..b.w {
                let dst_off = (sx | sy | sz) as usize * bpp_sz;
                copy_texel(dst, dst_off, src, src_row + i as usize * bpp_sz, bpp_sz);
                sx = next_in(sx, mx);
            }
            sy = next_in(sy, my);
        }
        sz = next_in(sz, mz);
    }
}

/// Unswizzles a 3D box from swizzled `src` of dimensions `size = (w, h, d)`
/// into linear `dst` (`pitches = (row_pitch, slice_pitch)`) at
/// `dst_pos = (px, py, pz)`.
///
/// `region = None` selects the full `(0, 0, 0, w, h, d)` volume. `bpp` is bytes
/// per texel (for example `1`, `2`, `4`, `8`, or `16`).
pub fn unswizzle_box(
    src: &[u8],
    size: (u32, u32, u32),
    region: Option<XgBox>,
    dst: &mut [u8],
    pitches: (u32, u32),
    dst_pos: (u32, u32, u32),
    bpp: u32,
) {
    let (row_pitch, slice_pitch) = pitches;
    let (w, h, d) = size;
    let (px, py, pz) = dst_pos;
    let b = region.unwrap_or(XgBox { x: 0, y: 0, z: 0, w, h, d });
    let (mx, my, mz) = swizzle_masks(w, h, d);
    let bpp_sz = bpp as usize;
    let row_sz = row_pitch as usize;
    let slice_sz = slice_pitch as usize;

    let mut sz = deposit(mz, b.z);
    for k in 0..b.d {
        let dst_slice = (pz + k) as usize * slice_sz;
        let mut sy = deposit(my, b.y);
        for j in 0..b.h {
            let dst_row = dst_slice + (py + j) as usize * row_sz + px as usize * bpp_sz;
            let mut sx = deposit(mx, b.x);
            for i in 0..b.w {
                let src_off = (sx | sy | sz) as usize * bpp_sz;
                copy_texel(dst, dst_row + i as usize * bpp_sz, src, src_off, bpp_sz);
                sx = next_in(sx, mx);
            }
            sy = next_in(sy, my);
        }
        sz = next_in(sz, mz);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(37).wrapping_add(usize::from(seed)) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn swizzle_and_unswizzle_2d_round_trip_across_bpp_and_dimensions() {
        let dims = [(1, 1), (2, 2), (4, 4), (8, 4), (4, 16), (16, 16), (32, 16)];
        let bpps = [1u32, 2, 4, 8, 16];

        for &(w, h) in &dims {
            for &bpp in &bpps {
                let pitch = w * bpp;
                let total = (w * h * bpp) as usize;
                let linear = pattern_bytes(total, (w ^ h ^ bpp) as u8);

                let mut swizzled = vec![0xAAu8; total];
                let mut swizzled_ref = vec![0x55u8; total];
                swizzle_rect(&linear, pitch, None, &mut swizzled, (w, h), (0, 0), bpp);
                swizzle_rect_ref(&linear, pitch, None, &mut swizzled_ref, (w, h), (0, 0), bpp);
                assert_eq!(swizzled, swizzled_ref, "2D swizzle vs ref mismatch {w}x{h} bpp={bpp}");

                let mut unswizzled = vec![0xCCu8; total];
                unswizzle_rect(&swizzled, (w, h), None, &mut unswizzled, pitch, (0, 0), bpp);
                assert_eq!(unswizzled, linear, "2D round-trip mismatch {w}x{h} bpp={bpp}");
            }
        }
    }

    #[test]
    fn swizzle_and_unswizzle_2d_subrects_agree_with_reference() {
        let (w, h) = (16u32, 16u32);
        let cases = [
            // 4-aligned (hits 4x4 block fast path for bpp 1, 2, 4)
            (XgRect { x: 4, y: 4, w: 8, h: 8 }, (4, 8)),
            // Unaligned (hits scalar mask-increment path)
            (XgRect { x: 3, y: 1, w: 5, h: 7 }, (2, 5)),
        ];

        for &bpp in &[1u32, 2, 4, 8, 16] {
            let linear_pitch = w * bpp + 12; // padded pitch
            let src = pattern_bytes((linear_pitch * h) as usize, bpp as u8);
            for &(rect, dst_pos) in &cases {
                let mut fast = vec![0u8; (w * h * bpp) as usize];
                let mut reference = vec![0u8; (w * h * bpp) as usize];
                swizzle_rect(&src, linear_pitch, Some(rect), &mut fast, (w, h), dst_pos, bpp);
                swizzle_rect_ref(
                    &src,
                    linear_pitch,
                    Some(rect),
                    &mut reference,
                    (w, h),
                    dst_pos,
                    bpp,
                );
                assert_eq!(fast, reference, "subrect swizzle mismatch bpp={bpp}");

                // Unswizzle the written region back into a linear buffer and
                // verify every copied texel matches `src`.
                let swz_rect = XgRect { x: dst_pos.0, y: dst_pos.1, w: rect.w, h: rect.h };
                let out_pitch = rect.w * bpp + 8;
                let mut out = vec![0u8; (out_pitch * rect.h) as usize];
                unswizzle_rect(&fast, (w, h), Some(swz_rect), &mut out, out_pitch, (0, 0), bpp);

                for y in 0..rect.h {
                    let s_off = ((rect.y + y) * linear_pitch + rect.x * bpp) as usize;
                    let d_off = (y * out_pitch) as usize;
                    let row_len = (rect.w * bpp) as usize;
                    assert_eq!(&out[d_off..d_off + row_len], &src[s_off..s_off + row_len]);
                }
            }
        }
    }

    #[test]
    fn swizzle_and_unswizzle_3d_round_trip_across_bpp_and_dimensions() {
        let dims = [(2, 2, 2), (4, 4, 4), (8, 4, 2), (4, 8, 4), (8, 8, 4)];
        let bpps = [1u32, 2, 4, 8, 16];

        for &(w, h, d) in &dims {
            for &bpp in &bpps {
                let row_pitch = w * bpp;
                let slice_pitch = row_pitch * h;
                let total = (slice_pitch * d) as usize;
                let linear = pattern_bytes(total, (w ^ h ^ d ^ bpp) as u8);

                let mut swizzled = vec![0xEEu8; total];
                swizzle_box(
                    &linear,
                    (row_pitch, slice_pitch),
                    None,
                    &mut swizzled,
                    (w, h, d),
                    (0, 0, 0),
                    bpp,
                );

                // Verify every texel landed at swizzle_offset(w, h, d, x, y, z).
                let bpp_sz = bpp as usize;
                for z in 0..d {
                    for y in 0..h {
                        for x in 0..w {
                            let lin_off = (z * slice_pitch + y * row_pitch + x * bpp) as usize;
                            let swz_off = swizzle_offset(w, h, d, x, y, z) as usize * bpp_sz;
                            assert_eq!(
                                &swizzled[swz_off..swz_off + bpp_sz],
                                &linear[lin_off..lin_off + bpp_sz]
                            );
                        }
                    }
                }

                let mut unswizzled = vec![0x33u8; total];
                unswizzle_box(
                    &swizzled,
                    (w, h, d),
                    None,
                    &mut unswizzled,
                    (row_pitch, slice_pitch),
                    (0, 0, 0),
                    bpp,
                );
                assert_eq!(unswizzled, linear, "3D round-trip mismatch {w}x{h}x{d} bpp={bpp}");
            }
        }
    }

    #[test]
    fn unswizzle_rect_p8_expands_palette_on_block_and_scalar_paths() {
        let mut pal = [0u32; 256];
        for (i, entry) in pal.iter_mut().enumerate() {
            let v = i as u32;
            *entry = 0xFF00_0000 | (v << 16) | ((255 - v) << 8) | (v ^ 0x5A);
        }

        let (w, h) = (8u32, 8u32);
        let linear_idx: Vec<u8> = (0..(w * h) as usize).map(|i| (i * 3) as u8).collect();
        let mut swz = vec![0u8; (w * h) as usize];
        swizzle_rect(&linear_idx, w, None, &mut swz, (w, h), (0, 0), 1);

        // Full 8x8 hits the 4x4 block fast path.
        let mut out_full = vec![0u8; (w * h * 4) as usize];
        unswizzle_rect_p8(&swz, (w, h), None, &pal, &mut out_full, w * 4, (0, 0));
        for (i, &idx) in linear_idx.iter().enumerate() {
            let expected = pal[usize::from(idx)].to_le_bytes();
            assert_eq!(&out_full[i * 4..i * 4 + 4], &expected);
        }

        // Unaligned 3x5 sub-rect hits the scalar path.
        let sub = XgRect { x: 1, y: 2, w: 3, h: 5 };
        let mut out_sub = vec![0u8; (sub.w * sub.h * 4) as usize];
        unswizzle_rect_p8(&swz, (w, h), Some(sub), &pal, &mut out_sub, sub.w * 4, (0, 0));
        for y in 0..sub.h {
            for x in 0..sub.w {
                let idx = linear_idx[((sub.y + y) * w + (sub.x + x)) as usize];
                let expected = pal[usize::from(idx)].to_le_bytes();
                let off = ((y * sub.w + x) * 4) as usize;
                assert_eq!(&out_sub[off..off + 4], &expected);
            }
        }
    }

    #[test]
    fn resource_header_round_trips_for_linear_swizzled_dxt_cube_volume_and_palette() {
        let cases = [
            // Linear surface with explicit 64-byte aligned pitch
            ResDesc {
                kind: ResKind::Surface,
                fmt: XFMT_LIN_A8R8G8B8,
                w: 640,
                h: 480,
                d: 1,
                levels: 1,
                length: 0,
                pitch: 2560,
                border: false,
            },
            // Swizzled 2D texture with mip chain
            ResDesc {
                kind: ResKind::Texture,
                fmt: XFMT_A8R8G8B8,
                w: 64,
                h: 32,
                d: 1,
                levels: 4,
                length: 0,
                pitch: 0,
                border: false,
            },
            // Bordered cubemap (8x8 faces stored as 16x16 with image at (4,4))
            ResDesc {
                kind: ResKind::Cube,
                fmt: XFMT_A8R8G8B8,
                w: 8,
                h: 8,
                d: 1,
                levels: 2,
                length: 0,
                pitch: 0,
                border: true,
            },
            // DXT1 texture
            ResDesc {
                kind: ResKind::Texture,
                fmt: XFMT_DXT1,
                w: 16,
                h: 16,
                d: 1,
                levels: 5,
                length: 0,
                pitch: 0,
                border: false,
            },
            // 3D volume texture
            ResDesc {
                kind: ResKind::Volume,
                fmt: XFMT_L8,
                w: 16,
                h: 8,
                d: 4,
                levels: 3,
                length: 0,
                pitch: 0,
                border: false,
            },
            // 128-entry palette
            ResDesc {
                kind: ResKind::Palette,
                fmt: 0,
                w: 0,
                h: 0,
                d: 0,
                levels: 0,
                length: 128,
                pitch: 0,
                border: false,
            },
        ];

        for desc in cases {
            let info = res_info(&desc).expect("valid resource descriptor");
            let decoded = res_from_header(info.common, info.format, info.size)
                .expect("encoded header must decode");
            assert_eq!(decoded, desc);
        }

        // Verify bordered level layout and cubemap 128-byte face alignment.
        let cube = cases[2];
        assert_eq!(res_level(&cube, 0), LevelLayout { width: 16, height: 16, border_offset: 4 });
        assert_eq!(res_level(&cube, 1), LevelLayout { width: 8, height: 8, border_offset: 2 });
        let face0_l0 = res_subresource(&cube, 0, 0).unwrap();
        let face0_l1 = res_subresource(&cube, 0, 1).unwrap();
        let face1_l0 = res_subresource(&cube, 1, 0).unwrap();
        assert_eq!(face0_l0, SubresourceLayout { offset: 0, pitch: 64 });
        assert_eq!(face0_l1, SubresourceLayout { offset: 16 * 16 * 4, pitch: 32 });
        assert_eq!(face1_l0.offset, align_up(16 * 16 * 4 + 8 * 8 * 4, 128));

        // Verify DXT1 subresource sizes and offsets.
        let dxt = cases[3];
        let dxt_l0 = res_subresource(&dxt, 0, 0).unwrap();
        let dxt_l1 = res_subresource(&dxt, 0, 1).unwrap();
        assert_eq!(dxt_l0, SubresourceLayout { offset: 0, pitch: 32 });
        assert_eq!(dxt_l1, SubresourceLayout { offset: 128, pitch: 16 });
    }

    #[test]
    fn sign_xor_and_r6g5b5_expansion_match_hardware_rules() {
        // G8B8 shares bytes: signing only G (bit 2) also signs A (bit 0).
        let (xor_gb, eff_gb) = tex_sign_xor(XFMT_G8B8, 0b0100);
        assert_eq!(xor_gb, 0x0000_8000);
        assert_eq!(eff_gb, 0b0101);

        // R6G5B5 with signed G and B (bump-map L6V5U5).
        let (xor_bump, eff_bump) = tex_sign_xor(XFMT_R6G5B5, 0b1100);
        assert_eq!(xor_bump, 0x0000_8080);
        assert_eq!(eff_bump, 0b1100);

        // Unsigned expansion: max 6-bit (0x3F) and 5-bit (0x1F) both expand to 0xFF.
        let mut out = [0u32; 2];
        tex_expand_r6g5b5(&[0x0000, 0xFFFF], 0, &mut out);
        assert_eq!(out, [0xFF00_0000, 0xFFFF_FFFF]);

        // Signed V/U with zero V/U centres on 0x80 while unsigned L (6-bit) stays 0xFF.
        let mut signed_out = [0u32; 1];
        tex_expand_r6g5b5(&[0x3F << 10], xor_bump, &mut signed_out);
        assert_eq!(signed_out[0], 0xFFFF_8080);

        // Data VA/PA conversion helpers.
        assert_eq!(res_data_va(0x0123_4560), 0x8123_4560);
        assert_eq!(res_data_va(0x8123_4560), 0x8123_4560);
        assert_eq!(res_data_pa(0x8123_4560), 0x0123_4560);
    }

    #[test]
    fn xfmt_alpha_and_non_64b_linear_texture_pitch() {
        assert_eq!(xfmt_alpha(XFMT_X8R8G8B8), XFMT_A8R8G8B8);
        assert_eq!(xfmt_alpha(XFMT_LIN_X8R8G8B8), XFMT_LIN_A8R8G8B8);
        assert_eq!(xfmt_alpha(XFMT_A8R8G8B8), XFMT_A8R8G8B8);
        assert_eq!(xfmt_alpha(XFMT_R5G6B5), XFMT_R5G6B5);

        // Non-64B linear pitch (652 x 128 x 4 Bpp -> row pitch 2608 bytes).
        let desc = ResDesc {
            kind: ResKind::Texture,
            fmt: XFMT_LIN_A8R8G8B8,
            w: 652,
            h: 128,
            d: 1,
            levels: 1,
            length: 0,
            pitch: 2608,
            border: false,
        };
        let info = res_info(&desc).expect("non-64B linear pitch must succeed");
        assert_eq!(info.pitch, 2608);
        assert_eq!(info.bytes, 2608 * 128);
        // Header Size rounds pitch down to 64-byte multiples, and res_from_header
        // accepts it without rejecting `pitch < lin_min_pitch`.
        let decoded = res_from_header(info.common, info.format, info.size)
            .expect("rounded header size must still decode");
        assert_eq!(decoded.w, 652);
        assert_eq!(decoded.h, 128);
    }
}

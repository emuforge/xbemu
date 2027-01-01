//! NV2A push-buffer resource staging, texture unpacking, readback landing, and
//! primitive topology/index conversion.
//!
//! Handles:
//! - Primitive topology mapping and index expansion (quad lists, line loops,
//!   quad wireframes, and Apple triangle-fan conversion).
//! - Texture header decoding, swizzled/linear/volume/DXT/P8/YUV/A4R4G4B4/
//!   R6G5B5 unpacking into the upload arena, and DXT1-as-DXT3 volume detection.
//! - Render-target CPU row uploads (`HLE_OP_UPLOAD`), readback fallback
//!   allocations, and depth-as-colour byte-channel maps (`HLE_OP_ZREAD`).

use crate::hle::cmd::{
    HLE_CMD_MAX_RECTS, HleCmd, HleCmdFence, HleCmdReadback, HleCmdTex, HleCmdUpload, HleRect,
};
use crate::hle::mem::{Barrier, BarrierHost, GuestMem};
use crate::hle::ring::{Arena, ArenaAlloc, ArenaSlice, CmdProducer};
use crate::tex::{
    FMT_FLAG_DEPTH, FMT_FLAG_DXT, FMT_FLAG_LIN, FMT_FLAG_SWZ, FMT_FLAG_YUV, FmtInfo, ResDesc,
    ResInfo, ResKind, XFMT_A4R4G4B4, XFMT_A8R8G8B8, XFMT_DXT1, XFMT_DXT3, XFMT_DXT5,
    XFMT_LIN_A4R4G4B4, XFMT_LIN_A8B8G8R8, XFMT_LIN_A8R8G8B8, XFMT_LIN_B8G8R8A8, XFMT_LIN_R6G5B5,
    XFMT_LIN_R8G8B8A8, XFMT_LIN_X8R8G8B8, XFMT_P8, XFMT_R6G5B5, XFMT_UYVY, XFMT_YUY2, XgRect,
    fmt_info, res_data_pa, res_from_header, res_info, res_level, res_subresource,
    tex_expand_r6g5b5, unswizzle_box, unswizzle_rect, unswizzle_rect_p8,
};

// ---- NV2A / Xbox D3D primitive types (SET_BEGIN_END 1..10 + edge outlines) ----

/// Point list (`NV097_SET_BEGIN_END_OP_POINTS`).
pub const PT_POINTLIST: u32 = 1;
/// Line list.
pub const PT_LINELIST: u32 = 2;
/// Line loop (converted to a closed line strip).
pub const PT_LINELOOP: u32 = 3;
/// Line strip.
pub const PT_LINESTRIP: u32 = 4;
/// Triangle list.
pub const PT_TRIANGLELIST: u32 = 5;
/// Triangle strip.
pub const PT_TRIANGLESTRIP: u32 = 6;
/// Triangle fan.
pub const PT_TRIANGLEFAN: u32 = 7;
/// Quad list (converted to triangle list).
pub const PT_QUADLIST: u32 = 8;
/// Quad strip (same vertex order as triangle strip).
pub const PT_QUADSTRIP: u32 = 9;
/// Convex polygon (drawn as triangle fan or converted triangle list).
pub const PT_POLYGON: u32 = 10;
/// Quad list outline edges as lines (wireframe polygon mode).
pub const PT_QUADLIST_EDGES: u32 = 11;
/// Quad strip outline edges as lines (wireframe polygon mode).
pub const PT_QUADSTRIP_EDGES: u32 = 12;

// ---- Vulkan primitive topology codes (VkPrimitiveTopology) ----

/// `VK_PRIMITIVE_TOPOLOGY_POINT_LIST`.
pub const VT_POINTS: u32 = 0;
/// `VK_PRIMITIVE_TOPOLOGY_LINE_LIST`.
pub const VT_LINES: u32 = 1;
/// `VK_PRIMITIVE_TOPOLOGY_LINE_STRIP`.
pub const VT_LINE_STRIP: u32 = 2;
/// `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST`.
pub const VT_TRIS: u32 = 3;
/// `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP`.
pub const VT_TRI_STRIP: u32 = 4;
/// `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN`.
pub const VT_TRI_FAN: u32 = 5;

/// Whether the current target converts triangle fans and polygons into
/// triangle lists (`true` on Apple hosts where Metal lacks native fans).
pub const FANS_AS_LISTS: bool = cfg!(target_vendor = "apple");

/// Maps an NV2A primitive type (`1..=12`) to its Vulkan topology code, using
/// `fans_as_lists` to choose whether fans/polygons become triangle lists.
#[inline]
#[must_use]
pub const fn prim_topology_with_fans(pt: u32, fans_as_lists: bool) -> u32 {
    match pt {
        PT_POINTLIST => VT_POINTS,
        PT_LINELIST | PT_QUADLIST_EDGES | PT_QUADSTRIP_EDGES => VT_LINES,
        PT_LINELOOP | PT_LINESTRIP => VT_LINE_STRIP,
        PT_TRIANGLESTRIP | PT_QUADSTRIP => VT_TRI_STRIP,
        PT_TRIANGLEFAN | PT_POLYGON => {
            if fans_as_lists {
                VT_TRIS
            } else {
                VT_TRI_FAN
            }
        }
        _ => VT_TRIS,
    }
}

/// Maps an NV2A primitive type (`1..=12`) to its Vulkan topology code for the
/// current target host.
#[inline]
#[must_use]
pub const fn prim_topology(pt: u32) -> u32 {
    prim_topology_with_fans(pt, FANS_AS_LISTS)
}

/// Returns the converted index count for `n` input vertices/indices of
/// primitive type `pt`, with explicit `fans_as_lists` control.
#[inline]
#[must_use]
pub const fn prim_count_with_fans(pt: u32, n: u32, fans_as_lists: bool) -> u32 {
    match pt {
        PT_QUADLIST => (n / 4) * 6,
        PT_LINELOOP => {
            if n != 0 {
                n + 1
            } else {
                0
            }
        }
        PT_TRIANGLEFAN | PT_POLYGON if fans_as_lists => {
            if n >= 3 {
                (n - 2) * 3
            } else {
                0
            }
        }
        PT_QUADLIST_EDGES => (n / 4) * 8,
        PT_QUADSTRIP_EDGES => {
            if n >= 4 {
                (n / 2 - 1) * 8
            } else {
                0
            }
        }
        _ => n,
    }
}

/// Returns the converted index count for `n` input vertices/indices of
/// primitive type `pt` on the current target host.
#[inline]
#[must_use]
pub const fn prim_count(pt: u32, n: u32) -> u32 {
    prim_count_with_fans(pt, n, FANS_AS_LISTS)
}

/// Returns `true` if `pt` requires rewritten index buffers, with explicit
/// `fans_as_lists` control.
#[inline]
#[must_use]
pub const fn prim_converted_with_fans(pt: u32, fans_as_lists: bool) -> bool {
    matches!(pt, PT_QUADLIST | PT_LINELOOP | PT_QUADLIST_EDGES | PT_QUADSTRIP_EDGES)
        || (fans_as_lists && matches!(pt, PT_TRIANGLEFAN | PT_POLYGON))
}

/// Returns `true` if `pt` requires rewritten index buffers on the current
/// target host.
#[inline]
#[must_use]
pub const fn prim_converted(pt: u32) -> bool {
    prim_converted_with_fans(pt, FANS_AS_LISTS)
}

/// Writes converted 16-bit indices for primitive `pt` into `out` (rebased by
/// subtracting `base`), returning the number of indices written.
///
/// When `input` is `None`, vertex indices `0..n` are generated implicitly.
pub fn prim_indices_with_fans(
    pt: u32,
    input: Option<&[u16]>,
    n: u32,
    base: u32,
    fans_as_lists: bool,
    out: &mut [u16],
) -> usize {
    let idx = |i: u32| -> u16 {
        let raw = match input {
            Some(s) => u32::from(s[i as usize]),
            None => i,
        };
        raw.wrapping_sub(base) as u16
    };

    let mut pos = 0usize;
    let mut push = |v: u16| {
        out[pos] = v;
        pos += 1;
    };

    if pt == PT_QUADLIST {
        let mut q = 0u32;
        while q + 3 < n {
            let v0 = idx(q);
            let v1 = idx(q + 1);
            let v2 = idx(q + 2);
            let v3 = idx(q + 3);
            push(v0);
            push(v1);
            push(v2);
            push(v0);
            push(v2);
            push(v3);
            q += 4;
        }
        return pos;
    }

    if fans_as_lists && matches!(pt, PT_TRIANGLEFAN | PT_POLYGON) {
        let mut i = 0u32;
        while i + 2 < n {
            push(idx(i + 1));
            push(idx(i + 2));
            push(idx(0));
            i += 1;
        }
        return pos;
    }

    if matches!(pt, PT_QUADLIST_EDGES | PT_QUADSTRIP_EDGES) {
        let strip = pt == PT_QUADSTRIP_EDGES;
        let step = if strip { 2 } else { 4 };
        let mut q = 0u32;
        while q + 3 < n {
            let v =
                [q, q + 1, if strip { q + 3 } else { q + 2 }, if strip { q + 2 } else { q + 3 }];
            for e in 0..4usize {
                push(idx(v[e]));
                push(idx(v[(e + 1) & 3]));
            }
            q += step;
        }
        return pos;
    }

    for i in 0..n {
        push(idx(i));
    }
    if pt == PT_LINELOOP && n != 0 {
        push(idx(0));
    }
    pos
}

/// Writes converted 16-bit indices for primitive `pt` into `out` for the
/// current target host, returning the number of indices written.
pub fn prim_indices(pt: u32, input: Option<&[u16]>, n: u32, base: u32, out: &mut [u16]) -> usize {
    prim_indices_with_fans(pt, input, n, base, FANS_AS_LISTS, out)
}

// ---- Texture unpacking and format helpers ----

/// Computes `(total_bytes, row_bytes)` for one tightly packed 2D level of size
/// `w x h` in format `fi`.
#[inline]
#[must_use]
pub const fn level_bytes(fi: FmtInfo, w: u32, h: u32) -> (u32, u32) {
    if (fi.flags & FMT_FLAG_DXT) != 0 {
        let bw = w.div_ceil(4);
        let bh = h.div_ceil(4);
        let bb = (fi.bpp as u32) * 2; // 8 (DXT1) or 16 (DXT3/DXT5)
        let row = bw * bb;
        (row * bh, row)
    } else {
        let row = w * (fi.bpp as u32) / 8;
        (row * h, row)
    }
}

#[inline]
const fn rgb565(c: u16) -> u32 {
    let r = ((c >> 11) & 31) as u32;
    let g = ((c >> 5) & 63) as u32;
    let b = (c & 31) as u32;
    (((r << 3) | (r >> 2)) << 16) | (((g << 2) | (g >> 4)) << 8) | ((b << 3) | (b >> 2))
}

#[inline]
const fn mix565(a: u32, b: u32, wa: u32, wb: u32, div: u32) -> u32 {
    let mut o = 0u32;
    let mut sh = 0u32;
    while sh < 24 {
        let ca = (a >> sh) & 0xFF;
        let cb = (b >> sh) & 0xFF;
        o |= ((ca * wa + cb * wb) / div) << sh;
        sh += 8;
    }
    o
}

fn dxt_block(xfmt: u32, s: &[u8], bx: u32, by: u32, w: u32, h: u32, out: &mut [u32]) {
    let cb = if xfmt == XFMT_DXT1 { s } else { &s[8..] };
    let c0 = u16::from_le_bytes([cb[0], cb[1]]);
    let c1 = u16::from_le_bytes([cb[2], cb[3]]);
    let idx = u32::from_le_bytes([cb[4], cb[5], cb[6], cb[7]]);
    let four = xfmt != XFMT_DXT1 || c0 > c1;
    let p0 = rgb565(c0);
    let p1 = rgb565(c1);
    let pal = [
        p0,
        p1,
        if four { mix565(p0, p1, 2, 1, 3) } else { mix565(p0, p1, 1, 1, 2) },
        if four { mix565(p0, p1, 1, 2, 3) } else { 0 },
    ];

    let mut alpha = [255u8; 16];
    if xfmt == XFMT_DXT3 {
        for (i, a) in alpha.iter_mut().enumerate() {
            let v = (s[i / 2] >> (4 * (i & 1))) & 15;
            *a = (v << 4) | v;
        }
    } else if xfmt == XFMT_DXT5 {
        let a0 = u32::from(s[0]);
        let a1 = u32::from(s[1]);
        let mut ap = [0u8; 8];
        ap[0] = a0 as u8;
        ap[1] = a1 as u8;
        for (i, slot) in ap.iter_mut().enumerate().skip(2) {
            let iu = i as u32;
            *slot = if a0 > a1 {
                (((8 - iu) * a0 + (iu - 1) * a1) / 7) as u8
            } else if i < 6 {
                (((6 - iu) * a0 + (iu - 1) * a1) / 5) as u8
            } else if i == 6 {
                0
            } else {
                255
            };
        }
        let mut bits = 0u64;
        for i in 0..6usize {
            bits |= u64::from(s[2 + i]) << (8 * i);
        }
        for (i, a) in alpha.iter_mut().enumerate() {
            *a = ap[((bits >> (3 * i)) & 7) as usize];
        }
    } else if !four {
        for (i, a) in alpha.iter_mut().enumerate() {
            if ((idx >> (2 * i)) & 3) == 3 {
                *a = 0;
            }
        }
    }

    for (i, &a) in alpha.iter().enumerate() {
        let x = bx * 4 + ((i as u32) & 3);
        let y = by * 4 + ((i as u32) / 4);
        if x < w && y < h {
            out[(y * w + x) as usize] = pal[((idx >> (2 * i)) & 3) as usize] | (u32::from(a) << 24);
        }
    }
}

/// Decodes a DXT1, DXT3, or DXT5 2D image (`d = 1`) or NV2A 4-slice-grouped
/// volume (`d > 1`) into `A8R8G8B8` `u32` texels.
pub fn dxt_volume_decode(xfmt: u32, src: &[u8], w: u32, h: u32, d: u32, out: &mut [u32]) {
    let bb = if xfmt == XFMT_DXT1 { 8usize } else { 16usize };
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let slice_len = (w as usize) * (h as usize);
    let mut off = 0usize;
    let mut z0 = 0u32;
    while z0 < d {
        let z1 = d.min(z0 + 4);
        for by in 0..bh {
            for bx in 0..bw {
                for z in z0..z1 {
                    let z_off = (z as usize) * slice_len;
                    dxt_block(
                        xfmt,
                        &src[off..off + bb],
                        bx,
                        by,
                        w,
                        h,
                        &mut out[z_off..z_off + slice_len],
                    );
                    off += bb;
                }
            }
        }
        z0 += 4;
    }
}

/// Detects a DXT1 volume whose 16-byte block pairs are actually DXT3 blocks
/// (opaque `0xFF * 8` alpha block followed by a colour block, at half depth),
/// as used for Fable's fog volume.
#[must_use]
pub fn dxt1_holds_dxt3(src: &[u8], w: u32, h: u32, d: u32) -> bool {
    const FF8: [u8; 8] = [0xFF; 8];
    let n = (w.div_ceil(4) as usize) * (h.div_ceil(4) as usize) * (d as usize) / 2;
    if src.len() < n * 16 {
        return false;
    }
    let mut has_colour = false;
    for i in 0..n {
        let unit = &src[i * 16..(i + 1) * 16];
        if unit[..8] != FF8 {
            return false;
        }
        if unit[8..16] != FF8 {
            has_colour = true;
        }
    }
    has_colour
}

/// Expands `A4R4G4B4` 16-bit texels into `A8R8G8B8` `u32` texels (`n * 17` per
/// nibble) for GPUs lacking native 4444 texture formats.
pub fn expand_4444(src: &[u16], out: &mut [u32]) {
    for (&c, dst) in src.iter().zip(out.iter_mut()) {
        let c = u32::from(c);
        let x = (c & 0xF) | ((c & 0xF0) << 4) | ((c & 0xF00) << 8) | ((c & 0xF000) << 12);
        *dst = x | (x << 4);
    }
}

#[inline]
const fn clip8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let v = CACHED.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::arch::is_x86_feature_detected!("avx2");
    CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

/// Converts 8 packed `YUY2` (`uyvy = false`) or `UYVY` (`uyvy = true`) pixel
/// pairs (16 pixels, 32 source bytes) into 64 `B8G8R8A8` bytes using AVX2.
///
/// # Safety
///
/// Caller must ensure AVX2 is available, `src` is valid for 32 readable bytes,
/// and `dst` is valid for 64 writable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn yuv_convert_16px_avx2(src: *const u8, dst: *mut u8, uyvy: bool) {
    use std::arch::x86_64::*;

    // Load 32 bytes = 8 pairs = 16 pixels: [p0..p3 | p4..p7].
    // SAFETY: caller verified 32 readable bytes at `src`.
    let raw = unsafe { _mm256_loadu_si256(src.cast::<__m256i>()) };

    let (y_shuf, uv_shuf) = if uyvy {
        // UYVY: [U0, Y0, V0, Y1, U2, Y2, V2, Y3, ...]
        (
            _mm256_setr_epi8(
                1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1, 1, 3, 5, 7, 9, 11, 13,
                15, -1, -1, -1, -1, -1, -1, -1, -1,
            ),
            _mm256_setr_epi8(
                0, 0, 4, 4, 8, 8, 12, 12, 2, 2, 6, 6, 10, 10, 14, 14, 0, 0, 4, 4, 8, 8, 12, 12, 2,
                2, 6, 6, 10, 10, 14, 14,
            ),
        )
    } else {
        // YUY2: [Y0, U0, Y1, V0, Y2, U2, Y3, V2, ...]
        (
            _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12,
                14, -1, -1, -1, -1, -1, -1, -1, -1,
            ),
            _mm256_setr_epi8(
                1, 1, 5, 5, 9, 9, 13, 13, 3, 3, 7, 7, 11, 11, 15, 15, 1, 1, 5, 5, 9, 9, 13, 13, 3,
                3, 7, 7, 11, 11, 15, 15,
            ),
        )
    };

    // Pack the 16 Y bytes into the low 128 bits, and 16 U / 16 V bytes into 128-bit lanes.
    let y_packed = _mm256_shuffle_epi8(raw, y_shuf);
    let y_lo8 = _mm256_castsi256_si128(y_packed);
    let y_hi8 = _mm256_extracti128_si256(y_packed, 1);
    let y_16 = _mm_unpacklo_epi64(y_lo8, y_hi8);

    let uv_packed = _mm256_shuffle_epi8(raw, uv_shuf);
    let uv_lo = _mm256_castsi256_si128(uv_packed);
    let uv_hi = _mm256_extracti128_si256(uv_packed, 1);
    let u_16 = _mm_unpacklo_epi64(uv_lo, uv_hi);
    let v_16 = _mm_unpackhi_epi64(uv_lo, uv_hi);

    // Zero-extend to 16-bit signed integers (exact same range as scalar i32).
    let y16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(y_16), _mm256_set1_epi16(16));
    let u16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(u_16), _mm256_set1_epi16(128));
    let v16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(v_16), _mm256_set1_epi16(128));

    // BT.601 integer math in 32-bit lanes for exact parity with scalar `yuv_convert`.
    let k298 = _mm256_set1_epi32(298);
    let k516 = _mm256_set1_epi32(516);
    let km100 = _mm256_set1_epi32(-100);
    let km208 = _mm256_set1_epi32(-208);
    let k409 = _mm256_set1_epi32(409);
    let k128 = _mm256_set1_epi32(128);

    let y_lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(y16));
    let y_hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(y16, 1));
    let u_lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(u16));
    let u_hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(u16, 1));
    let v_lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v16));
    let v_hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v16, 1));

    let c_lo = _mm256_add_epi32(_mm256_mullo_epi32(y_lo32, k298), k128);
    let c_hi = _mm256_add_epi32(_mm256_mullo_epi32(y_hi32, k298), k128);

    let b_lo = _mm256_srai_epi32(_mm256_add_epi32(c_lo, _mm256_mullo_epi32(u_lo32, k516)), 8);
    let b_hi = _mm256_srai_epi32(_mm256_add_epi32(c_hi, _mm256_mullo_epi32(u_hi32, k516)), 8);

    let g_lo = _mm256_srai_epi32(
        _mm256_add_epi32(
            _mm256_add_epi32(c_lo, _mm256_mullo_epi32(u_lo32, km100)),
            _mm256_mullo_epi32(v_lo32, km208),
        ),
        8,
    );
    let g_hi = _mm256_srai_epi32(
        _mm256_add_epi32(
            _mm256_add_epi32(c_hi, _mm256_mullo_epi32(u_hi32, km100)),
            _mm256_mullo_epi32(v_hi32, km208),
        ),
        8,
    );

    let r_lo = _mm256_srai_epi32(_mm256_add_epi32(c_lo, _mm256_mullo_epi32(v_lo32, k409)), 8);
    let r_hi = _mm256_srai_epi32(_mm256_add_epi32(c_hi, _mm256_mullo_epi32(v_hi32, k409)), 8);

    // Pack 32-bit signed -> 16-bit signed -> 8-bit unsigned (saturated to 0..255).
    // Note: `_mm256_packs_epi32` operates per 128-bit lane, so fix lane order via permute4x64.
    let b16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(b_lo, b_hi), 0xD8);
    let g16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(g_lo, g_hi), 0xD8);
    let r16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r_lo, r_hi), 0xD8);

    let b8 = _mm_packus_epi16(_mm256_castsi256_si128(b16), _mm256_extracti128_si256(b16, 1));
    let g8 = _mm_packus_epi16(_mm256_castsi256_si128(g16), _mm256_extracti128_si256(g16, 1));
    let r8 = _mm_packus_epi16(_mm256_castsi256_si128(r16), _mm256_extracti128_si256(r16, 1));
    let a8 = _mm_set1_epi8(-1);

    // Interleave B, G, R, A into 16 BGRA pixels (64 bytes).
    let bg_lo = _mm_unpacklo_epi8(b8, g8);
    let bg_hi = _mm_unpackhi_epi8(b8, g8);
    let ra_lo = _mm_unpacklo_epi8(r8, a8);
    let ra_hi = _mm_unpackhi_epi8(r8, a8);

    let px0 = _mm_unpacklo_epi16(bg_lo, ra_lo);
    let px1 = _mm_unpackhi_epi16(bg_lo, ra_lo);
    let px2 = _mm_unpacklo_epi16(bg_hi, ra_hi);
    let px3 = _mm_unpackhi_epi16(bg_hi, ra_hi);

    // SAFETY: caller verified 64 writable bytes at `dst`.
    unsafe {
        _mm_storeu_si128(dst.cast::<__m128i>(), px0);
        _mm_storeu_si128(dst.add(16).cast::<__m128i>(), px1);
        _mm_storeu_si128(dst.add(32).cast::<__m128i>(), px2);
        _mm_storeu_si128(dst.add(48).cast::<__m128i>(), px3);
    }
}

/// Converts packed `YUY2` (`uyvy = false`) or `UYVY` (`uyvy = true`) BT.601
/// video-range texels into tightly packed `B8G8R8A8` bytes (`w * h * 4`).
pub fn yuv_convert(src: &[u8], pitch: u32, w: u32, h: u32, uyvy: bool, dst: &mut [u8]) {
    let pitch_sz = pitch as usize;
    let w_even = (w as usize) & !1;
    let dst_row_len = (w as usize) * 4;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();

    for y in 0..h as usize {
        let row_src = &src[y * pitch_sz..y * pitch_sz + w_even * 2];
        let row_dst = &mut dst[y * dst_row_len..y * dst_row_len + w_even * 4];
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut x = 0usize;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            while x + 16 <= w_even {
                // SAFETY: `use_avx2` verified AVX2; `x + 16 <= w_even` ensures
                // `row_src` has 32 bytes from `x * 2` and `row_dst` has 64 bytes from `x * 4`.
                unsafe {
                    yuv_convert_16px_avx2(
                        row_src.as_ptr().add(x * 2),
                        row_dst.as_mut_ptr().add(x * 4),
                        uyvy,
                    );
                }
                x += 16;
            }
        }

        let tail_src = &row_src[x * 2..];
        let tail_dst = &mut row_dst[x * 4..];
        if uyvy {
            for (l, q) in tail_src.as_chunks::<4>().0.iter().zip(tail_dst.as_chunks_mut::<8>().0) {
                let u = i32::from(l[0]) - 128;
                let y0 = i32::from(l[1]) - 16;
                let v = i32::from(l[2]) - 128;
                let y1 = i32::from(l[3]) - 16;
                let bu = 516 * u + 128;
                let guv = -100 * u - 208 * v + 128;
                let rv = 409 * v + 128;
                let c0 = 298 * y0;
                q[0] = clip8((c0 + bu) >> 8);
                q[1] = clip8((c0 + guv) >> 8);
                q[2] = clip8((c0 + rv) >> 8);
                q[3] = 255;
                let c1 = 298 * y1;
                q[4] = clip8((c1 + bu) >> 8);
                q[5] = clip8((c1 + guv) >> 8);
                q[6] = clip8((c1 + rv) >> 8);
                q[7] = 255;
            }
        } else {
            for (l, q) in tail_src.as_chunks::<4>().0.iter().zip(tail_dst.as_chunks_mut::<8>().0) {
                let y0 = i32::from(l[0]) - 16;
                let u = i32::from(l[1]) - 128;
                let y1 = i32::from(l[2]) - 16;
                let v = i32::from(l[3]) - 128;
                let bu = 516 * u + 128;
                let guv = -100 * u - 208 * v + 128;
                let rv = 409 * v + 128;
                let c0 = 298 * y0;
                q[0] = clip8((c0 + bu) >> 8);
                q[1] = clip8((c0 + guv) >> 8);
                q[2] = clip8((c0 + rv) >> 8);
                q[3] = 255;
                let c1 = 298 * y1;
                q[4] = clip8((c1 + bu) >> 8);
                q[5] = clip8((c1 + guv) >> 8);
                q[6] = clip8((c1 + rv) >> 8);
                q[7] = 255;
            }
        }
    }
}

fn desc_of_hdr(hdr: [u32; 6]) -> Option<(ResDesc, ResInfo)> {
    let mut desc = res_from_header(hdr[0], hdr[3], hdr[4])?;
    if hdr[5] != 0 {
        desc.pitch = hdr[5];
    }
    let ri = res_info(&desc)?;
    Some((desc, ri))
}

/// Returns the guest memory byte span occupied by the texture described by
/// 5-dword XDK header `h5`, or `0` if invalid.
#[must_use]
pub fn tex_bytes(h5: [u32; 5]) -> u32 {
    tex_bytes_hdr([h5[0], h5[1], h5[2], h5[3], h5[4], 0])
}

/// Returns the guest memory byte span occupied by the texture described by
/// 6-dword header `hdr` (where `hdr[5]` overrides the linear row pitch in bytes
/// when nonzero), or `0` if invalid.
#[must_use]
pub fn tex_bytes_hdr(hdr: [u32; 6]) -> u32 {
    desc_of_hdr(hdr).map_or(0, |(_, ri)| ri.bytes)
}

/// Returns the 4-byte channel map (`HleCmdZRead::map`) for reading a `D24S8`
/// depth buffer as 32-bit linear colour format `xfmt`, or `None` for other
/// formats.
#[must_use]
pub const fn zread_map(xfmt: u32) -> Option<[u8; 4]> {
    match xfmt {
        XFMT_LIN_A8R8G8B8 => Some([2, 1, 0, 3]),
        XFMT_LIN_X8R8G8B8 => Some([2, 1, 0, 4]),
        XFMT_LIN_A8B8G8R8 => Some([0, 1, 2, 3]),
        XFMT_LIN_B8G8R8A8 => Some([1, 2, 3, 0]),
        XFMT_LIN_R8G8B8A8 => Some([3, 2, 1, 0]),
        _ => None,
    }
}

// ---- Stateful resource / arena staging coordinator ----

/// Back-end capabilities relevant to push-buffer resource preparation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbResCaps {
    /// Device supports hardware BC1/BC2/BC3 (DXT) texture decompression.
    pub bc: bool,
    /// Device supports native `A4R4G4B4` textures.
    pub x4444: bool,
    /// Guest RAM is imported as a zero-copy GPU buffer.
    pub zero_copy: bool,
    /// A dedicated host-cached landing buffer exists for readbacks.
    pub has_landing_buf: bool,
}

/// Timeline and readback landing hooks used by [`PbRes`].
pub trait PbResHost {
    /// Latest timeline value completed on the GPU.
    fn tl_completed(&self) -> u64;

    /// Waits until timeline value `value` has completed on the GPU.
    fn tl_wait(&self, value: u64);

    /// Registers a landing copy from landing/arena offset `fb_off` to guest PA
    /// `pa` (`len` bytes) when timeline `value` completes.
    fn tl_land(&self, value: u64, fb_off: u32, pa: u32, len: u32) -> bool;

    /// Device capabilities affecting texture conversion and readback staging.
    fn caps(&self) -> PbResCaps;
}

/// Borrowed staging resources passed into [`PbRes`] texture and surface
/// upload operations.
pub struct PbResIo<'a> {
    /// Producer-side upload staging arena.
    pub arena: &'a mut Arena,
    /// Front-end command ring producer.
    pub fe: &'a mut CmdProducer,
    /// Checked view of guest physical RAM.
    pub mem: &'a GuestMem,
    /// Timeline and capability callbacks.
    pub host: &'a dyn PbResHost,
}

/// Destination surface and linear guest source span for [`PbRes::res_upload`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadTarget {
    /// Destination render-target surface object ID.
    pub id: u32,
    /// Guest physical address of the linear source surface.
    pub pa: u32,
    /// Source row pitch in bytes.
    pub pitch: u32,
}

/// Push-buffer resource stager managing arena holds, texture uploads, CPU row
/// uploads, and readback landing allocations.
#[derive(Clone, Debug, Default)]
pub struct PbRes {
    hold: Option<u64>,
    hold_made: u64,
    scratch: Vec<u8>,
}

impl PbRes {
    /// Creates a new push-buffer resource stager.
    #[must_use]
    pub const fn new() -> Self {
        Self { hold: None, hold_made: 0, scratch: Vec::new() }
    }

    fn stage_scratch(&mut self, mem: &GuestMem, pa: u32, len: usize) -> bool {
        if self.scratch.len() < len {
            self.scratch.resize(len, 0);
        }
        mem.read_bytes(pa, &mut self.scratch[..len])
    }

    /// Begins (`on = true`) or ends (`on = false`) a draw arena hold so blocks
    /// allocated while assembling a draw are never retired before the draw's
    /// command is emitted.
    pub fn arena_hold(&mut self, on: bool, arena: &mut Arena, last_value: u64) {
        if on {
            self.hold = Some(last_value + 1);
            self.hold_made = arena.mark();
            return;
        }
        let Some(hold) = self.hold.take() else {
            return;
        };
        let v = last_value + 1;
        if v > hold {
            arena.retag(self.hold_made, v);
        }
        arena.coalesce();
    }

    /// Allocates `len` bytes aligned to `align` from an [`ArenaAlloc`], kicking
    /// and waiting on the GPU if the ring is full.
    pub fn ring_alloc(
        &mut self,
        alloc: &mut ArenaAlloc,
        is_main_arena: bool,
        len: u32,
        align: u32,
        fe: &mut CmdProducer,
        host: &dyn PbResHost,
    ) -> Option<u32> {
        let mut kicks = 0u32;
        while kicks < 2 {
            let done = host.tl_completed();
            if is_main_arena
                && let Some(hold) = self.hold
                && done >= hold
            {
                let next = fe.last_value() + 1;
                self.hold = Some(next);
                alloc.retag(self.hold_made, next);
            }
            alloc.retire(done);
            if let Some(off) = alloc.alloc(len, align, fe.last_value() + 1) {
                return Some(off);
            }
            let mut v = alloc.oldest();
            if v == 0 || v > fe.last_value() {
                v = fe.next_value();
                let _ = fe.reserve(HleCmd::Kick(HleCmdFence { value: v }));
                fe.commit();
                kicks += 1;
            }
            host.tl_wait(v);
        }
        None
    }

    fn alloc_arena(
        &mut self,
        len: u32,
        align: u32,
        arena: &mut Arena,
        fe: &mut CmdProducer,
        host: &dyn PbResHost,
    ) -> Option<ArenaSlice> {
        let mut kicks = 0u32;
        while kicks < 2 {
            let done = host.tl_completed();
            if let Some(hold) = self.hold
                && done >= hold
            {
                let next = fe.last_value() + 1;
                self.hold = Some(next);
                arena.retag(self.hold_made, next);
            }
            arena.retire(done);
            if let Some(slice) = arena.alloc(len, align, fe.last_value() + 1) {
                return Some(slice);
            }
            let mut v = arena.oldest();
            if v == 0 || v > fe.last_value() {
                v = fe.next_value();
                let _ = fe.reserve(HleCmd::Kick(HleCmdFence { value: v }));
                fe.commit();
                kicks += 1;
            }
            host.tl_wait(v);
        }
        None
    }

    /// Allocates 256-byte-aligned staging space in `arena` for the next
    /// submission.
    pub fn alloc(
        &mut self,
        len: u32,
        arena: &mut Arena,
        fe: &mut CmdProducer,
        host: &dyn PbResHost,
    ) -> Option<ArenaSlice> {
        self.alloc_arena(len, 256, arena, fe, host)
    }

    /// Allocates 16-byte-aligned staging space in `arena` (for indices and
    /// packed textures).
    pub fn alloc16(
        &mut self,
        len: u32,
        arena: &mut Arena,
        fe: &mut CmdProducer,
        host: &dyn PbResHost,
    ) -> Option<ArenaSlice> {
        self.alloc_arena(len, 16, arena, fe, host)
    }

    /// Stages the texels described by 5-dword header `h5` (with optional `pal`
    /// for `P8`) into `io.arena` and reserves an [`HleCmd::Tex`] for object
    /// `id`.
    ///
    /// Returns `Some(guest_bytes)` on success or `None` if unsupported or out
    /// of bounds/arena space.
    pub fn tex_define(
        &mut self,
        id: u32,
        h5: [u32; 5],
        pal: &[u32],
        io: &mut PbResIo<'_>,
    ) -> Option<u32> {
        self.tex_define_hdr(id, [h5[0], h5[1], h5[2], h5[3], h5[4], 0], pal, io)
    }

    /// Stages the texels described by 6-dword header `hdr` (`hdr[5]` = exact
    /// linear row pitch in bytes when nonzero, with optional `pal` for `P8`)
    /// into `io.arena` and reserves an [`HleCmd::Tex`] for object `id`.
    ///
    /// Returns `Some(guest_bytes)` on success or `None` if unsupported or out
    /// of bounds/arena space.
    pub fn tex_define_hdr(
        &mut self,
        id: u32,
        hdr: [u32; 6],
        pal: &[u32],
        io: &mut PbResIo<'_>,
    ) -> Option<u32> {
        let (desc, ri) = desc_of_hdr(hdr)?;
        if !matches!(
            desc.kind,
            ResKind::Texture | ResKind::Cube | ResKind::Surface | ResKind::Volume
        ) {
            return None;
        }

        let h5 = [hdr[0], hdr[1], hdr[2], hdr[3], hdr[4]];
        if matches!(desc.fmt, XFMT_YUY2 | XFMT_UYVY) {
            return self.yuv_define(id, h5, &desc, io).then_some(ri.bytes);
        }

        self.tex_define_inner(id, h5, &desc, &ri, pal, io).then_some(ri.bytes)
    }

    fn yuv_define(&mut self, id: u32, h5: [u32; 5], desc: &ResDesc, io: &mut PbResIo<'_>) -> bool {
        if desc.w < 2 {
            return false;
        }
        let Some(sub) = res_subresource(desc, 0, 0) else {
            return false;
        };
        let src_bytes = (sub.pitch as usize).saturating_mul(desc.h as usize);
        if !self.stage_scratch(io.mem, res_data_pa(h5[1]).wrapping_add(sub.offset), src_bytes) {
            return false;
        }
        let total = desc.w.saturating_mul(desc.h).saturating_mul(4);
        let Some(slice) = self.alloc16(total, io.arena, io.fe, io.host) else {
            return false;
        };
        let Some(dst) = io.arena.slice_mut(slice) else {
            return false;
        };
        yuv_convert(
            &self.scratch[..src_bytes],
            sub.pitch,
            desc.w,
            desc.h,
            desc.fmt == XFMT_UYVY,
            dst,
        );
        let _ = io.fe.reserve(HleCmd::Tex(HleCmdTex {
            id,
            xfmt: XFMT_LIN_A8R8G8B8,
            src_xfmt: desc.fmt,
            w: desc.w,
            h: desc.h,
            d: 1,
            levels: 1,
            faces: 1,
            arena_off: slice.off,
            arena_len: total,
        }));
        true
    }

    fn tex_define_inner(
        &mut self,
        id: u32,
        h5: [u32; 5],
        desc: &ResDesc,
        ri: &ResInfo,
        pal: &[u32],
        io: &mut PbResIo<'_>,
    ) -> bool {
        let Some(fi) = fmt_info(desc.fmt) else {
            return false;
        };
        let p8 = desc.fmt == XFMT_P8;
        if (fi.flags & (FMT_FLAG_YUV | FMT_FLAG_DEPTH)) != 0 || (p8 && pal.is_empty()) {
            return false;
        }

        let src_len = ri.bytes as usize;
        if !self.stage_scratch(io.mem, res_data_pa(h5[1]), src_len) {
            return false;
        }

        let caps = io.host.caps();
        let vol = desc.kind == ResKind::Volume;
        let dxtd = (fi.flags & FMT_FLAG_DXT) != 0 && (vol || !caps.bc);
        let x4444 = matches!(desc.fmt, XFMT_A4R4G4B4 | XFMT_LIN_A4R4G4B4) && !caps.x4444;
        let r655 = matches!(desc.fmt, XFMT_R6G5B5 | XFMT_LIN_R6G5B5);
        let x16 = x4444 || r655;

        let oxfmt = if p8 || dxtd {
            XFMT_A8R8G8B8
        } else if x16 {
            if (fi.flags & FMT_FLAG_LIN) != 0 { XFMT_LIN_A8R8G8B8 } else { XFMT_A8R8G8B8 }
        } else {
            desc.fmt
        };
        let Some(ofi) = fmt_info(oxfmt) else {
            return false;
        };

        let faces = if desc.kind == ResKind::Cube { 6u32 } else { 1u32 };
        let levels = ri.levels.max(1);
        let mut depth = if vol { desc.d.max(1) } else { 1 };
        let mut vfmt = desc.fmt;

        if vol
            && desc.fmt == XFMT_DXT1
            && levels == 1
            && faces == 1
            && depth >= 2
            && (depth & 1) == 0
        {
            let min_bytes = desc.w.div_ceil(4) * desc.h.div_ceil(4) * depth * 8;
            if ri.bytes >= min_bytes
                && dxt1_holds_dxt3(&self.scratch[..src_len], desc.w, desc.h, depth)
            {
                vfmt = XFMT_DXT3;
                depth /= 2;
            }
        }

        let mut total64 = 0u64;
        for l in 0..levels {
            let (lvl, _) = level_bytes(ofi, (desc.w >> l).max(1), (desc.h >> l).max(1));
            total64 += u64::from(lvl) * u64::from((depth >> l).max(1));
        }
        total64 *= u64::from(faces);
        if total64 > (1u64 << 30) {
            return false;
        }
        let total = total64 as u32;
        let Some(slice) = self.alloc16(total, io.arena, io.fe, io.host) else {
            return false;
        };
        let Some(dst_all) = io.arena.slice_mut(slice) else {
            return false;
        };

        let mut pos = 0usize;
        for f in 0..faces {
            for l in 0..levels {
                let w = (desc.w >> l).max(1);
                let h = (desc.h >> l).max(1);
                let dd = (depth >> l).max(1);
                let (lvl_bytes, row) = level_bytes(ofi, w, h);
                let n = (lvl_bytes as usize) * (dd as usize);
                let Some(sub) = res_subresource(desc, f, l) else {
                    return false;
                };
                let s = &self.scratch[sub.offset as usize..src_len];
                let layout = res_level(desc, l);
                let img = XgRect { x: layout.border_offset, y: layout.border_offset, w, h };

                let dst = &mut dst_all[pos..pos + n];
                let mut t16 = if x16 {
                    vec![0u8; (w as usize) * 2 * (h as usize) * (dd as usize)]
                } else {
                    Vec::new()
                };
                let orow = if x16 { w * 2 } else { row };

                if dxtd && !vol {
                    let mut tmp = vec![0u32; (w as usize) * (h as usize)];
                    dxt_volume_decode(desc.fmt, s, w, h, 1, &mut tmp);
                    write_u32_le_slice(&tmp, dst);
                } else if vol {
                    if dxtd {
                        let mut tmp = vec![0u32; (w as usize) * (h as usize) * (dd as usize)];
                        dxt_volume_decode(vfmt, s, w, h, dd, &mut tmp);
                        write_u32_le_slice(&tmp, dst);
                    } else if p8 {
                        let mut idx = vec![0u8; (w as usize) * (h as usize) * (dd as usize)];
                        unswizzle_box(s, (w, h, dd), None, &mut idx, (w, w * h), (0, 0, 0), 1);
                        for (i, &pi) in idx.iter().enumerate() {
                            let c = pal.get(usize::from(pi)).copied().unwrap_or(0);
                            dst[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
                        }
                    } else {
                        let out = if x16 { t16.as_mut_slice() } else { &mut *dst };
                        unswizzle_box(
                            s,
                            (w, h, dd),
                            None,
                            out,
                            (orow, orow * h),
                            (0, 0, 0),
                            u32::from(fi.bpp / 8),
                        );
                    }
                } else if p8 {
                    unswizzle_rect_p8(
                        s,
                        (layout.width, layout.height),
                        Some(img),
                        pal,
                        dst,
                        row,
                        (0, 0),
                    );
                } else if (fi.flags & FMT_FLAG_SWZ) != 0 {
                    let out = if x16 { t16.as_mut_slice() } else { &mut *dst };
                    unswizzle_rect(
                        s,
                        (layout.width, layout.height),
                        Some(img),
                        out,
                        orow,
                        (0, 0),
                        u32::from(fi.bpp / 8),
                    );
                } else if (fi.flags & FMT_FLAG_DXT) != 0 {
                    if s.len() < n {
                        return false;
                    }
                    dst.copy_from_slice(&s[..n]);
                } else {
                    let out = if x16 { t16.as_mut_slice() } else { &mut *dst };
                    let sp = if sub.pitch != 0 { sub.pitch as usize } else { orow as usize };
                    let orow_sz = orow as usize;
                    for y in 0..h as usize {
                        let Some(src_row) =
                            y.checked_mul(sp).and_then(|o| s.get(o..o.saturating_add(orow_sz)))
                        else {
                            return false;
                        };
                        out[y * orow_sz..(y + 1) * orow_sz].copy_from_slice(src_row);
                    }
                }

                if h5[2] != 0 && !p8 && !dxtd && !x16 && (fi.flags & FMT_FLAG_DXT) == 0 {
                    if fi.bpp == 32 {
                        for chunk in dst.as_chunks_mut::<4>().0 {
                            let v = u32::from_le_bytes(*chunk) ^ h5[2];
                            *chunk = v.to_le_bytes();
                        }
                    } else if fi.bpp == 16 {
                        let xor16 = h5[2] as u16;
                        for chunk in dst.as_chunks_mut::<2>().0 {
                            let v = u16::from_le_bytes(*chunk) ^ xor16;
                            *chunk = v.to_le_bytes();
                        }
                    }
                }

                if x16 {
                    let nt = (w as usize) * (h as usize) * (dd as usize);
                    let mut src16 = Vec::with_capacity(nt);
                    for chunk in t16.as_chunks::<2>().0 {
                        src16.push(u16::from_le_bytes(*chunk));
                    }
                    let mut tmp = vec![0u32; nt];
                    if x4444 {
                        expand_4444(&src16, &mut tmp);
                    } else {
                        tex_expand_r6g5b5(&src16, h5[2], &mut tmp);
                    }
                    write_u32_le_slice(&tmp, dst);
                }

                pos += n;
            }
        }

        let _ = io.fe.reserve(HleCmd::Tex(HleCmdTex {
            id,
            xfmt: oxfmt,
            src_xfmt: desc.fmt,
            w: desc.w,
            h: desc.h,
            d: depth,
            levels,
            faces,
            arena_off: slice.off,
            arena_len: total,
        }));
        true
    }

    /// Converts a YUY2/UYVY video overlay surface into `B8G8R8A8` texels in
    /// `io.arena`, returning `Some((arena_off, w, h))`.
    pub fn overlay_upload(
        &mut self,
        h5: [u32; 5],
        io: &mut PbResIo<'_>,
    ) -> Option<(u32, u32, u32)> {
        self.overlay_upload_hdr([h5[0], h5[1], h5[2], h5[3], h5[4], 0], io)
    }

    /// Converts a YUY2/UYVY video overlay surface described by 6-dword header
    /// `hdr` (`hdr[5]` = exact linear row pitch in bytes when nonzero) into
    /// `B8G8R8A8` texels in `io.arena`, returning `Some((arena_off, w, h))`.
    pub fn overlay_upload_hdr(
        &mut self,
        hdr: [u32; 6],
        io: &mut PbResIo<'_>,
    ) -> Option<(u32, u32, u32)> {
        let (desc, _ri) = desc_of_hdr(hdr)?;
        if !matches!(desc.fmt, XFMT_YUY2 | XFMT_UYVY) || desc.w < 2 || desc.h == 0 {
            return None;
        }
        let sub = res_subresource(&desc, 0, 0)?;
        let src_bytes = (sub.pitch as usize).saturating_mul(desc.h as usize);
        if !self.stage_scratch(io.mem, res_data_pa(hdr[1]).wrapping_add(sub.offset), src_bytes) {
            return None;
        }
        let total = desc.w.saturating_mul(desc.h).saturating_mul(4);
        let slice = self.alloc16(total, io.arena, io.fe, io.host)?;
        let dst = io.arena.slice_mut(slice)?;
        yuv_convert(
            &self.scratch[..src_bytes],
            sub.pitch,
            desc.w,
            desc.h,
            desc.fmt == XFMT_UYVY,
            dst,
        );
        Some((slice.off, desc.w, desc.h))
    }

    /// Uploads CPU-written linear rows from `target` for `rects` into the
    /// destination surface, staging through `io.arena` when zero-copy is
    /// unavailable or the range is contended, and arming `barrier` for
    /// in-place reads.
    pub fn res_upload(
        &mut self,
        target: UploadTarget,
        rects: &[HleRect],
        pts: &[[i32; 2]],
        barrier: &Barrier,
        barrier_host: &dyn BarrierHost,
        io: &mut PbResIo<'_>,
    ) {
        let n = rects.len().min(pts.len());
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        let mut i = 0usize;
        let zero_copy = io.host.caps().zero_copy;

        while i < n {
            let i0 = i;
            let i1 = n.min(i0 + HLE_CMD_MAX_RECTS);
            let mut clo = u32::MAX;
            let mut chi = 0u32;
            for r in &rects[i0..i1] {
                let y1 = r.y1.max(0) as u32;
                let y2 = r.y2.max(0) as u32;
                clo = clo.min(target.pa.wrapping_add(y1.wrapping_mul(target.pitch)));
                chi = chi.max(target.pa.wrapping_add(y2.wrapping_mul(target.pitch)));
            }
            i = i1;
            if chi <= clo || !io.mem.contains(clo, chi - clo) {
                continue;
            }
            let span_len = chi - clo;
            let mut arena_field = 0u32;
            if !zero_copy || barrier.contended(clo, span_len) {
                let Some(slice) = self.alloc(span_len, io.arena, io.fe, io.host) else {
                    continue;
                };
                let Some(dst) = io.arena.slice_mut(slice) else {
                    continue;
                };
                if !io.mem.read_bytes(clo, dst) {
                    continue;
                }
                arena_field = slice.off + 1;
            }
            let mut cmd = HleCmdUpload {
                dst: target.id,
                pa: target.pa,
                pitch: target.pitch,
                lo: clo,
                arena: arena_field,
                nrects: 0,
                rect: [HleRect::default(); HLE_CMD_MAX_RECTS],
                x: [0; HLE_CMD_MAX_RECTS],
                y: [0; HLE_CMD_MAX_RECTS],
            };
            for j in i0..i1 {
                let k = cmd.nrects as usize;
                cmd.rect[k] = rects[j];
                cmd.x[k] = pts[j][0];
                cmd.y[k] = pts[j][1];
                cmd.nrects += 1;
            }
            let _ = io.fe.reserve(HleCmd::Upload(cmd));
            io.fe.commit();
            if arena_field == 0 {
                lo = lo.min(clo);
                hi = hi.max(chi);
            }
        }
        if hi > lo {
            barrier.arm(barrier_host, lo, hi - lo, io.fe.last_value() + 1);
        }
    }

    /// Reserves fallback buffer space (`offset + 1`, or `0` if none needed /
    /// full) for a direct readback when guest RAM is not GPU-writable.
    pub fn rb_fb(
        &mut self,
        len: u32,
        arena: &mut Arena,
        landing: Option<&mut ArenaAlloc>,
        fe: &mut CmdProducer,
        host: &dyn PbResHost,
    ) -> u32 {
        let caps = host.caps();
        if caps.zero_copy || len == 0 {
            return 0;
        }
        if caps.has_landing_buf
            && let Some(land) = landing
        {
            return self.ring_alloc(land, false, len, 256, fe, host).map_or(0, |o| o + 1);
        }
        self.alloc(len, arena, fe, host).map_or(0, |s| s.off + 1)
    }

    /// Reserves `len` bytes from the landing buffer (or `arena` when no
    /// separate landing buffer exists) for a packed readback, returning
    /// `offset + 1` or `0` on failure.
    pub fn land_alloc(
        &mut self,
        len: u32,
        arena: &mut Arena,
        landing: Option<&mut ArenaAlloc>,
        fe: &mut CmdProducer,
        host: &dyn PbResHost,
    ) -> u32 {
        if len == 0 {
            return 0;
        }
        if host.caps().has_landing_buf
            && let Some(land) = landing
        {
            return self.ring_alloc(land, false, len, 256, fe, host).map_or(0, |o| o + 1);
        }
        self.alloc(len, arena, fe, host).map_or(0, |s| s.off + 1)
    }

    /// Attaches fallback landing buffer `fb` (`offset + 1`) to `rb` and
    /// registers its completion copy at timeline `value`.
    pub fn rb_land(rb: &mut HleCmdReadback, fb: u32, len: u32, value: u64, host: &dyn PbResHost) {
        if fb != 0 && host.tl_land(value, fb - 1, rb.pa, len) {
            rb.fb = fb;
            rb.fb_len = len;
        }
    }
}

#[inline]
fn write_u32_le_slice(src: &[u32], dst: &mut [u8]) {
    for (&v, chunk) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
        *chunk = v.to_le_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_conversion_handles_quads_line_loops_edges_and_apple_fans() {
        // Quad list: 8 vertices -> 12 indices (two quads -> 4 triangles).
        assert_eq!(prim_topology(PT_QUADLIST), VT_TRIS);
        assert_eq!(prim_count(PT_QUADLIST, 8), 12);
        assert!(prim_converted(PT_QUADLIST));
        let mut out = [0u16; 12];
        let written = prim_indices(PT_QUADLIST, None, 8, 0, &mut out);
        assert_eq!(written, 12);
        assert_eq!(out, [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);

        // Line loop: closes back to vertex 0, rebased by -10.
        let inp = [10u16, 11, 12, 13];
        let mut line_out = [0u16; 5];
        assert_eq!(prim_indices(PT_LINELOOP, Some(&inp), 4, 10, &mut line_out), 5);
        assert_eq!(line_out, [0, 1, 2, 3, 0]);

        // Quad strip edges: 6 vertices -> 2 quads -> 16 line endpoints.
        assert_eq!(prim_count(PT_QUADSTRIP_EDGES, 6), 16);
        let mut edge_out = [0u16; 16];
        assert_eq!(prim_indices(PT_QUADSTRIP_EDGES, None, 6, 0, &mut edge_out), 16);
        assert_eq!(&edge_out[..8], &[0, 1, 1, 3, 3, 2, 2, 0]);
        assert_eq!(&edge_out[8..16], &[2, 3, 3, 5, 5, 4, 4, 2]);

        // Triangle fan with fans_as_lists = false vs true (Apple/MoltenVK).
        assert_eq!(prim_topology_with_fans(PT_TRIANGLEFAN, false), VT_TRI_FAN);
        assert!(!prim_converted_with_fans(PT_TRIANGLEFAN, false));
        assert_eq!(prim_topology_with_fans(PT_TRIANGLEFAN, true), VT_TRIS);
        assert!(prim_converted_with_fans(PT_TRIANGLEFAN, true));
        assert_eq!(prim_count_with_fans(PT_TRIANGLEFAN, 5, true), 9);
        let mut fan_out = [0u16; 9];
        assert_eq!(prim_indices_with_fans(PT_TRIANGLEFAN, None, 5, 0, true, &mut fan_out), 9);
        assert_eq!(fan_out, [1, 2, 0, 2, 3, 0, 3, 4, 0]);
    }

    #[test]
    fn texture_helpers_expand_4444_yuv_dxt1_as_dxt3_and_zread_maps() {
        // A4R4G4B4 -> A8R8G8B8
        let mut out32 = [0u32; 2];
        expand_4444(&[0xF841, 0x0000], &mut out32);
        assert_eq!(out32, [0xFF88_4411, 0x0000_0000]);

        // DXT1 volume holding DXT3 blocks (opaque 0xFF*8 + non-FF colour block).
        let mut vol = vec![0xFFu8; 32];
        vol[8] = 0x12;
        assert!(dxt1_holds_dxt3(&vol, 4, 4, 4));
        vol[0] = 0xFE;
        assert!(!dxt1_holds_dxt3(&vol, 4, 4, 4));

        // YUY2 pure white (Y=235, U=128, V=128) -> B=255, G=255, R=255, A=255.
        let yuy2 = [235u8, 128, 235, 128];
        let mut rgba = [0u8; 8];
        yuv_convert(&yuy2, 4, 2, 1, false, &mut rgba);
        assert_eq!(rgba, [255, 255, 255, 255, 255, 255, 255, 255]);

        // Wide YUY2 & UYVY rows exercise the 16-pixel AVX2 path + scalar tail.
        let w = 34u32;
        let h = 2u32;
        let pitch = w * 2;
        let mut src = vec![0u8; (pitch * h) as usize];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 37 + 19) & 0xFF) as u8;
        }
        for uyvy in [false, true] {
            let mut got = vec![0u8; (w * h * 4) as usize];
            yuv_convert(&src, pitch, w, h, uyvy, &mut got);
            for y in 0..h as usize {
                for x in (0..w as usize).step_by(2) {
                    let l = &src[y * pitch as usize + x * 2..][..4];
                    let y0 = i32::from(if uyvy { l[1] } else { l[0] }) - 16;
                    let y1 = i32::from(if uyvy { l[3] } else { l[2] }) - 16;
                    let u = i32::from(if uyvy { l[0] } else { l[1] }) - 128;
                    let v = i32::from(if uyvy { l[2] } else { l[3] }) - 128;
                    for (k, yk) in [y0, y1].into_iter().enumerate() {
                        let c = 298 * yk;
                        let exp = [
                            clip8((c + 516 * u + 128) >> 8),
                            clip8((c - 100 * u - 208 * v + 128) >> 8),
                            clip8((c + 409 * v + 128) >> 8),
                            255,
                        ];
                        let off = (y * w as usize + x + k) * 4;
                        assert_eq!(&got[off..off + 4], &exp, "uyvy={uyvy} x={} y={y}", x + k);
                    }
                }
            }
        }

        // Z-read channel maps.
        assert_eq!(zread_map(XFMT_LIN_A8R8G8B8), Some([2, 1, 0, 3]));
        assert_eq!(zread_map(XFMT_LIN_X8R8G8B8), Some([2, 1, 0, 4]));
        assert_eq!(zread_map(XFMT_LIN_R8G8B8A8), Some([3, 2, 1, 0]));
        assert_eq!(zread_map(XFMT_A8R8G8B8), None);
    }

    #[test]
    fn pbres_defines_swizzled_texture_and_handles_arena_hold_and_readback() {
        use std::sync::atomic::{AtomicU64, Ordering};

        use crate::hle::cmd::HleOp;
        use crate::hle::ring::cmd_ring;
        use crate::tex::{ResDesc, ResKind, swizzle_rect};

        struct MockResHost {
            completed: AtomicU64,
            caps: PbResCaps,
        }

        impl PbResHost for MockResHost {
            fn tl_completed(&self) -> u64 {
                self.completed.load(Ordering::Acquire)
            }
            fn tl_wait(&self, value: u64) {
                self.completed.fetch_max(value, Ordering::Release);
            }
            fn tl_land(&self, _value: u64, _fb_off: u32, _pa: u32, _len: u32) -> bool {
                true
            }
            fn caps(&self) -> PbResCaps {
                self.caps
            }
        }

        // Build a 4x4 swizzled A8R8G8B8 texture in guest RAM at PA 0x1000.
        let mut ram = vec![0u8; 64 * 1024];
        let mut linear = [0u8; 4 * 4 * 4];
        for i in 0..16u32 {
            linear[(i * 4) as usize..((i + 1) * 4) as usize]
                .copy_from_slice(&(0xFF00_0000 | i).to_le_bytes());
        }
        swizzle_rect(&linear, 16, None, &mut ram[0x1000..0x1040], (4, 4), (0, 0), 4);

        let mut desc = ResDesc::new(ResKind::Texture);
        desc.fmt = XFMT_A8R8G8B8;
        desc.w = 4;
        desc.h = 4;
        desc.levels = 1;
        let ri = res_info(&desc).expect("res_info");
        let h5 = [ri.common, 0x1000, 0, ri.format, ri.size];
        assert_eq!(tex_bytes(h5), 64);

        // SAFETY: `ram` lives for the entire test with exclusive access.
        let mem = unsafe { GuestMem::new(ram.as_mut_ptr(), ram.len(), 0) };
        let (mut arena, reader) = Arena::new(4096);
        let (mut prod, mut cons) = cmd_ring(16);
        let host = MockResHost {
            completed: AtomicU64::new(0),
            caps: PbResCaps { bc: true, x4444: true, zero_copy: false, has_landing_buf: false },
        };
        let mut pbres = PbRes::new();

        pbres.arena_hold(true, &mut arena, prod.last_value());
        let bytes = {
            let mut io = PbResIo { arena: &mut arena, fe: &mut prod, mem: &mem, host: &host };
            pbres.tex_define(42, h5, &[], &mut io).expect("tex_define")
        };
        assert_eq!(bytes, 64);
        pbres.arena_hold(false, &mut arena, prod.last_value());
        prod.commit();

        let cmd = cons.pop().expect("tex cmd");
        assert_eq!(cmd.op(), HleOp::Tex);
        let HleCmd::Tex(tex) = cmd else {
            panic!("expected HleCmd::Tex");
        };
        assert_eq!(tex.id, 42);
        assert_eq!(tex.w, 4);
        assert_eq!(tex.h, 4);
        assert_eq!(tex.arena_len, 64);

        // SAFETY: Producer has not retired value 1 yet.
        let staged = unsafe { reader.read_slice(tex.arena_off, tex.arena_len) }.expect("staged");
        assert_eq!(staged, &linear);

        // Fallback readback reservation and landing attachment.
        let fb = pbres.rb_fb(256, &mut arena, None, &mut prod, &host);
        assert_ne!(fb, 0);
        let mut rb = HleCmdReadback { pa: 0x2000, ..Default::default() };
        PbRes::rb_land(&mut rb, fb, 256, 1, &host);
        assert_eq!(rb.fb, fb);
        assert_eq!(rb.fb_len, 256);

        // Software-decoded DXT on devices without hardware BC preserves `src_xfmt`
        // so the backend does not misidentify unflipped DXT texels as pre-flipped A8R8G8B8.
        let mut dxt_desc = ResDesc::new(ResKind::Texture);
        dxt_desc.fmt = XFMT_DXT5;
        dxt_desc.w = 4;
        dxt_desc.h = 4;
        dxt_desc.levels = 1;
        let dxt_ri = res_info(&dxt_desc).expect("dxt res_info");
        let dxt_h5 = [dxt_ri.common, 0x2000, 0, dxt_ri.format, dxt_ri.size];
        let no_bc_host = MockResHost {
            completed: AtomicU64::new(0),
            caps: PbResCaps { bc: false, x4444: false, zero_copy: false, has_landing_buf: false },
        };
        let dxt_bytes = {
            let mut io = PbResIo { arena: &mut arena, fe: &mut prod, mem: &mem, host: &no_bc_host };
            pbres.tex_define(43, dxt_h5, &[], &mut io).expect("dxt tex_define")
        };
        assert_eq!(dxt_bytes, 16);
        prod.commit();
        let HleCmd::Tex(dxt_tex) = cons.pop().expect("dxt tex cmd") else {
            panic!("expected HleCmd::Tex");
        };
        assert_eq!(dxt_tex.xfmt, XFMT_A8R8G8B8);
        assert_eq!(dxt_tex.src_xfmt, XFMT_DXT5);
    }
}

//! NV2A Kelvin immediate-mode vertex data and attribute carry decoding.
//!
//! Handles the three families of immediate vertex attribute methods
//! (`SET_VERTEX3F`/`4F`, named fixed-function attribute methods, and indexed
//! `SET_VERTEX_DATA*` methods), decodes vertex-array elements when carrying
//! attributes across draws, and computes 64-bit overflow-checked vertex-array
//! byte spans.

/// Number of NV2A vertex attributes (`0..16`).
pub const VIMM_ATTRS: usize = 16;

/// Maximum vertex-array stride accepted by host draw pipelines (Vulkan's
/// guaranteed minimum `maxVertexInputBindingStride`).
pub const VIMM_STRIDE_MAX: u32 = 2048;

/// Outcome of applying a single immediate vertex-data method word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VimmResult {
    /// Vertex attribute index (`0..16`) modified by the method.
    pub attr: usize,
    /// `true` if this word was the final word of the position attribute (`0`),
    /// emitting a vertex during a `BEGIN_END` block.
    pub emit_vertex: bool,
}

#[derive(Clone, Copy)]
enum Kind {
    F,
    F3,
    F2,
    F1,
    All,
    Ub,
    S2,
    S4,
    Ns,
}

struct NamedMethod {
    m: u32,
    words: u32,
    attr: usize,
    kind: Kind,
}

const NAMED_METHODS: &[NamedMethod] = &[
    NamedMethod { m: 0x1500, words: 3, attr: 0, kind: Kind::F3 }, // SET_VERTEX3F
    NamedMethod { m: 0x1518, words: 4, attr: 0, kind: Kind::F },  // SET_VERTEX4F
    NamedMethod { m: 0x1530, words: 3, attr: 2, kind: Kind::F },  // SET_NORMAL3F
    NamedMethod { m: 0x1540, words: 2, attr: 2, kind: Kind::Ns }, // SET_NORMAL3S
    NamedMethod { m: 0x1550, words: 4, attr: 3, kind: Kind::F },  // SET_DIFFUSE_COLOR4F
    NamedMethod { m: 0x1560, words: 3, attr: 3, kind: Kind::F3 }, // SET_DIFFUSE_COLOR3F
    NamedMethod { m: 0x156C, words: 1, attr: 3, kind: Kind::Ub }, // SET_DIFFUSE_COLOR4UB
    NamedMethod { m: 0x1570, words: 4, attr: 4, kind: Kind::F },  // SET_SPECULAR_COLOR4F
    NamedMethod { m: 0x1580, words: 3, attr: 4, kind: Kind::F3 }, // SET_SPECULAR_COLOR3F
    NamedMethod { m: 0x158C, words: 1, attr: 4, kind: Kind::Ub }, // SET_SPECULAR_COLOR4UB
    NamedMethod { m: 0x1590, words: 2, attr: 9, kind: Kind::F2 }, // SET_TEXCOORD0_2F
    NamedMethod { m: 0x1598, words: 1, attr: 9, kind: Kind::S2 }, // SET_TEXCOORD0_2S
    NamedMethod { m: 0x15A0, words: 4, attr: 9, kind: Kind::F },  // SET_TEXCOORD0_4F
    NamedMethod { m: 0x15B0, words: 2, attr: 9, kind: Kind::S4 }, // SET_TEXCOORD0_4S
    NamedMethod { m: 0x15B8, words: 2, attr: 10, kind: Kind::F2 }, // SET_TEXCOORD1_*
    NamedMethod { m: 0x15C0, words: 1, attr: 10, kind: Kind::S2 },
    NamedMethod { m: 0x15C8, words: 4, attr: 10, kind: Kind::F },
    NamedMethod { m: 0x15D8, words: 2, attr: 10, kind: Kind::S4 },
    NamedMethod { m: 0x15E0, words: 2, attr: 11, kind: Kind::F2 }, // SET_TEXCOORD2_*
    NamedMethod { m: 0x15E8, words: 1, attr: 11, kind: Kind::S2 },
    NamedMethod { m: 0x15F0, words: 4, attr: 11, kind: Kind::F },
    NamedMethod { m: 0x1600, words: 2, attr: 11, kind: Kind::S4 },
    NamedMethod { m: 0x1608, words: 2, attr: 12, kind: Kind::F2 }, // SET_TEXCOORD3_*
    NamedMethod { m: 0x1610, words: 1, attr: 12, kind: Kind::S2 },
    NamedMethod { m: 0x1620, words: 4, attr: 12, kind: Kind::F },
    NamedMethod { m: 0x1630, words: 2, attr: 12, kind: Kind::S4 },
    NamedMethod { m: 0x1698, words: 1, attr: 5, kind: Kind::All }, // SET_FOG_COORD
    NamedMethod { m: 0x169C, words: 1, attr: 1, kind: Kind::F1 },  // SET_WEIGHT1F
    NamedMethod { m: 0x16A0, words: 2, attr: 1, kind: Kind::F2 },  // SET_WEIGHT2F
    NamedMethod { m: 0x16B0, words: 3, attr: 1, kind: Kind::F3 },  // SET_WEIGHT3F
    NamedMethod { m: 0x16C0, words: 4, attr: 1, kind: Kind::F },   // SET_WEIGHT4F
];

/// Returns `true` when `m` lies in the word-aligned Kelvin vertex-data method
/// ranges (`0x1500..0x16D0` or `0x1880..0x1B00`).
///
/// Checking this before flushing carried attributes from the previous draw
/// preserves the constants generation across non-vertex-data methods such as
/// `SET_BEGIN_END`.
#[inline]
#[must_use]
pub const fn is_vertex_data_method(m: u32) -> bool {
    (m & 3) == 0 && ((m >= 0x1500 && m < 0x16D0) || (m >= 0x1880 && m < 0x1B00))
}

#[inline]
fn unit_short(s: u32) -> f32 {
    let f = f32::from(s as i16) / 32767.0;
    if f < -1.0 { -1.0 } else { f }
}

fn put_word(kind: Kind, word: usize, words: usize, v: u32, x: &mut [f32; 4]) -> bool {
    let f = f32::from_bits(v);
    match kind {
        Kind::F => {
            x[word] = f;
        }
        Kind::F3 => {
            x[word] = f;
            x[3] = 1.0;
        }
        Kind::F2 => {
            x[word] = f;
            x[2] = 0.0;
            x[3] = 1.0;
        }
        Kind::F1 => {
            x[0] = f;
            x[1] = 0.0;
            x[2] = 0.0;
            x[3] = 1.0;
        }
        Kind::All => {
            *x = [f, f, f, f];
        }
        Kind::Ub => {
            for (c, out) in x.iter_mut().enumerate() {
                *out = f32::from(((v >> (8 * c)) & 0xFF) as u8) / 255.0;
            }
        }
        Kind::S2 => {
            x[0] = f32::from((v & 0xFFFF) as i16);
            x[1] = f32::from((v >> 16) as i16);
            x[2] = 0.0;
            x[3] = 1.0;
        }
        Kind::S4 => {
            x[2 * word] = f32::from((v & 0xFFFF) as i16);
            x[2 * word + 1] = f32::from((v >> 16) as i16);
        }
        Kind::Ns => {
            x[2 * word] = unit_short(v & 0xFFFF);
            x[2 * word + 1] = unit_short(v >> 16);
        }
    }
    word + 1 == words
}

/// Applies immediate vertex-data method `m` with word `v` into the 16 current
/// attribute values `cur`.
///
/// Returns `None` (leaving `cur` unchanged) when `m` is not a valid immediate
/// vertex-data method.
pub fn vimm_method(m: u32, v: u32, cur: &mut [[f32; 4]; VIMM_ATTRS]) -> Option<VimmResult> {
    if (m & 3) != 0 {
        return None;
    }

    let (attr, kind, word, words) = if (0x1880..0x1B00).contains(&m) {
        if m < 0x1900 {
            (((m - 0x1880) / 8) as usize, Kind::F2, (((m - 0x1880) / 4) & 1) as usize, 2usize)
        } else if m < 0x1940 {
            (((m - 0x1900) / 4) as usize, Kind::S2, 0, 1)
        } else if m < 0x1980 {
            (((m - 0x1940) / 4) as usize, Kind::Ub, 0, 1)
        } else if m < 0x1A00 {
            (((m - 0x1980) / 8) as usize, Kind::S4, (((m - 0x1980) / 4) & 1) as usize, 2)
        } else {
            (((m - 0x1A00) / 16) as usize, Kind::F, (((m - 0x1A00) / 4) & 3) as usize, 4)
        }
    } else if (0x1500..0x16D0).contains(&m) {
        let entry = NAMED_METHODS.iter().find(|e| m >= e.m && m < e.m + 4 * e.words)?;
        (entry.attr, entry.kind, ((m - entry.m) / 4) as usize, entry.words as usize)
    } else {
        return None;
    };

    let last = put_word(kind, word, words, v, &mut cur[attr]);
    Some(VimmResult { attr, emit_vertex: last && attr == 0 })
}

/// Returns the byte size of one vertex-array element for `fmt` (the low byte
/// of `SET_VERTEX_DATA_ARRAY_FORMAT`: type in `3:0`, count in `7:4`), or `0`
/// if invalid/disabled.
#[inline]
#[must_use]
pub const fn vimm_element_bytes(fmt: u32) -> u32 {
    let ty = fmt & 0xF;
    let n = (fmt >> 4) & 0xF;
    match ty {
        0 | 4 => {
            if n <= 4 {
                n
            } else {
                0
            }
        }
        1 | 5 => {
            if n <= 4 {
                2 * n
            } else {
                0
            }
        }
        2 => {
            if n <= 4 {
                4 * n
            } else {
                0
            }
        }
        6 if n != 0 => 4,
        _ => 0,
    }
}

/// Decodes one vertex-array element of format `fmt` from `bytes` into an RGBA
/// / XYZW `vec4`, filling omitted components with `(0, 0, 0, 1)`.
///
/// Returns `None` if `fmt` is invalid or `bytes` is shorter than the element
/// size.
#[inline]
#[must_use]
pub fn vimm_element(fmt: u32, bytes: &[u8]) -> Option<[f32; 4]> {
    let need = vimm_element_bytes(fmt) as usize;
    if need == 0 || bytes.len() < need {
        return None;
    }
    let ty = fmt & 0xF;
    let n = ((fmt >> 4) & 0xF) as usize;
    let mut v = [0.0f32, 0.0, 0.0, 1.0];

    match ty {
        // D3D colour order: bytes B, G, R, A -> attribute R, G, B, A.
        0 => {
            for (i, &b) in bytes[..n].iter().enumerate() {
                let dst = if i < 3 { 2 - i } else { 3 };
                v[dst] = f32::from(b) / 255.0;
            }
        }
        // OpenGL byte order: R, G, B, A.
        4 => {
            for (i, &b) in bytes[..n].iter().enumerate() {
                v[i] = f32::from(b) / 255.0;
            }
        }
        // Signed 16-bit integers: normalized (1) or raw float (5).
        1 | 5 => {
            for i in 0..n {
                let x = i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                v[i] = if ty == 5 {
                    f32::from(x)
                } else if x <= -32767 {
                    -1.0
                } else {
                    f32::from(x) / 32767.0
                };
            }
        }
        // 32-bit IEEE floats.
        2 => {
            for i in 0..n {
                v[i] = f32::from_le_bytes([
                    bytes[4 * i],
                    bytes[4 * i + 1],
                    bytes[4 * i + 2],
                    bytes[4 * i + 3],
                ]);
            }
        }
        // Signed 11:11:10 packed normal (CMP).
        _ => {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let x = ((w << 21) as i32) >> 21;
            let y = ((w << 10) as i32) >> 21;
            let z = (w as i32) >> 22;
            v[0] = if x <= -1023 { -1.0 } else { (x as f32) / 1023.0 };
            v[1] = if y <= -1023 { -1.0 } else { (y as f32) / 1023.0 };
            v[2] = if z <= -511 { -1.0 } else { (z as f32) / 511.0 };
        }
    }
    Some(v)
}

/// Computes the checked guest physical byte span `(from, len)` reached by
/// vertex indices `lo..=hi` of an array at `base` with `stride` bytes per
/// vertex (`0` = constant single vertex) and attribute footprint `end` bytes
/// from each vertex start, against `ram` bytes of guest RAM.
#[must_use]
pub const fn vimm_span(
    base: u32,
    stride: u32,
    lo: u32,
    hi: u32,
    end: u32,
    ram: u64,
) -> Option<(u32, u32)> {
    if stride > VIMM_STRIDE_MAX || hi < lo {
        return None;
    }
    let first = (base as u64) + (lo as u64) * (stride as u64);
    let tail = if end != 0 { end as u64 } else { 1 };
    let bytes = if stride != 0 { ((hi - lo) as u64) * (stride as u64) + tail } else { end as u64 };
    if first > ram || bytes > ram - first {
        return None;
    }
    Some((first as u32, bytes as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vimm_immediate_methods_update_attributes_and_emit_on_last_position_word() {
        let mut cur = [[0.0f32; 4]; VIMM_ATTRS];

        // Non-vertex method returns None and fails range check.
        assert!(!is_vertex_data_method(0x17FC));
        assert_eq!(vimm_method(0x17FC, 5, &mut cur), None);

        // Diffuse 4UB sets attribute 3 without emitting a vertex.
        assert!(is_vertex_data_method(0x156C));
        let r = vimm_method(0x156C, 0xFF_80_40_00, &mut cur).expect("diffuse4ub");
        assert_eq!(r, VimmResult { attr: 3, emit_vertex: false });
        assert_eq!(cur[3][0], 0.0);
        assert!((cur[3][1] - 64.0 / 255.0).abs() < 1e-6);
        assert!((cur[3][2] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(cur[3][3], 1.0);

        // SET_VERTEX3F writes x, y, z and emits only on the 3rd word with w=1.
        assert_eq!(
            vimm_method(0x1500, 1.0f32.to_bits(), &mut cur),
            Some(VimmResult { attr: 0, emit_vertex: false })
        );
        assert_eq!(
            vimm_method(0x1504, 2.0f32.to_bits(), &mut cur),
            Some(VimmResult { attr: 0, emit_vertex: false })
        );
        assert_eq!(
            vimm_method(0x1508, 3.0f32.to_bits(), &mut cur),
            Some(VimmResult { attr: 0, emit_vertex: true })
        );
        assert_eq!(cur[0], [1.0, 2.0, 3.0, 1.0]);

        // Indexed SET_VERTEX_DATA2F_M for attribute 9 (tex0).
        let base_m = 0x1880 + 9 * 8;
        assert_eq!(
            vimm_method(base_m, 0.25f32.to_bits(), &mut cur),
            Some(VimmResult { attr: 9, emit_vertex: false })
        );
        assert_eq!(
            vimm_method(base_m + 4, 0.75f32.to_bits(), &mut cur),
            Some(VimmResult { attr: 9, emit_vertex: false })
        );
        assert_eq!(cur[9], [0.25, 0.75, 0.0, 1.0]);
    }

    #[test]
    fn vimm_element_decodes_d3d_bgra_floats_shorts_and_packed_normals() {
        // Type 0 (D3D BGRA u8), count 4: bytes [B=0, G=128, R=255, A=255].
        let bgra = vimm_element(0x40, &[0, 128, 255, 255]).expect("bgra");
        assert_eq!(bgra[0], 1.0);
        assert!((bgra[1] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(bgra[2], 0.0);
        assert_eq!(bgra[3], 1.0);

        // Type 2 (float), count 2 -> z=0, w=1.
        let mut fbytes = [0u8; 8];
        fbytes[..4].copy_from_slice(&(-3.5f32).to_le_bytes());
        fbytes[4..].copy_from_slice(&4.25f32.to_le_bytes());
        assert_eq!(vimm_element(0x22, &fbytes), Some([-3.5, 4.25, 0.0, 1.0]));

        // Type 1 (normalized i16): -32768 clamps to -1.0, 32767 -> 1.0.
        let mut sbytes = [0u8; 4];
        sbytes[..2].copy_from_slice(&i16::MIN.to_le_bytes());
        sbytes[2..].copy_from_slice(&i16::MAX.to_le_bytes());
        assert_eq!(vimm_element(0x21, &sbytes), Some([-1.0, 1.0, 0.0, 1.0]));

        // Type 6 (11:11:10 signed): x=1023, y=-1024, z=511.
        let packed = 1023u32 | (0x400u32 << 11) | (511u32 << 22);
        let cmp = vimm_element(0x16, &packed.to_le_bytes()).expect("11:11:10");
        assert_eq!(cmp, [1.0, -1.0, 1.0, 1.0]);
    }

    #[test]
    fn vimm_span_checks_stride_and_64bit_bounds() {
        assert_eq!(vimm_span(0x1000, 32, 2, 5, 24, 64 << 20), Some((0x1040, 3 * 32 + 24)));
        assert_eq!(vimm_span(0x1000, 0, 0, 100, 16, 64 << 20), Some((0x1000, 16)));
        assert_eq!(vimm_span(0x1000, VIMM_STRIDE_MAX + 4, 0, 1, 16, 64 << 20), None);
        assert_eq!(vimm_span(0x1000, 32, 0, 0xFFFF_FFFF, 16, 64 << 20), None);
    }
}

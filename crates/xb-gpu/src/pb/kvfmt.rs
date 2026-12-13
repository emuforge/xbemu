//! NV2A Kelvin surface-format-dependent value conversions.
//!
//! Decodes `SET_COLOR_CLEAR_VALUE` from a colour surface's native pixel format
//! into `A8R8G8B8`, and adjusts destination-alpha blend factors for formats
//! whose alpha channel is forced to `1.0` in hardware.

#[inline]
const fn wide(x: u32, max: u32) -> u32 {
    x * 255 / max
}

/// Converts `SET_COLOR_CLEAR_VALUE` word `v` from surface colour format `cf`
/// (`SET_SURFACE_FORMAT` bits `3:0`) into `0xAARRGGBB` (`A8R8G8B8`).
///
/// Unused alpha bits follow each format's hardware zero/one fill rule (`Z` = 0,
/// `O` = 1).
#[must_use]
pub const fn clear_color(cf: u32, v: u32) -> u32 {
    match cf & 0xF {
        // X1R5G5B5_Z1R5G5B5 / X1R5G5B5_O1R5G5B5
        1 | 2 => {
            let a = if (cf & 0xF) == 2 { 0xFF00_0000 } else { 0 };
            a | (wide((v >> 10) & 0x1F, 31) << 16)
                | (wide((v >> 5) & 0x1F, 31) << 8)
                | wide(v & 0x1F, 31)
        }
        // R5G6B5
        3 => {
            0xFF00_0000
                | (wide((v >> 11) & 0x1F, 31) << 16)
                | (wide((v >> 5) & 0x3F, 63) << 8)
                | wide(v & 0x1F, 31)
        }
        // X8R8G8B8_Z8R8G8B8
        4 => v & 0x00FF_FFFF,
        // X8R8G8B8_O8R8G8B8
        5 => v | 0xFF00_0000,
        // X1A7R8G8B8_Z1A7R8G8B8
        6 => v & 0x7FFF_FFFF,
        // X1A7R8G8B8_O1A7R8G8B8
        7 => v | 0x8000_0000,
        // A8R8G8B8, B8, G8B8
        _ => v,
    }
}

/// Rewrites a destination-alpha blend factor for colour targets whose format
/// forces alpha (`X1R5G5B5`, `X8R8G8B8`), matching NV2A hardware behaviour:
/// `DST_ALPHA` (`0x0304`) becomes `ONE` (`1`), `ONE_MINUS_DST_ALPHA`
/// (`0x0305`) becomes `ZERO` (`0`), and all other factors pass through
/// unchanged.
#[inline]
#[must_use]
pub const fn blend_factor_forced_alpha(f: u32) -> u32 {
    match f {
        0x0304 => 1,
        0x0305 => 0,
        _ => f,
    }
}

/// Returns `true` when NV2A colour surface format `cf` forces its destination
/// alpha channel to `1.0` during blending (`X1R5G5B5` or `X8R8G8B8`).
#[inline]
#[must_use]
pub const fn color_has_forced_alpha(cf: u32) -> bool {
    matches!(cf & 0xF, 1 | 2 | 4 | 5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_color_decodes_all_nv2a_colour_surface_formats() {
        // X1R5G5B5_Z1R5G5B5: pure white rgb=31,31,31, alpha forced 0.
        assert_eq!(clear_color(1, 0xFFFF), 0x00FF_FFFF);
        // X1R5G5B5_O1R5G5B5: pure red rgb=31,0,0, alpha forced 0xFF.
        assert_eq!(clear_color(2, 0x7C00), 0xFFFF_0000);
        // R5G6B5: pure green rgb=0,63,0, alpha 0xFF.
        assert_eq!(clear_color(3, 0x07E0), 0xFF00_FF00);
        // X8R8G8B8_Z8R8G8B8 / O8R8G8B8.
        assert_eq!(clear_color(4, 0xAB12_3456), 0x0012_3456);
        assert_eq!(clear_color(5, 0x0012_3456), 0xFF12_3456);
        // X1A7R8G8B8_Z1 / O1.
        assert_eq!(clear_color(6, 0xFF11_2233), 0x7F11_2233);
        assert_eq!(clear_color(7, 0x0111_2233), 0x8111_2233);
        // A8R8G8B8 passthrough.
        assert_eq!(clear_color(8, 0x1234_5678), 0x1234_5678);
    }

    #[test]
    fn forced_alpha_blend_factors_map_dst_alpha_to_one_and_zero() {
        assert_eq!(blend_factor_forced_alpha(0x0304), 1);
        assert_eq!(blend_factor_forced_alpha(0x0305), 0);
        assert_eq!(blend_factor_forced_alpha(0x0302), 0x0302);
        assert!(color_has_forced_alpha(1));
        assert!(color_has_forced_alpha(5));
        assert!(!color_has_forced_alpha(8));
    }
}

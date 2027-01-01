//! Render-target surfaces, sampled textures, NV2A format mapping, and layout
//! transitions.
//!
//! Maps Xbox `X_D3DFORMAT` codes to Vulkan formats, aspects, and component
//! swizzles according to [`GpuCaps`]; manages render-target surfaces
//! ([`VkSurf`]) and sampled textures ([`VkTex`]) by front-end object ID inside
//! [`SurfPool`]; records synchronization2-compatible image barriers; and
//! provides scratch downsample, resolve-blit, and byte-copy helpers.

use ash::vk;

use crate::hle::hash::FastHashMap;

use crate::tex::{
    XFMT_A1R5G5B5, XFMT_A4R4G4B4, XFMT_A8, XFMT_A8B8G8R8, XFMT_A8L8, XFMT_A8R8G8B8, XFMT_AL8,
    XFMT_B8G8R8A8, XFMT_D16, XFMT_D24S8, XFMT_DXT1, XFMT_DXT3, XFMT_DXT5, XFMT_F16, XFMT_F24S8,
    XFMT_G8B8, XFMT_L8, XFMT_L16, XFMT_LIN_A1R5G5B5, XFMT_LIN_A4R4G4B4, XFMT_LIN_A8,
    XFMT_LIN_A8B8G8R8, XFMT_LIN_A8L8, XFMT_LIN_A8R8G8B8, XFMT_LIN_AL8, XFMT_LIN_B8G8R8A8,
    XFMT_LIN_D16, XFMT_LIN_D24S8, XFMT_LIN_F16, XFMT_LIN_F24S8, XFMT_LIN_G8B8, XFMT_LIN_L8,
    XFMT_LIN_L16, XFMT_LIN_R4G4B4A4, XFMT_LIN_R5G5B5A1, XFMT_LIN_R5G6B5, XFMT_LIN_R6G5B5,
    XFMT_LIN_R8B8, XFMT_LIN_R8G8B8A8, XFMT_LIN_V16U16, XFMT_LIN_X1R5G5B5, XFMT_LIN_X8R8G8B8,
    XFMT_P8, XFMT_R4G4B4A4, XFMT_R5G5B5A1, XFMT_R5G6B5, XFMT_R6G5B5, XFMT_R8B8, XFMT_R8G8B8A8,
    XFMT_UYVY, XFMT_V16U16, XFMT_X1R5G5B5, XFMT_X8R8G8B8, XFMT_YUY2,
};
use crate::vk::compat::CompatRender;
use crate::vk::dev::VkDevice;
use crate::vk::quirks::{GpuCaps, GpuQuirks, any_read_access, any_write_access};
use crate::vk::retire::{RETIRE_PARKED, ReapBucket, RetireQueue, RetiredResource};

/// Maximum side length of small swizzled render-to-texture targets kept at 1x
/// guest resolution.
pub const SURF_UNSCALED_MAX: u32 = 128;

/// Maximum number of cached guest-size scratch downsample images.
pub const MAX_DOWN_SCRATCH: usize = 8;

/// Channel-order reinterpretation code: `A8B8G8R8` (`R G B A` bytes).
pub const DRAW_ORD_ABGR: u32 = 1;
/// Channel-order reinterpretation code: `B8G8R8A8` (`A R G B` bytes).
pub const DRAW_ORD_BGRA: u32 = 2;
/// Channel-order reinterpretation code: `R8G8B8A8` (`A B G R` bytes).
pub const DRAW_ORD_RGBA: u32 = 3;
/// 8-bit surface reinterpretation code: `A8` (`(1, 1, 1, byte)`).
pub const DRAW_ORD_A8: u32 = 1;
/// 8-bit surface reinterpretation code: `AL8` (`(byte, byte, byte, byte)`).
pub const DRAW_ORD_AL8: u32 = 2;
/// Bit flag ORed onto `DRAW_ORD_*` (including `0`) to force alpha to `1.0`
/// when an `X8R8G8B8` texture views a 32-bit render target.
pub const SURF_ORD_XA: u32 = 4;

/// Vulkan format, aspect, and component mapping derived from an `X_D3DFORMAT`
/// code.
#[derive(Clone, Copy, Debug)]
pub struct VkFormatInfo {
    /// Target Vulkan format.
    pub format: vk::Format,
    /// Image aspect flags (`COLOR`, `DEPTH`, or `DEPTH | STENCIL`).
    pub aspect: vk::ImageAspectFlags,
    /// Component swizzle applied to sampled views.
    pub swizzle: vk::ComponentMapping,
    /// Bytes per texel (or per 4x4 block for compressed formats).
    pub texel_bytes: u32,
    /// `true` for BC1-3 block-compressed formats.
    pub compressed: bool,
}

const fn swizzle(
    r: vk::ComponentSwizzle,
    g: vk::ComponentSwizzle,
    b: vk::ComponentSwizzle,
    a: vk::ComponentSwizzle,
) -> vk::ComponentMapping {
    vk::ComponentMapping { r, g, b, a }
}

const ID_SWIZZLE: vk::ComponentMapping = swizzle(
    vk::ComponentSwizzle::IDENTITY,
    vk::ComponentSwizzle::IDENTITY,
    vk::ComponentSwizzle::IDENTITY,
    vk::ComponentSwizzle::IDENTITY,
);

/// Maps an Xbox `X_D3DFORMAT` code to its Vulkan format, aspect flags, and
/// component swizzle.
///
/// When `render_target` is `true`, only render-target / depth-stencil formats
/// are accepted; otherwise all sampled texture formats are mapped according to
/// `caps` (`d24s8`, `x4444`, `bc`).
#[must_use]
pub const fn vk_format_for_xfmt(
    xfmt: u32,
    caps: &GpuCaps,
    render_target: bool,
) -> Option<VkFormatInfo> {
    let color = vk::ImageAspectFlags::COLOR;
    let depth = vk::ImageAspectFlags::DEPTH;
    let depth_stencil = vk::ImageAspectFlags::from_raw(
        vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
    );

    let info = match xfmt {
        XFMT_A8R8G8B8 | XFMT_LIN_A8R8G8B8 => VkFormatInfo {
            format: vk::Format::B8G8R8A8_UNORM,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_X8R8G8B8 | XFMT_LIN_X8R8G8B8 => VkFormatInfo {
            format: vk::Format::B8G8R8A8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::ONE,
            ),
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_R5G6B5 | XFMT_LIN_R5G6B5 => VkFormatInfo {
            format: vk::Format::R5G6B5_UNORM_PACK16,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_A1R5G5B5 | XFMT_LIN_A1R5G5B5 => VkFormatInfo {
            format: vk::Format::A1R5G5B5_UNORM_PACK16,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_X1R5G5B5 | XFMT_LIN_X1R5G5B5 => VkFormatInfo {
            format: vk::Format::A1R5G5B5_UNORM_PACK16,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::ONE,
            ),
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_L8 | XFMT_LIN_L8 => VkFormatInfo {
            format: vk::Format::R8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ONE,
            ),
            texel_bytes: 1,
            compressed: false,
        },
        XFMT_G8B8 | XFMT_LIN_G8B8 => VkFormatInfo {
            format: vk::Format::R8G8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
            ),
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_L16 | XFMT_LIN_L16 => VkFormatInfo {
            format: vk::Format::R8G8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::ONE,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ONE,
            ),
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_D24S8 | XFMT_LIN_D24S8 => VkFormatInfo {
            format: if caps.d24s8 {
                vk::Format::D24_UNORM_S8_UINT
            } else {
                vk::Format::D32_SFLOAT_S8_UINT
            },
            aspect: depth_stencil,
            swizzle: ID_SWIZZLE,
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_F24S8 | XFMT_LIN_F24S8 => VkFormatInfo {
            format: vk::Format::D32_SFLOAT_S8_UINT,
            aspect: depth_stencil,
            swizzle: ID_SWIZZLE,
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_D16 | XFMT_LIN_D16 => VkFormatInfo {
            format: vk::Format::D16_UNORM,
            aspect: depth,
            swizzle: ID_SWIZZLE,
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_F16 | XFMT_LIN_F16 => VkFormatInfo {
            format: vk::Format::D32_SFLOAT,
            aspect: depth,
            swizzle: ID_SWIZZLE,
            texel_bytes: 2,
            compressed: false,
        },
        _ if render_target => return None,
        XFMT_A8B8G8R8 | XFMT_LIN_A8B8G8R8 => VkFormatInfo {
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_B8G8R8A8 | XFMT_LIN_B8G8R8A8 => VkFormatInfo {
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
                vk::ComponentSwizzle::R,
            ),
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_R8G8B8A8 | XFMT_LIN_R8G8B8A8 => VkFormatInfo {
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::A,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
            ),
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_A4R4G4B4 | XFMT_LIN_A4R4G4B4 => {
            if caps.x4444 {
                VkFormatInfo {
                    format: vk::Format::A4R4G4B4_UNORM_PACK16,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 2,
                    compressed: false,
                }
            } else {
                VkFormatInfo {
                    format: vk::Format::B8G8R8A8_UNORM,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 4,
                    compressed: false,
                }
            }
        }
        XFMT_R5G5B5A1 | XFMT_LIN_R5G5B5A1 => VkFormatInfo {
            format: vk::Format::R5G5B5A1_UNORM_PACK16,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_R4G4B4A4 | XFMT_LIN_R4G4B4A4 => VkFormatInfo {
            format: vk::Format::R4G4B4A4_UNORM_PACK16,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_AL8 | XFMT_LIN_AL8 => VkFormatInfo {
            format: vk::Format::R8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
            ),
            texel_bytes: 1,
            compressed: false,
        },
        XFMT_A8 | XFMT_LIN_A8 => VkFormatInfo {
            format: vk::Format::R8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::ONE,
                vk::ComponentSwizzle::ONE,
                vk::ComponentSwizzle::ONE,
                vk::ComponentSwizzle::R,
            ),
            texel_bytes: 1,
            compressed: false,
        },
        XFMT_A8L8 | XFMT_LIN_A8L8 => VkFormatInfo {
            format: vk::Format::R8G8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
            ),
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_R8B8 | XFMT_LIN_R8B8 => VkFormatInfo {
            format: vk::Format::R8G8_UNORM,
            aspect: color,
            swizzle: swizzle(
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
            ),
            texel_bytes: 2,
            compressed: false,
        },
        XFMT_V16U16 | XFMT_LIN_V16U16 => VkFormatInfo {
            format: vk::Format::R16G16_SNORM,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_P8 | XFMT_YUY2 | XFMT_UYVY | XFMT_R6G5B5 | XFMT_LIN_R6G5B5 => VkFormatInfo {
            format: vk::Format::B8G8R8A8_UNORM,
            aspect: color,
            swizzle: ID_SWIZZLE,
            texel_bytes: 4,
            compressed: false,
        },
        XFMT_DXT1 => {
            if caps.bc {
                VkFormatInfo {
                    format: vk::Format::BC1_RGBA_UNORM_BLOCK,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 8,
                    compressed: true,
                }
            } else {
                VkFormatInfo {
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 4,
                    compressed: false,
                }
            }
        }
        XFMT_DXT3 => {
            if caps.bc {
                VkFormatInfo {
                    format: vk::Format::BC2_UNORM_BLOCK,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 16,
                    compressed: true,
                }
            } else {
                VkFormatInfo {
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 4,
                    compressed: false,
                }
            }
        }
        XFMT_DXT5 => {
            if caps.bc {
                VkFormatInfo {
                    format: vk::Format::BC3_UNORM_BLOCK,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 16,
                    compressed: true,
                }
            } else {
                VkFormatInfo {
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect: color,
                    swizzle: ID_SWIZZLE,
                    texel_bytes: 4,
                    compressed: false,
                }
            }
        }
        _ => return None,
    };
    Some(info)
}

/// Returns `true` for 8-bit (`B8` -> `R8`) and 16-bit (`G8B8` -> `R8G8`) color
/// render targets whose fragment outputs must be swizzled `.bgra`.
#[inline]
#[must_use]
pub const fn surf_out_bgra(fmt: vk::Format) -> bool {
    matches!(fmt, vk::Format::R8_UNORM | vk::Format::R8G8_UNORM)
}

/// Front-end render-target or depth-stencil surface descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfDesc {
    /// Front-end surface object ID.
    pub id: u32,
    /// Xbox `X_D3DFORMAT` code.
    pub xfmt: u32,
    /// Width in guest pixels.
    pub w: u32,
    /// Height in guest pixels.
    pub h: u32,
    /// Guest physical address for readbacks.
    pub pa: u32,
    /// Linear row stride in bytes (`0` when swizzled).
    pub pitch: u32,
    /// Surface role (`0` for application render targets).
    pub role: u32,
    /// Owner surface ID when this surface is a mip-level or cubemap-face view.
    pub parent: u32,
    /// Mip level count on an owner surface (`0` or `1` = single level).
    pub levels: u16,
    /// Face count on an owner surface (`6` for cubemaps, else `1`).
    pub faces: u16,
    /// Mip level index when `parent != 0`.
    pub level: u16,
    /// Cubemap face index when `parent != 0`.
    pub face: u16,
    /// Non-zero forces 1x guest resolution regardless of render scale.
    pub native: u16,
}

impl SurfDesc {
    /// Returns `true` when this descriptor defines a multi-level or cubemap
    /// owner surface.
    #[inline]
    #[must_use]
    pub const fn is_owner(&self) -> bool {
        self.parent == 0 && (self.levels > 1 || self.faces > 1)
    }
}

/// Descriptor for a sampled texture managed by [`SurfPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexDesc {
    /// Front-end texture object ID.
    pub id: u32,
    /// Xbox `X_D3DFORMAT` code of the staged texels.
    pub xfmt: u32,
    /// Original guest Xbox `X_D3DFORMAT` code before software decoding or
    /// expansion (`0` means identical to `xfmt`).
    pub src_xfmt: u32,
    /// Width in texels.
    pub w: u32,
    /// Height in texels.
    pub h: u32,
    /// Depth in texels (`> 1` for 3D volume textures).
    pub d: u32,
    /// Number of mipmap levels (`>= 1`).
    pub levels: u32,
    /// Number of cubemap faces (`6` for cubemaps, else `1`).
    pub faces: u32,
}

/// Render-target or depth-stencil surface managed by [`SurfPool`].
#[derive(Clone, Debug)]
pub struct VkSurf {
    /// Front-end surface object ID.
    pub id: u32,
    /// Latest descriptor metadata.
    pub desc: SurfDesc,
    /// Vulkan image format (`UNDEFINED` when non-renderable).
    pub vk_fmt: vk::Format,
    /// Image aspect flags.
    pub aspect: vk::ImageAspectFlags,
    /// Bytes per texel in guest memory.
    pub texel_bytes: u32,
    /// Scaled host image width in pixels.
    pub scaled_w: u32,
    /// Scaled host image height in pixels.
    pub scaled_h: u32,
    /// Resolution scale factor applied to this surface.
    pub scale: u32,
    /// Total mip levels allocated on an owner image.
    pub nlevels: u32,
    /// Total array layers (faces) allocated on an owner image.
    pub nfaces: u32,
    /// Backing `VkImage` (or owner's image for a view).
    pub image: vk::Image,
    /// Backing `VkDeviceMemory` (null for views).
    pub memory: vk::DeviceMemory,
    /// Primary 2D render-target `VkImageView`.
    pub view: vk::ImageView,
    /// Monotonic view generation counter (distinguishes reused handles).
    pub view_gen: u64,
    /// Current tracked `VkImageLayout`.
    pub layout: vk::ImageLayout,
    /// `true` for multi-level/face owners and their child views (kept in
    /// `GENERAL` layout).
    pub general: bool,
    /// `true` once read via framebuffer-fetch local read.
    pub local_read: bool,
    /// `true` for depth buffers created with `INPUT_ATTACHMENT` usage for
    /// `EQUAL` depth-band reads (`GpuQuirks::EQ_DEPTH_STEP`).
    pub zin: bool,
    /// Bitmask of owner subresources written since the last read barrier.
    pub dirty: u64,
    /// Highest mip level + 1 rendered on an owner surface.
    pub rendered_levels: u32,
    /// Mip level count covered by `sview`.
    pub sview_levels: u32,
    /// Sampled 2D view of an owner image.
    pub sview: vk::ImageView,
    /// Sampled cubemap view of a 6-face owner image.
    pub cube_view: vk::ImageView,
    /// Byte-order reinterpreted sampled view.
    pub oview: vk::ImageView,
    /// Order code (`DRAW_ORD_*`) for `oview`.
    pub oview_ord: u32,
    /// Mip level count covered by `oview`.
    pub oview_levels: u32,
    /// Generation counter for `oview`.
    pub oview_gen: u64,
    /// Owner `VkImage` handle this view was created against.
    pub owner_img: vk::Image,
    /// Depth-aspect sampled view (for `ZReadPass`).
    pub zr_depth: vk::ImageView,
    /// Stencil-aspect sampled view (for `ZReadPass`).
    pub zr_stencil: vk::ImageView,
    /// Monotonic write generation bumped on every write pass/copy.
    pub written_gen: u64,
    /// Source `written_gen` converted into this `ZReadPass` target.
    pub zr_gen: u64,
    /// Source depth surface ID for this `ZReadPass` target.
    pub zr_src: u32,
    /// Byte mapping table for this `ZReadPass` target.
    pub zr_map: [u8; 4],
    /// Swap counter + 1 of most recent draw targeting this surface.
    pub drawn_cur: u64,
    /// Previous swap counter + 1 of a draw targeting this surface.
    pub drawn_prev: u64,
    /// Optional bindless descriptor slot index.
    pub bindless_idx: Option<u32>,
    /// Recording generation that last touched this surface.
    pub rec_gen: u32,
    /// `true` when this depth buffer's low-resolution depth state may be stale
    /// after a partial clear, copy, or depth upload (`GpuQuirks::LRZ_OLD`).
    pub lrz_old: bool,
    /// Deferred destruction timeline value (`0` = live, `RETIRE_PARKED` = park).
    pub destroy_after: u64,
}

impl VkSurf {
    /// Returns `true` when this surface is a depth or depth-stencil surface.
    #[inline]
    #[must_use]
    pub const fn is_depth(&self) -> bool {
        !self.aspect.contains(vk::ImageAspectFlags::COLOR)
    }

    /// Returns `true` when this color surface format has no alpha channel
    /// (`X8R8G8B8`, `X1R5G5B5`) and must sample alpha as `1.0`.
    #[inline]
    #[must_use]
    pub const fn is_x_alpha(&self) -> bool {
        self.aspect.contains(vk::ImageAspectFlags::COLOR)
            && matches!(
                self.desc.xfmt,
                XFMT_X8R8G8B8 | XFMT_LIN_X8R8G8B8 | XFMT_X1R5G5B5 | XFMT_LIN_X1R5G5B5
            )
    }

    /// Returns `true` when this color surface is `L16` (stored as `R8G8_UNORM`
    /// and sampled as NV2A `Y16`: `(1, G, R, 1)`).
    #[inline]
    #[must_use]
    pub const fn is_l16(&self) -> bool {
        matches!(self.desc.xfmt, XFMT_L16 | XFMT_LIN_L16)
    }

    /// Returns `true` when this surface is a view of a parent owner surface.
    #[inline]
    #[must_use]
    pub const fn is_view(&self) -> bool {
        self.desc.parent != 0
    }
}

/// Sampled texture managed by [`SurfPool`].
#[derive(Clone, Debug)]
pub struct VkTex {
    /// Front-end texture object ID.
    pub id: u32,
    /// Xbox `X_D3DFORMAT` code of the uploaded Vulkan image.
    pub xfmt: u32,
    /// Original guest Xbox `X_D3DFORMAT` code before software decoding or
    /// expansion.
    pub src_xfmt: u32,
    /// Vulkan image format.
    pub vk_fmt: vk::Format,
    /// Sampled component swizzle.
    pub swizzle: vk::ComponentMapping,
    /// Width in texels.
    pub w: u32,
    /// Height in texels.
    pub h: u32,
    /// Depth in texels (`>= 1`).
    pub d: u32,
    /// Number of mip levels.
    pub levels: u32,
    /// Number of array layers / cubemap faces.
    pub faces: u32,
    /// `true` when created as a 3D volume texture.
    pub is_volume: bool,
    /// Backing `VkImage`.
    pub image: vk::Image,
    /// Backing `VkDeviceMemory`.
    pub memory: vk::DeviceMemory,
    /// Primary 2D or 3D `VkImageView`.
    pub view: vk::ImageView,
    /// Cubemap `VkImageView` when `faces == 6`.
    pub cube_view: vk::ImageView,
    /// Current tracked `VkImageLayout`.
    pub layout: vk::ImageLayout,
    /// Optional bindless descriptor slot index.
    pub bindless_idx: Option<u32>,
    /// Deferred destruction timeline value (`0` = live).
    pub destroy_after: u64,
}

#[derive(Clone, Copy, Debug)]
struct DownScratch {
    image: vk::Image,
    memory: vk::DeviceMemory,
    fmt: vk::Format,
    w: u32,
    h: u32,
    used_tick: u32,
}

/// Records an image layout transition barrier on a single mip level and array
/// layer using [`CompatRender::pipeline_barrier2`].
///
/// # Safety
///
/// `cmd` must be recording on `dev`, and `img` must be a valid `VkImage` in
/// layout `from`.
pub unsafe fn cmd_transition_image(
    dev: &VkDevice,
    compat: &CompatRender,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    // SAFETY: Forwarding validated arguments to `cmd_transition_subrange`.
    unsafe {
        cmd_transition_subrange(
            dev,
            compat,
            cmd,
            img,
            from,
            to,
            ImageSubRange { aspect, base_level: 0, level_count: 1, base_layer: 0, layer_count: 1 },
        );
    }
}

/// Request parameters for [`SurfPool::cmd_downsample_surf`].
#[derive(Clone, Copy, Debug)]
pub struct DownsampleReq {
    /// Owner surface ID to blit from.
    pub owner_id: u32,
    /// Source mip level.
    pub level: u32,
    /// Source array layer / cubemap face.
    pub layer: u32,
    /// Destination guest width in pixels.
    pub width: u32,
    /// Destination guest height in pixels.
    pub height: u32,
    /// When `true`, pick a single exact texel (`NEAREST` with even-scale
    /// offset) instead of averaging across scaled pixels.
    pub exact: bool,
}

/// Subresource range description for [`cmd_transition_subrange`].
#[derive(Clone, Copy, Debug)]
pub struct ImageSubRange {
    /// Image aspect mask.
    pub aspect: vk::ImageAspectFlags,
    /// Base mip level.
    pub base_level: u32,
    /// Number of mip levels.
    pub level_count: u32,
    /// Base array layer.
    pub base_layer: u32,
    /// Number of array layers.
    pub layer_count: u32,
}

#[inline]
const fn layout_stage_access(
    layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
    is_dst: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let is_color = aspect.contains(vk::ImageAspectFlags::COLOR);
    match layout {
        vk::ImageLayout::UNDEFINED if !is_dst => {
            (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
        }
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            if is_dst {
                vk::AccessFlags2::from_raw(
                    vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw(),
                )
            } else {
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            },
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::from_raw(
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
            ),
            if is_dst {
                vk::AccessFlags2::from_raw(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
                )
            } else {
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
            },
        ),
        vk::ImageLayout::RENDERING_LOCAL_READ_KHR => {
            if is_color {
                (
                    vk::PipelineStageFlags2::from_raw(
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw()
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
                    ),
                    if is_dst {
                        vk::AccessFlags2::from_raw(
                            vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
                                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
                                | vk::AccessFlags2::INPUT_ATTACHMENT_READ.as_raw()
                                | vk::AccessFlags2::SHADER_READ.as_raw(),
                        )
                    } else {
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    },
                )
            } else {
                (
                    vk::PipelineStageFlags2::from_raw(
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw()
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
                    ),
                    if is_dst {
                        vk::AccessFlags2::from_raw(
                            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
                                | vk::AccessFlags2::INPUT_ATTACHMENT_READ.as_raw()
                                | vk::AccessFlags2::SHADER_READ.as_raw(),
                        )
                    } else {
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    },
                )
            }
        }
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::from_raw(
                vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                    | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
            ),
            if is_dst { vk::AccessFlags2::SHADER_SAMPLED_READ } else { vk::AccessFlags2::NONE },
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            if is_dst { vk::AccessFlags2::TRANSFER_READ } else { vk::AccessFlags2::NONE },
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => {
            (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE)
        }
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            if is_dst {
                vk::AccessFlags2::from_raw(
                    vk::AccessFlags2::MEMORY_READ.as_raw()
                        | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
                )
            } else {
                vk::AccessFlags2::MEMORY_WRITE
            },
        ),
    }
}

/// Records an image layout transition barrier for `range` using
/// [`CompatRender::pipeline_barrier2`].
///
/// # Safety
///
/// `cmd` must be recording on `dev`, and `img` must be a valid `VkImage` whose
/// subresource range is in layout `from`.
pub unsafe fn cmd_transition_subrange(
    dev: &VkDevice,
    compat: &CompatRender,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    range: ImageSubRange,
) {
    let (src_stage, mut src_access) = layout_stage_access(from, range.aspect, false);
    let (dst_stage, mut dst_access) = layout_stage_access(to, range.aspect, true);
    let quirks = dev.quirks();
    if src_access.contains(vk::AccessFlags2::MEMORY_WRITE) {
        src_access |= any_write_access(quirks);
    }
    if dst_access.contains(vk::AccessFlags2::MEMORY_READ) {
        dst_access |= any_read_access(quirks);
    }
    if dst_access.contains(vk::AccessFlags2::MEMORY_WRITE) {
        dst_access |= any_write_access(quirks);
    }
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: range.aspect,
            base_mip_level: range.base_level,
            level_count: range.level_count,
            base_array_layer: range.base_layer,
            layer_count: range.layer_count,
        })];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    // SAFETY: Caller guarantees `cmd` is recording and `img` is valid.
    unsafe {
        compat.pipeline_barrier2(dev, cmd, &dep);
    }
}

/// Pool of live and parked render-target surfaces, sampled textures, and
/// downsample scratch images.
pub struct SurfPool {
    rscale: u32,
    halfscale: bool,
    surfs: FastHashMap<u32, VkSurf>,
    parked_surfs: Vec<VkSurf>,
    texs: FastHashMap<u32, VkTex>,
    parked_texs: Vec<VkTex>,
    tex_reap_bucket: ReapBucket,
    down_scratch: Vec<DownScratch>,
    down_tick: u32,
    rec_gen: u32,
    rec_open: bool,
    view_gen: u64,
    write_gen: u64,
    meta_gen: u64,
    undef_tex_count: u32,
}

impl Default for SurfPool {
    fn default() -> Self {
        Self::new(1)
    }
}

impl SurfPool {
    /// Creates an empty surface/texture pool with render resolution scale
    /// `rscale` (clamped to `>= 1`).
    #[must_use]
    pub fn new(rscale: u32) -> Self {
        let halfscale = std::env::var("XBASED_HLE_HALFSCALE").ok().is_none_or(|v| v != "0");
        Self {
            rscale: rscale.max(1),
            halfscale,
            surfs: FastHashMap::default(),
            parked_surfs: Vec::new(),
            texs: FastHashMap::default(),
            parked_texs: Vec::new(),
            tex_reap_bucket: ReapBucket::new(),
            down_scratch: Vec::with_capacity(MAX_DOWN_SCRATCH),
            down_tick: 0,
            rec_gen: 0,
            rec_open: false,
            view_gen: 0,
            write_gen: 0,
            meta_gen: 1,
            undef_tex_count: 0,
        }
    }

    /// Monotonic generation bumped whenever surfaces or textures are added,
    /// removed, recreated, or rescaled.
    #[inline]
    #[must_use]
    pub const fn meta_gen(&self) -> u64 {
        self.meta_gen
    }

    /// Returns `true` when at least one live texture is still in
    /// `VK_IMAGE_LAYOUT_UNDEFINED`.
    #[inline]
    #[must_use]
    pub const fn has_undef_tex(&self) -> bool {
        self.undef_tex_count > 0
    }

    /// Updates a live texture's tracked layout and maintains `undef_tex_count`.
    #[inline]
    pub fn set_tex_layout(&mut self, id: u32, layout: vk::ImageLayout) {
        if let Some(t) = self.texs.get_mut(&id) {
            if t.layout == vk::ImageLayout::UNDEFINED && layout != vk::ImageLayout::UNDEFINED {
                self.undef_tex_count = self.undef_tex_count.saturating_sub(1);
            } else if t.layout != vk::ImageLayout::UNDEFINED && layout == vk::ImageLayout::UNDEFINED
            {
                self.undef_tex_count = self.undef_tex_count.saturating_add(1);
            }
            t.layout = layout;
        }
    }

    /// Returns `true` when the pool holds any live or parked surfaces or
    /// textures.
    #[inline]
    #[must_use]
    pub fn has_objects(&self) -> bool {
        !self.surfs.is_empty()
            || !self.texs.is_empty()
            || !self.parked_surfs.is_empty()
            || !self.parked_texs.is_empty()
    }

    /// Returns the active resolution scale factor.
    #[inline]
    #[must_use]
    pub const fn rscale(&self) -> u32 {
        self.rscale
    }

    /// Updates the resolution scale factor for newly created surfaces.
    #[inline]
    pub fn set_rscale(&mut self, scale: u32) {
        self.rscale = scale.max(1);
        self.meta_gen = self.meta_gen.wrapping_add(1);
    }

    /// Marks the start of a command-buffer recording generation.
    pub fn rec_begin(&mut self) {
        self.rec_gen = self.rec_gen.wrapping_add(1);
        self.rec_open = true;
    }

    /// Marks the end of a command-buffer recording generation.
    pub fn rec_end(&mut self) {
        self.rec_open = false;
    }

    /// Returns the number of live render-target surfaces.
    #[inline]
    #[must_use]
    pub fn surf_count(&self) -> usize {
        self.surfs.len()
    }

    /// Returns the number of live sampled textures.
    #[inline]
    #[must_use]
    pub fn tex_count(&self) -> usize {
        self.texs.len()
    }

    /// Returns the total number of parked/pending-destruction surfaces and
    /// textures.
    #[inline]
    #[must_use]
    pub fn parked_count(&self) -> usize {
        self.parked_surfs.len() + self.parked_texs.len()
    }

    /// Computes the resolution scale factor to apply to `desc` given the
    /// device's `max_image_dimension_2d`.
    #[must_use]
    pub fn compute_scale(&self, desc: &SurfDesc, max_image_dimension_2d: u32) -> u32 {
        let small = desc.role == 0
            && desc.pitch == 0
            && desc.parent == 0
            && desc.faces <= 1
            && desc.w.max(desc.h) <= SURF_UNSCALED_MAX;
        if small || desc.native != 0 {
            return 1;
        }
        if self.halfscale
            && desc.pitch != 0
            && desc.role == 0
            && desc.parent == 0
            && desc.w <= 360
            && desc.h <= 288
        {
            return 1;
        }
        let lim = max_image_dimension_2d.max(1);
        let side = desc.w.max(desc.h).max(1);
        self.rscale.min(lim / side).max(1)
    }

    /// Looks up a live render-target surface by object ID.
    #[inline]
    #[must_use]
    pub fn get_surf(&self, id: u32) -> Option<&VkSurf> {
        if id == 0 {
            return None;
        }
        self.surfs.get(&id)
    }

    /// Looks up a mutable live render-target surface by object ID.
    #[inline]
    #[must_use]
    pub fn get_surf_mut(&mut self, id: u32) -> Option<&mut VkSurf> {
        if id == 0 {
            return None;
        }
        self.surfs.get_mut(&id)
    }

    /// Defines or updates a render-target surface descriptor.
    ///
    /// If an existing surface with the same `id` has matching format, size, and
    /// hierarchy, its readback metadata (`pa`, `pitch`) is refreshed in place.
    /// Otherwise the old surface is parked for deferred destruction and a fresh
    /// surface slot is created.
    pub fn define_surf(
        &mut self,
        desc: &SurfDesc,
        caps: &GpuCaps,
        max_image_dimension_2d: u32,
    ) -> &mut VkSurf {
        if let Some(s) = self.surfs.get_mut(&desc.id)
            && s.desc.xfmt != desc.xfmt
            && crate::tex::xfmt_alpha(s.desc.xfmt) == desc.xfmt
        {
            // Promoted from X8R8G8B8 to A8R8G8B8: keep the backing image and
            // force sampled/ordered views to rebuild without forced alpha=1.
            s.sview_levels = 0;
            s.oview_levels = 0;
            s.desc.xfmt = desc.xfmt;
            self.meta_gen = self.meta_gen.wrapping_add(1);
        }
        let same_identity = self.surfs.get(&desc.id).is_some_and(|s| {
            s.desc.xfmt == desc.xfmt
                && s.desc.w == desc.w
                && s.desc.h == desc.h
                && s.desc.parent == desc.parent
                && s.desc.levels == desc.levels
                && s.desc.faces == desc.faces
                && s.desc.level == desc.level
                && s.desc.face == desc.face
                && s.desc.native == desc.native
        });
        if same_identity {
            let s = self.surfs.get_mut(&desc.id).expect("surface present");
            let prev_role = s.desc.role;
            s.desc = *desc;
            if desc.role == 0 {
                s.desc.role = prev_role;
            }
            return s;
        }
        if let Some(mut old) = self.surfs.remove(&desc.id) {
            old.destroy_after = RETIRE_PARKED;
            self.parked_surfs.push(old);
        }
        let scale = self.compute_scale(desc, max_image_dimension_2d);
        let surf = make_surf_entry(desc, caps, scale);
        self.surfs.insert(desc.id, surf);
        self.meta_gen = self.meta_gen.wrapping_add(1);
        self.surfs.get_mut(&desc.id).expect("surface inserted")
    }

    /// Recreates surface `id` at `target_scale` if its current scale is
    /// smaller, parking the previous image for deferred destruction.
    pub fn rescale_surf(
        &mut self,
        id: u32,
        target_scale: u32,
        caps: &GpuCaps,
    ) -> Option<&mut VkSurf> {
        let cur_scale = self.surfs.get(&id)?.scale;
        if cur_scale >= target_scale {
            return self.surfs.get_mut(&id);
        }
        let mut old = self.surfs.remove(&id)?;
        let desc = old.desc;
        old.destroy_after = RETIRE_PARKED;
        self.parked_surfs.push(old);
        let fresh = make_surf_entry(&desc, caps, target_scale.max(1));
        self.surfs.insert(id, fresh);
        self.meta_gen = self.meta_gen.wrapping_add(1);
        self.surfs.get_mut(&id)
    }

    /// Ensures the backing Vulkan image and primary view exist for surface `id`.
    pub fn ensure_surf(
        &mut self,
        dev: &VkDevice,
        id: u32,
        retire: &mut RetireQueue,
    ) -> Result<(), vk::Result> {
        let (is_view, parent_id, level, face) = {
            let Some(s) = self.surfs.get(&id) else {
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            };
            (s.desc.parent != 0, s.desc.parent, u32::from(s.desc.level), u32::from(s.desc.face))
        };

        if is_view {
            if !self.surfs.get(&parent_id).is_some_and(|o| o.general) {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
            }
            self.ensure_surf(dev, parent_id, retire)?;
            let owner =
                self.surfs.get(&parent_id).ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
            if !owner.general || level >= owner.nlevels || face >= owner.nfaces {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
            }
            let (o_img, o_fmt, o_aspect, o_scale, o_w, o_h, o_tb) = (
                owner.image,
                owner.vk_fmt,
                owner.aspect,
                owner.scale,
                owner.scaled_w,
                owner.scaled_h,
                owner.texel_bytes,
            );

            let needs_new = self
                .surfs
                .get(&id)
                .is_some_and(|s| s.view == vk::ImageView::null() || s.owner_img != o_img);
            if !needs_new {
                return Ok(());
            }

            if let Some(s) = self.surfs.get_mut(&id)
                && s.view != vk::ImageView::null()
            {
                retire.retire_parked(0, RetiredResource::ImageView(s.view));
                s.view = vk::ImageView::null();
            }

            let view_ci = vk::ImageViewCreateInfo::default()
                .image(o_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(o_fmt)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: o_aspect,
                    base_mip_level: level,
                    level_count: 1,
                    base_array_layer: face,
                    layer_count: 1,
                });
            // SAFETY: `o_img` is valid and owned by `dev`.
            let new_view = unsafe { dev.device().create_image_view(&view_ci, None) }?;
            self.view_gen += 1;
            let vg = self.view_gen;
            if let Some(s) = self.surfs.get_mut(&id) {
                s.view = new_view;
                s.view_gen = vg;
                s.image = o_img;
                s.owner_img = o_img;
                s.scale = o_scale;
                s.scaled_w = (o_w >> level).max(1);
                s.scaled_h = (o_h >> level).max(1);
                s.vk_fmt = o_fmt;
                s.aspect = o_aspect;
                s.texel_bytes = o_tb;
                s.layout = vk::ImageLayout::GENERAL;
            }
            return Ok(());
        }

        let (vk_fmt, aspect, w, h, nlevels, nfaces, already) = {
            let s = self.surfs.get(&id).ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
            (
                s.vk_fmt,
                s.aspect,
                s.scaled_w,
                s.scaled_h,
                s.nlevels,
                s.nfaces,
                s.image != vk::Image::null(),
            )
        };
        if already {
            return Ok(());
        }
        let max_dim = dev.props().limits.max_image_dimension2_d;
        if vk_fmt == vk::Format::UNDEFINED || w == 0 || h == 0 || w > max_dim || h > max_dim {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }

        let depth = !aspect.contains(vk::ImageAspectFlags::COLOR);
        let zin = depth && dev.caps().fbfetch && dev.quirks().contains(GpuQuirks::EQ_DEPTH_STEP);
        let mut usage = if depth {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        } | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        if dev.caps().fbfetch && (!depth || zin) {
            usage |= vk::ImageUsageFlags::INPUT_ATTACHMENT;
        }
        let flags = if nfaces == 6 {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };

        let ici = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(nlevels)
            .array_layers(nfaces)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `ici` is valid on `dev`.
        let image = unsafe { dev.device().create_image(&ici, None) }?;
        // SAFETY: `image` is a valid unbound image on `dev`.
        let memory = match unsafe { dev.allocate_image_memory(image, "memory (surface)") } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Cleaning up unbound image.
                unsafe { dev.device().destroy_image(image, None) };
                return Err(e);
            }
        };
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk_fmt)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound and valid on `dev`.
        let view = match unsafe { dev.device().create_image_view(&vci, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Cleaning up failed view creation.
                unsafe {
                    dev.device().destroy_image(image, None);
                    dev.device().free_memory(memory, None);
                }
                return Err(e);
            }
        };

        self.view_gen += 1;
        let vg = self.view_gen;
        if let Some(s) = self.surfs.get_mut(&id) {
            s.image = image;
            s.memory = memory;
            s.view = view;
            s.view_gen = vg;
            s.layout = vk::ImageLayout::UNDEFINED;
            s.zin = zin;
            s.dirty = 0;
            s.rendered_levels = 0;
            s.sview_levels = 0;
            s.oview_levels = 0;
        }
        Ok(())
    }

    /// Schedules surface `id` for destruction once the timeline reaches `value`
    /// (minimum `1`, or [`RETIRE_PARKED`] if parked).
    pub fn destroy_surf_after(&mut self, id: u32, value: u64) {
        if let Some(mut s) = self.surfs.remove(&id) {
            s.destroy_after = if value == 0 { 1 } else { value };
            self.parked_surfs.push(s);
            self.meta_gen = self.meta_gen.wrapping_add(1);
        }
    }

    /// Bumps and returns the unique write generation for surface `id`.
    pub fn mark_written(&mut self, id: u32) -> u64 {
        self.write_gen += 1;
        let wg = self.write_gen;
        if let Some(s) = self.surfs.get_mut(&id) {
            s.written_gen = wg;
        }
        wg
    }

    /// Returns `true` when sampling owner surface `owner_id` requires a read
    /// barrier (ignoring the subresource currently targeted by `rt_id`).
    #[must_use]
    pub fn surf_read_pending(&self, owner_id: u32, rt_id: u32) -> bool {
        let Some(owner) = self.surfs.get(&owner_id) else {
            return false;
        };
        let mut d = if owner.layout == vk::ImageLayout::UNDEFINED { u64::MAX } else { owner.dirty };
        if d != 0
            && let Some(rt) = self.surfs.get(&rt_id)
            && rt.general
        {
            let rt_owner = if rt.desc.parent != 0 { rt.desc.parent } else { rt.id };
            if rt_owner == owner_id {
                let level = if rt.desc.parent != 0 { u32::from(rt.desc.level) } else { 0 };
                let face = if rt.desc.parent != 0 { u32::from(rt.desc.face) } else { 0 };
                d &= !(1u64 << sub_bit(owner.nlevels, level, face));
            }
        }
        d != 0
    }

    /// Transitions surface `id` to layout `to` (or maintains `GENERAL` layout
    /// with subresource barriers for multi-level/cubemap owners and views).
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside an active render pass.
    pub unsafe fn transition_surf(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        id: u32,
        to: vk::ImageLayout,
    ) {
        let rec_gen = self.rec_gen;
        let (general, parent, level, face, img, aspect, cur_layout) = {
            let Some(s) = self.surfs.get_mut(&id) else {
                return;
            };
            s.rec_gen = rec_gen;
            (
                s.general,
                s.desc.parent,
                u32::from(s.desc.level),
                u32::from(s.desc.face),
                s.image,
                s.aspect,
                s.layout,
            )
        };

        if general {
            let owner_id = if parent != 0 { parent } else { id };
            let (o_img, o_aspect, o_nlevels, o_nfaces, o_layout, o_dirty) = {
                let Some(o) = self.surfs.get_mut(&owner_id) else {
                    return;
                };
                if o.image == vk::Image::null() {
                    return;
                }
                o.rec_gen = rec_gen;
                (o.image, o.aspect, o.nlevels, o.nfaces, o.layout, o.dirty)
            };
            if let Some(s) = self.surfs.get_mut(&id) {
                s.layout = vk::ImageLayout::GENERAL;
            }

            let mut dirty = o_dirty;
            if o_layout == vk::ImageLayout::UNDEFINED {
                // SAFETY: `cmd` is recording outside a render pass and `o_img` is valid.
                unsafe {
                    cmd_transition_subrange(
                        dev,
                        compat,
                        cmd,
                        o_img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        ImageSubRange {
                            aspect: o_aspect,
                            base_level: 0,
                            level_count: o_nlevels,
                            base_layer: 0,
                            layer_count: o_nfaces,
                        },
                    );
                    let all = [vk::ImageSubresourceRange {
                        aspect_mask: o_aspect,
                        base_mip_level: 0,
                        level_count: o_nlevels,
                        base_array_layer: 0,
                        layer_count: o_nfaces,
                    }];
                    if o_aspect.contains(vk::ImageAspectFlags::COLOR) {
                        let zero = vk::ClearColorValue { float32: [0.0; 4] };
                        dev.device().cmd_clear_color_image(
                            cmd,
                            o_img,
                            vk::ImageLayout::GENERAL,
                            &zero,
                            &all,
                        );
                    } else {
                        let zero = vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 };
                        dev.device().cmd_clear_depth_stencil_image(
                            cmd,
                            o_img,
                            vk::ImageLayout::GENERAL,
                            &zero,
                            &all,
                        );
                    }
                }
                dirty = u64::MAX;
                if let Some(o) = self.surfs.get_mut(&owner_id) {
                    o.layout = vk::ImageLayout::GENERAL;
                    o.dirty = dirty;
                }
            }

            let sub_level = if parent != 0 { level } else { 0 };
            let sub_face = if parent != 0 { face } else { 0 };
            if needs_same_layout_barrier(to) {
                // SAFETY: Subresource barrier in GENERAL layout.
                unsafe {
                    cmd_transition_subrange(
                        dev,
                        compat,
                        cmd,
                        o_img,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::GENERAL,
                        ImageSubRange {
                            aspect: o_aspect,
                            base_level: sub_level,
                            level_count: 1,
                            base_layer: sub_face,
                            layer_count: 1,
                        },
                    );
                }
                if let Some(o) = self.surfs.get_mut(&owner_id) {
                    o.dirty |= 1u64 << sub_bit(o.nlevels, sub_level, sub_face);
                    o.rendered_levels = o.rendered_levels.max(sub_level + 1);
                }
            } else if dirty != 0 {
                // SAFETY: Full-image read barrier in GENERAL layout.
                unsafe {
                    cmd_transition_subrange(
                        dev,
                        compat,
                        cmd,
                        o_img,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::GENERAL,
                        ImageSubRange {
                            aspect: o_aspect,
                            base_level: 0,
                            level_count: o_nlevels,
                            base_layer: 0,
                            layer_count: o_nfaces,
                        },
                    );
                }
                if let Some(o) = self.surfs.get_mut(&owner_id) {
                    o.dirty = 0;
                }
            }
            return;
        }

        if img == vk::Image::null() {
            return;
        }
        if cur_layout != to {
            // SAFETY: Valid `img` transitioning from `cur_layout` to `to`.
            unsafe {
                cmd_transition_image(dev, compat, cmd, img, aspect, cur_layout, to);
            }
            if let Some(s) = self.surfs.get_mut(&id) {
                s.layout = to;
            }
        } else if needs_same_layout_barrier(to) {
            // Back-to-back render passes or transfers targeting the same image
            // have no implicit Vulkan dependency; emit a barrier so tile-based
            // GPUs flush prior attachment/transfer writes before LOAD or write.
            // SAFETY: Valid `img` in layout `to`.
            unsafe {
                cmd_transition_image(dev, compat, cmd, img, aspect, to, to);
            }
        }
    }

    /// Prepares mip `level` of owner surface `id` as a transfer destination and
    /// marks that level rendered for sampling.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside an active render pass.
    pub unsafe fn level_dst(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        id: u32,
        level: u32,
    ) {
        // SAFETY: Forwarding to `transition_surf`.
        unsafe {
            self.transition_surf(dev, compat, cmd, id, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        let Some(s) = self.surfs.get_mut(&id) else {
            return;
        };
        if !s.general || s.desc.parent != 0 || level == 0 || level >= s.nlevels {
            return;
        }
        let img = s.image;
        let aspect = s.aspect;
        let nlevels = s.nlevels;
        // SAFETY: Subresource write barrier in GENERAL layout.
        unsafe {
            cmd_transition_subrange(
                dev,
                compat,
                cmd,
                img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                ImageSubRange {
                    aspect,
                    base_level: level,
                    level_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                },
            );
        }
        if let Some(s) = self.surfs.get_mut(&id) {
            s.dirty |= 1u64 << sub_bit(nlevels, level, 0);
            s.rendered_levels = s.rendered_levels.max(level + 1);
        }
    }

    /// Returns (creating or rebuilding if rendered mip count changed) the
    /// sampled 2D and cubemap views of surface `id`.
    pub fn sample_views(
        &mut self,
        dev: &VkDevice,
        id: u32,
        retire: &mut RetireQueue,
    ) -> (vk::ImageView, vk::ImageView) {
        let Some(s) = self.surfs.get(&id) else {
            return (vk::ImageView::null(), vk::ImageView::null());
        };
        if s.image == vk::Image::null() {
            return (vk::ImageView::null(), vk::ImageView::null());
        }
        let n = s.rendered_levels.max(1).min(s.nlevels.max(1));
        if s.sview_levels == n && s.sview != vk::ImageView::null() {
            return (s.sview, s.cube_view);
        }
        let img = s.image;
        let fmt = s.vk_fmt;
        let aspect = if s.aspect.contains(vk::ImageAspectFlags::COLOR) {
            vk::ImageAspectFlags::COLOR
        } else {
            vk::ImageAspectFlags::DEPTH
        };
        let nfaces = s.nfaces;
        let x_alpha = s.is_x_alpha();
        let l16 = s.is_l16();

        let components = if fmt == vk::Format::R8_UNORM || fmt == vk::Format::R16_UNORM {
            swizzle(
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ONE,
            )
        } else if fmt == vk::Format::R8G8_UNORM && l16 {
            swizzle(
                vk::ComponentSwizzle::ONE,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ONE,
            )
        } else if fmt == vk::Format::R8G8_UNORM {
            swizzle(
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
            )
        } else if x_alpha {
            swizzle(
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::ONE,
            )
        } else {
            ID_SWIZZLE
        };

        let mut vci = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(fmt)
            .components(components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: n,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `img` is valid on `dev`.
        let new_sview =
            unsafe { dev.device().create_image_view(&vci, None) }.unwrap_or(vk::ImageView::null());
        let new_cube = if nfaces == 6 {
            vci.view_type = vk::ImageViewType::CUBE;
            vci.subresource_range.layer_count = 6;
            // SAFETY: `img` is a 6-layer cube-compatible image on `dev`.
            unsafe { dev.device().create_image_view(&vci, None) }.unwrap_or(vk::ImageView::null())
        } else {
            vk::ImageView::null()
        };

        self.view_gen += 1;
        let vg = self.view_gen;
        if let Some(s) = self.surfs.get_mut(&id) {
            if s.sview != vk::ImageView::null() {
                retire.retire_parked(0, RetiredResource::ImageView(s.sview));
            }
            if s.cube_view != vk::ImageView::null() {
                retire.retire_parked(0, RetiredResource::ImageView(s.cube_view));
            }
            s.sview = new_sview;
            s.cube_view = new_cube;
            s.sview_levels = n;
            s.view_gen = vg;
        }
        (new_sview, new_cube)
    }

    /// Returns a channel-reordered sampled view of an `A8R8G8B8`/`X8R8G8B8` or
    /// 8-bit (`B8`) render-target surface (`ord`: `DRAW_ORD_*`).
    pub fn order_view(
        &mut self,
        dev: &VkDevice,
        id: u32,
        ord: u32,
        retire: &mut RetireQueue,
    ) -> vk::ImageView {
        const BYTE_MAP: [[usize; 4]; 4] = [[2, 1, 0, 3], [0, 1, 2, 3], [1, 2, 3, 0], [3, 2, 1, 0]];
        const CHAN: [vk::ComponentSwizzle; 4] = [
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::A,
        ];

        let Some(s) = self.surfs.get(&id) else {
            return vk::ImageView::null();
        };
        let b8 = s.vk_fmt == vk::Format::R8_UNORM;
        let xa = (ord & SURF_ORD_XA) != 0 && !b8;
        let o = ord & !SURF_ORD_XA;
        let max_ord = if b8 { DRAW_ORD_AL8 } else { DRAW_ORD_RGBA };
        if (o == 0 && !xa)
            || o > max_ord
            || s.desc.parent != 0
            || s.image == vk::Image::null()
            || (s.vk_fmt != vk::Format::B8G8R8A8_UNORM && !b8)
            || !s.aspect.contains(vk::ImageAspectFlags::COLOR)
        {
            return vk::ImageView::null();
        }
        let n = s.rendered_levels.max(1).min(s.nlevels.max(1));
        if s.oview != vk::ImageView::null() && s.oview_ord == ord && s.oview_levels == n {
            return s.oview;
        }

        let x_alpha = s.is_x_alpha();
        let mut c = [vk::ComponentSwizzle::IDENTITY; 4];
        for (i, slot) in c.iter_mut().enumerate() {
            if b8 {
                *slot = if o == DRAW_ORD_A8 && i < 3 {
                    vk::ComponentSwizzle::ONE
                } else {
                    vk::ComponentSwizzle::R
                };
            } else {
                let sw = CHAN[BYTE_MAP[o as usize][i]];
                *slot = if (sw == vk::ComponentSwizzle::A && x_alpha) || (xa && i == 3) {
                    vk::ComponentSwizzle::ONE
                } else {
                    sw
                };
            }
        }

        let vci = vk::ImageViewCreateInfo::default()
            .image(s.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(s.vk_fmt)
            .components(swizzle(c[0], c[1], c[2], c[3]))
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: n,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `s.image` is valid on `dev`.
        let new_oview =
            unsafe { dev.device().create_image_view(&vci, None) }.unwrap_or(vk::ImageView::null());
        if new_oview == vk::ImageView::null() {
            return vk::ImageView::null();
        }

        self.view_gen += 1;
        let vg = self.view_gen;
        if let Some(s) = self.surfs.get_mut(&id) {
            if s.oview != vk::ImageView::null() {
                retire.retire_parked(0, RetiredResource::ImageView(s.oview));
            }
            s.oview = new_oview;
            s.oview_ord = ord;
            s.oview_levels = n;
            s.oview_gen = vg;
        }
        new_oview
    }

    /// Ensures separate depth-aspect and stencil-aspect `VkImageView`s exist on
    /// depth surface `id` and returns `(depth_view, stencil_view)`.
    pub fn ensure_zread_views(
        &mut self,
        dev: &VkDevice,
        id: u32,
    ) -> Option<(vk::ImageView, vk::ImageView)> {
        let (img, fmt, cur_d, cur_s) = {
            let s = self.surfs.get(&id)?;
            if s.image == vk::Image::null() {
                return None;
            }
            (s.image, s.vk_fmt, s.zr_depth, s.zr_stencil)
        };

        let d_view = if cur_d != vk::ImageView::null() {
            cur_d
        } else {
            let vci = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: `img` is a valid depth image on `dev`.
            unsafe { dev.device().create_image_view(&vci, None) }.ok()?
        };

        let s_view = if cur_s != vk::ImageView::null() {
            cur_s
        } else {
            let vci = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::STENCIL,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: `img` is a valid depth-stencil image on `dev`.
            match unsafe { dev.device().create_image_view(&vci, None) } {
                Ok(v) => v,
                Err(_) => {
                    if cur_d == vk::ImageView::null() {
                        // SAFETY: Cleaning up newly created depth view.
                        unsafe { dev.device().destroy_image_view(d_view, None) };
                    }
                    return None;
                }
            }
        };

        if let Some(s) = self.surfs.get_mut(&id) {
            s.zr_depth = d_view;
            s.zr_stencil = s_view;
        }
        Some((d_view, s_view))
    }

    /// Returns (creating on first use) the depth-aspect sampled view of depth
    /// surface `id`.
    pub fn zread_depth_view(&mut self, dev: &VkDevice, id: u32) -> vk::ImageView {
        let Some(s) = self.surfs.get(&id) else {
            return vk::ImageView::null();
        };
        if s.image == vk::Image::null() {
            return vk::ImageView::null();
        }
        if s.zr_depth != vk::ImageView::null() {
            return s.zr_depth;
        }
        let vci = vk::ImageViewCreateInfo::default()
            .image(s.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(s.vk_fmt)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `s.image` is a valid depth image on `dev`.
        let v =
            unsafe { dev.device().create_image_view(&vci, None) }.unwrap_or(vk::ImageView::null());
        if let Some(s) = self.surfs.get_mut(&id) {
            s.zr_depth = v;
        }
        v
    }

    /// Creates or reuses a sampled Vulkan texture for `desc`, replacing and
    /// parking any previous texture with the same ID if its dimensions, format,
    /// mip count, or face count changed.
    pub fn create_tex(&mut self, dev: &VkDevice, desc: &TexDesc) -> Result<&VkTex, vk::Result> {
        if desc.faces != 1 && desc.faces != 6 {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }
        let fmt_info = vk_format_for_xfmt(desc.xfmt, dev.caps(), false)
            .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;

        let faces = desc.faces;
        let is_volume = faces == 1 && desc.d > 1;
        let levels = desc.levels.max(1);
        let w = desc.w.max(1);
        let h = desc.h.max(1);
        let d = if is_volume { desc.d } else { 1 };

        let src_xfmt = if desc.src_xfmt != 0 { desc.src_xfmt } else { desc.xfmt };
        let reuse = self.texs.get(&desc.id).is_some_and(|t| {
            t.xfmt == desc.xfmt
                && t.w == w
                && t.h == h
                && t.d == d
                && t.levels == levels
                && t.faces == faces
        });
        if reuse {
            let t = self.texs.get_mut(&desc.id).expect("texture present");
            if t.src_xfmt != src_xfmt {
                t.src_xfmt = src_xfmt;
                self.meta_gen = self.meta_gen.wrapping_add(1);
            }
            return Ok(self.texs.get(&desc.id).expect("texture present"));
        }

        let ici = vk::ImageCreateInfo::default()
            .flags(if faces == 6 {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            })
            .image_type(if is_volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(fmt_info.format)
            .extent(vk::Extent3D { width: w, height: h, depth: d })
            .mip_levels(levels)
            .array_layers(faces)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ici` is valid on `dev`.
        let image = unsafe { dev.device().create_image(&ici, None) }?;
        // SAFETY: `image` is a valid unbound image on `dev`.
        let memory = match unsafe { dev.allocate_image_memory(image, "memory (texture)") } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: Cleaning up unbound image.
                unsafe { dev.device().destroy_image(image, None) };
                return Err(e);
            }
        };

        let aspect = if fmt_info.aspect.contains(vk::ImageAspectFlags::COLOR) {
            vk::ImageAspectFlags::COLOR
        } else {
            vk::ImageAspectFlags::DEPTH
        };
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(if is_volume {
                vk::ImageViewType::TYPE_3D
            } else {
                vk::ImageViewType::TYPE_2D
            })
            .format(fmt_info.format)
            .components(fmt_info.swizzle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound and valid on `dev`.
        let view = match unsafe { dev.device().create_image_view(&vci, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Cleaning up failed view creation.
                unsafe {
                    dev.device().destroy_image(image, None);
                    dev.device().free_memory(memory, None);
                }
                return Err(e);
            }
        };
        let cube_view = if faces == 6 {
            let cvci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::CUBE)
                .format(fmt_info.format)
                .components(fmt_info.swizzle)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: levels,
                    base_array_layer: 0,
                    layer_count: 6,
                });
            // SAFETY: `image` is a 6-face cube-compatible image on `dev`.
            match unsafe { dev.device().create_image_view(&cvci, None) } {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: Cleaning up failed cube view creation.
                    unsafe {
                        dev.device().destroy_image_view(view, None);
                        dev.device().destroy_image(image, None);
                        dev.device().free_memory(memory, None);
                    }
                    return Err(e);
                }
            }
        } else {
            vk::ImageView::null()
        };

        if let Some(mut old) = self.texs.remove(&desc.id) {
            if old.layout == vk::ImageLayout::UNDEFINED {
                self.undef_tex_count = self.undef_tex_count.saturating_sub(1);
            }
            old.destroy_after = RETIRE_PARKED;
            self.parked_texs.push(old);
        }

        let tex = VkTex {
            id: desc.id,
            xfmt: desc.xfmt,
            src_xfmt,
            vk_fmt: fmt_info.format,
            swizzle: fmt_info.swizzle,
            w,
            h,
            d,
            levels,
            faces,
            is_volume,
            image,
            memory,
            view,
            cube_view,
            layout: vk::ImageLayout::UNDEFINED,
            bindless_idx: None,
            destroy_after: 0,
        };
        self.texs.insert(desc.id, tex);
        self.undef_tex_count = self.undef_tex_count.saturating_add(1);
        self.meta_gen = self.meta_gen.wrapping_add(1);
        Ok(self.texs.get(&desc.id).expect("texture inserted"))
    }

    /// Looks up a live sampled texture by object ID.
    #[inline]
    #[must_use]
    pub fn get_tex(&self, id: u32) -> Option<&VkTex> {
        if id == 0 {
            return None;
        }
        self.texs.get(&id)
    }

    /// Looks up a mutable live sampled texture by object ID.
    #[inline]
    #[must_use]
    pub fn get_tex_mut(&mut self, id: u32) -> Option<&mut VkTex> {
        if id == 0 {
            return None;
        }
        self.texs.get_mut(&id)
    }

    /// Schedules texture `id` for deferred destruction once the timeline
    /// reaches `value` (minimum `1`, or [`RETIRE_PARKED`]).
    pub fn destroy_tex_after(&mut self, id: u32, value: u64) {
        if let Some(mut t) = self.texs.remove(&id) {
            if t.layout == vk::ImageLayout::UNDEFINED {
                self.undef_tex_count = self.undef_tex_count.saturating_sub(1);
            }
            t.destroy_after = if value == 0 { 1 } else { value };
            self.parked_texs.push(t);
            self.meta_gen = self.meta_gen.wrapping_add(1);
        }
    }

    /// Uploads texel data from `src_buf` into sampled texture `tex_id` and
    /// transitions it to `SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass, and `src_buf`
    /// must remain valid with data matching `regions`.
    pub unsafe fn cmd_upload_tex(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        tex_id: u32,
        src_buf: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> bool {
        let Some(t) = self.texs.get(&tex_id) else {
            return false;
        };
        let (img, levels, faces, old_layout) = (t.image, t.levels, t.faces, t.layout);
        if img == vk::Image::null() || regions.is_empty() {
            return false;
        }

        // SAFETY: Valid texture image and recording command buffer.
        unsafe {
            let range = ImageSubRange {
                aspect: vk::ImageAspectFlags::COLOR,
                base_level: 0,
                level_count: levels,
                base_layer: 0,
                layer_count: faces,
            };
            cmd_transition_subrange(
                dev,
                compat,
                cmd,
                img,
                old_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                range,
            );
            dev.device().cmd_copy_buffer_to_image(
                cmd,
                src_buf,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            );
            cmd_transition_subrange(
                dev,
                compat,
                cmd,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                range,
            );
        }
        self.set_tex_layout(tex_id, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        true
    }

    /// Returns a cached guest-size scratch image of `(fmt, w, h)` suitable for
    /// blit upload/downsample, evicting the LRU entry into `retire` when full.
    pub fn scratch_image(
        &mut self,
        dev: &VkDevice,
        fmt: vk::Format,
        w: u32,
        h: u32,
        retire: &mut RetireQueue,
    ) -> vk::Image {
        // SAFETY: `dev.instance()` and `dev.physical()` are valid handles.
        let fp =
            unsafe { dev.instance().get_physical_device_format_properties(dev.physical(), fmt) };
        let need = vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
        if !fp.optimal_tiling_features.contains(need) {
            return vk::Image::null();
        }

        self.down_tick = self.down_tick.wrapping_add(1);
        let tick = self.down_tick;
        for entry in &mut self.down_scratch {
            if entry.fmt == fmt && entry.w == w && entry.h == h {
                entry.used_tick = tick;
                return entry.image;
            }
        }

        if self.down_scratch.len() >= MAX_DOWN_SCRATCH {
            let mut lru_idx = 0usize;
            for i in 1..self.down_scratch.len() {
                if (self.down_scratch[i]
                    .used_tick
                    .wrapping_sub(self.down_scratch[lru_idx].used_tick) as i32)
                    < 0
                {
                    lru_idx = i;
                }
            }
            let evicted = self.down_scratch.swap_remove(lru_idx);
            retire.retire_parked(
                0,
                RetiredResource::Image {
                    image: evicted.image,
                    view: vk::ImageView::null(),
                    memory: evicted.memory,
                },
            );
        }

        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: w.max(1), height: h.max(1), depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `ici` is valid on `dev`.
        let Ok(image) = (unsafe { dev.device().create_image(&ici, None) }) else {
            return vk::Image::null();
        };
        // SAFETY: `image` is a valid unbound image on `dev`.
        let Ok(memory) = (unsafe { dev.allocate_image_memory(image, "memory (surface copy)") })
        else {
            // SAFETY: Cleaning up unbound image.
            unsafe { dev.device().destroy_image(image, None) };
            return vk::Image::null();
        };
        self.down_scratch.push(DownScratch { image, memory, fmt, w, h, used_tick: tick });
        image
    }

    /// Blits subresource `(level, layer)` of scaled surface `owner_id` down to
    /// guest dimensions `(w, h)` into a scratch image left in
    /// `TRANSFER_SRC_OPTIMAL`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass, and surface
    /// `owner_id` must already be in a transfer-source-compatible layout.
    pub unsafe fn cmd_downsample_surf(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        req: DownsampleReq,
        retire: &mut RetireQueue,
    ) -> vk::Image {
        let DownsampleReq { owner_id, level, layer, width: w, height: h, exact } = req;
        // Resolve view -> owner so source extents use the owner's dimensions.
        let (eff_owner_id, eff_level, eff_layer) = match self.surfs.get(&owner_id) {
            Some(s) if s.desc.parent != 0 => {
                (s.desc.parent, u32::from(s.desc.level), u32::from(s.desc.face))
            }
            Some(_) => (owner_id, level, layer),
            None => return vk::Image::null(),
        };
        // SAFETY: Caller guarantees `cmd` is recording outside a render pass.
        unsafe {
            self.transition_surf(
                dev,
                compat,
                cmd,
                eff_owner_id,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        }
        let (src_img, fmt, layout, sw, sh) = {
            let Some(o) = self.surfs.get(&eff_owner_id) else {
                return vk::Image::null();
            };
            if o.image == vk::Image::null() {
                return vk::Image::null();
            }
            (
                o.image,
                o.vk_fmt,
                o.layout,
                (o.scaled_w >> eff_level).max(1),
                (o.scaled_h >> eff_level).max(1),
            )
        };

        let dst = self.scratch_image(dev, fmt, w, h, retire);
        if dst == vk::Image::null() {
            return vk::Image::null();
        }
        // SAFETY: `dev.instance()` and `dev.physical()` are valid handles.
        let fp =
            unsafe { dev.instance().get_physical_device_format_properties(dev.physical(), fmt) };
        let filter = if !exact
            && fp
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let cx = u32::from(exact && (sw / w.max(1)).is_multiple_of(2));
        let cy = u32::from(exact && (sh / h.max(1)).is_multiple_of(2));

        // SAFETY: `cmd` is recording and `src_img` / `dst` are valid images.
        unsafe {
            cmd_transition_image(
                dev,
                compat,
                cmd,
                dst,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let region = [vk::ImageBlit2::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: eff_level,
                    base_array_layer: eff_layer,
                    layer_count: 1,
                })
                .src_offsets([
                    vk::Offset3D { x: cx as i32, y: cy as i32, z: 0 },
                    vk::Offset3D { x: sw as i32, y: sh as i32, z: 1 },
                ])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D { x: w as i32, y: h as i32, z: 1 },
                ])];
            let bi = vk::BlitImageInfo2::default()
                .src_image(src_img)
                .src_image_layout(layout)
                .dst_image(dst)
                .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .regions(&region)
                .filter(filter);
            compat.blit_image2(dev, cmd, &bi);
            cmd_transition_image(
                dev,
                compat,
                cmd,
                dst,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        }
        dst
    }

    /// Copies rectangles (or performs a filtered full-surface resolve blit when
    /// `c.resolve != 0`) from `c.src` to `c.dst`.
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass.
    pub unsafe fn cmd_copy_surf(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        c: &crate::hle::cmd::HleCmdCopy,
    ) -> bool {
        let src_id = c.src;
        let dst_id = c.dst;
        let (
            src_img_pre,
            src_parent,
            src_level,
            src_layer,
            src_fmt,
            src_scale,
            sw,
            sh,
            src_aspect,
            src_undef,
        ) = {
            let Some(s) = self.surfs.get(&src_id) else {
                return false;
            };
            if s.image == vk::Image::null() {
                return false;
            }
            let so_layout = if s.desc.parent != 0 {
                let Some(so) = self.surfs.get(&s.desc.parent) else {
                    return false;
                };
                so.layout
            } else {
                s.layout
            };
            (
                s.image,
                s.desc.parent,
                if s.desc.parent != 0 { u32::from(s.desc.level) } else { 0 },
                if s.desc.parent != 0 { u32::from(s.desc.face) } else { 0 },
                s.vk_fmt,
                s.scale.max(1) as i32,
                s.scaled_w,
                s.scaled_h,
                s.aspect,
                so_layout == vk::ImageLayout::UNDEFINED,
            )
        };
        if src_undef {
            return false;
        }
        let (
            dst_img_pre,
            dst_parent,
            dst_level_eff,
            dst_layer,
            dst_fmt,
            dst_scale,
            dw,
            dh,
            dst_aspect,
        ) = {
            let Some(d) = self.surfs.get(&dst_id) else {
                return false;
            };
            if d.image == vk::Image::null() {
                return false;
            }
            let lvl = if d.desc.parent != 0 {
                u32::from(d.desc.level)
            } else {
                c.dst_level.min(d.nlevels.saturating_sub(1))
            };
            let (dw, dh) = if d.desc.parent != 0 {
                (d.scaled_w, d.scaled_h)
            } else {
                ((d.scaled_w >> lvl).max(1), (d.scaled_h >> lvl).max(1))
            };
            (
                d.image,
                d.desc.parent,
                lvl,
                if d.desc.parent != 0 { u32::from(d.desc.face) } else { 0 },
                d.vk_fmt,
                d.scale.max(1) as i32,
                dw,
                dh,
                d.aspect,
            )
        };
        let _ = src_parent;
        if src_img_pre == dst_img_pre
            || src_aspect != dst_aspect
            || (src_fmt != dst_fmt && !src_aspect.contains(vk::ImageAspectFlags::COLOR))
        {
            return false;
        }
        let ss = vk::ImageSubresourceLayers {
            aspect_mask: src_aspect,
            mip_level: src_level,
            base_array_layer: src_layer,
            layer_count: 1,
        };
        let ds = vk::ImageSubresourceLayers {
            aspect_mask: dst_aspect,
            mip_level: dst_level_eff,
            base_array_layer: dst_layer,
            layer_count: 1,
        };

        if c.resolve != 0 {
            // SAFETY: Transitions outside a render pass.
            unsafe {
                self.transition_surf(
                    dev,
                    compat,
                    cmd,
                    src_id,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                if dst_parent == 0 && c.dst_level > 0 {
                    self.level_dst(dev, compat, cmd, dst_id, dst_level_eff);
                } else {
                    self.transition_surf(
                        dev,
                        compat,
                        cmd,
                        dst_id,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                }
            }
            let (src_img, src_layout) = match self.surfs.get(&src_id) {
                Some(s) => (s.image, s.layout),
                None => return false,
            };
            let (dst_img, dst_layout) = match self.surfs.get(&dst_id) {
                Some(d) => (d.image, d.layout),
                None => return false,
            };
            let filter = if src_aspect.contains(vk::ImageAspectFlags::COLOR) {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            };
            let region = [vk::ImageBlit2::default()
                .src_subresource(ss)
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D { x: sw as i32, y: sh as i32, z: 1 },
                ])
                .dst_subresource(ds)
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D { x: dw as i32, y: dh as i32, z: 1 },
                ])];
            let bi = vk::BlitImageInfo2::default()
                .src_image(src_img)
                .src_image_layout(src_layout)
                .dst_image(dst_img)
                .dst_image_layout(dst_layout)
                .regions(&region)
                .filter(filter);
            // SAFETY: Both images are valid and transitioned to transfer layouts.
            unsafe {
                compat.blit_image2(dev, cmd, &bi);
            }
            self.mark_written(dst_id);
            return true;
        }

        let k = src_scale;
        let kd = dst_scale;
        if k != kd && !src_aspect.contains(vk::ImageAspectFlags::COLOR) {
            // SAFETY: `dev.instance()` and `dev.physical()` are valid handles.
            let fp = unsafe {
                dev.instance().get_physical_device_format_properties(dev.physical(), src_fmt)
            };
            let need = vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
            if !fp.optimal_tiling_features.contains(need) {
                return false;
            }
        }
        let s_guest_w = (sw as i32) / k;
        let s_guest_h = (sh as i32) / k;
        let d_guest_w = (dw as i32) / kd;
        let d_guest_h = (dh as i32) / kd;
        let count = (c.nrects as usize).min(c.rect.len());
        let mut copy_regions = Vec::with_capacity(count);
        let mut blit_regions = Vec::with_capacity(count);
        for i in 0..count {
            let r = c.rect[i];
            let dx = c.x[i];
            let dy = c.y[i];
            let w = (r.x2.min(s_guest_w) - r.x1).min(d_guest_w - dx);
            let h = (r.y2.min(s_guest_h) - r.y1).min(d_guest_h - dy);
            if r.x1 < 0 || r.y1 < 0 || dx < 0 || dy < 0 || w <= 0 || h <= 0 {
                continue;
            }
            copy_regions.push(
                vk::ImageCopy2::default()
                    .src_subresource(ss)
                    .src_offset(vk::Offset3D { x: r.x1 * k, y: r.y1 * k, z: 0 })
                    .dst_subresource(ds)
                    .dst_offset(vk::Offset3D { x: dx * k, y: dy * k, z: 0 })
                    .extent(vk::Extent3D {
                        width: (w * k) as u32,
                        height: (h * k) as u32,
                        depth: 1,
                    }),
            );
            blit_regions.push(
                vk::ImageBlit2::default()
                    .src_subresource(ss)
                    .src_offsets([
                        vk::Offset3D { x: r.x1 * k, y: r.y1 * k, z: 0 },
                        vk::Offset3D { x: (r.x1 + w) * k, y: (r.y1 + h) * k, z: 1 },
                    ])
                    .dst_subresource(ds)
                    .dst_offsets([
                        vk::Offset3D { x: dx * kd, y: dy * kd, z: 0 },
                        vk::Offset3D { x: (dx + w) * kd, y: (dy + h) * kd, z: 1 },
                    ]),
            );
        }
        if copy_regions.is_empty() {
            return false;
        }
        // SAFETY: Transitions outside a render pass.
        unsafe {
            self.transition_surf(dev, compat, cmd, src_id, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            if dst_parent == 0 && c.dst_level > 0 {
                self.level_dst(dev, compat, cmd, dst_id, dst_level_eff);
            } else {
                self.transition_surf(
                    dev,
                    compat,
                    cmd,
                    dst_id,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
            }
        }
        let (src_img, src_layout) = match self.surfs.get(&src_id) {
            Some(s) => (s.image, s.layout),
            None => return false,
        };
        let (dst_img, dst_layout) = match self.surfs.get(&dst_id) {
            Some(d) => (d.image, d.layout),
            None => return false,
        };
        if src_fmt == dst_fmt && k == kd {
            let ci = vk::CopyImageInfo2::default()
                .src_image(src_img)
                .src_image_layout(src_layout)
                .dst_image(dst_img)
                .dst_image_layout(dst_layout)
                .regions(&copy_regions);
            // SAFETY: Both images are valid and in transfer layouts.
            unsafe {
                compat.copy_image2(dev, cmd, &ci);
            }
        } else {
            let bi = vk::BlitImageInfo2::default()
                .src_image(src_img)
                .src_image_layout(src_layout)
                .dst_image(dst_img)
                .dst_image_layout(dst_layout)
                .regions(&blit_regions)
                .filter(vk::Filter::NEAREST);
            // SAFETY: Both images are valid and in transfer layouts.
            unsafe {
                compat.blit_image2(dev, cmd, &bi);
            }
        }
        self.mark_written(dst_id);
        true
    }

    /// Computes clipped scaled `VkImageBlit2` regions for a blended 2D copy
    /// (`HleCmdCopy.mix != 0`) between color surfaces `c.src` and `c.dst`.
    #[must_use]
    pub fn copy_mix_regions(
        &self,
        c: &crate::hle::cmd::HleCmdCopy,
    ) -> Vec<vk::ImageBlit2<'static>> {
        let (Some(s), Some(d)) = (self.surfs.get(&c.src), self.surfs.get(&c.dst)) else {
            return Vec::new();
        };
        if s.image == vk::Image::null()
            || d.image == vk::Image::null()
            || s.image == d.image
            || !s.aspect.contains(vk::ImageAspectFlags::COLOR)
            || !d.aspect.contains(vk::ImageAspectFlags::COLOR)
        {
            return Vec::new();
        }
        let so_layout = if s.desc.parent != 0 {
            self.surfs.get(&s.desc.parent).map_or(vk::ImageLayout::UNDEFINED, |o| o.layout)
        } else {
            s.layout
        };
        if so_layout == vk::ImageLayout::UNDEFINED {
            return Vec::new();
        }
        let k = s.scale.max(1) as i32;
        let kd = d.scale.max(1) as i32;
        let s_gw = (s.scaled_w as i32) / k;
        let s_gh = (s.scaled_h as i32) / k;
        let d_gw = (d.scaled_w as i32) / kd;
        let d_gh = (d.scaled_h as i32) / kd;
        let ss = vk::ImageSubresourceLayers {
            aspect_mask: s.aspect,
            mip_level: if s.desc.parent != 0 { u32::from(s.desc.level) } else { 0 },
            base_array_layer: if s.desc.parent != 0 { u32::from(s.desc.face) } else { 0 },
            layer_count: 1,
        };
        let ds = vk::ImageSubresourceLayers {
            aspect_mask: d.aspect,
            mip_level: if d.desc.parent != 0 { u32::from(d.desc.level) } else { c.dst_level },
            base_array_layer: if d.desc.parent != 0 { u32::from(d.desc.face) } else { 0 },
            layer_count: 1,
        };
        let count = (c.nrects as usize).min(c.rect.len());
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let r = c.rect[i];
            let dx = c.x[i];
            let dy = c.y[i];
            let w = (r.x2.min(s_gw) - r.x1).min(d_gw - dx);
            let h = (r.y2.min(s_gh) - r.y1).min(d_gh - dy);
            if r.x1 < 0 || r.y1 < 0 || dx < 0 || dy < 0 || w <= 0 || h <= 0 {
                continue;
            }
            out.push(
                vk::ImageBlit2::default()
                    .src_subresource(ss)
                    .src_offsets([
                        vk::Offset3D { x: r.x1 * k, y: r.y1 * k, z: 0 },
                        vk::Offset3D { x: (r.x1 + w) * k, y: (r.y1 + h) * k, z: 1 },
                    ])
                    .dst_subresource(ds)
                    .dst_offsets([
                        vk::Offset3D { x: dx * kd, y: dy * kd, z: 0 },
                        vk::Offset3D { x: (dx + w) * kd, y: (dy + h) * kd, z: 1 },
                    ]),
            );
        }
        out
    }

    /// Blits the full extent of surface `src_id` onto mip `dst_level` of
    /// surface `dst_id` (filtered resolve copy).
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass.
    pub unsafe fn cmd_resolve_copy(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        src_id: u32,
        dst_id: u32,
        dst_level: u32,
    ) -> bool {
        let copy = crate::hle::cmd::HleCmdCopy {
            src: src_id,
            dst: dst_id,
            resolve: 1,
            dst_level,
            mix: 0,
            nrects: 0,
            rect: [crate::hle::cmd::HleRect::default(); crate::hle::cmd::HLE_CMD_MAX_RECTS],
            x: [0; crate::hle::cmd::HLE_CMD_MAX_RECTS],
            y: [0; crate::hle::cmd::HLE_CMD_MAX_RECTS],
        };
        // SAFETY: Same preconditions as `cmd_copy_surf`.
        unsafe { self.cmd_copy_surf(dev, compat, cmd, &copy) }
    }

    /// Copies the raw texel bytes of surface `src_id` into surface `dst_id` via
    /// `staging` `(buffer, offset)` (for cross-format byte reinterpretation
    /// copies at matching byte sizes).
    ///
    /// # Safety
    ///
    /// `cmd` must be recording on `dev` outside a render pass, and `staging`
    /// must have enough capacity at `offset` for the full surface bytes.
    pub unsafe fn cmd_byte_copy(
        &mut self,
        dev: &VkDevice,
        compat: &CompatRender,
        cmd: vk::CommandBuffer,
        src_id: u32,
        dst_id: u32,
        staging: (vk::Buffer, u64),
    ) -> bool {
        let (staging, staging_offset) = staging;
        const MAX_BYTE_COPY: u64 = 64 << 20;
        let pre_ok = match (self.surfs.get(&src_id), self.surfs.get(&dst_id)) {
            (Some(s), Some(d)) => {
                let n = u64::from(s.scaled_w) * u64::from(s.scaled_h) * u64::from(s.texel_bytes);
                s.image != vk::Image::null()
                    && d.image != vk::Image::null()
                    && s.image != d.image
                    && s.layout != vk::ImageLayout::UNDEFINED
                    && s.desc.parent == 0
                    && d.desc.parent == 0
                    && !s.general
                    && !d.general
                    && s.aspect.contains(vk::ImageAspectFlags::COLOR)
                    && d.aspect.contains(vk::ImageAspectFlags::COLOR)
                    && s.texel_bytes != 0
                    && d.texel_bytes != 0
                    && s.scaled_h == d.scaled_h
                    && u64::from(s.scaled_w) * u64::from(s.texel_bytes)
                        == u64::from(d.scaled_w) * u64::from(d.texel_bytes)
                    && n > 0
                    && n <= MAX_BYTE_COPY
            }
            _ => false,
        };
        if !pre_ok {
            return false;
        }
        // SAFETY: Transitions outside a render pass.
        unsafe {
            self.transition_surf(dev, compat, cmd, src_id, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            self.transition_surf(dev, compat, cmd, dst_id, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        let (src_img, src_layout, sw, sh, s_bytes, s_lvl, s_layer) = {
            let Some(s) = self.surfs.get(&src_id) else {
                return false;
            };
            (
                s.image,
                s.layout,
                s.scaled_w,
                s.scaled_h,
                u64::from(s.scaled_w) * u64::from(s.scaled_h) * u64::from(s.texel_bytes),
                if s.desc.parent != 0 { u32::from(s.desc.level) } else { 0 },
                if s.desc.parent != 0 { u32::from(s.desc.face) } else { 0 },
            )
        };
        let (dst_img, dst_layout, dw, dh, d_bytes, d_lvl, d_layer) = {
            let Some(d) = self.surfs.get(&dst_id) else {
                return false;
            };
            (
                d.image,
                d.layout,
                d.scaled_w,
                d.scaled_h,
                u64::from(d.scaled_w) * u64::from(d.scaled_h) * u64::from(d.texel_bytes),
                if d.desc.parent != 0 { u32::from(d.desc.level) } else { 0 },
                if d.desc.parent != 0 { u32::from(d.desc.face) } else { 0 },
            )
        };
        if s_bytes == 0 || s_bytes != d_bytes {
            return false;
        }
        let copy_to_buf = [vk::BufferImageCopy {
            buffer_offset: staging_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: s_lvl,
                base_array_layer: s_layer,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: sw, height: sh, depth: 1 },
        }];
        let copy_to_img = [vk::BufferImageCopy {
            buffer_offset: staging_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: d_lvl,
                base_array_layer: d_layer,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: dw, height: dh, depth: 1 },
        }];
        let buf_bar = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(staging)
            .offset(staging_offset)
            .size(s_bytes)];
        let dep = vk::DependencyInfo::default().buffer_memory_barriers(&buf_bar);
        let post_bar = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(staging)
            .offset(staging_offset)
            .size(s_bytes)];
        let post_dep = vk::DependencyInfo::default().buffer_memory_barriers(&post_bar);

        // SAFETY: Valid images, staging buffer, and recording command buffer.
        unsafe {
            dev.device().cmd_copy_image_to_buffer(cmd, src_img, src_layout, staging, &copy_to_buf);
            compat.pipeline_barrier2(dev, cmd, &dep);
            dev.device().cmd_copy_buffer_to_image(cmd, staging, dst_img, dst_layout, &copy_to_img);
            compat.pipeline_barrier2(dev, cmd, &post_dep);
        }
        self.mark_written(dst_id);
        true
    }

    /// Stamps all parked surfaces and textures with submission timeline `value`.
    pub fn stamp_parked(&mut self, value: u64) {
        for s in &mut self.parked_surfs {
            if s.destroy_after == RETIRE_PARKED {
                s.destroy_after = value;
            }
        }
        for t in &mut self.parked_texs {
            if t.destroy_after == RETIRE_PARKED {
                t.destroy_after = value;
            }
        }
    }

    /// Returns `true` when completed retired textures remain from the last
    /// budgeted reap pass and should continue draining on subsequent ticks.
    #[inline]
    #[must_use]
    pub const fn tex_due(&self) -> bool {
        self.tex_reap_bucket.has_due()
    }

    /// Destroys all parked surfaces whose timeline value is `<= completed`,
    /// and destroys all parked textures whose timeline value is `<= completed`.
    ///
    /// # Safety
    ///
    /// All GPU submissions up through `completed` must have finished.
    pub unsafe fn reap(&mut self, dev: &VkDevice, completed: u64) {
        // SAFETY: Caller guarantees GPU submissions through `completed` finished.
        unsafe {
            self.reap_surfs(dev, completed);
            self.reap_tex_all(dev, completed);
        }
    }

    /// Destroys all completed parked surfaces and gradually drains completed
    /// parked textures under the token-bucket budget so mass texture evictions
    /// do not stall the render thread.
    ///
    /// # Safety
    ///
    /// All GPU submissions up through `completed` must have finished.
    pub unsafe fn reap_gradual(&mut self, dev: &VkDevice, completed: u64, now_ns: i64) {
        // SAFETY: Caller guarantees GPU submissions through `completed` finished.
        unsafe {
            self.reap_surfs(dev, completed);
        }
        let max = self.tex_reap_bucket.begin_step(now_ns);
        let t0 = std::time::Instant::now();
        let mut keep = Vec::with_capacity(self.parked_texs.len());
        let mut freed = 0usize;
        let mut left = 0usize;
        for t in self.parked_texs.drain(..) {
            let due = t.destroy_after != RETIRE_PARKED && t.destroy_after <= completed;
            if due && freed < max {
                // SAFETY: GPU work through `completed` has finished.
                unsafe {
                    destroy_tex_now(dev, &t);
                }
                freed += 1;
            } else {
                if due {
                    left += 1;
                }
                keep.push(t);
            }
        }
        self.parked_texs = keep;
        let spent_ns = i64::try_from(t0.elapsed().as_nanos()).unwrap_or(i64::MAX);
        self.tex_reap_bucket.end_step(freed, spent_ns, left);
    }

    /// Destroys every completed parked texture immediately (used on demand
    /// when texture slots run low or on flush/teardown).
    ///
    /// # Safety
    ///
    /// All GPU submissions up through `completed` must have finished.
    pub unsafe fn reap_tex_all(&mut self, dev: &VkDevice, completed: u64) {
        let mut j = 0;
        while j < self.parked_texs.len() {
            let due = self.parked_texs[j].destroy_after != RETIRE_PARKED
                && self.parked_texs[j].destroy_after <= completed;
            if due {
                let t = self.parked_texs.swap_remove(j);
                // SAFETY: GPU work through `completed` has finished.
                unsafe {
                    destroy_tex_now(dev, &t);
                }
            } else {
                j += 1;
            }
        }
        self.tex_reap_bucket.clear_due();
    }

    /// # Safety
    /// All GPU submissions up through `completed` must have finished.
    unsafe fn reap_surfs(&mut self, dev: &VkDevice, completed: u64) {
        let mut i = 0;
        while i < self.parked_surfs.len() {
            let due = self.parked_surfs[i].destroy_after != RETIRE_PARKED
                && self.parked_surfs[i].destroy_after <= completed;
            if due {
                let s = self.parked_surfs.swap_remove(i);
                if s.desc.parent == 0 && s.image != vk::Image::null() {
                    let d = dev.device();
                    for v in self.surfs.values_mut() {
                        if v.desc.parent == s.id && v.owner_img == s.image {
                            if v.view != vk::ImageView::null() {
                                // SAFETY: GPU work through `completed` has finished.
                                unsafe { d.destroy_image_view(v.view, None) };
                                v.view = vk::ImageView::null();
                            }
                            v.image = vk::Image::null();
                            v.owner_img = vk::Image::null();
                            v.layout = vk::ImageLayout::UNDEFINED;
                        }
                    }
                }
                // SAFETY: GPU work through `completed` has finished.
                unsafe {
                    destroy_surf_now(dev, &s);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Destroys all render-target surfaces, parked surfaces, and downsample
    /// scratch images while keeping uploaded textures (`texs` / `parked_texs`)
    /// intact (used when changing render scale).
    ///
    /// # Safety
    ///
    /// The Vulkan device must be idle with no in-flight commands referencing
    /// any surface in this pool.
    pub unsafe fn destroy_surfs_only(&mut self, dev: &VkDevice) {
        for sc in self.down_scratch.drain(..) {
            // SAFETY: Device is idle per caller contract.
            unsafe {
                dev.device().destroy_image(sc.image, None);
                dev.device().free_memory(sc.memory, None);
            }
        }
        for (_, s) in self.surfs.drain() {
            // SAFETY: Device is idle per caller contract.
            unsafe {
                destroy_surf_now(dev, &s);
            }
        }
        self.meta_gen = self.meta_gen.wrapping_add(1);
        for s in self.parked_surfs.drain(..) {
            // SAFETY: Device is idle per caller contract.
            unsafe {
                destroy_surf_now(dev, &s);
            }
        }
    }

    /// Destroys every live, parked, and scratch Vulkan image, view, and memory
    /// owned by this pool.
    ///
    /// # Safety
    ///
    /// The Vulkan device must be idle with no in-flight commands referencing
    /// any resource in this pool.
    pub unsafe fn destroy_all(&mut self, dev: &VkDevice) {
        // SAFETY: Device is idle per caller contract.
        unsafe {
            self.destroy_surfs_only(dev);
        }
        for (_, t) in self.texs.drain() {
            // SAFETY: Device is idle per caller contract.
            unsafe {
                destroy_tex_now(dev, &t);
            }
        }
        self.undef_tex_count = 0;
        self.meta_gen = self.meta_gen.wrapping_add(1);
        for t in self.parked_texs.drain(..) {
            // SAFETY: Device is idle per caller contract.
            unsafe {
                destroy_tex_now(dev, &t);
            }
        }
    }
}

fn sub_bit(nlevels: u32, level: u32, face: u32) -> u32 {
    face.saturating_mul(nlevels).saturating_add(level).min(63)
}

fn make_surf_entry(desc: &SurfDesc, caps: &GpuCaps, scale: u32) -> VkSurf {
    let info = vk_format_for_xfmt(desc.xfmt, caps, true);
    let (vk_fmt, aspect, texel_bytes) = info
        .map_or((vk::Format::UNDEFINED, vk::ImageAspectFlags::COLOR, 0), |i| {
            (i.format, i.aspect, i.texel_bytes)
        });
    let general = desc.parent != 0 || desc.is_owner();
    let (nlevels, nfaces) = if desc.is_owner() {
        let mut mx = 1u32;
        let max_side = desc.w.max(desc.h);
        while (max_side >> mx) != 0 && mx < 16 {
            mx += 1;
        }
        let nl = u32::from(desc.levels).max(1).min(mx);
        let nf = if desc.faces == 6 && desc.w == desc.h { 6 } else { 1 };
        (nl, nf)
    } else {
        (1, 1)
    };

    VkSurf {
        id: desc.id,
        desc: *desc,
        vk_fmt,
        aspect,
        texel_bytes,
        scaled_w: desc.w.saturating_mul(scale),
        scaled_h: desc.h.saturating_mul(scale),
        scale,
        nlevels,
        nfaces,
        image: vk::Image::null(),
        memory: vk::DeviceMemory::null(),
        view: vk::ImageView::null(),
        view_gen: 0,
        layout: vk::ImageLayout::UNDEFINED,
        general,
        local_read: false,
        zin: false,
        dirty: 0,
        rendered_levels: 0,
        sview_levels: 0,
        sview: vk::ImageView::null(),
        cube_view: vk::ImageView::null(),
        oview: vk::ImageView::null(),
        oview_ord: 0,
        oview_levels: 0,
        oview_gen: 0,
        owner_img: vk::Image::null(),
        zr_depth: vk::ImageView::null(),
        zr_stencil: vk::ImageView::null(),
        written_gen: 0,
        zr_gen: 0,
        zr_src: 0,
        zr_map: [0; 4],
        drawn_cur: 0,
        drawn_prev: 0,
        bindless_idx: None,
        rec_gen: 0,
        lrz_old: false,
        destroy_after: 0,
    }
}

/// # Safety
/// No in-flight GPU work may reference any handle inside `s`.
unsafe fn destroy_surf_now(dev: &VkDevice, s: &VkSurf) {
    let d = dev.device();
    // SAFETY: Caller guarantees GPU work referencing `s` has completed.
    unsafe {
        if s.view != vk::ImageView::null() {
            d.destroy_image_view(s.view, None);
        }
        if s.desc.parent != 0 {
            return;
        }
        for v in [s.sview, s.cube_view, s.oview, s.zr_depth, s.zr_stencil] {
            if v != vk::ImageView::null() {
                d.destroy_image_view(v, None);
            }
        }
        if s.image != vk::Image::null() {
            d.destroy_image(s.image, None);
        }
        if s.memory != vk::DeviceMemory::null() {
            d.free_memory(s.memory, None);
        }
    }
}

/// # Safety
/// No in-flight GPU work may reference any handle inside `t`.
unsafe fn destroy_tex_now(dev: &VkDevice, t: &VkTex) {
    let d = dev.device();
    // SAFETY: Caller guarantees GPU work referencing `t` has completed.
    unsafe {
        if t.view != vk::ImageView::null() {
            d.destroy_image_view(t.view, None);
        }
        if t.cube_view != vk::ImageView::null() {
            d.destroy_image_view(t.cube_view, None);
        }
        if t.image != vk::Image::null() {
            d.destroy_image(t.image, None);
        }
        if t.memory != vk::DeviceMemory::null() {
            d.free_memory(t.memory, None);
        }
    }
}

#[inline]
const fn needs_same_layout_barrier(layout: vk::ImageLayout) -> bool {
    matches!(
        layout,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            | vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            | vk::ImageLayout::RENDERING_LOCAL_READ_KHR
            | vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
            | vk::ImageLayout::TRANSFER_DST_OPTIMAL
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_layout_barrier_covers_attachments_local_read_and_transfer_dst() {
        assert!(needs_same_layout_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
        assert!(needs_same_layout_barrier(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        assert!(needs_same_layout_barrier(vk::ImageLayout::RENDERING_LOCAL_READ_KHR));
        assert!(needs_same_layout_barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL));
        assert!(!needs_same_layout_barrier(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL));
        assert!(!needs_same_layout_barrier(vk::ImageLayout::TRANSFER_SRC_OPTIMAL));

        let (src_s, src_a) = layout_stage_access(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::COLOR,
            false,
        );
        let (dst_s, dst_a) = layout_stage_access(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::COLOR,
            true,
        );
        assert_eq!(src_s, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(src_a, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        assert_eq!(dst_s, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        assert!(dst_a.contains(vk::AccessFlags2::COLOR_ATTACHMENT_READ));
        assert!(dst_a.contains(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    }

    #[test]
    fn vk_format_table_respects_caps_and_render_target_vs_texture_rules() {
        let full = GpuCaps { d24s8: true, x4444: true, bc: true, ..GpuCaps::default() };
        let fallback = GpuCaps::default();

        let d24_full = vk_format_for_xfmt(XFMT_D24S8, &full, true).unwrap();
        assert_eq!(d24_full.format, vk::Format::D24_UNORM_S8_UINT);
        assert_eq!(d24_full.aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);

        let d24_fb = vk_format_for_xfmt(XFMT_D24S8, &fallback, true).unwrap();
        assert_eq!(d24_fb.format, vk::Format::D32_SFLOAT_S8_UINT);

        assert!(vk_format_for_xfmt(XFMT_DXT1, &full, true).is_none());
        let dxt1_full = vk_format_for_xfmt(XFMT_DXT1, &full, false).unwrap();
        assert_eq!(dxt1_full.format, vk::Format::BC1_RGBA_UNORM_BLOCK);
        assert!(dxt1_full.compressed);
        let dxt1_fb = vk_format_for_xfmt(XFMT_DXT1, &fallback, false).unwrap();
        assert_eq!(dxt1_fb.format, vk::Format::R8G8B8A8_UNORM);
        assert!(!dxt1_fb.compressed);

        let x4_full = vk_format_for_xfmt(XFMT_A4R4G4B4, &full, false).unwrap();
        assert_eq!(x4_full.format, vk::Format::A4R4G4B4_UNORM_PACK16);
        let x4_fb = vk_format_for_xfmt(XFMT_A4R4G4B4, &fallback, false).unwrap();
        assert_eq!(x4_fb.format, vk::Format::B8G8R8A8_UNORM);

        let l8 = vk_format_for_xfmt(XFMT_L8, &full, false).unwrap();
        assert_eq!(l8.swizzle.r, vk::ComponentSwizzle::R);
        assert_eq!(l8.swizzle.a, vk::ComponentSwizzle::ONE);
        assert!(surf_out_bgra(l8.format));
    }

    #[test]
    fn surf_pool_scaling_redefinition_and_parking_bookkeeping() {
        let caps = GpuCaps { d24s8: true, ..GpuCaps::default() };
        let mut pool = SurfPool::new(4);

        // Fullscreen target scales to 4x.
        let main_rt = SurfDesc {
            id: 1,
            xfmt: XFMT_A8R8G8B8,
            w: 640,
            h: 480,
            pitch: 640 * 4,
            ..SurfDesc::default()
        };
        let s = pool.define_surf(&main_rt, &caps, 16384);
        assert_eq!(s.scale, 4);
        assert_eq!((s.scaled_w, s.scaled_h), (2560, 1920));
        assert_eq!(pool.surf_count(), 1);

        // Small swizzled RTT stays at 1x.
        let ripple = SurfDesc { id: 2, xfmt: XFMT_A8R8G8B8, w: 128, h: 128, ..SurfDesc::default() };
        let sr = pool.define_surf(&ripple, &caps, 16384);
        assert_eq!(sr.scale, 1);

        // Rescaling id 2 to 4x parks the old surface and keeps id 2 live.
        let sr2 = pool.rescale_surf(2, 4, &caps).unwrap();
        assert_eq!(sr2.scale, 4);
        assert_eq!(pool.parked_count(), 1);

        // Redefining id 1 with same identity updates PA without parking.
        let mut main_rt2 = main_rt;
        main_rt2.pa = 0x0100_0000;
        let s_same = pool.define_surf(&main_rt2, &caps, 16384);
        assert_eq!(s_same.desc.pa, 0x0100_0000);
        assert_eq!(pool.parked_count(), 1);

        // Stamping parked surfaces replaces RETIRE_PARKED with timeline value.
        pool.stamp_parked(12);
        assert_eq!(pool.parked_surfs[0].destroy_after, 12);

        // Promoting X8R8G8B8 -> A8R8G8B8 keeps the surface in place (no park)
        // and resets sampled view levels so alpha=1 views rebuild.
        let x8 = SurfDesc {
            id: 3,
            xfmt: XFMT_LIN_X8R8G8B8,
            w: 640,
            h: 480,
            pitch: 640 * 4,
            ..SurfDesc::default()
        };
        let sx = pool.define_surf(&x8, &caps, 16384);
        sx.sview_levels = 1;
        let parked_before = pool.parked_count();
        let a8 = SurfDesc { xfmt: XFMT_LIN_A8R8G8B8, ..x8 };
        let sa = pool.define_surf(&a8, &caps, 16384);
        assert_eq!(sa.desc.xfmt, XFMT_LIN_A8R8G8B8);
        assert_eq!(sa.sview_levels, 0);
        assert_eq!(pool.parked_count(), parked_before);
        assert!(needs_same_layout_barrier(vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT));
    }
}
